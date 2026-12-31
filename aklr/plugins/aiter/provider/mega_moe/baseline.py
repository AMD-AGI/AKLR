# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import os

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.aiter.provider.fused_moe.baseline import FusedMoeBaseline

__all__ = ["MegaMoeA8w8BlockwiseBaseline", "MegaMoeBaseline"]

# sglang's DeepSeek-V4 MegaMoE capacity (SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR)
_MAX_TOKENS_PER_RANK = 8192


# one aiter MegaMoEV2 per device and shape, built at its first call, as sglang keeps one for every layer
_INSTANCES = {}


class MegaMoeBaseline(DistOpBaseline):
    def setup(self):
        """mori's symmetric heap over the group, as aiter's MoriAll2AllManager sets it up: the
        kernels and MegaMoEV2 allocate their buffers there."""
        # the bench holds MegaMoEV2's buffers and the kernel's at once: more than mori's 4 GiB
        os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "16G")
        import mori

        torch._C._distributed_c10d._register_process_group("mori", dist.group.WORLD)
        mori.shmem.shmem_torch_process_group_init("mori")

    def teardown(self):
        """Drops the MegaMoEV2 instances, whose buffers are on mori's heap, then the heap."""
        import mori

        _INSTANCES.clear()
        mori.shmem.shmem_finalize()

    def baseline(
        self,
        *,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        ep_size=1,
        swiglu_limit=10.0,
        out_dtype=None,
        out=None,
    ):
        """aiter's MoE as sglang runs it: MegaMoEV2's main path over an expert-parallel group,
        this layer's weights bound before the call; with one rank, aiter's local fused_moe on
        the same gate-up-interleaved experts (MegaMoEV2 needs mori's group)."""
        if ep_size == 1:
            return FusedMoeBaseline().baseline(
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                activation="silu",
                quant_type="per_1x32",
                doweight_stage1=False,
                gate_mode="interleave",
                act_quant=4,
                expert_mask=None,
                num_local_tokens=None,
                beta=None,
                linear_beta=None,
                swiglu_limit=swiglu_limit,
                out_dtype=out_dtype,
                out=None,
            )
        weights = tuple(t.contiguous().view(torch.uint8) for t in (w1, w1_scale, w2, w2_scale))
        model_dim, inter_dim, n_experts, topk = (
            hidden_states.shape[1],
            w1.shape[1] // 2,
            w1.shape[0],
            topk_ids.shape[1],
        )
        key = (hidden_states.device, model_dim, inter_dim, n_experts, topk, ep_size, float(swiglu_limit))
        if key not in _INSTANCES:
            from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2

            _INSTANCES[key] = MegaMoEV2(
                rank=dist.get_rank(),
                world_size=ep_size,
                model_dim=model_dim,
                inter_dim=inter_dim,
                experts=n_experts * ep_size,
                topk=topk,
                quant="a8w4",
                w1=weights[0],
                w1_scale=weights[1],
                w2=weights[2],
                w2_scale=weights[3],
                max_tok_per_rank=_MAX_TOKENS_PER_RANK,
                swiglu_limit=float(swiglu_limit),
            )
        mega = _INSTANCES[key]
        mega._s1_w1, mega._s1_w1_scale, mega.w2, mega.w2_scale = weights
        out = mega.forward(hidden_states, topk_weights, topk_ids, slice_output=True)
        return {"out": out.clone() if out_dtype is None else out.to(out_dtype)}


_BLOCK = 128
# sglang 1.0.0's mori EP on one node (moriep.py): SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK's
# default and _get_epv1_launch_configs' IntraNode grid
_MAX_DISPATCH_TOKENS_PER_RANK = 4096
_WARPS_PER_BLOCK = 16
_BLOCKS = 80
# sglang 1.0.0's SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY default, which its aiter runner passes
_SORTING_DISPATCH_POLICY = 2

# one mori dispatch-combine op and expert mask per device and shape, built at its first call, as
# sglang keeps one for the model
_DISPATCHERS = {}


def _serves(device):
    """sglang holds fp8 experts as e4m3fnuz, aiter's fp8 MoE input there, on gfx942 only."""
    return torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0] == "gfx942"


def _dispatcher(device, model_dim, n_experts, topk, ep_size):
    key = (device, model_dim, n_experts, topk, ep_size)
    if key not in _DISPATCHERS:
        import mori

        rank = dist.get_rank()
        config = mori.ops.EpDispatchCombineConfig(
            data_type=torch.float8_e4m3fnuz,
            rank=rank,
            world_size=ep_size,
            hidden_dim=model_dim,
            scale_dim=model_dim // _BLOCK,
            scale_type_size=torch.float32.itemsize,
            max_token_type_size=torch.bfloat16.itemsize,
            max_num_inp_token_per_rank=_MAX_DISPATCH_TOKENS_PER_RANK,
            num_experts_per_rank=n_experts,
            num_experts_per_token=topk,
            warp_num_per_block=_WARPS_PER_BLOCK,
            # sglang clamps the IntraNode grid to the CU count: its combine ends in a grid barrier
            block_num=min(_BLOCKS, torch.cuda.get_device_properties(device).multi_processor_count),
            kernel_type=mori.ops.EpDispatchCombineKernelType.IntraNode,
            gpu_per_node=ep_size,
            quant_type="none",
        )
        mask = torch.zeros(n_experts * ep_size, dtype=torch.int32, device=device)
        mask[rank * n_experts : (rank + 1) * n_experts] = 1
        _DISPATCHERS[key] = (mori.ops.EpDispatchCombineOp(config), mask)
    return _DISPATCHERS[key]


class MegaMoeA8w8BlockwiseBaseline(DistOpBaseline):
    def setup(self):
        """mori's symmetric heap over the group, as sglang's mori EP sets it up: the dispatch-combine
        op and the kernels allocate their buffers there."""
        os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "16G")
        import mori

        torch._C._distributed_c10d._register_process_group("mori", dist.group.WORLD)
        mori.shmem.shmem_torch_process_group_init("mori")

    def teardown(self):
        """Drops the dispatch-combine ops, whose buffers are on mori's heap, then the heap."""
        import mori

        _DISPATCHERS.clear()
        mori.shmem.shmem_finalize()

    def baseline(
        self,
        *,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        ep_size=1,
        out_dtype=None,
        out=None,
    ):
        """aiter's fp8 MoE as sglang runs it on gfx942, on the experts as sglang holds them: with
        one rank, fused_moe with 128 x 128 block-scaled weights; over a group, mori's EP dispatch
        of the tokens quantized per 1 x 128 block, fused_moe on this rank's experts over every row
        mori can receive (sglang's SGLANG_MORI_RECV_BOUND is off by default), mori's combine."""
        from aiter import ActivationType, QuantType, get_hip_quant
        from aiter.fused_moe import fused_moe

        if not _serves(hidden_states.device):
            raise NotImplementedError("sglang's fp8 MoE takes e4m3fnuz experts on gfx942 only")
        if ep_size == 1:
            y = fused_moe(
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation=ActivationType.Silu,
                quant_type=QuantType.per_128x128,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                moe_sorting_dispatch_policy=_SORTING_DISPATCH_POLICY,
                dtype=hidden_states.dtype,
            )
            return {"out": y if out_dtype is None else y.to(out_dtype)}
        op, mask = _dispatcher(
            hidden_states.device, hidden_states.shape[1], w1.shape[0], topk_ids.shape[1], ep_size
        )
        x, x_scale = get_hip_quant(QuantType.per_1x128)(hidden_states, quant_dtype=torch.float8_e4m3fnuz)
        x, weights, scales, ids, n_received = op.dispatch(x, topk_weights, x_scale, topk_ids)
        y = fused_moe(
            x,
            w1,
            w2,
            weights,
            ids,
            mask,
            activation=ActivationType.Silu,
            quant_type=QuantType.per_128x128,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=scales,
            num_local_tokens=n_received,
            moe_sorting_dispatch_policy=_SORTING_DISPATCH_POLICY,
            dtype=hidden_states.dtype,
        )
        y = op.combine(y, None, topk_ids)[0][: hidden_states.shape[0]]
        return {"out": y.clone() if out_dtype is None else y.to(out_dtype)}
