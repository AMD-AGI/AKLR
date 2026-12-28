# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs on gfx950 for DeepSeek-V4's MoE block on aiter's MegaMoE at the decode capacity
(sglang.srt.layers.moe.mega_moe_flydsl.forward_mega_moe)."""

import os

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["DeepseekV4MegaMoeBlockBaseline"]

# one aiter MegaMoEV2 per device, shape and capacity, built at its first call, as sglang keeps one a
# capacity for every layer
_INSTANCES = {}
# the shared expert's fp32 128 x 128 block scales, as sglang holds them, per weight
_BLOCK_SCALES = {}


def _block_scales(scale, rows, cols):
    """fp32 [rows / 128, cols / 128] block scales of a power of two each, read from the 1 x 32 e8m0 scales
    the op takes (their first byte per block; the values do not change the cost)."""
    key = (scale.data_ptr(), rows, cols)
    if key not in _BLOCK_SCALES:
        exponents = scale.view(torch.uint8).flatten()[: (rows // 128) * (cols // 128)]
        _BLOCK_SCALES[key] = torch.exp2(exponents.float() - 127).view(rows // 128, cols // 128)
    return _BLOCK_SCALES[key]


class DeepseekV4MegaMoeBlockBaseline(DistOpBaseline):
    def setup(self):
        """mori's symmetric heap over the group, as sglang's _ensure_mori_shmem sets it up, and aiter's
        fixed-slot dispatch up to sglang's DEP8 decode capacities (read when aiter's mega_moe loads)."""
        os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "16G")
        os.environ.setdefault("AITER_MEGA_FIXED_SLOT_MAX_MTPR", "2047")
        import mori

        torch._C._distributed_c10d._register_process_group("mori", dist.group.WORLD)
        mori.shmem.shmem_torch_process_group_init("mori")

    def teardown(self):
        """Drops the MegaMoEV2 instances, whose buffers are on mori's heap, then the heap."""
        import mori

        _INSTANCES.clear()
        _BLOCK_SCALES.clear()
        mori.shmem.shmem_finalize()

    def baseline(
        self,
        *,
        hidden_states,
        router_weight,
        correction_bias,
        dispatch_map,
        num_token_non_padded,
        w1,
        w1_scale,
        w2,
        w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        topk,
        ep_size,
        capacity,
        routed_scaling_factor=1.0,
        swiglu_limit=10.0,
        out_dtype=None,
        out=None,
    ):
        """forward_mega_moe on one rank: the shared expert as DeepseekV2MLP runs it on ROCm (sglang's
        aiter_w8a8_block_fp8_linear on the (16, 16)-shuffled fp8 weights at 128 x 128 fp32 block scales,
        SGLANG_DSV4_DENSE_MXSCALE off as in the DEP8 recipe; aiter's fused_clamp_act_mul between); then the router GEMM (aiter's tgemm.mm into bf16), aiter's
        topk_gating (sqrtsoftplus, renormalized, times routed_scaling_factor), the EPLB map, the int32 /
        fp32 casts and sglang's _fill_padded_rows; MegaMoEV2.forward at this capacity, the layer's weights
        bound first; the shared output added."""
        from aiter import topk_gating
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
        from aiter.ops.triton.fusions.fused_clamp_act_mul import fused_clamp_act_mul
        from aiter.tuned_gemm import tgemm
        from sglang.kernels.ops.moe.fill_padded_rows import _fill_padded_rows
        from sglang.srt.layers.quantization.fp8_utils import aiter_w8a8_block_fp8_linear

        n_tokens, model_dim = hidden_states.shape
        n_experts, inter_dim = w1.shape[0], w1.shape[1] // 2
        shared_w1_scale = _block_scales(shared_w1_scale, 2 * inter_dim, model_dim)
        shared_w2_scale = _block_scales(shared_w2_scale, model_dim, inter_dim)
        gate_up = aiter_w8a8_block_fp8_linear(hidden_states, shared_w1, [128, 128], shared_w1_scale)
        act = fused_clamp_act_mul(gate_up, swiglu_limit=float(swiglu_limit), activation="silu")
        shared = aiter_w8a8_block_fp8_linear(act, shared_w2, [128, 128], shared_w2_scale)

        logits = tgemm.mm(hidden_states, router_weight, otype=hidden_states.dtype)
        weights = torch.empty((n_tokens, topk), dtype=torch.float32, device=logits.device)
        ids = torch.empty((n_tokens, topk), dtype=torch.int32, device=logits.device)
        topk_gating(
            weights, ids, logits, correction_bias, True, routed_scaling_factor, score_func="sqrtsoftplus"
        )
        ids = dispatch_map[ids].to(torch.int32)
        weights = weights.to(torch.float32)
        _fill_padded_rows(ids, num_token_non_padded, n_experts * ep_size)

        key = (
            hidden_states.device,
            model_dim,
            inter_dim,
            n_experts,
            topk,
            ep_size,
            float(swiglu_limit),
            capacity,
        )
        weights_u8 = tuple(t.view(torch.uint8) for t in (w1, w1_scale, w2, w2_scale))
        if key not in _INSTANCES:
            _INSTANCES[key] = MegaMoEV2(
                rank=dist.get_rank(),
                world_size=ep_size,
                model_dim=model_dim,
                inter_dim=inter_dim,
                experts=n_experts * ep_size,
                topk=topk,
                quant="a8w4",
                w1=weights_u8[0],
                w1_scale=weights_u8[1],
                w2=weights_u8[2],
                w2_scale=weights_u8[3],
                max_tok_per_rank=capacity,
                swiglu_limit=float(swiglu_limit),
            )
        mega = _INSTANCES[key]
        # sglang's _swap_layer_weights
        mega._s1_w1, mega._s1_w1_scale, mega.w2, mega.w2_scale = weights_u8
        routed = mega.forward(hidden_states, weights, ids, slice_output=False)[:n_tokens]
        routed.add_(shared)
        return {"out": routed.clone() if out_dtype is None else routed.to(out_dtype)}
