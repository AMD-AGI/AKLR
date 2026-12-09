# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for a Kimi-K3 MoE layer from o_proj on in a decode step, without its amd_kernels routes, call for
call (``KimiDecoderLayer.forward_attn_residual`` and ``KimiMoE.forward``, ``models/kimi_k3/amd/linear.py``): o_proj
(a RowParallelLinear's GEMM) and its all-reduce on vLLM's TP group, the MLP side's attention residual (vLLM's
``attn_res`` kernel, which folds the attention's output into the prefix), the router (the gate's float32 GEMM and
aiter's biased top-k), the shared experts (gate_up, vLLM's SiTU, down), the latent down projection, aiter's SiTUv2
experts with MXFP4 activations (``situv2_a4w4_moe``'s baseline) and the latent tail (``kimi_k3_latent_moe_tail``'s
baseline: the all-reduce of the latent, its RMSNorm, the up-projection shard added in place, the last all-reduce).

A new block's prefix is the attention's output itself in vLLM (the name is rebound, nothing is copied), so the
baseline leaves ``prefix`` unwritten there: its outputs are not checked.

vLLM's Kimi-K3.1 image runs the same stretch on amd_kernels' fused kernels where they are installed (the all-reduce
inside the attention residual, the router with the experts' sort, the down projection with its quantizer, the
experts on codes, the tail): fewer launches than these stock pieces. AKLR's CI image has no amd_kernels.

The op is validated on idle cards, every card of the group (8 at TP8): the kernel this is timed against needs each
card's every compute unit at once (its ``kernel.py``), and another process's work on a card is in both timings."""

import datetime
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn.functional as F

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.aiter.provider.situv2_a4w4_moe.baseline import Situv2A4w4MoeBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe.baseline import (
    KimiK3LatentMoeTailBaseline,
    _captures_in_vllm_graph_capture,
    _vllm_tp,
)

__all__ = ["KimiK3LayerPostBaseline", "KimiK3LayerPostFp8Baseline"]

_SITU_BETA, _SITU_LINEAR_BETA = 4.0, 25.0
# vLLM's SiTU activations by device: made once, not in a timed call
_SITU: dict = {}
# a rank's wait on the others at the group's store: for its connection, and at each read of a key a peer has yet
# to write (aiter's IPC handles, at the group's set-up and after each graph capture)
_STORE_WAIT = datetime.timedelta(seconds=120)


def _group_store(world):
    """A TCPStore of torch.distributed's default group, whose ranks are processes of one host: rank 0 hosts it on
    a free local port, which the others get over the group and connect to. Every rank calls it at the same point.
    A rank's connection and its reads give up after ``_STORE_WAIT``. The ranks tell each other how theirs went
    before any goes on: where rank 0 could host none or a rank could not connect, every rank raises."""
    rank, store, port, failure = dist.get_rank(), None, [None], None
    try:
        if rank == 0:
            store = dist.TCPStore(
                "127.0.0.1", 0, world, is_master=True, timeout=_STORE_WAIT, wait_for_workers=False
            )
            port = [store.port]
    except Exception as e:  # noqa: BLE001 -- every rank must still reach the collectives
        failure = f"{type(e).__name__}: {e}"
    dist.broadcast_object_list(port, src=0, device="cpu")
    try:
        if rank != 0 and port[0] is not None:
            store = dist.TCPStore("127.0.0.1", port[0], world, is_master=False, timeout=_STORE_WAIT)
    except Exception as e:  # noqa: BLE001 -- as above
        failure = f"{type(e).__name__}: {e}"
    failures = [None] * world
    dist.all_gather_object(failures, failure)
    if any(failures):
        which = "; ".join(f"rank {r}: {why}" for r, why in enumerate(failures) if why)
        raise RuntimeError(f"the group's TCP store could not be set up ({which})")
    return store


def _vllm_situ(device):
    """vLLM's ``SituAndMul`` (gate | up along the last dim -> the gated product)."""
    if device not in _SITU:
        try:
            from vllm.config import VllmConfig, set_current_vllm_config
            from vllm.model_executor.layers.activation import SituAndMul
        except ImportError as e:
            raise NotImplementedError("vLLM's layer needs vLLM") from e
        with set_current_vllm_config(VllmConfig()):
            _SITU[device] = SituAndMul(beta=_SITU_BETA, linear_beta=_SITU_LINEAR_BETA).to(device)
    return _SITU[device]


class KimiK3LayerPostBaseline(DistOpBaseline):
    """vLLM's layer on vLLM's TP group, which ``setup`` makes over the default group's ranks."""

    def setup(self):
        """vLLM's TP group over torch.distributed's default group (``_vllm_tp``), where that has more than one
        rank and vLLM's is not up yet: every rank's, before its first call.

        With VLLM_ROCM_USE_AITER on (the recipe's) vLLM's TP all-reduce is aiter's CustomAllreduce, whose ranks
        trade their IPC handles through the default store, which it takes to be a TCPStore (``IPCBufferPool``;
        vLLM's own group has one, set up from tcp://). Validation's group has a file's. So the group gets a
        TCPStore of its own (``_group_store``), which stands for the default store while vLLM's groups are made:
        aiter keeps the store it found then, for the buffers its graph captures register later, so the store
        lives as long as vLLM's TP group, the process's. Without vLLM the first call declines."""
        world = dist.get_world_size()
        if world == 1:
            return
        try:
            from vllm.distributed import parallel_state as ps
        except ImportError:
            return
        if ps.model_parallel_is_initialized():
            return
        device = torch.device("cuda", torch.cuda.current_device())
        with mock.patch.object(dist.distributed_c10d, "_get_default_store", return_value=_group_store(world)):
            _vllm_tp(world, device)

    def profile(self, fn):
        """DistOpBaseline's, its graphs captured as vLLM captures them (kimi_k3_latent_moe_tail's baseline)."""
        with _captures_in_vllm_graph_capture():
            return super().profile(fn)

    def baseline(
        self,
        *,
        core,
        prefix,
        bank,
        o_weight,
        res_proj_weight,
        res_norm_weight,
        post_norm_weight,
        router_weight,
        correction_bias,
        latent_down_weight,
        shared_gate_up_weight,
        shared_down_weight,
        w1,
        w1_scale,
        w2,
        w2_scale,
        latent_norm_weight,
        latent_up_weight,
        topk=16,
        tp_size=8,
        n_blocks=8,
        new_block=False,
        eps=1e-5,
        out=None,
    ):
        """vLLM's out [n_tokens, model_dim]; prefix is written in place (but a new block's, see the module)."""
        from aklr.plugins.vllm.models.kimi_k3.attn_res._triton import attn_res

        all_reduce, _ = _vllm_tp(tp_size, core.device)
        attention = all_reduce(F.linear(core, o_weight))
        stream, addend = (attention, None) if new_block else (prefix, attention)
        x = attn_res(
            stream, addend, bank, res_norm_weight, res_proj_weight, post_norm_weight, n_blocks, -1, eps, eps
        )
        topk_weights, topk_ids = self._routes(x, router_weight, correction_bias, topk)
        shared = F.linear(_vllm_situ(x.device)(F.linear(x, shared_gate_up_weight)), shared_down_weight)
        routed = Situv2A4w4MoeBaseline().baseline(
            hidden_states=F.linear(x, latent_down_weight),
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            beta=_SITU_BETA,
            linear_beta=_SITU_LINEAR_BETA,
            out_dtype=x.dtype,
        )["out"]
        return KimiK3LatentMoeTailBaseline().baseline(
            routed=routed,
            shared=shared,
            up_weight=latent_up_weight,
            norm_weight=latent_norm_weight,
            tp_size=tp_size,
            eps=eps,
            out=out,
        )

    def _routes(self, x, router_weight, correction_bias, topk):
        """(weights, ids) of each token's topk experts: the gate's float32 logits (vLLM's GateLinear on gfx950) and
        aiter's biased grouped top-k with one group, which renormalizes the picked sigmoid scores. Off a GPU torch's
        own; on one, torch's float32 product where this image's torch.mm takes no out_dtype and torch's top-k where
        it has no aiter, from then on. Any other failure of the two is raised."""
        declined = self.__dict__.setdefault("declined", set())
        weights = torch.empty((x.shape[0], topk), dtype=torch.float32, device=x.device)
        ids = torch.empty((x.shape[0], topk), dtype=torch.int32, device=x.device)
        logits = None
        if x.is_cuda and "mm" not in declined:
            try:
                logits = torch.mm(x, router_weight.T, out_dtype=torch.float32)
            except TypeError:  # a torch whose mm takes no out_dtype
                declined.add("mm")
        if logits is None:
            logits = torch.mm(x.float(), router_weight.float().T)
        if x.is_cuda and "topk" not in declined:
            try:
                from aiter.ops.topk import biased_grouped_topk
            except ImportError:
                declined.add("topk")
            else:
                biased_grouped_topk(logits, correction_bias, weights, ids, 1, 1, True, 1.0)
                return weights, ids
        scores = torch.sigmoid(logits)
        chosen = torch.topk(scores + correction_bias, topk, dim=-1).indices
        picked = scores.gather(-1, chosen)
        return picked / picked.sum(-1, keepdim=True), chosen.to(torch.int32)


# float8_e4m3fn weights dequantized to bf16 by (codes, scales) memory: made once, not in a timed call
_DEQUANTIZED: dict = {}


def _as_bf16(codes, scale):
    key = (codes.data_ptr(), scale.data_ptr(), tuple(codes.shape), codes.device)
    if key not in _DEQUANTIZED:
        _DEQUANTIZED[key] = (codes.float() * scale.float()).to(torch.bfloat16)
    return _DEQUANTIZED[key]


class KimiK3LayerPostFp8Baseline(KimiK3LayerPostBaseline):
    def baseline(self, *, o_weight, o_scale, shared_gate_up_weight, shared_gate_up_scale, **kwargs):
        """vLLM's layer as it runs it, on bf16 weights: the float8_e4m3fn projections' dequantized, rounded to
        bf16 (vLLM's own weights hold no fp8 for them)."""
        return super().baseline(
            o_weight=_as_bf16(o_weight, o_scale),
            shared_gate_up_weight=_as_bf16(shared_gate_up_weight, shared_gate_up_scale),
            **kwargs,
        )
