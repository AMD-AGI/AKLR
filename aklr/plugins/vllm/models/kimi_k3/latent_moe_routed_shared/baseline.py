# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Kimi-K3.1 image runs for these outputs past amd_kernels' 192 rows: ``KimiMoE.forward``'s stock path
(``models/kimi_k3/amd/linear.py``, ``ROCmLatentMoERunner._fused_forward``), each call as that path makes it.

The routed half, in its order:

- the gate as a bf16 x bf16 -> float32 GEMM: torch.mm with a float32 output (``GateLinear.forward`` on gfx950,
  whose own fp32 kernel stops at 32 rows);
- the latent down projection as aiter's tuned GEMM (``KimiRoutedInputLinear`` below its 8192 sharded rows is
  ``ReplicatedLinear``, whose ``rocm_unquantized_gemm`` on gfx950 is ``tgemm.mm``);
- aiter's biased grouped top-k with one group (``GroupedTopKRouter`` through ``rocm_aiter_grouped_topk``);
- aiter's fused MoE on the bf16 projection, in the environment vLLM's Kimi-K3 recipe runs it with
  (VLLM_ROCM_USE_AITER_MOE_SITUV2=1, which vLLM turns into AITER_SITUV2_A4W4=1; AITER_FLYDSL_STAGE2_FP8=1): aiter
  sorts the routes and rounds the rows to MXFP4 itself, inside its call and nowhere beside it.

Then the shared experts as vLLM's ``KimiMLP`` runs them, three launches: the gate | up projection (a GEMM), vLLM's
SiTU of the two halves (its ``SituAndMul``) and the down projection (a GEMM); they are
``kimi_k3_latent_moe_front_shared``'s baseline's.

That is the layer's chain on one stream, the routed half's four calls and the shared experts' three launches one
after the other: what the op stands for. As served, vLLM starts the three shared launches on a stream of their own
once the projection is done and joins them behind the experts; a timing of one stream cannot hold that, so the
op's speedup against this chain is not the served step's (a served step's profile shows the pair of streams).

Without vLLM (AKLR's own tests on a CPU) the activation is the reference's formula in float32 on the bf16 halves,
rounded to bf16: one more torch step. The routed half needs aiter and a GPU."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.baseline import _on_gpu, _torch_situ, _vllm_situ

__all__ = ["KimiK3LatentMoeRoutedSharedBaseline", "shared_experts"]

_ENV = {"AITER_SITUV2_A4W4": "1", "AITER_SITUV2_A8W4": "0", "AITER_FLYDSL_STAGE2_FP8": "1"}


def shared_experts(x, shared_gate_up_weight, shared_down_weight):
    """vLLM's ``KimiMLP`` on the rank's two weights: a new tensor [rows, hidden]. On a GPU its three launches (two
    GEMMs around vLLM's SiTU); on a CPU float32 copies, each step rounded once."""
    if _on_gpu(x):
        hidden = _vllm_situ(x.device)(F.linear(x, shared_gate_up_weight))
        return F.linear(hidden, shared_down_weight)
    hidden = _torch_situ(F.linear(x.float(), shared_gate_up_weight.float()).to(x.dtype))
    return F.linear(hidden.float(), shared_down_weight.float()).to(x.dtype)


class KimiK3LatentMoeRoutedSharedBaseline(OpBaseline):
    def baseline(
        self,
        *,
        x,
        gate_weight,
        correction_bias,
        down_weight,
        shared_gate_up_weight,
        shared_down_weight,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        beta,
        linear_beta,
        routed_scaling_factor=1.0,
        out_dtype=None,
        out=None,
        shared=None,
    ):
        """The top-k into the caller's tensors and aiter's own ``out``, then vLLM's shared experts on the same rows:
        a new ``shared`` tensor, whatever ``shared`` is."""
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from aiter.ops.topk import biased_grouped_topk
        from aiter.tuned_gemm import tgemm

        logits = torch.mm(x, gate_weight.T, out_dtype=torch.float32)
        latent = tgemm.mm(x, down_weight, None)
        biased_grouped_topk(
            logits, correction_bias, topk_weights, topk_ids, 1, 1, True, float(routed_scaling_factor)
        )
        saved = {var: os.environ.get(var) for var in _ENV}
        os.environ.update(_ENV)
        try:
            routed = fused_moe(
                latent,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation=ActivationType.Situv2,
                quant_type=QuantType.per_1x32,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                dtype=torch.bfloat16 if out_dtype is None else out_dtype,
                beta=beta,
                linear_beta=linear_beta,
                gate_mode="separated",
            )
        finally:
            for var, value in saved.items():
                if value is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = value
        return {
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "out": routed,
            "shared": shared_experts(x, shared_gate_up_weight, shared_down_weight),
        }
