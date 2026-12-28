# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = ["OProjBaseline"]


def _held(tensor, name, make):
    """``make(tensor)``, made once per tensor, as sglang holds it across calls."""
    held = getattr(tensor, name, None)
    if held is None:
        held = make(tensor)
        setattr(tensor, name, held)
    return held


class OProjBaseline(OpBaseline):
    def baseline(self, *, x, positions, cos, sin, w_a, w_a_scale, w_b, w_b_scale, **_):
        """What sglang 1.0.0 runs on gfx950 for this part, through sglang's functions: MQALayer._project_wo_a's fused
        branch, apply_wo_a_fp8_mxscale_fused_invrope (aiter's inverse_rope_group_quant on the attention output, then
        _wo_a_bmm: aiter's batched_gemm_a8w8_mxscale_bpreshuffle for the 32 x 32-block weight), then _project_wo_b's
        wo_b through fp8_hip.apply_dense's aiter route, aiter_mxfp8_blockscaled_linear on the flattened bf16 rows
        (sglang's mxfp8_operand quantization, then aiter's gemm_a8w8_blockscale). sglang shuffles a 32 x 32-block wo_a
        weight at load: a row-major one is shuffled here once, as sglang holds it."""
        import torch
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import aiter_mxfp8_blockscaled_linear
        from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
            apply_wo_a_fp8_mxscale_fused_invrope,
        )

        if not getattr(w_a, "is_shuffled", False):
            from aiter.ops.shuffle import shuffle_weight

            w_a = _held(w_a, "_aklr_sglang_shuffled", lambda t: shuffle_weight(t, layout=(16, 16)))
        # aiter's inverse_rope_group_quant aborts the process on a non-contiguous o (and cos / sin); sglang hands it
        # the attention kernel's contiguous [rows, heads, 512] output, as the contract's inputs are
        z = apply_wo_a_fp8_mxscale_fused_invrope(
            x.contiguous(),
            positions,
            cos.contiguous(),
            sin.contiguous(),
            w_a.shape[0],
            w_a,
            w_a_scale.view(torch.uint8),
        )
        out = aiter_mxfp8_blockscaled_linear(
            z.flatten(1),
            w_b,
            w_b_scale.view(torch.uint8),
            weight_preshuffled=getattr(w_b, "is_shuffled", False),
        )
        return {"out": out}
