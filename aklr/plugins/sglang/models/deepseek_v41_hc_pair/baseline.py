# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.models.deepseek_v41_hc_pair.reference import QUANTS

__all__ = ["HcPairBaseline"]


class HcPairBaseline(OpBaseline):
    def __init__(self, norm: str | None) -> None:
        """``norm``: None for the coefficients alone, else the norm's quantization (one of ``QUANTS``)."""
        assert norm is None or norm in QUANTS, norm
        self.norm = norm

    def baseline(
        self, *, residual, pre_prev, hc_fn, hc_scale, hc_base, rms_eps=1e-6, hc_eps=1e-6, sinkhorn_iters=20,
        x=None, pending_post=None, pending_comb=None, weight=None, eps=1e-6, **_,
    ):  # fmt: skip
        """What sglang 1.0.0 runs on HIP for a boundary and the call that reduces its partials, through its own
        functions (forward_hc_pre_from_prev_fused_boundary): hc_boundary_fused_deferred, the boundary's launch
        (_hc_boundary_partials, which picks its regime by the row count) with the coefficients left pending; then
        either their reduce + sinkhorn alone (HcCoefficients.materialize, hc_mix_reduce_sinkhorn_vec: the FFN
        boundary's before the router) or the norm launch that hosts them (rmsnorm_with_sinkhorn on the collapse,
        as deepseek_v4_gfx95_dense's input_norm_fake_quant and post_attention_norm call it)."""
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import (
            hc_boundary_fused_deferred,
            rmsnorm_with_sinkhorn,
        )

        residual_out, y, coefficients = hc_boundary_fused_deferred(
            x,
            residual,
            pending_post,
            pending_comb,
            pre_prev,
            hc_fn,
            hc_scale,
            hc_base,
            residual.shape[1],
            sinkhorn_iters,
            rms_eps,
            hc_eps,
        )
        out = {} if x is None else {"residual_out": residual_out}
        if self.norm is None:
            coefficients.materialize()
            out["y"] = y
        else:
            quant, out["normed"] = rmsnorm_with_sinkhorn(
                y,
                weight,
                eps,
                coefficients,
                emit_fp8=self.norm == "mxfp8",
                fake_quant=self.norm != "none",
            )
            if self.norm == "mxfp8":
                out["quantized"], out["scales"] = quant.q, quant.scale
            elif self.norm == "fp8_grid":
                out["fake_quantized"] = quant.x
        return out | {"pre": coefficients._pre, "post": coefficients._post, "comb": coefficients._comb}
