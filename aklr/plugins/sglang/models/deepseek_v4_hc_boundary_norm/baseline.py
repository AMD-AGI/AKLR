# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = ["HcBoundaryNormBaseline"]


class HcBoundaryNormBaseline(OpBaseline):
    def baseline(
        self,
        *,
        x,
        residual,
        post,
        comb,
        pre_prev,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        rms_eps,
        norm_eps,
        sinkhorn_iters=20,
        **_,
    ):
        """What sglang 0.5.23 and 1.0.0 run on HIP at a decode boundary whose norm feeds MXFP8 operands:
        hc_boundary_fused_deferred (_hc_boundary_partials' launch), then rmsnorm_with_sinkhorn with
        emit_fp8, which hosts the coefficients' reduce + sinkhorn in the norm launch."""
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import (
            hc_boundary_fused_deferred,
            rmsnorm_with_sinkhorn,
        )

        from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm.reference import HC_EPS

        residual_out, y, coefficients = hc_boundary_fused_deferred(
            x,
            residual,
            post,
            comb,
            pre_prev,
            hc_fn,
            hc_scale,
            hc_base,
            residual.shape[1],
            sinkhorn_iters,
            rms_eps,
            HC_EPS,
        )
        quant, norm = rmsnorm_with_sinkhorn(y, norm_weight, norm_eps, coefficients, emit_fp8=True)
        return {
            "residual_out": residual_out,
            "y": y,
            "pre_out": coefficients._pre,
            "post_out": coefficients._post,
            "comb_out": coefficients._comb,
            "x_fp8": quant.q,
            "x_scale": quant.scale,
            "norm": norm,
        }
