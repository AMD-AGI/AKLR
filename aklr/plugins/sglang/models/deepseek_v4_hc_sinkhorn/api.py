# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm.api import is_pending, norm_with_pending_boundary
from aklr.plugins.sglang.models.deepseek_v4_hc_sinkhorn.contract import DEEPSEEK_V4_HC_SINKHORN

__all__ = ["MIN_FUSED_NORM_ROWS", "deepseek_v4_hc_sinkhorn"]

# From this many rows the coefficients go to the op ahead of the norm launch, which then runs the norm alone
# (MI355X, 16384 rows: 136 us against sglang's fused 202 us); below it sglang's one launch hides the reduce
MIN_FUSED_NORM_ROWS = 4096


@api(DEEPSEEK_V4_HC_SINKHORN)
def deepseek_v4_hc_sinkhorn(
    part_mix,
    part_sq,
    hc_scale,
    hc_base,
    rms_eps,
    hc_eps,
    k,
    sinkhorn_iters=20,
    pre=None,
    post=None,
    comb=None,
): ...


def _coefficients(
    part_mix, part_sq, hc_scale, hc_base, pre, post, comb, *, k, rms_eps, hc_mult, sinkhorn_iters, hc_eps
):
    """The op into sglang's pre / post / comb, or why it does not run."""
    from sglang.srt.runtime_context import get_exec

    if (
        # the op sums the slices in an order of its own, the same at every batch size, but not sglang's
        get_exec().deterministic.enable_deterministic_inference
        or hc_mult != 4
        or not (part_mix.is_contiguous() and part_sq.is_contiguous())
        or not (pre.is_contiguous() and post.is_contiguous() and comb.is_contiguous())
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = deepseek_v4_hc_sinkhorn(
        part_mix,
        part_sq,
        hc_scale.float().contiguous(),
        hc_base.float().contiguous(),
        rms_eps,
        hc_eps,
        k,
        sinkhorn_iters,
        pre=pre,
        post=post,
        comb=comb,
    )
    return out if isinstance(out, FallbackReason) else None


@sglang_route(
    "sglang.kernels.ops.layernorm.mhc_boundary_hip.hc_mix_reduce_sinkhorn_vec", versions=("0.5.23", "1.0.0")
)
def _hc_mix_reduce_sinkhorn_vec(
    part_mix,
    part_sq,
    hc_scale,
    hc_base,
    pre,
    post,
    comb,
    *,
    k,
    rms_eps,
    mix,
    hc_mult,
    num_slices,
    sinkhorn_iters,
    hc_eps,
):
    """The coefficients' reduce + sinkhorn launched alone (``HcCoefficients.materialize``)."""
    return _coefficients(
        part_mix,
        part_sq,
        hc_scale,
        hc_base,
        pre,
        post,
        comb,
        k=k,
        rms_eps=rms_eps,
        hc_mult=hc_mult,
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
    )


@sglang_route(
    "sglang.kernels.ops.layernorm.mhc_boundary_hip.rmsnorm_with_sinkhorn",
    versions=("0.5.23", "1.0.0"),
    around=True,
)
def _rmsnorm_with_sinkhorn(orig, x, weight, eps, coefficients, *, emit_fp8=False, fake_quant=True):
    """A boundary ``deepseek_v4_hc_boundary_norm`` holds unlaunched: the boundary and this norm as that one op,
    else sglang's boundary launch first. From ``MIN_FUSED_NORM_ROWS`` rows, the pending coefficients through the op
    first; sglang's launch then finds them materialized and runs the norm alone. Below it, or where the op does not
    run, sglang's fused launch."""
    c = coefficients
    if is_pending(c):
        out = norm_with_pending_boundary(x, weight, eps, c, emit_fp8=emit_fp8, fake_quant=fake_quant)
        if out is not None:
            return out
    if not c.materialized and c.num_rows >= MIN_FUSED_NORM_ROWS:
        reason = _coefficients(
            c.part_mix,
            c.part_sq,
            c.hc_scale,
            c.hc_base,
            c._pre,
            c._post,
            c._comb,
            k=c.k,
            rms_eps=c.rms_eps,
            hc_mult=c.hc_mult,
            sinkhorn_iters=c.sinkhorn_iters,
            hc_eps=c.hc_eps,
        )
        if reason is None:
            c.materialized = True
    return orig(x, weight, eps, coefficients, emit_fp8=emit_fp8, fake_quant=fake_quant)
