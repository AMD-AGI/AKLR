# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v41.contract import (
    DEEPSEEK_V41_HC_BOUNDARY,
    DEEPSEEK_V41_HC_BOUNDARY_POST,
    DEEPSEEK_V41_HC_SINKHORN,
    DEEPSEEK_V41_WO_A_MXFP8,
)

__all__ = [
    "MIN_FUSED_NORM_ROWS",
    "deepseek_v41_hc_boundary",
    "deepseek_v41_hc_boundary_post",
    "deepseek_v41_hc_sinkhorn",
    "deepseek_v41_wo_a_mxfp8",
    "slice_width",
]


@api(DEEPSEEK_V41_HC_BOUNDARY)
def deepseek_v41_hc_boundary(residual, pre_prev, hc_fn, y=None, part_mix=None, part_sq=None): ...


@api(DEEPSEEK_V41_HC_BOUNDARY_POST)
def deepseek_v41_hc_boundary_post(
    x, residual, post, comb, pre_prev, hc_fn, residual_out=None, y=None, part_mix=None, part_sq=None
): ...


@api(DEEPSEEK_V41_HC_SINKHORN)
def deepseek_v41_hc_sinkhorn(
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


@api(DEEPSEEK_V41_WO_A_MXFP8)
def deepseek_v41_wo_a_mxfp8(o, wo_a, quantized=None, scales=None, *, storage="row_major"): ...


# --- mHC boundary ---------------------------------------------------------------------------------------------

# Columns of every copy one program owns, by row count. sglang slices 64 and reads the count back
# from part_sq.shape[0], so the slicing is AKLR's to choose -- but the norm launch that follows
# reduces every slice, so what has to be minimised is the pair, not the boundary. Measured on MI355X
# (work_tp4/pair_{nopost,post}.log, the pair against sglang's own pair):
#
#   rows            6      12      48     192     384
#   32 columns   1.14x   1.14x   1.04x   0.96x   1.02x
#   64 columns   1.08x   1.09x   1.09x   1.12x   1.04x
#   128 columns  0.89x   0.89x   0.90x   1.01x   1.15x
#
# (with a pending post; without one the same widths win, at 1.07x / 1.07x / 1.00x.) Tuning the
# boundary alone picks 16 columns everywhere and loses the step: it is 1.3-1.6x on its own and up to
# 0.89x on the pair.
#
# 128 columns is not used although the table shows it ahead at 384 rows: that is the one row count
# it was measured at, and a concurrency-32 verify batch runs from 6 to 384 rows. With a tier for it,
# the online point lost 0.4% of throughput while its ITL kept the 2.4% the decode gained; on its own
# the boundary is 0.92-1.00x at 448-512 rows. 64 columns is ahead at every row count measured.
_SLICE_WIDTHS = ((24, 32), (1 << 30, 64))


def slice_width(n_rows: int) -> int:
    """The hidden columns one program owns at this row count."""
    return next(width for limit, width in _SLICE_WIDTHS if n_rows <= limit)


@sglang_route(
    "sglang.kernels.ops.layernorm.mhc_boundary_hip._hc_boundary_partials", versions=("0.5.23", "1.0.0")
)
def _hc_boundary_partials(
    x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, *, hc_mult, prefill=None
):
    """DeepSeek-V4's mHC boundary, with the previous pre's collapse, as one op call into sglang's residual_out and
    y; the partials are sliced by ``slice_width``, which the norm launch that reduces them reads back from their
    shape. The boundary without a collapse, and the prefill regime a caller forces, stay on sglang.

    From 1024 rows sglang runs a gfx950 prefill kernel instead of its Triton one; the op takes those rows too where
    its schemas measured ahead of that kernel (the baseline is sglang's own regime choice)."""
    import torch
    from sglang.srt.runtime_context import get_exec

    m, _, h = residual.shape
    has_post = x is not None
    if (
        prefill
        # slice_width turns on the row count, and the norm that reduces the partials reads their
        # shape: the same request in another batch would reduce over another grouping
        or get_exec().deterministic.enable_deterministic_inference
        or pre_prev is None
        or y is None
        or m == 0
        or h % slice_width(m)
        or not residual.is_contiguous()
        or (has_post and not x.is_contiguous())
    ):
        return FallbackReason.OUT_OF_CONTRACT
    slices, mix = h // slice_width(m), hc_fn.shape[0]
    part_mix = torch.empty((slices, m, mix), dtype=torch.float32, device=residual.device)
    part_sq = torch.empty((slices, m), dtype=torch.float32, device=residual.device)
    if has_post:
        out = deepseek_v41_hc_boundary_post(
            x, residual, post_in, comb_in, pre_prev, hc_fn, residual_out, y, part_mix, part_sq
        )
    else:
        out = deepseek_v41_hc_boundary(residual, pre_prev, hc_fn, y, part_mix, part_sq)
    if isinstance(out, FallbackReason):
        return out
    return out[-2], out[-1]


# --- mHC coefficients -----------------------------------------------------------------------------------------

# From this many rows the coefficients go to the op ahead of the norm launch, which then runs the norm alone
# (MI355X, 16384 rows: 136 us against sglang's fused 202 us); below it sglang's one launch hides the reduce
MIN_FUSED_NORM_ROWS = 4096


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
    out = deepseek_v41_hc_sinkhorn(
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
    """From ``MIN_FUSED_NORM_ROWS`` rows, the pending coefficients through the op first; sglang's launch then finds
    them materialized and runs the norm alone. Below it, or where the op does not run, sglang's fused launch."""
    c = coefficients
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


# --- wo_a -----------------------------------------------------------------------------------------------------


def _row_stride_specialized(o):
    # Triton compiles the kernel per class of the row stride, a multiple of 16 or not; one class keeps a graph
    # capture on the binary its warm-up compiled
    return o.stride(0) % 16 == 0


@sglang_route(
    "sglang.srt.models.deepseek_common.amd.deepseek_v4_hip.wo_a_fp8_grid_matmul", versions=("0.5.23", "1.0.0")
)
def _wo_a_fp8_grid_matmul(o, wo_a, fp8_grid, emit_fp8=False):
    """V4.1's wo_a on gfx950 when wo_b takes MXFP8 activations, returned as sglang's Mxfp8Activation;
    the bf16 and fp8-grid outputs, a row stride off a multiple of 16, a process without sglang's fork of the
    GEMM, and batch-invariant or deterministic inference (the op's K split depends on the row count) stay on
    sglang."""
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense as dense
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_hip import wo_a_split_k_allowed

    if (
        fp8_grid
        or not emit_fp8
        or not wo_a_split_k_allowed()
        or not _row_stride_specialized(o)
        or dense._wo_a_fp8_grid_gemm is None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = deepseek_v41_wo_a_mxfp8(o, wo_a, storage="strided_rows")
    if isinstance(out, FallbackReason):
        return out
    quantized, scales = out
    return dense.Mxfp8Activation(quantized, scales)


# sglang's verify regime ends here: its small-batch and bf16-bmm paths serve 2-384 rows (MI355X, TP4, weight out of
# the caches: the op's one launch 5.8 against 8.8 us at 6 rows, 19.1 against 20.5 us at 288)
_TP4_VERIFY_MAX_ROWS = 384


@sglang_route("sglang.srt.models.deepseek_v4._apply_wo_a_bf16_matmul", versions=("0.5.23", "1.0.0"))
def _apply_wo_a_bf16_matmul(
    o,
    wo_a,
    is_decode,
    is_target_verify=False,
    fuse_mxfp8_quant=False,
    is_prefill=False,
    fast_path=False,
    fp8_grid=False,
    emit_fp8=False,
):
    """V4.1's verify rows at TP4 (two groups a rank), where sglang runs its two-launch small-batch GEMM or a bf16
    bmm and wo_b quantizes the result in a launch of its own: the op's one launch hands wo_b its MXFP8 operand,
    as sglang's Mxfp8Activation. Other row counts, outputs and setups (batch-invariant or deterministic
    inference: the op's K split depends on the row count) stay on sglang."""
    import torch
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense as dense
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_hip import wo_a_split_k_allowed

    if (
        not (fast_path and is_target_verify and emit_fp8)
        or fp8_grid
        or fuse_mxfp8_quant
        or not 2 <= o.shape[0] <= _TP4_VERIFY_MAX_ROWS
        or o.shape[1:] != (2, 4096)
        or tuple(wo_a.shape) != (2, 1024, 4096)
        or o.dtype != torch.bfloat16
        or wo_a.dtype != torch.bfloat16
        or o.stride(2) != 1
        or o.stride(1) != 4096
        or not _row_stride_specialized(o)
        or not wo_a.is_contiguous()
        or not wo_a_split_k_allowed()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = deepseek_v41_wo_a_mxfp8(o, wo_a, storage="strided_rows")
    if isinstance(out, FallbackReason):
        return out
    quantized, scales = out
    return dense.Mxfp8Activation(quantized, scales)
