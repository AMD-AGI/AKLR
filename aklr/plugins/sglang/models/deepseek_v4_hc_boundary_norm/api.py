# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang runs a decode boundary as two launches with the statistics between them held in ``HcCoefficients``:
``hc_boundary_fused_deferred`` then ``rmsnorm_with_sinkhorn`` on its y. The op is the pair, so the boundary's
route launches nothing: it returns sglang's outputs unwritten with a ``PendingBoundary`` holding the call, and the
norm's route (``deepseek_v4_hc_sinkhorn``'s, one route a target) runs the op on it with the norm's own arguments.
Anything else that reads the coefficients first (``pre`` / ``post`` / ``comb``, ``materialize``, another norm)
runs sglang's boundary launch on the same buffers first, so it sees what sglang would have produced."""

from __future__ import annotations

import functools

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm.contract import (
    DEEPSEEK_V4_HC_BOUNDARY_NORM_MXFP8,
)
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm.reference import HC_EPS

__all__ = ["deepseek_v4_hc_boundary_norm_mxfp8", "is_pending", "norm_with_pending_boundary"]


@api(DEEPSEEK_V4_HC_BOUNDARY_NORM_MXFP8)
def deepseek_v4_hc_boundary_norm_mxfp8(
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
    residual_out=None,
    y=None,
    pre_out=None,
    post_out=None,
    comb_out=None,
    x_fp8=None,
    x_scale=None,
    norm=None,
): ...


@functools.cache
def _pending_class(coefficients_class):
    """``PendingBoundary``, a ``coefficients_class`` (sglang's ``HcCoefficients``) whose boundary launch has not
    run, made on first use so that sglang is imported only where it runs."""
    from sglang.kernels.ops.layernorm import mhc_boundary_hip as hb

    class PendingBoundary(coefficients_class):
        """A boundary call held until the norm that reads its y: ``residual_out`` and ``y`` are the buffers
        sglang's caller already holds. ``flush`` runs sglang's own boundary launch into them and turns this into
        the coefficients sglang would have returned; the op, when it serves the norm, writes them and pre / post /
        comb instead."""

        def __init__(self, call, residual_out, y):  # no base __init__: there are no partials yet
            self.call = call
            self.residual_out = residual_out
            self.y = y
            self.num_rows = y.shape[0]
            self.materialized = False
            self.pending = True

        def flush(self):
            if not self.pending:
                return
            self.pending = False
            c = self.call
            # sglang's hc_boundary_fused_deferred from its launch on, into the buffers handed out
            part_mix, part_sq = hb._hc_boundary_partials(
                c["x"],
                c["residual"],
                c["post"],
                c["comb"],
                c["pre_prev"],
                c["hc_fn"],
                self.residual_out,
                self.y,
                hc_mult=c["hc_mult"],
            )
            coefficients_class.__init__(
                self,
                part_mix,
                part_sq,
                c["hc_scale"],
                c["hc_base"],
                k=c["hc_mult"] * c["residual"].shape[2],
                rms_eps=c["rms_eps"],
                mix=c["hc_fn"].shape[0],
                hc_mult=c["hc_mult"],
                num_slices=part_sq.shape[0],
                sinkhorn_iters=c["sinkhorn_iters"],
                hc_eps=c["hc_eps"],
            )

        def materialize(self):
            self.flush()
            coefficients_class.materialize(self)

    return PendingBoundary


def is_pending(coefficients) -> bool:
    """Whether ``coefficients`` is a boundary this module's route holds unlaunched."""
    return getattr(coefficients, "pending", False) is True


@sglang_route(
    "sglang.kernels.ops.layernorm.mhc_boundary_hip.hc_boundary_fused_deferred", versions=("0.5.23", "1.0.0")
)
def hc_boundary_fused_deferred(
    x,
    residual,
    post_in,
    comb_in,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    hc_mult,
    sinkhorn_iters,
    rms_eps,
    hc_eps,
):
    """A boundary with a pending post and a collapse, held for the norm on its y (see the module docstring).
    Without either, or off DeepSeek-V4's constants, sglang's own call."""
    import torch
    from sglang.kernels.ops.layernorm.mhc_boundary_hip import HcCoefficients
    from sglang.srt.runtime_context import get_exec

    if (
        x is None
        or pre_prev is None
        or post_in is None
        or comb_in is None
        or get_exec().deterministic.enable_deterministic_inference
        or hc_mult != 4
        or sinkhorn_iters != 20
        or hc_eps != HC_EPS
        or residual.dim() != 3
        or residual.shape[1] != hc_mult
        or residual.shape[0] == 0
        or not residual.is_contiguous()
        or residual.dtype != torch.bfloat16
        or x.shape != (residual.shape[0], residual.shape[2])
        or not x.is_contiguous()
        or hc_fn.dtype != torch.float32
        or not hc_fn.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    m, _, h = residual.shape
    call = {
        "x": x,
        "residual": residual,
        # as sglang's hc_boundary_fused_deferred takes them
        "post": post_in.contiguous().float(),
        "comb": comb_in.contiguous().float(),
        "pre_prev": pre_prev.contiguous(),
        "hc_fn": hc_fn,
        "hc_scale": hc_scale,
        "hc_base": hc_base,
        "hc_mult": hc_mult,
        "sinkhorn_iters": sinkhorn_iters,
        "rms_eps": rms_eps,
        "hc_eps": hc_eps,
    }
    residual_out = torch.empty_like(residual)
    y = torch.empty((m, h), dtype=residual.dtype, device=residual.device)
    return residual_out, y, _pending_class(HcCoefficients)(call, residual_out, y)


def norm_with_pending_boundary(x, weight, eps, coefficients, *, emit_fp8, fake_quant):
    """``rmsnorm_with_sinkhorn``'s result through the op, for a pending boundary whose y is ``x``; ``None`` where
    the op does not run, the boundary then launched by sglang (``flush``) for sglang's norm to follow."""
    import torch
    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import Mxfp8Activation

    c = coefficients
    if (
        emit_fp8
        and fake_quant
        and x.dim() == 2
        and x.is_contiguous()
        and (x.data_ptr(), tuple(x.shape)) == (c.y.data_ptr(), tuple(c.y.shape))
        and weight.dim() == 1
        and weight.dtype == x.dtype
        and weight.is_contiguous()
        and c.call["pre_prev"].dtype == torch.float32
        and c.call["hc_scale"].numel() == 3
    ):
        call, (m, h), dev = c.call, x.shape, x.device
        out = {
            "pre_out": torch.empty((m, 4), dtype=torch.float32, device=dev),
            "post_out": torch.empty((m, 4), dtype=torch.float32, device=dev),
            "comb_out": torch.empty((m, 4, 4), dtype=torch.float32, device=dev),
            "x_fp8": torch.empty((m, h), dtype=torch.float8_e4m3fn, device=dev),
            "x_scale": torch.empty((m, h // 32), dtype=torch.uint8, device=dev),
            "norm": torch.empty((m, h), dtype=x.dtype, device=dev),
        }
        result = deepseek_v4_hc_boundary_norm_mxfp8(
            call["x"],
            call["residual"],
            call["post"],
            call["comb"],
            call["pre_prev"],
            call["hc_fn"],
            call["hc_scale"].float().contiguous(),
            call["hc_base"].float().contiguous(),
            weight,
            call["rms_eps"],
            eps,
            call["sinkhorn_iters"],
            residual_out=c.residual_out,
            y=c.y,
            **out,
        )
        if not isinstance(result, FallbackReason):
            c.pending = False
            c._pre, c._post, c._comb = out["pre_out"], out["post_out"], out["comb_out"]
            c.materialized = True
            return Mxfp8Activation(out["x_fp8"], out["x_scale"]), out["norm"]
    c.flush()
    return None
