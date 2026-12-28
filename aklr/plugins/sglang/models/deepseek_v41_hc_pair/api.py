# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import sys

from aklr.core.runtime.dispatch import DispatcherRegistry, FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v41_hc_pair.contract import (
    DEEPSEEK_V41_HC_PAIR_POST_RMSNORM,
    DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_FP8_GRID,
    DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_MXFP8,
    DEEPSEEK_V41_HC_PAIR_POST_SINKHORN,
    DEEPSEEK_V41_HC_PAIR_RMSNORM,
    DEEPSEEK_V41_HC_PAIR_RMSNORM_FP8_GRID,
    DEEPSEEK_V41_HC_PAIR_RMSNORM_MXFP8,
    DEEPSEEK_V41_HC_PAIR_SINKHORN,
)

__all__ = [
    "PendingBoundary",
    "deepseek_v41_hc_pair_post_rmsnorm",
    "deepseek_v41_hc_pair_post_rmsnorm_fp8_grid",
    "deepseek_v41_hc_pair_post_rmsnorm_mxfp8",
    "deepseek_v41_hc_pair_post_sinkhorn",
    "deepseek_v41_hc_pair_rmsnorm",
    "deepseek_v41_hc_pair_rmsnorm_fp8_grid",
    "deepseek_v41_hc_pair_rmsnorm_mxfp8",
    "deepseek_v41_hc_pair_sinkhorn",
]

_VERSIONS = ("1.0.0",)
_HIP = "sglang.kernels.ops.layernorm.mhc_boundary_hip"


@api(DEEPSEEK_V41_HC_PAIR_SINKHORN)
def deepseek_v41_hc_pair_sinkhorn(
    residual,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    sinkhorn_iters=20,
    rms_eps=1e-6,
    hc_eps=1e-6,
    y=None,
    pre=None,
    post=None,
    comb=None,
): ...


@api(DEEPSEEK_V41_HC_PAIR_POST_SINKHORN)
def deepseek_v41_hc_pair_post_sinkhorn(
    x,
    residual,
    pending_post,
    pending_comb,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    sinkhorn_iters=20,
    rms_eps=1e-6,
    hc_eps=1e-6,
    residual_out=None,
    y=None,
    pre=None,
    post=None,
    comb=None,
): ...


@api(DEEPSEEK_V41_HC_PAIR_RMSNORM)
def deepseek_v41_hc_pair_rmsnorm(
    residual,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    weight,
    sinkhorn_iters=20,
    rms_eps=1e-6,
    hc_eps=1e-6,
    eps=1e-6,
    normed=None,
    pre=None,
    post=None,
    comb=None,
): ...


@api(DEEPSEEK_V41_HC_PAIR_POST_RMSNORM)
def deepseek_v41_hc_pair_post_rmsnorm(
    x,
    residual,
    pending_post,
    pending_comb,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    weight,
    sinkhorn_iters=20,
    rms_eps=1e-6,
    hc_eps=1e-6,
    eps=1e-6,
    residual_out=None,
    normed=None,
    pre=None,
    post=None,
    comb=None,
): ...


@api(DEEPSEEK_V41_HC_PAIR_RMSNORM_FP8_GRID)
def deepseek_v41_hc_pair_rmsnorm_fp8_grid(
    residual,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    weight,
    sinkhorn_iters=20,
    rms_eps=1e-6,
    hc_eps=1e-6,
    eps=1e-6,
    normed=None,
    fake_quantized=None,
    pre=None,
    post=None,
    comb=None,
): ...


@api(DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_FP8_GRID)
def deepseek_v41_hc_pair_post_rmsnorm_fp8_grid(
    x,
    residual,
    pending_post,
    pending_comb,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    weight,
    sinkhorn_iters=20,
    rms_eps=1e-6,
    hc_eps=1e-6,
    eps=1e-6,
    residual_out=None,
    normed=None,
    fake_quantized=None,
    pre=None,
    post=None,
    comb=None,
): ...


@api(DEEPSEEK_V41_HC_PAIR_RMSNORM_MXFP8)
def deepseek_v41_hc_pair_rmsnorm_mxfp8(
    residual,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    weight,
    sinkhorn_iters=20,
    rms_eps=1e-6,
    hc_eps=1e-6,
    eps=1e-6,
    normed=None,
    quantized=None,
    scales=None,
    pre=None,
    post=None,
    comb=None,
): ...


@api(DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_MXFP8)
def deepseek_v41_hc_pair_post_rmsnorm_mxfp8(
    x,
    residual,
    pending_post,
    pending_comb,
    pre_prev,
    hc_fn,
    hc_scale,
    hc_base,
    weight,
    sinkhorn_iters=20,
    rms_eps=1e-6,
    hc_eps=1e-6,
    eps=1e-6,
    residual_out=None,
    normed=None,
    quantized=None,
    scales=None,
    pre=None,
    post=None,
    comb=None,
): ...


# --- the pending boundary -------------------------------------------------------------------------------------

# sglang 1.0.0 (forward_hc_pre_from_prev_fused_boundary) runs each mHC boundary as two launches: the boundary
# (_hc_boundary_partials: the pending post, the collapse y and the split-K partials of the mixing statistics), then
# either the norm of y that hosts the partials' reduce + sinkhorn (rmsnorm_with_sinkhorn, the attention boundary's)
# or that reduce + sinkhorn alone (HcCoefficients.materialize, the FFN boundary's, before the router). Everything
# that reads y, residual_out or the partials goes through one of the two first (deepseek_v4_hip.input_norm,
# deepseek_v4_gfx95_dense's input_norm_fake_quant and post_attention_norm, deepseek_v4_fused_mhc's
# _make_mhc_fusion), so the route below hands sglang its buffers with the boundary not launched yet, and the second
# call runs both as one op. Where the op declines, or something reads the partials first, the boundary launches as
# sglang launches it (its _hc_boundary_partials, AKLR's route on it included), then sglang's second call.

# the attributes of sglang's HcCoefficients that only the boundary's launch makes
_PARTIALS = frozenset({"part_mix", "part_sq", "num_slices"})
_CONTRACTS = {
    False: (
        DEEPSEEK_V41_HC_PAIR_SINKHORN,
        DEEPSEEK_V41_HC_PAIR_RMSNORM,
        DEEPSEEK_V41_HC_PAIR_RMSNORM_FP8_GRID,
        DEEPSEEK_V41_HC_PAIR_RMSNORM_MXFP8,
    ),
    True: (
        DEEPSEEK_V41_HC_PAIR_POST_SINKHORN,
        DEEPSEEK_V41_HC_PAIR_POST_RMSNORM,
        DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_FP8_GRID,
        DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_MXFP8,
    ),
}


def _closed_reason(has_post: bool) -> FallbackReason | None:
    """Why no pair op of this boundary can serve: none has a dispatch table (no kernel loaded, no export); else
    None. Nothing is deferred then, so the boundary costs sglang this lookup alone."""
    registry = DispatcherRegistry.default()
    dispatchers = [registry.dispatcher(contract) for contract in _CONTRACTS[has_post]]
    if any(dispatcher.table is not None for dispatcher in dispatchers):
        return None
    return dispatchers[0].closed_reason


def _op(norm: str | None, has_post: bool):
    """The pair op: the coefficients alone (``norm`` None) or with the norm of ``norm``'s quantization."""
    second = "sinkhorn" if norm is None else "rmsnorm" + ("" if norm == "none" else f"_{norm}")
    return globals()[f"deepseek_v41_hc_pair{'_post' if has_post else ''}_{second}"]


class PendingBoundary:
    """Mixed in ahead of sglang's HcCoefficients: the coefficients of a boundary whose launch is still pending, its
    sglang arguments held (and with them their memory) until the call that reduces its partials, or a read of the
    partials, runs it."""

    def __init__(
        self, boundary: dict, *, hc_scale, hc_base, k, rms_eps, mix, hc_mult, sinkhorn_iters, hc_eps
    ):
        # sglang's HcCoefficients.__init__ but for the partials, which are the boundary launch's (__getattr__)
        import torch

        m, dev = boundary["residual"].shape[0], boundary["residual"].device
        self._boundary = boundary
        self.hc_scale = hc_scale.float().contiguous()
        self.hc_base = hc_base.float().contiguous()
        self.k = k
        self.rms_eps = rms_eps
        self.mix = mix
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.hc_eps = hc_eps
        self.num_rows = m
        self._pre = torch.empty(m, hc_mult, dtype=torch.float32, device=dev)
        self._post = torch.empty(m, hc_mult, dtype=torch.float32, device=dev)
        self._comb = torch.empty(m, hc_mult, hc_mult, dtype=torch.float32, device=dev)
        self.scratch = torch.empty((m, 32), dtype=torch.float32, device=dev)
        self.materialized = False

    def __getattr__(self, name):
        """The partials, read before the second call: the boundary launches as sglang launches it. Read after an op
        reduced them: one empty slice, which nothing reduces again (the coefficients are materialized)."""
        if name not in _PARTIALS:
            raise AttributeError(name)
        if self.__dict__.get("_boundary") is not None:
            self._launch_boundary()
        else:
            import torch

            m, dev = self.num_rows, self._pre.device
            self.part_mix = torch.empty((1, m, self.mix), dtype=torch.float32, device=dev)
            self.part_sq = torch.empty((1, m), dtype=torch.float32, device=dev)
            self.num_slices = 1
        return self.__dict__[name]

    def _launch_boundary(self) -> None:
        """The boundary's launch as sglang's hc_boundary_fused_deferred makes it, into its residual_out and y."""
        b, self._boundary = self._boundary, None
        part_mix, part_sq = sys.modules[_HIP]._hc_boundary_partials(
            b["x"],
            b["residual"],
            b["post_in"],
            b["comb_in"],
            b["pre_prev"],
            b["hc_fn"],
            b["residual_out"],
            b["y"],
            hc_mult=self.hc_mult,
        )
        self.part_mix, self.part_sq, self.num_slices = part_mix, part_sq, part_sq.shape[0]

    def _pair_call(self) -> dict:
        """The pair op's boundary inputs and coefficient outputs (sglang's buffers)."""
        b = self._boundary
        call = dict(
            residual=b["residual"],
            pre_prev=b["pre_prev"],
            hc_fn=b["hc_fn"],
            hc_scale=self.hc_scale,
            hc_base=self.hc_base,
            sinkhorn_iters=self.sinkhorn_iters,
            rms_eps=self.rms_eps,
            hc_eps=self.hc_eps,
            pre=self._pre,
            post=self._post,
            comb=self._comb,
        )
        if b["x"] is not None:
            call.update(
                x=b["x"], pending_post=b["post_in"], pending_comb=b["comb_in"], residual_out=b["residual_out"]
            )
        return call

    def _taken(self) -> None:
        self._boundary = None
        self.materialized = True

    def materialize(self) -> None:
        """The boundary and the coefficients as one op; where it declines, the boundary's launch and then sglang's
        reduce + sinkhorn alone."""
        if self.materialized:
            return
        b = self._boundary
        if b is not None:
            out = _op(None, b["x"] is not None)(**self._pair_call(), y=b["y"])
            if not isinstance(out, FallbackReason):
                self._taken()
                return
            self._launch_boundary()
        super().materialize()

    def aklr_norm_with_boundary(self, x, weight, eps, *, emit_fp8, fake_quant):
        """rmsnorm_with_sinkhorn(x, weight, eps, self, ...) with the boundary in the same op, as sglang's
        (quant, norm); x has to be the boundary's y. Else why not, the boundary launched for sglang's launch."""
        b = self._boundary
        if self.materialized or b is None:
            return FallbackReason.OUT_OF_CONTRACT
        if x is not b["y"]:
            self._launch_boundary()
            return FallbackReason.OUT_OF_CONTRACT
        norm = ("mxfp8" if emit_fp8 else "fp8_grid") if fake_quant else "none"
        has_post = b["x"] is not None
        out = _op(norm, has_post)(**self._pair_call(), weight=weight, eps=eps)
        if isinstance(out, FallbackReason):
            self._launch_boundary()
            return out
        self._taken()
        normed, *quant = out[1:-3] if has_post else out[:-3]
        if not fake_quant:
            return None, normed
        from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import Fp8GridActivation, Mxfp8Activation

        return (Mxfp8Activation(*quant) if emit_fp8 else Fp8GridActivation(*quant)), normed


_PENDING_TYPES: dict[type, type] = {}


def _pending_type(coefficients: type) -> type:
    """PendingBoundary over sglang's HcCoefficients, made once."""
    made = _PENDING_TYPES.get(coefficients)
    if made is None:
        made = _PENDING_TYPES[coefficients] = type(
            "PendingHcCoefficients", (PendingBoundary, coefficients), {"__module__": __name__}
        )
    return made


@sglang_route(f"{_HIP}.hc_boundary_fused_deferred", versions=_VERSIONS)
def _hc_boundary_fused_deferred(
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
    """DeepSeek-V4's mHC boundary with the collapse, handed on pending: sglang's (residual_out, y, coefficients),
    the boundary launched by the call that reduces the partials, in one pair op with it. With no pair op's kernel,
    a boundary without a collapse, and a call sglang's own asserts would refuse, sglang's function runs."""
    has_post = x is not None
    if (reason := _closed_reason(has_post)) is not None:
        return reason
    hip = sys.modules[_HIP]
    import torch
    from sglang.srt.runtime_context import get_exec

    if (
        not hip._is_hip
        # the ops sum in an order of their own, not sglang's
        or get_exec().deterministic.enable_deterministic_inference
        or pre_prev is None
        or hc_mult != 4
        or residual.dim() != 3
        or residual.shape[0] == 0
        or residual.shape[1] != hc_mult
        or not residual.is_contiguous()
        or residual.shape[2] % 64
        or hc_fn.dtype != torch.float32
        or tuple(hc_fn.shape) != ((2 + hc_mult) * hc_mult, hc_mult * residual.shape[2])
        or hc_fn.stride(1) != 1
    ):
        return FallbackReason.OUT_OF_CONTRACT
    m, _, h = residual.shape
    if has_post and (post_in is None or comb_in is None or x.shape != (m, h) or not x.is_contiguous()):
        return FallbackReason.OUT_OF_CONTRACT
    if has_post:
        post_in = post_in.contiguous().float()
        comb_in = comb_in.contiguous().float()
        residual_out = torch.empty_like(residual)
    else:
        residual_out = None
    y = torch.empty((m, h), dtype=residual.dtype, device=residual.device)
    boundary = dict(
        x=x,
        residual=residual,
        post_in=post_in,
        comb_in=comb_in,
        pre_prev=pre_prev.contiguous(),
        hc_fn=hc_fn,
        residual_out=residual_out,
        y=y,
    )
    coefficients = _pending_type(hip.HcCoefficients)(
        boundary,
        hc_scale=hc_scale,
        hc_base=hc_base,
        k=hc_mult * h,
        rms_eps=rms_eps,
        mix=hc_fn.shape[0],
        hc_mult=hc_mult,
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
    )
    return residual_out, y, coefficients
