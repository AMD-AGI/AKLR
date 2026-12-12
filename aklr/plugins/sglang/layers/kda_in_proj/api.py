# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.k3_fp8_linear.api import MX_MAX_ROWS, in_projection, mx_in_projection
from aklr.plugins.sglang.layers.kda_in_proj.contract import KIMI_K3_KDA_IN_PROJ, KIMI_K3_KDA_IN_PROJ_FA
from aklr.plugins.sglang.layers.kda_triton.api import gated_verify_takes_f_a

__all__ = ["kimi_k3_kda_in_proj", "kimi_k3_kda_in_proj_fa"]

_MODULE = "sglang.srt.models.kimi_k3"


@api(KIMI_K3_KDA_IN_PROJ)
def kimi_k3_kda_in_proj(x, w_qkvg, w_bfa, w_fb, qkvg=None, bfa=None, forget_gate=None): ...


@api(KIMI_K3_KDA_IN_PROJ_FA)
def kimi_k3_kda_in_proj_fa(x, w_qkvg, w_bfa, qkvg=None, bfa=None): ...


# Served in CUDA graph capture and eagerly alike: a capture records only a Point an eager call warmed.
@sglang_route(f"{_MODULE}.KimiK3DeltaAttention.forward_qkvbfg_fused", versions=("0.5.23", "1.0.0"))
def _forward_qkvbfg_fused(self, hidden_states, defer_f_b=False):
    """forward_qkvbfg_fused's last branch (the full-rank gate with [f_a | b] merged, the merged in-projection
    off, no side stream) as one op: the [q, k, v, g] projection, the [f_a | b] projection and f_b; then sglang's
    splits of the two projections, as views. sglang 1.0.0's merged in-projection (_merged_f_a) stays sglang's
    GEMM, f_b left to the gated verify where it takes f_a."""
    if getattr(self, "_qkvgbfa_sizes", None) is not None:
        return _merged_f_a(self, hidden_states, defer_f_b)
    if _falls_back(self, hidden_states, defer_f_b):
        return FallbackReason.OUT_OF_CONTRACT
    n_fa, n_b = self._bfa_fa_size, self._bfa_b_size
    if gated_verify_takes_f_a(self):
        # the verify applies f_b (kimi_k3_sgl_kda_verify_gated): f_a goes on as the forget gate
        out = kimi_k3_kda_in_proj_fa(x=hidden_states, w_qkvg=self.fused_qkvg_proj.weight, w_bfa=self._bfa_w)
        if not isinstance(out, FallbackReason):
            qkvg, bfa = out
            f_a = bfa[..., :n_fa]
            gated_verify_takes_f_a(self, f_a)
            qkv, g_proj_states = torch.split(qkvg, self.split_sizes, dim=-1)
            return qkv, bfa[..., n_fa : n_fa + n_b], f_a, g_proj_states
    out = kimi_k3_kda_in_proj(
        x=hidden_states, w_qkvg=self.fused_qkvg_proj.weight, w_bfa=self._bfa_w, w_fb=self._bfa_f_b_w
    )
    if isinstance(out, FallbackReason):
        return out
    qkvg, bfa, forget_gate = out
    qkv, g_proj_states = torch.split(qkvg, self.split_sizes, dim=-1)
    return qkv, bfa[..., n_fa : n_fa + n_b], forget_gate, g_proj_states


def _merged_f_a(self, hidden_states, defer_f_b):
    """sglang 1.0.0's merged in-projection (one GEMM for [q, k, v, g | f_a | b] up to its token limit) as sglang
    runs it with f_b deferred, where the gated verify takes the layer's f_a: f_a goes on as the forget gate. The
    GEMM reads the weight's fp8 copy where kimi_k3_fp8_linear serves the rows. Past the limit, the merged GEMM from
    the weight's MXFP8 copy where kimi_k3_mxfp8_linear serves the rows (``_past_the_limit``). Any other call is
    sglang's branch as it is."""
    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if rows > self._qkvgbfa_bs_limit:
        return _past_the_limit(self, hidden_states, defer_f_b, rows)
    if defer_f_b or not 0 < rows <= self._qkvgbfa_bs_limit or not gated_verify_takes_f_a(self):
        return FallbackReason.OUT_OF_CONTRACT
    fused_states = in_projection(self, hidden_states)
    if fused_states is None:
        fused_states = self.fused_qkvg_proj.quant_method.apply(self._qkvgbfa_layer, hidden_states, None)
    qkv, g_proj_states, f_a, beta, _pad = torch.split(fused_states, self._qkvgbfa_sizes, dim=-1)
    gated_verify_takes_f_a(self, f_a)
    return qkv, beta, f_a, g_proj_states


def _past_the_limit(self, hidden_states, defer_f_b, rows):
    """The in-projection past sglang's merged token limit, where sglang runs [q, k, v, g] and [f_a | b] as two GEMMs:
    up to MX_MAX_ROWS rows the merged GEMM from the weight's MXFP8 copy, split as sglang splits the merged one; f_a
    goes on as the forget gate where f_b is deferred or the gated verify takes it, else f_b as sglang's merged
    branch applies it on gfx950 (AITER's tuned GEMM on f_a in place)."""
    fused_states = mx_in_projection(self, hidden_states) if rows <= MX_MAX_ROWS else None
    if fused_states is None:
        return FallbackReason.OUT_OF_CONTRACT
    qkv, g_proj_states, f_a, beta, _pad = torch.split(fused_states, self._qkvgbfa_sizes, dim=-1)
    if defer_f_b:
        return qkv, beta, f_a, g_proj_states
    if gated_verify_takes_f_a(self):
        gated_verify_takes_f_a(self, f_a)
        return qkv, beta, f_a, g_proj_states
    from sglang.srt.models.kimi_k3_amd.kimi_k3_hip import kda_f_b_gemm_hip

    return qkv, beta, kda_f_b_gemm_hip(f_a, self._bfa_f_b_w), g_proj_states


def _falls_back(self, hidden_states, defer_f_b) -> bool:
    """Whether the call takes another branch of forward_qkvbfg_fused (sglang 0.5.23 and 1.0.0): the low-rank gate, no
    merged [f_a | b] weight, the merged in-projection below its token limit, the [f_a | b] side stream during a
    graph capture, or a decode that defers f_b to the fused KDA kernel; whether the projections are not the
    plain bf16 linears the op takes (a quantized method, a bias, a padded [f_a | b]); or whether the server runs
    batch-invariant or deterministic inference, which the op's K split, chosen by the row count, would break."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.runtime_context import get_exec

    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    proj = getattr(self, "fused_qkvg_proj", None)
    return (
        is_batch_invariant_mode_enabled()
        or get_exec().deterministic.enable_deterministic_inference
        or defer_f_b
        or not self.use_full_rank_gate
        or getattr(self, "_bfa_w", None) is None
        or getattr(self, "_qkvgbfa_sizes", None) is not None
        or (self._bfa_alt_stream is not None and get_is_capture_mode() and 0 < rows <= self._bfa_bs_limit)
        or proj is None
        or type(proj.quant_method) is not UnquantizedLinearMethod
        or getattr(proj, "bias", None) is not None
        or rows == 0
        or not hidden_states.is_contiguous()
        or self._bfa_fa_size != self._bfa_f_b_w.shape[1]
    )
