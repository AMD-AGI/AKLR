# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.kda_in_proj.contract import KIMI_K3_KDA_IN_PROJ, KIMI_K3_KDA_IN_PROJ_FA
from aklr.plugins.sglang.layers.kda_triton.api import gated_verify_takes_f_a

__all__ = ["kimi_k3_kda_in_proj", "kimi_k3_kda_in_proj_fa"]

_MODULE = "sglang.srt.models.kimi_k3"


def exact_inference() -> bool:
    """Whether the server runs batch-invariant or deterministic inference, whose results must not follow the row
    count: the routes here then hand every call back."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_exec

    return is_batch_invariant_mode_enabled() or get_exec().deterministic.enable_deterministic_inference


@api(KIMI_K3_KDA_IN_PROJ)
def kimi_k3_kda_in_proj(x, w_qkvg, w_bfa, w_fb, qkvg=None, bfa=None, forget_gate=None): ...


@api(KIMI_K3_KDA_IN_PROJ_FA)
def kimi_k3_kda_in_proj_fa(x, w_qkvg, w_bfa, qkvg=None, bfa=None): ...


# Served in CUDA graph capture and eagerly alike: a capture records only a Point an eager call warmed.
@sglang_route(f"{_MODULE}.KimiK3DeltaAttention.forward_qkvbfg_fused", versions=("0.5.23", "1.0.0"))
def _forward_qkvbfg_fused(self, hidden_states, defer_f_b=False):
    """forward_qkvbfg_fused's last branch (the full-rank gate with [f_a | b] merged, the merged in-projection
    off or past its token limit, no side stream) as one op: the [q, k, v, g] projection, the [f_a | b] projection
    and f_b; then sglang's splits of the two projections, as views. sglang 1.0.0's merged in-projection
    (_merged_f_a) stays sglang's GEMM up to that limit, f_b left to the gated verify where it takes f_a. A server
    running batch-invariant or deterministic inference keeps every branch."""
    if exact_inference():
        return FallbackReason.OUT_OF_CONTRACT
    is_merged = getattr(self, "_qkvgbfa_sizes", None) is not None
    if is_merged and not (hidden_states.dim() == 2 and hidden_states.shape[0] > self._qkvgbfa_bs_limit):
        return _merged_f_a(self, hidden_states, defer_f_b)
    if _falls_back(self, hidden_states, defer_f_b):
        return FallbackReason.OUT_OF_CONTRACT
    n_fa, n_b = self._bfa_fa_size, self._bfa_b_size
    # past a merged layer's limit sglang's verify would run f_b on another kernel than this branch's: no hand-off
    if not is_merged and gated_verify_takes_f_a(self):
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
    runs it with f_b deferred, where the gated verify takes the layer's f_a: f_a goes on as the forget gate. The GEMM
    is sglang's own, on its bf16 weight. Any other call (f_b deferred, no gated verify) is sglang's branch as it
    is."""
    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    if defer_f_b or not 0 < rows <= self._qkvgbfa_bs_limit or not gated_verify_takes_f_a(self):
        return FallbackReason.OUT_OF_CONTRACT
    fused_states = self.fused_qkvg_proj.quant_method.apply(self._qkvgbfa_layer, hidden_states, None)
    qkv, g_proj_states, f_a, beta, _pad = torch.split(fused_states, self._qkvgbfa_sizes, dim=-1)
    gated_verify_takes_f_a(self, f_a)
    return qkv, beta, f_a, g_proj_states


def _falls_back(self, hidden_states, defer_f_b) -> bool:
    """Whether the call takes another branch of forward_qkvbfg_fused (sglang 0.5.23 and 1.0.0): the low-rank gate, no
    merged [f_a | b] weight, the [f_a | b] side stream during a graph capture, or a decode that defers f_b to the
    fused KDA kernel; whether the projections are not the plain bf16 linears the op takes (a quantized method, a
    bias, a padded [f_a | b]). The merged in-projection's own token limit is the caller's."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.model_executor.runner import get_is_capture_mode

    rows = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    proj = getattr(self, "fused_qkvg_proj", None)
    return (
        defer_f_b
        or not self.use_full_rank_gate
        or getattr(self, "_bfa_w", None) is None
        or (self._bfa_alt_stream is not None and get_is_capture_mode() and 0 < rows <= self._bfa_bs_limit)
        or proj is None
        or type(proj.quant_method) is not UnquantizedLinearMethod
        or getattr(proj, "bias", None) is not None
        or rows == 0
        or not hidden_states.is_contiguous()
        or self._bfa_fa_size != self._bfa_f_b_w.shape[1]
    )
