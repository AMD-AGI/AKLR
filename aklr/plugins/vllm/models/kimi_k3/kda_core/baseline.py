# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.34.0 runs for the stretch in a pure verify step (``kda.py``'s aiter branch), call for call: f_b_proj
through vLLM's unquantized GEMM dispatch on the strided f_a columns (on gfx950 a Triton GEMM on the view up to about
64 rows, a copy of f_a and aiter's GEMM above), then aiter's fused convolution, gated delta rule and gated norm
(``rocm_aiter_ops.kda_fused_recurrent_spec_decode``) on the operands as kda.py hands them over: [1, n, heads, 128]
views of the in-projection's rows, the convolution state transposed to (slot, channel, input) and the convolution
weight width-major, as vLLM stages it at load time (here once per weight, not in a timed call)."""

import weakref
from types import SimpleNamespace

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.kimi_k3.kda_pre.reference import HEAD_DIM, state_views

__all__ = ["KimiK3KdaCoreBaseline"]

_TAPS = 4
# the width-major convolution weight by the weight tensor's id, with a weak reference to the tensor it was made from
# (an id or an address is reused once a weight is freed, with other values), and each window's offsets (vLLM's
# spec_query_start_loc) by (device, requests, window): made once, not in a timed call
_CONV_WEIGHTS: dict = {}
_OFFSETS: dict = {}


class KimiK3KdaCoreBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected,
        fb_weight,
        conv_weight,
        states,
        a_log,
        dt_bias,
        onorm_weight,
        state_indices,
        num_accepted_tokens,
        storage="row_major",
        eps=1e-5,
        lower_bound=-5.0,
        core=None,
    ):
        """vLLM's core [n_tokens, proj]; the convolution's state and the tokens' recurrent states are written in
        place, as in vLLM: its two views of the pool's rows."""
        try:
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
        except ImportError as e:
            raise NotImplementedError("vLLM's stretch needs vLLM") from e

        n_tokens, heads = projected.shape[0], a_log.shape[0]
        dim, width = HEAD_DIM, heads * HEAD_DIM
        conv_state, state_cache = state_views(states, heads)
        n_seqs = num_accepted_tokens.shape[0]
        steps = n_tokens // n_seqs
        device = projected.device
        held = _CONV_WEIGHTS.get(id(conv_weight))
        if held is None or held[0]() is not conv_weight:
            held = _CONV_WEIGHTS[id(conv_weight)] = (
                weakref.ref(conv_weight),
                conv_weight.view(3, width, _TAPS).transpose(1, 2).contiguous(),
            )
        staged = held[1]
        offsets_key = (device, n_seqs, steps)
        if offsets_key not in _OFFSETS:
            _OFFSETS[offsets_key] = torch.arange(n_seqs + 1, dtype=torch.int32, device=device) * steps
        if core is None:
            core = torch.empty((n_tokens, width), dtype=projected.dtype, device=device)
        # f_b_proj (ColumnParallelLinear, unquantized) as its quant method calls it, on the strided f_a columns
        f_a = projected[:, 4 * width : 4 * width + dim]
        raw_g = dispatch_unquantized_gemm()(SimpleNamespace(weight=fb_weight), f_a, fb_weight, None)
        q, k, v = (
            projected[None, :, i * width : (i + 1) * width].unflatten(-1, (heads, dim)) for i in range(3)
        )
        rocm_aiter_ops.kda_fused_recurrent_spec_decode(
            q=q,
            k=k,
            v=v,
            g=raw_g.view(1, n_tokens, heads, dim),
            beta=projected[None, :, 4 * width + dim : 4 * width + dim + heads],
            A_log=a_log,
            dt_bias=dt_bias.flatten(),
            lower_bound=lower_bound,
            initial_state=state_cache.unflatten(1, (heads, dim)),
            cu_seqlens=_OFFSETS[offsets_key],
            ssm_state_indices=state_indices.view(n_seqs, steps),
            num_accepted_tokens=num_accepted_tokens,
            conv_state=conv_state.transpose(1, 2),
            conv_weight=staged,
            out_gate=projected[None, :, 3 * width : 4 * width].unflatten(-1, (heads, dim)),
            norm_weight=onorm_weight,
            norm_eps=eps,
            out=core.view(1, n_tokens, heads, dim),
        )
        return {"core": core}
