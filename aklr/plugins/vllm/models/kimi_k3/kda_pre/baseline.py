# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs for a Kimi-K3 KDA layer up to o_proj in a speculative verify step, without its amd_kernels routes
and aiter's fused decode, call for call (``KimiDecoderLayer.forward_attn_residual`` and ``KimiK3DeltaAttention``,
``models/kimi_k3/amd``): the attention side's attention residual (vLLM's ``attn_res`` kernel, which folds the
pending output into the prefix and writes a starting block's row), the in-projection and f_b (a linear's GEMM
each), vLLM's ``causal_conv1d_update`` on the requests' windows, its ``fused_recurrent_kda`` and its gated RMSNorm:
the ops vLLM's own test of the launch compares it to
(``tests/models/kimi_k3/amd_specialized_decode/test_numerics.py``).

vLLM's Kimi-K3.1 image runs the stretch after the in-projection as one amd_kernels launch where that is installed
(``kda_decode_fb_gate_spec``), and aiter's fused spec decode otherwise where aiter has it: fewer launches than
these stock pieces. AKLR's CI image has no amd_kernels.

kimi_k3_kda_pre_fp8's (``KimiK3KdaPreFp8Baseline``): vLLM 0.34.0's fp8_per_channel in-projection on ROCm with
aiter (``Fp8PtpcOnlineLinearMethod``, ``AiterPreshuffledPerTokenFp8ScaledMMLinearKernel``), the attention
residual quantizing its rows for it (``_apply_attn_res`` with ``quant_dtype``) and aiter's
``gemm_a8w8_bpreshuffle`` on them."""

import torch
import torch.nn.functional as F

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.kimi_k3.kda_pre.reference import state_views

__all__ = ["KimiK3KdaPreBaseline"]

# each step's windows' offsets (vLLM's spec_query_start_loc) and vLLM's gated norm, by device and sizes: made once,
# not in a timed call
_OFFSETS: dict = {}
_NORMS: dict = {}


def _gated_norm(dim, eps, device):
    key = (dim, eps, device)
    if key not in _NORMS:
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

        with set_current_vllm_config(VllmConfig()):
            _NORMS[key] = FusedRMSNormGated(dim, eps=eps, activation="sigmoid").to(device)
    return _NORMS[key]


class KimiK3KdaPreBaseline(OpBaseline):
    def projected(self, mixed_rows, in_weight, **_):
        """vLLM's in-projection of the attention residual's rows (``attn_res``'s arguments, ``mixed_rows``)."""
        from aklr.plugins.vllm.models.kimi_k3.attn_res._triton import attn_res

        return F.linear(attn_res(*mixed_rows), in_weight)

    def baseline(
        self,
        *,
        prefix,
        delta,
        bank,
        res_proj_weight,
        res_norm_weight,
        in_norm_weight,
        in_weight,
        fb_weight,
        conv_weight,
        states,
        a_log,
        dt_bias,
        onorm_weight,
        state_indices,
        num_accepted_tokens,
        n_blocks=8,
        write_bank=False,
        storage="row_major",
        eps=1e-5,
        lower_bound=-5.0,
        core=None,
        in_scale=None,
    ):
        """vLLM's core [n_tokens, proj]; the prefix, a starting block's bank row, the convolution's state and the
        tokens' recurrent states are written in place, as in vLLM: its two views of the pool's rows."""
        try:
            from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
            from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda
        except ImportError as e:
            raise NotImplementedError("vLLM's layer needs vLLM") from e
        n_tokens, heads = prefix.shape[0], a_log.shape[0]
        conv_state, state_cache = state_views(states, heads)
        dim = state_cache.shape[-1]
        n_seqs = num_accepted_tokens.shape[0]
        steps, proj = n_tokens // n_seqs, heads * dim
        key = (prefix.device, n_seqs, steps)
        if key not in _OFFSETS:
            _OFFSETS[key] = torch.arange(n_seqs + 1, dtype=torch.int32, device=prefix.device) * steps
        mixed_rows = (
            prefix,
            delta,
            bank,
            res_norm_weight,
            res_proj_weight,
            in_norm_weight,
            n_blocks,
            n_blocks if write_bank else -1,
            eps,
            eps,
        )
        projected = self.projected(mixed_rows, in_weight, in_scale=in_scale)
        mixed, gate, f_a, b = projected.split(
            [3 * proj, proj, dim, in_weight.shape[0] - 4 * proj - dim], dim=-1
        )
        raw_g = F.linear(f_a, fb_weight)
        slots = state_indices.view(n_seqs, steps)
        convolved = causal_conv1d_update(
            mixed.contiguous(),
            # (slots, channels, entries), as vLLM hands its kernels the state
            conv_state.transpose(-1, -2),
            conv_weight,
            None,
            activation="silu",
            conv_state_indices=slots[:, 0].contiguous(),
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=_OFFSETS[key],
            max_query_len=steps,
            validate_data=False,
            out=torch.empty_like(mixed),
        )
        q, k, v = (t.unflatten(-1, (heads, dim)).unsqueeze(0) for t in convolved.split(proj, dim=-1))
        out = torch.empty((1, n_tokens, heads, dim), dtype=prefix.dtype, device=prefix.device)
        fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g.unflatten(-1, (heads, dim)).unsqueeze(0),
            raw_beta=b[:, :heads].unsqueeze(0),
            A_log=a_log,
            dt_bias=dt_bias.flatten(),
            lower_bound=lower_bound,
            initial_state=state_cache.unflatten(1, (heads, dim)),
            cu_seqlens=_OFFSETS[key],
            ssm_state_indices=slots,
            num_accepted_tokens=num_accepted_tokens,
            uniform_sequence_length=steps,
            out=out,
        )
        norm = _gated_norm(dim, eps, prefix.device)
        norm.weight.data = onorm_weight
        normed = norm.forward_cuda(out, gate.unflatten(-1, (heads, dim)).unsqueeze(0))
        result = normed.reshape(n_tokens, proj)
        return {"core": result if core is None else core.copy_(result)}


class KimiK3KdaPreFp8Baseline(KimiK3KdaPreBaseline):
    def projected(self, mixed_rows, in_weight, *, in_scale, **_):
        """vLLM's fp8_per_channel in-projection: the attention residual's rows quantized per token by the residual's
        kernel, then aiter's preshuffled per-token GEMM against the shuffled weight and its row scales."""
        try:
            from aiter import gemm_a8w8_bpreshuffle
        except ImportError as e:
            raise NotImplementedError("vLLM's fp8 in-projection needs aiter") from e
        from aklr.plugins.vllm.models.kimi_k3.attn_res._triton import attn_res

        quantized, scale = attn_res(*mixed_rows, quant_dtype=torch.float8_e4m3fn)
        return gemm_a8w8_bpreshuffle(quantized, in_weight, scale, in_scale, None, torch.bfloat16)
