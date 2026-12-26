# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.kimi_k3.layers.kda.reference import split_states
from aklr.plugins.vllm.models.kimi_k3.tp_baseline import aiter_on


class KimiK3KDACoreBaseline(Baseline):
    """vLLM's f_b_proj and AITER's fused convolution, recurrence and gated norm, as KimiK3DeltaAttention calls
    them in a step that verifies drafts alone.
    """

    def run(
        self,
        projected: torch.Tensor,
        f_b_weight: torch.Tensor,
        states: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        lower_bound: float,
        norm_eps: float,
    ) -> torch.Tensor:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

            rows, heads, (projection, d) = len(projected), len(a_log), f_b_weight.shape
            mixed_qkv, output_gate, f_a, beta = projected[:, : 4 * projection + d + heads].split(
                (3 * projection, projection, d, heads), dim=-1
            )
            conv_state, recurrent_state = split_states(states, heads)
            g = dispatch_unquantized_gemm()(None, f_a, f_b_weight, None)
            q, k, v = (x.view(1, rows, heads, d) for x in mixed_qkv.split(projection, dim=-1))
            out = torch.empty((rows, projection), dtype=projected.dtype, device=projected.device)
            rocm_aiter_ops.kda_fused_recurrent_spec_decode(
                q=q,
                k=k,
                v=v,
                g=g.view(1, rows, heads, d),
                beta=beta[None],
                A_log=a_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                initial_state=recurrent_state,
                cu_seqlens=_starts(rows, len(num_accepted_tokens), projected.device),
                ssm_state_indices=state_indices.view(len(num_accepted_tokens), -1),
                num_accepted_tokens=num_accepted_tokens,
                conv_state=conv_state.transpose(-1, -2),
                conv_weight=_by_width(conv_weight),
                out_gate=output_gate.view(1, rows, heads, d),
                norm_weight=norm_weight,
                norm_eps=norm_eps,
                out=out.view(1, rows, heads, d),
            )
            return out

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the recurrent states written."""
        return {"GB/s": _state_bytes(inputs) / ms / 1e6}


class KimiK3KDAVerifyBaseline(Baseline):
    """vLLM's convolution, recurrence and gated norm, one by one, as KimiK3DeltaAttention._forward calls them
    in a step that verifies drafts alone where AITER does not take the state pool.
    """

    def run(
        self,
        mixed_qkv: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        states: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        lower_bound: float,
        norm_eps: float,
    ) -> None:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
            from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda

            rows, heads, d = len(mixed_qkv), len(a_log), len(norm_weight)
            conv_state, recurrent_state = split_states(states, heads)
            indices = state_indices.view(len(num_accepted_tokens), -1)
            starts = _starts(rows, len(indices), mixed_qkv.device)
            convolved = causal_conv1d_update(
                mixed_qkv,
                conv_state.transpose(-1, -2),
                conv_weight,
                None,
                activation="silu",
                conv_state_indices=indices[:, 0],
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=starts,
                max_query_len=indices.shape[1],
                validate_data=False,
                out=torch.empty(mixed_qkv.shape, dtype=mixed_qkv.dtype, device=mixed_qkv.device),
            )
            q, k, v = (x.view(1, rows, heads, d) for x in convolved.split(heads * d, dim=-1))
            core = core_attn_out.view(1, rows, heads, d)
            fused_recurrent_kda(
                q=q,
                k=k,
                v=v,
                raw_g=g.view(1, rows, heads, d),
                raw_beta=beta[None],
                A_log=a_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                initial_state=recurrent_state,
                cu_seqlens=starts,
                ssm_state_indices=indices,
                num_accepted_tokens=num_accepted_tokens,
                uniform_sequence_length=indices.shape[1],
                out=core,
            )
            norm = _gated_norm(d, norm_eps)
            norm.weight.data = norm_weight
            core.copy_(norm(core, output_gate.view(rows, heads, d)))

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the recurrent states written."""
        return {"GB/s": _state_bytes(inputs) / ms / 1e6}


def _state_bytes(inputs: dict[str, Any]) -> int:
    d = len(inputs["norm_weight"])
    return 4 * len(inputs["state_indices"]) * len(inputs["a_log"]) * d * d


_by_width_of: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # by address, with the weight that holds it


def _by_width(conv_weight: torch.Tensor) -> torch.Tensor:
    """The weight as vLLM stages it once at loading: (q, k or v; tap; channel)."""
    key = conv_weight.data_ptr()
    if key not in _by_width_of:
        channels, taps = conv_weight.shape
        staged = conv_weight.view(3, channels // 3, taps).transpose(1, 2).contiguous()
        _by_width_of[key] = (conv_weight, staged)
    return _by_width_of[key][1]


@functools.cache
def _starts(rows: int, requests: int, device: torch.device) -> torch.Tensor:
    """spec_query_start_loc, which vLLM makes once a step."""
    return torch.arange(0, rows + 1, rows // requests, dtype=torch.int32, device=device)


@functools.cache
def _gated_norm(d: int, eps: float) -> Any:
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    with torch.device("cuda"), set_current_vllm_config(VllmConfig()):
        return FusedRMSNormGated(d, eps=eps, activation="sigmoid", dtype=torch.bfloat16)
