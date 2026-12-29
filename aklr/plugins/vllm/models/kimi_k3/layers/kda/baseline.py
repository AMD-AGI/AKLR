# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.kimi_k3.layers.kda.reference import split_states


class KimiK3KDACoreBaseline(Baseline):
    """vLLM's f_b_proj and AITER's fused convolution, recurrence and gated norm."""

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
        with _aiter_on():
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
    """vLLM's convolution, recurrence and gated norm, one by one."""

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
        with _aiter_on():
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


class KimiK3KDAPreBaseline(Baseline):
    """vLLM's attn_res, input projection and f_b_proj."""

    def run(
        self,
        prefix: torch.Tensor,
        delta: torch.Tensor,
        blocks: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        input_norm_weight: torch.Tensor,
        in_weight: torch.Tensor,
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
        num_blocks: int,
        write_block: bool,
        eps: float,
    ) -> torch.Tensor:
        weights = (res_norm_weight, res_qk_weight, input_norm_weight)
        residual = (prefix, delta, blocks, weights, num_blocks, write_block, eps)
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

            projected = dispatch_unquantized_gemm()(None, _residual(*residual), in_weight, None)
        held = (
            states,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            state_indices,
            num_accepted_tokens,
            lower_bound,
            norm_eps,
        )
        return _attend(projected, f_b_weight, held)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the two projections."""
        weights = inputs["in_weight"].numel() + inputs["f_b_weight"].numel()
        return {"TFLOPS": 2 * len(inputs["prefix"]) * weights / ms / 1e9}


class KimiK3KDAPreFp8Baseline(Baseline):
    """As KimiK3KDAPreBaseline's, but for the residual's FP8 output and AITER's FP8 projection of it."""

    def run(
        self,
        prefix: torch.Tensor,
        delta: torch.Tensor,
        blocks: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        input_norm_weight: torch.Tensor,
        in_weight: torch.Tensor,
        in_scale: torch.Tensor,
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
        num_blocks: int,
        write_block: bool,
        eps: float,
    ) -> torch.Tensor:
        weights = (res_norm_weight, res_qk_weight, input_norm_weight)
        residual = (prefix, delta, blocks, weights, num_blocks, write_block, eps)
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm._aiter_ops import rocm_aiter_ops

            codes, scale = _residual(*residual, quant_dtype=torch.float8_e4m3fn)
            projected = rocm_aiter_ops.preshuffled_per_token_w8a8_gemm(
                codes, in_weight, scale, in_scale, None, torch.bfloat16
            )
        held = (
            states,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            state_indices,
            num_accepted_tokens,
            lower_bound,
            norm_eps,
        )
        return _attend(projected, f_b_weight, held)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the two projections."""
        weights = inputs["in_weight"].numel() + inputs["f_b_weight"].numel()
        return {"TFLOPS": 2 * len(inputs["prefix"]) * weights / ms / 1e9}


class KimiK3KDAWindowsBaseline(Baseline):
    """vLLM's fused_recurrent_kda, as KimiK3DeltaAttention._forward calls it for a step's drafts."""

    def run(
        self,
        convolved: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        recurrent: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        lower_bound: float,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda

        rows, heads, d = len(g), len(a_log), recurrent.shape[2]
        indices = state_indices.view(len(num_accepted_tokens), -1)
        q, k, v = (x.view(1, rows, heads, d) for x in convolved.split(heads * d, dim=-1))
        out, _ = fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            raw_g=g.view(1, rows, heads, d),
            raw_beta=beta[None],
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            initial_state=recurrent.unflatten(1, (heads, d)),
            cu_seqlens=_starts(rows, len(indices), g.device),
            ssm_state_indices=indices,
            num_accepted_tokens=num_accepted_tokens,
            uniform_sequence_length=indices.shape[1],
        )
        return out.view(rows, heads * d)  # type: ignore[no-any-return]  # vLLM's

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the recurrent states written."""
        return {"GB/s": 4 * len(inputs["g"]) * inputs["recurrent"][0].numel() / ms / 1e6}


class KimiK3KDAPrefillBaseline(Baseline):
    """vLLM's chunk_kda_prefill as KimiK3DeltaAttention._forward calls it."""

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        recurrent: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        starts: torch.Tensor,
        lower_bound: float,
        out: torch.Tensor,
        checkpoint_offsets: torch.Tensor | None = None,
        checkpoint_indices: torch.Tensor | None = None,
    ) -> None:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.models.kimi_k3.amd.ops.kda_prefill import chunk_kda_prefill

            gluon = checkpoint_offsets is None and rocm_aiter_ops.is_kda_gluon_prefill_available()
            chunk_indices, chunk_offsets = _chunks(starts, len(q))
            states = recurrent.unflatten(1, q.shape[1:])
            chunk_kda_prefill(
                q=q[None],
                k=k[None],
                v=v[None],
                raw_g=g[None],
                raw_beta=beta[None],
                A_log=a_log,
                g_bias=dt_bias,
                lower_bound=lower_bound,
                state_cache=states,
                state_indices=state_indices,
                has_initial_state=has_initial_state,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=starts,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                backend="gluon" if gluon else "fused",
                out=out[None],
                checkpoint_state=None if checkpoint_offsets is None else states,
                checkpoint_offsets=checkpoint_offsets,
                checkpoint_state_indices=checkpoint_indices,
            )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """Millions of tokens a second."""
        return {"Mtok/s": len(inputs["q"]) / ms / 1e3}


def _residual(
    prefix: torch.Tensor,
    delta: torch.Tensor,
    blocks: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    num_blocks: int,
    write_block: bool,
    eps: float,
    quant_dtype: torch.dtype | None = None,
) -> Any:
    # on use: AKLR also loads without vLLM
    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

    write_idx = num_blocks if write_block else -1
    return attn_res(prefix, delta, blocks, *weights, num_blocks, write_idx, eps, eps, quant_dtype=quant_dtype)


def _attend(
    projected: torch.Tensor,
    f_b_weight: torch.Tensor,
    held: tuple[Any, ...],
) -> torch.Tensor:
    """The step on the input projection's rows. held are its inputs from states on."""
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

    (projection, d), heads, states = f_b_weight.shape, len(held[2]), held[0]
    # AITER's kernel takes recurrent states a whole number of rows of d float32 apart
    if states.stride(0) % (2 * d) == 0:
        return KimiK3KDACoreBaseline().run(projected, f_b_weight, *held)
    mixed_qkv, output_gate, f_a, beta = projected[:, : 4 * projection + d + heads].split(
        (3 * projection, projection, d, heads), dim=-1
    )
    with _aiter_on():
        g = dispatch_unquantized_gemm()(None, f_a, f_b_weight, None)
    out = torch.empty((len(projected), projection), dtype=projected.dtype, device=projected.device)
    KimiK3KDAVerifyBaseline().run(mixed_qkv, g, beta, output_gate, out, *held)
    return out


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


_chunks_of: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}  # by the requests and the tokens


def _chunks(starts: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """chunk_indices and chunk_offsets, which vLLM makes once a step from starts on the host."""
    # A graph can not read starts: in its capture they are those of the call before it, whose starts are the
    # same.
    # on use: AKLR also loads without vLLM
    from vllm.models.kimi_k3.amd.kda_metadata import prepare_chunk_metadata_device
    from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

    key = (len(starts), rows)
    if not torch.cuda.is_current_stream_capturing():
        _chunks_of[key] = prepare_chunk_metadata_device(starts, starts.cpu(), FLA_CHUNK_SIZE)
    return _chunks_of[key]


@functools.cache
def _gated_norm(d: int, eps: float) -> Any:
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    with torch.device("cuda"), set_current_vllm_config(VllmConfig()):
        return FusedRMSNormGated(d, eps=eps, activation="sigmoid", dtype=torch.bfloat16)


@contextmanager
def _aiter_on() -> Iterator[None]:
    """AITER on in vLLM, as in the servers the operators are for; the environment is put back after."""
    # on use: AKLR also loads without vLLM
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.utils.system_utils import set_env_var

    # vLLM caches what it reads: restore the environment, then refresh the cache
    with ExitStack() as stack:
        stack.callback(rocm_aiter_ops.refresh_env_variables)
        stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
        rocm_aiter_ops.refresh_env_variables()
        yield
