# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import Performance


class Qwen38GdnVerifyBaseline(Baseline):
    """What sglang's Qwen3_5GatedDeltaNet.forward runs in a target verify of a Qwen3.8-Flash-Next server on an
    AMD GPU: Quark's two input projections, each quantizing the rows itself (sglang packs them into one for
    Qwen3.5 alone), the split, GDNAttnBackend.forward_extend's convolution and its _replayssm_target_verify,
    the gated norm and the output projection. The functions are called as those methods call them, not a layer
    built: sglang builds one from a server's settings. SGLANG_USE_AITER is to be set, as sglang's ROCm image
    sets it.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        qkvz_weight: torch.Tensor,
        qkvz_scale: torch.Tensor,
        ba_weight: torch.Tensor,
        ba_scale: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        out_weight: torch.Tensor,
        out_scale: torch.Tensor,
        conv_state: torch.Tensor,
        delta_state: torch.Tensor,
        conv_window: torch.Tensor,
        ring_d: torch.Tensor,
        ring_d_low: torch.Tensor,
        ring_k: torch.Tensor,
        ring_k_low: torch.Tensor,
        ring_g: torch.Tensor,
        write_pos: torch.Tensor,
        cache_base: torch.Tensor,
        cache_indices: torch.Tensor,
        replay_indices: torch.Tensor,
        window_indices: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import gdn_replayssm_spec_decode
        from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
            fused_qkvzba_split_reshape_cat_contiguous,
        )
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

        channels, history = conv_state.shape[1:]
        v_heads, value_dim, key_dim = delta_state.shape[1:]
        k_heads, ring_len = ring_k.shape[1:3]
        rows, requests = hidden_states.shape[0], cache_indices.shape[0]
        steps = rows // requests
        mixed, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(
            _fp8_linear(hidden_states, qkvz_weight, qkvz_scale),
            _fp8_linear(hidden_states, ba_weight, ba_scale),
            k_heads,
            v_heads,
            key_dim,
            value_dim,
        )
        stride = conv_window.shape[2]
        mixed = causal_conv1d_update(
            mixed.view(requests, steps, -1).transpose(1, 2),
            conv_state,
            conv_weight,
            None,
            "silu",
            conv_state_indices=cache_indices,
            intermediate_conv_window=conv_window.as_strided(
                (conv_window.shape[0], steps, channels, history), (channels * stride, 1, stride, 1)
            ),
            intermediate_state_indices=window_indices,
        )
        q, k, v = (
            mixed.transpose(1, 2)
            .view(rows, -1)
            .split([k_heads * key_dim, k_heads * key_dim, v_heads * value_dim], dim=-1)
        )
        core = q.new_empty(rows, v_heads, value_dim)
        gdn_replayssm_spec_decode(
            q=q.reshape(rows, k_heads, key_dim),
            k=k.reshape(rows, k_heads, key_dim),
            v=v.reshape(rows, v_heads, value_dim),
            a=a,
            b=b,
            A_log=a_log,
            dt_bias=dt_bias,
            checkpoint_state=delta_state,
            d_cache=ring_d,
            k_cache=ring_k,
            g_cache=ring_g,
            rawv_cache=ring_d_low,
            rawk_cache=ring_k_low,
            beta_cache=None,
            out=core,
            query_start_loc=_request_starts(rows, steps, q.device),
            ssm_state_indices=cache_indices,
            replay_indices=replay_indices,
            write_pos=write_pos,
            cache_base=cache_base,
            is_flush=_none_to_flush(write_pos.shape[0], q.device),
            max_cache_len=ring_len,
            max_spec_len=steps,
            scale=key_dim**-0.5,
            use_qk_l2norm_in_kernel=True,
            null_block_id=-1,
            launch_mode="verify",
        )
        return _gated_norm_and_out_proj(
            core, z.reshape(-1, value_dim), norm_weight, eps, out_weight, out_scale
        )


class Qwen38GdnPrefillBaseline(Baseline):
    """What sglang's Qwen3_5GatedDeltaNet.forward runs in a prefill of a Qwen3.8-Flash-Next server on an AMD
    GPU: Quark's two input projections, each quantizing the rows itself, GDNAttnBackend.forward_extend (the
    convolution, the gates, FLA's chunked delta rule and, where there are snapshots, the writes of
    _track_mamba_state_extend), the gated norm and the output projection. As Qwen38GdnVerifyBaseline's, the
    functions are called as those methods call them.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        qkvz_weight: torch.Tensor,
        qkvz_scale: torch.Tensor,
        ba_weight: torch.Tensor,
        ba_scale: torch.Tensor,
        conv_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        out_weight: torch.Tensor,
        out_scale: torch.Tensor,
        conv_state: torch.Tensor,
        delta_state: torch.Tensor,
        cache_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        has_prefix: torch.Tensor,
        eps: float,
        snapshot_slots: torch.Tensor | None = None,
        snapshot_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
        from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
        from sglang.kernels.ops.attention.triton_gdn_fused_proj import qwen3_5_gdn_prefill_projection_views
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

        channels, history = conv_state.shape[1:]
        v_heads, value_dim, key_dim = delta_state.shape[1:]
        k_heads = (channels - v_heads * value_dim) // (2 * key_dim)
        rows = hidden_states.shape[0]
        lengths, tracked = _host_plan(cu_seqlens, cache_indices, history, snapshot_slots, snapshot_tokens)
        mixed, z, b, a = qwen3_5_gdn_prefill_projection_views(
            _fp8_linear(hidden_states, qkvz_weight, qkvz_scale),
            _fp8_linear(hidden_states, ba_weight, ba_scale),
            k_heads,
            v_heads,
            key_dim,
            value_dim,
        )
        if tracked is not None:
            conv_state[tracked.slots] = mixed[tracked.conv_rows].transpose(1, 2)
        mixed = causal_conv1d_fn(
            mixed.transpose(0, 1),
            conv_weight,
            None,
            activation="silu",
            conv_states=conv_state,
            has_initial_state=has_prefix,
            cache_indices=cache_indices,
            query_start_loc=cu_seqlens,
            seq_lens_cpu=lengths,
        ).transpose(0, 1)[:rows]
        # wider than MAX_FUSED_QKV_SPLIT_DIM: views, which the delta rule copies
        q, k, v = mixed.split([k_heads * key_dim, k_heads * key_dim, v_heads * value_dim], dim=-1)
        g, beta = fused_gdn_gating(a_log, a, b, dt_bias)
        core, _, chunk_states = chunk_gated_delta_rule(
            q=q.view(1, rows, k_heads, key_dim),
            k=k.view(1, rows, k_heads, key_dim),
            v=v.view(1, rows, v_heads, value_dim),
            g=g,
            beta=beta,
            initial_state=delta_state,
            cu_seqlens=cu_seqlens,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            initial_state_indices=cache_indices,
            inplace_update=True,
        )
        if tracked is not None and tracked.chunk_slots.numel() > 0:
            delta_state[tracked.chunk_slots] = chunk_states.squeeze(0)[tracked.chunks]
        if tracked is not None and tracked.final_slots.numel() > 0:
            delta_state[tracked.final_slots] = delta_state[tracked.final_sources]
        # in a breakable CUDA graph, as served: from the backend's tensor to the graph's
        output = torch.empty_like(core)
        output.copy_(core)
        return _gated_norm_and_out_proj(output.squeeze(0), z, norm_weight, eps, out_weight, out_scale)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, but that every call has the same tensors of the sequences: sglang reads them on the
        host once a step, which every layer then goes by, and a CUDA graph is captured of no read.
        """
        step = {
            name: inputs[name]
            for name in ("cu_seqlens", "cache_indices", "snapshot_slots", "snapshot_tokens")
        }
        return super().profile(lambda **its: fn(**(its | step)), inputs)


@dataclass(frozen=True, kw_only=True)
class _Tracked:
    """What a step's snapshots are written from, as sglang's forward metadata has it."""

    slots: torch.Tensor  # each snapshot's
    conv_rows: torch.Tensor  # the rows whose projections are its convolution state [snapshots, history]
    chunk_slots: torch.Tensor  # those within a sequence
    chunks: torch.Tensor  # the chunks of 64 tokens before which their states are
    final_slots: torch.Tensor  # those at a sequence's end
    final_sources: torch.Tensor  # the sequences' slots


@functools.lru_cache(maxsize=4)  # by the tensors themselves, as sglang's tensor_cache
def _host_plan(
    cu_seqlens: torch.Tensor,
    cache_indices: torch.Tensor,
    history: int,
    snapshot_slots: torch.Tensor | None,
    snapshot_tokens: torch.Tensor | None,
) -> tuple[list[int], _Tracked | None]:
    """The sequences' lengths, and what the snapshots are written from: read on the host once a step."""
    starts = cu_seqlens.tolist()
    lengths = [end - start for start, end in itertools.pairwise(starts)]
    if snapshot_slots is None or snapshot_tokens is None or not bool((snapshot_tokens >= 0).any()):
        return lengths, None
    first_chunks = list(itertools.accumulate(((length + 63) // 64 for length in lengths), initial=0))
    slots, conv_rows, within, final = [], [], [], []
    for index, (slot, tokens) in enumerate(
        zip(snapshot_slots.tolist(), snapshot_tokens.tolist(), strict=True)
    ):
        if tokens < 0:
            continue
        slots.append(slot)
        conv_rows.append([starts[index] + tokens - history + tap for tap in range(history)])
        if tokens < lengths[index]:
            within.append((slot, first_chunks[index] + tokens // 64))
        else:
            final.append((slot, int(cache_indices[index])))

    def on_gpu(values: list[Any], width: int) -> list[torch.Tensor]:
        made = torch.tensor(values, dtype=torch.int64, device=cu_seqlens.device).view(-1, width)
        return list(made.unbind(1))

    chunk_slots, chunks = on_gpu(within, 2)
    final_slots, final_sources = on_gpu(final, 2)
    return lengths, _Tracked(
        slots=on_gpu(slots, 1)[0],
        conv_rows=torch.tensor(conv_rows, device=cu_seqlens.device),
        chunk_slots=chunk_slots,
        chunks=chunks,
        final_slots=final_slots,
        final_sources=final_sources,
    )


@functools.cache
def _request_starts(rows: int, steps: int, device: torch.device) -> torch.Tensor:
    """Where each request's rows start, then rows: made once a step by sglang, once here."""
    return torch.arange(0, rows + 1, steps, dtype=torch.int32, device=device)


@functools.cache
def _none_to_flush(rows: int, device: torch.device) -> torch.Tensor:
    """replayssm_is_flush in a verify: the commit before it has folded every ring that was to flush."""
    return torch.zeros(rows, dtype=torch.int8, device=device)


def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """QuarkW8A8Fp8.apply_weights of a per-channel weight with an input scale a token."""
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    return apply_fp8_linear(x, weight.t(), scale, use_per_token_if_dynamic=True)


def _gated_norm_and_out_proj(
    core: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_weight: torch.Tensor,
    out_scale: torch.Tensor,
) -> torch.Tensor:
    """The end of the forward: RMSNormGated, then out_proj."""
    from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd

    normed = _layer_norm_fwd(
        core.reshape(-1, core.shape[-1]), norm_weight, None, eps, z=z, is_rms_norm=True, activation="sigmoid"
    )[0]
    return _fp8_linear(normed.reshape(core.shape[0], -1), out_weight, out_scale)
