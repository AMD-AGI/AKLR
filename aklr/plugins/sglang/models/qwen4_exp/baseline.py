# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs for a Qwen3.8 QSA layer's prologue on HIP: forward_prepare_fused_gate's fused Gemma QK
norm and gate split, the rotary module's Triton mRoPE with three position rows (MRotaryEmbedding.forward_triton)
or its torch RoPE with one (forward_native, the MTP draft layer's), and, for the KV-store op, the MHA pool's
set_kv_buffer as QwenSparseAttnBackend's write through the pool's layer router calls it: without scales, K and V
cast to the pool's dtype and stored by sglang's store kernel. And the PLE layer's prefill tail as sglang 1.0.0's Qwen4ExpPLELayer runs it on HIP, where its packed
Triton path is gated to CUDA: _short_conv's padded torch path, then forward's residual add and mask."""

from types import SimpleNamespace

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.models.qwen4_exp.reference import MROPE_SECTION, ROTARY_DIM

__all__ = ["PleShortConvBaseline", "QsaPrologueBaseline", "QsaPrologueKvStoreBaseline"]


def _prepare(
    projected_query_gate, projected_key, q_norm_weight, k_norm_weight, positions, cos_sin_cache, eps
):
    """The rotated query and key rows, as sglang hands them to the attention."""
    from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.models.utils import fused_qk_gemma_rmsnorm_with_gate

    rows, heads, _ = projected_query_gate.shape
    head_dim = projected_key.shape[2]
    query, key, _ = fused_qk_gemma_rmsnorm_with_gate(
        projected_query_gate.flatten(1),
        projected_key.flatten(1),
        q_norm_weight,
        k_norm_weight,
        eps,
        head_dim,
        heads,
    )
    query, key = query.view(rows, -1), key.view(rows, -1)
    if positions.shape[0] == 3:
        triton_mrope_fused(
            query,
            key,
            cos_sin_cache,
            positions,
            list(MROPE_SECTION),
            head_dim,
            ROTARY_DIM,
            True,
            False,
            True,
            None,
        )
    else:
        rope = SimpleNamespace(
            cos_sin_cache=cos_sin_cache,
            mrope_section=list(MROPE_SECTION),
            mrope_interleaved=True,
            head_size=head_dim,
            rotary_dim=ROTARY_DIM,
            is_neox_style=True,
        )
        query, key = MRotaryEmbedding.forward_native(rope, positions[0], query, key)
    return query, key


class QsaPrologueBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_query_gate,
        projected_key,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        eps=1e-6,
        input_storage="row_major",
        rotated_query=None,
        rotated_key=None,
    ):
        """_prepare: the rotated Q and K sglang hands to RadixAttention."""
        query_rows, key_rows = _prepare(
            projected_query_gate, projected_key, q_norm_weight, k_norm_weight, positions, cos_sin_cache, eps
        )
        return {"rotated_query": query_rows, "rotated_key": key_rows}


class QsaPrologueKvStoreBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_query_gate,
        projected_key,
        projected_value,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        cache_locations,
        key_cache,
        value_cache,
        eps=1e-6,
        input_storage="row_major",
        rotated_query=None,
    ):
        """_prepare, then the MHA pool's set_kv_buffer without scales (the layer router's write): the rotated Q,
        and both pools as the call leaves them."""
        from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_impl

        rows, kv_heads, head_dim = projected_key.shape
        query_rows, key_rows = _prepare(
            projected_query_gate, projected_key, q_norm_weight, k_norm_weight, positions, cos_sin_cache, eps
        )
        key_rows = key_rows.view(rows, kv_heads, head_dim)
        value_rows = projected_value
        store_dtype = key_cache.dtype
        if key_rows.dtype != key_cache.dtype:
            key_rows, value_rows = key_rows.to(key_cache.dtype), value_rows.to(key_cache.dtype)
            # sglang's pools store FP8 as bytes
            store_dtype = torch.uint8
            key_rows, value_rows = key_rows.view(store_dtype), value_rows.view(store_dtype)
        _set_kv_buffer_impl(
            key_rows,
            value_rows,
            key_cache.view(store_dtype),
            value_cache.view(store_dtype),
            cache_locations,
            row_dim=kv_heads * head_dim,
            store_dtype=store_dtype,
            device_module=torch.cuda,
            size_limit=key_cache.shape[0],
            v_row_dim=kv_heads * head_dim,
        )
        return {"rotated_query": query_rows, "key_cache": key_cache, "value_cache": value_cache}


class PleShortConvBaseline(OpBaseline):
    def baseline(
        self,
        *,
        x,
        residual,
        weight,
        conv_state,
        state_indices,
        query_start_loc,
        track_indices,
        track_offsets,
        state_storage="row_major",
        out=None,
    ):
        """sglang's ops in sglang's order: the states gathered and cast to x's dtype, the rows scattered into a
        zero-padded (sequences, longest, channels) copy, concatenated after the states, F.conv1d with groups =
        channels, the states at each sequence's end and at its tracked boundary gathered and written back, the rows'
        outputs gathered, SiLU, the residual added and rows past the sequences zeroed; conv_state is written in
        place, as in sglang. Three things the call does not carry are rebuilt here and timed with it: each row's
        sequence and offset (one searchsorted, as _prepare_ple_batch builds them before the layer), the longest
        sequence (bounded as below), and whether tracking is on (the tracking gather always runs, writing the
        untracked sequences' rows to slot 0, as sglang does for masked rows when tracking is on)."""
        import torch.nn.functional as F

        channels, state_len = x.shape[1], conv_state.shape[2]
        dilation = state_len // (weight.shape[2] - 1)
        starts = query_start_loc.long()
        lengths = starts[1:] - starts[:-1]
        positions = torch.arange(x.shape[0], device=x.device)
        req_indices = (torch.searchsorted(starts, positions, right=True) - 1).clamp(0, lengths.shape[0] - 1)
        token_offsets = positions - starts.index_select(0, req_indices)
        valid_tokens = token_offsets < lengths.index_select(0, req_indices)
        # sglang pads to the longest sequence, which it reads from extend_seq_lens_cpu on the host; the call holds
        # no host copy, so the bound every sequence keeps under (exact for one sequence) stands in for it
        row_width = x.shape[0] - lengths.shape[0] + 1

        state = conv_state.index_select(0, state_indices).to(dtype=x.dtype)
        padded_seq = x.new_zeros((lengths.shape[0], row_width, channels))
        padded_seq[req_indices, token_offsets] = x
        conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
        conv_output = F.conv1d(
            conv_input, weight.to(dtype=x.dtype), bias=None, dilation=dilation, groups=channels
        ).transpose(1, 2)
        state_cols = torch.arange(state_len, device=x.device, dtype=torch.long)

        def gather_at(offsets):
            return conv_input.gather(
                2, (offsets.unsqueeze(1) + state_cols.unsqueeze(0)).unsqueeze(1).expand(-1, channels, -1)
            )

        conv_state[state_indices] = gather_at(lengths).to(dtype=conv_state.dtype)
        conv_state[track_indices] = gather_at(track_offsets).to(dtype=conv_state.dtype)
        conv_output = F.silu(conv_output[req_indices, token_offsets])
        output = residual + conv_output
        output = torch.where(valid_tokens.unsqueeze(-1), output, torch.zeros_like(output))
        return {"out": output, "conv_state": conv_state}
