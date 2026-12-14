# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.qwen4_exp.contract import PLE_SHORT_CONV, QSA_PROLOGUE, QSA_PROLOGUE_KV_STORE
from aklr.plugins.sglang.models.qwen4_exp.reference import MROPE_SECTION, ROTARY_DIM

__all__ = ["ple_short_conv", "qsa_prologue", "qsa_prologue_kv_store"]


@api(QSA_PROLOGUE)
def qsa_prologue(
    projected_query_gate,
    projected_key,
    q_norm_weight,
    k_norm_weight,
    positions,
    cos_sin_cache,
    eps=1e-6,
    input_storage="row_major",
): ...


@api(QSA_PROLOGUE_KV_STORE)
def qsa_prologue_kv_store(
    projected_query_gate,
    projected_key,
    q_norm_weight,
    k_norm_weight,
    positions,
    cos_sin_cache,
    projected_value,
    cache_locations,
    key_cache,
    value_cache,
    eps=1e-6,
    input_storage="row_major",
): ...


@api(PLE_SHORT_CONV)
def ple_short_conv(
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
): ...


@sglang_route("sglang.srt.models.qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention", versions=("1.0.0",))
def _qsa_self_attention(self, positions, hidden_states, forward_batch):
    """A QSA layer's self_attention with its prologue as one op call: sglang's qkv_proj, the prologue op (with the
    K/V pool write on the decode graphs' paths, where the attention then skips its own write), sglang's indexer,
    attention, gate and o_proj, in sglang's order; where o_proj takes Quark's per-token FP8 pair, the gate kernel
    hands it that pair (sglang's fused_sigmoid_mul with quant) instead of BF16 rows o_proj quantizes again."""
    from sglang.srt.models import qwen3_5
    from sglang.srt.models import qwen4_exp as model

    if not getattr(self, "is_qsa", False) or not self.attn_output_gate or _falls_back(self, forward_batch):
        return FallbackReason.OUT_OF_CONTRACT
    if qwen3_5._use_aiter and isinstance(hidden_states, tuple):
        hidden_states = qwen3_5._select_fused_ar_input_for_linear(hidden_states, self.qkv_proj)
    hidden = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
    rows = hidden.shape[0]
    rotary_positions = positions if positions.dim() == 2 else positions.unsqueeze(0)
    arguments = {
        "q_norm_weight": self.q_norm.weight,
        "k_norm_weight": self.k_norm.weight,
        "positions": rotary_positions,
        "cos_sin_cache": self.rotary_emb.cos_sin_cache,
        "eps": self.q_norm.variance_epsilon,
        # per-head views of qkv_proj's rows
        "input_storage": "strided_rows",
    }
    pool_write = _pool_write(self, forward_batch, rows)
    op = qsa_prologue if pool_write is None else qsa_prologue_kv_store
    if pool_write is not None:
        arguments |= pool_write
    width = 2 * self.q_size + 2 * self.kv_size
    stand_in = torch.empty((rows, width), dtype=self.q_norm.weight.dtype, device=hidden.device)
    reason = op.fallback_reason(**_views(self, stand_in, pool_write is not None), **arguments)
    del stand_in
    if reason is not None:
        return reason

    overlap_indexer = (
        self.alt_stream is not None
        and model.get_is_capture_mode()
        # Graph breaks must stay off the decode overlap stream.
        and not model.is_in_breakable_cuda_graph()
        and rows < model._QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
    )
    if overlap_indexer:
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)

    qkv, _ = self.qkv_proj(hidden_states)
    width_q = 2 * self.q_size
    result = op(**_views(self, qkv, pool_write is not None), **arguments)
    if isinstance(result, FallbackReason):
        # declined after the projection (a call the stand-in did not show): sglang's prologue on this projection
        q, k, v, gate = _sglang_prepare(self, positions, qkv)
        pool_write = None
    else:
        if pool_write is None:
            q, k = result
            v = qkv[:, width_q + self.kv_size :]
        else:
            q, k, v = result, None, None
        gate = qkv[:, :width_q].view(rows, self.num_heads, 2 * self.head_dim)[:, :, self.head_dim :]

    attention_kwargs = {}
    if overlap_indexer:
        with torch.cuda.stream(self.alt_stream):
            topk_indices = self._compute_qsa_topk_indices(hidden_states, positions, forward_batch)
        current_stream.wait_stream(self.alt_stream)
        topk_indices.record_stream(current_stream)
        attention_kwargs["topk_indices"] = topk_indices
    else:
        attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
            hidden_states, positions, forward_batch
        )

    attn_output = self.attn(q, k, v, forward_batch, save_kv_cache=pool_write is None, **attention_kwargs)
    if _takes_fp8_pair(self.o_proj) and attn_output.dim() == 2:
        values, scales = model.fused_sigmoid_mul(attn_output, gate, quant=True)
        output, _ = self.o_proj((values, scales))
        return output
    attn_output = model.fused_sigmoid_mul(attn_output, gate, inplace=True)
    output, _ = self.o_proj(attn_output)
    return output


def _views(layer, qkv, with_values):
    """qkv_proj's rows per head, as the ops take them: each query head's query and gate, the keys, the values."""
    rows, width_q = qkv.shape[0], 2 * layer.q_size
    views = {
        "projected_query_gate": qkv[:, :width_q].view(rows, layer.num_heads, 2 * layer.head_dim),
        "projected_key": qkv[:, width_q : width_q + layer.kv_size].view(rows, -1, layer.head_dim),
    }
    if with_values:
        views["projected_value"] = qkv[:, width_q + layer.kv_size :].view(rows, -1, layer.head_dim)
    return views


def _sglang_prepare(layer, positions, qkv):
    """forward_prepare_fused_gate after its qkv_proj: sglang's QK norm, gate split and rotary embedding."""
    from sglang.srt.models.utils import fused_qk_gemma_rmsnorm_with_gate

    rows = qkv.shape[0]
    q_gate, k, v = qkv.split([layer.q_size * 2, layer.kv_size, layer.kv_size], dim=-1)
    q, k, gate = fused_qk_gemma_rmsnorm_with_gate(
        q_gate,
        k,
        layer.q_norm.weight.data,
        layer.k_norm.weight.data,
        layer.q_norm.variance_epsilon,
        layer.head_dim,
        layer.num_heads,
    )
    q, k = layer.rotary_emb(positions, q.view(rows, -1), k.view(rows, -1))
    return q, k, v, gate.view(rows, -1)


def _falls_back(layer, forward_batch) -> bool:
    """Whether sglang computes other than the op: off HIP, LoRA, sequence or context parallelism over the rows; a
    rotary embedding other than interleaved NeoX mRoPE on the op's sections over 64 channels; Q and K norms other
    than Gemma RMSNorms at one epsilon; heads of other widths."""
    from sglang.srt.layers.layernorm import GemmaRMSNorm
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.models import qwen4_exp as model
    from sglang.srt.runtime_context import get_forward, get_lora

    rope, attn = layer.rotary_emb, layer.attn
    return (
        torch.version.hip is None
        or get_lora().enable_lora
        or get_forward().sp_active
        or model._shards_rows_over_cp(forward_batch)
        or type(rope) is not MRotaryEmbedding
        or rope._force_native
        or not rope.is_neox_style
        or not rope.mrope_interleaved
        or rope.mrope_interleaved_glm
        or tuple(rope.mrope_section or ()) != MROPE_SECTION
        or rope.rotary_dim != ROTARY_DIM
        or rope.head_size != layer.head_dim
        or not (type(layer.q_norm) is type(layer.k_norm) is GemmaRMSNorm)
        or layer.k_norm.variance_epsilon != layer.q_norm.variance_epsilon
        or attn.qk_head_dim != attn.v_head_dim
        or attn.qk_head_dim != layer.head_dim
    )


def _pool_write(layer, forward_batch, rows):
    """The KV-store op's pool arguments where sglang's QSA backend writes the layer's K/V before a paged attention
    (decode, target verify, the MTP draft's extend) outside a prefill graph, through its pool's layer router into
    the MHA pool behind the hybrid one (QSA's subclass of it among them) at the request's write ids, that pool not
    overriding the write, at unit KV scales; else None: the attention writes them itself."""
    from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool, unwrap_write_loc
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import is_in_breakable_cuda_graph

    mode = forward_batch.forward_mode
    backend = resolve_qsa_sparse_backend(get_attn_backend())
    if (
        is_in_breakable_cuda_graph()
        or not hasattr(backend, "_is_speculative_paged_mode")
        or not (mode.is_decode() or backend._is_speculative_paged_mode(mode))
    ):
        return None
    pool = backend.token_to_kv_pool
    full = getattr(pool, "full_kv_pool", None)
    # the hybrid pool (QSA's own subclass included) and its MHA pool as they write: no override of the write
    if (
        not isinstance(pool, HybridLinearKVPool)
        or pool.use_mla
        or not isinstance(full, MHATokenToKVPool)
        or type(full).set_kv_buffer is not MHATokenToKVPool.set_kv_buffer
        or type(full)._store_kv_layer is not MHATokenToKVPool._store_kv_layer
        or full.is_quantized_kv_cache
        or full.use_hnd
        or full.kv_cache_layout == "vectorized_5d"
    ):
        return None
    layer_id = layer.attn.layer_id
    # the backend's own write (kv_layers.layer(id).store): the MHA pool's set_kv_buffer at the layer's index in it,
    # at the request's ids (the full ids, else the batch's)
    entry = backend.kv_layers.layer(layer_id)
    if entry.view is not full or entry.plain or not entry.owner:
        return None
    loc, _, full_loc = unwrap_write_loc(forward_batch.out_cache_loc)
    loc = full_loc if full_loc is not None else loc
    if loc is None:
        return None
    # the layer's buffers as the attention then reads them, once a layer-wise host load-back brought them in
    stored = backend.kv_layers.read(layer_id)
    return {"cache_locations": loc, "key_cache": stored.key(), "value_cache": stored.value()}


def _takes_fp8_pair(linear) -> bool:
    """Whether ``linear`` takes the per-token FP8 pair (values, FP32 scale per row) for its BF16 rows: Quark's FP8
    with per-token activations and per-channel weights on aiter (QuarkW8A8Fp8.apply_weights), unsharded, without
    bias or a static input scale."""
    from sglang.kernels.ops.gemm.smallm_fp8_gfx950 import smallm_fp8_gemm_enabled
    from sglang.srt.models import qwen3_5

    scheme = getattr(linear, "scheme", None)
    group = getattr(linear, "tp_group", None)
    return (
        qwen3_5._use_aiter
        and type(scheme).__name__ == "QuarkW8A8Fp8"
        and scheme.per_token
        and scheme.weight_qscheme == "per_channel"
        and getattr(linear, "weight_scale", None) is not None
        and getattr(linear, "input_scale", None) is None
        and getattr(linear, "bias", None) is None
        and (group is None or group.world_size == 1)
        and smallm_fp8_gemm_enabled()
    )


@sglang_route("sglang.srt.models.qwen4_exp.Qwen4ExpPLELayer.forward", versions=("1.0.0",))
def _ple_forward(self, hidden_states, forward_batch, batch):
    """A PLE layer's packed prefill (an extend's sequences back to back) with its short convolution, SiLU and
    residual add as one op call: sglang's embedding lookup, key and value projections, norms and gate in sglang's
    order (the gate through sglang's fused gate kernel, bitwise its torch ops, where it takes the rows), then the
    op in place of _short_conv's padded torch path and forward's add and mask, which HIP otherwise runs. Verify,
    decode and sequence-parallel rows, and calls the op declines, stay sglang's."""
    from sglang.srt.models import qwen4_exp as model

    if (
        torch.version.hip is None
        or batch.query_start_loc is None
        or batch.use_decode_fast_path
        or batch.mode.is_target_verify()
        or model.layernorm_sp.runs_sp(model._get_ple_forward_mode(forward_batch))
        or hidden_states.shape[-1] != self.hc_count * self.hidden_size
    ):
        return FallbackReason.OUT_OF_CONTRACT
    rows = batch.processed_tokens
    hidden_states = hidden_states[:rows]
    short_conv = model.get_token_to_kv_pool().layer_router.read(self.layer_id, model.SHORT_CONV_PART)
    conv_state = short_conv.view.layer_cache(short_conv.view_layer_id)
    arguments = _ple_arguments(self, forward_batch, batch, conv_state)
    # hidden_states stands in for the gated value and its normalized copy: the same rows, width and dtype
    reason = ple_short_conv.fallback_reason(x=hidden_states, residual=hidden_states, **arguments)
    if reason is not None:
        return reason

    if self._prefetch_state is not None:
        embeddings = self._consume_prefetched_embeddings(forward_batch)
    else:
        embeddings = self.ple_embedding(batch, forward_batch)
    key, _ = self.key_proj(embeddings)
    value, _ = self.value_proj(embeddings)
    key = key.reshape(rows, self.hc_count, self.hidden_size)
    query = hidden_states.reshape(rows, self.hc_count, self.hidden_size)
    key_normed = self._apply_ple_norm(self.norm_key, key)
    query_normed = self._apply_ple_norm(self.norm_query, query)
    gated_value = _ple_gate(self, key_normed, query_normed, value)
    gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value).flatten(-2)
    gated_value = gated_value.flatten(-2)
    output = ple_short_conv(x=gated_value_normed, residual=gated_value, **arguments)
    if isinstance(output, FallbackReason):
        # declined after the gate (a call the stand-ins did not show): forward's own tail on these rows
        output = gated_value + self._short_conv(gated_value_normed, forward_batch, batch)
        output = torch.where(batch.valid_tokens.unsqueeze(-1), output, torch.zeros_like(output))
    return model._pad_token_rows(output, batch.physical_tokens)


def _ple_arguments(layer, forward_batch, batch, conv_state):
    """The op's state arguments: the working slots, the offsets as int32, the tracking slots and boundaries that
    _short_conv writes (none: slot 0, which is never written) and the pool's storage."""
    from sglang.srt.models import qwen4_exp as model

    track = model._ple_track_targets(forward_batch, batch)
    if track is None:
        track_indices = track_offsets = torch.zeros_like(batch.state_indices)
    else:
        track_indices, track_offsets = (part.to(torch.int64) for part in track)
    return {
        "weight": layer.conv1d.weight,
        "conv_state": conv_state,
        "state_indices": batch.state_indices,
        "query_start_loc": batch.query_start_loc.to(torch.int32),
        "track_indices": track_indices,
        "track_offsets": track_offsets,
        "state_storage": "row_major" if conv_state.is_contiguous() else "strided_rows",
    }


def _ple_gate(layer, key_normed, query_normed, value):
    """forward's gate on its normalized key and query: sglang's fused gate kernel where it takes the rows, else its
    torch ops (dot product over the hidden size, signed square root, sigmoid, times the value)."""
    import math

    from sglang.kernels.ops.elementwise.qwen4_gate import can_fuse_qwen4_gate_reduce, fused_qwen4_gate_reduce

    if layer.ple_embedding.enable_ple_fusion and can_fuse_qwen4_gate_reduce(key_normed, query_normed, value):
        return fused_qwen4_gate_reduce(key_normed, query_normed, value)
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
    gate = gate / math.sqrt(layer.hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gate = torch.sigmoid(gate)
    return gate * value.unsqueeze(-2)
