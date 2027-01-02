# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sparse attention (QSA) of a Qwen3.8-Flash-Next decoder layer, AKLR's in the place of sglang's in the
steps and servers it is written for.
"""

from collections.abc import Callable
from typing import Any

import torch
from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
from sglang.srt.layers.attention.qsa import glue
from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.quantization.fp8_utils import use_aiter_bpreshuffle_gemm
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_full_prefill_graph
from sglang.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer
from sglang.srt.runtime_context import (
    get_disagg,
    get_forward,
    get_lora,
    get_parallel,
    max_speculative_num_draft_tokens,
)
from sglang.srt.utils import is_gfx95_supported

from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.runtime import select
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.attend_prefill.operator import Qwen38QsaAttendPrefill
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.attend_verify.operator import Qwen38QsaAttendVerify
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.prepare.operator import (
    Qwen38QsaPrepare,
    Qwen38QsaPreparePrefill,
)
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.prepare.reference import MROPE_SECTION
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.select_prefill.operator import Qwen38QsaSelectPrefill
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.select_verify.operator import Qwen38QsaSelectVerify


class AklrQwen38QsaLayer(Qwen4ExpAttentionDecoderLayer):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang's decoder layer of sparse attention with AKLR's self_attention: three operators in sglang's
    order, each the kernel picked for the call, else sglang's own code for that part.

    In the graphs of a speculative verify, and in those of the draft model's step that takes the tokens
    accepted, they are prepare (projections, norms, rotary embedding, writes to the caches), select (the
    blocks each row attends) and attend (the attention, its gate, the output projection). In a prefill
    prepare writes nothing; the writes, select and attend are of the batch that runs, so in a prefill graph
    they are one break between two of its parts, where sglang has two.

    Every other call, and every call of a layer built otherwise than the operators have it, is sglang's: a
    decode without speculation, and the draft model's later steps, which attend what its first one selected.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        reasons = self._qsa_disable_reasons()
        self._qsa_served = not reasons
        if reasons:
            logger.info(
                "%s's attention is sglang's: %s", type(self).__name__, "; ".join(reasons), once=True, rank=0
            )

    def self_attention(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, forward_batch: Any
    ) -> torch.Tensor:
        mode = forward_batch.forward_mode
        backend = _sparse_backend(mode)
        if not self._qsa_served or not isinstance(backend, QwenSparseAttnBackend):
            return super().self_attention(positions, hidden_states, forward_batch)
        if mode.is_extend_without_speculative():
            reason = _prefill_disable_reason(backend, forward_batch)
            if not reason:
                return self._prefill(positions, hidden_states, forward_batch)
            logger.info("%s: a prefill is sglang's: %s", type(self).__name__, reason, once=True, rank=0)
            return super().self_attention(positions, hidden_states, forward_batch)
        if backend.should_reuse_mtp_sparse_indices(forward_batch):
            return super().self_attention(positions, hidden_states, forward_batch)
        step = get_qsa_indexer_metadata(backend, self.layer_id, forward_batch)
        _give_waiting_keys_room(self.layer_id, step, step.decode_logical_positions)
        if not (mode.is_target_verify() or mode.is_draft_extend_v2()):
            return super().self_attention(positions, hidden_states, forward_batch)
        reason = _step_disable_reason(backend, step, hidden_states)
        if reason:
            logger.info("%s: a verify step is sglang's: %s", type(self).__name__, reason, once=True, rank=0)
            return super().self_attention(positions, hidden_states, forward_batch)
        query, gate, index_query = self._prepare(positions, hidden_states, forward_batch, backend, step)
        blocks = self._select(index_query, step)
        # the draft model's later steps attend them
        if backend.should_capture_mtp_sparse_indices(forward_batch):
            tokens = expand_qsa_block_indices(
                blocks,
                step.decode_logical_positions,
                step.sequence_lengths,
                self.indexer.compress_ratio,
                self.indexer.token_topk,
            )
            backend.capture_mtp_sparse_indices(tokens, forward_batch, self.layer_id, metadata=step)
        return self._attend(query, gate, blocks, forward_batch, backend, step)

    def _prepare(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: Any,
        backend: Any,
        step: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The queries and the gate [rows, heads, d] and the index's queries. It writes the caches."""
        layer_id, indexer, pool = self.attn.layer_id, self.indexer, step.token_to_kv_pool
        loc, _, full_loc = unwrap_write_loc(forward_batch.out_cache_loc)
        cache = backend.kv_layers.read(layer_id)

        def sglang() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            query, key, value, gate = self._prepare_qkv_gate(positions, hidden_states, forward_batch)
            shape = (len(hidden_states), -1, self.head_dim)
            backend.kv_layers.layer(layer_id).store(
                self.attn, forward_batch.out_cache_loc, key.view(shape), value.view(shape)
            )
            slots = step.pending_ring_slots
            index_query, index_key, stored = indexer.project_qk(hidden_states, positions, pool, slots)
            indexer.update_key_state_and_compress(
                index_key, step.decode_logical_positions, positions, step, slots, state_stored=stored
            )
            return query.view(shape), gate.view(shape), index_query

        return _picked(
            Qwen38QsaPrepare,
            sglang,
            hidden_states,
            self.qkv_proj.weight.T,
            self.qkv_proj.weight_scale,
            indexer.index_qk_proj.weight.T,
            indexer.index_qk_proj.weight_scale,
            self.q_norm.weight,
            self.k_norm.weight,
            indexer.q_layernorm.weight,
            indexer.k_layernorm.weight,
            self.q_norm.variance_epsilon,
            positions.expand(3, -1),  # the draft's are of one axis, the same on all three
            self.rotary_emb.cos_sin_cache,
            loc if full_loc is None else full_loc,
            cache.key(),
            cache.value(),
            step.pending_ring_slots,
            pool.get_qsa_key_state_buffer(layer_id),
            pool.qsa_rope_position_buffer,
            step.graph_ring_group_locs,
            step.graph_write_locs,
            pool.get_qsa_compressed_k_buffer(layer_id),
        )

    def _select(self, index_query: torch.Tensor, step: Any) -> torch.Tensor:
        """The blocks each row attends [rows, block_topk]."""
        keys, page_table, block_counts, longest = step.get_decode_mqa_inputs(self.attn.layer_id)

        def sglang() -> torch.Tensor:
            return self.indexer.select_decode_tokens(
                index_query,
                keys,
                page_table,
                block_counts,
                longest,
                step.decode_logical_positions,
                step.get_seqlens_int32(),
                defer_expansion=True,
            )

        operands = (index_query, keys, page_table, block_counts, self.indexer.block_topk)
        return _picked(Qwen38QsaSelectVerify, sglang, *operands)

    def _attend(
        self,
        query: torch.Tensor,
        gate: torch.Tensor,
        blocks: torch.Tensor,
        forward_batch: Any,
        backend: Any,
        step: Any,
    ) -> torch.Tensor:
        """The layer's output, from the blocks each row attends [rows, block_topk], -1 for none."""
        cache = backend.kv_layers.read(self.attn.layer_id)

        def sglang() -> torch.Tensor:
            attention = backend._forward_paged_attention(query, self.attn, forward_batch, blocks)
            return self.o_proj(fused_sigmoid_mul(attention, gate, inplace=True))[0]

        return _picked(
            Qwen38QsaAttendVerify,
            sglang,
            query,
            gate,
            cache.key(),
            cache.value(),
            backend.req_to_token_pool.req_to_token,
            step.req_pool_indices,
            blocks,
            step.decode_logical_positions,
            step.sequence_lengths,
            self.o_proj.weight.T,
            self.o_proj.weight_scale,
            self.attn.scaling,
            self.indexer.compress_ratio,
        )

    def _prefill(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, forward_batch: Any
    ) -> torch.Tensor:
        """self_attention of a prefill. A graph's rows past the batch's are padding, whose output is 0."""
        prepared = self._prepare_prefill(positions, hidden_states, forward_batch)
        output = torch.empty_like(hidden_states)
        if is_in_breakable_cuda_graph():
            _break_for_prefill_attention(self, positions, output, *prepared)
        else:
            self._attend_prefill(forward_batch, positions, output, *prepared)
        return output

    def _prepare_prefill(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, forward_batch: Any
    ) -> tuple[torch.Tensor, ...]:
        """What _prepare computes, no cache written: the queries, the gate, the index's queries, the keys, the
        values and the index's keys.
        """
        indexer = self.indexer

        def sglang() -> tuple[torch.Tensor, ...]:
            query, key, value, gate = self._prepare_qkv_gate(positions, hidden_states, forward_batch)
            index_query, index_key, _ = indexer.project_qk(hidden_states, positions)
            shape = (len(hidden_states), -1, self.head_dim)
            query, gate, key, value = (part.view(shape) for part in (query, gate, key, value))
            return query, gate, index_query, key, value, index_key

        return _picked(
            Qwen38QsaPreparePrefill,
            sglang,
            hidden_states,
            self.qkv_proj.weight.T,
            self.qkv_proj.weight_scale,
            indexer.index_qk_proj.weight.T,
            indexer.index_qk_proj.weight_scale,
            self.q_norm.weight,
            self.k_norm.weight,
            indexer.q_layernorm.weight,
            self.q_norm.variance_epsilon,
            positions.expand(3, -1),  # the draft's are of one axis, the same on all three
            self.rotary_emb.cos_sin_cache,
            self.attn.tp_k_head_num,
        )

    def _attend_prefill(
        self,
        forward_batch: Any,
        positions: torch.Tensor,
        output: torch.Tensor,
        query: torch.Tensor,
        gate: torch.Tensor,
        index_query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        index_key: torch.Tensor,
    ) -> None:
        """Writes the caches and, to output, what the batch's rows attend; the rows past them are 0."""
        backend, attn, indexer = _sparse_backend(forward_batch.forward_mode), self.attn, self.indexer
        step = get_qsa_indexer_metadata(backend, self.layer_id, forward_batch)
        request = step.get_token_to_batch_idx()  # of each row
        rows = len(request)
        output[rows:].zero_()
        if rows == 0:
            return
        query, gate, index_query, key, value, index_key = (
            part[:rows] for part in (query, gate, index_query, key, value, index_key)
        )
        backend.kv_layers.layer(attn.layer_id).store(attn, forward_batch.out_cache_loc[:rows], key, value)
        tokens = forward_batch.positions.flatten()[:rows]  # each row's place in its context
        _give_waiting_keys_room(self.layer_id, step, tokens)
        indexer.update_key_state_and_compress(
            index_key, tokens, positions[..., :rows], step, step.pending_ring_slots
        )
        attended = self._select_prefill(index_query, tokens, request, forward_batch, step)
        # the draft model's later steps attend them
        if backend.should_capture_mtp_sparse_indices(forward_batch):
            backend.capture_mtp_sparse_indices(attended, forward_batch, self.layer_id, metadata=step)

        def sglang() -> torch.Tensor:
            attention = backend.forward_extend(
                query, key, value, attn, forward_batch, save_kv_cache=False, topk_indices=attended
            )
            return self.o_proj(fused_sigmoid_mul(attention, gate, inplace=True))[0]

        new, lengths = (
            [int(count) for count in counts]
            for counts in (forward_batch.extend_seq_lens_cpu, forward_batch.seq_lens_cpu)
        )
        # without a prefix in the cache the keys and values are the rows' own, as sglang has it
        cached = any(length > count for length, count in zip(lengths, new, strict=True))
        cache = backend.kv_layers.read(attn.layer_id)
        starts = torch.nn.functional.pad(forward_batch.extend_seq_lens.cumsum(0), (1, 0)).to(torch.int32)
        output[:rows] = _picked(
            Qwen38QsaAttendPrefill,
            sglang,
            query,
            gate,
            cache.key() if cached else key,
            cache.value() if cached else value,
            attended,
            starts,
            step.sequence_lengths,
            self.o_proj.weight.T,
            self.o_proj.weight_scale,
            attn.scaling,
            max(new),
            max(lengths),
            sum(lengths),
            step.token_slot_table if cached else None,
        )

    def _select_prefill(
        self,
        index_query: torch.Tensor,
        tokens: torch.Tensor,
        request: torch.Tensor,
        forward_batch: Any,
        step: Any,
    ) -> torch.Tensor:
        """The tokens each row attends [rows, token_topk + compress_ratio - 1]."""
        keys, first_keys, end_keys, lengths = step.get_prefill_mqa_inputs(self.layer_id, tokens)
        operands = (
            index_query,
            keys,
            first_keys,
            end_keys,
            tokens,
            lengths.index_select(0, request.long()),
            step.prefill_max_row_keys(forward_batch.seq_lens_cpu),
        )

        def sglang() -> torch.Tensor:
            return self.indexer.select_prefill_tokens(*operands)

        sizes = (self.indexer.token_topk, self.indexer.compress_ratio)
        return _picked(Qwen38QsaSelectPrefill, sglang, *operands, *sizes)

    def _qsa_disable_reasons(self) -> list[str]:
        """Reasons why the layer as sglang built it in this server does not compute what the operators have.
        With any, every call is sglang's.
        """
        if not self.is_qsa:
            return ["the config has no sparse attention"]
        reasons = []
        rope, indexer = self.rotary_emb, self.indexer
        norms = (self.q_norm, self.k_norm, indexer.q_layernorm, indexer.k_layernorm)
        if not is_gfx95_supported():
            reasons.append("the GPU is not gfx950")
        if get_parallel().attn_tp_size != 1:
            reasons.append(f"tensor parallel size {get_parallel().attn_tp_size} of the attention is not 1")
        if get_lora().enable_lora:
            reasons.append("LoRA is on")
        if not self.attn_output_gate:
            reasons.append("the attention has no gate")
        if not all(
            _is_per_token_fp8(linear) for linear in (self.qkv_proj, self.o_proj, indexer.index_qk_proj)
        ):
            reasons.append(
                "a projection is not Quark's FP8 with a scale a row and a scale a channel, on aiter"
            )
        if (
            any(type(norm) is not GemmaRMSNorm for norm in norms)
            or len({n.variance_epsilon for n in norms}) != 1
        ):
            reasons.append("the norms are not RMS norms of one epsilon")
        if (
            type(rope) is not MRotaryEmbedding
            or not (rope.is_neox_style and rope.mrope_interleaved)
            or rope.mrope_interleaved_glm
            or tuple(rope.mrope_section or ()) != MROPE_SECTION
        ):
            reasons.append(f"the rotary embedding is not interleaved mRoPE of sections {MROPE_SECTION}")
        return reasons


@eager_on_graph(True)
def _break_for_prefill_attention(
    layer: AklrQwen38QsaLayer, positions: torch.Tensor, output: torch.Tensor, *prepared: torch.Tensor
) -> None:
    """Between two parts of a prefill graph, on the batch the graph is replayed for."""
    layer._attend_prefill(get_tc_piecewise_forward_context().forward_batch, positions, output, *prepared)


def _sparse_backend(mode: Any) -> Any:
    """sglang's backend of the sparse attention for a step of the mode: the server's, or the one in it where
    it is of several.
    """
    if hasattr(glue, "resolve_qsa_sparse_backend"):  # sglang 1.0.0; later ones have a method for it
        return glue.resolve_qsa_sparse_backend(get_attn_backend())
    return get_attn_backend().resolve(mode)


def _give_waiting_keys_room(layer_id: int, step: Any, tokens: torch.Tensor) -> None:
    """Keeps the index keys that wait for their block in a ring of two blocks a request, not sglang's of one.
    tokens are the places of the step's rows in their contexts.

    A step has a key at its token's place modulo the ring, and writes all of its keys before it takes the mean
    of the block they complete. A verify step has as many as a block at the most (sglang refuses more). In a
    ring of one block those past the block completed, and those of tokens a step before had rejected, are
    where the block's first keys were. In one of two blocks no key a mean asks for is written over: it is at
    most 3 tokens before the step's first.

    The slots are tensors that every layer reads, and sglang's own code, and that sglang makes anew for each
    step, a graph's before each replay. So the first sparse layer of a model sets them for all.

    monokernels/qwen38_flash_next/spec.py has a copy of this for mono's steps: change both.
    """
    pool, ratio = step.token_to_kv_pool, step.compress_ratio
    is_first = pool.get_qsa_key_state_buffer(layer_id) is pool.qsa_key_state_buffer_pool[0]
    if not is_first or step.pending_ring_slots is None or not _verifies_on_one_gpu():
        return
    places = 2 * ratio
    size = pool.qsa_num_request_slots * places
    if len(pool.qsa_rope_position_buffer) != size:  # at the first call, which is before any capture
        pool.qsa_rope_position_buffer = pool.qsa_rope_position_buffer.new_zeros(size, 3)
        pool.qsa_key_state_buffer_pool = [
            keys.new_zeros(size, *keys.shape[1:]) for keys in pool.qsa_key_state_buffer_pool
        ]

    slots, back = step.pending_ring_slots, torch.arange(ratio - 1, -1, -1, device=tokens.device)
    if step.is_cuda_graph:
        block = step.graph_ring_group_locs
        block.copy_(step.req_pool_indices[:, None] * places + (tokens[:, None] - back) % places)
        slots.copy_(block[:, -1])
        return
    request = step.req_pool_indices[step.get_token_to_batch_idx().long()]
    # sglang has the keys no block waits for in the slots of request 0, which is nobody
    slots.copy_(torch.where(slots < ratio, slots, request * places + tokens % places))
    if step.compress_group_ring_locs is not None:
        request = step.req_pool_indices[step.compress_sequence_ids.long()]
        ends = step.compress_group_positions[:, None]
        step.compress_group_ring_locs.copy_(request[:, None] * places + (ends - back) % places)


def _verifies_on_one_gpu() -> bool:
    """Whether the server verifies drafts, on one GPU, and prefills itself. Any other keeps sglang's ring and
    its means: a server the ring is sent to, or another GPU, would take it for one of one block.
    """
    return (
        (max_speculative_num_draft_tokens() or 1) > 1
        and get_parallel().tp_size == 1
        and get_disagg().disaggregation_mode == "null"
    )


def _prefill_disable_reason(backend: Any, forward_batch: Any) -> str | None:
    """Why a prefill is not one the operators have, None for one that is."""
    if (
        forward_batch.attn_cp_metadata is not None
        or backend._kv_shard_pool is not None
        or get_forward().sp_active
    ):
        return "its rows or its keys are spread over GPUs"
    if is_in_full_prefill_graph():
        return "it is captured in one graph, and the operators' part of it runs between two"
    return None


def _picked(operator: type[Operator], sglang: Callable[[], Any], *args: Any) -> Any:
    """The operator's result on args by the kernel picked for them, else by sglang's own code."""
    choice = select(operator, args, {})
    return sglang() if choice is None else choice.run(*args)


def _is_per_token_fp8(linear: Any) -> bool:
    """Whether a linear of sglang's is Quark's FP8 as the operators have it."""
    scheme: Any = getattr(linear, "scheme", None)
    return (
        type(scheme).__name__ == "QuarkW8A8Fp8"
        and scheme.per_token
        and scheme.weight_qscheme == "per_channel"
        and getattr(linear, "bias", None) is None
        and use_aiter_bpreshuffle_gemm(sum(linear.logical_widths))
    )


def _step_disable_reason(backend: Any, step: Any, hidden_states: Any) -> str | None:
    """Why a verify step is not one the operators have, None for one that is."""
    if not step.is_cuda_graph:
        return "it runs without a graph, whose metadata the operators read"
    if not backend._fused_kv_pool_eligible:
        return (
            "its KV cache is not one a kernel may write by itself, as sglang's own fused kernels ask it to be"
        )
    if get_forward().sp_active:
        return "its rows are spread over GPUs"
    if not isinstance(hidden_states, torch.Tensor) or len(hidden_states) != len(step.sequence_lengths):
        return "its rows are not one hidden state each"
    return None
