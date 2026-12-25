# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS
from aklr.plugins.sglang.models.qwen38_flash_next.qsa.prepare.reference import MROPE_SECTION

CALLS = 16  # in the graph timed, each with weights of its own: more than the GPU's cache holds


class Qwen38QsaPrepareBaseline(Baseline):
    """What sglang runs in a verify graph on an AMD GPU: the FP8 linear as Quark's scheme calls it, on aiter,
    the norm of queries and keys and the copy of the gate, the rotary embedding, the write of keys and values
    as MHATokenToKVPool.set_kv_buffer has it, and the two kernels of QSAIndexer around its own projection.
    """

    # by the calls profile times
    shared: tuple[str, ...] = ("key_cache", "value_cache", "index_keys", "cos_sin_cache")

    def __init__(self) -> None:
        super().__init__()
        axes = torch.zeros(sum(MROPE_SECTION), dtype=torch.int32)
        for which in (1, 2):
            axes[which : 3 * MROPE_SECTION[which] : 3] = which
        self._axis_map = axes  # QSAIndexer._rope_axis_map, which it keeps

    def run(
        self,
        hidden_states: torch.Tensor,
        qkv_proj_weight: torch.Tensor,
        qkv_proj_weight_scale: torch.Tensor,
        index_qk_proj_weight: torch.Tensor,
        index_qk_proj_weight_scale: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        index_q_norm_weight: torch.Tensor,
        index_k_norm_weight: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cache_locations: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        index_ring_slots: torch.Tensor,
        index_ring: torch.Tensor,
        index_ring_positions: torch.Tensor,
        index_group_slots: torch.Tensor,
        index_write_slots: torch.Tensor,
        index_keys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.qsa_indexer import qsa_index_k_compress_store
        from sglang.kernels.ops.kvcache.kvcache import store_cache

        _, kv, d = key_cache.shape
        m, e = len(hidden_states), index_keys.shape[2]
        rotary = cos_sin_cache.shape[1]
        query, gate, key, value = _attention_parts(
            hidden_states,
            qkv_proj_weight,
            qkv_proj_weight_scale,
            q_norm_weight,
            k_norm_weight,
            eps,
            positions,
            cos_sin_cache,
            kv,
        )
        if key_cache.dtype != key.dtype:
            key, value = key.to(key_cache.dtype), value.to(key_cache.dtype)
        store_cache(key, value, key_cache.view(-1, kv * d), value_cache.view(-1, kv * d), cache_locations)

        ring = index_ring.view(-1, e)
        index_query, _ = _index_parts(
            hidden_states,
            index_qk_proj_weight,
            index_qk_proj_weight_scale,
            index_q_norm_weight,
            eps,
            positions,
            cos_sin_cache,
            self._axis_map,
            (index_ring_slots, ring, index_ring_positions),
            heads_padded_to=8,  # as the indexer asks for the kernel that scores
        )
        qsa_index_k_compress_store(
            ring,
            index_group_slots,
            index_ring_positions,
            cos_sin_cache,
            self._axis_map,
            index_k_norm_weight,
            index_write_slots,
            index_keys.view(-1, e),
            index_group_slots.shape[1],
            rotary,
            eps,
            is_neox_style=True,
        )
        return query.view(m, -1, d), gate.view(m, -1, d), index_query

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """fn(**inputs) timed as Baseline.profile times it, but the calls share the caches, of which each
        writes a few rows, and the rotary table; each has the rest, the weights above all, of its own, as a
        server's layers have.
        """
        calls = [
            {
                name: value.clone() if isinstance(value, torch.Tensor) and name not in self.shared else value
                for name, value in inputs.items()
            }
            for _ in range(CALLS)
        ]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(max(WARMUP_CALLS, CALLS)):
                fn(**calls[i % CALLS])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**call) for call in calls]  # kept: each call writes outputs of its own
        del results
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / CALLS
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))


class Qwen38QsaPreparePrefillBaseline(Qwen38QsaPrepareBaseline):
    """What sglang runs in a prefill step: as in a verify graph, up to the writes to the KV cache and the
    index. Its kernel of the index's queries writes the index keys to the ring as well; here to a block of
    nobody's, where a prefill has it write those of every block that is whole.
    """

    shared: tuple[str, ...] = ("cos_sin_cache",)

    def __init__(self) -> None:
        super().__init__()
        self._rings: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}  # by the rows

    def run(  # type: ignore[override]  # an operator of its own
        self,
        hidden_states: torch.Tensor,
        qkv_proj_weight: torch.Tensor,
        qkv_proj_weight_scale: torch.Tensor,
        index_qk_proj_weight: torch.Tensor,
        index_qk_proj_weight_scale: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        index_q_norm_weight: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_heads: int,
    ) -> tuple[torch.Tensor, ...]:
        m, d, e = len(hidden_states), len(q_norm_weight), len(index_q_norm_weight)
        if m not in self._rings:
            block = torch.arange(m, dtype=torch.int64) % 4
            self._rings[m] = (
                block,
                torch.zeros(4, e, dtype=torch.bfloat16),
                torch.zeros(4, 3, dtype=torch.int64),
            )
        query, gate, key, value = _attention_parts(
            hidden_states,
            qkv_proj_weight,
            qkv_proj_weight_scale,
            q_norm_weight,
            k_norm_weight,
            eps,
            positions,
            cos_sin_cache,
            kv_heads,
        )
        index_query, index_key = _index_parts(
            hidden_states,
            index_qk_proj_weight,
            index_qk_proj_weight_scale,
            index_q_norm_weight,
            eps,
            positions,
            cos_sin_cache,
            self._axis_map,
            self._rings[m],
            heads_padded_to=1,
        )
        heads = tuple(part.reshape(m, -1, d) for part in (query, gate, key, value))
        return heads[0], heads[1], index_query, heads[2], heads[3], index_key


def _attention_parts(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    kv: int,
) -> tuple[torch.Tensor, ...]:
    """Queries, gate, keys and values [m, heads * d], as Qwen3_5AttentionDecoderLayer's
    forward_prepare_fused_gate makes them.
    """
    from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    try:
        from sglang.srt.layers.qk_norm import fused_qk_gemma_rmsnorm_with_gate
    except ImportError:  # sglang 1.0.0 has it elsewhere
        from sglang.srt.models.utils import fused_qk_gemma_rmsnorm_with_gate

    m, d = len(hidden_states), len(q_norm_weight)
    heads = weight.shape[0] // d // 2 - kv
    projected = apply_fp8_linear(hidden_states, weight.T, weight_scale, use_per_token_if_dynamic=True)
    query_gate, key, value = projected.split((2 * heads * d, kv * d, kv * d), dim=1)
    query, key, gate = fused_qk_gemma_rmsnorm_with_gate(
        query_gate, key, q_norm_weight, k_norm_weight, eps, d, heads
    )
    query, key = query.view(m, -1), key.view(m, -1)
    rotary = cos_sin_cache.shape[1]
    triton_mrope_fused(
        query, key, cos_sin_cache, positions, MROPE_SECTION, d, rotary, True, False, True, None
    )
    return query, gate, key, value


def _index_parts(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    ring: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    heads_padded_to: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The index's queries [m, heads, e], and its keys [m, 1, e], which are written to ring, its slots, its
    keys and its positions, as QSAIndexer.project_qk does.
    """
    from sglang.kernels.ops.attention.qsa_indexer import qsa_index_q_norm_rope_store
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    slots, keys, key_positions = ring
    e = len(norm_weight)
    projected = apply_fp8_linear(hidden_states, weight.T, weight_scale, use_per_token_if_dynamic=True)
    heads = projected.shape[1] // e - 1
    query = qsa_index_q_norm_rope_store(
        projected,
        positions,
        cos_sin_cache,
        axis_map,
        norm_weight,
        slots,
        keys,
        key_positions,
        heads,
        cos_sin_cache.shape[1],
        eps,
        is_neox_style=True,
        q_heads_padded=-(-heads // heads_padded_to) * heads_padded_to,
    )
    return query[:, :heads], projected[:, heads * e :].view(-1, 1, e)
