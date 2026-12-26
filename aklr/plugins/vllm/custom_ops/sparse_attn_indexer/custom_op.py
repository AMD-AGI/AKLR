# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm._aiter_ops import rocm_aiter_ops
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

from aklr.core.runtime import select
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.sparse_attn_indexer import operator


def _decode_call(
    indexer: SparseAttnIndexer,
    hidden_states: torch.Tensor,
    q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    k: torch.Tensor | None,
    weights: torch.Tensor,
) -> dict[str, Any] | None:
    """The operator inputs of a covered ROCm decode call, read without copies or host synchronization."""
    if torch.compiler.is_compiling():
        return None
    from vllm.platforms.rocm import on_gfx950  # vLLM imports it on the ROCm path only

    topk_buffer = indexer.topk_indices_buffer
    if not (
        isinstance(q_quant, torch.Tensor)
        and topk_buffer is not None
        and k is None
        and indexer.skip_k_cache_insert
        and not indexer.use_fp4_cache
        and indexer.compress_ratio == 1
        and indexer.candidate_blocks is None
        and indexer.cache_layout is None
        and indexer.dcp_world_size == 1
        and not indexer.use_pcp
        and indexer.quant_block_size == indexer.head_dim
        and hidden_states.shape[0] == q_quant.shape[0] == weights.shape[0]
        and topk_buffer.shape[1] == indexer.topk_tokens
        and topk_buffer.shape[0] >= hidden_states.shape[0]
        and (rocm_aiter_ops.is_enabled() or rocm_aiter_ops.is_rdna_aiter_enabled() or on_gfx950())
        and is_forward_context_available()
    ):
        return None
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return None
    metadata = attn_metadata.get(indexer.k_cache.prefix)
    if not isinstance(metadata, DeepseekV32IndexerMetadata) or metadata.decode is None:
        return None
    decode = metadata.decode
    reqs = metadata.num_decodes
    seq_lens = decode.seq_lens.reshape(-1)
    if (
        metadata.num_prefills != 0
        or reqs == 0
        or metadata.num_decode_tokens != reqs
        or decode.requires_padding
        or seq_lens.numel() != reqs
        or decode.block_table.shape[0] != reqs
        or q_quant.shape[0] < reqs
    ):
        return None
    return {
        "q_fp8": q_quant,
        "weights": weights,
        "index_k_cache": indexer.k_cache.kv_cache,
        "seq_lens": seq_lens,
        "block_table": decode.block_table,
        "topk_indices": topk_buffer[: hidden_states.shape[0]],
        "max_model_len": indexer.max_model_len,
    }


@vllm_custom_op(target="vllm.model_executor.layers.sparse_attn_indexer.SparseAttnIndexer", version="==0.35.0")
class AklrSparseAttnIndexer(SparseAttnIndexer):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's SparseAttnIndexer with its ROCm FP8 decode path served by AKLR.

    The method returns vLLM's full top-k buffer while the operator writes rows of it, so this uses select.
    Unsupported calls, profiling runs, compilation and calls without a kernel run vLLM's own method.
    """

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        call = _decode_call(self, hidden_states, q_quant, k, weights)
        if call is None:
            return super().forward_hip(hidden_states, q_quant, k, weights)
        choice = select(operator.SparseAttnIndexer, (), call)
        if choice is None:
            return super().forward_hip(hidden_states, q_quant, k, weights)
        choice.run(**call)
        return self.topk_indices_buffer
