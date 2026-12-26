# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.rocm_paged_mxfp4_indexer import RocmSparseAttnIndexer
from vllm.v1.attention.backends.mla.rocm_paged_mxfp4_indexer import RocmMxfp4IndexerMetadata

from aklr.core.runtime import select
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.rocm_paged_mxfp4_indexer import operator


@vllm_custom_op(
    target="vllm.model_executor.layers.rocm_paged_mxfp4_indexer.RocmSparseAttnIndexer", version="==0.35.0"
)
class AklrRocmSparseAttnIndexer(RocmSparseAttnIndexer):  # type: ignore[misc]  # vLLM is optional
    """Write the active slices and return vLLM's original buffer, including its unused rows."""

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        if torch.compiler.is_compiling() or not is_forward_context_available():
            return super().forward_hip(hidden_states, q_quant, k, weights)  # type: ignore[no-any-return]  # The optional vLLM base is untyped and returns its TopK buffer.
        metadata = get_forward_context().attn_metadata
        step = metadata.get(self.k_cache.prefix) if isinstance(metadata, dict) else None
        rows = hidden_states.shape[0]
        if (
            isinstance(step, RocmMxfp4IndexerMetadata)
            and isinstance(q_quant, tuple)
            and self.skip_k_cache_insert
            and k is None
            and step.prefill is None
            and step.decode is not None
            and step.decode_native is None
            and step.decode_shard is None
            and step.decode_schedule is None
            and step.num_decode_tokens == rows
            and step.decode_row_lens is not None
            and step.decode_row_lens.shape[0] == rows
            and self.head_dim == 128
            and self.topk_indices_buffer is not None
            and self.topk_indices_buffer.shape[1] == self.topk_tokens
            and (
                (self.candidate_blocks is None and not self.candidate_write)
                or (
                    self.candidate_blocks is not None
                    and self.candidate_write
                    and self.candidate_block_size == 8
                    and step.decode_block_ends is not None
                )
            )
        ):
            pool = self.candidate_blocks
            args = (
                *q_quant,
                weights,
                self.k_cache.kv_cache,
                step.decode.block_table,
                step.decode_row_lens,
                self.topk_indices_buffer[:rows],
                self.max_model_len,
                self.compress_ratio,
                None if pool is None else pool[:rows],
                step.decode_block_ends if pool is not None else None,
            )
            choice = select(operator.RocmSparseAttnIndexer, args, {})
            if choice is not None:
                choice.run(*args)
                return self.topk_indices_buffer
        return super().forward_hip(hidden_states, q_quant, k, weights)  # type: ignore[no-any-return]  # The optional vLLM base is untyped and returns its TopK buffer.
