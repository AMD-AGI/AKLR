# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace

import torch

from aklr.core.operator import Baseline


class Mxfp4IndexerBaseline(Baseline):
    """RocmSparseAttnIndexer.forward_hip on its dense path, with vLLM's per-row metadata as in
    test_rocm_paged_mxfp4_indexer.
    """

    def run(
        self,
        q_values: torch.Tensor,
        q_scale: torch.Tensor,
        weights: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        topk_indices: torch.Tensor,
        max_model_len: int,
        compress_ratio: int,
        candidate_blocks: torch.Tensor | None = None,
        block_ends: torch.Tensor | None = None,
    ) -> None:
        from vllm.forward_context import ForwardContext, override_forward_context
        from vllm.model_executor.layers.rocm_paged_mxfp4_indexer import RocmSparseAttnIndexer
        from vllm.v1.attention.backends.mla.rocm_paged_mxfp4_indexer import RocmMxfp4IndexerMetadata
        from vllm.v1.worker import workspace

        rows = q_values.shape[0]
        metadata = RocmMxfp4IndexerMetadata(
            seq_lens=None,
            max_seq_len=max_model_len * compress_ratio,
            slot_mapping=None,
            num_decodes=rows,
            num_decode_tokens=rows,
            num_prefills=0,
            num_prefill_tokens=0,
            decode=SimpleNamespace(block_table=block_table, seq_lens=seq_lens[:, None]),
            decode_row_lens=seq_lens,
            decode_step_row_lens=seq_lens,
            decode_block_ends=block_ends,
        )
        context = ForwardContext(no_compile_layers={}, attn_metadata={"indexer": metadata}, slot_mapping={})
        if not workspace.is_workspace_manager_initialized():
            workspace.init_workspace_manager(q_values.device)
        layer = SimpleNamespace(
            k_cache=SimpleNamespace(prefix="indexer", kv_cache=kv_cache),
            skip_k_cache_insert=True,
            topk_tokens=topk_indices.shape[1],
            head_dim=128,
            max_model_len=max_model_len,
            topk_indices_buffer=topk_indices,
            compress_ratio=compress_ratio,
            candidate_blocks=candidate_blocks,
            candidate_block_size=8 if candidate_blocks is not None else 0,
            candidate_write=candidate_blocks is not None,
        )
        with override_forward_context(context):
            # The dense path only reads hidden_states.shape[0].
            RocmSparseAttnIndexer.forward_hip(layer, weights, (q_values, q_scale), None, weights)
