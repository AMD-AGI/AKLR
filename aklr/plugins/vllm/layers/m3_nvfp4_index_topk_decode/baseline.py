# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vllm runs for the stretch: the indexer's own statements on its decode branch (no context-parallel push)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["M3Nvfp4IndexTopkDecodeBaseline"]


class M3Nvfp4IndexTopkDecodeBaseline(OpBaseline):
    def baseline(
        self,
        *,
        q,
        index_cache,
        block_table,
        seq_lens,
        init_blocks=0,
        local_blocks=1,
        max_seq_len=0,
        topk_idx=None,
    ):
        """vllm's code for the stretch, copied from MiniMaxM3IndexerRocmNvfp4Impl.forward: the scores into a
        buffer of the width its _new_score gives, then their top 16. Nothing reimplemented, nothing added; without
        vllm this raises NotImplementedError."""
        import torch

        try:
            from vllm.models.minimax_m3.amd.indexer_msa import _score_width
            from vllm.models.minimax_m3.amd.ops.index_topk_decode.host import (
                minimax_m3_index_topk_decode_indices,
            )
            from vllm.models.minimax_m3.amd.ops.nvfp4_index_decode.host import (
                minimax_m3_nvfp4_index_score_decode,
            )
        except ImportError as e:
            raise NotImplementedError("needs vllm") from e
        query_len = 8
        max_seq_len = max_seq_len or int(seq_lens.max())
        rows, num_heads, _ = q.shape
        score = torch.empty(
            (num_heads, rows, _score_width(max_seq_len, 128)), dtype=torch.float32, device=q.device
        )
        if topk_idx is None:
            topk_idx = torch.empty((num_heads, rows, 16), dtype=torch.int32, device=q.device)
        minimax_m3_nvfp4_index_score_decode(
            q,
            index_cache,
            score,
            block_table,
            seq_lens,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            query_len=query_len,
            max_seq_len=max_seq_len,
        )
        minimax_m3_index_topk_decode_indices(
            score, topk_idx, seq_lens, max_seq_len=max_seq_len, query_len=query_len
        )
        return {"topk_idx": topk_idx}
