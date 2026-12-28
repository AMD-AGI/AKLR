# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance

BLOCK = 128  # tokens of a block
KEPT = 16  # blocks a row attends to
PAGES_A_SIDE = 8  # pages of a block's keys, and of its values


class MiniMaxM3SparseDecodeBaseline(Baseline):
    """The calls vLLM's MiniMaxM3IndexerMSAImpl and MiniMaxM3SparseAiterPAImpl make for decode rows: aiter's
    block scores, its top-k with the attention's page table, and its attention.
    """

    def run(self, **inputs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self._attend(**inputs, page16_table=_page16_table(inputs["block_table"]))

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, the block table in pages made before: vLLM makes it once a step for all layers."""
        if fn != self.run:
            return super().profile(fn, inputs)
        return super().profile(self._attend, inputs | {"page16_table": _page16_table(inputs["block_table"])})

    def _attend(
        self,
        q: torch.Tensor,
        index_q: torch.Tensor,
        index_k_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        query_len: int,
        sm_scale: float,
        page16_table: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from aiter.ops.msa_attention import pa_sparse_block_score_decode, pa_sparse_block_topk
        from vllm.models.minimax_m3.amd.indexer_msa import _score_buffer
        from vllm.models.minimax_m3.amd.ops.sparse_pa import minimax_m3_sparse_attn_decode_aiter

        rows, device = q.shape[0], q.device
        # a server captures its decode graphs at its longest context
        max_seq_len = block_table.shape[1] * BLOCK
        score = _score_buffer(1, rows, max_seq_len, BLOCK, device)
        out = torch.empty_like(q)
        topk = torch.empty((1, rows, KEPT), dtype=torch.int32, device=device)
        page_table = torch.empty((rows, KEPT * PAGES_A_SIDE), dtype=torch.int32, device=device)
        context_lens = torch.empty(rows, dtype=torch.int32, device=device)
        pa_sparse_block_score_decode(
            index_q.unsqueeze(1),
            index_k_cache,
            score,
            index_block_table,
            seq_lens,
            init_blocks=0,
            local_blocks=1,
            query_len=query_len,
            max_seq_len=max_seq_len,
        )
        pa_sparse_block_topk(
            score,
            topk,
            page16_table,
            seq_lens,
            sparse_bt=page_table,
            sparse_ctx=context_lens,
            max_seq_len=max_seq_len,
            block_size=BLOCK,
            query_len=query_len,
            num_kv_heads=1,
            pages_per_block=PAGES_A_SIDE,
        )
        minimax_m3_sparse_attn_decode_aiter(
            q,
            k_cache,
            v_cache,
            topk,
            block_table,
            seq_lens,
            1,
            sm_scale,
            out,
            k_scale=k_scale,
            v_scale=v_scale,
            decode_query_len=query_len,
            sparse_block_table=page_table,
            sparse_context_lens=context_lens,
        )
        return out, topk[0]

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the index keys read, the most of what a call reads."""
        blocks = int((-(-inputs["seq_lens"] // BLOCK)).sum())
        return {"GB/s": blocks * BLOCK * inputs["index_q"].shape[1] / ms / 1e6}


def _page16_table(block_table: torch.Tensor) -> torch.Tensor:
    """The block table in 16-token pages."""
    from vllm.models.minimax_m3.amd.ops.sparse_pa import minimax_m3_rebase_block_table_to_page16

    return minimax_m3_rebase_block_table_to_page16(block_table)  # type: ignore[no-any-return]  # vLLM's
