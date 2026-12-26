# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = [
    "Dsv4IndexerPlainVerifyBaseline",
    "Dsv4IndexerReindexVerifyBaseline",
    "Dsv4IndexerSourceVerifyBaseline",
]

_POOL_PAGE = 64
_BLOCK = 8


def _verify_logits(q_fp4, q_scale, weights, k_payload, k_scale, page_table, seq_lens, rows_per_seq):
    """aiter_fp4_paged_mqa_logits on the row-group decode workspace (a sequence's rows one sequence), as
    low_ratio_index_topk_hip_decode calls it. The page table is the workspace's already guarded one, as
    build_low_ratio_decode_workspaces leaves it (table_columns = rowgroup_table_columns), so the
    workspace is built without padding it."""
    import torch
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
        _ROWGROUP_MIN_GROUPED_SEQS,
        LOW_RATIO_PAGE_TABLE_BUCKET,
        FP4RowgroupDecodeWorkspace,
        aiter_fp4_paged_mqa_logits,
    )

    rows = q_fp4.shape[0]
    # prepare_fp4_rowgroup_decode_workspace's grouping, on a table it would leave as is
    grouped = rows // rows_per_seq >= _ROWGROUP_MIN_GROUPED_SEQS
    per_seq = rows_per_seq if grouped else 1
    workspace = FP4RowgroupDecodeWorkspace(
        page_table,
        page_table.shape[1] * _POOL_PAGE,
        torch.arange(0, rows + 1, per_seq, dtype=torch.int32, device=page_table.device),
        per_seq,
    )
    return aiter_fp4_paged_mqa_logits(
        q_fp4=q_fp4.view(torch.int8),
        q_scale=q_scale,
        k_payload=k_payload.view(torch.float4_e2m1fn_x2).view(k_payload.shape[0], 1, 4, _POOL_PAGE, 16),
        k_scale=k_scale.view(k_scale.shape[0], 1, 4, _POOL_PAGE),
        weights=weights,
        page_table=page_table,
        c4_seq_lens=seq_lens,
        weight_scale=1.0,
        page_table_bucket=LOW_RATIO_PAGE_TABLE_BUCKET,
        is_decode=True,
        decode_workspace=workspace,
        page8=True,
        rowgroup_table_columns=page_table.shape[1],
    )


class Dsv4IndexerSourceVerifyBaseline(OpBaseline):
    def baseline(
        self,
        *,
        q_fp4,
        q_scale,
        weights,
        k_payload,
        k_scale,
        page_table,
        seq_lens,
        rows_per_seq,
        page_indices,
        raw_indices,
        candidate_ids,
        **_,
    ):
        """sglang 0.5.23 and 1.0.0's candidate-source branch of low_ratio_index_topk_hip_decode on a page-8 pool:
        the row-group logits, select_candidate_blocks_hip, then topk_transform_paged_hip into the layer's
        index buffers."""
        from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
            select_candidate_blocks_hip,
            topk_transform_paged_hip,
        )

        logits = _verify_logits(
            q_fp4, q_scale, weights, k_payload, k_scale, page_table, seq_lens, rows_per_seq
        )
        candidates = select_candidate_blocks_hip(
            logits, seq_lens, topk_blocks=candidate_ids.shape[1], block_size=_BLOCK
        )
        topk_transform_paged_hip(logits, seq_lens, page_table, page_indices, _POOL_PAGE, raw_indices)
        return {
            "page_indices": page_indices,
            "raw_indices": raw_indices,
            "candidate_ids": candidates.ids,
            "candidate_lens": candidates.compact_lens,
        }


class Dsv4IndexerPlainVerifyBaseline(OpBaseline):
    def baseline(
        self,
        *,
        q_fp4,
        q_scale,
        weights,
        k_payload,
        k_scale,
        page_table,
        seq_lens,
        rows_per_seq,
        page_indices,
        raw_indices,
        **_,
    ):
        """sglang 0.5.23 and 1.0.0's plain branch of low_ratio_index_topk_hip_decode on a page-8 pool: the row-group
        logits, then topk_transform_paged_hip into the layer's index buffers."""
        from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import topk_transform_paged_hip

        logits = _verify_logits(
            q_fp4, q_scale, weights, k_payload, k_scale, page_table, seq_lens, rows_per_seq
        )
        topk_transform_paged_hip(logits, seq_lens, page_table, page_indices, _POOL_PAGE, raw_indices)
        return {"page_indices": page_indices, "raw_indices": raw_indices}


class Dsv4IndexerReindexVerifyBaseline(OpBaseline):
    def baseline(
        self,
        *,
        q_fp4,
        q_scale,
        weights,
        k_payload,
        k_scale,
        cand_ids,
        cand_pages,
        cand_lens,
        page_table,
        seq_lens,
        page_indices,
        raw_indices,
        **_,
    ):
        """sglang 0.5.23 and 1.0.0's candidate-consumer branch of low_ratio_index_topk_hip_decode on a page-8 pool:
        topk_within_candidate_blocks_page8 on the published CandidateBlocks with its page-8 table (the
        row-group logits of the candidate blocks, the compact rows' top-k, the map to keys and slots)."""
        import torch
        import triton
        from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
            CandidateBlocks,
            CandidatePage8Table,
            topk_within_candidate_blocks_page8,
        )

        rows = q_fp4.shape[0]
        width = cand_ids.shape[1] * _BLOCK
        query_start_loc = torch.arange(rows + 1, dtype=torch.int32, device=cand_ids.device)
        candidates = CandidateBlocks(
            ids=cand_ids,
            compact_lens=cand_lens,
            compact_page_table=torch.zeros((rows, 1), dtype=torch.int32, device=cand_ids.device),
            compact_page_size=triton.next_power_of_2(width),
            block_size=_BLOCK,
            page8=CandidatePage8Table(cand_ids, cand_pages, cand_lens, query_start_loc),
        )
        topk_within_candidate_blocks_page8(
            q_fp4=q_fp4.view(torch.int8),
            q_scale=q_scale,
            weights=weights,
            k_payload=k_payload.view(torch.float4_e2m1fn_x2).view(k_payload.shape[0], 1, 4, _POOL_PAGE, 16),
            k_scale=k_scale.view(k_scale.shape[0], 1, 4, _POOL_PAGE),
            candidates=candidates,
            seq_lens=seq_lens,
            page_table=page_table,
            page_size=_POOL_PAGE,
            page_indices=page_indices,
            raw_indices=raw_indices,
            is_decode=True,
        )
        return {"page_indices": page_indices, "raw_indices": raw_indices}
