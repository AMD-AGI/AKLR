# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsv4_indexer_source.contract import DSV4_INDEXER_SOURCE_VERIFY

__all__ = ["dsv4_indexer_source_verify"]

_LOW_RATIO = "sglang.srt.layers.attention.dsv4.low_ratio_backend_hip"


@api(DSV4_INDEXER_SOURCE_VERIFY)
def dsv4_indexer_source_verify(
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
    candidate_lens,
): ...


@sglang_route(f"{_LOW_RATIO}.low_ratio_index_topk_hip_decode", versions=("0.5.23",))
def _low_ratio_index_topk_hip_decode(backend, layer, x, q_lora, pos, forward_batch):
    """The candidate-source layer of a DSpark target verify on a page-8 index-K pool as one op call:
    its logits, the candidate blocks it publishes and its rows' top-k. The route computes the indexer
    query as sglang does, and builds and publishes the CandidateBlocks (with its page-8 table) from the
    op's ids and lengths. Every other layer and step stays on sglang."""
    import importlib

    import torch

    m = importlib.import_module(_LOW_RATIO)
    call = _source_call(m, backend, layer, pos, forward_batch)
    if isinstance(call, FallbackReason):
        return call
    rows = pos.shape[0]
    ids = torch.empty((rows, layer.indexer.candidate_topk_blocks), dtype=torch.int32, device=pos.device)
    lens = torch.empty(rows, dtype=torch.int32, device=pos.device)
    stand_ins = {
        "q_fp4": torch.empty((rows, layer.indexer.n_heads, 64), dtype=torch.uint8, device=pos.device),
        "q_scale": torch.empty((rows, 1, 4, 16, 4), dtype=torch.uint8, device=pos.device),
        "weights": torch.empty((rows, layer.indexer.n_heads), dtype=torch.bfloat16, device=pos.device),
    }
    reason = dsv4_indexer_source_verify.fallback_reason(
        **stand_ins, **call, candidate_ids=ids, candidate_lens=lens
    )
    if reason is not None:
        return reason
    q_fp4, q_scale, weights = m._indexer_inputs(layer, x, q_lora, pos)
    served = dsv4_indexer_source_verify(
        q_fp4=q_fp4.view(torch.uint8),
        q_scale=q_scale,
        weights=weights,
        **call,
        candidate_ids=ids,
        candidate_lens=lens,
    )
    if isinstance(served, FallbackReason):
        # declined on what the stand-ins did not show (the query's dtype): sglang recomputes it
        return served
    from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
        CandidateBlocks,
        with_candidate_page8_table,
    )

    block_size = layer.indexer.candidate_block_size
    width = ids.shape[1] * block_size
    candidates = CandidateBlocks(
        ids=ids,
        compact_lens=lens,
        compact_page_table=torch.zeros((rows, 1), dtype=torch.int32, device=pos.device),
        compact_page_size=1 << (width - 1).bit_length(),
        block_size=block_size,
    )
    indexer_metadata = backend.forward_metadata.low_ratio_indexer_metadata(layer.compress_ratio)
    backend.candidate_masks = with_candidate_page8_table(
        candidates,
        indexer_metadata.compressed_seq_lens,
        indexer_metadata.page_table,
        page_size=indexer_metadata.compressed_page_size,
    )
    return None


def _source_call(m, backend, layer, pos, forward_batch):
    """The op's arguments but the query for this call, or why it stays on sglang: only the
    candidate-source branch of a target verify (one sequence's rows consecutive, one row-group
    workspace row a row) on a page-8 pool, with the candidate selection's 8-key blocks."""
    import torch
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import FP4RowgroupDecodeWorkspace

    if forward_batch is None or not forward_batch.forward_mode.is_target_verify():
        return FallbackReason.OUT_OF_CONTRACT
    indexer, ratio = layer.indexer, layer.compress_ratio
    if not indexer.is_candidate_source or indexer.uses_candidates or indexer.candidate_block_size != 8:
        return FallbackReason.OUT_OF_CONTRACT
    rows = pos.shape[0]
    rows_per_seq = getattr(backend, "speculative_num_draft_tokens", None)
    if not rows_per_seq or rows != rows_per_seq * forward_batch.batch_size:
        return FallbackReason.OUT_OF_CONTRACT
    pool = backend.token_to_kv_pool
    if not pool.low_ratio_index_k_page8(layer.layer_id):
        return FallbackReason.OUT_OF_CONTRACT
    if m.low_ratio_decode_rows_are_identity(
        backend, forward_batch, ratio
    ) or m.low_ratio_decode_rows_fit_candidate_span(backend, forward_batch):
        return FallbackReason.OUT_OF_CONTRACT
    metadata = backend.forward_metadata
    indexer_metadata = metadata.low_ratio_indexer_metadata(ratio)
    workspace = metadata.fp4_low_ratio_decode_workspaces.get(ratio)
    core = metadata.core_metadata
    page_indices, raw_indices = core.sparse_page_indices(ratio), core.sparse_raw_indices(ratio)
    if (
        indexer_metadata is None
        or indexer_metadata.compressed_page_size != 64
        or not isinstance(workspace, FP4RowgroupDecodeWorkspace)
        or workspace.guarded_page_table.shape[0] != rows
        or raw_indices is None
        or not page_indices.is_contiguous()
        or not raw_indices.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    k_payload = pool.get_index_k_fp4_payload_buffer(layer.layer_id)
    k_scale = pool.get_index_k_fp4_scale_buffer(layer.layer_id)
    return {
        "k_payload": k_payload.view(torch.uint8).view(k_payload.shape[0], -1),
        "k_scale": k_scale.view(k_scale.shape[0], -1),
        "page_table": workspace.guarded_page_table,
        "seq_lens": indexer_metadata.compressed_seq_lens,
        "rows_per_seq": rows_per_seq,
        "page_indices": page_indices,
        "raw_indices": raw_indices,
    }
