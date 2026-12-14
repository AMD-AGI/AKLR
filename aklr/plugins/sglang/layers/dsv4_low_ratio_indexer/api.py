# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsv4_low_ratio_indexer.contract import (
    DSV4_INDEXER_PLAIN_VERIFY,
    DSV4_INDEXER_REINDEX_VERIFY,
    DSV4_INDEXER_SOURCE_VERIFY,
)

__all__ = ["dsv4_indexer_plain_verify", "dsv4_indexer_reindex_verify", "dsv4_indexer_source_verify"]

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


@api(DSV4_INDEXER_PLAIN_VERIFY)
def dsv4_indexer_plain_verify(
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
): ...


@api(DSV4_INDEXER_REINDEX_VERIFY)
def dsv4_indexer_reindex_verify(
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
): ...


@sglang_route(f"{_LOW_RATIO}.low_ratio_index_topk_hip_decode", versions=("0.5.23", "1.0.0"))
def _low_ratio_index_topk_hip_decode(backend, layer, x, q_lora, pos, forward_batch):
    """A low-ratio indexer layer of a DSpark target verify on a page-8 index-K pool as one op call, by
    the branch sglang takes: the candidate-source layer (its logits, the candidate blocks it publishes
    and its rows' top-k), a candidate-consumer layer (the top-k among the published candidate blocks)
    or a plain one (the top-k over the whole context). The route computes the indexer query as sglang
    does; on the source layer it builds and publishes the CandidateBlocks (with its page-8 table) from
    the op's ids and lengths. Identity rows, other steps and other pools stay on sglang."""
    import importlib

    import torch

    m = importlib.import_module(_LOW_RATIO)
    common = _verify_call(m, backend, layer, pos, forward_batch)
    if isinstance(common, FallbackReason):
        return common
    indexer = layer.indexer
    two_level = indexer.is_candidate_source or indexer.uses_candidates
    if two_level and m.low_ratio_decode_rows_fit_candidate_span(backend, forward_batch):
        # every block is a candidate: the source publishes nothing, every layer runs the plain top-k
        two_level = False
    if two_level and indexer.uses_candidates:
        op, call = dsv4_indexer_reindex_verify, _reindex_call(backend, common)
    elif two_level:
        if indexer.candidate_block_size != 8:
            return FallbackReason.OUT_OF_CONTRACT
        op, call = dsv4_indexer_source_verify, _rowgroup_call(backend, layer, common)
    else:
        op, call = dsv4_indexer_plain_verify, _rowgroup_call(backend, layer, common)
    if isinstance(call, FallbackReason):
        return call
    rows = pos.shape[0]
    outputs = {}
    if op is dsv4_indexer_source_verify:
        outputs = {
            "candidate_ids": torch.empty(
                (rows, indexer.candidate_topk_blocks), dtype=torch.int32, device=pos.device
            ),
            "candidate_lens": torch.empty(rows, dtype=torch.int32, device=pos.device),
        }
    stand_ins = {
        "q_fp4": torch.empty((rows, indexer.n_heads, 64), dtype=torch.uint8, device=pos.device),
        "q_scale": torch.empty((rows, 1, 4, 16, 4), dtype=torch.uint8, device=pos.device),
        "weights": torch.empty((rows, indexer.n_heads), dtype=torch.bfloat16, device=pos.device),
    }
    reason = op.fallback_reason(**stand_ins, **call, **outputs)
    if reason is not None:
        return reason
    q_fp4, q_scale, weights = m._indexer_inputs(layer, x, q_lora, pos)
    served = op(q_fp4=q_fp4.view(torch.uint8), q_scale=q_scale, weights=weights, **call, **outputs)
    if isinstance(served, FallbackReason):
        # declined on what the stand-ins did not show (the query's dtype): sglang recomputes it
        return served
    if op is dsv4_indexer_source_verify:
        _publish_candidates(backend, layer, outputs["candidate_ids"], outputs["candidate_lens"])
    elif indexer.is_candidate_source:
        backend.candidate_masks = None
    return None


def _verify_call(m, backend, layer, pos, forward_batch):
    """What every branch takes (the pool, the index buffers), or why the layer stays on sglang: a
    target verify of rows_per_seq rows a sequence on a page-8 pool with rows that need scores."""
    import torch

    if forward_batch is None or not forward_batch.forward_mode.is_target_verify():
        return FallbackReason.OUT_OF_CONTRACT
    rows = pos.shape[0]
    rows_per_seq = getattr(backend, "speculative_num_draft_tokens", None)
    if not rows_per_seq or rows != rows_per_seq * forward_batch.batch_size:
        return FallbackReason.OUT_OF_CONTRACT
    pool = backend.token_to_kv_pool
    if not pool.low_ratio_index_k_page8(layer.layer_id):
        return FallbackReason.OUT_OF_CONTRACT
    ratio = layer.compress_ratio
    if m.low_ratio_decode_rows_are_identity(backend, forward_batch, ratio):
        return FallbackReason.OUT_OF_CONTRACT
    metadata = backend.forward_metadata
    indexer_metadata = metadata.low_ratio_indexer_metadata(ratio)
    core = metadata.core_metadata
    page_indices, raw_indices = core.sparse_page_indices(ratio), core.sparse_raw_indices(ratio)
    if (
        indexer_metadata is None
        or indexer_metadata.compressed_page_size != 64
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
        "page_indices": page_indices,
        "raw_indices": raw_indices,
        "_rows_per_seq": rows_per_seq,
        "_indexer_metadata": indexer_metadata,
    }


def _rowgroup_call(backend, layer, common):
    """The source or plain op's arguments but the query: SGLang's row-group workspace (one workspace
    row a verify row) supplies the guarded page table."""
    from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import FP4RowgroupDecodeWorkspace

    workspace = backend.forward_metadata.fp4_low_ratio_decode_workspaces.get(layer.compress_ratio)
    rows = common["page_indices"].shape[0]
    if not isinstance(workspace, FP4RowgroupDecodeWorkspace) or workspace.guarded_page_table.shape[0] != rows:
        return FallbackReason.OUT_OF_CONTRACT
    return {
        "k_payload": common["k_payload"],
        "k_scale": common["k_scale"],
        "page_table": workspace.guarded_page_table,
        "seq_lens": common["_indexer_metadata"].compressed_seq_lens,
        "rows_per_seq": common["_rows_per_seq"],
        "page_indices": common["page_indices"],
        "raw_indices": common["raw_indices"],
    }


def _reindex_call(backend, common):
    """The consumer op's arguments but the query: the page-8 table of the CandidateBlocks the source
    layer published this step (by sglang or by this route)."""
    from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import CandidateBlocks

    candidates = backend.candidate_masks
    rows = common["page_indices"].shape[0]
    if (
        not isinstance(candidates, CandidateBlocks)
        or candidates.page8 is None
        or candidates.block_size != 8
        or candidates.ids.shape[0] != rows
    ):
        return FallbackReason.OUT_OF_CONTRACT
    table = candidates.page8
    indexer_metadata = common["_indexer_metadata"]
    return {
        "k_payload": common["k_payload"],
        "k_scale": common["k_scale"],
        "cand_ids": table.ids,
        "cand_pages": table.block_tables,
        "cand_lens": table.compact_lens,
        "page_table": indexer_metadata.page_table,
        "seq_lens": indexer_metadata.compressed_seq_lens,
        "page_indices": common["page_indices"],
        "raw_indices": common["raw_indices"],
    }


def _publish_candidates(backend, layer, ids, lens):
    """The CandidateBlocks the source layer publishes, with its page-8 table, from the op's ids and
    lengths, as select_candidate_blocks_hip and with_candidate_page8_table leave them."""
    import torch
    from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (
        CandidateBlocks,
        with_candidate_page8_table,
    )

    rows = ids.shape[0]
    block_size = layer.indexer.candidate_block_size
    width = ids.shape[1] * block_size
    candidates = CandidateBlocks(
        ids=ids,
        compact_lens=lens,
        compact_page_table=torch.zeros((rows, 1), dtype=torch.int32, device=ids.device),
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
