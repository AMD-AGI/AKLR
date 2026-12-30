# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI
# Applies to the route's split of a step into its decode and prefill segments, each served or left to vLLM on its
# own, and the operands it hands over, adapted from kernels created by OpenAI.

from __future__ import annotations

import logging

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.msa.contract import MINIMAX_M3_MSA_DECODE, MINIMAX_M3_MSA_PREFILL

__all__ = ["minimax_m3_msa_decode", "minimax_m3_msa_prefill"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
# whether any layer of a model reuses another layer's selection (vLLM's skip_index_topk), by its layer dict
_REUSES: dict[int, bool] = {}
# the indexer the ops are: MiniMax-M3's top-16 of 128-token blocks by the max score, its own block forced
_SELECTION = (16, 128, 0, 1, "max")


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a call back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr minimax_m3 msa route falls back: %s", reason)


@api(MINIMAX_M3_MSA_DECODE)
def minimax_m3_msa_decode(
    q,
    index_q,
    index_k_cache,
    k_cache,
    v_cache,
    index_block_table,
    block_table,
    seq_lens,
    k_scale,
    v_scale,
    query_len=1,
    sm_scale=128**-0.5,
    out=None,
    topk_ids=None,
): ...


@api(MINIMAX_M3_MSA_PREFILL)
def minimax_m3_msa_prefill(
    q,
    index_q,
    index_k_cache,
    k_cache,
    v_cache,
    index_block_table,
    block_table,
    query_start,
    seq_lens,
    k_scale,
    v_scale,
    sm_scale=128**-0.5,
    out=None,
    topk_ids=None,
): ...


def _vllms_layer(self, index_query, output, out_q):
    """Why the layer's call stays vLLM's whole, else None: what the ops do not state. The layer's paths first, then,
    on the MSA indexer and the AITER attend, their heads and selection."""
    paths = (
        ("the MXFP8 output for o_proj", out_q is not None or output is None),
        ("a layer reusing another's selection", self.skip_index_topk or index_query is None),
        ("not the AITER sparse attend", not self.use_aiter_sparse_pa),
        (
            "an indexer that emits no page table",
            not self.indexer_emits_table or self.sparse_bt_buffer is None,
        ),
        ("the context-parallel indexer", self.indexer_cp),
        ("no shared top-k buffer", self.topk_indices_buffer is None),
    )
    failed = [name for name, bad in paths if bad]
    if not failed:
        indexer, impl = self.indexer.impl, self.impl
        heads = (impl.num_kv_heads, indexer.num_index_heads, impl.head_size, indexer.index_head_dim)
        selection = (
            indexer.topk_blocks,
            indexer.block_size,
            indexer.init_blocks,
            indexer.local_blocks,
            indexer.score_type,
        )
        shapes = (
            ("no fp8 KV cache", not impl.use_fp8_kv),
            ("heads", heads != (1, 1, 128, 128)),
            ("selection", selection != _SELECTION),
        )
        failed = [name for name, bad in shapes if bad]
    return f"out of contract ({', '.join(failed)})" if failed else None


def _reuses_selection(layers) -> bool:
    """Whether a layer of the model reads the selection or the page table another layer left (vLLM's
    skip_index_topk, under use_index_cache): the ops leave the page table unwritten."""
    key = id(layers)
    if key not in _REUSES:
        _REUSES[key] = any(getattr(layer, "skip_index_topk", False) for layer in layers.values())
    return _REUSES[key]


def _vllms_segment(self, segment, main, index, query, index_query, output, k_cache, v_cache):
    """vLLM's own calls for one segment of the step: those ``MiniMaxM3IndexerMSAImpl.forward`` and
    ``MiniMaxM3SparseAiterPAImpl.forward`` make for its rows."""
    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
        minimax_m3_sparse_attn_decode_aiter,
        minimax_m3_sparse_attn_prefill_aiter,
    )

    indexer, impl = self.indexer.impl, self.impl
    nd, n = main.num_decode_tokens, main.num_actual_tokens
    iq = index_query[:n].view(-1, indexer.num_index_heads, indexer.index_head_dim)
    q = query[:n].view(-1, impl.num_heads, impl.head_size)
    out = output[:n].view(-1, impl.num_heads, impl.head_size)
    topk, kv = self.topk_indices_buffer, indexer.index_cache.kv_cache
    scales = {"k_scale": self._k_scale, "v_scale": self._v_scale}
    if segment == "decode":
        d = main.decode
        sparse_bt, sparse_ctx = indexer._table_rows(0, nd)
        indexer._decode(
            iq[:nd], kv, index.decode, topk[:, :nd, :], d.page16_block_table, sparse_bt, sparse_ctx
        )
        minimax_m3_sparse_attn_decode_aiter(
            q[:nd],
            k_cache,
            v_cache,
            topk[:, :nd, :],
            d.block_table,
            d.seq_lens,
            impl.num_kv_heads,
            impl.scale,
            out[:nd],
            decode_query_len=d.decode_query_len,
            sparse_block_table=sparse_bt,
            sparse_context_lens=sparse_ctx,
            **scales,
        )
    else:
        p = main.prefill
        sparse_bt, sparse_ctx = indexer._table_rows(nd, n)
        indexer._prefill(
            iq[nd:],
            kv,
            index.prefill,
            topk[:, nd:n, :],
            p.page16_block_table,
            sparse_bt,
            sparse_ctx,
            index.prefill_num_valid_pages,
            index.prefill_row_req_id,
            index.prefill_kv_lens,
        )
        minimax_m3_sparse_attn_prefill_aiter(
            q[nd:],
            k_cache,
            v_cache,
            topk[:, nd:n, :],
            p.block_table,
            p.query_req_id,
            p.query_abs_pos,
            impl.num_kv_heads,
            impl.scale,
            out[nd:],
            sparse_bt=sparse_bt,
            sparse_ctx=sparse_ctx,
            **scales,
        )


def _segment_calls(self, main, index, query, index_query, output):
    """(segment, op, call) of each segment the step has: its rows of vLLM's tensors, as views."""
    impl = self.impl
    nd, n = main.num_decode_tokens, main.num_actual_tokens
    k_cache, v_cache = self.get_aiter_sparse_pa_kv_cache()
    common = {
        "index_k_cache": self.indexer.impl.index_cache.kv_cache,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "k_scale": self._k_scale.reshape(1),
        "v_scale": self._v_scale.reshape(1),
        "sm_scale": impl.scale,
    }
    q = query[:n].view(-1, impl.num_heads, impl.head_size)
    out = output[:n].view(-1, impl.num_heads, impl.head_size)
    rows = self.topk_indices_buffer[0]
    calls = []
    if main.num_decodes > 0:
        d = main.decode
        call = {
            "q": q[:nd],
            "index_q": index_query[:nd],
            "index_block_table": index.decode.block_table,
            "block_table": d.block_table,
            "seq_lens": d.seq_lens,
            "query_len": d.decode_query_len,
            "out": out[:nd],
            "topk_ids": rows[:nd],
            **common,
        }
        calls.append(("decode", minimax_m3_msa_decode, call))
    if main.num_prefills > 0:
        p = main.prefill
        call = {
            "q": q[nd:],
            "index_q": index_query[nd:n],
            "index_block_table": index.prefill.block_table,
            "block_table": p.block_table,
            "query_start": p.cu_seqlens_q,
            "seq_lens": p.seq_lens,
            "out": out[nd:],
            "topk_ids": rows[nd:n],
            **common,
        }
        calls.append(("prefill", minimax_m3_msa_prefill, call))
    return calls, (k_cache, v_cache)


@vllm_route(
    "vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention.forward",
    "vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention._run_attention",
    versions=("0.35.0", "0.36.0"),
)
def _run_attention(self, query, index_query, output, out_q=None, out_scale=None):
    """MiniMax-M3's MSA attention on ROCm, the MSA indexer with the AITER sparse attend (fp8 KV in the shuffled
    page-16 layout, fp8 index cache): the indexer's block scores and top-k and the attend, for a step's decode rows
    (minimax_m3_msa_decode) and its prefill rows (minimax_m3_msa_prefill). Each segment the op declines runs vLLM's
    own calls for it, so a mixed step whose one segment is a Point still gains; where neither is, vLLM's
    _run_attention runs whole. Returns vLLM's output, the attention written into it, and the selection in vLLM's
    shared top-k buffer as vLLM's indexer leaves it.

    The ops leave the attend's page table (vLLM's sparse_bt / sparse_ctx buffers) unwritten: within a call only the
    attend reads it, and a layer reusing another's selection (skip_index_topk) would read it later, so a model with
    such a layer stays vLLM's. Also vLLM's: the MXFP8 output for o_proj (out_q), the context-parallel indexer, the
    NVFP4 and the native paths, any head or selection shape but MiniMax-M3's at TP4 or more (one KV head and one
    index head a rank), the memory-profiling run (no metadata), and a PIECEWISE graph, whose capture breaks out to
    vLLM's eager call."""
    why = _vllms_layer(self, index_query, output, out_q)
    if why is not None:
        _once(why)
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.forward_context import get_forward_context

    context = get_forward_context()
    metadata = context.attn_metadata
    if not isinstance(metadata, dict):
        return FallbackReason.OUT_OF_CONTRACT
    if getattr(context.cudagraph_runtime_mode, "name", None) == "PIECEWISE":
        _once("a PIECEWISE graph: vLLM's capture runs its call eagerly at every replay")
        return FallbackReason.OUT_OF_CONTRACT
    if _reuses_selection(context.no_compile_layers):
        _once("a layer of the model reuses another layer's selection (skip_index_topk)")
        return FallbackReason.OUT_OF_CONTRACT
    main = metadata[self.layer_name]
    index = metadata[self.indexer.index_cache.prefix]
    if (index.num_decode_tokens, index.num_actual_tokens) != (main.num_decode_tokens, main.num_actual_tokens):
        _once("the index cache's step split otherwise than the attend's")
        return FallbackReason.OUT_OF_CONTRACT
    calls, (k_cache, v_cache) = _segment_calls(self, main, index, query, index_query, output)
    reasons = [op.fallback_reason(**call) for _, op, call in calls]
    if all(reason is not None for reason in reasons):
        return reasons[0] if reasons else FallbackReason.NO_WORKLOAD
    for (segment, op, call), reason in zip(calls, reasons, strict=True):
        result = reason if reason is not None else op(**call)
        if isinstance(result, FallbackReason):
            _vllms_segment(self, segment, main, index, query, index_query, output, k_cache, v_cache)
    return output
