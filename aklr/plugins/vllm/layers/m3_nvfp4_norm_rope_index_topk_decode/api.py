# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""m3_nvfp4_norm_rope_index_topk_decode: vLLM's ``MiniMaxM3SparseAttention._norm_rope_nvfp4_insert`` (the
Gemma norm and RoPE of q, k, the index q and the index k, the NVFP4 K/V and index-K page inserts) and then its decode
indexer's scores and top 16 (``m3_nvfp4_index_topk_decode``'s stretch) as one op, at the c1 / c2 calls: 8 and 16
verify rows, a pure decode step, a layer that runs its own index top-k.

The insert route defers the insert: it launches nothing, allocates the q and index-q vLLM's method would have, and
hands them back unwritten, the call kept under (the index query's buffer, the layer's index cache). The decode
indexer's top-k route (the one route on vLLM's top-k, in one group with this route) finds it through its own deferred
score call (whose query is that index query) and hands both to this op, whose one launch writes q, the K/V and index-K
pages and the top-k; where the op does not serve, vLLM's insert runs on the kept call first, and then whatever the
indexer runs. Every route that hands a call back to vLLM's scorer, push or top-k runs a kept insert first
(``flush``), so the pages are always written before they are read.

An insert is deferred and taken within one forward: an eager step's, or a FULL graph's capture (c1's and c2's verify
steps replay vLLM's uniform decode graphs, captured whole: the indexer runs inside them, and the graph records the
op's launch). A PIECEWISE graph's insert stays vLLM's: its attention runs in an eager break at every replay, on the
replayed step's metadata, while the insert is recorded with the capture's. Its 8- and 16-token graphs are captured on
a dummy batch of one token a request, which vLLM counts as decode rows, and replay mixed and prefill steps of up to
8 and 16 tokens; an insert deferred there would be written by no route on a prefill alone."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.layers.m3_nvfp4_norm_rope_index_topk_decode.contract import (
    M3_NVFP4_NORM_ROPE_INDEX_TOPK_DECODE,
)

__all__ = ["flush", "forget", "m3_nvfp4_norm_rope_index_topk_decode", "take"]

_CALLER = "vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention.forward"
_INSERT = "vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention._norm_rope_nvfp4_insert"
_VERSIONS = ("0.35.0", "0.36.0")
_GROUP = "m3_nvfp4_index_topk_decode"  # the decode indexer's: its top-k route takes this op's calls
_ROWS = (8, 16)  # c1 / c2: 1 or 2 requests of 8 verify rows

# kept inserts by (the index query's data pointer, the layer's index cache's data pointer): the index query's buffer
# alone can be the same memory for two layers of one graph, the index cache is each layer's own
_KEPT: dict[tuple[int, int], dict] = {}


@api(M3_NVFP4_NORM_ROPE_INDEX_TOPK_DECODE)
def m3_nvfp4_norm_rope_index_topk_decode(
    qkv,
    q_norm_weight,
    k_norm_weight,
    index_q_norm_weight,
    index_k_norm_weight,
    cos_sin_cache,
    positions,
    slot_mapping,
    index_slot_mapping,
    kv_cache,
    index_cache,
    k_scale,
    v_scale,
    block_table,
    seq_lens,
    init_blocks=0,
    local_blocks=1,
    max_seq_len=0,
    eps=1e-6,
    q_out=None,
    index_q_out=None,
    topk_idx=None,
): ...


def forget() -> None:
    """Forget every kept insert: for a model reloaded in the process and for tests, never under a running step."""
    _KEPT.clear()


def _pure_decode(layer) -> bool:
    """Whether this step of the layer is decode rows alone (a prefill's scores read the prefill's keys later), outside
    a PIECEWISE graph."""
    from vllm.forward_context import get_forward_context, in_piecewise_cudagraph

    if in_piecewise_cudagraph():
        return False
    md = get_forward_context().attn_metadata
    if not isinstance(md, dict) or layer.layer_name not in md:
        return False
    main = md[layer.layer_name]
    return getattr(main, "num_prefills", 1) == 0


@vllm_route(_CALLER, _INSERT, versions=_VERSIONS, group=_GROUP)
def _norm_rope_nvfp4_insert(self, qkv, positions, slot_mapping, index_slot_mapping):
    """The insert deferred to the top-k route: q and index q allocated as vLLM's method does, nothing written. Another
    row count, a mixed step, a PIECEWISE graph's step, or a layer that reuses another's top-k stays vLLM's at once."""
    rows = qkv.shape[0]
    if rows not in _ROWS or getattr(self, "skip_index_topk", True) or not _pure_decode(self):
        return FallbackReason.OUT_OF_CONTRACT
    q = qkv.new_empty((rows, self.q_size))
    index_q = qkv.new_empty((rows, self.index_q_size), dtype=self.indexer.index_cache.query_dtype)
    index_cache = self.indexer.index_cache.kv_cache
    _KEPT[(index_q.data_ptr(), index_cache.data_ptr())] = {
        "layer": self,
        "qkv": qkv,
        "positions": positions,
        "slot_mapping": slot_mapping,
        "index_slot_mapping": index_slot_mapping,
        "q": q,
        "index_q": index_q,
    }
    return q, index_q


def _key(q_idx: torch.Tensor, index_cache: torch.Tensor) -> tuple[int, int]:
    return q_idx.data_ptr(), index_cache.data_ptr()


def _run_vllm_insert(kept: dict) -> None:
    """vLLM's insert on a kept call, into the q and index q this route handed the forward."""
    from vllm.models.minimax_m3.amd.ops.norm_rope_nvfp4_insert.host import (
        minimax_m3_norm_rope_nvfp4_insert,
    )

    layer = kept["layer"]
    minimax_m3_norm_rope_nvfp4_insert(
        kept["qkv"],
        layer.q_norm.weight,
        layer.k_norm.weight,
        layer.index_q_norm.weight,
        layer.index_k_norm.weight,
        layer.rotary_emb.cos_sin_cache,
        kept["positions"],
        kept["slot_mapping"],
        kept["index_slot_mapping"],
        layer.kv_cache,
        layer.indexer.index_cache.kv_cache,
        layer._k_scale,
        layer._v_scale,
        kept["q"],
        kept["index_q"],
        num_heads=layer.num_heads,
        num_kv_heads=layer.num_kv_heads,
        num_index_heads=layer.num_idx_heads,
        eps=layer.q_norm.variance_epsilon,
    )


def flush(q_idx: torch.Tensor | None = None, index_cache: torch.Tensor | None = None) -> None:
    """vLLM's insert on the call kept for this index query and index cache, before vLLM reads the pages; with no
    query, every call kept."""
    if not _KEPT:
        return
    if q_idx is not None and index_cache is not None:
        kept = _KEPT.pop(_key(q_idx, index_cache), None)
        if kept is not None:
            _run_vllm_insert(kept)
        return
    for key in list(_KEPT):
        _run_vllm_insert(_KEPT.pop(key))


def take(call: dict, topk_idx: torch.Tensor) -> FallbackReason | None:
    """The op on the decode indexer's deferred score ``call`` and the insert kept for its query: None once launched;
    else vLLM's insert ran (or nothing was kept), and the reason, the indexer's own path to follow."""
    kept = _KEPT.pop(_key(call["q_idx"], call["index_cache"]), None) if _KEPT else None
    if kept is None:
        return FallbackReason.OUT_OF_CONTRACT
    layer = kept["layer"]
    rows = call["q_idx"].shape[0]
    served = m3_nvfp4_norm_rope_index_topk_decode(
        qkv=kept["qkv"],
        q_norm_weight=layer.q_norm.weight,
        k_norm_weight=layer.k_norm.weight,
        index_q_norm_weight=layer.index_q_norm.weight,
        index_k_norm_weight=layer.index_k_norm.weight,
        cos_sin_cache=layer.rotary_emb.cos_sin_cache,
        positions=kept["positions"],
        slot_mapping=kept["slot_mapping"],
        index_slot_mapping=kept["index_slot_mapping"],
        kv_cache=layer.kv_cache,
        index_cache=call["index_cache"],
        k_scale=layer._k_scale.view(1),  # vLLM's scales are 0-dim buffers
        v_scale=layer._v_scale.view(1),
        block_table=call["block_table"],
        seq_lens=call["seq_lens"][: rows // 8],
        init_blocks=int(call["init_blocks"]),
        local_blocks=int(call["local_blocks"]),
        max_seq_len=int(call["max_seq_len"]),
        eps=float(layer.q_norm.variance_epsilon),
        q_out=kept["q"].view(rows, -1, 128),
        index_q_out=kept["index_q"].view(rows, -1, 128),
        topk_idx=topk_idx,
    )
    if not isinstance(served, FallbackReason):
        return None
    _run_vllm_insert(kept)
    return served
