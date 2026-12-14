# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_vllm_dsa_topk_merge's api, and its route around vLLM 0.35.0's ``_merge_dcp_topk_global``.

vLLM's ROCm sparse indexer (``rocm_aiter_sparse_attn_indexer``) merges each prefill chunk's local top-k over the DCP
group with ``_merge_dcp_topk_global``, which the route replaces: a call the op takes is the op's, written into
vLLM's topk_indices as vLLM's merge writes it; any other is vLLM's. Under DCP the indexer's chunks hold the same rows
on every rank, each rank its own KV shard's columns: a rank whose shard of a chunk is empty passes 0-wide logits and
no row_starts, which the op takes as 0. A rank sends about a quarter of the bytes vLLM's all-gather of every rank's
candidates does (at 8192 rows 235 MB to 940 MB).

The op's collectives wait on every rank of the group, so every rank must take the same verdict. The route decides
from what every rank has alike: the rows, topk, the DCP size and interleave, the indices' layout, whether a graph is
being captured, and the dispatcher's verdict, which the ranks agree on over the DCP group's CPU group at a key's
first call (``ranks.agreed``). What a rank has alone, its logits' width and row stride and whether vLLM passes it
row_starts, is no part of the key: the op takes any of them. It takes:

- eager calls only: inside a graph capture (vLLM's decode steps) the merge is vLLM's;
- ``MIN_ROWS`` rows or more: below it vLLM's one all-gather is faster than the op's rounds; a mixed step's decode
  rows stay under it, so the op takes prefill chunks;
- topk 2048, a DCP group of 8 that is torch.distributed's default group in rank order, interleave 1.

The op's collectives run over vLLM's DCP group (set in the serving kernel's ``GROUPS`` at its first call).
``AKLR_DISABLE=kimi_k3_vllm_dsa_topk_merge@1.0`` hands every call to vLLM."""

from __future__ import annotations

import importlib
import logging

import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.dsa_topk_merge.contract import KIMI_K3_VLLM_DSA_TOPK_MERGE

__all__ = ["MIN_ROWS", "forget", "kimi_k3_vllm_dsa_topk_merge"]

_LOGGER = logging.getLogger(__name__)
_CONTRACT = KIMI_K3_VLLM_DSA_TOPK_MERGE
_TOPK = _CONTRACT.axes["topk"].lo
_DCP = _CONTRACT.attrs["dcp_size"].default
_INTERLEAVE = _CONTRACT.attrs["cp_interleave"].default
_MAX_ROWS = _CONTRACT.axes["n_rows"].hi
# the fewest rows the route takes: at 1024 rows vLLM's all-gather (32 MB a rank) and the op's eight rounds of
# collectives take about as long
MIN_ROWS = 1024
# the DCP group's verdict by key (ranks.agreed), and the devices whose serving kernel has the DCP group set
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
_GROUPS_SET: set[tuple[torch.device, str]] = set()
_SAID: set[str] = set()


@api(KIMI_K3_VLLM_DSA_TOPK_MERGE)
def kimi_k3_vllm_dsa_topk_merge(
    logits, topk_indices, row_starts, dcp_size=8, cp_interleave=1, counts=None, storage="row_major"
): ...


def forget() -> None:
    """Forget the verdicts, the groups set and the lines logged, as in a new process. For tests, never under a
    running model."""
    _VERDICTS.clear()
    _GROUPS_SET.clear()
    _SAID.clear()


def _say(message: str, once: str) -> None:
    """``message`` on rank 0 (every rank takes the same verdicts), once a process for a key ``once``."""
    if once in _SAID:
        return
    _SAID.add(once)
    if not dist.is_initialized() or dist.get_rank() == 0:
        _LOGGER.warning("aklr DSA top-k merge %s", message)


def _declines(logits, topk_indices, topk_tokens, dcp_world_size, cp_interleave) -> str | None:
    """Why the call is not the op's to take, from what every rank has alike; None if it may be."""
    if torch.cuda.is_current_stream_capturing():
        return "inside a graph capture"
    if (topk_tokens, dcp_world_size, cp_interleave) != (_TOPK, _DCP, _INTERLEAVE):
        return f"topk {topk_tokens}, DCP {dcp_world_size}, interleave {cp_interleave}"
    rows = topk_indices.shape[0]
    if not MIN_ROWS <= rows <= _MAX_ROWS:
        return f"{rows} rows"
    if logits.dim() != 2 or logits.dtype != torch.float32 or logits.shape[0] != rows:
        return f"logits {logits.dim()}-D {logits.dtype}"
    if (
        topk_indices.dtype != torch.int32
        or topk_indices.shape[1] != _TOPK
        or not topk_indices.is_contiguous()
    ):
        return f"indices {tuple(topk_indices.shape)} {topk_indices.dtype}"
    if not dist.is_initialized() or dist.get_world_size() != _DCP:
        return "the DCP group is not torch.distributed's default group"
    return None


@vllm_route(
    "vllm.v1.attention.ops.rocm_aiter_mla_sparse.rocm_aiter_sparse_attn_indexer",
    "vllm.model_executor.layers.sparse_attn_indexer._merge_dcp_topk_global",
    versions=("0.35.0",),
)
def _merge_dcp_topk_global(
    logits,
    topk_indices,
    topk_tokens,
    dcp_rank,
    dcp_world_size,
    cp_interleave,
    row_starts=None,
    logits_dtype=torch.float32,
    num_positions=None,
    direct_max_rows=0,
):
    """The merge as kimi_k3_vllm_dsa_topk_merge's, in place in ``topk_indices``; else vLLM's."""
    from vllm.distributed.parallel_state import get_dcp_group

    why = _declines(logits, topk_indices, topk_tokens, dcp_world_size, cp_interleave)
    if why is not None:
        _say(f"declines: {why}", once=why.split(" ")[0])
        return FallbackReason.OUT_OF_CONTRACT
    dcp = get_dcp_group()
    if list(dcp.ranks) != list(range(_DCP)):
        _say("declines: the DCP group's ranks are not the default group's in order", once="ranks")
        return FallbackReason.OUT_OF_CONTRACT
    rows = topk_indices.shape[0]
    # vLLM passes no row_starts for an empty shard (its logits are 0 wide): every rank calls the op alike
    if row_starts is None:
        row_starts = torch.zeros(rows, dtype=torch.int32, device=topk_indices.device)
    (row_starts,) = ranks.aligned(row_starts.to(torch.int32).contiguous())
    call = {
        "logits": logits,
        "topk_indices": topk_indices,
        "row_starts": row_starts,
        "dcp_size": _DCP,
        "cp_interleave": _INTERLEAVE,
        # vLLM's logits rows are padded; a dense tensor's strides are strided rows' too
        "storage": "strided_rows",
    }
    key = (topk_indices.device, rows, *ranks.layout(topk_indices))
    verdict, package = ranks.agreed(kimi_k3_vllm_dsa_topk_merge, (), call, key, dcp.cpu_group, _VERDICTS)
    if verdict is not None:
        _say(f"declines {rows} rows: {verdict.value}", once=f"{verdict.value}")
        return verdict
    if (topk_indices.device, package) not in _GROUPS_SET:
        # the kernel's collectives over vLLM's DCP group: no communicator of its own
        importlib.import_module(f"{package}.kernel").GROUPS[topk_indices.device] = dcp.device_group
        _GROUPS_SET.add((topk_indices.device, package))
        _say(f"takes prefill merges of {MIN_ROWS} rows and more over the DCP group", once="takes")
    ranks.served(kimi_k3_vllm_dsa_topk_merge, (), call, "DSA top-k merge", _CONTRACT.contract_id)
    return None
