# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple

import torch
from torch.utils.weak import WeakIdKeyDictionary

from aklr.core.operator import Baseline, Performance
from aklr.plugins.sglang.models.glm53.dsa.layout import FP8, INDEX_DIM, PAGE, TOPK

KEY_BYTES = INDEX_DIM + 4  # with its scale
READ_MB = 128  # of a copy of the index cache, which the calls timed on it read; a timing has 3 copies or more


class Glm53DsaSelectVerifyBaseline(Baseline):
    """What sglang runs on gfx950 in verify and decode with SGLANG_OPT_USE_TOPK_V2=true: up to 48 rows the
    last two kernels of its fused indexer (Gfx950FusedIndexer.run), for more rows aiter's scores
    (_get_topk_paged), then its top-k v2 (_topk_transform_v2_paged).
    """

    def __init__(self) -> None:
        super().__init__()
        self._steps: Any = WeakIdKeyDictionary()  # what _step makes, by the step's page table

    def run(
        self,
        index_query: torch.Tensor,
        index_gates: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        rows_per_request: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import MAX_ROWS

        lists = torch.empty((len(seq_lens), TOPK), dtype=torch.int32, device=seq_lens.device)
        if len(seq_lens) <= MAX_ROWS:
            _select_fused(index_query, index_gates, index_k_cache, page_table, seq_lens, lists)
            return lists
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2

        step = self._steps.get(page_table)
        if step is None:
            step = self._steps[page_table] = _step(page_table, seq_lens, rows_per_request)
        scores = step.score(index_query, index_k_cache.view(-1, PAGE, 1, KEY_BYTES), index_gates)
        topk_transform_paged_v2(scores, seq_lens, page_table, lists, PAGE, step.plan)
        return lists

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, with a call for each of _other_page_tables in the place of one."""
        calls = [{"page_table": table} for table in _other_page_tables(inputs)]
        ms = super().profile(lambda **copy: [fn(**copy | call) for call in calls], inputs).ms / len(calls)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))


def _select_fused(
    query: torch.Tensor,
    gates: torch.Tensor,
    cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    lists: torch.Tensor,
) -> None:
    """The scores with their histogram, then the top-k, in the workspace that a server makes once, as wide as
    its page table.
    """
    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader
    from sglang.srt.layers.attention.dsa import gfx950_fused_indexer as fused

    rows, columns = len(seq_lens), page_table.shape[1] * PAGE
    key = fused._workspace_key(query.device, FP8)
    if key in fused._WORKSPACES and fused._WORKSPACES[key].max_cols < columns:
        del fused._WORKSPACES[key]
    fused.prealloc_workspace(device=query.device, max_cols=columns, fp8_dtype=FP8)
    space = fused._WORKSPACES[key]
    _, _, logits_kernel, topk_kernel = loader.modules()
    logits, histogram = space.logits[:rows, :columns], space.ghist[:rows]
    logits_kernel.logits_hist(
        query, cache.view(FP8), gates, seq_lens, page_table, logits, histogram, loader.LOGITS_BLOCKS_PER_ROW
    )
    topk_kernel.topk_transform(
        logits,
        seq_lens,
        page_table,
        lists,
        histogram,
        space.cursor[:rows],
        space.cand_idx[:rows],
        space.cand_val[:rows],
        loader.TOPK_G,
        PAGE,
    )


def _step(page_table: torch.Tensor, seq_lens: torch.Tensor, rows_per_request: int) -> SimpleNamespace:
    """What sglang makes once a step for all its layers: the top-k's plan, and aiter's scores with their
    schedule (paged_logits_persistent_schedule) or, in verify, with each request's length and page table
    (verify_paged_mqa_logits).
    """
    from sglang.kernels.ops.attention.dsa.paged_mqa_logits import (
        aiter_paged_mqa_logits,
        aiter_paged_mqa_logits_persistent_schedule,
        aiter_paged_mqa_logits_verify,
    )
    from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2

    rows, columns = len(seq_lens), page_table.shape[1] * PAGE
    if rows_per_request > 1:
        lens = seq_lens[rows_per_request - 1 :: rows_per_request].contiguous()
        tables = page_table[::rows_per_request].contiguous()

        def score(query: torch.Tensor, keys: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
            return aiter_paged_mqa_logits_verify(
                query,
                keys,
                gates,
                lens,
                tables,
                columns,
                q_offset=rows,
                B=len(lens),
                next_n=rows_per_request,
                kv_block_size=PAGE,
            )
    else:
        schedule = aiter_paged_mqa_logits_persistent_schedule(seq_lens, columns)
        table = page_table.detach()  # not the key of _steps, which would keep itself

        def score(query: torch.Tensor, keys: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
            return aiter_paged_mqa_logits(
                query,
                keys,
                gates,
                seq_lens,
                table,
                columns,
                preshuffle=True,
                kv_block_size=PAGE,
                persistent_schedule=schedule,
            )

    return SimpleNamespace(plan=plan_topk_v2(seq_lens), score=score)


def _other_page_tables(inputs: dict[str, Any]) -> list[torch.Tensor]:
    """Page tables like that of inputs, each with other pages of the index cache, for READ_MB of pages. So no
    call finds its keys in the GPU's cache, as in a server, whose layers have an index cache each. A
    context's pages stay in the cache's order, by which the test inputs' scores grow.
    """
    cache, page_table, step = inputs["index_k_cache"], inputs["page_table"], inputs["rows_per_request"]
    tables = page_table[::step]
    lens = inputs["seq_lens"].view(-1, step).amax(1)
    used = torch.arange(tables.shape[1]) < -(-lens[:, None] // PAGE)
    used &= lens[:, None] > step + 1  # the rows that pad a graph keep their page
    count = int(used.sum())
    if not count:
        return [page_table]
    turns = min(math.ceil(READ_MB * 2**20 / (count * cache[0].nbytes)), max(len(cache) // count, 1))
    generator = torch.Generator(device=cache.device).manual_seed(0)
    drawn = torch.randperm(len(cache), generator=generator, dtype=torch.int32)
    of_request = used.nonzero()[:, 0]
    others = []
    for turn in range(turns):
        pages = drawn[torch.arange(turn * count, (turn + 1) * count) % len(drawn)].long()
        ordered = (of_request * len(cache) + pages).sort().values % len(cache)
        table = tables.clone()
        table[used] = ordered.int()
        others.append(table.repeat_interleave(step, 0))
    return others


class _Batch(NamedTuple):
    """What a prefill works out once for all its layers."""

    lengths: torch.Tensor  # the requests'
    total: int
    longest: int
    starts: torch.Tensor  # a row's first key, and one past its last, in the buffer of all requests' keys
    ends: torch.Tensor


class Glm53DsaSelectPrefillBaseline(Baseline):
    """What sglang runs on gfx950 in a prefill (Indexer._get_topk_ragged): the requests' keys copied into one
    buffer, then, for as many rows at a time as 2 GiB of scores hold, aiter's scores of them all and sglang's
    top-k. 2 GiB is the least of the method's limits in a server with 11 GB free or more.
    """

    def __init__(self) -> None:
        super().__init__()
        self._batch: _Batch | None = None  # of the last call outside a graph

    def run(
        self,
        index_query: torch.Tensor,
        index_gates: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        row_to_request: torch.Tensor,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from aiter.ops.flydsl import flydsl_fp8_mqa_logits
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_packed_v2
        from sglang.kernels.ops.kvcache.dsa_index_k_cache import GetKAndS
        from sglang.srt.layers.attention.mqa_logits_utils import (
            MQA_LOGITS_MAX_BYTES_ROCM,
            mqa_logits_should_chunk,
        )

        if self._batch is None or not torch.cuda.is_current_stream_capturing():
            self._batch = _batch(page_table, seq_lens, row_to_request)
        lengths, total, longest, starts, ends = self._batch
        keys, scales = GetKAndS.execute(
            SimpleNamespace(index_page_size=PAGE, index_head_dim=INDEX_DIM, quant_block_size=INDEX_DIM),
            index_k_cache,
            page_table,
            lengths,
            total,
            longest,
        )
        chunked, budget = mqa_logits_should_chunk(
            num_rows=len(index_query),
            num_cols=total,
            get_budget_bytes=lambda: MQA_LOGITS_MAX_BYTES_ROCM,
            rocm=True,
        )
        at_once = max(1, budget // (total * 4)) if chunked else len(index_query)
        lists = torch.empty(len(index_query), TOPK, dtype=torch.int32, device=index_query.device)
        for first in range(0, len(index_query), at_once):
            some = slice(first, first + at_once)
            scores = flydsl_fp8_mqa_logits(
                index_query[some],
                keys.view(FP8),
                scales.view(torch.float32).squeeze(-1),
                index_gates[some],
                starts[some],
                ends[some],
                clean_logits=False,
            )
            topk_transform_packed_v2(
                scores,
                seq_lens[some],
                page_table,
                lists[some],
                PAGE,
                row_starts=starts[some],
                row_to_batch=row_to_request[some],
            )
        return lists


def _batch(page_table: torch.Tensor, seq_lens: torch.Tensor, row_to_request: torch.Tensor) -> _Batch:
    lengths = torch.zeros(len(page_table), dtype=torch.int32, device=seq_lens.device)
    lengths = lengths.scatter_reduce(0, row_to_request.long(), seq_lens, "amax")
    starts = (lengths.cumsum(0) - lengths).int()[row_to_request]
    return _Batch(lengths, int(lengths.sum()), int(lengths.max()), starts, starts + seq_lens)
