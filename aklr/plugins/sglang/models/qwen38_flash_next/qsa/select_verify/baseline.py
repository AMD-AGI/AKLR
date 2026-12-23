# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import statistics
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS

MAX_CALLS = 256  # in the graph timed, where a call reads few pages


class Qwen38QsaSelectVerifyBaseline(Baseline):
    """sglang's QSAIndexer.select_decode_tokens, the expansion of the blocks into tokens left to the attention
    as in a verify graph: the scores of every block of the longest context by TileLang, then its top-k.
    """

    def run(
        self,
        index_query: torch.Tensor,
        index_keys: torch.Tensor,
        page_table: torch.Tensor,
        block_counts: torch.Tensor,
        block_topk: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        return QSAIndexer.select_decode_tokens(
            SimpleNamespace(block_topk=block_topk),  # all it reads of the indexer when it does not expand
            index_query,
            index_keys,
            page_table,
            block_counts,
            max_model_len=page_table.shape[1] * index_keys.shape[1],
            query_positions=None,
            sequence_lengths=None,
            defer_expansion=True,
        )

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """fn(**inputs) timed as Baseline.profile times it, on _rotated's calls, not on copies of the pool."""
        calls = _rotated(inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**calls[i % len(calls)])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for call in calls:
                fn(**call)
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(calls)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))


def _rotated(inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """The inputs as many times as it takes for the pages read to fill ROTATING_BUFFER_MB, each time with
    other pages of the pool in the place of the ones given: a call finds none of its keys in the GPU's cache,
    as in serving, where each layer has a pool of its own. No more times than the pool has pages for.
    """
    pool, page_table = inputs["index_keys"], inputs["page_table"]
    used = torch.arange(page_table.shape[1]) < -(-inputs["block_counts"][:, None] // pool.shape[1])
    given, which = torch.unique(page_table[used], return_inverse=True)
    if not len(given):
        return [inputs]
    fill = math.ceil(ROTATING_BUFFER_MB * 2**20 / (len(given) * pool[0].nbytes))
    count = min(MAX_CALLS, fill, max(len(pool) // len(given), 1))
    generator = torch.Generator(device=pool.device).manual_seed(0)
    shuffled = torch.randperm(len(pool), generator=generator, dtype=torch.int32)
    calls = []
    for i in range(count):
        table = page_table.clone()
        table[used] = shuffled[i * len(given) : (i + 1) * len(given)][which]
        calls.append(inputs | {"index_query": inputs["index_query"].clone(), "page_table": table})
    return calls
