# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload
from aklr.plugins.sglang.models.glm53.dsa.layout import (
    INDEX_DIM,
    PAGE,
    TILE,
    fp8_at_power_of_two,
    index_views,
    write_index_keys,
)

# Verify's keys and queries, in parts of N(0, 1) beside the N(0, 1) each has of its own:
TOPICS = 4  # directions that keys and queries lean to
RUN = 4  # neighbouring tokens that lean to the same topics
COMMON = 0.6  # what all keys have in common, in a key and in a query
COMMON_ALIKE = 16.0  # the same in a key of an "alike" step
PAGES_AT_ONCE = 8192  # of the index cache, drawn at a time
# Prefill's, as shares of a key's variance:
SPANS = [2**n for n in range(2, 17)]  # tokens
NEAR = 0.35  # what a key has in common with the tokens around it, an equal part for each of the SPANS
WHOLE = 0.35  # what all keys of a request have in common
BELOW = 0.55  # of the heads, those with gates below 0


class Glm53DsaSelectVerifyInitializer(Initializer):
    """Steps of the workload's traces, which are files beside this one:

        {"description": "...", "slots": 3120768, "max_pages": 16386,
         "steps": [{"rows": 24, "requests": [[6, 70116], [6, 135]]}]}

    slots is the size of the server's KV cache, max_pages that of its page table. A request [q, kv] has q
    rows, the last tokens of its context of kv. rows is the size of the CUDA graph the step runs in. The rows
    past the requests' are what sglang pads a graph with: a context of 1 token before the step, in page 0.

    A request's pages are drawn from the cache, in the cache's order, and no page is drawn twice while there
    are enough. A page table holds any pages past the context, as one that was used before does.

    Scores are like recorded ones. They grow toward the end of a context, and the highest come in runs of
    neighbours. Most are below 0, the last one selected too: half the gates are below 0, and their queries are
    like what all keys have in common. "alike": true makes a step like one of layer 1, whose keys are nearly
    one and the same: all scores are far above 0, and thousands are within 1 % of the last one selected.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        heads, step_rows = workload.axes["index_heads"], workload.inputs["rows_per_request"]
        assert isinstance(heads, FixedValue)
        assert isinstance(step_rows, ScalarValue)
        q = step_rows.value
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        topics = torch.randn(1 + TOPICS, INDEX_DIM, generator=generator)  # the first is in all keys
        groups = []
        for name in workload.traces:
            trace = json.loads((Path(__file__).parent / name).read_text())
            caches: dict[bool, torch.Tensor] = {}
            for step in trace["steps"]:
                alike = step.get("alike", False)
                if alike not in caches:
                    common = COMMON_ALIKE if alike else COMMON
                    caches[alike] = _verify_cache(trace["slots"] // PAGE, topics, common, generator)
                requests = step["rows"] // q
                query, gates = _verify_queries(requests, q, heads.size, topics, alike, generator)
                contexts = [kv for _, kv in step["requests"]]
                table = _page_table(contexts, requests, trace, generator)
                contexts += [q + (q > 1)] * (requests - len(contexts))
                last = torch.tensor(contexts, dtype=torch.int32)
                groups.append(
                    {
                        "index_query": query,
                        "index_gates": gates,
                        "index_k_cache": caches[alike],
                        "page_table": table.repeat_interleave(q, 0),
                        "seq_lens": (last[:, None] - torch.arange(q, dtype=torch.int32).flip(0)).flatten(),
                        "rows_per_request": q,
                    }
                )
        return groups


def _verify_cache(
    pages: int, topics: torch.Tensor, common: float, generator: torch.Generator
) -> torch.Tensor:
    """An index cache whose keys lean to the topics, the more the later their page."""
    cache = torch.empty(pages, PAGE * (INDEX_DIM + 4), dtype=torch.uint8)
    values, scales = index_views(cache)
    for some in torch.arange(pages).split(PAGES_AT_ONCE):
        keys = torch.randn(len(some), PAGE, INDEX_DIM, generator=generator)
        shares = torch.randn(len(some), PAGE // RUN, TOPICS, generator=generator)
        shares += (some / pages)[:, None, None]
        keys += shares.repeat_interleave(RUN, 1) @ topics[1:] * 0.2 + topics[0] * common
        codes, scales[some] = fp8_at_power_of_two(keys)
        values[some] = codes.view(len(some), PAGE // TILE, TILE, INDEX_DIM // TILE, TILE).transpose(2, 3)
    return cache


def _verify_queries(
    requests: int, q: int, heads: int, topics: torch.Tensor, alike: bool, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """The queries of requests of q rows each, which have most in common, and their gates."""
    sign = torch.where(torch.rand(heads, generator=generator) < 0.5, -1.0, 1.0)
    shares = torch.randn(requests, 1, heads, TOPICS, generator=generator).abs()
    shared = torch.randn(requests, 1, heads, INDEX_DIM, generator=generator) + shares @ topics[1:] * 0.5
    if not alike:
        shared -= sign[:, None] * topics[0] * COMMON
    queries = shared + torch.randn(requests, q, heads, INDEX_DIM, generator=generator)
    if alike:  # a head has as much of the first topic in all rows, and more where its gates are above 0
        has = queries @ topics[0] / topics[0].square().sum()
        queries += (0.105 + 0.065 * sign - has)[..., None] * topics[0]
    values, scales = fp8_at_power_of_two(queries.flatten(0, 1))
    gates = torch.randn(requests, 1, heads, generator=generator).abs().expand(-1, q, -1).flatten(0, 1)
    return values, sign * gates * scales / 16


def _page_table(
    contexts: list[int], requests: int, trace: dict[str, Any], generator: torch.Generator
) -> torch.Tensor:
    """Each request's pages [requests, max_pages]; page 0 for those that pad a graph."""
    pages = trace["slots"] // PAGE
    table = torch.zeros(requests, trace["max_pages"], dtype=torch.int32)
    drawn = torch.randperm(pages - 1, generator=generator) + 1
    first = 0
    for request, kv in enumerate(contexts):
        used = _pages(kv)
        table[request] = torch.randint(pages, (trace["max_pages"],), generator=generator)
        table[request, :used] = drawn[(first + torch.arange(used)) % len(drawn)].sort().values
        first += used
    return table


class Glm53DsaSelectPrefillInitializer(Initializer):
    """Prefills of the workload's traces, which are files beside this one:

        {"description": "...", "slots": 2097152, "steps": [{"requests": [[8192, 8192], [1530, 90412]]}]}

    slots is the size of the index cache. A request [q, kv] has q rows, the last tokens of its context of kv.
    Its pages are drawn from the cache, no page twice, and never page 0, as in sglang's pool. What no request
    wrote is random bytes. The page tables of a trace are as wide as its longest context needs, so that a CUDA
    graph of one prefill can be given another of as many rows.

    A key has something in common with the tokens around it and something with all keys of its request. The
    heads with gates above 0 look for the first; those with gates below 0 look for the second and against the
    first. The scores are then like those recorded in layers 2, 6, 38 and 74: most are below 0, and of a row's
    highest half are in the last tenth of its context, the others in a third of its pages, most of which the
    next row attends too.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        heads = workload.axes["index_heads"]
        assert isinstance(heads, FixedValue)
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        for name in workload.traces:
            trace = json.loads((Path(__file__).parent / name).read_text())
            batches = [step["requests"] for step in trace["steps"]]
            width = max(_pages(kv) for batch in batches for _, kv in batch)
            pages = trace["slots"] // PAGE
            groups += [_prefill(batch, pages, width, heads.size, generator) for batch in batches]
        return groups


def _prefill(
    batch: list[list[int]], pages: int, width: int, heads: int, generator: torch.Generator
) -> dict[str, Any]:
    cache = torch.randint(256, (pages, PAGE * (INDEX_DIM + 4)), dtype=torch.uint8, generator=generator)
    free = torch.randperm(pages - 1, generator=generator) + 1
    page_table = torch.zeros(len(batch), width, dtype=torch.int32)
    queries, gates = [], []
    for request, (q, kv) in enumerate(batch):
        own, free = free[: _pages(kv)], free[_pages(kv) :]
        page_table[request, : len(own)] = own.int()
        near = torch.zeros(kv, INDEX_DIM)
        for span in SPANS:
            near += torch.randn(-(-kv // span), INDEX_DIM, generator=generator).repeat_interleave(span, 0)[
                :kv
            ]
        near *= (NEAR / len(SPANS)) ** 0.5
        whole = torch.randn(INDEX_DIM, generator=generator) * WHOLE**0.5
        keys = near + whole + torch.randn(kv, INDEX_DIM, generator=generator) * (1 - NEAR - WHOLE) ** 0.5
        tokens = torch.arange(kv)
        write_index_keys(cache, own[tokens // PAGE] * PAGE + tokens % PAGE, *fp8_at_power_of_two(keys))
        around = near[kv - q :, None]
        below = torch.randperm(heads, generator=generator) < BELOW * heads
        wanted = torch.where(below[:, None], whole * 2 - around, around)
        query, scales = fp8_at_power_of_two(wanted + torch.randn(q, heads, INDEX_DIM, generator=generator))
        queries.append(query)
        size = torch.randn(q, heads, generator=generator).abs() * scales * (INDEX_DIM * heads) ** -0.5
        gates.append(torch.where(below, -size, size))
    return {
        "index_query": torch.cat(queries),
        "index_gates": torch.cat(gates),
        "index_k_cache": cache,
        "page_table": page_table,
        "seq_lens": torch.cat([torch.arange(kv - q, kv, dtype=torch.int32) + 1 for q, kv in batch]),
        "row_to_request": torch.cat(
            [torch.full((q,), request, dtype=torch.int32) for request, (q, _) in enumerate(batch)]
        ),
    }


def _pages(tokens: int) -> int:
    return -(-tokens // PAGE)
