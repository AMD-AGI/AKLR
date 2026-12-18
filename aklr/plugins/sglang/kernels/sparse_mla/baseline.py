# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS, Performance

MAX_COPIES = 1024  # calls in the graph timed: enough where a call reads little KV, and fills no buffer


class SparseMlaFwdBaseline(Baseline):
    """sglang's triton_sparse_mla_fwd."""

    def run(self, **inputs: Any) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd

        return triton_sparse_mla_fwd(**inputs)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """fn(**inputs) timed as Baseline.profile times it, but on rotated's copies, not on copies of the
        inputs whole: with the KV cache copied there would be one or two, read from the GPU's cache every
        time, and a replay of so few calls is mostly the replay's own cost.
        """
        copies = self.rotated(inputs)
        count = len(copies)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % count])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**copy) for copy in copies]
        del results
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
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / count
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def rotated(self, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        """The inputs as many times as it takes for the KV entries the calls read to fill
        ROTATING_BUFFER_MB, each time reading entries no other does: a call then finds none of its entries
        in the GPU's cache, as a layer's call does in serving, the other layers having run in between. What
        matters is how much KV a call reads, not how large the cache is: the entries it lists, counted
        once where rows list the same, as the tokens of a request do. The cache is the server's one, so all
        share it; the queries and indices are a step's own, so each has its own, indices the same rows
        listing the same entries as given, but other entries: a stretch of one shuffling of the cache's. No
        more times than the cache has entries for; a cache with fewer than one call reads gives one copy,
        reading the entries given.
        """
        cache, indices = inputs["kv"], inputs["indices"]
        listed = indices >= 0
        given, which = torch.unique(indices[listed], return_inverse=True)
        entries = given.shape[0]  # a call reads
        own = cache.shape[0] // entries  # calls the cache has entries for, each its own
        fill = math.ceil(ROTATING_BUFFER_MB * 2**20 / (entries * cache[0].nbytes))
        count = min(MAX_COPIES, fill, max(own, 1))
        generator = torch.Generator(device=cache.device).manual_seed(0)
        shuffled = torch.randperm(cache.shape[0], generator=generator, device=cache.device, dtype=torch.int32)
        d_v = inputs["q_nope"].shape[-1]
        copies = []
        for i in range(count):
            its = indices.clone()
            if i < own:
                its[listed] = shuffled[i * entries : (i + 1) * entries][which]
            # the two parts of one tensor, as sglang passes them
            q = torch.cat([inputs["q_nope"], inputs["q_rope"]], dim=-1)
            copies.append(inputs | {"q_nope": q[..., :d_v], "q_rope": q[..., d_v:], "indices": its})
        return copies
