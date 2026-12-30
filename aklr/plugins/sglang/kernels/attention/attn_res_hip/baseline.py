# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS, Performance

CACHED_MB = 128  # half of MI355X's 256 MB of cache
CALLS = 32  # in the graph timed: a replay of fewer is much the replay's own cost


class AttnResHipBaseline(Baseline):
    """sglang's attn_res_hip."""

    def run(self, **inputs: Any) -> None:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.attn_res_hip import attn_res_hip

        attn_res_hip(**inputs)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """Whether the bank is in the GPU's 256 MB of cache is what lies between two reads of it, at TP8.

        Without an addend it is the attention's read, after the MoE, which reads 320 MB of weights for 8
        tokens and 2 GB for many: the bank is out, and Baseline.profile times it so. With one it is the MLP's,
        after the attention, some 120 MB: the bank is in, so CALLS calls are timed on no more copies than
        CACHED_MB holds, one at the least.
        """
        if inputs["addend"] is None:
            return super().profile(fn, inputs)
        size = sum(value.nbytes for value in inputs.values() if isinstance(value, torch.Tensor))
        copies = [copy.deepcopy(inputs) for _ in range(min(CALLS, max(1, CACHED_MB * 2**20 // size)))]
        calls = [copies[i % len(copies)] for i in range(CALLS)]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**calls[i])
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
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / CALLS
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))
