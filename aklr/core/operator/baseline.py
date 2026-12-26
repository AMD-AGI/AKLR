# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import math
import statistics
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.operator.utils import Hashed

ROTATING_BUFFER_MB = 1024  # inputs a timing rotates through, several times MI355X's 256 MB of cache
MAX_ROTATED_COPIES = 4096  # at the most: small inputs would need very many to fill the buffer
WARMUP_CALLS = 10
REPLAYS = 20


@dataclass(frozen=True, kw_only=True)
class Performance:
    """What profile measures: one call's milliseconds, and what the operator works out from them."""

    ms: float
    metrics: dict[str, float]


class Baseline(Hashed, ABC):
    """What the engine runs without AKLR, and how one call is timed; the kernel is timed the same way."""

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Called as the operator's function is, on its own copy of the inputs: it returns what the
        function returns and writes the inputs the function writes.
        """

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """One call of fn(**inputs) timed in a CUDA graph, which calls fn once on each of enough copies of
        inputs to fill ROTATING_BUFFER_MB, so no call finds its inputs in the cache, MAX_ROTATED_COPIES at
        the most. An operator timed otherwise overrides this.
        """
        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        # as the inputs are: a tensor's strides too, which a kernel's speed may hang on
        copies = [copy.deepcopy(inputs) for _ in range(_rotated_copies(size))]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % len(copies)])
        graph = torch.cuda.CUDAGraph()
        # captured on the stream warmed up on: some libraries keep state per stream
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**c) for c in copies]  # kept: each call writes outputs of its own, not one reused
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
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(copies)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """What the operator works out from one call's ms on inputs, e.g. TFLOPS; nothing by default."""
        return {}


def _rotated_copies(size: int) -> int:
    """How many copies of inputs of size bytes a timing rotates through."""
    return min(math.ceil(ROTATING_BUFFER_MB * 2**20 / size), MAX_ROTATED_COPIES)


class DistBaseline(Baseline):
    """What the engine runs for a DistOperator. run is called in each rank's process, every rank at once,
    between setup and teardown, in torch.distributed's group of the ranks. Every rank is given inputs of
    the same shapes, so each makes the same calls.
    """

    @classmethod
    def setup(cls) -> None:
        """Before a process's first call: what the engine sets up before its own, beyond the group, such as
        memory the ranks share. Nothing by default.
        """

    @classmethod
    def teardown(cls) -> None:
        """After a process's last call: undoes setup."""

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, on every rank at once: once its graph is captured a rank waits for the others, so
        the ranks start their replays together.
        """
        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        # as the inputs are: a tensor's strides too, which a kernel's speed may hang on
        copies = [copy.deepcopy(inputs) for _ in range(_rotated_copies(size))]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % len(copies)])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**c) for c in copies]
        del results
        torch.distributed.barrier()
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
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(copies)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))
