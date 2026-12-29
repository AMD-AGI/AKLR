# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import functools
import math
import statistics
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import MAX_ROTATED_COPIES, REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS


class KimiK3DSAIndexerKVBaseline(Baseline):
    """vLLM's GEMM of an unquantized linear layer, once for each weight."""

    def run(
        self, x: torch.Tensor, k_weight: torch.Tensor, v_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

            gemm = dispatch_unquantized_gemm()
            return gemm(None, x, k_weight, None), gemm(None, x, v_weight, None)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, but every graph of the process is captured on one stream."""
        size = sum(value.nbytes for value in inputs.values())
        count = min(math.ceil(ROTATING_BUFFER_MB * 2**20 / size), MAX_ROTATED_COPIES)
        copies = [copy.deepcopy(inputs) for _ in range(count)]
        stream = _capture_stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % count])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**c) for c in copies]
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

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the two products."""
        columns = inputs["k_weight"].numel() + inputs["v_weight"].numel()
        return {"TFLOPS": 2 * len(inputs["x"]) * columns / ms / 1e9}


@functools.cache
def _capture_stream() -> torch.cuda.Stream:
    """The one stream every graph of the process is captured on."""
    # vLLM's wvSplitKrc keeps a workspace for each stream a graph is captured on and raises at the ninth.
    return torch.cuda.Stream()


@contextmanager
def _aiter_on() -> Iterator[None]:
    """AITER on in vLLM, as in the servers the operators are for; the environment is put back after."""
    # on use: AKLR also loads without vLLM
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.utils.system_utils import set_env_var

    # vLLM caches what it reads: restore the environment, then refresh the cache
    with ExitStack() as stack:
        stack.callback(rocm_aiter_ops.refresh_env_variables)
        stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
        rocm_aiter_ops.refresh_env_variables()
        yield
