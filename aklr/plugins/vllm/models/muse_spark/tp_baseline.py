# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the baselines of Muse Spark's blocks that several GPUs compute together share."""

import copy
import functools
import math
import statistics
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any, ClassVar

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline, Performance
from aklr.core.operator.baseline import MAX_ROTATED_COPIES, REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS


class MuseSparkTpBaseline(DistBaseline):
    """vLLM's TP group of the ranks, set up as a server sets up its own, the modules built in it, and timing
    inside the group's graph capture.
    """

    group: ClassVar[Any] = None  # vLLM's GroupCoordinator of the ranks
    config: ClassVar[Any] = None  # the VllmConfig the modules are built under
    modules: ClassVar[dict[tuple[Any, ...], Any]] = {}

    @classmethod
    def setup(cls) -> None:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
            from vllm.distributed import parallel_state

            ranks = dist.get_world_size()
            cls.config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=ranks))
            with torch.device("cpu"), set_current_vllm_config(cls.config):
                parallel_state.init_distributed_environment(
                    ranks, dist.get_rank(), local_rank=torch.cuda.current_device()
                )
                parallel_state.initialize_model_parallel(ranks)
            cls.group = parallel_state.get_tp_group()

    @classmethod
    def teardown(cls) -> None:
        from vllm.distributed import parallel_state

        cls.modules.clear()
        parallel_state.destroy_model_parallel()
        # what destroy_distributed_environment does, but torch.distributed's own group is kept
        parallel_state._WORLD.destroy()
        parallel_state._WORLD = None
        parallel_state._NODE_COUNT = None
        cls.group = cls.config = None

    @classmethod
    def built(cls, key: tuple[Any, ...], build: Callable[[], Any]) -> Any:
        """The module built for key, built by build the first time, under the config. It is built on the CPU:
        a call's weights replace its own at once, so they take no GPU memory.
        """
        from vllm.config import set_current_vllm_config

        if key not in cls.modules:
            with torch.device("cpu"), set_current_vllm_config(cls.config):
                cls.modules[key] = build()
        return cls.modules[key]

    @classmethod
    def projection(cls, name: str, weight: torch.Tensor) -> Any:
        """vLLM's pooler or unpooler holding weight."""
        from vllm.models.muse_spark.amd.model import _pooling_projection

        rows, cols = weight.shape
        return hold(cls.built((name, rows, cols), lambda: _pooling_projection(cols, rows, name)), weight)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but captured as a server captures its graphs, inside its TP group's
        graph_capture: vLLM's all-reduce registers the buffers a graph uses there, and one captured outside
        faults. Every copy is run once before the capture, so that what vLLM derives from a weight at loading
        is not captured.
        """
        from vllm.distributed.parallel_state import GraphCaptureContext

        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        count = min(math.ceil(ROTATING_BUFFER_MB * 2**20 / size), MAX_ROTATED_COPIES)
        copies = [copy.deepcopy(inputs) for _ in range(count)]
        stream = _capture_stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(max(WARMUP_CALLS, count)):
                fn(**copies[i % count])
        graph = torch.cuda.CUDAGraph()
        with (
            type(self).group.graph_capture(GraphCaptureContext(stream)),
            torch.cuda.graph(graph, stream=stream),
        ):
            results = [fn(**c) for c in copies]
        del results
        dist.barrier()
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


@functools.cache
def _capture_stream() -> torch.cuda.Stream:
    """The one stream every graph of the process is captured on. vLLM's wvSplitKrc keeps a workspace for
    each stream a graph is captured on, 8 at the most, and raises at the ninth.
    """
    return torch.cuda.Stream()


@contextmanager
def aiter_on() -> Iterator[None]:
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


def hold(module: Any, weight: torch.Tensor) -> Any:
    """The module, with weight as its own."""
    module.weight = torch.nn.Parameter(weight, requires_grad=False)
    return module


def rms_norm(cls: Any, weight: torch.Tensor | None, size: int, eps: float, gain_center: float) -> Any:
    """A norm of vLLM's class cls holding weight, zero-centred about gain_center."""
    with torch.device("meta"):
        norm = cls(size, eps=eps, has_weight=weight is not None, zero_centered_gamma=True)
    norm.gain_center = gain_center
    return norm if weight is None else hold(norm, weight)
