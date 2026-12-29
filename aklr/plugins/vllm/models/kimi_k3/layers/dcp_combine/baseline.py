# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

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


class KimiK3DCPCombineBaseline(DistBaseline):
    """vLLM's dcp_a2a_lse_reduce."""

    group: ClassVar[Any] = None  # vLLM's GroupCoordinator of the ranks

    @classmethod
    def setup(cls) -> None:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
            from vllm.distributed import parallel_state

            ranks = dist.get_world_size()
            config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=ranks))
            with torch.device("cpu"), set_current_vllm_config(config):
                parallel_state.init_distributed_environment(
                    ranks, dist.get_rank(), local_rank=torch.cuda.current_device()
                )
                parallel_state.initialize_model_parallel(ranks)
            cls.group = parallel_state.get_tp_group()

    @classmethod
    def teardown(cls) -> None:
        from vllm.distributed import parallel_state

        parallel_state.destroy_model_parallel()
        # what destroy_distributed_environment does, but torch.distributed's own group is kept
        parallel_state._WORLD.destroy()
        parallel_state._WORLD = None
        parallel_state._NODE_COUNT = None
        cls.group = None

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but captured inside the TP group's graph_capture, as a server captures."""
        # vLLM's all-reduce registers a graph's buffers in graph_capture; a graph captured outside faults.
        # Every copy is run once before, so that what vLLM derives from a weight at loading is not captured.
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

    def run(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        # on use: AKLR also loads without vLLM
        from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

        dcp_a2a_lse_reduce(
            partials, lse, type(self).group, seq_lens=seq_lens, query_start_loc=query_start_loc, out=out
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB of partials merged a second, every rank's."""
        return {"GB/s": inputs["partials"].numel() * 2 * dist.get_world_size() / ms / 1e6}


class KimiK3DCPCombineGateBaseline(KimiK3DCPCombineBaseline):
    """vLLM's dcp_a2a_v_up_proj_lse_reduce, then its product with the gate."""

    def run(  # type: ignore[override]  # the other operator's inputs
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        w_uv: torch.Tensor,
        gate: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.v1.attention.ops.dcp import dcp_a2a_v_up_proj_lse_reduce

            merged = torch.empty_like(out)
            dcp_a2a_v_up_proj_lse_reduce(
                partials,
                lse,
                w_uv,
                merged,
                type(self).group,
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
            )
            torch.mul(merged, gate.sigmoid(), out=out)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's projections."""
        return {"TFLOPS": 2 * len(inputs["partials"]) * inputs["w_uv"].numel() / ms / 1e9}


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
