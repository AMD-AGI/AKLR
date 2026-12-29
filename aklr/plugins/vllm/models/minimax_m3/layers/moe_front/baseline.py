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


class MiniMaxM3MoEFrontBaseline(DistBaseline):
    """What vLLM runs for the front."""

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
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        eps: float,
        top_k: int,
        route_scale: float,
    ) -> tuple[torch.Tensor, ...]:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.models.minimax_m3.amd.glue import kernel
            from vllm.models.minimax_m3.amd.glue.decode import WIDTHS

            rows, hidden = hidden_states.shape
            experts = router_weight.shape[0]
            built_for = (
                kernel.TP,
                kernel.HIDDEN,
                kernel.EXPERTS,
                kernel.TOPK,
                kernel.EPS,
                kernel.ROUTED_SCALE,
            )
            ranks = torch.distributed.get_world_size()
            if rows not in WIDTHS or (ranks, hidden, experts, top_k, eps, route_scale) != built_for:
                return _one_by_one(
                    hidden_states, residual, norm_weight, router_weight, expert_bias, eps, top_k, route_scale
                )
            glue = _decode_glue(type(self).group, rows)
            width = glue.bufs[rows]
            weights = (norm_weight, router_weight, expert_bias)
            width.compiled(*glue._args(width, hidden_states, residual, *weights, 1))
            routes = (width.ids, width.w, width.sids, width.sw, width.seids, width.nv)
            return (width.res_out, width.xn, width.xq, width.xsc, *routes, width.moe_buf)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of a rank's rows summed."""
        return {"GB/s": inputs["hidden_states"].nbytes / ms / 1e6}


@functools.cache
def _decode_glue(group: Any, rows: int) -> Any:
    """vLLM's decode glue set up for one row count, on every rank at once."""
    from vllm.models.minimax_m3.amd.glue.decode import DecodeGlue

    glue = DecodeGlue((rows,), group, torch.device("cuda", torch.cuda.current_device()))
    glue.setup()
    return glue


def _one_by_one(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    eps: float,
    top_k: int,
    route_scale: float,
) -> tuple[torch.Tensor, ...]:
    """The calls of MiniMaxM3DecoderLayer.forward and of MiniMaxM3MoE.forward down to the experts'."""
    from aiter import biased_grouped_topk
    from aiter.fused_moe import moe_sorting
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.models.minimax_m3.amd.ops import gemma_fused_add_rmsnorm_mxfp8_and_bf16

    rows, hidden = hidden_states.shape
    x_q, x_scale, normed, residual_out = gemma_fused_add_rmsnorm_mxfp8_and_bf16(
        tensor_model_parallel_all_reduce(hidden_states), residual, norm_weight, eps
    )
    logits = torch.nn.functional.linear(normed.float(), router_weight)
    weights = torch.empty((rows, top_k), dtype=torch.float32, device=normed.device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=normed.device)
    biased_grouped_topk(logits, expert_bias, weights, ids, 1, 1, True, route_scale)
    entries = moe_sorting(ids, weights, router_weight.shape[0], hidden, normed.dtype, block_size=16)
    return (residual_out, normed, x_q, x_scale, ids, weights, *entries[:5])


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
