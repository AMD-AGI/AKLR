# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import copy
import functools
import math
import os
import statistics
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any, ClassVar

import torch
import torch.distributed as dist

from aklr.core.operator import Baseline, DistBaseline, Performance
from aklr.core.operator.baseline import MAX_ROTATED_COPIES, REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS

# Where vLLM's layers are built: their own weights are replaced by a call's at once, so they take no GPU
# memory. A server's worker also builds what it does not place on a device on the CPU.
HOST = torch.device("cpu")


class ReplicatedLinearBaseline(Baseline):
    """vLLM's ReplicatedLinear.forward on a layer of vLLM's built with UnquantizedLinearMethod for the
    call's shapes and dtype, holding the call's weight and bias. Which GEMM vLLM runs is its own pick, by
    the GPU, the shapes and VLLM_ROCM_USE_SKINNY_GEMM, with AITER on.
    """

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        skip_bias_add: bool,
        return_bias: bool,
        quant_method: str,
    ) -> Any:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.model_executor.layers.linear import ReplicatedLinear

            layer = _replicated_layer(weight.shape, weight.dtype, bias is not None)
            _hold(layer, weight, bias)
            # vLLM's class's own function: where AKLR's plugin has vLLM build its subclass, not AKLR's forward
            return ReplicatedLinear.forward(layer, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        return _tflops(inputs["x"], inputs["weight"], ms)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        return _profile(self, fn, inputs, capture=lambda stream: contextlib.nullcontext(), together=False)


class _TensorParallelBaseline(DistBaseline):
    """What the column- and row-parallel baselines share: vLLM's TP group of the ranks, set up as a
    server sets up its own, the layers built in it, and timing inside the group's graph capture.
    """

    group: ClassVar[Any] = None  # vLLM's GroupCoordinator of the ranks
    config: ClassVar[Any] = None  # the VllmConfig the layers are built under
    layers: ClassVar[dict[tuple[Any, ...], Any]] = {}

    @classmethod
    def setup(cls) -> None:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
            from vllm.distributed import parallel_state

            ranks = dist.get_world_size()
            cls.config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=ranks))
            with HOST, set_current_vllm_config(cls.config):
                parallel_state.init_distributed_environment(
                    ranks, dist.get_rank(), local_rank=torch.cuda.current_device()
                )
                parallel_state.initialize_model_parallel(ranks)
            cls.group = parallel_state.get_tp_group()

    @classmethod
    def teardown(cls) -> None:
        from vllm.distributed import parallel_state

        cls.layers.clear()
        parallel_state.destroy_model_parallel()
        # what destroy_distributed_environment does, but torch.distributed's own group is kept
        parallel_state._WORLD.destroy()
        parallel_state._WORLD = None
        parallel_state._NODE_COUNT = None
        cls.group = cls.config = None

    @classmethod
    def built(cls, key: tuple[Any, ...], build: Callable[[], Any]) -> Any:
        """The layer built for key, built by build the first time, on HOST under the config."""
        from vllm.config import set_current_vllm_config

        if key not in cls.layers:
            with HOST, set_current_vllm_config(cls.config):
                cls.layers[key] = build()
        return cls.layers[key]

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but captured as a server captures its graphs: inside its TP group's
        graph_capture, where vLLM's custom all-reduce registers the buffers a graph uses.
        """
        from vllm.distributed.parallel_state import GraphCaptureContext

        group = type(self).group
        return _profile(
            self,
            fn,
            inputs,
            capture=lambda stream: group.graph_capture(GraphCaptureContext(stream)),
            together=True,
        )


class ColumnParallelLinearBaseline(_TensorParallelBaseline):
    """vLLM's ColumnParallelLinear.forward, which its subclasses in linear.py inherit, on a layer of vLLM's
    built with UnquantizedLinearMethod for the call's shapes, dtype and settings in the TP group of the
    ranks (TP disabled where tp_size is 1), holding the call's weight and bias. Which GEMM and which
    all-gather vLLM runs are its own picks.
    """

    def run(
        self,
        input_: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        skip_bias_add: bool,
        gather_output: bool,
        tp_size: int,
        return_bias: bool,
        quant_method: str,
    ) -> Any:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.model_executor.layers.linear import ColumnParallelLinear

            n, k = weight.shape
            layer = self.built(
                ("column", n, k, weight.dtype, bias is not None, gather_output, tp_size),
                lambda: ColumnParallelLinear(
                    k,
                    n * tp_size,
                    bias=bias is not None,
                    gather_output=gather_output,
                    params_dtype=weight.dtype,
                    disable_tp=tp_size == 1,
                ),
            )
            _hold(layer, weight, bias)
            return ColumnParallelLinear.forward(layer, input_)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        return _tflops(inputs["input_"], inputs["weight"], ms)


class RowParallelLinearBaseline(_TensorParallelBaseline):
    """vLLM's RowParallelLinear.forward on a layer of vLLM's built with UnquantizedLinearMethod for the
    call's shapes, dtype and settings in the TP group of the ranks (TP disabled where tp_size is 1),
    holding the call's weight and bias. Which GEMM and which all-reduce vLLM runs are its own picks.
    """

    def run(
        self,
        input_: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        input_is_parallel: bool,
        skip_bias_add: bool,
        reduce_results: bool,
        tp_size: int,
        return_bias: bool,
        quant_method: str,
    ) -> Any:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.model_executor.layers.linear import RowParallelLinear

            n, k = weight.shape
            layer = self.built(
                ("row", n, k, weight.dtype, bias is not None, input_is_parallel, reduce_results, tp_size),
                lambda: RowParallelLinear(
                    k * tp_size,
                    n,
                    bias=bias is not None,
                    input_is_parallel=input_is_parallel,
                    params_dtype=weight.dtype,
                    reduce_results=reduce_results,
                    disable_tp=tp_size == 1,
                ),
            )
            _hold(layer, weight, bias)
            return RowParallelLinear.forward(layer, input_)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        return _tflops(inputs["input_"], inputs["weight"], ms)


def _hold(layer: Any, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
    """Points the layer's weight and bias at the call's: a layer is one for every call of its kind."""
    layer.weight.data = weight
    if bias is not None:
        layer.bias.data = bias


def _tflops(rows: torch.Tensor, weight: torch.Tensor, ms: float) -> dict[str, float]:
    """This rank's GEMM: rows' tokens by weight's output and input features."""
    n, k = weight.shape
    return {"TFLOPS": 2 * rows.shape[0] * n * k / ms / 1e9}


@functools.cache
def _replicated_layer(shape: torch.Size, dtype: torch.dtype, has_bias: bool) -> Any:
    """A layer of vLLM's ReplicatedLinear, unquantized, its weight of this shape and dtype. It is built
    under a default config. vLLM asks which GPU of the model's the process is: where there is no group,
    one of a single GPU is set up.
    """
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.platforms import current_platform

    with HOST, set_current_vllm_config(VllmConfig()):
        try:
            parallel_state.get_tp_group()
        except AssertionError:  # vLLM's way of telling there is no group
            handle, store = tempfile.mkstemp()  # the group's store: a file, for one process
            os.close(handle)
            parallel_state.init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{store}",
                local_rank=torch.cuda.current_device(),
                backend=current_platform.dist_backend,
            )
            parallel_state.initialize_model_parallel(1, 1)
        n, k = shape
        return ReplicatedLinear(k, n, bias=has_bias, params_dtype=dtype)


@functools.cache
def _capture_stream() -> torch.cuda.Stream:
    """The one stream every graph of the process is captured on. vLLM's wvSplitKrc keeps a workspace for
    each stream a graph is captured on, 8 at the most, and raises at the ninth.
    """
    return torch.cuda.Stream()


def _profile(
    baseline: Baseline,
    fn: Callable[..., Any],
    inputs: dict[str, Any],
    capture: Callable[[torch.cuda.Stream], contextlib.AbstractContextManager[Any]],
    together: bool,
) -> Performance:
    """As Baseline's profile, but every graph captured on _capture_stream inside capture(stream), and the
    ranks waiting for each other before the replays where together.
    """
    size = sum(value.nbytes for value in inputs.values() if isinstance(value, torch.Tensor))
    count = min(math.ceil(ROTATING_BUFFER_MB * 2**20 / size), MAX_ROTATED_COPIES)
    copies = [copy.deepcopy(inputs) for _ in range(count)]
    stream = _capture_stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(WARMUP_CALLS):
            fn(**copies[i % len(copies)])
    graph = torch.cuda.CUDAGraph()
    with capture(stream), torch.cuda.graph(graph, stream=stream):
        results = [fn(**c) for c in copies]  # kept: each call writes outputs of its own, not one reused
    del results
    if together:
        dist.barrier()
    graph.replay()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(REPLAYS)
    ]
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(copies)
    return Performance(ms=ms, metrics=baseline.metrics(inputs, ms))
