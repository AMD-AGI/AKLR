# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import functools
import math
import statistics
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline, Performance
from aklr.core.operator.baseline import MAX_ROTATED_COPIES, REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS


class MuseSparkMoEBlockBaseline(DistBaseline):
    """vLLM's MuseSparkMoE.forward on a module that holds what a server's reads for a step this small."""

    group: ClassVar[Any] = None  # vLLM's GroupCoordinator of the ranks
    config: ClassVar[Any] = None  # the VllmConfig the modules are built under
    modules: ClassVar[dict[tuple[Any, ...], Any]] = {}
    # the router's bf16x3 planes, which vLLM splits its weight into at loading, by the weight's address, and
    # the weight, kept so that no other gets the address
    planes: ClassVar[dict[int, tuple[torch.Tensor, Any]]] = {}
    # the place of each expert on this rank, -1 for those of others, which vLLM keeps from loading too: by the
    # address of the mask, and the mask
    places: ClassVar[dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}

    @classmethod
    def setup(cls) -> None:
        with _aiter_on():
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

        cls.planes.clear()
        cls.places.clear()
        cls.modules.clear()
        parallel_state.destroy_model_parallel()
        # what destroy_distributed_environment does, but torch.distributed's own group is kept
        parallel_state._WORLD.destroy()
        parallel_state._WORLD = None
        parallel_state._NODE_COUNT = None
        cls.group = cls.config = None

    @classmethod
    def built(cls, key: tuple[Any, ...], build: Callable[[], Any]) -> Any:
        """The module built for key, built by build the first time, under the config."""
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
        return _hold(cls.built((name, rows, cols), lambda: _pooling_projection(cols, rows, name)), weight)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but captured inside the TP group's graph_capture, as a server captures."""
        # vLLM's all-reduce registers a graph's buffers in graph_capture; a graph captured outside faults.
        # Every copy is run once before, so that what vLLM derives from a weight at loading is not captured.
        from vllm.distributed.parallel_state import GraphCaptureContext

        self.planes.clear()  # of the timing before, whose weights are used no more
        self.places.clear()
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
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        pooler_weight: torch.Tensor,
        pre_norm_weight: torch.Tensor,
        expert_mask: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        post_norm_weight: torch.Tensor,
        unpooler_weight: torch.Tensor,
        top_k: int,
        division_eps: float,
        route_scale: float,
        pre_eps: float,
        pre_gain_center: float,
        post_eps: float,
        post_gain_center: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.models.muse_spark.amd.decode_moe import MuseSparkDecodeMoE
            from vllm.models.muse_spark.amd.model import MuseSparkMoE
            from vllm.models.muse_spark.amd.muse_moe_runner import MuseSparkAiterExperts
            from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm, MuseSparkRMSNormWithInputScale

            moe = self._routing_moe(
                router_weight, expert_bias, pooler_weight, top_k, division_eps, route_scale
            )
            width = pre_norm_weight.shape[0]
            moe.unpooler = self.projection("unpooler", unpooler_weight)
            moe.pre_expert_norm = _rms_norm(
                MuseSparkRMSNorm, pre_norm_weight, width, pre_eps, pre_gain_center
            )
            moe.post_expert_norm = _rms_norm(
                MuseSparkRMSNormWithInputScale, post_norm_weight, width, post_eps, post_gain_center
            )
            experts = MuseSparkAiterExperts.__new__(MuseSparkAiterExperts)
            experts.quant_config = SimpleNamespace(w1_scale=w1_scale, w2_scale=w2_scale)
            address = expert_mask.data_ptr()
            if address not in self.places:
                held = expert_mask[:-1]
                place = torch.where(held > 0, held.cumsum(0, dtype=torch.int32) - 1, -1)
                self.places[address] = (expert_mask, place)
            moe.experts = SimpleNamespace(
                routed_experts=SimpleNamespace(
                    expert_map=expert_mask,
                    _expert_map=self.places[address][1],
                    w13_weight=w1,
                    w2_weight=w2,
                    moe_config=SimpleNamespace(hidden_dim=width),
                    quant_method=SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=experts)),
                )
            )
            moe.decode_moe = MuseSparkDecodeMoE()
            tokens = hidden_states.shape[0]
            if moe.decode_moe.kernels(moe, tokens) is None:
                raise RuntimeError(f"vLLM's MuseSparkDecodeMoE has no kernels for {tokens} tokens")
            captured: list[torch.Tensor] = []
            moe.moe_router.capture_fn = captured.append  # what a server that returns the routed experts sets
            out = MuseSparkMoE.forward(moe, hidden_states)
            return out, captured[0]

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the pooler, the router, the experts of every route and the unpooler, per rank."""
        names = ("router_weight", "pooler_weight", "unpooler_weight")
        an_expert = 2 * (inputs["w1"][0].numel() + inputs["w2"][0].numel())  # two columns a byte
        routes = inputs["top_k"] / torch.distributed.get_world_size()
        work = sum(inputs[name].numel() for name in names) + an_expert * routes
        return {"TFLOPS": 2 * inputs["hidden_states"].shape[0] * work / ms / 1e9}

    def _routing_moe(
        self,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        pooler_weight: torch.Tensor,
        top_k: int,
        division_eps: float,
        route_scale: float,
    ) -> Any:
        """A MuseSparkMoE with a router and a pooler, as they are after loading."""
        from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
        from vllm.models.muse_spark.amd.model import MuseSparkMoE
        from vllm.models.muse_spark.common.moe import MuseSparkRouter

        experts, hidden = router_weight.shape
        moe = MuseSparkMoE.__new__(MuseSparkMoE)  # its constructor takes a server's config
        torch.nn.Module.__init__(moe)
        moe.top_k, moe.num_experts, moe.is_sequence_parallel = top_k, experts, False
        moe.moe_router = MuseSparkRouter(
            top_k=top_k,
            num_experts=experts,
            expert_bias=expert_bias,
            route_scale=route_scale,
            router_output_multiplier=None,  # folded into the weight
            router_score_normalization="sigmoid",
            router_score_division_eps=division_eps,
        )
        moe.pooler = self.projection("pooler", pooler_weight)
        moe.router_output_multiplier, moe._router_multiplier_folded = None, True
        moe.router = _hold(
            self.built(
                ("router", experts, hidden),
                lambda: GateLinear(
                    hidden, experts, bias=False, out_dtype=torch.float32, params_dtype=torch.float32
                ),
            ),
            router_weight,
        )
        address = router_weight.data_ptr()
        if address not in self.planes:
            MuseSparkMoE.fold_router_output_multiplier(moe)  # splits the weight, where vLLM does on this GPU
            self.planes[address] = (router_weight, getattr(moe, "_router_planes", None))
        moe._router_planes = self.planes[address][1]
        return moe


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


def _hold(module: Any, weight: torch.Tensor) -> Any:
    """The module, with weight as its own."""
    module.weight = torch.nn.Parameter(weight, requires_grad=False)
    return module


def _rms_norm(cls: Any, weight: torch.Tensor | None, size: int, eps: float, gain_center: float) -> Any:
    """A norm of vLLM's class cls holding weight, zero-centred about gain_center."""
    with torch.device("meta"):
        norm = cls(size, eps=eps, has_weight=weight is not None, zero_centered_gamma=True)
    norm.gain_center = gain_center
    return norm if weight is None else _hold(norm, weight)
