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


class KimiK3LayerPostBaseline(DistBaseline):
    """What vLLM launches from the attention's o_proj on in a step of few tokens."""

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

        if fn == self.run:  # without its copy to prefix: vLLM goes on with the attention's output
            fn = self._layer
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

    def run(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        out, attended = self._layer(*args, **kwargs)
        if kwargs["starts_block"]:
            kwargs["prefix"].copy_(attended)
        return out

    def _layer(
        self,
        core: torch.Tensor,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        o_weight: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        post_norm_weight: torch.Tensor,
        gate_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        down_weight: torch.Tensor,
        shared_gate_up_weight: torch.Tensor,
        shared_down_weight: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        latent_norm_weight: torch.Tensor,
        up_weight: torch.Tensor,
        top_k: int,
        beta: float,
        linear_beta: float,
        num_blocks: int,
        starts_block: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The layer's output, and the attention's, which is its prefix where it starts a block."""
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.distributed import tensor_model_parallel_all_reduce
            from vllm.model_executor.layers.fused_moe.router.gate_linear import fp32_router_gemm_dispatch_impl
            from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
            from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
            from vllm.utils.torch_utils import aux_stream, current_stream

            project = dispatch_unquantized_gemm()
            attended = tensor_model_parallel_all_reduce(project(None, core, o_weight, None))
            rows, delta = (attended, None) if starts_block else (prefix, attended)
            norms = (res_norm_weight, res_qk_weight, post_norm_weight)
            x = attn_res(rows, delta, blocks, *norms, num_blocks, -1, eps, eps)
            logits = fp32_router_gemm_dispatch_impl(x, gate_weight, False)
            latent_rows = project(None, x, down_weight, None)

            # as its SharedExperts.maybe_forward_async and wait
            second, ready, done = aux_stream(), torch.cuda.Event(), torch.cuda.Event()
            ready.record(current_stream())
            with torch.cuda.stream(second):
                ready.wait(second)
                inner = _situ(beta, linear_beta)(project(None, x, shared_gate_up_weight, None))
                shared = project(None, inner, shared_down_weight, None)
                done.record(second)
            scales = SimpleNamespace(w1_scale=w1_scale, w2_scale=w2_scale)
            fused = _routed(latent_rows, logits, expert_bias, (w1, w2), scales, (top_k, beta, linear_beta))
            done.wait(current_stream())

            normed = _rms_norm(tensor_model_parallel_all_reduce(fused), latent_norm_weight, eps)
            columns = len(up_weight)
            shared.narrow(-1, dist.get_rank() * columns, columns).addmm_(normed, up_weight.t())
            return tensor_model_parallel_all_reduce(shared), attended

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's projections and, were they spread evenly, its share of the routed experts."""
        projections = ("o_weight", "gate_weight", "down_weight", "shared_gate_up_weight")
        weights = sum(inputs[name].numel() for name in (*projections, "shared_down_weight", "up_weight"))
        expert = 2 * (inputs["w1"][0].numel() + inputs["w2"][0].numel())  # two values a byte
        return {"TFLOPS": 2 * len(inputs["core"]) * (weights + inputs["top_k"] * expert) / ms / 1e9}


def _routed(
    rows: torch.Tensor,
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor],
    scales: SimpleNamespace,
    config: tuple[int, float, float],
) -> torch.Tensor:
    """vLLM's router's choice and AITER's experts, as vLLM's AiterMxfp4Experts calls them."""
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
        AiterQuantType,
        rocm_aiter_fused_experts,
    )
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias
    from vllm.utils.system_utils import set_env_var

    top_k, beta, linear_beta = config
    route_weights, ids = fused_topk_bias(
        hidden_states=rows,
        gating_output=logits,
        scoring_func="sigmoid",
        e_score_correction_bias=expert_bias,
        topk=top_k,
        renormalize=True,
        indices_type=torch.int32,
        routed_scaling_factor=1.0,
    )
    inner = weights[0].shape[1] // 2
    # the fields it reads of its two configs, as a Kimi-K3 server of MXFP4 experts has them
    moe_config = SimpleNamespace(
        hidden_dim_unpadded=rows.shape[1],
        intermediate_size_per_partition=inner,
        intermediate_size_per_partition_unpadded=inner,
        intermediate_pad=None,
        tp_size=dist.get_world_size(),
        swiglu_limit=None,
        activation_situ_beta=beta,
        activation_situ_linear_beta=linear_beta,
    )
    quant_config = SimpleNamespace(
        w1_scale=scales.w1_scale,
        w2_scale=scales.w2_scale,
        a1_scale=None,
        a2_scale=None,
        use_mxfp4_w4a4=False,
        use_mxfp4_w4a16=True,
    )
    # AITER reads it at the call: Kimi-K3's recipe sets it
    with set_env_var("AITER_FLYDSL_STAGE2_FP8", "1"):
        return rocm_aiter_fused_experts(  # type: ignore[no-any-return]  # vLLM's
            rows,
            *weights,
            route_weights,
            ids,
            moe_config=moe_config,
            quant_type=AiterQuantType.BLOCK_1X32,
            activation=MoEActivation.SITU,
            quant_config=quant_config,
            output_dtype=rows.dtype,
        )


@functools.cache
def _situ(beta: float, linear_beta: float) -> Any:
    """vLLM's activation of the shared experts."""
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SituAndMul

    with set_current_vllm_config(VllmConfig()):
        return SituAndMul(beta=beta, linear_beta=linear_beta)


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


def _rms_norm(rows: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """vLLM's RMSNorm of the rows, by the implementation a server's config picks: AITER's."""
    # on use: AKLR also loads without vLLM
    from vllm import ir

    norm, config = _rms_norm_module(len(weight), eps)
    norm.weight.data = weight
    with (
        config.kernel_config.ir_op_priority.set_priority(),
        ir.enable_torch_wrap(config.compilation_config.ir_enable_torch_wrap),
    ):
        return norm(rows)  # type: ignore[no-any-return]  # vLLM's


@functools.cache
def _rms_norm_module(size: int, eps: float) -> tuple[Any, Any]:
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm

    config = VllmConfig()
    with torch.device("cpu"), set_current_vllm_config(config):
        return RMSNorm(size, eps=eps), config
