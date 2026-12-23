# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import functools
import math
import os
import statistics
import tempfile
import types
from collections.abc import Callable
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import MAX_ROTATED_COPIES, REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS

# Where the layer is built: its weights are replaced by a call's at once, so they take no GPU memory.
HOST = torch.device("cpu")
# the inputs a call writes: conv_state shifts again at each call, so a replay starts from a restored one
WRITTEN = ("output", "conv_state")


class ShortConvDecodeBaseline(Baseline):
    """vLLM's ShortConv.forward_cuda, the method torch.ops.vllm.short_conv runs on ROCm, on a layer of
    vLLM's built at tensor parallel size 1 with unquantized projections, holding the call's weights and
    conv_state as its kv_cache[0], in a forward context holding vLLM's ShortConvAttentionMetadata of a
    decode-only step: num_decodes and num_decode_tokens the call's decodes, state_indices_tensor_d its
    state_indices as a column, and no prefill, speculative or checkpoint fields. forward_cuda reads nothing
    else of the step. in_proj and out_proj run vLLM's own forward of their class, even where AKLR's plugin
    has vLLM build its subclass.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
        conv_state: torch.Tensor,
        state_indices: torch.Tensor,
        in_proj_weight: torch.Tensor,
        conv_weight: torch.Tensor,
        out_proj_weight: torch.Tensor,
        in_proj_bias: torch.Tensor | None = None,
        conv_bias: torch.Tensor | None = None,
        out_proj_bias: torch.Tensor | None = None,
    ) -> None:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm.forward_context import create_forward_context, override_forward_context
            from vllm.model_executor.layers.mamba.short_conv import ShortConv
            from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata

            has_bias = in_proj_bias is not None
            layer, config = _layer(conv_weight.shape[0], conv_weight.shape[1], has_bias)
            layer.in_proj.weight.data = in_proj_weight
            layer.conv.weight.data = conv_weight.unsqueeze(1)
            layer.out_proj.weight.data = out_proj_weight
            if has_bias:
                layer.in_proj.bias.data = in_proj_bias
                layer.conv.bias.data = conv_bias
                layer.out_proj.bias.data = out_proj_bias
            layer.kv_cache = (conv_state,)
            decodes = state_indices.shape[0]
            step = ShortConvAttentionMetadata(
                num_prefills=0,
                num_prefill_tokens=0,
                num_decodes=decodes,
                num_decode_tokens=decodes,
                num_reqs=decodes,
                has_initial_states_p=None,
                query_start_loc_p=None,
                state_indices_tensor_p=None,
                state_indices_tensor_d=state_indices.unsqueeze(1),
                query_start_loc_d=None,
                num_accepted_tokens=None,
                seq_lens=None,  # not read by forward_cuda
            )
            with override_forward_context(create_forward_context({layer.prefix: step}, config)):
                ShortConv.forward_cuda(layer, hidden_states, output)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's: one call timed in a CUDA graph that calls fn once on each of enough copies of inputs
        to fill ROTATING_BUFFER_MB, MAX_ROTATED_COPIES at the most. Before each replay, outside the timed
        interval, every copy's output and conv_state are restored to inputs', so each replay times one step
        from the same state.
        """
        size = sum(value.nbytes for value in inputs.values() if isinstance(value, torch.Tensor))
        count = min(math.ceil(ROTATING_BUFFER_MB * 2**20 / size), MAX_ROTATED_COPIES)
        copies = [copy.deepcopy(inputs) for _ in range(count)]

        def restore() -> None:
            for group in copies:
                for name in WRITTEN:
                    group[name].copy_(inputs[name])

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % count])
            graph = torch.cuda.CUDAGraph()
            # captured on the stream warmed up on: some libraries keep state per stream
            with torch.cuda.graph(graph, stream=stream):
                for group in copies:
                    fn(**group)
        torch.cuda.current_stream().wait_stream(stream)
        restore()
        graph.replay()  # untimed, as Baseline's first replay
        events = []
        for _ in range(REPLAYS):
            restore()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            events.append((start, end))
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / count
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s: the weights, the decode rows of hidden_states and output, and the states of the slots
        other than vLLM's null block 0 read and written.
        """
        decodes = inputs["state_indices"].shape[0]
        weights = sum(inputs[name].nbytes for name in ("in_proj_weight", "conv_weight", "out_proj_weight"))
        rows = inputs["hidden_states"][:decodes].nbytes * 2
        live = int((inputs["state_indices"] != 0).sum())
        states = inputs["conv_state"][0].nbytes * live * 2
        return {"GB/s": (weights + rows + states) / ms / 1e6}


@functools.cache
def _layer(dim: int, width: int, has_bias: bool) -> tuple[Any, Any]:
    """A layer of vLLM's ShortConv of this dim and L_cache, built under a default config on
    HOST at tensor parallel size 1, with the config. Where there is no TP group, one of a single GPU is set
    up, as a server's single-GPU worker sets it up. in_proj and out_proj forward as vLLM's own classes.
    """
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear
    from vllm.model_executor.layers.mamba.short_conv import ShortConv
    from vllm.platforms import current_platform

    config = VllmConfig()
    with HOST, set_current_vllm_config(config):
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
        layer = ShortConv(
            SimpleNamespace(conv_L_cache=width, conv_bias=has_bias),
            dim,
            layer_idx=0,
            prefix=f"aklr.short_conv_decode.{dim}.{width}.{has_bias}",
        )
    layer.in_proj.forward = types.MethodType(MergedColumnParallelLinear.forward, layer.in_proj)
    layer.out_proj.forward = types.MethodType(RowParallelLinear.forward, layer.out_proj)
    return layer, config
