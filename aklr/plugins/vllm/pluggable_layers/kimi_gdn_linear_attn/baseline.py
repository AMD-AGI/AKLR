# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import functools
import statistics
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS

PREFIX = "model.layers.0.self_attn"  # the layer name the step's metadata is keyed by
WRITTEN = ("core_attn_out", "conv_state", "recurrent_state")


@functools.cache
def _norm(width: int, eps: float, dtype: torch.dtype) -> tuple[Any, Any]:
    """An o_norm built as the layer builds it under vLLM's default config, and vLLM's forward of its class,
    which runs vLLM's own code also where AKLR's plugin has vLLM build its subclass.
    """
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    with set_current_vllm_config(VllmConfig()):
        norm = FusedRMSNormGated(width, eps=eps, activation="sigmoid", dtype=dtype)
    return norm, FusedRMSNormGated.forward


class KimiDeltaAttentionDecodeBaseline(Baseline):
    """vLLM's KimiGatedDeltaNetAttention._forward on a layer holding the call's states, weights and o_norm,
    under a forward context whose metadata holds the call's decode step. The states are bound as views of the
    call's tensors, so vLLM's writes land in them. Its graph break runs it directly outside a vLLM capture.
    """

    def run(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        recurrent_state: torch.Tensor,
        A_log: torch.Tensor,  # vLLM's name
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        state_indices: torch.Tensor,
        num_actual_tokens: int,
        num_decodes: int,
        norm_eps: float,
        gate_lower_bound: float | None = None,
    ) -> None:
        from vllm.forward_context import override_forward_context
        from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import KimiGatedDeltaNetAttention
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

        heads, d = recurrent_state.shape[1], recurrent_state.shape[3]
        norm, norm_forward = _norm(d, norm_eps, norm_weight.dtype)
        norm.weight.data = norm_weight
        layer = SimpleNamespace(
            prefix=PREFIX,
            kv_cache=(
                conv_state if is_conv_state_dim_first() else conv_state.transpose(-1, -2),
                recurrent_state,
            ),
            conv1d=SimpleNamespace(weight=conv_weight.unsqueeze(1), bias=None),
            local_projection_size=heads * d,
            head_dim=d,
            A_log=A_log,
            dt_bias=dt_bias,
            gate_lower_bound=gate_lower_bound,
            o_norm=functools.partial(norm_forward, norm),
        )
        metadata = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=num_decodes,
            num_decode_tokens=num_decodes,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=num_actual_tokens,
            non_spec_state_indices_tensor=state_indices,
        )
        with override_forward_context(SimpleNamespace(attn_metadata={PREFIX: metadata})):  # type: ignore[arg-type]  # The replay context supplies only attn_metadata, the field _forward reads.
            KimiGatedDeltaNetAttention._forward(layer, mixed_qkv, g1, g2, beta, core_attn_out)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's graph timing, with the written tensors restored to the inputs' values before each
        warmup call and replay, outside the measured interval: each timed step starts from the same states.
        """
        group = copy.deepcopy(inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        def restore() -> None:
            for name in WRITTEN:
                group[name].copy_(inputs[name])

        events = []
        with torch.cuda.stream(stream):
            for _ in range(WARMUP_CALLS):
                restore()
                fn(**group)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fn(**group)
            for _ in range(REPLAYS):
                restore()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                events.append((start, end))
        stream.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s: the step's rows read and written once, and each written slot's states read and written."""
        count = inputs["num_actual_tokens"]
        rows = inputs["mixed_qkv"][:count].nbytes + inputs["g2"][:count].nbytes
        rows += sum(inputs[name][0, :count].nbytes for name in ("g1", "beta", "core_attn_out"))
        written = int((inputs["state_indices"][:count] != 0).sum())
        states = written * 2 * (inputs["conv_state"][0].nbytes + inputs["recurrent_state"][0].nbytes)
        return {"GB/s": (rows + states) / ms / 1e6}
