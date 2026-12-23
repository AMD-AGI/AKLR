# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS


class MambaMixer2DecodeBaseline(Baseline):
    """Replay vLLM 0.35 MambaMixer2.conv_ssm_forward's two native decode calls.

    The only consumed metadata for non-speculative decode is the state index column.
    Invoke the selected Triton backend directly without installing a global SSU backend.
    """

    def run(
        self,
        projected_states: torch.Tensor,
        output: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        indices: torch.Tensor,
        conv_weight: torch.Tensor,
        a: torch.Tensor,
        d: torch.Tensor,
        dt_bias: torch.Tensor,
        conv_bias: torch.Tensor | None = None,
    ) -> None:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
        from vllm.model_executor.layers.mamba.ops.mamba_ssm import selective_state_update

        rows, hidden = output.shape
        _, heads, dim, size = ssm_state.shape
        channels = conv_weight.shape[0]
        xbc, dt = projected_states[:, hidden:].split((channels, heads), dim=-1)
        convolved = causal_conv1d_update(
            xbc, conv_state, conv_weight, conv_bias, "silu", conv_state_indices=indices, max_query_len=1
        )
        group_width = (channels - hidden) // 2
        x, b, c = convolved.split((hidden, group_width, group_width), dim=-1)
        selective_state_update(
            ssm_state,
            x.view(rows, heads, dim),
            dt.unsqueeze(-1).expand(-1, -1, dim),
            a[:, None, None].expand(-1, dim, size),
            b.view(rows, -1, size),
            c.view(rows, -1, size),
            D=d[:, None].expand(-1, dim),
            dt_bias=dt_bias[:, None].expand(-1, dim),
            dt_softplus=True,
            state_batch_indices=indices,
            dst_state_batch_indices=indices,
            out=output.view(rows, heads, dim),
        )

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """Restore every writable input before each graph replay, outside the measured interval."""
        group = copy.deepcopy(inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        def restore() -> None:
            for name in ("projected_states", "conv_state", "ssm_state", "output"):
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
