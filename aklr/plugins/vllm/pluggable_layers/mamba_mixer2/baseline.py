# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import statistics
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS


class MambaMixer2DecodeBaseline(Baseline):
    """vLLM's MambaMixer2.conv_ssm_forward on a step of non-speculative decode, with vLLM's default Triton
    backend, which is put back after the call.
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
        from vllm.config.mamba import MambaConfig
        from vllm.forward_context import ForwardContext, override_forward_context
        from vllm.model_executor.layers.mamba.mamba_mixer2 import (
            Mamba2AttentionMetadata,
            MambaMixer2,
            is_conv_state_dim_first,
        )
        from vllm.model_executor.layers.mamba.ops import ssu_dispatch

        rows, hidden = output.shape
        _, heads, dim, size = ssm_state.shape
        channels = conv_weight.shape[0]
        group_width = (channels - hidden) // 2
        config = MambaConfig()
        layer = SimpleNamespace(
            prefix="mixer",
            kv_cache=(conv_state if is_conv_state_dim_first() else conv_state.transpose(1, 2), ssm_state),
            cache_config=SimpleNamespace(),  # only checked for None
            num_spec=0,
            use_replayssm=False,
            tp_size=1,
            tped_intermediate_size=hidden,
            tped_conv_size=channels,
            tped_dt_size=heads,
            num_heads=heads,
            head_dim=dim,
            ssm_state_size=size,
            n_groups=group_width // size,
            activation="silu",
            is_blackwell=False,
            mamba_config=config,
            conv_weights=conv_weight,
            conv1d=SimpleNamespace(bias=conv_bias),
            A=a,
            D=d,
            dt_bias=dt_bias,
            split_hidden_states_B_C_fn=lambda xbc: xbc.split((hidden, group_width, group_width), dim=-1),
        )
        step = Mamba2AttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=rows,
            num_decode_tokens=rows,
            num_reqs=rows,
            has_initial_states_p=None,
            query_start_loc_p=None,
            state_indices_tensor_p=None,
            state_indices_tensor_d=indices,
            query_start_loc_d=None,
            num_accepted_tokens=None,
            seq_lens=indices,  # only read for prefix caching
        )
        context = ForwardContext(no_compile_layers={}, attn_metadata={"mixer": step}, slot_mapping={})
        backend = ssu_dispatch.TritonSSUBackend(config)
        with (
            mock.patch.object(ssu_dispatch, "_mamba_ssu_backend", backend),
            override_forward_context(context),
        ):
            MambaMixer2.conv_ssm_forward(layer, projected_states, output)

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
