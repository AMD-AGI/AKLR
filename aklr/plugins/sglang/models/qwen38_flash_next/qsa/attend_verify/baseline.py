# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import statistics
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS

PAGE = 64  # tokens of a page of the KV cache
CALLS = 16  # in the graph timed: they read more than the GPU's cache holds


class Qwen38QsaAttendVerifyBaseline(Baseline):
    """What sglang runs in a verify graph on an AMD GPU: _forward_paged_attention of its sparse attention
    backend, which expands the blocks into tokens, copies their keys and values out of the pool and attends
    the copy in Triton; the gate by fused_sigmoid_mul; and the FP8 linear as Quark's scheme calls it, on
    aiter.
    """

    def __init__(self) -> None:
        super().__init__()
        # what the backend makes once and keeps: its copies of keys and values, and a graph's buffers by its
        # rows
        self._packed: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
        self._counts: dict[int, dict[str, torch.Tensor]] = {}

    def run(
        self,
        query: torch.Tensor,
        gate: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        req_to_token: torch.Tensor,
        row_requests: torch.Tensor,
        blocks: torch.Tensor,
        positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        o_proj_weight: torch.Tensor,
        o_proj_weight_scale: torch.Tensor,
        scaling: float,
        compress_ratio: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
        from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

        rows, topk = blocks.shape
        if rows not in self._counts:
            self._counts[rows] = {
                "fa2_valid_counts": torch.zeros(rows, dtype=torch.int32),
                "fa2_cu_seqlens_k": torch.zeros(rows + 1, dtype=torch.int32),
                "fa2_cu_seqlens_q": torch.arange(rows + 1, dtype=torch.int32),
            }
        cache = SimpleNamespace(key=lambda: key_cache, value=lambda: value_cache)
        backend = object.__new__(
            QwenSparseAttnBackend
        )  # with what the method reads, not of a server's settings
        backend.token_to_kv_pool = SimpleNamespace(layer_router=SimpleNamespace(read=lambda layer_id: cache))
        backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        backend.qsa_profile = SimpleNamespace(block_topk=topk, budget=topk * compress_ratio)
        backend.compress_ratio = compress_ratio
        backend._fa2_scratch = self._packed
        backend._cuda_graph_max_tokens = rows
        backend.forward_metadata = SimpleNamespace(
            sequence_lengths=sequence_lengths,
            row_req_pool_indices=row_requests,
            indexer_metadata=SimpleNamespace(
                decode_logical_positions=positions, get_seqlens_int32=lambda: sequence_lengths
            ),
            is_cuda_graph=True,
            **self._counts[rows],
        )
        layer = SimpleNamespace(layer_id=0, scaling=scaling)
        attention = backend._forward_paged_attention(query, layer, None, blocks)
        return apply_fp8_linear(
            fused_sigmoid_mul(attention, gate, inplace=True),
            o_proj_weight.T,
            o_proj_weight_scale,
            use_per_token_if_dynamic=True,
        )

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """fn(**inputs) timed as Baseline.profile times it, but the calls share the KV cache, each reading it
        from another page on, and the slots' table: a call finds none of its keys and values in the GPU's
        cache, as in serving, where each layer has a cache of its own.
        """
        shared = ("key_cache", "value_cache", "req_to_token")
        spare = len(inputs["key_cache"]) - PAGE * (int(inputs["req_to_token"].max()) // PAGE + 1)
        calls = []
        for i in range(CALLS):
            first = spare * i // CALLS // PAGE * PAGE
            own = {
                name: value.clone() if isinstance(value, torch.Tensor) and name not in shared else value
                for name, value in inputs.items()
            }
            calls.append(own | {name: inputs[name][first:] for name in ("key_cache", "value_cache")})
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(max(WARMUP_CALLS, CALLS)):
                fn(**calls[i % CALLS])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for call in calls:
                fn(**call)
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
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / CALLS
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))
