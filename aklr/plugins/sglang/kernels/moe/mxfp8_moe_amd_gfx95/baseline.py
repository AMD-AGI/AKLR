# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS, Performance

MIN_COPIES = 16  # calls in the graph timed, at the least: a replay of fewer is much the replay's own cost
WEIGHTS = ("w13", "w13_scale", "w2", "w2_scale")


class FusedMoeMxfp8NativeBaseline(Baseline):
    """sglang's fused_moe_mxfp8_native."""

    def run(self, **inputs: Any) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95 import fused_moe_mxfp8_native

        return fused_moe_mxfp8_native(**inputs)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """fn(**inputs) timed as Baseline.profile times it, but on rotated's copies, not on copies of the
        inputs whole: the weights copied, there would be one or two.
        """
        copies = self.rotated(inputs)
        count = len(copies)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(WARMUP_CALLS):
                fn(**copies[i % count])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**copy) for copy in copies]
        del results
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

    def rotated(self, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        """The inputs as many times as it takes for what the calls read to fill ROTATING_BUFFER_MB, MIN_COPIES
        at the least. The weights are the layer's, so all share them, and a call reads those of the experts
        its tokens are routed to. The rows and routes are a step's own, so each has its own: the routes as
        given, but to other experts, the experts renamed by a shuffling, so a call seldom finds its experts'
        weights in the GPU's cache, as a layer's call does not in serving, the other layers having run in
        between.
        """
        ids = inputs["topk_ids"]
        experts = inputs["w13"].shape[0]
        read = sum(inputs[name][0].nbytes for name in WEIGHTS) * ids.unique().numel()
        read += sum(inputs[name].nbytes for name in ("hidden_states", "topk_weights", "topk_ids"))
        count = max(MIN_COPIES, math.ceil(ROTATING_BUFFER_MB * 2**20 / read))
        generator = torch.Generator(device=ids.device).manual_seed(0)
        copies = []
        for _ in range(count):
            renamed = torch.randperm(experts, generator=generator, device=ids.device, dtype=ids.dtype)
            copies.append(
                inputs
                | {
                    "hidden_states": inputs["hidden_states"].clone(),
                    "topk_weights": inputs["topk_weights"].clone(),
                    "topk_ids": renamed[ids.long()],
                }
            )
        return copies
