# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import functools
import math
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, ROTATING_BUFFER_MB


class Qwen38HyperConnectionBaseline(Baseline):
    """The two calls sglang's Qwen4ExpModel makes between two blocks, of sglang's own GatedResiduals: the
    block's combine_and_normalize, then the next block's mix.

    sglang's write-back takes the normalized streams the block's input was mixed of and works its gates out
    of them; the operator is given the gates' logits. So the write-back is passed streams made to have these
    logits, and the logits the operator returns are worked out after the two calls. Neither is in what
    profile times.
    """

    def run(self, **inputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mixed_input, (new_residual, normed, _) = _sglang_calls(**inputs)()
        logits = torch.nn.functional.linear(normed.float(), inputs["inject_weight"].float())
        return mixed_input, new_residual, logits / inputs["inject_logits"].shape[1]

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, with two differences. run is timed as its two calls alone. Every copy of the
        inputs is called once before the capture: sglang packs a layer's weights at its first call.
        """
        size = sum(value.nbytes for value in inputs.values() if isinstance(value, torch.Tensor))
        copies = [copy.deepcopy(inputs) for _ in range(math.ceil(ROTATING_BUFFER_MB * 2**20 / size))]
        calls = [
            _sglang_calls(**each) if fn == self.run else functools.partial(fn, **each) for each in copies
        ]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for call in calls:
                call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [call() for call in calls]  # kept: each call writes outputs of its own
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
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(calls)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))


def _sglang_calls(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    inject_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    inject_weight: torch.Tensor,
) -> Callable[[], tuple[torch.Tensor, tuple[torch.Tensor, ...]]]:
    """The two calls, ready to make, on tensors as sglang holds them; what they return is mix's."""
    # on use: AKLR also loads without sglang
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    streams = inject_logits.shape[1]
    config = HyperConnectionConfig(
        hc_count=streams,
        hidden_size=block_output.shape[1],
        params_dtype=torch.bfloat16,
        hc_lowrank=down_weight.shape[0],
        rms_norm_eps=eps,
        hc_per_branch_norm=True,
    )
    with torch.device("meta"):
        block, following = GatedResidual(config), GatedResidual(config)

    # sglang's logit is normed @ weight.T / streams. Two columns that the weight's row adds up hold it: a bf16
    # and the rest of it
    products = inject_logits * streams
    normed, weight = torch.zeros_like(residual), torch.zeros_like(inject_weight)
    normed[:, :streams] = products
    normed[:, streams : 2 * streams] = products - normed[:, :streams].float()
    diagonal = torch.arange(streams, device=weight.device)
    weight[diagonal, diagonal] = weight[diagonal, streams + diagonal] = 1

    def held(value: torch.Tensor) -> torch.nn.Parameter:
        return torch.nn.Parameter(value, requires_grad=False)

    block.block_inject_weight.weight = held(weight)
    following.hc_norm.weight = held(norm_weight)
    following.input_mix_weight_down.weight = held(down_weight)
    following.input_mix_weight_up.weight = held(up_weight)

    def calls() -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        written, normalized = block.combine_and_normalize(
            block_output, (residual, normed, None), following.hc_norm
        )
        return following.mix(written, normalized_input=normalized)

    return calls
