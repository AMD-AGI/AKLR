# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload
from aklr.plugins.sglang.models.qwen38_flash_next.moe.reference import FP4_VALUES, GROUP, TILE

# a token's routed experts' logits are drawn in this span and the others' are 0: no rounding changes a route
ROUTE_LOGITS = (2.5, 4.5)


class Qwen38MoEMxfp4Initializer(Initializer):
    """A layer's weights, the same for every count of tokens of a workload, and hidden states for each.

    The counts are the workload's own if fixed, else those of its traces: files beside this one, a list of
    points such as [{"m": 1280}, {"m": 1536}]. Everything else is to be fixed.

    The weights of the gate and of the shared expert's are N(0, 0.02) in bf16. Hidden states are N(0, 1) but
    for their part in the gate's rows' span, which gives each token top_k experts of its own draw
    (ROUTE_LOGITS), routes with a margin no rounding crosses. An expert's weight is MXFP4 as sglang holds it
    for aiter: random codes, two a byte, shuffled and marked as shuffle_weight leaves them; scale bytes, one
    per 32 values of a row, in e8m0_shuffle's order, that make the values' mean square 1 / fan-in times a
    quarter to 4. The last intermediate_pad of an expert's gate rows, up rows and down columns are 0, codes
    and scale bytes, as sglang's loader pads a checkpoint.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed: dict[str, Any] = {}
        for name, value in (workload.axes | workload.inputs).items():
            if isinstance(value, FixedValue):
                fixed[name] = value.size
            elif isinstance(value, ScalarValue):
                fixed[name] = value.value
        counts = [
            point["m"]
            for trace in workload.traces
            for point in json.loads((Path(__file__).parent / trace).read_text())
        ] or [fixed["m"]]
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        n, k, top_k, pad = (fixed[name] for name in ("n", "k", "top_k", "intermediate_pad"))
        gate = torch.randn(n, k, generator=generator) * 0.02
        shared_gate = torch.randn(1, k, generator=generator) * 0.02
        experts = _experts(fixed["e"], k, fixed["g"] // 2, pad, generator)
        onto = torch.linalg.solve(gate @ gate.T, gate)  # turns logits into hidden states that have them
        return [
            {
                "hidden_states": _routed_rows(m, gate, onto, top_k, generator),
                "gate_weight": gate.to(torch.bfloat16),
                "shared_expert_gate_weight": shared_gate.to(torch.bfloat16),
                **experts,
                "intermediate_pad": pad,
                "top_k": top_k,
            }
            for m in counts
        ]


def _experts(e: int, k: int, i: int, pad: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """The experts' weights and scales, i the intermediate size with its padding."""
    kept = i - pad
    w13, w13_scale = _mxfp4_weight(e, 2 * i, k, k, generator)
    w2, w2_scale = _mxfp4_weight(e, k, i, kept, generator)
    for padded in (w13.unflatten(1, (2, i)), w13_scale.unflatten(1, (2, i))):
        padded[:, :, kept:] = 0
    w2[:, :, kept // 2 :] = 0
    w2_scale[:, :, kept // GROUP :] = 0
    return {
        "w13_weight": _shuffled(w13),
        "w13_weight_scale": _shuffled_scale(w13_scale),
        "w2_weight": _shuffled(w2),
        "w2_weight_scale": _shuffled_scale(w2_scale),
    }


def _mxfp4_weight(
    experts: int, rows: int, cols: int, fan_in: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bytes [experts, rows, cols / 2] of two codes each and scale bytes [experts, rows, cols / 32], row by
    row.
    """
    packed = torch.randint(0, 256, (experts, rows, cols // 2), dtype=torch.uint8, generator=generator)
    codes_rms = (sum(value**2 for value in FP4_VALUES) / len(FP4_VALUES)) ** 0.5
    spread = torch.randint(-1, 2, (experts, rows, cols // GROUP), generator=generator)
    scale = 127 + round(math.log2(1 / (codes_rms * fan_in**0.5))) + spread
    return packed, scale.to(torch.uint8)


def _shuffled_scale(scale: torch.Tensor) -> torch.Tensor:
    """Scale bytes [experts, rows, groups] as aiter's e8m0_shuffle leaves them, the groups rounded up to 8
    with scales of 1.
    """
    scale = torch.nn.functional.pad(scale, (0, -scale.shape[2] % 8), value=127)
    experts, rows, groups = scale.shape
    tiles = scale.reshape(experts * rows // 32, 2, 16, groups // 8, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return tiles.reshape(experts, rows, groups).contiguous()


def _shuffled(weight: torch.Tensor) -> torch.Tensor:
    """Weights [experts, rows, cols] as aiter's shuffle_weight leaves them, and marked as it marks them."""
    experts, rows, cols = weight.shape
    tiles = weight.reshape(experts, rows // TILE, TILE, cols // TILE, TILE).permute(0, 1, 3, 2, 4)
    out = tiles.reshape(experts, rows, cols).contiguous()
    out.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    return out


def _routed_rows(
    m: int, gate: torch.Tensor, onto: torch.Tensor, top_k: int, generator: torch.Generator
) -> torch.Tensor:
    """Hidden states [m, k] in bf16 whose logits by gate are drawn in ROUTE_LOGITS for top_k experts of
    each row's own, and 0 for the others.
    """
    n, k = gate.shape
    hidden_states = torch.randn(m, k, generator=generator)
    experts = torch.rand(m, n, generator=generator).topk(top_k, dim=-1).indices
    least, most = ROUTE_LOGITS
    drawn = least + (most - least) * torch.rand(m, top_k, generator=generator)
    logits = torch.zeros(m, n).scatter_(1, experts, drawn)
    return (hidden_states - (hidden_states @ gate.T - logits) @ onto).to(torch.bfloat16)
