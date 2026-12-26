# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch
from torch.nn.functional import pad

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

BLOCK = 32  # values a scale is of
GATE_UP_STD = 4.0  # of gate and up: the limit, 7 in MiniMax-M3, then clamps some of them
ROUTED_EXPERTS = 128  # of MiniMax-M3: an expert the weights hold past them is its shared one
ROUTED_SCALE = 2.0  # MiniMax-M3's routed_scaling_factor, which a token's routed weights sum to


def mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x in MXFP8: fp8 e4m3 values, and per BLOCK of a row the byte of their scale 2**(byte - 127), the
    least power of two that takes the block's largest to 448 at the most.
    """
    blocks = x.unflatten(-1, (-1, BLOCK))
    exponent = torch.ceil(torch.log2(blocks.abs().amax(dim=-1) / 448)).clamp(-127, 127)
    values = (blocks / torch.exp2(exponent).unsqueeze(-1)).to(torch.float8_e4m3fn)
    return values.flatten(-2), (exponent + 127).to(torch.uint8)


class FusedMoeMxfp8NativeInitializer(Initializer):
    """A group of inputs per count of rows: the workload's own if it fixes tokens, else each count of its
    traces, a file a line per count after its first, which says where the counts are from:

        {"source": "..."}
        19
        28

    The groups share the weights, MXFP8 of normal values as a checkpoint's are of its own: w13's such that
    gate and up are N(0, GATE_UP_STD**2), w2's of variance 1 / inter. A group's rows are N(0, 1). A token's
    routes are to experts drawn without one twice, their weights drawn to sum to ROUTED_SCALE. With the shared
    expert among the weights, every token's last route is to it, of weight 1, as sglang's top-k gives it.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        counts = [] if workload.traces else [sizes["tokens"]]
        for trace in workload.traces:
            lines = (Path(__file__).parent / trace).read_text().splitlines()
            counts += [json.loads(line) for line in lines[1:] if line.strip()]
        top_k, experts, hidden, inter = sizes["top_k"], sizes["experts"], sizes["hidden"], sizes["inter"]
        shared = experts - ROUTED_EXPERTS
        device = torch.get_default_device()
        generator = torch.Generator(device=device).manual_seed(seed)

        def normal(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=generator, device=device)

        w13, w13_scale = mxfp8(normal(experts, 2 * inter, hidden) * (GATE_UP_STD / hidden**0.5))
        w2, w2_scale = mxfp8(normal(experts, hidden, inter) / inter**0.5)
        groups = []
        for tokens in counts:
            scores = torch.rand(tokens, ROUTED_EXPERTS, generator=generator, device=device)
            ids = scores.topk(top_k - shared, dim=-1).indices
            weights = torch.rand(ids.shape, generator=generator, device=device)
            weights *= ROUTED_SCALE / weights.sum(dim=-1, keepdim=True)
            tensors = {
                "hidden_states": normal(tokens, hidden),
                "w13": w13,
                "w13_scale": w13_scale,
                "w2": w2,
                "w2_scale": w2_scale,
                "topk_weights": pad(weights, (0, shared), value=1.0),
                "topk_ids": pad(ids, (0, shared), value=ROUTED_EXPERTS),
            }
            inputs: dict[str, Any] = {}
            for name, value in workload.inputs.items():
                if isinstance(value, ScalarValue):
                    inputs[name] = value.value
                elif isinstance(value, TensorValue):
                    inputs[name] = None if value.dtype is None else tensors[name].to(value.dtype)
            groups.append({name: inputs[name] for name in self.definition.inputs})
        return groups
