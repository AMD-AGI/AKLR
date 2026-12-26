# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

GROUP = 32  # the columns an e8m0 scale covers
E8M0_BIAS = 127
BLOCK = 16  # the entries of a block of the sort
FP4_RMS = 2.9  # of fp4 codes drawn evenly
FP8_RMS = 2.0  # of the fp8 codes drawn, N(0, 2)


class MiniMaxM3MoEHalfInitializer(Initializer):
    """Inputs on the routes of served steps, one group a call of the workload's traces. A trace's first line
    is what the model fixes and where the calls were recorded, then a line is a call: each token's experts.
    How many experts a call reads, and so its time, is in the routes.

        {"model": "amd/MiniMax-M3.1-Flash-Quark-MXFP4", "experts": 128, "topk": 4, ...}
        [[71, 57, 25, 113], [52, 33, 88, 57]]

    The sort is computed from the routes and x_q, x_scale from the rows. The rows are N(0, 1), the routes'
    weights even in [0.25, 0.75), the weights' codes random at scales that give them the spread of
    N(0, 1 / fan-in), times 0.5 to 2 by powers of two.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if not workload.traces:
            raise NotImplementedError("which experts a call's tokens take is in a trace")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        h, i, g = sizes["h"], sizes["i"], sizes["g"]
        w1, w1_scale = _mxfp4_weight(sizes["n"], g, h, generator)
        w2, w2_scale = _mxfp4_weight(sizes["n"], h, i, generator)
        shared_w1, shared_w1_scale = _mxfp8_weight(g, h, generator)
        shared_w2, shared_w2_scale = _mxfp8_weight(h, i, generator)
        held: dict[str, Any] = {
            "w1": w1,
            "w1_scale": w1_scale,
            "w2": w2,
            "w2_scale": w2_scale,
            "shared_w1": shared_w1,
            "shared_w1_scale": shared_w1_scale,
            "shared_w2": shared_w2,
            "shared_w2_scale": shared_w2_scale,
        }
        held |= {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        groups = []
        for trace in workload.traces:
            head, *calls = map(json.loads, (Path(__file__).parent / trace).read_text().splitlines())
            if (head["experts"], head["topk"], head["model_dim"]) != (sizes["n"], sizes["r"], h):
                raise ValueError(f"{trace} is of another model than the workload")
            for call in calls:
                if len(call) != sizes["m"]:
                    raise ValueError(f"{trace} has a call of {len(call)} tokens, not {sizes['m']}")
                made = held | _rows(call, h, sizes["n"], generator)
                groups.append({name: made[name] for name in self.definition.inputs})
        return groups


def _rows(call: list[list[int]], h: int, experts: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    ids = torch.tensor(call, dtype=torch.int32)
    rows = torch.randn(len(call), h, generator=generator).to(torch.bfloat16)
    weights = 0.25 + 0.5 * torch.rand(ids.shape, generator=generator)
    x_q, x_scale = _mxfp8(rows)
    return {
        "hidden_states": rows,
        "x_q": x_q,
        "x_scale": x_scale,
        "topk_ids": ids,
        "topk_weights": weights,
        "moe_buf": torch.zeros_like(rows),
        **_sort(ids, weights, experts),
    }


def _sort(ids: torch.Tensor, weights: torch.Tensor, experts: int) -> dict[str, torch.Tensor]:
    """The routes as aiter's moe_sorting lays them out, in buffers of the size it allocates."""
    tokens, top_k = ids.shape
    size = (tokens * top_k + experts * BLOCK - top_k + BLOCK - 1) // BLOCK * BLOCK
    sorted_ids = torch.full((size,), top_k << 24 | tokens, dtype=torch.int32)
    sorted_weights = torch.zeros(size, dtype=torch.float32)
    block_experts = torch.zeros(size // BLOCK, dtype=torch.int32)
    end = 0
    for expert in ids.unique().tolist():
        token, route = (ids == expert).nonzero(as_tuple=True)
        blocks = -(-len(token) // BLOCK)
        sorted_ids[end : end + len(token)] = (route << 24 | token).int()
        sorted_weights[end : end + len(token)] = weights[token, route]
        block_experts[end // BLOCK : end // BLOCK + blocks] = expert
        end += blocks * BLOCK
    return {
        "sorted_ids": sorted_ids,
        "sorted_weights": sorted_weights,
        "sorted_expert_ids": block_experts,
        "num_valid_ids": torch.tensor([end, tokens], dtype=torch.int32),
    }


def _mxfp8(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows in MXFP8: the scale of 32 columns 2 ** (e - 8), 2 ** e their largest magnitude rounded up from
    1.75 * 2 ** e, else down.
    """
    groups = rows.float().unflatten(-1, (-1, GROUP))
    mantissa, exponent = torch.frexp(groups.abs().amax(-1))  # mantissa in [0.5, 1)
    exponent = exponent - 1 + (mantissa >= 0.875).int() - 8
    codes = torch.ldexp(groups, -exponent.unsqueeze(-1)).flatten(-2)
    return codes.to(torch.float8_e4m3fn), (exponent + E8M0_BIAS).to(torch.uint8)


def _mxfp4_weight(
    experts: int, rows: int, columns: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    # drawn evenly, the bytes are as even in tiles as row by row: no shuffle is needed for the values
    weight = torch.randint(256, (experts, rows, columns // 2), generator=generator, dtype=torch.uint8)
    weight = weight.view(torch.float4_e2m1fn_x2)
    weight.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    return weight, _scales((experts, rows, columns // GROUP), FP4_RMS, columns, generator)


def _mxfp8_weight(rows: int, columns: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    weight = (FP8_RMS * torch.randn(rows, columns, generator=generator)).to(torch.float8_e4m3fn)
    return weight, _scales((rows, columns // GROUP), FP8_RMS, columns, generator)


def _scales(
    shape: tuple[int, ...], codes_rms: float, fan_in: int, generator: torch.Generator
) -> torch.Tensor:
    """e8m0 bytes that give codes of this root mean square values about 1 / sqrt(fan_in), 0.5 to 2 times."""
    exponent = round(-math.log2(codes_rms * fan_in**0.5))
    return (E8M0_BIAS + exponent + torch.randint(-1, 2, shape, generator=generator)).to(torch.uint8)
