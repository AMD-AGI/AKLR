# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import FP8_E4M3_SNR

BLOCK = 32  # the rows and columns a weight's scale covers, and the columns an input's scale covers
TILE = 16  # the rows and columns of a tile of aiter's shuffle_weight with layout (16, 16), of fp8 values


class DeepseekV41SharedExpertMxfp8Reference(Reference):
    """The shared expert in float32 but where vLLM rounds."""

    # two right kernels can round an input to adjacent fp8 codes and sum in other orders
    criteria: dict[str, dict[torch.dtype, Criterion]] = {"out": {torch.bfloat16: FP8_E4M3_SNR}}

    def run(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        gate_up_preshuffled: bool,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        down_preshuffled: bool,
        swiglu_limit: float,
    ) -> torch.Tensor:
        gate_up = _mxfp8_linear(x, _row_major(gate_up_weight, gate_up_preshuffled), gate_up_scale)
        gate, up = gate_up.to(torch.bfloat16).float().chunk(2, dim=-1)
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        activated = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16)
        out = _mxfp8_linear(activated, _row_major(down_weight, down_preshuffled), down_scale)
        return out.to(torch.bfloat16)


def _row_major(weight: torch.Tensor, preshuffled: bool) -> torch.Tensor:
    """A weight's fp8 codes as float32, row by row."""
    codes = weight.float()
    if not preshuffled:
        return codes
    rows, columns = weight.shape
    tiles = codes.reshape(rows // TILE, columns // TILE, TILE, TILE)
    return tiles.permute(0, 2, 1, 3).reshape(rows, columns)


def _mxfp8_linear(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T in float32 of a weight's codes times 2^(e - 127) of its exponent e per 32 x 32 block."""
    fp8 = torch.float8_e4m3fn
    groups = x.float().unflatten(-1, (-1, BLOCK))
    largest = groups.abs().amax(-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    exponent = torch.ceil(torch.log2(largest / torch.finfo(fp8).max)).clamp(-127, 127)
    group_scale = torch.exp2(exponent)
    quantized = (groups / group_scale).to(fp8)
    values = (quantized.float() * group_scale).flatten(-2)
    block_scale = torch.exp2(scale.float() - 127)
    weight = codes * block_scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return values @ weight.T
