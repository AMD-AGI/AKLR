# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference, SNRCriterion

BLOCK = 128  # the rows and columns a weight's scale covers, and the columns an input's scale covers
TILE = 16  # the rows and columns of a tile of aiter's shuffle_weight with layout (16, 16), of fp8 values


class DeepseekV4SharedExpertFp8Reference(Reference):
    """The shared expert in float32 but where vLLM rounds: each linear's input quantized to fp8 per 128
    columns in float32 as vLLM's QuantFP8 does it (_fp8_linear), gate_up_proj's product rounded to bfloat16,
    the clamped SwiGLU computed in float32 and rounded to bfloat16, down_proj's product rounded to bfloat16.
    """

    # two right kernels can round an input to adjacent fp8 codes and sum in other orders
    criteria: dict[str, dict[torch.dtype, Criterion]] = {"out": {torch.bfloat16: SNRCriterion(min_db=30)}}

    def run(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        swiglu_limit: float,
    ) -> torch.Tensor:
        return _shared_expert(x, gate_up_weight.float(), gate_up_scale, down_weight, down_scale, swiglu_limit)


class DeepseekV4SharedExpertFp8PreshuffledReference(DeepseekV4SharedExpertFp8Reference):
    """As DeepseekV4SharedExpertFp8Reference, of the gate-up weight's codes put back row by row."""

    def run(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down_weight: torch.Tensor,
        down_scale: torch.Tensor,
        swiglu_limit: float,
    ) -> torch.Tensor:
        rows, columns = gate_up_weight.shape
        tiles = gate_up_weight.float().reshape(rows // TILE, columns // TILE, TILE, TILE)
        unshuffled = tiles.permute(0, 2, 1, 3).reshape(rows, columns)
        return _shared_expert(x, unshuffled, gate_up_scale, down_weight, down_scale, swiglu_limit)


def _shared_expert(
    x: torch.Tensor,
    gate_up_codes: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_scale: torch.Tensor,
    swiglu_limit: float,
) -> torch.Tensor:
    """The shared expert of the gate-up weight's codes row by row, as float32 values of its fp8."""
    fp8 = down_weight.dtype
    gate_up = _fp8_linear(x, gate_up_codes, gate_up_scale, fp8).to(torch.bfloat16)
    gate, up = gate_up.float().chunk(2, dim=-1)
    gate = gate.clamp(max=swiglu_limit)
    up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    activated = (gate * torch.sigmoid(gate) * up).to(torch.bfloat16)
    return _fp8_linear(activated, down_weight.float(), down_scale, fp8).to(torch.bfloat16)


def _fp8_linear(x: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, fp8: torch.dtype) -> torch.Tensor:
    """x @ weight.T in float32 of a weight's codes [n, k] times its scale per 128 x 128 block, x taken as
    vLLM's QuantFP8 quantizes a bfloat16 input per 128 columns, in float32: a group's scale is its largest
    magnitude over the fp8's largest, at least 1 / (512 times that largest), and each value over the scale,
    clamped to the fp8's range, is rounded to the nearest fp8.
    """
    largest = torch.finfo(fp8).max
    groups = x.float().unflatten(-1, (-1, BLOCK))
    group_scale = (groups.abs().amax(-1, keepdim=True) / largest).clamp(min=1 / (largest * 512))
    quantized = (groups / group_scale).clamp(-largest, largest).to(fp8)
    values = (quantized.float() * group_scale).flatten(-2)
    weight = codes * scale.float().repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return values @ weight.T
