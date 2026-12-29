# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import FP8_E4M3_SNR

BLOCK = 128  # the rows and columns an fp8 weight's scale covers, and the columns an fp8 input's does


class Glm53MLPFp8Reference(Reference):
    """The MLP in torch, in float32 but where vLLM rounds."""

    # Measured on CPU, vLLM's own code (the Triton GEMM interpreted, which truncates where a GPU rounds to
    # nearest even) is 33 to 34 dB from this, and a right kernel that quantizes silu(gate) * up from float32
    # is 38 to 40 dB. vLLM's QuantFP8 without aiter, which scales e4m3fnuz to 224, is 24 dB: the layer
    # leaves such a server to vLLM.
    criteria: dict[str, dict[torch.dtype, Criterion]] = {"output": {torch.bfloat16: FP8_E4M3_SNR}}

    def run(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        gate_up_weight_scale_inv: torch.Tensor,
        down_weight: torch.Tensor,
        down_weight_scale_inv: torch.Tensor,
    ) -> torch.Tensor:
        gate_up = _fp8_linear(x, gate_up_weight, gate_up_weight_scale_inv).bfloat16().float()
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = (torch.nn.functional.silu(gate) * up).bfloat16()
        return _fp8_linear(hidden, down_weight, down_weight_scale_inv).bfloat16()


def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T in float32 of an fp8 weight [n, k] times its scale per 128 x 128 block."""
    n, k = weight.shape
    fp8 = weight.dtype
    values = weight.float() * scale.repeat_interleave(BLOCK, 0)[:n].repeat_interleave(BLOCK, 1)[:, :k]
    groups = x.float().unflatten(-1, (-1, BLOCK))
    largest = torch.finfo(fp8).max
    group_scale = groups.abs().amax(-1, keepdim=True) / largest
    group_scale = group_scale.clamp(min=torch.finfo(torch.float32).tiny)
    codes = (groups / group_scale).clamp(-largest, largest).to(fp8)
    quantized = (codes.float() * group_scale).flatten(-2)
    return quantized @ values.T
