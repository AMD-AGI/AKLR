# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE

BLOCK = 32  # values a scale is of


def mxfp8(x: torch.Tensor) -> torch.Tensor:
    """x in MXFP8, as fp32: fp8 e4m3 values at a scale 2**ceil(log2(amax / 448)) per BLOCK of a row."""
    blocks = x.unflatten(-1, (-1, BLOCK))
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448)).clamp(-127, 127))
    return ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


class DotScaledMxfp8LinearReference(Reference):
    """Both operands taken to fp32, multiplied in fp32, the product rounded to bf16."""

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE}}

    def run(
        self,
        input: torch.Tensor,  # noqa: A002 - sglang's name for it
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        **unread: Any,
    ) -> torch.Tensor:
        scale = torch.exp2(weight_scale.float() - 127).repeat_interleave(BLOCK, dim=-1)
        return (mxfp8(input.float()) @ (weight.float() * scale).T).to(input.dtype)
