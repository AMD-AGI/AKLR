# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import EqualCriterion, ToleranceCriterion

EXACT = EqualCriterion()  # the prefix as it is stored: one sum's rounding


class AttnResHipReference(Reference):
    """The formula in fp32, over the prefix as it is stored: rounded to bf16 before it is scored."""

    criteria = {
        # a step of bf16, and next to 0 what sums in fp32 leave: 1e-2 would pass a prefix not rounded
        "out": {torch.bfloat16: ToleranceCriterion(atol=2**-12, rtol=2**-7)},
        "prefix_out": {torch.bfloat16: EXACT},
        "bank": {torch.bfloat16: EXACT},
    }

    def run(
        self,
        prefix_sum: torch.Tensor,
        bank: torch.Tensor,
        cw: torch.Tensor,
        ow: torch.Tensor,
        out: torch.Tensor,
        nvb: int,
        score_eps: float,
        out_eps: float,
        addend: torch.Tensor | None = None,
        prefix_out: torch.Tensor | None = None,
        write_prefix: bool = False,
    ) -> None:
        prefix = prefix_sum
        if addend is not None and prefix_out is not None:
            prefix = prefix_out.copy_(prefix_sum.float() + addend.float())
        if write_prefix:
            bank[:, nvb] = prefix
        rows = torch.cat([bank[:, :nvb], prefix[:, None]], dim=1).float()
        scores = (rows @ cw) * (rows.square().mean(-1) + score_eps).rsqrt()
        mix = (scores.softmax(-1)[..., None] * rows).sum(1)
        out.copy_(mix * (mix.square().mean(-1, keepdim=True) + out_eps).rsqrt() * ow)
