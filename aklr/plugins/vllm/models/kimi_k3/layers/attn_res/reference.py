# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import EqualCriterion, Reference, ToleranceCriterion

CHUNK = 2048  # tokens at a time: 9 float32 rows of 7168 each
FP8_MAX = 448.0  # the largest float8_e4m3fn


class KimiK3AttnResReference(Reference):
    """The mix and its norm in float32, rounded once to bf16."""

    criteria = {
        # a column of the mix near 0 is a sum of larger terms: it has their rounding, not one of its own size
        "out": {torch.bfloat16: ToleranceCriterion(atol=2**-12, rtol=2**-7)},
        "prefix": {torch.bfloat16: EqualCriterion()},
        "blocks": {torch.bfloat16: EqualCriterion()},
    }

    def run(
        self,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        norm_weight: torch.Tensor,
        qk_weight: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        output_norm_eps: float,
        delta: torch.Tensor | None = None,
        output_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _attn_res(
            prefix,
            blocks,
            norm_weight,
            qk_weight,
            num_blocks,
            write_block,
            eps,
            output_norm_eps,
            delta,
            output_norm_weight,
        )


class KimiK3AttnResFp8Reference(Reference):
    """The bf16 output of the residual, quantized a token at a time in float32."""

    criteria = {
        # a code apart where the bf16 value or its row's scale is a rounding apart
        "out": {torch.float8_e4m3fn: ToleranceCriterion(atol=2**-9, rtol=2**-3)},
        # the row's largest bf16 value, a rounding apart
        "scale": {torch.float32: ToleranceCriterion(atol=0, rtol=2**-7)},
        "prefix": {torch.bfloat16: EqualCriterion()},
        "blocks": {torch.bfloat16: EqualCriterion()},
    }

    def run(
        self,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        norm_weight: torch.Tensor,
        qk_weight: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        output_norm_eps: float,
        delta: torch.Tensor | None = None,
        output_norm_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = _attn_res(
            prefix,
            blocks,
            norm_weight,
            qk_weight,
            num_blocks,
            write_block,
            eps,
            output_norm_eps,
            delta,
            output_norm_weight,
        ).float()
        scale = rows.abs().amax(-1, keepdim=True).clamp(min=1e-10) * (1 / FP8_MAX)
        return (rows * (1 / scale)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale


def _attn_res(
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    num_blocks: int,
    write_block: bool,
    eps: float,
    output_norm_eps: float,
    delta: torch.Tensor | None,
    output_norm_weight: torch.Tensor | None,
) -> torch.Tensor:
    if delta is not None:
        prefix.copy_(prefix.float() + delta.float())
    if write_block:
        blocks[:, num_blocks] = prefix
    score_weight = norm_weight.float() * qk_weight.float()
    out = torch.empty_like(prefix)
    for start in range(0, len(prefix), CHUNK):
        tokens = slice(start, start + CHUNK)
        rows = torch.cat((blocks[tokens, :num_blocks], prefix[tokens, None]), dim=1).float()
        scores = (rows @ score_weight) * (rows.square().mean(-1) + eps).rsqrt()
        mix = (scores.softmax(-1).unsqueeze(-1) * rows).sum(1)
        if output_norm_weight is not None:
            norm = (mix.square().mean(-1, keepdim=True) + output_norm_eps).rsqrt()
            mix = mix * norm * output_norm_weight.float()
        out[tokens] = mix.to(out.dtype)
    return out
