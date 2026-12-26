# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR, FP32_TOLERANCE, EqualCriterion
from aklr.core.operator.reference import Correctness

TIE = 2.0**-13  # two selection values nearer than this may be told apart either way


class KimiK3LatentMoEFrontReference(Reference):
    """The router in float64 and the projection in float32, rounded to bf16."""

    # topk_ids and topk_weights are judged for the kernel's own choice: check puts it in expected.
    criteria = {
        "logits": {torch.float32: FP32_TOLERANCE},
        "topk_weights": {torch.float32: FP32_TOLERANCE},
        "topk_ids": {torch.int32: EqualCriterion()},
        "latent_rows": {torch.bfloat16: BF16_SNR},
    }

    def run(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        down_weight: torch.Tensor,
        top_k: int,
        route_scale: float,
    ) -> tuple[torch.Tensor, ...]:
        logits = x.double() @ gate_weight.double().T
        scores = logits.sigmoid()
        ids = (scores + expert_bias.double()).sort(dim=-1, descending=True, stable=True).indices[:, :top_k]
        latent_rows = (x.float() @ down_weight.float().T).to(torch.bfloat16)
        return logits.float(), _route_weights(scores, ids, route_scale), ids.int(), latent_rows

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Experts whose selection values two right kernels round apart may be chosen either way: the ids are
        judged by the values, and the weights against those of the kernel's own ids.
        """
        ids = actual["topk_ids"]
        if (ids.shape, ids.dtype) != (expected["topk_ids"].shape, expected["topk_ids"].dtype):
            return Correctness(metrics={}, failures={"topk_ids": "of another shape or dtype"})
        ids = ids.clamp(0, len(expected["gate_weight"]) - 1)  # one out of range then differs, and fails
        scores = (expected["x"].double() @ expected["gate_weight"].double().T).sigmoid()
        if not _are_right(scores + expected["expert_bias"].double(), ids.long()):
            return super().check(actual, expected)
        weights = _route_weights(scores, ids.long(), expected["route_scale"])
        return super().check(actual, expected | {"topk_ids": ids, "topk_weights": weights})


def _route_weights(scores: torch.Tensor, ids: torch.Tensor, route_scale: float) -> torch.Tensor:
    picked = scores.gather(1, ids)
    return (picked / picked.sum(-1, keepdim=True) * route_scale).float()


def _are_right(selection: torch.Tensor, ids: torch.Tensor) -> bool:
    """Whether every token's ids are as many distinct experts of the largest selection values: none more than
    TIE under the least of the right ones, and no expert more than TIE over it left out.
    """
    least = selection.sort(-1, descending=True).values[:, ids.shape[1] - 1 : ids.shape[1]]
    chosen = torch.zeros_like(selection, dtype=torch.bool).scatter_(1, ids, True)
    right = (
        (chosen.sum(-1) == ids.shape[1])
        & (selection.gather(1, ids) >= least - TIE).all(-1)
        & (chosen | (selection <= least + TIE)).all(-1)
    )
    return bool(right.all())
