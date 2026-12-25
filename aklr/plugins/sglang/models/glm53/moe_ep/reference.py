# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.reference import Correctness
from aklr.plugins.sglang.models.glm53.criteria import RowSNRCriterion
from aklr.plugins.sglang.models.glm53.moe.reference import GROUP, mxfp4_linear, mxfp4_values


class Glm53MoEEpReference(DistReference):
    """The MoE in torch, in float32 but where sglang rounds. Each GPU picks its rows' experts, works out its
    own experts' part of all GPUs' rows, and the parts are summed.
    """

    # Right kernels have 50 dB and more on the whole, wrong ones 28 at most. A row of a right kernel can have
    # 20, where a last bit turns an MXFP4 code; one with a wrong expert, or without a GPU's part, has 15 at
    # most. sglang's own has 24 to 31, as aiter rounds to bf16 between an expert's two products.
    criteria = {"output": {torch.bfloat16: RowSNRCriterion(min_db=30, min_row_db=18)}}

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        shared_w13_weight: torch.Tensor,
        shared_w13_weight_scale: torch.Tensor,
        shared_w2_weight: torch.Tensor,
        shared_w2_weight_scale: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        windows: torch.Tensor,
        rank: int,
        num_tokens: torch.Tensor | None = None,
        num_tokens_by_rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = hidden_states.float()
        gate, up = _shared_linear(x, shared_w13_weight, shared_w13_weight_scale).chunk(2, dim=-1)
        shared = _shared_linear(torch.nn.functional.silu(gate) * up, shared_w2_weight, shared_w2_weight_scale)
        ids, weights = _routes(x, gate_weight, e_score_correction_bias, top_k, routed_scaling_factor)
        rows, mine = _of_all(x)
        ids, weights = _of_all(ids)[0], _of_all(weights)[0]
        routed = torch.zeros_like(rows)
        for slot in range(len(w13_weight)):
            tokens, places = (ids == rank * len(w13_weight) + slot).nonzero(as_tuple=True)
            gate, up = mxfp4_linear(rows[tokens], w13_weight[slot], w13_weight_scale[slot]).chunk(2, dim=-1)
            inner = torch.nn.functional.silu(gate) * up
            expert = mxfp4_linear(inner, w2_weight[slot], w2_weight_scale[slot])
            routed.index_add_(0, tokens, weights[tokens, places, None] * expert)
        dist.all_reduce(routed)
        return (routed[mine] + shared).to(hidden_states.dtype)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Of verify's output, the rows that are tokens."""
        if "num_tokens" in expected:
            tokens = int(expected["num_tokens"])
            actual, expected = ({"output": values["output"][:tokens]} for values in (actual, expected))
        return super().check(actual, expected)


def _of_all(mine: torch.Tensor) -> tuple[torch.Tensor, slice]:
    """Every GPU's rows, one GPU's after the other's, and which of them are this one's."""
    counts = torch.zeros(dist.get_world_size(), dtype=torch.int64, device=mine.device)
    counts[dist.get_rank()] = len(mine)
    dist.all_reduce(counts)
    begin = int(counts[: dist.get_rank()].sum())
    place = slice(begin, begin + len(mine))
    rows = torch.zeros(int(counts.sum()), *mine.shape[1:], dtype=mine.dtype, device=mine.device)
    rows[place] = mine
    dist.all_reduce(rows)
    return rows, place


def _routes(
    x: torch.Tensor, gate_weight: torch.Tensor, bias: torch.Tensor, top_k: int, routed_scaling_factor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row's top_k experts, the lower number first among equals, and their weights."""
    scores = (x @ gate_weight.float().T).bfloat16().float().sigmoid()
    ids = torch.sort(scores + bias, dim=-1, descending=True, stable=True).indices[:, :top_k]
    weights = scores.gather(-1, ids)
    return ids, weights / weights.sum(dim=-1, keepdim=True) * routed_scaling_factor


def _shared_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T, x quantized by the rule of aiter's dynamic_mxfp4_quant: a group's scale is the power of
    two that puts its largest magnitude, rounded to 3 bits, between 4 and 7; what is over 6 becomes 6.
    """
    groups = x.unflatten(-1, (-1, GROUP))
    mantissa, exponent = torch.frexp(groups.abs().amax(-1, keepdim=True))  # mantissa in [0.5, 1)
    group_scale = torch.exp2((exponent - 3 + (mantissa >= 0.875).int()).float())
    magnitude = (groups.abs() / group_scale).clamp(max=6)
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    x = (torch.copysign(torch.round(magnitude / step) * step, groups) * group_scale).flatten(-2)
    return x @ mxfp4_values(weight, scale).T
