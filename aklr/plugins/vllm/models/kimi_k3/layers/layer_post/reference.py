# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, SNRCriterion
from aklr.core.operator.criteria import BF16_SNR
from aklr.core.operator.reference import Correctness

TILE = 16  # the rows and bytes of a tile of AITER's shuffle_weight
GROUP = 32  # the columns an MXFP4 scale covers, of a weight and of an input
# the value of each fp4 code: a sign bit, two of exponent, one of mantissa
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)


class KimiK3LayerPostReference(DistReference):
    """The layer in float32, rounded where vLLM rounds: to bf16, and the routed experts' two inputs to
    MXFP4.
    """

    criteria = {
        # AITER's own SiTU experts with MXFP4 activations are held to it, aiter/fused_moe's: a value two right
        # kernels round apart may take another fp4 code
        "out": {torch.bfloat16: SNRCriterion(min_db=25)},
        "prefix": {torch.bfloat16: BF16_SNR},
    }

    def run(
        self,
        core: torch.Tensor,
        prefix: torch.Tensor,
        blocks: torch.Tensor,
        o_weight: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        post_norm_weight: torch.Tensor,
        gate_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        down_weight: torch.Tensor,
        shared_gate_up_weight: torch.Tensor,
        shared_down_weight: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        latent_norm_weight: torch.Tensor,
        up_weight: torch.Tensor,
        top_k: int,
        beta: float,
        linear_beta: float,
        num_blocks: int,
        starts_block: bool,
        eps: float,
    ) -> torch.Tensor:
        attended = _sum_over_ranks(_project(core, o_weight))
        prefix.copy_(attended if starts_block else prefix.float() + attended.float())
        rows = torch.cat((blocks[:, :num_blocks], prefix[:, None]), dim=1).float()
        scale = (rows.square().mean(-1) + eps).rsqrt()
        scores = (rows @ (res_norm_weight.float() * res_qk_weight.float())) * scale
        x = _rms_norm((scores.softmax(-1).unsqueeze(-1) * rows).sum(1), post_norm_weight, eps)

        chosen = (x.float() @ gate_weight.float().T).sigmoid()
        ids = (chosen + expert_bias).topk(top_k, dim=-1).indices
        weights = chosen.gather(1, ids)
        weights = weights / weights.sum(-1, keepdim=True)
        weight_1, weight_2 = (w1, w1_scale), (w2, w2_scale)
        betas = (beta, linear_beta)
        fused = _experts(_project(x, down_weight), ids, weights, weight_1, weight_2, betas)
        inner = _situ(_project(x, shared_gate_up_weight).float(), *betas).to(torch.bfloat16)
        shared = _project(inner, shared_down_weight)

        normed = _rms_norm(_sum_over_ranks(fused).float(), latent_norm_weight, eps)
        columns = len(up_weight)
        own = shared.narrow(-1, dist.get_rank() * columns, columns)
        own.copy_(own.float() + normed.float() @ up_weight.float().T)
        return _sum_over_ranks(shared)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Also that every rank's out and prefix are the first rank's to the bit: ranks apart by a bit go on
        to route or to sample apart.
        """
        judged = super().check(actual, expected)
        failures = dict(judged.failures)
        for name in ("out", "prefix"):
            mine = actual[name].contiguous().view(torch.uint8)
            first = mine.clone()
            dist.broadcast(first, src=0)
            differ = (mine != first).any().int()
            dist.all_reduce(differ, op=dist.ReduceOp.MAX)
            if differ.item():
                failures.setdefault(name, "the ranks have different values")
        return Correctness(metrics=judged.metrics, failures=failures)


def _project(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (rows.float() @ weight.float().T).to(torch.bfloat16)


def _rms_norm(rows: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    scale = (rows.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (rows * scale * weight.float()).to(torch.bfloat16)


def _situ(gate_up: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return beta * torch.tanh(gate / beta) * gate.sigmoid() * linear_beta * torch.tanh(up / linear_beta)


def _sum_over_ranks(partial: torch.Tensor) -> torch.Tensor:
    """The ranks' partials summed in float32 in the ranks' order and rounded to their dtype."""
    parts = [torch.empty_like(partial) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, partial.contiguous())
    total = parts[0].float()
    for part in parts[1:]:
        total = total + part.float()
    return total.to(partial.dtype)


def _experts(
    rows: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    weight_1: tuple[torch.Tensor, torch.Tensor],
    weight_2: tuple[torch.Tensor, torch.Tensor],
    betas: tuple[float, float],
) -> torch.Tensor:
    """The routed experts' weighted sum, rounded to bf16."""
    x = _mxfp4_quantized(rows.float())
    out = torch.zeros((*ids.shape, x.shape[1]), dtype=torch.float32, device=x.device)
    for expert in ids.unique().tolist():
        tokens, routes = (ids == expert).nonzero(as_tuple=True)
        inner = _situ(x[tokens] @ _weight(*weight_1, expert).T, *betas).to(torch.bfloat16)
        out[tokens, routes] = _mxfp4_quantized(inner.float()) @ _weight(*weight_2, expert).T
    return (out * weights.unsqueeze(-1)).sum(1).to(torch.bfloat16)


def _weight(weight: torch.Tensor, scale: torch.Tensor, expert: int) -> torch.Tensor:
    """The float32 values [rows, columns] of an expert's MXFP4 weight as vLLM holds it for AITER: its bytes in
    tiles of 16 rows x 16 bytes, and its scales in bands of 32 rows, each laid flat in another order: a scale
    is placed by the 8 of its row it is among, then its place in a half of them, its row in a half of the 32,
    which half of the 8, which half of the rows.
    """
    rows, row_bytes = weight.shape[1:]
    groups = scale.shape[2]
    tiles = weight[expert].view(torch.uint8).reshape(rows // TILE, row_bytes // TILE, TILE, TILE)
    codes = tiles.permute(0, 2, 1, 3).reshape(rows, row_bytes)
    bands = scale[expert]
    exponents = (
        bands.reshape(rows // 32, groups // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(rows, groups)
    )
    pairs = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(-2)
    values = torch.tensor(FP4_VALUES, device=codes.device)[pairs.long()]
    exponents = exponents[:, : values.shape[1] // GROUP]  # the rest fill the row up to a multiple of 8
    return torch.ldexp(values, (exponents.int() - E8M0_BIAS).repeat_interleave(GROUP, dim=-1))


def _mxfp4_quantized(x: torch.Tensor) -> torch.Tensor:
    """x as AITER quantizes a linear's input to MXFP4 in its fused MoE: each 32 columns of a row at a scale of
    the least power of two not under their largest magnitude / 6, each value over its scale to the nearest fp4
    value, the even code of two as near, at most 6.
    """
    groups = x.unflatten(-1, (-1, GROUP))
    mantissa, exponent = torch.frexp(groups.abs().amax(-1, keepdim=True) / FP4_VALUES[7])
    exponent = exponent - (mantissa == 0.5).int()  # frexp's mantissa is in [0.5, 1): 0.5 is a power of two
    scaled = torch.ldexp(groups, -exponent)
    magnitude = scaled.abs()
    # fp4's steps: 0.5 below 2, 1 below 4, 2 above; torch.round takes a half to the even, the even code's
    nearest = torch.where(
        magnitude < 2,
        (magnitude * 2).round() / 2,
        torch.where(magnitude < 4, magnitude.round(), (magnitude / 2).round() * 2),
    ).clamp(max=FP4_VALUES[7])
    return torch.ldexp(nearest.copysign(scaled), exponent).flatten(-2)
