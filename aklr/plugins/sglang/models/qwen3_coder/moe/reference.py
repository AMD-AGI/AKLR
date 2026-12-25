# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import FP8_E4M3_SNR

BLOCK = 128  # the rows and columns an fp8 weight's scale covers, and the columns an fp8 input's does
TILE = 16  # the rows and columns of a tile of aiter's shuffle_weight
FP8_DTYPE = torch.float8_e4m3fn


class Qwen3MoEFp8Reference(Reference):
    """The MoE in torch, in float32 but where sglang rounds: the gate's logits x @ gate_weight.T are
    rounded to bf16; a token's top_k experts are those of the largest logit, the lower index first among
    equals, weighed by their softmax over the experts divided by the top_k's sum; an expert is
    down(silu(gate(x)) * up(x)), each of its two linears taking its input as the checkpoint's FP8 scheme
    quantizes it (_fp8_linear); output is the weighted sum, in bf16.
    """

    # right kernels round an expert's fp8 inputs at other points
    criteria = {"output": {torch.bfloat16: FP8_E4M3_SNR}}

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale_inv: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale_inv: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        x = hidden_states.float()
        logits = (x @ gate_weight.float().T).bfloat16().float()
        ids = torch.sort(logits, dim=-1, descending=True, stable=True).indices[:, :top_k]
        weights = logits.softmax(dim=-1).gather(-1, ids)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        output = torch.zeros_like(x)
        for index in ids.unique().tolist():
            tokens, slots = (ids == index).nonzero(as_tuple=True)
            gate, up = _fp8_linear(
                x[tokens], _unshuffled(w13_weight[index]), w13_weight_scale_inv[index]
            ).chunk(2, dim=-1)
            down = _fp8_linear(
                torch.nn.functional.silu(gate) * up, _unshuffled(w2_weight[index]), w2_weight_scale_inv[index]
            )
            output.index_add_(0, tokens, weights[tokens, slots, None] * down)
        return output.to(hidden_states.dtype)


def _unshuffled(weight: torch.Tensor) -> torch.Tensor:
    """The float32 values, row by row, of an fp8 weight [n, k] held as aiter's shuffle_weight leaves it:
    in tiles of 16 x 16, a row of tiles after another, each tile row by row.
    """
    n, k = weight.shape
    tiles = weight.reshape(n // TILE, k // TILE, TILE, TILE)
    return tiles.permute(0, 2, 1, 3).reshape(n, k).float()


def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T of an fp8 weight's values [n, k] times its scale per 128 x 128 block, x taken as the
    FP8 scheme quantizes an activation on a GPU whose fp8 is e4m3fn: rounded to bf16, then each 128
    columns of a row to fp8 at a scale of their largest magnitude / 448.
    """
    weight = weight * scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    groups = x.bfloat16().float().unflatten(-1, (-1, BLOCK))
    group_scale = groups.abs().amax(-1, keepdim=True) / torch.finfo(FP8_DTYPE).max
    group_scale = group_scale.clamp(min=torch.finfo(torch.float32).tiny)
    x = ((groups / group_scale).to(FP8_DTYPE).float() * group_scale).flatten(-2)
    return x @ weight.T
