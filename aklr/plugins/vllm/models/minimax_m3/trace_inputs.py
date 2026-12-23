# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's call inputs that must agree with each other, as its ops' serving traces build them (``trace.py`` beside
each contract, ``aklr.core.validation.traces``): a MoE call's routes and their sorted layout (``routes``), rows with
their MXFP8 copy (``mxfp8_copy``), and a sigmoid router's bias keeping every row's top-k on a given set of experts
(``active_bias``). The contracts declare these inputs with core's own distributions, each drawn apart and every draw in
bounds for the kernels; the tensors of a call that agree are the trace's."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from aklr.plugins.vllm.models.minimax_m3.moe_layout import moe_sorted_layout

if TYPE_CHECKING:
    import torch

__all__ = ["BLOCK_M", "active_bias", "mxfp8_copy", "routes", "sorted_rows"]

# aiter's moe_sorting block: the sorted entries' padding unit
BLOCK_M = 16
# active_bias's bias outside the given experts: below any sigmoid score (0, 1) plus an inside expert's offset, so no
# row's top-k reaches past them; and the offsets' half-width
_INACTIVE_BIAS = -2.0
_ACTIVE_OFFSET = 1 / 64
_MX_BLOCK = 32


def sorted_rows(rows: int, experts: int, topk: int) -> int:
    """The sorted buffers' entries as aiter's moe_sorting allocates them (the contract's sorted_rows): every route an
    entry, each expert's padding, in whole blocks."""
    return -(-(rows * topk + experts * BLOCK_M - topk) // BLOCK_M) * BLOCK_M


def routes(ids: torch.Tensor, weights: torch.Tensor, experts: int) -> dict[str, torch.Tensor]:
    """``ids`` and ``weights`` [rows, topk] and their sorted layout (``moe_sorted_layout``) in buffers of
    ``sorted_rows`` entries, past the layout's own entries padding: topk_ids and the layout's ids int32, the weights
    float32."""
    import torch

    rows, topk = ids.shape
    layout = moe_sorted_layout(ids, weights, experts, BLOCK_M, sorted_rows(rows, experts, topk))
    return {"topk_ids": ids.to(torch.int32), "topk_weights": weights.float(), **layout}


def mxfp8_copy(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``rows`` [..., cols] rounded to MXFP8 as aiter and vLLM round activations: each 1 x 32 block's scale
    2 ** ceil(log2(amax / 448)) (e8m0), its codes the block over the scale rounded to e4m3."""
    import torch

    blocks = rows.float().unflatten(-1, (-1, _MX_BLOCK))
    mantissa, exponent = torch.frexp(blocks.abs().amax(dim=-1, keepdim=True) / 448.0)
    exponent = (exponent - 1 + (mantissa != 0.5).int()).clamp(-127, 127)  # ceil(log2(amax / 448))
    codes = (blocks / torch.exp2(exponent.float())).to(torch.float8_e4m3fn).flatten(-2)
    scales = (exponent + 127).to(torch.uint8).squeeze(-1).view(torch.float8_e8m0fnu)
    return codes, scales


def active_bias(experts: int, active: Iterable[int], generator: torch.Generator) -> torch.Tensor:
    """A sigmoid MoE router's score-correction bias [experts] keeping every row's top-k on the ``active`` experts: their
    offsets uniform in [-1/64, 1/64), every other expert's -2. A sigmoid score lies in (0, 1), so while topk is no more
    than the active experts a row's top-k by score plus bias lies among them, in nearly the scores' own order."""
    import torch

    inside = torch.zeros(experts, dtype=torch.bool)
    inside[torch.tensor(sorted(set(active)), dtype=torch.int64)] = True
    offsets = (torch.rand(experts, generator=generator) * 2 - 1) * _ACTIVE_OFFSET
    return torch.where(inside, offsets, torch.full_like(offsets, _INACTIVE_BIAS))
