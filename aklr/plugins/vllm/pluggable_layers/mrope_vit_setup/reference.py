# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import FP32_TOLERANCE

INV_FREQS = ("inv_freq_t", "inv_freq_h", "inv_freq_w")


def grids_of(grid_thw: str) -> list[list[int]]:
    """The grids grid_thw writes, "4,48,48;2,48,48" as [[4, 48, 48], [2, 48, 48]]: the method's own list."""
    return [[int(size) for size in grid.split(",")] for grid in grid_thw.split(";")]


class _PlanesReference(Reference):
    """Each token's temporal, height and width positions read off its grid's patches in merge-block order,
    each angle in float32 with 0 outside a plane's section. check compares the sections
    alone: vLLM writes nothing else.
    """

    # vLLM computes each angle and its cos and sin in fp32: a position of up to a few hundred times an
    # inverse frequency of at most 1 is rounded by about 1e-5 at most
    criteria = {"cos": {torch.float32: FP32_TOLERANCE}, "sin": {torch.float32: FP32_TOLERANCE}}

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        return super().check(_sections(actual), _sections(expected))


class VitMropeSetupReference(_PlanesReference):
    """The planes of one grid, as _PlanesReference computes them."""

    def run(
        self,
        inv_freq_t: torch.Tensor,
        inv_freq_h: torch.Tensor,
        inv_freq_w: torch.Tensor,
        grid_t: int,
        grid_h: int,
        grid_w: int,
        spatial_merge_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freqs = (inv_freq_t, inv_freq_h, inv_freq_w)
        return _planes(inv_freqs, [[grid_t, grid_h, grid_w]], spatial_merge_size)


class VitMropeSetupGridsReference(_PlanesReference):
    """The planes of the grids grid_thw writes, one after another, as _PlanesReference computes them."""

    def run(
        self,
        inv_freq_t: torch.Tensor,
        inv_freq_h: torch.Tensor,
        inv_freq_w: torch.Tensor,
        grid_thw: str,
        spatial_merge_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freqs = (inv_freq_t, inv_freq_h, inv_freq_w)
        return _planes(inv_freqs, grids_of(grid_thw), spatial_merge_size)


def _planes(
    inv_freqs: tuple[torch.Tensor, torch.Tensor, torch.Tensor], grids: list[list[int]], merge: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin, (3, tokens, pairs) in fp32: plane j holds, in the columns of axis j's section, cos and
    sin of each token's position on axis j times that axis's inverse frequencies; 0 elsewhere.
    """
    per_grid = [_positions(t, h, w, merge) for t, h, w in grids]
    positions = [torch.cat(axis) for axis in zip(*per_grid, strict=True)]
    sizes = [inv_freq.numel() for inv_freq in inv_freqs]
    cos = inv_freqs[0].new_zeros(3, positions[0].numel(), sum(sizes))
    sin = cos.clone()
    start = 0
    for plane, (position, inv_freq) in enumerate(zip(positions, inv_freqs, strict=True)):
        angle = torch.outer(position.to(inv_freq.device, torch.float32), inv_freq.float())
        cos[plane, :, start : start + inv_freq.numel()] = angle.cos()
        sin[plane, :, start : start + inv_freq.numel()] = angle.sin()
        start += inv_freq.numel()
    return cos, sin


def _positions(t: int, h: int, w: int, merge: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The temporal, height and width position of each of a grid's t * h * w tokens: frame after frame,
    within a frame merge x merge block after block, row-major, and within a block row-major.
    """
    blocks = (h // merge, merge, w // merge, merge)  # block row, row in block, block column, column in block
    rows = torch.arange(h).view(h // merge, merge, 1, 1).expand(blocks).permute(0, 2, 1, 3).flatten()
    columns = torch.arange(w).view(1, 1, w // merge, merge).expand(blocks).permute(0, 2, 1, 3).flatten()
    return torch.arange(t).repeat_interleave(h * w), rows.repeat(t), columns.repeat(t)


def _sections(values: dict[str, Any]) -> dict[str, Any]:
    """values with cos and sin each the columns vLLM writes, (tokens, pairs): plane j's in axis j's."""
    sizes = [values[name].numel() for name in INV_FREQS]
    written = {
        name: torch.cat(
            [section[plane] for plane, section in enumerate(values[name].split(sizes, dim=-1))], -1
        )
        for name in ("cos", "sin")
    }
    return values | written
