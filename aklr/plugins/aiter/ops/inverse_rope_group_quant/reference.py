# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference, ToleranceCriterion

SMALLEST = 1e-10  # what a group's largest magnitude counts as at least: a group of zeros has a scale
FP8_STEP = ToleranceCriterion(atol=2**-9, rtol=2**-3)  # a step: a rotation rounded another way crosses a tie


def scale_shape(rows: int, groups: int, blocks: int, block: int, layout: str) -> tuple[int, int, int]:
    """The shape of x_scale, blocks being the scales a group of a row has, of block values each."""
    if layout == "mfma_tile":
        multiple = 2 if block == 128 else 8
        return groups, -(-rows // 32) * 32, -(-blocks // multiple) * multiple
    return rows, groups, blocks


class InverseRopeGroupQuantReference(Reference):
    """The rotation and the quantization in float32, the scales written where the layout has them."""

    criteria = {
        "x_fp8": {torch.float8_e4m3fn: FP8_STEP},
        "x_scale": {torch.float8_e8m0fnu: EqualCriterion(), torch.uint8: EqualCriterion()},
    }

    def run(
        self,
        o: torch.Tensor,
        positions: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        num_groups: int,
        quant_group_size: int = 128,
        scale_layout: str = "row",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, heads, head_dim = o.shape
        if heads % num_groups:
            raise NotImplementedError(
                "inverse_rope_group_quant has no reference for a group that ends inside a head: a workload"
                " writes a num_groups that divides heads"
            )
        rope = 2 * cos_cache.shape[1]
        # one after another from its first address on, whatever its axes and strides
        own = positions.as_strided((rows,), (1,)).clamp(0, cos_cache.shape[0] - 1)
        cos, sin = (table[own].float()[:, None] for table in (cos_cache, sin_cache))
        latent, tail = o.float().split((head_dim - rope, rope), dim=-1)
        even, odd = tail[..., 0::2], tail[..., 1::2]
        rotated = torch.stack((even * cos + odd * sin, odd * cos - even * sin), dim=-1).flatten(-2)
        n_blocks = heads * head_dim // num_groups // quant_group_size
        blocks = torch.cat((latent, rotated), dim=-1).reshape(rows, num_groups, n_blocks, quant_group_size)

        most = torch.finfo(torch.float8_e4m3fn).max
        bits = (blocks.abs().amax(dim=-1).clamp_min(SMALLEST) * (1.0 / most)).view(torch.int32)
        exponents = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()  # rounded up to a power of 2
        scales = (exponents << 23).view(torch.float32)
        quantized = (blocks / scales[..., None]).clamp(-most, most).to(torch.float8_e4m3fn)

        sizes = (rows, num_groups, n_blocks, quant_group_size, scale_layout)
        shape = scale_shape(*sizes)
        stored = torch.zeros(shape, dtype=torch.uint8, device=o.device)
        places = _scale_places(*sizes, o.device)
        stored.view(-1)[places] = exponents.to(torch.uint8)
        return quantized.flatten(-2), stored.view(torch.float8_e8m0fnu)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, with the scales read back from where the layout has them: what pads it is not
        defined.
        """
        got, want = actual["x_scale"], expected["x_scale"]
        if isinstance(got, torch.Tensor) and (got.shape, got.dtype) == (want.shape, want.dtype):
            rows, groups, columns = expected["x_fp8"].shape
            block = expected["quant_group_size"]
            places = _scale_places(
                rows, groups, columns // block, block, expected["scale_layout"], want.device
            )
            actual, expected = (
                tensors | {"x_scale": tensors["x_scale"].reshape(-1).view(torch.uint8)[places]}
                for tensors in (actual, expected)
            )
        return super().check(actual, expected)


def _scale_places(
    rows: int, groups: int, blocks: int, block: int, layout: str, device: torch.device
) -> torch.Tensor:
    """Where in x_scale the scale of each row, group and block is: (rows, groups, blocks)."""
    row = torch.arange(rows, device=device)[:, None, None]
    group = torch.arange(groups, device=device)[:, None]
    column = torch.arange(blocks, device=device)
    if layout == "row":
        return (row * groups + group) * blocks + column
    _, padded_rows, padded_blocks = scale_shape(rows, groups, blocks, block, layout)
    start = group * padded_rows * padded_blocks + row // 32 * 32 * padded_blocks
    if block == 128:
        return start + column // 2 * 64 + row % 16 * 4 + column % 2 * 2 + row // 16 % 2
    return start + column // 8 * 256 + (column % 4 * 16 + row % 16) * 4 + column // 4 % 2 * 2 + row // 16 % 2
