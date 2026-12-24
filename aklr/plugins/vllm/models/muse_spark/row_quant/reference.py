# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch: the RMSNorm unrounded, rounded to hidden_states' dtype as vLLM's norm writes
it, then each 32 values rounded to MXFP4 as aiter rounds an expert's input (fused_moe's reference states the same
rule on the values; here it is on the codes): the scale from the largest magnitude, the values to the nearest fp4
code, ties to the even one."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["MuseSparkRowQuantReference", "packed_rows", "unpacked"]

_BLOCK = 32


def packed_rows(x):
    """``x`` ([n, D] float32, D a multiple of 64) rounded to MXFP4 per 32 values and packed: [n, D / 2 + D / 32]
    uint8, a row's fp4 pairs in column order, low nibble first, then its e8m0 scale bytes."""
    blocks = x.unflatten(-1, (-1, _BLOCK))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    mantissa, exponent = torch.frexp(amax.clamp_min(1e-10))
    exponent = (exponent - 3 + (mantissa > 0.75).int()).clamp(-127, 127)
    scaled = blocks / torch.exp2(exponent.to(x.dtype))
    # e2m1's 8 magnitudes, ascending: a code is its magnitude's index under a sign bit
    grid = to_float32(torch.arange(8, dtype=torch.uint8, device=x.device), "float4_e2m1")[0::2].contiguous()
    m = scaled.abs()
    lo = torch.bucketize(m, grid, right=True) - 1  # the largest code <= m
    hi = (lo + 1).clamp_max(len(grid) - 1)
    below, above = m - grid[lo], grid[hi] - m
    up = (above < below) | ((above == below) & (hi % 2 == 0))
    codes = (torch.where(up, hi, lo) | (torch.signbit(scaled).long() << 3)).flatten(-2)
    pairs = codes[:, 0::2] | (codes[:, 1::2] << 4)
    scales = (exponent + 127).flatten(-2)
    return torch.cat((pairs, scales), dim=1).to(torch.uint8)


def unpacked(packed):
    """The values packed rows stand for, in float32: [n, D] of [n, D / 2 + D / 32] bytes."""
    half = packed.shape[1] * 16 // 17
    values = to_float32(packed[:, :half], "float4_e2m1")
    scales = to_float32(packed[:, half:], "float8_e8m0")
    return values * scales.repeat_interleave(_BLOCK, dim=-1)


class MuseSparkRowQuantReference(OpReference):
    def reference(self, *, hidden_states, norm_weight, eps, gain_center, **_):
        """Each row normalized, rounded to hidden_states' dtype, then to MXFP4, packed."""
        x = hidden_states.float()
        gain = norm_weight.float() + gain_center
        rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
        normalized = (x * rstd * gain).to(hidden_states.dtype)
        return {"packed": packed_rows(normalized.float())}

    def check(self, outputs, expected, schema):
        """The values packed's bytes stand for against the reference's, under packed's bound: a byte is no
        measure of how far a row is off (a scale byte one apart is a factor of two)."""
        bound = schema.tensors()["packed"].error_bounds[0][1]
        is_within, detail = bound.compare(unpacked(outputs["packed"]), unpacked(expected["packed"]))
        return {} if is_within else {"packed": detail}
