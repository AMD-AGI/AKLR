# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["DFlashConvPrepareReference", "DFlashConvFinishReference"]


def _fma_f32(a, b, c):
    """float32 ``a * b + c`` rounded once: the product is exact in float64, and the float64 sum is rounded to odd, so
    that the rounding to float32 sees what the float64 sum dropped."""
    product, c = a.double() * b.double(), c.double()
    total = product + c
    addend = total - product
    error = (product - (total - addend)) + (c - addend)  # two-sum: product + c == total + error exactly
    bits = total.view(torch.int64)
    step = torch.where((error > 0) == (total > 0), 1, -1)  # the neighbour on the side of the exact sum
    inexact_even = total.isfinite() & (error != 0) & ((bits & 1) == 0)
    return torch.where(inexact_even, (bits + step).view(torch.float64), total).float()


def _conv(x, delta, base, block_size: int, groups: int, group_size: int):
    """The two taps in the roundings of SGLang's compiled _grouped_conv: tap 1's product rounded to float32, then tap
    0's multiply fused into the add (the compiler contracts its one ``p0 + p1``)."""
    m, h = x.shape
    blocks = x.view(m, groups, group_size).float()
    pos = torch.arange(m, device=x.device) % block_size
    previous = torch.zeros_like(blocks)
    previous[1:] = blocks[:-1]
    previous = torch.where((pos >= 1).view(-1, 1, 1), previous, torch.zeros_like(previous))
    coef = [base[j].view(groups, group_size).float() + delta[:, j, :].float().unsqueeze(-1) for j in range(2)]
    return _fma_f32(coef[0], blocks, coef[1] * previous).to(torch.bfloat16).view(m, h)


class DFlashConvPrepareReference(OpReference):
    def reference(self, *, coeff, x, base0, block_size=5, out=None, d1=None, **_):
        m, h = x.shape
        groups, group_size, taps = 448, 16, 2
        c = coeff.view(m, 2, taps, groups)
        o = _conv(x, c[:, 0], base0, block_size, groups, group_size)
        d = c[:, 1].to(torch.bfloat16).contiguous()
        return {"out": o, "d1": d}


class DFlashConvFinishReference(OpReference):
    def reference(
        self, *, x, d1, base1, residual, weight, eps=1e-5, block_size=5, out=None, residual_out=None, **_
    ):
        m, h = x.shape
        groups, group_size = 448, 16
        conv = _conv(x, d1, base1, block_size, groups, group_size)
        s = conv.float() + residual.float()
        ro = s.to(torch.bfloat16)
        var = (s * s).sum(dim=1) / h
        rstd = torch.rsqrt(var + float(eps)).unsqueeze(1)
        y = (s * rstd * weight.float()).to(torch.bfloat16)
        return {"out": y, "residual_out": ro}
