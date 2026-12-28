# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["HEAD_DIM", "ROPE_DIM", "OProjReference"]

HEAD_DIM = 512  # an attention head's width
ROPE_DIM = 64  # the dims RoPE turned, the last of a head


def _dequant(codes, scales, block_rows: int):
    """fp8 e4m3 codes in float32 times their ue8m0 scale, one per block_rows x 32 of the last two dims."""
    values = to_float32(codes, "float8_e4m3fn")
    s = to_float32(scales, "float8_e8m0").repeat_interleave(block_rows, dim=-2)[..., : values.shape[-2], :]
    return (values.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2)


def _mxfp8(y, amax_floor: float):
    """Each 32 consecutive values of float32 y quantized to fp8 e4m3 by the smallest power of two >= their amax / 448
    (amax floored at ``amax_floor``), clamped to +-448, and dequantized again."""
    grouped = y.unflatten(-1, (-1, 32))
    raw = (grouped.abs().amax(-1).clamp_min(amax_floor) * (1.0 / 448.0)).contiguous().view(torch.int32)
    exponent = ((raw >> 23) & 0xFF) + ((raw & 0x7FFFFF) != 0).int()
    scale = (exponent << 23).contiguous().view(torch.float32).unsqueeze(-1)
    codes = (grouped / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (codes * scale).flatten(-2)


def _turned_back(x, cos, sin, positions):
    """The inverse of GPT-J style RoPE on the last ROPE_DIM dims of each head of x [rows, heads, HEAD_DIM]: pair
    (2i, 2i + 1) = (e, o) becomes (e * c + o * s, o * c - e * s), c and s the row's position's cos[i] and sin[i]."""
    c = cos.float()[positions.long()].unsqueeze(1)
    s = sin.float()[positions.long()].unsqueeze(1)
    head, tail = x[..., :-ROPE_DIM], x[..., -ROPE_DIM:]
    even, odd = tail[..., 0::2], tail[..., 1::2]
    turned = torch.stack((even * c + odd * s, odd * c - even * s), dim=-1).flatten(-2)
    return torch.cat((head, turned), dim=-1)


class OProjReference(OpReference):
    def reference(self, *, x, positions, cos, sin, w_a, w_a_scale, w_b, w_b_scale, **_):
        """The weights row-major, as the reference takes every tensor. The rotation and both quantizations in
        float32 as the contract states; the GEMMs from exactly dequantized operands in float32, each rounded once to
        bf16."""
        rows, groups = x.shape[0], w_a.shape[0]
        a = _turned_back(x.float(), cos, sin, positions).reshape(rows, groups, -1)
        a = _mxfp8(a, 1e-10)
        z = torch.einsum("tgd,grd->tgr", a, _dequant(w_a, w_a_scale, 32)).to(torch.bfloat16).float()
        z = _mxfp8(z.reshape(rows, -1), 1e-30)
        return {"out": (z @ _dequant(w_b, w_b_scale, 32).T).to(torch.bfloat16)}
