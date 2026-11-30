# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The decode step's indexer preparation from vLLM's rule, byte by byte in torch: each key's MXFP4 record in its slot
of the index cache, the top-k rows reset, the queries' MXFP4 values and scales, and the float32 head weights."""

from __future__ import annotations

from typing import TYPE_CHECKING

from aklr.core.contract.reference import OpReference

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "HEAD_DIM",
    "HEAD_SLOTS",
    "KEYS_PER_PAGE",
    "KEY_BYTES",
    "MXFP4_GROUP",
    "SCALE_FLOOR",
    "KimiK3Fp4IndexerDecodePrepReference",
    "mxfp4_quantized",
]

# An index head and key: 128 values, four MXFP4 groups of 32
HEAD_DIM = 128
MXFP4_GROUP = 32
# Keys of a page of the index cache, and a key's bytes in it: 64 of E2M1 values, 4 E8M0 scales
KEYS_PER_PAGE = 64
KEY_BYTES = HEAD_DIM // 2 + HEAD_DIM // MXFP4_GROUP
# The head slots of a row's query scales (aiter's 16 x 4 tile): the ones past the heads hold 0
HEAD_SLOTS = 64
# The scale's floor before its power-of-two round-up (vLLM's _quantize)
SCALE_FLOOR = 1e-4

_GROUPS = HEAD_DIM // MXFP4_GROUP
_GROUP_BYTES = MXFP4_GROUP // 2
# a page's bytes: the values of its keys group by group, then their scales
_VALUE_BYTES = _GROUPS * KEYS_PER_PAGE * _GROUP_BYTES
# E2M1 codes 1..7 begin past these: the midpoints, a tie to the even code (> keeps it below, >= lifts it)
_CODE_STEPS = (
    (0.25, False),
    (0.75, True),
    (1.25, False),
    (1.75, True),
    (2.5, False),
    (3.5, True),
    (5.0, False),
)


def mxfp4_quantized(x: Tensor) -> tuple[Tensor, Tensor]:
    """``x`` (float32, last dim a multiple of 32) as vLLM's ``_quantize`` stores it: (the E2M1 codes two a byte, the
    lower nibble first, [..., n / 2] uint8; each group's E8M0 scale byte, [..., n / 32] uint8). Per 32 values the
    scale is 2^ceil(log2(max(amax / 6, 1e-4))), in float32 with its biased exponent at most 254, that exponent the
    scale byte; each value / scale takes the nearest E2M1 code (0, 0.5, 1, 1.5, 2, 3, 4, 6), a tie the even code, and
    the sign bit (8) where it is negative and its code is not 0."""
    import torch

    groups = x.unflatten(-1, (-1, MXFP4_GROUP))
    scale = torch.clamp(groups.abs().amax(dim=-1, keepdim=True) / 6.0, min=SCALE_FLOOR)
    bits = scale.view(torch.int32)
    exponent = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)).clamp(max=254)
    scaled = groups / (exponent << 23).view(torch.float32)
    magnitude = scaled.abs()
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for step, inclusive in _CODE_STEPS:
        code += (magnitude >= step) if inclusive else (magnitude > step)
    code |= ((scaled < 0) & (code != 0)).to(torch.uint8) << 3
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed.flatten(-2), exponent.squeeze(-1).to(torch.uint8)


class KimiK3Fp4IndexerDecodePrepReference(OpReference):
    def reference(self, *, q, keys, slots, weights, cache, indices, weight_scale, **_):
        """q_payload, q_scales and q_weights, and cache and indices as the call leaves them."""
        import torch

        device = q.device
        n_rows, n_heads = q.shape[:2]
        q_payload, head_scales = mxfp4_quantized(q.float())  # [rows, heads, 64], [rows, heads, 4]
        # head h's scale of group g at [row, 0, g, h % 16, h // 16]; the slots of no head stay 0
        q_scales = torch.zeros((n_rows, 1, _GROUPS, 16, HEAD_SLOTS // 16), dtype=torch.uint8, device=device)
        head = torch.arange(n_heads, device=device)
        q_scales[:, 0][:, :, head % 16, head // 16] = head_scales.transpose(1, 2)
        q_weights = weights.float() * torch.tensor(weight_scale, dtype=torch.float32, device=device)

        # .clone(): the call's cache is not written
        pages = cache.clone(memory_format=torch.contiguous_format)
        page_bytes = pages.view(pages.shape[0], KEYS_PER_PAGE * KEY_BYTES)
        stored = slots >= 0
        values, scales = mxfp4_quantized(keys.float()[stored])  # [stored, 64], [stored, 4]
        page = slots[stored].long() // KEYS_PER_PAGE
        offset = slots[stored].long() % KEYS_PER_PAGE
        group = torch.arange(_GROUPS, device=device)
        # group g's 16 bytes of the key at offset o: g * 1024 + o * 16 .. + 15
        value_at = (
            group[None, :, None] * (KEYS_PER_PAGE * _GROUP_BYTES)
            + offset[:, None, None] * _GROUP_BYTES
            + torch.arange(_GROUP_BYTES, device=device)
        )
        page_bytes[page[:, None, None], value_at] = values.unflatten(1, (_GROUPS, _GROUP_BYTES))
        # its scale: past the values, group g's 64 in aiter's transposed 16 x 4 order
        scale_at = (
            _VALUE_BYTES + group[None, :] * KEYS_PER_PAGE + (offset[:, None] % 16) * 4 + offset[:, None] // 16
        )
        page_bytes[page[:, None], scale_at] = scales
        return {
            "q_payload": q_payload,
            "q_scales": q_scales,
            "q_weights": q_weights,
            "cache": pages,
            "indices": torch.full_like(indices, -1),
        }
