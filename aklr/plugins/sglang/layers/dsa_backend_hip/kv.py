# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Logical parts <-> packed fp8_ds_mla rows (656 bytes) for Kimi-K3.1's DSA sparse MLA.

A packed row is 512 fp8 NoPE codes, four float32 per-128 scales, then 64 bf16 RoPE values.  The
contract receives the three logical tensors; the kernel baseline and validation pack contiguous
logical inputs, while the service route passes three views of the packed pool (storage shared,
row stride 656 bytes, byte offsets 0/512/528), which pack_kv_rows returns as the packed view
without a copy.  The kernel reads each scale's exponent, so validation packing keeps only the
float32 exponent bits of the drawn scale values (service scales are already powers of two)."""

from __future__ import annotations

import torch

__all__ = [
    "KV_NOPE_VALUES",
    "KV_ROW_BYTES",
    "KV_SCALE_GROUP",
    "KV_SCALE_VALUES",
    "KV_ROPE_VALUES",
    "contains_kv_rows",
    "pack_kv_rows",
    "unpack_kv_rows",
]

KV_NOPE_VALUES = 512
KV_SCALE_VALUES = 4
KV_SCALE_GROUP = 128
KV_ROPE_VALUES = 64
KV_ROW_BYTES = KV_NOPE_VALUES + 4 * KV_SCALE_VALUES + 2 * KV_ROPE_VALUES


def unpack_kv_rows(kv):
    """Three zero-copy views (kv_nope, kv_scales, kv_rope) of packed [n_slots, 656] uint8 rows."""
    if kv.shape[-1] != KV_ROW_BYTES:
        raise ValueError(f"an fp8_ds_mla row occupies {KV_ROW_BYTES} bytes")
    rows = kv.view(torch.uint8).reshape(kv.shape[0], KV_ROW_BYTES)
    return (
        rows[:, :KV_NOPE_VALUES].view(torch.float8_e4m3fn),
        rows[:, KV_NOPE_VALUES : KV_NOPE_VALUES + 4 * KV_SCALE_VALUES].view(torch.float32),
        rows[:, KV_NOPE_VALUES + 4 * KV_SCALE_VALUES :].view(torch.bfloat16),
    )


def _is_packed_row_views(kv_nope, kv_scales, kv_rope) -> bool:
    try:
        if kv_nope.dim() != 2 or kv_scales.dim() != 2 or kv_rope.dim() != 2:
            return False
        n = kv_nope.shape[0]
        if tuple(kv_nope.shape) != (n, KV_NOPE_VALUES) or tuple(kv_scales.shape) != (n, KV_SCALE_VALUES):
            return False
        if tuple(kv_rope.shape) != (n, KV_ROPE_VALUES):
            return False
        if (
            kv_nope.dtype != torch.float8_e4m3fn
            or kv_scales.dtype != torch.float32
            or kv_rope.dtype != torch.bfloat16
        ):
            return False
        if kv_nope.stride() != (KV_ROW_BYTES, 1):
            return False
        if kv_scales.stride() != (KV_ROW_BYTES // 4, 1) or kv_rope.stride() != (KV_ROW_BYTES // 2, 1):
            return False
        storage = kv_nope.untyped_storage().data_ptr()
        if (
            kv_scales.untyped_storage().data_ptr() != storage
            or kv_rope.untyped_storage().data_ptr() != storage
        ):
            return False
        base = kv_nope.data_ptr()
        return (
            kv_scales.data_ptr() - base == KV_NOPE_VALUES and kv_rope.data_ptr() - base == KV_NOPE_VALUES + 16
        )
    except Exception:  # noqa: BLE001 - leave unusual tensors to the pack path
        return False


def pack_kv_rows(kv_nope, kv_scales, kv_rope):
    """[n_slots, 656] uint8 packed rows; a zero-copy view for the service route's packed-row views."""
    if _is_packed_row_views(kv_nope, kv_scales, kv_rope):
        n = kv_nope.shape[0]
        return kv_nope.as_strided((n, KV_ROW_BYTES), (KV_ROW_BYTES, 1), kv_nope.storage_offset()).view(
            torch.uint8
        )
    n = kv_nope.shape[0]
    out = torch.empty((n, KV_ROW_BYTES), dtype=torch.uint8, device=kv_nope.device)
    out[:, :KV_NOPE_VALUES] = kv_nope.reshape(n, KV_NOPE_VALUES).contiguous().view(torch.uint8)
    scales = kv_scales.reshape(n, KV_SCALE_VALUES).to(torch.float32).contiguous()
    bits = scales.view(torch.int32)
    out[:, KV_NOPE_VALUES : KV_NOPE_VALUES + 16] = (((bits >> 23) & 0xFF) << 23).view(torch.uint8)
    out[:, KV_NOPE_VALUES + 16 :] = kv_rope.reshape(n, KV_ROPE_VALUES).contiguous().view(torch.uint8)
    return out


def contains_kv_rows(kv, dtype=None):
    """Exact fp8_ds_mla row domain: power-of-two scales 2**-13..2**7, non-NaN codes, finite RoPE."""
    if kv is None or kv.shape[-1] != KV_ROW_BYTES:
        return False
    if kv.dtype != torch.uint8:
        return False
    raw = kv.reshape(-1, KV_ROW_BYTES)
    codes = raw[:, :KV_NOPE_VALUES]
    bits = raw[:, KV_NOPE_VALUES : KV_NOPE_VALUES + 16].contiguous().view(torch.int32)
    exponents = bits >> 23
    is_power = ((bits & 0x7FFFFF) == 0) & (exponents >= 127 - 13) & (exponents <= 127 + 7)
    rope = raw[:, KV_NOPE_VALUES + 16 :].contiguous().view(torch.bfloat16)
    return bool(is_power.all() & ((codes & 0x7F) != 0x7F).all() & rope.isfinite().all())
