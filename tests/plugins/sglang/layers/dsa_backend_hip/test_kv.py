# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The fp8_ds_mla packed-row pack/unpack and the service-row domain check."""

import torch

from aklr.plugins.sglang.layers.dsa_backend_hip.kv import (
    KV_ROW_BYTES,
    contains_kv_rows,
    pack_kv_rows,
    unpack_kv_rows,
)


def valid_rows(n=7):
    codes = torch.randint(0, 126, (n, 512), dtype=torch.uint8)
    codes[:, 0] = 0x7E
    exps = torch.randint(127 - 13, 127 + 7 + 1, (n, 4), dtype=torch.int32)
    scales = (exps << 23).view(torch.uint8).view(n, 16)
    rope = torch.randn(n, 64, dtype=torch.bfloat16).view(torch.uint8)
    return torch.cat([codes, scales, rope.view(n, -1)], dim=1)


def test_pack_unpack_roundtrip_and_zero_copy_service_views():
    packed = valid_rows()
    assert packed.shape == (7, KV_ROW_BYTES)
    assert contains_kv_rows(packed)
    nope, scales, rope = unpack_kv_rows(packed)
    assert (
        nope.dtype == torch.float8_e4m3fn and scales.dtype == torch.float32 and rope.dtype == torch.bfloat16
    )
    assert nope.data_ptr() == packed.data_ptr()
    assert scales.data_ptr() == packed.data_ptr() + 512
    assert rope.data_ptr() == packed.data_ptr() + 528
    again = pack_kv_rows(nope, scales, rope)
    assert again.data_ptr() == packed.data_ptr() and torch.equal(again, packed)


def test_pack_from_contiguous_logical_parts_keeps_power_of_two_scales():
    nope = torch.zeros(3, 512, dtype=torch.float8_e4m3fn)
    scales = torch.tensor([[2.0**-10, 2.0**-7, 2.0**3, 2.0**7]] * 3, dtype=torch.float32)
    rope = torch.zeros(3, 64, dtype=torch.bfloat16)
    packed = pack_kv_rows(nope, scales, rope)
    assert packed.shape == (3, KV_ROW_BYTES)
    assert contains_kv_rows(packed)
    got, _, _ = unpack_kv_rows(packed)
    assert got.data_ptr() != nope.data_ptr()


def test_contains_kv_rows_rejects_each_out_of_domain_byte():
    packed = valid_rows()
    bad = packed.clone()
    bad[0, 512] = 1  # mantissa bits of the first float32 scale
    assert not contains_kv_rows(bad)
    bad = packed.clone()
    bad[0, 512:516] = torch.tensor([2.0**-14], dtype=torch.float32).view(torch.uint8)
    assert not contains_kv_rows(bad)
    bad = packed.clone()
    bad[0, 512:516] = torch.tensor([2.0**8], dtype=torch.float32).view(torch.uint8)
    assert not contains_kv_rows(bad)
    bad = packed.clone()
    bad[0, 0] = 0x7F  # e4m3fn NaN
    assert not contains_kv_rows(bad)
    bad = packed.clone()
    bad[0, 528:530] = torch.tensor([float("nan")], dtype=torch.bfloat16).view(torch.uint8)
    assert not contains_kv_rows(bad)
