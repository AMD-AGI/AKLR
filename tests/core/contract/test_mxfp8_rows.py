# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, Mxfp8RowsDistribution, contains, to_float32

ROWS, COLS = 24, 512


def draw(seed=0):
    shapes = {"rows": (ROWS, COLS), "codes": (ROWS, COLS), "scales": (ROWS, COLS // 32)}
    dtypes = {"rows": DType.BFLOAT16, "codes": DType.FLOAT8_E4M3FN, "scales": DType.FLOAT8_E8M0}
    return {
        field: Mxfp8RowsDistribution(field=field).sample(
            shapes[field], dtypes[field], torch.Generator().manual_seed(seed)
        )
        for field in shapes
    }


def test_the_codes_and_scales_are_the_rows_rounded_to_mxfp8():
    drawn = draw()
    rows = drawn["rows"].float()
    codes = to_float32(drawn["codes"], DType.FLOAT8_E4M3FN).unflatten(-1, (-1, 32))
    scales = to_float32(drawn["scales"], DType.FLOAT8_E8M0).unsqueeze(-1)
    # each block's scale the least power of two that puts its largest value within e4m3's 448: that value's code
    # past 224, or 224 rounded down to
    largest = codes.abs().amax(dim=-1)
    assert ((largest >= 224) & (largest <= 448)).all()
    # every value within half an e4m3 step of the row: 2**-4 of it, or the smallest subnormal step's half
    error = (codes * scales).flatten(-2) - rows
    assert (error.abs() <= rows.abs() / 16 + scales.flatten(-2).repeat_interleave(32, dim=-1) * 2**-10).all()
    assert rows.std() == pytest.approx(1.0, abs=0.05)  # FiniteDistribution's N(0, 1)


def test_every_field_of_a_call_is_drawn_alike_whatever_the_generator():
    a, b = draw(seed=1), draw(seed=9)
    assert all(torch.equal(a[field].view(torch.uint8), b[field].view(torch.uint8)) for field in a)


def test_the_drawn_fields_are_in_the_domain_and_a_nan_code_is_not():
    drawn = draw()
    for field, dtype in (
        ("rows", DType.BFLOAT16),
        ("codes", DType.FLOAT8_E4M3FN),
        ("scales", DType.FLOAT8_E8M0),
    ):
        assert contains({"kind": "mxfp8_rows", "field": field}, drawn[field], dtype)
    nan = drawn["codes"].clone()
    nan.view(torch.uint8)[0, 0] = 0x7F
    assert not contains({"kind": "mxfp8_rows", "field": "codes"}, nan, DType.FLOAT8_E4M3FN)
    assert not Mxfp8RowsDistribution(field="codes").accepts_dtype(DType.BFLOAT16)
