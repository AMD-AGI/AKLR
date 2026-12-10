# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DrawnIntRangeDistribution, DType


def test_drawn_int_range_draws_its_inner_range():
    distribution = DrawnIntRangeDistribution(lo=0, hi=1000, draw_lo=500, draw_hi=1000)
    lengths = distribution.sample((4096,), DType.INT32, torch.Generator().manual_seed(1))
    assert lengths.dtype == torch.int32
    assert int(lengths.min()) >= 500
    assert int(lengths.max()) <= 1000
    assert lengths.unique().numel() > 100


def test_drawn_int_range_accepts_the_whole_range():
    distribution = DrawnIntRangeDistribution(lo=0, hi=1000, draw_lo=500, draw_hi=1000)
    assert distribution.contains(torch.tensor([0, 3, 499, 1000], dtype=torch.int32), DType.INT32)
    assert not distribution.contains(torch.tensor([0, 1001], dtype=torch.int32), DType.INT32)
    assert not distribution.contains(torch.tensor([-1, 7], dtype=torch.int32), DType.INT32)


def test_drawn_int_range_needs_the_drawn_range_inside():
    distribution = DrawnIntRangeDistribution(lo=10, hi=20, draw_lo=5, draw_hi=20)
    with pytest.raises(ValueError, match="drawn"):
        distribution.sample((4,), DType.INT32, torch.Generator())
