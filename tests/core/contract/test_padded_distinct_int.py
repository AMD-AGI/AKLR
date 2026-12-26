# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, PaddedDistinctIntDistribution


def _slots(pad_rows=0):
    return PaddedDistinctIntDistribution(lo=1, hi=1023, pads=(-1, 0), pad_rows=pad_rows)


@pytest.mark.parametrize("pad_rows", [0, 3])
def test_padded_distinct_int_draws_distinct_values_then_pads(pad_rows):
    distribution = _slots(pad_rows)
    drawn = distribution.sample((18,), DType.INT32, torch.Generator().manual_seed(3))
    assert tuple(drawn.shape) == (18,) and drawn.dtype == torch.int32
    assert distribution.contains(drawn, DType.INT32)
    real = drawn[: 18 - pad_rows]
    assert real.unique().numel() == real.numel() and int(real.min()) >= 1 and int(real.max()) <= 1023
    assert (drawn[18 - pad_rows :] == -1).all()


def test_padded_distinct_int_lets_only_the_pads_repeat():
    distribution = _slots()
    assert distribution.contains(torch.tensor([5, -1, 9, -1, 0, 0]), DType.INT32)
    assert not distribution.contains(torch.tensor([5, -1, 9, 5]), DType.INT32)
    assert not distribution.contains(torch.tensor([5, -2, 9]), DType.INT32)
    assert not distribution.contains(torch.tensor([5, 1024]), DType.INT32)


def test_padded_distinct_int_needs_room_for_its_pads():
    with pytest.raises(ValueError, match="pad entries"):
        _slots(7).sample((6,), DType.INT32, torch.Generator())
