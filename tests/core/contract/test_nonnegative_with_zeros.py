# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, NonnegativeWithZerosDistribution


@pytest.mark.parametrize("n, zeros", [(1, 0), (4, 2), (4, 4)])
def test_nonnegative_with_zeros_draws_its_zeros_anywhere(n, zeros):
    distribution = NonnegativeWithZerosDistribution(zeros=zeros)
    places = set()
    for seed in range(8):
        drawn = distribution.sample((n,), DType.FLOAT32, torch.Generator().manual_seed(seed))
        assert distribution.contains(drawn, DType.FLOAT32)
        assert int((drawn == 0).sum()) == zeros and bool((drawn[drawn != 0] >= 0.25).all())
        places |= set((drawn == 0).nonzero().flatten().tolist())
    if 0 < zeros < n:
        assert len(places) > zeros  # not always the same places


def test_nonnegative_with_zeros_takes_every_finite_value_from_zero():
    distribution = NonnegativeWithZerosDistribution(zeros=0)
    assert distribution.contains(torch.tensor([0.0, 0.7, 0.0, 100.0]), DType.FLOAT32)
    assert not distribution.contains(torch.tensor([0.7, -0.5]), DType.FLOAT32)
    assert not distribution.contains(torch.tensor([0.7, float("inf")]), DType.FLOAT32)
