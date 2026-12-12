# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DistinctNonzeroDistribution, DType


@pytest.mark.parametrize("n", [5, 9, 30], ids=["fewer", "every", "more"])
def test_distinct_nonzero_sample_and_domain(n):
    distribution = DistinctNonzeroDistribution(hi=9)
    values = distribution.sample((n,), DType.INT64, torch.Generator().manual_seed(1))
    assert tuple(values.shape) == (n,) and values.dtype == torch.int64
    assert distribution.contains(values, DType.INT64)
    mapped = values[: min(n, 9)]
    assert (mapped > 0).all() and mapped.unique().numel() == mapped.numel()
    assert (values[9:] == 0).all()


def test_distinct_nonzero_accepts_repeated_zeros():
    assert DistinctNonzeroDistribution(hi=9).contains(torch.tensor([0, 3, 0, 7, 0]), DType.INT64)


def test_distinct_nonzero_rejects_a_repeated_slot_and_out_of_range():
    distribution = DistinctNonzeroDistribution(hi=9)
    assert not distribution.contains(torch.tensor([0, 3, 3]), DType.INT64)
    assert not distribution.contains(torch.tensor([0, 10]), DType.INT64)
    assert not distribution.contains(torch.tensor([-1, 2]), DType.INT64)
