# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, LeadingFiniteDistribution


@pytest.mark.parametrize(("shape", "dim"), [((6, 8, 16), 1), ((6, 8, 16), -2), ((5, 4), 1)])
def test_leading_finite_sample_and_domain(shape, dim):
    distribution = LeadingFiniteDistribution(filled=4, dim=dim)
    q = distribution.sample(shape, DType.BFLOAT16, torch.Generator().manual_seed(5))
    assert tuple(q.shape) == shape
    assert q.dtype == torch.bfloat16
    assert distribution.contains(q, DType.BFLOAT16)
    assert q.narrow(dim, 0, 4).count_nonzero() > 0
    assert q.narrow(dim, 4, shape[dim] - 4).count_nonzero() == 0


def test_leading_finite_rejects_values_in_the_padding():
    distribution = LeadingFiniteDistribution(filled=4, dim=1)
    q = distribution.sample((2, 8, 16), DType.BFLOAT16, torch.Generator().manual_seed(5))
    q[1, 4, 3] = 0.5
    assert not distribution.contains(q, DType.BFLOAT16)
    q[1, 4, 3] = 0
    q[0, 0, 0] = float("inf")
    assert not distribution.contains(q, DType.BFLOAT16)


def test_leading_finite_is_for_cast_floats():
    distribution = LeadingFiniteDistribution(filled=4, dim=1)
    assert distribution.accepts_dtype(DType.BFLOAT16)
    assert not distribution.accepts_dtype(DType.INT32)
