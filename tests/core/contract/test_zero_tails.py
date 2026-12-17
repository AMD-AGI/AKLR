# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, ZeroTailsDistribution, to_float32


def tails(values, dim, period, zeros):
    """``values``' last ``zeros`` entries of each ``period`` along ``dim``."""
    return values.unflatten(dim, (-1, period)).narrow(dim + 1 if dim >= 0 else dim, period - zeros, zeros)


@pytest.mark.parametrize(
    ("dtype", "storage_shape", "dim"),
    [
        (DType.BFLOAT16, (3, 16, 8), 1),
        # an expert's gate rows and up rows, each padded; 4-bit values two a byte along the last dim only
        (DType.FLOAT4_E2M1, (3, 16, 4), 1),
        (DType.FLOAT4_E2M1, (3, 4, 8), 2),
        (DType.FLOAT4_E2M1, (3, 4, 8), -1),
    ],
)
def test_zero_tails_sample_and_domain(dtype, storage_shape, dim):
    distribution = ZeroTailsDistribution(zeros=2, period=8, dim=dim)
    values = distribution.sample(storage_shape, dtype, torch.Generator().manual_seed(5))
    assert tuple(values.shape) == storage_shape
    assert distribution.contains(values, dtype)
    decoded = to_float32(values, dtype)
    assert tails(decoded, dim, 8, 2).count_nonzero() == 0
    assert tails(decoded, dim, 8, 6).count_nonzero() > 0  # the leading entries are drawn


@pytest.mark.parametrize("dtype", [DType.BFLOAT16, DType.FLOAT4_E2M1])
def test_zero_tails_rejects_values_in_a_tail(dtype):
    distribution = ZeroTailsDistribution(zeros=2, period=8, dim=1)
    values = distribution.sample((2, 16, 4), dtype, torch.Generator().manual_seed(5))
    words = values.view(torch.uint8) if dtype == DType.FLOAT4_E2M1 else values
    words[1, 7, 0] = 2  # the first period's tail; 2 is fp4's 1.0 in a byte's low nibble
    assert not distribution.contains(values, dtype)


def test_zero_tails_rejects_a_dim_of_no_whole_periods():
    distribution = ZeroTailsDistribution(zeros=2, period=8, dim=1)
    with pytest.raises(ValueError, match="periods"):
        distribution.sample((2, 12, 4), DType.BFLOAT16, torch.Generator().manual_seed(5))
    assert not distribution.contains(torch.zeros(2, 12, 4, dtype=torch.bfloat16), DType.BFLOAT16)


def test_zero_tails_is_for_finite_kinds():
    distribution = ZeroTailsDistribution(zeros=2, period=8, dim=1)
    assert distribution.accepts_dtype(DType.FLOAT4_E2M1)
    assert distribution.accepts_dtype(DType.BFLOAT16)
    assert not distribution.accepts_dtype(DType.FLOAT8_E8M0)
