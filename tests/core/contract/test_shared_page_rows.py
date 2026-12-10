# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, SharedPageRowsDistribution


@pytest.mark.parametrize("shape", [(8, 64), (6, 300), (1, 5)], ids=["even", "ragged", "single"])
def test_shared_page_rows_sample_and_domain(shape):
    distribution = SharedPageRowsDistribution(lo=0, hi=999, group=4)
    table = distribution.sample(shape, DType.INT32, torch.Generator().manual_seed(3))
    assert tuple(table.shape) == shape
    assert table.dtype == torch.int32
    assert distribution.contains(table, DType.INT32)
    for start in range(0, shape[0], 4):
        rows = table[start : start + 4]
        assert (rows == rows[0]).all()
        assert rows[0].unique().numel() == shape[1]
    if shape[0] > 4:
        assert not torch.equal(table[0], table[4])


def test_shared_page_rows_rejects_out_of_range():
    distribution = SharedPageRowsDistribution(lo=0, hi=99, group=4)
    table = distribution.sample((4, 10), DType.INT32, torch.Generator().manual_seed(0))
    table[1, 2] = 100
    assert not distribution.contains(table, DType.INT32)


def test_shared_page_rows_needs_enough_values():
    with pytest.raises(ValueError, match="distinct"):
        SharedPageRowsDistribution(lo=0, hi=9, group=4).sample((4, 11), DType.INT32, torch.Generator())


def test_shared_page_rows_accepts_repeated_pages():
    """A row's columns past its length are stale and unread: repeats there are in the domain."""
    distribution = SharedPageRowsDistribution(lo=0, hi=99, group=4)
    table = distribution.sample((4, 10), DType.INT32, torch.Generator().manual_seed(0))
    table[:, 6:] = 0
    assert distribution.contains(table, DType.INT32)
