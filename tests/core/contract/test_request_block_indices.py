# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, RequestBlockIndicesDistribution


@pytest.mark.parametrize("group", [1, 6])
def test_request_block_indices_sample_and_domain(group):
    distribution = RequestBlockIndicesDistribution(lo=0, hi=99, group=group)
    rows = distribution.sample((48,), DType.INT64, torch.Generator().manual_seed(3))
    assert tuple(rows.shape) == (48,) and rows.dtype == torch.int64
    assert distribution.contains(rows, DType.INT64)
    blocks = rows.view(-1, group)
    assert (blocks == blocks[:, :1]).all()
    assert blocks[:, 0].unique().numel() == blocks.shape[0]


def test_request_block_indices_rejects_a_block_of_two_requests():
    distribution = RequestBlockIndicesDistribution(lo=0, hi=99, group=6)
    rows = distribution.sample((12,), DType.INT64, torch.Generator().manual_seed(0))
    rows[3] = (rows[0] + 1) % 100
    assert not distribution.contains(rows, DType.INT64)


def test_request_block_indices_rejects_a_request_in_two_blocks():
    distribution = RequestBlockIndicesDistribution(lo=0, hi=99, group=6)
    rows = distribution.sample((12,), DType.INT64, torch.Generator().manual_seed(0))
    rows[6:] = rows[0]
    assert not distribution.contains(rows, DType.INT64)


def test_request_block_indices_rejects_out_of_range():
    distribution = RequestBlockIndicesDistribution(lo=0, hi=9, group=2)
    rows = torch.tensor([3, 3, 10, 10])
    assert not distribution.contains(rows, DType.INT64)


def test_request_block_indices_needs_whole_blocks_and_enough_requests():
    with pytest.raises(ValueError, match="whole blocks"):
        RequestBlockIndicesDistribution(lo=0, hi=99, group=6).sample((10,), DType.INT64, torch.Generator())
    with pytest.raises(ValueError, match="requests"):
        RequestBlockIndicesDistribution(lo=0, hi=2, group=2).sample((8,), DType.INT64, torch.Generator())
