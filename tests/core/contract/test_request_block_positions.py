# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, RequestBlockPositionsDistribution


@pytest.mark.parametrize("group", [1, 6])
def test_request_block_positions_sample_and_domain(group):
    distribution = RequestBlockPositionsDistribution(lo=0, hi=8191, group=group)
    rows = distribution.sample((48,), DType.INT64, torch.Generator().manual_seed(4))
    assert tuple(rows.shape) == (48,) and rows.dtype == torch.int64
    assert distribution.contains(rows, DType.INT64)
    blocks = rows.view(-1, group)
    assert torch.equal(blocks - blocks[:, :1], torch.arange(group).expand_as(blocks))
    assert int(rows.min()) >= 0 and int(rows.max()) <= 8191


def test_request_block_positions_rejects_a_gap_and_out_of_range():
    distribution = RequestBlockPositionsDistribution(lo=0, hi=99, group=3)
    assert not distribution.contains(torch.tensor([5, 6, 8]), DType.INT64)
    assert not distribution.contains(torch.tensor([98, 99, 100]), DType.INT64)
    assert distribution.contains(torch.tensor([97, 98, 99, 0, 1, 2]), DType.INT64)


def test_request_block_positions_needs_whole_runs():
    with pytest.raises(ValueError, match="runs"):
        RequestBlockPositionsDistribution(lo=0, hi=99, group=6).sample((10,), DType.INT64, torch.Generator())
