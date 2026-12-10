# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DrawnSparseTopkDistribution, DType, SparseTopkDistribution


def test_drawn_sparse_topk_draws_as_sparse_topk_of_its_drawn_range():
    drawn = DrawnSparseTopkDistribution(hi=100000, draw_hi=4095)
    rows = drawn.sample((128, 64), DType.INT32, torch.Generator().manual_seed(3))
    same = SparseTopkDistribution(hi=4095).sample((128, 64), DType.INT32, torch.Generator().manual_seed(3))
    assert torch.equal(rows, same)


def test_drawn_sparse_topk_accepts_every_position_of_its_range():
    drawn = DrawnSparseTopkDistribution(hi=100000, draw_hi=4095)
    assert drawn.contains(torch.tensor([[-1, 0, 4096, 100000]], dtype=torch.int32), DType.INT32)
    assert not drawn.contains(torch.tensor([[100001]], dtype=torch.int32), DType.INT32)
    assert not drawn.contains(torch.tensor([[-2]], dtype=torch.int32), DType.INT32)


def test_drawn_sparse_topk_needs_the_drawn_range_inside():
    drawn = DrawnSparseTopkDistribution(hi=10, draw_hi=20)
    with pytest.raises(ValueError, match="drawn"):
        drawn.sample((4, 4), DType.INT32, torch.Generator())
