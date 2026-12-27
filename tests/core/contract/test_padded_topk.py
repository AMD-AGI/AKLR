# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.semantics import DType, PaddedTopkDistribution


def test_padded_topk_draws_distinct_rows_then_padded_rows():
    distribution = PaddedTopkDistribution(lo=0, hi=287, pad=0)
    ids = distribution.sample((128, 8), DType.INT32, torch.Generator().manual_seed(1))
    assert ids.dtype == torch.int32
    assert int(ids.min()) >= 0
    assert int(ids.max()) <= 287
    routed, padded = ids[:96], ids[96:]
    assert all(row.unique().numel() == 8 for row in routed)
    assert routed.unique().numel() > 100
    assert bool((padded == 0).all())


def test_padded_topk_pads_no_row_of_a_call_of_under_four():
    distribution = PaddedTopkDistribution(lo=0, hi=287, pad=0)
    ids = distribution.sample((3, 8), DType.INT32, torch.Generator().manual_seed(1))
    assert all(row.unique().numel() == 8 for row in ids)


def test_padded_topk_accepts_padded_rows_anywhere_and_no_other_repeat():
    distribution = PaddedTopkDistribution(lo=0, hi=287, pad=0)
    routed = [5, 1, 287, 0]
    padded = [0, 0, 0, 0]
    assert distribution.contains(torch.tensor([padded, routed, padded]), DType.INT32)
    assert distribution.contains(torch.tensor([routed, routed]), DType.INT32)
    assert not distribution.contains(torch.tensor([routed, [5, 5, 1, 2]]), DType.INT32)
    assert not distribution.contains(torch.tensor([routed, [3, 3, 3, 3]]), DType.INT32)
    assert not distribution.contains(torch.tensor([routed, [5, 1, 288, 0]]), DType.INT32)
    assert not distribution.contains(torch.tensor([routed, [5, 1, -1, 0]]), DType.INT32)
