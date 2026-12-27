# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.semantics import DType, PaddedLogUniformDistribution, PaddedTopkDistribution


def test_padded_log_uniform_draws_positive_rows_then_zero_rows():
    distribution = PaddedLogUniformDistribution(log2_lo=-4, log2_hi=0)
    weights = distribution.sample((128, 8), DType.FLOAT32, torch.Generator().manual_seed(1))
    assert weights.dtype == torch.float32
    assert float(weights[:96].min()) >= 2.0**-4
    assert float(weights[:96].max()) <= 1.0
    assert bool((weights[96:] == 0).all())


def test_padded_log_uniform_zeroes_the_rows_padded_topk_pads():
    weights = PaddedLogUniformDistribution(log2_lo=-4, log2_hi=0)
    ids = PaddedTopkDistribution(lo=1, hi=287, pad=0)
    for rows in (1, 3, 4, 7, 48, 577):
        drawn_weights = weights.sample((rows, 8), DType.FLOAT32, torch.Generator().manual_seed(rows))
        drawn_ids = ids.sample((rows, 8), DType.INT32, torch.Generator().manual_seed(rows))
        assert torch.equal((drawn_weights == 0).all(dim=-1), (drawn_ids == 0).all(dim=-1))


def test_padded_log_uniform_accepts_zero_rows_anywhere_and_no_other_zero():
    distribution = PaddedLogUniformDistribution(log2_lo=-4, log2_hi=0)
    routed = [0.5, 2.0, 0.01]
    padded = [0.0, 0.0, 0.0]
    assert distribution.contains(torch.tensor([padded, routed, padded]), DType.FLOAT32)
    assert not distribution.contains(torch.tensor([routed, [0.5, 0.0, 0.5]]), DType.FLOAT32)
    assert not distribution.contains(torch.tensor([routed, [0.5, -1.0, 0.5]]), DType.FLOAT32)
    assert not distribution.contains(torch.tensor([routed, [0.5, float("inf"), 0.5]]), DType.FLOAT32)
