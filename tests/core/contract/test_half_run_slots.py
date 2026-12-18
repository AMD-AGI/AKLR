# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, HalfRunSlotsDistribution, contains


@pytest.mark.parametrize("n", [1, 37, 512])
def test_half_run_slots_draws_distinct_slots_in_first_halves(n):
    distribution = HalfRunSlotsDistribution(hi=1023, run=128)
    slots = distribution.sample((n,), DType.INT64, torch.Generator().manual_seed(1))
    assert slots.dtype == torch.int64
    assert tuple(slots.shape) == (n,)
    assert ((slots >= 0) & (slots <= 1023)).all()
    assert (slots % 256 < 128).all()
    assert slots.unique().numel() == n
    assert distribution.contains(slots, DType.INT64)


def test_half_run_slots_reach_every_first_half():
    distribution = HalfRunSlotsDistribution(hi=1023, run=128)
    slots = distribution.sample((512,), DType.INT64, torch.Generator().manual_seed(0))
    assert sorted(slots.tolist()) == [s for s in range(1024) if s % 256 < 128]


@pytest.mark.parametrize("bad", [128, 1024, -1], ids=["second-half", "past-hi", "negative"])
def test_half_run_slots_rejects_slots_outside(bad):
    distribution = HalfRunSlotsDistribution(hi=1023, run=128)
    slots = torch.tensor([0, 5, bad])
    assert not distribution.contains(slots, DType.INT64)


def test_half_run_slots_rejects_repeats():
    assert not HalfRunSlotsDistribution(hi=1023, run=128).contains(torch.tensor([3, 7, 3]), DType.INT64)


def test_half_run_slots_needs_enough_slots():
    with pytest.raises(ValueError, match="distinct"):
        HalfRunSlotsDistribution(hi=255, run=128).sample((129,), DType.INT64, torch.Generator())


def test_half_run_slots_is_a_contract_distribution():
    spec = HalfRunSlotsDistribution(hi=1023, run=128).model_dump()
    assert contains(spec, torch.tensor([0, 300]), DType.INT64)
    assert not HalfRunSlotsDistribution(hi=1023, run=128).accepts_dtype(DType.FLOAT32)
