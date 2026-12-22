# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pool slots of a batch with padding rows: any number of rows at the padding slot 0, the other
rows' slots distinct."""

import pytest
import torch

from aklr.core.contract.semantics import DType, PaddedSlotsDistribution


def draws(rows, hi, seeds=64):
    distribution = PaddedSlotsDistribution(hi=hi)
    return [
        distribution.sample((rows,), DType.INT64, torch.Generator().manual_seed(seed))
        for seed in range(seeds)
    ]


@pytest.mark.parametrize(("rows", "hi"), [(8, 15), (8, 4095), (128, 255), (5, 9)])
def test_padding_rows_are_the_last_rows_and_the_others_distinct(rows, hi):
    distribution = PaddedSlotsDistribution(hi=hi)
    padded = []
    for slots in draws(rows, hi):
        assert slots.dtype == torch.int64 and slots.shape == (rows,)
        live = int((slots != 0).sum())
        assert bool((slots[:live] != 0).all()) and bool((slots[live:] == 0).all())
        assert slots[:live].unique().numel() == live and int(slots.max()) <= hi
        assert distribution.contains(slots, DType.INT64)
        padded.append(rows - live)
    # draws without padding rows, draws with several at the one slot, never more than half the rows
    assert 0 in padded and max(padded) > 1 and max(padded) <= rows // 2
    assert 16 <= sum(p == 0 for p in padded) <= 48


def test_an_engine_s_pool_gives_slots_past_32_bits_of_bytes():
    """A rollout engine's pool: 3914526 slots and the padding slot."""
    for slots in draws(8, 3914526, seeds=2):
        live = slots[slots != 0]
        assert live.unique().numel() == live.numel() and int(live.max()) > 2**16
        assert PaddedSlotsDistribution(hi=3914526).contains(slots, DType.INT64)


def test_one_row_is_never_drawn_as_padding():
    assert all(int(slots) != 0 for slots in draws(1, 1))


@pytest.mark.parametrize(("rows", "hi", "padding"), [(4, 3, 1), (4, 2, 2), (1, 0, 1)])
def test_a_pool_with_fewer_other_slots_than_rows_pads_the_rest(rows, hi, padding):
    """A pool of ``hi`` + 1 slots holds ``hi`` rows apart from its padding slot."""
    for slots in draws(rows, hi, seeds=8):
        assert int((slots == 0).sum()) >= padding
        assert PaddedSlotsDistribution(hi=hi).contains(slots, DType.INT64)


@pytest.mark.parametrize(
    ("slots", "contained"),
    [
        ([3, 7, 0, 0, 0], True),
        ([0, 0, 0], True),
        ([0, 4, 0, 9], True),
        ([3, 7, 3], False),
        ([3, 10], False),
        ([-1, 3], False),
    ],
    ids=[
        "a_graph_s_padding",
        "all_padding",
        "padding_anywhere",
        "a_shared_slot",
        "past_the_pool",
        "negative",
    ],
)
def test_repeated_padding_slots_are_in_the_distribution_and_shared_slots_are_not(slots, contained):
    """Five requests in an eight-row decode graph: its three padding rows all name slot 0."""
    distribution = PaddedSlotsDistribution(hi=9)
    assert distribution.contains(torch.tensor(slots, dtype=torch.int64), DType.INT64) is contained


def test_slots_are_integers_that_hold_the_pool():
    distribution = PaddedSlotsDistribution(hi=3914526)
    assert distribution.accepts_dtype(DType.INT64) and distribution.accepts_dtype(DType.INT32)
    assert not distribution.accepts_dtype(DType.BFLOAT16)
