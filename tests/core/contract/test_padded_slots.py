# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Pool slots of a batch with padding rows: any number of rows at slot 0, the others at slots of their own."""

import pytest
import torch

from aklr.core.contract.semantics import DType, PaddedSlotsDistribution


@pytest.mark.parametrize(
    ("rows", "hi", "padded"),
    [(8, 4095, {0, 1, 2, 3, 4}), (1, 9, {0}), (4, 2, {2})],
    ids=["up_to_half_the_rows", "one_row", "a_pool_too_small_for_the_rows"],
)
def test_the_last_rows_are_drawn_as_padding(rows, hi, padded):
    distribution, seen = PaddedSlotsDistribution(hi=hi), set()
    for seed in range(32):
        slots = distribution.sample((rows,), DType.INT64, torch.Generator().manual_seed(seed))
        assert slots.dtype == torch.int64 and distribution.contains(slots, DType.INT64)
        live = int((slots != 0).sum())
        assert not slots[live:].any()
        seen.add(rows - live)
    assert seen == padded


@pytest.mark.parametrize(
    ("slots", "inside"),
    [([3, 7, 0, 0, 0], True), ([3, 7, 3], False), ([3, 10], False), ([-1, 3], False)],
    ids=["padding", "a_shared_slot", "past_the_pool", "negative"],
)
def test_only_the_padding_slot_repeats(slots, inside):
    assert PaddedSlotsDistribution(hi=9).contains(torch.tensor(slots), DType.INT64) is inside
