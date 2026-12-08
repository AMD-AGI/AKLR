# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""SparseTopkDistribution: a sparse attention row's top-k positions or blocks."""

import pytest
import torch

from aklr.core.contract.semantics import SparseTopkDistribution


def test_rows_draw_distinct_entries_of_the_lower_half_then_their_marks():
    distribution = SparseTopkDistribution(hi=1023)
    sampled = distribution.sample((8, 64), "int32", torch.Generator().manual_seed(0))
    assert sampled.dtype == torch.int32 and distribution.contains(sampled, "int32")
    for r, row in enumerate(sampled.tolist()):
        kept = [entry for entry in row if 0 <= entry < 512]
        assert len(kept) == (64 if r % 4 in (0, 3) else 62)
        # a row repeats nothing but, every fourth row, its first entry
        assert len(set(kept)) == (62 if r % 4 else 64)
        assert row.count(-1) == (2 if r % 4 == 1 else 0)
        assert row.count(1023) == (2 if r % 4 == 2 else 0)
        assert row.count(row[0]) == (3 if r % 4 == 3 else 1)


def test_a_seed_draws_the_same_rows():
    distribution = SparseTopkDistribution(hi=1 << 20)
    first, second = (
        distribution.sample((300, 2051), "int32", torch.Generator().manual_seed(7)) for _ in range(2)
    )
    assert first.equal(second)


def test_seeds_draw_other_rows():
    distribution = SparseTopkDistribution(hi=1 << 20)
    first, second = (
        distribution.sample((4, 512), "int32", torch.Generator().manual_seed(seed)) for seed in (1, 2)
    )
    assert not first.equal(second)


@pytest.mark.parametrize(("hi", "held"), [(5, 3), (1, 1), (0, 1)])
def test_a_small_table_draws_the_entries_it_holds(hi, held):
    distribution = SparseTopkDistribution(hi=hi)
    sampled = distribution.sample((300, 16), "int32", torch.Generator().manual_seed(hi))
    assert distribution.contains(sampled, "int32")
    first = sampled[0].tolist()
    assert sorted(first[:held]) == list(range(held)) and first[held:] == [-1] * (16 - held)


@pytest.mark.parametrize(
    ("values", "inside"),
    [
        ([[3, 1, -1, -1]], True),
        ([[3, 3, -1, 7]], True),
        ([[-1, 3, -1, 3]], True),
        ([[3, 8, -1, -1]], False),
        ([[3, -2, -1, -1]], False),
    ],
)
def test_contains_every_entry_of_the_range_in_any_order_and_number(values, inside):
    distribution = SparseTopkDistribution(hi=7)
    assert distribution.contains(torch.tensor(values, dtype=torch.int32), "int32") is inside


def test_accepts_signed_integers_that_hold_hi():
    assert SparseTopkDistribution(hi=1 << 20).accepts_dtype("int32")
    assert not SparseTopkDistribution(hi=1 << 40).accepts_dtype("int32")
    assert not SparseTopkDistribution(hi=7).accepts_dtype("bfloat16")


def test_every_64th_row_starts_with_the_contexts_first_entries():
    sampled = SparseTopkDistribution(hi=1023).sample((128, 64), "int32", torch.Generator().manual_seed(0))
    for r in (63, 127):
        head = sampled[r, :8].tolist()
        # a drawn order of 0 .. 7, less the row's two repeats of its first entry
        assert set(head) <= set(range(8)) and len(set(head)) >= 6
    assert not set(sampled[62, :8].tolist()) <= set(range(8))


def test_a_64th_row_of_a_small_table_starts_with_what_the_table_holds():
    sampled = SparseTopkDistribution(hi=2).sample((64, 16), "int32", torch.Generator().manual_seed(0))
    assert set(sampled[63, :3].tolist()) <= {0, 1, 2} and sampled[63].max() <= 2
