# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""BlockTopkDistribution: a decode row's selected KV blocks, as a radix top-k leaves them."""

import pytest
import torch

from aklr.core.contract.semantics import BlockTopkDistribution, VisibleLengthDistribution


def _valid(row):
    """The row's entries before its first -1."""
    return row[: row.index(-1)] if -1 in row else row


def test_long_rows_select_distinct_blocks_of_the_lower_half_then_minus_one():
    distribution = BlockTopkDistribution(hi=1023)
    sampled = distribution.sample((8, 16), "int32", torch.Generator().manual_seed(0))
    assert sampled.dtype == torch.int32 and distribution.contains(sampled, "int32")
    for r, row in enumerate(sampled.tolist()):
        valid = _valid(row)
        assert all(0 <= entry < 512 for entry in valid) and len(set(valid)) == len(valid)
        assert row[len(valid) :] == [-1] * (16 - len(valid))
        # every fourth row, from row 1, selects fewer blocks: a context of fewer blocks
        assert (len(valid) < 16) is (r % 4 == 1) and valid


def test_rows_are_not_in_ascending_order():
    sampled = BlockTopkDistribution(hi=1023).sample((16, 16), "int32", torch.Generator().manual_seed(0))
    assert any(row != sorted(row) for row in sampled.tolist())


def test_every_64th_row_selects_what_its_short_length_holds():
    rows = 64 * 9
    sampled = BlockTopkDistribution(hi=1023).sample((1, rows, 16), "int32", torch.Generator().manual_seed(0))
    lengths = VisibleLengthDistribution(hi=1024 * 128).sample(
        (rows,), "int64", torch.Generator().manual_seed(1)
    )
    for r in range(63, rows, 64):
        assert _valid(sampled[0, r].tolist()) == ([0] if lengths[r] else [])


def test_a_seed_draws_the_same_rows():
    distribution = BlockTopkDistribution(hi=1 << 20)
    first, second = (
        distribution.sample((300, 16), "int32", torch.Generator().manual_seed(7)) for _ in range(2)
    )
    assert first.equal(second)


def test_seeds_draw_other_rows():
    distribution = BlockTopkDistribution(hi=1 << 20)
    first, second = (
        distribution.sample((4, 16), "int32", torch.Generator().manual_seed(seed)) for seed in (1, 2)
    )
    assert not first.equal(second)


@pytest.mark.parametrize("hi", [0, 1, 5])
def test_a_small_context_selects_the_blocks_it_holds(hi):
    distribution = BlockTopkDistribution(hi=hi)
    sampled = distribution.sample((300, 16), "int32", torch.Generator().manual_seed(hi))
    assert distribution.contains(sampled, "int32")
    assert sorted(_valid(sampled[0].tolist())) == list(range(max(1, (hi + 1) // 2)))


@pytest.mark.parametrize(
    ("values", "inside"),
    [
        ([[3, 1, -1, -1]], True),
        ([[-1, -1, -1, -1]], True),
        ([[7, 0, 5, 2]], True),
        ([[3, -1, 1, -1]], False),
        ([[3, 3, -1, -1]], False),
        ([[3, 8, -1, -1]], False),
        ([[3, -2, -1, -1]], False),
    ],
)
def test_contains_distinct_blocks_of_the_range_before_the_padding(values, inside):
    distribution = BlockTopkDistribution(hi=7)
    assert distribution.contains(torch.tensor(values, dtype=torch.int32), "int32") is inside


def test_accepts_signed_integers_that_hold_hi():
    assert BlockTopkDistribution(hi=1 << 20).accepts_dtype("int32")
    assert not BlockTopkDistribution(hi=1 << 40).accepts_dtype("int32")
    assert not BlockTopkDistribution(hi=7).accepts_dtype("bfloat16")
