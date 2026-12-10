# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CausalBlockTopkDistribution: the blocks a causal sequence's tokens select."""

import pytest
import torch

from aklr.core.contract.semantics import CausalBlockTopkDistribution


def _draw(rows, k, block_size=128, hi=1023, heads=1, seed=0):
    distribution = CausalBlockTopkDistribution(hi=hi, block_size=block_size)
    sampled = distribution.sample((heads, rows, k), "int32", torch.Generator().manual_seed(seed))
    return distribution, sampled


@pytest.mark.parametrize("rows,k,block_size", [(4096, 16, 128), (300, 4, 16), (40, 8, 4)])
def test_rows_select_their_own_block_and_earlier_ones(rows, k, block_size):
    distribution, sampled = _draw(rows, k, block_size)
    assert sampled.dtype == torch.int32 and distribution.contains(sampled, "int32")
    own = torch.arange(rows) // block_size
    counts = (sampled[0] >= 0).sum(-1)
    assert counts.equal((own + 1).clamp(max=k))
    assert sampled[0, :, 0].equal(own.to(torch.int32))
    assert (sampled[0] <= own[:, None].to(torch.int32)).all()
    # -1 only after a row's blocks
    assert ((sampled[0] >= 0) == (torch.arange(k) < counts[:, None])).all()


def test_neighbours_share_some_blocks_but_not_all():
    _, sampled = _draw(8192, 16)
    late = sampled[0, 4096:].reshape(-1, 16, 16)
    unions = torch.tensor([torch.unique(tile).numel() for tile in late], dtype=torch.float)
    # as MiniMax-M3's indexer on an 8K prompt: about 31 blocks for 16 tokens late in the sequence
    assert 24 <= unions.mean() <= 40


def test_a_seed_draws_the_same_rows():
    first, second = (_draw(2048, 16, heads=2, seed=7)[1] for _ in range(2))
    assert first.equal(second)
    assert not first[0].equal(first[1])


@pytest.mark.parametrize(
    "values,inside",
    [
        ([[3, 1, -1, -1]], True),
        ([[-1, -1, -1, -1]], True),
        ([[3, 3, -1, -1]], False),
        ([[3, 8, -1, -1]], False),
        ([[3, -1, 1, -1]], False),
        ([[3, -2, -1, -1]], False),
    ],
)
def test_contains_distinct_blocks_then_minus_ones(values, inside):
    distribution = CausalBlockTopkDistribution(hi=7, block_size=128)
    assert distribution.contains(torch.tensor(values, dtype=torch.int32), "int32") is inside


def test_rejects_a_sequence_longer_than_the_blocks():
    with pytest.raises(ValueError, match="blocks"):
        _draw(1025, 4, block_size=128, hi=7)
