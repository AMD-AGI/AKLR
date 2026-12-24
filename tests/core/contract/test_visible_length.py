# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""VisibleLengthDistribution: each row's visible length of a context."""

import pytest
import torch

from aklr.core.contract.semantics import VisibleLengthDistribution


def test_rows_see_long_contexts_but_every_64th():
    distribution = VisibleLengthDistribution(hi=1001)
    sampled = distribution.sample((512,), "int32", torch.Generator().manual_seed(0))
    assert sampled.dtype == torch.int32 and distribution.contains(sampled, "int32")
    lengths = sampled.tolist()
    assert [lengths[r] for r in range(63, 512, 64)] == [0, 1, 2, 3, 4, 5, 6, 7]
    long = [length for r, length in enumerate(lengths) if r % 64 != 63]
    assert min(long) >= 501 and max(long) <= 1001 and len(set(long)) > 200


def test_a_short_row_sees_no_more_than_the_context():
    sampled = VisibleLengthDistribution(hi=2).sample((512,), "int32", torch.Generator().manual_seed(0))
    assert sampled.max() <= 2 and sampled[447] == 2


def test_a_seed_draws_the_same_lengths():
    distribution = VisibleLengthDistribution(hi=65539)
    first, second = (distribution.sample((300,), "int32", torch.Generator().manual_seed(3)) for _ in range(2))
    assert first.equal(second)


@pytest.mark.parametrize(
    ("values", "inside"),
    [([0, 5, 9], True), ([10], False), ([-1], False)],
    ids=["within", "past", "negative"],
)
def test_contains_every_length_up_to_hi(values, inside):
    distribution = VisibleLengthDistribution(hi=9)
    assert distribution.contains(torch.tensor(values, dtype=torch.int32), "int32") is inside
