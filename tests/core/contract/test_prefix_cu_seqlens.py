# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Row offsets into a buffer the rows need not fill: the drawn rows follow a target length, not the buffer's."""

import pytest
import torch

from aklr.core.contract.semantics import DType, PrefixCuSeqlensDistribution


def of(limit, longest, average):
    return PrefixCuSeqlensDistribution(min_seqlen=1, max_seqlen=longest, limit=limit, drawn_seqlen=average)


@pytest.mark.parametrize(
    ("limit", "rows", "longest", "average", "total"),
    [
        (33554560, 128, 32768, 6144, 128 * 6144),
        (33554560, 8, 4096, 3072, 8 * 3072),
        (1 << 20, 16, 4096, 4096, 16 * 4096),
        (256, 4, 32768, 6144, 256),
    ],
    ids=["far_from_the_longest", "shares_past_the_longest", "every_row_the_longest", "a_short_buffer"],
)
def test_the_drawn_rows_average_the_target_within_their_bounds(limit, rows, longest, average, total):
    distribution = of(limit, longest, average)
    for seed in range(8):
        offsets = distribution.sample((2, rows + 1), DType.INT32, torch.Generator().manual_seed(seed))
        assert offsets.dtype == torch.int32 and offsets[:, -1].tolist() == [total, total]
        assert distribution.contains(offsets, DType.INT32)


def test_a_target_past_the_longest_row_raises():
    with pytest.raises(ValueError, match="average 16"):
        of(100, 8, 16).sample((3,), DType.INT32, torch.Generator())


@pytest.mark.parametrize(
    ("offsets", "inside"),
    [
        ([0, 1, 2], True),
        ([0, 50, 100], True),
        ([1, 5, 9], False),
        ([0, 5, 5], False),
        ([0, 49, 98, 101], False),
        ([0, 51, 80], False),
    ],
    ids=["a_prefix", "the_whole_buffer", "past_zero", "an_empty_row", "past_the_buffer", "past_the_longest"],
)
def test_any_prefix_of_the_buffer_is_inside(offsets, inside):
    assert of(100, 50, 40).contains(torch.tensor(offsets, dtype=torch.int32), DType.INT32) is inside
