# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Row offsets into a buffer the rows need not fill: any last offset within the buffer is in the
distribution, and the drawn rows follow a target length, not the buffer's."""

import pytest
import torch

from aklr.core.contract.semantics import DType, PrefixCuSeqlensDistribution


def of(limit, *, minimum=1, maximum=32768, drawn=4096):
    return PrefixCuSeqlensDistribution(
        min_seqlen=minimum, max_seqlen=maximum, limit=limit, drawn_seqlen=drawn
    )


@pytest.mark.parametrize(
    ("limit", "parts", "maximum", "drawn", "total"),
    [
        (33554560, 1, 4096, 3072, 3072),
        (33554560, 8, 4096, 3072, 8 * 3072),
        (33554560, 128, 32768, 6144, 128 * 6144),
        # a buffer shorter than the target: the rows fill it
        (256, 4, 32768, 6144, 256),
        (20000, 2, 32768, 12000, 20000),
        # no room to spare: every row at the longest
        (1 << 20, 16, 4096, 4096, 16 * 4096),
    ],
)
def test_the_drawn_rows_follow_the_target_within_the_buffer(limit, parts, maximum, drawn, total):
    distribution = of(limit, maximum=maximum, drawn=drawn)
    for seed in range(8):
        offsets = distribution.sample((parts + 1,), DType.INT32, torch.Generator().manual_seed(seed))
        lengths = offsets.diff().tolist()
        assert offsets.dtype == torch.int32
        assert offsets[0] == 0 and offsets[-1] == total
        assert len(lengths) == parts and min(lengths) >= 1 and max(lengths) <= maximum
        assert distribution.contains(offsets, DType.INT32)


def test_the_drawn_rows_are_ragged_and_none_passes_the_longest():
    """A row whose share passes max_seqlen hands the rest to the other rows."""
    distribution = of(1 << 25, maximum=4096, drawn=3072)
    lengths = [
        distribution.sample((9,), DType.INT32, torch.Generator().manual_seed(seed)).diff().tolist()
        for seed in range(16)
    ]
    assert all(max(row) <= 4096 and sum(row) == 8 * 3072 for row in lengths)
    assert any(max(row) == 4096 for row in lengths) and any(min(row) < 2048 for row in lengths)


@pytest.mark.parametrize(
    "offsets",
    [[0, 3000], [0, 8192], [0, 1], [0, 33554560]],
    ids=["shorter", "longer", "one_entry", "the_whole_buffer"],
)
def test_any_prefix_of_the_buffer_is_in_the_distribution(offsets):
    """A one-row decode graph's 33554560-entry buffer, of which the request holds any length."""
    distribution = of(33554560, maximum=33554560)
    assert distribution.contains(torch.tensor(offsets, dtype=torch.int32), DType.INT32)


@pytest.mark.parametrize(
    "offsets",
    [[1, 5, 9], [0, 5, 5], [0, 5, 4], [0, 50, 100, 101], [0, 60, 80]],
    ids=["starts_past_zero", "an_empty_row", "decreasing", "past_the_buffer", "a_row_past_the_longest"],
)
def test_offsets_outside_the_buffer_or_the_rows_bounds_are_not(offsets):
    distribution = of(100, maximum=50)
    assert not distribution.contains(torch.tensor(offsets, dtype=torch.int32), DType.INT32)


@pytest.mark.parametrize(
    ("limit", "parts", "minimum", "maximum", "drawn"),
    [(3, 4, 1, 8, 4), (100, 2, 1, 8, 16), (100, 2, 8, 16, 4)],
    ids=["buffer_too_short", "target_past_the_longest", "target_under_the_shortest"],
)
def test_a_target_the_rows_cannot_take_raises(limit, parts, minimum, maximum, drawn):
    distribution = of(limit, minimum=minimum, maximum=maximum, drawn=drawn)
    with pytest.raises(ValueError, match="rows"):
        distribution.sample((parts + 1,), DType.INT32, torch.Generator())


def test_offsets_are_int32_only():
    assert of(8).accepts_dtype(DType.INT32) and not of(8).accepts_dtype(DType.INT64)
