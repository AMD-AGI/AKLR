# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, PackedRequestRowsDistribution

FIELDS = ("row_starts", "row_ends", "positions", "seq_lens")


def draw(rows, keys):
    return {
        field: PackedRequestRowsDistribution(field=field, keys=keys).sample(
            (rows,), DType.INT32, torch.Generator().manual_seed(2)
        )
        for field in FIELDS
    }


def test_packed_request_rows_draw_two_requests_packed_in_order():
    """64 rows over 1024 keys: a new prompt of 8 tokens (2 keys), then the last 56 tokens of a
    4091-token sequence (1022 keys, from key 2)."""
    drawn = draw(64, 1024)
    assert drawn["row_starts"].tolist() == [0] * 8 + [2] * 56
    assert drawn["seq_lens"].tolist() == [8] * 8 + [4091] * 56
    assert drawn["positions"].tolist() == [*range(8), *range(4035, 4091)]
    # a row's keys: the blocks its position completes
    assert drawn["row_ends"][:8].tolist() == [0, 0, 0, 1, 1, 1, 1, 2]
    assert drawn["row_ends"][8:12].tolist() == [2 + 1009, 2 + 1009, 2 + 1009, 2 + 1009]
    assert int(drawn["row_ends"][-1]) == 1024


@pytest.mark.parametrize(("rows", "keys"), [(1, 1), (7, 300), (2048, 4096), (16384, 16384)])
def test_packed_request_rows_are_coherent_and_in_the_domain(rows, keys):
    drawn = draw(rows, keys)
    for field in FIELDS:
        distribution = PackedRequestRowsDistribution(field=field, keys=keys)
        assert tuple(drawn[field].shape) == (rows,)
        assert drawn[field].dtype == torch.int32
        assert distribution.contains(drawn[field], DType.INT32)
    counts = drawn["row_ends"] - drawn["row_starts"]
    assert int(counts.min()) >= 0
    assert int(drawn["row_ends"].max()) == keys
    assert (drawn["positions"] < drawn["seq_lens"]).all()
    assert (counts == torch.minimum((drawn["positions"] + 1) // 4, drawn["seq_lens"] // 4)).all()


def test_packed_request_rows_accept_any_packed_batch():
    """The domain is every request layout, not the drawn one: three requests, rows in any order."""
    keys = 100
    starts = PackedRequestRowsDistribution(field="row_starts", keys=keys)
    ends = PackedRequestRowsDistribution(field="row_ends", keys=keys)
    assert starts.contains(torch.tensor([40, 0, 90, 40], dtype=torch.int32), DType.INT32)
    assert ends.contains(torch.tensor([90, 40, 100, 41], dtype=torch.int32), DType.INT32)
    assert not ends.contains(torch.tensor([101], dtype=torch.int32), DType.INT32)
    assert not starts.contains(torch.tensor([-1], dtype=torch.int32), DType.INT32)
    positions = PackedRequestRowsDistribution(field="positions", keys=keys)
    assert positions.contains(torch.tensor([0, 402], dtype=torch.int64), DType.INT64)
    assert not positions.contains(torch.tensor([403], dtype=torch.int64), DType.INT64)


def test_packed_request_rows_past_the_sequences_tokens_are_one_token_requests():
    """64 rows over 2 keys: an 11-token sequence holds 11 of them, the rest have no key."""
    drawn = draw(64, 2)
    assert drawn["positions"].tolist() == [*range(11), *([0] * 53)]
    assert drawn["seq_lens"].tolist() == [11] * 11 + [1] * 53
    assert drawn["row_starts"].tolist() == [0] * 11 + [2] * 53
    assert drawn["row_ends"].tolist() == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2] + [2] * 53
