# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI

import pytest
import torch

from aklr.core.contract.semantics import DType, PagedStepRowsDistribution, contains

PARAMS = {"requests": 3, "rows": 10, "max_query_len": 4, "block_size": 16, "n_blocks": 30, "max_blocks": 64}


def draw(field, shape, dtype=DType.INT32, **params):
    distribution = PagedStepRowsDistribution(field=field, **(PARAMS | params))
    return distribution.sample(shape, dtype, torch.Generator().manual_seed(7))


def step(**params):
    p = PARAMS | params
    return {
        "query_start": draw("query_start", (p["requests"] + 1,), **params),
        "seq_lens": draw("seq_lens", (p["requests"],), **params),
        "positions": draw("positions", (p["rows"],), DType.INT64, **params),
        "slot_mapping": draw("slot_mapping", (p["rows"],), DType.INT64, **params),
        "block_table": draw("block_table", (p["requests"], p["max_blocks"]), **params),
    }


def test_rows_split_over_requests_and_sit_at_the_end_of_their_contexts():
    """10 rows over 3 requests: 4, 3, 3, each request's rows its last tokens, a row's slot the block table's."""
    s = step()
    assert s["query_start"].tolist() == [0, 4, 7, 10]
    starts, seq = s["query_start"].tolist(), s["seq_lens"].tolist()
    bt = s["block_table"].long()
    for b in range(3):
        n = starts[b + 1] - starts[b]
        assert 10 * 16 - 1023 <= seq[b] <= 10 * 16 and seq[b] >= n
        pos = s["positions"][starts[b] : starts[b + 1]]
        assert pos.tolist() == list(range(seq[b] - n, seq[b]))
        slots = s["slot_mapping"][starts[b] : starts[b + 1]]
        assert slots.tolist() == (bt[b, pos // 16] * 16 + pos % 16).tolist()


def test_requests_own_their_context_blocks():
    """Each request's 10 context blocks (30 blocks over 3 requests) are its own; every column is a valid block."""
    bt = step()["block_table"]
    owned = [set(bt[b, :10].tolist()) for b in range(3)]
    assert all(len(o) == 10 for o in owned) and not (
        owned[0] & owned[1] or owned[1] & owned[2] or owned[0] & owned[2]
    )
    assert int(bt.min()) >= 0 and int(bt.max()) < 30


def test_fields_are_drawn_alike_whatever_the_generator():
    """The fields of one shape agree: each is drawn the same with any generator."""
    distribution = PagedStepRowsDistribution(field="seq_lens", **PARAMS)
    first = distribution.sample((3,), DType.INT32, torch.Generator().manual_seed(1))
    assert torch.equal(first, distribution.sample((3,), DType.INT32, torch.Generator().manual_seed(2)))


def test_fields_are_drawn_on_the_host_whatever_the_default_device():
    """Validation draws with the device a default: the fields are still drawn on the host."""
    distribution = PagedStepRowsDistribution(field="slot_mapping", **PARAMS)
    host = distribution.sample((10,), DType.INT64, None)
    with torch.device("meta"):
        assert torch.equal(distribution.sample((10,), DType.INT64, None), host)


def test_contexts_are_capped_by_the_table():
    """A table of 4 columns caps the context at 4 blocks however many the cache holds."""
    s = step(max_blocks=4)
    assert all(4 <= v <= 64 for v in s["seq_lens"].tolist())


def test_rows_out_of_range_are_rejected():
    with pytest.raises(ValueError):
        step(rows=13)
    with pytest.raises(ValueError):
        step(rows=2)


def test_contains_checks_ranges():
    spec = {"kind": "paged_step_rows", "field": "slot_mapping", **PARAMS}
    assert contains(spec, torch.tensor([0, 479, -1]), DType.INT64)
    assert not contains(spec, torch.tensor([480]), DType.INT64)
    table = {**spec, "field": "block_table"}
    assert not contains(table, torch.tensor([[30]]), DType.INT32)
