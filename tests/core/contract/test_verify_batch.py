# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, VerifyBatchDistribution

PARAMS = {
    "requests": 2,
    "steps": 4,
    "context": 4096,
    "kv_slots": 3 * 4096,
    "slots": 6,
    "cache_slots": 9,
    "ring": 4,
}


def draw(field, shape, dtype=DType.INT64, **params):
    distribution = VerifyBatchDistribution(field=field, **(PARAMS | params))
    return distribution.sample(shape, dtype, torch.Generator().manual_seed(7))


def batch(**params):
    p = PARAMS | params
    req_slots = p["slots"]
    rows = p["requests"] * p["steps"]
    return {
        "req_pool_indices": draw("req_pool_indices", (p["requests"],), **params),
        "seq_lens": draw("seq_lens", (p["requests"],), **params),
        "positions": draw("positions", (3, rows), **params),
        "out_cache_loc": draw("out_cache_loc", (rows,), **params),
        "req_to_token": draw("req_to_token", (req_slots, p["context"]), DType.INT32, **params),
        "cache_slots": draw("cache_slots", (req_slots,), DType.INT32, **params),
        "rope_positions": draw("rope_positions", (req_slots * p["ring"], 3), **params),
    }


def test_verify_batch_rows_follow_their_requests_contexts():
    """Two requests whose contexts end 3 tokens apart: row t is request t // 4's token t % 4, at the
    position after its context, and its KV slot is the one req_to_token gives that position."""
    b = batch()
    req, seq = b["req_pool_indices"].tolist(), b["seq_lens"].tolist()
    assert len(set(req)) == 2 and seq[0] - seq[1] == 3 and seq[0] + 4 <= 4096
    rows = [(r, j) for r in range(2) for j in range(4)]
    assert b["positions"].tolist() == [[seq[r] + j for r, j in rows]] * 3
    rtt = b["req_to_token"]
    assert b["out_cache_loc"].tolist() == [int(rtt[req[r], seq[r] + j]) for r, j in rows]


def test_verify_batch_pages_are_whole_and_owned_by_one_request():
    """A request's positions sit in pages of 64 KV slots, 64 consecutive slots a page, and no two
    requests share a page."""
    b = batch()
    rtt, pages = b["req_to_token"].long(), []
    for req, seq in zip(b["req_pool_indices"].tolist(), b["seq_lens"].tolist()):
        slots = rtt[req, : seq + 4]
        assert (slots % 64 == torch.arange(seq + 4) % 64).all()
        assert int(slots.max()) < PARAMS["kv_slots"]
        pages.append(set((slots // 64).tolist()))
    assert not pages[0] & pages[1]


def test_verify_batch_state_slots_and_ring_positions():
    """Each request's distinct state slot, and its ring of 4 slots holding the positions of its last 4
    tokens, slot p % 4 for position p."""
    b = batch()
    req, seq = b["req_pool_indices"].tolist(), b["seq_lens"].tolist()
    slots = [int(b["cache_slots"][r]) for r in req]
    assert len(set(slots)) == 2 and all(0 <= s < PARAMS["cache_slots"] for s in slots)
    ring = b["rope_positions"]
    for r, s in zip(req, seq):
        held = sorted(int(ring[r * 4 + q, 0]) for q in range(4))
        assert held == list(range(s - 4, s))
        assert all(int(ring[r * 4 + q, 0]) % 4 == q for q in range(4))
        assert (ring[r * 4 : r * 4 + 4, 0:1] == ring[r * 4 : r * 4 + 4]).all()


def test_verify_batch_one_position_axis_for_a_draft():
    positions = draw("positions", (8,))
    seq = draw("seq_lens", (2,)).tolist()
    assert positions.tolist() == [seq[0] + j for j in range(4)] + [seq[1] + j for j in range(4)]


@pytest.mark.parametrize("field", ["req_pool_indices", "seq_lens", "out_cache_loc", "positions"])
def test_verify_batch_contains_what_it_draws_and_not_past_the_pool(field):
    shape = {"req_pool_indices": (2,), "seq_lens": (2,), "out_cache_loc": (8,), "positions": (3, 8)}[field]
    distribution = VerifyBatchDistribution(field=field, **PARAMS)
    assert distribution.contains(draw(field, shape), DType.INT64)
    assert not distribution.contains(torch.full(shape, -1), DType.INT64)


def test_verify_batch_request_and_state_slots_are_distinct_and_in_their_pools():
    """Two requests in a pool of 2 request slots and 2 state slots: both slots of each pool, once."""
    b = batch(slots=2, cache_slots=2)
    req = b["req_pool_indices"].tolist()
    assert sorted(req) == [0, 1]
    assert sorted(int(b["cache_slots"][r]) for r in req) == [0, 1]
    ring = b["rope_positions"]
    assert ring.shape[0] == 2 * 4


def test_verify_batch_does_not_take_more_requests_than_slots():
    with pytest.raises(ValueError):
        draw("req_pool_indices", (2,), slots=1)
    with pytest.raises(ValueError):
        draw("cache_slots", (6,), cache_slots=1)


def test_verify_batch_contexts_fit_a_pool_smaller_than_their_requests_contexts():
    """Two requests of an 8192-token context in a pool of 64 pages: each gets 32 pages, its context ends inside
    them, and no two requests share a page."""
    b = batch(context=8192, kv_slots=64 * 64)
    rtt = b["req_to_token"].long()
    pages = []
    for req, seq in zip(b["req_pool_indices"].tolist(), b["seq_lens"].tolist()):
        assert seq + 4 <= 32 * 64
        pages.append(set((rtt[req, : seq + 4] // 64).tolist()))
    assert not pages[0] & pages[1] and max(max(p) for p in pages) < 64


def test_verify_batch_group_phases_move_with_the_contexts_pages():
    """Contexts of 1, 2 and 3 pages past a multiple of 4 put a request's first row at every 4-token group phase."""
    phases = set()
    for pages in (33, 130, 1027):
        seq = draw("seq_lens", (2,), context=pages * 64, kv_slots=2 * pages * 64).tolist()
        phases |= {s % 4 for s in seq}
    assert phases == {0, 1, 2, 3}


def test_verify_batch_contains_rejects_repeated_or_out_of_pool_request_slots():
    distribution = VerifyBatchDistribution(field="req_pool_indices", **PARAMS)
    assert not distribution.contains(torch.tensor([3, 3]), DType.INT64)
    assert not distribution.contains(torch.tensor([1, 6]), DType.INT64)


def test_verify_batch_draws_under_another_default_device():
    """Validation draws a call's inputs under its device as the default: every field is still built on the host and
    returned where the generator draws."""
    with torch.device("meta"):
        b = batch()
    assert all(t.device.type == "cpu" for t in b.values())
