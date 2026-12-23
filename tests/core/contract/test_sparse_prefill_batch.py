# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, SparsePrefillBatchDistribution

PARAMS = {"requests": 3, "rows": 700, "context": 2048, "kv_slots": 64 * 64, "slots": 5}
TOPK = 6


def draw(field, shape, dtype=DType.INT32, **params):
    distribution = SparsePrefillBatchDistribution(field=field, **(PARAMS | params))
    return distribution.sample(shape, dtype, torch.Generator().manual_seed(3))


def batch(**params):
    p = PARAMS | params
    return {
        "slot_ids": draw("slot_ids", (p["requests"],), DType.INT64, **params),
        "cu_seqlens": draw("cu_seqlens", (p["requests"] + 1,), **params),
        "seq_lens": draw("seq_lens", (p["requests"],), **params),
        "prefix_lens": draw("prefix_lens", (p["requests"],), **params),
        "req_to_token": draw("req_to_token", (p["slots"], p["context"]), **params),
        "topk_idx": draw("topk_idx", (1, p["rows"], TOPK), **params),
    }


def test_requests_split_the_rows_and_the_last_one_has_a_prefix():
    b = batch()
    cu, seq, prefix = b["cu_seqlens"].tolist(), b["seq_lens"].tolist(), b["prefix_lens"].tolist()
    lengths = [end - start for start, end in zip(cu, cu[1:])]
    assert cu[0] == 0 and cu[-1] == 700 and sorted(lengths) == [233, 233, 234]
    assert prefix[:-1] == [0, 0] and prefix[-1] > 0 and prefix[-1] % 128 != 0
    assert seq == [p + n for p, n in zip(prefix, lengths)]


def test_each_request_reads_its_own_pages():
    b = batch()
    slots = b["slot_ids"].tolist()
    assert len(set(slots)) == 3 and all(0 <= s < 5 for s in slots)
    table, seen = b["req_to_token"].long(), set()
    for slot, length in zip(slots, b["seq_lens"].tolist()):
        row = table[slot, :length]
        assert (row % 64 == torch.arange(length) % 64).all() and int(row.max()) < 64 * 64
        pages = set((row // 64).tolist())
        assert not pages & seen
        seen |= pages


def test_a_rows_selection_is_distinct_causal_blocks_valid_first_in_any_order():
    b = batch()
    topk = b["topk_idx"][0]
    cu, prefix = b["cu_seqlens"].tolist(), b["prefix_lens"].tolist()
    unordered = 0
    for r in range(3):
        for j in range(cu[r + 1] - cu[r]):
            row = topk[cu[r] + j].tolist()
            own = (prefix[r] + j) // 128
            valid = [e for e in row if e >= 0]
            assert row == valid + [-1] * (TOPK - len(valid))
            assert len(set(valid)) == len(valid) and max(valid) <= own
            assert {0, own} <= set(valid)
            assert len(valid) == min(TOPK, own + 1)
            unordered += valid != sorted(valid)
    assert unordered > 100


def test_the_draw_is_the_same_for_every_generator():
    first = draw("topk_idx", (1, 700, TOPK))
    other = SparsePrefillBatchDistribution(field="topk_idx", **PARAMS).sample(
        (1, 700, TOPK), DType.INT32, torch.Generator().manual_seed(11)
    )
    assert torch.equal(first, other)


def test_contains_the_draw_and_rejects_repeated_requests():
    b = batch()
    for field, tensor in b.items():
        assert SparsePrefillBatchDistribution(field=field, **PARAMS).contains(tensor, DType.INT32)
    repeated = torch.tensor([1, 1, 2])
    assert not SparsePrefillBatchDistribution(field="slot_ids", **PARAMS).contains(repeated, DType.INT64)


@pytest.mark.parametrize(
    ("row", "valid"),
    [
        ([3, 0, 1, -1, -1, -1], True),
        ([-1] * TOPK, True),
        ([0, 0, 1, -1, -1, -1], False),
        ([0, -1, 1, -1, -1, -1], False),
        ([16, 0, -1, -1, -1, -1], False),
    ],
    ids=["valid", "none", "repeated", "after_a_-1", "past_the_context"],
)
def test_a_block_list_holds_distinct_blocks_of_the_context_then_minus_ones(row, valid):
    distribution = SparsePrefillBatchDistribution(field="topk_idx", **PARAMS)
    assert distribution.contains(torch.tensor([[row]], dtype=torch.int32), DType.INT32) is valid


def test_the_draw_is_built_on_the_host_whatever_the_default_device():
    """Bench draws inside ``torch.device(<gpu>)``: the host draws do not follow it."""
    with torch.device("meta"):
        drawn = draw("topk_idx", (1, 700, TOPK))
    assert torch.equal(drawn, draw("topk_idx", (1, 700, TOPK)))


def test_a_fresh_batch_has_no_prefix():
    b = batch(fresh=True)
    cu, seq = b["cu_seqlens"].tolist(), b["seq_lens"].tolist()
    assert b["prefix_lens"].tolist() == [0, 0, 0]
    assert seq == [end - start for start, end in zip(cu, cu[1:])]
