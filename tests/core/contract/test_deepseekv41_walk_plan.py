# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import Deepseekv41WalkPlanDistribution, DType


def _plan(rows, cols, rows_per_request, ctas=256, draw_cols=None):
    distribution = Deepseekv41WalkPlanDistribution(
        rows=rows,
        cols=cols,
        draw_cols=cols if draw_cols is None else draw_cols,
        rows_per_request=rows_per_request,
    )
    return distribution, distribution.sample((ctas, 4), DType.INT32, None)


@pytest.mark.parametrize(
    "rows, rows_per_request", [(1, 1), (12, 1), (48, 6)], ids=["one", "decode", "verify"]
)
def test_walk_plan_covers_every_piece(rows, rows_per_request):
    distribution, plan = _plan(rows, 8192, rows_per_request)
    assert distribution.contains(plan, DType.INT32)
    tasks = plan[plan[:, 1] > 0]
    pieces = {(int(t[0]), int(t[1])) for t in tasks}
    assert sum(span for _, span in pieces) == rows
    assert all(span <= 6 for _, span in pieces)
    for lead, _ in pieces:
        own = tasks[tasks[:, 0] == lead]
        assert int(own[0, 2]) == 0 and int(own[-1, 3]) == 64
        assert torch.equal(own[1:, 2], own[:-1, 3])
    if rows_per_request == 6:
        assert all(lead % 6 == 0 for lead, _ in pieces)


def test_walk_plan_of_rows_seeing_at_most_512_columns_is_empty():
    distribution, plan = _plan(4, 512, 1)
    assert (plan == 0).all() and distribution.contains(plan, DType.INT32)


def test_walk_plan_accepts_the_plan_of_shorter_lengths():
    """A plan made from a step's own seq_lens (shorter than cols) is in the domain."""
    distribution, _ = _plan(1, 8192, 1)
    _, shorter = _plan(1, 513, 1)
    assert int(shorter[:, 3].max()) == 5
    assert distribution.contains(shorter, DType.INT32)


def test_walk_plan_rejects_a_gap_a_wrong_piece_and_a_stray_task():
    distribution, plan = _plan(12, 8192, 1)
    gap = plan.clone()
    gap[1, 2] += 1
    assert not distribution.contains(gap, DType.INT32)
    piece = plan.clone()
    piece[0, 0] = 3
    assert not distribution.contains(piece, DType.INT32)
    stray = plan.clone()
    stray[-1] = torch.tensor([0, 6, 0, 1], dtype=torch.int32)
    assert not distribution.contains(stray, DType.INT32)
    past = plan.clone()
    last = int((plan[:, 1] > 0).nonzero().max())
    past[last, 3] = 65
    assert not distribution.contains(past, DType.INT32)


def test_walk_plan_domain_spans_cols_past_the_drawn_columns():
    """Drawn at draw_cols, the domain still takes a plan of the full cols (a step past the timed lengths)."""
    distribution, drawn = _plan(12, 65536, 1, draw_cols=9216)
    assert int(drawn[:, 3].max()) == 72
    _, full = _plan(12, 65536, 1)
    assert int(full[:, 3].max()) == 512
    assert distribution.contains(drawn, DType.INT32) and distribution.contains(full, DType.INT32)
    with pytest.raises(ValueError):
        _plan(1, 8192, 1, draw_cols=9216)
