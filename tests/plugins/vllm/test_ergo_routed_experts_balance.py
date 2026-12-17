# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts spread over EP8 by replicas: the static map, and that each step's routes are computed once."""

import pytest
import torch

from aklr.plugins.vllm.models.ergo.routed_experts import balance as b


def test_every_rank_holds_sixteen_replicas_of_other_ranks():
    held = [b.replicas(r) for r in range(b.RANKS)]
    assert all(len(h) == b.REPLICATED and all(e // b.LOCAL != r for e in h) for r, h in enumerate(held))
    assert sorted(e for h in held for e in h) == [e for e in range(b.EXPERTS) if e % b.LOCAL < b.REPLICATED]


@pytest.mark.parametrize("rows", [7, 14, 56, 336])
def test_each_route_is_computed_once_by_a_rank_holding_its_expert(rows):
    ids = torch.stack(
        [
            torch.randperm(b.EXPERTS, generator=torch.Generator().manual_seed(rows + t))[:8]
            for t in range(rows)
        ]
    )
    slots = torch.stack([b.local_slots(ids, r) for r in range(b.RANKS)])  # [ranks, rows, 8]
    assert ((slots >= 0).sum(0) == 1).all()
    for r in range(b.RANKS):
        held = list(range(b.LOCAL * r, b.LOCAL * (r + 1))) + b.replicas(r)
        mine = slots[r] >= 0
        assert torch.equal(ids[mine], torch.tensor(held, dtype=ids.dtype)[slots[r][mine].long()])


def test_the_assignment_reads_the_step_s_routes_alone():
    ids = torch.randint(0, b.EXPERTS, (56, 8), generator=torch.Generator().manual_seed(0), dtype=torch.int32)
    shuffled = ids[torch.randperm(56, generator=torch.Generator().manual_seed(1))]
    assert torch.equal(b.assign(ids), b.assign(shuffled))
