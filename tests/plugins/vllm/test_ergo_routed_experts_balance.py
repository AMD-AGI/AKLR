# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts spread over EP8 by replicas: heat4's replica tables, and that each step's routes are computed
once."""

import pytest
import torch

from aklr.core.platform import env
from aklr.plugins.vllm.models.ergo import expert_relabel as relabel
from aklr.plugins.vllm.models.ergo.routed_experts import balance as b
from aklr.plugins.vllm.models.ergo.routed_experts import heat4, heat4_relabel, replicas


@pytest.mark.parametrize("tables", [heat4, heat4_relabel])
def test_every_rank_holds_four_distinct_replicas_of_other_ranks_in_every_layer(tables):
    assert len(tables.REP_IDS) == 63  # decoder layers 1..63, Ergo's MoE layers
    for rep in tables.REP_IDS:
        assert len(rep) == b.RANKS * heat4.REPLICAS and len(set(rep)) == len(rep)
        second = b.second_holders(rep)
        assert all(second[e] == i // heat4.REPLICAS != e // b.LOCAL for i, e in enumerate(rep))


@pytest.mark.parametrize("rows", [7, 14, 56, 336])
def test_each_route_is_computed_once_by_a_rank_holding_its_expert(rows):
    rep = heat4.REP_IDS[rows % 63]
    ids = torch.stack(
        [
            torch.randperm(b.EXPERTS, generator=torch.Generator().manual_seed(rows + t))[:8]
            for t in range(rows)
        ]
    )
    slots = torch.stack([b.local_slots(ids, r, rep) for r in range(b.RANKS)])  # [ranks, rows, 8]
    assert ((slots >= 0).sum(0) == 1).all()
    n = heat4.REPLICAS
    for r in range(b.RANKS):
        held = list(range(b.LOCAL * r, b.LOCAL * (r + 1))) + list(rep[n * r : n * (r + 1)])
        mine = slots[r] >= 0
        assert torch.equal(ids[mine], torch.tensor(held, dtype=ids.dtype)[slots[r][mine].long()])


def test_the_assignment_reads_the_step_s_routes_alone():
    ids = torch.randint(0, b.EXPERTS, (56, 8), generator=torch.Generator().manual_seed(0), dtype=torch.int32)
    shuffled = ids[torch.randperm(56, generator=torch.Generator().manual_seed(1))]
    assert torch.equal(b.assign(ids, heat4.REP_IDS[0]), b.assign(shuffled, heat4.REP_IDS[0]))


@pytest.mark.parametrize(
    ("disable", "on"),
    [("0", True), ("1", False), ("ergo_routed_experts_balanced@1.0", False), ("ergo_attn_wo@1.0", True)],
)
def test_no_rank_exchanges_replicas_where_aklr_disable_turns_the_balanced_op_off(monkeypatch, disable, on):
    monkeypatch.setenv("AKLR_DISABLE", disable)
    env.disable_envs_cache()  # AKLR_DISABLE read as set here, not as an earlier test cached it
    try:
        assert replicas.balanced_on() is on
    finally:
        env.enable_envs_cache()


class _Moe:
    def __init__(self, n_redundant_experts=0):
        self.n_redundant_experts = n_redundant_experts


@pytest.mark.parametrize(
    ("disable", "moe", "table"),
    [
        ("0", _Moe(), "relabel"),  # V1: the layers renumbered, the replicas of the renumbered hot experts
        (relabel.ROUTE_ID, _Moe(), "checkpoint"),  # the relabel off: the checkpoint's numbering and heat4's table
        ("0", _Moe(n_redundant_experts=32), "checkpoint"),  # the relabel's route leaves a model with EPLB alone
    ],
)
def test_a_layer_takes_the_replica_table_of_the_numbers_its_experts_were_loaded_under(monkeypatch, disable, moe, table):
    monkeypatch.setenv("AKLR_DISABLE", disable)
    env.disable_envs_cache()
    try:
        want = heat4_relabel.REP_IDS[4] if table == "relabel" else heat4.REP_IDS[4]
        assert replicas.rep_table(moe, 5) == want
        assert replicas.rep_table(moe, 0) is None and replicas.rep_table(moe, 64) is None
    finally:
        env.enable_envs_cache()


def test_no_replicas_under_a_placement_the_relabeled_tables_were_not_picked_under(monkeypatch):
    monkeypatch.setattr(heat4_relabel, "PLACEMENT_LAYERS_MD5", "0" * 32)
    env.disable_envs_cache()
    try:
        assert replicas.rep_table(_Moe(), 5) is None
    finally:
        env.enable_envs_cache()
