# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts spread over EP8 by replicas: heat4's replica tables, that each step's routes are computed
once, and that the route takes the balanced op only where every rank's dispatcher serves the call, else
ergo_routed_experts on every rank."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import expert_relabel as relabel
from aklr.plugins.vllm.models.ergo.routed_experts import api as experts_api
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
        (
            relabel.ROUTE_ID,
            _Moe(),
            "checkpoint",
        ),  # the relabel off: the checkpoint's numbering and heat4's table
        (
            "0",
            _Moe(n_redundant_experts=32),
            "checkpoint",
        ),  # the relabel's route leaves a model with EPLB alone
    ],
)
def test_a_layer_takes_the_replica_table_of_the_numbers_its_experts_were_loaded_under(
    monkeypatch, disable, moe, table
):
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


GROUP = object()  # the EP group's CPU side, as the replicas keep it
V1, BALANCED = torch.full((1,), 1.0), torch.full((1,), 2.0)


class _Balanced:
    """ergo_routed_experts_balanced as the route sees it: what its dispatcher answers on this rank (a reason, else a
    kernel), and how often it served."""

    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def serving(self, *args, **kwargs):
        return self.answer or SimpleNamespace(misc={"module_name": "tests_balanced_kernel.kernel"})

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.answer or BALANCED  # a declined call returns its reason


@pytest.fixture
def experts(monkeypatch):
    """The experts' route on a layer whose ranks hold replicas, over an EP group of two: ``peer`` is what the other
    rank puts into the verdicts' all_gather, ``gathered`` what this one put in; ``v1`` counts ergo_routed_experts'
    calls."""
    state = SimpleNamespace(peer=None, gathered=[], v1=0)

    def all_gather_object(object_list, obj, group=None):
        assert group is GROUP
        state.gathered.append(obj)
        object_list[:] = [obj, state.peer]

    def ergo_routed_experts(*args, **kwargs):
        state.v1 += 1
        return V1

    held = SimpleNamespace(
        w1=torch.zeros(4, 8), w1_scale=torch.zeros(4, 1), w2=torch.zeros(4, 8), w2_scale=torch.zeros(4, 1)
    )
    rep = replicas.Replicas(
        0, torch.zeros(8, dtype=torch.int32), *held.__dict__.values(), torch.ones(5, 8), GROUP
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(experts_api, "replicas_of", lambda w: rep)
    monkeypatch.setattr(experts_api, "ergo_routed_experts", ergo_routed_experts)
    (route,) = [r.route for r in hook.routes() if r.callee == "amd_kernels.moe.relu2_norm_experts"]

    def call(balanced, rows):
        monkeypatch.setattr(experts_api, "ergo_routed_experts_balanced", balanced)
        x = torch.zeros(rows, 8, dtype=torch.uint8)
        return route(
            x,
            torch.zeros(rows, 1),
            held,
            torch.ones(rows, 8),
            torch.zeros(rows, 8, dtype=torch.int32),
            None,
            1e-6,
        )

    state.call = call
    return state


def test_where_the_balanced_op_declines_the_route_runs_ergo_routed_experts_not_amd_kernels(experts):
    experts.peer = FallbackReason.NO_WORKLOAD.value
    balanced = _Balanced(FallbackReason.NO_WORKLOAD)
    assert experts.call(balanced, 7) is V1
    assert (experts.v1, balanced.calls) == (1, 0)


@pytest.mark.parametrize(
    ("ours", "peer"),
    [(None, FallbackReason.NOT_QUALIFIED.value), (FallbackReason.NOT_QUALIFIED, None)],
    ids=["a peer declines", "this rank declines"],
)
def test_where_the_ranks_dispatchers_disagree_every_rank_runs_ergo_routed_experts(experts, ours, peer):
    """One rank's dispatcher serves the balanced op, the other's declines: both take ergo_routed_experts, which needs
    no other rank, so no route is dropped or doubled."""
    experts.peer = peer
    balanced = _Balanced(ours)
    rows = 14 if ours is None else 21  # a point of its own: the verdicts are kept by point
    assert experts.call(balanced, rows) is V1
    assert (experts.v1, balanced.calls) == (1, 0)


def test_the_ranks_agree_on_the_host_once_a_point_and_then_serve_the_balanced_op(experts):
    """The verdict is gathered at the point's first call and kept: later calls of the point ask no rank (#534)."""
    balanced = _Balanced(None)
    assert experts.call(balanced, 28) is BALANCED
    assert experts.call(balanced, 28) is BALANCED
    assert (experts.gathered, experts.v1, balanced.calls) == ([None], 0, 2)
