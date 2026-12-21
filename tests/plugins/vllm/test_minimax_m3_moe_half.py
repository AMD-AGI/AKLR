# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's decode MoE half route (``DecodeGlue.run``) on stand-ins of vLLM's glue: each of its launch and its
post-MoE call an op where that op serves, the rest vLLM's run as it is."""

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.moe_half import api

HIDDEN, TOPK = 64, 4
CALLEE = "vllm.models.minimax_m3.amd.glue.decode.DecodeGlue.run"
(RUN,) = (declared for declared in hook.routes() if declared.callee == CALLEE)


class _Event:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def record(self, stream):
        self.log.append(f"{self.name}.record")

    def wait(self, stream):
        self.log.append(f"{self.name}.wait")


def _width(s):
    return SimpleNamespace(
        s=s,
        xn=torch.ones(s, HIDDEN),
        xq=torch.zeros(s, HIDDEN),
        xsc=None,
        ids=torch.zeros(s, TOPK, dtype=torch.int32),
        w=torch.ones(s, TOPK),
        sids="sids",
        sw="sw",
        seids="seids",
        nv="nv",
        moe_buf="moe_buf",
    )


@pytest.fixture
def glue(monkeypatch):
    log = []
    modules = {
        "vllm.models.minimax_m3.amd.glue.decode": SimpleNamespace(SIDE_STREAM_MAX_ROWS=64),
        "vllm.models.minimax_m3.amd.glue.shared": SimpleNamespace(
            shared_decode=lambda sw, mlp, xq, xsc: log.append("shared") or torch.full_like(xq, 2.0)
        ),
        "vllm.utils.torch_utils": SimpleNamespace(current_stream=lambda: "main"),
    }
    for name, attrs in modules.items():
        parts = name.split(".")
        for i in range(1, len(parts)):  # the parents, so that `from a.b import c` finds them
            monkeypatch.setitem(sys.modules, ".".join(parts[:i]), ModuleType(".".join(parts[:i])))
        module = ModuleType(name)
        module.__dict__.update(vars(attrs))
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    self = SimpleNamespace(
        stream=None,
        launch=lambda layer, part, residual: log.append("launch") or _width(part.shape[0]),
        ev_fork=_Event(log, "fork"),
        ev_join=_Event(log, "join"),
        _post_moe=lambda out, b, nxt: log.append("post") or ("post", out),
    )
    moe = SimpleNamespace(
        run_sorted=lambda md, q, xn, sorted7, ids, w: (
            log.append(("run_sorted", sorted7[:5])) or torch.full_like(xn, 3.0)
        ),
    )
    layer = SimpleNamespace(block_sparse_moe=SimpleNamespace(shared_experts=None))
    return self, moe, layer, log


class _Glue:
    """The glue front's stand-ins: the widths its setup claimed for each op, its launch and the post-MoE norm's."""

    def __init__(self, log, front_widths, post_widths):
        self.log, self.front_widths, self.post_widths = log, front_widths, post_widths

    def front(self, glue, layer, part, residual):
        if part.shape[0] not in self.front_widths:
            return None
        self.log.append("aklr_front")
        return _width(part.shape[0])

    def post_moe(self, glue, out, b, nxt_norm):
        if nxt_norm is None or b.s not in self.post_widths:
            return None
        self.log.append("aklr_post")
        return ("aklr_post", out)


def _call(glue, monkeypatch, rows, front_widths, post_widths, nxt="norm", fused1=None):
    self, moe, layer, log = glue
    stand_in = _Glue(log, front_widths, post_widths)
    monkeypatch.setattr(api.glue_front, "front", stand_in.front)
    monkeypatch.setattr(api.glue_front, "post_moe", stand_in.post_moe)
    part = torch.zeros(rows, HIDDEN)
    return RUN.route(self, layer, part, None, SimpleNamespace(fused1=fused1), moe, "md", torch.bfloat16, nxt)


def test_the_route_is_on_the_glues_moe_half_for_vllm_0_35():
    assert RUN.caller == "vllm.models.minimax_m3.amd.glue.runtime.M3Glue.moe_half"
    assert RUN.versions == ("0.35.0",)


@pytest.mark.parametrize(
    ("rows", "front_widths", "post_widths", "nxt", "expected"),
    [
        # both ops served
        (8, {8}, {8}, "norm", ["aklr_front", "shared", "run_sorted", "aklr_post"]),
        # no next norm (the last layer, a drafter's hidden state): vLLM's post-MoE call
        (8, {8}, {8}, None, ["aklr_front", "shared", "run_sorted", "post"]),
        # a width claimed for neither: vLLM's run as it is
        (128, set(), set(), "norm", ["launch", "shared", "run_sorted", "post"]),
        # a width claimed for the post-MoE norm alone: vLLM's launch, then the op on its buffers
        (128, set(), {128}, "norm", ["launch", "shared", "run_sorted", "aklr_post"]),
        # a width claimed for the front alone
        (128, {128}, set(), "norm", ["aklr_front", "shared", "run_sorted", "post"]),
    ],
)
def test_each_of_the_launch_and_the_post_moe_call_is_an_op_or_vllms_on_its_own(
    glue, monkeypatch, rows, front_widths, post_widths, nxt, expected
):
    tag, out = _call(glue, monkeypatch, rows, front_widths, post_widths, nxt)
    log = glue[3]
    assert [e if isinstance(e, str) else e[0] for e in log] == expected
    # the routed experts on the glue's own sort, then the shared rows added (threes + twos)
    assert ("run_sorted", ("sids", "sw", "seids", "nv", "moe_buf")) in log
    assert torch.equal(out, torch.full((rows, HIDDEN), 5.0))


def test_at_side_stream_rows_the_shared_expert_runs_beside_the_routed_ones(glue, monkeypatch):
    glue[0].stream = "side"
    _call(glue, monkeypatch, 64, {64}, {64})
    log = [e if isinstance(e, str) else e[0] for e in glue[3]]
    assert log == [
        "aklr_front",
        "fork.record",
        "fork.wait",
        "shared",
        "join.record",
        "run_sorted",
        "join.wait",
        "aklr_post",
    ]


def test_with_the_shared_expert_in_aiters_moe_launches_the_run_is_vllms_before_anything_launches(
    glue, monkeypatch
):
    assert _call(glue, monkeypatch, 8, {8}, {8}, fused1="fused") is FallbackReason.OUT_OF_CONTRACT
    assert glue[3] == []
