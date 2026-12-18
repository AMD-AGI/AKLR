# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's decode MoE half route (``DecodeGlue.run``) on stand-ins of vLLM's glue: each of its launch, its
experts (the shared expert, the routed ones and their add in one op) and its post-MoE call an op where that op
serves, the rest vLLM's run as it is."""

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.moe_half import api

HIDDEN, EXPERTS, TOPK = 64, 8, 4


class _Op:
    """An op's stand-in: its serving verdict, and the calls it took."""

    def __init__(self, log, serving=None, value=lambda args: args[0] * 4):
        self.log, self.verdict, self.calls, self.value = log, serving, [], value

    def serving(self, *args):
        return self.verdict or SimpleNamespace(kernel="k")

    def __call__(self, *args):
        self.log.append("op")
        self.calls.append(args)
        return self.value(args)  # the hidden rows times 4: a value the test can tell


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
        xsc=torch.zeros(s, HIDDEN // 32, dtype=torch.uint8),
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
        "aiter": SimpleNamespace(ActivationType=SimpleNamespace(Swiglu="swiglu")),
        "vllm.models.minimax_m3.amd.glue.decode": SimpleNamespace(SIDE_STREAM_MAX_ROWS=64),
        "vllm.models.minimax_m3.amd.glue.shared": SimpleNamespace(
            shared_decode=lambda sw, mlp, xq, xsc: log.append("shared") or torch.full_like(xq, 2.0),
            swiglu_params=lambda mlp: (mlp.swiglu_alpha, mlp.swiglu_beta, mlp.swiglu_limit),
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
    w = torch.zeros(EXPERTS, 16, HIDDEN // 2, dtype=torch.uint8)
    w.is_shuffled = True
    moe = SimpleNamespace(
        activation="swiglu",
        hidden_pad=0,
        intermediate_pad=0,
        swiglu_limit=7.0,
        w1=w,
        w2=w,
        w1_scale=torch.zeros(EXPERTS * 16, HIDDEN // 32, dtype=torch.uint8),  # the stock path's, flattened
        w2_scale=torch.zeros(EXPERTS, 16, 2, dtype=torch.uint8),
        run_sorted=lambda md, q, xn, sorted7, ids, w: (
            log.append(("run_sorted", sorted7[:5])) or torch.full_like(xn, 3.0)
        ),
    )
    mlp = SimpleNamespace(swiglu_alpha=1.702, swiglu_beta=1.0, swiglu_limit=7.0)
    layer = SimpleNamespace(block_sparse_moe=SimpleNamespace(shared_experts=mlp))
    # the op serves no width unless a test says so: vLLM's shared expert and routed call
    monkeypatch.setattr(api, "minimax_m3_routed_shared_moe", _Op(log, serving=FallbackReason.NO_WORKLOAD))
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


# vLLM's decode copies of the shared weights: codes as uint8, scales as uint8 (the route hands dtype views)
SHARED = SimpleNamespace(
    gu=torch.zeros(32, HIDDEN, dtype=torch.uint8),
    gu_s=torch.zeros(32, HIDDEN // 32, dtype=torch.uint8),
    dn=torch.zeros(HIDDEN, 16, dtype=torch.uint8),
    dn_s=torch.zeros(HIDDEN, 1, dtype=torch.uint8),
)


def _route():
    (route,) = [r.route for r in hook.routes() if r.callee.endswith("DecodeGlue.run")]
    return route


def _call(glue, monkeypatch, rows, front_widths, post_widths, nxt="norm", fused1=None, q=torch.bfloat16):
    self, moe, layer, log = glue
    stand_in = _Glue(log, front_widths, post_widths)
    monkeypatch.setattr(api.glue_front, "front", stand_in.front)
    monkeypatch.setattr(api.glue_front, "post_moe", stand_in.post_moe)
    part = torch.zeros(rows, HIDDEN)
    sw = SimpleNamespace(fused1=fused1, **vars(SHARED))
    return _route()(self, layer, part, None, sw, moe, "md", q, nxt)


def _serve(glue, monkeypatch):
    """The op serving every width: its rows are the hidden rows times 4."""
    op = _Op(glue[3])
    monkeypatch.setattr(api, "minimax_m3_routed_shared_moe", op)
    return op


def _names(log):
    return [e if isinstance(e, str) else e[0] for e in log]


def test_the_route_is_on_the_glues_moe_half_for_vllm_0_35():
    (route,) = [r for r in hook.routes() if r.route is _route()]
    assert route.callee == "vllm.models.minimax_m3.amd.glue.decode.DecodeGlue.run"
    assert route.caller == "vllm.models.minimax_m3.amd.glue.runtime.M3Glue.moe_half"
    assert route.versions == ("0.35.0",)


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


@pytest.mark.parametrize(
    ("rows", "served"),
    [(8, 18), (16, 29), (24, 41), (64, 65), (120, 80), (128, 82), (192, 99), (4, 128), (200, 128)],
)
def test_the_routes_are_drawn_from_the_experts_serving_reads(rows, served):
    from aklr.core.contract import expr
    from aklr.core.contract.semantics import DType
    from aklr.plugins.vllm.models.minimax_m3.moe_half.contract import MINIMAX_M3_ROUTED_SHARED_MOE

    symbols = {"n_tokens": rows, "topk": 4, "n_experts": 128}
    routes = MINIMAX_M3_ROUTED_SHARED_MOE.inputs["topk_ids"].distribution_for(symbols)
    # the measured count at a measured width; all the experts elsewhere (no served claim)
    assert expr.compile(routes.active)[0](symbols) == served
    decided = routes.model_copy(
        update={f: expr.compile(getattr(routes, f))[0](symbols) for f in type(routes).expr_fields}
    )
    # and the drawn routes read exactly that many, or a distinct expert each where they are fewer
    assert decided.sample((rows, 4), DType.INT32, None).unique().numel() == min(served, rows * 4)


@pytest.mark.parametrize(("experts", "topk"), [(4, 2), (16, 2), (64, 4), (128, 32)])
def test_a_geometry_the_counts_were_not_measured_on_is_drawn_from_all_its_experts(experts, topk):
    from aklr.core.contract import expr
    from aklr.core.contract.semantics import DType
    from aklr.plugins.vllm.models.minimax_m3.moe_half.contract import MINIMAX_M3_ROUTED_SHARED_MOE

    # 8 rows is a measured width, but of 128 experts and top-4 alone
    symbols = {"n_tokens": 8, "topk": topk, "n_experts": experts}
    routes = MINIMAX_M3_ROUTED_SHARED_MOE.inputs["topk_ids"].distribution_for(symbols)
    decided = routes.model_copy(
        update={f: expr.compile(getattr(routes, f))[0](symbols) for f in type(routes).expr_fields}
    )
    assert decided.active == 0
    assert decided.sample((8, topk), DType.INT32, None).max() < experts


def test_every_width_a_schema_lists_is_measured():
    import json
    from pathlib import Path

    from aklr.core.contract import expr
    from aklr.plugins.vllm.models.minimax_m3.moe_half import contract

    files = list((Path(contract.__file__).parent / "impls").rglob("*.json"))
    assert files
    for path in files:
        schema = json.loads(path.read_text())
        routes = schema["inputs"]["topk_ids"]["distribution"]
        experts, topk = schema["axes"]["n_experts"]["value"], schema["axes"]["topk"]["value"]
        for workload in schema["workloads"]:
            rows = workload["axes"]["n_tokens"]
            active = expr.compile(routes["active"])[0]({"n_tokens": rows, "n_experts": experts, "topk": topk})
            assert active < experts, (
                f"{path.name}: {rows} rows draw from all {experts} experts, not a measured count"
            )


@pytest.mark.parametrize(
    ("change", "rows"),
    [
        # quantized activations (c48's): the op takes bf16 alone
        ({"q": torch.float4_e2m1fn_x2}, 128),
        # past the op's rows (the glue's widths reach 256 with the front op)
        ({}, 256),
        ({"activation": "silu"}, 128),
        ({"hidden_pad": 128}, 128),
        ({"swiglu_limit": 10.0}, 128),
        ({"w2": torch.zeros(1)}, 128),  # not preshuffled
    ],
)
def test_what_the_op_does_not_take_goes_to_vllms_routed_call_after_the_launch(
    glue, monkeypatch, change, rows
):
    op = _serve(glue, monkeypatch)
    change = dict(change)
    q = change.pop("q", torch.bfloat16)
    for name, value in change.items():
        setattr(glue[1], name, value)
    tag, out = _call(glue, monkeypatch, rows, {rows}, {rows}, q=q)
    assert op.calls == [] and torch.equal(out, torch.full((rows, HIDDEN), 5.0))
    assert _names(glue[3]) == ["aklr_front", "shared", "run_sorted", "aklr_post"]


def test_where_the_op_serves_it_runs_the_shared_expert_the_routed_ones_and_the_add(glue, monkeypatch):
    op = _serve(glue, monkeypatch)
    tag, out = _call(glue, monkeypatch, 128, set(), {128})
    (args,) = op.calls
    # the op's rows (ones times 4) go to the post-MoE call as they are: neither vLLM's shared expert, nor its routed
    # call, nor an add after the op
    assert tag == "aklr_post" and torch.equal(out, torch.full((128, HIDDEN), 4.0))
    assert _names(glue[3]) == ["launch", "op", "aklr_post"]
    # the rows, the glue's MXFP8 copy of them, the routed operands (the glue's own sort and zeroed moe_buf as they
    # are, the stock path's flattened scale as [experts, rows, blocks]), then vLLM's decode copies of the shared
    # weights: views of their bytes in the contract's dtypes
    assert args[2].dtype == torch.float8_e8m0fnu and args[2].shape == (128, HIDDEN // 32)
    assert args[7:12] == ("sids", "sw", "seids", "nv", "moe_buf")
    assert args[12].shape == (EXPERTS, 16, 2) and args[13].shape == (EXPERTS, 16, 2)
    for arg, weight, dtype in zip(
        args[14:18],
        (SHARED.gu, SHARED.gu_s, SHARED.dn, SHARED.dn_s),
        (torch.float8_e4m3fn, torch.float8_e8m0fnu) * 2,
        strict=True,
    ):
        assert arg.dtype == dtype and arg.data_ptr() == weight.data_ptr() and arg.shape == weight.shape
    assert args[18] == 7.0


@pytest.mark.parametrize(
    "refusal",
    [
        {"serving": FallbackReason.NO_WORKLOAD},  # no schema at the width
        {"value": lambda args: FallbackReason.OUT_OF_CONTRACT},  # served, then refused at the call
        {"q": torch.float4_e2m1fn_x2},  # declined before it is asked
    ],
    ids=["not_serving", "fallback_at_the_call", "declined"],
)
def test_where_the_op_does_not_take_the_call_the_stretch_is_vllms_as_it_was(glue, monkeypatch, refusal):
    refusal = dict(refusal)
    q = refusal.pop("q", torch.bfloat16)
    op = _Op(glue[3], **refusal)
    monkeypatch.setattr(api, "minimax_m3_routed_shared_moe", op)
    glue[0].stream = "side"
    tag, out = _call(glue, monkeypatch, 8, {8}, {8}, q=q)
    # the op asked first (a refusal at its call launches nothing), then vLLM's shared expert on the side stream, its
    # routed call, the join and the add: threes + twos
    assert _names(glue[3]) == [
        "aklr_front",
        *(["op"] if "value" in refusal else []),
        "fork.record",
        "fork.wait",
        "shared",
        "join.record",
        "run_sorted",
        "join.wait",
        "aklr_post",
    ]
    assert torch.equal(out, torch.full((8, HIDDEN), 5.0))


def test_at_the_side_stream_rows_the_op_runs_without_the_side_stream(glue, monkeypatch):
    _serve(glue, monkeypatch)
    glue[0].stream = "side"
    _call(glue, monkeypatch, 64, {64}, {64})
    assert _names(glue[3]) == ["aklr_front", "op", "aklr_post"]  # no fork, no join, no add


@pytest.mark.parametrize("change", [{"swiglu_alpha": 1.0}, {"swiglu_beta": 0.5}, {"swiglu_limit": None}])
def test_a_shared_swiglu_not_the_routed_experts_goes_to_vllms_shared_expert(glue, monkeypatch, change):
    op = _serve(glue, monkeypatch)
    for name, value in change.items():
        setattr(glue[2].block_sparse_moe.shared_experts, name, value)
    _call(glue, monkeypatch, 128, set(), {128})
    assert op.calls == [] and _names(glue[3]) == ["launch", "shared", "run_sorted", "aklr_post"]
