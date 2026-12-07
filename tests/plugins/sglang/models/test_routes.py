# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 (and of 0.5.22's
forward context, for a route that declares both) and, for Kimi-K3.1, 0.5.24. And Kimi-K3.1's MoE front as one op
inside the route on its fused forward: what it takes, what it leaves, the routing it stages for sglang's top-k,
and the sort of the routes it registers with aiter for the experts' call and for no other. And what the Kimi-K3
routing contracts take: a correction bias of the model's size, and a kernel's routing where two experts' ranking
values are within the sigmoid's error of each other."""

import contextlib
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract import semantics
from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.moe_topk import api as moe_topk
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3
from aklr.plugins.sglang.models.kimi_k3.contract import KIMI_K3_MOE_FUSED_FRONT_SORTED
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next
from tests.op_case import OpCase

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN2_ROUTER_EXPERTS = ROUTES["sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
GDN = {
    qwen3_5: ROUTES["sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"],
    qwen3_next: ROUTES["sglang.srt.models.qwen3_next.Qwen3GatedDeltaNet.forward"],
}
K31_MOE_FRONT = ROUTES["sglang.srt.models.kimi_k3_amd.moe.KimiK3MoEHipMixin._forward_shared_casting_routed"]
K31_FRONT_GEMM = ROUTES["sglang.srt.models.kimi_k3._k3_bf16_gemm"]
ROUTE_RADIX4 = ROUTES["sglang.kernels.ops.moe.moe_route_radix4.route_radix4"]
K3_FUSED_FORWARD = ROUTES["sglang.srt.models.kimi_k3_amd.moe.KimiK3MoEHipMixin._forward_fused_hip"]


@pytest.fixture
def moe_checks(monkeypatch):
    """The checks after DeepSeek-V2's own, recorded when reached, which send the call back to sglang."""
    reached = []
    monkeypatch.setattr(deepseek_v2.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    for op in ("deepseek_v2_mxfp4_moe", "deepseek_v2_fp8_moe"):
        monkeypatch.setattr(deepseek_v2, op, lambda **_: pytest.fail("an op was asked"))
    return reached


def padding_bound(bound):
    """sglang 0.5.23's forward context, its MoE padding bound ``bound``."""
    return SimpleNamespace(moe_num_token_non_padded=lambda: bound)


def forward_context(monkeypatch, context):
    """sglang's forward context module, ``context`` the active context."""
    module = ModuleType("sglang.srt.model_executor.forward_context")
    module.has_forward_context = lambda: True
    module.get_forward_context = lambda: context
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_deepseek_v2_moe_whose_padded_rows_sglang_masks_stays_on_sglang(
    monkeypatch, moe_checks, bound, masked
):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, no longer an argument."""
    forward_context(monkeypatch, padding_bound(bound))
    assert DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert moe_checks == ([] if masked else [True])


def test_a_deepseek_v2_moe_whose_output_sum_is_left_stays_on_sglang(moe_checks):
    """sglang 0.5.23's leave_output_sum: a later step sums the experts' output, the op's sum."""
    assert (
        DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8), leave_output_sum=True)
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert moe_checks == []


@pytest.mark.parametrize(
    ("context", "masked"),
    [
        (padding_bound(None), False),
        (padding_bound(torch.tensor([3])), True),
        # 0.5.22's ForwardContext holds only the attention backend, and its top-k masks no rows
        (SimpleNamespace(attn_backend=None), False),
    ],
    ids=["no_padding", "padded_rows", "sglang_0_5_22"],
)
def test_a_qwen3_moe_whose_padded_rows_sglang_masks_stays_on_sglang(monkeypatch, context, masked):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, a bound 0.5.22's
    Qwen3-MoE forward_normal never passed it."""
    reached = []
    monkeypatch.setattr(qwen3_moe.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    monkeypatch.setattr(qwen3_moe, "qwen3_moe_fp8_moe", lambda **_: pytest.fail("an op was asked"))
    forward_context(monkeypatch, context)
    assert QWEN3_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert reached == ([] if masked else [True])


@pytest.mark.parametrize("api", [qwen3_5, qwen3_next], ids=["qwen3_5", "qwen3_next"])
def test_a_dp_relabeled_decode_stays_on_sglang(api):
    """sglang 0.5.23 relabels a decode batch a one-token extend under DP attention."""
    batch = SimpleNamespace(forward_mode="extend", logical_forward_mode="decode")
    assert GDN[api](SimpleNamespace(), torch.zeros(4, 8), batch) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    ("loaded", "pad"), [({}, 0), ({"intermediate_pad": None}, 0), ({"intermediate_pad": 128}, 128)]
)
def test_mxfp4_router_experts_take_the_padding_sglangs_loader_added(monkeypatch, loaded, pad):
    """sglang 0.5.23's Quark MXFP4 loader pads the experts' intermediate size to aiter's alignment
    and keeps the pad on the experts, for aiter to skip; experts loaded without one have none."""
    module = ModuleType("sglang.srt.runtime_context")
    module.get_parallel = lambda: SimpleNamespace(moe_ep_size=1)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for check in ("runtime_falls_back", "topk_falls_back", "experts_fall_back"):
        monkeypatch.setattr(qwen2_moe.moe_blocks, check, lambda *args, **kwargs: False)
    calls = []
    monkeypatch.setattr(qwen2_moe, "qwen2_moe_mxfp4_router_experts", lambda **call: calls.append(call))
    weight = torch.zeros(1)
    experts = SimpleNamespace(
        scheme=type("QuarkW4A4MXFp4MoE", (), {})(),
        w13_weight=weight,
        w13_weight_scale=weight,
        w2_weight=weight,
        w2_weight_scale=weight,
        **loaded,
    )
    block = SimpleNamespace(
        experts=experts,
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=10)),
        gate=SimpleNamespace(weight=weight),
        shared_expert_gate=SimpleNamespace(weight=weight),
        num_fused_shared_experts=1,
    )
    QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8))
    (call,) = calls
    assert call["intermediate_pad"] == pad and call["topk"] == 10


K31_SHARED_INTER, K31_EXPERTS, K31_LATENT, K31_TOPK = 4, 6, 5, 16


@pytest.fixture
def k31_moe(monkeypatch):
    """sglang 0.5.24's modules Kimi-K3.1's MoE front and router routes read, route_radix4 covering the call,
    and the ops recording their calls in ``asked``; ``declines`` names the ops that decline, ``covered`` and
    ``runtime`` are what route_radix4.covered() and moe_blocks.runtime_falls_back() answer."""
    state = SimpleNamespace(asked=[], declines=set(), covered=True, runtime=False)
    radix4 = ModuleType("sglang.kernels.ops.moe.moe_route_radix4")
    radix4.available = lambda: True
    radix4.covered = lambda *args: state.covered
    moe_ops = ModuleType("sglang.kernels.ops.moe")
    moe_ops.moe_route_radix4 = radix4
    topk = ModuleType("sglang.srt.layers.moe.topk")
    topk.envs = SimpleNamespace(SGLANG_K3_RADIX4_TOPK=SimpleNamespace(get=lambda: True))
    moe_layers = ModuleType("sglang.srt.layers.moe")
    moe_layers.topk = topk
    for module in (radix4, moe_ops, topk, moe_layers):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    sglang = SimpleNamespace(
        topk_uses_aiter=True, k3_bf16_gemm=lambda x, weight, out: state.asked.append("sglang_down")
    )
    monkeypatch.setattr(kimi_k3, "sglang_kimi_k3", lambda: sglang)
    monkeypatch.setattr(kimi_k3, "moe_layer", lambda moe: moe.routes_read)
    monkeypatch.setattr(kimi_k3.moe_blocks, "runtime_falls_back", lambda: state.runtime)

    def op(name, first):
        def call(**arguments):
            state.asked.append(name)
            if name in state.declines:
                return FallbackReason.NO_WORKLOAD
            return (
                arguments[first],
                arguments["routed_input"],
                arguments["topk_weights"],
                arguments["topk_ids"],
            )

        return call

    monkeypatch.setattr(kimi_k3, "kimi_k3_moe_front_shared", op("front_shared", "shared_out"))
    monkeypatch.setattr(kimi_k3, "kimi_k3_moe_front_split", op("front_split", "shared_act"))
    monkeypatch.setattr(
        moe_topk, "kimi_k3_router", lambda **arguments: state.asked.append("router") or "routed"
    )
    return state


def k31_moe_call(rows, **changes):
    """Kimi-K3.1's MoE and what sglang hands _forward_shared_casting_routed: the SiTU's and the routed input's
    columns of one fp32 front output, and the shared output; ``changes`` replace what the route reads."""
    front = torch.zeros(rows, 2 * K31_SHARED_INTER + K31_EXPERTS + K31_LATENT)
    gate_up, router, routed_input = front.split([2 * K31_SHARED_INTER, K31_EXPERTS, K31_LATENT], dim=1)
    config = SimpleNamespace(
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        custom_routing_function=None,
        scoring_func="sigmoid",
        correction_bias=changes.pop("bias", torch.zeros(K31_EXPERTS)),
        renormalize=True,
        num_fused_shared_experts=0,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
        top_k=K31_TOPK,
    )
    activation = type(changes.pop("activation", "SituAndMul"), (), {"beta": 4.0, "linear_beta": 25.0})()
    moe = SimpleNamespace(
        shared_experts=SimpleNamespace(act_fn=activation, down_proj=SimpleNamespace(weight=torch.zeros(1))),
        topk=SimpleNamespace(topk_config=config, waterfill_balancer=None, enable_waterfill=False),
        experts=SimpleNamespace(num_experts=K31_EXPERTS),
        # what the route reads of the layer through kimi_k3.moe_layer
        routes_read=SimpleNamespace(route_quant_fuse_eligible=changes.pop("route_quant_fuse", False)),
    )
    views = {"gate_up": gate_up, "routed_input": routed_input, **changes}
    shared_output = torch.zeros(rows, 7, dtype=torch.bfloat16)
    return moe, router, (views["gate_up"], shared_output, views["routed_input"])


@pytest.mark.parametrize(
    ("rows", "declines", "asked"),
    [
        (8, set(), ["front_shared"]),
        (8, {"front_shared"}, ["front_shared", "front_split", "sglang_down"]),
        (240, set(), ["front_shared"]),
        (260, set(), ["front_split", "sglang_down"]),
    ],
    ids=["one_op", "the_one_op_declines", "kimi_k31s_largest_decode", "past_256_tokens"],
)
def test_a_kimi_k31_moe_front_is_one_op_or_the_split_and_sglangs_down_projection(
    k31_moe, rows, declines, asked
):
    """Up to 256 tokens the SiTU, the cast, the routing and the shared down projection are one op; past them,
    or where that op declines, the split and then sglang's own down projection. Either way the routing goes
    to the route_radix4 call sglang makes next on the router columns, once."""
    k31_moe.declines = declines
    moe, router, call = k31_moe_call(rows)
    routed = K31_MOE_FRONT(moe, *call)
    assert routed.shape == (rows, K31_LATENT) and routed.dtype == torch.bfloat16
    assert k31_moe.asked == asked
    bias = moe.topk.topk_config.correction_bias
    weights, ids = ROUTE_RADIX4(router, bias, K31_TOPK, True, 1.0)
    assert weights.shape == ids.shape == (rows, K31_TOPK) and k31_moe.asked == asked
    assert ROUTE_RADIX4(router, bias, K31_TOPK, True, 1.0) == "routed"
    assert k31_moe.asked == [*asked, "router"]


def test_a_kimi_k31_moe_front_neither_op_serves_stays_on_sglang_and_stages_no_routing(k31_moe):
    k31_moe.declines = {"front_shared", "front_split"}
    moe, router, call = k31_moe_call(8)
    assert K31_MOE_FRONT(moe, *call) is FallbackReason.NO_WORKLOAD
    assert ROUTE_RADIX4(router, moe.topk.topk_config.correction_bias, K31_TOPK, True, 1.0) == "routed"
    assert k31_moe.asked == ["front_shared", "front_split", "router"]


@pytest.mark.parametrize(
    "changes",
    [
        {"runtime": True},
        {"covered": False},
        {"route_quant_fuse": True},
        {"activation": "SiluAndMul"},
        {"bias": torch.zeros(K31_EXPERTS, dtype=torch.bfloat16)},
        {"routed_input": torch.zeros(8, K31_LATENT)},
        {"gate_up": torch.zeros(8, 2 * K31_SHARED_INTER, dtype=torch.bfloat16)},
        {"gate_up": torch.zeros(8, 2 * K31_SHARED_INTER + 1)[:, 1:]},
    ],
    ids=[
        *("sglangs_graph_mode_or_config", "route_radix4_not_covering", "route_quant_fused", "not_situ"),
        *("bf16_bias", "routed_input_of_another_tensor", "bf16_front", "gate_up_of_another_tensor"),
    ],
)
def test_a_kimi_k31_moe_front_sglang_runs_another_way_stays_on_sglang(k31_moe, changes):
    """The route serves the layer sglang routes through route_radix4 off one fp32 front output; a graph mode
    or config that keeps MoE calls on sglang, another router or activation, and views that are not one front
    output's columns stay on sglang, no op asked."""
    k31_moe.runtime, k31_moe.covered = changes.pop("runtime", False), changes.pop("covered", True)
    moe, _, call = k31_moe_call(8, **changes)
    assert K31_MOE_FRONT(moe, *call) is FallbackReason.OUT_OF_CONTRACT
    assert k31_moe.asked == []


@pytest.mark.parametrize(
    "other",
    ["scores", "bias", "rows", "renormalize", "scale", "declined_call", "thread"],
)
def test_a_staged_kimi_k31_routing_goes_only_to_the_call_it_was_computed_for(k31_moe, other):
    """A routing is returned to the next route_radix4 call of its thread when that call is of the same scores
    and bias, normalization and scale; any other call, one the route declines included, asks for its own and
    leaves no routing behind for a later call."""
    scores, bias = torch.zeros(8, K31_EXPERTS), torch.zeros(K31_EXPERTS)
    staged = (torch.zeros(8, K31_TOPK), torch.zeros(8, K31_TOPK, dtype=torch.int32))
    moe_topk.stage_kimi_k3_routing(scores, bias, *staged, True, 1.0)
    call = {"scores": scores, "bias": bias, "topk": K31_TOPK, "renormalize": True, "scale": 1.0}
    call.update(
        {
            "scores": {"scores": torch.zeros(8, K31_EXPERTS)},
            "bias": {"bias": torch.zeros(K31_EXPERTS)},
            "rows": {"scores": scores[:4]},
            "renormalize": {"renormalize": False},
            "scale": {"scale": 2.0},
            "declined_call": {"topk": 8},
            "thread": {},
        }[other]
    )
    results = []

    def route():
        results.append(ROUTE_RADIX4(*call.values()))

    if other == "thread":
        thread = threading.Thread(target=route)
        thread.start()
        thread.join()
        weights, ids = ROUTE_RADIX4(scores, bias, K31_TOPK, True, 1.0)
        assert weights is staged[0] and ids is staged[1]
        assert results == ["routed"] and k31_moe.asked == ["router"]
        return
    route()
    assert results == [FallbackReason.OUT_OF_CONTRACT if other == "declined_call" else "routed"]
    assert ROUTE_RADIX4(scores, bias, K31_TOPK, True, 1.0) == "routed"
    assert k31_moe.asked == ["router"] * (1 if other == "declined_call" else 2)


@pytest.mark.parametrize(
    ("call", "returned"),
    [({}, True), ({"scores": torch.zeros(8, K31_EXPERTS)}, False), ({"topk": 8}, False)],
    ids=["its_call", "other_scores", "declined_call"],
)
def test_a_staged_kimi_k31_routing_tells_once_whether_route_radix4_returned_it(k31_moe, call, returned):
    """Whoever staged a routing can ask, once, whether the route_radix4 call it was staged for got it; a call
    of other scores and a call the route declines did not, and a routing staged anew was not returned yet."""
    scores, bias = torch.zeros(8, K31_EXPERTS), torch.zeros(K31_EXPERTS)
    staged = (torch.zeros(8, K31_TOPK), torch.zeros(8, K31_TOPK, dtype=torch.int32))
    moe_topk.stage_kimi_k3_routing(scores, bias, *staged, True, 1.0)
    call = {"scores": scores, "bias": bias, "topk": K31_TOPK, "renormalize": True, "scale": 1.0, **call}
    got = ROUTE_RADIX4(*call.values())
    assert (got == staged) is returned
    assert moe_topk.staged_routing_taken() is returned and not moe_topk.staged_routing_taken()
    moe_topk.stage_kimi_k3_routing(scores, bias, *staged, True, 1.0)
    ROUTE_RADIX4(scores, bias, K31_TOPK, True, 1.0)
    moe_topk.stage_kimi_k3_routing(scores, bias, *staged, True, 1.0)
    assert not moe_topk.staged_routing_taken()
    # the stage is left empty
    assert ROUTE_RADIX4(torch.zeros(8, K31_EXPERTS), bias, K31_TOPK, True, 1.0) == "routed"


@pytest.mark.parametrize(
    ("changes", "asks"),
    [
        ({}, True),
        ({"out": torch.zeros(4, 8)}, False),
        ({"out_dtype": torch.bfloat16}, False),
        ({"x": torch.zeros(4, 16)}, False),
        ({"weight": torch.zeros(8, 16)}, False),
        ({"cutedsl": True}, False),
    ],
    ids=["fp32_front", "output_given", "bf16_output", "fp32_input", "fp32_weight", "cutedsl_backend"],
)
def test_a_kimi_k31_front_gemm_other_than_bf16_to_a_new_fp32_output_stays_on_sglang(
    monkeypatch, changes, asks
):
    """The op is Kimi-K3.1's MoE front, bf16 operands to an fp32 output the GEMM allocates; a bf16 output, an
    output given (the shared experts' down projection) and the cutedsl backend are sglang's."""
    unquant = ModuleType("sglang.srt.layers.quantization.unquant")
    backend = SimpleNamespace(is_cutedsl=lambda: changes.pop("cutedsl", False))
    unquant.get_bf16_gemm_backend = lambda: backend
    monkeypatch.setitem(sys.modules, unquant.__name__, unquant)
    asked = []
    monkeypatch.setattr(kimi_k3, "kimi_k3_moe_front_gemm", lambda **call: asked.append(call) or "front")
    call = {
        "x": torch.zeros(4, 16, dtype=torch.bfloat16),
        "weight": torch.zeros(8, 16, dtype=torch.bfloat16),
        "out": None,
        "out_dtype": torch.float32,
        **{name: value for name, value in changes.items() if name != "cutedsl"},
    }
    out = K31_FRONT_GEMM(**call)
    if asks:
        assert out == "front" and asked == [
            {"x": call["x"], "weight": call["weight"], "out_dtype": torch.float32}
        ]
    else:
        assert out is FallbackReason.OUT_OF_CONTRACT and asked == []


# ------------------------------------------------------- kimi_k3_moe_fused_front: Kimi-K3.1's MoE front as one op

HIDDEN, LATENT, EXPERTS, SHARED = 7168, 3584, 896, 768
BF16 = torch.bfloat16


class FrontOp:
    """kimi_k3_moe_fused_front's stand-in: its dispatcher takes 15 to 105 rows in steps of 5 and 110 and 120, and
    a call writes a routing the caller can tell; ``asked`` are the rows its dispatcher was asked for."""

    def __init__(self):
        self.asked, self.calls = [], []

    def fallback_reason(self, **operands):
        rows = operands["x"].shape[0]
        self.asked.append(rows)
        return None if rows in (*range(15, 106, 5), 110, 120) else FallbackReason.NO_WORKLOAD

    def __call__(self, **call):
        self.calls.append(call)
        call["topk_ids"].copy_(torch.arange(16, dtype=torch.int32).expand_as(call["topk_ids"]))
        call["topk_weights"].fill_(1 / 16)


class UpProjection:
    """The routed experts' up projection: a linear that returns (its output, None)."""

    weight = None

    def __call__(self, latent):
        return "up", None


def k3_moe(experts_raise=False, **changed):
    """sglang's KimiK3MoE on its ROCm decode path as the route reads it, and what its own steps were handed:
    (the layer, the record); ``changed`` replace what the route reads of the layer or of its top-k's config."""
    seen = SimpleNamespace(routed=None, routing=None, presort=None)
    bias = torch.zeros(EXPERTS)
    config = SimpleNamespace(
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        custom_routing_function=None,
        scoring_func="sigmoid",
        correction_bias=bias,
        renormalize=True,
        num_fused_shared_experts=0,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
        top_k=16,
    )
    situ = type("SituAndMul", (), {"beta": 4.0, "linear_beta": 25.0})()

    def forward_routed(hidden_states, router_logits, routed_input, latent):
        """sglang's _forward_routed: its top-k asks route_radix4 for the routing of the logits, then the experts,
        whose aiter call takes off whatever sort was registered for it."""
        seen.routed = (hidden_states, router_logits, routed_input, latent)
        seen.routing = ROUTE_RADIX4(router_logits, bias, 16, True, 1.0)
        if experts_raise:
            raise RuntimeError("the experts failed")
        presorted = sys.modules.get("aiter.presorted_moe")
        if presorted is not None:
            seen.presort = presorted.pop_presorted_moe()

    # what the route reads of the layer through kimi_k3.moe_layer
    routes_read = {
        "a8w4_moe_min_tokens": None,
        "prefill_up_proj_cols": None,
        "row_sharded_tail_eligible": lambda rows, has_prefix: False,
        "defer_routed_cast_eligible": True,
        "route_quant_fuse_eligible": False,
        "front_weight": torch.empty(2 * SHARED + EXPERTS + LATENT, HIDDEN, dtype=BF16),
        "front_sizes": (2 * SHARED, EXPERTS, LATENT),
        "forward_routed": forward_routed,
        "reduce_latent_and_shared": lambda buf: buf,
        "fused_latent_tail_eligible": False,
        "latent_norm": lambda latent: latent,
    }
    layer = {
        "moe_hidden_size": LATENT,
        "next_attn_read": None,
        "experts": SimpleNamespace(num_experts=EXPERTS),
        "shared_experts": SimpleNamespace(
            act_fn=situ, down_proj=SimpleNamespace(weight=torch.empty(HIDDEN, SHARED, dtype=BF16))
        ),
        "topk": SimpleNamespace(topk_config=config, waterfill_balancer=None, enable_waterfill=False),
        "routed_expert_up_proj": UpProjection(),
    }
    for name, value in changed.items():
        if name in vars(config):
            vars(config)[name] = value
        elif name in routes_read:
            routes_read[name] = value
        else:
            layer[name] = value
    return SimpleNamespace(**layer, routes_read=SimpleNamespace(**routes_read)), seen


@pytest.fixture
def k3_rocm(monkeypatch):
    """sglang 0.5.24's modules the route on Kimi-K3's fused forward reads, as stand-ins, and the front op's; and
    an aiter before its presort API, whatever aiter is installed, so that the routes' sort stays aiter's."""

    def module(name, **members):
        made = ModuleType(name)
        vars(made).update(members)
        monkeypatch.setitem(sys.modules, name, made)
        return made

    module(
        "sglang.srt.models.kimi_k3_amd.moe",
        use_symmetric_memory=lambda group, disabled: contextlib.nullcontext(),
        get_parallel=lambda: SimpleNamespace(tp_group=None),
        is_allocation_symmetric=lambda: False,
    )
    radix4 = module(
        "sglang.kernels.ops.moe.moe_route_radix4",
        available=lambda: True,
        covered=lambda scores, bias, topk, groups, topk_group: True,
    )
    radix4_on = SimpleNamespace(SGLANG_K3_RADIX4_TOPK=SimpleNamespace(get=lambda: True))
    module("sglang.srt.layers.moe.topk", envs=radix4_on)
    for package, member in (
        ("sglang.srt.models.kimi_k3_amd", "moe"),
        ("sglang.kernels.ops.moe", "moe_route_radix4"),
        ("sglang.srt.layers.moe", "topk"),
    ):
        module(package, **{member: sys.modules[f"{package}.{member}"]})
    sglang = SimpleNamespace(
        topk_uses_aiter=True,
        up_proj_column_split_min_tokens=4096,
        add3=lambda up, shared, prefix, prefetch_bc: (up, shared, prefix),
    )
    state = SimpleNamespace(op=FrontOp(), radix4=radix4, sglang=sglang, runtime=False)
    monkeypatch.setattr(kimi_k3, "sglang_kimi_k3", lambda: sglang)
    monkeypatch.setattr(kimi_k3, "moe_layer", lambda moe: moe.routes_read)
    monkeypatch.setattr(kimi_k3.moe_blocks, "runtime_falls_back", lambda: state.runtime)
    monkeypatch.setattr(kimi_k3, "kimi_k3_moe_fused_front", state.op)
    monkeypatch.setitem(sys.modules, "aiter", ModuleType("aiter"))
    monkeypatch.delitem(sys.modules, "aiter.presorted_moe", raising=False)
    return state


@pytest.mark.parametrize("rows", [15, 40, 120])
def test_the_fused_front_takes_a_decode_batch_and_hands_sglangs_experts_its_rows_and_routing(k3_rocm, rows):
    """One op for sglang's front GEMM and kimi_k3_moe_front_shared: the shared output into the buffer sglang
    all-reduces, the routed input and the routing to sglang's own _forward_routed, whose top-k gets the op's
    routing from route_radix4; then sglang's all-reduce and tail."""
    layer, seen = k3_moe()
    hidden = torch.zeros(rows, HIDDEN, dtype=BF16)
    up, shared, prefix = K3_FUSED_FORWARD(layer, hidden, prefix_sum="prefix")
    (call,) = k3_rocm.op.calls
    assert call["x"] is hidden and call["front_weight"] is layer.routes_read.front_weight
    assert call["shared_w2"] is layer.shared_experts.down_proj.weight
    assert (call["renormalize"], call["beta"], call["linear_beta"], call["routed_scaling_factor"]) == (
        True,
        4.0,
        25.0,
        1.0,
    )
    hidden_states, logits, routed, latent = seen.routed
    assert hidden_states is hidden and routed is call["routed_input"]
    assert tuple(logits.shape) == (rows, EXPERTS) and logits.dtype == torch.float32
    assert tuple(routed.shape) == (rows, LATENT) and routed.dtype == BF16
    # the experts' output rows and the op's shared rows are the two halves of the one buffer
    assert latent.data_ptr() + rows * LATENT * 2 == call["shared_out"].data_ptr() == shared.data_ptr()
    assert seen.routing[0] is call["topk_weights"] and seen.routing[1] is call["topk_ids"]
    assert (up, prefix) == ("up", "prefix")


@pytest.mark.parametrize(
    "changed",
    [
        dict(a8w4_moe_min_tokens=20),
        dict(prefill_up_proj_cols=4, column_split_from=20),
        dict(row_sharded_tail_eligible=lambda rows, has_prefix: True),
        dict(runtime=True),
        dict(renormalize=False),
        dict(scoring_func="softmax"),
        dict(defer_routed_cast_eligible=False),
        dict(route_quant_fuse_eligible=True),
        dict(front_sizes=(2 * SHARED, EXPERTS, LATENT // 2)),
        dict(radix4_off=True),
    ],
    ids=lambda changed: next(iter(changed)),
)
def test_a_batch_that_is_not_the_fused_fronts_is_sglangs_with_no_op_asked(k3_rocm, changed):
    """A batch sglang's own forward takes another way (its A8W4 experts, its column-split or row-sharded tail,
    a graph mode or config that keeps MoE calls on sglang), a top-k that is not Kimi-K3's renormalized sigmoid
    ranking, a front that is not the fp32 one behind the SiTU launch, a top-k sglang would not send through
    route_radix4: sglang's own forward, with no op asked and nothing allocated or staged."""
    k3_rocm.runtime = changed.pop("runtime", False)
    if changed.pop("radix4_off", False):
        k3_rocm.radix4.available = lambda: False
    if "column_split_from" in changed:
        k3_rocm.sglang.up_proj_column_split_min_tokens = changed.pop("column_split_from")
    layer, seen = k3_moe(**changed)
    assert K3_FUSED_FORWARD(layer, torch.zeros(25, HIDDEN, dtype=BF16), prefix_sum=None) is (
        FallbackReason.OUT_OF_CONTRACT
    )
    assert seen.routed is None and (k3_rocm.op.asked, k3_rocm.op.calls) == ([], [])


@pytest.mark.parametrize("rows", [10, 130])
def test_rows_the_fused_front_has_no_workload_for_are_sglangs_before_anything_runs(k3_rocm, rows):
    """The op is asked before anything is allocated, staged or run: rows it declines are sglang's own forward,
    with the op's reason."""
    layer, seen = k3_moe()
    out = K3_FUSED_FORWARD(layer, torch.zeros(rows, HIDDEN, dtype=BF16), prefix_sum=None)
    assert out is FallbackReason.NO_WORKLOAD
    assert seen.routed is None and (k3_rocm.op.asked, k3_rocm.op.calls) == ([rows], [])
    # nothing was staged: the next route_radix4 call asks the router op
    assert not moe_topk.staged_routing_taken()


class SortedFrontOp(FrontOp):
    """kimi_k3_moe_fused_front_sorted's stand-in: its dispatcher takes a call of the op's contract (the
    contract's own key of it: dtypes, shapes, the sort's sizes, no two written tensors sharing a byte) at the
    rows at which aiter's BM = 16 kernels run the experts, 15 and 70 to 120 in steps of 10."""

    contract_key = staticmethod(
        FastKeyFnGenerator(
            FastKeyCodec.from_contract(KIMI_K3_MOE_FUSED_FRONT_SORTED), torch.device("cpu")
        ).generate()
    )

    def fallback_reason(self, **operands):
        call = {param.name: param.default for param in KIMI_K3_MOE_FUSED_FRONT_SORTED.api_params} | operands
        if self.contract_key(call) is None:
            return FallbackReason.OUT_OF_CONTRACT
        return None if operands["x"].shape[0] in (15, *range(70, 121, 10)) else FallbackReason.NO_WORKLOAD

    def __call__(self, **call):
        assert self.fallback_reason(**call) is None
        super().__call__(**call)


@pytest.fixture
def k3_presort(monkeypatch, k3_rocm):
    """aiter's presort module as a stand-in (one registration, taken off by whoever pops it; a check of it against
    a routing's pointers and sizes) and the sorted front op's, beside ``k3_rocm``'s."""
    held = []

    def match(aux, topk_ids, topk_weight, *, block_m, num_experts, topk):
        keys = (topk_ids.data_ptr(), topk_weight.data_ptr(), topk_ids.shape[0], block_m, num_experts, topk)
        names = ("topk_ids_ptr", "topk_weights_ptr", "M", "block_m", "num_experts", "topk")
        return aux if tuple(aux[name] for name in names) == keys else None

    presorted = ModuleType("aiter.presorted_moe")
    vars(presorted).update(
        PRESORTED_MOE_BLOCK_M=16,
        aux_sort_capacity=lambda rows, topk, experts, block: (
            (rows * topk + min(experts, rows * topk) * (block - 1) + block - 1) // block * block
        ),
        match_presorted_moe=match,
        register_presorted_moe=lambda aux: held.__setitem__(slice(None), [] if aux is None else [aux]),
        pop_presorted_moe=lambda: held.pop() if held else None,
    )
    aiter = ModuleType("aiter")
    aiter.presorted_moe = presorted
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.presorted_moe", presorted)
    op = SortedFrontOp()
    monkeypatch.setattr(kimi_k3, "kimi_k3_moe_fused_front_sorted", op)
    return SimpleNamespace(op=op, plain=k3_rocm.op, registered=presorted.pop_presorted_moe)


@pytest.mark.parametrize("rows", [15, 80, 120])
def test_the_fused_front_sorts_the_routes_for_aiters_experts_and_registers_the_sort_for_their_call(
    k3_presort, rows
):
    """Where the sorted front op takes the rows, its launch also writes aiter's BM = 16 sort of the routes and
    zeroes the experts' output rows: the experts' call finds the six arrays registered with the routing they
    are of and the zeroed output, and nothing is registered once it returned."""
    layer, seen = k3_moe()
    K3_FUSED_FORWARD(layer, torch.zeros(rows, HIDDEN, dtype=BF16), prefix_sum="prefix")
    (call,) = k3_presort.op.calls
    assert k3_presort.plain.calls == []
    latent = seen.routed[3]
    assert call["moe_out"] is latent and call["routed_input"] is seen.routed[2]
    sort_rows = (rows * 16 + min(EXPERTS, rows * 16) * 15 + 15) // 16 * 16
    sizes = {
        "sorted_token_ids": sort_rows,
        "sorted_weights": sort_rows,
        "sorted_expert_ids": sort_rows // 16,
        "num_valid_ids": 2,
        "m_indices": sort_rows,
        "reverse_sorted": rows * 16,
    }
    for name, size in sizes.items():
        assert seen.presort[name] is call[name] and tuple(call[name].shape) == (size,)
        assert call[name].dtype == (torch.float32 if name == "sorted_weights" else torch.int32)
    assert seen.routing[0] is call["topk_weights"] and seen.routing[1] is call["topk_ids"]
    assert (seen.presort["topk_ids_ptr"], seen.presort["topk_weights_ptr"]) == (
        call["topk_ids"].data_ptr(),
        call["topk_weights"].data_ptr(),
    )
    assert [seen.presort[name] for name in ("M", "block_m", "num_experts", "topk")] == [rows, 16, EXPERTS, 16]
    assert seen.presort["moe_buf_zeroed"] is True and seen.presort["moe_buf_ptr"] == latent.data_ptr()
    assert k3_presort.registered() is None


def test_rows_the_sorted_front_does_not_take_get_the_front_alone_and_no_sort_is_registered(k3_presort):
    """At rows where aiter's experts sort inside their own first stage the sorted op has no workload: the front
    is kimi_k3_moe_fused_front's launch, and the experts' call finds nothing registered."""
    layer, seen = k3_moe()
    K3_FUSED_FORWARD(layer, torch.zeros(40, HIDDEN, dtype=BF16), prefix_sum=None)
    assert k3_presort.op.calls == [] and len(k3_presort.plain.calls) == 1
    assert seen.routed is not None and seen.presort is None and k3_presort.registered() is None


def test_no_sort_stays_registered_when_the_experts_raise(k3_presort):
    """A registration is for the experts' call it was made before: when that call raises before aiter took it
    off, it is taken off on the way out, so that no later call finds a sort of other routes."""
    layer, seen = k3_moe(experts_raise=True)
    with pytest.raises(RuntimeError, match="the experts failed"):
        K3_FUSED_FORWARD(layer, torch.zeros(80, HIDDEN, dtype=BF16), prefix_sum=None)
    assert len(k3_presort.op.calls) == 1 and seen.presort is None
    assert k3_presort.registered() is None


K3_ROUTINGS = ("kimi_k3_router@1.0", "kimi_k3_moe_front_split@1.0", "kimi_k3_moe_front_shared@1.0")
K3_FUSED_FRONTS = ("kimi_k3_moe_fused_front@1.0", "kimi_k3_moe_fused_front_sorted@1.0")


@pytest.mark.parametrize("contract_id", [*K3_ROUTINGS, *K3_FUSED_FRONTS])
def test_a_correction_bias_of_kimi_k3s_size_and_either_sign_is_the_contracts_and_validations(contract_id):
    """Kimi-K3's correction biases are about 0.02 across, of both signs: the contract takes them, and validation
    draws its own that small, so that the sigmoids and the biases choose the experts together."""
    case = OpCase.of(contract_id)
    declared = case.contract.distributions_at(case.point)["correction_bias"]
    assert semantics.contains(declared, torch.tensor([-0.02, 0.0, 0.02]), "float32")
    drawn = case.inputs()["correction_bias"]
    assert drawn.min() < 0 < drawn.max() and drawn.abs().max() < 0.2


def k3_routing_call(contract_id, logits, bias):
    """The reference's call of a Kimi-K3 routing contract on router ``logits`` [tokens, 896] and ``bias``: the
    router's, or a front's with the logits as its router columns between 8 gate, 8 up and 8 latent columns."""
    rows = logits.shape[0]
    call = {
        "correction_bias": bias,
        "topk_ids": torch.zeros(rows, 16, dtype=torch.int32),
        "renormalize": True,
    }
    if contract_id == "kimi_k3_router@1.0":
        return call | {"router_logits": logits.unsqueeze(1)}
    call["front"] = torch.cat([torch.ones(rows, 16), logits, torch.ones(rows, 8)], dim=1)
    call["routed_input"] = torch.zeros(rows, 8, dtype=BF16)
    if contract_id == "kimi_k3_moe_front_split@1.0":
        return call | {"shared_act": torch.zeros(rows, 8, dtype=BF16)}
    return call | {
        "shared_w2": torch.ones(16, 8, dtype=BF16),
        "shared_out": torch.zeros(rows, 16, dtype=BF16),
    }


def k3_bias_ladder():
    """Biases from 2**-5 down by 2**-14 an expert: with logits of 0, so sigmoids of 0.5, the experts' ranking
    values step down alike from expert 0's, each a float32 exactly."""
    return (512 - torch.arange(EXPERTS)) * 2.0**-14


def k3_routing(contract_id, first, second, apart):
    """What the reference returns for two tokens on logits of 0 and ``k3_bias_ladder``, but for expert
    ``second``: its logit is 0.125 and its bias leaves its ranking value ``apart`` above expert ``first``'s
    (below it when ``apart`` is negative)."""
    logits, bias = torch.zeros(2, EXPERTS), k3_bias_ladder()
    logits[:, second] = 0.125
    bias[second] = (0.5 + bias[first] + apart) - torch.sigmoid(logits[0, second])
    reference = OpCase.of(contract_id).contract.reference
    return reference.reference(**k3_routing_call(contract_id, logits, bias))


def k3_outputs(contract_id, returned):
    return {name: returned[name].clone() for name in OpCase.of(contract_id).contract.outputs}


@pytest.mark.parametrize("contract_id", K3_ROUTINGS)
@pytest.mark.parametrize(("first", "second"), [(2, 3), (15, 16)], ids=["order", "choice"])
@pytest.mark.parametrize(
    ("apart", "is_either"),
    [(2.0**-24, True), (2.0**-22, True), (2.0**-18, False)],
    ids=["an_ulp", "four_ulps", "64_ulps"],
)
def test_two_experts_rank_either_way_only_within_the_sigmoids_error(
    contract_id, first, second, apart, is_either
):
    """A kernel's sigmoid is a few float32 ulps from the reference's, so where two experts' ranking values are
    that close it may rank them the other way, in the order of the 16 or as the last one chosen, with its own
    experts' weights; experts further apart rank as the reference's. The kernel here is the reference where
    the second expert is as far above the first as it is below it in the call."""
    case = OpCase.of(contract_id)
    expected = k3_routing(contract_id, first, second, -apart)
    kernel = k3_outputs(contract_id, k3_routing(contract_id, first, second, apart))
    assert expected["topk_ids"][0, first] == first and kernel["topk_ids"][0, first] == second
    assert case.contract.reference.check(k3_outputs(contract_id, expected), expected, case.schema()) == {}
    failed = case.contract.reference.check(kernel, expected, case.schema())
    assert (failed == {}) if is_either else ("topk_ids" in failed)


@pytest.mark.parametrize("contract_id", K3_ROUTINGS)
def test_experts_close_to_their_neighbours_but_not_to_each_other_keep_their_order(contract_id):
    """Expert 3 ranks 12 ulps below expert 2 and expert 4 as far below expert 3: a kernel may rank neighbours
    the other way, but expert 4 before expert 2 is past the sigmoid's error."""
    case = OpCase.of(contract_id)
    bias = k3_bias_ladder()
    bias[3], bias[4] = bias[2] - 12 * 2.0**-24, bias[2] - 24 * 2.0**-24
    reference = case.contract.reference
    expected = reference.reference(**k3_routing_call(contract_id, torch.zeros(2, EXPERTS), bias))
    for order, is_allowed in (([3, 2, 4], True), ([2, 4, 3], True), ([4, 3, 2], False)):
        kernel = k3_outputs(contract_id, expected)
        kernel["topk_ids"][0, 2:5] = torch.tensor(order, dtype=torch.int32)
        failed = reference.check(kernel, expected, case.schema())
        assert (failed == {}) if is_allowed else ("topk_ids" in failed)


@pytest.mark.parametrize("contract_id", K3_ROUTINGS)
def test_a_kernel_that_ranks_two_close_experts_its_way_weighs_its_own_experts(contract_id):
    """The last expert chosen has another sigmoid than the one an ulp behind it: a kernel that chooses that one
    and returns the reference's weights of the other is wrong."""
    case = OpCase.of(contract_id)
    expected = k3_routing(contract_id, 15, 16, -(2.0**-24))
    kernel = k3_outputs(contract_id, k3_routing(contract_id, 15, 16, 2.0**-24))
    kernel["topk_weights"] = expected["topk_weights"].clone()
    assert list(case.contract.reference.check(kernel, expected, case.schema())) == ["topk_weights"]


@pytest.mark.parametrize("contract_id", K3_ROUTINGS)
def test_experts_of_one_logit_and_one_bias_rank_by_aiters_traversal_alone(contract_id):
    """All-zero logits and biases give every expert one ranking value in any kernel: aiter's traversal alone
    chooses, expert 252 first, and no slack lets a kernel choose or order them otherwise."""
    case = OpCase.of(contract_id)
    reference = case.contract.reference
    expected = reference.reference(
        **k3_routing_call(contract_id, torch.zeros(2, EXPERTS), torch.zeros(EXPERTS))
    )
    assert expected["topk_ids"][0, 0] == 252
    assert reference.check(k3_outputs(contract_id, expected), expected, case.schema()) == {}
    for ids in (
        torch.arange(16, dtype=torch.int32).repeat(2, 1),  # the first 16 experts, of the same ranking value
        expected["topk_ids"].flip(-1),  # aiter's 16, out of its order
    ):
        other = k3_outputs(contract_id, expected)
        other["topk_ids"] = ids
        assert "topk_ids" in reference.check(other, expected, case.schema())
