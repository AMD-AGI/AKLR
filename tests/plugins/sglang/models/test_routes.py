# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 and, for
Kimi-K3.1, 0.5.24."""

import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.moe_topk import api as moe_topk
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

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


@pytest.fixture
def moe_checks(monkeypatch):
    """The checks after DeepSeek-V2's own, recorded when reached, which send the call back to sglang."""
    reached = []
    monkeypatch.setattr(deepseek_v2.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    for op in ("deepseek_v2_mxfp4_moe", "deepseek_v2_fp8_moe"):
        monkeypatch.setattr(deepseek_v2, op, lambda **_: pytest.fail("an op was asked"))
    return reached


def forward_context(monkeypatch, bound):
    """sglang's forward context, its MoE padding bound ``bound``."""
    module = ModuleType("sglang.srt.model_executor.forward_context")
    module.has_forward_context = lambda: True
    module.get_forward_context = lambda: SimpleNamespace(moe_num_token_non_padded=lambda: bound)
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_deepseek_v2_moe_whose_padded_rows_sglang_masks_stays_on_sglang(
    monkeypatch, moe_checks, bound, masked
):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, no longer an argument."""
    forward_context(monkeypatch, bound)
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
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_qwen3_moe_whose_padded_rows_sglang_masks_stays_on_sglang(monkeypatch, bound, masked):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, a bound 0.5.22's
    Qwen3-MoE forward_normal never passed it."""
    reached = []
    monkeypatch.setattr(qwen3_moe.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    monkeypatch.setattr(qwen3_moe, "qwen3_moe_fp8_moe", lambda **_: pytest.fail("an op was asked"))
    forward_context(monkeypatch, bound)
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
    radix4_env = SimpleNamespace(get=lambda: True)
    topk.__dict__.update({"_use_aiter": True, "envs": SimpleNamespace(SGLANG_K3_RADIX4_TOPK=radix4_env)})
    moe_layers = ModuleType("sglang.srt.layers.moe")
    moe_layers.topk = topk
    model = ModuleType("sglang.srt.models.kimi_k3")
    model.__dict__["_k3_bf16_gemm"] = lambda x, weight, out=None: state.asked.append("sglang_down")
    models = ModuleType("sglang.srt.models")
    models.kimi_k3 = model
    for module in (radix4, moe_ops, topk, moe_layers, model, models):
        monkeypatch.setitem(sys.modules, module.__name__, module)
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
        **{"_route_quant_fuse_eligible": changes.pop("route_quant_fuse", False)},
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
