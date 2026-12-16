# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route on sglang 0.5.23's aiter MoE runner (AiterRunnerCore.run) on stand-ins of sglang: which
calls go to an op (GLM-5.3-Flash's fp8 experts on a rank of an expert-parallel group, DeepSeek-V4.1's
MXFP4 experts, rank-local or under expert parallelism), with what, and which stay on sglang."""

import sys
from dataclasses import dataclass
from enum import Enum
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.moe_fp8_experts import api as moe_fp8_experts
from aklr.plugins.sglang.layers.moe_topk import dsv4_moe_experts_route
from aklr.plugins.sglang.models import moe_blocks

TARGET = "sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run"
(ROUTE,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

# GLM-5.3-Flash at TP4 + EP4: 72 of 288 experts a rank, top 8 (hidden and intermediate sizes shrunk)
RANKS, LOCAL, TOPK, ROWS, HIDDEN = 4, 72, 8, 4, 16


class AiterQuantType(str, Enum):
    PER_TOKEN = "per_Token"
    PER_128X128 = "per_128x128"
    PER_1X32 = "per_1x32"


@dataclass
class AiterRunnerOutput:
    hidden_states: torch.Tensor


class Op:
    """An op's api: says whether it takes a call (``reason``), records each call it runs."""

    def __init__(self, reason=None):
        self.reason, self.calls, self.out = reason, [], None

    def fallback_reason(self, **call):
        return self.reason

    def __call__(self, **call):
        self.calls.append(call)
        self.out = torch.ones(call["hidden_states"].shape, dtype=torch.bfloat16)
        return self.out


@pytest.fixture
def sglang(monkeypatch):
    """sglang 0.5.23 as the route reads it: the runner's module, the server's settings (changed
    through the returned namespace) and no graph mode or MoE setting that keeps a call on sglang."""
    settings = SimpleNamespace(deterministic=False, presorts_dropped=0)
    runner = ModuleType("sglang.srt.layers.moe.moe_runner.aiter")
    runner.AiterQuantType, runner.AiterRunnerOutput = AiterQuantType, AiterRunnerOutput
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=settings.deterministic)
    )
    environ = ModuleType("sglang.srt.environ")
    environ.envs = SimpleNamespace(SGLANG_USE_AITER_MOE_GU_ITLV=SimpleNamespace(get=lambda: True))
    utils = ModuleType("sglang.srt.utils")
    utils.is_gfx95_supported = lambda: True
    presorted = ModuleType("aiter.presorted_moe")

    def pop_presorted_moe():
        settings.presorts_dropped += 1

    presorted.pop_presorted_moe = pop_presorted_moe
    for module in (runner, context, environ, utils, presorted):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(moe_blocks, "runtime_falls_back", lambda: False)
    return settings


@pytest.fixture
def ops(monkeypatch):
    """The ops the route hands calls to, each taking every call."""
    ops = SimpleNamespace(flash=Op(), flash_shared=Op(), dsv4=Op())
    monkeypatch.setattr(moe_fp8_experts, "fp8_moe_experts_ep", ops.flash)
    monkeypatch.setattr(moe_fp8_experts, "fp8_moe_experts_ep_shared", ops.flash_shared)
    monkeypatch.setattr(dsv4_moe_experts_route, "fused_moe", ops.dsv4)
    return ops


def rank_mask(rank):
    mask = torch.zeros(RANKS * LOCAL, dtype=torch.int32)
    mask[rank * LOCAL : (rank + 1) * LOCAL] = 1
    return mask


def flash_call(rank=0):
    """AiterRunnerCore.run's arguments for GLM-5.3-Flash's experts on ``rank``, as captured from
    a server: (the runner, runner_input, quant_info)."""
    config = SimpleNamespace(
        activation="silu",
        is_gated=True,
        apply_router_weight_on_input=False,
        no_combine=False,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        gate_up_interleaved=True,
        num_experts=RANKS * LOCAL,
        num_local_experts=LOCAL,
        num_fused_shared_experts=0,
        moe_ep_rank=rank,
        moe_ep_size=RANKS,
    )
    runner_input = SimpleNamespace(
        hidden_states=torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16),
        topk_ids=torch.zeros(ROWS, TOPK, dtype=torch.int32),
        topk_weights=torch.zeros(ROWS, TOPK),
        quant_type=AiterQuantType.PER_128X128,
        a1_scale=None,
        num_local_tokens=None,
        output_dtype=None,
        output=None,
    )
    quant_info = SimpleNamespace(
        w13_weight=torch.zeros(LOCAL, 2, HIDDEN),
        w2_weight=torch.zeros(LOCAL, HIDDEN, 1),
        w13_scale=torch.ones(LOCAL, 1, 1),
        w2_scale=torch.ones(LOCAL, 1, 1),
        a13_scale=None,
        a2_scale=None,
        b13=None,
        b2=None,
        expert_mask=rank_mask(rank),
        doweight_stage1=False,
        hidden_pad=0,
        intermediate_pad=0,
        swiglu_limit=10.0,
        fp8_activations=False,
        fused_moe_kwargs={"gate_mode": "separated"},
    )
    return SimpleNamespace(config=config), runner_input, quant_info


@pytest.mark.parametrize(("rank", "first_expert"), [(0, 0), (2, 144)])
def test_glm_5_3_flash_s_experts_go_to_the_fp8_experts_op(sglang, ops, rank, first_expert):
    runner, runner_input, quant_info = flash_call(rank)

    output = ROUTE(runner, runner_input, quant_info, {})

    (call,) = ops.flash.calls
    assert call == {
        "hidden_states": runner_input.hidden_states,
        "topk_weights": runner_input.topk_weights,
        "topk_ids": runner_input.topk_ids,
        "w1": quant_info.w13_weight,
        "w1_scale": quant_info.w13_scale,
        "w2": quant_info.w2_weight,
        "w2_scale": quant_info.w2_scale,
        "ep_size": 4,
        "swiglu_limit": 10.0,
        "expert_offset": first_expert,
    }
    assert all(call[name] is value for name, value in call.items() if isinstance(value, torch.Tensor))
    assert isinstance(output, AiterRunnerOutput) and output.hidden_states is ops.flash.out
    assert ops.dsv4.calls == []


def test_a_sort_registered_for_aiter_s_next_fused_moe_is_dropped_with_the_call(sglang, ops):
    ROUTE(*flash_call(), {})
    assert sglang.presorts_dropped == 1


def test_a_call_the_fp8_experts_op_does_not_serve_stays_on_sglang_with_its_reason(sglang, ops):
    ops.flash.reason = FallbackReason.NOT_MEASURED

    assert ROUTE(*flash_call(), {}) is FallbackReason.NOT_MEASURED
    assert ops.flash.calls == [] and sglang.presorts_dropped == 0


def shard():
    """A rank's shard of GLM-5.3-Flash's shared expert (sizes shrunk), as the MoE block offers it."""
    return {
        "shared_w1": torch.zeros(2, HIDDEN),
        "shared_w1_scale": torch.ones(1, 1),
        "shared_w2": torch.zeros(HIDDEN, 1),
        "shared_w2_scale": torch.ones(1, 1),
    }


def test_experts_whose_block_offers_its_shared_expert_s_shard_go_to_the_op_that_adds_it(sglang, ops):
    runner, runner_input, quant_info = flash_call(2)
    weights = shard()

    with moe_fp8_experts.shared_expert(**weights, swiglu_limit=10.0) as offer:
        output = ROUTE(runner, runner_input, quant_info, {})

    (call,) = ops.flash_shared.calls
    assert list(call) == [
        "hidden_states",
        "topk_weights",
        "topk_ids",
        "w1",
        "w1_scale",
        "w2",
        "w2_scale",
        "shared_w1",
        "shared_w1_scale",
        "shared_w2",
        "shared_w2_scale",
        "ep_size",
        "swiglu_limit",
        "expert_offset",
    ]
    assert all(call[name] is weight for name, weight in weights.items())
    assert call["w1"] is quant_info.w13_weight and call["expert_offset"] == 144
    assert output.hidden_states is ops.flash_shared.out
    assert offer.taken and ops.flash.calls == [] and sglang.presorts_dropped == 1


def undo_the_offer(offer):
    offer.swiglu_limit = 7.0


@pytest.mark.parametrize(
    "decline",
    [
        lambda ops, offer: setattr(ops.flash_shared, "reason", FallbackReason.NOT_MEASURED),
        lambda ops, offer: undo_the_offer(offer),
    ],
    ids=["rows_the_op_does_not_serve", "a_shard_clamped_at_another_limit"],
)
def test_a_shard_the_op_does_not_add_is_left_to_the_block_and_the_experts_go_alone(sglang, ops, decline):
    runner, runner_input, quant_info = flash_call()

    with moe_fp8_experts.shared_expert(**shard(), swiglu_limit=10.0) as offer:
        decline(ops, offer)
        output = ROUTE(runner, runner_input, quant_info, {})

    assert ops.flash_shared.calls == [] and not offer.taken
    assert len(ops.flash.calls) == 1 and output.hidden_states is ops.flash.out


def test_a_shard_is_offered_only_inside_its_block(sglang, ops):
    with moe_fp8_experts.shared_expert(**shard(), swiglu_limit=10.0):
        pass
    ROUTE(*flash_call(), {})

    assert ops.flash_shared.calls == [] and len(ops.flash.calls) == 1


def other_rank_s_mask(runner, runner_input, quant_info):
    quant_info.expert_mask = rank_mask(1)


def shared_expert_slot(runner, runner_input, quant_info):
    runner.config.num_fused_shared_experts = 1


def oai_swiglu(runner, runner_input, quant_info):
    runner.config.gemm1_alpha, runner.config.gemm1_clamp_limit = 1.702, 7.0


CHANGES = {
    # the routing: an expert mask that is not the rank's block of sglang's trivial placement
    "no_expert_mask": lambda r, i, q: setattr(q, "expert_mask", None),
    "another_rank_s_mask": other_rank_s_mask,
    "a_mask_of_fewer_experts": lambda r, i, q: setattr(q, "expert_mask", rank_mask(0)[:-1]),
    "uneven_ranks": lambda r, i, q: setattr(r.config, "num_experts", RANKS * LOCAL + 1),
    "a_fused_shared_expert": shared_expert_slot,
    "experts_not_the_rank_s": lambda r, i, q: setattr(r.config, "num_local_experts", LOCAL + 1),
    # the experts' format and activation
    "per_token_scales": lambda r, i, q: setattr(i, "quant_type", AiterQuantType.PER_TOKEN),
    "mxfp8_activations": lambda r, i, q: setattr(q, "fp8_activations", True),
    "no_clamp": lambda r, i, q: setattr(q, "swiglu_limit", 0.0),
    "no_gate_mode": lambda r, i, q: setattr(q, "fused_moe_kwargs", None),
    "interleaved_gate_up": lambda r, i, q: setattr(q, "fused_moe_kwargs", {"gate_mode": "interleave"}),
    "another_fused_moe_argument": lambda r, i, q: q.fused_moe_kwargs.update(stage2_scatter=object()),
    "situ": lambda r, i, q: setattr(r.config, "activation", "situ"),
    "not_gated": lambda r, i, q: setattr(r.config, "is_gated", False),
    "oai_swiglu": oai_swiglu,
    "no_combine": lambda r, i, q: setattr(r.config, "no_combine", True),
    "router_weight_on_input": lambda r, i, q: setattr(r.config, "apply_router_weight_on_input", True),
    "weight_in_stage_1": lambda r, i, q: setattr(q, "doweight_stage1", True),
    "gate_up_bias": lambda r, i, q: setattr(q, "b13", torch.zeros(1)),
    "down_bias": lambda r, i, q: setattr(q, "b2", torch.zeros(1)),
    "static_input_scale": lambda r, i, q: setattr(q, "a13_scale", torch.ones(1)),
    "static_intermediate_scale": lambda r, i, q: setattr(q, "a2_scale", torch.ones(1)),
    "hidden_pad": lambda r, i, q: setattr(q, "hidden_pad", 128),
    "intermediate_pad": lambda r, i, q: setattr(q, "intermediate_pad", 128),
    "fp16_tokens": lambda r, i, q: setattr(i, "hidden_states", i.hidden_states.half()),
    "no_gate_up_scale": lambda r, i, q: setattr(q, "w13_scale", None),
    "no_down_scale": lambda r, i, q: setattr(q, "w2_scale", None),
    # a dispatcher's own fields
    "dispatched_scale": lambda r, i, q: setattr(i, "a1_scale", torch.ones(1)),
    "local_token_count": lambda r, i, q: setattr(i, "num_local_tokens", torch.ones(1)),
    "output_dtype": lambda r, i, q: setattr(i, "output_dtype", torch.bfloat16),
    "output_buffer": lambda r, i, q: setattr(i, "output", torch.zeros(ROWS, HIDDEN)),
}


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES.keys())
def test_any_other_call_of_the_runner_stays_on_sglang(sglang, ops, change):
    call = flash_call()
    change(*call)

    assert ROUTE(*call, {}) is FallbackReason.OUT_OF_CONTRACT
    assert ops.flash.calls == [] and ops.dsv4.calls == [] and sglang.presorts_dropped == 0


def test_a_call_with_hooks_stays_on_sglang(sglang, ops):
    assert ROUTE(*flash_call(), {}, hooks=object()) is FallbackReason.OUT_OF_CONTRACT
    assert ops.flash.calls == []


def test_a_graph_mode_or_moe_setting_the_moe_routes_leave_stays_on_sglang(sglang, ops, monkeypatch):
    monkeypatch.setattr(moe_blocks, "runtime_falls_back", lambda: True)

    assert ROUTE(*flash_call(), {}) is FallbackReason.OUT_OF_CONTRACT
    assert ops.flash.calls == []


def test_deterministic_inference_stays_on_sglang(sglang, ops):
    sglang.deterministic = True

    assert ROUTE(*flash_call(), {}) is FallbackReason.OUT_OF_CONTRACT
    assert ops.flash.calls == []


def test_a_block_that_stands_aside_stays_on_sglang(sglang, ops):
    with dsv4_moe_experts_route.stand_aside():
        assert ROUTE(*flash_call(), {}) is FallbackReason.OUT_OF_CONTRACT
    assert ops.flash.calls == []

    ROUTE(*flash_call(), {})
    assert len(ops.flash.calls) == 1


def dsv4_call():
    """AiterRunnerCore.run's arguments for DeepSeek-V4.1-Flash's target experts: hidden 5120, 384
    experts and the fused shared one, top 6 and the shared slot."""
    config = SimpleNamespace(no_combine=False, activation="silu", gate_up_interleaved=True)
    runner_input = SimpleNamespace(
        hidden_states=torch.zeros(ROWS, 5120, dtype=torch.bfloat16),
        topk_ids=torch.zeros(ROWS, 7, dtype=torch.int32),
        topk_weights=torch.zeros(ROWS, 7),
        quant_type=AiterQuantType.PER_1X32,
        a1_scale=None,
        num_local_tokens=None,
        output_dtype=None,
        output=None,
    )
    quant_info = SimpleNamespace(
        w13_weight=torch.zeros(385, 1, 1),
        w2_weight=torch.zeros(385, 1, 1),
        w13_scale=torch.ones(385, 1, 1),
        w2_scale=torch.ones(385, 1, 1),
        a13_scale=None,
        a2_scale=None,
        b13=None,
        b2=None,
        expert_mask=None,
        doweight_stage1=False,
        hidden_pad=0,
        intermediate_pad=64,
        swiglu_limit=10.0,
        fp8_activations=True,
        fused_moe_kwargs=None,
    )
    return SimpleNamespace(config=config), runner_input, quant_info


def test_deepseek_v4_1_s_experts_still_go_to_fused_moe(sglang, ops):
    runner, runner_input, quant_info = dsv4_call()

    output = ROUTE(runner, runner_input, quant_info, {})

    (call,) = ops.dsv4.calls
    assert call == {
        "hidden_states": runner_input.hidden_states,
        "w1": quant_info.w13_weight,
        "w2": quant_info.w2_weight,
        "topk_weights": runner_input.topk_weights,
        "topk_ids": runner_input.topk_ids,
        "activation": "silu",
        "quant_type": "per_1x32",
        "doweight_stage1": False,
        "w1_scale": quant_info.w13_scale,
        "w2_scale": quant_info.w2_scale,
        "swiglu_limit": 10.0,
        "gate_mode": "interleave",
    }
    assert isinstance(output, AiterRunnerOutput) and output.hidden_states is ops.dsv4.out
    assert ops.flash.calls == [] and sglang.presorts_dropped == 1


DSV4_ROWS = 24  # one DSpark verify step of a batch of one on each of four DP ranks


def dsv4_run(experts, topk, global_experts=None, **overrides):
    """One call of AiterRunnerCore.run as DeepSeek-V4.1-Flash's MXFP4 experts reach it; ``global_experts`` set:
    under expert parallelism, with SGLang's expert mask over them."""
    mask = None
    if global_experts is not None:
        mask = torch.zeros(global_experts, dtype=torch.int32)
        mask[:experts] = 1
    runner_input = SimpleNamespace(
        hidden_states=torch.zeros(DSV4_ROWS, 5120, dtype=torch.bfloat16),
        topk_ids=torch.zeros(DSV4_ROWS, topk, dtype=torch.int32),
        topk_weights=torch.zeros(DSV4_ROWS, topk, dtype=torch.float32),
        quant_type="per_1x32",
        a1_scale=None,
        num_local_tokens=None,
        output=None,
        output_dtype=None,
    )
    quant_info = SimpleNamespace(
        w13_weight=torch.empty(experts, 4608, 2560, dtype=torch.uint8, device="meta"),
        w2_weight=torch.empty(experts, 5120, 1152, dtype=torch.uint8, device="meta"),
        w13_scale=torch.empty(experts * 4608, 160, dtype=torch.uint8, device="meta"),
        w2_scale=torch.empty(experts * 5120, 72, dtype=torch.uint8, device="meta"),
        expert_mask=mask,
        fp8_activations=True,
        swiglu_limit=10.0,
        doweight_stage1=False,
        b13=None,
        b2=None,
        a13_scale=None,
        a2_scale=None,
        hidden_pad=0,
        fused_moe_kwargs=None,
    )
    for name, value in overrides.items():
        setattr(runner_input if hasattr(runner_input, name) else quant_info, name, value)
    runner = SimpleNamespace(
        config=SimpleNamespace(no_combine=False, activation="silu", gate_up_interleaved=True)
    )
    return ROUTE(runner, runner_input, quant_info, {}), quant_info


def test_expert_parallel_call_reaches_the_op_with_the_mask(sglang, ops):
    out, quant_info = dsv4_run(96, 6, global_experts=384)

    assert out.hidden_states.shape == (DSV4_ROWS, 5120)
    assert len(ops.dsv4.calls) == 1
    assert ops.dsv4.calls[0]["expert_mask"] is quant_info.expert_mask


def test_rank_local_call_reaches_the_op_without_a_mask(sglang, ops):
    dsv4_run(385, 7)

    assert len(ops.dsv4.calls) == 1
    assert ops.dsv4.calls[0].get("expert_mask") is None


@pytest.mark.parametrize(
    ("experts", "topk", "global_experts", "overrides"),
    [
        (385, 7, 1540, {}),
        (96, 6, None, {}),
        (32, 3, 128, {}),
        (96, 6, 768, {}),
        (96, 6, 384, {"num_local_tokens": torch.full((1,), DSV4_ROWS, dtype=torch.int32)}),
        (96, 6, 384, {"a1_scale": torch.ones(DSV4_ROWS, 160)}),
    ],
    ids=[
        "shared-expert-fused-with-mask",
        "ep-shape-without-mask",
        "draft-experts-under-ep",
        "ep8-mask",
        "dispatcher-rows-received",
        "dispatcher-activation-scale",
    ],
)
def test_other_calls_stay_on_sglang(sglang, ops, experts, topk, global_experts, overrides):
    out, _ = dsv4_run(experts, topk, global_experts=global_experts, **overrides)

    assert out is FallbackReason.OUT_OF_CONTRACT
    assert ops.dsv4.calls == [] and ops.flash.calls == []
