# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE front on vLLM: ``front``, which the MoE scope calls in place of vLLM's router and pooler, and
the route on MuseSparkRouter._compute_routing that hands vLLM's runner the op's routes inside a served front."""

import inspect
import itertools
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import aklr.plugins.vllm as plugin
from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.hook import original
from aklr.plugins.vllm.models.muse_spark.moe_front import api
from aklr.plugins.vllm.models.muse_spark.moe_front.contract import MUSE_SPARK_MOE_FRONT

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
ROUTING = DECLARED["vllm.models.muse_spark.common.moe.MuseSparkRouter._compute_routing"]

TP, HIDDEN, POOLED, EXPERTS, TOPK = 8, 8192, 4096, 256, 8
BF16 = torch.bfloat16
SERIAL = itertools.count(1)


class Op:
    """The op as ``front`` sees it: its calls, what its dispatcher answers, its outputs; served by a kernel in a
    package of its own."""

    def __init__(self, reason=None):
        self.calls, self.asked, self.reason = [], [], reason
        self.package = f"tests_muse_spark_moe_front_kernel_{next(SERIAL)}"

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        n = args[0].shape[0]
        ids = torch.arange(TOPK, dtype=torch.int32).repeat(n, 1)
        return torch.ones(n, POOLED, dtype=BF16), torch.full((n, TOPK), 1 / TOPK), ids

    def serving(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return SimpleNamespace(misc={"module_name": f"{self.package}.kernel"})


class Router(SimpleNamespace):
    """vLLM's MuseSparkRouter as ``front`` reads it; its routing kernel answers as the op does."""

    def _compute_routing(self, hidden_states, router_logits, indices_type):
        self.asked.append(router_logits)
        n = hidden_states.shape[0]
        return torch.full((n, TOPK), 1 / TOPK), torch.arange(TOPK, dtype=torch.int32).repeat(n, 1)


class Moe(SimpleNamespace):
    """vLLM's MuseSparkMoE as ``front`` reads it; its pooler answers as the op does."""

    def _router_logits(self, hidden_states):
        self.ran.append("router")
        return torch.zeros(hidden_states.shape[0], EXPERTS)


def moe():
    layer = Moe(
        ran=[],
        top_k=TOPK,
        _experts_take_expanded_input=True,
        router=SimpleNamespace(weight=torch.randn(EXPERTS, HIDDEN)),
        expert_bias=torch.zeros(EXPERTS),
        pre_expert_norm=SimpleNamespace(
            weight=torch.ones(POOLED, dtype=BF16),
            has_weight=True,
            variance_epsilon=1e-5,
            fused_gain_center=1.0,
            applies_weight_before_norm=False,
        ),
        moe_router=Router(
            asked=[],
            router_output_multiplier=None,
            router_score_normalization="sigmoid",
            router_score_division_eps=1e-15,
            route_scale=1.0,
        ),
    )
    pool_weight = torch.randn(POOLED, HIDDEN).to(BF16)

    def pooler(x):
        layer.ran.append("pooler")
        return torch.ones(x.shape[0], POOLED, dtype=BF16), None

    pooler.weight = pool_weight
    layer.pooler = pooler
    return layer


@pytest.fixture
def op(monkeypatch):
    """The op; vLLM's TP group (TP 8, no CPU group) and its norm-expand, which hands the pooled rows on with what it
    was asked (``expanded``); no graph being captured; the row counts a committed schema serves (8 and 16); the
    op's route on vLLM's router installed; no step watch; what the op agreed and set up forgotten after the
    test."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake = Op()
    fake.setups, fake.expanded = [], []
    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None)
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    model = types.ModuleType("vllm.models.muse_spark.amd.model")

    def fused_rmsnorm_expand(x, weight, eps, gain_center, input_scale, repeats):
        fake.expanded.append((weight, eps, gain_center, input_scale, repeats))
        return x

    model.fused_rmsnorm_expand = fused_rmsnorm_expand
    amd = types.ModuleType("vllm.models.muse_spark.amd")
    amd.model = model
    for name, module in (
        ("vllm", types.ModuleType("vllm")),
        ("vllm.distributed", distributed),
        ("vllm.models", types.ModuleType("vllm.models")),
        ("vllm.models.muse_spark", types.ModuleType("vllm.models.muse_spark")),
        ("vllm.models.muse_spark.amd", amd),
        ("vllm.models.muse_spark.amd.model", model),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    def setup(cpu_group, rank, world, device):
        fake.setups.append((rank, world, device))
        return SimpleNamespace(cpu_group=cpu_group, hip=None, failed_word=0, peer_table=torch.zeros(1))

    runtime = types.ModuleType(f"{fake.package}.runtime")
    runtime.setup = setup
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(api, "muse_spark_moe_front", fake)
    monkeypatch.setattr(api, "committed_rows", lambda: frozenset({8, 16}))
    monkeypatch.setattr(api, "original", lambda route: None)
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    yield fake
    api.forget()


def rows(n=8):
    return torch.zeros(n, HIDDEN, dtype=BF16)


def test_the_route_takes_vllms_parameters():
    assert list(inspect.signature(ROUTING).parameters) == [
        "self",
        "hidden_states",
        "router_logits",
        "indices_type",
        "input_ids",
        "is_padding",
    ]


def test_a_served_front_hands_vllms_operands_over(op):
    """vLLM's own tensors, no copy; the pooled rows go on through vLLM's norm-expand with the layer's pre-expert
    norm, and the group is set up once and watched."""
    layer, x = moe(), rows()
    served = api.front(layer, x)
    assert isinstance(served, api.Front) and served.pooled.shape == (8, POOLED)
    (args, kwargs), *_ = op.calls
    assert args[0] is x and args[1] is layer.router.weight
    assert args[2] is layer.expert_bias and args[3] is layer.pooler.weight
    assert {k: kwargs[k] for k in ("tp_size", "division_eps", "route_scale")} == {
        "tp_size": TP,
        "division_eps": 1e-15,
        "route_scale": 1.0,
    }
    # the routes' buffers are the call's: they state the routes a row has
    assert kwargs["topk_weights"].shape == kwargs["topk_ids"].shape == (8, TOPK)
    norm = layer.pre_expert_norm
    assert op.expanded == [(norm.weight, 1e-5, 1.0, False, TOPK)]
    assert len(op.setups) == 1 and plugin.AFTER_STEP == [ranks.after_step]


def test_the_first_call_of_a_row_count_is_checked_against_vllms_front(op):
    layer = moe()
    api.front(layer, rows())
    assert layer.ran == ["pooler", "router"] and len(layer.moe_router.asked) == 1
    api.front(layer, rows())
    assert layer.ran == ["pooler", "router"] and len(op.calls) == 2


def test_a_row_count_whose_check_fails_stays_with_vllm(op, monkeypatch):
    layer = moe()
    monkeypatch.setattr(ranks, "agrees", lambda ours, theirs: False)
    assert api.front(layer, rows()) is FallbackReason.INACCURATE
    assert api.front(layer, rows()) is FallbackReason.INACCURATE
    assert len(op.calls) == 1


def test_another_point_of_a_row_count_is_asked_and_checked_anew(op, monkeypatch):
    """The dispatcher's verdict and the first call's check hold for the call's Point, not its row count: a call of
    another top-k at the same rows is asked again and checked again, though the first Point's check failed."""
    monkeypatch.setattr(ranks, "agrees", lambda ours, theirs: False)
    assert api.front(moe(), rows()) is FallbackReason.INACCURATE
    other = moe()
    other.top_k = 4
    assert api.front(other, rows()) is FallbackReason.INACCURATE
    assert len(op.asked) == 2 and len(op.calls) == 2
    assert op.asked[1][1]["topk_ids"].shape == (8, 4)


@pytest.mark.parametrize("n", [1, 20, 300, 8192])
def test_other_row_counts_are_vllms(op, n):
    assert api.front(moe(), rows(n)) is FallbackReason.NO_WORKLOAD
    assert op.asked == []


class Fp8PtpcOnlineLinearMethod:
    """vLLM 0.36.0's online fp8_per_channel method of a linear layer: its weight is FP8, not the bf16 matrix."""


@pytest.mark.parametrize(
    "case", ["multiplier", "softmax", "no_pooler", "no_norm", "plain_experts", "lora", "fp8_pooler"]
)
def test_what_no_contract_states_is_vllms(op, case):
    layer = moe()
    if case == "fp8_pooler":
        layer.pooler.quant_method = Fp8PtpcOnlineLinearMethod()
    elif case == "lora":
        layer.router.base_layer = SimpleNamespace(weight=layer.router.weight)
    elif case == "multiplier":
        layer.moe_router.router_output_multiplier = 0.17
    elif case == "softmax":
        layer.moe_router.router_score_normalization = "softmax"
    elif case == "no_pooler":
        layer.pooler = None
    elif case == "no_norm":
        layer.pre_expert_norm = None
    else:
        vars(layer).update(_experts_take_expanded_input=False)
    assert api.front(layer, rows()) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked == []


def test_without_its_route_on_vllms_router_the_front_is_vllms(op, monkeypatch):
    """A served front hands vLLM's experts a stand-in for the logits that nothing writes: where vLLM's router does
    not reach the op's route (a vLLM the route is not declared for), vLLM's routing kernel would read it."""
    monkeypatch.setattr(api, "original", original)
    assert api.front(moe(), rows()) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked == [] and op.calls == []


def test_a_step_first_reached_in_a_capture_is_vllms(op, monkeypatch):
    """The peer memory is set up outside a capture."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert api.front(moe(), rows()) is FallbackReason.NOT_WARMED
    assert op.asked == [] and op.setups == []


def test_a_row_count_first_reached_in_a_capture_is_not_served_unchecked(op, monkeypatch):
    """On a device whose group another row count's eager call set up, a row count first reached inside a capture
    stays with vLLM in that graph: its first call's check runs eagerly, and graph replays never reach it."""
    layer = moe()
    assert isinstance(api.front(layer, rows(16)), api.Front)
    calls = len(op.calls)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert api.front(layer, rows(8)) is FallbackReason.NOT_WARMED
    assert len(op.calls) == calls and len(op.setups) == 1


def test_another_kernels_group_is_not_set_up_inside_a_capture(op, monkeypatch):
    layer = moe()
    assert isinstance(api.front(layer, rows()), api.Front)
    other = Op()
    monkeypatch.setattr(api, "muse_spark_moe_front", other)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert api.front(layer, rows()) is FallbackReason.NOT_WARMED
    assert len(other.asked) == 1 and other.calls == [] and len(op.setups) == 1


def test_a_group_the_ranks_could_not_set_up_keeps_the_front_with_vllm(op, monkeypatch):
    asked = []
    failing = types.ModuleType(f"{op.package}.runtime")
    failing.setup = lambda *args: asked.append(args)  # None: the ranks agreed it cannot be set up
    monkeypatch.setitem(sys.modules, failing.__name__, failing)
    layer = moe()
    for n in (8, 16):
        assert api.front(layer, rows(n)) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == [] and len(asked) == 1 and plugin.AFTER_STEP == []


def test_a_step_the_dispatcher_declines_is_vllms(monkeypatch, op):
    declining = Op(FallbackReason.NOT_QUALIFIED)
    monkeypatch.setattr(api, "muse_spark_moe_front", declining)
    assert api.front(moe(), rows()) is FallbackReason.NOT_QUALIFIED
    assert declining.calls == [] and len(declining.asked) == 1


def test_inside_a_served_front_vllms_router_hands_out_its_routes(op):
    layer = moe()
    served = api.front(layer, rows())
    with served.routing():
        weights, ids = ROUTING(layer.moe_router, served.pooled, served.router_logits, None)
    assert weights is served.topk_weights and ids is served.topk_ids


def test_the_routes_ids_go_out_in_the_dtype_vllm_asks_for(op):
    served = api.front(moe(), rows())
    with served.routing():
        weights, ids = ROUTING(None, served.pooled, served.router_logits, torch.int64)
    assert weights is served.topk_weights and ids.dtype == torch.int64
    assert torch.equal(ids, served.topk_ids.to(torch.int64))


@pytest.mark.parametrize("case", ["twice", "padded rows"])
def test_a_served_fronts_stand_in_never_reaches_vllms_routing_kernel(op, case):
    """The stand-in holds no logits: a second request for a front's routes, or one with padded rows, raises."""
    served = api.front(moe(), rows())
    with pytest.raises(RuntimeError, match="twice or with padded rows"), served.routing():
        if case == "twice":
            ROUTING(None, served.pooled, served.router_logits, None)
            ROUTING(None, served.pooled, served.router_logits, None)
        else:
            padding = torch.zeros(8, dtype=torch.bool)
            ROUTING(None, served.pooled, served.router_logits, None, is_padding=padding)


def test_a_front_whose_routes_nobody_asked_for_raises(op):
    served = api.front(moe(), rows())
    with pytest.raises(RuntimeError, match="did not route through MuseSparkRouter"), served.routing():
        pass


def test_outside_a_served_front_the_route_is_vllms(op):
    layer = moe()
    assert ROUTING(layer.moe_router, rows(), torch.zeros(8, EXPERTS), None) is FallbackReason.OUT_OF_CONTRACT
    served = api.front(layer, rows())
    with served.routing():
        # another router's logits: not this front's stand-in
        assert (
            ROUTING(layer.moe_router, rows(), torch.zeros(8, EXPERTS), None) is FallbackReason.OUT_OF_CONTRACT
        )
        ROUTING(layer.moe_router, served.pooled, served.router_logits, None)


def test_the_handed_over_operands_are_a_point_of_the_contract(op):
    api.front(moe(), rows())
    ((args, kwargs), *_) = op.calls
    codec = FastKeyCodec.from_contract(MUSE_SPARK_MOE_FRONT)
    call = dict(zip(("x", "router_weight", "expert_bias", "pool_weight"), args, strict=True)) | kwargs
    call |= {"pooled": None}
    assert FastKeyFnGenerator(codec, None).generate()(call) is not None
