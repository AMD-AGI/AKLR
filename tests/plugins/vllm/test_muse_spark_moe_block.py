# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE block on vLLM: ``block``, which the MoE scope calls first, in place of ``MuseSparkMoE.forward``'s
body; and the scope's own path for whatever ``block`` declines."""

import itertools
import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import aklr.plugins.vllm as plugin
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark import api as muse_spark
from aklr.plugins.vllm.models.muse_spark.moe_block import api
from aklr.plugins.vllm.models.muse_spark.moe_block.contract import MUSE_SPARK_MOE_BLOCK
from aklr.plugins.vllm.models.muse_spark.moe_tail import api as tail_api
from tests.op_case import OpCase

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
SCOPE = DECLARED["vllm.models.muse_spark.amd.model.MuseSparkMoE.forward"]
LOADED = DECLARED["vllm.models.muse_spark.amd.model.MuseSparkForCausalLM.process_weights_after_loading"]

TP, HIDDEN, POOLED, EXPERTS, LOCAL, TOPK = 8, 8192, 4096, 256, 32, 8
BF16 = torch.bfloat16
SERIAL = itertools.count(1)


def replicated(args):
    """Whether a call's operands hold the experts' weights with the next rank's experts beside them."""
    return any(isinstance(a, torch.Tensor) and muse_spark.expert_replicas(a) is not None for a in args)


class Op:
    """The op as ``block`` sees it: its calls, what its dispatcher answers, its out (``alone``: another out where
    the experts' weights come without the next rank's beside them); served by a kernel in a package of its own."""

    def __init__(self):
        self.calls, self.asked, self.reason = [], [], None
        self.package = f"tests_muse_spark_moe_block_kernel_{next(SERIAL)}"
        self.out = self.alone = None

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.alone is not None and not replicated(args):
            return self.alone
        return torch.ones(args[0].shape[0], HIDDEN, dtype=BF16) if self.out is None else self.out

    def serving(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return SimpleNamespace(misc={"module_name": f"{self.package}.kernel"})


class Moe(SimpleNamespace):
    """vLLM's MuseSparkMoE as ``block`` and the scope read it; its own path answers ones, as the op does."""

    def _router_logits(self, hidden_states):
        self.ran.append("router")
        return torch.zeros(hidden_states.shape[0], EXPERTS)

    def _pool(self, hidden_states):
        self.ran.append("pool")
        self.pooled.append(hidden_states)
        return torch.zeros(hidden_states.shape[0], POOLED, dtype=BF16)


def moe(**changes):
    """A layer with MXFP4 experts under expert parallelism, as vLLM 0.34 builds Muse Spark's layers 1 to 60."""
    quant = SimpleNamespace(
        use_mxfp4_w4a4=True,
        w1_bias=None,
        w2_bias=None,
        w1_scale=torch.zeros(LOCAL, 4, 2, dtype=torch.uint8),
        w2_scale=torch.zeros(LOCAL, 4, 2, dtype=torch.uint8),
    )
    routed = SimpleNamespace(
        quant_method=SimpleNamespace(moe_quant_config=quant),
        moe_config=SimpleNamespace(
            hidden_dim_unpadded=POOLED,
            intermediate_size_per_partition=4096,
            intermediate_size_per_partition_unpadded=4096,
            intermediate_pad=0,
        ),
        activation=SimpleNamespace(name="SILU"),
        use_ep=True,
        expert_mask=torch.zeros(EXPERTS + 1, dtype=torch.int32),
        w13_weight=torch.zeros(LOCAL, 4, 2, dtype=torch.uint8),
        w2_weight=torch.zeros(LOCAL, 4, 2, dtype=torch.uint8),
    )

    def norm(before):
        return SimpleNamespace(
            weight=torch.ones(POOLED, dtype=BF16),
            has_weight=True,
            variance_epsilon=1e-8 if before else 1e-5,
            fused_gain_center=1.0,
            applies_weight_before_norm=before,
        )

    layer = Moe(
        ran=[],
        pooled=[],
        top_k=TOPK,
        is_sequence_parallel=False,
        _experts_take_expanded_input=True,
        router=SimpleNamespace(weight=torch.zeros(EXPERTS, 16)),
        expert_bias=torch.zeros(EXPERTS),
        pre_expert_norm=norm(False),
        post_expert_norm=norm(True),
        moe_router=SimpleNamespace(
            router_output_multiplier=None,
            router_score_normalization="sigmoid",
            router_score_division_eps=1e-15,
            route_scale=1.0,
        ),
    )

    def linear(name, width):
        def call(x):
            layer.ran.append(name)
            return torch.ones(x.shape[0], width, dtype=BF16), None

        call.weight = torch.zeros(width, 16, dtype=BF16)
        return call

    def experts(hidden_states, router_logits):
        layer.ran.append("experts")
        return torch.zeros(hidden_states.shape[0], POOLED, dtype=BF16)

    experts.routed_experts, experts.routed_scaling_factor = routed, 1.0
    layer.pooler, layer.unpooler, layer.experts = (
        linear("pooler", POOLED),
        linear("unpooler", HIDDEN),
        experts,
    )
    for path, value in changes.items():
        target, *rest = path.split(".")
        holder = layer
        for name in [target, *rest][:-1]:
            holder = getattr(holder, name)
        setattr(holder, path.rsplit(".", 1)[-1], value)
    return layer


@pytest.fixture
def op(monkeypatch):
    """The op, serving 8 and 16 rows; vLLM's TP group (TP 8, no CPU group) and one pipeline stage; no graph being
    captured; the op's memory of earlier calls cleared before and after; no step watch."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake = Op()
    fake.setups = []
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None)
    distributed.get_pp_group = lambda: SimpleNamespace(world_size=1)
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)

    def setup(cpu_group, rank, world, device):
        fake.setups.append((rank, world, device))
        return SimpleNamespace(cpu_group=cpu_group, hip=None, failed_word=0, peer_table=torch.zeros(1))

    runtime = types.ModuleType(f"{fake.package}.runtime")
    runtime.setup = setup
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(api, "muse_spark_moe_block", fake)
    monkeypatch.setattr(api, "committed_rows", lambda: frozenset({8, 16}))
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    api.forget()
    yield fake
    api.forget()


def rows(n=8):
    return torch.ones(n, HIDDEN, dtype=BF16)


def test_the_contract_states_vllms_block():
    assert MUSE_SPARK_MOE_BLOCK.ranks == "tp_size"
    assert set(MUSE_SPARK_MOE_BLOCK.outputs) == {"out"}


def test_the_ranks_draw_the_shared_inputs_alike():
    """What every rank passes alike (the rows, the replicated weights) is drawn once for the group; a rank's
    experts are its own draw (its mask too, which has one value at the small Point's single rank); the rest is
    what every rank holds alike."""
    case = OpCase.of(MUSE_SPARK_MOE_BLOCK.contract_id)
    first, second = case.inputs("numeric/0", rank=0), case.inputs("numeric/0", rank=1)
    inputs = case.schema().model_dump(mode="json")["inputs"]
    alike = {
        name
        for name in inputs
        if torch.is_tensor(first.get(name))
        and torch.equal(first[name].view(torch.uint8), second[name].view(torch.uint8))
    }
    shared = {name for name, declaration in inputs.items() if declaration.get("shared")}
    assert shared <= alike and not alike & {"w1", "w1_scale", "w2", "w2_scale"}
    assert shared == {
        "x", "router_weight", "expert_bias", "pool_weight", "pre_norm_weight", "post_norm_weight", "up_weight"
    }  # fmt: skip


def test_a_served_block_hands_vllms_operands_over(op):
    """vLLM's own tensors, in place; the layer's scalars; the group set up once and watched; vLLM's path run once,
    for the first call's check."""
    layer, x = moe(), rows()
    out = api.block(layer, x)
    assert out.shape == (8, HIDDEN)
    (args, kwargs), *_ = op.calls
    routed = layer.experts.routed_experts
    quant = routed.quant_method.moe_quant_config
    expected = (x, layer.router.weight, layer.expert_bias, layer.pooler.weight, layer.pre_expert_norm.weight,
                routed.expert_mask, routed.w13_weight, quant.w1_scale, routed.w2_weight, quant.w2_scale,
                layer.post_expert_norm.weight, layer.unpooler.weight)  # fmt: skip
    assert len(args) == len(expected) and all(a is b for a, b in zip(args, expected))
    assert kwargs == {
        "tp_size": TP, "topk": TOPK, "division_eps": 1e-15, "route_scale": 1.0, "pre_eps": 1e-5,
        "pre_gain_center": 1.0, "post_eps": 1e-8, "post_gain_center": 1.0,
    }  # fmt: skip
    assert op.setups == [(0, TP, x.device)] and len(plugin.AFTER_STEP) == 1
    assert layer.ran == ["router", "pool", "experts", "unpooler"]
    # the next step of the row count: the op alone, nothing agreed again
    layer.ran.clear()
    api.block(layer, x)
    assert layer.ran == [] and len(op.calls) == 2 and len(op.asked) == 1 and len(op.setups) == 1


def test_other_row_counts_are_declined_before_anything(op):
    layer = moe()
    assert api.block(layer, rows(24)) is FallbackReason.NO_WORKLOAD
    assert not op.asked and not op.calls and not op.setups and layer.ran == []


@pytest.mark.parametrize(
    "change",
    [
        {"is_sequence_parallel": True},
        {"pooler": None},
        {"unpooler": None},
        {"_experts_take_expanded_input": False},
        {"experts.routed_scaling_factor": 2.0},
        {"moe_router.router_output_multiplier": 2.0},
        {"moe_router.router_score_normalization": "softmax"},
        {"pre_expert_norm.applies_weight_before_norm": True},
        {"post_expert_norm.applies_weight_before_norm": False},
        {"post_expert_norm": None},
        {"router.base_layer": None},
        {"experts.base_layer": None},
    ],
    ids=[
        "sequence-parallel",
        "no-pooler",
        "no-unpooler",
        "experts-not-one-row-a-route",
        "routed-scaling-factor",
        "router-output-multiplier",
        "softmax-scores",
        "pre-norm-weight-before",
        "post-norm-weight-after",
        "no-post-norm",
        "lora-router",
        "lora-experts",
    ],
)
def test_a_layer_the_op_does_not_state_is_declined(op, change):
    """The BF16 experts of the first and last layers, and anything else vLLM's forward would do otherwise."""
    layer = moe(**change)
    assert api.block(layer, rows()) is FallbackReason.OUT_OF_CONTRACT
    assert not op.asked and not op.calls and layer.ran == []


@pytest.mark.parametrize(
    "path, value",
    [
        ("quant_method.moe_quant_config.use_mxfp4_w4a4", False),
        ("quant_method.moe_quant_config.w1_bias", torch.zeros(1)),
        ("activation", SimpleNamespace(name="GELU")),
        ("use_ep", False),
        ("expert_mask", None),
        ("moe_config.intermediate_pad", 64),
    ],
    ids=["bf16", "biases", "gelu", "no-ep", "no-expert-mask", "padded"],
)
def test_experts_the_op_does_not_state_are_declined(op, path, value):
    layer = moe()
    holder = layer.experts.routed_experts
    *parents, name = path.split(".")
    for parent in parents:
        holder = getattr(holder, parent)
    setattr(holder, name, value)
    assert api.block(layer, rows()) is FallbackReason.OUT_OF_CONTRACT
    assert not op.asked and not op.calls


def test_a_microbatch_of_dual_batch_overlap_is_declined(op, monkeypatch):
    """Two microbatches of a step overlap on a rank, while the kernel's scratch and tags hold one call at a time."""
    for name in ("vllm.v1", "vllm.v1.worker"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    ubatching = types.ModuleType("vllm.v1.worker.ubatching")
    ubatching.dbo_enabled = lambda: True
    monkeypatch.setitem(sys.modules, ubatching.__name__, ubatching)
    assert api.block(moe(), rows()) is FallbackReason.OUT_OF_CONTRACT
    assert not op.asked and not op.calls


def test_a_dispatcher_that_declines_runs_nothing(op):
    op.reason = FallbackReason.NO_WORKLOAD
    layer = moe()
    assert api.block(layer, rows()) is FallbackReason.NO_WORKLOAD
    assert not op.calls and not op.setups and layer.ran == []
    # agreed once a key
    assert api.block(layer, rows()) is FallbackReason.NO_WORKLOAD and len(op.asked) == 1


@pytest.mark.parametrize(
    "path, change",
    [
        ("routed_experts.w13_weight", lambda w: setattr(w, "is_shuffled", True)),
        ("routed_experts.w2_weight", lambda w: w.view(torch.int8)),
        ("routed_experts.w2_weight", lambda w: w.transpose(1, 2).contiguous().transpose(1, 2)),
    ],
    ids=["layout-fact", "dtype", "strides"],
)
def test_a_verdict_is_kept_by_what_the_dispatcher_reads(op, path, change):
    """Operands of the same shapes that differ in a layout fact, a dtype or strides are another Point: asked again
    and checked again, so a Point the dispatcher declines goes back to the scope instead of raising."""
    layer = moe()
    assert api.block(layer, rows()).shape == (8, HIDDEN)
    holder = layer.experts
    *parents, name = path.split(".")
    for parent in parents:
        holder = getattr(holder, parent)
    tensor = getattr(holder, name)
    changed = change(tensor)
    setattr(holder, name, tensor if changed is None else changed)
    op.reason = FallbackReason.OUT_OF_CONTRACT
    assert api.block(layer, rows()) is FallbackReason.OUT_OF_CONTRACT
    assert len(op.asked) == 2 and len(op.calls) == 1


def test_a_first_call_inside_a_capture_is_not_warmed(op, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert api.block(moe(), rows()) is FallbackReason.NOT_WARMED
    assert not op.asked and not op.calls and not op.setups


def test_a_first_call_that_differs_from_vllm_keeps_the_rows_with_vllm(op):
    """The call returns vLLM's out, and the row count is declined from then on; another row count is checked on
    its own."""
    op.out = torch.full((8, HIDDEN), 3.0, dtype=BF16)
    layer = moe()
    out = api.block(layer, rows())
    assert torch.equal(out, torch.ones(8, HIDDEN, dtype=BF16))
    assert api.block(layer, rows()) is FallbackReason.INACCURATE and len(op.calls) == 1
    op.out = None
    assert api.block(layer, rows(16)).shape == (16, HIDDEN)


def test_where_the_layer_reduces_the_experts_output_vllms_path_reduces_it_before_the_unpooler(
    op, monkeypatch
):
    """vLLM 0.35.0's layer under expert parallelism with its stream kept by token at prefill (``defer_reduce``)
    all-reduces the experts' output itself, not its runner: the path the first call is checked against and
    returns where the check fails does too."""
    reduced, unpooled = [], []
    monkeypatch.setattr(
        sys.modules["vllm.distributed"],
        "tensor_model_parallel_all_reduce",
        lambda x: reduced.append(x) or x + 1,
        raising=False,
    )
    op.out = torch.full((8, HIDDEN), 3.0, dtype=BF16)
    layer = moe(defer_reduce=True)
    weight = layer.unpooler.weight

    def unpooler(x):
        unpooled.append(x)
        return torch.ones(x.shape[0], HIDDEN, dtype=BF16), None

    unpooler.weight = weight
    layer.unpooler = unpooler
    api.block(layer, rows())
    # the check's run of vLLM's path, then the one returned: each reduces before its unpooler
    assert len(reduced) == len(unpooled) == 2
    assert all(torch.equal(x, r + 1) for x, r in zip(unpooled, reduced, strict=True))


def _vllm_out(layer, out):
    """``layer``'s own path answers ``out``."""
    weight = layer.unpooler.weight

    def unpooler(x):
        return out, None

    unpooler.weight = weight
    layer.unpooler = unpooler


@pytest.mark.parametrize(
    "ours, served",
    [
        # 19 dB a row: two correct paths on MXFP4 activations
        (
            lambda theirs: theirs + 0.11 * torch.randn(8, HIDDEN, generator=torch.Generator().manual_seed(1)),
            True,
        ),
        # a missing stage: a row of zeros, another row's values; a value that is not finite
        (lambda theirs: torch.cat((torch.zeros(1, HIDDEN), theirs[1:])), False),
        (lambda theirs: theirs.roll(1, 0), False),
        (lambda theirs: torch.cat((torch.full((1, HIDDEN), float("nan")), theirs[1:])), False),
    ],
    ids=["mxfp4-noise", "zero-row", "rolled-rows", "nan"],
)
def test_the_first_call_allows_what_mxfp4_activations_allow(op, ours, served):
    theirs = torch.randn(8, HIDDEN, generator=torch.Generator().manual_seed(0))
    layer = moe()
    _vllm_out(layer, theirs)
    op.out = ours(theirs)
    out = api.block(layer, rows())
    assert out is (op.out if served else theirs)
    assert (api.block(layer, rows()) is FallbackReason.INACCURATE) is not served


@pytest.mark.parametrize(
    "row",
    [
        # squares past float32's range: a doubled row would score inf over inf
        lambda theirs, ours: (theirs[1].mul_(2.0**70), ours[1].copy_(2 * theirs[1])),
        lambda theirs, ours: theirs[1, 0].fill_(float("nan")),
    ],
    ids=["past-float32", "vllms-not-finite"],
)
def test_a_row_the_check_cannot_score_is_no_agreement(op, row):
    """Every other row is vLLM's bit for bit; the one row is wrong past float32's squares, or not finite on vLLM's
    side: the rows stay with vLLM."""
    theirs = torch.randn(8, HIDDEN, generator=torch.Generator().manual_seed(0))
    ours = theirs.clone()
    row(theirs, ours)
    layer = moe()
    _vllm_out(layer, theirs)
    op.out = ours
    assert api.block(layer, rows()) is theirs
    assert api.block(layer, rows()) is FallbackReason.INACCURATE


def test_warm_up_rows_of_zeros_are_checked_on_rows_of_the_checks_own(op):
    """A graph capture's warm-up may hand rows of zeros, which every path maps to zeros: the check runs the op and
    vLLM's path on rows of its own, none of them zeros, and the call returns the op's out for the call's rows."""
    layer = moe()
    zeros = torch.zeros(8, HIDDEN, dtype=BF16)
    out = api.block(layer, zeros)
    assert torch.equal(out, torch.ones(8, HIDDEN, dtype=BF16))
    (first, _), (second, _) = op.calls
    assert first[0] is zeros
    own = second[0]
    assert own.shape == zeros.shape and own.dtype == BF16 and bool(own.any(-1).all())
    # the other operands are the call's, and vLLM's path ran on the same rows
    assert all(a is b for a, b in zip(first[1:], second[1:]))
    assert len(layer.pooled) == 1 and torch.equal(layer.pooled[0], own)
    # checked once
    api.block(layer, zeros)
    assert len(op.calls) == 3 and len(layer.pooled) == 1


@pytest.fixture
def held(op, monkeypatch):
    """A layer whose experts have the next rank's beside them, as Muse Spark's post-load hook leaves them where
    every rank can hold them: this rank is rank 0 of eight that own 32 experts each, in order, every rank's weights
    as this one's."""
    owner = torch.arange(EXPERTS) // LOCAL

    def all_gather(x, dim=0):
        # the ranks' flags of the experts they own; a tensor every rank holds alike
        if x.dtype == torch.int32:
            return torch.cat([(owner == rank).to(torch.int32) for rank in range(TP)])
        return torch.cat([x] * TP, dim)

    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None, all_gather=all_gather)
    monkeypatch.setattr(sys.modules["vllm.distributed"], "get_tp_group", lambda: tp)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, value, group=None: out.__setitem__(slice(None), [value] * len(out)),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (100 << 30, 200 << 30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    config = types.ModuleType("vllm.config")
    config.get_current_vllm_config_or_none = lambda: None
    model = types.ModuleType("vllm.models.muse_spark.amd.model")
    # no token-sharded steps: the attention's route beside this one (the same post-load hook) takes nothing
    model.MuseSparkModel = type("MuseSparkModel", (SimpleNamespace,), {"token_shard_min_tokens": 0})
    monkeypatch.setitem(sys.modules, "vllm.config", config)
    monkeypatch.setitem(sys.modules, "vllm.models.muse_spark.amd.model", model)
    # vLLM's own post-load hook, which the route runs first
    monkeypatch.setattr(muse_spark, "original", {LOADED: lambda causal_lm: None}.get)
    # the block's kernel reads the replicas, on every rank
    monkeypatch.setattr(muse_spark, "expert_replica_ops", lambda: (MUSE_SPARK_MOE_BLOCK.contract_id,))
    monkeypatch.delenv("AKLR_DISABLE", raising=False)
    layer = moe()
    layer.experts.routed_experts.expert_mask[:LOCAL] = 1
    text = model.MuseSparkModel(layers=[SimpleNamespace(feed_forward=layer)], start_layer=0, end_layer=1)
    LOADED(SimpleNamespace(model=text))
    assert muse_spark.expert_replicas(layer.experts.routed_experts.w13_weight) is not None
    return layer


def test_with_the_next_ranks_experts_the_first_call_is_checked_against_each_ranks_own_too(op, held):
    """The kernel shares a step's experts out between the ranks: at a row count's first call it is launched once
    more with the layer's weights alone, each rank computing its own experts, and the two outs agree. A later step
    is one launch, with the replicas."""
    x = rows()
    assert api.block(held, x).shape == (8, HIDDEN)
    assert [replicated(args) for args, _ in op.calls] == [True, False]
    assert held.ran == ["router", "pool", "experts", "unpooler"]
    api.block(held, x)
    assert [replicated(args) for args, _ in op.calls] == [True, False, True]


def test_experts_shared_out_that_differ_from_each_ranks_own_keep_the_rows_with_vllm(op, held):
    """The kernel's out with each rank's own experts is not vLLM's either: the row count is declined."""
    op.alone = torch.full((8, HIDDEN), 3.0, dtype=BF16)
    out = api.block(held, rows())
    assert torch.equal(out, torch.ones(8, HIDDEN, dtype=BF16))
    assert api.block(held, rows()) is FallbackReason.INACCURATE and len(op.calls) == 2


def test_a_kernel_that_is_vllms_without_the_replicas_alone_serves_the_row_count_without_them(
    op, held, caplog
):
    """The kernel's out with the next rank's experts differs from its out with each rank's own, which is vLLM's:
    the first call returns vLLM's out, and no rank hands the kernel the replicas at that row count again. Every
    later step is the kernel's, with the layer's weights alone."""
    op.out, op.alone = torch.full((8, HIDDEN), 3.0, dtype=BF16), torch.ones(8, HIDDEN, dtype=BF16)
    with caplog.at_level(logging.WARNING):
        out = api.block(held, rows())
    assert torch.equal(out, torch.ones(8, HIDDEN, dtype=BF16)) and out is not op.alone
    assert (
        "differs from its out without" in caplog.text and "each rank's own experts from now on" in caplog.text
    )
    assert api.block(held, rows()) is op.alone
    assert [replicated(args) for args, _ in op.calls] == [True, False, False]
    w13 = held.experts.routed_experts.w13_weight
    assert op.calls[-1][0][6].data_ptr() == w13.data_ptr() and op.calls[-1][0][6].shape == w13.shape
    # another row count is checked on its own
    op.out = op.alone = None
    assert api.block(held, rows(16)).shape == (16, HIDDEN)
    assert [replicated(args) for args, _ in op.calls[3:]] == [True, False]


def test_a_rank_whose_first_call_differs_from_vllm_launches_the_replicas_check_as_the_others_do(op, held):
    """The kernel's launches pair up across the ranks by their count: a rank whose out differs from vLLM's launches
    the kernel for the check against the ranks' own experts as the ranks whose out does not."""
    op.out = torch.full((8, HIDDEN), 3.0, dtype=BF16)
    out = api.block(held, rows())
    assert torch.equal(out, torch.ones(8, HIDDEN, dtype=BF16))
    assert [replicated(args) for args, _ in op.calls] == [True, False]


@pytest.fixture
def peers(op, monkeypatch):
    """vLLM's TP group with a CPU group of three ranks, this one rank 0: ``rows`` is what ranks 1 and 2 answer
    when the ranks compare their rows (a function of this rank's answer), the same as this rank's by default; every
    other collective, they answer as this rank."""
    group = object()
    state = SimpleNamespace(rows=lambda mine: mine)

    def all_gather_object(object_list, obj, group=None):
        assert group is not None
        peer = state.rows(obj) if isinstance(obj, tuple) else obj
        object_list[:] = [obj, peer, peer]

    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=group)
    monkeypatch.setattr(sys.modules["vllm.distributed"], "get_tp_group", lambda: tp)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 3)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    return state


@pytest.mark.parametrize(
    "theirs, own",
    [
        (lambda mine: mine, False),
        (lambda mine: (mine[0], b"another rank's rows"), True),
        (lambda mine: (False, b"zeros"), True),
    ],
    ids=["the-same-rows", "other-rows", "zeros"],
)
def test_the_ranks_agree_on_the_rows_the_first_call_is_checked_on(op, peers, theirs, own):
    """Where any rank's rows are not the call's rows on this rank, or are zeros there, every rank checks on rows of
    the check's own, so every rank launches the kernel the same number of times."""
    peers.rows = theirs
    layer, x = moe(), rows()
    api.block(layer, x)
    assert len(op.calls) == (2 if own else 1)
    checked = op.calls[-1][0][0]
    assert (checked is not x) is own and torch.equal(layer.pooled[0], checked)


def test_rows_that_are_not_finite_are_not_checked_on(op, peers):
    """A capture's warm-up rows vLLM's all-reduce did not write can hold the same NaN or Inf on every rank: the
    first call is checked on rows of the check's own, which a correct kernel passes."""
    layer, x = moe(), rows()
    x[0, 0] = float("nan")
    assert api.block(layer, x).shape == (8, HIDDEN)
    assert len(op.calls) == 2 and op.calls[-1][0][0] is not x


def test_a_row_count_first_reached_in_a_capture_is_not_served_unchecked(op, monkeypatch):
    """On a device whose group another row count's eager call set up, a row count first reached inside a capture
    stays with vLLM in that graph: its first call's check runs eagerly, and graph replays never reach it."""
    layer = moe()
    assert api.block(layer, rows(16)).shape == (16, HIDDEN)
    calls = len(op.calls)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert api.block(layer, rows()) is FallbackReason.NOT_WARMED
    assert len(op.calls) == calls and len(op.setups) == 1


def test_a_path_of_vllms_that_answers_zeros_for_rows_that_are_not_proves_nothing(op):
    """A collective that only mimics its work answers zeros: zeros against zeros is no check, and the rows stay
    with vLLM."""
    layer, theirs = moe(), torch.zeros(8, HIDDEN)
    _vllm_out(layer, theirs)
    op.out = torch.zeros(8, HIDDEN)
    assert api.block(layer, rows()) is theirs
    assert api.block(layer, rows()) is FallbackReason.INACCURATE


def test_vllms_all_reduce_reduces_for_the_check(op, monkeypatch):
    """Inside a graph capture's warm-up vLLM's custom all-reduce answers a buffer it did not write in place of the
    sum: its capturing flag is down while the check calls vLLM's path, and up again after it."""
    flag = "_IS_CAPTURING"
    reducer = SimpleNamespace(**{flag: True})
    tp = SimpleNamespace(
        rank_in_group=0,
        world_size=TP,
        cpu_group=None,
        device_communicator=SimpleNamespace(aiter_ar_comm=SimpleNamespace(_impl=reducer), ca_comm=None),
    )
    monkeypatch.setattr(sys.modules["vllm.distributed"], "get_tp_group", lambda: tp)
    layer, flags = moe(), []
    experts = layer.experts

    def watched(hidden_states, router_logits):
        flags.append(vars(reducer)[flag])
        return experts(hidden_states=hidden_states, router_logits=router_logits)

    watched.routed_experts, watched.routed_scaling_factor = (
        experts.routed_experts,
        experts.routed_scaling_factor,
    )
    layer.experts = watched
    api.block(layer, rows())
    assert flags == [False] and vars(reducer)[flag] is True


def test_the_scope_asks_the_block_first(op, monkeypatch):
    """A step the block serves never reaches the scope's own path; a step it declines reaches it untouched. The
    first call of a row count is checked against vLLM's own forward of the layer, the one the scope's route saved."""
    forwards = []

    def vllms_forward(self, hidden_states):
        forwards.append(hidden_states.shape[0])
        return torch.ones(hidden_states.shape[0], HIDDEN, dtype=BF16)

    monkeypatch.setattr(tail_api, "original", lambda route: vllms_forward)
    layer, x = moe(), rows()
    out = SCOPE(layer, x)
    assert out.shape == (8, HIDDEN) and len(op.calls) == 1 and forwards == [8]
    # the first call ran vLLM's path for its check; the second runs the op alone
    layer.ran.clear()
    assert SCOPE(layer, x).shape == (8, HIDDEN) and layer.ran == []
    # declined: the scope goes on as without the block (here: no committed rows of its own either)
    assert SCOPE(layer, rows(20)) is FallbackReason.NO_WORKLOAD
