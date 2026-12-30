# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE tail on vLLM: the scope route on MuseSparkMoE.forward, inside which the finalize's route keeps
its operands and launches nothing and the all-reduce's route hands the buffer on, so that the scope makes the three
one op call; and vLLM's own tail wherever the op does not serve."""

import contextlib
import functools
import gc
import inspect
import itertools
import json
import sys
import types
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import aklr.plugins.vllm as plugin
from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.models.muse_spark.moe_tail import api
from aklr.plugins.vllm.models.muse_spark.moe_tail.contract import MUSE_SPARK_MOE_TAIL

DECLARED = {declared.callee: declared.route for declared in hook.routes()}
FORWARD = DECLARED["vllm.models.muse_spark.amd.model.MuseSparkMoE.forward"]
FINALIZE = DECLARED["vllm.models.muse_spark.amd.muse_moe_runner.MuseSparkTopKWeightAndReduce.apply"]
ALL_REDUCE = DECLARED[
    "vllm.model_executor.layers.fused_moe.runner.moe_runner.tensor_model_parallel_all_reduce"
]

TP, HIDDEN, POOLED, TOPK = 8, 8192, 4096, 8
BF16 = torch.bfloat16
SERIAL = itertools.count(1)
# the op's committed kernels: the first, of 8 and 16 rows, and the row-tile kernel, of the row counts vLLM captures
# a decode step at from 24 to 384 rows (every 8 rows up to 256, every 16 from there). The row-tile kernel has two
# schema files: its first row counts (24 to 128 and 384), and the others
FIRST_ROWS = {8, 16}
TILE_FIRST_ROWS = set(range(24, 129, 8)) | {384}
TILE_ROWS = set(range(24, 257, 8)) | set(range(272, 385, 16))
# the row counts the committed schemas serve, as the routes read them where no fixture stands in for them
COMMITTED_ROWS = api.committed_rows


class Op:
    """The op as the routes see it: its calls, what its dispatcher answers, its out (vLLM's unpooler on the rows of
    ones vLLM's finalize and all-reduce leave in ``vllm_tp``); served by a kernel in a package of its own, or, at
    the row counts of ``packages``, by another kernel's."""

    def __init__(self, reason=None):
        self.calls, self.asked, self.reason, self.out = [], [], reason, None
        self.package = f"tests_muse_spark_moe_tail_kernel_{next(SERIAL)}"
        self.packages: dict[int, str] = {}

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.out is not None:
            return self.out
        up_weight = args[3]
        return F.linear(torch.ones(args[0].shape[0], up_weight.shape[1], dtype=BF16), up_weight)

    def serving(self, *args, **kwargs):
        """The kernel that serves the call (aklr's Python builders' metadata), else the reason."""
        self.asked.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        package = self.packages.get(args[0].shape[0], self.package)
        return SimpleNamespace(misc={"module_name": f"{package}.kernel"})


@pytest.fixture
def vllm_tp(monkeypatch):
    """vLLM's TP group as the routes read it: TP 8, one pipeline stage; no graph is being captured; vLLM's own
    finalize (rows of ones) and all-reduce, which the first call of a row count is checked against, recorded in
    ``calls``; the row counts the routes take as committed held to the first kernel's (8 and 16), whatever schemas
    are committed (``committed`` gives a test the committed ones); no step watch registered; and what the routes
    agreed and set up forgotten after the test."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    tp = SimpleNamespace(rank_in_group=0, world_size=TP, cpu_group=None, stages=1, calls=[])
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: tp
    distributed.get_pp_group = lambda: SimpleNamespace(world_size=tp.stages)
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)

    def vllms(route):
        def finalize(self, output, fused_expert_output, topk_weights, topk_ids, apply_router_weight_on_input):
            tp.calls.append("finalize")
            return output.fill_(1)

        def all_reduce(input_):
            tp.calls.append("all_reduce")
            return input_

        return finalize if route is FINALIZE else all_reduce

    monkeypatch.setattr(api, "original", vllms)
    monkeypatch.setattr(api, "committed_rows", lambda: frozenset(FIRST_ROWS))
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    yield tp
    api.forget()


@pytest.fixture
def committed(monkeypatch, vllm_tp):
    """The routes read the row counts of the op's committed schemas, not ``vllm_tp``'s two."""
    monkeypatch.setattr(api, "committed_rows", COMMITTED_ROWS)


class Hip:
    """What a group's fail-stop watch copies its FAILED word with: the word it reads, and how often it was read."""

    def __init__(self):
        self.failed, self.reads = 0, 0

    def copy_word(self, host, word, stream):
        self.reads += 1
        host[0] = self.failed


def kernel_runtime(monkeypatch, package):
    """The runtime of the kernel in ``package`` as the routes import it: the setups it was asked for and the FAILED
    word's reader of each group it made (``setups``, ``hips``)."""
    runtime = types.ModuleType(f"{package}.runtime")
    runtime.setups, runtime.hips = [], []

    def setup(cpu_group, rank, world, device):
        runtime.setups.append((rank, world, device))
        runtime.hips.append(Hip())
        # a group state as the routes read it: its CPU group, and what the fail-stop's watch copies its word with
        return SimpleNamespace(
            cpu_group=cpu_group, hip=runtime.hips[-1], failed_word=0, peer_table=torch.zeros(1)
        )

    runtime.setup = setup
    # what forget clears of the kernel's runtime
    runtime.GROUPS, runtime.default_group = {}, functools.cache(lambda device_index: None)
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    return runtime


@pytest.fixture
def op(monkeypatch, vllm_tp):
    """The op, and the setups its kernel's runtime was asked for (``setups``)."""
    fake = Op()
    fake.setups = kernel_runtime(monkeypatch, fake.package).setups
    monkeypatch.setattr(api, "muse_spark_moe_tail", fake)
    return fake


class Reducer(SimpleNamespace):
    """vLLM's MuseSparkTopKWeightAndReduce as the finalize's route reads it."""


class Moe(SimpleNamespace):
    """vLLM's MuseSparkMoE as the scope reads it: its experts run vLLM's finalize and all-reduce through the routes,
    as vLLM's hooked functions would (a route's FallbackReason: vLLM's own)."""

    def _router_logits(self, hidden_states):
        self.ran.append("router")
        return torch.zeros(hidden_states.shape[0], 256)

    def _pool(self, hidden_states):
        self.ran.append("pool")
        return torch.zeros(hidden_states.shape[0], POOLED, dtype=BF16)

    def experts_forward(self, hidden_states, router_logits):
        n = hidden_states.shape[0]
        self.ran.append("experts")
        self.routed = torch.randn(n, TOPK, POOLED).to(BF16)
        self.topk_weights, topk_ids = torch.rand(n, TOPK), torch.zeros(n, TOPK, dtype=torch.int32)
        output = torch.empty(n, POOLED, dtype=BF16)
        finalized = FINALIZE(self.reducer, output, self.routed, self.topk_weights, topk_ids, False)
        if isinstance(finalized, FallbackReason):
            self.ran.append("vllm finalize")
            finalized = output
        reduced = ALL_REDUCE(finalized)
        if isinstance(reduced, FallbackReason):
            self.ran.append("vllm all-reduce")
            reduced = finalized.clone()
        return reduced

    def unpool(self, x):
        self.ran.append("vllm unpooler")
        return torch.ones(x.shape[0], HIDDEN), None


def moe(hidden=HIDDEN):
    """A layer's MoE with MXFP4 experts under expert parallelism; ``hidden`` the rows of its unpooler's weight (the
    routes leave the widths to the op, and a narrow one keeps a step of many rows short)."""
    norm = SimpleNamespace(
        weight=torch.randn(POOLED).to(BF16),
        has_weight=True,
        applies_weight_before_norm=True,
        variance_epsilon=1e-8,
        fused_gain_center=1.0,
    )
    layer = Moe(
        ran=[],
        is_sequence_parallel=False,
        _experts_take_expanded_input=True,
        reducer=Reducer(pre_norm_all_reduce=False, fused_norm=norm, take_route_output=None),
    )
    layer.unpooler = _Unpooler(layer, torch.randn(hidden, POOLED).to(BF16))
    layer.experts = _Experts(layer)
    return layer


class _Experts:
    """The MoE's experts module: callable as vLLM's, with the runner's routed scaling factor."""

    routed_scaling_factor = 1.0

    def __init__(self, layer):
        self.layer = layer

    def __call__(self, hidden_states, router_logits):
        return self.layer.experts_forward(hidden_states, router_logits)


class _Unpooler:
    """The MoE's unpooler: its weight, and vLLM's call of it."""

    def __init__(self, layer, weight):
        self.layer, self.weight = layer, weight

    def __call__(self, x):
        return self.layer.unpool(x)


def test_the_routes_take_vllms_parameters():
    # vLLM 0.36.0's MuseSparkMoE.forward takes the pre-FFN norm's FP8 rows and scales (fp8_act)
    assert list(inspect.signature(FORWARD).parameters) == ["self", "hidden_states", "shard", "fp8_act"]
    assert list(inspect.signature(FINALIZE).parameters) == [
        "self",
        "output",
        "fused_expert_output",
        "topk_weights",
        "topk_ids",
        "apply_router_weight_on_input",
    ]
    assert list(inspect.signature(ALL_REDUCE).parameters) == ["input_"]


def test_a_served_step_is_one_op_call_on_vllms_operands(op):
    """vLLM's router, pooler and experts run as they are; neither its finalize, its all-reduce nor its unpooler does
    once the first call's check has passed; the op gets vLLM's own tensors, the group is set up once over vLLM's TP
    group and its fail-stop watched after every step."""
    layer = moe()
    x = torch.zeros(8, HIDDEN, dtype=BF16)
    FORWARD(layer, x)  # the row count's first call: checked against vLLM's tail
    layer.ran.clear()
    out = FORWARD(layer, x)
    assert out.shape == (8, HIDDEN) and layer.ran == ["router", "pool", "experts"]
    args, kwargs = op.calls[-1]
    assert args[0].data_ptr() == layer.routed.data_ptr() and args[1] is layer.topk_weights
    assert args[2] is layer.reducer.fused_norm.weight and args[3] is layer.unpooler.weight
    assert kwargs == {"tp_size": TP, "eps": layer.reducer.fused_norm.variance_epsilon, "gain_center": 1.0}
    assert len(op.setups) == 1 and plugin.AFTER_STEP == [ranks.after_step]


def served_front(layer, n, monkeypatch):
    """A front op that serves steps of ``n`` rows of ``layer``: what its routing was entered for and whether vLLM's
    experts got its rows and its stand-in for the logits (``seen``)."""
    seen = []

    class Front:
        pooled, router_logits = torch.zeros(n, POOLED, dtype=BF16), torch.zeros(n, 256)

        def routing(self):
            seen.append("routing")
            return contextlib.nullcontext()

    experts_forward = layer.experts_forward

    def with_front(hidden_states, router_logits):
        seen.append((hidden_states is Front.pooled, router_logits is Front.router_logits))
        return experts_forward(hidden_states, router_logits)

    layer.experts_forward = with_front
    monkeypatch.setattr(api.moe_front, "front", lambda moe, hidden_states: Front())
    monkeypatch.setattr(api.moe_front, "committed_rows", lambda: frozenset({n}))
    return seen


def test_where_the_front_op_serves_the_step_its_routes_reach_vllms_experts(op, monkeypatch):
    """The scope runs vLLM's experts on the front's rows and its stand-in for the logits, inside the front's
    routing; vLLM's router and pooler do not run."""
    layer = moe()
    seen = served_front(layer, 8, monkeypatch)
    out = FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))
    assert out.shape == (8, HIDDEN) and seen == ["routing", (True, True)]
    assert "router" not in layer.ran and "pool" not in layer.ran


def test_a_step_only_the_front_op_serves_hands_its_experts_to_vllms_tail(op, monkeypatch):
    """A row count the front serves and the tail's schemas do not: vLLM's experts run on the front's rows and
    stand-in, then vLLM's finalize, all-reduce and unpooler; the tail op is not asked."""
    layer = moe()
    seen = served_front(layer, 24, monkeypatch)
    out = FORWARD(layer, torch.zeros(24, HIDDEN, dtype=BF16))
    assert out.shape == (24, HIDDEN) and seen == ["routing", (True, True)] and op.asked == []
    assert layer.ran == ["experts", "vllm finalize", "vllm all-reduce", "vllm unpooler"]


def test_a_step_only_the_front_op_serves_runs_vllms_tail(op, monkeypatch):
    """A row count the front's schemas serve and the tail's do not: no context is opened, vLLM's finalize,
    all-reduce and unpooler run."""
    layer = moe()
    monkeypatch.setattr(api.moe_front, "front", lambda moe, hidden_states: FallbackReason.NOT_QUALIFIED)
    monkeypatch.setattr(api.moe_front, "committed_rows", lambda: frozenset({24}))
    out = FORWARD(layer, torch.zeros(24, HIDDEN, dtype=BF16))
    assert out.shape == (24, HIDDEN) and op.asked == []
    assert layer.ran == ["router", "pool", "experts", "vllm finalize", "vllm all-reduce", "vllm unpooler"]


def test_the_first_call_of_a_row_count_is_checked_against_vllms_tail(op, vllm_tp, monkeypatch):
    """Against vLLM's finalize, its all-reduce and its unpooler as vLLM's own method runs it (F.linear on the
    weight), not through the unpooler module, whose call another route answers with another kernel."""
    compared = []
    agrees = ranks.agrees
    monkeypatch.setattr(ranks, "agrees", lambda ours, theirs: compared.append(theirs) or agrees(ours, theirs))
    layer = moe()
    x = torch.zeros(16, HIDDEN, dtype=BF16)
    FORWARD(layer, x)
    assert vllm_tp.calls == ["finalize", "all_reduce"] and "vllm unpooler" not in layer.ran
    vllms = F.linear(torch.ones(16, POOLED, dtype=BF16), layer.unpooler.weight)
    assert len(compared) == 1 and torch.equal(compared[0], vllms)
    FORWARD(layer, x)
    assert vllm_tp.calls == ["finalize", "all_reduce"] and len(op.calls) == 2


def test_a_row_count_whose_check_fails_stays_with_vllm(op, vllm_tp, monkeypatch):
    """Where the kernel's out differs from vLLM's on some rank, the call returns vLLM's and later steps of the row
    count run vLLM's tail whole."""
    layer = moe()
    x = torch.zeros(8, HIDDEN, dtype=BF16)
    monkeypatch.setattr(ranks, "agrees", lambda ours, theirs: False)
    out = FORWARD(layer, x)
    assert torch.equal(out, F.linear(torch.ones(8, POOLED, dtype=BF16), layer.unpooler.weight))
    layer.ran.clear()
    FORWARD(layer, x)
    assert layer.ran == ["router", "pool", "experts", "vllm finalize", "vllm all-reduce", "vllm unpooler"]
    assert len(op.calls) == 1


def test_another_point_of_a_row_count_is_asked_and_checked_anew(op, vllm_tp, monkeypatch):
    """The dispatcher's verdict and the first call's check hold for the call's Point, not its row count: a call of
    another width at the same rows (here the unpooler's) is asked again and checked again, though the first Point's
    check failed."""
    x = torch.zeros(8, HIDDEN, dtype=BF16)
    monkeypatch.setattr(ranks, "agrees", lambda ours, theirs: False)
    FORWARD(moe(), x)
    other = moe()
    other.unpooler.weight = torch.randn(HIDDEN // 2, POOLED).to(BF16)
    FORWARD(other, x)
    assert len(op.asked) == 2 and len(op.calls) == 2
    assert vllm_tp.calls == ["finalize", "all_reduce"] * 2


@pytest.mark.parametrize("n", [1, 20, 300, 8192])
def test_other_row_counts_go_back_to_vllm_before_anything_runs(op, n):
    layer = moe()
    assert FORWARD(layer, torch.zeros(n, HIDDEN, dtype=BF16)) is FallbackReason.NO_WORKLOAD
    assert layer.ran == [] and op.asked == []


def test_the_committed_schemas_serve_8_16_and_vllms_capture_sizes_from_24_to_384_rows():
    assert COMMITTED_ROWS() >= FIRST_ROWS | TILE_ROWS


@pytest.mark.parametrize("n", [8, 16, 24, 128, 136, 256, 272, 368, 384])
def test_a_step_of_a_committed_row_count_is_served(op, vllm_tp, committed, n):
    """At the row counts of both committed kernels: the first call is checked against vLLM's tail, the next is one
    op call on the step's rows and nothing of vLLM's tail."""
    layer = moe(hidden=64)
    x = torch.zeros(n, HIDDEN, dtype=BF16)
    FORWARD(layer, x)
    assert vllm_tp.calls == ["finalize", "all_reduce"] and len(op.calls) == 1
    layer.ran.clear()
    out = FORWARD(layer, x)
    assert out.shape == (n, 64) and layer.ran == ["router", "pool", "experts"]
    assert vllm_tp.calls == ["finalize", "all_reduce"] and len(op.calls) == 2
    assert op.calls[-1][0][0].shape == (n, TOPK, POOLED) and len(op.setups) == 1


@pytest.mark.parametrize("n", [1, 7, 9, 15, 17, 23, 25, 129, 257, 264, 280, 376, 383, 385, 392, 400])
def test_a_row_count_beside_the_committed_ones_goes_back_to_vllm_before_anything_runs(op, committed, n):
    """One row either side of the committed ones, and the multiples of 8 vLLM captures no decode step at (264 to
    376, every other one) or the schemas do not declare (392 on)."""
    layer = moe()
    assert FORWARD(layer, torch.zeros(n, HIDDEN, dtype=BF16)) is FallbackReason.NO_WORKLOAD
    assert layer.ran == [] and op.asked == []


def test_each_kernel_of_the_op_has_a_group_and_a_watch_of_its_own(op, committed, monkeypatch):
    """Steps of 8 rows and of 24 rows are served by two kernels, each with its own peer memory: each one's runtime
    sets its group up, once, and after a step both groups' FAILED words are read; one that is set stops the step."""
    tiles = kernel_runtime(monkeypatch, "tests_muse_spark_moe_tail_tile_kernel")
    op.packages = dict.fromkeys(TILE_ROWS, "tests_muse_spark_moe_tail_tile_kernel")
    first = sys.modules[f"{op.package}.runtime"]
    layer = moe(hidden=64)
    for n in (8, 24, 8, 24, 16, 384):
        FORWARD(layer, torch.zeros(n, HIDDEN, dtype=BF16))
    assert len(first.setups) == 1 and len(tiles.setups) == 1 and plugin.AFTER_STEP == [ranks.after_step]
    ranks.after_step()()
    assert [hip.reads for hip in first.hips + tiles.hips] == [1, 1]
    tiles.hips[0].failed = 1
    with pytest.raises(RuntimeError, match="a TP rank gave up an in-kernel wait"):
        ranks.after_step()()


class Fp8PtpcOnlineLinearMethod:
    """vLLM 0.36.0's online fp8_per_channel method of a linear layer: its weight is FP8, not the bf16 matrix."""


@pytest.mark.parametrize(
    "case",
    ["sequence_parallel", "bf16_experts", "scaled", "no_unpooler", "lora", "fp8_pooler", "fp8_unpooler"],
)
def test_what_no_contract_states_goes_back_to_vllm_before_anything_runs(op, case):
    layer = moe()
    if case == "fp8_pooler":
        layer.pooler = SimpleNamespace(quant_method=Fp8PtpcOnlineLinearMethod())
    elif case == "fp8_unpooler":
        layer.unpooler.quant_method = Fp8PtpcOnlineLinearMethod()
    elif case == "lora":
        layer.unpooler.base_layer = SimpleNamespace(weight=layer.unpooler.weight)
    elif case == "sequence_parallel":
        layer.is_sequence_parallel = True
    elif case == "bf16_experts":
        vars(layer).update(_experts_take_expanded_input=False)
    elif case == "scaled":
        layer.experts.routed_scaling_factor = 2.5
    else:
        layer.unpooler = None
    assert FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16)) is FallbackReason.OUT_OF_CONTRACT
    assert layer.ran == [] and op.asked == []


def test_rows_the_pre_ffn_norm_quantized_go_back_to_vllm_before_anything_runs(op):
    """vLLM 0.36.0 hands an FP8 pooler the pre-FFN norm's per-token FP8 rows and scales (``fp8_act``)."""
    layer = moe()
    x = torch.zeros(8, HIDDEN, dtype=BF16)
    fp8_act = (x.to(torch.float8_e4m3fn), torch.ones(8))
    assert FORWARD(layer, x, None, fp8_act) is FallbackReason.OUT_OF_CONTRACT
    assert layer.ran == [] and op.asked == []


def test_a_token_sharded_step_goes_back_to_vllm_before_anything_runs(op):
    """vLLM 0.35.0 hands the MoE a shard of the step's rows (``shard``) where it keeps the stream by token: its
    rows are this rank's alone, which the op does not state."""
    layer = moe()
    shard = SimpleNamespace(num_tokens=64)
    assert FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16), shard) is FallbackReason.OUT_OF_CONTRACT
    assert layer.ran == [] and op.asked == []


def layer_reduced(monkeypatch):
    """A MoE whose runner leaves the experts' output unreduced and whose layer all-reduces it (vLLM 0.35.0's
    ``defer_reduce``, under expert parallelism with the stream kept by token at prefill), and the layer's
    all-reduces (``reduced``)."""
    reduced = []
    distributed = sys.modules["vllm.distributed"]
    monkeypatch.setattr(
        distributed,
        "tensor_model_parallel_all_reduce",
        lambda x: reduced.append(x) or x.clone(),
        raising=False,
    )
    layer = moe()
    layer.defer_reduce = True

    def experts_forward(hidden_states, router_logits):
        n = hidden_states.shape[0]
        layer.ran.append("experts")
        layer.routed = torch.randn(n, TOPK, POOLED).to(BF16)
        layer.topk_weights, topk_ids = torch.rand(n, TOPK), torch.zeros(n, TOPK, dtype=torch.int32)
        output = torch.empty(n, POOLED, dtype=BF16)
        finalized = FINALIZE(layer.reducer, output, layer.routed, layer.topk_weights, topk_ids, False)
        if isinstance(finalized, FallbackReason):
            layer.ran.append("vllm finalize")
            finalized = output
        return finalized  # no final reduce in the runner

    layer.experts_forward = experts_forward
    return layer, reduced


def test_a_moe_whose_layer_reduces_the_experts_output_is_served(op, monkeypatch):
    """The op's reduce stands for the layer's all-reduce, which does not run."""
    layer, reduced = layer_reduced(monkeypatch)
    x = torch.zeros(8, HIDDEN, dtype=BF16)
    FORWARD(layer, x)  # the row count's first call, checked against vLLM's tail
    layer.ran.clear()
    out = FORWARD(layer, x)
    assert out.shape == (8, HIDDEN) and layer.ran == ["router", "pool", "experts"]
    assert len(op.calls) == 2 and reduced == []


def test_where_the_op_declines_a_moe_whose_layer_reduces_runs_that_reduce_before_vllms_unpooler(
    monkeypatch, vllm_tp
):
    monkeypatch.setattr(api, "muse_spark_moe_tail", Op(FallbackReason.NOT_QUALIFIED))
    layer, reduced = layer_reduced(monkeypatch)
    FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))
    assert layer.ran == ["router", "pool", "experts", "vllm finalize", "vllm unpooler"] and len(reduced) == 1


def decode_layer(experts_route=True):
    """A layer's MoE whose steps vLLM 0.35.0 would run on its decode MoE kernels; ``experts_route``: an experts'
    route (muse_spark_moe's) parks its output for the finalize at every step, as it does where it serves."""
    layer = moe()
    layer.decode_moe = SimpleNamespace(kernels=lambda moe, num_tokens: object())
    if experts_route:
        experts, forward = SimpleNamespace(), layer.experts_forward

        def take():
            return vars(experts).pop("_route_output", None)

        def experts_forward(hidden_states, router_logits):
            vars(experts)["_route_output"] = torch.randn(hidden_states.shape[0], TOPK, POOLED).to(BF16)
            return forward(hidden_states, router_logits)

        take.__self__ = experts
        layer.reducer.take_route_output, layer.experts_forward = take, experts_forward
    return layer


def test_a_step_vllms_decode_kernels_would_take_is_the_scopes_once_the_op_served_it_eagerly(op, monkeypatch):
    """vLLM 0.35.0 runs a decode-size step on kernels of its own in place of the experts a route a row, which the
    scope's path calls. The scope takes the layer's step from its first eager call, which the op serves, and in a
    graph capture after it."""
    layer, x = decode_layer(), torch.zeros(8, HIDDEN, dtype=BF16)
    assert FORWARD(layer, x).shape == (8, HIDDEN)
    layer.ran.clear()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert FORWARD(layer, x).shape == (8, HIDDEN) and layer.ran == ["router", "pool", "experts"]
    assert len(op.calls) == 2


def test_a_step_vllms_decode_kernels_take_first_reached_in_a_capture_is_vllms(op, monkeypatch):
    """No eager step has tried the op on the layer's rows: the graph keeps vLLM's forward, its decode kernels
    included."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layer = decode_layer()
    assert FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16)) is FallbackReason.OUT_OF_CONTRACT
    assert layer.ran == [] and op.asked == []


def test_a_step_vllms_decode_kernels_take_is_vllms_once_the_op_declined_it(vllm_tp, monkeypatch):
    """The first eager step tries the op, on vLLM's experts a route a row and its own tail; the layer's later
    steps of the row count are vLLM's forward, eagerly and in a capture, while another layer's are tried anew."""
    declining = Op(FallbackReason.NOT_QUALIFIED)
    monkeypatch.setattr(api, "muse_spark_moe_tail", declining)
    layer, x = decode_layer(), torch.zeros(8, HIDDEN, dtype=BF16)
    assert FORWARD(layer, x).shape == (8, HIDDEN)
    assert layer.ran == ["router", "pool", "experts", "vllm finalize", "vllm all-reduce", "vllm unpooler"]
    layer.ran.clear()
    assert FORWARD(layer, x) is FallbackReason.OUT_OF_CONTRACT and layer.ran == []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert FORWARD(layer, x) is FallbackReason.OUT_OF_CONTRACT and layer.ran == []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    other = decode_layer()
    assert FORWARD(other, x).shape == (8, HIDDEN) and other.ran[:3] == ["router", "pool", "experts"]


def test_a_step_vllms_decode_kernels_take_is_vllms_once_vllms_experts_ran_it(op):
    """vLLM's experts a route a row under the tail op are no trade for vLLM's decode kernels: where no experts'
    route parked its output at the first eager step, which the tail op serves all the same, the layer's later steps
    of the row count are vLLM's forward."""
    layer, x = decode_layer(experts_route=False), torch.zeros(8, HIDDEN, dtype=BF16)
    assert FORWARD(layer, x).shape == (8, HIDDEN) and layer.ran == ["router", "pool", "experts"]
    assert len(op.calls) == 1
    layer.ran.clear()
    assert FORWARD(layer, x) is FallbackReason.OUT_OF_CONTRACT and layer.ran == []
    assert len(op.calls) == 1


def test_a_step_vllms_decode_kernels_take_is_vllms_once_its_check_failed(op, monkeypatch):
    """Where the op's out of the first eager call differs from vLLM's tail on some rank, the layer's later steps
    of the row count are vLLM's forward."""
    layer, x = decode_layer(), torch.zeros(8, HIDDEN, dtype=BF16)
    monkeypatch.setattr(ranks, "agrees", lambda ours, theirs: False)
    out = FORWARD(layer, x)
    assert torch.equal(out, F.linear(torch.ones(8, POOLED, dtype=BF16), layer.unpooler.weight))
    layer.ran.clear()
    assert FORWARD(layer, x) is FallbackReason.OUT_OF_CONTRACT and layer.ran == []
    assert len(op.calls) == 1


def test_a_row_count_only_the_front_op_has_is_vllms_where_its_decode_kernels_take_it(op, monkeypatch):
    """The scope's path without the tail op would trade vLLM's decode kernels for the experts a route a row."""
    monkeypatch.setattr(api.moe_front, "committed_rows", lambda: frozenset({8, 24}))
    layer = decode_layer()
    assert FORWARD(layer, torch.zeros(24, HIDDEN, dtype=BF16)) is FallbackReason.OUT_OF_CONTRACT
    assert layer.ran == [] and op.asked == []


def test_a_step_vllms_decode_moe_kernels_do_not_take_is_the_routes(op):
    layer = moe()
    layer.decode_moe = SimpleNamespace(kernels=lambda moe, num_tokens: None)
    FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))
    assert layer.ran[:3] == ["router", "pool", "experts"]


def test_pipeline_stages_go_back_to_vllm(vllm_tp, op):
    vllm_tp.stages = 2
    layer = moe()
    assert FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16)) is FallbackReason.OUT_OF_CONTRACT
    assert layer.ran == []


@pytest.mark.parametrize("case", ["reduced_before_the_norm", "masked_routes", "weight_after_the_norm"])
def test_a_finalize_the_op_does_not_state_runs_vllms_tail_whole(op, case):
    """Decided where the finalize is called: vLLM's finalize, all-reduce and unpooler then run in the scope."""
    layer = moe()
    if case == "reduced_before_the_norm":
        layer.reducer.pre_norm_all_reduce = True
    elif case == "masked_routes":
        layer.reducer.take_route_expert_map = lambda: None
    else:
        layer.reducer.fused_norm.applies_weight_before_norm = False
    out = FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))
    assert out.shape == (8, HIDDEN)
    assert layer.ran == ["router", "pool", "experts", "vllm finalize", "vllm all-reduce", "vllm unpooler"]
    assert op.calls == [] and op.setups == []


class Handoff:
    """vLLM's experts as the reducer reaches them for the expert map they parked with their routes (vLLM 0.35.0
    hands every reducer the experts' own taker of it, whether a map was parked or not)."""

    def __init__(self, expert_map):
        vars(self)["_route_expert_map"] = expert_map

    def take_route_expert_map(self):
        return vars(self).pop("_route_expert_map", None)


@pytest.mark.parametrize("parked", [None, torch.zeros(4, dtype=torch.int32)], ids=["no_map", "a_map"])
def test_routes_the_experts_parked_an_expert_map_with_run_vllms_tail_whole(op, parked):
    """Where the experts parked a map with their routes, vLLM's finalize masks the routes the rank did not write;
    where they parked none, the routes are the experts' as written and the step is served."""
    layer = moe()
    layer.reducer.take_route_expert_map = Handoff(parked).take_route_expert_map
    FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))
    if parked is None:
        assert layer.ran == ["router", "pool", "experts"] and len(op.calls) == 1
    else:
        assert layer.ran[-3:] == ["vllm finalize", "vllm all-reduce", "vllm unpooler"] and op.calls == []


def test_a_step_the_dispatcher_declines_runs_vllms_tail_whole(monkeypatch, vllm_tp):
    declining = Op(FallbackReason.NOT_QUALIFIED)
    monkeypatch.setattr(api, "muse_spark_moe_tail", declining)
    layer = moe()
    FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))
    assert layer.ran[-3:] == ["vllm finalize", "vllm all-reduce", "vllm unpooler"]
    assert declining.calls == [] and len(declining.asked) == 1


def test_a_step_first_reached_in_a_capture_runs_vllms_tail(op, monkeypatch):
    """The peer memory is set up outside a capture: a row count never run eagerly stays with vLLM in that graph."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layer = moe()
    layer.unpooler.weight = layer.unpooler.weight.to("meta")  # a device no group was set up on
    layer.reducer.fused_norm.weight = layer.reducer.fused_norm.weight.to("meta")

    def experts_forward(hidden_states, router_logits):
        output = torch.empty(8, POOLED, dtype=BF16, device="meta")
        routed = torch.empty(8, TOPK, POOLED, dtype=BF16, device="meta")
        weights, ids = (
            torch.empty(8, TOPK, device="meta"),
            torch.empty(8, TOPK, dtype=torch.int32, device="meta"),
        )
        layer.ran.append(FINALIZE(layer.reducer, output, routed, weights, ids, False))
        return output

    layer.experts = experts_forward
    layer.experts.routed_scaling_factor = 1.0
    FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))
    assert FallbackReason.NOT_WARMED in layer.ran and op.calls == []


def test_a_row_count_first_reached_in_a_capture_is_not_served_unchecked(op, monkeypatch):
    """On a device whose group another row count's eager call set up, a row count first reached inside a capture
    stays with vLLM in that graph: its first call's check runs eagerly, and graph replays never reach it."""
    layer = moe()
    FORWARD(layer, torch.zeros(16, HIDDEN, dtype=BF16))
    calls = len(op.calls)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layer.ran.clear()
    FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))
    assert layer.ran[-3:] == ["vllm finalize", "vllm all-reduce", "vllm unpooler"]
    assert len(op.calls) == calls and len(op.setups) == 1


def test_another_kernels_group_is_not_set_up_inside_a_capture(op, monkeypatch):
    """A second kernel of the op, first reached inside a capture on a device another kernel's group serves: its
    peer memory is not set up there, the step stays with vLLM in that graph."""
    layer = moe()
    x = torch.zeros(8, HIDDEN, dtype=BF16)
    FORWARD(layer, x)
    other = Op()
    monkeypatch.setattr(api, "muse_spark_moe_tail", other)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layer.ran.clear()
    FORWARD(layer, x)
    assert layer.ran[-3:] == ["vllm finalize", "vllm all-reduce", "vllm unpooler"]
    assert len(other.asked) == 1 and other.calls == [] and len(op.setups) == 1


def test_a_deferred_finalize_vllm_does_not_reduce_raises(op):
    """The scope's op call replaces vLLM's all-reduce of the buffer the finalize handed back unwritten: a MoE that
    does not pass that buffer through its all-reduce would return it unwritten."""
    layer = moe()

    def experts_forward(hidden_states, router_logits):
        n = hidden_states.shape[0]
        routed = torch.randn(n, TOPK, POOLED).to(BF16)
        ids = torch.zeros(n, TOPK, dtype=torch.int32)
        return FINALIZE(
            layer.reducer, torch.empty(n, POOLED, dtype=BF16), routed, torch.rand(n, TOPK), ids, False
        )

    layer.experts_forward = experts_forward
    with pytest.raises(
        RuntimeError, match="did not hand the deferred finalize's buffer through its all-reduce"
    ):
        FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))


def test_a_rank_whose_dispatcher_declines_an_agreed_step_raises(op, monkeypatch):
    """Every rank's dispatcher agreed to serve and the other ranks have launched: this rank cannot run vLLM's
    tail alone."""
    monkeypatch.setattr(op, "out", FallbackReason.NOT_QUALIFIED)
    with pytest.raises(RuntimeError, match="declines"):
        FORWARD(moe(), torch.zeros(8, HIDDEN, dtype=BF16))


def test_a_group_the_ranks_could_not_set_up_keeps_every_step_with_vllm(op, monkeypatch):
    asked = []
    failing = types.ModuleType(f"{op.package}.runtime")
    failing.setup = lambda *args: asked.append(args)  # None: the ranks agreed it cannot be set up
    monkeypatch.setitem(sys.modules, failing.__name__, failing)
    layer = moe()
    for n in (8, 16):
        FORWARD(layer, torch.zeros(n, HIDDEN, dtype=BF16))
        assert layer.ran[-1] == "vllm unpooler"
    assert op.calls == [] and len(asked) == 1 and plugin.AFTER_STEP == []


def test_outside_the_scope_the_inner_routes_are_vllms(op):
    """Any other model's finalize and all-reduce, and an unserved step's: back to vLLM untouched."""
    layer = moe()
    output = torch.empty(8, POOLED, dtype=BF16)
    ids = torch.zeros(8, TOPK, dtype=torch.int32)
    finalized = FINALIZE(
        layer.reducer, output, torch.zeros(8, TOPK, POOLED), torch.zeros(8, TOPK), ids, False
    )
    assert finalized is FallbackReason.OUT_OF_CONTRACT
    assert ALL_REDUCE(output) is FallbackReason.OUT_OF_CONTRACT


def test_an_output_parked_by_the_experts_route_is_the_ops(op):
    """The experts' route hands its output to the finalize through vLLM's park: the op takes that one, and it is
    taken, as vLLM's finalize would."""
    layer = moe()
    parked = torch.randn(8, TOPK, POOLED).to(BF16)
    experts = SimpleNamespace(_route_output=parked)

    def take():
        return vars(experts).pop("_route_output", None)

    take.__self__ = experts
    layer.reducer.take_route_output = take
    FORWARD(layer, torch.zeros(8, HIDDEN, dtype=BF16))
    assert op.calls[0][0][0].data_ptr() == parked.data_ptr() and "_route_output" not in vars(experts)


def test_the_handed_over_operands_are_a_point_of_the_contract(op):
    """The contract's own key reads the routes' call as a Point of the committed schema's (no device check on the
    CPU)."""
    FORWARD(moe(), torch.zeros(8, HIDDEN, dtype=BF16))
    ((args, kwargs), *_) = op.calls
    codec = FastKeyCodec.from_contract(MUSE_SPARK_MOE_TAIL)
    call = dict(zip(("routed", "topk_weights", "norm_weight", "up_weight"), args, strict=True)) | kwargs
    call |= {"out_dtype": None, "out": None}
    assert FastKeyFnGenerator(codec, None).generate()(call) is not None


def committed_schema(rows):
    """The op's committed schema file that declares ``rows`` rows, as json."""
    for path in committed_schema_paths(op_dir(MUSE_SPARK_MOE_TAIL.op_package)):
        schema = json.loads(path.read_text(encoding="utf-8"))
        if any(w["axes"]["n_tokens"] == rows for w in schema["workloads"]):
            return schema
    raise AssertionError(f"no committed schema of the op declares {rows} rows")


def committed_kernel(rows, name):
    """The sources of the committed kernel whose schema declares ``rows`` rows, as modules (``name``'s) of a package
    of their own: ``layout`` (integer arithmetic only) and ``runtime`` (the group's state; no GPU until ``setup``)
    run on the CPU. Returns (the row counts the schema declares, the package's name)."""
    schema = committed_schema(rows)
    sources = {source["path"]: source["content"] for source in schema["kernel"]["sources"]}
    package = f"tests_muse_spark_moe_tail_committed_{rows}"
    for part in name:
        module = types.ModuleType(f"{package}.{part}")
        exec(sources[f"{part}.py"], module.__dict__)  # noqa: S102
        sys.modules[module.__name__] = module
    return sorted(w["axes"]["n_tokens"] for w in schema["workloads"]), package


@pytest.fixture
def committed_modules():
    """``committed_kernel``, its modules dropped after the test."""
    yield committed_kernel
    for name in [name for name in sys.modules if name.startswith("tests_muse_spark_moe_tail_committed_")]:
        del sys.modules[name]


def test_the_row_tile_kernel_takes_every_element_of_its_rows_once(committed_modules):
    """Its finalize takes every row once and a workgroup at most two; its reduce covers every (row, hidden octet) of
    the rank's columns once; its copy every output octet once."""
    rows, package = committed_modules(384, ["layout"])
    layout = sys.modules[f"{package}.layout"]
    others = committed_schema(136)
    more = {w["axes"]["n_tokens"] for w in others["workloads"]}
    assert set(rows) == TILE_FIRST_ROWS and set(rows) | more == TILE_ROWS
    # one kernel in both files
    assert others["kernel"] == committed_schema(384)["kernel"]
    # every row count of the first file; of the second its ends and either side of the step from 8 rows to 16
    for n in [*rows, 136, 256, 272, 368]:
        finalized = [b + layout.GRID * i for b in range(layout.GRID) for i in range(layout.row_turns(b, n))]
        assert sorted(finalized) == list(range(n))
        assert max(layout.row_turns(b, n) for b in range(layout.GRID)) <= 2
        cells = set()
        for b in range(layout.GRID):
            g, s, q = layout.role(b)
            for tid in range(layout.MAX_TURNS * layout.R_ITEMS):
                turn, r, o = layout.reduce_item(s, tid)
                t = layout.TILE * (q + layout.GROW * turn) + r
                if turn < layout.tile_turns(q, n) and t < n:
                    assert (t, g, o) not in cells
                    cells.add((t, g, o))
        assert len(cells) == n * layout.HS // 8
        total, per, _ = layout.out_items(0, 0, n)
        copied = {
            b * per + tid + layout.THREADS * k
            for b in range(layout.GRID)
            for tid in range(layout.THREADS)
            for k in range(-(-per // layout.THREADS))
            if tid + layout.THREADS * k < per and b * per + tid + layout.THREADS * k < total
        }
        assert copied == set(range(n * layout.HIDDEN // 8))


class Gpu:
    """The HIP calls a kernel's ``runtime.setup`` makes for one rank alone, without a GPU: the CUs a launch can run
    on, and the peer buffers it allocated."""

    def __init__(self, units):
        self.units, self.allocated = units, []

    def compute_units(self, device):
        return self.units

    def alloc_uncached(self, nbytes, *fill):
        self.allocated.append(nbytes)
        return 4096 * len(self.allocated)


@pytest.mark.parametrize("rows", [8, 384], ids=["the first kernel", "the row-tile kernel"])
def test_a_forgotten_group_of_a_committed_kernel_is_freed(committed_modules, rows):
    """After ``ranks.forget`` nothing of the kernel's runtime keeps the group (its scratch, counters and health words
    are the device's memory), though a build's first launch was followed by the runtime's barrier."""
    _, package = committed_modules(rows, ["runtime"])
    runtime = sys.modules[f"{package}.runtime"]
    device = torch.device("cpu")
    group = runtime.setup(None, 0, 1, device, hip=Gpu(runtime.GRID))
    assert runtime.GROUPS[device] is group
    runtime.every_rank_compiled(group, "a build")
    groups, group = {(device, package): group}, weakref.ref(group)
    ranks.forget(groups)
    gc.collect()
    assert runtime.GROUPS == {} and group() is None


def test_the_row_tile_kernel_is_off_where_a_launch_gets_fewer_cus_than_its_workgroups(
    committed_modules, monkeypatch
):
    """Its workgroups wait on each other, so all of them must be resident at once, one a CU: its setup declines a
    smaller GPU and a process whose ROC_GLOBAL_CU_MASK leaves its queues fewer CUs, before it allocates anything."""
    _, package = committed_modules(384, ["runtime"])
    runtime = sys.modules[f"{package}.runtime"]
    grid, device = runtime.GRID, torch.device("cpu")
    whole = "f" * (grid // 4)
    assert runtime.usable_units(grid, None) == grid and runtime.usable_units(grid, "") == grid
    assert runtime.usable_units(grid, whole) == grid and runtime.usable_units(grid, "0x" + whole) == grid
    assert (
        runtime.usable_units(grid, "7" + whole[1:]) == grid - 1 and runtime.usable_units(grid, "0xFFFF") == 16
    )
    # a bit past the GPU's CUs is no CU, and a mask that is not hex leaves none to count on
    assert runtime.usable_units(grid, "f" + whole[:-1] + "0") == grid - 4
    assert runtime.usable_units(grid, "all") == 0
    small = Gpu(grid - 1)
    assert (
        runtime.setup(None, 0, 1, device, hip=small) is None
        and small.allocated == []
        and runtime.GROUPS == {}
    )
    # the runtime's own HIP calls read the process's mask
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=grid)
    )
    monkeypatch.setenv("ROC_GLOBAL_CU_MASK", "0x7" + whole[1:])
    assert runtime.Hip.compute_units(device) == grid - 1
    assert runtime.setup(None, 0, 1, device) is None and runtime.GROUPS == {}
    monkeypatch.delenv("ROC_GLOBAL_CU_MASK")
    assert runtime.Hip.compute_units(device) == grid
    enough = Gpu(grid)
    assert runtime.setup(None, 0, 1, device, hip=enough) is not None and len(enough.allocated) == 1
