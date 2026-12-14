# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's decoder layer on vLLM (MuseSparkDecoderLayer.forward) to AKLR's muse_spark_attn_tail: which layers
and steps the route takes, what it hands the op, what it runs of vLLM's around it, and which tails go back to vLLM.

The route keeps, for the process, the dispatcher's verdict by operands and scalars, the group set up by serving
kernel, each row count's first-call check and each layer's judgement; every test starts from none (``api.forget``)."""

import inspect
import itertools
import logging
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

import aklr.plugins.vllm as plugin
from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.models.muse_spark.attn_core import api as attn_core
from aklr.plugins.vllm.models.muse_spark.attn_tail import api
from aklr.plugins.vllm.models.muse_spark.attn_tail.contract import MUSE_SPARK_ATTN_TAIL

CALLEE = "vllm.models.muse_spark.amd.model.MuseSparkDecoderLayer.forward"
(LAYER,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

TP, HIDDEN, HEADS, HEAD = 8, 8192, 16, 64
WIDTH, QKV = HEADS * HEAD, 2304
BF16 = torch.bfloat16
SERIAL = itertools.count(1)
OPERANDS = ("attn", "gate", "o_weight", "stream", "alpha", "beta", "norm_weight")


@dataclass
class Stream:
    """vLLM's MuseSparkResidualStream."""

    stream: torch.Tensor
    branch: torch.Tensor
    post_norm: object
    connection: object


class Op:
    """The op as the route sees it: its calls, what its dispatcher answers, its outputs; served by a kernel in a
    package of its own."""

    def __init__(self, reason=None):
        self.calls, self.asked, self.reason = [], [], reason
        self.package = f"tests_muse_spark_attn_tail_kernel_{next(SERIAL)}"

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        n = args[0].shape[0]
        return torch.ones(n, HIDDEN, dtype=BF16), torch.ones(n, HIDDEN)

    def serving(self, *args, **kwargs):
        """The kernel that serves the call (aklr's Python builders' metadata), else the reason."""
        self.asked.append((args, kwargs))
        if self.reason is not None:
            return self.reason
        return SimpleNamespace(misc={"module_name": f"{self.package}.kernel"})


@pytest.fixture
def vllm(monkeypatch):
    """vLLM as the route reads it: TP 8, one pipeline stage, no graph being captured, its Muse Spark model module
    (the boundary kernel's function, which agrees with the op) and residual stream class; no step watch registered.
    ``calls`` lists vLLM's functions in the order the route ran them."""
    api.forget()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    state = SimpleNamespace(world_size=TP, stages=1, calls=[], boundary=1.0)
    distributed = types.ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(
        rank_in_group=0, world_size=state.world_size, cpu_group=None
    )
    distributed.get_pp_group = lambda: SimpleNamespace(world_size=state.stages)
    distributed.get_tensor_model_parallel_world_size = lambda: state.world_size

    def norm_residual_then_norm(x, pre_norm, *, out_dtype):
        state.calls.append(("norm_residual_then_norm", x, pre_norm))
        n = x.stream.shape[0]
        return torch.full((n, HIDDEN), state.boundary, dtype=out_dtype), torch.full(
            (n, HIDDEN), state.boundary
        )

    model = types.ModuleType("vllm.models.muse_spark.amd.model")
    model.norm_residual_then_norm = norm_residual_then_norm
    layers = types.ModuleType("vllm.models.muse_spark.common.layers")
    layers.MuseSparkResidualStream = Stream
    for module in (distributed, model, layers):
        parts = module.__name__.split(".")
        for i in range(1, len(parts)):
            name = ".".join(parts[:i])
            if name not in sys.modules:
                monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(plugin, "AFTER_STEP", [])
    # the step is not one muse_spark_attn_core states (its own tests cover which are): vLLM's two calls run
    monkeypatch.setattr(attn_core, "decode_step", lambda attention, rows: None)
    yield state
    api.forget()


@pytest.fixture
def op(monkeypatch, vllm):
    """The op, and the setups its kernel's runtime was asked for (``setups``)."""
    fake = Op()
    fake.setups = []

    def setup(cpu_group, rank, world, device):
        fake.setups.append((rank, world, device))
        # a group state as the route reads it: its CPU group, and what the fail-stop's watch copies its word with
        return SimpleNamespace(cpu_group=cpu_group, hip=None, failed_word=0, peer_table=torch.zeros(1))

    runtime = types.ModuleType(f"{fake.package}.runtime")
    runtime.setup = setup
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setattr(api, "muse_spark_attn_tail", fake)
    return fake


def layer(vllm, n=8):
    """MuseSparkDecoderLayer as the route reads it, its functions recording themselves in ``vllm.calls``; ``made``
    holds the tensors they return."""
    gen = torch.Generator().manual_seed(n)
    made = SimpleNamespace(
        qkv=torch.randn(n, QKV, generator=gen).to(BF16),
        attn_output=torch.randn(n, WIDTH, generator=gen).to(BF16),
        branch=torch.randn(n, HIDDEN, generator=gen).to(BF16),
        moe=torch.randn(n, HIDDEN, generator=gen).to(BF16),
        attn_input=torch.randn(n, HIDDEN, generator=gen).to(BF16),
    )

    def record(name, result):
        def call(*args, **kwargs):
            vllm.calls.append((name, *args))
            return result

        return call

    def qk_norm_rope_kv_insert(qkv, positions):
        vllm.calls.append(("qk_norm_rope_kv_insert", qkv, positions))
        q, k, v, gate = qkv.split([WIDTH, 128, 128, WIDTH], dim=-1)
        return q, k, v, gate

    norm = lambda eps, weight=True, first=False: SimpleNamespace(  # noqa: E731
        has_weight=weight,
        weight=torch.randn(HIDDEN, generator=gen).to(BF16) if weight else None,
        variance_epsilon=eps,
        variance_size_override=None,
        applies_weight_before_norm=first,
        fused_gain_center=1.0 if weight else 0.0,
    )
    attention = SimpleNamespace(
        num_heads=HEADS,
        head_dim=HEAD,
        rms_norm_eps=1e-5 + 1e-9 * next(SERIAL),
        fuse_o_norm_gate=True,
        fused_qk_norm_rope_kv_insert=True,
        o_proj=SimpleNamespace(weight=torch.randn(HIDDEN, WIDTH, generator=gen).to(BF16), bias=None, reduce_results=True),
        pre_qkv_proj_norm=record("pre_qkv_proj_norm", made.attn_input),
        qkv_proj=record("qkv_proj", (made.qkv, None)),
        _qk_norm_rope_kv_insert=qk_norm_rope_kv_insert,
        attn=record("attn", made.attn_output),
        back=record("back", made.branch),
    )  # fmt: skip
    decoder = SimpleNamespace(
        self_attn=attention,
        add_attn=SimpleNamespace(
            alpha=torch.rand(HIDDEN, generator=gen),
            beta=torch.rand(HIDDEN, generator=gen),
            _coefficients_ready=True,
        ),
        add_ffn=object(),
        post_attn_norm=norm(1e-8, weight=False),
        pre_ffn_norm=norm(1e-5),
        post_ffn_norm=object(),
        feed_forward=record("feed_forward", made.moe),
        default_dtype=BF16,
        residual_dtype=torch.float32,
    )
    return decoder, made


def before(n=8):
    """The layer's input: the previous layer's stream, its FFN boundary unblended."""
    return Stream(torch.randn(n, HIDDEN), torch.randn(n, HIDDEN).to(BF16), object(), object())


def names(vllm):
    return [call[0] for call in vllm.calls]


FRONT = ["norm_residual_then_norm", "qkv_proj", "qk_norm_rope_kv_insert", "attn"]


def test_the_route_takes_vllms_parameters():
    assert list(inspect.signature(LAYER).parameters) == ["self", "positions", "x", "shard"]


def test_the_contract_states_vllms_write_over_the_attention_output():
    """vLLM's gated o-norm writes over the attention output; the op says so, so that vLLM's tail is its baseline as
    vLLM calls it."""
    assert MUSE_SPARK_ATTN_TAIL.mutable_inputs == ("attn",)


def test_the_contract_states_the_ops_rows():
    """The tail has no row limit of its own: vLLM runs it on every step, a prefill chunk's thousands of rows too."""
    rows = MUSE_SPARK_ATTN_TAIL.axes["n_tokens"]
    assert rows.lo == 1 and rows.hi >= 8192


@pytest.mark.parametrize("n", [1, 7, 24, 64, 4096])
def test_rows_without_a_kernel_go_back_to_vllm_untouched(vllm, op, n):
    """Rows the contract states that no committed schema has a workload for: vLLM's forward runs, nothing of the
    route's."""
    decoder, _ = layer(vllm)
    # the route declines on the row count alone, so the rows hold nothing
    rows = Stream(torch.empty(n, HIDDEN), torch.empty(n, HIDDEN, dtype=BF16), object(), object())
    assert LAYER(decoder, None, rows) is FallbackReason.NO_WORKLOAD
    assert vllm.calls == [] and op.asked == [] and op.calls == [] and op.setups == []


def changed(vllm, case):
    decoder, _ = layer(vllm)
    if case == "no_gate":
        decoder.self_attn.fuse_o_norm_gate = False
    elif case == "bias":
        decoder.self_attn.o_proj.bias = torch.zeros(HIDDEN)
    elif case == "lora":
        decoder.self_attn.o_proj.base_layer = SimpleNamespace(weight=decoder.self_attn.o_proj.weight)
    elif case == "unreduced":
        decoder.self_attn.o_proj.reduce_results = False
    elif case == "plain_residual":
        decoder.add_attn = SimpleNamespace()
    elif case == "scalar_alpha":
        decoder.add_attn.alpha = 1.0
    elif case == "post_norm_weight":
        decoder.post_attn_norm.has_weight = True
    elif case == "partial_norm":
        decoder.post_attn_norm.variance_size_override = HIDDEN // 2
    elif case == "no_pre_norm_weight":
        decoder.pre_ffn_norm.has_weight = False
    elif case == "weight_first":
        decoder.pre_ffn_norm.applies_weight_before_norm = True
    elif case == "pipeline":
        vllm.stages = 2
    return decoder


@pytest.mark.parametrize(
    "case",
    [
        "no_gate",
        "bias",
        "lora",
        "unreduced",
        "plain_residual",
        "scalar_alpha",
        "post_norm_weight",
        "partial_norm",
        "no_pre_norm_weight",
        "weight_first",
        "pipeline",
    ],
)
def test_a_layer_whose_tail_is_not_the_ops_goes_back_to_vllm_untouched(vllm, op, case):
    """A layer computing something else than the op (no o-gate, a biased, LoRA-wrapped or unreduced projection, a
    plain residual, a post-attention norm with a weight or over a part of the row, a pre-FFN norm without a weight or
    applying it first, pipeline stages): declined before anything of the layer runs."""
    decoder = changed(vllm, case)
    assert LAYER(decoder, None, before()) is FallbackReason.OUT_OF_CONTRACT
    assert vllm.calls == [] and op.asked == [] and op.calls == [] and op.setups == []


def test_a_token_sharded_step_goes_back_to_vllm_untouched(vllm, op):
    """vLLM 0.35.0 hands the layer a shard of the step's rows (``shard``) where it keeps the stream by token: the
    attention gathers the rows and reduce-scatters its output, which the op does not state."""
    decoder, _ = layer(vllm)
    shard = SimpleNamespace(num_tokens=64)
    assert LAYER(decoder, None, before(), shard) is FallbackReason.OUT_OF_CONTRACT
    assert vllm.calls == [] and op.asked == [] and op.calls == []


def test_an_attention_that_reduces_its_unreduced_projection_itself_is_served(vllm, op):
    """vLLM 0.35.0's attention under a stream it may keep by token (``defer_reduce``) builds its output projection
    unreduced and all-reduces the projection's output in ``back()`` on a step it does not shard: the op's
    reduce stands for that one."""
    decoder, _ = layer(vllm)
    decoder.self_attn.o_proj.reduce_results = False
    decoder.self_attn.defer_reduce = True
    LAYER(decoder, None, before())  # the row count's first call, checked against vLLM's tail
    vllm.calls.clear()
    LAYER(decoder, torch.arange(8), before())
    assert names(vllm) == [*FRONT, "feed_forward"] and len(op.calls) == 2


def test_a_served_layer_runs_vllms_functions_around_the_op(vllm, op):
    """vLLM's input norm, QKV projection, QK-norm / RoPE / KV insert and attention, the op in place of back() and
    the attention boundary, vLLM's MoE block on the op's ffn_in; the stream that leaves is the op's."""
    decoder, made = layer(vllm)
    LAYER(decoder, None, before())  # the first call of a row count also runs vLLM's tail, to check the op
    vllm.calls.clear()
    x, positions = before(), torch.arange(8)
    out = LAYER(decoder, positions, x)
    assert names(vllm) == [*FRONT, "feed_forward"]
    assert vllm.calls[0][1] is x and vllm.calls[0][2] is decoder.self_attn.pre_qkv_proj_norm
    assert vllm.calls[2][2] is positions
    (ffn_in,) = vllm.calls[-1][1:]
    assert ffn_in.dtype == BF16 and bool((ffn_in == 1).all())
    assert isinstance(out, Stream) and out.branch is made.moe and bool((out.stream == 1).all())
    assert out.post_norm is decoder.post_ffn_norm and out.connection is decoder.add_ffn


def test_a_served_tail_hands_vllms_operands_over(vllm, op):
    """vLLM's own tensors, no copy: the attention output and the gate as heads (the gate's rows lying apart in the
    QKV + gate projection's output), this rank's output projection, the stream the input norm left, the residual's
    coefficients, the pre-FFN norm's weight; the group set up once, over vLLM's TP group, its fail-stop
    watched until the route forgets it."""
    decoder, made = layer(vllm)
    LAYER(decoder, None, before())
    LAYER(decoder, None, before())
    assert len(op.calls) == 2
    args, kwargs = op.calls[1]
    attn, gate, o_weight, stream, alpha, beta, norm_weight = args
    assert attn.shape == (8, HEADS, HEAD) and attn.data_ptr() == made.attn_output.data_ptr()
    assert gate.shape == (8, HEADS, HEAD) and gate.data_ptr() == made.qkv[:, QKV - WIDTH :].data_ptr()
    assert gate.stride() == (QKV, HEAD, 1)
    assert o_weight is decoder.self_attn.o_proj.weight and norm_weight is decoder.pre_ffn_norm.weight
    assert alpha is decoder.add_attn.alpha and beta is decoder.add_attn.beta
    assert stream.dtype == torch.float32 and stream.shape == (8, HIDDEN)
    assert kwargs == {
        "tp_size": TP,
        "o_eps": decoder.self_attn.rms_norm_eps,
        "post_eps": 1e-8,
        "pre_eps": 1e-5,
        "gain_center": 1.0,
        "storage": "strided_rows",
    }
    assert op.setups == [(0, TP, attn.device)] and plugin.AFTER_STEP == [ranks.after_step]
    api.forget()
    assert ranks.after_step() is None  # the forgotten group is no longer watched


@pytest.mark.parametrize("fused", [True, False])
def test_the_attention_takes_what_the_qk_norm_rope_kv_insert_leaves(vllm, op, fused):
    """Fused, the KV insert has written k and v, so vLLM's attention takes q alone; else q, k and v, in order. The op
    takes the attention's output either way."""
    decoder, made = layer(vllm)
    decoder.self_attn.fused_qk_norm_rope_kv_insert = fused
    LAYER(decoder, None, before())
    q, k, v, _ = made.qkv.split([WIDTH, 128, 128, WIDTH], dim=-1)
    name, *given = vllm.calls[3]
    expected = (q, None, None) if fused else (q, k, v)
    assert name == "attn" and len(given) == 3
    for got, want in zip(given, expected, strict=True):
        assert got is None if want is None else (got.data_ptr(), got.shape) == (want.data_ptr(), want.shape)
    assert op.calls[0][0][0].data_ptr() == made.attn_output.data_ptr()


class Core:
    """muse_spark_attn_core as the layer's route reaches it: ``reason`` when it declines, else its output."""

    def __init__(self, n, reason=None):
        self.reason, self.calls = reason, []
        self.out = torch.randn(n, HEADS, HEAD, generator=torch.Generator().manual_seed(n)).to(BF16)

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.reason if self.reason is not None else self.out


def core_step(monkeypatch, decoder, n, reason=None):
    """A verify step muse_spark_attn_core states (``n`` rows: ``n // 8`` requests of 8 new tokens), and the op."""
    step = attn_core.DecodeStep(
        kv_cache=object(),
        cu_seqlens_q=object(),
        seqused_k=object(),
        block_table=object(),
        slot_mapping=object(),
        cos_sin=object(),
        softmax_scale=0.5,
        max_seqlen_q=8,
        window_size=(2047, 0),
        rope=True,
        eps=1e-5,
    )
    core = Core(n, reason)
    decoder.self_attn.q_size, decoder.self_attn.kv_size = WIDTH, 128
    monkeypatch.setattr(attn_core, "decode_step", lambda attention, rows: step)
    monkeypatch.setattr(attn_core, "muse_spark_attn_core", core)
    return core, step


@pytest.mark.parametrize("n", [8, 16])
def test_a_served_layers_verify_step_reaches_the_attention_core(vllm, op, monkeypatch, n):
    """The layer's route runs the attention itself, so it asks muse_spark_attn_core where
    MuseSparkAttention.forward's route would: the projection goes to that op with the step's operands, neither of
    vLLM's two calls runs, and the tail takes the op's output and the projection's gate columns."""
    decoder, made = layer(vllm, n)
    core, step = core_step(monkeypatch, decoder, n)
    LAYER(decoder, None, before(n))  # the first call of a row count also runs vLLM's tail, to check the op
    vllm.calls.clear()
    positions = torch.arange(n)
    LAYER(decoder, positions, before(n))
    assert names(vllm) == ["norm_residual_then_norm", "qkv_proj", "feed_forward"]
    args, kwargs = core.calls[1]
    assert len(core.calls) == 2 and args[0] is made.qkv and args[1] is step.kv_cache
    assert args[5] is step.slot_mapping and args[6] is positions and args[9] == 8
    assert kwargs == {"window_size": (2047, 0), "rope": True, "eps": 1e-5, "out_dtype": BF16}
    attn, gate = op.calls[1][0][:2]
    assert attn.shape == (n, HEADS, HEAD) and attn.data_ptr() == core.out.data_ptr()
    assert gate.shape == (n, HEADS, HEAD) and gate.data_ptr() == made.qkv[:, QKV - WIDTH :].data_ptr()


@pytest.mark.parametrize("n", [8, 16])
@pytest.mark.parametrize("fused", [True, False])
def test_an_attention_core_that_declines_leaves_vllms_two_calls_in_order(vllm, op, monkeypatch, n, fused):
    """The op asked and declining (no workload, not measured, disabled): vLLM's QK-norm / RoPE / KV insert, then
    its attention on q alone where the insert was the fused op's, else on q, k and v; the tail takes its output."""
    decoder, made = layer(vllm, n)
    decoder.self_attn.fused_qk_norm_rope_kv_insert = fused
    core, _ = core_step(monkeypatch, decoder, n, FallbackReason.NO_WORKLOAD)
    positions = torch.arange(n)
    LAYER(decoder, positions, before(n))
    assert len(core.calls) == 1 and names(vllm)[:4] == FRONT
    assert vllm.calls[2][1] is made.qkv and vllm.calls[2][2] is positions
    q, k, v, _ = made.qkv.split([WIDTH, 128, 128, WIDTH], dim=-1)
    expected = (q, None, None) if fused else (q, k, v)
    for got, want in zip(vllm.calls[3][1:], expected, strict=True):
        assert got is None if want is None else (got.data_ptr(), got.shape) == (want.data_ptr(), want.shape)
    assert op.calls[0][0][0].data_ptr() == made.attn_output.data_ptr()


def test_a_step_that_is_not_the_attention_cores_does_not_ask_it(vllm, op, monkeypatch):
    """A step muse_spark_attn_core does not state (a graph capture it leaves to vLLM, a prefill in the step):
    vLLM's two calls, and the op is not asked."""
    decoder, _ = layer(vllm)
    core, _ = core_step(monkeypatch, decoder, 8)
    monkeypatch.setattr(attn_core, "decode_step", lambda attention, rows: None)
    LAYER(decoder, None, before())
    assert core.calls == [] and names(vllm)[:4] == FRONT


def test_the_first_layer_takes_the_embedded_rows(vllm, op):
    """The first layer's input is a tensor, not a deferred boundary: vLLM's input norm alone, then as any layer."""
    decoder, _ = layer(vllm)
    rows = torch.randn(8, HIDDEN)
    out = LAYER(decoder, None, rows)
    assert names(vllm)[:4] == ["pre_qkv_proj_norm", *FRONT[1:]] and vllm.calls[0][1] is rows
    assert op.calls[0][0][3] is rows and isinstance(out, Stream)


def test_the_first_call_of_a_row_count_is_checked_against_vllms_tail(vllm, op):
    """The op's outputs and vLLM's on the same operands; they agree, so the op's leave and later calls run the op
    alone."""
    decoder, made = layer(vllm)
    out = LAYER(decoder, None, before())
    assert names(vllm) == [*FRONT, "back", "norm_residual_then_norm", "feed_forward"]
    _, attn_output, gate = vllm.calls[4]
    # a copy of the attention output: both tails write their gated o-norm over it
    assert attn_output is not made.attn_output and bool((attn_output == made.attn_output).all())
    assert gate.shape == (8, WIDTH)
    boundary = vllm.calls[5][1]
    assert boundary.branch is made.branch and boundary.post_norm is decoder.post_attn_norm
    assert boundary.connection is decoder.add_attn and vllm.calls[5][2] is decoder.pre_ffn_norm
    assert bool((out.stream == 1).all()) and len(op.calls) == 1


def test_a_row_count_whose_first_call_disagrees_stays_with_vllm(vllm, op):
    vllm.boundary = 3.0  # vLLM's boundary, far from the op's ones
    decoder, _ = layer(vllm)
    for _ in range(3):
        out = LAYER(decoder, None, before())
        assert bool((out.stream == 3).all())
    assert len(op.calls) == 1 and names(vllm).count("back") == 3


def test_a_first_call_on_rows_that_are_not_finite_is_checked_again(vllm, op):
    """Rows that are not finite cannot be compared: vLLM's tail leaves, no verdict is kept, and the next eager call
    of the row count is the one checked."""
    vllm.boundary = float("nan")
    decoder, _ = layer(vllm)
    out = LAYER(decoder, None, before())
    assert bool(out.stream.isnan().all())
    vllm.boundary = 1.0
    for _ in range(2):
        out = LAYER(decoder, None, before())
    assert bool((out.stream == 1).all()) and len(op.calls) == 3 and names(vllm).count("back") == 2


def test_a_graph_captured_before_the_check_has_a_verdict_keeps_vllms_tail(vllm, op, monkeypatch, caplog):
    """A first eager call on rows that are not finite leaves no verdict. The graph vLLM captures next replays without
    a check, so it keeps vLLM's tail and the log says why; the op enters a graph captured after an eager call
    passed the check."""
    caplog.set_level(logging.DEBUG, logger=api.__name__)
    decoder, _ = layer(vllm)
    vllm.boundary = float("nan")
    LAYER(decoder, None, before())
    vllm.boundary = 1.0
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    vllm.calls.clear()
    LAYER(decoder, None, before())
    assert names(vllm) == [*FRONT, "back", "norm_residual_then_norm", "feed_forward"] and len(op.calls) == 1
    assert "has no verdict yet and a graph is being captured" in caplog.text
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    LAYER(decoder, None, before())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    vllm.calls.clear()
    LAYER(decoder, None, before())
    assert names(vllm) == [*FRONT, "feed_forward"] and len(op.calls) == 3


def test_a_tail_the_dispatcher_declines_is_vllms(vllm, op):
    """The layer still runs here, vLLM's functions throughout; the verdict is kept (asked once) and no group is set
    up."""
    op.reason = FallbackReason.NOT_QUALIFIED
    decoder, made = layer(vllm)
    for _ in range(2):
        vllm.calls.clear()
        out = LAYER(decoder, None, before())
        assert names(vllm) == [*FRONT, "back", "norm_residual_then_norm", "feed_forward"]
        assert out.branch is made.moe
    assert len(op.asked) == 1 and op.calls == [] and op.setups == []


def test_a_layer_of_other_operands_asks_the_dispatcher_anew(vllm, op):
    """The verdict is kept by what the dispatcher reads of the call: a layer of the same epsilons whose output
    projection has another dtype is asked about again, a layer of the same operands is not."""
    first, _ = layer(vllm)
    same, _ = layer(vllm)
    other, _ = layer(vllm)
    for decoder in (same, other):
        decoder.self_attn.rms_norm_eps = first.self_attn.rms_norm_eps
    other.self_attn.o_proj.weight = other.self_attn.o_proj.weight.float()
    for decoder in (first, same, other):
        LAYER(decoder, None, before())
    assert [args[2].dtype for args, _ in op.asked] == [BF16, torch.float32]


def test_another_tp_size_is_the_dispatchers_to_judge(vllm, op):
    vllm.world_size = 4
    op.reason = FallbackReason.NO_WORKLOAD
    decoder, _ = layer(vllm)
    LAYER(decoder, None, before())
    ((_, kwargs),) = op.asked
    assert kwargs["tp_size"] == 4 and op.calls == []


def test_a_tail_first_reached_inside_a_capture_is_vllms(vllm, op, monkeypatch):
    """The peer memory is set up outside a capture: a row count vLLM captures without an eager step keeps vLLM's
    tail in that graph."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    decoder, _ = layer(vllm)
    LAYER(decoder, None, before())
    assert "back" in names(vllm) and op.asked == [] and op.calls == [] and op.setups == []


def test_a_group_the_ranks_could_not_set_up_keeps_every_tail_with_vllm(vllm, op, monkeypatch):
    asked = []
    failing = types.ModuleType(f"{op.package}.runtime")
    failing.setup = lambda *args: asked.append(args)  # None: the ranks agreed it cannot be set up
    monkeypatch.setitem(sys.modules, failing.__name__, failing)
    decoder, _ = layer(vllm)
    for _ in range(2):
        LAYER(decoder, None, before())
    assert op.calls == [] and len(asked) == 1 and plugin.AFTER_STEP == [] and names(vllm).count("back") == 2


def test_the_handed_over_operands_are_a_point_of_the_contract(vllm, op):
    """The contract's own key reads the route's call as a Point of the committed schema's (no device check on the
    CPU)."""
    decoder, _ = layer(vllm)
    LAYER(decoder, None, before())
    ((args, kwargs), *_) = op.calls
    codec = FastKeyCodec.from_contract(MUSE_SPARK_ATTN_TAIL)
    call = dict(zip(OPERANDS, args, strict=True)) | kwargs | {"ffn_in": None, "new_stream": None}
    assert FastKeyFnGenerator(codec, None).generate()(call) is not None
