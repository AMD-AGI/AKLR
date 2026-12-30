# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE half past the decode glue's rows (``M3Glue.moe_half`` in ``MiniMaxM3DecoderLayer.forward``) on
stand-ins of vLLM's glue, TP group, forward context and MoE block, of the attention op (``attn_ar_norm.serve``), the
MoE op's partial-sum entry and the post-MoE op: the steps the route takes, what it returns as the decoder layer
returns it, and the collectives every rank launches whichever part an op hands back."""

import enum
import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.moe_half384 import api

H = 6144
DECLARED = {declared.callee: declared for declared in hook.routes()}
ROUTE = DECLARED["vllm.models.minimax_m3.amd.glue.runtime.M3Glue.moe_half"]
# vllm/models/minimax_m3/amd/glue/runtime.py, vLLM 0.35.0: the method the route stands in for
VLLM_PARAMS = ["self", "layer", "hidden_states", "residual"]


class _Mode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


class _QA:
    """A stand-in of vLLM's ``QuantizedActivation``."""

    def __init__(self, data, scale, dtype, shape, key):
        self.data, self.scale, self.dtype, self.shape, self.key = data, scale, dtype, shape, key


class _Carry(tuple):
    """A stand-in of vLLM 0.36.0's glue ``Mxfp8Carry``: (x_q, x_s, res_local)."""

    def __new__(cls, x_q, x_s, res_local):
        return super().__new__(cls, (x_q, x_s, res_local))


class _PostOp:
    """The post-MoE op as a recorder: the dispatcher serves ``rows``, a call returns its three outputs."""

    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def serving(self, *args, **kwargs):
        if args[0].shape[0] not in self.rows:
            return FallbackReason.NO_WORKLOAD
        return SimpleNamespace(misc={"module_name": "pkg_post_moe.kernel"})

    def __call__(self, moe_out, residual, norm_weight, **kwargs):
        self.calls.append((moe_out, residual, kwargs))
        n = moe_out.shape[0]
        return (
            torch.zeros(n, H, dtype=torch.float8_e4m3fn),
            torch.zeros(n, H // 32, dtype=torch.uint8),
            torch.ones(n, H, dtype=torch.bfloat16),
        )


@pytest.fixture
def step(monkeypatch):
    """A c48 decode step of 384 rows in FULL mode: vLLM's glue with no plan for it, its TP group of 4, a MoE layer whose
    next layer takes MXFP8 input, the attention op and the MoE op serving, the post-MoE op serving 384 rows."""
    log = []
    state = {"mode": _Mode.FULL, "dbo": False, "plan": None, "pure": True, "tp": 4, "nxt": "next_norm"}
    norm = SimpleNamespace(weight=torch.zeros(H, dtype=torch.bfloat16), variance_epsilon=1e-6)
    nxt_norm = SimpleNamespace(weight=torch.ones(H, dtype=torch.bfloat16), variance_epsilon=1e-6)

    def all_reduce(x):
        log.append(("all_reduce", x))
        return x + 1

    def moe(normed, shared_prequant=None):
        log.append(("vllm_moe", normed, shared_prequant))
        return torch.full_like(normed, 3.0)

    def moe_wide_partial(moe, hidden_states, shared_prequant=None):
        log.append(("moe_wide", hidden_states, shared_prequant))
        if state.get("moe_declines"):
            return FallbackReason.OUT_OF_CONTRACT
        return torch.full_like(hidden_states, 2.0)

    tp = SimpleNamespace(cpu_group=None, rank_in_group=0, world_size=4)
    modules = {
        "vllm": {},
        "vllm.config": {"CUDAGraphMode": _Mode},
        "vllm.distributed": {
            "get_tp_group": lambda: SimpleNamespace(**{**vars(tp), "world_size": state["tp"]}),
            "tensor_model_parallel_all_reduce": all_reduce,
        },
        "vllm.forward_context": {
            "is_forward_context_available": lambda: True,
            "get_forward_context": lambda: SimpleNamespace(cudagraph_runtime_mode=state["mode"]),
        },
        "vllm.v1": {},
        "vllm.v1.worker": {},
        "vllm.v1.worker.ubatching": {"dbo_enabled": lambda: state["dbo"]},
        "vllm.model_executor.layers.fusion.quant_activation": {"QuantizedActivation": _QA},
        "vllm.model_executor.layers.quantization.utils.quant_utils": {"kMxfp8Dynamic": "kMxfp8Dynamic"},
        "vllm.models.minimax_m3.amd.glue.carry": {"Mxfp8Carry": _Carry},
        "aklr.plugins.vllm.models.minimax_m3.moe_wide": {},
        "aklr.plugins.vllm.models.minimax_m3.moe_wide.api": {"moe_wide_partial": moe_wide_partial},
        "pkg_post_moe": {},
        "pkg_post_moe.runtime": {
            "setup": lambda cpu, rank, world, device: log.append(("setup", world)) or object(),
            "comm": lambda group, hidden: log.append(("comm", hidden)),
        },
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(api.ranks, "watch", lambda group, what, cid: log.append(("watch", cid)))

    def serve(hidden_states, residual, norm):
        log.append(("attn_op", hidden_states, residual))
        if state.get("attn_declines"):
            return FallbackReason.NO_WORKLOAD
        n = hidden_states.shape[0]
        return (
            torch.zeros(n, H, dtype=torch.float8_e4m3fn),
            torch.zeros(n, H // 32, dtype=torch.uint8),
            torch.full((n, H), 5.0, dtype=torch.bfloat16),
            torch.full((n, H), 7.0, dtype=torch.bfloat16),
        )

    monkeypatch.setattr(api.attn_ar_norm, "serve", serve)
    post = _PostOp({384})
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", post)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    glue = SimpleNamespace(
        current=lambda: state["plan"],
        _pure_decode=lambda ctx, rows: state["pure"],
        _next_norm=lambda layer: nxt_norm if state["nxt"] else None,
    )
    layer = SimpleNamespace(is_moe_layer=True, post_attention_layernorm=norm, block_sparse_moe=moe)
    yield glue, layer, log, state, post
    api.forget()


def _call(glue, layer, rows=384):
    hidden = torch.zeros(rows, H, dtype=torch.bfloat16)
    residual = torch.zeros(rows, H, dtype=torch.bfloat16)
    return ROUTE.route(glue, layer, hidden, residual)


def _kinds(log):
    return [entry[0] for entry in log]


def test_the_route_is_on_the_glues_moe_half_with_vllms_parameters_for_vllm_0_36():
    assert ROUTE.caller == "vllm.models.minimax_m3.amd.model.MiniMaxM3DecoderLayer.forward"
    assert ROUTE.versions == ("0.36.0",)
    assert list(inspect.signature(ROUTE.route).parameters) == VLLM_PARAMS


def test_a_c48_step_runs_the_three_ops_and_hands_the_next_layer_its_mxfp8_input(step):
    glue, layer, log, _, post = step
    hidden, residual = _call(glue, layer)
    # the attention op, the MoE op on its normed rows with their MXFP8 copy, the post-MoE op: no all-reduce of vLLM's;
    # the post-MoE op's group set up, its comm made before the watch reads it, then watched
    assert _kinds(log) == ["attn_op", "moe_wide", "setup", "comm", "watch"]
    assert log[3] == ("comm", H) and log[4] == ("watch", "minimax_m3_post_moe_norm@1.0")
    qa = log[1][2]
    assert torch.equal(log[1][1], torch.full((384, H), 5.0, dtype=torch.bfloat16)) and isinstance(qa, _QA)
    assert (
        qa.data.dtype == torch.float8_e4m3fn
        and qa.scale.shape == (384, H // 32)
        and qa.key == "kMxfp8Dynamic"
    )
    moe_out, res_in, kwargs = post.calls[0]
    assert torch.equal(moe_out, torch.full((384, H), 2.0, dtype=torch.bfloat16))
    assert torch.equal(res_in, torch.full((384, H), 7.0, dtype=torch.bfloat16))  # the attention op's residual
    assert kwargs == {"tp_size": 4, "eps": 1e-6}
    assert isinstance(hidden, _Carry) and hidden[0].shape[0] == 384
    assert residual is hidden[2] and torch.equal(residual, torch.ones(384, H, dtype=torch.bfloat16))


def test_without_the_next_layers_norm_the_partial_sum_takes_vllms_all_reduce(step):
    glue, layer, log, state, post = step
    state["nxt"] = None
    hidden, residual = _call(glue, layer)
    assert _kinds(log) == ["attn_op", "moe_wide", "all_reduce"] and post.calls == []
    assert torch.equal(
        hidden, torch.full((384, H), 3.0, dtype=torch.bfloat16)
    )  # the partial (2) all-reduced (+1)
    assert torch.equal(residual, torch.full((384, H), 7.0, dtype=torch.bfloat16))


def test_where_the_post_moe_op_declines_the_partial_sum_takes_vllms_all_reduce(step, monkeypatch):
    glue, layer, log, _, _ = step
    monkeypatch.setattr(api, "minimax_m3_post_moe_norm", _PostOp(set()))
    hidden, _ = _call(glue, layer)
    assert _kinds(log) == ["attn_op", "moe_wide", "all_reduce"]
    assert torch.equal(hidden, torch.full((384, H), 3.0, dtype=torch.bfloat16))


def test_where_the_moe_op_declines_vllms_moe_block_runs_on_the_normed_rows(step):
    glue, layer, log, state, post = step
    state["moe_declines"] = True
    hidden, residual = _call(glue, layer)
    # vLLM's block all-reduces inside (its runner): the route launches no all-reduce of its own
    assert _kinds(log) == ["attn_op", "moe_wide", "vllm_moe"] and post.calls == []
    assert torch.equal(log[2][1], torch.full((384, H), 5.0, dtype=torch.bfloat16)) and isinstance(
        log[2][2], _QA
    )
    assert torch.equal(hidden, torch.full((384, H), 3.0, dtype=torch.bfloat16))
    assert torch.equal(residual, torch.full((384, H), 7.0, dtype=torch.bfloat16))


def test_where_another_ranks_moe_op_declined_this_rank_all_reduces_its_partial(step, monkeypatch):
    glue, layer, log, _, post = step
    monkeypatch.setattr(api.ranks, "all_ranks", lambda ok, cpu_group: False)
    hidden, _ = _call(glue, layer)
    # one all-reduce, as the declining ranks' vLLM block launches
    assert _kinds(log) == ["attn_op", "moe_wide", "all_reduce"] and post.calls == []
    assert torch.equal(hidden, torch.full((384, H), 3.0, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "change",
    [
        {"plan": "decode"},
        {"rows": 256},
        {"dense": True},
        {"no_moe_op": True},
        {"tp": 8},
        {"mode": _Mode.PIECEWISE},
        {"dbo": True},
        {"pure": False},
    ],
    ids=[
        "a step vLLM's glue takes",
        "the glue's rows",
        "a dense layer",
        "no MoE op installed",
        "a TP group of 8",
        "a piecewise graph's step",
        "a dual-batch overlap step",
        "a step with a prefill",
    ],
)
def test_another_step_stays_vllms_with_nothing_launched(step, monkeypatch, change):
    glue, layer, log, state, _ = step
    for name in ("plan", "tp", "mode", "dbo", "pure"):
        if name in change:
            state[name] = change[name]
    if change.get("dense"):
        layer.is_moe_layer = False
    if change.get("no_moe_op"):
        monkeypatch.delitem(sys.modules, "aklr.plugins.vllm.models.minimax_m3.moe_wide.api")
        monkeypatch.setitem(sys.modules, "aklr.plugins.vllm.models.minimax_m3.moe_wide.api", None)
    assert _call(glue, layer, change.get("rows", 384)) is FallbackReason.OUT_OF_CONTRACT
    assert log == []


def test_where_the_attention_op_declines_the_step_is_vllms(step):
    glue, layer, log, state, _ = step
    state["attn_declines"] = True
    assert _call(glue, layer) is FallbackReason.NO_WORKLOAD
    assert _kinds(log) == ["attn_op"]


def _count_agreements(monkeypatch):
    agreed = []
    monkeypatch.setattr(api.ranks, "all_ranks", lambda ok, cpu_group: agreed.append(ok) or ok)
    return agreed


def test_each_layer_agrees_its_verdict_once(step, monkeypatch):
    glue, layer, _, _, _ = step
    agreed = _count_agreements(monkeypatch)
    other = SimpleNamespace(**{**vars(layer), "block_sparse_moe": lambda normed, shared_prequant=None: None})
    for one in (layer, other, layer, other):
        _call(glue, one)
    # one collective a layer, at its first call: a later layer is not served by the verdict of an earlier one
    assert agreed == [True, True]


def test_a_rank_that_declines_what_every_rank_agreed_to_serve_stops_instead_of_entering_alone(
    step, monkeypatch
):
    glue, layer, _, state, _ = step
    agreed = _count_agreements(monkeypatch)
    _call(glue, layer)
    state["moe_declines"] = True
    with pytest.raises(RuntimeError, match="every TP rank agreed to serve"):
        _call(glue, layer)
    assert agreed == [True]  # no collective entered by this rank alone


def test_a_layer_every_rank_declines_is_vllms_whatever_the_layers_before_it_served(step, monkeypatch):
    glue, layer, log, _, _ = step
    _count_agreements(monkeypatch)
    declines = sys.modules["aklr.plugins.vllm.models.minimax_m3.moe_wide.api"]
    served = declines.moe_wide_partial
    declined = SimpleNamespace(
        **{**vars(layer), "block_sparse_moe": lambda normed, shared_prequant=None: normed}
    )
    monkeypatch.setattr(
        declines,
        "moe_wide_partial",
        lambda moe, hidden_states, shared_prequant=None: (
            FallbackReason.OUT_OF_CONTRACT
            if moe is declined.block_sparse_moe
            else served(moe, hidden_states, shared_prequant)
        ),
    )
    _call(glue, layer)
    log.clear()
    _call(glue, declined)
    assert _kinds(log) == ["attn_op"]  # its MoE block is vLLM's (the stand-in's own call is not logged)
