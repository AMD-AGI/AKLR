# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA layers on vLLM 0.35 past 21 rows to kimi_k3_dsa_dcp_combine_vup_gate: which combines it takes, what
it hands the op, the TP group's verdicts it asks for, and what stays vLLM's.

vLLM's MLA attention, its DCP combine with the value projection and the wrapper's gate are stand-ins on one process:
the combine's merge of every rank's partial latent is rank 2's heads of the attention output. So is the op: its
dispatcher's verdict (``reason``), the group its kernel sets up (``group``), its out (vLLM's combine and gate, ``off``
added). The route keeps, for the process, each layer's verdicts by the layout of its combine's operands; every test
makes layers of its own."""

import functools
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.models.kimi_k3 import dsa_attention

CALLEE = "vllm.model_executor.layers.mla.MultiHeadLatentAttentionWrapper.forward"
(FORWARD,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

TP, RANK, HEADS, KV, VALUE, ROWS = 8, 2, 12, 512, 128, 28
STEP_TIMEOUT = 1200
BF16 = torch.bfloat16
VLLMS = SimpleNamespace(projections=0)


def dcp_a2a_v_up_proj_lse_reduce(cp_attn_out, cp_attn_lse, w_uv, out, cp_group, is_lse_base_on_e=True,
                                 seq_lens=None, query_start_loc=None):  # fmt: skip
    """The stand-in combine: this rank's heads of the attention output projected by their W_UV."""
    VLLMS.projections += 1
    heads = w_uv[RANK * HEADS : (RANK + 1) * HEADS]
    rows = cp_attn_out.shape[0]
    latent = cp_attn_out[:, RANK * HEADS : (RANK + 1) * HEADS]
    torch.bmm(latent.transpose(0, 1), heads, out=out.view(rows, HEADS, VALUE).transpose(0, 1))


def vllms_forward(self, positions, hidden_states, llama_4_scaling=None, skip_o_proj=False):
    """vLLM 0.35's wrapper forward as the route sees it: the attention's partial latent of every head (a function of
    the input), its combine with the value projection into the output with the step's decode metadata (7 rows a
    request), the gate, o_proj."""
    rows = hidden_states.shape[0]
    generator = torch.Generator().manual_seed(int(hidden_states.float().sum().item() * 100) % 2**31)
    cp_attn_out = torch.randn((rows, TP * HEADS, KV), generator=generator).to(BF16)
    lse = torch.zeros(rows, TP * HEADS)
    seq_lens = torch.ones(rows // 7, dtype=torch.int32)
    starts = torch.arange(0, rows + 1, 7, dtype=torch.int32)
    out = torch.empty(rows, HEADS * VALUE, dtype=BF16)
    self.mla_attn.dcp_manager.v_up_proj_combine(
        cp_attn_out, lse, self.mla_attn.W_UV_dcp, out, seq_lens=seq_lens, query_start_loc=starts
    )
    if self.g_proj is not None:
        out = out * self.g_proj(hidden_states)[0].sigmoid()
    return out if skip_o_proj else self.o_proj(out)[0]


class Op:
    """kimi_k3_dsa_dcp_combine_vup_gate as the route sees it: its dispatcher's verdict (``reason``: None serves), the
    calls it ran, and its out: vLLM's combine and gate, plus ``off``, its ``bump`` largest elements 2**-5 larger."""

    def __init__(self):
        self.calls, self.reason, self.off, self.bump = [], None, 0.0, 0
        # the kernel's group and its wait at each launch
        self.group, self.waits = None, []

    def serving(self, *args, **kwargs):
        return self.reason or SimpleNamespace(misc={"module_name": "tests_dsa_combine_kernel.kernel"})

    def __call__(self, part, lse, w_uv, gate, seq_lens, query_start_loc, tp_size=8, base_e=True, out=None):
        if self.group is not None:
            self.waits.append(self.group.wait_seconds)
        self.calls.append(SimpleNamespace(part=part, lse=lse, w_uv=w_uv, gate=gate, seq_lens=seq_lens,
                                          query_start_loc=query_start_loc, tp_size=tp_size, base_e=base_e, out=out))  # fmt: skip
        if self.reason is not None:
            return self.reason
        core = torch.empty_like(out)
        dcp_a2a_v_up_proj_lse_reduce(part, lse, w_uv, core, None)
        VLLMS.projections -= 1
        out.copy_(core * gate.sigmoid() + self.off)
        if self.bump:
            flat = out.view(-1)
            at = flat.float().abs().topk(self.bump).indices
            flat[at] = (flat[at].float() * (1 + 2**-5)).to(out.dtype)
        return out


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's DCP op, its step timeout and its wrapper's forward (``original``), no graph being captured
    (``capturing``); the op and the group its kernel sets up (``group``: None where it cannot be; its runtime's 10 s
    wait), every set-up counted (``setups``)."""
    state = SimpleNamespace(
        capturing=False, op=Op(), group=SimpleNamespace(rank=RANK, wait_seconds=10), setups=0, gathered=None
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    dcp = types.ModuleType("vllm.v1.attention.ops.dcp")
    dcp.dcp_a2a_v_up_proj_lse_reduce = dcp_a2a_v_up_proj_lse_reduce
    for name in ("vllm", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.ops.dcp", dcp)
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS = STEP_TIMEOUT
    monkeypatch.setitem(sys.modules, "vllm.envs", envs)
    monkeypatch.setattr(sys.modules["vllm"], "envs", envs, raising=False)
    monkeypatch.setattr(dsa_attention, "original", lambda route: vllms_forward)
    monkeypatch.setattr(dsa_attention, "kimi_k3_dsa_dcp_combine_vup_gate", state.op)

    def group(device, package, groups, what, contract_id):
        state.setups += 1
        return state.group

    def all_gather_object(out, obj, group=None):
        # the ranks' checks (bools) as ``gathered`` says, one list a gather in turn; every other gather this rank's
        out[:] = state.gathered.pop(0) if isinstance(obj, bool) and state.gathered else [obj] * len(out)

    monkeypatch.setattr(ranks, "group", group)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    # the route's state is by id(wrapper): a layer of an earlier test may leave its verdict under a reused id
    dsa_attention.forget()
    VLLMS.projections = 0
    yield state
    dsa_attention.forget()


def dsa_layer(cpu_group=None):
    """A DSA layer's wrapper: W_UV of every rank's heads, vLLM's combine with the projection over a DCP group of TP
    ranks (this rank RANK), a gate, an o_proj that doubles its input."""
    generator = torch.Generator().manual_seed(7)
    w_uv = torch.randn((TP * HEADS, KV, VALUE), generator=generator).to(BF16) * 0.05
    g_weight = torch.randn((HEADS * VALUE, 16), generator=generator).to(BF16)
    group = SimpleNamespace(world_size=TP, rank_in_group=RANK, cpu_group=cpu_group)
    combine = functools.partial(dcp_a2a_v_up_proj_lse_reduce, cp_group=group, is_lse_base_on_e=True)
    return SimpleNamespace(
        is_sparse=True,
        g_proj=lambda x: (x @ g_weight.t(), None),
        o_proj=lambda t: (t * 2, None),
        mla_attn=SimpleNamespace(W_UV_dcp=w_uv, dcp_manager=SimpleNamespace(v_up_proj_combine=combine)),
    )


def hidden(rows=ROWS):
    return torch.randn((rows, 16), generator=torch.Generator().manual_seed(rows)).to(BF16)


@pytest.mark.parametrize("rows", [28, 336])
def test_a_capture_runs_a_checked_layers_combine_and_gate_through_the_op(vllm, rows):
    """At a layout of the combine's operands an eager call checked, a capture hands the op the attention's partials of
    every head, their LSEs, the layer's W_UV, the gate, the step's seq_lens and query_start_loc, and vLLM's own out
    buffer: vLLM's projection does not run, nor its gate after the op; o_proj takes the op's out. The combine is
    vLLM's again after the call."""
    layer, x = dsa_layer(), hidden(rows)
    combine = layer.mla_attn.dcp_manager.v_up_proj_combine
    theirs = FORWARD(layer, None, x)
    vllm.capturing = True
    projections, calls = VLLMS.projections, len(vllm.op.calls)
    ours = FORWARD(layer, None, x)
    assert VLLMS.projections == projections and len(vllm.op.calls) == calls + 1
    call = vllm.op.calls[-1]
    assert call.part.shape == (rows, TP * HEADS, KV) and call.lse.shape == (rows, TP * HEADS)
    assert call.w_uv is layer.mla_attn.W_UV_dcp and torch.equal(call.gate, layer.g_proj(x)[0])
    assert torch.equal(call.seq_lens, torch.ones(rows // 7, dtype=torch.int32))
    assert torch.equal(call.query_start_loc, torch.arange(0, rows + 1, 7, dtype=torch.int32))
    assert (call.tp_size, call.base_e) == (8, True)
    assert torch.equal(ours, theirs)
    assert layer.mla_attn.dcp_manager.v_up_proj_combine is combine


def test_the_first_eager_call_of_a_layout_is_vllms_and_checks_the_op_once(vllm):
    """An eager call is vLLM's combine and gate; the first of a layout also sets the kernel's group up and runs the op
    on the same operands into a buffer of its own (its check), once."""
    layer, x = dsa_layer(), hidden()
    out = FORWARD(layer, None, x)
    assert vllm.setups == 1 and len(vllm.op.calls) == 1 and vllm.op.calls[0].out.data_ptr() != out.data_ptr()
    FORWARD(layer, None, hidden())
    assert vllm.setups == 1 and len(vllm.op.calls) == 1


def test_the_kernels_waits_give_up_no_sooner_than_vllms_step(vllm):
    """The kernel's group waits as long as vLLM lets a step run (VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS), not its
    runtime's 10 s, from the first launch on."""
    layer, x = dsa_layer(), hidden()
    vllm.op.group = vllm.group
    FORWARD(layer, None, x)
    assert vllm.op.waits == [STEP_TIMEOUT] and vllm.group.wait_seconds == STEP_TIMEOUT


def test_a_capture_of_a_layout_no_eager_call_checked_stays_vllms(vllm):
    vllm.capturing = True
    layer, x = dsa_layer(), hidden(35)
    projections = VLLMS.projections
    FORWARD(layer, None, x)
    assert vllm.op.calls == [] and VLLMS.projections == projections + 1


@pytest.mark.parametrize(
    ("change", "setups", "op_calls"),
    [
        ({"op": {"off": 1.0}}, 1, 1),
        ({"op": {"reason": FallbackReason.NO_WORKLOAD}}, 0, 0),
        ({"group": None}, 1, 0),
        ({"group": SimpleNamespace(rank=RANK + 1)}, 1, 0),
        ({"gathered": [[True] * TP, [True] * (TP - 1) + [False]]}, 1, 1),
        ({"gathered": [[True] * (TP - 1) + [False]]}, 1, 0),
    ],
    ids=[
        "not_vllms",
        "the_dispatcher_declines",
        "no_group",
        "the_group_is_not_the_dcp_group",
        "a_ranks_check_failed",
        "a_ranks_group_is_not_its_dcp_group",
    ],
)
def test_a_layout_whose_check_failed_stays_vllms_in_a_capture(vllm, change, setups, op_calls):
    vars(vllm.op).update(change.get("op", {}))
    vars(vllm).update({k: v for k, v in change.items() if k != "op"})
    layer, x = dsa_layer(cpu_group="the TP group's CPU group" if "gathered" in change else None), hidden(42)
    theirs = FORWARD(layer, None, x)
    assert vllm.setups == setups and len(vllm.op.calls) == op_calls
    vllm.capturing = True
    assert torch.equal(FORWARD(layer, None, x), theirs)
    assert len(vllm.op.calls) == op_calls


@pytest.mark.parametrize(
    ("change", "serves"),
    [({"bump": 2}, True), ({"off": float("nan")}, False), ({"off": 1.0}, False)],
    ids=["its_largest_elements_roundings_off", "nan", "off_by_its_size"],
)
def test_the_check_holds_the_op_to_its_contracts_40_db(vllm, change, serves):
    """The first eager call's check holds the op's out to 40 dB of vLLM's combine and gate, its contract's bound
    against its reference: a few of the largest elements some bf16 roundings off take it (vLLM's gate rounds twice where
    the op's rounds once), NaN or an out off by its own size do not."""
    vars(vllm.op).update(change)
    layer, x = dsa_layer(), hidden(42)
    FORWARD(layer, None, x)
    vllm.capturing = True
    calls = len(vllm.op.calls)
    FORWARD(layer, None, x)
    assert (len(vllm.op.calls) == calls + 1) == serves


@pytest.mark.parametrize("micro", [False, True])
def test_a_step_run_as_micro_batches_keeps_vllms_combine(vllm, monkeypatch, micro):
    layer, x = dsa_layer(), hidden(28)
    FORWARD(layer, None, x)  # the eager check
    monkeypatch.setattr(ranks, "micro_batched", lambda: micro)
    vllm.capturing = True
    projections, calls = VLLMS.projections, len(vllm.op.calls)
    FORWARD(layer, None, x)
    assert len(vllm.op.calls) == calls + (0 if micro else 1)
    assert VLLMS.projections == projections + (1 if micro else 0)


@pytest.mark.parametrize("micro", [False, True])
def test_the_dsa_front_leaves_a_step_run_as_micro_batches_to_vllm(monkeypatch, micro):
    from aklr.plugins.vllm.models.kimi_k3.dsa_front import api as dsa_front

    # the first thing the front does past a step it takes is to ask whether a capture is under way
    asked = []
    monkeypatch.setattr(ranks, "micro_batched", lambda: micro)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: asked.append(True) or True)
    layer = SimpleNamespace(self_attn=SimpleNamespace(mla_attn=SimpleNamespace(indexer=object())))
    assert dsa_front.front(SimpleNamespace(layers=[layer]), 0, None, None, None, None) is None
    assert bool(asked) != micro
