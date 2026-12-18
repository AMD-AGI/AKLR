# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA layers on vLLM 0.35 (MultiHeadLatentAttentionWrapper.forward, sparse with an output gate) to
kimi_k3_mla_vc_output_gate: which calls it takes, what it hands the op, and what stays vLLM's.

vLLM's MLA attention, its DCP combine with the value projection and the wrapper's gate are stand-ins on one process:
the combine's merge of every rank's partial latent is rank 2's heads of the attention output. The route keeps, for
the process, each layer's operands and its TP group's verdict by rows; every test makes layers of its own."""

import enum
import functools
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3 import dsa_attention

CALLEE = "vllm.model_executor.layers.mla.MultiHeadLatentAttentionWrapper.forward"
(FORWARD,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

TP, RANK, HEADS, KV, VALUE, ROWS = 8, 2, 12, 512, 128, 7
BF16 = torch.bfloat16


def merged(cp_attn_out):
    """The stand-in merge of every rank's partial latent: this rank's heads of the attention output."""
    return cp_attn_out[:, RANK * HEADS : (RANK + 1) * HEADS]


def dcp_a2a_lse_reduce(cp_attn_out, cp_attn_lse, cp_group, is_lse_base_on_e=True, seq_lens=None,
                       query_start_loc=None, out=None):  # fmt: skip
    out.copy_(merged(cp_attn_out))


def dcp_a2a_v_up_proj_lse_reduce(cp_attn_out, cp_attn_lse, w_uv, out, cp_group, is_lse_base_on_e=True,
                                 seq_lens=None, query_start_loc=None):  # fmt: skip
    VLLMS.projections += 1
    heads = w_uv[RANK * HEADS : (RANK + 1) * HEADS]
    rows = cp_attn_out.shape[0]
    torch.bmm(merged(cp_attn_out).transpose(0, 1), heads, out=out.view(rows, HEADS, VALUE).transpose(0, 1))


VLLMS = SimpleNamespace(projections=0)


def vllms_forward(self, positions, hidden_states, llama_4_scaling=None, skip_o_proj=False):
    """vLLM 0.35's wrapper forward as the route sees it: the attention's partial latent of every head (a function of
    the input), its combine with the value projection into the output, the gate, o_proj."""
    rows = hidden_states.shape[0]
    generator = torch.Generator().manual_seed(int(hidden_states.float().sum().item() * 100) % 2**31)
    cp_attn_out = torch.randn((rows, TP * HEADS, KV), generator=generator).to(BF16)
    lse = torch.zeros(rows, TP * HEADS)
    out = torch.empty(rows, HEADS * VALUE, dtype=BF16)
    self.mla_attn.dcp_manager.v_up_proj_combine(cp_attn_out, lse, self.mla_attn.W_UV_dcp, out)
    if self.g_proj is not None:
        out = out * self.g_proj(hidden_states)[0].sigmoid()
    return out if skip_o_proj else self.o_proj(out)[0]


class Op:
    """kimi_k3_mla_vc_output_gate as the route sees it: its calls, and its out by the contract's arithmetic."""

    def __init__(self):
        self.calls = []

    def __call__(self, latent, vc_weight, gate):
        self.calls.append(SimpleNamespace(latent=latent, vc_weight=vc_weight, gate=gate))
        rows = latent.shape[0]
        core = torch.einsum("thl,hvl->thv", latent.float(), vc_weight.float()).to(BF16).reshape(rows, -1)
        return core * gate.sigmoid()


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's DCP ops, its wrapper's forward (``original``), no graph being captured (``capturing``; a capture is a
    FULL graph's unless a test sets ``mode``), no CPU group collective unless a test sets ``gathered`` (each rank's
    verdict); the op."""
    modes = enum.Enum("CUDAGraphMode", "NONE PIECEWISE FULL")
    state = SimpleNamespace(capturing=False, gathered=None, modes=modes, mode=modes.FULL)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    dcp = types.ModuleType("vllm.v1.attention.ops.dcp")
    dcp.dcp_a2a_lse_reduce = dcp_a2a_lse_reduce
    dcp.dcp_a2a_v_up_proj_lse_reduce = dcp_a2a_v_up_proj_lse_reduce
    for name in ("vllm", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.ops.dcp", dcp)
    monkeypatch.setattr(sys.modules["vllm.v1.attention.ops"], "dcp", dcp, raising=False)
    config = types.ModuleType("vllm.config")
    config.CUDAGraphMode = modes
    forward_context = types.ModuleType("vllm.forward_context")
    forward_context.is_forward_context_available = lambda: True
    forward_context.get_forward_context = lambda: SimpleNamespace(cudagraph_runtime_mode=state.mode)
    monkeypatch.setitem(sys.modules, "vllm.config", config)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", forward_context)
    monkeypatch.setattr(dsa_attention, "original", lambda route: vllms_forward)

    def all_gather_object(out, obj, group=None):
        out[:] = state.gathered or [obj] * len(out)

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: TP)
    state.op = Op()
    monkeypatch.setattr(dsa_attention, "kimi_k3_mla_vc_output_gate", state.op)
    # the route's state is by id(wrapper): a layer of an earlier test may leave its verdict under a reused id
    dsa_attention.forget()
    VLLMS.projections = 0
    yield state
    dsa_attention.forget()


def dsa_layer(cpu_group=None, gate=True, sparse=True):
    """A DSA layer's wrapper: W_UV of every rank's heads, vLLM's combine with the projection over a DCP group of TP
    ranks (this rank RANK), a gate, an o_proj that doubles its input."""
    generator = torch.Generator().manual_seed(7)
    w_uv = torch.randn((TP * HEADS, KV, VALUE), generator=generator).to(BF16) * 0.05
    g_weight = torch.randn((HEADS * VALUE, 16), generator=generator).to(BF16)
    group = SimpleNamespace(world_size=TP, rank_in_group=RANK, cpu_group=cpu_group)
    combine = functools.partial(dcp_a2a_v_up_proj_lse_reduce, cp_group=group, is_lse_base_on_e=True)
    return SimpleNamespace(
        is_sparse=sparse,
        g_proj=(lambda x: (x @ g_weight.t(), None)) if gate else None,
        o_proj=lambda t: (t * 2, None),
        mla_attn=SimpleNamespace(W_UV_dcp=w_uv, dcp_manager=SimpleNamespace(v_up_proj_combine=combine)),
    )


def hidden(rows=ROWS):
    return torch.randn((rows, 16), generator=torch.Generator().manual_seed(rows)).to(BF16)


@pytest.mark.parametrize(("rows", "size"), [(7, 8), (21, 32)])
def test_a_capture_runs_a_checked_layers_merged_latent_through_the_op(vllm, rows, size):
    """At a count of rows an eager call checked, a capture takes the layer: its combine merges the latent alone
    (vLLM's projection not run) into the first rows of a latent of the op's next schedule's rows, the op takes that
    latent, this rank's heads of W_UV as [heads, 128, 512] and the gate in the first rows of as many; the first rows
    of its out are o_proj's input. The combine is vLLM's again after the call."""
    layer, x = dsa_layer(), hidden(rows)
    combine = layer.mla_attn.dcp_manager.v_up_proj_combine
    theirs = FORWARD(layer, None, x)
    vllm.capturing = True
    projections, calls = VLLMS.projections, len(vllm.op.calls)
    out = FORWARD(layer, None, x)
    assert VLLMS.projections == projections and len(vllm.op.calls) == calls + 1
    call = vllm.op.calls[-1]
    heads = layer.mla_attn.W_UV_dcp[RANK * HEADS : (RANK + 1) * HEADS]
    assert torch.equal(call.vc_weight, heads.transpose(1, 2)) and call.vc_weight.is_contiguous()
    assert call.latent.shape == (size, HEADS, KV) and call.gate.shape == (size, HEADS * VALUE)
    assert torch.equal(call.gate[:rows], layer.g_proj(x)[0])
    torch.testing.assert_close(out, theirs, rtol=2**-6, atol=2**-6)
    assert layer.mla_attn.dcp_manager.v_up_proj_combine is combine


def test_the_first_eager_call_at_a_count_of_rows_checks_the_op_and_is_vllms(vllm):
    """An eager call is vLLM's; the first at a count of rows the op serves also runs the op once on fresh operands
    at its padded rows (its check, which warms its Point for the captures)."""
    layer, x = dsa_layer(), hidden()
    assert torch.equal(FORWARD(layer, None, x), vllms_forward(layer, None, x))
    assert len(vllm.op.calls) == 1 and vllm.op.calls[0].latent.shape == (8, HEADS, KV)
    FORWARD(layer, None, x)
    assert len(vllm.op.calls) == 1


def test_a_piecewise_capture_keeps_vllms_projection_and_gate(vllm):
    """A PIECEWISE graph replays vLLM's attention, and with it the layer's combine, in an eager break outside the
    graph, where the route's merge is gone: its capture keeps vLLM's combine with the projection and the gate, at rows
    an eager call checked too."""
    layer, x = dsa_layer(), hidden()
    FORWARD(layer, None, x)
    vllm.capturing, vllm.mode = True, vllm.modes.PIECEWISE
    calls, projections = len(vllm.op.calls), VLLMS.projections
    assert torch.equal(FORWARD(layer, None, x), vllms_forward(layer, None, x))
    assert len(vllm.op.calls) == calls and VLLMS.projections == projections + 2


def test_rows_no_eager_call_checked_stay_vllms_in_a_capture(vllm):
    """A capture asks the TP group nothing: a count of rows no eager call checked stays vLLM's."""
    layer, x = dsa_layer(cpu_group="the TP group's CPU group"), hidden()
    vllm.capturing = True
    vllm.gathered = ["a gather inside a capture"]
    assert torch.equal(FORWARD(layer, None, x), vllms_forward(layer, None, x))
    assert vllm.op.calls == []


def test_a_check_any_rank_failed_keeps_the_layer_vllms(vllm):
    """The TP group agrees on the check: one rank's failure keeps every rank's layer on vLLM's projection (from 8
    rows the merge the op takes is not vLLM's, so every rank runs the same one)."""
    layer, x = dsa_layer(cpu_group="the TP group's CPU group"), hidden()
    vllm.gathered = [True] * (TP - 1) + [False]
    FORWARD(layer, None, x)
    vllm.capturing = True
    calls = len(vllm.op.calls)
    assert torch.equal(FORWARD(layer, None, x), vllms_forward(layer, None, x))
    assert len(vllm.op.calls) == calls


def test_skip_o_proj_hands_o_projs_input_back(vllm):
    layer, x = dsa_layer(), hidden()
    FORWARD(layer, None, x)
    vllm.capturing = True
    torch.testing.assert_close(
        FORWARD(layer, None, x, skip_o_proj=True), vllms_forward(layer, None, x, skip_o_proj=True), rtol=2**-6,
        atol=2**-6,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"gate": False}, FallbackReason.OUT_OF_CONTRACT),
        ({"sparse": False}, FallbackReason.OUT_OF_CONTRACT),
        ({"rows": 30}, FallbackReason.NO_WORKLOAD),
    ],
    ids=["no_gate", "not_sparse", "rows_neither_op_serves"],
)
def test_what_is_not_a_served_dsa_step_goes_back_to_vllm(vllm, change, reason):
    layer = dsa_layer(gate=change.get("gate", True), sparse=change.get("sparse", True))
    assert FORWARD(layer, None, hidden(change.get("rows", ROWS))) is reason
    assert vllm.op.calls == []
