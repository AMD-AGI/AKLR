###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

"""Kimi-K3's MLA layers on vLLM 0.35 from 8 rows to kimi_k3_dsa_dcp_combine_vup_gate: which steps the front route
checks and hands the op, and what stays vLLM's.

vLLM's DCP combine with the value projection, its attention around it and its gate are stand-ins on one process: the
combine's merge of every rank's partial latent is rank 2's heads of the attention output. So is the op: its out
(vLLM's combine and gate), and a verdict a test sets (``reason``) beside the real one of its contract on the call's
operands and committed schemas. The route keeps, for the process, each layer's checks by rows and requests; every
test forgets them.
"""

from __future__ import annotations

import functools
import json
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.models.kimi_k3 import dsa_attention
from aklr.plugins.vllm.models.kimi_k3.dsa_combine.contract import KIMI_K3_DSA_DCP_COMBINE_VUP_GATE as CONTRACT
from aklr.plugins.vllm.models.kimi_k3.mla_front import api as mla_front

TP, RANK, HEADS, KV, VALUE = 8, 2, 12, 512, 128
# vLLM's ROCm AITER MLA decode attends 128 heads and hands on the group's 96 of that buffer
DECODE_HEADS = 128
BF16 = torch.bfloat16
CALLS = SimpleNamespace(combines=0)


def dcp_a2a_v_up_proj_lse_reduce(cp_attn_out, cp_attn_lse, w_uv, out, cp_group, is_lse_base_on_e=True,
                                 seq_lens=None, query_start_loc=None):  # fmt: skip
    """The stand-in combine: this rank's heads of the attention output projected by their W_UV."""
    CALLS.combines += 1
    heads = w_uv[RANK * HEADS : (RANK + 1) * HEADS]
    latent = cp_attn_out[:, RANK * HEADS : (RANK + 1) * HEADS]
    out.view(cp_attn_out.shape[0], HEADS, VALUE).copy_(
        torch.einsum("thl,hlv->thv", latent.float(), heads.float())
    )


_CODEC = FastKeyCodec.from_contract(CONTRACT)
_FAST_KEY = FastKeyFnGenerator(_CODEC, None).generate()
_SERVED = {
    _CODEC.match_key(_CODEC.to_fast_key(CONTRACT.point_from_json(data, workload["axes"])))
    for path in committed_schema_paths(op_dir(CONTRACT.op_package))
    for data in [json.loads(path.read_text())]
    for workload in data["workloads"]
}


def _declined(part, lse, w_uv, gate, seq_lens, query_start_loc, tp_size=8, base_e=True, out=None):
    """The dispatcher's own reasons for the call: operands out of the contract, or no committed schema point."""
    call = {
        "part": part, "lse": lse, "w_uv": w_uv, "gate": gate, "seq_lens": seq_lens,
        "query_start_loc": query_start_loc, "tp_size": tp_size, "base_e": base_e, "out": out,
    }  # fmt: skip
    key = _FAST_KEY(call)
    if key is None:
        return FallbackReason.OUT_OF_CONTRACT
    return None if _CODEC.match_key(key) in _SERVED else FallbackReason.NO_WORKLOAD


class Op:
    """kimi_k3_dsa_dcp_combine_vup_gate as the route sees it: its dispatcher's verdict (``reason``: None serves), the
    calls it ran, and its out: vLLM's combine and gate."""

    def __init__(self):
        self.calls, self.reason = [], None

    def serving(self, *args, **kwargs):
        reason = self.reason or _declined(*args, **kwargs)
        return reason or SimpleNamespace(misc={"module_name": "tests_k3_combine_kernel.kernel"})

    def __call__(self, part, lse, w_uv, gate, seq_lens, query_start_loc, tp_size=8, base_e=True, out=None):
        reason = _declined(part, lse, w_uv, gate, seq_lens, query_start_loc, tp_size, base_e, out)
        if reason is not None:
            return reason
        self.calls.append(SimpleNamespace(part=part, gate=gate, seq_lens=seq_lens, out=out, base_e=base_e))
        core = torch.empty_like(out)
        dcp_a2a_v_up_proj_lse_reduce(part, lse, w_uv, core, None)
        CALLS.combines -= 1
        out.copy_(core * gate.sigmoid())
        return out


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's DCP ops (projecting first from 8 rows), its step timeout, its forward context (no micro-batches) and its
    aiter switch (off: the gate is ``core * sigmoid``); the op and the group its kernel sets up."""
    state = SimpleNamespace(op=Op())
    modules = {
        name: types.ModuleType(name)
        for name in ("vllm", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.ops")
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or module)
    dcp = types.ModuleType("vllm.v1.attention.ops.dcp")
    vars(dcp).update(dcp_a2a_v_up_proj_lse_reduce=dcp_a2a_v_up_proj_lse_reduce, _V_UP_PROJ_FIRST_MIN_TOKENS=8)
    envs = types.ModuleType("vllm.envs")
    envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS = 1200
    context = types.ModuleType("vllm.forward_context")
    context.is_forward_context_available = lambda: False
    aiter_ops = types.ModuleType("vllm._aiter_ops")
    aiter_ops.rocm_aiter_ops = SimpleNamespace(is_enabled=lambda: False)
    for module in (dcp, envs, context, aiter_ops):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sys.modules["vllm.v1.attention.ops"], "dcp", dcp, raising=False)
    monkeypatch.setattr(sys.modules["vllm"], "envs", envs, raising=False)
    monkeypatch.setattr(mla_front, "kimi_k3_dsa_dcp_combine_vup_gate", state.op)
    monkeypatch.setattr(dsa_attention, "kimi_k3_dsa_dcp_combine_vup_gate", state.op)
    monkeypatch.setattr(ranks, "group", lambda *args: SimpleNamespace(rank=RANK, wait_seconds=10))
    # the routes' state is by id(layer): an earlier test's layer may leave its verdict under a reused id
    mla_front.forget_combines()
    dsa_attention.forget()
    CALLS.combines = 0
    yield state
    mla_front.forget_combines()
    dsa_attention.forget()


def k3_layer():
    """A K3 MLA layer: W_UV of every rank's heads and vLLM's combine with the projection over a DCP group of TP ranks
    (this rank RANK), as the front reads them."""
    generator = torch.Generator().manual_seed(7)
    w_uv = torch.randn((TP * HEADS, KV, VALUE), generator=generator).to(BF16) * 0.05
    group = SimpleNamespace(world_size=TP, rank_in_group=RANK, cpu_group=None)
    combine = functools.partial(dcp_a2a_v_up_proj_lse_reduce, cp_group=group, is_lse_base_on_e=True)
    attention = SimpleNamespace(W_UV_dcp=w_uv, dcp_manager=SimpleNamespace(v_up_proj_combine=combine))
    return SimpleNamespace(self_attn=SimpleNamespace(mla_attn=SimpleNamespace(mla_attn=attention)))


def metadata(rows, requests):
    """A decode step's KV lengths and query offsets."""
    starts = torch.tensor([rows * s // requests for s in range(requests + 1)], dtype=torch.int32)
    return torch.ones(requests, dtype=torch.int32), starts


def step(layer, rows, requests, lengths=None, decode_heads=DECODE_HEADS, dense=False, lse_ones=False):
    """vLLM's attention of one step as the route runs it: its partials of every head, the group's of a buffer of
    ``decode_heads``' rows as AITER's decode returns them (``dense``: the same values in a tensor of their own), then
    the layer's combine with ``lengths`` (the KV lengths and query offsets vLLM hands it)."""
    generator = torch.Generator().manual_seed(rows + requests)
    part = torch.randn((rows, decode_heads, KV), generator=generator).to(BF16)[:, : TP * HEADS]
    lse = torch.randn((rows, decode_heads), generator=generator)[:, : TP * HEADS]
    if dense:
        part, lse = part.contiguous(), lse.contiguous()
    if lse_ones:  # as a decode that keeps a trailing dim of 1
        lse = lse.unsqueeze(-1)
    gate = torch.randn((rows, HEADS * VALUE), generator=generator).to(BF16)
    attention_of = layer.self_attn.mla_attn.mla_attn
    lens, starts = metadata(rows, requests) if lengths is None else lengths

    def attention():
        out = torch.empty(rows, HEADS * VALUE, dtype=BF16)
        attention_of.dcp_manager.v_up_proj_combine(
            part, lse, attention_of.W_UV_dcp, out, seq_lens=lens, query_start_loc=starts
        )
        return out

    return attention, gate, lens


def vllms_value(attention, gate):
    return attention() * gate.sigmoid()


@pytest.mark.parametrize(
    ("rows", "requests", "taken"),
    [(5, 1, False), (8, 2, True), (10, 2, True), (14, 2, False), (15, 3, False), (21, 3, False)],
)
def test_the_eager_check_takes_the_rows_vllm_projects_first_that_the_schemas_hold(
    vllm, rows, requests, taken
):
    layer = k3_layer()
    assert mla_front.check_combine(layer, rows, *metadata(rows, requests), DECODE_HEADS) is taken
    if not taken:
        assert not vllm.op.calls
        return
    [call] = vllm.op.calls
    assert call.part.shape == (rows, TP * HEADS, KV)
    # laid out as the decode returns them, so the check runs the op on the served layout
    assert call.part.stride() == (DECODE_HEADS * KV, KV, 1)
    assert call.seq_lens.shape == (requests,)
    assert call.base_e


def test_a_capture_hands_the_op_a_checked_shape_and_restores_the_combine(vllm):
    layer = k3_layer()
    combine = layer.self_attn.mla_attn.mla_attn.dcp_manager.v_up_proj_combine
    assert mla_front.check_combine(layer, 10, *metadata(10, 2))
    attention, gate, lens = step(layer, 10, 2)
    theirs = vllms_value(attention, gate)
    vllm.op.calls.clear()
    CALLS.combines = 0
    ours = mla_front.combined_core(layer, attention, gate, lens)
    [call] = vllm.op.calls
    assert CALLS.combines == 0, "vLLM's combine ran beside the op"
    assert call.out.data_ptr() == ours.data_ptr()
    torch.testing.assert_close(ours, theirs, rtol=0, atol=0)
    assert layer.self_attn.mla_attn.mla_attn.dcp_manager.v_up_proj_combine is combine


@pytest.mark.parametrize(("rows", "requests"), [(10, 5), (14, 2), (5, 1)])
def test_a_shape_no_eager_call_checked_stays_vllms(vllm, rows, requests):
    layer = k3_layer()
    assert mla_front.check_combine(layer, 10, *metadata(10, 2))
    attention, gate, lens = step(layer, rows, requests)
    theirs = vllms_value(attention, gate)
    vllm.op.calls.clear()
    torch.testing.assert_close(mla_front.combined_core(layer, attention, gate, lens), theirs, rtol=0, atol=0)
    assert not vllm.op.calls


def test_a_combine_of_other_operands_than_the_checked_ones_is_vllms(vllm):
    layer = k3_layer()
    assert mla_front.check_combine(layer, 10, *metadata(10, 2))
    # the key says 2 requests, the combine is handed 5: no launch on a shape the ranks did not agree on
    attention, gate, _ = step(layer, 10, 5)
    theirs = vllms_value(attention, gate)
    vllm.op.calls.clear()
    ours = mla_front.combined_core(layer, attention, gate, torch.ones(2, dtype=torch.int32))
    assert not vllm.op.calls
    torch.testing.assert_close(ours, theirs, rtol=0, atol=0)


def test_a_declined_check_keeps_the_layer_vllms(vllm):
    layer = k3_layer()
    vllm.op.reason = FallbackReason.NO_WORKLOAD
    assert not mla_front.check_combine(layer, 10, *metadata(10, 2))
    attention, gate, lens = step(layer, 10, 2)
    theirs = vllms_value(attention, gate)
    torch.testing.assert_close(mla_front.combined_core(layer, attention, gate, lens), theirs, rtol=0, atol=0)
    assert not vllm.op.calls


def test_a_layer_that_cannot_say_its_operands_keeps_vllms(vllm):
    broken = SimpleNamespace(self_attn=SimpleNamespace(mla_attn=None))
    assert not mla_front.check_combine(broken, 10, *metadata(10, 2))
    attention, gate, lens = step(k3_layer(), 10, 2)
    torch.testing.assert_close(
        mla_front.combined_core(broken, attention, gate, lens), vllms_value(attention, gate), rtol=0, atol=0
    )
    assert not vllm.op.calls


def test_an_out_far_from_vllms_keeps_vllms(vllm, monkeypatch):
    def far(part, lse, w_uv, gate, seq_lens, query_start_loc, tp_size=8, base_e=True, out=None):
        return out.fill_(1.0)

    far.serving = vllm.op.serving
    monkeypatch.setattr(dsa_attention, "kimi_k3_dsa_dcp_combine_vup_gate", far)
    layer = k3_layer()
    assert not mla_front.check_combine(layer, 10, *metadata(10, 2))


@pytest.mark.parametrize("dense", [False, True])
def test_a_capture_takes_the_op_on_the_partials_as_the_decode_returns_them_or_dense_to_the_same_bits(
    vllm, dense
):
    layer = k3_layer()
    assert mla_front.check_combine(layer, 10, *metadata(10, 2), DECODE_HEADS)
    outs = []
    for is_dense in (dense, True):
        attention, gate, lens = step(layer, 10, 2, dense=is_dense)
        vllm.op.calls.clear()
        CALLS.combines = 0
        outs.append(mla_front.combined_core(layer, attention, gate, lens))
        assert len(vllm.op.calls) == 1
        assert CALLS.combines == 0, "vLLM's combine ran beside the op"
    torch.testing.assert_close(outs[0], outs[1], rtol=0, atol=0)


def test_a_capture_takes_the_op_on_an_lse_with_a_trailing_dim_of_one(vllm):
    layer = k3_layer()
    assert mla_front.check_combine(layer, 10, *metadata(10, 2), DECODE_HEADS)
    attention, gate, lens = step(layer, 10, 2, lse_ones=True)
    vllm.op.calls.clear()
    CALLS.combines = 0
    mla_front.combined_core(layer, attention, gate, lens)
    assert len(vllm.op.calls) == 1
    assert CALLS.combines == 0, "vLLM's combine ran beside the op"


@pytest.mark.parametrize("marked", [False, True])
def test_the_op_takes_strided_partials_only_on_the_strided_variant(marked):
    part = torch.zeros((10, DECODE_HEADS, KV), dtype=BF16)[:, : TP * HEADS]
    if marked:
        part.is_strided_rows = True
    lse = torch.zeros(10, DECODE_HEADS)[:, : TP * HEADS]
    lens, starts = metadata(10, 2)
    w_uv = torch.zeros((TP * HEADS, KV, VALUE), dtype=BF16)
    gate = torch.zeros((10, HEADS * VALUE), dtype=BF16)
    assert _declined(part, lse, w_uv, gate, lens, starts) == (
        None if marked else FallbackReason.OUT_OF_CONTRACT
    )


@pytest.mark.parametrize("micro", [False, True])
def test_the_front_leaves_a_step_run_as_micro_batches_to_vllm(vllm, monkeypatch, micro):
    context = sys.modules["vllm.forward_context"]
    context.is_forward_context_available = lambda: True
    context.get_forward_context = lambda: SimpleNamespace(ubatch_slices=[slice(0, 5)] if micro else None)
    asked = []
    # a capture: past the micro-batch check the front asks this and, the layer unknown to it, leaves it to vLLM
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: asked.append(True) or True)
    layer = SimpleNamespace(self_attn=SimpleNamespace(mla_attn=None))
    assert mla_front.front(SimpleNamespace(layers=[layer]), 0, None, None, None, None) is None
    # one buffer a card: a step run as micro-batches is vLLM's before the front asks anything of the step
    assert asked == ([] if micro else [True])


@pytest.fixture
def mla_classes():
    """vLLM's own MLA metadata classes (ROCm AITER's), where vLLM is installed."""
    return pytest.importorskip("vllm.v1.attention.backends.mla.rocm_aiter_mla")


def decode_step(classes, rows, requests):
    """A decode step's metadata as vLLM builds it: its offsets buffer longer than the requests (a graph's), the KV
    lengths on the decode metadata."""
    starts = torch.tensor([rows * s // requests for s in range(requests + 1)] + [rows] * 3, dtype=torch.int32)
    decode = classes.AiterMLADecodeMetadata(
        block_table=torch.zeros((requests, 4), dtype=torch.int32),
        seq_lens=torch.full((requests,), 100, dtype=torch.int32),
        dcp_tot_seq_lens=torch.full((requests,), 800, dtype=torch.int32),
    )
    return classes.AiterMLAMetadata(
        num_reqs=requests,
        max_query_len=rows // requests,
        max_seq_len=1000,
        num_actual_tokens=rows,
        query_start_loc=starts,
        slot_mapping=torch.zeros(rows, dtype=torch.int64),
        num_decodes=requests,
        num_decode_tokens=rows,
        num_prefills=0,
        decode=decode,
    )


def test_vllms_metadata_hands_the_route_its_lengths_and_a_capture_takes_the_op(mla_classes, vllm):
    layer = k3_layer()
    md = decode_step(mla_classes, 10, 2)
    lens, starts = mla_front.kv_lengths(md)
    assert lens is md.decode.seq_lens
    assert starts.tolist() == [0, 5, 10]
    assert mla_front.check_combine(layer, 10, lens, starts)
    assert len(vllm.op.calls) == 1
    # the capture: vLLM's attention hands its combine what it reads off the same metadata
    attention, gate, _ = step(layer, 10, 2, (md.decode.seq_lens, md.query_start_loc[: md.num_decodes + 1]))
    theirs = vllms_value(attention, gate)
    vllm.op.calls.clear()
    CALLS.combines = 0
    ours = mla_front.combined_core(layer, attention, gate, lens)
    [call] = vllm.op.calls
    assert CALLS.combines == 0, "vLLM's combine ran beside the op"
    assert call.out.data_ptr() == ours.data_ptr()
    torch.testing.assert_close(ours, theirs, rtol=0, atol=0)


def test_metadata_without_the_lengths_raises_rather_than_reads_none():
    md = SimpleNamespace(decode=SimpleNamespace(), query_start_loc=torch.zeros(3), num_decodes=2)
    with pytest.raises(AttributeError):
        mla_front.kv_lengths(md)
