# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA indexer on vLLM 0.35 (KimiK3DSAIndexer.forward) to kimi_k3_dsa_indexer_kv: which calls it takes,
what it hands the op, what vLLM's forward then sees, and what stays vLLM's.

vLLM's forward, its ReplicatedLinear layers and the op are stand-ins. The route keeps, for the process, its check's
verdict by a step's rows; every test uses rows of its own."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.dsa_indexer_kv import api

CALLEE = "vllm.models.kimi_k3.amd.dsa.KimiK3DSAIndexer.forward"
(FORWARD,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

HIDDEN, K_DIM, V_HEADS, Q_RANK = 7168, 128, 32, 64
BF16 = torch.bfloat16


class Linear(torch.nn.Module):
    """An unquantized, bias-free ReplicatedLinear (vLLM 0.35 builds the indexer's so) as the route and vLLM's forward
    see it: its weight and its output, its calls counted."""

    def __init__(self, columns, width, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter((torch.randn(columns, width, generator=generator) * 0.02).to(BF16))
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return (x.float() @ self.weight.float().mT).to(BF16), None


class Indexer(torch.nn.Module):
    """KimiK3DSAIndexer as the route sees it: the three projections and the indexer's sizes."""

    def __init__(self):
        super().__init__()
        self.wq_index = Linear(4 * K_DIM, Q_RANK, seed=1)
        self.wk_index = Linear(K_DIM, HIDDEN, seed=2)
        self.wv_index = Linear(V_HEADS, HIDDEN, seed=3)
        self.index_head_dim, self.index_num_heads = K_DIM, V_HEADS


def vllms_forward(self, hidden_states, index_q_input, positions=None, rotary_emb=None):
    """vLLM's indexer forward as far as the route's projections go: the query, the normed key, the heads' weights."""
    index_q = self.wq_index(index_q_input)[0]
    index_k = torch.nn.functional.layer_norm(self.wk_index(hidden_states)[0].float(), (K_DIM,)).to(BF16)
    index_v = self.wv_index(hidden_states)[0]
    return SimpleNamespace(q=index_q, k=index_k, v=index_v, wk=self.wk_index, wv=self.wv_index)


class Op:
    """kimi_k3_dsa_indexer_kv as the route sees it: its calls, and its k and v (their product, rounded), or
    ``reason``, the dispatcher's; ``off`` moves its k, ``v_off`` its v."""

    def __init__(self):
        self.calls, self.reason, self.off, self.v_off = [], None, 0.0, 0.0

    def __call__(self, x, wk, wv):
        self.calls.append(SimpleNamespace(x=x, wk=wk, wv=wv))
        if self.reason is not None:
            return self.reason
        k = (x.float() @ wk.float().mT + self.off).to(BF16)
        return k, (x.float() @ wv.float().mT + self.v_off).to(BF16)


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's forward (``original``), no graph being captured (``capturing``); the op (its committed schemas serve a
    decode step's rows, 7 a request)."""
    state = SimpleNamespace(capturing=False, op=Op())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    monkeypatch.setattr(api, "original", lambda route: vllms_forward)
    monkeypatch.setattr(api, "kimi_k3_dsa_indexer_kv", state.op)
    return state


def step(rows):
    generator = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, HIDDEN, generator=generator).to(BF16)
    return x, torch.randn(rows, Q_RANK, generator=generator).to(BF16)


def test_a_capture_at_rows_an_eager_call_checked_gives_vllms_forward_the_ops_k_and_v(vllm):
    """At rows an eager call checked, a capture runs the op on the rows and both weights, and vLLM's forward takes
    its k and v in place of wk_index's and wv_index's GEMMs (wq_index still its own); the layers are the indexer's
    again after the call."""
    indexer = Indexer()
    wk, wv = indexer.wk_index, indexer.wv_index
    x, q_c = step(7)
    theirs = vllms_forward(indexer, x, q_c)
    FORWARD(indexer, x, q_c)
    vllm.capturing = True
    gemms, calls = wk.calls + wv.calls, len(vllm.op.calls)
    ours = FORWARD(indexer, x, q_c)
    assert wk.calls + wv.calls == gemms and len(vllm.op.calls) == calls + 1
    call = vllm.op.calls[-1]
    assert call.x is x and call.wk is wk.weight and call.wv is wv.weight
    assert torch.equal(ours.k, theirs.k) and torch.equal(ours.v, theirs.v) and torch.equal(ours.q, theirs.q)
    assert indexer.wk_index is wk and indexer.wv_index is wv


def test_the_first_eager_call_at_a_count_of_rows_checks_the_op_and_is_vllms(vllm):
    """An eager call is vLLM's own; the first at a count of rows also runs the op on its rows (its check, which warms
    its Point for the captures)."""
    indexer = Indexer()
    x, q_c = step(14)
    assert FORWARD(indexer, x, q_c) is FallbackReason.NOT_WARMED
    assert len(vllm.op.calls) == 1 and vllm.op.calls[0].x is x
    FORWARD(indexer, *step(14))
    assert len(vllm.op.calls) == 1


def test_rows_no_eager_call_checked_stay_vllms_in_a_capture(vllm):
    vllm.capturing = True
    assert FORWARD(Indexer(), *step(21)) is FallbackReason.NOT_WARMED
    assert vllm.op.calls == []


@pytest.mark.parametrize(
    ("rows", "op", "reason"),
    [
        (28, {"off": 1.0}, FallbackReason.NOT_WARMED),
        (35, {"reason": FallbackReason.NO_WORKLOAD}, FallbackReason.NOT_WARMED),
        (56, {"v_off": float("nan")}, FallbackReason.NOT_WARMED),
    ],
    ids=["k_not_vllms", "the_dispatcher_declines", "v_nan"],
)
def test_rows_whose_check_failed_stay_vllms_in_a_capture(vllm, rows, op, reason):
    vars(vllm.op).update(op)
    indexer = Indexer()
    FORWARD(indexer, *step(rows))
    vllm.capturing = True
    calls = len(vllm.op.calls)
    assert FORWARD(indexer, *step(rows)) is reason
    assert len(vllm.op.calls) == calls


def test_a_capture_the_dispatcher_declines_leaves_the_layers_alone(vllm):
    indexer = Indexer()
    FORWARD(indexer, *step(42))
    vllm.capturing = True
    vllm.op.reason = FallbackReason.NOT_WARMED
    wk, wv = indexer.wk_index, indexer.wv_index
    assert FORWARD(indexer, *step(42)) is FallbackReason.NOT_WARMED
    assert indexer.wk_index is wk and indexer.wv_index is wv


def test_rows_the_op_does_not_serve_go_back_to_vllm(vllm):
    x, q_c = step(5)
    assert FORWARD(Indexer(), x, q_c) is FallbackReason.NO_WORKLOAD
    assert vllm.op.calls == []
