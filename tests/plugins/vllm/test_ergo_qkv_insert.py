# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The front of Ergo's attention layers on vLLM (CPU): in a verify step of decode rows alone the route hands the layer's
operands to the op, then vLLM's attention the dense query without k / v; any other step, and a layer whose wqkv vLLM
did not pack, stays vLLM's. vLLM's attention context and the op are stand-ins."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo.qkv_insert import api

(CORE,) = (r.route for r in hook.routes() if r.callee == "vllm.models.ergo.amd.attention.ErgoAttention.core")
# a layer's raw cache: bf16 on a sliding-window layer, fp8's bytes on a global one
KV = {
    True: torch.zeros(4, 1, 32, 256, dtype=torch.bfloat16),
    False: torch.zeros(4, 1, 32, 256, dtype=torch.uint8),
}
SLOTS = torch.arange(7)


class Attention(SimpleNamespace):
    """vLLM's Attention as the route reads and calls it; its calls kept."""

    def __call__(self, q, k, v):
        self.calls.append((q, k, v))
        return "attention output"


def layer(sliding=True, packed=True):
    """ErgoAttention as the route reads it: an fp8 cache on a global layer (its backend's typed halves e4m3). Its
    attention's K / V scales go by vLLM's attribute names (Attention._k_scale / _v_scale); ``scales`` keeps the
    tensors the attention was given, so a test reads what it handed vLLM, not the attention's private fields."""
    typed = torch.bfloat16 if sliding else torch.float8_e4m3fn
    scales = (torch.tensor(1.0), torch.tensor(1.0))
    return SimpleNamespace(
        attn=Attention(
            calls=[],
            layer_name="layers.0.attention.attn",
            impl=SimpleNamespace(_split_kv_cache=lambda kv, use_typed: (torch.empty(0, dtype=typed),) * 2),
            **dict(zip(("_k_scale", "_v_scale"), scales, strict=True)),
        ),
        scales=scales,
        akr=SimpleNamespace(wqkv_packed=torch.zeros(1280, 8) if packed else None, is_local=sliding),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros(16, 128)) if sliding else None,
        q_norm=SimpleNamespace(weight=torch.ones(128)),
        k_norm=SimpleNamespace(weight=torch.ones(128)),
        eps=1e-12,
    )


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's attention context (the cache and the slots) and whether the step has prompt rows; the op's calls."""
    state = SimpleNamespace(decode_only=True, op=[], answer=torch.ones(7, 1024), kv=KV[True])
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.attention",
                 "vllm.models", "vllm.models.ergo", "vllm.models.ergo.amd"):  # fmt: skip
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    context = types.ModuleType("vllm.model_executor.layers.attention.attention")
    context.get_attention_context = lambda name: (None, None, state.kv, SLOTS)
    glue = types.ModuleType("vllm.models.ergo.amd.akr_attention")
    glue.decode_only = lambda name: state.decode_only
    monkeypatch.setitem(sys.modules, context.__name__, context)
    monkeypatch.setitem(sys.modules, glue.__name__, glue)

    def op(*args, **kwargs):
        state.op.append((args, kwargs))
        return state.answer

    monkeypatch.setattr(api, "ergo_qkv_norm_rope_insert", op)
    return state


def route(lyr):
    return CORE(lyr, torch.arange(7), torch.zeros(7, 8192, dtype=torch.bfloat16))


@pytest.mark.parametrize("sliding", [True, False], ids=["sliding", "global"])
def test_a_decode_step_runs_the_op_then_attention_on_the_dense_query(vllm, sliding):
    vllm.kv = KV[sliding]
    lyr = layer(sliding)
    assert route(lyr) == "attention output"
    ((args, kwargs),) = vllm.op
    assert args[2] is not None and args[3] is SLOTS
    assert (args[4] is not None) == sliding
    assert args[8].dtype == (torch.bfloat16 if sliding else torch.float8_e4m3fn) and args[8].shape == (
        4,
        1,
        32,
        256,
    )
    scales = lyr.scales
    assert all(
        s.shape == (1,) and s.data_ptr() == t.data_ptr() for s, t in zip(args[9:11], scales, strict=True)
    )
    assert kwargs == {"storage": "ergo_vllm"}
    assert lyr.attn.calls == [(vllm.answer, None, None)]


def test_a_step_with_prompt_rows_an_unpacked_wqkv_or_a_declining_op_is_vllms(vllm):
    vllm.decode_only = False
    assert route(layer()) is FallbackReason.OUT_OF_CONTRACT
    vllm.decode_only = True
    assert route(layer(packed=False)) is FallbackReason.OUT_OF_CONTRACT
    assert vllm.op == []
    vllm.answer = FallbackReason.NOT_MEASURED
    lyr = layer()
    assert route(lyr) is FallbackReason.NOT_MEASURED
    assert lyr.attn.calls == []
