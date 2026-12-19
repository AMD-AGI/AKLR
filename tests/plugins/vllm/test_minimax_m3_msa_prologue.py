# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MSA prologue on vLLM (MiniMaxM3SparseAttention.forward, its AITER path) to AKLR's
minimax_m3_msa_prologue: what the route hands the op, the rest of the forward it runs as vLLM does, vLLM's own call
where the op declines, and which layers stay vLLM's whole."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.msa_prologue import api
from aklr.plugins.vllm.models.minimax_m3.msa_prologue.contract import MINIMAX_M3_MSA_PROLOGUE

CALLEE = "vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention.forward"
(FORWARD,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
LAYER = "model.layers.3.self_attn.attn"
INDEX = f"{LAYER}.indexer"
HEADS, DIM, TOKENS = 16, 128, 6
FP8 = torch.float8_e4m3fn


class Op:
    """The op as the route sees it: its calls recorded, each answered as ``reason`` says (None: served)."""

    def __init__(self, reason=None):
        self.reason, self.calls = reason, []

    def __call__(self, **call):
        self.calls.append(call)
        return self.reason if self.reason is not None else (call["q"], call["index_q"])


class Recorder:
    """Calls by name, in order."""

    def __init__(self):
        self.calls = []

    def record(self, name, result=None):
        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return result(*args) if result is not None else None

        return call

    def names(self):
        return [name for name, _, _ in self.calls]


def layer_step(heads=HEADS):
    """A sparse layer of MiniMax-M3 at TP4 (``heads`` 16; 8 at TP8) on vLLM's AITER sparse attend (fp8 KV in the
    shuffled page-16 layout, fp8 index cache) and its forward context: one rank's fused qkv projection, norms, rotary
    table, caches and slots."""
    gen = torch.Generator().manual_seed(0)
    calls = Recorder()
    qkv = torch.randn(TOKENS, (heads + 4) * DIM, generator=gen).bfloat16()
    kv = torch.randn(6, 2, 128, 128, generator=gen).to(FP8)
    k_cache, v_cache = kv.view(96, 1, 8, 16, 16), kv.view(96, 1, 1, 128, 16)[8:]
    index_cache = SimpleNamespace(
        prefix=INDEX, kv_cache=torch.randn(4, 128, DIM, generator=gen).to(FP8), dtype=FP8
    )
    slots = torch.arange(TOKENS, dtype=torch.int64)
    page16 = slots + 1000
    calls.qkv, calls.page16, calls.kv, calls.views = qkv, page16, kv, (k_cache, v_cache)
    calls.scales = (torch.tensor(0.5), torch.tensor(2.0))

    def norm():
        return SimpleNamespace(weight=torch.randn(DIM, generator=gen).bfloat16(), variance_epsilon=1e-6)

    layer = SimpleNamespace(
        layer_name=LAYER,
        num_heads=heads,
        num_kv_heads=1,
        num_idx_heads=1,
        head_dim=DIM,
        idx_head_dim=DIM,
        q_size=heads * DIM,
        index_q_size=DIM,
        kv_cache_dtype="fp8",
        use_nvfp4_kv=False,
        use_aiter_sparse_pa=True,
        skip_index_topk=False,
        indexer_cp=False,
        indexer=SimpleNamespace(index_cache=index_cache),
        q_norm=norm(),
        k_norm=norm(),
        index_q_norm=norm(),
        index_k_norm=norm(),
        rotary_emb=SimpleNamespace(
            cos_sin_cache=torch.randn(4096, 64, generator=gen).bfloat16(), rotary_dim=64, is_neox_style=True
        ),
        _k_scale=calls.scales[0],
        _v_scale=calls.scales[1],
        qkv_proj=calls.record("qkv_proj", lambda hidden: (qkv, None)),
        get_aiter_sparse_pa_kv_cache=calls.record("kv views", lambda: (k_cache, v_cache)),
        _get_aiter_sparse_pa_slot_mapping=calls.record("page16", lambda slots, k, v: page16),
        _run_attention=calls.record("attention", lambda q, index_q, output: output),
        o_proj=calls.record("o_proj", lambda x: (SimpleNamespace(projected=x), None)),
    )
    context = SimpleNamespace(slot_mapping={LAYER: slots, INDEX: slots + 7})
    tensors = {
        "positions": torch.randint(0, 4096, (TOKENS,), dtype=torch.int64, generator=gen),
        "hidden_states": torch.randn(TOKENS, 64, generator=gen).bfloat16(),
    }
    return layer, context, tensors, calls


@pytest.fixture
def vllm_modules(monkeypatch):
    """vLLM's forward context and its AITER ops, as the route imports them."""

    def install(context, calls, enabled=True):
        forward_context = ModuleType("vllm.forward_context")
        forward_context.get_forward_context = lambda: context
        aiter_ops = ModuleType("vllm._aiter_ops")
        aiter_ops.rocm_aiter_ops = SimpleNamespace(
            fused_qknorm_idxrqknorm_enabled=lambda dtype, k_scale, v_scale: enabled,
            fused_qknorm_idxrqknorm=calls.record("aiter prologue"),
        )
        monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
        monkeypatch.setitem(sys.modules, forward_context.__name__, forward_context)
        monkeypatch.setitem(sys.modules, aiter_ops.__name__, aiter_ops)

    return install


@pytest.fixture
def op(monkeypatch):
    """The op stood in, served unless a test says otherwise."""
    stand_in = Op()
    monkeypatch.setattr(api, "minimax_m3_msa_prologue", stand_in)
    return stand_in


def test_the_route_is_declared_on_vllm_0_35():
    (declared,) = (declared for declared in hook.routes() if declared.callee == CALLEE)
    assert declared.caller == "vllm.models.minimax_m3.amd.model.MiniMaxM3DecoderLayer.forward"
    assert declared.versions == ("0.35.0",)


def test_the_route_takes_vllms_parameters():
    # vLLM 0.35.0's MiniMaxM3SparseAttention.forward
    assert list(inspect.signature(FORWARD).parameters) == ["self", "positions", "hidden_states"]


def test_a_served_step_hands_the_op_views_of_vllms_tensors(op, vllm_modules):
    """No copy: vLLM's qkv, weights, rotary table, positions, page-16 and index slots, the KV cache as its blocks, the
    index cache and the scales as one-element views; the op writes q and index_q, which the attention then reads;
    vLLM's prologue never runs."""
    layer, context, tensors, calls = layer_step()
    vllm_modules(context, calls)
    result = FORWARD(layer, **tensors)
    assert calls.names() == ["qkv_proj", "kv views", "page16", "attention", "o_proj"]
    (call,) = op.calls
    assert call["qkv"] is calls.qkv and call["positions"] is tensors["positions"]
    assert call["q_norm_weight"] is layer.q_norm.weight and call["k_norm_weight"] is layer.k_norm.weight
    assert call["index_q_norm_weight"] is layer.index_q_norm.weight
    assert call["index_k_norm_weight"] is layer.index_k_norm.weight
    assert call["cos_sin_cache"] is layer.rotary_emb.cos_sin_cache and call["eps"] == 1e-6
    (_, (slots, _, _), _) = calls.calls[2]
    assert slots is context.slot_mapping[LAYER]
    assert call["slot_mapping"] is calls.page16 and call["index_slot_mapping"] is context.slot_mapping[INDEX]
    assert call["kv_cache"].shape == (6, 2, 128, 128) and call["kv_cache"].data_ptr() == calls.kv.data_ptr()
    assert call["index_k_cache"] is layer.indexer.index_cache.kv_cache
    assert call["k_scale"].shape == (1,) and call["k_scale"].data_ptr() == calls.scales[0].data_ptr()
    assert call["v_scale"].shape == (1,) and call["v_scale"].data_ptr() == calls.scales[1].data_ptr()
    assert call["q"].shape == (TOKENS, HEADS, DIM) and call["q"].dtype == torch.bfloat16
    assert call["index_q"].shape == (TOKENS, DIM) and call["index_q"].dtype == FP8
    (_, (q, index_q, output), _) = calls.calls[3]
    assert q.shape == (TOKENS, HEADS * DIM) and q.data_ptr() == call["q"].data_ptr()
    assert index_q is call["index_q"] and output.shape == q.shape
    assert result.projected is output


@pytest.mark.parametrize("heads", [16, 8], ids=["tp4", "tp8"])
def test_the_operands_are_a_point_of_the_contract(op, vllm_modules, heads):
    """vLLM's tensors as the route hands them over key a Point: their shapes, dtypes and strides are the contract's,
    at TP4 (16 query heads a rank) and TP8 (8, the KV and index heads one a rank as at TP4)."""
    layer, context, tensors, calls = layer_step(heads)
    vllm_modules(context, calls)
    FORWARD(layer, **tensors)
    (call,) = op.calls
    assert call["q"].shape == (TOKENS, heads, DIM) and call["qkv"].shape == (TOKENS, (heads + 4) * DIM)
    fast_key = FastKeyFnGenerator(
        FastKeyCodec.from_contract(MINIMAX_M3_MSA_PROLOGUE), torch.device("cpu")
    ).generate()
    assert fast_key(call) is not None


@pytest.mark.parametrize("heads", [16, 8], ids=["tp4", "tp8"])
def test_a_declined_step_runs_vllms_aiter_prologue_then_the_rest(op, vllm_modules, heads):
    """vLLM's own AITER call, with its arguments, into the same q and index_q; then the attention and o_proj."""
    layer, context, tensors, calls = layer_step(heads)
    vllm_modules(context, calls)
    op.reason = FallbackReason.NO_WORKLOAD
    result = FORWARD(layer, **tensors)
    (asked,) = op.calls
    assert calls.names() == ["qkv_proj", "kv views", "page16", "aiter prologue", "attention", "o_proj"]
    (_, args, kwargs) = calls.calls[3]
    assert args[0] is asked["qkv"] and args[4] is tensors["positions"]
    assert args[5:9] == (heads, 1, 64, 1e-6) and args[13] == "fp8"
    assert args[9] is calls.page16 and args[10] is calls.views[0] and args[11] is calls.views[1]
    assert args[12].shape == (TOKENS, heads * DIM) and args[12].data_ptr() == asked["q"].data_ptr()
    assert args[14] is calls.scales[0] and args[15] is calls.scales[1]
    assert args[18:] == (1, asked["index_k_cache"], asked["index_q"], asked["index_slot_mapping"])
    assert kwargs == {}
    (_, (q, index_q, output), _) = calls.calls[4]
    assert q.data_ptr() == asked["q"].data_ptr() and index_q is asked["index_q"]
    assert result.projected is output


def test_separate_key_and_value_planes_run_vllms_aiter_prologue(op, vllm_modules):
    """A KV cache whose keys and values are not one block's halves (vLLM's dense planes) is not the op's: vLLM's
    AITER call writes it."""
    layer, context, tensors, calls = layer_step()
    vllm_modules(context, calls)
    planes = torch.zeros(2, 48, 1, 8, 16, 16, dtype=FP8)
    k_cache, v_cache = planes[0], planes[1].view(48, 1, 1, 128, 16)
    layer.get_aiter_sparse_pa_kv_cache = lambda: (k_cache, v_cache)
    FORWARD(layer, **tensors)
    assert op.calls == []
    assert calls.names() == ["qkv_proj", "page16", "aiter prologue", "attention", "o_proj"]
    (_, args, _) = calls.calls[2]
    assert args[10] is k_cache and args[11] is v_cache


def setting(name, value):
    return lambda layer, context: setattr(layer, name, value)


@pytest.mark.parametrize(
    "change",
    [
        setting("use_nvfp4_kv", True),
        setting("use_aiter_sparse_pa", False),
        setting("skip_index_topk", True),
        setting("indexer_cp", True),
        setting("num_kv_heads", 2),
        setting("kv_cache_dtype", "auto"),
        lambda layer, context: setattr(layer.indexer.index_cache, "dtype", torch.bfloat16),
        lambda layer, context: setattr(layer.rotary_emb, "rotary_dim", 128),
        lambda layer, context: setattr(layer.rotary_emb, "is_neox_style", False),
        lambda layer, context: setattr(context, "slot_mapping", {}),
    ],
    ids=[
        "nvfp4_kv",
        "not_aiter_attend",
        "reusing_layer",
        "indexer_cp",
        "two_kv_heads",
        "bf16_kv",
        "bf16_index_cache",
        "full_rotary",
        "gptj_rotary",
        "profiling_run",
    ],
)
def test_what_no_contract_states_stays_vllms(op, vllm_modules, change):
    layer, context, tensors, calls = layer_step()
    vllm_modules(context, calls)
    change(layer, context)
    assert FORWARD(layer, **tensors) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == [] and calls.calls == []


def test_a_layer_vllm_runs_without_aiters_prologue_stays_vllms(op, vllm_modules):
    layer, context, tensors, calls = layer_step()
    vllm_modules(context, calls, enabled=False)
    assert FORWARD(layer, **tensors) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == [] and calls.calls == []
