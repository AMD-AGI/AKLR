# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI

"""MiniMax-M3's dense attention on vLLM (MiniMaxM3Attention.forward) to AKLR's minimax_m3_dense_attention: what the
route hands the op, which layers and steps stay vLLM's, and how a step the op declines runs vLLM's own calls after
qkv_proj."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.minimax_m3.dense_attention import api
from aklr.plugins.vllm.models.minimax_m3.dense_attention.contract import MINIMAX_M3_DENSE_ATTENTION

CALLEE = "vllm.models.minimax_m3.amd.model.MiniMaxM3Attention.forward"
(FORWARD,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)
LAYER = "model.layers.0.self_attn.attn"
HEADS, DIM, HIDDEN, TOKENS = 16, 128, 64, 12
FP8 = torch.float8_e4m3fn


class Op:
    """The op as the route sees it: its calls recorded, each answered as ``reason`` says (None: served)."""

    def __init__(self, reason=None):
        self.reason, self.asked, self.calls = reason, [], []

    def fallback_reason(self, **call):
        self.asked.append(call)
        return self.reason

    def __call__(self, **call):
        self.calls.append(call)
        return self.reason if self.reason is not None else call["out"]


class Impl:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class RocmAiterUnifiedAttentionImpl(Impl):
    pass


class TritonAttentionImpl(Impl):
    pass


class Attn(SimpleNamespace):
    """vLLM's Attention module: ``self.attn(q, k, v)`` recorded."""

    def __call__(self, q, k, v):
        return self.record(q, k, v)


class Recorder:
    def __init__(self):
        self.calls = []

    def record(self, name, result=None):
        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return result(*args) if result else None

        return call

    def names(self):
        return [name for name, _, _ in self.calls]


def layer_and_step(requests=3, query_len=4, impl_cls=RocmAiterUnifiedAttentionImpl, quantized=True):
    """A dense layer of MiniMax-M3 at TP4 on vLLM's AITER unified attention, and a verify step's metadata: vLLM's
    tensors, the KV cache in its logical (blocks, 1, block_size, 256) bytes."""
    gen = torch.Generator().manual_seed(0)
    n = requests * query_len
    vllm = Recorder()
    qkv = torch.randn(TOKENS, (HEADS + 2) * DIM, generator=gen).bfloat16()
    proj_out = torch.randn(TOKENS, HIDDEN, generator=gen).bfloat16()
    impl = impl_cls(
        scale=DIM**-0.5, sliding_window=None, sinks=None, alibi_slopes=None, logits_soft_cap=None,
        _shuffle_kv_layout=False,
    )  # fmt: skip
    attn = Attn(
        record=vllm.record("attn", lambda q, k, v: q),
        impl=impl,
        layer_name=LAYER,
        head_size=DIM,
        kv_cache_dtype="fp8",
        kv_sharing_target_layer_name=None,
        query_quant=object() if quantized else None,
        _q_scale=torch.tensor(0.25),
        _k_scale=torch.tensor(0.5),
        _v_scale=torch.tensor(2.0),
    )
    layer = SimpleNamespace(
        attn=attn,
        num_heads=HEADS,
        num_kv_heads=1,
        head_dim=DIM,
        q_size=HEADS * DIM,
        kv_size=DIM,
        q_norm=SimpleNamespace(weight=torch.zeros(DIM, dtype=torch.bfloat16), variance_epsilon=1e-6),
        k_norm=SimpleNamespace(weight=torch.zeros(DIM, dtype=torch.bfloat16), variance_epsilon=1e-6),
        rotary_emb=SimpleNamespace(
            rotary_dim=64, is_neox_style=True, cos_sin_cache=torch.zeros(4096, 64, dtype=torch.bfloat16)
        ),
        qkv_proj=lambda hidden: (qkv, None),
        o_proj=vllm.record("o_proj", lambda x: (proj_out, None)),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=n,
        max_query_len=query_len,
        query_start_loc=torch.arange(requests + 1, dtype=torch.int32) * query_len,
        seq_lens=torch.full((requests,), 300, dtype=torch.int32),
        block_table=torch.randint(0, 8, (requests, 32), dtype=torch.int32, generator=gen),
        causal=True,
    )
    kv_cache = torch.zeros(8, 1, 128, 2 * DIM, dtype=torch.uint8)
    slot_mapping = torch.arange(TOKENS, dtype=torch.int64)
    context = SimpleNamespace(
        attn_metadata={LAYER: metadata}, cudagraph_runtime_mode=SimpleNamespace(name="FULL")
    )
    tensors = {"positions": torch.arange(TOKENS), "hidden_states": torch.randn(TOKENS, HIDDEN).bfloat16()}
    step = SimpleNamespace(
        metadata=metadata,
        kv_cache=kv_cache,
        slot_mapping=slot_mapping,
        context=context,
        qkv=qkv,
        proj_out=proj_out,
    )
    return layer, step, tensors, vllm


@pytest.fixture
def vllm_modules(monkeypatch):
    """vLLM's forward context, attention context and custom ops, as the route imports them."""

    def install(step, vllm):
        forward_context = ModuleType("vllm.forward_context")
        forward_context.get_forward_context = lambda: step.context
        attention = ModuleType("vllm.model_executor.layers.attention.attention")

        def get_attention_context(name):
            metadata = step.context.attn_metadata
            return (metadata[name] if metadata else None), None, step.kv_cache, step.slot_mapping

        attention.get_attention_context = get_attention_context
        custom_ops = ModuleType("vllm._custom_ops")
        custom_ops.fused_minimax_m3_qknorm_rope_kv_insert = vllm.record("fused_qknorm_rope")
        vllm_module = ModuleType("vllm")
        monkeypatch.setitem(sys.modules, "vllm", vllm_module)
        for name in (
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.attention",
        ):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        for module in (forward_context, attention, custom_ops):
            monkeypatch.setitem(sys.modules, module.__name__, module)

    return install


@pytest.fixture
def op(monkeypatch):
    served = Op()
    monkeypatch.setattr(api, "minimax_m3_dense_attention", served)
    return served


def test_the_route_is_declared_on_vllm_0_35():
    (declared,) = (declared for declared in hook.routes() if declared.callee == CALLEE)
    assert declared.caller == "vllm.models.minimax_m3.amd.model.MiniMaxM3DecoderLayer.forward"
    assert declared.versions == ("0.35.0",)


def test_the_route_takes_vllms_parameters():
    # vLLM 0.35.0's MiniMaxM3Attention.forward
    assert list(inspect.signature(FORWARD).parameters) == ["self", "positions", "hidden_states"]


def test_a_verify_step_hands_the_op_views_of_vllms_tensors(op, vllm_modules):
    """The step's rows of qkv, positions and slots, vLLM's cache as e4m3, its metadata, the scales as one-element
    views; o_proj takes the op's output, and none of vLLM's attention calls run."""
    layer, step, tensors, vllm = layer_and_step()
    vllm_modules(step, vllm)
    assert FORWARD(layer, **tensors) is step.proj_out
    (call,) = op.calls
    assert call["qkv"].shape == (12, (HEADS + 2) * DIM) and call["qkv"].data_ptr() == step.qkv.data_ptr()
    assert call["positions"].data_ptr() == tensors["positions"].data_ptr()
    assert call["slot_mapping"].data_ptr() == step.slot_mapping.data_ptr()
    assert call["kv_cache"].dtype == FP8 and call["kv_cache"].data_ptr() == step.kv_cache.data_ptr()
    m = step.metadata
    assert call["query_start_loc"] is m.query_start_loc and call["seq_lens"] is m.seq_lens
    assert call["block_table"] is m.block_table
    assert call["max_query_len"] == 4 and call["backend"] == "rocm_aiter_unified_attn"
    assert call["sm_scale"] == DIM**-0.5 and call["eps"] == 1e-6
    for name in ("q_scale", "k_scale", "v_scale"):
        assert (
            call[name].shape == (1,) and call[name].data_ptr() == getattr(layer.attn, f"_{name}").data_ptr()
        )
    assert call["out"].shape == (12, HEADS, DIM)
    ((name, (attn_out,), _),) = vllm.calls
    assert name == "o_proj" and attn_out.shape == (TOKENS, HEADS * DIM)
    assert attn_out.data_ptr() == call["out"].data_ptr()


@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("impl_cls", [RocmAiterUnifiedAttentionImpl, TritonAttentionImpl])
def test_the_operands_are_a_point_of_the_contract(op, vllm_modules, impl_cls, quantized):
    """vLLM's tensors as the route hands them over key a Point, on either backend, the query quantized or not."""
    layer, step, tensors, vllm = layer_and_step(impl_cls=impl_cls, quantized=quantized)
    vllm_modules(step, vllm)
    FORWARD(layer, **tensors)
    (call,) = op.calls
    assert (call["q_scale"] is not None) is quantized
    assert call["backend"] == (
        "triton_attn" if impl_cls is TritonAttentionImpl else "rocm_aiter_unified_attn"
    )
    fast_key = FastKeyFnGenerator(FastKeyCodec.from_contract(MINIMAX_M3_DENSE_ATTENTION), torch.device("cpu"))
    assert fast_key.generate()(call) is not None


def setting(path, value):
    def change(layer, step, tensors):
        *owners, name = path.split(".")
        target = layer
        for owner in owners:
            target = getattr(target, owner)
        setattr(target, name, value)

    return change


def other_impl(layer, step, tensors):
    layer.attn.impl = SimpleNamespace(**vars(layer.attn.impl))


def quantized_activation(layer, step, tensors):
    tensors["hidden_states"] = SimpleNamespace(data=tensors["hidden_states"])


@pytest.mark.parametrize(
    "change",
    [
        quantized_activation,
        other_impl,
        setting("num_kv_heads", 2),
        setting("rotary_emb.rotary_dim", 128),
        setting("rotary_emb.is_neox_style", False),
        setting("rotary_emb.cos_sin_cache", torch.zeros(4096, 64)),
        setting("attn.kv_cache_dtype", "auto"),
        setting("attn.impl.sliding_window", (127, 0)),
        setting("attn.impl.sinks", torch.zeros(HEADS)),
        setting("attn.impl.logits_soft_cap", 30.0),
        setting("attn.kv_sharing_target_layer_name", "model.layers.1.self_attn.attn"),
        setting("attn.impl._shuffle_kv_layout", True),
        setting("attn._q_scale", torch.ones(HEADS)),
        lambda layer, step, tensors: setattr(step.context, "attn_metadata", None),
        lambda layer, step, tensors: setattr(step.metadata, "causal", False),
        lambda layer, step, tensors: setattr(step, "slot_mapping", None),
        lambda layer, step, tensors: setattr(
            step.context, "cudagraph_runtime_mode", SimpleNamespace(name="PIECEWISE")
        ),
    ],
    ids=[
        "quantized_activation",
        "other_backend",
        "two_kv_heads",
        "full_rope",
        "gptj_rope",
        "fp32_rope_cache",
        "bf16_kv",
        "sliding_window",
        "sinks",
        "softcap",
        "shared_kv",
        "shuffled_kv",
        "per_head_q_scale",
        "profiling_run",
        "non_causal",
        "no_slots",
        "piecewise_graph",
    ],
)
def test_what_no_contract_states_stays_vllms(op, vllm_modules, change):
    layer, step, tensors, vllm = layer_and_step()
    vllm_modules(step, vllm)
    change(layer, step, tensors)
    assert FORWARD(layer, **tensors) is FallbackReason.OUT_OF_CONTRACT
    assert op.asked + op.calls == [] and vllm.calls == []


@pytest.mark.parametrize("where", ["fallback_reason", "call"])
def test_a_step_the_op_declines_runs_vllms_calls_after_qkv_proj(op, vllm_modules, where):
    """qkv_proj once, then vLLM's fused norm / RoPE in place on qkv, self.attn on its split and o_proj."""
    layer, step, tensors, vllm = layer_and_step()
    vllm_modules(step, vllm)
    if where == "fallback_reason":
        op.reason = FallbackReason.NO_WORKLOAD
    else:
        op.reason = FallbackReason.NO_WORKLOAD
        op.fallback_reason = lambda **call: None
    assert FORWARD(layer, **tensors) is step.proj_out
    assert vllm.names() == ["fused_qknorm_rope", "attn", "o_proj"]
    (_, (qkv, *_, eps), kwargs) = vllm.calls[0]
    assert qkv is step.qkv and kwargs == {"kv_cache_dtype": "auto"} and eps == 1e-6
    (_, (q, k, v), _) = vllm.calls[1]
    assert q.shape == (TOKENS, HEADS * DIM) and k.shape == v.shape == (TOKENS, DIM)
