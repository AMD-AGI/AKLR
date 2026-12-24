# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The K-pool DSA indexer's route (IndexerKPool._forward_cuda_target_verify, sglang 1.0.0) on stand-ins of
sglang's modules: a target verify's preparation reaches the op, its results go to sglang's tail write and
top-k, and what the op does not compute stays with sglang."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_indexer import api

_TARGET = "sglang.srt.layers.attention.dsa.dsa_indexer_kpool.IndexerKPool._forward_cuda_target_verify"
ROUTE = {declared.target: declared.route for declared in hook.routes()}[_TARGET]

TOKENS, MODEL, HEADS, Q_LORA, LAYER_ID, HEAD_DIM = 6, 256, 8, 64, 3, 128
DRAFT_TOKENS = 4


class Op:
    """The op's api: takes every call, records it, returns ``result``."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def fallback_reason(self, **kwargs):
        return None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class LayerNorm:
    """sglang's LayerNorm in fp32, affine with a bias, as the K-pool indexer's k_norm."""

    def __init__(self):
        self.weight, self.bias = torch.ones(HEAD_DIM), torch.zeros(HEAD_DIM)
        self.elementwise_affine = self.use_bias = True
        self.variance_epsilon = 1e-6


class UnquantizedLinearMethod:
    """sglang's method of a linear that is not quantized."""


def linear(rows, cols, dtype=torch.bfloat16):
    return SimpleNamespace(
        weight=torch.full((rows, cols), 0.5, dtype=dtype), quant_method=UnquantizedLinearMethod(), bias=None
    )


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the route imports: e4m3fn fp8, a pool with the layer's tail buffers and index-K
    pages, and the tail write, which records its call."""
    state = SimpleNamespace(writes=[], fnuz=False)
    pool = SimpleNamespace(
        get_compress_tail_buffers=lambda layer_id: ("tail_k", "tail_score"),
        get_index_k_with_scale_buffer=lambda layer_id: "pages",
    )
    stand_ins = {
        "sglang.srt.layers.layernorm": dict(LayerNorm=LayerNorm),
        "sglang.srt.layers.quantization.unquant": dict(UnquantizedLinearMethod=UnquantizedLinearMethod),
        "sglang.srt.model_executor.forward_context": dict(get_token_to_kv_pool=lambda: pool),
        "sglang.srt.layers.attention.dsa.kpool_fp8_index": dict(
            kpool_write_tail_and_maybe_compress=lambda **kwargs: state.writes.append(kwargs)
        ),
        "sglang.kernels.ops.quantization.fp8_kernel": dict(is_fp8_fnuz=lambda: state.fnuz),
    }
    for name, attributes in stand_ins.items():
        stand_in = ModuleType(name)
        vars(stand_in).update(attributes)
        monkeypatch.setitem(sys.modules, name, stand_in)
    state.pool = pool
    return state


@pytest.fixture
def op(monkeypatch):
    """The op taking every call: its q_fp8, head_weights, index_key and gate_score."""
    result = (
        torch.zeros(TOKENS, HEADS, HEAD_DIM),
        torch.ones(TOKENS, HEADS),
        torch.arange(TOKENS * HEAD_DIM, dtype=torch.float32).view(TOKENS, HEAD_DIM),
        -torch.arange(TOKENS * HEAD_DIM, dtype=torch.float32).view(TOKENS, HEAD_DIM),
    )
    stand_in = Op(result)
    monkeypatch.setattr(api, "dsa_kpool_indexer_prepare", stand_in)
    return stand_in


class Layer(SimpleNamespace):
    def _get_topk_paged(self, *args):
        self.topk_calls.append(args)
        return "topk"


def module():
    """sglang 1.0.0's IndexerKPool of GLM-5.3-Flash, shrunk: bf16 wq_b and wk, an fp32 weights_proj of bf16
    values, an fp32 LayerNorm k_norm, no RoPE, the compress gate in bf16."""
    return Layer(
        wq_b=linear(HEADS * HEAD_DIM, Q_LORA),
        wk=linear(HEAD_DIM, MODEL),
        weights_proj=linear(HEADS, MODEL, torch.float32),
        k_norm=LayerNorm(),
        index_kpool_compress_gate=torch.zeros(HEAD_DIM, MODEL, dtype=torch.bfloat16),
        index_kpool_compress_ape="ape",
        skip_rope=True,
        rope_head_dim=0,
        head_dim=HEAD_DIM,
        n_heads=HEADS,
        block_size=128,
        scale_fmt="ue8m0",
        topk_calls=[],
    )


def metadata():
    plan = SimpleNamespace(
        # one request's draft tokens: the batch's last rows are the graph's padding
        num_draft_tokens=DRAFT_TOKENS,
        req=torch.tensor([7]),
        write_start="write_start",
        tail_logical_start="tail_logical_start",
        write_loc="write_loc",
        effective_n_per_batch="effective_n",
    )
    return SimpleNamespace(attn_metadata=SimpleNamespace(kpool_write_plan=plan))


def verify(layer, **changed):
    """A target verify's call as IndexerKPool._forward_cuda_impl makes it, with ``changed`` arguments."""
    arguments = dict(
        x=torch.zeros(TOKENS, MODEL, dtype=torch.bfloat16),
        q_lora=torch.zeros(TOKENS, Q_LORA, dtype=torch.bfloat16),
        positions=torch.arange(TOKENS),
        forward_batch=SimpleNamespace(out_cache_loc=torch.arange(TOKENS) + 10),
        layer_id=LAYER_ID,
        act_quant=None,
        metadata=metadata(),
        enable_dual_stream=False,
        return_indices=True,
    )
    return ROUTE(layer, **(arguments | changed))


def test_a_target_verify_s_preparation_is_the_op_then_sglang_s_tail_write_and_top_k(sglang, op):
    layer = module()
    assert verify(layer) == "topk"
    (call,) = op.calls
    assert call["wq_b"] is layer.wq_b.weight and call["wk"] is layer.wk.weight
    assert call["compress_gate"] is layer.index_kpool_compress_gate
    # weights_proj as the bf16 values it holds
    assert call["weights_proj"].dtype == torch.bfloat16
    assert torch.equal(call["weights_proj"].float(), layer.weights_proj.weight)
    q_fp8, head_weights, index_key, gate_score = op.result
    (write,) = sglang.writes
    # the write plan's rows alone: a padding row must not reach a request's pool
    assert torch.equal(write["key"], index_key[:DRAFT_TOKENS])
    assert torch.equal(write["score"], gate_score[:DRAFT_TOKENS])
    assert torch.equal(write["out_cache_loc"], torch.arange(DRAFT_TOKENS) + 10)
    assert (write["pool"], write["buf"]) == (sglang.pool, "pages")
    assert (write["tail_k"], write["tail_score"], write["ape"]) == ("tail_k", "tail_score", "ape")
    assert (write["req_pool_indices"].tolist(), write["write_loc"]) == ([7], "write_loc")
    assert (write["write_start"], write["tail_logical_start"]) == ("write_start", "tail_logical_start")
    assert (write["num_draft_tokens"], write["round_scale"]) == (DRAFT_TOKENS, True)
    assert write["effective_n_per_batch"] == "effective_n"
    ((forward_batch, layer_id, served_q, weights, _),) = layer.topk_calls
    # the head weights as _get_logits_head_gate returns them: [tokens, heads, 1]
    assert layer_id == LAYER_ID and served_q is q_fp8 and weights.shape == (TOKENS, HEADS, 1)


def test_weights_proj_s_bf16_values_are_made_once_a_layer(sglang, op):
    layer = module()
    verify(layer)
    verify(layer)
    first, second = (call["weights_proj"] for call in op.calls)
    assert first is second


def _rope(layer):
    layer.skip_rope, layer.rope_head_dim = False, 64


def _rms_k_norm(layer):
    layer.k_norm = SimpleNamespace(weight=torch.ones(HEAD_DIM))


def _fp8_wq_b(layer):
    layer.wq_b.quant_method = object()


def _gate_not_bf16_values(layer):
    layer.weights_proj.weight[0, 0] = 1 + 2**-12


# what the op does not compute, each named for the layer's setup
OTHER_LAYERS = {
    "rope": _rope,
    "rms_k_norm": _rms_k_norm,
    "quantized_wq_b": _fp8_wq_b,
    "head_gate_not_bf16_values": _gate_not_bf16_values,
    "other_scale_format": lambda layer: setattr(layer, "scale_fmt", None),
    "lora_on_wk": lambda layer: setattr(layer.wk, "set_lora", True),
}


@pytest.mark.parametrize("change", OTHER_LAYERS.values(), ids=list(OTHER_LAYERS))
def test_a_layer_the_op_does_not_compute_stays_with_sglang(sglang, op, change):
    layer = module()
    change(layer)
    assert verify(layer) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls and not sglang.writes


# the calls sglang keeps, each named for the changed argument
OTHER_CALLS = {
    "dual_stream": {"enable_dual_stream": True},
    "no_indices": {"return_indices": False},
    "fp8_hidden_states": {"x": torch.zeros(TOKENS, MODEL, dtype=torch.float32)},
    "no_query_latent": {"q_lora": None},
}


@pytest.mark.parametrize("changed", OTHER_CALLS.values(), ids=list(OTHER_CALLS))
def test_a_call_the_op_does_not_take_stays_with_sglang(sglang, op, changed):
    assert verify(module(), **changed) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls and not sglang.writes


def test_fnuz_fp8_stays_with_sglang(sglang, op):
    sglang.fnuz = True
    assert verify(module()) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls


def test_the_op_s_fallback_is_the_route_s(sglang, op):
    op.result = FallbackReason.NOT_MEASURED
    assert verify(module()) is FallbackReason.NOT_MEASURED
    assert not sglang.writes
