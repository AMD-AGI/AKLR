# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.8 QSA layer's self_attention route (sglang 1.0.0's qwen4_exp) on stand-ins: the decode graphs' paths
take the KV-store op and leave the pool write out of the attention; an extend (a breakable prefill graph's) takes
the prologue op and hands its keys to the attention, which writes them; the MTP draft's 1-D positions go as one
row; o_proj takes the gate kernel's per-token FP8 pair where it takes one; and the op's fallback, a non-QSA layer
or another rotary embedding leave the call to sglang before the projection."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.qwen4_exp import api

TARGET = "sglang.srt.models.qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention"
(SELF_ATTENTION,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS, HEADS, KV_HEADS, DIM = 8, 4, 2, 64
Q_SIZE, KV_SIZE = HEADS * DIM, KV_HEADS * DIM
WIDTH = 2 * Q_SIZE + 2 * KV_SIZE


class Mode:
    def __init__(self, decode=False, verify=False):
        self.decode, self.verify = decode, verify

    def is_decode(self):
        return self.decode

    def is_target_verify(self):
        return self.verify


class Op:
    """An op's api: takes every call unless told otherwise, records what it was handed."""

    def __init__(self, result, reason=None):
        self.result, self.reason, self.asked, self.calls = result, reason, [], []

    def fallback_reason(self, **kwargs):
        self.asked.append(kwargs)
        return self.reason

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class GemmaRMSNorm(SimpleNamespace):
    pass


class MRotaryEmbedding(SimpleNamespace):
    def __call__(self, positions, q, k):
        return q, k


class MHATokenToKVPool(SimpleNamespace):
    def set_kv_buffer(self, *args):
        """Writes K/V; the route checks it is this class's own."""

    def _store_kv_layer(self, *args):
        """Stores one layer's rows."""


class HybridLinearKVPool(SimpleNamespace):
    def set_kv_buffer(self, *args):
        """Writes through to the MHA pool."""


class QSATokenToKVPool(HybridLinearKVPool):
    """sglang's QSA pool: the hybrid pool's write, its own index-key buffers."""


class KVLayer(SimpleNamespace):
    """A layer's entry in sglang 1.0.0's KV layer router: the view its write and reads go to."""

    def key(self):
        return self.keys

    def value(self):
        return self.values


class Router:
    """sglang 1.0.0's KVLayerRouter: ``layer`` for writes, ``read`` once a layer-wise load-back brought it in."""

    def __init__(self, entry):
        self.entry, self.reads = entry, []

    def layer(self, layer_id):
        return self.entry

    def read(self, layer_id):
        self.reads.append(layer_id)
        return self.entry


class QuarkW8A8Fp8(SimpleNamespace):
    pass


class Linear:
    def __init__(self, output=None):
        self.output, self.inputs = output, []

    def __call__(self, x):
        self.inputs.append(x)
        return (self.output if self.output is not None else "o_proj output"), None


class Attention:
    def __init__(self):
        self.layer_id, self.qk_head_dim, self.v_head_dim, self.calls = 3, DIM, DIM, []

    def __call__(self, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
        self.calls.append({"q": q, "k": k, "v": v, "save_kv_cache": save_kv_cache, **kwargs})
        return torch.zeros(q.shape[0], Q_SIZE, dtype=torch.bfloat16)


class Backend:
    def __init__(self, pool):
        self.token_to_kv_pool = pool

    @property
    def kv_layers(self):
        # the attention backend writes and reads the layer's K/V through the pool's router
        return self.token_to_kv_pool.layer_router

    @staticmethod
    def _is_speculative_paged_mode(mode):
        return mode.is_target_verify()


class Layer(SimpleNamespace):
    """A Qwen4ExpAttentionDecoderLayer as the route reads it; its indexer hands "topk"."""

    def _compute_qsa_topk_indices(self, hidden_states, positions, forward_batch):
        return "topk"


def layer_of(*, qsa=True, fp8_o_proj=True):
    norm = GemmaRMSNorm(weight=torch.zeros(DIM), variance_epsilon=1e-6)
    o_proj = Linear()
    if fp8_o_proj:
        o_proj.scheme = QuarkW8A8Fp8(per_token=True, weight_qscheme="per_channel")
        o_proj.weight_scale, o_proj.input_scale, o_proj.bias = torch.ones(1), None, None
    return Layer(
        is_qsa=qsa,
        attn_output_gate=True,
        q_norm=norm,
        k_norm=norm,
        q_size=Q_SIZE,
        kv_size=KV_SIZE,
        num_heads=HEADS,
        head_dim=DIM,
        alt_stream=None,
        attn=Attention(),
        rotary_emb=MRotaryEmbedding(
            cos_sin_cache=torch.zeros(64, 64),
            _force_native=False,
            is_neox_style=True,
            mrope_interleaved=True,
            mrope_interleaved_glm=False,
            mrope_section=list(api.MROPE_SECTION),
            rotary_dim=api.ROTARY_DIM,
            head_size=DIM,
        ),
        qkv_proj=Linear(torch.zeros(ROWS, WIDTH, dtype=torch.bfloat16)),
        o_proj=o_proj,
    )


def fused_qk_gemma_rmsnorm_with_gate(q_gate, k, q_weight, k_weight, eps, head_dim, heads):
    """sglang's fused QK norm and gate split, as shapes: (rows * heads, dim) Q and gate, (rows * kv heads, dim) K."""
    rows = q_gate.shape[0]
    return (
        torch.zeros(rows * heads, head_dim),
        torch.zeros(rows * (k.shape[1] // head_dim), head_dim),
        torch.zeros(rows * heads, head_dim),
    )


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the route imports, as stand-ins; returns the gate kernel's calls and the pools."""
    gates = []

    def fused_sigmoid_mul(attn_output, gate, inplace=False, quant=False):
        gates.append({"gate": gate, "inplace": inplace, "quant": quant})
        if quant:
            return "values", "scales"
        return attn_output

    full = MHATokenToKVPool(is_quantized_kv_cache=False, use_hnd=False, kv_cache_layout="nhd")
    keys, values = torch.zeros(16, KV_HEADS, DIM), torch.zeros(16, KV_HEADS, DIM)
    # the hybrid pool routes a full-attention layer to its MHA pool, whose write ids are the request's
    entry = KVLayer(view=full, view_layer_id=1, owner=True, plain=False, keys=keys, values=values)
    pool = QSATokenToKVPool(use_mla=False, full_kv_pool=full, layer_router=Router(entry))
    state = SimpleNamespace(gates=gates, keys=keys, values=values, breakable=False, pool=pool)
    modules = {
        "sglang.srt.models.qwen4_exp": {
            "get_is_capture_mode": lambda: False,
            "is_in_breakable_cuda_graph": lambda: state.breakable,
            "_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD": 1024,
            "_shards_rows_over_cp": lambda batch: False,
            "fused_sigmoid_mul": fused_sigmoid_mul,
        },
        "sglang.srt.models.qwen3_5": {"_use_aiter": True, "_select_fused_ar_input_for_linear": None},
        "sglang.srt.layers.layernorm": {"GemmaRMSNorm": GemmaRMSNorm},
        "sglang.srt.layers.rotary_embedding.mrope": {"MRotaryEmbedding": MRotaryEmbedding},
        "sglang.srt.runtime_context": {
            "get_forward": lambda: SimpleNamespace(sp_active=False),
            "get_lora": lambda: SimpleNamespace(enable_lora=False),
        },
        "sglang.srt.layers.attention.qsa.glue": {"resolve_qsa_sparse_backend": lambda backend: backend},
        "sglang.srt.mem_cache.memory_pool": {
            "HybridLinearKVPool": HybridLinearKVPool,
            "MHATokenToKVPool": MHATokenToKVPool,
            "unwrap_write_loc": lambda loc: (loc, None, None),
        },
        "sglang.srt.model_executor.forward_context": {"get_attn_backend": lambda: Backend(state.pool)},
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph": {
            "is_in_breakable_cuda_graph": lambda: state.breakable
        },
        "sglang.kernels.ops.gemm.smallm_fp8_gfx950": {"smallm_fp8_gemm_enabled": lambda: True},
        "sglang.srt.models.utils": {"fused_qk_gemma_rmsnorm_with_gate": fused_qk_gemma_rmsnorm_with_gate},
    }
    for name, attrs in modules.items():
        stand_in = ModuleType(name)
        stand_in.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stand_in)
    models = ModuleType("sglang.srt.models")
    models.qwen4_exp = sys.modules["sglang.srt.models.qwen4_exp"]
    models.qwen3_5 = sys.modules["sglang.srt.models.qwen3_5"]
    models.utils = sys.modules["sglang.srt.models.utils"]
    monkeypatch.setitem(sys.modules, "sglang.srt.models", models)
    monkeypatch.setattr(torch.version, "hip", "7.2")
    return state


@pytest.fixture
def ops(monkeypatch):
    made = {
        "qsa_prologue": Op((torch.zeros(ROWS, Q_SIZE), torch.zeros(ROWS, KV_SIZE))),
        "qsa_prologue_kv_store": Op(torch.zeros(ROWS, Q_SIZE)),
    }
    for name, op in made.items():
        monkeypatch.setattr(api, name, op)
    return made


def batch_of(mode):
    return SimpleNamespace(forward_mode=mode, out_cache_loc=torch.arange(ROWS))


def forward(layer, batch, positions=None):
    if positions is None:
        positions = torch.zeros(3, ROWS, dtype=torch.int64)
    return SELF_ATTENTION(layer, positions, torch.zeros(ROWS, 32, dtype=torch.bfloat16), batch)


def test_the_route_takes_sglangs_parameters():
    import inspect

    assert list(inspect.signature(SELF_ATTENTION).parameters) == [
        "self",
        "positions",
        "hidden_states",
        "forward_batch",
    ]


@pytest.mark.parametrize("mode", [Mode(verify=True), Mode(decode=True)], ids=["verify", "draft_decode"])
def test_the_decode_graphs_write_the_pool_in_the_op(sglang, ops, mode):
    layer = layer_of()
    assert forward(layer, batch_of(mode)) == "o_proj output"
    (call,) = ops["qsa_prologue_kv_store"].calls
    assert not ops["qsa_prologue"].calls
    assert call["key_cache"] is sglang.keys and call["value_cache"] is sglang.values
    assert sglang.pool.layer_router.reads == [3]
    assert torch.equal(call["cache_locations"], torch.arange(ROWS))
    assert call["projected_query_gate"].shape == (ROWS, HEADS, 2 * DIM)
    assert call["projected_value"].shape == (ROWS, KV_HEADS, DIM)
    (attention,) = layer.attn.calls
    assert attention["save_kv_cache"] is False and attention["k"] is None and attention["v"] is None
    assert attention["topk_indices"] == "topk"
    # the gate stays a per-head view of qkv_proj's output; o_proj takes the per-token FP8 pair
    (gate,) = sglang.gates
    assert gate["quant"] and gate["gate"].shape == (ROWS, HEADS, DIM)
    assert layer.o_proj.inputs == [("values", "scales")]


def test_an_extend_hands_the_keys_to_the_attention(sglang, ops):
    sglang.breakable = True
    layer = layer_of()
    forward(layer, batch_of(Mode(verify=True)))
    (call,) = ops["qsa_prologue"].calls
    assert "key_cache" not in call and not ops["qsa_prologue_kv_store"].calls
    (attention,) = layer.attn.calls
    assert attention["save_kv_cache"] is True and attention["k"] is ops["qsa_prologue"].result[1]
    assert attention["v"].shape == (ROWS, KV_SIZE)


def test_the_drafts_positions_go_as_one_row(sglang, ops):
    forward(layer_of(), batch_of(Mode(decode=True)), positions=torch.arange(ROWS))
    (call,) = ops["qsa_prologue_kv_store"].calls
    assert call["positions"].shape == (1, ROWS)


def test_a_bf16_o_proj_takes_the_gated_rows(sglang, ops):
    layer = layer_of(fp8_o_proj=False)
    forward(layer, batch_of(Mode(decode=True)))
    (gate,) = sglang.gates
    assert gate["inplace"] and not gate["quant"]
    assert layer.o_proj.inputs[0].shape == (ROWS, Q_SIZE)


def test_the_ops_fallback_leaves_the_layer_to_sglang(sglang, ops):
    ops["qsa_prologue_kv_store"].reason = FallbackReason.NO_WORKLOAD
    layer = layer_of()
    assert forward(layer, batch_of(Mode(decode=True))) is FallbackReason.NO_WORKLOAD
    assert not layer.qkv_proj.inputs and not ops["qsa_prologue_kv_store"].calls


@pytest.mark.parametrize("change", ["not_qsa", "glm_rope", "other_section"])
def test_other_layers_stay_on_sglang(sglang, ops, change):
    layer = layer_of(qsa=change != "not_qsa")
    if change == "glm_rope":
        layer.rotary_emb.mrope_interleaved_glm = True
    if change == "other_section":
        layer.rotary_emb.mrope_section = [16, 8, 8]
    assert forward(layer, batch_of(Mode(decode=True))) is FallbackReason.OUT_OF_CONTRACT
    assert not ops["qsa_prologue_kv_store"].asked and not layer.qkv_proj.inputs


def test_another_pool_leaves_the_write_to_the_attention(sglang, ops):
    sglang.pool.full_kv_pool = SimpleNamespace()
    layer = layer_of()
    forward(layer, batch_of(Mode(decode=True)))
    assert ops["qsa_prologue"].calls and not ops["qsa_prologue_kv_store"].calls
    assert layer.attn.calls[0]["save_kv_cache"] is True


@pytest.mark.parametrize("change", ["other_view", "plain", "window"])
def test_a_layer_the_router_writes_elsewhere_leaves_the_write_to_the_attention(sglang, ops, change):
    """sglang 1.0.0's backend writes through the pool's router: where the layer's entry is not the hybrid pool's
    own MHA pool at the request's ids, the attention writes the keys itself."""
    entry = sglang.pool.layer_router.entry
    if change == "other_view":
        entry.view = MHATokenToKVPool(is_quantized_kv_cache=False, use_hnd=False, kv_cache_layout="nhd")
    elif change == "plain":
        entry.plain = True
    else:
        entry.owner = False
    layer = layer_of()
    forward(layer, batch_of(Mode(decode=True)))
    assert ops["qsa_prologue"].calls and not ops["qsa_prologue_kv_store"].calls
    assert layer.attn.calls[0]["save_kv_cache"] is True


def test_a_decline_after_the_projection_leaves_the_pool_write_to_the_attention(sglang, ops):
    """The op declines at the call (after qkv_proj): sglang's prologue runs on that projection, and the attention
    gets real K/V and writes them itself."""
    ops["qsa_prologue_kv_store"].result = FallbackReason.NO_WORKLOAD
    layer = layer_of()
    assert forward(layer, batch_of(Mode(verify=True))) == "o_proj output"
    assert len(layer.qkv_proj.inputs) == 1
    (attention,) = layer.attn.calls
    assert attention["save_kv_cache"] is True
    assert attention["k"].shape == (ROWS, KV_SIZE) and attention["v"].shape == (ROWS, KV_SIZE)
    (gate,) = sglang.gates
    assert gate["gate"].shape == (ROWS, Q_SIZE)
