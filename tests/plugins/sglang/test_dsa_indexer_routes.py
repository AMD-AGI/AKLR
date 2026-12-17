# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA indexer's routes (Indexer.forward_cuda and Indexer._forward_cuda_k_only, sglang 1.0.0) on stand-ins of
sglang's modules and of its indexer: which calls reach the ops, and which index keys sglang 1.0.0 prepares or
stores other than the ops do, and so keeps."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_indexer import api

_INDEXER = "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer"
ROUTES = {declared.target: declared.route for declared in hook.routes()}
FORWARD, K_ONLY = ROUTES[f"{_INDEXER}.forward_cuda"], ROUTES[f"{_INDEXER}._forward_cuda_k_only"]

TOKENS, MODEL, HEADS, Q_LORA, LAYER_ID, PAGES = 4, 256, 8, 64, 2, 3
# the indexer's head and its RoPE part (GLM-5's), and aiter's preshuffled index-K pages of 64 keys
HEAD_DIM, ROPE_DIM, PAGE_SIZE = 128, 64, 64


class Op:
    """An op's api: takes every call, records it, returns ``result``."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def fallback_reason(self, **kwargs):
        return None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class LayerNorm:
    """sglang's LayerNorm, affine with a bias, as the indexer's k_norm."""

    def __init__(self):
        self.weight = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
        self.bias = torch.zeros(HEAD_DIM, dtype=torch.bfloat16)
        self.elementwise_affine = self.use_bias = True
        self.variance_epsilon = 1e-6


def linear(rows, cols):
    """A plain bf16 ReplicatedLinear, its method no block-fp8 one."""
    return SimpleNamespace(weight=torch.zeros(rows, cols, dtype=torch.bfloat16), quant_method=object())


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the routes import, on HIP with aiter's preshuffled index-K pages, no CP, no graph
    split op, index-K whole on each rank (not sharded over DCP); the setter ``shards_index_k`` shards it."""
    state = SimpleNamespace(shards_index_k=False)
    indexer = ModuleType("sglang.srt.layers.attention.dsa.dsa_indexer")
    vars(indexer).update(
        _is_in_piecewise_or_breakable_cuda_graph=lambda: False,
        is_cp_active=lambda forward_batch: False,
        is_graph_dsa_split_op_surface=lambda forward_batch: False,
        dsa_shards_index_k=lambda: state.shards_index_k,
        _use_aiter=True,
        _use_aiter_preshuffle=True,
        _is_fp8_fnuz=False,
        DUAL_STREAM_TOKEN_THRESHOLD=0,
        _broadcast_indexer_topk_from_rank0=lambda topk: topk,
        maybe_capture_indexer_topk=lambda layer_id, topk: topk,
    )
    dsa = ModuleType("sglang.srt.layers.attention.dsa")
    dsa.dsa_indexer = indexer
    pool = SimpleNamespace(
        index_page_size=PAGE_SIZE,
        get_index_k_with_scale_buffer=lambda layer_id: torch.zeros(
            PAGES * PAGE_SIZE * (HEAD_DIM + 4), dtype=torch.uint8
        ),
    )
    backend = SimpleNamespace(get_indexer_metadata=lambda layer_id, forward_batch: SimpleNamespace())
    stand_ins = {
        dsa: {},
        indexer: {},
        ModuleType("sglang.srt.layers.layernorm"): dict(LayerNorm=LayerNorm),
        ModuleType("sglang.srt.model_executor.forward_context"): dict(
            get_token_to_kv_pool=lambda: pool, get_attn_backend=lambda: backend
        ),
        ModuleType("sglang.srt.model_executor.runner"): dict(get_is_capture_mode=lambda: False),
        ModuleType("sglang.srt.layers.quantization.fp8_utils"): dict(aiter_w8a8_block_fp8_linear=object()),
        ModuleType("sglang.srt.layers.quantization.fp8"): dict(
            Fp8LinearMethod=type("Fp8LinearMethod", (), {})
        ),
    }
    quantization = ModuleType("sglang.srt.layers.quantization")
    for module, attributes in stand_ins.items():
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, module.__name__, module)
        if module.__name__.startswith(quantization.__name__ + "."):
            setattr(quantization, module.__name__.rpartition(".")[2], module)
    monkeypatch.setitem(sys.modules, quantization.__name__, quantization)
    return state


@pytest.fixture
def ops(monkeypatch):
    """The key-only op and the bf16 preparation op, each taking every call."""
    key_prepare = Op()
    prepare = Op(result=(torch.zeros(TOKENS, HEADS, HEAD_DIM), torch.zeros(TOKENS, HEADS)))
    monkeypatch.setattr(api, "dsa_indexer_key_prepare", key_prepare)
    monkeypatch.setattr(api, "dsa_indexer_prepare", prepare)
    return SimpleNamespace(key_prepare=key_prepare, prepare=prepare)


def module():
    """sglang 1.0.0's Indexer of a GLM-5-like model on the branch the ops take: bf16 projections, LayerNorm
    k_norm, interleaved RoPE, its keys Hadamard-rotated, fp8 index-K, its head gate fp32."""
    return SimpleNamespace(
        layer_id=LAYER_ID,
        wq_b=linear(HEADS * HEAD_DIM, Q_LORA),
        wk=linear(HEAD_DIM, MODEL),
        weights_proj=linear(HEADS, MODEL),
        k_norm=LayerNorm(),
        rotary_emb=SimpleNamespace(
            cos_cache=torch.zeros(16, ROPE_DIM // 2, dtype=torch.bfloat16),
            sin_cache=torch.zeros(16, ROPE_DIM // 2, dtype=torch.bfloat16),
        ),
        use_dsa_indexer_fusion=False,
        use_aiter_fused_fp8_writer=False,
        use_gfx950_fused_indexer=False,
        is_neox_style=False,
        head_dim=HEAD_DIM,
        rope_head_dim=ROPE_DIM,
        block_size=128,
        scale_fmt="ue8m0",
        index_topk=16,
        alt_stream=None,
        dsa_enable_prefill_cp=False,
        _should_skip_logits_computation=lambda forward_batch: False,
        # sglang 1.0.0's: the model's index_apply_hadamard and index_bf16_head_gate, MXFP4 index-K
        apply_hadamard=True,
        bf16_head_gate=False,
        fp4_index_k=False,
    )


def batch():
    """A prefill of new sequences, no CP, its slots contiguous."""
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_extend_without_speculative=lambda: True,
            is_decode_or_idle=lambda: False,
            is_target_verify=lambda: False,
            is_draft_extend_v2=lambda: False,
        ),
        attn_cp_metadata=None,
        out_cache_loc=torch.arange(TOKENS),
        seq_lens=torch.zeros(0, dtype=torch.int64),
    )


def hidden():
    return torch.zeros(TOKENS, MODEL, dtype=torch.bfloat16)


def k_only(layer):
    return K_ONLY(layer, hidden(), torch.arange(TOKENS), batch(), LAYER_ID, None, None, False)


def forward(layer):
    return FORWARD(
        layer,
        hidden(),
        torch.zeros(TOKENS, Q_LORA, dtype=torch.bfloat16),
        torch.arange(TOKENS),
        batch(),
        LAYER_ID,
    )


def test_the_ops_take_the_indexers_standard_branches(sglang, ops):
    assert k_only(module()) is None
    assert forward(module()).shape == (TOKENS, 16)
    assert len(ops.key_prepare.calls) == 1 and len(ops.prepare.calls) == 1


# what sglang 1.0.0 prepares or stores other than the ops, each named for the setup
KEYS_ELSEWHERE = {
    # the model's index_apply_hadamard off: keys and queries not Hadamard-rotated
    "keys_not_rotated": lambda layer, sglang: setattr(layer, "apply_hadamard", False),
    # --enable-dsa-fp4-indexer: MXFP4 index keys
    "mxfp4_index_keys": lambda layer, sglang: setattr(layer, "fp4_index_k", True),
    # each DCP rank stores its own shard of the index keys
    "index_keys_sharded_over_dcp": lambda layer, sglang: setattr(sglang, "shards_index_k", True),
}


@pytest.mark.parametrize("change", KEYS_ELSEWHERE.values(), ids=list(KEYS_ELSEWHERE))
@pytest.mark.parametrize("route", [k_only, forward], ids=["k_only", "forward"])
def test_index_keys_sglang_prepares_otherwise_stay_with_sglang(sglang, ops, route, change):
    layer = module()
    change(layer, sglang)
    assert route(layer) is FallbackReason.OUT_OF_CONTRACT
    assert not ops.key_prepare.calls and not ops.prepare.calls


def test_a_bf16_head_gate_stays_with_sglang(sglang, ops):
    """The model's index_bf16_head_gate: sglang 1.0.0 projects the head gate in bf16, the op in fp32."""
    layer = module()
    layer.bf16_head_gate = True
    assert forward(layer) is FallbackReason.OUT_OF_CONTRACT
    assert not ops.prepare.calls


# ------------------------------------------- RocmNoPEPrologue.forward: Kimi-K3.1's NoPE indexer after its GEMMs

NOPE = ROUTES["sglang.srt.layers.attention.dsa.indexer_prologue_hip.RocmNoPEPrologue.forward"]


class NopeTail(Op):
    """dsa_indexer_nope_tail's api: asked first (``reason`` is its answer), then called."""

    def __init__(self, reason=None):
        super().__init__((torch.zeros(TOKENS, HEADS, HEAD_DIM), torch.zeros(TOKENS, HEADS)))
        self.reason, self.asked = reason, []

    def fallback_reason(self, **kwargs):
        self.asked.append(kwargs)
        return self.reason


@pytest.fixture
def nope(sglang, monkeypatch):
    """The NoPE prologue's modules over ``sglang``'s: DCP 8 with this rank 3, the monokernel's fused k_norm store
    off; its pool records the layers whose index buffer the route invalidates; its GEMMs record their calls."""
    state = SimpleNamespace(gemms=[], invalidated=[], fuses_k_norm=False)
    indexer = sys.modules["sglang.srt.layers.attention.dsa.dsa_indexer"]
    # the sglang fixture's stand-in of the indexer module, made for this test
    vars(indexer).update(_index_k_dcp=lambda: (8, 3))
    hip = ModuleType("sglang.srt.layers.attention.dsa.dsa_indexer_hip")
    hip.fuse_index_k_norm = lambda indexer, forward_batch: state.fuses_k_norm
    monkeypatch.setitem(sys.modules, hip.__name__, hip)
    monkeypatch.setattr(sys.modules["sglang.srt.layers.attention.dsa"], "dsa_indexer_hip", hip, raising=False)
    pool = SimpleNamespace(
        index_page_size=PAGE_SIZE,
        get_index_k_with_scale_buffer=lambda layer_id: torch.zeros(
            PAGES * PAGE_SIZE * (HEAD_DIM + 4), dtype=torch.uint8
        ),
        invalidate_index_buffer_for_layer=state.invalidated.append,
    )
    context = sys.modules["sglang.srt.model_executor.forward_context"]
    monkeypatch.setattr(context, "get_token_to_kv_pool", lambda: pool)
    return state


def nope_layers(state, **changed):
    """(RocmNoPEPrologue, its Indexer) of Kimi-K3.1 on the op's branch: the merged [wk | weights_proj] weight, k_norm
    a float32 LayerNorm, plain fp8 index-K; ``changed`` replaces what the route reads of either."""
    k_norm = LayerNorm()
    k_norm.weight, k_norm.bias = k_norm.weight.float(), k_norm.bias.float()

    def merged_gemm(layer, x):
        state.gemms.append("key_gate")
        return x.new_zeros(x.shape[0], layer.weight.shape[0])

    def wq_b(q_lora):
        state.gemms.append("wq_b")
        return q_lora.new_zeros(q_lora.shape[0], HEADS * HEAD_DIM), None

    indexer = {
        "k_norm": k_norm,
        "fp4_index_k": False,
        "head_dim": HEAD_DIM,
        "block_size": 128,
        "scale_fmt": "ue8m0",
        "softmax_scale": HEAD_DIM**-0.5,
        "n_heads": HEADS,
        "wk": SimpleNamespace(quant_method=SimpleNamespace(apply=merged_gemm)),
        "wq_b": wq_b,
    }
    prologue = {
        "mono_k_norm": False,
        "k_gate_weight": torch.zeros(HEAD_DIM + HEADS, MODEL, dtype=torch.bfloat16),
    }
    for name, value in changed.items():
        (prologue if name in prologue else indexer)[name] = value
    return SimpleNamespace(**prologue), SimpleNamespace(**indexer)


def nope_forward(prologue, indexer):
    q_lora = torch.zeros(TOKENS, Q_LORA, dtype=torch.bfloat16)
    return NOPE(prologue, indexer, hidden(), q_lora, batch(), LAYER_ID, None)


def test_the_nope_tail_takes_the_decode_after_sglangs_two_gemms(nope, monkeypatch):
    """Served: sglang's merged GEMM and wq_b once each, the layer's index buffer invalidated once, the op on their
    outputs at this rank of DCP 8 and the batch's slots; the head weights [tokens, heads, 1], as sglang's."""
    op = NopeTail()
    monkeypatch.setattr(api, "dsa_indexer_nope_tail", op)
    q_fp8, head_weights = nope_forward(*nope_layers(nope))
    assert nope.gemms == ["key_gate", "wq_b"] and nope.invalidated == [LAYER_ID]
    (call,) = op.calls
    assert call["key_gate"].shape == (TOKENS, HEAD_DIM + HEADS) and call["query"].shape == (
        TOKENS,
        HEADS,
        HEAD_DIM,
    )
    assert (call["rank"], call["cp_world_size"]) == (3, 8) and call["out_cache_loc"].equal(
        torch.arange(TOKENS)
    )
    assert q_fp8.shape == (TOKENS, HEADS, HEAD_DIM) and head_weights.shape == (TOKENS, HEADS, 1)


# what keeps the NoPE indexer with sglang, each named for the setup
NOPE_ELSEWHERE = {
    "monokernel_hand_over": lambda state: {"_mono_pre": object()},
    "store_applies_k_norm": lambda state: setattr(state, "fuses_k_norm", True) or {"mono_k_norm": True},
    "unmerged_wk": lambda state: {"k_gate_weight": None},
    "fp4_index_keys": lambda state: {"fp4_index_k": True},
    "other_scale_format": lambda state: {"scale_fmt": "fp32"},
}


@pytest.mark.parametrize("change", NOPE_ELSEWHERE.values(), ids=list(NOPE_ELSEWHERE))
def test_a_nope_indexer_sglang_runs_another_way_stays_with_sglang_before_its_gemms(nope, monkeypatch, change):
    op = NopeTail()
    monkeypatch.setattr(api, "dsa_indexer_nope_tail", op)
    assert nope_forward(*nope_layers(nope, **change(nope))) is FallbackReason.OUT_OF_CONTRACT
    assert nope.gemms == [] and nope.invalidated == [] and op.asked == [] and op.calls == []


def test_a_call_the_nope_tail_declines_runs_its_gemms_once_on_sglang(nope, monkeypatch):
    """The op is asked before the GEMMs: a call it does not serve returns why, nothing run or invalidated."""
    op = NopeTail(reason=FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(api, "dsa_indexer_nope_tail", op)
    assert nope_forward(*nope_layers(nope)) is FallbackReason.NO_WORKLOAD
    assert len(op.asked) == 1 and op.calls == [] and nope.gemms == [] and nope.invalidated == []
