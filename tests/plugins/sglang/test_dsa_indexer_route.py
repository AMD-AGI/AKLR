# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA indexer's routes (Indexer.forward_cuda and Indexer._forward_cuda_k_only, sglang 1.0.0) on stand-ins of
sglang's modules and of an indexer: the standard preparation goes to the op; what sglang 1.0.0 prepares other
than the op (no RoPE, no Hadamard rotation, bf16 head gates, an MXFP4 or DCP-sharded index-K, the
merged [wk | weights_proj] decode and the NoPE prologue) stays on sglang."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_indexer import api

PREFIX = "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer"
ROUTES = {declared.target: declared.route for declared in hook.routes()}
FORWARD = ROUTES[f"{PREFIX}.forward_cuda"]
KEYS_ONLY = ROUTES[f"{PREFIX}._forward_cuda_k_only"]

TOKENS, HEADS, HEAD_DIM, ROPE_DIM, PAGE_SIZE, TOPK = 2, 4, 128, 64, 64, 8


class LayerNorm:
    """sglang's LayerNorm as the routes read it: affine, with a bias."""

    def __init__(self):
        self.elementwise_affine = self.use_bias = True
        self.weight = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
        self.bias = torch.zeros(HEAD_DIM, dtype=torch.bfloat16)
        self.variance_epsilon = 1e-6


class Op:
    """An op's api: takes every call, records it."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def fallback_reason(self, **kwargs):
        return None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


def linear(rows):
    return SimpleNamespace(weight=torch.zeros(rows, 16, dtype=torch.bfloat16), quant_method=None)


class Indexer:
    """sglang 1.0.0's Indexer as the routes read it, on the op's standard path."""

    def __init__(self, **changes):
        self.use_dsa_indexer_fusion = self.use_aiter_fused_fp8_writer = self.is_neox_style = False
        self.use_gfx950_fused_indexer = self.dsa_enable_prefill_cp = False
        self.head_dim, self.rope_head_dim, self.block_size, self.scale_fmt = HEAD_DIM, ROPE_DIM, 128, "ue8m0"
        self.index_topk, self.alt_stream = TOPK, None
        self.k_norm = LayerNorm()
        tables = torch.zeros(16, ROPE_DIM // 2, dtype=torch.bfloat16)
        self.rotary_emb = SimpleNamespace(cos_cache=tables, sin_cache=tables.clone())
        self.wq_b, self.wk, self.weights_proj = linear(HEADS * HEAD_DIM), linear(HEAD_DIM), linear(HEADS)
        # what sglang 1.0.0 added to it, as the op's path has it
        self.skip_rope, self.apply_hadamard, self.bf16_head_gate, self.fp4_index_k = False, True, False, False
        self.rocm_nope_prologue = self._wk_gate_weight = None
        self.__dict__.update(changes)

    def _should_skip_logits_computation(self, forward_batch):
        return False

    def _get_topk_paged(self, forward_batch, layer_id, q_fp8, weights, metadata):
        return torch.zeros(TOKENS, TOPK, dtype=torch.int32)


def batch():
    mode = SimpleNamespace(
        is_decode_or_idle=lambda: True,
        is_target_verify=lambda: False,
        is_draft_extend_v2=lambda: False,
        is_extend_without_speculative=lambda: False,
    )
    return SimpleNamespace(
        forward_mode=mode,
        seq_lens=torch.full((TOKENS,), 100),
        out_cache_loc=torch.arange(TOKENS),
        attn_cp_metadata=None,
    )


METADATA = SimpleNamespace(
    get_seqlens_expanded=lambda: torch.full((TOKENS,), 4),
    topk_transform=lambda logits, topk: torch.zeros(logits.shape[0], topk, dtype=torch.int32),
)


@pytest.fixture
def sglang(monkeypatch):
    """sglang's modules the routes import; returns the indexer module's stand-in, index-K not sharded."""
    pool = SimpleNamespace(
        index_page_size=PAGE_SIZE,
        get_index_k_with_scale_buffer=lambda layer_id: torch.zeros(
            PAGE_SIZE * (HEAD_DIM + 4), dtype=torch.uint8
        ),
    )
    indexer = dict(
        _is_in_piecewise_or_breakable_cuda_graph=lambda: False,
        is_cp_active=lambda forward_batch: False,
        _use_aiter=True,
        _use_aiter_preshuffle=True,
        _is_fp8_fnuz=False,
        is_graph_dsa_split_op_surface=lambda forward_batch: False,
        DUAL_STREAM_TOKEN_THRESHOLD=1024,
        _broadcast_indexer_topk_from_rank0=lambda topk: topk,
        maybe_capture_indexer_topk=lambda layer_id, topk: topk,
        dsa_shards_index_k=lambda: False,
    )
    modules = {
        "sglang.srt.layers.attention.dsa.dsa_indexer": indexer,
        "sglang.srt.model_executor.forward_context": dict(
            get_attn_backend=lambda: SimpleNamespace(
                get_indexer_metadata=lambda layer_id, forward_batch: METADATA
            ),
            get_token_to_kv_pool=lambda: pool,
        ),
        "sglang.srt.model_executor.runner": dict(get_is_capture_mode=lambda: False),
        "sglang.srt.layers.layernorm": dict(LayerNorm=LayerNorm),
        "sglang.srt.layers.quantization.fp8_utils": dict(aiter_w8a8_block_fp8_linear=None),
        "sglang.srt.layers.quantization.fp8": dict(Fp8LinearMethod=type("Fp8LinearMethod", (), {})),
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    for package, child in (
        ("sglang.srt.layers.attention.dsa", "dsa_indexer"),
        ("sglang.srt.layers.quantization", "fp8_utils"),
    ):
        module = ModuleType(package)
        setattr(module, child, sys.modules[f"{package}.{child}"])
        monkeypatch.setitem(sys.modules, package, module)
    return sys.modules["sglang.srt.layers.attention.dsa.dsa_indexer"]


@pytest.fixture
def ops(monkeypatch):
    prepare = Op((torch.zeros(TOKENS, HEADS, HEAD_DIM), torch.zeros(TOKENS, HEADS)))
    keys = Op(None)
    monkeypatch.setattr(api, "dsa_indexer_prepare", prepare)
    monkeypatch.setattr(api, "dsa_indexer_key_prepare", keys)
    return SimpleNamespace(prepare=prepare, keys=keys)


def forward(module):
    x = torch.zeros(TOKENS, 16, dtype=torch.bfloat16)
    return FORWARD(module, x, torch.zeros(TOKENS, 16), torch.arange(TOKENS), batch(), 0)


def keys_only(module):
    x = torch.zeros(TOKENS, 16, dtype=torch.bfloat16)
    return KEYS_ONLY(module, x, torch.arange(TOKENS), batch(), 0, None, METADATA)


def test_the_standard_path_goes_to_the_ops(sglang, ops):
    assert forward(Indexer()).shape == (TOKENS, TOPK)
    assert keys_only(Indexer()).shape == (TOKENS, TOPK)
    assert len(ops.prepare.calls) == 1 and len(ops.keys.calls) == 1


KEY_CHANGES = {
    "no_rope": dict(skip_rope=True),
    "no_hadamard": dict(apply_hadamard=False),
    "mxfp4_index_k": dict(fp4_index_k=True),
}


@pytest.mark.parametrize("changes", KEY_CHANGES.values(), ids=KEY_CHANGES.keys())
def test_keys_sglang_prepares_otherwise_stay_with_sglang(sglang, ops, changes):
    assert forward(Indexer(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert keys_only(Indexer(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert not ops.prepare.calls and not ops.keys.calls


def test_an_index_k_sharded_across_dcp_ranks_stays_with_sglang(sglang, ops):
    sglang.dsa_shards_index_k = lambda: True
    assert forward(Indexer()) is FallbackReason.OUT_OF_CONTRACT
    assert keys_only(Indexer()) is FallbackReason.OUT_OF_CONTRACT
    assert not ops.prepare.calls and not ops.keys.calls


QUERY_CHANGES = {
    "bf16_head_gate": dict(bf16_head_gate=True),
    "merged_wk_gate": dict(_wk_gate_weight=torch.zeros(HEAD_DIM + HEADS, 16)),
    "nope_prologue": dict(rocm_nope_prologue=object()),
}


@pytest.mark.parametrize("changes", QUERY_CHANGES.values(), ids=QUERY_CHANGES.keys())
def test_queries_and_gates_sglang_prepares_otherwise_stay_with_sglang(sglang, ops, changes):
    assert forward(Indexer(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert not ops.prepare.calls
