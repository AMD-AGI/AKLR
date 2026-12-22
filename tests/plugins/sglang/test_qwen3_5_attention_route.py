# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3.5 attention route's choice of op, on stand-ins of sglang 1.0.0: decode on the decode
ops of the backend's KV cache dtype, the prefill of fresh sequences on the prefill ops with the
backend's sequence boundaries and longest sequence, and every other extend batch, and what no op
serves on BF16 pools, on sglang's own path."""

import enum
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.qwen3_5 import api

TARGET = "sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.self_attention"
(SELF_ATTENTION,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

LENGTHS = [3, 5]
ROWS = sum(LENGTHS)


class ForwardMode(enum.Enum):
    DECODE = 1
    EXTEND = 2
    MIXED = 3

    def is_decode(self):
        return self is ForwardMode.DECODE


class Op:
    """An op's api: takes every call, records what it was handed."""

    def __init__(self, result):
        self.result, self.asked, self.calls = result, 0, []

    def fallback_reason(self, **kwargs):
        self.asked += 1

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class AiterAttnBackend(SimpleNamespace):
    """sglang's aiter backend, as the route checks it."""


class GemmaRMSNorm(SimpleNamespace):
    pass


class MRotaryEmbedding(SimpleNamespace):
    pass


class Fp8LinearMethod(SimpleNamespace):
    """sglang's block-FP8 linear on aiter's CK GEMM: the o_proj that takes the FP8 ops' groups."""


def aiter_w8a8_block_fp8_linear():
    """sglang's name of aiter's CK GEMM, which the route compares the method's GEMM with."""


class Linear:
    def __init__(self, output=None):
        self.output, self.inputs = output, []
        self.quant_method, self.weight = None, SimpleNamespace(shape=(2048, 2048))

    def __call__(self, x):
        self.inputs.append(x)
        return (self.output if self.output is not None else "o_proj output"), None


def layer_of(fp8_groups):
    """A Qwen3.5 attention layer the ops compute, its o_proj block-FP8 on aiter's CK GEMM or not."""
    norm = GemmaRMSNorm(weight=torch.zeros(256), variance_epsilon=1e-6)
    layer = SimpleNamespace(
        q_norm=norm,
        k_norm=norm,
        q_size=2048,
        kv_size=256,
        head_dim=256,
        attn_output_gate=True,
        attn=SimpleNamespace(
            layer_id=0,
            k_scale=None,
            k_scale_float=1.0,
            v_scale=None,
            v_scale_float=1.0,
            logit_cap=0.0,
            sliding_window_size=-1,
            qk_head_dim=256,
            v_head_dim=256,
            # the softmax scale sglang's backend attends at: the layer's
            scaling=0.05,
        ),
        rotary_emb=MRotaryEmbedding(
            cos_sin_cache=torch.zeros(64, 64),
            _force_native=False,
            is_neox_style=True,
            mrope_interleaved=True,
            mrope_interleaved_glm=False,
            mrope_section=list(api.MROPE_SECTION),
            rotary_dim=api.ROTARY_DIM,
            head_size=256,
        ),
        qkv_proj=Linear(torch.zeros(ROWS, 4608, dtype=torch.bfloat16)),
        o_proj=Linear(),
    )
    if fp8_groups:
        layer.o_proj.quant_method = Fp8LinearMethod(
            block_quant=True,
            use_mxfp8=False,
            block_fp8_as_mxfp8=False,
            w8a8_block_fp8_linear=aiter_w8a8_block_fp8_linear,
        )
    return layer


@pytest.fixture
def backend(monkeypatch):
    """sglang 1.0.0's modules the route imports, as stand-ins; returns the attention backend."""
    backend = AiterAttnBackend(
        use_mla=False,
        use_triton_unified_attention=False,
        kv_cache_is_vectorized_5d=False,
        use_sliding_window_kv_pool=False,
        dcp_world_size=1,
        # an FP8 checkpoint's pools; --kv-cache-dtype auto on an unquantized one holds them in BF16
        kv_cache_dtype=torch.float8_e4m3fn,
        # the layer's K and V pools, as the backend's layer router reads them
        kv_layers=SimpleNamespace(read=lambda layer_id: SimpleNamespace(kv=lambda: ("keys", "values"))),
        # a decode graph of requests up to 4096 tokens: 16 partitions of 256, of a 262144-token context's 1024
        forward_metadata=SimpleNamespace(
            kv_indptr="kv_indptr", kv_indices="kv_indices", decode_num_partitions=16
        ),
        max_num_partitions=1024,
        qo_indptr=torch.tensor([0, 3, 8, 0, 0], dtype=torch.int32),
    )
    model = {
        "_is_hip": True,
        "_use_aiter": True,
        "_fp8_tuple_input": lambda o_proj, rows: False,
    }
    modules = {
        "sglang.srt.models.qwen3_5": model,
        "sglang.srt.model_executor.forward_batch_info": {"ForwardMode": ForwardMode},
        "sglang.srt.model_executor.forward_context": {"get_attn_backend": lambda: backend},
        "sglang.srt.layers.attention.aiter_backend": {"AiterAttnBackend": AiterAttnBackend},
        "sglang.srt.layers.layernorm": {"GemmaRMSNorm": GemmaRMSNorm},
        "sglang.srt.layers.rotary_embedding.mrope": {"MRotaryEmbedding": MRotaryEmbedding},
        "sglang.srt.runtime_context": {
            "get_forward": lambda: SimpleNamespace(sp_active=False),
            "get_lora": lambda: SimpleNamespace(enable_lora=False),
        },
        "sglang.srt.layers.quantization.fp8": {"Fp8LinearMethod": Fp8LinearMethod},
        "sglang.srt.layers.quantization.fp8_utils": {
            "aiter_w8a8_block_fp8_linear": aiter_w8a8_block_fp8_linear,
            "use_aiter_triton_gemm_w8a8_tuned_gfx950": lambda *shape: False,
        },
    }
    for name, attrs in modules.items():
        stand_in = ModuleType(name)
        stand_in.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stand_in)
    # the route imports the model module from its package
    models = ModuleType("sglang.srt.models")
    models.qwen3_5 = sys.modules["sglang.srt.models.qwen3_5"]
    monkeypatch.setitem(sys.modules, "sglang.srt.models", models)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return backend


@pytest.fixture
def ops(monkeypatch):
    """The five attention ops, each taking every call."""
    made = {
        "gated_attention_decode_group_fp8_quant": Op((torch.zeros(ROWS, 8, 256), torch.zeros(ROWS, 16))),
        "gated_attention_decode": Op(torch.zeros(ROWS, 2048)),
        "gated_attention_decode_bf16_cache": Op(torch.zeros(ROWS, 2048)),
        "gated_attention_prefill_group_fp8_quant": Op((torch.zeros(ROWS, 8, 256), torch.zeros(ROWS, 16))),
        "gated_attention_prefill": Op(torch.zeros(ROWS, 2048)),
    }
    for name, op in made.items():
        monkeypatch.setattr(api, name, op)
    return made


def batch_of(mode=ForwardMode.EXTEND, prefixes=(0, 0), **overrides):
    batch = SimpleNamespace(
        forward_mode=mode,
        spec_info=None,
        out_cache_loc=torch.arange(ROWS),
        extend_seq_lens_cpu=LENGTHS,
        extend_prefix_lens_cpu=list(prefixes),
        batch_size=len(LENGTHS),
        attn_attend_prefix_cache=False,
    )
    batch.__dict__.update(overrides)
    return batch


def forward(layer, batch):
    return SELF_ATTENTION(layer, torch.zeros(3, ROWS, dtype=torch.int64), torch.zeros(ROWS, 4096), batch)


@pytest.mark.parametrize("fp8_groups", [True, False], ids=["fp8_o_proj", "bf16_o_proj"])
def test_fresh_sequences_prefill_on_the_prefill_ops(backend, ops, monkeypatch, fp8_groups):
    """A block-FP8 o_proj takes the FP8 prefill op's values and scales, a BF16 one the BF16 op's
    rows; both handed the backend's boundaries of the batch's sequences and the longest one."""
    layer = layer_of(fp8_groups)
    assert forward(layer, batch_of()) == "o_proj output"
    name = "gated_attention_prefill_group_fp8_quant" if fp8_groups else "gated_attention_prefill"
    (call,) = ops[name].calls
    assert all(not op.calls for n, op in ops.items() if n != name)
    assert torch.equal(call["cu_seqlens"], torch.tensor([0, 3, 8], dtype=torch.int32))
    assert call["max_seq_len"] == max(LENGTHS) and "kv_indices" not in call
    (projected,) = layer.o_proj.inputs
    if fp8_groups:
        assert projected[0].shape == (ROWS, 2048) and projected[1] is ops[name].result[1]
    else:
        assert projected is ops[name].result


@pytest.mark.parametrize(
    ("kv_cache_dtype", "name"),
    [
        (torch.float8_e4m3fn, "gated_attention_decode"),
        (torch.bfloat16, "gated_attention_decode_bf16_cache"),
    ],
    ids=["fp8_pools", "bf16_pools"],
)
def test_decode_stays_on_the_decode_ops(backend, ops, monkeypatch, kv_cache_dtype, name):
    """Decode into an o_proj that takes BF16 rows: the decode op of the backend's KV cache dtype,
    handed qkv_proj's output, the backend's KV indices, the batch's slots, the layer's KV pools
    and its softmax scale; o_proj takes its rows."""
    backend.kv_cache_dtype = kv_cache_dtype
    layer = layer_of(fp8_groups=False)
    assert forward(layer, batch_of(ForwardMode.DECODE)) == "o_proj output"
    (call,) = ops[name].calls
    assert all(not op.calls for n, op in ops.items() if n != name)
    assert call["projected_qkv"] is layer.qkv_proj.output
    assert (call["kv_indptr"], call["kv_indices"]) == ("kv_indptr", "kv_indices") and "cu_seqlens" not in call
    assert torch.equal(call["cache_locations"], torch.arange(ROWS))
    assert (call["key_cache"], call["value_cache"], call["scale"]) == ("keys", "values", 0.05)
    # the BF16-pool op alone takes the longest request sglang's launch is sized for
    assert call.get("max_kv_len") == (4096 if kv_cache_dtype == torch.bfloat16 else None)
    assert layer.o_proj.inputs == [ops[name].result]


@pytest.mark.parametrize(
    ("partitions", "context_partitions", "max_kv_len"),
    [
        (16, 1024, 4096),
        (128, 1024, 32768),
        (None, 1024, 262144),
        (None, 512, 131072),
        (None, 100, 32768),
        ("absent", 16, 4096),
    ],
    ids=[
        "p16_graph",
        "p128_graph",
        "pmax_graph",
        "a_131072_token_context",
        "a_context_without_buckets",
        "metadata_without_the_field",
    ],
)
def test_the_bf16_pool_decode_takes_the_longest_request_sglang_s_launch_serves(
    backend, ops, monkeypatch, partitions, context_partitions, max_kv_len
):
    """sglang launches paged_attention_ragged with the partitions of its decode graph's bucket (the
    longest request the graph serves / 256), or the context's without one: the op takes that longest
    request, rounded up to a length its contract lists, and its Baseline launches as many."""
    backend.kv_cache_dtype = torch.bfloat16
    if partitions == "absent":
        del backend.forward_metadata.decode_num_partitions
    else:
        backend.forward_metadata.decode_num_partitions = partitions
    backend.max_num_partitions = context_partitions
    assert forward(layer_of(fp8_groups=False), batch_of(ForwardMode.DECODE)) == "o_proj output"
    (call,) = ops["gated_attention_decode_bf16_cache"].calls
    assert call["max_kv_len"] == max_kv_len


def test_the_bf16_pool_decode_of_a_context_past_the_contract_s_longest_stays_on_sglang(
    backend, ops, monkeypatch
):
    """A context of more partitions than the op's longest request holds: sglang's own path, before any op
    or projection runs."""
    backend.kv_cache_dtype = torch.bfloat16
    backend.forward_metadata.decode_num_partitions = None
    backend.max_num_partitions = 2048
    layer = layer_of(fp8_groups=False)
    assert forward(layer, batch_of(ForwardMode.DECODE)) is FallbackReason.OUT_OF_CONTRACT
    assert all(op.asked == 0 and not op.calls for op in ops.values())
    assert not layer.qkv_proj.inputs


@pytest.mark.parametrize(
    ("mode", "fp8_groups"),
    [(ForwardMode.EXTEND, False), (ForwardMode.EXTEND, True), (ForwardMode.DECODE, True)],
    ids=["prefill", "prefill_fp8_o_proj", "decode_fp8_o_proj"],
)
def test_bf16_pools_have_an_op_for_the_decode_into_a_bf16_o_proj_only(
    backend, ops, monkeypatch, mode, fp8_groups
):
    """On BF16 pools no op serves a prefill, nor a decode whose o_proj takes FP8 groups: sglang's
    own path, before any op or projection runs."""
    backend.kv_cache_dtype = torch.bfloat16
    layer = layer_of(fp8_groups)
    assert forward(layer, batch_of(mode)) is FallbackReason.OUT_OF_CONTRACT
    assert all(op.asked == 0 and not op.calls for op in ops.values())
    assert not layer.qkv_proj.inputs


@pytest.mark.parametrize(
    "batch",
    [
        batch_of(prefixes=(0, 4)),
        batch_of(attn_attend_prefix_cache=True),
        batch_of(extend_prefix_lens_cpu=None),
        batch_of(extend_seq_lens_cpu=[3, 4]),
        batch_of(ForwardMode.MIXED),
    ],
    ids=["prefix", "prefix_chunk", "no_host_prefixes", "padded_rows", "mixed"],
)
def test_other_extend_batches_stay_on_sglang(backend, ops, monkeypatch, batch):
    """A cached prefix (chunked prefill past its first chunk), rows the host lengths do not
    cover, or another mode than extend: sglang's own path, before any op or projection runs."""
    layer = layer_of(fp8_groups=True)
    assert forward(layer, batch) is FallbackReason.OUT_OF_CONTRACT
    assert all(op.asked == 0 and not op.calls for op in ops.values())
    assert not layer.qkv_proj.inputs


def test_a_captured_prefill_stays_on_sglang(backend, ops, monkeypatch):
    """A prefill in a graph capture: the capture would replay its lengths."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert forward(layer_of(fp8_groups=False), batch_of()) is FallbackReason.OUT_OF_CONTRACT
    assert all(op.asked == 0 for op in ops.values())
