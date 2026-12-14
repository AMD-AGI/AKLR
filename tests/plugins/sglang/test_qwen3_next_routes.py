# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Qwen3-Next routes on stand-ins of sglang 1.0.0: the GDN decode takes the layer's state as
the backend's layer router hands it, and the attention decode takes the layer's KV pools as the
backend reads them, the layer's softmax scale, and gives qkv_proj the member of a fused AR+quant
tuple it consumes."""

import enum
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.qwen3_next import api

ROUTES = {declared.target: declared.route for declared in hook.routes()}
GDN_FORWARD = ROUTES["sglang.srt.models.qwen3_next.Qwen3GatedDeltaNet.forward"]
SELF_ATTENTION = ROUTES["sglang.srt.models.qwen3_next.Qwen3HybridAttentionDecoderLayer.self_attention"]

ROWS = 4


class ForwardMode(enum.Enum):
    DECODE = 1
    EXTEND = 2

    def is_decode(self):
        return self is ForwardMode.DECODE


class Op:
    """An op's api: takes every call, records what it was handed."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def fallback_reason(self, **kwargs):
        return None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


class Fp8LinearMethod(SimpleNamespace):
    """sglang's block-FP8 linear on aiter's CK GEMM: the out_proj that takes the ops' FP8 groups."""


def aiter_w8a8_block_fp8_linear():
    """sglang's name of aiter's CK GEMM, which the routes compare the method's GEMM with."""


class Linear:
    def __init__(self, output=None):
        self.output, self.inputs = output, []
        self.quant_method = Fp8LinearMethod(
            block_quant=True,
            use_mxfp8=False,
            block_fp8_as_mxfp8=False,
            w8a8_block_fp8_linear=aiter_w8a8_block_fp8_linear,
        )
        self.weight = SimpleNamespace(shape=(2048, 2048))

    def __call__(self, x):
        self.inputs.append(x)
        return (self.output if self.output is not None else "proj output"), None


class RMSNormGated(SimpleNamespace):
    pass


class FusedRMSNormGated(SimpleNamespace):
    pass


class AiterAttnBackend(SimpleNamespace):
    pass


class GemmaRMSNorm(SimpleNamespace):
    pass


class RotaryEmbedding(SimpleNamespace):
    pass


class LinearBackend(SimpleNamespace):
    def _track_mamba_state_decode(self, *args):
        self.tracked.append(args)


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the routes import, as stand-ins: the linear and full attention backends."""
    cache = SimpleNamespace(
        conv=[torch.zeros(9, 3072, 3)],
        temporal=torch.zeros(9, 16, 128, 128),
        replayssm_d=None,
        replayssm_k=None,
        replayssm_g=None,
    )
    linear = LinearBackend(
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.zeros(ROWS, dtype=torch.int32),
            replayssm_write_pos=None,
            replayssm_force_flush=None,
        ),
        # the layer's state, as the backend's layer router hands it
        state_layer_cache=lambda layer_id: cache,
        tracked=[],
        cache=cache,
    )
    full = AiterAttnBackend(
        use_mla=False,
        use_triton_unified_attention=False,
        kv_cache_is_vectorized_5d=False,
        use_sliding_window_kv_pool=False,
        dcp_world_size=1,
        max_context_len=8192,
        # the layer's K and V pools, as the backend's layer router reads them
        kv_layers=SimpleNamespace(read=lambda layer_id: SimpleNamespace(kv=lambda: ("keys", "values"))),
        forward_metadata=SimpleNamespace(kv_indptr="kv_indptr", kv_indices=torch.zeros(ROWS * 8192)),
    )
    attention = SimpleNamespace(linear_attn_backend=linear, full_attn_backend=full)
    model = {
        "_is_hip": True,
        # a fused AR+quant boundary's (bf16, fp8, scale): qkv_proj takes the FP8 pair
        "_select_fused_ar_input_for_linear": lambda hidden, linear: (
            hidden[1:] if isinstance(hidden, tuple) else hidden
        ),
    }
    modules = {
        "sglang.srt.models.qwen3_next": model,
        "sglang.srt.model_executor.forward_batch_info": {"ForwardMode": ForwardMode},
        "sglang.srt.model_executor.forward_context": {"get_attn_backend": lambda: attention},
        "sglang.srt.runtime_context": {
            "get_forward": lambda: SimpleNamespace(sp_active=False),
            "get_lora": lambda: SimpleNamespace(enable_lora=False),
        },
        "sglang.srt.layers.quantization.fp8": {"Fp8LinearMethod": Fp8LinearMethod},
        "sglang.srt.layers.quantization.fp8_utils": {
            "aiter_w8a8_block_fp8_linear": aiter_w8a8_block_fp8_linear,
            "use_aiter_triton_gemm_w8a8_tuned_gfx950": lambda *shape: False,
        },
        "sglang.kernels.ops.attention.fla.fused_norm_gate": {"FusedRMSNormGated": FusedRMSNormGated},
        "sglang.kernels.ops.attention.fla.layernorm_gated": {"RMSNorm": RMSNormGated},
        "sglang.srt.layers.attention.aiter_backend": {"AiterAttnBackend": AiterAttnBackend},
        "sglang.srt.layers.layernorm": {"GemmaRMSNorm": GemmaRMSNorm},
        "sglang.srt.layers.rotary_embedding": {"RotaryEmbedding": RotaryEmbedding},
    }
    for name, attrs in modules.items():
        stand_in = ModuleType(name)
        stand_in.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stand_in)
    models = ModuleType("sglang.srt.models")
    models.qwen3_next = sys.modules["sglang.srt.models.qwen3_next"]
    monkeypatch.setitem(sys.modules, "sglang.srt.models", models)
    return attention


def test_a_gdn_decode_takes_the_layer_state_the_router_hands(sglang, monkeypatch):
    op = Op((None, torch.zeros(ROWS, 2048), torch.zeros(ROWS, 16)))
    monkeypatch.setattr(api, "qwen3_next_gdn_decode_group_fp8_quant", op)
    projections = torch.zeros(ROWS, 3072 + 2048), torch.zeros(ROWS, 32)
    layer = SimpleNamespace(
        attn=SimpleNamespace(
            activation="silu", layer_id=3, head_k_dim=128, conv_weights=torch.zeros(3072, 4), bias=None
        ),
        norm=RMSNormGated(
            activation="silu",
            norm_before_gate=True,
            group_size=None,
            bias=None,
            eps=1e-6,
            weight=torch.zeros(128),
        ),
        A_log=torch.zeros(16),
        dt_bias=torch.zeros(16),
        out_proj=Linear(),
        _forward_input_proj=lambda hidden: projections,
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, logical_forward_mode=ForwardMode.DECODE)
    assert GDN_FORWARD(layer, torch.zeros(ROWS, 2048), batch) == "proj output"
    (call,) = op.calls
    cache = sglang.linear_attn_backend.cache
    assert call["conv_state"] is cache.conv[0] and call["delta_state"] is cache.temporal
    assert len(sglang.linear_attn_backend.tracked) == 1


def test_an_attention_decode_reads_the_layers_pools_at_its_scale(sglang, monkeypatch):
    op = Op((torch.zeros(ROWS, 8, 256), torch.zeros(ROWS, 16)))
    monkeypatch.setattr(api, "qwen3_next_gated_attention_decode_group_fp8_quant", op)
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
            scaling=0.05,
        ),
        rotary_emb=RotaryEmbedding(
            cos_sin_cache=torch.zeros(64, 64),
            _force_native=False,
            is_neox_style=True,
            rotary_dim=api.ROTARY_DIM,
            head_size=256,
        ),
        qkv_proj=Linear(torch.zeros(ROWS, 4608, dtype=torch.bfloat16)),
        o_proj=Linear(),
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, spec_info=None, out_cache_loc=torch.arange(ROWS))
    fp8, scales = torch.zeros(ROWS, 2048, dtype=torch.float8_e4m3fn), torch.ones(ROWS, 16)
    hidden = (torch.zeros(ROWS, 2048, dtype=torch.bfloat16), fp8, scales)
    out = SELF_ATTENTION(layer, torch.zeros(ROWS, dtype=torch.int64), hidden, batch)
    assert out == "proj output"
    (call,) = op.calls
    assert (call["key_cache"], call["value_cache"], call["scale"]) == ("keys", "values", 0.05)
    (projected,) = layer.qkv_proj.inputs
    assert projected[0] is fp8 and projected[1] is scales
