# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MLA prepare route (forward_absorb_rocm_prepare, sglang 1.0.0): which calls ask mla_qkv_a_norm, on stand-ins
of sglang's ROCm MLA module and the runtime it reads."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_common import api

ROUTES = {declared.target: declared.route for declared in hook.routes()}
PREPARE = ROUTES[
    "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm."
    "DeepseekMLARocmForwardMixin.forward_absorb_rocm_prepare"
]
ROCM = "sglang.srt.models.deepseek_common.attention_forward_methods"


class UnquantizedLinearMethod:
    pass


class Fp8LinearMethod:
    pass


def module(monkeypatch, name, **attrs):
    stand_in = ModuleType(name)
    stand_in.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, stand_in)
    return stand_in


@pytest.fixture
def asked(monkeypatch):
    """sglang's modules the route reads, on aiter with a bf16 projection the op takes; the arguments the op was
    asked with."""
    inputs = SimpleNamespace(hidden_states_local=None, qkv_latent_=None)
    rocm = module(
        monkeypatch,
        f"{ROCM}.forward_mla_rocm",
        _use_aiter=True,
        _use_aiter_gfx95=False,
        _use_aiter_bpreshuffle_gfx95=False,
        _SGLANG_EXPERIMENTAL_LORA_OPTI=False,
        _is_block_scale_fp8=lambda layer: False,
        is_kv_b_lora_active=lambda attn: False,
        get_attn_tp_context=lambda: SimpleNamespace(input_scattered=False),
    )
    module(monkeypatch, ROCM, forward_mla_rocm=rocm)
    module(monkeypatch, "sglang.srt.model_executor.runner", get_is_capture_mode=lambda: False)
    module(
        monkeypatch, "sglang.srt.layers.quantization.unquant", UnquantizedLinearMethod=UnquantizedLinearMethod
    )
    module(monkeypatch, "sglang.srt.layers.quantization.fp8", Fp8LinearMethod=Fp8LinearMethod)
    fp8_utils = module(monkeypatch, "sglang.srt.layers.quantization.fp8_utils")
    module(monkeypatch, "sglang.srt.layers.quantization", fp8_utils=fp8_utils)
    module(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_forward=lambda: SimpleNamespace(attn_inputs=inputs),
        get_lora=lambda: SimpleNamespace(enable_lora=False),
    )
    calls = []

    def fallback_reason(**call):
        calls.append(call)
        return FallbackReason.DISABLED  # declined: the test ends at the question

    monkeypatch.setattr(api, "mla_qkv_a_norm", SimpleNamespace(fallback_reason=fallback_reason))
    return inputs, calls


def mla_attention(**traits):
    """A DeepSeek MLA attention stand-in whose prepare the bf16 op takes."""
    weight = torch.zeros(1)
    norm = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
    attn = SimpleNamespace(
        q_lora_rank=4,
        fused_qkv_a_proj_with_mqa=SimpleNamespace(
            quant_method=UnquantizedLinearMethod(), bias=None, weight=weight
        ),
        q_b_proj=SimpleNamespace(weight=weight),
        q_a_layernorm=norm,
        kv_a_layernorm=norm,
        alt_stream=None,
        dcp_size=1,
        use_deep_gemm_bmm=False,
    )
    attn.__dict__.update(traits)
    return attn


def prepare(attn, inputs):
    hidden_states = torch.zeros(2, 8)
    inputs.hidden_states_local = hidden_states
    return PREPARE(attn, torch.zeros(2), hidden_states, SimpleNamespace(), None)


def test_a_prepare_the_op_takes_asks_it(asked):
    inputs, calls = asked
    assert prepare(mla_attention(), inputs) is FallbackReason.DISABLED
    assert len(calls) == 1


def test_a_prepare_whose_front_a_monokernel_ran_stays_on_sglang(asked):
    """sglang 1.0.0 takes the projection front a monokernel plugin ran (``_mono_pre``): q, the latent and the q
    latent are already there, and no projection is left to run."""
    inputs, calls = asked
    pre = {"q": torch.zeros(2, 8), "latent": torch.zeros(2, 8), "k_nope": torch.zeros(2, 4), "q_lora": None}
    assert prepare(mla_attention(_mono_pre=pre), inputs) is FallbackReason.OUT_OF_CONTRACT
    assert calls == []
