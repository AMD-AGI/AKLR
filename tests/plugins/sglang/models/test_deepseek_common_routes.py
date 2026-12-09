# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the MLA prepare route leaves to sglang before asking an op, on stand-ins of sglang 1.0.0."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_common import api as deepseek_common

ROUTES = {declared.target: declared.route for declared in hook.routes()}
PREPARE = ROUTES[
    "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm."
    "DeepseekMLARocmForwardMixin.forward_absorb_rocm_prepare"
]


class Op:
    """The qkv latent norm op's api: declines every call at its dispatch check, and records it."""

    def __init__(self):
        self.asked = 0

    def fallback_reason(self, **kwargs):
        self.asked += 1
        return FallbackReason.NO_WORKLOAD

    def __call__(self, **kwargs):
        pytest.fail("the op ran after declining")


class UnquantizedLinearMethod:
    pass


class Fp8LinearMethod:
    pass


def stand_in(monkeypatch, name, **attributes):
    """sglang's module ``name`` as a stand-in holding ``attributes``; its package holds it."""
    module = ModuleType(name)
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    package, _, leaf = name.rpartition(".")
    parent = sys.modules.get(package)
    if parent is None:
        parent = ModuleType(package)
        monkeypatch.setitem(sys.modules, package, parent)
    monkeypatch.setattr(parent, leaf, module, raising=False)
    return module


@pytest.fixture
def hidden_states():
    return torch.zeros(4, 16, dtype=torch.bfloat16)


@pytest.fixture
def prepare(monkeypatch, hidden_states):
    """sglang's prepare on aiter, a bf16 fused qkv_a projection whose latent sglang has not fetched yet; returns
    the op, recording what it is asked."""
    stand_in(monkeypatch, "sglang.srt.model_executor.runner", get_is_capture_mode=lambda: False)
    stand_in(
        monkeypatch,
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm",
        get_attn_tp_context=lambda: SimpleNamespace(input_scattered=False),
        is_kv_b_lora_active=lambda attn: False,
        _use_aiter=True,
        _use_aiter_gfx95=False,
        _SGLANG_EXPERIMENTAL_LORA_OPTI=False,
    )
    stand_in(
        monkeypatch, "sglang.srt.layers.quantization.unquant", UnquantizedLinearMethod=UnquantizedLinearMethod
    )
    stand_in(monkeypatch, "sglang.srt.layers.quantization.fp8", Fp8LinearMethod=Fp8LinearMethod)
    stand_in(monkeypatch, "sglang.srt.layers.quantization.fp8_utils")
    inputs = SimpleNamespace(hidden_states_local=hidden_states, qkv_latent_=None)
    stand_in(
        monkeypatch,
        "sglang.srt.runtime_context",
        get_forward=lambda: SimpleNamespace(attn_inputs=inputs),
        get_lora=lambda: SimpleNamespace(enable_lora=False),
    )
    op = Op()
    monkeypatch.setattr(deepseek_common, "mla_qkv_a_norm", op)
    return op


def attention(**overrides):
    """A DeepSeek MLA layer with a compressed query and a bf16 fused qkv_a projection, without DCP or LoRA."""
    norm = SimpleNamespace(weight=torch.ones(8, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer = {
        "q_lora_rank": 8,
        "fused_qkv_a_proj_with_mqa": SimpleNamespace(
            quant_method=UnquantizedLinearMethod(),
            weight=torch.zeros(20, 16, dtype=torch.bfloat16),
            bias=None,
        ),
        "q_a_layernorm": norm,
        "kv_a_layernorm": norm,
        "alt_stream": None,
        "dcp_size": 1,
        "use_deep_gemm_bmm": False,
    }
    layer.update(overrides)
    return SimpleNamespace(**layer)


@pytest.mark.parametrize(
    ("front", "asked"),
    [(None, 1), ({"q": torch.zeros(4, 8)}, 0)],
    ids=["no_front", "monokernel_front"],
)
def test_a_layer_whose_projection_front_a_monokernel_ran_stays_on_sglang(
    prepare, hidden_states, front, asked
):
    """sglang 1.0.0's prepare takes the qkv latent, its norms and q_b_proj from a monokernel's projection front
    (``_mono_pre`` on the layer) when one ran them: the route would project and normalize again."""
    layer = attention() if front is None else attention(_mono_pre=front)
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend_or_draft_extend_or_mixed=lambda: False))
    reason = PREPARE(layer, torch.zeros(4, dtype=torch.int64), hidden_states, batch, None)
    assert reason is (FallbackReason.OUT_OF_CONTRACT if front else FallbackReason.NO_WORKLOAD)
    assert prepare.asked == asked
