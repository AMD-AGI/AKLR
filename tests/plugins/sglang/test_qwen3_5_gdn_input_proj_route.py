# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of sglang's GDN input projections (Qwen3_5GatedDeltaNet._forward_input_proj, the same code from
0.5.22 to 1.0.0), on stand-ins: where both projections are Quark per-token FP8 on plain BF16 rows, the rows are
quantized once and both GEMMs take that quantization; any other layer, LoRA, a capture on sglang's side stream or
AKLR_DISABLE keeps sglang's own."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook

TARGET = "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj"
(INPUT_PROJ,) = (declared.route for declared in hook.routes() if declared.target == TARGET)
ROWS, QKVZ, BA = 5, 640, 12


class QuarkW8A8Fp8:
    per_token, weight_qscheme, cutlass_fp8_supported = True, "per_channel", False


class Linear:
    def __init__(self, out_features):
        self.scheme = self.quant_method = QuarkW8A8Fp8()
        self.weight = torch.empty(2560, out_features)
        self.weight_scale = torch.ones(out_features, 1)
        self.input_scale = self.bias = None


class Layer:
    def __init__(self, packed=False):
        self.in_proj_qkvz, self.in_proj_ba = Linear(QKVZ), Linear(BA)
        # sglang's packed [qkvz | ba] weight, kept where it packs the two projections
        self._fused_in_proj_weight = torch.zeros(1) if packed else None
        self.alt_stream = None


@pytest.fixture
def sglang(monkeypatch):
    """sglang's modules the route imports, as stand-ins; records the quantizations and GEMMs."""
    calls = SimpleNamespace(gemms=[], quantized=[], lora=SimpleNamespace(enable_lora=False, lora_paths=None))
    calls.capturing = False

    def apply_fp8_linear(values, weight, weight_scale, input_scale=None, **kwargs):
        calls.gemms.append((values, input_scale, weight, weight_scale, kwargs))
        return torch.zeros(values.shape[0], weight.shape[1])

    def per_token_group_quant_fp8(x, group_size):
        calls.quantized.append((x, group_size))
        return torch.zeros(x.shape, dtype=torch.float8_e4m3fn), torch.ones(x.shape[0], 1)

    modules = {
        "sglang.srt.runtime_context": {"get_lora": lambda: calls.lora},
        "sglang.srt.model_executor.runner": {"get_is_capture_mode": lambda: calls.capturing},
        "sglang.srt.layers.quantization.fp8_utils": {
            "apply_fp8_linear": apply_fp8_linear,
            "per_token_group_quant_fp8": per_token_group_quant_fp8,
        },
    }
    for name, attrs in modules.items():
        stand_in = ModuleType(name)
        stand_in.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, stand_in)
    return calls


def rows():
    return torch.zeros(ROWS, 2560, dtype=torch.bfloat16)


def test_the_route_is_declared_for_0_5_22_to_1_0_0_and_sglang_miles():
    (declared,) = (d for d in hook.routes() if d.route is INPUT_PROJ)
    assert declared.versions == ("0.5.22", "0.5.23", "1.0.0", hook.MILES_BY_RELEASE["1.0.0"])


@pytest.mark.parametrize("case", ["plain", "side_stream_outside_capture"])
def test_both_projections_take_one_quantization(sglang, case):
    """The rows are quantized once, per token (one group of the row's width), and each projection's GEMM takes those
    values and scales with its own weight and weight scale, per-token, as Quark's linear calls it."""
    layer = Layer()
    if case == "side_stream_outside_capture":
        layer.alt_stream = object()
    hidden = rows()
    qkvz, ba = INPUT_PROJ(layer, hidden)
    assert qkvz.shape == (ROWS, QKVZ) and ba.shape == (ROWS, BA)
    ((quantized, group),) = sglang.quantized
    assert quantized is hidden and group == 2560
    (values_q, scales_q, w_q, s_q, kw_q), (values_b, scales_b, w_b, s_b, kw_b) = sglang.gemms
    assert values_q is values_b and scales_q is scales_b
    assert w_q is layer.in_proj_qkvz.weight and s_q is layer.in_proj_qkvz.weight_scale
    assert w_b is layer.in_proj_ba.weight and s_b is layer.in_proj_ba.weight_scale
    assert kw_q["use_per_token_if_dynamic"] and kw_b["use_per_token_if_dynamic"]


@pytest.mark.parametrize(
    "case",
    [
        "tuple_rows",
        "fp32_rows",
        "packed_weight",
        "static_input_scale",
        "bias",
        "block_fp8",
        "lora",
        "lora_paths",
        "side_stream_capture",
    ],
)
def test_other_projections_stay_on_sglang(sglang, case):
    """A fused AR+quant tuple, rows that are not BF16, sglang's packed weight, a static input scale, a bias, a
    projection that is not per-token FP8, LoRA's adapters or a capture that runs in_proj_ba on sglang's side stream:
    sglang's own projections, nothing quantized here."""
    layer = Layer(packed=case == "packed_weight")
    hidden = rows()
    if case == "tuple_rows":
        hidden = (hidden, None, None)
    elif case == "fp32_rows":
        hidden = hidden.float()
    elif case == "static_input_scale":
        layer.in_proj_ba.input_scale = torch.ones(1)
    elif case == "bias":
        layer.in_proj_qkvz.bias = torch.zeros(QKVZ)
    elif case == "block_fp8":
        layer.in_proj_ba.scheme = layer.in_proj_ba.quant_method = SimpleNamespace(
            weight_block_size=[128, 128]
        )
    elif case == "lora":
        sglang.lora = SimpleNamespace(enable_lora=True, lora_paths=None)
    elif case == "lora_paths":
        sglang.lora = SimpleNamespace(enable_lora=False, lora_paths=["adapter"])
    elif case == "side_stream_capture":
        layer.alt_stream, sglang.capturing = object(), True
    assert isinstance(INPUT_PROJ(layer, hidden), FallbackReason)
    assert not sglang.quantized and not sglang.gemms


def test_aklr_disable_keeps_sglangs_projections(sglang, monkeypatch):
    """The route's id in AKLR_DISABLE turns it off."""
    monkeypatch.setenv("AKLR_DISABLE", "qwen3_5_gdn_in_proj_one_quant@1.0")
    env.reset_cache()
    assert INPUT_PROJ(Layer(), rows()) is FallbackReason.DISABLED
    assert not sglang.quantized and not sglang.gemms
