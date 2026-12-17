# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's aiter MoE experts on MXFP4 weights it padded: the call AKLR's fused_moe takes with the padding, and the
calls left to vLLM (CPU)."""

import enum
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers import fused_moe_experts as route

MOE = "vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe"
EXPERTS = {declared.callee: declared.route for declared in hook.routes()}[f"{MOE}.rocm_aiter_fused_experts"]
MoEActivation = enum.Enum("MoEActivation", {"SILU": "silu", "GELU": "gelu"})
HIDDEN, TOKENS = 256, 6


@pytest.fixture
def op_calls(monkeypatch):
    """AKLR's fused_moe faked: its calls, each answered with an output of the call's rows."""
    calls = []

    def fused_moe(**arguments):
        calls.append(arguments)
        return torch.ones(arguments["hidden_states"].shape, dtype=arguments["out_dtype"])

    monkeypatch.setattr(route, "fused_moe", fused_moe)
    return calls


def dsv41_call(stored=640, own=576, **changes):
    """``rocm_aiter_fused_experts``' arguments as ``AiterMxfp4Experts.apply`` passes them for DeepSeek-V4.1-Flash
    at TP4: each expert's ``own`` columns stored as ``stored``, the clamped SwiGLU, gate and up rows interleaved."""
    call = {
        "hidden_states": torch.zeros(TOKENS, HIDDEN, dtype=torch.bfloat16),
        "w1": torch.zeros(4, 2 * stored, HIDDEN // 2, dtype=torch.uint8),
        "w2": torch.zeros(4, HIDDEN, stored // 2, dtype=torch.uint8),
        "topk_weights": torch.ones(TOKENS, 2, dtype=torch.bfloat16),
        "topk_ids": torch.zeros(TOKENS, 2, dtype=torch.int64),
        "moe_config": SimpleNamespace(
            intermediate_size_per_partition=stored,
            intermediate_size_per_partition_unpadded=own,
            hidden_dim_unpadded=HIDDEN,
            swiglu_limit=10.0,
        ),
        "quant_type": object(),
        "activation": MoEActivation.SILU,
        "quant_config": SimpleNamespace(
            use_mxfp4_w4a16=True, w1_scale="w1_scale", w2_scale="w2_scale", a1_scale=None, a2_scale=None
        ),
        "output_dtype": torch.bfloat16,
        "moe_sorting_dispatch_policy": 0,
        "gate_mode_override": "interleave",
        "bias1": None,
        "bias2": None,
    }
    return call | changes


def test_a_padded_call_is_fused_moes_told_its_padding(op_calls):
    call = dsv41_call()
    out = EXPERTS(**call)
    (taken,) = op_calls
    assert taken["intermediate_pad"] == 64
    assert taken["w1"] is call["w1"] and taken["w2"] is call["w2"]
    assert (taken["w1_scale"], taken["w2_scale"]) == ("w1_scale", "w2_scale")
    assert (
        taken["activation"] == "silu"
        and taken["quant_type"] == "per_1x32"
        and taken["gate_mode"] == "interleave"
    )
    assert taken["swiglu_limit"] == 10.0 and not taken["doweight_stage1"]
    # the dtypes aiter's kernels take, as vLLM converts them
    assert taken["topk_weights"].dtype == torch.float32 and taken["topk_ids"].dtype == torch.int32
    assert out.shape == (TOKENS, HIDDEN) and out.dtype == torch.bfloat16


def test_a_call_fused_moe_declines_is_vllms(monkeypatch):
    monkeypatch.setattr(route, "fused_moe", lambda **arguments: FallbackReason.NO_WORKLOAD)
    assert EXPERTS(**dsv41_call()) is FallbackReason.NO_WORKLOAD


@pytest.mark.parametrize(
    "changes",
    [
        {"stored": 576},  # no padding: aiter's call, which the aiter provider serves
        {"own": 600},  # less than aiter's 64 columns of padding
        {"bias1": torch.zeros(4, 1280)},  # vLLM tells aiter this padding
        {"expert_mask": torch.ones(8, dtype=torch.int32)},
        {"a1q_scale": torch.ones(1)},
        {"num_local_tokens": torch.ones(1, dtype=torch.int32)},
        {"q_dtype_a": torch.float4_e2m1fn_x2},
        {"shared_w1": torch.zeros(1)},
        {"gate_mode_override": "separated"},
        {"activation": MoEActivation.GELU},
        {"quant_config": None},
        {"hidden_states": torch.zeros(TOKENS, HIDDEN - 128, dtype=torch.bfloat16)},  # a padded hidden size
    ],
    ids=lambda changes: next(iter(changes)),
)
def test_any_other_call_is_vllms(op_calls, changes):
    assert EXPERTS(**dsv41_call(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert op_calls == []


def test_a_static_activation_scale_is_vllms(op_calls):
    quant_config = dsv41_call()["quant_config"]
    quant_config.a1_scale = torch.ones(1)
    assert EXPERTS(**dsv41_call(quant_config=quant_config)) is FallbackReason.OUT_OF_CONTRACT
    assert op_calls == []
