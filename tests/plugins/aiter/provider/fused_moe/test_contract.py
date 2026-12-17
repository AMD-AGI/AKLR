# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax TP8's 384-wide experts require padded, shuffled E8M0 scales; DeepSeek-V4.1-Flash's experts at TP4
store their 576 columns as 640."""

import json

import pytest

from aklr.core.contract.semantics import to_float32
from aklr.plugins.aiter.provider.fused_moe.contract import FUSED_MOE
from tests.op_case import OpCase
from tests.plugins.aiter.provider.cases import SMALL_POINTS


def test_swiglu_accepts_384_wide_experts():
    point = next(
        p
        for p in SMALL_POINTS
        if p.contract_id == "fused_moe@1.0"
        and p.attrs["activation"] == "swiglu"
        and not p.attrs["has_expert_mask"]
    )
    point = point.model_copy(update={"axes": point.axes | {"inter_dim": 384}})
    assert FUSED_MOE.domain.contains(point)


def padded(gate_mode="interleave", pad=64):
    """A fused MoE Point whose experts' last ``pad`` columns are padding: DeepSeek-V4.1-Flash's 2304 / 4 = 576
    stored as 640 at vLLM's TP4 (the clamped SwiGLU, gate and up rows interleaved), or SMALL_POINTS' first at
    768."""
    point = next(
        p
        for p in SMALL_POINTS
        if p.contract_id == "fused_moe@1.0"
        and p.attrs["gate_mode"] == gate_mode
        and not p.attrs["has_expert_mask"]
    )
    inter_dim = 640 if gate_mode == "interleave" else 768
    axes = point.axes | {"n_tokens": 8, "model_dim": 256, "n_experts": 8, "inter_dim": inter_dim}
    return point.model_copy(update={"axes": axes, "attrs": point.attrs | {"intermediate_pad": pad}})


@pytest.mark.parametrize(
    ("gate_mode", "pad", "inside"),
    [("interleave", 64, True), ("interleave", 0, True), ("separated", 0, True), ("separated", 64, False)],
)
def test_gate_up_interleaved_experts_take_an_intermediate_pad(gate_mode, pad, inside):
    assert FUSED_MOE.domain.contains(padded(gate_mode, pad)) == inside


def test_a_padded_experts_weights_are_drawn_zero_in_the_padding():
    inputs = OpCase(padded()).inputs()
    w1, w2 = to_float32(inputs["w1"], "float4_e2m1"), to_float32(inputs["w2"], "float4_e2m1")
    gate, up = w1.chunk(2, dim=1)
    for own, padding in (
        gate.split((576, 64), dim=1),
        up.split((576, 64), dim=1),
        w2.split((576, 64), dim=2),
    ):
        assert padding.count_nonzero() == 0 and own.count_nonzero() > 0


def test_an_unpadded_schema_keeps_its_text():
    """The schemas committed before the pad name no intermediate_pad and draw finite weights."""
    schema = json.loads(OpCase(padded(pad=0)).schema().schema_text())
    assert "intermediate_pad" not in schema["attrs"]
    assert (
        schema["inputs"]["w1"]["distribution"] == schema["inputs"]["w2"]["distribution"] == {"kind": "finite"}
    )
