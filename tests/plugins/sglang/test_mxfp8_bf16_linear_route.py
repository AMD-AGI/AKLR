# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's MXFP8 dense linear on gfx950 (dot_scaled_mxfp8_blockscaled_linear, sglang 0.5.23), which
Fp8LinearMethod.apply calls for every dense linear of an MXFP8 checkpoint, served by AKLR's
mxfp8_bf16_linear: a bf16 input of any leading shape goes to the op as rows and comes back in that shape; a
call with an input scale, a bias or another output dtype, and every call under batch-invariant or
deterministic inference, stays sglang's."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mxfp8_bf16_linear import api

TARGET = "sglang.kernels.ops.gemm.mxfp8_amd_gfx95.dot_scaled_mxfp8_blockscaled_linear"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route

N, K = 32, 128


class Op:
    """AKLR's mxfp8_bf16_linear: records each call, returns ``result``, else bf16 rows of the weight's
    width."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, x, weight, weight_scale, **kwargs):
        self.calls.append((x, weight, weight_scale, kwargs))
        if self.result is not None:
            return self.result
        return torch.ones(x.shape[0], weight.shape[0], dtype=torch.bfloat16)


@pytest.fixture
def op(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "mxfp8_bf16_linear", op)
    return op


@pytest.fixture
def sglang(monkeypatch):
    """sglang's batch-invariant and deterministic inference switches, both off until a test turns one on."""
    state = SimpleNamespace(batch_invariant=False, deterministic=False)
    invariant = ModuleType("sglang.srt.batch_invariant_ops")
    invariant.is_batch_invariant_mode_enabled = lambda: state.batch_invariant
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=state.deterministic)
    )
    for module in (invariant, context):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


def call(**changes):
    """Fp8LinearMethod.apply's call for a bf16 input: the weight and its e8m0 bytes as sglang holds them."""
    arguments = {
        "input": torch.zeros(2, 3, K, dtype=torch.bfloat16),
        "weight": torch.zeros(N, K, dtype=torch.float8_e4m3fn),
        "weight_scale": torch.zeros(N, K // 32, dtype=torch.uint8),
        "input_scale": None,
        "bias": None,
    }
    return {**arguments, **changes}


def test_the_route_is_declared_for_sglang_0_5_23_with_its_targets_parameters():
    assert DECLARED.versions == ("0.5.23",) and not DECLARED.around
    parameters = [(p.name, p.default) for p in inspect.signature(ROUTE).parameters.values()]
    empty = inspect.Parameter.empty
    assert parameters == [
        ("input", empty),
        ("weight", empty),
        ("weight_scale", empty),
        ("input_scale", None),
        ("bias", None),
        ("output_dtype", None),
    ]


@pytest.mark.parametrize("output_dtype", [None, torch.bfloat16], ids=["default", "bf16"])
def test_a_bf16_input_goes_to_the_op_as_rows_and_comes_back_in_its_shape(sglang, op, output_dtype):
    arguments = call()
    result = ROUTE(**arguments, output_dtype=output_dtype)
    ((x, weight, weight_scale, kwargs),) = op.calls
    assert x.shape == (6, K) and x.data_ptr() == arguments["input"].data_ptr()
    assert weight is arguments["weight"] and weight_scale is arguments["weight_scale"] and kwargs == {}
    assert result.shape == (2, 3, N) and result.dtype == torch.bfloat16


def test_what_the_op_declines_is_the_routes_answer(sglang, monkeypatch):
    monkeypatch.setattr(api, "mxfp8_bf16_linear", Op(FallbackReason.NO_WORKLOAD))
    assert ROUTE(**call()) is FallbackReason.NO_WORKLOAD


@pytest.mark.parametrize(
    "changes",
    [
        {"input_scale": torch.zeros(6, K // 32, dtype=torch.uint8)},
        {"bias": torch.zeros(N, dtype=torch.bfloat16)},
        {"output_dtype": torch.float16},
        {"output_dtype": torch.float32},
    ],
    ids=["pre-quantized input", "bias", "fp16 output", "fp32 output"],
)
def test_a_call_the_op_does_not_compute_stays_sglangs(sglang, op, changes):
    assert ROUTE(**call(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


@pytest.mark.parametrize("switch", ["batch_invariant", "deterministic"])
def test_batch_invariant_or_deterministic_inference_stays_sglangs(sglang, op, switch):
    """The kernels split K by the row count, so a row's bits would depend on its batch."""
    setattr(sglang, switch, True)
    assert ROUTE(**call()) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []
