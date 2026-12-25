# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's aiter MXFP8 dense linear on gfx950 (aiter_mxfp8_blockscaled_linear, sglang 0.5.23 and 1.0.0) with
the weight kept in aiter's (16, 16) shuffle (weight_preshuffled, SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE): served
by AKLR's mxfp8_linear_preshuffled on sglang's operand, as a plain weight is by mxfp8_linear. A bias, an
empty input and deterministic inference stay sglang's."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.semantics import Preshuffle
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mxfp8_linear import api
from aklr.plugins.sglang.layers.mxfp8_linear_preshuffled.contract import MXFP8_LINEAR_PRESHUFFLED
from tests.op_case import OpCase

TARGET = "sglang.kernels.ops.gemm.mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route

N, K = 64, 256


class Op:
    """An AKLR op: records each call and each question, returns ``result``, else bf16 rows of the weight's
    width; ``declines`` is its answer to ``fallback_reason``."""

    def __init__(self, result=None, declines=None):
        self.result, self.declines, self.calls, self.asked = result, declines, [], []

    def __call__(self, x, x_scale, w, w_scale, **kwargs):
        self.calls.append((x, x_scale, w, w_scale, kwargs))
        if self.result is not None:
            return self.result
        return torch.ones(x.shape[0], w.shape[0], dtype=torch.bfloat16)

    def fallback_reason(self, **call):
        self.asked.append(call)
        return self.declines


@pytest.fixture
def ops(monkeypatch):
    """The route's two ops: the plain weight's and the shuffled one's."""
    plain, shuffled = Op(), Op()
    monkeypatch.setattr(api, "mxfp8_linear", plain)
    monkeypatch.setattr(api, "mxfp8_linear_preshuffled", shuffled)
    return SimpleNamespace(plain=plain, shuffled=shuffled)


@pytest.fixture
def sglang(monkeypatch):
    """sglang's mxfp8_aiter_gfx95 module (its mxfp8_operand records each call: a bf16 input becomes fp8 rows
    and a scale per 32, a quantized one passes as it is) and its deterministic inference switch, off."""
    state = SimpleNamespace(deterministic=False, quantized=[])

    def mxfp8_operand(input_2d, input_scale):
        state.quantized.append((input_2d, input_scale))
        if input_scale is not None:
            return input_2d, input_scale
        rows, k = input_2d.shape
        return (
            torch.zeros(rows, k, dtype=torch.float8_e4m3fn),
            torch.zeros(rows, k // 32, dtype=torch.uint8),
        )

    modules = {name: ModuleType(name) for name in ("sglang", "sglang.kernels", "sglang.kernels.ops")}
    gemm = modules["sglang.kernels.ops.gemm"] = ModuleType("sglang.kernels.ops.gemm")
    route = modules["sglang.kernels.ops.gemm.mxfp8_aiter_gfx95"] = ModuleType(
        "sglang.kernels.ops.gemm.mxfp8_aiter_gfx95"
    )
    route.mxfp8_operand = mxfp8_operand
    gemm.mxfp8_aiter_gfx95 = route
    srt = modules["sglang.srt"] = ModuleType("sglang.srt")
    context = modules["sglang.srt.runtime_context"] = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=state.deterministic)
    )
    srt.runtime_context = context
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return state


def call(**changes):
    """apply_dense's call on the aiter route: bf16 rows of any leading shape, the weight in aiter's (16, 16)
    shuffle, its compact ue8m0 scale per 32 x 32 block."""
    arguments = {
        "input": torch.zeros(2, 3, K, dtype=torch.bfloat16),
        "weight": torch.zeros(N, K, dtype=torch.float8_e4m3fn),
        "weight_scale_ue8m0": torch.zeros(N // 32, K // 32, dtype=torch.uint8),
        "input_scale": None,
        "bias": None,
        "weight_preshuffled": True,
    }
    return {**arguments, **changes}


def test_the_contract_tells_aiters_16_by_16_shuffle_by_the_weights_mark():
    variants = MXFP8_LINEAR_PRESHUFFLED.layout_variants.by_name
    assert list(variants) == ["row_major", "shuffled_16x16"]
    assert variants["shuffled_16x16"].layouts == {"w": Preshuffle(tile=(16, 16))}
    for name, shuffled in (("row_major", False), ("shuffled_16x16", True)):
        ((fact),) = variants[name].detect_facts
        assert (fact.location, fact.name, fact.expected_value) == ("tensor_attr", "w.is_shuffled", shuffled)
    assert OpCase.of(MXFP8_LINEAR_PRESHUFFLED.contract_id).point.layout_variant_name == "shuffled_16x16"


def same_marked_weight(w, weight):
    """``w`` is ``weight``'s bytes marked is_shuffled; sglang's own tensor is left unmarked."""
    return (
        w.data_ptr() == weight.data_ptr()
        and w.shape == weight.shape
        and w.is_shuffled is True
        and not hasattr(weight, "is_shuffled")
    )


def test_the_route_is_declared_for_the_sglang_releases_it_was_tested_on():
    assert DECLARED.versions == ("0.5.23", "1.0.0") and not DECLARED.around


def test_a_shuffled_weight_goes_to_the_shuffled_op_on_sglangs_operand(sglang, ops):
    arguments = call()
    result = ROUTE(**arguments)
    ((rows, input_scale),) = sglang.quantized
    assert rows.shape == (6, K) and rows.data_ptr() == arguments["input"].data_ptr() and input_scale is None
    ((x, x_scale, w, w_scale, kwargs),) = ops.shuffled.calls
    assert x.shape == (6, K) and x.dtype == torch.float8_e4m3fn and x_scale.shape == (6, K // 32)
    assert same_marked_weight(w, arguments["weight"])
    assert w_scale is arguments["weight_scale_ue8m0"] and kwargs == {}
    assert result.shape == (2, 3, N) and result.dtype == torch.bfloat16
    assert ops.plain.calls == [] and ops.plain.asked == []


def test_a_weight_already_marked_is_passed_as_it_is(sglang, ops):
    weight = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
    weight.is_shuffled = True
    ROUTE(**call(weight=weight))
    ((_, _, w, _, _),) = ops.shuffled.calls
    assert w is weight


def test_a_bf16_input_asks_the_shuffled_op_before_sglang_quantizes_it(sglang, ops):
    ops.shuffled.declines = FallbackReason.NO_WORKLOAD
    arguments = call()
    assert ROUTE(**arguments) is FallbackReason.NO_WORKLOAD
    ((asked),) = ops.shuffled.asked
    assert asked["x"].shape == (6, K) and asked["x"].dtype == torch.float8_e4m3fn
    assert asked["x_scale"].shape == (6, K // 32)
    assert same_marked_weight(asked["w"], arguments["weight"])
    assert asked["w_scale"] is arguments["weight_scale_ue8m0"]
    assert sglang.quantized == [] and ops.shuffled.calls == []


def test_a_quantized_input_goes_to_the_shuffled_op_as_it_is(sglang, ops):
    xq = torch.zeros(2, 3, K, dtype=torch.float8_e4m3fn)
    xs = torch.zeros(6, K // 32, dtype=torch.uint8)
    result = ROUTE(**call(input=xq, input_scale=xs))
    ((x, x_scale, _, _, _),) = ops.shuffled.calls
    assert x.data_ptr() == xq.data_ptr() and x.shape == (6, K) and x_scale is xs
    assert result.shape == (2, 3, N)


def test_what_the_shuffled_op_declines_for_a_quantized_input_is_the_routes_answer(sglang, ops):
    ops.shuffled.result = FallbackReason.NO_WORKLOAD
    xs = torch.zeros(6, K // 32, dtype=torch.uint8)
    arguments = call(input=torch.zeros(2, 3, K, dtype=torch.float8_e4m3fn), input_scale=xs)
    assert ROUTE(**arguments) is FallbackReason.NO_WORKLOAD


def test_a_plain_weight_still_goes_to_the_plain_op(sglang, ops):
    arguments = call(weight_preshuffled=False)
    result = ROUTE(**arguments)
    ((_, _, w, _, _),) = ops.plain.calls
    assert w is arguments["weight"] and not hasattr(w, "is_shuffled")
    assert ops.shuffled.calls == [] and ops.shuffled.asked == []
    assert result.shape == (2, 3, N)


@pytest.mark.parametrize(
    "changes",
    [
        {"bias": torch.zeros(N, dtype=torch.bfloat16)},
        {"input": torch.zeros(0, K, dtype=torch.bfloat16)},
    ],
    ids=["bias", "empty input"],
)
def test_a_call_the_op_does_not_compute_stays_sglangs(sglang, ops, changes):
    assert ROUTE(**call(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert ops.shuffled.calls == [] and ops.shuffled.asked == [] and sglang.quantized == []


def test_deterministic_inference_stays_sglangs(sglang, ops):
    sglang.deterministic = True
    assert ROUTE(**call()) is FallbackReason.OUT_OF_CONTRACT
    assert ops.shuffled.calls == [] and sglang.quantized == []
