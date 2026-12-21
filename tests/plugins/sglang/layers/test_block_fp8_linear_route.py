# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""block_fp8_linear's route on Fp8LinearMethod.apply (sglang 1.0.0): which calls the op takes, with the input as a
2-D view, on which copy of the block scale, and which stay on sglang's aiter_w8a8_block_fp8_linear."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.block_fp8_linear import api

pytest.importorskip("sglang.srt.layers.quantization.fp8_utils")

ROUTE = {declared.target: declared.route for declared in hook.routes()}[
    "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.apply"
]
N, K = 2048, 7168


@pytest.fixture
def fp8_utils(monkeypatch):
    from sglang.srt.layers.quantization import fp8_utils

    monkeypatch.setattr(api, "aiter_bpreshuffle_on", lambda: True)
    return fp8_utils


@pytest.fixture
def op(monkeypatch):
    """block_fp8_linear, recording its calls and returning ``result`` (else a zero [m, n] bf16); it serves an e8m0
    scale when ``serves_e8m0``."""
    state = SimpleNamespace(calls=[], result=None, serves_e8m0=False, asked=[])

    def call(x, w, w_scale):
        state.calls.append((x, w, w_scale))
        return (
            state.result
            if state.result is not None
            else torch.zeros(x.shape[0], w.shape[0], dtype=torch.bfloat16)
        )

    def fallback_reason(*, x, w, w_scale):
        state.asked.append(w_scale)
        return None if state.serves_e8m0 else FallbackReason.NO_SCHEMA

    call.fallback_reason = fallback_reason
    monkeypatch.setattr(api, "block_fp8_linear", call)
    return state


def method(fp8_utils, **changes):
    fields = dict(
        use_marlin=False,
        block_quant=True,
        use_mxfp8=False,
        block_fp8_as_mxfp8=False,
        weight_block_size=[128, 128],
        w8a8_block_fp8_linear=fp8_utils.aiter_w8a8_block_fp8_linear,
    )
    return SimpleNamespace(**{**fields, **changes})


def layer(**changes):
    fields = dict(
        weight=torch.empty(N, K, dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.full((N // 128, K // 128), 0.3),
        aiter_bpreshuffled=True,
    )
    return SimpleNamespace(**{**fields, **changes})


def test_a_bf16_input_on_a_preshuffled_weight_goes_to_the_op_as_rows(fp8_utils, op):
    lin, x = layer(), torch.empty(3, 2, K, dtype=torch.bfloat16)
    out = ROUTE(method(fp8_utils), lin, x)
    ((x_in, w_in, scale_in),) = op.calls
    assert x_in.shape == (6, K) and x_in.data_ptr() == x.data_ptr()
    assert w_in is lin.weight and scale_in is lin.weight_scale_inv
    assert out.shape == (3, 2, N)


def test_the_ops_fallback_reaches_sglang(fp8_utils, op):
    op.result = FallbackReason.NO_WORKLOAD
    assert (
        ROUTE(method(fp8_utils), layer(), torch.empty(5, K, dtype=torch.bfloat16))
        is FallbackReason.NO_WORKLOAD
    )


@pytest.mark.parametrize(
    "case",
    [
        "bias",
        "quantized_input",
        "fp16_input",
        "empty_input",
        "row_major_weight",
        "marlin",
        "mxfp8",
        "block_fp8_as_mxfp8",
        "block_32",
        "other_linear",
        "no_bpreshuffle",
    ],
)
def test_other_paths_stay_on_sglang(fp8_utils, op, monkeypatch, case):
    m, lin, x, bias = method(fp8_utils), layer(), torch.empty(4, K, dtype=torch.bfloat16), None
    if case == "bias":
        bias = torch.empty(N)
    elif case == "quantized_input":
        x = (torch.empty(4, K, dtype=torch.float8_e4m3fn), torch.empty(4, K // 128))
    elif case == "fp16_input":
        x = x.half()
    elif case == "empty_input":
        x = x[:0]
    elif case == "row_major_weight":
        lin.aiter_bpreshuffled = False
    elif case == "marlin":
        m.use_marlin = True
    elif case == "mxfp8":
        m.use_mxfp8 = True
    elif case == "block_fp8_as_mxfp8":
        m.block_fp8_as_mxfp8 = True
    elif case == "block_32":
        m.weight_block_size = [32, 32]
    elif case == "other_linear":
        m.w8a8_block_fp8_linear = object()
    elif case == "no_bpreshuffle":
        monkeypatch.setattr(api, "aiter_bpreshuffle_on", lambda: False)
    assert ROUTE(m, lin, x, bias) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls


def pow2_layer():
    scale = torch.exp2(torch.randint(-20, 4, (N // 128, K // 128)).float())
    return layer(weight_scale_inv=scale)


def test_a_power_of_two_scale_gets_an_exact_e8m0_copy():
    lin = pow2_layer()
    copy = api.e8m0_scale(lin)
    assert copy.dtype == torch.float8_e8m0fnu
    assert torch.equal(copy.float(), lin.weight_scale_inv)
    assert api.e8m0_scale(lin) is copy


def test_a_scale_that_is_not_a_power_of_two_has_no_e8m0_copy():
    lin = pow2_layer()
    lin.weight_scale_inv[3, 5] = 0.3
    assert api.e8m0_scale(lin) is None


def test_an_in_place_reload_rebuilds_the_copy():
    lin = pow2_layer()
    first = api.e8m0_scale(lin)
    lin.weight_scale_inv.mul_(2.0)
    second = api.e8m0_scale(lin)
    assert second is not first and torch.equal(second.float(), lin.weight_scale_inv)


def test_the_op_gets_the_e8m0_copy_where_it_serves_it(fp8_utils, op):
    op.serves_e8m0 = True
    lin = pow2_layer()
    ROUTE(method(fp8_utils), lin, torch.empty(4, K, dtype=torch.bfloat16))
    ((_, _, scale_in),) = op.calls
    assert scale_in.dtype == torch.float8_e8m0fnu and op.asked == [scale_in]


def test_the_op_gets_the_fp32_scale_where_it_does_not_serve_the_e8m0_copy(fp8_utils, op):
    lin = pow2_layer()
    ROUTE(method(fp8_utils), lin, torch.empty(4, K, dtype=torch.bfloat16))
    ((_, _, scale_in),) = op.calls
    assert scale_in is lin.weight_scale_inv and len(op.asked) == 1
