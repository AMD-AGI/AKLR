# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's block-scaled FP8 linear (fp8_utils.aiter_w8a8_block_fp8_linear) calls aiter's
gemm_a8w8_blockscale_bpreshuffle through its own module global; an aiter without a plugin interface cannot
hand that call to AKLR, so the sglang plugin routes the call site itself to AKLR's gemm_a8w8_blockwise_scaled,
under the conditions of the aiter provider's selector. A call outside them stays aiter's."""

import inspect

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import aiter_gemm, hook

TARGET = "sglang.srt.layers.quantization.fp8_utils.gemm_a8w8_blockscale_bpreshuffle"

M, N, K = 3, 256, 384


def gemm():
    (route,) = (declared.route for declared in hook.routes() if declared.target == TARGET)
    return route


class Op:
    """AKLR's gemm_a8w8_blockwise_scaled: takes every call, records what it was handed."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


@pytest.fixture
def op(monkeypatch):
    op = Op("AKLR's product")
    monkeypatch.setattr(aiter_gemm, "gemm_a8w8_blockwise_scaled", op)
    return op


def column_major(rows: int, groups: int) -> torch.Tensor:
    """A scale per 1 x 128 of the activations as sglang hands it: (rows, groups) over column-major bytes."""
    return torch.as_strided(torch.ones(rows * groups), (rows, groups), (1, rows))


def call(**changes):
    """sglang's call: fp8 rows, a shuffled (n, k) fp8 weight, fp32 scales per 1 x 128 and per 128 x 128, and
    the output dtype by keyword."""
    arguments = {
        "x_scale": column_major(M, K // 128),
        "w_scale": torch.ones(N // 128, K // 128),
        "dtype": torch.bfloat16,
    }
    xq = torch.zeros(M, K, dtype=torch.float8_e4m3fn)
    wq = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
    arguments = {**arguments, **changes}
    return (xq, wq, arguments.pop("x_scale"), arguments.pop("w_scale")), arguments


def test_a_block_scaled_call_is_aklrs_gemm_on_a_shuffled_weight(op):
    args, kwargs = call()
    assert gemm()(*args, **kwargs) == "AKLR's product"
    ((a, b, a_scale, b_scale), handed) = op.calls[0]
    assert a is args[0] and b is args[1] and a_scale is args[2] and b_scale is args[3]
    # aiter's shuffled weight with its column-major activation scale is this operand format of AKLR's op
    assert handed == {"out_dtype": torch.bfloat16, "out": None, "operand_format": "none:preshuffled"}


def test_the_callers_output_buffer_is_the_ops(op):
    out = torch.empty(M, N, dtype=torch.float16)
    args, kwargs = call(dtype=torch.float16, out=out)
    gemm()(*args, **kwargs)
    (_, handed) = op.calls[0]
    assert handed["out"] is out and handed["out_dtype"] == torch.float16


def test_aiters_default_output_is_bf16(op):
    args, _ = call()
    gemm()(*args)
    (_, handed) = op.calls[0]
    assert handed["out_dtype"] == torch.bfloat16


def test_what_the_op_declines_is_the_routes_answer(monkeypatch):
    monkeypatch.setattr(aiter_gemm, "gemm_a8w8_blockwise_scaled", Op(FallbackReason.NO_WORKLOAD))
    args, kwargs = call()
    assert gemm()(*args, **kwargs) is FallbackReason.NO_WORKLOAD


def row_major_marked() -> torch.Tensor:
    scale = torch.ones(M, K // 128)
    scale.is_row_major = True
    return scale


@pytest.mark.parametrize(
    "changes",
    [
        {"x_scale": torch.ones(M, K // 128).view(torch.float8_e8m0fnu)[:, : K // 128]},
        {"w_scale": torch.ones(N // 128, K // 128, dtype=torch.float16)},
        {"x_scale": row_major_marked()},
    ],
    ids=["e8m0 x scale", "w scale not fp32", "x scale marked row-major"],
)
def test_a_call_outside_the_selectors_conditions_stays_aiters(op, changes):
    args, kwargs = call(**changes)
    assert gemm()(*args, **kwargs) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


def test_the_route_takes_what_sglangs_global_takes():
    """sglang's global is aiter's wrapper, (*args, **kwargs): the route replaces it with the same parameters,
    as test_hook asks of every route on the image."""
    kinds = [parameter.kind for parameter in inspect.signature(gemm()).parameters.values()]
    assert kinds == [inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD]


def test_the_route_is_declared_for_the_sglang_releases_whose_call_it_was_read_against():
    """sglang 0.5.23 and 1.0.0 call the global the same way: (q_input, weight, x_scale, w_scale, dtype=)."""
    (versions,) = (declared.versions for declared in hook.routes() if declared.target == TARGET)
    assert versions == ("0.5.23", "1.0.0")
