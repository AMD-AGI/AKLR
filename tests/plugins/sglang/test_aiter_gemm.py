# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's per-token FP8 linear (fp8_utils.apply_fp8_linear) calls aiter's gemm_a8w8_bpreshuffle through
its own module global; an aiter without a plugin interface cannot hand that call to AKLR, so the sglang
plugin routes the call site itself to AKLR's gemm_a8w8. A call outside that op's contract stays aiter's."""

import inspect

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import aiter_gemm, hook

TARGET = "sglang.srt.layers.quantization.fp8_utils.gemm_a8w8_bpreshuffle"
(GEMM,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

M, N, K = 3, 32, 128


class Op:
    """AKLR's gemm_a8w8: takes every call, records what it was handed."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


@pytest.fixture
def op(monkeypatch):
    op = Op("AKLR's product")
    monkeypatch.setattr(aiter_gemm, "gemm_a8w8", op)
    return op


def call(**changes):
    """sglang's call: fp8 rows and a shuffled (n, k) fp8 weight, a fp32 scale per token and per output column."""
    arguments = {
        "XQ": torch.zeros(M, K, dtype=torch.float8_e4m3fn),
        "WQ": torch.zeros(N, K, dtype=torch.float8_e4m3fn),
        "x_scale": torch.ones(M, 1),
        "w_scale": torch.ones(N, 1),
        "dtype": torch.bfloat16,
    }
    return {**arguments, **changes}


def test_a_per_token_fp8_call_is_aklrs_gemm_on_the_weight_marked_shuffled(op):
    arguments = call()
    assert GEMM(**arguments) == "AKLR's product"
    ((a, b, a_scale, b_scale), kwargs) = op.calls[0]
    assert a is arguments["XQ"] and a_scale is arguments["x_scale"] and b_scale is arguments["w_scale"]
    assert kwargs == {"out_dtype": torch.bfloat16}
    # the op tells a shuffled weight by this mark; sglang's tensor is left as it was
    assert b.is_shuffled is True and b.data_ptr() == arguments["WQ"].data_ptr()
    assert not hasattr(arguments["WQ"], "is_shuffled")


def test_what_the_op_declines_is_the_routes_answer(monkeypatch):
    monkeypatch.setattr(aiter_gemm, "gemm_a8w8", Op(FallbackReason.NO_WORKLOAD))
    assert GEMM(**call()) is FallbackReason.NO_WORKLOAD


@pytest.mark.parametrize(
    "changes",
    [
        {"check": True},
        {"bias": torch.zeros(N)},
        {"XQ": torch.zeros(M, K, dtype=torch.int8), "WQ": torch.zeros(N, K, dtype=torch.int8)},
        {"WQ": torch.zeros(N, 2 * K, dtype=torch.float8_e4m3fn)},
        {"WQ": torch.zeros(K, N, dtype=torch.float8_e4m3fn).t()},
        {"x_scale": torch.ones(1)},
        {"w_scale": torch.ones(1)},
    ],
    ids=[
        "debug check",
        "bias",
        "int8",
        "wider weight",
        "weight not contiguous",
        "per-tensor x",
        "per-tensor w",
    ],
)
def test_a_call_outside_the_contract_stays_aiters(op, changes):
    assert GEMM(**call(**changes)) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


def test_the_route_takes_what_sglangs_global_takes():
    """sglang's global is aiter's wrapper, (*args, **kwargs): the route replaces it with the same parameters,
    as test_hook asks of every route on the image."""
    kinds = [parameter.kind for parameter in inspect.signature(GEMM).parameters.values()]
    assert kinds == [inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD]
