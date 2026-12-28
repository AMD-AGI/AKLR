# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang 1.0.0's DeepSeek-V4 wo_a GEMM on ROCm (deepseek_v4_wo_a_fp8._wo_a_bmm): with DeepSeek-V4.1's 32 x 32
weight blocks, kept in aiter's (16, 16) shuffle, served by AKLR's mxfp8_batched_linear on sglang's operands; a
128 x 128-block weight (row-major on gfx950) and a call the op declines stay sglang's."""

import pytest
import torch

from aklr.core.contract.semantics import Preshuffle
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mxfp8_batched_linear import api
from aklr.plugins.sglang.layers.mxfp8_batched_linear.contract import MXFP8_BATCHED_LINEAR
from tests.op_case import OpCase

TARGET = "sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8._wo_a_bmm"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route

T, G, R, D = 6, 2, 64, 256


class Op:
    """An AKLR op: records each call, returns ``result``, else bf16 [T, G, R] ones."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, x, x_scale, w, w_scale, **kwargs):
        self.calls.append((x, x_scale, w, w_scale, kwargs))
        if self.result is not None:
            return self.result
        return torch.ones(x.shape[0], w.shape[0], w.shape[1], dtype=torch.bfloat16)


@pytest.fixture
def op(monkeypatch):
    recorded = Op()
    monkeypatch.setattr(api, "mxfp8_batched_linear", recorded)
    return recorded


def call(block=32, o_scale_dtype=torch.float8_e8m0fnu):
    """_wo_a_bmm's call: the fp8 attention output per group and its e8m0 scale per ``block`` (the fused
    inverse-RoPE quantizer's float8_e8m0fnu, the Triton quantizer's uint8), sglang's view of the fp8 weight
    and its uint8 e8m0 scale per ``block`` x ``block``."""
    return {
        "o_fp8": torch.zeros(T, G, D, dtype=torch.float8_e4m3fn),
        "weight": torch.zeros(G * R, D, dtype=torch.float8_e4m3fn).view(G, R, -1),
        "o_scale": torch.zeros(T, G, D // block, dtype=o_scale_dtype),
        "weight_scale": torch.zeros(G, R // block, D // block, dtype=torch.uint8),
    }


def test_the_route_is_declared_for_the_sglang_release_it_was_read_on():
    assert DECLARED.versions == ("1.0.0",) and not DECLARED.around


def test_the_contract_tells_aiters_16_by_16_shuffle_by_the_weights_mark():
    variants = MXFP8_BATCHED_LINEAR.layout_variants.by_name
    assert list(variants) == ["row_major", "shuffled_16x16"]
    assert variants["shuffled_16x16"].layouts == {"w": Preshuffle(tile=(16, 16))}
    for name, shuffled in (("row_major", False), ("shuffled_16x16", True)):
        ((fact),) = variants[name].detect_facts
        assert (fact.location, fact.name, fact.expected_value) == ("tensor_attr", "w.is_shuffled", shuffled)
    assert OpCase.of(MXFP8_BATCHED_LINEAR.contract_id).point.layout_variant_name == "shuffled_16x16"


@pytest.mark.parametrize("o_scale_dtype", [torch.float8_e8m0fnu, torch.uint8])
def test_a_32_by_32_block_weight_goes_to_the_op_marked_shuffled_on_sglangs_operands(op, o_scale_dtype):
    arguments = call(o_scale_dtype=o_scale_dtype)
    result = ROUTE(**arguments)
    ((x, x_scale, w, w_scale, kwargs),) = op.calls
    assert x is arguments["o_fp8"] and kwargs == {}
    # the scale bytes as e8m0, the same storage
    assert x_scale.dtype == torch.float8_e8m0fnu and x_scale.shape == (T, G, D // 32)
    assert x_scale.data_ptr() == arguments["o_scale"].data_ptr()
    assert w_scale.dtype == torch.float8_e8m0fnu and w_scale.shape == (G, R // 32, D // 32)
    assert w_scale.data_ptr() == arguments["weight_scale"].data_ptr()
    # the weight's bytes marked is_shuffled; sglang's tensor is left unmarked
    assert w.data_ptr() == arguments["weight"].data_ptr() and w.shape == (G, R, D) and w.is_shuffled is True
    assert not hasattr(arguments["weight"], "is_shuffled")
    assert result.shape == (T, G, R) and result.dtype == torch.bfloat16


def test_a_128_by_128_block_weight_stays_sglangs(op):
    assert ROUTE(**call(block=128)) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


def test_a_call_the_op_declines_stays_sglangs(op):
    op.result = FallbackReason.NO_WORKLOAD
    assert ROUTE(**call()) is FallbackReason.NO_WORKLOAD
