# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's wo_a routes (sglang 0.5.23): which calls deepseek_v4_wo_a_mxfp8 serves, as sglang's
Mxfp8Activation, and which stay on sglang, on stand-ins of sglang's gfx950 dense and HIP modules."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v4_wo_a import api

ROUTES = {declared.target: declared.route for declared in hook.routes()}
VERIFY = ROUTES["sglang.srt.models.deepseek_v4._apply_wo_a_bf16_matmul"]
GRID = ROUTES["sglang.srt.models.deepseek_common.amd.deepseek_v4_hip.wo_a_fp8_grid_matmul"]
AMD = "sglang.srt.models.deepseek_common.amd"
# TP4: two groups of the 64 heads' 4096 a rank, each projected to the 1024-wide latent
GROUPS, WIDTH, RANK = 2, 4096, 1024


class Mxfp8Activation:
    def __init__(self, q, scale):
        self.q, self.scale = q, scale


@pytest.fixture
def sglang(monkeypatch):
    """sglang's gfx950 dense and HIP modules; returns the state whose ``split_k`` says whether the wo_a
    kernels' row-dependent K split is allowed (no batch-invariant or deterministic inference)."""
    state = SimpleNamespace(split_k=True)
    package = ModuleType(AMD)
    package.deepseek_v4_gfx95_dense = ModuleType(f"{AMD}.deepseek_v4_gfx95_dense")
    package.deepseek_v4_gfx95_dense.Mxfp8Activation = Mxfp8Activation
    package.deepseek_v4_hip = ModuleType(f"{AMD}.deepseek_v4_hip")
    package.deepseek_v4_hip.wo_a_split_k_allowed = lambda: state.split_k
    for module in (package, package.deepseek_v4_gfx95_dense, package.deepseek_v4_hip):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


@pytest.fixture
def op(monkeypatch):
    """deepseek_v4_wo_a_mxfp8, recording its calls and returning its ``result``, else fp8 codes and ue8m0 scales."""
    state = SimpleNamespace(calls=[], result=None)

    def call(o, wo_a, **kwargs):
        state.calls.append((o, wo_a, kwargs))
        if state.result is not None:
            return state.result
        rows = o.shape[0]
        return torch.zeros(rows, GROUPS * RANK, dtype=torch.float8_e4m3fn), torch.zeros(
            rows, 64, dtype=torch.uint8
        )

    monkeypatch.setattr(api, "deepseek_v4_wo_a_mxfp8", call)
    return state


def attention_out(rows, groups=GROUPS, width=WIDTH, pad=64, dtype=torch.bfloat16):
    """o as sglang hands it to wo_a: [rows, groups, width] over rows ``pad`` elements wider than the heads."""
    return torch.empty(rows, groups * width + pad, dtype=dtype)[:, : groups * width].view(rows, groups, width)


def weight(shape=(GROUPS, RANK, WIDTH), dtype=torch.bfloat16):
    return torch.empty(shape, dtype=dtype)


VERIFY_FLAGS = dict(is_decode=False, is_target_verify=True, fast_path=True, emit_fp8=True)


@pytest.mark.parametrize("rows", [2, 6, 288, 384])
def test_a_tp4_verify_step_hands_wo_b_the_ops_mxfp8_operand(sglang, op, rows):
    o, wo_a = attention_out(rows), weight()
    out = VERIFY(o, wo_a, **VERIFY_FLAGS)
    ((o_in, wo_a_in, kwargs),) = op.calls
    assert o_in is o and wo_a_in is wo_a and kwargs == {"storage": "strided_rows"}
    assert isinstance(out, Mxfp8Activation)
    assert out.q.shape == (rows, GROUPS * RANK) and out.scale.shape == (rows, 64)


@pytest.mark.parametrize("rows", [1, 385])
def test_verify_rows_past_sglangs_verify_regime_stay_on_sglang(sglang, op, rows):
    assert VERIFY(attention_out(rows), weight(), **VERIFY_FLAGS) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls


@pytest.mark.parametrize(
    "flags",
    [
        dict(fast_path=False),
        dict(is_target_verify=False, is_decode=True),
        dict(emit_fp8=False),
        dict(fp8_grid=True),
        dict(fuse_mxfp8_quant=True),
    ],
    ids=["deepseek_v4", "decode", "bf16_out", "fp8_grid_out", "swizzled_out"],
)
def test_a_call_that_is_not_a_v41_verify_emitting_mxfp8_stays_on_sglang(sglang, op, flags):
    assert VERIFY(attention_out(6), weight(), **{**VERIFY_FLAGS, **flags}) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls


@pytest.mark.parametrize(
    ("o", "wo_a"),
    [
        (attention_out(6, groups=4), weight((4, RANK, WIDTH))),
        (attention_out(6), weight((GROUPS, 512, WIDTH))),
        (attention_out(6, dtype=torch.float16), weight(dtype=torch.float16)),
        (torch.empty(6, WIDTH, GROUPS, dtype=torch.bfloat16).transpose(1, 2), weight()),
        (attention_out(6), weight((GROUPS, WIDTH, RANK)).transpose(1, 2)),
    ],
    ids=["tp2_groups", "other_rank", "fp16", "group_stride", "strided_weight"],
)
def test_a_shape_or_layout_the_tp4_kernel_was_not_built_for_stays_on_sglang(sglang, op, o, wo_a):
    assert VERIFY(o, wo_a, **VERIFY_FLAGS) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls


BOTH_ROUTES = pytest.mark.parametrize(
    "call",
    [
        lambda o, wo_a: VERIFY(o, wo_a, **VERIFY_FLAGS),
        lambda o, wo_a: GRID(o, wo_a, False, emit_fp8=True),
    ],
    ids=["verify", "grid"],
)


@BOTH_ROUTES
def test_batch_invariant_or_deterministic_inference_keeps_wo_a_on_sglang(sglang, op, call):
    """The op's K split depends on the row count, so a request's rows would reduce in another order in another batch."""
    sglang.split_k = False
    assert call(attention_out(6), weight()) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls


@BOTH_ROUTES
def test_a_row_stride_off_a_multiple_of_16_stays_on_sglang(sglang, op, call):
    """Triton compiles the kernel per class of the row stride (a multiple of 16 or not): one class keeps a graph
    capture on the binary its warm-up compiled."""
    assert call(attention_out(6, pad=8), weight()) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls


def test_the_ops_fallback_reason_goes_back_to_sglang(sglang, op):
    op.result = FallbackReason.NO_WORKLOAD
    assert VERIFY(attention_out(7), weight(), **VERIFY_FLAGS) is FallbackReason.NO_WORKLOAD
