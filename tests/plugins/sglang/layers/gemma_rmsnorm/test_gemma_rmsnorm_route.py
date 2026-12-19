# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""GemmaRMSNorm.forward_hip's route (sglang 1.0.0) on a stand-in of sglang's layernorm module: on its aiter branch
a call without a residual takes gemma_rmsnorm and returns its rows, one with a residual takes
gemma_fused_add_rmsnorm (the post-residual addition added first, as sglang does) and returns the normalized rows and
the new sum, both new tensors; any other branch, and the op's own fallback, leave the call to sglang."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.gemma_rmsnorm import api

TARGET = "sglang.srt.layers.layernorm.GemmaRMSNorm.forward_hip"
(FORWARD_HIP,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS, HIDDEN = 4, 64
FLAGS = ("_use_aiter", "_has_rocm_triton_gemma_rms_norm")


class Op:
    """An op's api: returns ``result`` (or ``reason``), records what it was handed."""

    def __init__(self, result, reason=None):
        self.result, self.reason, self.calls = result, reason, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.reason if self.reason is not None else self.result


def norm():
    return SimpleNamespace(weight=torch.nn.Parameter(torch.randn(HIDDEN)), variance_epsilon=1e-6)


def rows():
    return torch.randn(ROWS, HIDDEN).to(torch.bfloat16)


@pytest.fixture
def layernorm(monkeypatch):
    module = ModuleType("sglang.srt.layers.layernorm")
    module.__dict__.update(dict.fromkeys(FLAGS, True))
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.layernorm", module)
    return module


@pytest.fixture
def ops(monkeypatch):
    made = {
        "gemma_rmsnorm": Op(rows()),
        "gemma_fused_add_rmsnorm": Op((rows(), rows())),
    }
    for name, op in made.items():
        monkeypatch.setattr(api, name, op)
    return made


def test_no_residual_takes_gemma_rmsnorm(layernorm, ops):
    layer, x = norm(), rows()
    out = FORWARD_HIP(layer, x)
    ((args, kwargs),) = ops["gemma_rmsnorm"].calls
    assert (
        args[0] is x and args[1].data_ptr() == layer.weight.data_ptr() and args[2] == layer.variance_epsilon
    )
    assert out is ops["gemma_rmsnorm"].result and not ops["gemma_fused_add_rmsnorm"].calls


def test_a_residual_takes_the_fused_add_and_returns_both(layernorm, ops):
    layer, x, residual = norm(), rows(), rows()
    result = FORWARD_HIP(layer, x, residual)
    ((args, kwargs),) = ops["gemma_fused_add_rmsnorm"].calls
    assert args[0] is x and args[1] is residual and args[2].data_ptr() == layer.weight.data_ptr()
    assert args[3] == layer.variance_epsilon
    assert isinstance(result, tuple) and result == ops["gemma_fused_add_rmsnorm"].result


def test_the_post_residual_addition_goes_into_the_residual_first(layernorm, ops):
    layer, x, residual, addition = norm(), rows(), rows(), rows()
    FORWARD_HIP(layer, x, residual, addition)
    ((args, kwargs),) = ops["gemma_fused_add_rmsnorm"].calls
    torch.testing.assert_close(args[1], residual + addition, rtol=0, atol=0)


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("with_residual", [False, True])
def test_another_branch_of_sglang_falls_back(layernorm, ops, flag, with_residual):
    setattr(layernorm, flag, False)
    residual = rows() if with_residual else None
    assert FORWARD_HIP(norm(), rows(), residual) is FallbackReason.OUT_OF_CONTRACT
    assert not ops["gemma_rmsnorm"].calls and not ops["gemma_fused_add_rmsnorm"].calls


@pytest.mark.parametrize("with_residual", [False, True])
def test_the_ops_fallback_reaches_sglang(layernorm, ops, with_residual):
    for op in ops.values():
        op.reason = FallbackReason.NO_WORKLOAD
    residual = rows() if with_residual else None
    assert FORWARD_HIP(norm(), rows(), residual) is FallbackReason.NO_WORKLOAD
