# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A baseline marked compiled runs vLLM's code compiled, its IR ops included. Run where vLLM is installed."""

import pytest
import torch

from aklr.plugins.vllm.vllm_baseline import VllmBaseline

pytest.importorskip("vllm")


class Eager(VllmBaseline):
    compiled = False

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return self.as_served(is_traced)(x)


class Compiled(Eager):
    compiled = True


def is_traced(x: torch.Tensor) -> torch.Tensor:
    return x + 1 if torch.compiler.is_compiling() else x


def test_vllms_code_is_compiled_where_the_baseline_is_marked_so():
    assert Eager().run(torch.zeros(4)).tolist() == [0] * 4
    assert Compiled().run(torch.zeros(4)).tolist() == [1] * 4


def test_an_ir_op_is_traced_through_in_compiled_code():
    from vllm import ir

    wrapped = []

    def norm(x):
        wrapped.append(ir.op._ENABLE_TORCH_WRAP)
        return ir.ops.rms_norm(x, None, 1e-6)

    x = torch.randn(2, 8)
    torch.testing.assert_close(Compiled.as_served(norm)(x), ir.ops.rms_norm(x, None, 1e-6))
    assert wrapped == [False]
    assert ir.op._ENABLE_TORCH_WRAP


def test_a_marked_baseline_raises_where_vllm_compiles_nothing(monkeypatch):
    from vllm.model_executor.custom_op import CustomOp

    monkeypatch.setattr(CustomOp, "maybe_compile", lambda self, function: function)
    with pytest.raises(RuntimeError, match="marked compiled"):
        Compiled.as_served(lambda x: x)


def test_a_marked_baseline_raises_where_torch_stops_compiling(monkeypatch):
    monkeypatch.setattr("aklr.plugins.vllm.vllm_baseline._RECOMPILE_LIMIT", 2)
    rounded = Compiled.as_served(lambda x, mode: torch.div(x, 2, rounding_mode=mode))
    rounded(torch.ones(4), "floor")
    rounded(torch.ones(4), "trunc")
    with pytest.raises(Exception, match="recompile_limit"):
        rounded(torch.ones(4), None)
