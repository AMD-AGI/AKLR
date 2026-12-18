# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sglang plugin's kernels: a function under sglang.kernels.ops served by the made-up operator. Run where
sglang is installed.
"""

import sys
import types

import pytest
import torch

from aklr.plugins.sglang import kernels
from aklr.plugins.sglang.kernels import SglKernel, sgl_kernel
from tests.fake_op.kernels import add, call, workload
from tests.machine import needs_gpu

hook_registry = pytest.importorskip("sglang.srt.plugins.hook_registry")
TARGET = "sglang.kernels.ops.made_up.sum"


@pytest.fixture
def sglang_sum(monkeypatch):
    """A module under sglang.kernels.ops whose sum subtracts, so that what ran shows."""
    import sglang.kernels.ops

    module = types.ModuleType("sglang.kernels.ops.made_up")
    module.sum = lambda a, b, negate=False: a - b
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sglang.kernels.ops, "made_up", module, raising=False)
    return module


def register(monkeypatch, *hooks):
    """What sglang does at its start with the plugin, these the hooks declared: registered, then applied."""
    monkeypatch.setattr(kernels, "declared", lambda: list(hooks))
    kernels.register()
    hook_registry.HookRegistry.apply_hooks()


@needs_gpu
def test_a_call_with_a_kernel_runs_it_and_another_runs_sglangs_function(operator, sglang_sum, monkeypatch):
    add(operator, "000000d1", [workload(4)], speedups=[2.0])
    register(monkeypatch, SglKernel(target=TARGET, operator=operator, version=">=0"))
    a, b = call(4)
    assert torch.equal(sglang_sum.sum(a, b), a + b)
    a, b = call(5)
    assert torch.equal(sglang_sum.sum(a, b), a - b)


@pytest.mark.parametrize("off", ["AKLR_PLUGIN", "AKLR_PLUGIN_SGLANG", "requires", "version"])
def test_switched_off_or_for_another_version_sglang_runs_its_own(operator, sglang_sum, monkeypatch, off):
    add(operator, "000000d1", [workload(4)], speedups=[2.0])
    if off == "requires":
        operator.requires = {"torch": "==0.0.1"}
    elif off != "version":
        monkeypatch.setenv(off, "0")
    version = "==0.0.1" if off == "version" else ">=0"
    register(monkeypatch, SglKernel(target=TARGET, operator=operator, version=version))
    a, b = call(4)
    assert torch.equal(sglang_sum.sum(a, b), a - b)


@pytest.mark.parametrize(
    ("target", "function"),
    [
        (TARGET, lambda a, b: a - b),  # not the operator's inputs: negate is missing
        (TARGET, lambda a, b, negate=True: a - b),  # negate left out is True, the operator's is False
        ("sglang.kernels.ops.made_up._sum", lambda a, b, negate=False: a - b),  # private
        ("sglang.srt.made_up.sum", lambda a, b, negate=False: a - b),  # not a kernel function
    ],
)
def test_a_function_that_may_not_be_served_is_refused(operator, sglang_sum, monkeypatch, target, function):
    setattr(sglang_sum, target.rpartition(".")[2], function)
    with pytest.raises(ValueError):
        register(monkeypatch, SglKernel(target=target, operator=operator, version=">=0"))


def test_a_function_two_hooks_name_is_refused(operator, sglang_sum, monkeypatch):
    hook = SglKernel(target=TARGET, operator=operator, version=">=0")
    with pytest.raises(ValueError):
        register(monkeypatch, hook, hook)


def test_an_operator_is_in_the_directory_named_as_a_targets_file_is(operator, monkeypatch):
    here = SglKernel(target=TARGET, operator=operator, version=">=1")
    moved = SglKernel(target="sglang.kernels.ops.older.made_up.sum", operator=operator, version="<1")
    monkeypatch.setattr(kernels.declare, "gather", lambda *args, **kwargs: [here, moved])
    monkeypatch.setattr(operator, "__module__", "aklr.plugins.sglang.kernels.made_up.operator")
    assert kernels.declared() == [here, moved]  # the directory of one of its targets
    monkeypatch.setattr(operator, "__module__", "aklr.plugins.sglang.kernels.sum.operator")
    with pytest.raises(ValueError, match=r"is defined in aklr\.plugins\.sglang\.kernels\.made_up\.operator"):
        kernels.declared()


def test_the_decorator_declares_the_operator_and_leaves_it_as_it_is(operator, monkeypatch):
    monkeypatch.setattr(kernels, "_declared", kernels.declared())  # a copy: the hook is gone after the test
    hook = SglKernel(target=TARGET, operator=operator, version=">=0")
    attributes = dict(vars(operator))
    assert sgl_kernel(target=TARGET, version=">=0")(operator) is operator
    assert dict(vars(operator)) == attributes
    assert kernels._declared[-1] == hook
    assert hook not in kernels.declared()  # the operator is not defined under aklr/plugins/sglang/kernels
