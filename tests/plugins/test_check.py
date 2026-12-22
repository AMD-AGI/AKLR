# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""python -m aklr check on the made-up operator, right and with one thing wrong at a time."""

import inspect
import json
from pathlib import Path

import pytest
import torch

from aklr.core.operator import Axis, Definition, Tensor
from aklr.core.runtime import dispatcher
from aklr.plugins import check
from tests.fake_op.kernels import workload
from tests.machine import needs_gpu


@pytest.fixture
def with_workload(operator):
    """The made-up operator, which has no kernel, with a workload in its workloads/."""
    directory = Path(inspect.getfile(operator)).parent / "workloads"
    directory.mkdir()
    (directory / "made_up.json").write_text(json.dumps({"description": "", "workloads": [workload(4)]}))
    return operator


def call_result(operator) -> check.CheckResult:
    return check._run_check(operator.name, "call", check._check_call, operator)


def test_an_operator_without_a_kernel_is_checked_on_its_workloads(with_workload):
    assert call_result(with_workload).passed is True


def test_an_operator_without_a_workload_is_not_checked_and_does_not_fail(operator):
    result = call_result(operator)
    assert result.passed is None and "no workload" in result.reason


def test_a_reference_that_changes_an_input_fails(with_workload, monkeypatch):
    monkeypatch.setattr(with_workload.reference, "run", lambda self, a, b, negate=False: a.add_(b))
    result = call_result(with_workload)
    assert result.passed is False and "['a'] are written" in result.reason


def test_outputs_inferred_with_another_shape_fail(with_workload, monkeypatch):
    wrong = {"y": torch.empty(4, 1, device="meta")}
    monkeypatch.setattr(with_workload, "infer_outputs", lambda call: wrong)
    result = call_result(with_workload)
    assert result.passed is False and "infer_outputs says 'y'" in result.reason


def test_a_reference_that_compares_other_than_the_mutable_tensors_fails(operator, monkeypatch):
    monkeypatch.setattr(operator.reference, "criteria", {})
    with pytest.raises(ValueError, match="criteria compare"):
        check._check_definition(operator)


F32 = (torch.float32,)
m = Axis(name="m", description="rows")


def tensor(**settings) -> Tensor:
    return Tensor(shape=(m,), dtypes=F32, description="a tensor", **settings)


def test_an_input_that_must_be_given_after_an_optional_one_fails():
    class Misordered:
        definition = Definition(
            description="y = b",
            inputs={"a": tensor(optional=True), "b": tensor()},
            outputs={"y": tensor(mutable=True)},
        )

    with pytest.raises(ValueError, match="'b' comes after optional input 'a'"):
        check._check_definition(Misordered)


class Doubled:
    """out = 2 * x, written into out and returned."""

    definition = Definition(
        description="out = 2 * x",
        inputs={"x": tensor(), "out": tensor(mutable=True)},
        outputs={"out": tensor(mutable=True)},
    )


@pytest.mark.parametrize(
    ("run", "error"),
    [
        (lambda x, out: 2 * x, "returned as a new tensor"),
        (lambda x, out: out.copy_(x.mul_(2)), "are written"),
    ],
)
def test_a_call_that_does_not_keep_to_the_definition_fails(run, error):
    reference = type("DoubledReference", (), {"run": staticmethod(run)})
    operator = type("DoubledOperator", (Doubled,), {"reference": reference})
    with pytest.raises(ValueError, match=error):
        check._check_reference(operator, {"x": torch.ones(2), "out": torch.zeros(2)})


class Engines:
    """An engine's class: as the made-up operator, and taking what the operator does not."""

    def forward(self, a, b, negate):
        y = a.clone() if b is None else a + b
        return -y if negate else y


def subclass_error(operator, monkeypatch, forward) -> str:
    """What is wrong with a subclass of Engines with this forward, "" for nothing."""
    cls = type("Ours", (Engines,), {"forward": forward})
    layer = cls()
    run = lambda self, a, b, negate=False: Engines.forward(layer, a, b, negate)  # noqa: E731 - as a method
    monkeypatch.setattr(operator.baseline, "run", run)
    group = {"a": torch.ones(2, 3).cuda(), "b": torch.ones(2, 3).cuda(), "negate": False}
    try:
        check._check_subclass(operator, cls, group)
    except ValueError as e:
        return str(e)
    return ""


@needs_gpu
def test_a_subclass_that_keeps_from_the_dispatcher_what_the_operator_does_not_take_is_right(
    operator, monkeypatch
):
    choose = dispatcher(operator, fallback=Engines().forward)

    def forward(self, a, b, negate):
        if b is None or a.dim() != 2 or b.dim() != 2:
            return Engines.forward(self, a, b, negate)
        return choose(a, b, negate)

    assert subclass_error(operator, monkeypatch, forward) == ""


@needs_gpu
def test_a_subclass_that_never_asks_for_a_kernel_fails(operator, monkeypatch):
    forward = lambda self, a, b, negate: Engines.forward(self, a, b, negate)  # noqa: E731 - as a method
    assert "never reaches AKLR's kernel" in subclass_error(operator, monkeypatch, forward)


@needs_gpu
def test_a_subclass_whose_fallback_is_not_the_engines_fails(operator, monkeypatch):
    choose = dispatcher(operator, fallback=lambda a, b, negate: a - b)
    forward = lambda self, a, b, negate: choose(a, b, negate)  # noqa: E731 - as a method
    assert "not the engine's" in subclass_error(operator, monkeypatch, forward)


@needs_gpu
def test_a_call_whose_output_is_wider_than_inferred_fails_when_compiled(operator, monkeypatch):
    """As vLLM's GroupedTopk with a fused shared expert: the operator infers a's shape, [1, 2, 3] comes."""
    monkeypatch.setattr(operator, "infer_outputs", lambda call: {"y": torch.empty(2, 3, device="meta")})
    choose = dispatcher(operator, fallback=Engines().forward)
    forward = lambda self, a, b, negate: choose(a, b, negate)  # noqa: E731 - as a method
    error = subclass_error(operator, monkeypatch, forward)
    assert "with one more axis, compiled" in error and "torch.compile was told" in error


def test_a_plugin_file_that_does_not_load_fails_and_the_others_are_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "ENGINES", ())
    (tmp_path / "missing").mkdir()
    (tmp_path / "missing" / "operator.py").write_text("")
    monkeypatch.setattr(check, "PLUGINS", tmp_path)
    (result,) = check.check()
    assert result.name == "aklr.plugins.missing.operator" and result.passed is False
