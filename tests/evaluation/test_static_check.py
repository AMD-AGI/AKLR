# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""static_check on the made-up operator, right and with one thing wrong at a time. Its rules for a kernel's
sources are tested in test_tasks.py.
"""

import inspect
import json
from pathlib import Path

import pytest
import torch

from aklr.core.operator import Axis, Definition, Tensor
from aklr.evaluation.runner import check_operators, kernel_files, operator_files, without_kernels_of
from aklr.evaluation.tasks.static_check import check_operator
from aklr.evaluation.tasks.static_check.operator_definition import RequiredInputsComeFirst
from tests.fake_op.kernels import kernel_file, workload, write


def directory(operator) -> Path:
    return Path(inspect.getfile(operator)).parent


def write_workloads(operator, text: str) -> None:
    (directory(operator) / "workloads").mkdir()
    (directory(operator) / "workloads" / "made_up.json").write_text(text)


def test_the_made_up_operator_has_nothing_wrong(operator):
    write_workloads(operator, json.dumps({"workloads": [workload(4)]}))
    assert check_operator(operator) == []


@pytest.mark.parametrize(
    ("part", "attribute", "value", "said"),
    [
        ("baseline", "run", lambda self, a, b: a + b, "SumBaseline.run: "),
        ("reference", "run", lambda self, a: a, "SumReference.run: "),
        ("initializer", "generate", lambda self: [], ".generate: "),
        ("reference", "criteria", {}, "criteria compare [], the mutable tensors are ['y']"),
        ("reference", "criteria", {"y": {}}, "criteria have none for 'y' in torch.float32"),
    ],
)
def test_a_part_that_does_not_agree_with_the_definition_is_told(
    operator, monkeypatch, part, attribute, value, said
):
    monkeypatch.setattr(getattr(operator, part), attribute, value)
    (found,) = check_operator(operator)
    assert said in found


def test_a_static_run_takes_no_self(operator, monkeypatch):
    monkeypatch.setattr(operator.reference, "run", staticmethod(lambda a, b, negate=False: a + b))
    assert check_operator(operator) == []


def test_an_input_that_must_be_given_after_an_optional_one_is_told():
    def tensor(**settings) -> Tensor:
        shape = (Axis(name="m", description="rows"),)
        return Tensor(shape=shape, dtypes=(torch.float32,), description="a tensor", **settings)

    class Misordered:
        definition = Definition(
            description="y = b",
            inputs={"a": tensor(optional=True), "b": tensor()},
            outputs={"y": tensor(mutable=True)},
        )

    assert list(RequiredInputsComeFirst().check(Misordered)) == [
        "required input 'b' comes after optional input 'a'"
    ]


@pytest.mark.parametrize(("passed", "right"), [("a, b", True), ("a", False), ("*all_of_them", True)])
def test_a_dispatcher_called_without_a_required_input_is_told(operator, passed, right):
    (directory(operator) / "layer.py").write_text(
        f"""class Ours(Engines):
    def __init__(self):
        self._dispatch = dispatcher(operator.{operator.__name__}, fallback=super().forward)

    def forward(self, a, b):
        return self._dispatch({passed})
"""
    )
    assert check_operator(operator) == ([] if right else ["layer.py:6: input 'b' is not given"])


@pytest.mark.parametrize(
    ("source", "right"),
    [
        ("run = dispatcher(operator.OP, fallback=f)\ndef g(a):\n    return run(a)", False),
        ("def g(a):\n    return runtime.dispatcher(operator.OP, fallback=f)(a)", False),
        ("class A:\n    def g(self, a):\n        return dispatcher(operator.OP, fallback=f)(a)", False),
        ("class A:\n    def g(self, a):\n        self.d: Any = dispatcher(OP, f)\n        self.d(a)", False),
        # which dispatcher a call reaches is not known: nothing is told
        (
            "class A:\n    def g(self, a):\n        if a:\n            self.d = dispatcher(OP, f)\n"
            "        else:\n            self.d = dispatcher(Other, f)\n        self.d(a)",
            True,
        ),
        ("run = dispatcher(OP, f)\ndef g(run, a):\n    return run(a)", True),
        (
            "class A:\n    def g(self):\n        self.d = dispatcher(OP, f)\n"
            "class B:\n    def g(self, a):\n        self.d(a)",
            True,
        ),
        ("run = dispatcher(Other, f)\nrun(1)", True),
    ],
)
def test_a_dispatchers_calls_are_judged_only_where_the_source_tells_which_it_is(operator, source, right):
    (directory(operator) / "layer.py").write_text(source.replace("OP", operator.__name__))
    found = check_operator(operator)
    assert len(found) == (0 if right else 1) and all("'b' is not given" in what for what in found)


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("{}", "workloads/made_up.json has no list of workloads"),
        (
            json.dumps({"workloads": [workload(4) | {"operator": "fake.other@1"}]}),
            "no operator here is named",
        ),
        (json.dumps({"workloads": [workload(4) | {"axes": {"rows": {"fixed": 4}}}]}), "axis rows"),
    ],
)
def test_a_workload_that_is_not_the_operators_is_told(operator, text, said):
    write_workloads(operator, text)
    (found,) = check_operator(operator)
    assert said in found


def test_the_kernels_of_a_wrong_operator_are_left_out_and_the_others_kept(
    operator, dist_operator, monkeypatch
):
    for op in (operator, dist_operator):
        write(op, "000000b1", kernel_file([workload(4)]), results=None)
    given = [directory(operator), directory(dist_operator)]
    paths = kernel_files(given, None)
    assert len(paths) == 2 and check_operators(operator_files(given)) == {}
    monkeypatch.setattr(operator.reference, "criteria", {})
    wrong = check_operators(operator_files(given))
    assert list(wrong) == [directory(operator) / "operator.py"]
    assert without_kernels_of(paths, wrong) == [paths[1]]


def test_an_operators_file_that_does_not_load_does_not_stop_the_others(operator, tmp_path):
    broken = tmp_path / "broken" / "operator.py"
    broken.parent.mkdir()
    broken.write_text("import nothing_of_this_name")
    wrong = check_operators(operator_files([broken.parent, directory(operator)]))
    assert list(wrong) == [broken] and "does not load: ModuleNotFoundError" in wrong[broken][0]


def test_a_kernel_file_or_a_directory_of_them_stands_for_its_operators_file(operator):
    write(operator, "000000b1", kernel_file([workload(4)]), results=None)
    for given in (kernel_files([directory(operator)], None), [directory(operator) / "impls"]):
        assert operator_files(given) == [directory(operator) / "operator.py"]
