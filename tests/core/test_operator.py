# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""An operator: its Definition, the calls it takes, the workloads a call and a file read as."""

import inspect
from pathlib import Path

import pytest
import torch

from aklr.core.operator import Axis, Baseline, Definition, Initializer, Operator, Reference, Tensor
from tests.fake_op.kernels import call, workload


def bound(operator, *args, **kwargs) -> dict:
    """A call's inputs by name, as the runtime hands them to the operator."""
    return operator.definition.bind(args, kwargs)


def test_a_definition_whose_output_is_not_marked_mutable_is_refused():
    m = Axis(name="m", description="rows")
    with pytest.raises(ValueError, match="mutable"):
        Definition(
            description="y = a",
            inputs={"a": Tensor(shape=(m,), dtypes=(torch.float32,), description="a")},
            outputs={"y": Tensor(shape=(m,), dtypes=(torch.float32,), description="a")},
        )


def test_an_operator_accepts_a_call_as_its_definition_has_it(operator):
    assert operator.supports(bound(operator, *call(4)))
    assert operator.supports(bound(operator, *call(4), negate=True))


@pytest.mark.parametrize(
    "change",
    [
        lambda a, b: (a.double(), b),  # a dtype the definition has not
        lambda a, b: (a[None], b),  # other dims
        lambda a, b: (a, b[:, :4]),  # a and b sized differently on the axis they share
        lambda a, b: (None, b),  # an input that is not optional left out
    ],
)
def test_an_operator_does_not_accept_a_call_its_definition_has_not(operator, change):
    assert not operator.supports(bound(operator, *change(*call(4))))


def test_a_call_reads_as_a_workload_fixed_in_full(operator):
    read = operator.workload_from_call(bound(operator, *call(4)))
    assert read.to_json() == workload(4)
    assert operator.is_fixed(read)


def test_a_workload_is_read_from_json_and_written_back(operator):
    for data in (workload(4), workload((1, 16)), workload(4, negate=True)):
        assert operator.workload_from_json(data).to_json() == data


@pytest.mark.parametrize(
    "change",
    [
        {"axes": {"n": {"fixed": 4}}},  # an axis the definition has not
        {"axes": {"m": {"fixed": "4"}}},  # a size that is no int
        {"axes": {"m": {"fixed": -1}}},
        {"axes": {"m": 4}},
        {"axes": {"m": {"range": [16, 1]}}},  # a range from more to less
        {"axes": {"m": {"range": [1]}}},  # a range that is not a min and a max
        {"axes": {"m": {"range": [1, 2, 3]}}},
        {"inputs": {"a": {"tensor": {"dtype": "float64"}}}},  # a dtype the definition has not
        {"inputs": {"a": {"tensor": {"dtype": 5}}}},
        {"inputs": {"negate": {"scalar": "yes"}}},  # a scalar of another type
        {"inputs": {"c": {"scalar": 1}}},  # an input the definition has not
        {"operator": "fake.other@1"},
        {"operator": None},
        {"trace": ["traces/m.json"]},  # a key a workload has not
    ],
)
def test_a_workload_the_definition_has_not_is_refused(operator, change):
    data = workload((1, 16))  # with a trace, so it need not be fixed in full
    assert operator.workload_from_json(data)
    with pytest.raises(ValueError):
        operator.workload_from_json(data | change)


def test_a_workload_not_fixed_in_full_needs_a_trace(operator):
    data = workload((1, 16))
    del data["traces"]
    with pytest.raises(ValueError, match="trace"):
        operator.workload_from_json(data)


def test_a_workload_contains_a_call_that_matches_all_it_writes(operator):
    read = operator.workload_from_call(bound(operator, *call(4)))
    assert operator.workload_from_json(workload(4)).contains(read)
    assert operator.workload_from_json(workload((1, 16))).contains(read)
    assert not operator.workload_from_json(workload((5, 16))).contains(read)
    assert not operator.workload_from_json(workload(4, negate=True)).contains(read)
    unwritten = workload(4)
    del unwritten["inputs"]["negate"]  # not written, not compared
    negated = operator.workload_from_call(bound(operator, *call(4), negate=True))
    assert operator.workload_from_json(unwritten | {"traces": ["traces/m.json"]}).contains(negated)


def test_calls_a_kernel_is_picked_alike_for_have_one_fingerprint(operator):
    a, b = call(4)
    same = operator.fingerprint(bound(operator, a, b))
    assert operator.fingerprint(bound(operator, a.clone(), b.clone())) == same  # other values
    assert operator.fingerprint(bound(operator, *call(5))) != same  # another size
    assert operator.fingerprint(bound(operator, a, b, negate=True)) != same  # another scalar
    a.is_shuffled = True
    assert operator.fingerprint(bound(operator, a, b)) != same  # a mark on a tensor


def test_the_inputs_made_for_a_workload_are_a_call_it_contains(operator):
    read = operator.workload_from_json(workload(4))
    groups = operator.inputs_from_workload(read, seed=0)
    assert len(groups) == 1
    assert operator.supports(groups[0])
    assert read.contains(operator.workload_from_call(groups[0]))
    again = operator.inputs_from_workload(read, seed=0)[0]
    assert torch.equal(groups[0]["a"], again["a"])  # the same seed, the same inputs


def test_the_code_hash_is_of_the_whole_file_a_class_is_in(operator):
    before = operator.code_hash()
    parts = (operator.reference, operator.baseline, operator.initializer)
    assert [part.code_hash() for part in parts[:2]] == [before] * 2  # defined in the operator's file
    file = Path(inspect.getfile(operator))
    file.write_text(file.read_text() + "\nHELPER = 1\n")  # beside the classes, in none of them
    assert before not in {operator.code_hash(), *(part.code_hash() for part in parts)}


def test_the_code_hash_leaves_out_comments_docstrings_and_layout(operator):
    before = operator.code_hash()
    file = Path(inspect.getfile(operator))
    code = file.read_text()
    docstring, call = '"""Right, and 8 times', 'Axis(name="m", description="rows")'
    assert docstring in code and call in code
    code = code.replace(docstring, '"""Reworded, and 8 times')
    code = code.replace(call, 'Axis(\n    name="m",  # a comment\n    description="rows",\n)')
    file.write_text("# another comment\n" + code)
    assert operator.code_hash() == before


@pytest.mark.parametrize("base", [Operator, Reference, Baseline, Initializer])
def test_code_hash_is_not_to_be_overridden(base):
    with pytest.raises(TypeError, match="Own overrides code_hash"):
        type("Own", (base,), {"code_hash": classmethod(lambda cls: "mine")})
    mixin = type("Mixin", (), {"code_hash": classmethod(lambda cls: "mine")})
    with pytest.raises(TypeError, match="Own overrides code_hash"):
        type("Own", (mixin, base), {})
