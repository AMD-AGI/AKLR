# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A kernel file, how it is found and read, its results file, whether a result qualifies, and building a
kernel.
"""

import inspect
import json
import sys
from pathlib import Path

import pytest
import torch

from aklr.core.kernel import Kernel, KernelResults, build, qualified, speedup
from aklr.core.kernel.build import _schema_default
from aklr.core.kernel.files import kernel_files, read_kernel
from tests.fake_op.kernels import (
    ASM_ENTRY,
    DIST_SOURCE,
    SOURCE,
    asm_kernel_file,
    call,
    dist_workload,
    hip_kernel_file,
    kernel_file,
    results_file,
    workload,
    write,
)
from tests.machine import needs_asm, needs_gpu, needs_hip

ASM = {"language": "asm", "requires": {"asm": ">=0"}}  # what makes a kernel file an asm kernel's


def test_a_kernel_file_is_read_and_written_back(operator):
    data = kernel_file([workload(4), workload((1, 16))])
    assert Kernel.from_json("000000a1", operator, data).to_json() == data


@pytest.mark.parametrize(
    "change",
    [
        {"operator": "fake.other@1"},
        {"description": ""},
        {"authors": "someone"},  # not a list
        {"arch": "MI355X"},  # a machine, not an architecture
        {"workloads": []},
        {"language": "c"},
        {"requires": {}},  # no version of its language's library
        {"requires": {"triton": "3.8 or so"}},
        {"entry": "other.py::run"},  # not among its sources
        {"sources": {"../kernel.py": SOURCE}},  # outside the kernel
        {"language": "hip", "requires": {"hip": ">=0"}},  # its entry in no .hip file
        ASM,  # no assembly among its sources
        ASM | {"entry": "kernel.s::run", "sources": {"kernel.s": ""}},  # its entry in no .py file
    ],
)
def test_a_kernel_file_written_wrong_is_refused(operator, change):
    with pytest.raises(ValueError):
        Kernel.from_json("000000a1", operator, kernel_file([workload(4)]) | change)


def test_precompile_is_read_and_written_back_and_is_not_in_the_code_hash(operator):
    data = kernel_file([workload(4)])
    with_it = Kernel.from_json("000000a1", operator, data | {"precompile": "kernel.py::any_name"})
    assert with_it.to_json() == data | {"precompile": "kernel.py::any_name"}
    assert with_it.code_hash() == Kernel.from_json("000000a1", operator, data).code_hash()
    flydsl = {"language": "flydsl", "requires": {"flydsl": ">=0"}, "precompile": "kernel.py::run"}
    assert Kernel.from_json("000000a1", operator, data | flydsl).precompile == "kernel.py::run"


@pytest.mark.parametrize(
    ("file", "precompile", "said"),
    [
        (kernel_file, "other.py::run", "precompile 'other.py::run' is not file::function"),
        (kernel_file, "kernel.py", "precompile 'kernel.py' is not file::function"),
        (hip_kernel_file, "kernel.hip::run", "precompile is for .*, not hip"),
        (asm_kernel_file, "entry.py::run", "precompile is for .*, not asm"),
    ],
)
def test_precompile_naming_no_function_or_in_a_language_compiled_whole_is_refused(
    operator, file, precompile, said
):
    with pytest.raises(ValueError, match=said):
        Kernel.from_json("000000a1", operator, file([workload(4)]) | {"precompile": precompile})


def test_precompile_of_an_operator_several_gpus_compute_is_refused(dist_operator):
    data = kernel_file([dist_workload(2)], DIST_SOURCE) | {"precompile": "kernel.py::run"}
    with pytest.raises(ValueError, match="several GPUs"):
        Kernel.from_json("000000a1", dist_operator, data)


def test_an_unknown_field_is_refused_by_its_name(operator):
    with pytest.raises(ValueError, match=r"a kernel has no \['precompiled'\]"):
        Kernel.from_json("000000a1", operator, kernel_file([workload(4)]) | {"precompiled": "kernel.py::run"})


def test_an_id_that_is_not_8_hex_digits_is_refused(operator):
    with pytest.raises(ValueError, match="id 'a1' is not 8 hex digits"):
        Kernel.from_json("a1", operator, kernel_file([workload(4)]))


def test_a_directory_stands_for_the_kernel_files_under_it(operator):
    kernel = kernel_file([workload(4)])
    directory = Path(inspect.getfile(operator)).parent
    write(operator, "000000b1", kernel, results=None)
    (directory / "traces").mkdir()
    (directory / "traces" / "m.json").write_text("{}")  # no kernel file, as a results file is none
    file = directory / "impls" / kernel["arch"] / "000000b1.json"
    assert kernel_files([directory], device_arch=None) == [file]
    assert kernel_files([directory / "impls", file], device_arch=None) == [file, file]


def test_a_kernel_file_outside_an_operators_directory_is_refused(tmp_path):
    kernel = kernel_file([workload(4)])
    path = tmp_path / "impls" / kernel["arch"] / "000000b1.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(kernel))
    with pytest.raises(ValueError, match=r"operator\.py"):
        read_kernel(path)


def test_a_kernel_file_in_another_archs_directory_is_refused(operator):
    kernel = kernel_file([workload(4)])
    directory = Path(inspect.getfile(operator)).parent
    write(operator, "000000b1", kernel, results=None)
    path = directory / "impls" / kernel["arch"] / "000000b1.json"
    path.write_text(json.dumps(kernel | {"arch": "gfx999"}))
    with pytest.raises(ValueError, match="gfx999"):
        read_kernel(path)


def test_the_code_hash_is_of_the_code_and_not_of_the_workloads(operator):
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    more = Kernel.from_json("000000a1", operator, kernel_file([workload(4), workload(5)]))
    other = Kernel.from_json("000000a1", operator, kernel_file([workload(4)], source=SOURCE + "#\n"))
    assert more.code_hash() == kernel.code_hash()
    assert other.code_hash() != kernel.code_hash()


def test_a_results_file_is_read_and_written_back(operator):
    data = results_file(operator, "000000a1", kernel_file([workload(4), workload(5)]), speedups=[2.0, 1.0])
    assert KernelResults.from_json(operator, data).to_json() == data


def test_a_result_qualifies_where_every_task_that_must_pass_did_and_it_is_1_05_times_as_fast(operator):
    data = results_file(
        operator, "000000a1", kernel_file([workload(m) for m in (1, 2, 3, 4)]), [1.05, 1.04, 2.0, 2.0]
    )
    data["results"][2]["tasks"][0]["passed"] = False  # a task that must pass failed
    del data["results"][3]["tasks"][-1]  # not timed
    results = KernelResults.from_json(operator, data).results
    assert [qualified(result) for result in results] == [True, False, False, False]
    assert [speedup(result) for result in results] == [1.05, 1.04, 2.0, None]


def test_where_the_baseline_is_wrong_a_result_qualifies_however_fast_the_kernel_is(operator):
    data = results_file(operator, "000000a1", kernel_file([workload(m) for m in (1, 2, 3)]), [0.5, 0.5, 0.5])
    for index in (0, 1, 2):
        correctness = next(t for t in data["results"][index]["tasks"] if t["task"] == "correctness")
        correctness["baseline_passed"] = index != 0  # the baseline is wrong on the first workload alone
    results = KernelResults.from_json(operator, data).results
    assert [qualified(result) for result in results] == [True, False, False]


def test_a_wrong_baseline_does_not_qualify_a_kernel_that_failed_a_task_or_was_not_timed(operator):
    data = results_file(operator, "000000a1", kernel_file([workload(m) for m in (1, 2)]), [0.5, 0.5])
    for result in data["results"]:
        next(t for t in result["tasks"] if t["task"] == "correctness")["baseline_passed"] = False
    data["results"][0]["tasks"][0]["passed"] = False  # a task that must pass failed
    del data["results"][1]["tasks"][-1]  # not timed
    results = KernelResults.from_json(operator, data).results
    assert [qualified(result) for result in results] == [False, False]


def test_a_kernel_is_built_into_a_function_called_as_the_operators(operator, kernel_cache):
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    a, b = call(4)
    assert torch.equal(build(kernel)(a, b), a + b)
    assert torch.equal(build(kernel)(a, b, negate=True), -(a + b))
    built = kernel_cache / kernel.code_hash()[:16]  # a directory named after its code
    assert (built / "kernel.py").read_text() == SOURCE


@pytest.mark.parametrize(
    ("parameter", "expected"),
    [
        ("Tensor x", inspect.Parameter.empty),
        ("ScalarType? dtype=None", None),
        ("ScalarType? dtype=bfloat16", torch.bfloat16),
        ("ScalarType dtype=half", torch.float16),
        ("int? count=15", 15),
        ("bool negate=False", False),
    ],
)
def test_hip_schema_defaults_are_read_as_python_values(parameter, expected):
    (arg,) = torch._C.parse_schema(f"run({parameter}) -> Tensor").arguments
    assert _schema_default(arg) == expected


@needs_gpu
@needs_hip
def test_a_hip_kernel_is_compiled_into_an_op_called_and_read_as_the_operators_function(operator):
    kernel = Kernel.from_json("000000a1", operator, hip_kernel_file([workload(4)]))
    a, b = call(4)
    assert torch.equal(build(kernel)(a, b), a + b)
    assert torch.equal(build(kernel)(a, b, negate=True), -(a + b))
    assert str(inspect.signature(build(kernel))) == "(a, b, negate=False)"


@needs_gpu
@needs_asm
def test_an_asm_kernel_is_assembled_and_its_entry_given_launch_is_read_as_the_operators_function(operator):
    kernel = Kernel.from_json("000000a1", operator, asm_kernel_file([workload(4)]))
    for rows in (4, 100):  # one workgroup, and several
        a, b = call(rows)
        assert torch.equal(build(kernel)(a, b), a + b)
        assert torch.equal(build(kernel)(a, b, negate=True), -(a + b))
    assert str(inspect.signature(build(kernel))) == "(a, b, negate=False)"


@needs_gpu  # the assembly is for this machine's GPU
@needs_asm
def test_an_asm_kernel_whose_entry_does_not_take_launch_last_and_keyword_only_is_refused(operator):
    for taken in ("):", ", launch=None):"):
        entry = ASM_ENTRY.replace(", *, launch):", taken)
        kernel = Kernel.from_json("000000a1", operator, asm_kernel_file([workload(4)], entry))
        with pytest.raises(ValueError, match="must take launch after the operator's inputs, keyword-only"):
            build(kernel)
        assert not any(name.startswith(f"_aklr_{kernel.code_hash()[:16]}") for name in sys.modules)


@needs_gpu  # the assembly is for this machine's GPU
@needs_asm
def test_assembly_the_assembler_refuses_raises_what_the_assembler_said(operator):
    data = asm_kernel_file([workload(4)])
    data["sources"]["kernel.s"] += "    no_such_instruction v0\n"
    with pytest.raises(RuntimeError, match=r"assembling kernel\.s: .*error: invalid instruction"):
        build(Kernel.from_json("000000a1", operator, data))


@needs_gpu
@needs_asm
def test_an_asm_kernel_launched_with_arguments_of_another_size_than_its_assembly_declares_raises(operator):
    packed = 'struct.pack("<QQQfi", a.data_ptr(), b.data_ptr(), y.data_ptr(), -1.0 if negate else 1.0, n)'
    short = ASM_ENTRY.replace(packed, 'struct.pack("<Q", a.data_ptr())')
    other = ASM_ENTRY.replace('launch("sum"', 'launch("other"')
    said = {
        short: "sum takes 32 bytes of arguments, 8 are given",
        other: "no kernel other in the code object",
    }
    for entry, what in said.items():
        kernel = Kernel.from_json("000000a1", operator, asm_kernel_file([workload(4)], entry))
        with pytest.raises(ValueError, match=what):
            build(kernel)(*call(4))
