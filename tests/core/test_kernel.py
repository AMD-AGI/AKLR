# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A kernel file, its results file, whether a result qualifies, and building a kernel."""

import inspect
import sys

import pytest
import torch

from aklr.core.kernel import Kernel, KernelResults, build, qualified, speedup
from aklr.core.kernel.build import _schema_default
from tests.fake_op.kernels import (
    ASM_ENTRY,
    HIP_REGISTRATION,
    SOURCE,
    asm_kernel_file,
    call,
    hip_kernel_file,
    kernel_file,
    results_file,
    workload,
)
from tests.machine import needs_asm, needs_gpu, needs_hip

ASM = {"language": "asm", "requires": {"asm": ">=0"}}  # what makes a kernel file an asm kernel's
ENV = "AKLR_TEST_ENV"  # the tests of env put it in the operator's env_vars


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
        {"compile_flags": ["-O2"]},  # not a hip kernel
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


def test_compile_flags_are_read_and_written_back_and_are_in_the_code_hash(operator):
    data = hip_kernel_file([workload(4)])
    flags = {"compile_flags": ["-Ofast", "-fno-slp-vectorize", "-mllvm -amdgpu-mfma-vgpr-form"]}
    with_them = Kernel.from_json("000000a1", operator, data | flags)
    assert with_them.to_json() == data | flags
    assert with_them.code_hash() != Kernel.from_json("000000a1", operator, data).code_hash()


@pytest.mark.parametrize("flags", ["-O2", ["-Dwait=getenv"], ["-include other.h"], ["--offload-arch=gfx942"]])
def test_compile_flags_that_do_more_than_optimize_are_refused(operator, flags):
    with pytest.raises(ValueError, match="compile"):
        Kernel.from_json("000000a1", operator, hip_kernel_file([workload(4)]) | {"compile_flags": flags})


def test_env_is_read_and_written_back_and_is_in_the_code_hash(operator, monkeypatch):
    monkeypatch.setattr(operator, "env_vars", (ENV,))
    data = kernel_file([workload(4)])
    hashes = {
        value: Kernel.from_json("000000a1", operator, data | {"env": {ENV: value}}).code_hash()
        for value in ("0", "1")
    }
    with_it = Kernel.from_json("000000a1", operator, data | {"env": {ENV: "1"}})
    assert with_it.env == {ENV: "1"}
    assert with_it.to_json() == data | {"env": {ENV: "1"}}
    assert len({*hashes.values(), Kernel.from_json("000000a1", operator, data).code_hash()}) == 3


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"LD_PRELOAD": "x.so"}, r"env sets \['LD_PRELOAD'\], which fake.sum@1 does not name in env_vars"),
        ({ENV: 1}, "is not of variables' names and values"),
        ([ENV], "is not of variables' names and values"),
    ],
)
def test_env_other_than_strings_or_of_a_variable_the_operator_does_not_name_is_refused(
    operator, monkeypatch, env, message
):
    monkeypatch.setattr(operator, "env_vars", (ENV,))
    with pytest.raises(ValueError, match=message):
        Kernel.from_json("000000a1", operator, kernel_file([workload(4)]) | {"env": env})


def test_an_unknown_field_is_refused_by_its_name(operator):
    with pytest.raises(ValueError, match=r"a kernel has no \['precompiled'\]"):
        Kernel.from_json("000000a1", operator, kernel_file([workload(4)]) | {"precompiled": "kernel.py::run"})


def test_an_id_that_is_not_8_hex_digits_is_refused(operator):
    with pytest.raises(ValueError, match="id 'a1' is not 8 hex digits"):
        Kernel.from_json("a1", operator, kernel_file([workload(4)]))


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


@needs_hip
def test_a_hip_kernels_own_compile_flags_win_over_aklrs(operator, kernel_cache):
    source = """#include <ATen/ATen.h>
#include <torch/library.h>

at::Tensor run(const at::Tensor& a, const at::Tensor& b, bool negate) {
#ifdef __OPTIMIZE__  // not at -O0
    return a - b;
#else
    return a + b;
#endif
}
"""
    data = hip_kernel_file([workload(4)], source + HIP_REGISTRATION)
    a, b = torch.ones(4), torch.ones(4)
    assert torch.equal(build(Kernel.from_json("000000a1", operator, data))(a, b), a - b)
    flags = {"compile_flags": ["-O0"]}
    assert torch.equal(build(Kernel.from_json("000000a1", operator, data | flags))(a, b), a + b)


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
