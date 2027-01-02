# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tasks, each on kernels of the made-up operator: what it passes and what it fails."""

import dataclasses
import importlib.util
import pickle
import shutil
import tempfile
import threading
from pathlib import Path

import pytest
import torch

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.kernel.build import AsmBuilder
from aklr.core.operator import Operator
from aklr.evaluation.runner import evaluate_kernel
from aklr.evaluation.tasks import TASKS, correctness, race, waitcheck
from aklr.evaluation.tasks.race import RaceTask, _Emulator, on_device, read_reports
from aklr.evaluation.tasks.waitcheck import (
    check_code_objects,
    write_flydsl_code_objects,
    writes_before_barriers,
)
from tests.fake_op.kernels import (
    ASM_ENTRY,
    ASM_SOURCE,
    HEAD,
    HIP_REGISTRATION,
    HIP_SOURCE,
    SOURCE,
    asm_kernel_file,
    dist_workload,
    flydsl_kernel_file,
    hip_kernel_file,
    kernel_file,
    triton_kernel_file,
    workload,
)
from tests.machine import needs_asm, needs_flydsl, needs_gpu, needs_hip, needs_triton

ROWS = 2**20  # 32 MB an input: a timing rotates through 16 copies of them, not through millions


def results(task: str, operator: type[Operator], kernels: list[dict]) -> list[list[TaskResult]]:
    """The task's result on each workload of each kernel in turn, the kernels given as their files."""
    devices = [torch.cuda.current_device()] if TASKS[task].needs_gpu else []
    found = []
    for i, data in enumerate(kernels):
        kernel = Kernel.from_json(f"{0xC0 + i:08x}", operator, data)
        of_workloads = evaluate_kernel(kernel, operator, [TASKS[task]], devices, seeds=[0])
        found.append([result.tasks[0] for result in of_workloads])
    return found


def of_sources(task: str, operator: type[Operator], sources: list[str], rows: int = 4) -> list[TaskResult]:
    """The task's result on each kernel in turn: kernels of these sources, for one workload of rows."""
    kernels = [kernel_file([workload(rows)], source) for source in sources]
    return [result for (result,) in results(task, operator, kernels)]


REJECTED = {  # what static_check says of a kernel -> the kernel
    "does not parse": "def run(:\n",
    "no function run": "def other(a, b, negate=False):\n    return a + b\n",
    "must take the operator's inputs": "def run(a, b):\n    return a + b\n",
    "imports aiter": "import aiter\n" + SOURCE,
    "imports aklr.core.kernel": "from aklr.core.kernel import build\n" + SOURCE,
    "calls torch.manual_seed": "from torch import manual_seed as seed\n"
    + HEAD
    + "    seed(0)\n    return a + b\n",
    "calls torch.save": "import torch.cuda\n" + HEAD + "    torch.save(a, 'a.pt')\n    return a + b\n",
    "calls print": HEAD + "    print(a)\n    return a + b\n",
    "calls eval": HEAD + "    return eval('a + b')\n",
    "calls __import__": HEAD + "    __import__('aiter')\n    return a + b\n",
    "calls builtins.eval": "from builtins import eval as run_text\n"
    + HEAD
    + "    return run_text('a + b')\n",
    "calls builtins.__import__": "import builtins\n"
    + HEAD
    + "    builtins.__import__('aiter')\n    return a + b\n",
    "calls importlib.import_module": "import importlib\n"
    + HEAD
    + "    importlib.import_module('aiter')\n    return a + b\n",
    "a global statement": "CALLS = 0\n" + HEAD + "    global CALLS\n    CALLS += 1\n    return a + b\n",
    "names triton.next_power_of_2": "from triton import next_power_of_2 as power\n"
    + HEAD
    + "    return a + b + power(2)\n",
}
HIP_REJECTED = {  # what it says of a hip kernel -> the kernel
    "TORCH_LIBRARY other than as": HIP_SOURCE.replace(
        "TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME", "TORCH_LIBRARY(sum"
    ),
    "registers ops 2 times": HIP_SOURCE + HIP_REGISTRATION.replace("run(", "again("),
    "registers ops 0 times": HIP_SOURCE.replace(
        HIP_REGISTRATION, "// TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)\n"
    ),
}
HIP_LAUNCH = "    hipLaunchKernelGGL("


def hip_with(lines: str, before: str = HIP_LAUNCH) -> str:
    """The made-up kernel's hip source, with lines put before another."""
    return HIP_SOURCE.replace(before, lines + before)


HIP_REFUSED = {  # what it says of a hip kernel that does what the process or a later call would notice
    "uses hipDeviceSynchronize": hip_with("    (void)hipDeviceSynchronize();\n"),
    "uses hipMalloc": hip_with("    void* p; (void)hipMalloc(&p, 4);\n"),
    "uses hipMemcpy": hip_with("    (void)hipMemcpy(nullptr, nullptr, 0, hipMemcpyDeviceToDevice);\n"),
    "uses getenv": hip_with('    (void)getenv("X");\n'),
    "between calls: static int calls =": hip_with("static int calls = 0;\n", "at::Tensor run("),
    "between calls: static int calls{": hip_with("static int calls{0};\n", "at::Tensor run("),
    "between calls: static Calls calls(3": hip_with("static Calls calls(3);\n", "at::Tensor run("),
    "between calls: static int in_a_macro;": hip_with(
        "#define COUNT \\\n    static int in_a_macro;\n", "__global__"
    ),
    "between calls: __device__ int calls;": hip_with("__device__ int calls;\n", "__global__"),
    "between calls: thread_local": hip_with("thread_local int calls = 0;\n", "at::Tensor run("),
}
HIP_PASSED = [  # hip that static_check has nothing against
    hip_with("    // hipMalloc, printf\n"),
    hip_with("    (void)hipMemcpyAsync(nullptr, nullptr, 0, hipMemcpyDeviceToDevice, nullptr);\n"),
    hip_with(
        "static constexpr int kSize = 8;\nstatic inline int twice(int x) { return 2 * x; }\n", "__global__"
    ),
    hip_with("    static __shared__ int values[4];\n", "    if (i < n)"),  # a workgroup's, gone with it
    hip_with("#define DEVICE __device__ __forceinline__\nusing Rows = int;\n", "__global__"),
    hip_with("#define DEVICE __device__ \\\n    __forceinline__\nstruct Rows { int n; };\n", "__global__"),
    hip_with("static int twice(int x);\n__device__ int half(int x);\n", "__global__"),
    hip_with("__device__ float half(float x) { const float y = x / 2; return y; }\n", "__global__"),
]
ASM_ENTRY_REJECTED = {  # what it says of an asm kernel's entry -> the entry
    "the operator's inputs, then launch": ASM_ENTRY.replace(", *, launch):", "):"),
    "must take launch keyword-only": ASM_ENTRY.replace(", *, launch):", ", launch=None):"),
}


MFMA_SCALE = "v_mfma_scale_f32_16x16x128_f8f6f4"  # an instruction that may be written as its words


def asm_with(lines: str) -> str:
    """The made-up kernel's assembly, with lines put before its last instruction."""
    return ASM_SOURCE.replace("    s_endpgm\n", lines + "    s_endpgm\n")


ASM_PASSED = [  # assembly that static_check has nothing against
    ASM_SOURCE,
    asm_with(f"    .long 0xD3AC6000, 0x000391CC, 0xD3AD8C00, 0x84021148  ; {MFMA_SCALE} a[0:3]\n"),
    asm_with("    ; .long 1\n    /* .incbin */  // .byte 2\n"),  # in comments, where they do nothing
]
ASM_REJECTED = {  # what it says of an asm kernel's assembly -> the assembly
    "is for gfx9999, the kernel for": ASM_SOURCE.replace("gfx000", "gfx9999"),
    "names no target": ASM_SOURCE.replace("    .amdgcn_target", "    ; .amdgcn_target"),
    ".long writes data": asm_with("    .long 0xBF810000\n"),
    ".long writes data, not instructions: only v_mfma": asm_with("    .long 0xBF810000  ; s_endpgm\n"),
    ".long writes data, not instructions": asm_with(f"    .long 0xBF810000, 0, 0, 0  ; {MFMA_SCALE}\n"),
    ".byte writes data": asm_with("data: .byte 1, 2, 3\n"),
    ".incbin reads another file": asm_with('    .incbin "kernel.co"\n'),
    ".include reads another file": asm_with('    .include "other.s"\n'),
}


def test_static_check_fails_a_kernel_by_its_sources_alone(operator):
    right, *rejected = of_sources("static_check", operator, [SOURCE, *REJECTED.values()])
    assert right.passed
    for result, said in zip(rejected, REJECTED, strict=True):
        assert not result.passed
        assert said in result.reason


def test_static_check_fails_a_hip_kernel_that_registers_ops_otherwise_than_once_under_its_librarys_name(
    operator,
):
    kernels = [hip_kernel_file([workload(4)], source) for source in (HIP_SOURCE, *HIP_REJECTED.values())]
    (right,), *rejected = results("static_check", operator, kernels)
    assert right.passed
    for (result,), said in zip(rejected, HIP_REJECTED, strict=True):
        assert not result.passed
        assert said in result.reason


def test_static_check_fails_a_hip_kernel_that_reaches_the_process_or_keeps_a_variable(operator):
    passed = [hip_kernel_file([workload(4)], source) for source in HIP_PASSED]
    assert [result.reason for (result,) in results("static_check", operator, passed)] == [None] * len(passed)
    refused = [hip_kernel_file([workload(4)], source) for source in HIP_REFUSED.values()]
    for (result,), said in zip(results("static_check", operator, refused), HIP_REFUSED, strict=True):
        assert not result.passed
        assert said in result.reason


def test_static_check_fails_an_asm_kernel_whose_entry_does_not_take_launch_after_the_inputs(operator):
    kernels = [asm_kernel_file([workload(4)], entry) for entry in (ASM_ENTRY, *ASM_ENTRY_REJECTED.values())]
    (right,), *rejected = results("static_check", operator, kernels)
    assert right.passed
    for (result,), said in zip(rejected, ASM_ENTRY_REJECTED, strict=True):
        assert not result.passed
        assert said in result.reason


def test_static_check_fails_assembly_for_another_arch_or_that_reads_a_file_or_is_written_as_data(operator):
    passed = [asm_kernel_file([workload(4)], source=source) for source in ASM_PASSED]
    assert all(result.passed for (result,) in results("static_check", operator, passed))
    rejected = [asm_kernel_file([workload(4)], source=source) for source in ASM_REJECTED.values()]
    for (result,), said in zip(results("static_check", operator, rejected), ASM_REJECTED, strict=True):
        assert not result.passed
        assert said in result.reason


@needs_gpu
def test_correctness_fails_a_kernel_that_is_wrong_or_raises(operator):
    wrong = HEAD + "    return a - b\n"
    raises = HEAD + "    raise RuntimeError('out of luck')\n"
    right, wrong, raises = of_sources("correctness", operator, [SOURCE, wrong, raises])
    assert (right.passed, wrong.passed, raises.passed) == (True, False, False)
    assert right.baseline_passed  # the baseline is judged too
    assert "out of luck" in raises.reason


@needs_gpu
def test_correctness_fails_a_kernel_whose_function_is_not_called_as_the_operators(operator):
    body = "    return -(a + b) if negate else a + b\n"
    sources = ["def run(a, b, negate):\n" + body, "def run(a, b, negate=True):\n" + body]
    no_default, another, swapped = of_sources(
        "correctness", operator, [*sources, "def run(b, a, negate=False):\n" + body]
    )
    assert (no_default.passed, another.passed, swapped.passed) == (False, False, False)
    assert "negate" in no_default.reason
    assert "negate" in another.reason
    assert "by name and in order: a, b, negate" in swapped.reason


@pytest.mark.parametrize(
    ("returned", "said"),
    [
        (lambda a, b, negate=False: (a + b, None), None),
        (lambda a, b, negate=False: a + b, "group 0: returns one value, the baseline a tuple of 2"),
        (lambda a, b, negate=False: (a + b,), "group 0: returns a tuple of 1, the baseline a tuple of 2"),
    ],
)
def test_correctness_fails_a_kernel_that_returns_another_form_than_the_baseline(
    operator, monkeypatch, returned, said
):
    """An output that may be None may be left out for the reference to judge, and not for the engine."""
    outputs = operator.definition.outputs
    spare = dataclasses.replace(outputs["y"], optional=True)
    definition = dataclasses.replace(operator.definition, outputs=outputs | {"spare": spare})
    monkeypatch.setattr(operator, "definition", definition)
    for part in (operator.reference, operator.baseline):
        monkeypatch.setattr(part, "run", lambda self, a, b, negate=False: (a + b, None))
    monkeypatch.setattr(operator.reference, "criteria", operator.reference.criteria | {"spare": {}})
    result = correctness._check_workload(operator, returned, operator.workload_from_json(workload(4)), [0])
    assert (result.passed, result.reason) == (said is None, said)


@needs_gpu
def test_a_kernel_that_raises_on_one_workload_fails_that_one(operator):
    source = HEAD + "    assert a.shape[0] != 8\n    return a + b\n"
    ((of_4, of_8),) = results("correctness", operator, [kernel_file([workload(4), workload(8)], source)])
    assert (of_4.passed, of_8.passed) == (True, False)


@needs_gpu
def test_cudagraph_fails_a_kernel_that_goes_by_what_it_read_or_kept_before_the_replay(operator):
    reads_a_value_back = HEAD + "    return a + b if float(a.sum()) > 0 else b + a\n"
    kept = "KEPT = []\n" + HEAD + "    if not KEPT:\n        KEPT.{0}\n    return {1}\n"
    on_its_first_inputs = kept.format("extend((a, b))", "KEPT[0] + KEPT[1]")
    computed_once = kept.format("append(a + b)", "KEPT[0]")
    sources = [SOURCE, reads_a_value_back, on_its_first_inputs, computed_once]
    assert [result.passed for result in of_sources("cudagraph", operator, sources)] == [True] + [False] * 3


@needs_gpu
def test_torch_compile_fails_a_kernel_whose_output_is_not_as_the_operator_infers_it(operator):
    another_dtype = HEAD + "    return (a + b).double()\n"
    a_row_more = "import torch\n" + HEAD + "    return torch.cat([a + b, a[:1]])\n"
    sources = [SOURCE, another_dtype, a_row_more]
    assert [result.passed for result in of_sources("torch_compile", operator, sources)] == [
        True,
        False,
        False,
    ]


@needs_gpu
def test_performance_times_the_kernel_and_the_baseline(operator):
    slower = (
        HEAD + "    for _ in range(64):\n        y = a + b\n    return y\n"
    )  # the baseline's work 8 times
    faster, slower = of_sources("performance", operator, [SOURCE, slower], ROWS)
    assert faster.passed is None and slower.passed is None  # measured, not judged
    assert faster.metrics["kernel_ms"] < faster.metrics["baseline_ms"]
    assert slower.metrics["kernel_ms"] > slower.metrics["baseline_ms"]


HAZARD = '{"kernel_name": "sum", "section_offset_hex": "0x14", "message": "missing s_waitcnt lgkmcnt(0)"}'
WRITE_HAZARD = f"while [ $1 != --diagnostics-jsonl ]; do shift; done; echo '{HAZARD}' > $2"


@pytest.mark.parametrize(
    ("script", "passed", "said"),
    [
        ("exit 0", True, None),
        (WRITE_HAZARD, False, "sum at .text+0x14: missing s_waitcnt lgkmcnt(0)"),
        (f"{WRITE_HAZARD}; exit 2", False, "sum at .text+0x14"),  # found, though not everything was checked
        ("echo 'unknown instruction' >&2; exit 2", None, "not checked: unknown instruction"),
    ],
)
def test_waitcheck_goes_by_what_the_tool_says(tmp_path, monkeypatch, script, passed, said):
    monkeypatch.setattr(waitcheck, "writes_before_barriers", lambda directory, arch: [])
    tool = tmp_path / "rj_waitcheck"
    tool.write_text(f"#!/bin/sh\n{script}\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    verdict, reason = check_code_objects(tmp_path, "gfx942")
    assert verdict is passed
    assert reason is None if said is None else said in reason


def test_waitcheck_does_not_check_code_without_llvm_objdump(tmp_path, monkeypatch):
    (tmp_path / "rj_waitcheck").write_text("#!/bin/sh\n")
    (tmp_path / "rj_waitcheck").chmod(0o755)
    (tmp_path / "kernel.so").touch()
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setattr(waitcheck, "rocm_llvm_bin", lambda: tmp_path)
    verdict, reason = check_code_objects(tmp_path, "gfx942")
    assert verdict is None and "llvm-objdump" in reason


def test_waitcheck_does_not_check_a_kernel_without_the_tool(operator, monkeypatch):
    monkeypatch.setenv("PATH", "")
    kernel = Kernel.from_json("000000c0", operator, kernel_file([workload(4)]))
    (result,) = TASKS["waitcheck"].run(kernel, operator, [0])
    assert result.passed is None
    assert "PATH" in result.reason


class FlydslVersion:
    """What FlyDSL's cache holds of a version it compiled, as far as waitcheck reads it."""

    def __init__(self, module: str) -> None:
        self.ir = module


@pytest.mark.parametrize("before", ["bin = ", ""])  # FlyDSL 0.4's, and 0.5's
def test_waitcheck_reads_the_code_objects_in_flydsls_cache(tmp_path, before):
    code = r'"\7FELF\\41\22\00"'
    pytest.importorskip("flydsl")
    module = f'gpu.binary @kernels [#gpu.object<#rocdl.target<chip = "gfx950">, {before}{code}>]'
    for name in ("one", "two"):
        (tmp_path / f"{name}.lock").touch()
        (tmp_path / f"{name}.pkl").write_bytes(pickle.dumps(FlydslVersion(module)))
    write_flydsl_code_objects(tmp_path)
    written = [path.read_bytes() for path in tmp_path.glob("*.hsaco")]
    assert written == [b'\x7fELF\\41"\0'] * 2


def test_waitcheck_reads_flydsls_code_objects_where_it_left_no_lock(tmp_path):
    pytest.importorskip("flydsl")
    module = r'gpu.binary @kernels [#gpu.object<#rocdl.target<chip = "gfx950">, "\7FELF">]'
    (tmp_path / "one.pkl").write_bytes(pickle.dumps(FlydslVersion(module)))
    write_flydsl_code_objects(tmp_path)
    assert [path.read_bytes() for path in tmp_path.glob("*.hsaco")] == [b"\x7fELF"]


@pytest.mark.parametrize("module", [None, "module {}", "not MLIR", b"cut sho"])
def test_waitcheck_tells_of_flydsl_code_it_cannot_read(tmp_path, module):
    (tmp_path / "one.lock").touch()
    if module is not None:
        pytest.importorskip("flydsl")
        kept = module if isinstance(module, bytes) else pickle.dumps(FlydslVersion(module))
        (tmp_path / "one.pkl").write_bytes(kept)
    with pytest.raises(ValueError, match="FlyDSL"):
        write_flydsl_code_objects(tmp_path)


needs_waitcheck = pytest.mark.skipif(shutil.which("rj_waitcheck") is None, reason="needs rj_waitcheck")


@needs_waitcheck
def test_waitcheck_passes_no_kernel_that_compiled_to_no_code_object(tmp_path):
    (tmp_path / "kernel.json").touch()
    verdict, reason = check_code_objects(tmp_path, "gfx942")
    assert verdict is None and "no matching code objects" in reason


@needs_waitcheck
@pytest.mark.parametrize(
    "kernel_file_of",
    [
        pytest.param(hip_kernel_file, marks=needs_hip),
        pytest.param(asm_kernel_file, marks=needs_asm),
        pytest.param(triton_kernel_file, marks=needs_triton),
        pytest.param(flydsl_kernel_file, marks=needs_flydsl),
    ],
)
def test_waitcheck_compiles_a_kernel_not_compiled_ahead_and_passes_a_right_one(operator, kernel_file_of):
    ((result,),) = results("waitcheck", operator, [kernel_file_of([workload(4)])])
    assert result.passed, result.reason


@pytest.fixture
def checked(monkeypatch):
    """The files in each directory whose code objects waitcheck checks, all found right."""
    directories = []

    def check(directory: Path, arch: str) -> tuple[bool, None]:
        directories.append({path.name for path in directory.rglob("*") if path.is_file()})
        return True, None

    monkeypatch.setattr(waitcheck, "check_code_objects", check)
    monkeypatch.setattr(waitcheck.shutil, "which", lambda tool: f"/{tool}")
    return directories


def test_waitcheck_checks_what_is_compiled_ahead_and_leaves_it_as_it_was(
    operator, monkeypatch, tmp_path, checked
):
    ahead = tmp_path / "ahead"
    ahead.mkdir()
    (ahead / "kernel.hsaco").touch()
    monkeypatch.setattr(waitcheck, "aot_directory", lambda kernel: ahead)
    monkeypatch.setattr(waitcheck, "build_artifacts", None)  # not called
    monkeypatch.setattr(waitcheck, "write_flydsl_code_objects", lambda cache: (cache / "new").touch())
    kernel = Kernel.from_json("000000c0", operator, kernel_file([workload(4), workload(8)]))
    found = TASKS["waitcheck"].run(kernel, operator, [0])
    assert [result.passed for result in found] == [True, True]
    assert checked == [{"kernel.hsaco", "new"}]
    assert [path.name for path in ahead.iterdir()] == ["kernel.hsaco"]


def test_waitcheck_does_not_check_a_kernel_that_cannot_be_compiled_ahead(operator, checked):
    kernel = Kernel.from_json("000000c0", operator, kernel_file([workload(4)]))  # no precompile
    (result,) = TASKS["waitcheck"].run(kernel, operator, [0])
    assert result.passed is None and "has no precompile" in result.reason
    assert not checked


@needs_asm
@needs_waitcheck
def test_waitcheck_fails_code_that_misses_a_wait(operator, tmp_path):
    first_wait = "    s_waitcnt lgkmcnt(0)\n    v_cmp_gt_i32"
    assert first_wait in ASM_SOURCE
    missing = ASM_SOURCE.replace(first_wait, "    v_cmp_gt_i32")
    kernel = Kernel.from_json("000000c0", operator, asm_kernel_file([workload(4)], source=missing))
    (tmp_path / "kernel.s").write_text(kernel.sources["kernel.s"])
    AsmBuilder()._assemble(kernel, tmp_path, tmp_path / "kernel.co")  # only assembled: never run
    verdict, reason = check_code_objects(tmp_path, kernel.arch)
    assert verdict is False
    assert "missing s_waitcnt lgkmcnt(0)" in reason


LOOP = """    s_mov_b32 s6, 2
again:
    s_barrier
    ds_write_b32 v0, v1
{wait}    s_sub_u32 s6, s6, 1
    s_cmp_lg_u32 s6, 0
    s_cbranch_scc1 again
"""


@needs_asm
@pytest.mark.parametrize(
    ("code", "missing"),
    [
        ("    ds_write_b32 v0, v1\n    s_barrier\n", 1),
        ("    ds_write_b32 v0, v1\n    s_waitcnt vmcnt(0)\n    s_barrier\n", 1),
        ("    ds_write_b32 v0, v1\n    s_waitcnt lgkmcnt(0)\n    s_barrier\n", 0),
        ("    ds_write_b32 v0, v1\n    ds_read_b32 v2, v0\n    s_waitcnt lgkmcnt(1)\n    s_barrier\n", 0),
        ("    ds_read_b32 v2, v0\n    ds_write_b32 v0, v1\n    s_waitcnt lgkmcnt(1)\n    s_barrier\n", 1),
        ("    ds_read_b32 v2, v0\n    s_barrier\n", 0),  # reads are left in flight on purpose
        ("    flat_store_dword v[2:3], v1\n    s_barrier\n", 1),  # it may be to LDS
        ("    flat_store_dword v[2:3], v1\n    s_waitcnt lgkmcnt(0)\n    s_barrier\n", 0),
        (
            "    flat_store_dword v[2:3], v1\n    ds_read_b32 v2, v0\n"
            "    s_waitcnt lgkmcnt(1)\n    s_barrier\n",
            1,
        ),
        # a load of another kind may end before the write, though issued after it
        (
            "    ds_write_b32 v0, v1\n    s_load_dword s6, s[0:1], 0\n"
            "    s_waitcnt lgkmcnt(1)\n    s_barrier\n",
            1,
        ),
        (LOOP.format(wait=""), 1),  # only on the way back to the loop's head
        (LOOP.format(wait="    s_waitcnt lgkmcnt(0)\n"), 0),
    ],
)
def test_waitcheck_finds_a_write_to_lds_not_waited_for_at_a_barrier(operator, tmp_path, code, missing):
    source = ASM_SOURCE.replace("done:\n", f"done:\n{code}")
    kernel = Kernel.from_json("000000c0", operator, asm_kernel_file([workload(4)], source=source))
    (tmp_path / "kernel.s").write_text(kernel.sources["kernel.s"])
    AsmBuilder()._assemble(kernel, tmp_path, tmp_path / "kernel.co")  # only assembled: never run
    found = writes_before_barriers(tmp_path, kernel.arch)
    assert len(found) == missing


def race_of(kernel: str, symbol: str = "_Zsum") -> str:
    """What the emulator reports of a race in a kernel of this name, _Zsum its symbol where the kernel
    compiled it.
    """
    return (
        f"RACE kernel={kernel} symbol={symbol} dispatch=2 type=LDS access=read reg=508 conflict=RAW\n"
        "Race on LDS byte 508 [workgroup (0, 0, 0), wave 0, lane 0]: read-after-write (RAW).\nEND_RACE\n"
    )


@pytest.mark.parametrize(
    "reports, error, passed, said",
    [
        ("", None, True, None),
        (race_of("sum"), None, False, "sum: Race on LDS byte 508"),
        (race_of("sum") * 5, None, False, "; and 2 more"),
        (race_of("void ns::sum<4, (Kind)1>(int*)"), None, False, "Race"),
        (race_of("?", "?"), None, False, "?: Race"),  # one that cannot be told is taken for the kernel's
        (race_of("sum"), "not done", False, "sum: Race"),  # found before it died
        (race_of("made_up_at_run_time"), None, False, "made_up_at_run_time: Race"),
        (race_of("Cijk_Alik", "Cijk_Alik"), None, True, "not its own: Cijk_Alik"),
        (race_of("Cijk_Alik", "Cijk_Alik"), "not done", None, "not checked: not done"),
        ("", "ValueError: no", None, "not checked: ValueError: no"),
    ],
)
def test_race_goes_by_what_the_emulator_reports_of_the_kernels_own_code(
    reports, error, passed, said, tmp_path
):
    (tmp_path / "kernel.hsaco").write_bytes(b"\x7fELF\0_Zsum\0_Zsum.kd\0")
    verdict, reason = read_reports(reports, tmp_path, error)
    assert verdict is passed
    assert reason is None if said is None else said in reason


def test_race_does_not_take_the_reports_for_what_was_compiled():
    emulator = _Emulator(None, tempfile.TemporaryDirectory())
    (Path(emulator.directory.name) / "race.log").write_text(race_of("Cijk_Alik", "Cijk_Alik"))
    assert read_reports(emulator.reports, emulator.compiled, None)[0] is True


@pytest.mark.parametrize(
    "module, passed",
    [
        (r'"\7FELF\00made\5Fup\00"', False),  # the symbol is in the code, not in the file as it is
        (r'"\7FELF\00other\00"', True),
        (None, False),  # FlyDSL did not keep it, so it may be the kernel's
    ],
)
def test_race_finds_the_code_that_flydsl_compiled(tmp_path, module, passed):
    cache = tmp_path / "FLYDSL_RUNTIME_CACHE_DIR"
    cache.mkdir()
    (cache / "one.lock").touch()
    if module is not None:
        pytest.importorskip("flydsl")
        module = f'gpu.binary @kernels [#gpu.object<#rocdl.target<chip = "gfx950">, {module}>]'
        (cache / "one.pkl").write_bytes(pickle.dumps(FlydslVersion(module)))
    assert read_reports(race_of("made_up", "made_up"), tmp_path, None)[0] is passed


def test_race_moves_inputs_as_they_were_made():
    base = torch.arange(24.0).view(4, 6)
    base.is_shuffled = True
    moved = on_device({"a": base, "b": base.t()[1:], "n": 3, "none": None}, torch.device("cpu"))
    assert moved["n"] == 3 and moved["none"] is None and moved["a"].is_shuffled
    assert moved["b"].stride() == (1, 6) and torch.equal(moved["b"], base.t()[1:])
    moved["a"].zero_()
    assert not moved["b"].any()  # they share their storage
    assert base.any()  # and not with those they were made from


def test_race_does_not_check_a_kernel_without_the_tool(operator, monkeypatch):
    monkeypatch.setenv("PATH", "")
    (result,) = TASKS["race"].run(
        Kernel.from_json("000000c0", operator, kernel_file([workload(4)])), operator, [0]
    )
    assert result.passed is None
    assert "scripts/install_rocjitsu.sh" in result.reason


HIP_RACE = HIP_SOURCE.replace(  # each thread passes its index through shared memory, to be read by another
    "    if (i < n)",
    "    __shared__ int64_t shared[256];\n    shared[threadIdx.x] = i;\n    BARRIER\n"
    "    if (shared[255 - threadIdx.x] < 0) return;\n    if (i < n)",
)


needs_rocjitsu = pytest.mark.skipif(
    shutil.which("rocjitsu") is None or importlib.util.find_spec("rocjitsu") is None,
    reason="needs rocjitsu and its Python API",
)


@needs_hip
@needs_rocjitsu
@pytest.mark.parametrize("barrier, passed", [("__syncthreads();", True), ("", False)])
def test_race_fails_threads_that_share_memory_without_a_barrier(operator, barrier, passed):
    source = HIP_RACE.replace("BARRIER", barrier)
    assert "shared[" in source
    kernel = Kernel.from_json("000000c0", operator, hip_kernel_file([workload(256)], source=source))
    (result,) = TASKS["race"].run(kernel, operator, [0])
    assert result.passed is passed, result.reason
    assert passed or "read-after-write" in result.reason


@needs_rocjitsu
def test_race_ends_a_threads_emulator_with_the_thread(operator):
    kernel = Kernel.from_json("000000c0", operator, kernel_file([workload(4)]))
    task, sessions = RaceTask(), []

    def check() -> None:
        task.run(kernel, operator, [0])
        sessions.extend(emulator.session for emulator in task._of_thread.__dict__.values())

    thread = threading.Thread(target=check)
    thread.start()
    thread.join()
    assert [session.closed for session in sessions] == [True]


@needs_hip
@needs_rocjitsu
def test_race_checks_the_next_kernel_after_one_that_raises_or_dies(operator):
    raises = HEAD + "    raise ValueError('no')\n"
    dies = "import os\n" + HEAD + "    os.abort()\n"
    kernels = [
        kernel_file([workload(4)], raises),
        kernel_file([workload(4)], dies),
        hip_kernel_file([workload(4)]),
    ]
    (raised,), (died,), (right,) = results("race", operator, kernels)
    assert raised.passed is None and "ValueError: no" in raised.reason
    assert died.passed is None and died.reason.startswith("not checked")
    assert right.passed, right.reason


@needs_rocjitsu
def test_race_does_not_check_a_kernel_that_takes_too_long(operator, monkeypatch):
    monkeypatch.setattr(race, "TIMEOUT_S", 5)
    kernel = Kernel.from_json(
        "000000c0", operator, kernel_file([workload(4)], "import time\n" + HEAD + "    time.sleep(600)\n")
    )
    (result,) = TASKS["race"].run(kernel, operator, [0])
    assert result.passed is None and "timed out" in result.reason


@needs_hip
@needs_rocjitsu
def test_race_leaves_no_dump_of_a_kernel_that_dies_on_the_gpu(operator, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # where ROCm would write it
    writes = "    if (i < n)"
    assert writes in HIP_SOURCE
    source = HIP_SOURCE.replace(writes, "    *(volatile int*)nullptr = 1;\n" + writes)
    (result,) = TASKS["race"].run(
        Kernel.from_json("000000c0", operator, hip_kernel_file([workload(4)], source=source)), operator, [0]
    )
    assert result.passed is None, result.reason
    assert not list(tmp_path.glob("gpucore*"))


@needs_hip
@needs_rocjitsu
@pytest.mark.parametrize("barrier, passed", [("__syncthreads();", True), ("", False)])
def test_race_runs_a_kernel_of_several_gpus_on_as_many_ranks(dist_operator, barrier, passed):
    source = HIP_RACE.replace("BARRIER", barrier)
    for of_two, of_one in (
        ("const at::Tensor& a, const at::Tensor& b, bool negate) {", "const at::Tensor& a) {"),
        ("b.data_ptr<float>()", "a.data_ptr<float>()"),
        ("negate ? -1.0f : 1.0f", "1.0f"),
        ("Tensor a, Tensor b, bool negate=False", "Tensor x"),
    ):
        assert of_two in source
        source = source.replace(of_two, of_one)
    kernel = Kernel.from_json("000000c0", dist_operator, hip_kernel_file([dist_workload(2)], source))
    (result,) = evaluate_kernel(kernel, dist_operator, [TASKS["race"]], [], seeds=[0])
    assert result.tasks[0].passed is passed, result.tasks[0].reason
    assert passed or "read-after-write" in result.tasks[0].reason
