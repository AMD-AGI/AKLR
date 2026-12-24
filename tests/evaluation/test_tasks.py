# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The five tasks, each on kernels of the made-up operator: what it passes and what it fails."""

import torch

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.operator import Operator
from aklr.evaluation.runner import evaluate_kernel
from aklr.evaluation.tasks import TASKS
from tests.fake_op.kernels import (
    ASM_ENTRY,
    ASM_SOURCE,
    HEAD,
    HIP_REGISTRATION,
    HIP_SOURCE,
    SOURCE,
    asm_kernel_file,
    hip_kernel_file,
    kernel_file,
    workload,
)
from tests.machine import needs_gpu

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
    "a global statement": "CALLS = 0\n" + HEAD + "    global CALLS\n    CALLS += 1\n    return a + b\n",
}
CPU_PASSED = [  # what a triton or flydsl kernel may do, compiled ahead by a call with tensors on the CPU
    SOURCE,
    "import torch\n"
    + HEAD
    + "    s = torch.cuda.current_stream(a.device) if a.is_cuda else None\n    return a\n",
    "import torch\n"
    + HEAD
    + "    if a.device.type == 'cuda':\n        torch.cuda.synchronize()\n    return a\n",
    "import flydsl.compiler as flyc\n" + HEAD + "    return flyc.compile[{}](a, b) or (lambda *args: None)\n",
    "import flydsl.compiler as flyc\n" + HEAD + "    return flyc.compile[{}](a)\n",
]
CPU_REJECTED = {  # what static_check says of one it may not -> the kernel
    "uses torch.cuda.current_stream": "import torch\n" + HEAD + "    return torch.cuda.current_stream()\n",
    "uses torch.cuda.current_device": "from torch import cuda as c\n"
    + HEAD
    + "    return c.current_device()\n",
    "uses torch.cuda.synchronize": "import torch\n"
    + HEAD
    + "    if a.is_cuda:\n        torch.cuda.set_stream\n    else:\n        torch.cuda.synchronize()\n",
    "uses torch.distributed.get_rank": "import torch.distributed as d\n" + HEAD + "    return d.get_rank()\n",
    "uses triton.knobs": "from triton import knobs\n" + HEAD + "    return knobs.runtime\n",
    "passes on torch whole": "import torch\n" + HEAD + "    return getattr(torch, 'cu' + 'da')\n",
    "passes on flydsl.compiler whole": "import flydsl.compiler as flyc\n" + HEAD + "    c = flyc\n",
    "imports os": "import os\n" + HEAD + "    return os.environ['X']\n",
    "imports * from torch": "from torch import *\n" + HEAD + "    return a\n",
    "names the device 'cuda:0'": HEAD + "    return a.to('cuda:0')\n",
    "names the device 'cuda:'": HEAD + "    return a.to(f'cuda:{b}')\n",
    "names a device by its number": "import torch\n" + HEAD + "    return torch.empty(1, device=0)\n",
    "pins memory": "import torch\n" + HEAD + "    return torch.empty(1, pin_memory=True)\n",
    "uses .cuda of a tensor": HEAD + "    return a.cuda()\n",
    "uses .item of a tensor": HEAD + "    return a.sum().item()\n",
    "does otherwise on a GPU": HEAD + "    return a if a.is_cuda else b\n",
    "flyc.compile returns None": "import flydsl.compiler as flyc\n"
    + HEAD
    + "    return flyc.compile(a, b)\n",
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


def test_static_check_fails_a_dsl_kernel_that_cannot_be_compiled_by_a_call_on_the_cpu(operator):
    assert all(result.passed for result in of_sources("static_check", operator, CPU_PASSED))
    rejected = of_sources("static_check", operator, list(CPU_REJECTED.values()))
    for result, said in zip(rejected, CPU_REJECTED, strict=True):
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
