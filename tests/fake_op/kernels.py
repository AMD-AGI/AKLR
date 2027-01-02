# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernels of the made-up operators and their results, as the files the framework reads, and calls of them."""

import inspect
import json
from pathlib import Path

import pytest
import torch

from aklr.core.kernel import Kernel, KernelResults, TaskResult, WorkloadResult
from aklr.core.kernel.result import REQUIRED_TASKS
from aklr.core.operator import Operator
from aklr.core.platform.device import Arch, Machine, arch, machine
from tests.fake_op.dist_operator import AllSum
from tests.fake_op.operator import Sum

NAME = Sum.name
HEAD = "def run(a, b, negate=False):\n"  # a kernel's function, called as the operator's
SOURCE = HEAD + "    return -(a + b) if negate else a + b\n"  # one that is right
HIP_REGISTRATION = """
#define TORCH_LIBRARY_EXPAND(ns, m) TORCH_LIBRARY(ns, m)
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("run(Tensor a, Tensor b, bool negate=False) -> Tensor", &run);
}
"""
HIP_SOURCE = (  # the same in hip
    """// y = a + b, negated where negate
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

__global__ void sum(const float* a, const float* b, float* y, float sign, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = sign * (a[i] + b[i]);
}

at::Tensor run(const at::Tensor& a, const at::Tensor& b, bool negate) {
    at::Tensor y = at::empty_like(a);
    const int64_t n = a.numel();
    const float sign = negate ? -1.0f : 1.0f;
    hipLaunchKernelGGL(sum, dim3((n + 255) / 256), dim3(256), 0, at::hip::getCurrentHIPStream(),
                       a.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), sign, n);
    return y;
}
"""
    + HIP_REGISTRATION
)
# The same in assembly, for gfx000, which asm_kernel_file makes this machine's GPU. A workgroup is 256
# threads, each an element. ASM_ENTRY packs the arguments as it reads them: a, b and y at 0, 8 and 16,
# sign at 24, the number of elements at 28.
ASM_SOURCE = """
    .amdgcn_target "amdgcn-amd-amdhsa--gfx000"
    .amdhsa_code_object_version 6
    .text
    .protected sum
    .globl sum
    .p2align 8
    .type sum,@function
sum:
    s_load_dwordx2 s[4:5], s[0:1], 0x18
    s_lshl_b32 s2, s2, 8
    v_add_u32_e32 v0, s2, v0
    s_waitcnt lgkmcnt(0)
    v_cmp_gt_i32_e32 vcc, s5, v0
    s_and_saveexec_b64 s[2:3], vcc
    s_cbranch_execz done
    s_load_dwordx4 s[8:11], s[0:1], 0x0
    s_load_dwordx2 s[2:3], s[0:1], 0x10
    v_ashrrev_i32_e32 v1, 31, v0
    v_lshlrev_b64 v[0:1], 2, v[0:1]
    s_waitcnt lgkmcnt(0)
    v_lshl_add_u64 v[2:3], s[8:9], 0, v[0:1]
    v_lshl_add_u64 v[4:5], s[10:11], 0, v[0:1]
    global_load_dword v6, v[2:3], off
    global_load_dword v7, v[4:5], off
    v_lshl_add_u64 v[0:1], s[2:3], 0, v[0:1]
    s_waitcnt vmcnt(0)
    v_add_f32_e32 v2, v6, v7
    v_mul_f32_e32 v2, s4, v2
    global_store_dword v[0:1], v2, off
done:
    s_endpgm
end:
    .size sum, end-sum

    .rodata
    .p2align 6
    .amdhsa_kernel sum
        .amdhsa_kernarg_size 32
        .amdhsa_user_sgpr_count 2
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_system_sgpr_workgroup_id_x 1
        .amdhsa_next_free_vgpr 8
        .amdhsa_next_free_sgpr 12
        .amdhsa_accum_offset 8
    .end_amdhsa_kernel

    .amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - {.offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global}
      - {.offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global}
      - {.offset: 16, .size: 8, .value_kind: global_buffer, .address_space: global}
      - {.offset: 24, .size: 4, .value_kind: by_value}
      - {.offset: 28, .size: 4, .value_kind: by_value}
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 32
    .max_flat_workgroup_size: 256
    .name: sum
    .private_segment_fixed_size: 0
    .sgpr_count: 18
    .symbol: sum.kd
    .vgpr_count: 8
    .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa--gfx000
amdhsa.version: [1, 2]
...
    .end_amdgpu_metadata
"""
# The same for gfx1250, whose instructions are others: its waves are of 32 threads, the workgroup's id is in
# ttmp9, and the assembler asks for the first three instructions at the start of a kernel.
ASM_SOURCE_GFX1250 = """
    .amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
    .amdhsa_code_object_version 6
    .text
    .protected sum
    .globl sum
    .p2align 8
    .type sum,@function
sum:
    s_mov_b64 s[64:65], 0
    v_nop
    global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE
    s_load_b64 s[2:3], s[0:1], 0x18
    v_lshl_or_b32 v0, ttmp9, 8, v0
    s_wait_kmcnt 0
    v_cmp_gt_i32_e32 vcc_lo, s3, v0
    s_and_saveexec_b32 s3, vcc_lo
    s_cbranch_execz done
    s_load_b128 s[4:7], s[0:1], 0x0
    s_load_b64 s[8:9], s[0:1], 0x10
    s_wait_kmcnt 0
    global_load_b32 v1, v0, s[4:5] scale_offset
    global_load_b32 v2, v0, s[6:7] scale_offset
    s_wait_loadcnt 0
    v_add_f32_e32 v1, v1, v2
    v_mul_f32_e32 v1, s2, v1
    global_store_b32 v0, v1, s[8:9] scale_offset
done:
    s_endpgm
end:
    .size sum, end-sum

    .rodata
    .p2align 6
    .amdhsa_kernel sum
        .amdhsa_kernarg_size 32
        .amdhsa_user_sgpr_count 2
        .amdhsa_user_sgpr_kernarg_segment_ptr 1
        .amdhsa_system_sgpr_workgroup_id_x 1
        .amdhsa_wavefront_size32 1
        .amdhsa_next_free_vgpr 3
        .amdhsa_next_free_sgpr 66
    .end_amdhsa_kernel

    .amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - {.offset: 0, .size: 8, .value_kind: global_buffer, .address_space: global}
      - {.offset: 8, .size: 8, .value_kind: global_buffer, .address_space: global}
      - {.offset: 16, .size: 8, .value_kind: global_buffer, .address_space: global}
      - {.offset: 24, .size: 4, .value_kind: by_value}
      - {.offset: 28, .size: 4, .value_kind: by_value}
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 32
    .max_flat_workgroup_size: 256
    .name: sum
    .private_segment_fixed_size: 0
    .sgpr_count: 68
    .symbol: sum.kd
    .vgpr_count: 3
    .wavefront_size: 32
amdhsa.target: amdgcn-amd-amdhsa--gfx1250
amdhsa.version: [1, 2]
...
    .end_amdgpu_metadata
"""
# A triton kernel whose entry compiles as precompile does and launches nothing, so that it runs on any
# machine. Each number of rows is a version of its own.
TRITON_SOURCE = """import triton
import triton.language as tl


@triton.jit
def add(a, b, y, n, ROWS: tl.constexpr):
    i = tl.program_id(0) * 64 + tl.arange(0, 64)
    tl.store(y + i, tl.load(a + i, mask=i < n) + tl.load(b + i, mask=i < n), mask=i < n)


def precompile(a, b, negate=False):
    add.warmup(a, b, a, a.numel(), a.shape[0], grid=(1,))


def run(a, b, negate=False):
    precompile(a, b)
    return -(a + b) if negate else a + b
"""
# A flydsl kernel as TRITON_SOURCE is one of triton. Each number of rows is a version of its own.
FLYDSL_SOURCE = """import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def add_kernel(a: fx.Tensor, b: fx.Tensor, y: fx.Tensor, rows: fx.Constexpr[int]):
    i = fx.block_idx.x * 64 + fx.thread_idx.x
    y[i] = a[i] + b[i] * float(rows)


@flyc.jit
def add(a: fx.Tensor, b: fx.Tensor, y: fx.Tensor, rows: fx.Constexpr[int], stream: fx.Stream):
    add_kernel(a, b, y, rows).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def precompile(a, b, negate=False):
    flyc.compile(add, a.view(-1), b.view(-1), a.view(-1), a.shape[0], fx.Stream(None))


def run(a, b, negate=False):
    precompile(a, b)
    return -(a + b) if negate else a + b
"""
ASM_ENTRY = """import struct

import torch


def run(a, b, negate=False, *, launch):
    y = torch.empty_like(a)
    n = a.numel()
    arguments = struct.pack("<QQQfi", a.data_ptr(), b.data_ptr(), y.data_ptr(), -1.0 if negate else 1.0, n)
    launch("sum", [(n + 255) // 256], [256], arguments)
    return y
"""
# a kernel of AllSum, the operator several GPUs compute, that is right
DIST_SOURCE = (
    "import torch.distributed as dist\n\n\n"
    "def run(x):\n    y = x.clone()\n    dist.all_reduce(y)\n    return y\n"
)


def workload(m: int | tuple[int, int], negate: bool = False) -> dict:
    """A workload of 8 columns as JSON: m one size, or a range (from, to), which names a trace."""
    float32 = {"tensor": {"dtype": "float32"}}
    inputs = {"a": float32, "b": float32, "negate": {"scalar": negate}}
    if isinstance(m, int):
        return {"operator": NAME, "axes": {"m": {"fixed": m}, "k": {"fixed": 8}}, "inputs": inputs}
    axes = {"m": {"range": list(m)}, "k": {"fixed": 8}}
    return {"operator": NAME, "axes": axes, "inputs": inputs, "traces": ["traces/m.json"]}


def dist_workload(ranks: int, m: int = 4) -> dict:
    """A workload of AllSum as JSON: x of m rows and 8 columns on each of ranks GPUs."""
    axes = {"m": {"fixed": m}, "k": {"fixed": 8}, "ranks": {"fixed": ranks}}
    return {"operator": AllSum.name, "axes": axes, "inputs": {"x": {"tensor": {"dtype": "float32"}}}}


def here() -> Arch:
    """The arch a kernel is to be for to be used on this machine; gfx942 where it has no GPU."""
    return arch(torch.cuda.current_device()) if torch.cuda.is_available() else Arch.GFX942


def this_machine() -> Machine:
    """The machine results are to be of to be read on this one; MI300X where it has no GPU."""
    return machine(torch.cuda.current_device()) if torch.cuda.is_available() else Machine.MI300X


def another_arch() -> Arch:
    """An arch this machine is not of."""
    return next(known for known in Arch if known != here())


def another_machine() -> Machine:
    """A machine of this one's arch that this one is not. The test is skipped where Machine has none."""
    others = [known for known in Machine if known.arch == here() and known != this_machine()]
    if not others:
        pytest.skip(f"{this_machine()} is the only machine of {here()} AKLR knows")
    return others[0]


def kernel_file(workloads: list[dict], source: str = SOURCE) -> dict:
    """A kernel file's JSON: source for these workloads, of their operator, for this machine's GPU."""
    return {
        "operator": workloads[0]["operator"],
        "description": "made up for a test",
        "authors": [],
        "arch": here(),
        "workloads": workloads,
        "language": "triton",
        "requires": {"triton": ">=0"},
        "entry": "kernel.py::run",
        "sources": {"kernel.py": source},
    }


def triton_kernel_file(workloads: list[dict]) -> dict:
    """A kernel file's JSON of TRITON_SOURCE."""
    return kernel_file(workloads, TRITON_SOURCE) | {"precompile": "kernel.py::precompile"}


def flydsl_kernel_file(workloads: list[dict]) -> dict:
    """A kernel file's JSON of FLYDSL_SOURCE."""
    return kernel_file(workloads, FLYDSL_SOURCE) | {
        "language": "flydsl",
        "requires": {"flydsl": ">=0.3.2"},
        "precompile": "kernel.py::precompile",
    }


def hip_kernel_file(workloads: list[dict], source: str = HIP_SOURCE) -> dict:
    """A hip kernel file's JSON, as kernel_file's."""
    hip = {"language": "hip", "requires": {"hip": ">=0"}, "entry": "kernel.hip::run"}
    return kernel_file(workloads) | hip | {"sources": {"kernel.hip": source}}


def asm_kernel_file(
    workloads: list[dict], entry: str = ASM_ENTRY, source: str | None = None, arch: Arch | None = None
) -> dict:
    """An asm kernel file's JSON, as kernel_file's: source, with gfx000 made arch, and entry. arch is this
    machine's where it is None, and source the one here for arch.
    """
    arch = arch or here()
    if source is None:
        source = ASM_SOURCE_GFX1250 if arch == Arch.GFX1250 else ASM_SOURCE
    asm = {"language": "asm", "requires": {"asm": ">=0"}, "entry": "entry.py::run"}
    sources = {"kernel.s": source.replace("gfx000", arch), "entry.py": entry}
    return kernel_file(workloads) | asm | {"arch": arch, "sources": sources}


def results_file(operator: type[Operator], kernel_id: str, kernel: dict, speedups: list[float]) -> dict:
    """The kernel's results file's JSON, as evaluation writes it on this machine: on each workload every
    task that must pass passed, and the kernel that many times as fast as the baseline.
    """
    read = Kernel.from_json(kernel_id, operator, kernel)
    passed = [TaskResult(task=task, passed=True, metrics={}) for task in REQUIRED_TASKS]
    timed = [
        TaskResult(task="performance", passed=None, metrics={"kernel_ms": 1.0, "baseline_ms": speedup})
        for speedup in speedups
    ]
    return KernelResults(
        kernel=kernel_id,
        arch=read.arch,
        machine=this_machine(),
        seed=0,
        repeats=1,
        hashes={"kernel": read.code_hash(), "traces": {}},
        results=tuple(
            WorkloadResult(workload=workload, tasks=(*passed, performance))
            for workload, performance in zip(read.workloads, timed, strict=True)
        ),
    ).to_json()


def write(operator: type[Operator], kernel_id: str, kernel: dict, results: dict | None) -> None:
    """The two files where the framework reads them: impls/<arch>/ and results/<arch>/<machine>/ beside
    the file defining the operator, arch the kernel's and machine the results'. No results file where
    results is None.
    """
    directory = Path(inspect.getfile(operator)).parent
    impls = directory / "impls" / kernel["arch"]
    impls.mkdir(parents=True, exist_ok=True)
    (impls / f"{kernel_id}.json").write_text(json.dumps(kernel))
    if results is not None:
        results_directory = directory / "results" / kernel["arch"] / results["machine"]
        results_directory.mkdir(parents=True, exist_ok=True)
        (results_directory / f"{kernel_id}.results.json").write_text(json.dumps(results))


def add(operator: type[Operator], kernel_id: str, workloads: list[dict], speedups: list[float]) -> None:
    """A kernel for these workloads in the operator's directory, that many times as fast on each."""
    kernel = kernel_file(workloads)
    write(operator, kernel_id, kernel, results_file(operator, kernel_id, kernel, speedups))


def call(m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """a and b of m rows and 8 columns, on the GPU where there is one."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.randn(m, 8, device=device), torch.randn(m, 8, device=device)
