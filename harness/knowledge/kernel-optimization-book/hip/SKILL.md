---
name: kernel-optimization-book/hip
description: >
  Making HIP kernels fast and AITER-exact on gfx950 (MI355X). Covers memory-bound
  kernels (normalization, elementwise): the stores' cache policy, which schedule changes matter,
  reproducing AITER's arithmetic bit for bit from its built ISA, disassembling a built library,
  and ablating one change at a time. Use when writing or tuning a HIP kernel.
allowed-tools: Read Edit Bash Grep Glob Agent
---

# HIP Kernel Optimization (gfx950)

## Start here

| Task | Read |
|---|---|
| A kernel to start from: a case page with a HIP kernel | § Case pages with HIP kernels |
| What the case pages' HIP kernels are made of, by construct: entry and checks, launches, LDS and barriers, wave-level builtins, memory access, atomics and tags across workgroups, arithmetic | `hip/kernels_by_construct.md` |
| A memory-bound kernel (norm, elementwise) against AITER | `memory_bound.md`; RMSNorm and add + RMSNorm in plain Triton at the same hidden size: `../cases/rmsnorm_triton_hidden6144.md` |
| Cache bits, waits and hazards of an instruction | `../hardware/gfx950/memory_and_sync.md` |
| What makes a kernel fast whatever its language (op packages, symptoms, cases) | `../SKILL.md` |

## Case pages with HIP kernels

The kernels a run starts from (`../SKILL.md` § The book over a run). A row says what the page's title says of its
HIP kernel; what the kernels do is in the op's index, § Kernels to start from (`../gemm/INDEX.md`,
`../attention/INDEX.md`). A range of sizes is the span of the sizes measured, not every size in it.

| Op | Sizes | Page |
|---|---|---|
| bf16 GEMM at very wide N: N 19360 × K 6144, N 25256 × K 8192, N 62080 and N 124160 × K 4096 | m ≤ 256 | `../cases/bf16_hip_weight_stream_wide_n.md` |
| bf16 → e4m3 group quantization as its own op: per 128 values with an fp32 scale (hidden 7168 and 16384), per 32 with a power-of-two e8m0 scale (hidden 7168) | 448–16384 tokens (per 128), 1792–16384 (per 32) | `../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md` |
| fp8 paged MQA logits, 32 heads, page 64 | batch 2–30 | `../cases/fp8_paged_mqa_logits_32_heads.md` |
| top-2048 of 310,080 fp32 scores, written as page-table slots | 15 row counts from 1 to 48 | `../cases/topk_page_slots_radix_select.md` |
| Kimi Delta Attention's chain verify: 2–8 draft tokens a request, the width-4 convolution fused in, 12 heads | 5 tokens a request at 6–20 requests, 8 at 1–48 | `../cases/kda_chain_verify_hip.md` |
| mHC fused post + pre with norm weight, hidden 7168 | the page gives the HIP kernel's token counts | `../cases/mhc_fused_post_pre.md` |

## Build and timing

- A HIP kernel of the case pages is a `.hip` file and its headers: a torch
  extension that registers its entry as an op, `run`, with `TORCH_LIBRARY` behind a macro that expands
  `TORCH_EXTENSION_NAME` first (`#define TORCH_LIBRARY_EXPAND(ns, m) TORCH_LIBRARY(ns, m)`); the op takes
  the arguments of the function it replaces and returns what it returns; an output passed in is written in place. On a ROCm torch with hipcc and ninja, build and load it with
  `torch.utils.cpp_extension.load(name=<name>, sources=[<the .hip files>], extra_include_paths=[<their folder>],
  extra_cuda_cflags=["-O3"], is_python_module=False)` and `PYTORCH_ROCM_ARCH=gfx950` in the environment (without
  it the build targets every arch torch was built for); the op is then `torch.ops.<name>.run`.
- A HIP kernel built through `torch.utils.cpp_extension` with `-O3` only has no `-ffast-math`, and the
  fp32 denormal mode of the build differs from AITER's fast-math one. Write what you rely on in the
  source.
- The per-kernel CUDA-graph timer (`../gemm/measurement.md` §1), read through Kineto with
  `GPU_FORCE_QUEUE_PROFILING` forced, holds a kernel below ~4 µs at its floor: two kernels that both run under it
  read about the same whatever their real gap, and a gain read where only the faster one is under it is
  smaller than the real gain. Read through a rocprofiler-sdk tracer, with queue
  profiling not forced, it keeps that floor when the tracer signals the cache flush; when it signals only
  the timed kernels, a one-workgroup empty kernel reads about 2.2 µs, more with the grid
  (`../pitfalls/profiled_timer_floor.md` E9, E10).
