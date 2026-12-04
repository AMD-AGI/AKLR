---
name: kernel-optimization-book/flydsl
description: >
  Writing FlyDSL kernels on gfx950 (MI350/MI355X): FlyDSL v0.3.2 limits, compile errors and version
  differences, debugging wrong or non-compiling kernels and the compile cache, aiter's FlyDSL kernels and their
  knobs, authoring a kernel structure first, and links to FlyDSL's own skills (GEMM walkthrough, LDS, prefetch,
  authoring, code cleanup) with what differs on gfx950. Read with the book's SKILL.md when optimizing a FlyDSL kernel.
  Not for Triton, Gluon or HIP kernels.
allowed-tools: Read Edit Bash Grep Glob Agent
gens: [gfx950]
---

# FlyDSL kernels

How to write in FlyDSL what `../SKILL.md` says to do. Paths
below are relative to this folder. FlyDSL's own skills are linked at `v0.3.2`, not copied: `guides.md` gives each
link and what differs on gfx950 or what this book adds. Read one with `curl -sSfL <link>` (it needs network);
without network, `guides.md` still has every correction.

Every API statement here is for FlyDSL v0.3.2. Installing aiter installs the FlyDSL that aiter pins
(its `setup.py` pins 0.3.2 at aiter `dbd8bf5`), so another aiter can change the FlyDSL under your kernel: check
which one a measurement ran on before trusting a version difference
(`../pitfalls/measured_a_different_build.md`).

## By task

| Task | Read |
|---|---|
| A kernel to start from: the case page nearest to your op and shape, with its whole kernels | § Case pages with FlyDSL kernels |
| Your first FlyDSL GEMM (FlyDSL's walkthrough), before `../gemm/INDEX.md` | `guides.md` § gemm-optimization |
| The language: layouts, `@flyc.kernel` / `@flyc.jit`, copy atoms, MFMA, loops | `guides.md` § flydsl-kernel-authoring |
| Author and optimize any other kernel, structure first | `kernels/flydsl_authoring_method.md` |
| Write or call a FlyDSL GEMM: the FlyDSL side of `../gemm/` (API, FlyDSL's and Primus-Turbo's GEMM kernels and how to call or tune them) | `gemm.md` |
| Write or call a FlyDSL MoE or grouped GEMM: the FlyDSL side of `../moe/` (API, FlyDSL's, aiter's and Primus-Turbo's MoE kernels and how to call or tune them) | `moe.md` |
| Write or call a FlyDSL attention kernel: the FlyDSL side of `../attention/` (API, the JIT and its cache, FlyDSL's own attention kernels) | `attention.md` |
| Read aiter's FlyDSL kernels (dense GEMM, MoE, attention and the rest) and their knobs | `kernels/flydsl_kernel_library.md` → `kernels/flydsl_knob_space.md` |
| LDS bank conflicts, double buffering, swizzle | `guides.md` § lds-optimization |
| Overlap loads with compute, prefetch, software pipelining; MFMAs wait on global loads | `guides.md` § prefetch-data-load |
| Modernize or clean up an existing kernel's code | `guides.md` § kernel-code-cleanup |
| Wrong output, NaN, won't compile, a fix that didn't take | `debug-flydsl-kernel.md` (clear the cache first); an error message: `language/compile_errors.md` |
| Code from another FlyDSL version, or FlyDSL doing what you did not expect | `language/version_notes.md`, `language/limits.md` |
| Run or extend FlyDSL's own tests and benchmarks, inside a FlyDSL checkout | `flydsl_repo_tests.md` |

## Case pages with FlyDSL kernels

The kernels a run starts from (`../SKILL.md` § The book over a run). An op's index names its case pages with the
language of each, what its kernels do and the sizes it covers, under § Kernels to start from: `../gemm/INDEX.md`,
`../moe/INDEX.md`, `../attention/INDEX.md` (there also § Other layers and small ops). `../cases/INDEX.md` lists
every case with the toolchain it pins and how many whole kernels it carries.

## Rules that hold everywhere

- **Clear the compile cache** (`rm -rf "${FLYDSL_RUNTIME_CACHE_DIR:-$HOME/.flydsl/cache}"`) before believing
  any result; `debug-flydsl-kernel.md` § What the cache key sees tells you when a result was stale.
