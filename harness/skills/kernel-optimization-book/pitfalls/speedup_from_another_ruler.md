---
title: "A speedup measured by another harness does not predict the per-size speedup on the ruler that judges the kernel"
kind: pitfall
scope: [any kernel whose speedup is quoted from another ruler than the one that judges it, scores from agent tuning runs (AgentKernelArena and others), ad hoc timing probes]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3, graph timer with the cache flushed before each call
sources:
  - cases/a8w8_n4096_k_sweep.md
  - cases/fp8_paged_mqa_logits.md
---

# A speedup from another ruler

## Symptom

A submission's or tuning run's speedup and the per-size speedup on the ruler that judges the kernel disagree, in
both directions, on the same device code. FlyDSL blockwise-scaled fp8 GEMMs of one submission (15 kernels, 13 sizes
each), lower-bound speedup over aiter (`../gemm/measurement.md` §1):

| Kernel | Speedup over aiter, m=1–4096 |
|---|---|
| N 512 × K 4096, `b` preshuffled, `a_scale` row-major | faster at all 13 sizes: 5.12–5.20× at m=2–32, 1.46× at m=4096 *(field, E5)* |
| N 4096 × K 1024, `b` preshuffled | aiter faster at m=128 (0.807×) and m=4096 (0.727×); the kernel faster only at m=2048 (1.110×) *(field, E6)* |
| N 4096 × K 512, `b` preshuffled | no difference at m=1–128, 1.490× at m=2048 *(field, E7)* |

At m=4096 of both N 4096 kernels aiter's tuned table (aiter 0.1.30) dispatches a FlyDSL 256×256×128 tile, so the
speedup there depends on the baseline's version: re-read it on the aiter you ship against.

The cache flush alone moves the per-size speedup, either way: the N 512 × K 4096 kernel reads 4.21× flushed and
2.96× warm at m=1, 2.94× and 3.71× at m=256 *(field, E8)*.

## Root cause

Different rulers, and the description's number is a mean over shapes.

- **The lower-bound speedup for a size** (`../gemm/measurement.md` §1) pairs the arms in random order and flushes
  L2 and MALL with a 1 GiB read before every call; the flush costs the N 512 × K 4096 GEMMs 13–23% of their time, and 1 GiB
  empties the caches as fully as 4 GiB *(field, E9)*. Find out whether the other harness flushed.
- **Its baseline** is aiter's `gemm_a8w8_blockscale_bpreshuffle`; for kernels whose `a_scale` is row-major the
  timed baseline call also relayouts `a_scale`, and that is part of the kernel's lead: with the relayout outside
  the timed call the N 512 × K 4096 kernel (flushed) is 4.31× at m=32 and 1.24× at m=4096, against 5.16× and 1.47× *(field, E8)*.
- **Both rulers ran FlyDSL 0.3.2**, so the version does not make the gap (read from the install steps, not checked in the runs' logs;
  `../pitfalls/measured_a_different_build.md`, S12).
- **The description's ruler** (AgentKernelArena) alternated the arms three times on one MI355X and averaged
  per-case medians over 13 cases (E3); its baseline call, cache state and input handling are not recorded. Which
  difference makes the gap at each size is not established.
- **A tuning run's "vs best"** divides by a best scored earlier, possibly on another card; its keep decision, which
  times the candidate beside the best on one card, does not mix machines.

## How to detect

- Read your result per size from the ruler that judges the kernel, against the baseline that ruler names.
- A mean over shapes says nothing about any one size (`../CONTRIBUTING.md` § Evidence).
- Check that both rulers time the same build and the same baseline: `../pitfalls/measured_a_different_build.md` and
  `../pitfalls/baseline_silently_wrong.md`.

## Fix or workaround

- Report speedups per size, from the ruler that judges the kernel, against the faster of the kernel in use at that
  size and aiter, on the stack you ship. The sign changes by size: the N 4096 × K 1024 kernel ties aiter at m=16
  (1.017×) and is 0.730× at m=4096, so aiter is the reference there *(field, E10)*.
- Use another harness's number for direction only. Building a ruler for a given effect: `../gemm/measurement.md`
  §1–2 and §4; pricing the competitor and the operating point: §7.

## Scope

- Any kernel whose speedup was measured on another ruler than the one that judges it; the cases above are FlyDSL
  fp8 blockwise-scaled GEMMs on MI355X.
- With image, toolchain and ruler fixed, the per-size speedup of these GEMMs against aiter repeated within 1.5% across three
  fresh processes on one MI355X (median 0.35%) at 8 sizes, and a second GPU named the same winner at each *(field, E11)*. A gap over 5% at one
  size is then the kernel's; one of 2–5% can differ by GPU, so time it at your own shape. A change of image,
  toolchain or baseline version is not covered: re-read the speedup on the stack that judges the kernel.

## Unverified records

Recorded once; no test case covers them.

- The description gave one mean per kernel over the 13 cases: 1.7498×, 1.0377× and 1.1744× *(field, E3)*; the
  decorated kernel and launcher functions were textually identical under both rulers (in the N 4096 × K 4096
  kernel the output row stride they capture lost its padding).
- A tuning run resumed on another MI355X scored two candidates +5.8% and +5.6% over a best scored on the first
  machine; beside that best on one card they were 1.0006 and 1.0013, under the keep bar, and were reverted
  *(field, E4)*. After a move, read candidates by the same-card comparison and re-measure the best before quoting
  a ratio.

## Evidence

- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=3, AgentKernelArena: baseline and candidate alternating three times on one MI355X, per-case medians, mean over 13 cases] described speedups 1.7498 (N 512 × K 4096, `a_scale` row-major), 1.0377 (N 4096 × K 1024), 1.1744 (N 4096 × K 512); 1.0377–1.7498 over the 15 a8w8 kernels (FlyDSL fp8 blockwise-scaled GEMMs)
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=3–5 pairs, an agent tuning run's paired keep test (candidate and best timed alternately on one card, on the per-kernel CUDA-graph timer)] after the run moved from one MI355X node to another, two candidates scored 1.5287 and 1.5266 against the best 1.4451 scored before the move; paired against it: mean 1.0006 (n_tokens 893 1.0000, 2732 1.0013) and 1.0013 (893 1.0002, 2732 1.0024), lower bounds 1.0004 and 1.0007 under the keep bar 1.0011; both reverted (fp8 × MXFP4 SiTUv2 fused MoE, EP8, 112 local experts, inter 3072, n_tokens 893 and 2732)
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] aiter time over the kernel's, per size: m=1 4.228, m=2 5.202, m=4 5.123, m=8 5.153, m=16 5.123, m=32 5.150, m=64 4.640, m=128 4.236, m=256 2.962, m=512 3.057, m=1024 2.534, m=2048 1.825, m=4096 1.464; control (the kernel against itself) 0.9998 at m=32 (FlyDSL fp8 blockwise-scaled GEMM N 512 × K 4096, `b` preshuffled, `a_scale` row-major, against aiter's `gemm_a8w8_blockscale_bpreshuffle` with the `a_scale` relayout in the timed call, aiter 0.1.30; m=1–4096) check: checks/pitfalls__speedup_from_another_ruler__00_symptom/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] aiter time over the kernel's, per size: m=1 0.978, m=2 0.992, m=4 1.015, m=8 1.016, m=16 1.015, m=32 1.015, m=64 0.957, m=128 0.807, m=256 0.863, m=512 1.006, m=1024 0.917, m=2048 1.110, m=4096 0.727; control 1.0002 at m=32 (FlyDSL fp8 blockwise-scaled GEMM N 4096 × K 1024, `b` preshuffled, against aiter 0.1.30; m=1–4096) check: checks/pitfalls__speedup_from_another_ruler__00_symptom/check_2.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] aiter time over the kernel's, per size: m=1 0.989, m=2 0.999, m=4 1.005, m=8 1.001, m=16 1.002, m=32 0.998, m=64 0.998, m=128 0.990, m=256 1.024, m=512 1.065, m=1024 1.170, m=2048 1.490, m=4096 1.067; control 1.0001 at m=32 (FlyDSL fp8 blockwise-scaled GEMM N 4096 × K 512, `b` preshuffled, against aiter 0.1.30; m=1–4096) check: checks/pitfalls__speedup_from_another_ruler__00_symptom/check_3.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] speedup over aiter flushed / warm (the flush before each call removed): N 512 × K 4096 m=1 4.213 / 2.958, m=32 5.161 / 4.527, m=256 2.945 / 3.711, m=4096 1.465 / 1.516; against aiter on an `a_scale` relaid before the timed call, flushed / warm: m=1 4.208 / 2.963, m=32 4.312 / 2.912, m=256 2.394 / 2.724, m=4096 1.241 / 1.198; N 4096 × K 1024 m=1 0.975 / 0.986, m=128 0.812 / 0.969, m=4096 0.735 / 0.843; N 4096 × K 512 m=1 0.990 / 0.991, m=2048 1.495 / 1.886; control 1.0001 (FlyDSL fp8 blockwise-scaled GEMMs, `b` preshuffled, against aiter 0.1.30, in one process) check: checks/pitfalls__speedup_from_another_ruler__00_symptom/check_4.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] time with a 1 GiB flush over time with none: N 512 × K 4096 kernel 1.127 (m=32) and 1.227 (m=4096), aiter 1.227 and 1.206; sum reduction (int32 to int64) 1.044 (2 MiB), 1.190 (32 MiB), 0.984 (128 MiB), 0.999 (512 MiB); 4 GiB flush over 1 GiB flush 1.010, 1.003, 1.007, 1.006 at 2, 32, 128, 512 MiB; control 1.0003 (FlyDSL fp8 blockwise-scaled GEMM N 512 × K 4096, `a_scale` row-major, and aiter; a sum reduction over 2–512 MiB) check: checks/pitfalls__speedup_from_another_ruler__01_root_cause/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] aiter time over the kernel's: N 512 × K 4096 m=1 4.226, m=32 5.143, m=1024 2.536, m=4096 1.461; N 4096 × K 1024 m=1 0.974, m=16 1.017, m=128 0.807, m=4096 0.730; N 4096 × K 512 m=1 0.993, m=256 1.026, m=2048 1.502; control 1.0003 (FlyDSL fp8 blockwise-scaled GEMMs, `b` preshuffled, against aiter 0.1.30) check: checks/pitfalls__speedup_from_another_ruler__03_fix_or_workaround/check_1.py
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] each process's 16-round lower bound of the speedup over aiter, min–max of three processes: N 512 × K 4096 m=1 4.247–4.309, m=32 5.095–5.114, m=256 2.938–2.943, m=4096 1.457–1.462; N 4096 × K 4096 m=1 2.162–2.175, m=4096 0.7932–0.7958; N 4096 × K 1024 m=128 0.8081–0.8097; N 4096 × K 512 m=1 0.9813–0.9881; paired over all runs: 4.270, 5.127, 2.949, 1.462, 2.172, 0.797, 0.813, 0.992; control 0.9999 (FlyDSL fp8 blockwise-scaled GEMMs, `b` preshuffled, against aiter 0.1.30) check: checks/pitfalls__speedup_from_another_ruler__04_scope/check_1.py
