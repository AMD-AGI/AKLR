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

The speedup in a submission's description or a tuning run's summary and the per-size speedup on the ruler that
judges the kernel disagree, in both directions, on the same device code. On the FlyDSL blockwise-scaled fp8 GEMMs
of one submission (15 kernels, 13 sizes each), judged by their lower-bound speedup (`../gemm/measurement.md` §1):

| Kernel | Speedup over aiter, per size, m=1–4096 |
|---|---|
| N 512 × K 4096, `b` preshuffled, `a_scale` row-major | faster at all 13 sizes: 4.23× at m=1, 5.12–5.20× at m=2–32, 4.24× at m=128, 2.96× at m=256, 2.53× at m=1024, 1.46× at m=4096 *(field, E5)* |
| N 4096 × K 1024, `b` preshuffled | aiter faster at m=128 (0.807×), m=256 (0.863×), m=1024 (0.917×) and m=4096 (0.727×), and by a small 2–5% at m=1 (0.978×) and m=64 (0.957×); no difference at m=2–32 and m=512; the kernel faster only at m=2048 (1.110×) *(field, E6)* |
| N 4096 × K 512, `b` preshuffled | no difference at m=1–128 (0.989–1.005×), 1.024× at m=256, then 1.065× at m=512, 1.170× at m=1024, 1.490× at m=2048 and 1.067× at m=4096 *(field, E7)* |

The 2–5% gaps above can differ by GPU; time them at your own shape before relying on them. At m=4096 of both
N 4096 kernels aiter's tuned table (aiter 0.1.30) dispatches a FlyDSL 256×256×128 tile, so the speedup there is set
by the baseline's version: re-read it on the aiter you ship against.

The ruler alone moves the per-size speedup of the same device code. Timed in one process by the same graph timer,
with and without its cache flush before each call: the N 512 × K 4096 kernel reads 4.21× flushed and 2.96× warm at
m=1, 5.16× and 4.53× at m=32, 2.94× and 3.71× at m=256; the N 4096 × K 1024 kernel 0.812× and 0.969× at m=128;
the N 4096 × K 512 kernel 1.49× and 1.89× at m=2048 *(field, E8)*. Which way it moves depends on the size: the
flush adds more to aiter's time than to the kernel's at m=1 and m=32 of the N 512 kernel, and more to the kernel's
at m=256 of that kernel, m=128 of the N 4096 × K 1024 kernel and m=2048 of the N 4096 × K 512 kernel.

## Root cause

The two numbers come from different rulers, and the description's number is a mean over shapes.

- **The lower-bound speedup for a size** is the one-sided Student-t lower bound of the mean log ratio of baseline
  to candidate time over paired rounds, at 97.5% per look, taken after 16 rounds and, if 16 do not settle it, after
  32. Each round reads every arm once in a seeded random order. A reading captures as many calls as fit in 20 ms in
  one CUDA graph, each call preceded by a 1 GiB read; the graph is replayed 10 times, each call's kernel time is
  averaged over the replays (the flush kernels excluded) and the reading is the median over the calls.
- **The 1 GiB read empties L2 and MALL** as fully as a 4 GiB read: no difference for buffers of 2, 32, 128 and
  512 MiB (4 GiB over 1 GiB 1.003–1.010) *(field, E9)*. The flush costs the N 512 × K 4096 GEMMs 13–23% of their
  time (the kernel 12.7% at m=32 and 22.7% at m=4096, aiter 22.7% and 20.6%) and a sum reduction over a 32 MiB
  buffer 19.0% *(field, E9)*. Over a 2 MiB buffer the reduction reads 4.4% faster warm, a small gap that can differ
  by GPU; at 128 and 512 MiB it reads no difference, but that reduction is not bandwidth-bound, so it does not show
  whether MALL holds a 128 MiB buffer *(field, E9)*. Before you compare a number from another harness, find out
  whether it flushed.
- **Its baseline** is
  aiter's `gemm_a8w8_blockscale_bpreshuffle`; for the kernels whose `a_scale` is row-major, the timed baseline
  call also relayouts `a_scale` (`a_scale.T.contiguous().T`).
- **That relayout is part of the row-major kernel's lead.** Against aiter called on an `a_scale` relaid before the
  timed call, the N 512 × K 4096 kernel is 4.31× at m=32, 2.39× at m=256 and 1.24× at m=4096 with the flush, against
  5.16×, 2.94× and 1.47× when the relayout is inside the timed call; at m=1 the two baselines give the same speedup,
  4.21× *(field, E8)*. A ruler that relays `a_scale` outside the timed call reports a smaller speedup for this kernel.
- **Both rulers ran FlyDSL 0.3.2**, so the version does not make the gap. The install step of the lower-bound
  runs ran a copy of aiter's `setup.py`, which replaced the
  image's FlyDSL (0.3.4.1 for one run, 0.3.1 for another) with its pin 0.3.2 (read from
  the build steps and `setup.py`, not checked in the runs' logs; `../pitfalls/measured_a_different_build.md`, S12). The
  description's numbers were taken on FlyDSL 0.3.2 too.
- **The description's ruler** (AgentKernelArena) alternated baseline and candidate three times on one MI355X, took per-case
  medians and averaged 13 cases (E3); its baseline call, cache state and input handling for these kernels are not
  recorded. For another task of the same pipeline, the timing is described as one CUDA graph
  captured over one set of input buffers and replayed.
- Which of these differences makes the gap at each size is not established.
- **A tuning run's "vs best"** divides a candidate's score by a best scored earlier, on whatever card the run used then.
  After a move to another card the ratio mixes two machines; the run's keep decision, which times the candidate beside
  the best on one card, does not.

## How to detect

- Read your result per size from the ruler that judges the kernel before you trust it: here the lower-bound
  speedup, with its flush before every call and its arms in random order,
  against the baseline that ruler names.
- A number that is a mean over shapes says nothing about any one size; compare size by size
  (`../CONTRIBUTING.md` § Evidence).
- Check that both rulers time the same build and the same baseline: `../pitfalls/measured_a_different_build.md` and
  `../pitfalls/baseline_silently_wrong.md`.

## Fix or workaround

- Report speedups per size, from the ruler that judges the kernel, against the faster of the kernel in use at that
  size and aiter, on the stack you ship. One kernel's speedup over aiter changes by size, in sign too: the
  N 512 × K 4096 kernel is 5.14× at m=32 and 1.46× at m=4096; the N 4096 × K 1024 kernel ties aiter at m=16
  (1.017×) and is 0.807× at m=128 and 0.730× at m=4096, so aiter is the reference there; the N 4096 × K 512 kernel
  ties at m=1 (0.993×) and is 1.50× at m=2048 *(field, E10)*. A mean over sizes describes none of them.
- Use another harness's number for direction only. How to build a ruler that resolves a given effect is in
  `../gemm/measurement.md` §1–2 and §4; pricing the competitor and the operating point in §7.

## Scope

- Any kernel whose speedup was measured on another ruler than the one that judges it; the cases above are FlyDSL fp8 blockwise-scaled
  GEMMs on MI355X.
- With the image, the toolchain and the ruler's settings fixed, the per-size speedup of these GEMMs against aiter
  repeated within 1.5% across three fresh processes on one MI355X (median 0.35%), at 8 sizes: N 512 × K 4096 at
  m=1, 32, 256 and 4096 (4.25–4.31×, 5.10–5.11×, 2.94×, 1.46×), N 4096 × K 4096 at m=1 (2.16–2.18×) and m=4096
  (0.793–0.796×), N 4096 × K 1024 at m=128 (0.808–0.810×) and N 4096 × K 512 at m=1 (0.981–0.988×, no difference);
  a second GPU named the same winner at each *(field, E11)*. A gap over 5% at one size is then the kernel's, on that
  stack; one of 2–5% is small, can differ by GPU and is to be timed at your own shape before it is relied on. A
  change of image, toolchain or baseline version is not covered by that spread (the m=4096 sizes of § Symptom move
  with aiter's tuned table): re-read the speedup on the stack that judges the kernel.

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- The submission's description gave one number per kernel, its mean over the 13 cases: 1.7498× for N 512 × K 4096
  with `a_scale` row-major, 1.0377× for N 4096 × K 1024 and 1.1744× for N 4096 × K 512 *(field, E3)*.
- The descriptions give one number per kernel, 1.0377× to 1.7498× *(field, E3)*; the lower-bound speedups of the 15
  kernels' sizes run from 0.807× to 5.400× (E1, E2). In all 15 the decorated kernel and launcher functions are
  textually identical under both rulers. In 14 nothing else that reaches the device changed: the output buffer is
  passed in rather than allocated, and the entry point takes keywords. In the N 4096 × K 4096 kernel the output row
  stride those functions capture also lost its padding.
- The same holds inside one tuning run moved between machines. In an agent tuning run on a fused MoE resumed on
  another MI355X, two candidates scored 1.5287 and 1.5266 against a best of 1.4451 scored on the first machine
  (+5.8%, +5.6%); timed beside that best on the same card they were 1.0006 and 1.0013 faster, under the run's keep
  bar, and both were reverted *(field, E4)*.
- After a tuning run moves to another machine, read its candidates by the same-card comparison it keeps on, not by
  "vs best", and re-measure the best there before quoting any ratio.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=4, lower-bound speedup (Kineto; 32 rounds, median of 10 graph replays per reading; the earliest of the four runs ran earlier settings of that ruler; their FlyDSL: the pin each run's install step leaves, not read from the runs' logs)] the N 512 × K 4096 kernel (`b` preshuffled, `a_scale` row-major) per size in one run: m=1 4.374, m=2 5.234, m=4 5.315, m=8 5.285, m=16 5.354, m=32 5.400, m=64 4.662, m=128 4.328, m=256 2.999, m=512 3.070, m=1024 2.577, m=2048 1.863, m=4096 1.492; over four runs m=32 read 5.278 / 5.264 / 5.194 / 5.400 and m=4096 1.479 / 1.511 / 1.475 / 1.492; over the same four runs, the kernels' sources unchanged, the max/min of the 15 kernels' 195 sizes had a median of 1.064 and a maximum of 1.363 (the N 4096 × K 4096 kernel with `b` preshuffled, m=1, 1.666 to 2.271), and between the last two runs, on the same image, a median of 1.009 and a maximum of 1.095 (FlyDSL fp8 blockwise-scaled GEMMs, N=512 K=4096 and the other 14 kernels of the same submission)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the same ruler] N 4096 × K 1024 with `b` preshuffled: 0.980, 0.988, 1.057, 1.047, 1.044, 1.030, 0.955, 0.807, 0.868, 0.990, 0.919, 1.105, 1.113 at m=1…4096; N 4096 × K 512 with `b` preshuffled: 1.019, 0.993, 0.996, 0.997, 1.001, 0.994, 0.989, 0.992, 0.995, 1.065, 1.176, 1.508, 1.348; the 15 kernels' sizes span 0.807–5.400 (FlyDSL fp8 blockwise-scaled GEMMs)
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=3, AgentKernelArena: baseline and candidate alternating three times on one MI355X, per-case medians, mean over 13 cases] described speedups 1.7498 (N 512 × K 4096, `a_scale` row-major), 1.0377 (N 4096 × K 1024), 1.1744 (N 4096 × K 512); 1.0377–1.7498 over the 15 a8w8 kernels (FlyDSL fp8 blockwise-scaled GEMMs)
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=3–5 pairs, an agent tuning run's paired keep test (candidate and best timed alternately on one card, on the per-kernel CUDA-graph timer)] after the run moved from one MI355X node to another, two candidates scored 1.5287 and 1.5266 against the best 1.4451 scored before the move; paired against it: mean 1.0006 (n_tokens 893 1.0000, 2732 1.0013) and 1.0013 (893 1.0002, 2732 1.0024), lower bounds 1.0004 and 1.0007 under the keep bar 1.0011; both reverted (fp8 × MXFP4 SiTUv2 fused MoE, EP8, 112 local experts, inter 3072, n_tokens 893 and 2732)
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] aiter time over the kernel's, per size: m=1 4.228, m=2 5.202, m=4 5.123, m=8 5.153, m=16 5.123, m=32 5.150, m=64 4.640, m=128 4.236, m=256 2.962, m=512 3.057, m=1024 2.534, m=2048 1.825, m=4096 1.464; control (the kernel against itself) 0.9998 at m=32 (FlyDSL fp8 blockwise-scaled GEMM N 512 × K 4096, `b` preshuffled, `a_scale` row-major, against aiter's `gemm_a8w8_blockscale_bpreshuffle` with the `a_scale` relayout in the timed call, aiter 0.1.30; m=1–4096) check: checks/pitfalls__speedup_from_another_ruler__00_symptom/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] aiter time over the kernel's, per size: m=1 0.978, m=2 0.992, m=4 1.015, m=8 1.016, m=16 1.015, m=32 1.015, m=64 0.957, m=128 0.807, m=256 0.863, m=512 1.006, m=1024 0.917, m=2048 1.110, m=4096 0.727; control 1.0002 at m=32 (FlyDSL fp8 blockwise-scaled GEMM N 4096 × K 1024, `b` preshuffled, against aiter 0.1.30; m=1–4096) check: checks/pitfalls__speedup_from_another_ruler__00_symptom/check_2.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] aiter time over the kernel's, per size: m=1 0.989, m=2 0.999, m=4 1.005, m=8 1.001, m=16 1.002, m=32 0.998, m=64 0.998, m=128 0.990, m=256 1.024, m=512 1.065, m=1024 1.170, m=2048 1.490, m=4096 1.067; control 1.0001 at m=32 (FlyDSL fp8 blockwise-scaled GEMM N 4096 × K 512, `b` preshuffled, against aiter 0.1.30; m=1–4096) check: checks/pitfalls__speedup_from_another_ruler__00_symptom/check_3.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] speedup over aiter flushed / warm (the flush before each call removed): N 512 × K 4096 m=1 4.213 / 2.958, m=32 5.161 / 4.527, m=256 2.945 / 3.711, m=4096 1.465 / 1.516; against aiter on an `a_scale` relaid before the timed call, flushed / warm: m=1 4.208 / 2.963, m=32 4.312 / 2.912, m=256 2.394 / 2.724, m=4096 1.241 / 1.198; N 4096 × K 1024 m=1 0.975 / 0.986, m=128 0.812 / 0.969, m=4096 0.735 / 0.843; N 4096 × K 512 m=1 0.990 / 0.991, m=2048 1.495 / 1.886; control 1.0001 (FlyDSL fp8 blockwise-scaled GEMMs, `b` preshuffled, against aiter 0.1.30, in one process) check: checks/pitfalls__speedup_from_another_ruler__00_symptom/check_4.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] time with a 1 GiB flush over time with none: N 512 × K 4096 kernel 1.127 (m=32) and 1.227 (m=4096), aiter 1.227 and 1.206; sum reduction (int32 to int64) 1.044 (2 MiB), 1.190 (32 MiB), 0.984 (128 MiB), 0.999 (512 MiB); 4 GiB flush over 1 GiB flush 1.010, 1.003, 1.007, 1.006 at 2, 32, 128, 512 MiB; control 1.0003 (FlyDSL fp8 blockwise-scaled GEMM N 512 × K 4096, `a_scale` row-major, and aiter; a sum reduction over 2–512 MiB) check: checks/pitfalls__speedup_from_another_ruler__01_root_cause/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] aiter time over the kernel's: N 512 × K 4096 m=1 4.226, m=32 5.143, m=1024 2.536, m=4096 1.461; N 4096 × K 1024 m=1 0.974, m=16 1.017, m=128 0.807, m=4096 0.730; N 4096 × K 512 m=1 0.993, m=256 1.026, m=2048 1.502; control 1.0003 (FlyDSL fp8 blockwise-scaled GEMMs, `b` preshuffled, against aiter 0.1.30) check: checks/pitfalls__speedup_from_another_ruler__03_fix_or_workaround/check_1.py
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer, a 1 GiB read flushing L2 and MALL before each call, arms paired in random order over 16 rounds, run again on a second GPU] each process's 16-round lower bound of the speedup over aiter, min–max of three processes: N 512 × K 4096 m=1 4.247–4.309, m=32 5.095–5.114, m=256 2.938–2.943, m=4096 1.457–1.462; N 4096 × K 4096 m=1 2.162–2.175, m=4096 0.7932–0.7958; N 4096 × K 1024 m=128 0.8081–0.8097; N 4096 × K 512 m=1 0.9813–0.9881; paired over all runs: 4.270, 5.127, 2.949, 1.462, 2.172, 0.797, 0.813, 0.992; control 0.9999 (FlyDSL fp8 blockwise-scaled GEMMs, `b` preshuffled, against aiter 0.1.30) check: checks/pitfalls__speedup_from_another_ruler__04_scope/check_1.py
