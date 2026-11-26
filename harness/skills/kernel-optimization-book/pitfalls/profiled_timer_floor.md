---
title: "Timing a kernel under profiling puts a floor of about 4 µs under short kernels"
kind: pitfall
scope: [three timers measured on MI355X, a Kineto graph timer with queue profiling forced, CUDA-event timing of back-to-back graph replays in a process that forces queue profiling, and one kernel tracer built on rocprofiler-sdk, any kernel or baseline shorter than about 4.5 µs]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3
sources:
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/gated_attention_gluon.md
  - cases/gdn_step_gluon.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/rmsnorm_triton_hidden6144.md
---

# The profiled timer's floor

## Symptom

A candidate and its baseline that differ a lot read about the same, or much closer than they run, when timed by a
ruler that profiles the GPU queue. On MI355X an empty kernel (a one-element `zero_`) reads 1.73 µs replayed back to
back in a CUDA graph with CUDA events, 3.93 µs on the same ruler with `GPU_FORCE_QUEUE_PROFILING=1`, and 4.28 µs on
a kernel tracer built on rocprofiler-sdk that flushes the cache before each call *(field, E6)*. A kernel shorter
than that floor reads at it. What decides is each arm's back-to-back time against the empty kernel on the ruler
that judges them: if either arm is under about 10 µs back to back, its profiled reading is not its cost.

- Both arms under the floor: a FlyDSL bf16 bmm of N 128 × K 512 at batch 12, m = 8, against aiter's CK batched
  GEMM runs 1.72 against 2.59 µs back to back (1.51×). With queue profiling forced it reads 4.03 against 4.01 µs,
  no difference, so the gain reads as none; on the tracer it reads 4.17 against 4.85 µs (1.16×), compressed but not
  erased *(field, E7)*.
- One arm under the floor: at m = 112 the same pair runs 2.11 against 7.72 µs back to back (3.66×), and reads 4.01
  against 7.76 µs (1.93×) with queue profiling forced and 4.19 against 9.80 µs (2.33×) on the tracer *(field, E7)*.
  The FlyDSL bmm stays at 1.72–2.11 µs back to back from m = 8 to 112 and reads the floor on both profiled rulers at
  both m, while the baseline grows from 2.59 to 7.72 µs: the ratio is understated even with the baseline far above
  the floor.
- The floor does not end at its value. `zero_` of fp32 buffers, profiled reading over back-to-back time: 16 MiB
  (4.1 µs back to back) +34% with queue profiling forced and +43% on the tracer (5.88 µs); 64 MiB (10.1 µs) no
  difference forced, +9% on the tracer (10.99 µs); 128 MiB (17.9 µs) no difference forced, +2.5% on the tracer;
  256 MiB (33.4 µs on the tracer) no difference on either *(field, E6)*. Forced queue profiling lifts every kernel of
  1.7–2.6 µs to 3.9–4.0 µs and is gone by 10 µs. The tracer's excess at 10–18 µs is on 64–128 MiB writes after its
  cache flush, which the back-to-back graph does not do, so part of it may be cache state rather than the profiler.

## Root cause

With kernel times read from Kineto and `GPU_FORCE_QUEUE_PROFILING=1` set in the measuring process, the empty kernel
read 4.19 µs *(field, E1)*. CUDA-event timing of back-to-back replays in a process that still forced queue
profiling held the bmm at 4.1–4.3 µs, one kernel per call *(field, E3)*; with queue profiling not forced, the same
bmm read 1.70 against 2.59 µs *(field, E2)*. The 4 µs is those rulers' reading, not a cost a deployment pays per
kernel.
One kernel tracer built on rocprofiler-sdk, which does not force queue profiling, still has a floor: spin kernels of
1.8–3.5 µs back to back read 4.40–4.56 µs on it, and from about 5.4 µs up within 0.08 µs of their back-to-back time
*(field, E4)*. The bmm against aiter's baseline read 1.13× on it where back-to-back timing gives 1.50×
*(field, E5)*.

## How to detect

- A baseline or a candidate that reads 4–5 µs on one of these timers may be at that ruler's floor.
- Time an empty kernel on the same timer beside the baseline and the candidate: a side that reads about the same as
  the empty kernel is at the ruler's floor, and the candidate is the one a short kernel puts there first.
- Time the call in a process without `GPU_FORCE_QUEUE_PROFILING`: replay it back to back in one CUDA graph, with
  CUDA events, the call count taken from a short graph rather than an eager call. If both sides drop well below the
  profiled reading, the gap is the ruler's.

## Fix or workaround

- Before deciding that a size has no headroom, time the candidate and the baseline in pairs on the ruler that will
  judge them, with an empty kernel as the floor reference.
- Report a gain with the ruler that measured it: a back-to-back gain is not a gain on the profiled timer.

## Scope

The three timers measured here, on MI355X: a Kineto graph timer with queue profiling forced; CUDA-event timing of
back-to-back graph replays in a process that forces queue profiling; one kernel tracer built on rocprofiler-sdk,
without it. Another profiler-based timer may have another floor or none: time an empty kernel on it. Kernels and
baselines longer than about 5 µs read as they do back to back. What a deployment's graph pays per call is the
back-to-back time, not the profiled reading.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=3, Kineto graph timer with queue profiling forced vs back-to-back graph replay with CUDA events] a Kimi-K3 top-k start kernel 4.27 vs 3.44 µs, aiter top-k 12.05 vs 10.54 µs, one-element `zero_` 4.19 vs 1.70 µs, at n_tokens=8
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=3, CUDA-event timing of back-to-back graph replays] a bmm of N 128 × K 512 at m=8: 4.09 vs 4.10 µs with the measuring process forcing queue profiling; 1.70 vs 2.59 µs, ratio lower bound 1.480, with it not forcing it
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=3, back-to-back timing, kernels of the timed graph from Kineto] one bmm kernel per call, the readings still 4.1-4.3 µs
- E4 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=3 GPUs, per kernel 8 back-to-back and 80 tracer readings, one kernel tracer built on rocprofiler-sdk over graph replays against back-to-back graph replay with CUDA events in a process without queue profiling] a 256-workgroup spin kernel: 1.8–3.5 µs back to back read 4.40–4.56 µs; from about 5.4 µs back to back up to 21.6 µs, within 0.08 µs
- E5 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, FlyDSL 0.3.2, aiter dbd8bf5, N=3 processes × 5 readings, the tracer of E4 against back-to-back graph replay with CUDA events in a clean process] a bmm of N 128 × K 512 at batch 12, m = 8: candidate 1.76 → 4.30 µs, aiter CK baseline 2.64 → 4.85 µs, ratio 1.50 → 1.13; empty kernel 1.61 → 4.42 µs
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed three ways: a kernel tracer built on rocprofiler-sdk with the cache flushed before each call; 100 back-to-back calls in one graph replayed between CUDA events, no flush, in a process without and in one with GPU_FORCE_QUEUE_PROFILING=1; run again on a second GPU] one-element `zero_` 1.73 µs back to back, 3.93 µs with queue profiling forced, 4.28 µs on the tracer; `zero_` of 16/64/128/256 MiB fp32 4.1/10.1/17.9/33.3 µs back to back, tracer over back-to-back 1.43/1.09/1.025/1.001 (5.88/10.99/18.34/33.36 µs), forced over clean back-to-back 1.34/1.002/1.001/1.000 (`zero_` of 1 element to 256 MiB fp32) check: checks/pitfalls__profiled_timer_floor__00_symptom/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the three rulers of E6, run again on a second GPU] m = 8: back to back 1.720 vs 2.586 µs, baseline over FlyDSL 1.505 (1.502–1.509); queue profiling forced 4.027 vs 4.006 µs, 0.992, no difference; tracer 4.172 vs 4.852 µs, 1.162 (1.160–1.164); m = 112: back to back 2.108 vs 7.717 µs, 3.66; forced 4.007 vs 7.758 µs, 1.93; tracer 4.191 vs 9.798 µs, 2.33 (FlyDSL bf16 bmm against aiter's CK batched GEMM, SNR above 30 dB, N 128 × K 512, batch 12, m 8 and 112) check: checks/pitfalls__profiled_timer_floor__00_symptom/check_1.py
