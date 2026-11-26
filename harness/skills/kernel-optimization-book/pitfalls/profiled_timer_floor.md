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

The floor is the ruler's, not a cost a deployment pays per kernel. Replayed back to back in a CUDA graph and timed
with CUDA events in a process that does not force queue profiling, an empty kernel (a one-element `zero_`) takes
1.74 µs; two rulers read it far higher *(field, E4)*:

- With `GPU_FORCE_QUEUE_PROFILING=1` in the process, the same back-to-back timing reads the empty kernel at 3.97 µs
  and a Triton spin kernel of 256 workgroups at 4.16–4.27 µs where it runs 1.91–3.70 µs. From 5.39 to 18.6 µs back
  to back it reads 0.06–0.14 µs (at most 1.3%) above *(field, E4)*.
- A kernel tracer built on rocprofiler-sdk, which flushes the cache before each call and does not force queue
  profiling, reads the empty kernel at 4.36 µs and the spin kernel at 4.46–4.50 µs where it runs 1.91–3.70 µs, and
  at 4.58 µs where it runs 4.38 µs. The floor ends between 4.4 and 5.4 µs back to back, but from 5.39 to 13.3 µs the
  tracer still reads 0.11–0.20 µs (1.5–2.0%) above the back-to-back time; at 18.6 µs it reads 0.005 µs above
  *(field, E4)*.

What decides is each arm's back-to-back time against the empty kernel's reading on the ruler that judges it: an arm
under that reading reads at it, whatever it runs. A FlyDSL bf16 bmm of N 128 × K 512 at batch 12 runs 1.75–2.12 µs
back to back from m = 8 to 112 and reads the floor on both profiled rulers at every m, so its ratio over aiter's CK
batched GEMM is understated even where the baseline is far above the floor *(field, E5)*:

| m | back to back | queue profiling forced | tracer |
|---|---|---|---|
| 8 | 1.75 vs 2.62 µs, 1.51× | 4.04 vs 4.01 µs, within the run-to-run spread | 4.25 vs 4.84 µs, 1.15× |
| 64 | 1.88 vs 7.64 µs, 4.06× | 4.07 vs 7.71 µs, 1.89× | 4.26 vs 9.62 µs, 2.27× |
| 112 | 2.12 vs 7.78 µs, 3.67× | 4.05 vs 7.83 µs, 1.92× | 4.27 vs 9.82 µs, 2.31× |

A kernel far above the floor can still read higher on the tracer than back to back: the CK baseline at m = 64 and
112 reads 2.0 µs (26%) more there, where forced queue profiling adds 0.06–0.07 µs *(field, E5)*. The tracer flushes
the cache before each call and the back-to-back graph does not, so that excess is cache state or the CK launch's
several kernels, not the floor.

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

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not act
on them without measuring.

- With kernel times read from Kineto and `GPU_FORCE_QUEUE_PROFILING=1` set in the measuring process, the empty
  kernel read 4.19 µs *(field, E1)*. With the kernels of the timed graph read from Kineto, the bmm was one kernel per
  call and read 4.1–4.3 µs on back-to-back timing in a process that forced queue profiling *(field, E3)*.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=3, Kineto graph timer with queue profiling forced vs back-to-back graph replay with CUDA events] a Kimi-K3 top-k start kernel 4.27 vs 3.44 µs, aiter top-k 12.05 vs 10.54 µs, one-element `zero_` 4.19 vs 1.70 µs, at n_tokens=8
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=3, back-to-back timing, kernels of the timed graph from Kineto] one bmm kernel per call, the readings still 4.1-4.3 µs
- E4 [2026-11, gfx950 (MI355X), torch 2.11.0, Triton 3.8.0, N=3, three rulers on the same kernels: a kernel tracer built on rocprofiler-sdk over CUDA-graph replays with the cache flushed before each call; 100 back-to-back calls in one CUDA graph replayed between CUDA events, no flush, in a process without and in one with GPU_FORCE_QUEUE_PROFILING=1; run again on a second GPU] one-element `zero_` 1.740 µs back to back, 3.969 µs forced, 4.355 µs on the tracer; Triton spin kernel back to back / forced / tracer: 1.907/4.174/4.456, 1.945/4.157/4.458, 2.343/4.169/4.464, 3.018/4.185/4.464, 3.704/4.268/4.496, 4.378/4.452/4.584, 5.385/5.454/5.491, 7.434/7.497/7.564, 13.295/13.43/13.500, 18.559/18.69/18.596 µs; tracer minus back to back 0.106, 0.135, 0.204, 0.005 µs at 5.4, 7.4, 13.3, 18.6 µs (one-element `zero_`; spin kernel of 256 workgroups × 256 lanes, 0–5000 dependent FMAs) check: checks/pitfalls__profiled_timer_floor__01_root_cause/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the three rulers of E4, run again on a second GPU] baseline over FlyDSL, back to back / forced / tracer: m = 8: 1.746 vs 2.624 µs, 1.515 (1.500–1.530); 4.044 vs 4.012 µs, 0.986, the two GPUs named different winners; 4.248 vs 4.844 µs, 1.148 (1.145–1.152); m = 64: 1.881 vs 7.642 µs, 4.063; 4.065 vs 7.710 µs, 1.888; 4.258 vs 9.616 µs, 2.271; m = 112: 2.115 vs 7.778 µs, 3.668; 4.045 vs 7.834 µs, 1.920; 4.269 vs 9.816 µs, 2.313 (FlyDSL bf16 bmm against aiter's CK batched GEMM, N 128 × K 512, batch 12, m 8, 64 and 112) check: checks/pitfalls__profiled_timer_floor__01_root_cause/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed three ways: a kernel tracer built on rocprofiler-sdk with the cache flushed before each call; 100 back-to-back calls in one graph replayed between CUDA events, no flush, in a process without and in one with GPU_FORCE_QUEUE_PROFILING=1; run again on a second GPU] one-element `zero_` 1.73 µs back to back, 3.93 µs with queue profiling forced, 4.28 µs on the tracer; `zero_` of 16/64/128/256 MiB fp32 4.1/10.1/17.9/33.3 µs back to back, tracer over back-to-back 1.43/1.09/1.025/1.001 (5.88/10.99/18.34/33.36 µs), forced over clean back-to-back 1.34/1.002/1.001/1.000 (`zero_` of 1 element to 256 MiB fp32) check: checks/pitfalls__profiled_timer_floor__00_symptom/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the three rulers of E6, run again on a second GPU] m = 8: back to back 1.720 vs 2.586 µs, baseline over FlyDSL 1.505 (1.502–1.509); queue profiling forced 4.027 vs 4.006 µs, 0.992, no difference; tracer 4.172 vs 4.852 µs, 1.162 (1.160–1.164); m = 112: back to back 2.108 vs 7.717 µs, 3.66; forced 4.007 vs 7.758 µs, 1.93; tracer 4.191 vs 9.798 µs, 2.33 (FlyDSL bf16 bmm against aiter's CK batched GEMM, SNR above 30 dB, N 128 × K 512, batch 12, m 8 and 112) check: checks/pitfalls__profiled_timer_floor__00_symptom/check_1.py
