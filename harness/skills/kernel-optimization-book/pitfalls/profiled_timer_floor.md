---
title: "Timing a kernel under profiling puts a floor of about 4 µs under short kernels"
kind: pitfall
scope: [four profiled rulers measured on MI355X, Kineto kernel durations of a graph replay with queue profiling forced, CUDA-event timing of back-to-back graph replays with queue profiling forced, and one kernel tracer built on rocprofiler-sdk with and without a cache flush before each call, any kernel or baseline shorter than about 4.4 µs back to back]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3
sources:
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bmm_bf16_one_launch.md
  - cases/gated_attention_gluon.md
  - cases/gdn_step_gluon.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/rmsnorm_triton_hidden6144.md
---

# The profiled timer's floor

## Symptom

A candidate and its baseline that differ a lot read about the same, or much closer than they run, when timed by a
ruler that profiles the GPU queue. On MI355X an empty kernel (a one-element `zero_`) reads 1.69 µs replayed back to
back in a CUDA graph with CUDA events, 3.93 µs on the same ruler with `GPU_FORCE_QUEUE_PROFILING=1`, and 4.29 µs on
a kernel tracer built on rocprofiler-sdk that flushes the cache before each call *(field, E6)*. A kernel shorter
than that floor reads at it. What decides is each arm's back-to-back time against the empty kernel's reading on the
ruler that judges them: under about 10 µs back to back, an arm's profiled reading is not its cost.

- Both arms under the floor: a FlyDSL bf16 bmm of N 128 × K 512 at batch 12, m = 8, against aiter's CK batched
  GEMM runs 1.71 against 2.59 µs back to back (1.51×). With queue profiling forced it reads 4.03 against 4.01 µs,
  no difference, so the gain reads as none; on the tracer it reads 4.19 against 4.85 µs (1.16×), compressed but not
  erased *(field, E7)*.
- One arm under the floor: at m = 112 the same pair runs 2.11 against 7.73 µs back to back (3.67×), and reads 4.01
  against 7.76 µs (1.92×) with queue profiling forced and 4.21 against 9.80 µs (2.33×) on the tracer *(field, E7)*.
  The FlyDSL bmm stays at 1.71–2.11 µs back to back from m = 8 to 112 and reads the floor on both profiled rulers at
  both m, while the baseline grows from 2.59 to 7.73 µs: the ratio is understated even with the baseline far above
  the floor.
- The floor does not end at its value. `zero_` of fp32 buffers, profiled reading over back-to-back time: 16 MiB
  (4.11 µs back to back) +35% with queue profiling forced (5.58 µs) and +43% on the tracer (5.88 µs); 64 MiB
  (10.09 µs) no difference forced, +9% on the tracer (10.99 µs); 128 MiB (17.91 µs) no difference forced, +2.4% on
  the tracer (18.34 µs), a gap this small that can differ by GPU and is to be timed on the reader's own ruler before
  it is relied on; 256 MiB (33.35 µs) no difference on either *(field, E6)*. Forced queue profiling lifts every
  kernel of 1.69–2.59 µs to 3.93–4.03 µs and is gone by 10 µs. The tracer's excess at 10–18 µs is on 64–128 MiB
  writes after its cache flush, which the back-to-back graph does not do, so part of it may be cache state rather
  than the profiler.

## Root cause

The floor is the ruler's, not a cost a deployment pays per kernel. Replayed back to back in a CUDA graph and timed
with CUDA events in a process that does not force queue profiling, an empty kernel (a one-element `zero_`) takes
1.70 µs; two rulers read it far higher *(field, E4)*, and Kineto kernel durations of a graph replay with
queue profiling forced read it at 3.98 µs where it runs 1.58 µs back to back *(field, E8)*:

- With `GPU_FORCE_QUEUE_PROFILING=1` in the process, the same back-to-back timing reads the empty kernel at 3.97 µs
  and a Triton spin kernel of 256 workgroups at 4.16–4.27 µs where it runs 1.91–3.70 µs, and at 4.45 µs where it
  runs 4.38 µs, no difference there. From 5.39 to 18.6 µs back to back it reads at most 1.4% above, no difference
  *(field, E4)*.
- A kernel tracer built on rocprofiler-sdk, which flushes the cache before each call and does not force queue
  profiling, reads the empty kernel at 4.36 µs and the spin kernel at 4.47–4.51 µs where it runs 1.91–3.70 µs. The
  floor ends between 4.4 and 5.4 µs back to back: where the spin kernel runs 4.38 µs the tracer reads 4.60 µs, 4.8%
  higher, a gap this small that can differ by GPU and is to be timed on the reader's own ruler before it is relied
  on; from 5.39 to 18.6 µs it reads 0.06–0.20 µs (at most 2.1%) above the back-to-back time, no difference
  *(field, E4)*. Another test case of the same tracer read the same spin kernel 2.3–4.5% above from 5.34 to 21.6 µs
  (§ Scope) *(field, E8)*.

What decides is each arm's back-to-back time against the empty kernel's reading on the ruler that judges it: an arm
under that reading reads at it, whatever it runs. A FlyDSL bf16 bmm of N 128 × K 512 at batch 12 runs 1.75–2.12 µs
back to back from m = 8 to 112 and reads the floor on both profiled rulers at every m, so its ratio over aiter's CK
batched GEMM is understated even where the baseline is far above the floor *(field, E5)*:

| m | back to back | queue profiling forced | tracer |
|---|---|---|---|
| 8 | 1.75 vs 2.64 µs, 1.51× | 4.06 vs 4.03 µs, no difference | 4.26 vs 4.85 µs, 1.14× |
| 64 | 1.89 vs 7.67 µs, 4.05× | 4.11 vs 7.72 µs, 1.86× | 4.27 vs 9.62 µs, 2.25× |
| 112 | 2.12 vs 7.80 µs, 3.67× | 4.05 vs 7.85 µs, 1.90× | 4.28 vs 9.81 µs, 2.29× |

A kernel far above the floor can still read higher on the tracer than back to back: the CK baseline at m = 64 and
112 reads 2.0 µs (25–26%) more there, where forced queue profiling reads it within 0.06 µs, no difference
*(field, E5)*. The tracer flushes the cache before each call and the back-to-back graph does not, so that excess is
cache state or the CK launch's several kernels, not the floor.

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

Four profiled rulers were measured on MI355X against back-to-back replay of one CUDA graph timed with CUDA events in
a process with no profiler: Kineto kernel durations of a graph replay with `GPU_FORCE_QUEUE_PROFILING=1`; the same
back-to-back timing with it; a kernel tracer built on rocprofiler-sdk over graph replays, with a cache flush before
each call and without one. All four have a floor: an empty kernel (a one-element `zero_`) of 1.58 µs back to back
reads 3.98, 4.00, 4.47 and 4.07 µs on them, and Triton spin kernels of 256 workgroups that run 2.38 and 3.37 µs read
4.24–4.60 µs on every one *(field, E8)*. The floor does not depend on the workgroup count: a 1-workgroup spin kernel
of 1.96 µs back to back reads 4.46 µs on the tracer with the flush, as the 256-workgroup ones do *(field, E8)*. A
kernel or baseline shorter than about 4.4 µs back to back reads at the floor of whichever ruler times it.

Above the floor, what decides is the ruler, not the kernel. From 4.41 to 21.6 µs back to back, CUDA events with queue
profiling forced and the tracer without the flush read within 1.5% of back to back, no difference. The tracer with
the flush reads the spin kernel 6.1% high at 4.41 µs and 2.3–4.5% (0.16–0.51 µs) high from 5.34 to 21.6 µs, the
1-workgroup spin 2.2% high at 9.36 µs; Kineto reads it 2.4–3.7% high from 5.35 to 21.6 µs, no difference at 4.41 µs
*(field, E8)*. The gaps of 2–5% are small, can differ by GPU and are to be timed on the reader's own ruler before they are
relied on. The spin kernel touches no memory, so the flush's excess is not the kernel's cache state; it is about the
same in µs for arms of similar length, so on those two rulers a 2–5% gap between two arms of very different length
does not show that their costs differ: time them back to back. A kernel that reads memory can read far more after the
flush (the CK batched GEMM of § Root cause, 25–26%). Another profiler-based timer may have another floor or none:
time an empty kernel and a kernel of about 10 µs on it beside back-to-back replay before trusting a gap. What a
deployment's graph pays per call is the back-to-back time, not the profiled reading.

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not act
on them without measuring.

- With the kernels of the timed graph read from Kineto, the bmm was one kernel per call and read 4.1–4.3 µs on
  back-to-back timing in a process that forced queue profiling *(field, E3)*.
- A kernel tracer built on rocprofiler-sdk that gives a completion signal only to the timed kernels, not to the
  cache flush before them, read a one-workgroup empty kernel at 2.22–2.29 µs behind the flush where it runs 1.76 µs
  back to back. With the flush signalled as well, the kernel read 4.36 µs, its start stamped at the flush's end
  *(field, E9)*.

## Evidence

- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=3, back-to-back timing, kernels of the timed graph from Kineto] one bmm kernel per call, the readings still 4.1-4.3 µs
- E4 [2026-11, gfx950 (MI355X), torch 2.11.0, Triton 3.8.0, N=3, three rulers on the same kernels: a kernel tracer built on rocprofiler-sdk over CUDA-graph replays with the cache flushed before each call; 100 back-to-back calls in one CUDA graph replayed between CUDA events, no flush, in a process without and in one with GPU_FORCE_QUEUE_PROFILING=1; run again on a second GPU] one-element `zero_` 1.702 µs back to back, 3.969 µs forced, 4.364 µs on the tracer; Triton spin kernel back to back / forced / tracer, tracer over back to back: 1.907/4.181/4.472, 2.34; 1.945/4.163/4.478, 2.30; 2.343/4.178/4.476, 1.91; 3.018/4.192/4.482, 1.49; 3.704/4.273/4.508, 1.22; 4.378/4.454/4.596, 1.048, the forced reading no difference; 5.385/5.461, 1.021, no difference; 7.434/7.517, 1.020, no difference; 13.295/13.464, 1.016, no difference; 18.559/18.724, 1.003, no difference µs (one-element `zero_`; spin kernel of 256 workgroups × 256 lanes, 0–5000 dependent FMAs) check: checks/pitfalls__profiled_timer_floor__01_root_cause/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the three rulers of E4, run again on a second GPU] FlyDSL against baseline, baseline over FlyDSL, back to back / forced / tracer: m = 8: 1.749 vs 2.642 µs, 1.514 (1.506–1.522); 4.056 vs 4.028 µs, 0.990, no difference; 4.260 vs 4.852 µs, 1.139 (1.136–1.142); m = 64: 1.889 vs 7.667 µs, 4.047; 4.109 vs 7.723 µs, 1.864; 4.272 vs 9.616 µs, 2.250; m = 112: 2.117 vs 7.800 µs, 3.669; 4.048 vs 7.847 µs, 1.903; 4.284 vs 9.814 µs, 2.291 (FlyDSL bf16 bmm against aiter's CK batched GEMM, N 128 × K 512, batch 12, m 8, 64 and 112) check: checks/pitfalls__profiled_timer_floor__01_root_cause/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed three ways: a kernel tracer built on rocprofiler-sdk with the cache flushed before each call; 100 back-to-back calls in one graph replayed between CUDA events, no flush, in a process without and in one with GPU_FORCE_QUEUE_PROFILING=1; run again on a second GPU] one-element `zero_` 1.69 µs back to back, 3.93 µs with queue profiling forced, 4.29 µs on the tracer; `zero_` of 16/64/128/256 MiB fp32 4.11/10.09/17.91/33.35 µs back to back, tracer over back to back 1.430/1.089/1.024/1.001 (5.88/10.99/18.34/33.38 µs; the last no difference), forced over back to back 1.354/1.002/1.001/1.000 (5.58 µs at 16 MiB; the last three no difference) (`zero_` of 1 element to 256 MiB fp32) check: checks/pitfalls__profiled_timer_floor__00_symptom/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the three rulers of E6, run again on a second GPU] m = 8: back to back 1.715 vs 2.587 µs, baseline over FlyDSL 1.508 (1.505–1.510); queue profiling forced 4.027 vs 4.007 µs, 0.995, no difference; tracer 4.188 vs 4.848 µs, 1.157 (1.154–1.160); m = 112: back to back 2.108 vs 7.727 µs, 3.666; forced 4.011 vs 7.761 µs, 1.918; tracer 4.206 vs 9.800 µs, 2.330 (FlyDSL bf16 bmm against aiter's CK batched GEMM, SNR above 30 dB, N 128 × K 512, batch 12, m 8 and 112) check: checks/pitfalls__profiled_timer_floor__00_symptom/check_1.py
- E8 [2026-11, gfx950 (MI355X), torch 2.11.0, Triton 3.8.0, N=3, four rulers on the same kernels against 200 back-to-back calls in one CUDA graph replayed between CUDA events in a process with no profiler: Kineto kernel durations of one replay of a 40-call graph with GPU_FORCE_QUEUE_PROFILING=1; the back-to-back timing with GPU_FORCE_QUEUE_PROFILING=1; a kernel tracer built on rocprofiler-sdk over graph replays with the cache flushed before each call, and the same without the flush; run again on a second GPU] one-element `zero_` 1.576 µs back to back, 3.979 Kineto, 3.998 forced, 4.466 tracer with flush, 4.072 without; 256-workgroup spin 2.381 and 3.369 µs back to back read 4.239/4.249 Kineto, 4.291/4.297 forced, 4.584/4.596 with flush, 4.368/4.368 without; profiled over back to back, Kineto / forced / with flush / without: 4.410 µs 1.016 / 1.008 / 1.061 / 1.012; 5.352 µs 1.024 / 1.002 / 1.031 / 0.999; 6.341 µs 1.037 / 1.003 / 1.043 / 1.010; 7.278 µs 1.032 / 1.001 / 1.045 / 1.011; 9.695 µs 1.026 / 1.001 / 1.039 / 1.008; 21.602 µs 1.031 / 1.000 / 1.023 / 1.003 (22.116 µs with flush); gaps under 2% no difference; 1-workgroup spin 1.956 µs reads 4.456 µs with flush, 9.357 µs reads 9.567 µs, 1.022; control: the same arm twice on the tracer, 1.000 (Triton spin kernel, 256 or 1 workgroup × 256 lanes, 300–6000 dependent FMAs; one-element `zero_`) check: checks/pitfalls__profiled_timer_floor__04_scope/check_1.py
- E9 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=2 GPUs × 3 readings of a kernel tracer built on rocprofiler-sdk that gives a completion signal only to the timed kernels, the cache flushed before each call, against N=3 GPUs of back-to-back graph replay with CUDA events; N=3 GPUs of a copy of the tracer giving chosen packets a completion signal] one-workgroup empty kernel 1.76 µs back to back, 2.22–2.29 µs on the tracer; flush and kernel both signalled: the kernel reads 4.36 µs, starting at the flush's end time; only the kernel signalled: 2.12–2.24 µs
