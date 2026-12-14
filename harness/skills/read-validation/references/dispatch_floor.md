# AKLR's Dispatch Floor

The measurements behind § The dispatch floor of [ruler.md](ruler.md), on MI355X (gfx950). The floor of other
profiled timers is in `kernel-optimization-book/pitfalls/profiled_timer_floor.md`.

## Symptom

Under AKLR's timer a kernel reads about 2.2 µs or more whatever its work: a one-workgroup empty kernel reads
about 2.2 µs through `bench_cudagraph` (2.0–2.5 over its readings, bar one first reading of 1.69) against 1.76 µs back to back, so a kernel and a baseline that both run under
the floor read about the same *(field, E6)*. The floor rises with the grid: an empty kernel of 256 workgroups reads
2.44 µs behind the flush against 1.92 back to back, one of 4096 workgroups 3.24 against 2.56. A kernel that reads
no memory reads the larger of its grid's floor and its back-to-back time, within 0.25 µs, for kernels up to 36 µs
*(field, E8)*.

Before the tracer signalled only the timed kernels, the floor was 4.0–4.6 µs, on measurement profiles up to 18 and
under profile 19's first tracer (§ Root cause). A 1.7 µs bmm against a 2.6 µs baseline read 4.09 against 4.10 µs
in `aklr validate` and was demoted as `not_faster` *(field, E2)*. An empty kernel (a one-element `zero_`) read
4.19 µs on AKLR's graph timer and 1.70 µs replayed back to back in a graph without profiling *(field, E1)*. A
kernel several times longer than the floor was not held to it.

## Root cause

Up to measurement profile 18, AKLR read the kernel times of graph replays from Kineto, and its bench runner set
`GPU_FORCE_QUEUE_PROFILING=1` in every runner process (S1). The empty kernel's 4.19 µs came from that Kineto graph
timer, called in a process of its own outside the runner *(field, E1)*. The bmm's 4.09 against 4.10 µs came from
validate already switched to CUDA-event timing of back-to-back replays with the runner still forcing queue
profiling, which held it at 4.1–4.3 µs, one kernel per call *(field, E3)*; with the runner not forcing it, the same
bmm read 1.70 against 2.59 µs *(field, E2)*. The 4 µs was those rulers' reading, not a cost a deployment pays per
kernel.
Profile 19 reads kernel times from AKLR's own rocprofiler-sdk tracer, `aklr_kernel_tracer`, and no
longer forces queue profiling (`aklr/core/validation/validators/bench/_measure/_op_bench.py`, `aklr/core/utils/testing.py`), and short
kernels still sat at a floor under it: spin kernels of 1.8–3.5 µs back to back read 4.40–4.56 µs, from about 5.4 µs
up within 0.08 µs of their back-to-back time *(field, E4)*. The bmm against aiter's baseline read 1.13× where
back-to-back timing gives 1.50× *(field, E5)*. That tracer gave every packet a completion signal, the cache flush's
too, and a packet behind a signalled one completes no sooner than about 4 µs after it: the timed kernel behind a
signalled flush had its start stamped at the flush's end, and a kernel shorter than that slot read the slot, an empty
one about 2.1 µs more than its own time and a longer one less *(field, E7)*. Whether ROCr or
the GPU's firmware spends them was not established. rocprofiler-sdk's own kernel-dispatch tracing signals every
kernel packet too (S2), and torch's profiler turns it on (S3): inside `torch.profiler.profile` an empty kernel read
3.3–3.5 µs against 2.1 *(field, E10)*, less than the 4.3 µs of the earlier tracer; what makes up that reading was
not taken apart.

The tracer now signals only the timed kernels and reads their times with `hsa_amd_profiling_get_dispatch_time`.
What is left is 0.4–0.7 µs over back to back, by the grid. A one-workgroup empty kernel takes 1.67–1.76 µs back to
back, with its signal or with none in the graph, and reads 2.20–2.24 µs behind a 1 GiB read *(field, E8)*. About 0.2 µs of that is there
with no packet signalled (the tracer loaded): 1024 empty kernels replayed right behind a 1 GiB read took 0.18 µs
more each by CUDA events than behind a 16 MiB read, and the replay after that did not; by the tracer's readings the
step comes between a 24 and a 32 MiB read *(field, E9)*. The rest, and why the floor rises with the grid, was not separated from the flush's own end. A reading is not what
the kernel adds to a graph: an empty kernel reads 0.25–0.69 µs more than it adds, and three short kernels (two that
read no memory, one that reads 8 MiB) 0.06–0.34 µs less *(field, E11)*. For a kernel that moves more memory the two
differ by microseconds: an add over 8M floats reads 17.0 µs where the graph behind the flush grows by 23.1 µs a call
*(field, E14)*. That growth also holds whatever the call does to the flush after it, so it is not the kernel's time
either.

A kernel on a forked stream, or behind a join, reads more than in sequence: a 2.7 µs kernel read 3.9–4.0 µs on a
forked stream, and the kernel behind the join 8.5–8.8 against 8.0 µs. Under the earlier tracer the kernel behind the
join read more too (8.5–9.3 against 7.9–8.0 µs), and the forked one sat at that tracer's floor either way. Such a
kernel carries the runtime's own completion signal, which the tracer moves to a barrier behind the kernel when it
signals the kernel; whether the wait across streams or that barrier makes the difference was not separated. The
forked and joined call read 17.4–17.6 µs where a graph of such calls grows by 24–27 µs a call *(field, E12)*.

## How to detect

- Read `baseline.json` (forge_task) or a validate report: a baseline at 4–5 µs timed before the tracer signalled
  only the timed kernels (profile 18 or earlier, or profile 19's first tracer) may have been at that ruler's floor;
  one at 2.1–2.4 µs timed since may be at this one.
- Time an empty kernel through `bench_cudagraph` beside the baseline and the candidate: a side that reads about the
  same as the empty kernel is at the ruler's floor, and the candidate is the one a short kernel puts there first.
- Time the call outside AKLR, in a process without `GPU_FORCE_QUEUE_PROFILING`: replay it back to back in one CUDA
  graph, with CUDA events, the call count taken from a short graph rather than an eager call. If both sides drop
  well below AKLR's reading, the gap is the ruler's.

## Fix or workaround

- Before a campaign, time again every baseline stored at 4–5 µs under the earlier rulers: the candidate and the
  baseline in pairs, with an empty kernel as the floor reference, before deciding a Point has no headroom.
- Keep `torch.profiler` out of the process that times, and any other tool that turns rocprofiler-sdk's kernel
  dispatch tracing on (`rocprofv3` uses the same service; not measured here).
- Report an external-timer gain with that ruler, not as an AKLR speedup unless AKLR measured it.

## Scope

AKLR validate and CI from `AMD-AGI/AKLR@a29581b2d` (measurement profile 17) through profile 19, on
MI355X: kernels and baselines longer than about 5 µs are timed as before. With the tracer that signals only the
timed kernels, the floor is about 2.2 µs. What a deployment's graph pays per call is
the back-to-back time, not AKLR's reading. A Point that passed at the earlier floor can fail now: Triton add +
RMSNorm at hidden 6144 and 256 tokens went from 1.119, with the candidate read at the floor, to 0.94. No second
clock settles it: CUDA events give 0.88 behind the flush and 1.20 back to back, and behind the flush they also put
the hip kernel of the same op, which reads 1.06–1.10 from 256 tokens up, at 0.93–0.96 (at 128 tokens they put it at
1.04 in one run and 1.12 in another, against a reading of 1.16) *(field, E13)*.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=3, AKLR graph timer vs back-to-back graph replay with CUDA events] K3 top-k start kernel 4.27 vs 3.44 µs, aiter top-k 12.05 vs 10.54 µs, one-element `zero_` 4.19 vs 1.70 µs, at n_tokens=8
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=3, aklr validate] bmm_n128_k512 m=8: 4.09 vs 4.10 µs with the runner forcing queue profiling; 1.70 vs 2.59 µs, ratio lower bound 1.480, with the runner not forcing it
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=3, aklr validate with back-to-back timing, kernels of the timed graph from Kineto] one `bmm_n128_k512_tiled_0` per call, the readings still 4.1-4.3 µs
- E4 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=3 GPUs, per kernel 8 back-to-back and 80 profile-19 readings, main's `bench_cudagraph` (profile 19) against back-to-back graph replay with CUDA events in a process without queue profiling] a 256-workgroup spin kernel: 1.8–3.5 µs back to back read 4.40–4.56 µs; from about 5.4 µs back to back up to 21.6 µs, within 0.08 µs
- E5 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, FlyDSL 0.3.2, aiter dbd8bf5, N=3 processes × 5 readings, main's `bench_cudagraph` (profile 19) against back-to-back graph replay with CUDA events in a clean process] bmm_n128_k512 at batch 12, m = 8: candidate 1.76 → 4.30 µs, aiter CK baseline 2.64 → 4.85 µs, ratio 1.50 → 1.13; empty kernel 1.61 → 4.42 µs
- E6 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=2 GPUs × 3 readings of `bench_cudagraph` with the tracer signalling only the timed kernels, against N=3 GPUs of back-to-back graph replay with CUDA events] empty kernel 1.76 → 2.22–2.29 µs (all its readings at 2, 20 and 400 ms budgets: 2.18–2.46); a 256-workgroup spin kernel 2.57 → 2.62, 3.23 → 3.28, 8.32–8.44 → 8.42 µs; 4096 workgroups 5.26 → 5.41 µs; a one-workgroup spin kernel behind a 1 GiB flush, a 16 MiB read and back to back: 2.48, 2.36–2.48, 2.44 µs
- E7 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=3 GPUs, a copy of the tracer giving chosen packets a completion signal, times from `hsa_amd_profiling_get_dispatch_time`] flush and kernel both signalled: the kernel reads 4.36 µs, starting at the flush's end time; only the kernel signalled: 2.12–2.24 µs; between two signalled empty kernels the slot from one packet's end to the next one's is 3.9–4.0 µs, and that slot is longer than the kernel's own reading by 2.12 µs (an empty kernel, an 8 MiB read), 1.72 (256 workgroups × 100 iterations), 1.44 (one workgroup × 130), 1.08 (256 × 160), and by nothing at 4096 workgroups × 20, which reads 5.0 µs
- E8 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=3 GPUs, medians; a spin kernel replayed 1024 times back to back, read with 1 kernel in 16 signalled and by CUDA events over 512 more kernels with no packet signalled, and the same kernel as the only signalled one behind a 1 GiB read, 128 times] one workgroup, 0–60 iterations: 1.72–1.76, 1.67–1.72 and 2.20–2.24 µs; 80 iterations 1.84, 1.83, 2.20; 100 iterations 2.14, 2.13, 2.20; 130 iterations 2.44, 2.44, 2.48; 300 iterations 4.44, 4.42, 4.40. 256 workgroups: 0 iterations 1.92, 1.85, 2.44; 60 iterations 2.12, 2.11, 2.32; 160 iterations 3.24, 3.23, 3.32; 300 iterations 4.88, 4.89, 4.96. 4096 workgroups: 0 iterations 2.56, 2.56, 3.24; 5 iterations 2.72, 2.71, 3.28; 10 iterations 3.48, 3.47, 3.72; 20 iterations 5.28, 5.26, 5.40; 200 iterations 35.56, 35.61, 35.36; 300 iterations 52.76, 52.81, 52.28
- E9 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=3 GPUs, medians of 7 rounds; a graph of 1024 empty kernels replayed 4 times behind one replay of a read, per kernel by CUDA events with no packet signalled, and in other rounds read with 1 kernel in 64 signalled] behind a 1 GiB read the first replay took 1.85–1.96 µs by events and read 1.94–2.04, the next three 1.67–1.78 and 1.72–1.84; behind a 16 MiB read all four took 1.67–1.78 and read 1.72–1.84. In one graph, the only signalled kernel behind a read or a write: 1.76–1.84 behind 16 and 24 MiB, 2.00–2.32 behind 32 MiB to 1 GiB
- E10 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, rocprofiler-sdk 1.3.5, N=3 processes on 3 GPUs × 3 readings of `bench_cudagraph`, a one-workgroup empty kernel] 2.02–2.23 µs before, 3.34–3.50 inside `torch.profiler.profile` with CPU and CUDA activities, 2.11–2.22 after; an earlier round's first reading before was 1.69
- E11 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=3 GPUs, medians; 128 × [head, kernel] in one graph: the kernel's reading with only the kernels signalled, against the graph's time by CUDA events per cycle with no packet signalled less that of 128 × [head]; heads a 1 GiB read, a 16 MiB read, a 155 µs spin kernel and an empty kernel of 65536 workgroups] an empty kernel read 1.80–2.24 µs and added 1.45–1.59; a one-workgroup spin kernel read 2.44–2.48 and added 2.57–2.74, a 256-workgroup one 2.24–2.60 and 2.53–2.89, an 8 MiB read 1.92–3.18 and 1.98–3.37
- E12 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=2 processes on 2 GPUs × 3 readings of `bench_cudagraph`, per kernel the median over 16 calls of the tracer's records; one-workgroup spin kernels of 130, 300 and 600 iterations in one call, in sequence, and the first two on two streams forked from the caller's with the third behind their join; the same with the tracer that signalled every packet, on 2 other GPUs] in sequence 15.03–15.06 µs a call, per kernel 2.67–2.68, 4.48, 7.95–8.00; forked and joined 17.35–17.57 a call, per kernel 3.92–4.00, 4.55, 8.51–8.78; with the tracer that signalled every packet 16.02–16.50 and 17.48–18.95 a call, per kernel 4.12–4.21, 4.24–4.32, 7.92–7.96 and 3.97–4.08, 4.49–5.13, 8.46–9.34. By CUDA events with no packet signalled, back to back, in the four processes: the sequence adds 15.14–15.22 µs a call to a graph, the fork and join 24.35–27.10
- E13 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, aiter 285579b6, N=3 trials in one `aklr validate`, each side's `bench_cudagraph` reading beside CUDA-event timing of the same call with no packet signalled: 512 against 256 calls back to back, and 32 × [flush, call] against 32 × [flush]; one kernel a call on both sides] Triton add + RMSNorm at hidden 6144, 256 tokens: candidate 4.14–4.21 µs read, 6.73–6.82 behind the flush by events, 2.35–2.40 back to back; aiter baseline 3.90–3.92, 5.71–5.98, 2.79–2.88; baseline over candidate (of the trials' medians) 0.94, 0.88, 1.20. 128 tokens: 3.21–3.33, 5.07–5.29, 2.20–2.21 against 3.38–3.42, 5.53–5.71, 2.32–2.34; 1.05, 1.10, 1.06. The hip kernel of the op at 128, 256, 512, 2048, 4096 and 8192 tokens: 1.16, 1.10, 1.07, 1.07, 1.06, 1.06 read; 1.04, 0.93, 0.96, 0.96, 0.96, 0.96 behind the flush by events; 1.19, 1.19, 1.42, 1.14, 1.07, 1.07 back to back; at 8192 tokens candidate 57.1–57.4 read, 74.5–75.2 by events behind the flush, 56.5–56.7 back to back, baseline 60.6–60.9, 71.6–72.0, 59.9–60.4. Under 128 tokens the events behind the flush scatter between trials (0.59–1.36; 0.27–1.52 in the run before, where hip at 128 tokens gave 1.12 behind the flush and Triton at 128 tokens 1.04). With the tracer that signalled every packet the Triton candidate read 4.25–4.30 from 4 to 256 tokens and the baseline 4.39–4.76: 1.119 at 256 tokens
- E14 [2026-12, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, Triton 3.8.0, N=3 GPUs, medians; `bench_cudagraph` with the tracer signalling only the timed kernels, against CUDA events with no packet signalled: one more call back to back, and what 128 × [1 GiB read, call] and a last read take over 129 reads, per call] an add over 8M floats (32 MB written): 17.02 µs read, 14.63 back to back, 23.08 behind the read by events; a 64 MiB read: 11.48, 10.42, 11.25; an 8 MiB read: 3.14, 1.90, 4.06; a 256-workgroup spin kernel of 600 iterations: 8.37, 8.34, 8.50
- S1 AMD-AGI/AKLR@a29581b2d:aklr/core/validation/stages/_bench/_execution/_runner.py:475 `GPU_FORCE_QUEUE_PROFILING="1"`
- S2 ROCm/rocm-systems@467986c0d:projects/rocprofiler-sdk/source/lib/rocprofiler-sdk/hsa/queue.cpp:813 "create our own signal that we can get a callback on. if there is an original completion signal we will create a barrier packet"
- S3 pytorch/kineto@ae1f4eb2d:libkineto/src/RocprofLogger.cpp:427 `rocprofiler_configure_buffer_tracing_service(globalContext.context, ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH, ...)`
