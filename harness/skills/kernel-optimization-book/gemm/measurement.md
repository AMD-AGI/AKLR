---
title: "GEMM — measuring a change so the number means something"
kind: method
lever: gemm_measurement
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, bf16, mxfp4, mxfp8]
regimes: [kernel-A/B, autotune, tuning run]
flydsl: 0.3.2
basis: "measured N=3 (the statements of §3–§7 and §9 that cite E11, E12, E15, E18, E22, E23, E30, E32, E35, E39, E40 and E44–E54: kernel time on the per-kernel CUDA-graph timer with the cache flushed, event pairs over back-to-back calls or graph replays, or in-kernel clocks, on FlyDSL 0.5.0, every check an evidence line names run again on a second GPU); §1, §2, §8, the first bullets of §3 and the other marked statements of §6 rest on field records, each with its N under Evidence; the definitions of §1 are read from the timer's code; the Unverified records are field records"
sources:
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/biased_topk_eager_host_time.md
  - cases/fused_moe_shuffled_16x16_few_tokens.md
  - cases/mla_causal_bf16_fixed_rows.md
---

# Measuring a GEMM change

> The effects worth chasing on a tuned GEMM are 0.3–3%; the apparatus moves by that much on its own.
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end.
> Use them for direction and order of magnitude, not as targets.

## Route here when
- Comparing two builds, configs or kernels; deciding whether a delta is real.
- Writing a probe, a micro-ruler or an autotune race.
- Closing a series of changes: which of them actually paid.

## 1. Pick the ruler for the effect size

| Ruler | What it cancels | Use for |
|---|---|---|
| **One process, two module instances, arms interleaved per rep** (load the frozen base file and the candidate file as two modules; median of 6–8 groups) | drift, clocks, allocator state — both arms see them | effects of 0.1–2% that live in the loaded file. *(field, E1, E2)* A-vs-A read −0.009% (geomean) here with the machine idle (−0.098% with neighbours on it), while the same code read 0.61% apart over five runs of the one-process-per-arm scorer |
| **One process per arm, full score, A B (A B A B)** | nothing within the run; relies on per-arm warmup | changes outside the loaded file (toolchain, other modules, env), final confirmation |
| Isolated single-op loop | nothing about the surrounding workload | ranking arms of equal occupancy and equal cache behaviour only |

- The in-process ruler only works when every change lives in the file you load twice: both instances
  share the rest of the package. Prove the arms are two binaries (different ISA hash or kernel name)
  before reading the result.
- Cross-process comparisons of effects under ~3% are unreliable: *(field, E3, E4)* the same comparison read
  +1.66% in one pair of processes and −2.2% in another; a bit-identical control cell of a grouped GEMM
  drifted 2.6% in an hour. Bracket each candidate with a fresh baseline (A B A) instead of reusing one from
  earlier.

**Rulers the evidence lines name.** In `gemm/`, `moe/`, `attention/`, `flydsl/`, `hip/`, `patterns/` and
`pitfalls/` these four names mean the same thing wherever they appear. Any other ruler is described in its line.

- **Per-kernel CUDA-graph timer.** The call is captured in one CUDA graph as many times as fill 20 ms (`rep=20` in
  a line), each copy behind a 1 GiB read that empties L2 and the MALL, and the graph is replayed under a kernel
  profiler. A call's time is the sum of the device durations of its kernels, read from the profiler's trace: the
  flush, host time and the gaps between kernels are not in it. A reading is the median over the captured calls of
  each call's kernel time, averaged over 10 replays of the graph.
  The measurements of 2026-10 read the durations through Kineto with `GPU_FORCE_QUEUE_PROFILING` forced; those of
  2026-11 through Kineto or through a kernel tracer built on rocprofiler-sdk, which does not force it, and a line
  says "(Kineto)" or "(rocprofiler-sdk tracer)" where its record tells which. Through either, a kernel reads at
  least about 4 µs (`../pitfalls/profiled_timer_floor.md`, which calls it the profiled timer): a call of n kernels
  reads at least n floors, and two kernels shorter than the floor read alike.
- **Lower-bound speedup.** Per size, the kernel and its baseline each give one reading of the per-kernel
  CUDA-graph timer per round, on the same inputs, in a random order, after one warm-up round that is discarded. The
  speedup is the one-sided Student-t lower bound of the mean of log(baseline time / kernel time) over the rounds,
  each round's log ratio clamped at ±ln 2, at 97.5% per look (a 5% error split over two looks, at 16 and at 32
  rounds) unless the line gives another count. It is a bound, not a mean: spread between the rounds lowers it.
- **Bench harness** of a tuning run. It times one build per invocation: per size, warm-up calls and then the
  median of several readings of the per-kernel CUDA-graph timer (3 and 20 where a line says "warmup 3, 20
  iterations"), and the sum of those medians over the run's sizes. Two builds are two invocations unless the line
  says they were interleaved in one process.
- **Ablation ladder.** One row per change a tuning run kept: the kernel with the change timed in pairs against the
  kernel just before it, through the bench harness, 3 pairs unless the line gives another count. A row is the gain
  at a size or its mean over the run's sizes, with one-sided 95% bounds where the line gives them. "Recorded" marks
  a row taken from the paired timing at the keep decision, "remeasured" one timed again after the run.

## 2. Arm order

- **One process per arm (whole-score or kernel A/B): `A B`, or `A B A B` for more confidence. No
  palindromes** (`A B B A`): with the same four runs, `A B A B` read as two brackets, each middle run against the
  mean of its neighbours (`A B A`, `B A B`), cancels a steady drift between processes as well, and each arm's own
  warmup and median do not absorb that drift (§1). The mean of the A runs against the mean of the B runs leaves B
  one slot of it.
- **One process, two module instances interleaved per rep (§1): `A B B A` within each rep.** The
  palindrome cancels a linear drift inside the rep; take the median of the per-rep ratios
  (`autotune.md` §2).
- **One process, three or more arms: shuffle the arm order randomly every rep.** On a power-capped card
  the slot an arm runs in changes its clock: *(field, E5)* on a grouped GEMM the last slot read +1.3% on one cell
  in three independent processes (−0.24% to +1.39% on the other cells); reversing the order moved the "gain"
  onto the unmodified arm. With three or more arms a fixed order — a palindrome or a cyclic rotation — pins
  that term to arm order instead of cancelling it, because it keeps who-follows-whom. Never park the candidate
  last by habit, and discard the first pass.
  - Shuffling (on a grouped GEMM's bench the A-vs-A pair read +2.2% / −1.9% with stable signs until the order was
    shuffled *(field, E6)*) removes it.
- **Add an inert arm** — the candidate switch compiled to the baseline's exact configuration — and report
  every gain as "candidate minus inert". *(field, E8)* On a grouped GEMM, an identical pair read +1.11% in the
  same batch where a candidate read +0.78%: the real effect was −0.33%.

## 3. Warmup, clocks and load

- **Warm up with real-shape load and check that a second pass matches the first.** *(field, E9)* In one FlyDSL
  MXFP4 run the same config climbed from 3984 to 4910 TF/s while each reading looked stable (0.26% spread); the
  cause was not isolated. A minute-long warm-up is not a general requirement: after 5 minutes idle, with the process
  holding its context, hipBLASLt MXFP4 and FP8 GEMMs ran within 1.6% of their steady rate from the first batch
  *(field, E42)*. Only the first ~20 ms of load after a pause read low (up to 10%; 15% at process start): discard
  those reads.
- **On a power-capped kernel the first arm of a batch runs slow** while the clock policy settles
  (on an attention kernel 0.9–1.7% slower at 3–4% lower sclk *(field, E10)*). Burn a throwaway arm first, or
  use the end-of-batch baseline.
- **Record sclk per arm from inside the kernel**: `s_memtime` against `s_memrealtime` (100 MHz), per workgroup.
  `rocm-smi --showclocks` read 0.1 s after a 200 ms batch matched that clock on kernels at the top DPM level: a
  full-card VALU loop and a full-card bf16 MFMA loop of 10 ms dispatches both ran at 2386 MHz in-kernel, and
  `rocm-smi` read 2398 and 2394 MHz (1.006× and 1.004×) *(field, E44)*. An under-filled MFMA dispatch (32
  workgroups on 256 CUs) ran at 2387 MHz alone and 2427 MHz with an 8192³ bf16 GEMM before each dispatch
  *(field, E12)*. Whether `rocm-smi` still matches on a power-capped kernel was not measured, so read the clock in
  the kernel there. Two arms at different clocks are two machines, not two kernels.
- **Check for another tenant before timing, and do not take a tight cell as proof that the card was yours.** With a
  second process running bf16 4096³ GEMMs ~90% of the time, a FlyDSL bf16 GEMM N 1280 × K 7168 read 5.9× slow at
  m=16 (7.47 against 71.9 µs; readings scattered 9.7× max/min against 1.02× alone), 2.5× at m=2732 (54.2 against
  133.1 µs) and 1.45× at m=16384 (205 against 300 µs), where the readings stayed within 1.7% of each other
  *(field, E11)*. `rocm-smi --showuse` read 34–40% with nothing running seconds after a background load stopped:
  it is a trailing average, not a yes/no test, and `--showpids` inside a container can list the host's other
  processes. Compare each cell with a known reading of the same build, discard contaminated readings, do not
  average them, and keep a same-binary control in every batch.
- **An isolated loop gave an under-filled kernel no clock advantage, and a CU-fill lever kept its sign in a mix.**
  The 32-workgroup MFMA probe above ran at the clock of a full-card one alone (2387 against 2381 MHz); right after an
  8192³ bf16 GEMM its clock period was within 1.4% of the isolated one (no difference), and its dispatch read 2.1%
  faster, a gap this small that can differ by GPU *(field, E12)*. A split-K 8 (batched GEMM over K slices plus a
  sum) lost to hipBLASLt's own choice alone and right after an 8192³ GEMM at every shape tested: m 128, n 1280,
  k 32768 1.112× alone and 1.140× after; m 256, n 4096, k 16384 1.056× and 1.090×; m 2048, n 4096, k 8192 1.369× and
  1.347× *(field, E45)*. The neighbour moved the ratio by 2.2–3.4 points, never across 1. Measure a CU-fill lever
  in the place it will run all the same, and say which place a number comes from.
- **A lever that deletes bytes keeps its sign between an isolated loop and the step, but not its size, in either
  direction.** Deleting the second global read per row of a row-wise fp8 e4m3 cast (Triton, bf16 input, 8192
  columns) saved 1.44 µs alone and 1.58 µs inside producer → cast → 4096³ bf16 GEMM → consumer at 1024 rows (16 MiB
  of input, 1.085×), 9.49 against 8.64 µs at 8192 rows (128 MiB, 0.91×) and 35.05 against 25.83 µs at 32768 rows
  (512 MiB, 0.73×) *(field, E35)*. The isolated saving is no bound on the one in the step: re-measure the lever
  there.

## 4. Noise floors and null controls

- **The floor belongs to a ruler and a cell, and it moves between processes.** Measure it in every batch with a
  same-binary arm read in the same paired rounds as the candidate, at the cell itself; never estimate it from two
  reads. On an FP8 GEMM N 6288 × K 7168 at m 8–8192 the same binary under two labels read 0.01–0.33% apart, every
  cell a tie in every process, and the 95% half-width of the paired ratio was 0.04% (m=240) to 0.22% (m=64),
  0.19–0.46% at m=64 across processes. The first two reads of one arm spread 0.12–0.59% where 16 reads spread
  0.24–1.17%: two reads understate the spread 2–5× *(field, E15)*.
- **Do not compare readings taken in different batches, and do not correct them with untouched cells.** On the
  same GEMM, the same binary read again in a later batch of the same process, on fresh tensors, moved 3.3% at m=64
  in every run (a gap this small can differ by GPU), was within the run-to-run spread at m=8 (the two GPUs
  disagreed), and moved under 2% at m 240–8192. The geomean of the six cells moved +0.43 to +1.54% between batches,
  but in no batch did all six move the same way, and subtracting the other five cells' geomean made a cell's error
  larger, not smaller (mean |movement| 1.17–1.26% raw, 1.38–1.41% net). The shortest cells (m 8 and 64, 9–13 µs)
  moved most and are the worst drift references. A same-binary pair read in the same rounds differed by
  0.03% *(field, E46)*: read the candidate and its reference there.
- **Report per cell, not only the geometric mean.** Over those six cells the same binary read in another batch moved
  0.43–1.54% in geomean while m=64 moved 3.3%; between two labels in one batch the geomean stayed within 0.05%
  while one cell read up to 0.33% *(field, E18)*. A bench's geomean bounds no cell: read each cell's paired bound.

## 5. Statistics

- Compare means with their standard error (Welch t, non-overlap of the arm distributions), not with
  the range or the per-read spread; the range grows as you add reads.
- **An exact permutation test has a floor set by the number of reads alone.** Unpaired n against n, one-sided,
  p ≥ 1/C(2n, n): 2 vs 2 0.167, 3 vs 3 0.05, 4 vs 4 0.014; two-sided the floors double (0.333, 0.100, 0.029). A
  paired sign-flip test over n rounds has p ≥ 2⁻ⁿ (0.25, 0.125, 0.0625 at 2, 3, 4 rounds), higher than the unpaired
  floor at the same n *(field, E47)*. Hitting the floor is the best that design can say, not a refutation.
- A large t does not fix a systematic bias in the apparatus (§6).
- **Pair the arms by round and judge the paired ratio; the min of N is no steadier than the median.** On the
  per-kernel CUDA-graph timer, which already averages each call over replays, the min of 16 readings spread as much
  over three processes as the median did: 0.34% against 0.38% on a 2.9 ms hipBLASLt bf16 GEMM (m 8192, n = k =
  16384), 0.18% against 0.17% at 96 µs (m 2048, n 4096, k 7168), 0.18% against 0.08% at 7.8 µs (m 64, n 1024,
  k 7168); the paired ratio of an arm with a planted 1% delay read 1.009–1.010 *(field, E48)*. Pairing cancels drift
  that both arms see, not a difference in where each arm's tensors sit (§6). No two-mode cell was found across
  processes or graph captures (next bullet); on a fused MoE at 893 tokens a second allocation of the same values
  was within the run-to-run spread of the first (the two GPUs disagreed) *(field, E32)*.
- **Read each arm on several graph captures and on more than one allocation of its inputs.** On aiter's FlyDSL
  two-stage fused MoE (fp8 activations × MXFP4 weights, 896 experts, top 16, model dim 3584, inter dim 384) no
  captured graph was a mode of its own: over 32 captures per run the slowest read 1.002–1.013× the fastest at
  893, 2732, 9397 and 16384 tokens (339, 596, 1314 and 2065 µs), none 5% above it. A second allocation of identical
  inputs read within 2% at 2732–16384 tokens *(field, E32)*. If the readings of one arm split, report both modes and
  what sets them; do not average them.
- **A win count separates a change from placement only from 2% up.** Planted delays on a 2.9 ms hipBLASLt bf16 GEMM
  (m 8192, n = k = 16384), 16 paired rounds in each of three processes: a 2.8% delay won 9 of 9 and 11 of 11
  rounds in every process, a gap this small that can differ by GPU. Delays of 0.3% and 0.9% are under the 2% line
  at which this book names a winner, and at 0.3% the count (7–8 of 9, 8–10 of 11) was what the same code on a second
  allocation reached against itself (up to 7 of 9 and 9 of 11, on a 7.8 µs GEMM) *(field, E30)*. A delay kernel costs ~4.3 µs
  at its smallest, so plant gaps under 1% on a base of milliseconds. Measure a same-code count at your kernel first.

## 6. Apparatus traps

- **Operands made outside the real path change GEMM time.** *(field, E20)* All-zero operands ran 155 µs
  against 205 µs on real data, same build and shape. Values alone can make a gap that size on a power-capped card:
  on hipBLASLt 4096×4096×32768 GEMMs, zeros or a constant in place of randn cut time 28% in fp8 and 14% in bf16 as
  board power fell below the cap and sclk rose, while five allocation histories moved the bf16 GEMM by at most
  0.5% *(field, E37)*. Time on tensors from the real path; SNR-gate every probe.
- **Give every arm of a comparison the same output buffers, pre-warmed.** Separately allocated, pre-warmed outputs
  moved aiter's Triton MXFP8 quantizer (64 × 64 blocks) by 2.5–4.5% at 8192 × 4096 (three of five offsets) and by
  3.0% at 16384 × 14336 (one of five), gaps this small that can differ by GPU: time them at your own shape. At
  16384 × 7168 no offset moved it by 2%; at one offset there and two at 16384 × 14336 the two GPUs disagreed, so
  the arms were within the run-to-run spread. No
  offset moved a hand-written HIP MXFP8 quantizer (1792 and 16384 rows × 7168) or PyTorch's bf16 → fp8 `copy_`
  by 2% *(field, E49)*. Per-arm allocation in a tuning sweep can hand the win to a placement.
- **Input placement moves a GEMM too.** *(field, E33)* Where B was allocated alone moved one bf16 GEMM binary from 91
  to 102 µs and reversed a K-chunk ranking whose two settings were within 2% of each other. With byte-identical
  copies of B at different offsets, Triton bf16 GEMMs moved by up to 8% and hipBLASLt by under 2%, while Triton
  configurations 6% or more apart kept their order *(field, E38)*. Rank address-sensitive settings on the mean
  over several allocation offsets (`small_m.md` §1).
- **Do not trust an arm's first read.** On a FlyDSL bf16 GEMM (m 512, n 6144, k 16384) the first single-call
  event-pair read after the build was 43–73% above the median of the next 15 calls (115 µs), with no IR dump, and
  the first per-kernel CUDA-graph timer reading of the process was 4.5–6.0% above the next five *(field, E22)*.
  Throw away at least one full reading per arm, and take several repetitions per reading.
- **Keep the host out of the GPU window.** An event pair and a `synchronize` per call read 1.38× and 1.39× the
  time of 50 calls in one event pair for hipBLASLt GEMMs of 12.9 µs (256 × 256 × 1024) and 34.3 µs
  (1024 × 4096 × 4096), no difference at 341 µs (4096 × 8192 × 8192). Timing R calls in one event pair keeps the
  host out only while its time per call is under the GPU's: with 300 µs of Python per call, 50 calls read 313 µs per
  call for the 5.2 µs GEMM and 314 µs for the 39 µs one *(field, E23)*. A wrapper that does host work per call
  (rebuilding a launch) is fixed or captured in a CUDA graph before it is timed. If time is flat across sizes, you
  are measuring the host, a launch floor or the per-kernel CUDA-graph timer's floor: that timer read 4.35 µs for
  one-wave spin kernels of 0 and 2 µs and 9.03 µs for an 8 µs one *(field, E50)*, so kernels under ~4.5 µs read
  alike on it (§1; `../pitfalls/profiled_timer_floor.md`).
- **One call per CUDA/HIP graph replay reads a launch floor for a kernel shorter than it**: 4.87–4.89 µs per call for
  one-wave spin kernels of 0–2 µs, against 1.71–2.85 µs in a 100-call graph; from 4 µs up the one-call graph added
  1.16 µs (4 and 8 µs kernels) to 1.42 µs (32 and 64 µs), 1.245× at 4 µs and 1.022× at 64 µs *(field, E39)*. Put many
  calls in one graph. Read `torch.cuda.current_stream()` inside the captured closure, or pass it as
  `torch.cuda.graph(g, stream=...)` and launch on it: kernels launched on a stream read before capture, the default
  or a side stream, ran during capture (20 of 20) and the graph replayed none of them, with only torch's
  empty-graph warning *(field, E40)*.
- Give every arm an identity fingerprint — config, grid, kernel name, error signature, opcode counts —
  plus one arm that must lose (e.g. an injected `s_sleep`). Arms silently collapsing into one binary, or a graph
  that replays nothing, is a recurring way a probe lies; a device-side counter kernel shows what a graph ran.

In FlyDSL: `../flydsl/gemm.md` § measurement §6.

## 7. The operating point and the denominator

- **Benchmark the deployment's per-call shape:** M per call (not per step) and the contraction
  padding. Check the launched grid against a trace.
- **Each arm at its own best configuration, swept at every shape compared.** A configuration pinned for both arms
  can reverse the winner or hide a gap. A FlyDSL bf16 GEMM whose waves split K and fold FP32 partials, 2 against 4
  K-split waves per workgroup, output tiles 4, 8 or 16 columns wide (m 8–128, n 1024–4096, k 2048–7168): the best
  width was the same for both structures at each shape, but pinned at another shape's best or at a poor width it
  hid a 22.5% gap (m 8, n 1024, k 7168: 4 waves faster at 4 columns, no difference pinned at 16) and made 15.0% of a
  tie (m 32, n 4096, k 2048: no difference at 16 columns, 2 waves faster pinned at 4); at m 32, n 4096, k 7168
  (2 waves 4.9% faster at 16, 4 waves 4.9% faster pinned at 8) and m 128, n 1024, k 7168 (4 waves 7.4% faster at 16,
  2 waves 4.8% faster pinned at 4) it reversed winners by gaps small enough to differ by GPU *(field, E51)*.
  Which structure wins moves with the shape: 4 waves were faster at n 1024, m 8–128 (22.5%, 5.6% and 7.4% at m 8,
  32 and 128); at n 4096 and m 32, where 16-column tiles already give 256 workgroups for 256 CUs, 2 waves were
  4.9% faster at k 7168 and no different at k 2048. The wrong width cost up to 2.3× (m 128: 25.6–26.8 µs at 4 columns,
  11.5–12.5 µs at 16).
- **A library baseline can run untuned at your shape.** aiter's bf16 GEMM had no tuned configuration for
  M 32 × N 4096 × K 7168 and fell back to its default solution, which at 17.6 µs was still faster than the best
  split-K-waves arm (19.9 µs); at M 8 × N 1024 × K 7168 the 4-wave arm beat aiter's GEMM, 5.71 against 6.00 µs
  *(field, E51)*. Check which path the baseline took at each shape before calling it the baseline.
- **Aggregate with weights of the right dimension.** Time-share weights take an arithmetic mean of
  times; harmonic means are for FLOP-weighted rates. *(field, E26)* A harmonic mean over time-share weights
  reported +8.0% for a true +6.9%.
- **Use measured ceilings with the same read/write ratio as the kernel, never the datasheet or your own fastest
  kernel.** 2 GiB streams, well past the 256 MiB MALL, moved 7.09 TB/s write-only (fill), 5.56 TB/s read-only
  (`torch.sum` to fp32, a lower bound on the read ceiling) and 5.15 TB/s as a copy (read and write counted), against
  8 TB/s on the datasheet *(field, E52)*. A GEMM that streams its weights is read-dominated: measure a read stream
  at the kernel's byte count.
- Report TF/s and bytes moved with the per-dtype formulas in FlyDSL's guide, including MX scale bytes
  (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §8.1–§8.2)). gfx950's vendor theoretical dense peaks at MI355X clocks
  are 2.5 PFLOP/s bf16/fp16, 5 PFLOP/s fp8 and 10 PFLOP/s MXFP4/MXFP6, with 8 TB/s
  HBM.

## 8. Autotune races

A per-shape race is a measurement too, with its own noise and order bias. How to build one that cannot
regress is in `autotune.md`.

## 9. Closing a series of changes

- **Price every component per cell, on the whole table.** On a FlyDSL bf16 GEMM N 3072 × K 1024 (one four-wave tile
  per workgroup over the whole K, tile counts a whole number of 256-CU rounds), starting each XCD's K walk at a
  different point was worth 18.5% at m 512, 13.9% at m 1024 and 6.2% at m 2048 and made no difference at m
  4096–16384; issuing the epilogue's stores under the last half K step's MFMAs made no difference at m 512–8192 and
  was worth 3.0% at m 16384, a gain this small that can differ by GPU *(field, E53)*. Credited from one shape, either
  would have been misread elsewhere. Keep a change only if, cell by cell, its price clears the BASE-to-BASE floor
  (on that GEMM the same build against itself read 0.9998–1.0002 in one process) and no cell reverses its sign.
- **Two components that do not use each other add up.** With both off, the price was the sum of the two one-off
  prices within −1.05 to +0.11% at every m from 512 to 16384 *(field, E53)*, so the all-off arm said nothing the
  one-off arms had not. Expect an interaction where one component enables or uses the other.
- **The best score banked across many attempts is the maximum of a noise distribution; re-measure it** against the
  incumbent in one paired call. Six identical attempts of the GEMM above (13.65 µs at m 2048), paired in one process,
  banked a best of +0.05 to +0.07% over the same code, and re-measured it read −0.01 to +0.06%: no difference
  either way *(field, E54)*. Scores banked from separate processes carry each process's offset.
- Equivalence by ISA hash only after confirming the same tree gives a stable hash (in-process
  autotuning can change the ISA); never drop outliers or let sample counts differ between arms.

## Related
`attribution.md` (pricing a change before and after) · `correctness.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §3, on quantization (cast) kernels: **cache, residency, swizzle and placement levers can fail to transfer from
  isolated back-to-back loops.** *(field, E13, E14)* A write-placement change read +0.4…6.5% isolated on 10 of 11
  casts (no gain on the eleventh) and −0.45% on the scored bench; an `nt` hint read −2.1% isolated and was worth
  +2.4% inside the step.
- §3, from rocprofv3 counters on a full-card HIP VALU kernel running at 2082 MHz: `GRBM_GUI_ACTIVE / 8 XCDs /
  duration` read 4–7% above the in-kernel clock on dispatches of 0.17–20 ms but 1.6× it at 15 µs, a profiled run
  clocked up to 9% higher than an unprofiled one, and `rocm-smi` 0.1 s after a batch read 5–35% above the in-kernel
  clock *(field, E34)*.
- §6, on an MXFP4 dense GEMM bench: **swapping arms by copying files biases ~0.4%.** *(field, E19)* An arm whose file
  was never imported read +0.39%: a different file size meant a different idle time before the run, so a different
  temperature. Equalize the gap (sleep ~20 s after each swap) or let a compile separate the arms.
- §7, on MXFP4 dense GEMMs: **re-measure the competitor column yourself**, with its own calling convention, and
  confirm it took its fast path; *(field, E25)* re-measured in two runs, the competitor reached only 0.966–0.990 of
  its own frozen column (1.0–3.4% below it), which turned a 10/12 result into 12/12.
- §9, on an MXFP4 dense backward GEMM: **ablate every component on the full table, including an all-off arm**:
  BASE → each one off → all off → BASE again. *(field, E27)* Removing two tile pickers one at a time cost 1.31% and
  0.32% (1.6% summed); removing both while keeping the machinery they enabled lost 3.0%, more than reverting the
  whole change (2.1%): the machinery was net negative without its lever.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. Kernels are the FlyDSL GEMM, grouped GEMM, quantization and attention kernels of the tuning runs named on each
line; "grouped GEMM", "quantization kernel" and "attention kernel"
in a sentence mark the numbers this page states for another kind of kernel. E34, E37, E38 and E42 were measured on the
non-FlyDSL kernels each line names (hand-written HIP kernels, hipBLASLt, Triton and a PyTorch cast); a line that says
"run again on a second GPU" names its kernels, its language and its test case.

- E1 [2026-09, gfx950, FlyDSL ?, N=?, paired in-process ruler (one process, the frozen base and the candidate loaded as two module instances)] A-vs-A (the same code in both arms) read −0.009% on the geomean with the machine idle; with neighbours on the machine −0.098% (MXFP4 dense GEMM, 12 Llama training shapes; unverified)
- E2 [2026-09, gfx950, FlyDSL ?, N=5, one process per arm, scored bench (12-row geomean against frozen reference values)] five reads of the same code spread 0.61% (MXFP4 dense GEMM, 12 Llama training shapes)
- E3 [2026-07, gfx950, FlyDSL ?, N=2, one process per arm, ruler not recorded] the same comparison read +1.66% in one pair of processes and −2.2% in another (kernel and shapes not recorded; the run behind it is not recorded)
- E4 [2026-09, gfx950, FlyDSL 0.2.4, N=8, scored bench, every arm a fresh session with the runtime cache cleared] a control cell with zero opcode differences read 98.74 → 101.33 gm within an hour (+2.6%), while A-vs-A inside one session was ±0.5% (gpt-oss-20b MoE FC1 forward, grouped MXFP4 GEMM with fused GLU and quantization epilogue `grouped_gemm_fp4_glu_impl`)
- E5 [2026-09, gfx950, FlyDSL 0.2.2, N=3, one process, three arms in a fixed palindromic order every rep, 6 warmup and 9 timed iterations, median] the arm in the last slot (`aux1`) read +1.33 / +1.45 / +1.29% on Down/bal in three processes, and +1.3 / +1.04 / +1.39% on Down/unbal, +0.34% on GateUP/bal (first process only) and +0.34 / +1.11 / −0.24% on GateUP/unbal; with the order reversed the unmodified `ship` arm, now last, read +2.23 / −1.69 / −0.05 / +3.71% on the two Down cells (gpt-oss-20b grouped per-tensor FP8 GEMM forward, B=24, Down and GateUP cells under balanced and unbalanced routing)
- E6 [2026-09, gfx950, FlyDSL ?, N=?, one process, eight cells each with an A-vs-A twin arm, fixed arm order every rep] the A-vs-A pairs read +2.2% / −1.9% with stable signs, and rotating the order did not lower that floor (gpt-oss-20b MoE fused GLU and dGLU grouped MXFP4 GEMMs, eight cells)
- E8 [2026-09, gfx950, FlyDSL 0.2.2, N=1, one in-process palindromic probe batch, outputs bit-identical] an identical arm pair read +1.72 / +1.18 / +1.49 / +0.07% on four cells (mean +1.11%); the candidate in the same batch read +0.78%, −0.33% net of the pair (gpt-oss-20b grouped per-tensor FP8 GEMM, B=24)
- E9 [2026-09, gfx950, FlyDSL ?, N=?, config, data and process held fixed] one shape climbed 3984 → 4910 TF/s (+23%) from accumulated load; the cold readings were stable, spread 0.26% (MXFP4 dense GEMM, Llama training shapes)
- E10 [2026-09, gfx950, FlyDSL ?, N=3, one process, arms back to back for at least 14 s each at the 1400 W cap, sclk sampled] the first base arm of three batches read 1.8657 / 1.8623 / 1.8533 ms at 1546 / 1533 / 1554 MHz against 1.8343 / 1.8387 / 1.8363 ms at 1594 / 1602 / 1617 MHz for the same tree at the end of each batch, summarized as ~1.5% slow at ~4% lower sclk; per batch 1.71 / 1.28 / 0.93% more time at 3.0 / 4.3 / 3.9% lower sclk (gpt-oss D=64 attention forward)
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, each round one reading with and one without a second process running bf16 4096³ GEMMs ~90% of the time, run again on a second GPU] with the tenant over alone: m=16 5.91× (7.47 against 71.9 µs; readings max/min 9.7× with the tenant, 1.02× alone), m=2732 2.47× (54.2 against 133.1 µs), m=16384 1.45× (205.0 against 299.5 µs; max/min 1.017× with the tenant, 1.005× alone); `rocm-smi --showuse` 34–40% with nothing running after the background load stopped, 31–93% with the tenant; control 1.0005 (FlyDSL bf16 GEMM N 1280 × K 7168) check: checks/gemm__measurement__03_3_warmup_clocks_and_load/check_3.py
- E12 [2026-11, gfx950 (MI355X), HIP, torch 2.11.0+rocm10.0.0, N=3, in-kernel clock (`s_memtime` over `s_memrealtime` at 100 MHz) and event pairs over 0.5 ms dispatches, back to back with no flush, run again on a second GPU] bf16 MFMA probe of 32 workgroups: 2387 MHz alone, 2427 MHz with an 8192³ bf16 hipBLASLt GEMM before every dispatch; the same probe on 1024 workgroups 2381 MHz alone; in the mix over alone, dispatch time 0.979, clock period 0.986 (no difference); control 1.0002 (full-card and under-filled HIP bf16 MFMA loops on 256 CUs) check: checks/gemm__measurement__03_3_warmup_clocks_and_load/check_5.py
- E13 [2026-09, gfx950, FlyDSL ?, N=3, three isolated palindromic single-op sweeps with bit-identical outputs, then one read per arm of the scored step in one session] per-shape best pid-placement tables gained +1.1 / +1.9 / +2.4 / +0.4 / +6.4 / +6.5 / +4.2 / +6.2 / +2.8 / +1.9% isolated (one more cast had no gain); in the step the table read 105.96 against 106.44 gm without it (−0.45%), QKV −1.42 (MXFP8 dual-cast quantization kernel, scored in one linear's whole training step over five Llama shapes)
- E14 [2026-09, gfx950, FlyDSL 0.2.4, N=1, isolated back-to-back A/B of the cast (A-vs-A 0.26–0.73%) against one read per arm of the scored step `gptoss_q`] the `nt` source-load hint read −2.10% isolated on the 295 MB cast; in the step, turning it off for that cast (band edge 268 → 335 MB) took `gptoss_q` from 1.2301 to 1.2001 (−2.44%), out_proj_fwd −5.0% (MXFP4 dual-cast quantization kernel inside the gpt-oss dense MXFP4 GEMM step)
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, 16 paired rounds per batch, one binary under two labels, run again on a second GPU] same-binary ratio 0.9992–1.0002 at every cell (ties); per-process |gap| 0.004–0.33%; 95% half-width of the paired ratio 0.17 / 0.22 / 0.04 / 0.07 / 0.14 / 0.16% at m 8 / 64 / 240 / 320 / 2048 / 8192 (m=64 0.19–0.46% over three processes); spread of the first 2 reads of one arm 0.22 / 0.23 / 0.12 / 0.19 / 0.15 / 0.59% against 1.17 / 0.98 / 0.24 / 0.38 / 0.74 / 0.94% for 16 reads (FP8 a8w8 GEMM N 6288 × K 7168, m 8–8192) check: checks/gemm__measurement__04_4_noise_floors_and_null_controls/check_1.py
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] six cells, the same binary: between two labels in one batch geomean |gap| 0.009–0.051%, largest cell 0.05–0.33%; between batches of one process geomean movement 0.43–1.54%, m=64 1.0329 (FP8 a8w8 GEMM N 6288 × K 7168, m 8 / 64 / 240 / 320 / 2048 / 8192) check: checks/gemm__measurement__04_4_noise_floors_and_null_controls/check_1.py
- E19 [2026-10, gfx950, FlyDSL ?, N=4, arms swapped by `cp` between benches, ABBA, four reads per arm] with the swapped file never imported, B read 4823.45 against 4804.64 TF/s (+0.391%, t 2.35, permutation p 0.043); with the file live +0.331% (MXFP4 dense GEMM linear2_dgrad 16384×15360×3072; unverified)
- E20 [2026-09, gfx950, FlyDSL ?, N=?, probes on one build and shape] all-zero operands (`torch.zeros`) read 155 µs, real-data operands 205 µs, 32%; the record put data entropy at 10% and the rest on allocation history and page placement, without a controlled test (MXFP4 dense GEMM, Llama-2 70B training shapes; the probe runs are not recorded)
- E22 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, one event pair per call, warm, in a fresh process; and the graph timer with the cache flushed, run again on a second GPU] the first single-call read after the build 42.7–72.8% (median 61.7%) above the median of the next 15 calls (115 µs, 109.8–125); the process's first graph-timer reading 4.5–6.0% above the median of the next five; no IR dump (FlyDSL bf16 GEMM m 512, n 6144, k 16384) check: checks/gemm__measurement__06_6_apparatus_traps/check_4.py
- E23 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, warm event pairs: 50 calls in one pair against a pair and a `synchronize` per call, ten paired readings per place, run again on a second GPU] sync per call over 50 in one pair: 1.385 (256 × 256 × 1024, 12.9 µs per call; graph timer 5.18 µs), 1.392 (1024 × 4096 × 4096, 34.3 µs; graph timer 39.1 µs), 1.011, no difference (4096 × 8192 × 8192, 341 µs; graph timer 338 µs); with 300 µs of Python in the wrapper, 50 calls in one pair read 313 / 314 / 363 µs per call and sync per call 1.032 / 1.126 / 1.782 of that (654 µs at the largest) (hipBLASLt bf16 `torch.mm`) check: checks/gemm__measurement__06_6_apparatus_traps/check_4.py
- E25 [2026-09, gfx950, FlyDSL ?, N=2, the competitor's own API and calling convention in the same harness, 200 s warmup, 60 iterations in one event pair, best of two passes] AITER `gemm_a4w4` read 1.0–3.4% below the frozen reference column on the 12 rows over two runs, i.e. 0.966–0.990 of it (also reported as 0.966–0.992); the one per-row table kept reads 0.968–0.990; against the frozen column 10/12 rows were ahead, against measured AITER 12/12 (MXFP4 dense GEMM, 12 Llama training shapes; unverified)
- E26 [2026-10, gfx950, FlyDSL ?, N=5, both arms on one GPU, each run one process covering all eighteen rows, 10 s warmup, median of five reads of 200 iterations] 18 training GEMMs weighted by % train time went 4626.9 → 4947.4 TF/s, +6.93% as a time-weighted arithmetic mean; the time-weighted harmonic form read +8.02% (the eighteen training GEMMs of one model, 6 A6W4 forward and 12 MXFP4 rows, Primus-Turbo b484f490 against c417c70f)
- E27 [2026-10, gfx950, FlyDSL ?, N=?, closing ablation, arms swapped by `cp` with a 20 s sleep after each swap] `_mxfp4_pick_block_n` off −1.31%, `_mxfp4_pick_block_m` off −0.32%, both pinned to 256 with the rest of the change kept −3.00%, the whole change reverted −2.11% (MXFP4 dense backward GEMM, 12 training shapes, ablation dated 2026-10-11; unverified)
- E30 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed, 16 paired rounds per process, win counts over the first 9 and 11 rounds, run again on a second GPU] planted delays after a 2.9 ms GEMM: +0.28% (ratio 1.0028, no difference) 7–8 of 9, 8–10 of 11; +0.94% (1.0094, no difference) 9 of 9, 11 of 11; +2.77% (1.0277) 9 of 9, 11 of 11 in every process; nulls: the same code 2–5 of 9, 2–6 of 11; the same values on a second allocation 4–5 of 9, 5–7 of 11 there and 5–7 of 9, 7–9 of 11 on the 7.8 µs GEMM (ratio 1.0027, no difference); a `torch.cuda._sleep` delay kernel costs ~4.3 µs at small counts (hipBLASLt bf16 GEMMs m 8192 n = k 16384, m 2048 n 4096 k 7168, m 64 n 1024 k 7168) check: checks/gemm__measurement__05_5_statistics/check_1.py
- E32 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, a new graph captured for every reading, run again on a second GPU] slowest over fastest of 32 captures 1.002–1.006 / 1.003 / 1.006–1.008 / 1.011–1.013 at 893 / 2732 / 9397 / 16384 tokens, none 5% above the fastest; medians 339.2 / 596 / 1314 / 2065 µs; identical inputs on a second allocation: 1.0237 pooled at 893 tokens, the two GPUs disagreeing (unstable), 1.0013 / 0.9958 / 0.9990 at 2732 / 9397 / 16384 (no difference); control 0.9995–1.0001 (aiter's FlyDSL two-stage fused MoE, fp8 activations × MXFP4 weights, stage-1 tile 32 × 128 × 256, 896 experts, top 16, model dim 3584, inter dim 384) check: checks/gemm__measurement__05_5_statistics/check_2.py
- E33 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, per-kernel CUDA-graph timer through the bench harness, and an in-process probe on copies of the inputs at chosen offsets] bf16 GEMM, N 6144, K 16384, m=512, split-K 4: partway through a session the unchanged kernel moved from about 93.0 to 102.41 µs; swapping tensors one at a time, the K-chunk-16 build read 101.85 µs with the bench harness's B and its own A, 91.17 with its own B and the bench harness's A; in that state chunk 8 92.67 against chunk 16 101.88, over 9 copied offsets 90.24–90.85 against 90.74–91.22; a later sweep with 0 / 37 / 211 MB allocated before the inputs: chunk 32 91.44 / 91.50 / 89.96 against chunk 16 90.06 / 90.05 / 90.12 (bf16 GEMM n6144 k16384)
- E34 [2026-11, gfx950 (MI355X), rocprofv3 of torch 2.11.0+rocm10.0.0, N=5 rounds, against the in-kernel `s_memtime` clock] `GRBM_GUI_ACTIVE / 8 / duration` read 1.037–1.073× the kernel clock at 0.17–20 ms, 1.58× at 15.4 µs, 4.61× at 1.92 µs; profiled up to 2270 against 2082 MHz unprofiled; `pp_dpm_sclk` 156 MHz idle; `rocm-smi` 0.1 s after a batch 1.048–1.345× (full-card HIP VALU kernel)
- E35 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, the four-kernel call timed as one, outputs of the two arms bitwise equal, run again on a second GPU] two reads per row over one: 1.182 alone and 1.208 in the sequence at 1024 rows (16 MiB of input), 1.278 / 1.246 at 8192 rows (128 MiB), 1.279 / 1.193 at 32768 rows (512 MiB); saving of the deleted read alone against in the sequence 1.44 / 1.58 µs (1.085×), 9.49 / 8.64 µs (0.91×), 35.05 / 25.83 µs (0.73×); control 1.0002 (row-wise fp8 e4m3 cast of a bf16 tensor with 8192 columns, inside producer → cast → 4096³ bf16 GEMM → consumer) check: checks/gemm__measurement__03_3_warmup_clocks_and_load/check_2.py
- E37 [2026-11, gfx950 (MI355X, 1400 W cap), torch 2.11.0+rocm10.0.0, N=6 rounds, one process, arms shuffled, sysfs power and sclk] zeros instead of randn: bf16 0.863× the time, fp8 0.715×, power 1400 → 1053 / 1072 W, sclk 1606 / 1694 → 2390 MHz; a constant read as zeros; five allocation histories 0.9952–1.0031 on bf16 (hipBLASLt bf16 `torch.mm`, fp8 `torch._scaled_mm`, 4096×4096×32768)
- E38 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=7 rounds, L2-flushed graphs, only B's address moved; A-vs-A ≤ 0.52%] bf16 M 1024, N 8192, K 8192 over 11 placements of B: Triton 128×128 tiles up to +8.10%, hipBLASLt `torch.mm` within 1.53% (1.66% at M 512, N 6144, K 16384); Triton `BLOCK_K` 32 / 64 / 128, ≥ 6.3% apart, kept their order
- E39 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, one event pair over 100 replays of a one-call graph against one replay of a 100-call graph, ten paired readings per place, run again on a second GPU] one-call over 100-call per call: 3.08 / 2.73 / 1.73 / 1.245 / 1.132 / 1.043 / 1.022 at d = 0 / 1 / 2 / 4 / 8 / 32 / 64 µs; one call per graph 4.87–4.89 µs at d = 0–2 against 1.71–2.85 µs; extra per call 1.16 µs at d = 4 and 8, 1.42 µs at d = 32 and 64; control 1.0000 (one-wave Triton kernel spinning d µs on `s_memrealtime`) check: checks/gemm__measurement__06_6_apparatus_traps/check_4.py
- E40 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=3, a device-side counter over capture and replays, run again on a second GPU] twenty counter kernels inside `torch.cuda.graph(g)`: stream read inside the closure, or passed as `stream=` and launched on, 0 run during capture and 20 per replay; default or side stream read before capture, 20 during capture and 0 per replay, with only torch's empty-graph warning (Triton `atomic_add` counter kernel) check: checks/gemm__measurement__06_6_apparatus_traps/check_4.py
- E42 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, one process holding its context, one read = one event pair over ~5 ms; N=189 reads per workload, 6–8 short trials] hipBLASLt MXFP4 and FP8 `torch._scaled_mm`: the first batch after 300 s idle 0.9995 / 1.0159 of steady; trials after 3 s idle, following the 300 s idle or the load: 20 warm-up calls (7–9 ms), then reads 1 / 2 / 3+ at 0.902–0.931 / 0.955–0.979 / 0.987–1.016; a process-start calibration of 3 warm-up and 10 timed calls 0.854 / 0.915
- E44 [2026-11, gfx950 (MI355X), HIP, torch 2.11.0+rocm10.0.0, N=3, in-kernel clock of the last dispatch (`s_memtime` over `s_memrealtime` at 100 MHz) against `rocm-smi --showclocks` 0.1 s after a 200 ms batch of 10 ms dispatches, run again on a second GPU] VALU loop 2386 MHz in-kernel, `rocm-smi` 2398 MHz (1.006×, 1.003–1.008); bf16 MFMA loop 2386 / 2394 MHz (1.004×); `rocm-smi` 2400 MHz after 3 s idle; the slowest workgroup's `s_memrealtime` span 0.976 and 0.999 of the event-pair span; control 1.0004 (full-card HIP VALU FMA and bf16 MFMA loops) check: checks/gemm__measurement__03_3_warmup_clocks_and_load/check_4.py
- E45 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed; 'after' is the reading of [8192³ bf16 GEMM, arm] minus the GEMM alone in the same round, run again on a second GPU] split-K 8 over hipBLASLt's own choice, alone / after: 1.112 / 1.140 at m 128 n 1280 k 32768 (31.6 µs alone), 1.056 / 1.090 at m 256 n 4096 k 16384 (50.9 µs), 1.369 / 1.347 at m 2048 n 4096 k 8192 (105.5 µs), hipBLASLt faster everywhere (bf16, split-K 8 as `bmm` over K slices plus a sum) check: checks/gemm__measurement__03_3_warmup_clocks_and_load/check_2.py
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, three batches per process on fresh tensors, 16 rounds each, run again on a second GPU] the same binary, batch 2 over batch 1: m=8 1.021 pooled, the two GPUs disagreeing (unstable), m=64 1.0329, m=240 0.9929, m=320 1.0115, m=2048 0.9995, m=8192 1.0023 (no difference at the last four); geomean of the six cells +0.43 to +1.54% in every batch pair, all six the same way in none; mean |movement| per cell 1.17–1.26% raw, 1.38–1.41% net of the other five cells' geomean; a same-binary pair in one batch 0.027–0.081% (FP8 a8w8 GEMM N 6288 × K 7168) check: checks/gemm__measurement__04_4_noise_floors_and_null_controls/check_1.py
- E47 [2026-11, exact enumeration of every split, N=3, run again on a second GPU] smallest attainable p, perfectly separated arms: unpaired one-sided 0.1667 / 0.0500 / 0.0143 at 2 / 3 / 4 reads per arm, two-sided twice that; paired sign-flip one-sided 0.25 / 0.125 / 0.0625 at 2 / 3 / 4 rounds (arithmetic, no kernel) check: checks/gemm__measurement__05_5_statistics/check_1.py
- E48 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3 processes, graph timer with the cache flushed, 16 readings per arm, run again on a second GPU] per-process min / median of 16: 2899–2909 / 2912–2923 µs (m 8192 n = k 16384), 96.18–96.35 / 96.31–96.47 µs (m 2048 n 4096 k 7168), 7.728–7.742 / 7.792–7.798 µs (m 64 n 1024 k 7168); an arm with a planted 1% delay: paired ratio 1.009–1.010, ratio of the mins 1.008–1.010 (hipBLASLt bf16 GEMMs) check: checks/gemm__measurement__05_5_statistics/check_1.py
- E49 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, outputs at offsets 0, +4 KiB, +64 KiB, +1 MiB + 4 KiB, +37 MB, +211 MB in separate allocations, pre-warmed, one shared input, each output bitwise equal to the reference, run again on a second GPU] each offset over offset 0: Triton MXFP8 quantizer at 8192 × 4096 0.988 / 0.956 / 1.010 / 0.975 / 0.969, at 16384 × 14336 0.987 and 0.988 (the two GPUs disagreeing, unstable) / 0.992 / 0.994 / 0.970, at 16384 × 7168 0.9995 / 0.997 / 0.995 / 0.989 (unstable) / 0.997; HIP MXFP8 quantizer at 1792 and 16384 × 7168 0.986–1.007; PyTorch bf16 → fp8 `copy_` at the three Triton shapes 0.983–1.007; control 1.0000 (aiter's Triton MXFP8 quantizer, 64 × 64 blocks; a hand-written HIP MXFP8 quantizer; PyTorch `copy_`) check: checks/gemm__measurement__06_6_apparatus_traps/check_3.py
- E50 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] one-wave spin kernels of d = 0 / 2 / 8 µs read 4.35 / 4.36 / 9.03 µs (Triton kernel spinning on `s_memrealtime`) check: checks/gemm__measurement__06_6_apparatus_traps/check_4.py
- E51 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, every arm within the baseline's SNR (47–88 dB), run again on a second GPU] 4-wave over 2-wave time, each at its best width / pinned: m 32 n 1024 k 7168 0.944 at 8 columns / 0.945 pinned at 16; m 8 n 1024 k 7168 0.7745 at 4 / 0.9986 at 16 (no difference); m 128 n 1024 k 7168 0.926 at 16 / 1.048 at 4; m 32 n 4096 k 7168 1.050 at 16 / 0.951 at 8; m 32 n 4096 k 2048 1.018 at 16 (no difference) / 1.150 at 4; m 128 n 1024: 2 waves 25.6 µs at 4 columns, 12.5 µs at 16; 4 waves 26.8 and 11.5 µs; controls 0.9989–1.0002; aiter bf16 GEMM 17.6 µs at m 32 n 4096 k 7168 (no tuned configuration, default solution) against 19.9 µs for the best 2-wave arm, 6.00 µs at m 8 n 1024 k 7168 against 5.71 µs for 4 waves at 4 columns (FlyDSL bf16 GEMM, waves splitting K and folding FP32 partials, tiles 4 / 8 / 16 columns wide) check: checks/gemm__measurement__07_7_the_operating_point_and_the_denominato/check_1.py
- E52 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed, run again on a second GPU] 2 GiB streams, bytes moved over time: fill 7.09 TB/s (7.08–7.10), `torch.sum` to fp32 5.56 TB/s (5.49–5.62), copy 5.15 TB/s (5.14–5.16, read and write counted) check: checks/gemm__measurement__07_7_the_operating_point_and_the_denominato/check_1.py
- E53 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, 16 paired rounds, every arm 90–92 dB SNR against the baseline, run again on a second GPU] over BASE at m 512 / 1024 / 2048 / 4096 / 8192 / 16384: K-walk start spread over the XCDs off 1.185 / 1.139 / 1.062 / 1.009 / 1.004 / 1.008; epilogue under the last half K step off 1.000 / 1.014 / 1.013 / 1.000 / 1.000 / 1.030; both off 1.185 / 1.143 / 1.072 / 1.009 / 1.003 / 1.036; both-off price minus the sum of the one-off prices +0.11 / −1.05 / −0.38 / −0.04 / −0.03 / −0.10% per paired round; BASE against BASE 0.9998–1.0002; BASE 6.79 / 9.00 / 13.65 / 21.96 / 41.75 / 77.61 µs (FlyDSL bf16 GEMM N 3072 × K 1024, four-wave tiles over the whole K) check: checks/gemm__measurement__09_9_closing_a_series_of_changes/check_1.py
- E54 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, seven labels of the same code in one call, then a fresh two-arm call, run again on a second GPU] best of six identical attempts over the reference as banked +0.05 / +0.07 / +0.05% (pooled 1.0006, no difference), re-measured −0.01 / +0.01 / +0.06% (1.0002, no difference) (the GEMM of E53 at m 2048, 13.65 µs) check: checks/gemm__measurement__09_9_closing_a_series_of_changes/check_1.py
