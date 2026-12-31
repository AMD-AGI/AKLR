---
title: "GEMM — measuring a change so the number means something"
kind: method
lever: gemm_measurement
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, bf16, mxfp4, mxfp8]
regimes: [kernel-A/B, autotune, tuning run]
flydsl: 0.3.2
basis: "measured N=3 (the statements whose Evidence lines say N=3: graph timer with the cache flushed, event pairs or in-kernel clocks, run again on a second GPU); the other marked statements rest on field records, each with its N under Evidence; §1's definitions are read from the timer's code"
sources:
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/biased_topk_eager_host_time.md
  - cases/fused_moe_shuffled_16x16_few_tokens.md
  - cases/mla_causal_bf16_fixed_rows.md
---

# Measuring a GEMM change

> The effects worth chasing on a tuned GEMM are 0.3–3%; the apparatus moves by that much on its own. Use the
> numbers marked `*(field, E<n>)*` for direction and order of magnitude, not as targets.

## Route here when
- Comparing two builds, configs or kernels; deciding whether a delta is real.
- Writing a probe, a micro-ruler or an autotune race.
- Closing a series of changes: which of them actually paid.

## 1. Pick the ruler for the effect size

| Ruler | What it cancels | Use for |
|---|---|---|
| **One process, two module instances, arms interleaved per rep** (frozen base and candidate loaded as two modules; median of 6–8 groups) | drift, clocks, allocator state | effects of 0.1–2% that live in the loaded file. A-vs-A read −0.009% here, where one process per arm read the same code 0.61% apart *(field, E1, E2)* |
| **One process per arm, full score, A B (A B A B)** | nothing within the run | changes outside the loaded file (toolchain, other modules, env), final confirmation |
| Isolated single-op loop | nothing about the surrounding workload | ranking arms of equal occupancy and equal cache behaviour only |

- The in-process ruler works only when every change lives in the file loaded twice. Prove the arms are two binaries
  (ISA hash or kernel name) before reading the result.
- Cross-process effects under ~3% are unreliable: the same comparison read +1.66% and −2.2% in two pairs of
  processes *(field, E3, E4)*. Bracket each candidate with a fresh baseline (A B A).

**Rulers the evidence lines name.** In `gemm/`, `moe/`, `attention/`, `flydsl/`, `hip/`, `patterns/` and
`pitfalls/` these four names mean the same thing everywhere; any other ruler is described in its line.

- **Per-kernel CUDA-graph timer.** The call is captured in one CUDA graph as many times as fill 20 ms (`rep=20` in
  a line), each copy behind a 1 GiB read that empties L2 and the MALL (so weights are read cold), and the graph is
  replayed under a kernel profiler. A call's time is the sum of its kernels' device durations from the trace: flush,
  host time and gaps are not in it. A reading is the median over the captured calls, averaged over 10 replays.
  2026-10 measurements read durations through Kineto with `GPU_FORCE_QUEUE_PROFILING` forced; 2026-11 ones through
  Kineto or a rocprofiler-sdk tracer, which a line names where known. **Through either, a kernel reads at least
  about 4 µs** (`../pitfalls/profiled_timer_floor.md`): a call of n kernels reads at least n floors, and two kernels
  shorter than the floor read alike. A tracer that signals only the timed kernels reads a one-workgroup
  empty kernel at about 2.2 µs, its floor rising with the grid (that page's E9).
- **Lower-bound speedup.** Per size, kernel and baseline each give one reading of that timer per round, same
  inputs, random order, after one discarded warm-up round. The speedup is the one-sided Student-t lower bound of the
  mean of log(baseline / kernel) over the rounds, each clamped at ±ln 2, at 97.5% per look (two looks, at 16 and 32
  rounds) unless the line says otherwise. Spread between rounds lowers it.
- **Bench harness** of a tuning run: one build per invocation; per size, warm-up calls then the median of several
  readings of that timer (3 and 20 where a line says "warmup 3, 20 iterations"), summed over the run's sizes.
- **Ablation ladder.** One row per kept change: the kernel with the change against the kernel just before it,
  through the bench harness, 3 pairs unless stated; one-sided 95% bounds where given. "Recorded" marks a row from
  the keep decision, "remeasured" one timed again after the run.

## 2. Arm order

- **One process per arm: `A B`, or `A B A B`. No palindromes** (`A B B A`): `A B A B` read as two brackets
  (`A B A`, `B A B`) also cancels a steady drift between processes.
- **One process, two module instances: `A B B A` within each rep**, median of the per-rep ratios (`autotune.md` §2).
- **One process, three or more arms: shuffle the order every rep.** On a power-capped card the slot changes the
  clock: the last slot read +1.3% on a grouped GEMM, and reversing the order moved the "gain" onto the unmodified arm
  *(field, E5)*. Never park the candidate last by habit, and discard the first pass.
  - A fixed order pinned an A-vs-A pair at +2.2% / −1.9% *(field, E6)*.
- **Add an inert arm** (the candidate switch compiled to the baseline's configuration) and report "candidate minus
  inert": an identical pair read +1.11% in the batch where a candidate read +0.78% *(field, E8)*.

## 3. Warmup, clocks and load

- **Warm up with real-shape load and check that a second pass matches the first:** one MXFP4 config climbed from
  3984 to 4910 TF/s while each reading looked stable *(field, E9)*. A minute-long warm-up is not a general requirement:
  after 5 idle minutes, holding the context, hipBLASLt MXFP4 and FP8 GEMMs ran within 1.6% of steady from the first batch; only the first ~20 ms after a
  pause read low (up to 10%; 15% at process start) *(field, E42)*: discard those reads.
- **On a power-capped kernel the first arm of a batch runs slow** (0.9–1.7% at 3–4% lower sclk) *(field, E10)*. Burn
  a throwaway arm first.
- **Record sclk per arm from inside the kernel** (`s_memtime` against `s_memrealtime`, 100 MHz). `rocm-smi
  --showclocks` matched it within 1.006× at the top DPM level *(field, E44)*; on a power-capped kernel that was not
  measured. Two arms at different clocks are two machines, not two kernels.
- **Check for another tenant, and do not take a tight cell as proof the card was yours.** A second process running
  GEMMs made a GEMM read 5.9× slow at m=16 and 1.45× at m=16384, where the readings stayed within 1.7% of each other
  *(field, E11)*. `rocm-smi --showuse` is a trailing average, and `--showpids` in a container can list the host's
  processes. Compare each cell with a known reading of the same build, discard contaminated readings, keep a
  same-binary control in every batch.
- **An under-filled kernel got no clock advantage alone, and a CU-fill lever kept its sign in a mix**
  *(field, E12)*: split-K 8 lost to hipBLASLt alone and right after an 8192³ GEMM at every shape tested (3), the neighbour moving
  the ratio 2.2–3.4 points, never across 1 *(field, E45)*. Measure where it will run, and say which place a number
  comes from.
- **A lever that deletes bytes keeps its sign between an isolated loop and the step, not its size, in either
  direction.** Deleting a
  cast's second read saved 1.085× to 0.73× of its isolated saving inside a producer → cast → GEMM → consumer step
  *(field, E35)*. Re-measure it there.

## 4. Noise floors and null controls

- **The floor belongs to a ruler and a cell, and moves between processes.** Measure it in every batch with a
  same-binary arm read in the same paired rounds, at the cell; never from two reads, which understate the spread 1.6–5.3×
  *(field, E15)*.
- **Report per cell, not only the geometric mean:** between two labels of one binary the geomean stayed within 0.05%
  while one cell read 0.33%
  *(field, E18)*.

## 5. Statistics

- Compare means with their standard error (Welch t), not the range or per-read spread; the range grows with reads.
- **An exact permutation test has a floor set by the number of reads alone:** unpaired one-sided p ≥ 1/C(2n, n)
  (3 vs 3: 0.05); a paired sign-flip test p ≥ 2⁻ⁿ *(field, E47)*. Hitting the floor is the best that design can say.
- A large t does not fix a systematic bias in the apparatus (§6).
- **Pair the arms by round and judge the paired ratio; the min of N is no steadier than the median** on this timer;
  a planted 1% delay read 1.009–1.010 paired *(field, E48)*. Pairing does not cancel where each arm's tensors sit (§6).
- **Read each arm on several graph captures and allocations of its inputs.** On aiter's FlyDSL fused MoE no capture
  was a mode of its own (slowest 1.002–1.013× fastest), and a second allocation read within 2.4% *(field, E32)*. If
  readings split, report both modes; do not average them.
- **A win count separates a change from placement from 2% up:** a 2.8% planted delay won every round; at 0.3%
  the count matched what the same code on a second allocation reached against itself on a 7.8 µs GEMM *(field, E30)*. Measure a
  same-code count at your kernel first.

## 6. Apparatus traps

- **Operands made outside the real path change GEMM time:** all-zero operands ran 155 against 205 µs
  *(field, E20)*; zeros or a constant cut a power-capped GEMM 28% (fp8) and 14% (bf16) *(field, E37)*. Time on
  tensors from the real path; SNR-gate every probe.
- **Give every arm the same output buffers, pre-warmed:** separate outputs moved aiter's Triton MXFP8 quantizer by 2.5–4.4% at
  8192 × 4096 (three offsets) *(field, E49)*. Per-arm allocation in a sweep can hand the win to a placement.
- **Input placement moves a GEMM too:** where B was allocated moved one binary from 91 to 102 µs and reversed a
  ranking within 2% *(field, E33)*; byte-identical B at different offsets moved Triton GEMMs up to 8%
  *(field, E38)*. Rank address-sensitive settings on the mean over several offsets (`small_m.md` §1).
- **Do not trust an arm's first read:** the first event-pair read was 43–73% high, the first graph-timer reading
  4.5–6.0% *(field, E22)*. Throw away at least one full reading per arm.
- **Keep the host out of the GPU window.** An event pair and `synchronize` per call read 1.38× the time of 50 calls
  in one pair on a 12.9 µs GEMM; R calls in one pair hide the host only while its time per call is under the GPU's
  *(field, E23)*. Fix or graph-capture a wrapper that does host work per call. **If time is flat across sizes, you
  are measuring the host, a launch floor or the per-kernel timer's floor**: a tracer that signals every packet read 4.35 µs for spin
  kernels of 0 and 2 µs *(field, E50)*, so kernels under ~4.5 µs read alike there; one that signals only
  the timed kernels reads a one-workgroup empty kernel at about 2.2 µs, more for larger grids (§1;
  `../pitfalls/profiled_timer_floor.md`).
- Read `torch.cuda.current_stream()` inside the captured closure, or pass `stream=` and launch on it: kernels on a
  stream read before capture ran during capture and the graph replayed none of them *(field, E40)*.
- Give every arm an identity fingerprint (config, grid, kernel name, error signature, opcode counts) plus one arm
  that must lose (an injected `s_sleep`). A device-side counter kernel shows what a graph ran.

In FlyDSL: `../flydsl/gemm.md` § measurement §6.

## 7. The operating point and the denominator

- **Benchmark the deployment's per-call shape:** M per call (not per step) and the contraction padding. Check the
  launched grid against a trace.
- **Each arm at its own best configuration, swept at every shape compared.** Pinning one tile width for two
  structures hid a 22.5% gap, made 15.0% of a tie and reversed winners by
  gaps that can differ by GPU; the wrong width cost up to 2.3×
  *(field, E51)*.
- **A library baseline can run untuned at your shape:** aiter's bf16 GEMM fell back to its default at
  M 32 × N 4096 × K 7168 *(field, E51)*. Check which path the baseline took at each shape.
- **Aggregate with weights of the right dimension:** arithmetic mean of times for time-share weights, harmonic for
  FLOP-weighted rates; the wrong one reported +8.0% for a true +6.9% *(field, E26)*.
- **Use measured ceilings with the kernel's read/write ratio, never the datasheet:** 2 GiB
  streams moved 7.09 TB/s write-only, 5.56 TB/s read-only, 5.15 TB/s as a copy, against 8 TB/s on the datasheet
  *(field, E52)*. A weight-streaming GEMM read faster than a row sum: take your best streaming kernel (`small_m.md` §1).
- Report TF/s and bytes with FlyDSL's per-dtype formulas, MX scale bytes included (`../flydsl/guides.md`
  § gemm-optimization (FlyDSL's §8.1–§8.2)). gfx950 vendor peaks at MI355X clocks: 2.5 PFLOP/s bf16/fp16,
  5 PFLOP/s fp8, 10 PFLOP/s MXFP4/MXFP6, 8 TB/s HBM.
- Count the copies a route adds around the kernel (strided views made contiguous) in the candidate's time: kernel timing
  excludes them, and the framework's kernel may read the views directly.
- Replay the framework's own launches at that row count: past its merged-projection limit it runs two GEMMs, and one
  merged GEMM is a different opponent.
- A separate cast in the baseline that the framework fuses into another launch inflates the speedup.
- Charge the baseline only what the framework runs, or the speedup is inflated:
  - `moe_sorting` already zeroes the `moe_buf` it returns: a second `zero_()` is GPU work the framework's chain does
    not perform.
  - Return the framework's own native buffers: device copies into the bench's output buffers are added to every timed
    baseline call.
  - Request boundaries and local lengths the framework holds already are prepared outside the timed baseline call, not
    recomputed inside it.
  - A `torch.stack` that only packs metadata fields the framework has already produced adds GPU packing launches.
  - Where the kernel replaces only the merge, run the `masked_fill_` kernels before it in the baseline only for calls
    whose replaced path masks.
- A baseline that accumulates into its own clone of `moe_buf` over repeated calls still times right; zeroing it inside
  the call adds a memset the framework does not pay for.
- A timer that sums every kernel's device time gives no credit for shared and routed experts that the framework's path
  overlaps on two streams: compare such widths on a concurrent clock.
- Ask the installed framework which front it runs (fp32 or bf16 logits, a cast of the correction bias) and replay that
  branch call for call: a version upgrade changes it under an unchanged baseline.

## 8. Autotune races

A per-shape race is a measurement too, with its own noise and order bias. How to build one that cannot regress:
`autotune.md`.

## 9. Closing a series of changes

- **Price every component per cell, on the whole table:** on one GEMM a K-start offset was worth 18.5% at m 512 and
  nothing from m 4096, an epilogue overlap nothing until 3.0% at m 16384 (a gain that can differ by GPU) *(field, E53)*. Keep a change only if, cell
  by cell, it clears the BASE-to-BASE floor and no cell reverses its sign.
- **Two components that do not use each other add up** (within −1.05 to +0.11%) *(field, E53)*; expect an
  interaction only where one enables or uses the other.
- **The best score banked across many attempts is the maximum of a noise distribution; re-measure it** against the
  incumbent in one paired call: six identical attempts banked +0.05 to +0.07% over the same code *(field, E54)*.
- Equivalence by ISA hash only after confirming the same tree gives a stable hash; never drop outliers or let sample
  counts differ between arms.

## Related
`attribution.md` (pricing a change before and after) · `correctness.md`

## Unverified records

Recorded once; measure before acting.

- §3: cache, residency, swizzle and placement levers on cast kernels failed to transfer from isolated loops: +0.4…6.5%
  isolated, −0.45% scored; an `nt` hint −2.1% isolated, +2.4% in the step *(field, E13, E14)*.
- §3: rocprofv3's `GRBM_GUI_ACTIVE`-derived clock read 1.6× the in-kernel clock at 15 µs, and a profiled run clocked
  up to 9% higher than an unprofiled one *(field, E34)*.
- §4: do not compare readings from different batches, nor correct them with untouched cells. The same binary in a
  later batch moved 3.3% at m=64 (a gap that can differ by GPU); subtracting the other cells' geomean made the error
  larger; the shortest cells moved most. A same-binary pair in the same rounds differed by 0.03–0.08% *(field, E46)*: read
  the candidate and its reference there.
- §6: swapping arms by copying files biased ~0.4% (idle time, temperature) *(field, E19)*: sleep ~20 s after each
  swap or let a compile separate the arms.
- §6: one call per graph replay reads a launch floor: 4.87–4.89 µs per call for 0–2 µs kernels against
  1.71–2.85 µs in a 100-call graph *(field, E39)*. Put many calls in one graph.
- §7: re-measure the competitor column yourself, with its own calling convention and fast path: it reached only
  0.966–0.990 of its frozen column *(field, E25)*.
- §9: ablate on the full table including an all-off arm: removing two tile pickers together lost 3.0%, more than
  reverting the whole change (2.1%) *(field, E27)*.

## Evidence

`FlyDSL ?` where the run did not print its version. E34, E37, E38 and E42 were measured on the non-FlyDSL kernels
each line names.

- E1 [2026-09, gfx950, FlyDSL ?, N=?, paired in-process ruler (one process, the frozen base and the candidate loaded as two module instances)] A-vs-A (the same code in both arms) read −0.009% on the geomean with the machine idle; with neighbours on the machine −0.098% (MXFP4 dense GEMM, 12 Llama training shapes; unverified)
- E2 [2026-09, gfx950, FlyDSL ?, N=5, one process per arm, scored bench (12-row geomean against frozen reference values)] five reads of the same code spread 0.61% (MXFP4 dense GEMM, 12 Llama training shapes)
- E3 [2026-07, gfx950, FlyDSL ?, N=2, one process per arm, ruler not recorded] the same comparison read +1.66% in one pair of processes and −2.2% in another (kernel and shapes not recorded; the run behind it is not recorded)
- E4 [2026-09, gfx950, FlyDSL 0.2.4, N=8, scored bench, every arm a fresh session with the runtime cache cleared] a control cell with zero opcode differences read 98.74 → 101.33 gm within an hour (+2.6%), while A-vs-A inside one session was ±0.5% (gpt-oss-20b MoE FC1 forward, grouped MXFP4 GEMM with fused GLU and quantization epilogue `grouped_gemm_fp4_glu_impl`)
- E5 [2026-09, gfx950, FlyDSL 0.2.2, N=3, one process, three arms in a fixed palindromic order every rep, 6 warmup and 9 timed iterations, median] the arm in the last slot (`aux1`) read +1.33 / +1.45 / +1.29% on Down/bal in three processes, and +1.3 / +1.04 / +1.39% on Down/unbal, +0.34% on GateUP/bal (first process only) and +0.34 / +1.11 / −0.24% on GateUP/unbal; with the order reversed the unmodified `ship` arm, now last, read +2.23 / −1.69 / −0.05 / +3.71% on the two Down cells (gpt-oss-20b grouped per-tensor FP8 GEMM forward, B=24, Down and GateUP cells under balanced and unbalanced routing)
- E6 [2026-09, gfx950, FlyDSL ?, N=?, one process, eight cells each with an A-vs-A twin arm, fixed arm order every rep] the A-vs-A pairs read +2.2% / −1.9% with stable signs, and rotating the order did not lower that floor (gpt-oss-20b MoE fused GLU and dGLU grouped MXFP4 GEMMs, eight cells)
- E8 [2026-09, gfx950, FlyDSL 0.2.2, N=1, one in-process palindromic probe batch, outputs bit-identical] an identical arm pair read +1.72 / +1.18 / +1.49 / +0.07% on four cells (mean +1.11%); the candidate in the same batch read +0.78%, −0.33% net of the pair (gpt-oss-20b grouped per-tensor FP8 GEMM, B=24)
- E9 [2026-09, gfx950, FlyDSL ?, N=?, config, data and process held fixed] one shape climbed 3984 → 4910 TF/s (+23%) from accumulated load; the cold readings were stable, spread 0.26% (MXFP4 dense GEMM, Llama training shapes)
- E10 [2026-09, gfx950, FlyDSL ?, N=3, one process, arms back to back for at least 14 s each at the 1400 W cap, sclk sampled] the first base arm of three batches read 1.8657 / 1.8623 / 1.8533 ms at 1546 / 1533 / 1554 MHz against 1.8343 / 1.8387 / 1.8363 ms at 1594 / 1602 / 1617 MHz for the same tree at the end of each batch, summarized as ~1.5% slow at ~4% lower sclk; per batch 1.71 / 1.28 / 0.93% more time at 3.0 / 4.3 / 3.9% lower sclk (gpt-oss D=64 attention forward)
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, each round one reading with and one without a second process running bf16 4096³ GEMMs ~90% of the time, run again on a second GPU] with the tenant over alone: m=16 5.91× (7.47 against 71.9 µs; readings max/min 9.7× with the tenant, 1.02× alone), m=2732 2.47× (54.2 against 133.1 µs), m=16384 1.45× (205.0 against 299.5 µs; max/min 1.017× with the tenant, 1.005× alone); `rocm-smi --showuse` 34–40% with nothing running after the background load stopped, 31–93% with the tenant; control 1.0005 (FlyDSL bf16 GEMM N 1280 × K 7168)
- E12 [2026-11, gfx950 (MI355X), HIP, torch 2.11.0+rocm10.0.0, N=3, in-kernel clock (`s_memtime` over `s_memrealtime` at 100 MHz) and event pairs over 0.5 ms dispatches, back to back with no flush, run again on a second GPU] bf16 MFMA probe of 32 workgroups: 2387 MHz alone, 2427 MHz with an 8192³ bf16 hipBLASLt GEMM before every dispatch; the same probe on 1024 workgroups 2381 MHz alone; in the mix over alone, dispatch time 0.979, clock period 0.986 (no difference); control 1.0002 (full-card and under-filled HIP bf16 MFMA loops on 256 CUs)
- E13 [2026-09, gfx950, FlyDSL ?, N=3, three isolated palindromic single-op sweeps with bit-identical outputs, then one read per arm of the scored step in one session] per-shape best pid-placement tables gained +1.1 / +1.9 / +2.4 / +0.4 / +6.4 / +6.5 / +4.2 / +6.2 / +2.8 / +1.9% isolated (one more cast had no gain); in the step the table read 105.96 against 106.44 gm without it (−0.45%), QKV −1.42 (MXFP8 dual-cast quantization kernel, scored in one linear's whole training step over five Llama shapes)
- E14 [2026-09, gfx950, FlyDSL 0.2.4, N=1, isolated back-to-back A/B of the cast (A-vs-A 0.26–0.73%) against one read per arm of the scored step `gptoss_q`] the `nt` source-load hint read −2.10% isolated on the 295 MB cast; in the step, turning it off for that cast (band edge 268 → 335 MB) took `gptoss_q` from 1.2301 to 1.2001 (−2.44%), out_proj_fwd −5.0% (MXFP4 dual-cast quantization kernel inside the gpt-oss dense MXFP4 GEMM step)
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, 16 paired rounds per batch, one binary under two labels, run again on a second GPU] same-binary ratio 0.9992–1.0002 at every cell (ties); per-process |gap| 0.004–0.33%; 95% half-width of the paired ratio 0.17 / 0.22 / 0.04 / 0.07 / 0.14 / 0.16% at m 8 / 64 / 240 / 320 / 2048 / 8192 (m=64 0.19–0.46% over three processes); spread of the first 2 reads of one arm 0.22 / 0.23 / 0.12 / 0.19 / 0.15 / 0.59% against 1.17 / 0.98 / 0.24 / 0.38 / 0.74 / 0.94% for 16 reads (FP8 a8w8 GEMM N 6288 × K 7168, m 8–8192)
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] six cells, the same binary: between two labels in one batch geomean |gap| 0.009–0.051%, largest cell 0.05–0.33% (FP8 a8w8 GEMM N 6288 × K 7168, m 8 / 64 / 240 / 320 / 2048 / 8192)
- E19 [2026-10, gfx950, FlyDSL ?, N=4, arms swapped by `cp` between benches, ABBA, four reads per arm] with the swapped file never imported, B read 4823.45 against 4804.64 TF/s (+0.391%, t 2.35, permutation p 0.043); with the file live +0.331% (MXFP4 dense GEMM linear2_dgrad 16384×15360×3072; unverified)
- E20 [2026-09, gfx950, FlyDSL ?, N=?, probes on one build and shape] all-zero operands (`torch.zeros`) read 155 µs, real-data operands 205 µs, 32%; the record put data entropy at 10% and the rest on allocation history and page placement, without a controlled test (MXFP4 dense GEMM, Llama-2 70B training shapes; the probe runs are not recorded)
- E22 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, one event pair per call, warm, in a fresh process; and the graph timer with the cache flushed, run again on a second GPU] the first single-call read after the build 42.7–72.8% (median 61.7%) above the median of the next 15 calls (115 µs, 109.8–125); the process's first graph-timer reading 4.5–6.0% above the median of the next five; no IR dump (FlyDSL bf16 GEMM m 512, n 6144, k 16384)
- E23 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, warm event pairs: 50 calls in one pair against a pair and a `synchronize` per call, ten paired readings per place, run again on a second GPU] sync per call over 50 in one pair: 1.385 (256 × 256 × 1024, 12.9 µs per call; graph timer 5.18 µs), 1.392 (1024 × 4096 × 4096, 34.3 µs; graph timer 39.1 µs), 1.011, no difference (4096 × 8192 × 8192, 341 µs; graph timer 338 µs); with 300 µs of Python in the wrapper, 50 calls in one pair read 313 / 314 / 363 µs per call and sync per call 1.032 / 1.126 / 1.782 of that (654 µs at the largest) (hipBLASLt bf16 `torch.mm`)
- E25 [2026-09, gfx950, FlyDSL ?, N=2, the competitor's own API and calling convention in the same harness, 200 s warmup, 60 iterations in one event pair, best of two passes] AITER `gemm_a4w4` read 1.0–3.4% below the frozen reference column on the 12 rows over two runs, i.e. 0.966–0.990 of it (also reported as 0.966–0.992); the one per-row table kept reads 0.968–0.990; against the frozen column 10/12 rows were ahead, against measured AITER 12/12 (MXFP4 dense GEMM, 12 Llama training shapes; unverified)
- E26 [2026-10, gfx950, FlyDSL ?, N=5, both arms on one GPU, each run one process covering all eighteen rows, 10 s warmup, median of five reads of 200 iterations] 18 training GEMMs weighted by % train time went 4626.9 → 4947.4 TF/s, +6.93% as a time-weighted arithmetic mean; the time-weighted harmonic form read +8.02% (the eighteen training GEMMs of one model, 6 A6W4 forward and 12 MXFP4 rows, Primus-Turbo b484f490 against c417c70f)
- E27 [2026-10, gfx950, FlyDSL ?, N=?, closing ablation, arms swapped by `cp` with a 20 s sleep after each swap] `_mxfp4_pick_block_n` off −1.31%, `_mxfp4_pick_block_m` off −0.32%, both pinned to 256 with the rest of the change kept −3.00%, the whole change reverted −2.11% (MXFP4 dense backward GEMM, 12 training shapes, ablation dated 2026-10-11; unverified)
- E30 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed, 16 paired rounds per process, win counts over the first 9 and 11 rounds, run again on a second GPU] planted delays after a 2.9 ms GEMM: +0.28% (ratio 1.0028, no difference) 7–8 of 9, 8–10 of 11; +0.94% (1.0094, no difference) 9 of 9, 11 of 11; +2.77% (1.0277) 9 of 9, 11 of 11 in every process; nulls: the same code 2–5 of 9, 2–6 of 11; the same values on a second allocation 4–5 of 9, 5–7 of 11 there and 5–7 of 9, 7–9 of 11 on the 7.8 µs GEMM (ratio 1.0027, no difference); a `torch.cuda._sleep` delay kernel costs ~4.3 µs at small counts (hipBLASLt bf16 GEMMs m 8192 n = k 16384, m 2048 n 4096 k 7168, m 64 n 1024 k 7168)
- E32 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, a new graph captured for every reading, run again on a second GPU] slowest over fastest of 32 captures 1.002–1.006 / 1.003 / 1.006–1.008 / 1.011–1.013 at 893 / 2732 / 9397 / 16384 tokens, none 5% above the fastest; medians 339.2 / 596 / 1314 / 2065 µs; identical inputs on a second allocation: 1.0237 pooled at 893 tokens, the two GPUs disagreeing (unstable), 1.0013 / 0.9958 / 0.9990 at 2732 / 9397 / 16384 (no difference); control 0.9995–1.0001 (aiter's FlyDSL two-stage fused MoE, fp8 activations × MXFP4 weights, stage-1 tile 32 × 128 × 256, 896 experts, top 16, model dim 3584, inter dim 384)
- E33 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, per-kernel CUDA-graph timer through the bench harness, and an in-process probe on copies of the inputs at chosen offsets] bf16 GEMM, N 6144, K 16384, m=512, split-K 4: partway through a session the unchanged kernel moved from about 93.0 to 102.41 µs; swapping tensors one at a time, the K-chunk-16 build read 101.85 µs with the bench harness's B and its own A, 91.17 with its own B and the bench harness's A; in that state chunk 8 92.67 against chunk 16 101.88, over 9 copied offsets 90.24–90.85 against 90.74–91.22; a later sweep with 0 / 37 / 211 MB allocated before the inputs: chunk 32 91.44 / 91.50 / 89.96 against chunk 16 90.06 / 90.05 / 90.12 (bf16 GEMM n6144 k16384)
- E34 [2026-11, gfx950 (MI355X), rocprofv3 of torch 2.11.0+rocm10.0.0, N=5 rounds, against the in-kernel `s_memtime` clock] `GRBM_GUI_ACTIVE / 8 / duration` read 1.037–1.073× the kernel clock at 0.17–20 ms, 1.58× at 15.4 µs, 4.61× at 1.92 µs; profiled up to 2270 against 2082 MHz unprofiled; `pp_dpm_sclk` 156 MHz idle; `rocm-smi` 0.1 s after a batch 1.048–1.345× (full-card HIP VALU kernel)
- E35 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, the four-kernel call timed as one, outputs of the two arms bitwise equal, run again on a second GPU] two reads per row over one: 1.182 alone and 1.208 in the sequence at 1024 rows (16 MiB of input), 1.278 / 1.246 at 8192 rows (128 MiB), 1.279 / 1.193 at 32768 rows (512 MiB); saving of the deleted read alone against in the sequence 1.44 / 1.58 µs (1.085×), 9.49 / 8.64 µs (0.91×), 35.05 / 25.83 µs (0.73×); control 1.0002 (row-wise fp8 e4m3 cast of a bf16 tensor with 8192 columns, inside producer → cast → 4096³ bf16 GEMM → consumer)
- E37 [2026-11, gfx950 (MI355X, 1400 W cap), torch 2.11.0+rocm10.0.0, N=6 rounds, one process, arms shuffled, sysfs power and sclk] zeros instead of randn: bf16 0.863× the time, fp8 0.715×, power 1400 → 1053 / 1072 W, sclk 1606 / 1694 → 2390 MHz; a constant read as zeros; five allocation histories 0.9952–1.0031 on bf16 (hipBLASLt bf16 `torch.mm`, fp8 `torch._scaled_mm`, 4096×4096×32768)
- E38 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=7 rounds, L2-flushed graphs, only B's address moved; A-vs-A ≤ 0.52%] bf16 M 1024, N 8192, K 8192 over 11 placements of B: Triton 128×128 tiles up to +8.10%, hipBLASLt `torch.mm` within 1.53% (1.66% at M 512, N 6144, K 16384); Triton `BLOCK_K` 32 / 64 / 128, ≥ 6.3% apart, kept their order
- E39 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, one event pair over 100 replays of a one-call graph against one replay of a 100-call graph, ten paired readings per place, run again on a second GPU] one-call over 100-call per call: 3.08 / 2.73 / 1.73 / 1.245 / 1.132 / 1.043 / 1.022 at d = 0 / 1 / 2 / 4 / 8 / 32 / 64 µs; one call per graph 4.87–4.89 µs at d = 0–2 against 1.71–2.85 µs; extra per call 1.16 µs at d = 4 and 8, 1.42 µs at d = 32 and 64; control 1.0000 (one-wave Triton kernel spinning d µs on `s_memrealtime`)
- E40 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=3, a device-side counter over capture and replays, run again on a second GPU] twenty counter kernels inside `torch.cuda.graph(g)`: stream read inside the closure, or passed as `stream=` and launched on, 0 run during capture and 20 per replay; default or side stream read before capture, 20 during capture and 0 per replay, with only torch's empty-graph warning (Triton `atomic_add` counter kernel)
- E42 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, one process holding its context, one read = one event pair over ~5 ms; N=189 reads per workload, 6–8 short trials] hipBLASLt MXFP4 and FP8 `torch._scaled_mm`: the first batch after 300 s idle 0.9995 / 1.0159 of steady; trials after 3 s idle, following the 300 s idle or the load: 20 warm-up calls (7–9 ms), then reads 1 / 2 / 3+ at 0.902–0.931 / 0.955–0.979 / 0.987–1.016; a process-start calibration of 3 warm-up and 10 timed calls 0.854 / 0.915
- E44 [2026-11, gfx950 (MI355X), HIP, torch 2.11.0+rocm10.0.0, N=3, in-kernel clock of the last dispatch (`s_memtime` over `s_memrealtime` at 100 MHz) against `rocm-smi --showclocks` 0.1 s after a 200 ms batch of 10 ms dispatches, run again on a second GPU] VALU loop 2386 MHz in-kernel, `rocm-smi` 2398 MHz (1.006×, 1.003–1.008); bf16 MFMA loop 2386 / 2394 MHz (1.004×); `rocm-smi` 2400 MHz after 3 s idle; the slowest workgroup's `s_memrealtime` span 0.976 and 0.999 of the event-pair span; control 1.0004 (full-card HIP VALU FMA and bf16 MFMA loops)
- E45 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed; 'after' is the reading of [8192³ bf16 GEMM, arm, run again on a second GPU] minus the GEMM alone in the same round, run again on a second GPU] split-K 8 over hipBLASLt's own choice, alone / after: 1.112 / 1.140 at m 128 n 1280 k 32768 (31.6 µs alone), 1.056 / 1.090 at m 256 n 4096 k 16384 (50.9 µs), 1.369 / 1.347 at m 2048 n 4096 k 8192 (105.5 µs), hipBLASLt faster everywhere (bf16, split-K 8 as `bmm` over K slices plus a sum)
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, three batches per process on fresh tensors, 16 rounds each, run again on a second GPU] the same binary, batch 2 over batch 1: m=8 1.021 pooled, the two GPUs disagreeing (unstable), m=64 1.0329, m=240 0.9929, m=320 1.0115, m=2048 0.9995, m=8192 1.0023 (no difference at the last four); geomean of the six cells +0.43 to +1.54% in every batch pair, all six the same way in none; mean |movement| per cell 1.17–1.26% raw, 1.38–1.41% net of the other five cells' geomean; a same-binary pair in one batch 0.027–0.081% (FP8 a8w8 GEMM N 6288 × K 7168)
- E47 [2026-11, exact enumeration of every split, N=3, run again on a second GPU] smallest attainable p, perfectly separated arms: unpaired one-sided 0.1667 / 0.0500 / 0.0143 at 2 / 3 / 4 reads per arm, two-sided twice that; paired sign-flip one-sided 0.25 / 0.125 / 0.0625 at 2 / 3 / 4 rounds (arithmetic, no kernel)
- E48 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3 processes, graph timer with the cache flushed, 16 readings per arm, run again on a second GPU] per-process min / median of 16: 2899–2909 / 2912–2923 µs (m 8192 n = k 16384), 96.18–96.35 / 96.31–96.47 µs (m 2048 n 4096 k 7168), 7.728–7.742 / 7.792–7.798 µs (m 64 n 1024 k 7168); an arm with a planted 1% delay: paired ratio 1.009–1.010, ratio of the mins 1.008–1.010 (hipBLASLt bf16 GEMMs)
- E49 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, outputs at offsets 0, +4 KiB, +64 KiB, +1 MiB + 4 KiB, +37 MB, +211 MB in separate allocations, pre-warmed, one shared input, each output bitwise equal to the reference, run again on a second GPU] each offset over offset 0: Triton MXFP8 quantizer at 8192 × 4096 0.988 / 0.956 / – / 0.975 / 0.969, at 16384 × 14336 0.987 and 0.988 (the two GPUs disagreeing, unstable) / – / 0.994 / 0.970, at 16384 × 7168 0.9995 / 0.997 / – / 0.989 (unstable) / 0.997; HIP MXFP8 quantizer at 1792 and 16384 × 7168 0.986–1.007; PyTorch bf16 → fp8 `copy_` at the three Triton shapes 0.983–1.007; control 1.0000 (aiter's Triton MXFP8 quantizer, 64 × 64 blocks; a hand-written HIP MXFP8 quantizer; PyTorch `copy_`)
- E50 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] one-wave spin kernels of d = 0 / 2 / 8 µs read 4.35 / 4.36 / 9.03 µs (Triton kernel spinning on `s_memrealtime`)
- E51 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, every arm within the baseline's SNR (47–88 dB), run again on a second GPU] 4-wave over 2-wave time, each at its best width / pinned: m 32 n 1024 k 7168 0.944 at 8 columns / 0.945 pinned at 16; m 8 n 1024 k 7168 0.7745 at 4 / 0.9986 at 16 (no difference); m 128 n 1024 k 7168 0.926 at 16 / 1.048 at 4; m 32 n 4096 k 7168 1.050 at 16 / 0.951 at 8; m 32 n 4096 k 2048 1.018 at 16 (no difference) / 1.150 at 4; m 128 n 1024: 2 waves 25.6 µs at 4 columns, 12.5 µs at 16; 4 waves 26.8 and 11.5 µs; controls 0.9989–1.0002; aiter bf16 GEMM 17.6 µs at m 32 n 4096 k 7168 (no tuned configuration, default solution) against 19.9 µs for the best 2-wave arm, 6.00 µs at m 8 n 1024 k 7168 against 5.71 µs for 4 waves at 4 columns (FlyDSL bf16 GEMM, waves splitting K and folding FP32 partials, tiles 4 / 8 / 16 columns wide)
- E52 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed, run again on a second GPU] 2 GiB streams, bytes moved over time: fill 7.09 TB/s (7.08–7.10), `torch.sum` to fp32 5.56 TB/s (5.49–5.62), copy 5.15 TB/s (5.14–5.16, read and write counted)
- E53 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, 16 paired rounds, every arm 90–92 dB SNR against the baseline, run again on a second GPU] over BASE at m 512 / 1024 / 2048 / 4096 / 8192 / 16384: K-walk start spread over the XCDs off 1.185 / 1.139 / 1.062 / 1.009 / 1.004 / 1.008; epilogue under the last half K step off 1.000 / 1.014 / 1.013 / 1.000 / 1.000 / 1.030; both off 1.185 / 1.143 / 1.072 / 1.009 / 1.003 / 1.036; both-off price minus the sum of the one-off prices +0.11 / −1.05 / −0.38 / −0.04 / −0.03 / −0.10% per paired round; BASE against BASE 0.9998–1.0002; BASE 6.79 / 9.00 / 13.65 / 21.96 / 41.75 / 77.61 µs (FlyDSL bf16 GEMM N 3072 × K 1024, four-wave tiles over the whole K)
- E54 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, seven labels of the same code in one call, then a fresh two-arm call, run again on a second GPU] best of six identical attempts over the reference as banked +0.05 / +0.07 / +0.05% (pooled 1.0006, no difference), re-measured −0.01 / +0.01 / +0.06% (1.0002, no difference) (the GEMM of E53 at m 2048, 13.65 µs)
