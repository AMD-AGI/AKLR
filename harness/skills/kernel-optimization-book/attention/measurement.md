---
title: "Attention — measuring a change: steady state, rulers, zero points, FLOP accounting, host-bound shapes"
kind: method
lever: attn_measurement
ops: [attention, mla]
gens: [gfx950]
dtypes: [bf16, fp8]
regimes: [many query rows, dQ dK dV, few query rows, launch-bound, kernel-A/B]
flydsl: 0.3.2
sources:
  - cases/fp8_paged_mqa_logits.md
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/mla_one_query_fp8_pool_96_heads.md
  - cases/mla_varlen_many_query_rows.md
  - cases/paged_gqa_attention_triton_16_heads.md
---

# Measuring an attention kernel change

> Shared protocol (rulers, arm order, warm-up, noise floors, statistics): `../gemm/measurement.md`. This card is what
> attention adds.

## Route here when
- Building or reading an attention benchmark or scorer; a delta under ~1%, a noisy cell, rulers disagreeing.
- Reporting TF/s for a causal, windowed, fp8 or sparse kernel.

## 1. Hot steady state
- **No sleep between repetitions on a small workload.** *(field, E1)* A B=1 backward read 1024 TF/s cold and 727–969
  with `sleep(0.3)` between calls: a 40% swing that buried a 5–14% gap.
- Warm until a second pass matches the first (`../gemm/measurement.md` §3); median of ≥7 back-to-back repetitions.

## 2. The bench mirrors the deployment
- **Each arm at its own best configuration** (`../gemm/measurement.md` §7). Attention form of the trap: the bench calls
  the builder with defaults while the launcher passes other `block_kv`, `waves_per_eu`, LSE folding. *(field, E3)* 1.3–1.4%
  on the same code. Make the builder's defaults the deployed values.
- **Time the baseline as the framework calls it.** Work the framework does once a step and reuses across layers
  (positions, tracking indices, metadata), a copy it never makes (`.contiguous()` on a strided slice), a path it takes
  only at some widths, or eager ops it fuses inflate the speedup: prepare per-step work outside the timed call and pass
  the views and paths the framework passes.

## 3. Zero points and guards
Guard cells (unchanged by the candidate, scored `min(ratio, 1)`):
- **The guard geometric mean is the session's zero point; decide on `raw / guard_geomean`.** *(field, E4)* Identical guard code
  swung 1.8% across runs, same sign across three shapes; the corrected value matched an independent re-measurement within 0.26%, the raw one ranked
  two configurations backwards.
- The corrected value carries about ±0.5% *(field, E5)*: a difference under ~0.8% needs two sessions agreeing in sign.
- **A hard cap is a one-sided tax.** *(field, E6)* A guard spread 3.2% on identical code; capped, it only subtracted. Set the cap tolerance at or above the guard's measured spread.
- **Check for two modes before choosing an estimator.** *(field, E7)* A 0.57 ms window cell read 0.567–0.574 or
  0.634–0.642 ms, nothing between. For a bimodal cell use the minimum over ≥12 processes; a guard in the high mode
  costs the score ~1.5%.

## 4. Isolation and arm order
- **One process per workspace-heavy (dQ/dK/dV) cell.** Allocator state from the previous cell sets the time.
  *(field, E8, E9)* One cell read 11.23 and 6.64 ms by what ran before it, `empty_cache()` did not help; a process per
  cell cut the swing from up to 70% to 0.29–2.50%.
- Arm order and palindromes: `../gemm/measurement.md` §2.
- **A ratio ruler between arms sharing a body (`bf16_ms / fp8_ms`) does not credit body changes**; fork the body per arm
  if that is intended.
- **An in-process kernel ruler reads larger than the end-to-end score.** *(field, E10)* +1.3% against +0.8% for one
  forward change.

## 5. FLOP and byte accounting
- **Numerator = mathematically required work.** O (QK and P·V): `4·B·Hq·Sq·Skv·D × attended fraction`; dQ, dK, dV: 2.5×
  that. Square causal: `10·B·Hq·S²·D·(1 − (S−1)/(2S))`; a `(W, 0)` window attends about `(W+1)/S`. Rectangular and
  windowed shapes need the real fraction.
- Issued work beyond the convention (a deterministic two-kernel backward issues 7 GEMM-equivalents for 5) is not
  credited; use the gap as the redundancy ratio of `workflow.md` Step 3.
- **Lower precision shrinks the denominator, not the numerator.** Produce every quantised byte inside the timed region:
  *(field, E11)* with Q/K quantisation inside the clock, an fp8 backward that had "won" three times read 0.58× of bf16.
- **A gather-bound kernel is priced in logical bytes** (rows × row width), against measured bandwidth for the same
  access pattern, not FLOP peak or a stream copy.

## 6. Small shapes, the host and the launcher
- **Every `torch.zeros`/`ones`/`full` placeholder is a kernel launch; `torch.empty` is not; `torch.tensor([...])` is a
  host-to-device copy.** *(field, E27)* *(field, E14)* An unread `torch.zeros(1)` cost a 4.6–5.6 µs fill per backward
  call, ~0.4% of 1.22 ms. Look for `fill_`/`zero_` rows in the profiler.
- **For 20–200 µs kernels, `synchronize()`-bracketed wall time is not a kernel ruler.** *(field, E15)* ~27 µs of host
  time turned a 16.8% kernel gap into 38%. Rulers, worst to best:
  1. `synchronize()`-bracketed wall time;
  2. events without a graph measure the launch rate (a 21 µs kernel read 33.9 µs) *(field, E16)*;
  3. the same configuration across processes (12.9% range) *(field, E17)*;
  4. ~20 calls in one HIP graph, events, ABBA in one process, 75 s warm-up (under 0.3% spread) *(field, E18)*; or
     `rocprofv3 --kernel-trace`.

In FlyDSL: `../flydsl/attention.md` § measurement §6.

## 7. Cache hygiene
- Clear or isolate the JIT and autotune cache across code versions *(field, E19)*; discard the first pass in a fresh
  cache (compile and autotune).

In FlyDSL: `../flydsl/attention.md` § measurement §7.

## 8. Coverage traps
- **A single scored shape gets traded against the others.** *(field, E20)* Scoring only full causal, one round bought
  +1.8% there and −12% with a window; on a 3:1 window mix it lost. Close on all shapes × mask modes weighted by the
  deployment mix; align the other levers for a regime (`workflow.md` § Rules that save rounds) before gating on it.
- **Weight cells by share of step time.** *(field, E21)* Full causal was 92% of the step; an equal-weight geomean
  rewarded a 12% window cut that did not move the step.
- **A shared file is not a shared gain.** *(field, E22)* 40 rounds gained 19.3% on D=128 while D=64 in the same file went
  997.2 → 990.0 TF/s behind `D == 128` gates. Measure unscored variants; a zero delta means a gate.
- **Log the dispatch path per cell before claiming "no regression".** A full-sequence window becomes full causal; a
  framework's default backend may not be your kernel.
- **Benchmark per-request lengths and pool sizes must reach every branch.** A paged decode fast path for one KV length
  beat aiter only on sizes with that length (`../pitfalls/degenerate_points.md`).
- **Read each arm's time along the batch axis before a speedup.** A standout ratio is as often a step in the baseline:
  fp8 paged MQA logits' 1.45 at batch 16 was aiter's 136.3 us (`../cases/fp8_paged_mqa_logits.md` § Result, E13).

## 9. Helper kernels in concurrent traces
- **Do not price a helper by trace duration while it runs beside the main body.** *(field, E24)* A reduction at 2.1 TB/s
  in the trace ran 5.4–6.2 TB/s alone, at the stream floor.
- Read per-call min and max first. *(field, E25)* A delta kernel ran 28.1 µs alone and 59.8–1527 µs beside an
  occupancy-1 body: CU starvation, not extra work.
- **Kernel-time share is not wall share.** *(field, E26)* A helper at 14.95% of summed kernel time; all exposed helper
  time was 1.9% of wall at B=4. Rank by exposed time; fusion pricing in `gradients.md` §7.

## Related
`../gemm/measurement.md` · `attribution.md` · `correctness.md` · `split_kv.md` §8 · `../flydsl/debug-flydsl-kernel.md`

## Evidence

- E1 [2026-07, gfx950, FlyDSL ?, N=?, B=1 bench: cold start, `sleep(0.3)` between calls, continuous load] 1024 TF/s cold, 727–969 with the sleep, between them under continuous load: a 40% spread over a 5–14% gap; repeat count not stated, unverified (hd64 deterministic attention backward, B=1)
- E3 [2026-07, gfx950, FlyDSL ?, N=?, tuning run score: full-backward conv TF/s] bench built with the deployed `fold_lse` moved unchanged kernels 856.8 → 868.5 TF/s (+1.37%); full bench-vs-deployment gap 1.4% (hd64 attention backward, Primus-Turbo `flash_attn_bwd.py`, Sq=Skv=16384, B=1)
- E4 [2026-09, gfx950, FlyDSL 0.2.4, N=7, same-process ABBA against a frozen copy of the kernel, guard cells scored `min(ratio, 1)`] guard geomeans +0.52 / +0.35 / +0.87 / −0.26 / −0.94 / −0.20 / +0.15% on byte-identical guard code (1.8% swing, three shapes same direction); corrected 1.0183 / 1.0117 against independent 1.0195 / 1.0143 (within 0.26%), raw 1.0158 / 1.0170 ranked backwards (gpt-oss D=64 attention backward, S=8192, causal; guards one D=64, two D=128 shapes)
- E5 [2026-09, gfx950, FlyDSL 0.2.4, N=?, as E4] corrected value noise about ±0.5% (guards' resid 0.4–2.1%); keep threshold: two sessions agreeing in sign under 0.8%
- E6 [2026-08, gfx950, FlyDSL ?, N=8, tuning run score with the guard legs capped at 1.0] guard `l70b` spanned 2.6087–2.6917 (3.2%) over eight runs on byte-identical D=128 code; no real regression caught in 17 rounds, every edit carrying a `D == 64` term (`l70b` = B=1, Hq=64, Hkv=8, S=8192, D=128, causal)
- E7 [2026-08, gfx950, FlyDSL ?, N=24, 24 independent processes on one binary] modes 0.567–0.574 and 0.634–0.642 ms, none between (+11.4%); min-of-N, N ≥ 12 adopted; a high-mode guard costs about 1.5% (gpt-oss-20b attention backward `gptoss_swa`, window 128)
- E8 [2026-08, gfx950, FlyDSL ?, N=3, the tuning run bench: eight cells, min of 40 per cell] in one process `d128_hq64_b2` read 11.23 and 6.64 ms on identical code, `gptoss_swa` 0.551 alone vs 0.590 ms after `gptoss_full`, `empty_cache()` no help; one process per cell: 0.29–2.50% over three runs (gpt-oss attention backward cells)
- E9 [2026-08, gfx950, FlyDSL ?, N=?, ?] inherited allocator state moved a cell up to 70%; one process per cell: 0.29–2.50% (as E8)
- E10 [2026-09, gfx950, FlyDSL ?, N=3–5, in-process ruler with A-vs-A control, 5 sessions, against the bench 3 before / 3 after] one change read +1.52 / +1.28 / +1.21 / +1.30 / +1.45% in-process and +0.82% on the bench (`cand_ms` 2.04458 → 2.02786) (gpt-oss D=64 attention forward, `K_HEAD` 3→2 with 10 scheduling anchors)
- E11 [2026-09, gfx950, FlyDSL ?, N=?, `geomean(bf16_ms / fp8_ms)`, two cells, arms alternated in one process, all E4M3 bytes produced in the timed region] zero point 0.5804 (5.2008 / 8.8679 = 0.5865 and 2.5842 / 4.4999 = 0.5743 ms); with Q/K quantisation outside the clock, three tuning runs had netted about +0.7% (gpt-oss D=64 attention backward, B=4 and B=2)
- E14 [2026-09, gfx950, FlyDSL 0.2.4, N=?, kernel trace, torch profiler, paired wall ruler] `torch.zeros(1)` cost a 4.6–5.6 µs `vectorized_elementwise_kernel` per backward call (profiler `aten::zeros/zero_/fill_` 2.0 µs); removing it: 0.40% of wall at B=1 (1.22 ms) and 0.19% at B=2 (gpt-oss D=64 attention backward)
- E15 [2026-09, gfx950, FlyDSL ?, N=?, `synchronize()`-bracketed wall vs GPU time] a 16.8% GPU-time gap read 38% on wall through ~27 µs host time per call; three false scaling conclusions (sparse-MLA decode, GLM-5.2 TP4: H=16, topk=2048, fp8 KV)
- E16 [2026-09, gfx950, FlyDSL ?, N=?, CUDA-event timing without a graph] a 21 µs kernel read 33.9 µs and two arms read 0.06% apart whatever their GPU work (as E15)
- E17 [2026-09, gfx950, FlyDSL ?, N=?, the same configuration repeated across processes] range 12.9% (as E15)
- E18 [2026-09, gfx950, FlyDSL ?, N=?, 20 calls captured in one HIP graph, event timing, ABBA in one process, 75 s warm-up] spread under 0.3 percentage points, sparse-MLA decode producer, seq 48–96, topk 2048 (aiter f01257989)
- E19 [2026-08, gfx950, FlyDSL ?, N=?, ?] a JIT/autotune cache carried across code versions changed the readings; no figure recorded (gpt-oss-20b attention backward cells)
- E20 [2026-07, gfx950, FlyDSL ?, N=?, ?] GQA sharer-merge round scored on full causal only: full causal +1.8%, windowed −12%; lost on the 3 windowed : 1 full mix (hd64 attention forward; reported 2026-07-30, unverified; mix in Primus-Turbo e93fc062)
- E21 [2026-08, gfx950, FlyDSL ?, N=?, `step_ms = 12 × (gptoss_full + gptoss_swa)`, min of 40, process per cell] full causal 72.15 ms (92%), window 6.61 ms (8%) of 78.76 ms; equal-weight geomean read 1.059 for an unmoved step (window −12%, full +1.3%, sum +0.1%) (gpt-oss-20b attention backward, B=4, S=8192, D=64, window 128)
- E22 [2026-08, gfx950, FlyDSL ?, N=?, process per cell] 40 rounds took D=128 of `flash_attn_bwd.py` 857 → 1022 TF/s (+19.30%) while `d64_gptoss_b4` went 997.2 → 990.0; opening the a16 `D == 128` gate to D=64 (plus two knob re-prices) scored +6.36% (gpt-oss attention backward)
- E24 [2026-09, gfx950, FlyDSL 0.2.4, N=?, concurrent trace vs fold launched alone] 4-slot dK/dV fold: 670 MB in 317 µs = 2.1 TB/s in the trace; alone 5.40–5.55 TB/s (deployed shape) and 6.15–6.16 TB/s (widest tile); HBM stream floor 5.95–6.2 TB/s (gpt-oss D=64 attention backward, `_reduce_dkdv_slots`, B=4)
- E25 [2026-09, gfx950, FlyDSL 0.2.4, N=?, rocprofv3 `--kernel-trace --stats`, per-call min and max] odo (delta) kernel: 203 MB in 28.1 µs serially (7.2 TB/s) at B=1/2; 59.8 (min) to 1527 µs (max) per call beside the dkdv body at B=4, same bytes (gpt-oss D=64 attention backward)
- E26 [2026-09, gfx950, FlyDSL 0.2.4, N=?, kernel trace: summed-kernel share vs exposed time] odo 14.95% of summed kernel time at B=4; exposed helper time (odo, lset, tail fold) 3.9% of wall at B=1 (1.22 ms) and 1.9% at B=4 (gpt-oss D=64 attention backward)
- E27 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=50, `torch.profiler`, 50 constructions per form after 5 warm-up] dispatches: `torch.zeros(1)`, `torch.ones(1)` and `torch.full((1,), …)` one fill kernel each; `torch.empty` and `torch.zeros(0)` none; `torch.tensor([0])` one host-to-device copy
