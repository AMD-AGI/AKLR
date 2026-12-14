---
title: "Attention — attribution: the true clock, which counter ranks which change, stall pools and probes"
kind: method
lever: attn_attribution
ops: [attention, mla]
gens: [gfx950]
dtypes: [bf16]
regimes: [many query rows, dQ dK dV, few query rows, occupancy-1, power-capped]
flydsl: 0.3.2
---

# Attributing an attention kernel's time

> Counters propose; probes decide. This card adds what attention bodies taught on top of `../gemm/attribution.md`
> (probes, arms, margins, the wave-cycle budget, untrustworthy readings), which it does not repeat. Trace capture is
> in `../profile.md`. Use `*(field, E<n>)*` numbers for direction and order of magnitude, not as targets.

## Route here when
- You are about to rank candidates for an attention body and need the counter that can see the change.
- A counter reads "LDS-bound", "latency-bound" or "X% waiting" and you are about to spend a round on it.
- A probe priced a pool and the built change did not deliver it.

## 1. Measure the real clock first
- Derive sclk from `GRBM_GUI_ACTIVE / 8 XCDs / dispatch duration` (`../gemm/attribution.md` §4). A `rocm-smi`
  sample can land after the kernel finished and report the idle 158 MHz *(field, E1)*.
- Profiling did not lower the clock on a power-capped MFMA microbenchmark; the first dispatches after idle read low
  (1.60–1.90 against ~2.02 GHz) with or without it *(field, E30)*, so ~1.82 GHz under counter collection against
  ~2.07 GHz sustained *(field, E2, E3)* does not show a profiler effect. Warm the card first, and compare arms under the same collection mode and run length.
- The bf16 MFMA roofline is `256 CU × 4 SIMD × 1024 FLOP/cycle × sclk`; at the nominal clock utilisation reads ~20%
  low *(field, E4)* and turns "energy-bound" into "room left".

## 2. Which counter ranks which change

| Change | Rank it with | Blind counters |
|---|---|---|
| grid, dispatch order, XCD placement, bytes | wall time; `SQ_WAIT_ANY` to cross-check | L2 hit rate; `SQ_VALU_MFMA_COEXEC_CYCLES` under a remap |
| schedule of an occupancy-1 body (anchors, fences, hoists) | `SQ_WAVE_CYCLES`; `SQ_WAIT_INST_LDS` to explain, not to rank | MFMA busy |
| the same instructions in a new order | wall time, with sclk at the power cap (§8); `GRBM_GUI_ACTIVE` to cross-check | `SQ_VALU_MFMA_COEXEC_CYCLES` (§8), `SQ_VALU_MFMA_BUSY_CYCLES`, `SQ_ACTIVE_INST_VALU` |
| MFMA atom at the power cap | wall, sclk and power together | MFMA busy, MFMA utilisation |
| an `iglp_opt` strategy or a software-pipelining choice | wall time; `SQ_WAVE_CYCLES` or `SQ_WAIT_ANY` to cross-check | instruction and register counts |

- **Grid and placement:** across XCD maps the L2 hit rate ranged 74–96% with no wall difference *(field, E31)*; a
  grid order that cut `SQ_WAIT_ANY` 4.1% ran 1.98% slower *(field, E43)*.
- **`SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` is a constant** (16.000 for `v_mfma_f32_16x16x32_bf16`, across nine
  arms spanning 76% in wall) *(field, E5)*: it cannot see energy, order or cover.
- **An atom swap at the cap moves the clock:** 16x16x32 against 32x32x16 read MFMA busy identically; the wall was 9.2%
  slower with sclk 10.6% higher *(field, E32)*.
- **Occupancy-1 body scheduling:** `SQ_WAVE_CYCLES` repeats within 0.20–0.64% A-vs-A *(field, E6)*, a wall median of 210 calls
  within 0.34% *(field, E33)*; rank with it,
  every arm profiled in the same position. `SQ_WAIT_INST_LDS` fell 4% on a move 3% slower *(field, E33)*: explain
  with it, do not rank. Close with the benchmark.
- **`iglp_opt` strategies: rank by wall time.** Co-execution ranked one body's three in wall order *(field, E8)* but
  a microbenchmark pair 3.3% apart the wrong way round *(field, E34)*; −351 instructions on the dkdv body was worth 0.0%
  *(field, E9)*.
- **Normalise before comparing:** MFMA busy and coexec count cycles, `SQ_ACTIVE_INST_VALU` and `SQ_WAVE_CYCLES`
  quad-cycles (multiply by 4); all are summed over SIMDs, all but coexec over waves too *(field, E35)*.
- **Do not copy a co-execution target from another kernel:** 19.2% on a dkdv body against 48.1% on a forward came
  mostly from sibling waves (resident-wave proxy 7.7 against 31.5) *(field, E10)*. Derive it from your body's pipe
  arithmetic.

## 3. The stall pool
Split the timeline into `busy_union = MFMA% + VALU% − coexec%` and `neither = 1 − busy_union`. For a target
speed-up X with co-execution unchanged:
```
stall' = 1/X − (MFMA% + VALU% − coexec%)    # as a share of today's timeline
```
- A dkdv body at 44.0 / 36.4 / 8.5 (neither 28.1%) needed stall cut to 14.7% for 1.155× *(field, E11)*. Price the
  stall pool and the reachable co-execution before choosing a route.
- Report overlap headroom as `busy_union` shrinking to the larger pipe with waits unchanged (an estimated 1.39× there), not
  `(MFMA% + VALU%) / max` (1.83×), which assumes zero waiting.

## 4. Wait counters are not the bound
- `SQ_WAIT_ANY` counts wave-cycles, not idle SIMD cycles: use `WAIT_*` to name the dependency, not as a
  recoverable percentage (nor `MfmaUtil` 66% as "34% left"). At 22% `SQ_WAIT_ANY`, deleting every wait of one class
  per arm moved wall ≤2.6% in total *(field, E12)*.
- MFMA busy (summed over 4 SIMDs) against `SQ_LDS_IDX_ACTIVE` (per CU) does not clear the LDS port
  (`../gemm/attribution.md` §6; 4× is only parity per SIMD): a HIP read → wait → MFMA loop at 6×
  still ran 1.25× faster with its LDS reads halved *(field, E36)*. Price the LDS with a halve-the-reads arm.

## 5. Probe discipline
Subtractive arms give a ceiling, additive arms a marginal price; they can disagree in sign
(`../gemm/attribution.md` §2–§3). What attention bodies add:
- **Do all three layers in one go:** addresses out of bounds (memory only) → instructions and their consumers removed
  → next stage removed. A "skip the store" arm also dead-code-eliminated the GEMM feeding it (6.78 → 5.70 → 4.91 →
  4.18 ms); the middle arm alone overstated bytes by 72% *(field, E13)*.
- **Keep the consumer chain alive:** deleting 32 exps also deleted 4 MFMAs and 16 converts, +8% → +21.6%
  *(field, E14)*. Check an opcode histogram for every subtractive arm.
- **A deletion ceiling is not a hiding gain:** skipping the K/V DMA showed 8.7%; the built prefetch lost 4.3–4.7%
  (LDS contention) *(field, E15)*. Split a cost into throughput and latency first; only latency can be hidden.
- **Illegal subtraction overstates:** all barriers → a scheduling fence read +3.77% at B=1; the legal 16 → 9 barriers lost
  1.2–1.7% (`lds.md` §9) *(field, E16)*.
- **Price a synchronisation family at N, N/2 and 0:** 2 → 1 barriers gained 0.12–0.18%, → 0 lost 0.25%
  *(field, E17)*; both 2 → 1 arms broke a real dependency, so they are bounds; the legal form doubles the LDS buffers.
- **A price expires when the code around it changes:** one barrier priced 0.97% inside `sched_barrier(0)` fences,
  within ±0.25% once they were relaxed *(field, E18, E17)*. Re-measure on the current tree.
- **Pick a probe direction that does not spill:** removing a row-sum MFMA run spilled in six arms; running it twice
  was register-neutral and priced it at 4.4%, not its 11% pipe share *(field, E19)*.

## 6. The stall census
One arm per wait source: remove exactly one source, keep the consumer graph and the MFMA and exp counts, pass an ISA
gate (opcode histogram, spill, VGPR), bracket the arms with same-binary controls.
- Pools need not add: two deletions together saved 0.95× their sum at the cap and 1.14× below it *(field, E37)*.
  Measure the combined arm.
- One forward ranked exp 7.8% > LDS reads 5.8% > K/V DMA 3.95% > per-workgroup cost 1.4% > grid ≤0.2% > rendezvous
  ≤0.25%; no counter had suggested that order *(field, E20, E17)*.
- An arm whose whole ISA (operands and descriptor included) equals the base's is the same kernel; an opcode-only hash
  is not enough (arms hashing equal ran 11.8× and 2.8× slower) *(field, E38)*.

## 7. Cycles to wall
- **The conversion rate is not fixed:** +4.04% cycles cost 3.69% wall *(field, E21)*; −1.4% cycles without removing
  work returned 8–17% of it *(field, E22)*; one change each, of different kinds, so direction is not separated from
  kind. Measure the rate on your own kernel before pricing a cycle-only
  candidate.
- Do not discount a number already measured in wall time: that turned an 8.7% pool into 2.5% *(field, E23)*.

## 8. At the power cap
- **At ≥99% TBP, wall ≈ total energy / TBP;** a pure reorder can still change the energy. Five reorder arms all fell
  1.46 to 3.39% below the deployed order; one instruction-identical pair: coexec −9.86%, sclk +3.6%, 1.87% slower
  *(field, E24)*.
- **Three price classes**, each from a few arms on one forward: deleting work gained 8.7% *(field, E23)*; deleting cycles without work returned 8–17%
  *(field, E22)*; reorders read up to 3.4% slower *(field, E24)*. Low co-execution does not fix a reorder's price:
  on a backward at 17% coexec / MFMA busy reorders read 0.97% slower to 1.33% faster *(field, E25, E29)*, on a
  microbenchmark 4.8% slower to 8.8% faster than the lowest-coexec order *(field, E40)*. Measure a reorder rather than assume its class's price.
- **A slower arm clocks higher** (4.4% slower, sclk +3.9%) *(field, E19)*: count an energy win only when wall and
  clock improve together.
- **Exp is not the expensive instruction:** removing 64 `v_exp_f32` gained 8.7% *(field, E23)*, but on a HIP microbenchmark, per pipe cycle an
  exposed exp cost 0.74× and a shadowed one 0.32× an MFMA *(field, E41)*. Rank by measured wall at the cap; whether a
  byte change is a cycle or an energy change must be measured (`grid_dispatch.md` §9).
- **An occupancy gain is paid back as clock, partly or in full:** 2.985 → 3.978 waves per SIMD, together with a K/V
  LDS read change, gave sclk −3.3%, 0.5% faster *(field, E26)*; in a microbenchmark, four of six one-wave steps at the
  cap gave back 24–51% of the cycle saving, two all of it *(field, E42)*. Report sclk with
  every occupancy candidate.

## 9. Per-kernel additive probes
Run the compute-additivity probe (`../gemm/attribution.md` §1) on each kernel of an operator: added MFMA work was
fully hidden in a sparse-MLA prefill kernel (0.1%) but quadrupled PV MFMAs made the same family's decode producer 7% slower
*(field, E27)*.

## 10. Budget arithmetic for "hide it under the MFMAs"
- Pipe cycles, issue block and VALU shadow per atom are in `mfma_layout.md` §1, exp rates in `softmax.md` §1: 8
  shadow cycles per 16x16x32 and 24 per 32x32x16, shared by every wave on the SIMD; an exp uses them twice as fast as
  a multiply and never runs beside other VALU work.
- Check a per-class model against `SQ_ACTIVE_INST_VALU` first: only the 8-cycle exp fit a backward body's counter within 1% *(field, E28)*.

## Related
`../gemm/attribution.md` · `workflow.md` · `measurement.md` ·
`schedule_sync.md` · `../profile.md` § kernel-trace-analysis

## Evidence

`FlyDSL ?`: the run did not print its FlyDSL version. A sign on a wall-time change is the record's own. E30 to E42 are
standalone runs on MI355X, not tuning-run rounds. Every workload is an attention kernel unless the line names a
microbenchmark.

- E1 [2026-09, gfx950, FlyDSL 0.2.4, N=?, `rocm-smi` sampled while a short benchmark ran] `rocm-smi` read the idle 158 MHz because the JIT-cached kernel had already finished; `GRBM_GUI_ACTIVE ÷ 8 XCD ÷ dispatch time` gave ~1823 MHz (gpt-oss D=64 attention backward, Hq=64, Hkv=8, S=8192, causal, cell b4)
- E2 [2026-09, gfx950, FlyDSL 0.2.4, N=?, rocprofv3 `--pmc`, clock derived from `GRBM_GUI_ACTIVE`] 40,318,962 cycles per dispatch ÷ 8 XCD = 5,039,870 cycles in 2.764 ms ⇒ ~1823 MHz under counter collection (same kernel and round)
- E3 [2026-09, gfx950, FlyDSL 0.2.4, N=8, sustained load (20000 / 80000 calls), sclk and socket power sampled 8 times, no profiler] b4 2070 ± 10 MHz at 1399 ± 2 W, b1 2072 ± 4 MHz at 1400 ± 2 W; the record calls the 1823 MHz figure a profiling artefact (same kernel, cells b4 and b1)
- E4 [2026-07, gfx950, FlyDSL 0.2.2, N=?, sclk and power read under sustained load] under load 1713 MHz at 1346 W (96% of the 1400 W limit): the on-clock bf16 peak is 1796 TF, not the nominal 2177 TF, so 1132 TF is 63% utilisation, not 51% (hd64 attention forward, Sq=Skv=16384, B=1, full causal)
- E5 [2026-09, gfx950, FlyDSL ?, N=?, rocprofv3 `--pmc`] `SQ_VALU_MFMA_BUSY_CYCLES` / `SQ_INSTS_MFMA` = 6.7686e9 / 4.2303e8 = 16.000, bit-identical in nine arms (`g2_hs`, `g3d`, `g3_sb` settings) whose wall spanned 76% (FlyDSL dualwave_swp attention backward, D=128 cell, bf16, causal)
- E6 [2026-09, gfx950, FlyDSL ?, N=3–5, A-vs-A on an unchanged tree: 5 PMC samples, 3 bench runs] `SQ_WAVE_CYCLES` 0.20–0.64%, `SQ_WAIT_INST_LDS` <0.1%, the bench score 0.62% (3-run range) (same tuning run)
- E8 [2026-08, gfx950, FlyDSL ?, N=?, rocprofv3 PMC, three builds differing only in the `iglp_opt` id] `MFMA_BUSY` bit-identical; COEXEC / MFMA busy 19.24 / 15.55 / 14.60% in the known wall order, while the wall separated them by 0.85% against a 0.8% noise floor (d64 attention backward with fp8 operands, dkdv kernel)
- E9 [2026-08, gfx950, FlyDSL ?, N=?, tuning run bench, single-variable arms] −351 instructions / −234 shuttle / −8 dwords / spill 1→0 = 0.0% (same kernel)
- E10 [2026-08, gfx950, FlyDSL ?, N=?, rocprofv3 PMC, one trace] dkdv COEXEC / MFMA busy 19.2% against 48.1% for the forward kernel in the same trace; `SQ_WAVE_CYCLES / SQ_BUSY_CYCLES` 31.5 for the forward against 7.7 for dkdv, a 4-wave body at occupancy 1: a proxy for comparing the two kernels, not a count of resident waves (same kernel and round as E8)
- E11 [2026-08, gfx950, FlyDSL ?, N=?, rocprofv3 PMC] dkdv MFMA busy 44.0%, VALU busy 36.4%, coexec 8.5% ⇒ busy-union 71.9%, 28.1% in pure wait, perfect overlap 1.39× (computed). The stall each route to 1.155× needs (5.2924 → 4.5813 ms; 0.281 → 0.147 of the timeline with coexec unchanged; with coexec doubled to 0.170 the stall must still fall 17%) is arithmetic on this triple (same kernel and round as E8)
- E12 [2026-09, gfx950, FlyDSL ?, N=?, subtractive arms bracketed by same-binary controls (drift d64 +0.00%, d128 −1.06%)] `SQ_WAIT_ANY` 22%; deleting all `vmcnt` waits −0.27% / −0.32%, all `lgkmcnt` +0.68% / +0.10%, all `s_barrier` −2.32% / −0.27% (d128 / d64): all waits together ≤2.6% of wall (FlyDSL dualwave attention forward, D=128 and D=64 cells)
- E13 [2026-08, gfx950, FlyDSL ?, N=?, tuning run bench (~75 s)] fused body 6.78 ms; stores aimed at an out-of-bounds SRD 5.70; stores and GEMM3 removed 4.91; the reduce also removed 4.18 ms; a single-layer probe books 72% of the compute time as bytes (gpt-oss fused attention backward, D=128, Hq64/Hkv8, Sq=Skv=8192, B=2, THD, full causal)
- E14 [2026-07, gfx950, FlyDSL ?, N=?, ?] deleting 32 exps also deleted 4 MFMAs and 16 cvts and inflated the probe from +8% to +21.6%; unverified (hd64 attention forward)
- E15 [2026-07, gfx950, FlyDSL ?, N=?, ?] skipping the per-tile K/V DMA (tile reused) +8.7%; the built double-buffered prefetch (LDS 16→32 KB, occupancy unchanged) −4.3~4.7%; unverified (Meta hd64 attention backward, dq kernel, fast-exp path)
- E16 [2026-09, gfx950, FlyDSL 0.2.4, N=?, the tuning run's per-cell ruler against the session zero point] all barriers replaced by `sched_barrier(0)` (wrong result) +3.77%, the B=1 cell of a probe that read ×1.0377 / ×1.0336 / ×1.0020 at B=1 / 2 / 4; 8 barriers added (`HS_WAR_BAR`, everything else unchanged) b1 1.0160 / 1.0151 = −0.78 / −0.87% ⇒ 0.10% per barrier; legal `qdo_ring` 16→9 barriers (registers held, SNR 48.7–49.2 dB) b1 −1.73% / b2 −1.63% / b4 −1.20% (gpt-oss D=64 attention backward, a16 dQ path, occupancy 1, 4 waves)
- E17 [2026-09, gfx950, FlyDSL ?, N=2, sustained b4 ruler (≥14 s, 26 samples, 4 burn arms, same-binary controls bracketing)] barriers per iteration 2→1: +0.1236% / +0.1841% (two sites); 2→0: −0.2472%; deleting either single barrier dropped `snr_fwd` 51.7 → 23.0 dB; the legal form doubles the LDS buffers 2 → 4 (68096 B/WG) (gpt-oss D=64 attention forward)
- E18 [2026-08, gfx950, FlyDSL ?, N=3, palindromic, one process per arm, ISA-gated] once the `sched_barrier(0)` fences around `s_barrier` were gone, deleting both hot-loop barriers read +0.10% (3/3), against +0.97% per barrier recorded on the same kernel before (round 5) (gpt-oss D=64 attention forward)
- E19 [2026-09, gfx950, FlyDSL ?, N=2, replicated in reversed order at a pinned 1400 W] `dup` (each row-sum MFMA run twice on the same accumulator, register-neutral): MFMA pipe 1152 → 1280 cycles (+11.1%), 1.9182 ms (−4.4%) at 1684 MHz (+3.9%); six rounds of removal arms all spilled (93/94/101/118/198/217) (gpt-oss D=64 attention forward)
- E20 [2026-08, gfx950, FlyDSL ?, N=3, palindromic arms bracketed by controls, one process per arm, ISA-gated] stall census: K/V DMA +3.95% (3/3), LDS reads 5.8% (V 3.6 / head-K 1.54 / tail-K 0.64), exp/trans 7.8%, fixed cost 1.4%, grid ≤0.2%, rendezvous 0.10% (same kernel)
- E21 [2026-09, gfx950, FlyDSL ?, N=?, controlled pair, PMC, sclk and power beside the wall] a duplicated K/V DMA (`buffer_load` 4 → 8, ISA otherwise identical): `SQ_WAVE_CYCLES` +4.04%, wall 1.8353 → 1.9030 ms (−3.69%), sclk 1625 → 1620 MHz at 1400 W, MFMA busy bit-identical (same kernel)
- E22 [2026-09, gfx950, FlyDSL ?, N=?, scored ruler with bracketing controls; sustained probe] `kh1,nf1`: `GRBM_GUI_ACTIVE` −1.435%, wall +0.12% (scored) / +0.24% (sustained) ⇒ 8–17% paid back (gpt-oss D=64 attention forward)
- E23 [2026-09, gfx950, FlyDSL ?, N=2, replicated at a pinned 1400 W] `noexp` (the 64 `v_exp_f32` removed, consumer graph intact): 1.6881 ms = 1304 TF/s (+8.7%) at 1671 MHz (+3.1%); a cycles→wall factor applied to that wall number had demoted the pool from 8.7% to 2.5% (gpt-oss D=64 attention forward)
- E24 [2026-09, gfx950, FlyDSL ?, N=3, instruction-identical pair, three batches reproduced to 0.01%, PMC and sclk] `sa` (only the instruction order changes): coexec −9.86% (43.64% → 37.68% of SIMD cycles; 52% of MFMA busy before, computed from the two counters), cycles +4.39%, sclk +3.6%, wall −1.87%; of the round's 14 arms the reorder arms were four that added interleave, −1.46 / −1.55 / −2.44 / −3.39%, and `sa`, which isolated the exps, −1.87%, with the deployed order at the top (also summarised as all 14 arms inside ±3.4%); classes 100% (`noexp` +8.7%) / ~15% / 0 ± 2% (gpt-oss D=64 attention forward)
- E25 [2026-09, gfx950, FlyDSL ?, N=?, tuning run ruler] COEXEC / MFMA busy 16.88% on the backward; pure-reorder arms −1.33% (eight dQ atomics moved out of the window before a barrier) / −0.84…−0.99% / −0.34% of wall, all faster; in the same family four `ds_write` and their `vmcnt` waits moved into MFMA shadows read 0.0% against a byte-identical control leg (gpt-oss D=64 attention backward)
- E26 [2026-07, gfx950, FlyDSL 0.2.2, N=3, interleaved A/B, sclk and power on both arms] occupancy 2.985 → 3.978 waves/SIMD: 1352 → 1353 W, sclk 1710 → 1654 MHz (−3.3%), wall +0.50% = cycles saved +3.9% less the clock given back (hd64 attention forward, Sq=Skv=16384, B=1)
- E27 [2026-09, gfx950, FlyDSL 0.3.2, N=3, compute-additivity probes, three decode shapes] prefill: MFMA +76% → +0.1% wall; decode producer: PV's 16 `mfma_f32_16x16x32` ×4 → +7.03 / +7.75 / +6.79%, about 6 wall cycles per MFMA (about a third of its pipe time) (aiter's FlyDSL sparse-MLA prefill and decode kernels, topk 2048)
- E28 [2026-09, gfx950, FlyDSL 0.2.4, N=?, rocprofv3 PMC, per-class model] `SQ_ACTIVE_INST_VALU` modelled with exp at 2 quad-cycles (8 cycles): 3,218 against 3,246 measured (0.9%); a quarter rate predicts 4,246, full rate 2,710 (gpt-oss D=64 attention backward, b4)
- E29 [2026-09, gfx950, FlyDSL ?, N=6–16, in-process paired arms in Thue-Morse order on the B=4 cell (and B=2 for `soft_ilv`), each against a byte-identical control leg] two reorders that set a batch of VALU work against a run of back-to-back MFMAs: `g2_wlead` (a d-tile's four dV MFMAs issued as one group ahead of the dS block, instruction count unchanged) +0.674% against a +0.028% control leg = +0.65% slower at B=4 (1 of 6 pairs faster); `soft_ilv=4` (the P packs issued as a batch after the exp chain) +0.755% at B=4 and +0.966% at B=2 slower (0 of 16 pairs faster each); the record sums up the round's batch-type reorders as all at +0.65 to +0.97%, none a gain (gpt-oss D=64 attention backward, the kernel of E25)
- E30 [2026-11, gfx950 (MI355X), HIP, rocprofv3 1.3.5, N=5, in-kernel `s_memtime` clock, each arm its own process after 5 s idle] clock under `rocprofv3 --pmc` 1.009–1.011× that without; `GRBM_GUI_ACTIVE / 8 / dispatch time` within 0.6% of it; dispatches 1–5 after idle 1.60–1.90 GHz with or without the profiler, ~2.02 GHz sustained (power-capped MFMA microbenchmark)
- E31 [2026-11, gfx950 (MI355X), HIP, rocprofv3 1.3.5, N=9 rounds per arm in one process, A-vs-A 0.36%] six XCD maps of one binary: at Sq=4096 `SQ_WAIT_ANY` in wall order on all five separated pairs, coexec / MFMA busy 0.1507 on every arm; at Sq=2048 no separated pair while the L2 hit rate ranged 74.4–95.8% (attention-forward-shaped kernel, D=128, bf16, occupancy 1)
- E32 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=6, wall and sysfs sclk at full load; counters under `rocprofv3 --pmc`] `matrix_instr_nonkdim` 16 against 32: wall ×1.092, sclk ×1.106, 1298 against 1372 W of a 1400 W cap; `SQ_VALU_MFMA_BUSY_CYCLES` equal; `MfmaUtil` implied ×1.214 (Triton attention forward, non-causal, D=64)
- E33 [2026-11, gfx950 (MI355X), HIP, rocprofv3 1.3.5, N=6 process pairs (timing, then `rocprofv3 --pmc`), arm order rotated] the unchanged arm: wall (median of 210 calls) 0.34%, `SQ_WAVE_CYCLES` 0.52%, within 0.03% when profiled in the same position; fences with the next tile's global prefetch moved after the softmax: wall +3.0%, `SQ_WAVE_CYCLES` +2.0%, `SQ_WAIT_INST_LDS` −4.1% (attention-forward-shaped kernel, D=128, bf16, occupancy 1)
- E34 [2026-11, gfx950 (MI355X), HIP, rocprofv3 1.3.5, N=6 rounds at full load, shuffled] `__builtin_amdgcn_iglp_opt(0/1/2/3)` on one source, same work, all six pairs separated: coexec / MFMA busy ranked iglp 3 (0.315) ahead of iglp 0 (0.270), which was 3.3% faster; `SQ_WAVE_CYCLES` and `SQ_WAIT_ANY` in wall order on all six pairs (microbenchmark, K reads, MFMAs, exps and V reads, 2 waves/SIMD)
- E35 [2026-11, gfx950 (MI355X), HIP, rocprofv3 1.3.5, N=3, placement from `HW_ID`] one workgroup on one CU, against 1 wave: 4 waves on 4 SIMDs ×4.000 for MFMA busy, coexec, `SQ_ACTIVE_INST_VALU` and `SQ_WAVE_CYCLES`; 2 waves per SIMD ×8.0 for MFMA busy, `SQ_ACTIVE_INST_VALU` and `SQ_WAVE_CYCLES`; cycles: MFMA busy 16.0 per `v_mfma_f32_16x16x32_bf16`, coexec 4.0 per MFMA beside a 4-cycle `v_mul_f32`; quad-cycles: `SQ_WAVE_CYCLES` 0.2505 of the in-kernel cycles, `SQ_ACTIVE_INST_VALU` 1 per `v_mul_f32` (microbenchmark)
- E36 [2026-11, gfx950 (MI355X), HIP, rocprofv3 1.3.5, N=5, loop span in `s_memtime` cycles] a per-wave LDS read → `s_waitcnt lgkmcnt(0)` → MFMA loop at 4 waves/SIMD: `SQ_VALU_MFMA_BUSY_CYCLES / SQ_LDS_IDX_ACTIVE` 5.99, the loop 1.25× faster with its reads halved (8 → 4); `SQ_LDS_IDX_ACTIVE` one count per CU per cycle on a read-only loop, MFMA busy the sum over the 4 SIMDs (microbenchmark)
- E37 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=6, one process, four arms shuffled per round, median per-call time; sysfs power] removing the `exp2` of P and skipping the K/V loads together saved 0.947× the sum of the two apart on the full card at 1389 W of 1400 W, 1.14× on 16 CUs below the cap (Triton attention forward, non-causal, bf16, D=64)
- E38 [2026-11, gfx950 (MI355X), HIP, N=10, one process, hipEvent, median of round medians] an opcode-only hash (`grep -o "^\s*[a-z_0-9]*" | md5sum`) matched the base for one `v_lshlrev_b32` shift immediate 2 → 7 (×11.76) and eight `s_waitcnt lgkmcnt(15)` → `lgkmcnt(0)` (×2.83), each slower in 10 of 10 rounds (microbenchmark, 8 `ds_read_b32` per iteration)
- E40 [2026-11, gfx950 (MI355X), HIP, rocprofv3 1.3.5, N=6 rounds at full load, at the cap by the amd-smi PPT share] per wave a dependent L2 read, then 16 MFMAs, 8 `v_exp_f32` and 8 `v_fma_f32` in six orders, same instructions: against the lowest-coexec order, 0.39–8.79% faster at 2 waves/SIMD (lowest coexec / MFMA busy 0.161), 0.26–4.81% slower at 3 (0.261), 0.3–5.6% faster at 4 (0.324) (microbenchmark)
- E41 [2026-11, gfx950 (MI355X), HIP, N=6 rounds × 6 s per arm at full load, shuffled] 1 wave/SIMD, base 1370–1373 W of a 1400 W cap, prices from arms that added or removed MFMAs or exps: per pipe cycle (MFMA 16, exp 8) an exposed exp 0.744 and an exp in MFMA shadows 0.320 of an MFMA (microbenchmark, `v_mfma_f32_16x16x32_bf16`)
- E42 [2026-11, gfx950 (MI355X), HIP, N=6 rounds × 5 s per arm at full load, shuffled, sysfs sclk and power] 2–6 waves/SIMD set only by the dynamic LDS size, same work; of six one-wave steps with both arms at the cap, four gave back 24–51% of the cycle saving, two 104% and 119% (0.3% and 1.1% slower); on 16 CUs below the cap wall followed cycles (microbenchmark, dependent L2 reads then MFMAs, exps and FMAs)
- E43 [2026-07, gfx950, FlyDSL 0.1.1.dev409, N=2, the dq kernel timed alone at full load, arms interleaved, median of 9 blocks of 40 calls; L2 and `SQ_WAIT_ANY` from a PMC A/B] grid linearised with the q tile varying fastest instead of kv-head-major: +1.98% wall, every block slower than every base block; L2 hit rate 94.51 → 95.02%, L2 misses −9.3%, `SQ_WAIT_ANY` −4.1% (hd64 attention backward, dq kernel, B=1, Hq=128, Hkv=16, Sq=Skv=16384)
