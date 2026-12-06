---
title: "Shape divergence: one kernel or configuration wins on some shapes and loses on others"
kind: pattern
signals: ["per-shape deltas of opposite sign under one change", "geometric mean flat while single cells move",
  "race winner flips between cleared-cache re-runs", "a tuned row serving every M that pads to it"]
ops: [gemm, grouped_gemm, fused_moe, attention]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 for Likely causes 4 and the operating point (CUDA-graph kernel time, cache flushed, run again on a second GPU); the other lines point to the pages that hold each lesson"
---

# Shape divergence: a configuration wins on some shapes, loses on others

## Symptom

- One change moves per-shape deltas in opposite directions (S1); a geometric mean sits still while one cell moves (S2).
- A per-shape race picks other winners across cleared-cache re-runs (S3).
- A tuned row serves every M that pads to it, not only the M it was tuned at (S4).

## Likely causes

1. **A regime boundary between the shapes.** Loop design, tile, L2 band, store policy and split-K all change sign
   between shapes (S5).
2. **Dispatch rounds.** A partial last round is a reason to race a narrower tile, full rounds a wider one;
   narrowing lost on two bf16 GEMMs at M 256–4096 (`gemm/grid_pricing.md` §1, §9).
3. **The kernel's own gates:** block-count parity and tail predicates decide, not "divisible ⇒ fast" (S9).
4. **Carried code is rarely the cause.** A never-selected boundary variant compiled into a FlyDSL bf16 GEMM
   (+790–1272 instructions, VGPRs not raised, no spills) ran within 0.5% of the kernel without it at m 256–8192,
   n 3072–6144, k 1024–4096 *(field, E1)*. A variant that crosses an
   occupancy step or spills was not measured: check the ISA and time with the variant's predicate false before blaming
   it (`gemm/grid_pricing.md` §8).
5. **Constants tuned on other shapes** (S11).
6. **The tuned table.** The lookup pads M (S12); an unparsable kernel name falls through with only a warning (S13);
   tuner filters can silently drop the winner (S14); a table raced on another build may regress (S15).

## Rule out first

- **The operating point.** Benchmark at the deployment's per-call M, each arm at the configuration it tuned for that
  M: on a bf16 GEMM N 896 K 7168, two FlyDSL kernels run at m 8–16 with their m=64 rows cost 22–38% more time, and at
  m=8 their ranking reversed, more than any gap between the kernels; measured on this one pair *(field, E2)*.
- **Per-shape noise.** Adopt a per-shape change only above that shape's measured spread; time base and candidate as an
  in-process palindrome (S3, S17).
- **An isolated loop.** Cache, swizzle and placement levers may not transfer from back-to-back loops (S20).

## Candidate techniques

- Choose per shape (`gemm/autotune.md` §1–2): incumbent first, a challenger only by more than the race's noise,
  a model-picked replacement validated off the scoring set; under CUDA graphs, from a table raced offline. A static
  lead or hard-coded choice per shape family where the race scores the wrong point (`gemm/autotune.md` §2).
- Race both loop designs (`gemm/mainloop.md` §1).
- A tile/round table for every scored shape, the old tile kept in the race (`gemm/grid_pricing.md` §1, §9).
- aiter tuned rows (`gemm/small_m.md` §7): validate a row across every M that reaches it, keep it only if it beats the
  pad fallback, and re-tune rather than copy rows.
- Close with a full-table ablation with an all-off arm (`gemm/measurement.md` §9); keep a change only if its sign
  agrees across cells, judged per shape, never as a mean.
- Other kernel families: grouped GEMM `moe/grouped_scheduling.md` §1 and `moe/grouped_tile_pricing.md` §2; attention
  `attention/grid_dispatch.md` §6.

## Evidence

- S1 gemm/grid_pricing.md:118 a geometry change that helps one shape moves others the other way
- S2 gemm/measurement.md:107 report per cell: a gm can sit still while one cell moved
- S3 gemm/autotune.md:89 race noise above the margin makes the winner flip between runs
- S4 gemm/small_m.md:326 a row serves every M that pads to it
- S5 gemm/autotune.md:34 loop designs, tiles, L2 bands, store policy, split-K change sign between shapes
- S9 gemm/grid_pricing.md:354 "divisible ⇒ fast" is not a rule; evaluate the kernel's own gates
- S11 flydsl/gemm.md:92 constants in both code bases were tuned on specific shapes
- S12 gemm/small_m.md:315 the lookup tries M as is, then padded at granularity 0 and 1
- S13 flydsl/gemm.md:422 a row whose kernel name the catalog cannot parse falls through
- S14 flydsl/gemm.md:429 tuner filters can delete the winner silently
- S15 ../flydsl/kernels/flydsl_knob_space.md:210 a tuned row that regressed after an upgrade: re-tune for the build you deploy
- S17 gemm/autotune.md:93 time base and candidate in one process as a palindrome per rep
- S20 gemm/measurement.md:193 cache, residency, swizzle, placement levers can fail to transfer from isolated loops
- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, run again on a second GPU] a never-selected half-N boundary body (+790–1272 instructions, +192–384 MFMAs, VGPR 344→344 and 364→352, 0 spills) costs nothing: plain / carried 0.9986–1.0049 at all 6 places, a tie in every run; 10.06 vs 10.05 µs at m 512, 83.89 vs 83.94 µs at m 8192 (FlyDSL bf16 ring GEMM 128×96 and 128×192 tiles, carried vs single body; m 256–8192, n 3072–6144, k 1024–4096, 128–2048 workgroups, 16–64 K steps) check: checks/patterns__shape_divergence__01_likely_causes/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, run again on a second GPU] own tables, B / A time: m 1 0.992 (tie), m 4 0.964 (B), m 8 1.065, m 16 1.084, m 64 1.050, m 256 1.021 (A); pinned to the m=64 rows, A 4.61 → 6.37 µs at m 8 (×1.379) and ×1.348 at m 16, B 4.94 → 6.03 µs at m 8 (×1.224) and ×1.218 at m 16; pinned B / pinned A 0.945 at m 8 (B), 0.980 at m 16 (B, small) (bf16 GEMM N 896 K 7168, A: split-K ring with XCD-local splits, dot2 GEMV at m ≤ 2, m=64 row 64×32 split 8; B: 4×4×128 skinny ring without K split at m ≤ 4, 32×32 split-8 at m 8–16, m=64 row 32×32×128 split 4 with 2 K-waves; m 1–256) check: checks/patterns__shape_divergence__02_rule_out_first/check_1.py
