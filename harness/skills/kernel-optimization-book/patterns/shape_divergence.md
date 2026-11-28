---
title: "Shape divergence: one kernel or configuration wins on some shapes and loses on others"
kind: pattern
signals: ["per-shape deltas of opposite sign under one change", "geometric mean flat while single cells move",
  "race winner flips between cleared-cache re-runs", "a tuned row serving every M that pads to it"]
ops: [gemm, grouped_gemm, fused_moe, attention]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 for Likely causes 4 and the operating point under Rule out first (kernel time in a CUDA graph with the cache flushed, each check run again on a second GPU); the other lines point to the pages that hold each lesson and its evidence"
---

# Shape divergence: a configuration wins on some shapes, loses on others

## Symptom

- A geometry change that helps one shape moves others the other way (S1); a geometric mean can sit still while one
  cell moves (S2).
- A per-shape race picks different winners across cleared-cache re-runs (S3).
- A tuned row serves every M that pads to it, not only the M it was tuned at (S4).

## Likely causes

1. **A regime boundary between the shapes.** Loop design, tile shape, L2 band, store policy and split-K all change
   sign between shapes (S5); at small M the lessons flip between streaming and latency-bound rows (S6).
2. **Dispatch rounds.** A partial last round is a reason to race a narrower tile and full rounds a reason to race a
   wider one (S7, S8): narrowing paid on an MXFP4 GEMM and on FlyDSL's bf16 `gemm_a16w16`, and lost on two other bf16
   GEMMs at M 256–4096 (`gemm/grid_pricing.md` §1, §9).
3. **The kernel's own gates:** "divisible ⇒ fast" is not a rule; block-count parity and tail predicates decide (S9).
4. **Carried code is rarely the cause.** A boundary variant compiled in and never selected cost nothing measurable: a
   FlyDSL bf16 ring GEMM carrying a half-N body behind a predicate that is never true (+790–1272 instructions,
   +192–384 MFMAs, VGPRs unchanged or 12 fewer, no spills) ran within 0.5% of the same kernel without it, no
   difference, at m 256–8192, n 3072–6144, k 1024–4096, 128×96 and 128×192 tiles: 128–2048 workgroups against
   256 CUs (0.5–8 rounds), 16–64 K steps per tile *(field, E1)*. That kernel compiles one binary per shape, so the
   variant sat in each shape's own binary. A variant that pushes VGPRs across an occupancy step or adds spills was not
   measured: check both in the ISA, and time the kernel with and without the variant (predicate false) at your shape
   before blaming or removing it (`gemm/grid_pricing.md` §8).
5. **Constants from elsewhere:** tile and preload tables, wait counts and L2 thresholds were tuned on other shapes (S11).
6. **The tuned table.** The lookup pads M (S12); an unparsable kernel name falls through with only a warning (S13);
   tuner filters can delete the winner silently (S14); a table raced on another build or machine may regress (S15).

## Rule out first

- **The operating point.** Benchmark at the deployment's per-call M, each arm at the configuration it tuned for that
  M. On a bf16 GEMM N 896 K 7168 with two FlyDSL kernels, A (a split-K ring with XCD-local splits) and B (a
  4×4×128 skinny ring without a K split up to m 4, a 32×32 split-8 ring at m 8–16), the row each tuned for m=64,
  used at m 8–16, cost A 35–38% and B 22% *(field, E2)*, more than any gap between the two kernels. Pinned to those
  rows at m=8 the ranking reversed: B 5.5% ahead, where at their own rows A leads by 6.5% *(field, E2)*. At their own
  rows the winner also moves with M: A leads by 5.0–8.4% at m 8–64; A by 2.1% at m=256 and B by 3.6% at m=4 are
  small gaps that can differ by GPU and are to be timed at your own shape; at m=1 no difference *(field, E2)*.
  Measured on this one pair at m 1–256.
- **Per-shape noise.** Adopt a per-shape change only above that shape's measured spread (S16). Race noise above the
  margin flips the winner; time base and candidate as an in-process palindrome (S3, S17).
- **An isolated loop.** Cache, swizzle and placement levers can fail to transfer from isolated back-to-back loops (S20).

## Candidate techniques

- Choose per shape — `gemm/autotune.md` §1–2 — incumbent first, challengers by a margin larger than the
  race's noise (S21); a model only finds suspect shapes, so validate any replacement off the scoring set (S22). Where
  a call may be captured into a CUDA graph, the choice comes from the shape, via a table raced offline.
- A static lead for a known shape family, or a hard-coded choice per family — `gemm/autotune.md` §2 —
  when the race scores the wrong point (S24, S25).
- Race both loop designs per shape — `gemm/mainloop.md` §1 — the crossover depends on shape and epilogue (S26).
- A tile/round table for every scored shape, the old tile kept in the race — `gemm/grid_pricing.md` §1,
  §9 (S27, S28).
- aiter tuned rows — `gemm/small_m.md` §7 — validate a row across every M that reaches it and keep it
  only if it beats the pad fallback (S29); re-tune instead of copying rows (S30).
- Close with a full-table ablation that has an all-off arm — `gemm/measurement.md` §9 — keep a change
  only if its sign agrees across cells (S31, S32). Judge a speedup per shape against the baseline, never as a mean.
- Other kernel families: in a grouped GEMM, find where the skew lives before reading a per-shape result —
  `moe/grouped_scheduling.md` §1 — and decide waves per SIMD per layout —
  `moe/grouped_tile_pricing.md` §2; in attention, key the tile heuristic on the axis the grid spreads
  over — `attention/grid_dispatch.md` §6.

## Evidence

- S1 gemm/grid_pricing.md:121 a geometry change that helps one shape moves others the other way
- S2 gemm/measurement.md:124 report per cell: a gm can sit still while one cell moved
- S3 gemm/autotune.md:89 race noise above the margin makes the winner flip between runs
- S4 gemm/small_m.md:430 a row serves every M that pads to it
- S5 gemm/autotune.md:20 loop designs, tiles, L2 bands, store policy, split-K change sign between shapes
- S6 gemm/small_m.md:87 the lessons flip sign between two regimes
- S7 gemm/grid_pricing.md:104 narrowing gained only on the shapes whose last round was partial
- S8 gemm/grid_pricing.md:72 last round full: intensity is the limit, widen
- S9 gemm/grid_pricing.md:319 "divisible ⇒ fast" is not a rule; evaluate the kernel's own gates
- S11 flydsl/gemm.md:85 constants in both code bases were tuned on specific shapes
- S12 gemm/small_m.md:418 the lookup tries M as is, then padded at granularity 0 and 1
- S13 flydsl/gemm.md:409 a row whose kernel name the catalog cannot parse falls through
- S14 flydsl/gemm.md:414 tuner filters can delete the winner silently
- S15 ../flydsl/kernels/flydsl_knob_space.md:155 a tuned row that regressed after an upgrade: re-tune for the build you deploy
- S16 gemm/small_m.md:79 adopt a per-shape change only above that shape's measured spread
- S17 gemm/autotune.md:96 time base and candidate in one process as a palindrome per rep
- S20 gemm/measurement.md:107 cache, residency, swizzle, placement levers can fail to transfer from isolated loops
- S21 gemm/autotune.md:65 incumbent first; a challenger must beat it by more than the race's noise
- S22 gemm/autotune.md:53 a static analysis is a cheap way to find suspect shapes; validate off the scoring set
- S24 gemm/autotune.md:106 give a known shape family a static lead under a predicate
- S25 gemm/autotune.md:109 hard-coding beats a race that scores the wrong point
- S26 gemm/mainloop.md:91 the crossover depends on the shape and on the epilogue
- S27 gemm/grid_pricing.md:418 the tile/round table for every scored shape exists before the first build
- S28 gemm/grid_pricing.md:419 judged per shape, with s = 1 / the old tile still in the race
- S29 gemm/small_m.md:433 validate a row across every M that reaches it; add it only if it beats the pad
- S30 flydsl/gemm.md:412 re-tune instead of copying rows
- S31 gemm/measurement.md:203 ablate every component on the full table, including an all-off arm
- S32 gemm/measurement.md:208 keep a change only if it beats BASE-to-BASE drift and its sign agrees
- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, run again on a second GPU] a never-selected half-N boundary body (+790–1272 instructions, +192–384 MFMAs, VGPR 344→344 and 364→352, 0 spills) costs nothing: plain / carried 0.9986–1.0049 at all 6 places, a tie in every run; 10.06 vs 10.05 µs at m 512, 83.89 vs 83.94 µs at m 8192 (FlyDSL bf16 ring GEMM 128×96 and 128×192 tiles, carried vs single body; m 256–8192, n 3072–6144, k 1024–4096, 128–2048 workgroups, 16–64 K steps) check: checks/patterns__shape_divergence__01_likely_causes/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, run again on a second GPU] own tables, B / A time: m 1 0.992 (tie), m 4 0.964 (B), m 8 1.065, m 16 1.084, m 64 1.050, m 256 1.021 (A); pinned to the m=64 rows, A 4.61 → 6.37 µs at m 8 (×1.379) and ×1.348 at m 16, B 4.94 → 6.03 µs at m 8 (×1.224) and ×1.218 at m 16; pinned B / pinned A 0.945 at m 8 (B), 0.980 at m 16 (B, small) (bf16 GEMM N 896 K 7168, A: split-K ring with XCD-local splits, dot2 GEMV at m ≤ 2, m=64 row 64×32 split 8; B: 4×4×128 skinny ring without K split at m ≤ 4, 32×32 split-8 at m 8–16, m=64 row 32×32×128 split 4 with 2 K-waves; m 1–256) check: checks/patterns__shape_divergence__02_rule_out_first/check_1.py
