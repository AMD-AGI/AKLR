---
title: "Low CU utilization: too few workgroups for 256 CUs, or a mostly empty last dispatch round"
kind: pattern
signals: ["tiles < NCU (256 on gfx950)", "last_round < slots in the dispatch-round arithmetic",
  "time flat across M while the launched grid is unchanged", "launched grid read from a kernel trace"]
ops: [gemm, grouped_gemm, fused_moe, attention]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 where E4–E10 are cited (flushed graph timer, rerun on a second GPU); the rest rests on the pages its S lines cite"
sources:
  - cases/bf16_n6144_k16384_counter_fold.md
---

# Low CU utilization: too few workgroups, or a ragged last round

## Symptom

- The round arithmetic gives `tiles = ceil(M/tile_m) · ceil(N/tile_n) · split_k` below `NCU` (S1), or a
  `last_round` well short of `slots` (S2); `NCU` is 256 on gfx950: query it (S3).
- A persistent kernel giving every workgroup `ceil(tiles / NCU)` tiles rounds its resident workgroups down when the
  tile count falls between two whole CU passes (S6).

## Likely causes

1. **Too few tiles:** every workgroup walks all of K serially, so latency follows K, not M (S7).
2. **A ragged last round:** CUs idle through it (S8); "≥ 1024 workgroups and a multiple of 8" does not prevent it (S9).
3. **Fewer slots than assumed.** `wg_per_cu` comes from registers, LDS and wave slots (S10); a register-heavy GEMM
   is usually at 1, so `slots = 256` (S11). Occupancy moves in workgroup-sized steps (S12).
4. **A padded grid** that spills into one more round (S13).

## Rule out first

- **A one-strip-per-CU streaming kernel.** At m = 8, try giving each of the 256 CUs one strip of B before tuning a
  tile grid's split: the B-strip path of the delivered FlyDSL bf16 GEMM (n 6144, k 16384) took 18–49% less time
  than the best tiled split-K arm at every shape run (31.4 against 40.7 µs at n 6144, k 16384) *(field, E5)*.
- **A streaming row.** Fewer tiles than CUs does not by itself say more workgroups pay (S14): read split 1's B rate
  against a streaming read of the same bytes first (`memory_bound.md`). On the FlyDSL tile GEMM at m = 8, the gain
  from more workgroups followed that ratio: at 0.74 of the streaming read split-K 2 took only 3.8% less time (time
  it at your shape); at 0.41–0.56 split-K 2 or 4 took 18–40% less *(field, E4)*. No row lost to split-K; above 0.74
  race split-K against split 1 at the shape.
- **The compiler's occupancy comment.** `; Occupancy:` does not apply the workgroup quantization (S17).
- **The operating point.** Benchmark the deployment's per-call M and check the launched grid in a trace (S18).
- **The clock.** Idle CUs can come back as clock for the others (S19), or not: an under-filled kernel got no clock
  advantage alone, and a CU-fill lever kept its sign in a mix (S16); read each arm's clock.

## Candidate techniques

- Reduce split-K partials with one fold launch in split order, not atomics: zeroing + fp32 atomics + a cast launch
  took 6–52% more time than fp32 partials + one fold at every place run (Triton bf16 split-K GEMM) and turned split
  4's 10% win at 8×1024×1536 into a 28% loss *(field, E8)*. The fold also gives the same bytes on every run.
- Narrow the tile so the last round fills — `gemm/grid_pricing.md` §1, §9 — price it by rounds, then race it: it
  usually lost when it needed an extra round, but won once where the wide grid's last round was nearly empty (S20);
  it costs reuse (S21).
- Split-K — `gemm/grid_pricing.md` §2. The wave-quantization gate (S22) is a reason to try it, not to skip it: in the
  Triton bf16 split-K GEMM (k 4096, fold launch) split 2 took 34% less time than split 1 at m 128, n 4096 (128 tiles)
  and still 27% less at m 256 (256 tiles, one full round) *(field, E6)*. Keep `s = 1` in the race (S23): no split
  wins when the reduce costs more than the idle time it recovers (S24). Atomic split-K is not bitwise reproducible
  (S25): at 8×6144×16384, split 4, 6.1·10⁻⁵ to 8.1·10⁻⁵ of the bf16 outputs changed between runs, the fixed-order
  fold none *(field, E7)*; where runs must match, reduce in a fixed order (S26).
- Tail split — `gemm/grid_pricing.md` §2 — split only the ragged last round's tiles (S27), each launch whole rounds
  (S28).
- Persistent tiles — `gemm/grid_pricing.md` §10 — passing the gate is not a win: race it (S29).
- Small M — `gemm/small_m.md` §3–4 — count workgroups against the 256-CU round first (S30). In the Triton bf16
  split-K GEMM with a fold launch, split-K paid where split 1 left most CUs idle with many K steps per workgroup:
  8×64×8192 (1 tile, split 16) 8.6 against 43.4 µs; at 8×6144×16384 (96 tiles) split 4 46% less *(field, E9)*. On
  short K count the reduce launch: at K 512 split 1 won, by 25–28% against the fold *(field, E10)*.
- Idle CUs load later K-tiles of B into L2 — `gemm/small_m.md` §6; race the first prefetched tile per M (S33).
- Other kernel families: `attention/grid_dispatch.md` §2, §7 (XCD-major mapping); `attention/split_kv.md` §4–5;
  `moe/grouped_scheduling.md` §1, §5–6 (skew, longest-first, persistent); `moe/grouped_sorted_tokens.md` §3 (MoE
  grids that fill few M-blocks).

## Unverified records

- **An idle-device ruler.** A single-shape tuner on an idle GPU overvalues split-K when the real step keeps the CUs
  it would borrow busy (S15) *(field, E3)*; measure CU-fill levers under the real load mix.

## Evidence

- E3 [2026-11, gfx950 (MI355X), HIP 7.15, N=7, load conditions alternated by round] split-K 2 against split-K 1 on a 128-tile grid (128×4096×8192, 64×8192×2048): 47.6% and 40.8% less time on an idle GPU, 0.1–0.4% slower with a kernel on a second stream holding the other 128 CUs (hand-written bf16 MFMA GEMM, fp32 atomic output)
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph timer, rerun on a second GPU] time against split-K 1 on 32×32 tiles at m = 8 (cold B): n 6144, k 16384, 192 workgroups, split 1 42.3 µs, reading B at 0.74 of the B-strip path: split-K 2 0.962, split-K 4 0.982 (tie), 32×16 tiles 1.081, 32×96 tiles (64 workgroups) 1.667; n 4096, k 8192, 128 workgroups, B at 0.56: split-K 2 0.680, split-K 4 0.716, 32×16 0.916; n 2048, k 2048, 64 workgroups, B at 0.41: 0.825, 0.791, 0.935; n 1024, k 4096, 32 workgroups, B at 0.44: 0.736, 0.602, 0.909 (MFMA tile path of the delivered FlyDSL bf16 GEMM kernel for n 6144, k 16384, split_k and tile_n set per arm, bf16, fp32 partials folded by the last split) check: checks/patterns__low_cu_utilization__02_rule_out_first/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph timer, rerun on a second GPU] B-strip path (one strip of B per CU, 256 workgroups) against the tiled arms at m = 8: 31.35 µs against split 1 42.32 and best split 40.69 (n 6144, k 16384); 13.53 against 24.35 and 16.53 (n 4096, k 8192); 4.51 against 11.08 and 8.76 (n 2048, k 2048); 6.72 against 15.22 and 9.17 (n 1024, k 4096) (delivered FlyDSL bf16 GEMM kernel for n 6144, k 16384, both paths, bf16, cold B) check: checks/patterns__low_cu_utilization__02_rule_out_first/check_1.py
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, flushed graph timer, rerun on a second GPU] split 1 / split 2 time, k 4096, n 4096, 32 K steps per split: m 128 (128 tiles) 1.515 with a fold launch (43.89 against 28.99 µs), 1.258 with zeroing + atomics + cast; m 256 (256 tiles) 1.377 (43.93 against 32.08 µs) and 1.107 (Triton bf16 split-K GEMM, 64×64×64 tiles, 4 warps) check: checks/patterns__low_cu_utilization__03_candidate_techniques/check_1.py
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, outputs of three runs compared byte for byte, rerun on a second GPU] fraction of bf16 outputs that differ between runs at 8×6144×16384, split 4: fp32 atomics 6.1·10⁻⁵ to 8.1·10⁻⁵, fixed-order fold 0 (Triton bf16 split-K GEMM, 16×64×128 tiles) check: checks/patterns__low_cu_utilization__03_candidate_techniques/check_1.py
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, flushed graph timer, rerun on a second GPU] zeroing + fp32 atomics + cast against fp32 partials + one fold launch, µs: 8×64×8192 split 16 12.95 / 8.59; 8×1024×1536 split 4 12.51 / 8.77 (split 1 9.75); 8×6144×16384 split 2 65.01 / 61.33, split 4 55.64 / 51.54; 64×512×512 split 4 12.60 / 8.67; 64×3584×512 split 2 13.84 / 9.12; 128×4096×4096 split 2 34.94 / 28.99; 256×4096×4096 split 2 39.80 / 32.08 (Triton bf16 split-K GEMM, 16×64×128 tiles at m 8, 64×64×64 above) check: checks/patterns__low_cu_utilization__03_candidate_techniques/check_1.py
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, flushed graph timer, rerun on a second GPU] split 1 / split s time with a fold launch at m = 8: 8×64×8192 (1 tile) split 16 5.05 (43.41 against 8.59 µs); 8×6144×16384 (96 tiles, split 1 reading B at 2.11 TB/s) split 2 1.559 (95.59 against 61.33 µs), split 4 1.854 (51.54 µs) (Triton bf16 split-K GEMM, 16×64×128 tiles) check: checks/patterns__low_cu_utilization__03_candidate_techniques/check_1.py
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, flushed graph timer, rerun on a second GPU] split 1 / split s time on short K, fold launch and zeroing + atomics + cast: 8×1024×1536 split 4 (3 K steps per split) 1.118 and 0.782; 64×512×512 split 4 (2 K steps) 0.803 and 0.549 (split 1 6.92 µs); 64×3584×512 split 2 (4 K steps) 0.781 and 0.514 (split 1 7.10 µs) (Triton bf16 split-K GEMM, 16×64×128 tiles at m 8, 64×64×64 at m 64) check: checks/patterns__low_cu_utilization__03_candidate_techniques/check_1.py
- S1 gemm/grid_pricing.md:68 tiles = ceil(M/tile_m) · ceil(N/tile_n) · split_k
- S2 gemm/grid_pricing.md:71 last_round = tiles − (rounds − 1) · slots
- S3 gemm/grid_pricing.md:69 slots = NCU · wg_per_cu; NCU = 256 on gfx950, query it
- S6 gemm/grid_pricing.md:316 with tiles_per_wg = ceil(tiles / ncu), a tile count between two CU passes rounds the resident count down
- S7 gemm/grid_pricing.md:92 tiles < NCU: every workgroup walks all of K; latency set by K, not M
- S8 gemm/grid_pricing.md:94 last_round < slots: CUs idle through the last round
- S9 gemm/grid_pricing.md:116 "≥1024 workgroups and a multiple of 8" is not sufficient
- S10 gemm/grid_pricing.md:75 wg_per_cu from registers, LDS and wave slots
- S11 gemm/grid_pricing.md:87 a register-heavy GEMM is usually 1 workgroup per CU, slots = 256
- S12 gemm/grid_pricing.md:214 reachable occupancy is quantized by workgroup size
- S13 gemm/small_m.md:126 padding a grid turned one dispatch round into two
- S14 gemm/small_m.md:131 fewer tiles than CUs is necessary for starvation, not sufficient
- S15 gemm/small_m.md:378 a single-shape tuner on an idle GPU overvalues split-K when concurrent work holds the CUs it borrows
- S16 gemm/measurement.md:90 measure CU-fill levers under the real load mix
- S17 gemm/grid_pricing.md:234 the `; Occupancy:` comment does not apply the quantization
- S18 gemm/measurement.md:158 benchmark the deployment's per-call shape; check the grid in a trace
- S19 gemm/grid_pricing.md:311 work freed on only some workgroups returns less than it looks; Turbo counts idle CUs as coming back as clock (`_nt4_wg_path`)
- S20 gemm/grid_pricing.md:304 a narrow tile usually pays only where its extra tiles fit the same rounds; 256×128 in three rounds once beat 256×256 in two
- S21 gemm/grid_pricing.md:117 a narrower tile also costs reuse
- S22 gemm/grid_pricing.md:125 split-K gate: propose s only if it raises eff by a margin
- S23 gemm/grid_pricing.md:126 keep s = 1 in the candidate set
- S24 gemm/grid_pricing.md:139 if the reduce costs more than the idle time it recovers, no split wins
- S25 gemm/grid_pricing.md:155 atomic split-K is not bitwise reproducible once an output receives three or more partials (two on a C not zeroed first)
- S26 gemm/correctness.md:198 where the caller requires two runs to give the same bytes, reduce the splits in a fixed order
- S27 gemm/grid_pricing.md:168 tail split: split only the tiles of the ragged last round
- S28 gemm/grid_pricing.md:169 head and tail launches must each be whole rounds
- S29 gemm/grid_pricing.md:323 passing the persistent gate is not a win: race it
- S30 gemm/small_m.md:126 count workgroups against the 256-CU dispatch round before anything else
- S33 gemm/small_m.md:302 idle CUs load later K-tiles of B into L2
