---
title: "Grouped GEMM — tile, occupancy and boundary bodies per layout, priced before building"
kind: topic
lever: grouped_tile_pricing
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", transposed-operand, variable-k, small-m, ragged-tail, register-saturated]
flydsl: 0.3.2
basis: "measured N=3 (the statements whose evidence lines end with a check: kernel time in a CUDA graph with the cache flushed, compile-time register, spill and MFMA counts, bitwise output gates, every check run again on a second GPU); the other measured lines and the Unverified records are field records, each with its N under Evidence; the kernel descriptions are read from source"
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:2487
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:2553
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:3921
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:1689
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:1716
  - cases/fused_moe_shuffled_16x16.md
  - cases/mxfp4_moe_gluon_dim6144.md
---

# Pricing the tile, the occupancy and the boundary bodies of a grouped GEMM

> Primus-Turbo's grouped GEMMs on gfx950 reuse the dense 256×256 tile, and on MXFP4 NT, the one grouped kernel
> whose K-loop rate was compared with a dense kernel's, the main loop ran at dense speed (§6). What the group
> dimension changes is the price of everything around the loop: more tiles per FLOP,
> more ragged tiles, a per-tile prologue that looks up the group. This card prices the tile and the waves per
> SIMD per layout, the tile for few tokens per group, boundary half tiles and tail bodies, and the per-tile fixed
> cost. MoE expert GEMMs are the NT layout; in a sorted-token kernel tile-M is also the sort unit
> (`grouped_sorted_tokens.md` §5).
> Round counting, split-K, the generic fixed-cost fit and the carry cost of a body variant are in
> `../gemm/grid_pricing.md`; register classes and the K loop are in
> `../gemm/mainloop.md`. "FP8" and "MX4" are Primus-Turbo's
> `primus_turbo/flydsl/grouped_gemm/grouped_gemm_{fp8,mxfp4}_kernel.py` at main `ca1fdd67`.
>
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end. Use
> them for direction and order of magnitude, not as targets.

## Route here when
- You want a bigger tile, more waves per SIMD, or a smaller tile for few tokens per group.
- An M-split grouped GEMM with few tokens per group (measured on dgrad and forward) is far from roofline.
- Output dimensions are not multiples of 256 and the last tile of a group or of N is mostly padding.
- A grouped kernel runs its main loop at dense speed and still trails dense by 10% or more.
- A MoE expert GEMM's tiles run only a few K iterations (a short K, as stage 2 has at a small inter dim): §6.

**Somewhere else if:** the lookup and the dead workgroups that add to the per-tile cost →
`grouped_group_mapping.md`; tile order and tiles per workgroup → `grouped_scheduling.md`;
a short per-group contraction (K varying per group) → `grouped_variable_k.md`; MX scale layout →
`grouped_lowprec.md`.

## 1. The register wall comes before LDS
256×256 is the largest tile that fits, for both large-tile loop designs (`../gemm/mainloop.md` §1). On aiter's
FlyDSL bf16 GEMM (2 LDS stages, BLOCK_K 64) 256×256 compiles without a spill with 8 waves and with 4, and the next
tile up, 256×320 or 320×256, spills with both *(field, E40)*. That kernel stages its whole C tile through LDS, so
256×512 does not build there at all (256 KiB of C against 160 KiB of LDS). For another dtype or loop, read
`vgpr_spill_count` from a compile-only dump of the next-larger tile.
- **8 waves, 2 waves per SIMD** (one 512-thread workgroup per CU, at most 256 registers per wave). A 256×256 tile on
  a 2×4 wave grid holds 128 fp32 accumulators per lane; on aiter's bf16 GEMM it compiled to 246 of 256 registers
  (flat body) or 232 (half-tile-interleaved body), with no spill *(field, E40)*. A 25% larger tile (256×320 or
  320×256, 160 accumulators per lane) reached 256 and spilled 60 or 49 registers *(field, E40)*, so doubling a side
  is far out of reach.
- **4 waves, 1 wave per SIMD** (one 256-thread workgroup per CU). The fp32 accumulators of a tile are
  `BM × BN ≤ 4 waves × 64 lanes × 256 AGPRs = 65536`: 256×256 is exactly the AGPR file. On aiter's bf16 GEMM with
  a 2×2 wave grid, 256×256 compiled to 426 of 512 registers with no spill and 256×320 to 512 with 5 spills
  *(field, E40)*. An MXFP4 BM = 384 would need ~620 registers per lane (estimated) against 512. In the measured
  MXFP4 grouped kernel BM must also be a multiple of 256 because of its scale-slab layout (`grouped_lowprec.md` §4).
- **So the operand fill cannot shrink by tiling.** A `buffer_load … lds` costs the cache lines it covers, not its
  bytes (`../gemm/datapath.md` §6); for full-line fills, lines per unit of MFMA work go as `(BM + BN) / (BM · BN)` and do not
  depend on BLOCK_K. Only a larger tile lowers them, and the tile is at the wall.
- **Past the wall a spill costs more than its count suggests, unless the larger tile removes a round.** On aiter's
  bf16 GEMM, each tile one step past 256×256 against the same body at 256×256 (M 2048–10240, N 4096–8192, K
  1024–8192) *(field, E41)*:
  - It lost at 11 of 14 places: with 60 spills (8 waves, 256×320) it took 1.44–2.70× the time, with 49 (320×256)
    1.33–1.61×, with 5 (4 waves, 256×320) 1.36–1.43×. The spill count does not set the price.
  - It won only where the tile count fell from 320 to 256, two rounds on 256 CUs (the second a quarter full) to one:
    at M 4096, N 5120 the 4-wave 256×320 took 0.79× (K 4096) and 0.82× (K 1024) the time of the 4-wave 256×256,
    and 0.89× that of the 8-wave flat 256×256 (K 4096); at M 5120, N 4096, K 4096 the 320×256 took 0.92×. Where
    the tile count fell from 1280 to 1024 (M 10240, N 8192, five rounds to four) it still lost, 1.33×.
  - The half-tile-interleaved 256×256 body beat each spilling tile it was timed against, the winners above
    included: the 4-wave 256×320 took 1.10× its time and the 320×256 1.13× (1.60× at M 10240, N 8192). It ran
    164.4 µs where the flat 256×256 ran 202.7 µs (M 4096, N 5120, K 4096) *(field, E41)*.
  - Time a spilling tile only when it removes a round of tiles on 256 CUs, and against the best non-spilling body,
    not its own 256×256 sibling.
- **Gate on a compile-only ISA dump** (0.9–4.8 s per configuration on aiter's bf16 GEMM *(field, E40)*):
  `.vgpr_count`, `.agpr_count`, `vgpr_spill_count`, `group_segment_fixed_size`, and the `s_barrier` count. Drop a
  candidate that spills unless it removes a round of tiles (above) (`../gemm/mainloop.md` §10; how to dump without
  running: `../flydsl/gemm.md` § mainloop §10).

## 2. Waves per SIMD: decide per layout
- **1 wave per SIMD is a transpose-read device, not an NT one.** On fp8 per-tensor grouped kernels the 4-wave
  design at 1 wave per SIMD paid where both operands are transpose-read (`ds_read_b64_tr_b8`; wgrad and NN dgrad,
  mechanism in `grouped_variable_k.md` §8); the NT layout (a forward pass, every MoE expert GEMM) reads both
  operands K-contiguous. On a dense fp8 NT GEMM (per-row × per-column scales, preshuffled B), the same 4-wave kernel
  forced from 2 waves per SIMD to 1 (LDS padded to 84 KiB, so one workgroup fits a CU) was 8.7–24.6% slower at N
  2048–6288, K 1024–7168, M 1024–16384, and no different at M 256, where the grid has fewer workgroups than CUs
  *(field, E42)*. Do not move an NT kernel to 1 wave per SIMD without measuring it.
- **The wave count of the workgroup is decided by the grid.** On that GEMM, the 8-wave workgroup (208/256×256 tile,
  A and B in LDS) against the 4-wave one (128-wide N tile, B in registers) *(field, E42)*: with 160 or fewer
  8-wave workgroups on 256 CUs the 4-wave kernel was faster (0.43× the time at 25 workgroups, M 256, N 6288; 0.83×
  at 125, M 1024, N 6288; 0.87× at 160, M 4096, N 2048); with 200 or more the 8-wave kernel was (the 4-wave took
  1.11–1.43× its time at M 1536–8192, N 6288; at M 4096, N 6144, K 1024; at M 16384, N 2048). The arms differ in
  tile and in B staging as well as in waves. Count the 8-wave tile's workgroups against the CUs; between 160 and
  200, measure.
- **1 wave per SIMD with AGPR accumulators is a direction to test, not a rule.**
  - Freed registers buy nothing by themselves (`../gemm/mainloop.md` §4).
- **On MXFP4 NT, splitting the tile for more waves per SIMD costs feed.** Each wave's MFMA stream halves, doubling the share of `ds_read` → MFMA bubbles, and the
  waves contend for the same LDS read port. Turbo keeps its MXFP4 wgrad at one wave per SIMD (`OCC = 1`, MX4:1689).
- **Of the 8-wave NT barriers that look removable, some order LDS reuse and some only align phases.** On a dense fp8
  NT 8-wave ping-pong GEMM (one group of waves one barrier behind the other; 8 `s_barrier` per K step, one before
  and one after each of 4 MFMA clusters) *(field, E43)*: without the barrier after each MFMA cluster (8 → 4 per K
  step) the output was wrong on every call at all 5 shapes, so that barrier orders LDS reuse. Without the two bare
  pre-MFMA rendezvous (8 → 6) the output stayed bit-exact, and the kernel was 2.6–4.6% slower at K 7168 (56 K
  steps; N 2048–6288, M 2048–16384) and no different at K 1024 (8 K steps; M 4096, N 6144): a cost this small can
  differ by GPU, so time it at your own shape before relying on it. Whether an opening rendezvous orders anything
  differs per kernel (`grouped_correctness.md` §8). Before deleting a barrier, ask whether it is an ordering
  constraint (`../gemm/mainloop.md` §2) or a phase-alignment device, check the output bit-exact against the kept
  version over repeated calls, then time it.

## 3. Few tokens per group: when BLOCK_M = 128 pays
- With few tokens per group an M-split grid of 256-row tiles leaves CUs idle. Halving BLOCK_M doubles the M tiles,
  and it pays while the whole 128-row grid still fits in one round:
  `G · ceil(pm / 128) · ceil(N / 256) ≤ N_CU` with `pm = M_total // G` (the host sees no per-group length). On a
  bf16 Triton M-split grouped GEMM (128×256×64 against 256×256×32 tiles, one tile per workgroup), inside the gate
  (128 and 256 tiles; G 1 and 8, N 2048 and 8192, K 2048 and 7168) BLOCK_M = 256 took 1.38–1.72× the time of
  BLOCK_M = 128 *(field, E44, E45)*. Turbo's fp8 dgrad takes a fixed BLOCK_M = 128 config inside that gate and races
  256-row candidates outside it (`_np_regime`, FP8:2487-2494; FP8:2553-2555).
- Past the gate BLOCK_M = 128 won at none of the 8 places on that kernel, and how much it lost depends on the shape,
  not on how far past the gate it is *(field, E44, E45)*: 7.2% and 7.7% slower at 320 tiles (1.25 rounds; G 1, N
  8192, K 2048 and 7168), 8.3% at 512 tiles (G 8, N 2048, K 2048), 3.5% at 480 tiles (G 1, N 8192, K 2048; a gap
  this small can differ by GPU), no difference at 1024 tiles (G 1, N 8192, both K), 15.6% and 18.7% at 2048 tiles
  (G 8, 4096 tokens per group, N 2048, K 7168 and 2048). Outside the gate start from the 256-row tile; if the
  128-row tile matters, time both at your shape.
- Recompute the grid bound from BLOCK_M (`ceil(M_pad / BM) + G` for a padded grouped grid). On that kernel at G 8,
  4096 tokens per group, N = K = 2048, a bound sized for 256-row tiles launched 1024 of the 2048 128-row tiles: it
  read 2.00× faster than the full 128-row grid and 1.68× faster than BLOCK_M = 256, while the full 128-row grid is
  18.7% slower than BLOCK_M = 256 *(field, E44)*, and its output failed the check against the reference. Before
  believing a tile change, show the full grid ran (`grouped_correctness.md`).

## 4. Boundary half tiles: what to delete, what to keep
When `OUT % BLOCK ≠ 0` and `OUT % BLOCK ≤ BLOCK / 2`, the back half of the last block is padding: its
quadrants' MFMAs and LDS reads are dead. Pick the variant with a scalar branch on `readfirstlane(block == last)`.
Built that way on a FlyDSL bf16 GEMM, the variant added its own body to the code (192 MFMAs at N 336, K 1024; 1536
at N 144, K 4096; none where the dead part is whole waves, which idle) and 0–8 VGPRs (344 → 344, 344 → 352,
364 → 364), with no spill *(field, E46)*.
- **Start by deleting only `ds_read` + MFMA** and keep every g2s, `s_barrier` and `vmcnt` identical, so there
  is no new race surface. Stores of the skipped quadrants can stay unconditional; the descriptor drops them.
  *(field, E16)* MXFP8 wgrad: 6.25–8.16% of the MFMAs on paper, +1.3–4.1% measured (about half: barriers, fills and
  LDS round trips stay). NT, N side only: the worst config +1.9%.
- **Count on 20–50% of the MFMAs saved.** *(field, E17)* fp8 wgrad: a short-N body that saved 6.25% of the MFMAs
  returned 0.6–1.2%, because the L2 hit rate fell 6.4 points and MFMA-busy 5.4 points.
- **Deleting the dead half's g2s: lowering `vmcnt` by the number deleted, when those loads are the youngest in
  flight, is not safe by itself; prove the count by repetition.** The in-flight allowance is "loads issued per
  iteration minus the earliest group".
  - *(field, E20)* MXFP4 whole loop: the whole half-N body (dead MFMAs and B right-half g2s deleted,
    `vmcnt(WLV − n_deleted)`, `WLV` being the full body's allowance) +3.8% geomean, +4.7% worst config.
    *(field, E38)* The g2s deletion was about a quarter of such a gain, and `vmcnt(WLV − n_deleted)` raced at all
    four shapes tried; Turbo's body keeps the g2s and drains to `vmcnt(min(WLV, nsb))`
    (`primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py:1382-1386`). *(field, E21)* MXFP8 NT (all pools prefetched two
    iterations ahead, the deleted pool issued last): drain 6 → 4, the down configs 0.985 → 1.005 against the
    reference.
  - *(field, E23, E24)* fp8 NN dgrad (8 waves): the reduced counts raced at small K. Keeping the loads and deleting only
    MFMAs and stores reused the full body's graded drain and beat the fully drained no-load body by 0.5 points.
    Prove any changed count by repetition at small K and wide N (`../gemm/correctness.md` §3).
- **The two M halves of a tile sit on different waves.** Idling `wave_m == 1` does not shorten the tile;
  re-assign the waves to live rows instead (`../gemm/grid_pricing.md` §8). *(field, E27)* MXFP4 wgrad:
  +0.4–3.1% on the deployment-like configs (median +1.7%). Turbo's MXFP4 wgrad serves a block ragged in both
  dimensions with the N re-tile (MX4:1716-1722).
- **Is the boundary tile on the makespan?** A cheap boundary tile that finishes early, off the makespan, saves
  nothing; that may be why the barrier trim above did nothing on wgrad, but it was not measured. The M-side
  bodies above were measured at 18–35 dispatch rounds, while
  Turbo's fp8 wgrad keeps its M-side boundary body only below 8 rounds: "a cheap tile frees its CU early and
  desyncs the L2-slab phase cohorts (no resync at occ=1) -- pays off shallow, not deep" (FP8:3921-3925;
  `_WGRAD_AFF_ROUNDS`, FP8:4660). Measure at the deployed depth.
- **A second launch costs a fixed ~4.2 µs.** Running a ragged last dispatch round as a second launch of smaller
  tiles is a lever that won and lost on dense GEMMs (`../gemm/grid_pricing.md` §1–§2). On a CUDA-graph timer with
  the cache flushed (`../gemm/measurement.md` §1), a second kernel after aiter's bf16 GEMM added 4.15–4.32 µs to
  GEMMs of 4.3–144 µs (N 3584, K 7168, M 7, 256 and 4096; N 1024, K 512, M 1), with 1 or 256 workgroups alike
  *(field, E47)*: +37% on the 11.0 µs GEMM at M 7. A second launch pays only where it saves more than that
  (`../gemm/small_m.md` §1).

## 5. Tail bodies: compute the hit rate first
The carry cost of a body variant (code size paid by every shape in the module) is in
`../gemm/grid_pricing.md` §8. What the group dimension adds is that the hit rate depends on the
layout and on the token histogram:
- A ragged variable-K output (`OUT_M`, `OUT_N`) is a compile-time property: every call hits the tail body.
- **A narrower body's saving grows with K and with depth.** On a dense FlyDSL bf16 GEMM (128×128 tile, 2×2 waves,
  BLOCK_K 64) with every tile a boundary tile whose right part is dead, a 128×64 body on 64 live columns (half-N)
  and a 128×32 body on 32 (quarter-N) against the full body *(field, E48)*: at 256 tiles (one round) half-N saved
  2.25, 5.29, 12.0 and 61.8 µs at 8, 32, 128 and 512 K phases, quarter-N 6.05, 20.4, 66.3 and 301 µs. The full
  body took 1.13, 1.08, 1.05 and 1.06× the half-N body's time and 1.34–1.43× the quarter-N body's at every K: the
  saving is paid per K phase and does not fade as K grows. At K 2048 the full body took 1.04× the half-N body's
  time at 64 tiles, 1.08× at 256 and 1.27× at 1024 (four rounds of the full body). Gaps of 1.04–1.05× can differ by
  GPU. Before back-calculating a tail tile's gain, fit its saving over a K sweep of your own kernel at its deployed
  tile count.

## 6. Short tiles: where grouped loses to dense
Fit `T_tile = F + n · P` from a K sweep, n K iterations at P each (`../gemm/grid_pricing.md` §6, which
writes it `a · n_kblocks + F`; its pitfalls:
`../gemm/attribution.md` §7).
- **Compare against the weight read first, then against the same kernel at one group.** On aiter's Triton bf16
  grouped GEMM (128×128×64 tile) against the same kernel and config at one group (E = 1), the group dimension cost
  17–25% at 256–1024 rows per group (G 8; N 4096, K 4096, and N 7168, K 2048), 2.5% at 2048 rows and 4.7% at 2048
  rows with K 512 (gaps this small can differ by GPU), and nothing at 4096 rows *(field, E49)*. At 128 rows per group
  (G 32, N 4096, K 4096) and 32 (G 64, N 2048, K 4096) it took 1.44× and 3.57× the one-group time, but ran 212.8
  and 199.3 µs against 195.3 and 195.4 µs for reading its G weights from HBM: 1.09× and 1.02× of that floor, so
  the gap there is bytes, not per-tile cost, and this section does not apply. Name the dense reference: the same
  Triton kernel at E = 1 took 148.2 µs where hipBLASLt took 93.5 µs (M 4096, N 4096, K 4096) *(field, E49)*.
- **Price tile length on the grid, not per tile.** On a dense FlyDSL fp8 GEMM with blockwise scales (N 4096,
  128×128 tile, 64 KiB of LDS, so 2 workgroups fit a CU), a K sweep at 256 tiles (one per CU; M 1024, K 512–8192)
  fits F = 4.56 µs per tile and P = 0.822 µs per K iteration of 128; F is 26% of the wall over the sweep
  *(field, E50)*. At equal FLOPs, many short tiles lost where the long-tile arm filled both workgroup slots of
  each CU or the short tiles ran 4 K iterations: 2048 tiles of 8 iterations took 1.42× the time of 512 of 32, and
  1024 of 4 took 1.25× the time of 256 of 16. Against long tiles at one per CU, short tiles of 8 iterations were 2.8%
  faster (2048 of 8 against 256 of 64) and 4.1% faster (1024 of 8 against 256 of 32), gaps this small can differ
  by GPU. An extra tile per CU cost less than F + n · P: 6.45 µs at 8 K iterations (F + n · P 11.1) and 16.9 µs at
  32 (31.0), because a co-resident tile hides part of it *(field, E50)*. Before predicting a wall from F's share,
  measure the wall against tiles per CU at the deployed tile count.
- What the group dimension puts into F: the group lookup (`grouped_group_mapping.md` §5), dead
  workgroups (§3 there), ragged tiles per group (§4 here), and, expected but not measured, a cold L2 for each
  group's slab (`grouped_scheduling.md` §9).
- For K varying per group the grid is `G × tiles per group`, so G sets the last-round fill: 144 tiles per group fill 18.0
  rounds of 256 CUs at G = 32 and 13.5 at G = 24. Count rounds for every G you deploy
  (`../gemm/grid_pricing.md` §1).

## 7. Store-bound short contractions
A variable-K wgrad writes G full output slices whatever the token split, so groups with few tokens make it
store-bound. The short-contraction blocking with non-temporal C stores, and its crossover, which moves with the
shape, are in `grouped_variable_k.md` §6.

## Verify
- The compile-only dump shows no spill and the expected barrier count before any timing.
- The waves-per-SIMD choice is per layout, with the 4-wave sync gate passed before a 4-wave result is read.
- A small-M tile is used only inside the one-round gate, and the grid bound follows BLOCK_M.
- Every boundary variant keeps the race surface (or proves its changed counts at small K and wide N) and the
  spill count, and its hit rate is computed on the scored distribution.
- A K sweep separates F from P before work on the main loop.

## Related
`grouped_group_mapping.md` · `grouped_scheduling.md` · `grouped_variable_k.md` ·
`grouped_lowprec.md` · `grouped_correctness.md` · `grouped_measurement.md` ·
`../gemm/grid_pricing.md` · `../gemm/mainloop.md` · `../gemm/datapath.md` §6 ·
`../gemm/attribution.md` §7

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §1, Primus-Turbo MXFP8 NT *(field, E2)*: it sat at 246–254 of 256 VGPRs depending on the build, with no spill: a
  16-wave version that computes twice the tile (256×512), each wave's share unchanged, would need four such waves
  per SIMD, about 1000 registers against 512 (estimated).
- §1, at the wall anything that lengthens a live range spills *(field, E4)*: MXFP8 NT at 246/256 arch VGPRs:
  folding the store earlier spilled 18 VGPRs (19% slower), a tile loop 25 (26% slower), holding an A fragment
  across iterations 44 (about 50% slower), each in an isolated timing. A second heavy body in the same kernel
  compiled to 256 VGPRs with 23 spills in the MFMA stream's accumulators; two copies of the same body did not
  spill, one full plus one paired body did.
- §2, the reference the MXFP8 NT kernel was measured against, the fastest 8-bit grouped kernel in that comparison,
  is that wgrad: 4 waves, 1 wave per SIMD, 256 AGPR accumulators, a full
  160 KB of LDS, 0.13 synchronization instructions per MFMA against 0.93 for an 8-wave MXFP8 NT *(field, E6)*.
- §2, 1 wave per SIMD with AGPR accumulators *(field, E7)*: moving a kernel to 4 waves while keeping the 8-wave
  phase skeleton (6.4 `s_barrier` per K iteration, `s_setprio`) lost 31% and 41%. Compile-only gate: at most 3
  `s_barrier` per K iteration and no `s_setprio`; if the gate fails, the attempt says nothing about 4 waves.
- §2 *(field, E8)*: an MXFP8 grouped kernel at 32 groups of 4096 rows, moved to 4 waves with AGPR-tied accumulators
  (no spill), measured 22–30% slower on wgrad and 12% slower on NT: no gain in that regime.
- §2, MXFP8 NT barriers *(field, E10, E11)*: removing the pre-MFMA rendezvous barriers was 3.3% slower overall
  (2.6–6.9% on all 8 NT configs), removing a steady-state barrier 6.1% (worst config 8.7%), merging MFMA phases
  1.6%, all with SNR and determinism intact.
- §2, tail rendezvous: deleting the rendezvous of the last K steps, which issue no new fill but still make the fills
  issued two steps earlier visible across waves, raced on the tensorwise fp8 NT (`grouped_correctness.md` §8).
  *(field, E37)* In a HIP LDS-DMA microbenchmark, a `vmcnt(0)` drain before the second-to-last step's rendezvous
  let the last one go (exact in 16000 runs).
- §3, Primus-Turbo fp8 NN dgrad *(field, E12)*: BLOCK_M = 128 lost once its grid needed 320 tiles on 256 CUs, and
  at about three times that M the 256-row tile was 58% faster. *(field, E13)* At 4096 tokens per expert BLOCK_M =
  128 was 21–23% slower.
- §4, in a whole-loop asm kernel, keep each variant's register footprint. Variants that pin register windows
  share one allocation. *(field, E18, E19)* fp8 wgrad: one variant that dropped a dead operand pool (and its `ds_read`s)
  on 12 of 276 tiles made the whole kernel spill 16 VGPRs and the gate_up wgrad 14.6% slower (−2.8% on the
  geomean over all 14 configs). On MXFP4, deleting
  MFMAs plus one g2s group kept the spill count at 0. Check the spill count after adding any variant.
- §4 *(field, E22)*: the dead half's g2s deleted on MXFP8 wgrad, where the deleted pool is one iteration ahead and
  issued first: 0.09% slower.
- §4, the barrier pair around an empty phase can go with its quadrant. *(field, E25, E26)* NT half-N body: 8 → 5
  barriers per K iteration, +1.0–1.5% on the down configs; on MXFP8 wgrad at 32 groups, the same change left the score
  flat (+0.01%) while the wgrad configurations read slower (geomean 1.1370 against 1.1393; the heavy gate_up one 1.320
  against 1.342–1.353).
- §4 *(field, E28)*: fp8 per-tensor wgrad, last M block with its upper `a` half all padding, `a_halves = 1`:
  +4.5–5.8%.
- §4, leave boundary tiles where they are *(field, E29, E30)*: moving the half-price tiles (an N-first band walk,
  or the ends of the groups) cost 0.8–1.0 points of band locality. Peeling the boundary strip into a second dispatch
  was 2.9% slower overall and 4.6% on the worst config (MXFP8 NT): the strip loses the A slab it shared in L2.
- §5, a ragged M tail of an M-split layout (MoE expert GEMMs, forward, dgrad) exists per group and depends on the
  group lengths. *(field, E32)* Under the scored
  skew 19 of 529 M blocks (3.59%) had a remainder ≤ 128 rows; under balanced tokens, none. With the tail tile
  an estimated ~17% faster the estimated bound was 0.6–0.7 points on each of two cells. Measured, the two skewed cells gained 0.44
  and 0.30 points, the two balanced cells of the same module lost 0.31 and 0.34 to the carry, and the
  geomean moved −0.13%.
- §5 *(field, E33)*: disabling the half-N body of an MXFP4 kernel cost 1.79 points of the 8-cell geomean (NT and
  wgrad cells, 7 of 8 in the same direction); re-tiling it to quarter-N gained another 0.67–1.09 points per NT cell.
- §6, for the two grouped kernels priced with a K sweep the answer was the same:
  - *(field, E34)* MXFP4 grouped: P = 1.565 µs per K phase against an estimated 1.59 µs derived from the dense MXFP4 kernel's
    5405 TF/s. The steady state ran at dense speed; the whole loss against dense was in F = 7.81 µs per tile.
  - *(field, E35)* MXFP8 NT against the fastest fp8 wgrad, at G = 4: 6192 tiles of 23 K iterations against 1008 of
    134; F was 15.7% of the wall against ≤3.7%, while MXFP8's P (1.164 µs) beat the reference's (≤1.35). Pushing F's
    share to the reference's level predicts the wall 779 → 673 µs, an estimated ratio of 1.06. The same table
    carried the control: two of the three cells with 45 K iterations per tile passed, none of the nine with 23.
  - *(field, E36)* That F split into launch 1.39, group decode 0.85, C store 2.37 and cold fill 0.80 µs.
  - So on these two kernels the gap lay in F (lookup, decode, store overlap, boundary bodies, kernel-argument preload:
    `../gemm/small_m.md` §6) and in tile length (`grouped_scheduling.md` §6–§7), not the main loop's rate.
    The main loop can still pay (deeper B pools on a per-tensor fp8 wgrad, `grouped_variable_k.md` §8), and on
    MXFP8 NT more tiles per workgroup spilled at the register wall (§1).

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The month is the run's where the record dates it;
where it does not, the line says which date it is. "Turbo" is Primus-Turbo; "gm" is a tuning run's geomean score; gpt-oss
shapes are G=32 experts, 131072 routed tokens, hidden 2880 (padded to 2944), except in E4, E6, E7, E11, E30, E35 and
E36, which ran G=4 with the same 131072 tokens.

- E2 [2026-07, gfx950, FlyDSL ?, N=?, ISA dump] `kernel_grouped_mxfp8_nt_1`: num_vgpr 254, num_agpr 0, spill 0; a 2026-08 build of the same kernel sat at 246/256 with 10 VGPRs to spare (Turbo MXFP8 grouped NT, gpt-oss)
- E4 [2026-08, gfx950, FlyDSL ?, N=?, compile-only ISA gate, then isolated timing probes against a baseline of about 0.835 ms] at 246/256 arch VGPRs: each quadrant's store moved right after its last MFMA phase, vgpr 256 / spill 18, 0.9951 ms (−19%); one workgroup walking 2 tiles, spill 25, 1.0528 ms (−26%); an A fragment kept live across the iteration, vgpr 256 / spill 44, 1.2504 against 0.8365 ms (−50%); the run's summary lists the three as +24 / +25 / +44 and −19 … −26%, its 24 being the VGPRs still live at the store fold point; one body 244 / spill 0, two identical bodies 244 / 0, one full plus one paired body 256 / spill 23 (Turbo MXFP8 grouped NT, gpt-oss)
- E6 [2026-08, gfx950, FlyDSL ?, N=?, ISA instruction census of both kernels] synchronization and scheduling instructions per MFMA: 0.933 for the 8-wave MXFP8 NT against 0.126 for `kernel_grouped_tn_wgrad_4wave_0` (4 waves, 1 wave per SIMD, LDS 163840, 256 AGPR accumulators) (Turbo MXFP8 grouped NT against the fp8 per-tensor grouped wgrad, gpt-oss)
- E7 [2026-08, gfx950, FlyDSL ?, N=2, tuning run bench] 4-wave geometry with the 8-wave synchronization skeleton (6.39 `s_barrier` per K iteration, `s_setprio`): −31% (an earlier attempt) and −41% (a later one) (Turbo MXFP8 grouped NT, gpt-oss)
- E8 [2026-08, gfx950, FlyDSL ?, N=?, the runs' own timing] 4 waves at one wave per SIMD with AGPR-tied accumulators, against the 8-wave build at 246 arch VGPRs: the wgrad variant passed the compile gate (arch VGPRs 184, spill 0) and measured 22–30% slower (MFMA pipe utilization 44.5% against 70.0%); the NT variant (arch VGPRs 192, 256 AGPRs, spill 0) read 8.36 ms, 11.9% slower on all six configurations; the wgrad variant was deleted and the NT variant reverted to the 8-wave default (Turbo MXFP8 grouped GEMM, G=32, 4096 tokens per expert)
- E10 [2026-07, gfx950, FlyDSL ?, N=1, tuning run score: geomean of t_tw / t_mx over 14 configurations, kernel-only] pre-MFMA rendezvous barriers removed (8 → 5 per K iteration): gm 1.06572 → 1.03039 (−3.3%), all 8 NT configurations −2.6 to −6.9%, SNR and determinism passing; MFMA phases merged (8 → 4 barriers per K iteration): 1.0610 → 1.04424 (−1.6%) (Turbo MXFP8 grouped NT, gpt-oss)
- E11 [2026-08, gfx950, FlyDSL ?, N=?, tuning run bench] the steady-state barrier after c11 removed: gm −6.1%, min −8.7% (Turbo MXFP8 grouped NT, gpt-oss)
- E12 [2026-07, gfx950, FlyDSL ?, N=?, ?] dgrad `bm128` small-M branch: at M ≥ 1280 (N=8192) the 128-row grid is 320 tiles > 256 CUs and `bm128` loses; at M=4096 `bm256` +58%; unverified (Turbo FlyDSL fp8 per-tensor grouped dgrad)
- E13 [2026-08, gfx950, FlyDSL ?, N=?, isolated A/B at the deployed 4096 tokens per expert, outputs bitwise identical] NN dgrad `BLOCK_M=128`: −20.87% (`bm128_g8` −22.77%) (Turbo fp8 per-tensor grouped NN dgrad, gpt-oss down projection)
- E16 [2026-07, gfx950, FlyDSL ?, N=1, tuning run score of E10] wgrad M+N boundary quadrant skip: gm 1.05231 → 1.06572 (+1.27%), the six wgrad configurations +1.3–4.1% (down +3.6–4.1%, gate_up +1.3–3.1%) against 8.16% / 6.25% of the MFMAs on paper; NT N side only: min 0.97303 → 0.99180 (+1.9%) (Turbo MXFP8 grouped GEMM, gpt-oss)
- E17 [2026-08, gfx950, FlyDSL ?, N=1, one rocprofv3 pass with 5 counters] the down short-N remainder body: MFMA −6.25%, wall +0.6–1.2%, L2 hit −6.4 points, MFMA busy −5.4 points; unverified (Turbo fp8 per-tensor grouped wgrad, 32 experts at 18 / 34.5 dispatch rounds)
- E18 [2026-08, gfx950, FlyDSL ?, N=1, tuning run score (geomean of t_mx / t_tw over 14 configurations)] the dead b1 pool deleted from the (2,1) variant only: `vgpr_spill_count` 0 → 16, gm 0.9847 → 0.9573 (−2.8%), wgrad gate_up −14.6% (dead-pool tiles 12 of 276) (Turbo fp8 per-tensor grouped wgrad, 4-wave whole loop, gpt-oss)
- E19 [2026-08, gfx950, FlyDSL ?, N=?, ISA dump] MXFP4 half-N body deleting MFMAs and one BR g2s group: vgpr 428 → 432, agpr 256, spill 0 (Turbo MXFP4 grouped GEMM, gpt-oss)
- E20 [2026-08, gfx950, FlyDSL ?, N=3, tuning run score gm_ratio: geomean over 18 configurations of t_MXFP8 / t_MXFP4] the half-N body (the dead half's MFMAs and its B right-half g2s group deleted, the partial vmcnt tightened by that group's count, `_WLV − nsb`) in both the NT and the wgrad kernel, against no boundary body: gm +3.8%, min +4.7% (medians of three reads), deterministic (Turbo MXFP4 grouped GEMM, gpt-oss)
- E21 [2026-07, gfx950, FlyDSL ?, N=2, tuning run score of E10] half-N body also dropping the B-side g2s with the drain 6 → 4: gm 1.07080 / 1.07084, min 1.00275 / 1.00288; also reported: fwd down balanced 0.985 → 1.005 and dgrad down balanced 0.988 → 1.006 (Turbo MXFP8 grouped NT, gpt-oss)
- E22 [2026-07, gfx950, FlyDSL ?, N=1, tuning run score of E10] the same surgery on wgrad (its A1 pool at distance 1, issued first): 1.06991 (−0.09%), the six wgrad configurations flat to −1.6%
- E23 [2026-07, gfx950, FlyDSL ?, N=?, determinism probe] the NN dgrad half-N no-load body with derived reduced wait counts under-drained at small K-iteration counts (SNR 75 dB, not deterministic) (Turbo fp8 per-tensor grouped NN dgrad; 2026-07-30; the kernel's comment)
- E24 [2026-08, gfx950, FlyDSL ?, N=1, tuning run score] `nn_halfn_noload=False` (loads kept, MFMAs and stores deleted, against the fully drained no-load body): gm 0.99372 → 0.99600, dgrad 0.9890 → 0.9940 (Turbo fp8 per-tensor grouped NN dgrad, gpt-oss)
- E25 [2026-07, gfx950, FlyDSL ?, N=?, ?] NT half-N body 8 → 5 barriers per K iteration: fwd/dgrad down balanced +1.0–1.5%, gm +0.13%; reported 2026-07-29 (Turbo MXFP8 grouped NT)
- E26 [2026-07, gfx950, FlyDSL ?, N=1, tuning run score of E10 against two baseline runs] the same gating on wgrad: gm 1.08500 against 1.08492 / 1.08459 (+0.01%), wgrad geomean 1.1370 against 1.1393, gate_up heavy 1.320 against 1.342 / 1.347 / 1.353 (Turbo MXFP8 grouped wgrad, gpt-oss G=32)
- E27 [2026-08, gfx950, FlyDSL ?, N=5+3, tuning run score (medians of 5 runs and of a 3-run same-tree control)] the M-side half tile with the waves re-assigned to live rows: gm 98.50 → 99.10; down wgrad 3921.6 / 3800.3 / 3840.3 → 4043.4 / 3872.6 / 3903.1 TF/s, gate_up 4078.2 / 3963.6 / 3929.4 → 4096.2 / 4033.5 / 3956.8 (+0.4 to +3.1%, median +1.7%) (Turbo MXFP4 grouped wgrad, gpt-oss deploy regime, 4096 tokens per expert)
- E28 [2026-07, gfx950, FlyDSL ?, N=?, drift-immune A/B with the new, old and ASM kernels interleaved per rep] `a_halves=1` on the last M block: gate_up balanced 1.111 → 1.164, skew 1.115 → 1.179; down 1.142 → 1.204, 1.106 → 1.155 (ratios against an ASM kernel, +4.5 to +5.8%) (Turbo fp8 per-tensor grouped wgrad 4-wave, gpt-oss)
- E29 [2026-08, gfx950, FlyDSL ?, N=?, tuning run score medians] moving the half-price tiles: an N-first band walk 98.03 against 99.07; the boundary tiles moved to the group ends −0.8 (Turbo MXFP4 grouped wgrad, gpt-oss deploy regime)
- E30 [2026-08, gfx950, FlyDSL ?, N=?, tuning run score] a 512×128 tail strip as a second dispatch: gm 0.94075 against 0.96839 (−2.9%), min −4.6%; the extra launch measured 1.9 µs (Turbo MXFP8 grouped NT, gpt-oss)
- E32 [2026-09, gfx950, FlyDSL 0.2.4, N=5, tuning run score: frozen-denominator geomean over 8 cells, each cell drift-corrected against 4 inert wgrad cells] a runtime M-tail body: B−A +0.44 (fc2_fwd@skew), +0.30 (fc1_dgrad@skew), −0.31 and −0.34 on the two balanced cells, gm −0.134 ± 0.045; under the scored skew 19 of 529 M blocks (3.59%) had a remainder ≤ 128 rows and balanced none (counted from a sampled distribution) (Turbo plain MXFP4 grouped NT, gpt-oss)
- E33 [2026-09, gfx950, FlyDSL 0.2.4, N=2, tuning run score of E32] the half-N body disabled: gm 100.20 → 98.41 (−1.79, 7 of 8 cells the same direction); quarter-N: the four NT cells +0.67 to +1.09 in two runs (fc2_fwd +1.07 / +1.09, fc1_dgrad +0.67 / +1.07)
- E34 [2026-08, gfx950, FlyDSL ?, N=?, kernel trace of the main kernel only, six-point K sweep fit] F = 7.81 µs per tile, P = 1.565 µs per phase; the 1.59 µs is computed from the dense MXFP4 kernel's 5405 TF/s (Turbo MXFP4 grouped NT, gpt-oss)
- E35 [2026-08, gfx950, FlyDSL ?, N=?, one trace, arms interleaved; F from the four-part pricing of E36] forward down balanced: 6192 tiles of 23.0 K iterations against 1008 of 134.3; wall 779.3 against 712.7 µs; P 1.164 against ≤ 1.351 µs; F share 15.7% against ≤ 3.7%; in the 18-cell table the three n=45 cells read 0.984 / 1.032 / 1.013 (two passing) and the nine n=23 cells all ≤ 0.978 (Turbo MXFP8 grouped NT against the fp8 per-tensor 4-wave wgrad, gpt-oss)
- E36 [2026-08, gfx950, FlyDSL ?, N=?, pricing probes kept out of the tree] F = launch 1.39 + group decode 0.85 + C store 2.37 + cold fill 0.80 µs (5.43 µs, closed to 0.4%) (Turbo MXFP8 grouped NT)
- E37 [2026-11, gfx950 (MI355X), HIP 7.15 microbenchmark (no FlyDSL kernel), N=2000 runs per arm and configuration, checked against a host reference] 8 waves, LDS filled by `buffer_load_dwordx4 … lds` two K steps ahead and read across waves: a `vmcnt(0)` drain at step K−2 with step K−1's rendezvous deleted 0 of 16000 runs wrong (8 configurations); both tail rendezvous deleted 1917–2000 of 2000 wrong in each of the four configurations without an injected delay
- E38 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=10 rounds, arms interleaved; A-vs-A 0.28%] Turbo ca1fdd67 MXFP4 grouped NT, half-N boundary body, G=16, N=1152, K=4224: the body with the B right-half g2s deleted +6.56% against no body, deleting the g2s on top of the dead half's `ds_read`s and MFMAs +1.54%; with `vmcnt(WLV − nsb)` repeat calls differed from the first at all four shapes tried
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only ISA dump, run again on a second GPU] registers (arch + acc) and spills: 8 waves (2×4), 256×256 flat 246 / 0, half-tile interleaved 232 / 0, 256×320 256 / 60, 320×256 256 / 49; 4 waves (2×2), 256×256 426 / 0, 256×320 512 / 5; wall time of the dump build (first call) 0.90, 0.94, 1.33, 1.36, 2.02 and 4.79 s in that order (aiter's FlyDSL bf16 GEMM, 2 LDS stages, BLOCK_K 64) check: checks/moe__grouped_tile_pricing__01_1_the_register_wall_comes_before_lds/check_1.py
- E41 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer with the cache flushed, paired rounds, run again on a second GPU] tile one step past 256×256 over the same body at 256×256: 8-wave 256×320 (60 spills) 1.44 / 2.64 / 2.70 / 1.49 / 2.68 at M×N×K 4096×5120×4096, 4096×4096×4096, 8192×8192×4096, 4096×5120×1024, 2048×5120×8192; 320×256 (49 spills) 0.92 / 1.61 / 1.61 / 1.33 at 5120×4096×4096, 4096×4096×4096, 8192×8192×4096, 10240×8192×4096; 4-wave 256×320 (5 spills) over 4-wave 256×256 0.79 / 1.36 / 1.37 / 0.82 / 1.43 at 4096×5120×4096, 4096×4096×4096, 8192×8192×4096, 4096×5120×1024, 2048×5120×8192; 4-wave 256×320 over 8-wave flat 256×256 0.89 (4096×5120×4096); over the half-tile-interleaved 256×256: 4-wave 256×320 1.10 (4096×5120×4096), 320×256 1.13 (5120×4096×4096) and 1.60 (10240×8192×4096); flat 202.7 µs, half-tile interleaved 164.4 µs at 4096×5120×4096; SNR equal across arms; control 1.000 (aiter's FlyDSL bf16 GEMM) check: checks/moe__grouped_tile_pricing__01_1_the_register_wall_comes_before_lds/check_1.py
- E42 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer with the cache flushed, paired rounds, run again on a second GPU] dense fp8 NT GEMM (per-row × per-column scales, preshuffled B), the same kernel's 4-wave and 8-wave builds forced at each M: 4-wave (128-wide N tile, B in registers) over 8-wave (208/256×256 tile, A and B in LDS) at N 6288, K 7168: 0.43 / 0.83 / 1.22 / 1.43 / 1.28 / 1.11 at M 256 / 1024 / 1536 / 2048 / 4096 / 8192 (8-wave grid 25 / 125 / 200 / 250 workgroups at the first four); 1.15 at N 6144, K 1024, M 4096; 0.87 / 1.29 at N 2048, K 7168, M 4096 / 16384 (160 / 632 workgroups); 4-wave with LDS padded to 84 KiB (1 wave per SIMD) over its own 2 waves per SIMD: 1.000 (no difference) at M 256, 1.11 / 1.09 / 1.14 / 1.16 / 1.14 at M 1024–8192 (N 6288), 1.25 (N 6144, K 1024), 1.11 / 1.16 (N 2048); control 1.000 check: checks/moe__grouped_tile_pricing__02_2_waves_per_simd_decide_per_layout/check_1.py
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer with the cache flushed, paired rounds, run again on a second GPU; output gate: bit equality with the 8-barrier kernel over 4 repeated calls] 8-wave ping-pong fp8 NT GEMM, 8 `s_barrier` per K step: 6 barriers (two bare pre-MFMA rendezvous removed) over 8, bit-exact: 1.026 / 1.032 / 1.046 at N 6288, K 7168, M 2048 / 4096 / 8192, 1.030 at N 2048, K 7168, M 16384, 1.004 (no difference) at N 6144, K 1024, M 4096; 4 barriers (the one after each MFMA cluster removed): 4 of 4 calls wrong at all 5 shapes; control 1.001 check: checks/moe__grouped_tile_pricing__02_2_waves_per_simd_decide_per_layout/check_2.py
- E44 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, CUDA-graph timer with the cache flushed, paired rounds, run again on a second GPU] bf16 M-split grouped GEMM, one tile per workgroup, BLOCK_M 256 (256×256×32) over BLOCK_M 128 (128×256×64), K 2048: inside the gate 1.72 (G 1, 512 tokens, N 8192, 128 tiles), 1.60 (G 1, 1024 tokens, 256 tiles), 1.65 (G 8, 256 tokens, N 2048, 128 tiles), 1.38 (G 8, 512 tokens, 256 tiles); past it 0.93 (G 1, 1280 tokens, 320 tiles), 0.99 (no difference; G 1, 4096 tokens, 1024 tiles), 0.92 (G 8, 1024 tokens, 512 tiles), 0.84 (G 8, 4096 tokens, 2048 tiles); BLOCK_M 128 with the grid sized for 256-row tiles (half the tiles launched, output failing the reference) at G 8, 4096 tokens, N 2048: full 128-row grid over it 2.00, BLOCK_M 256 over it 1.68; all full-grid arms 55.6 dB against an fp32 reference; control 1.002 check: checks/moe__grouped_tile_pricing__03_3_few_tokens_per_group_when_block_m_128_/check_1.py
- E45 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, CUDA-graph timer with the cache flushed, paired rounds, run again on a second GPU] the kernel of E44, BLOCK_M 256 over BLOCK_M 128: K 7168: 1.63 (G 1, 1024 tokens, N 8192, 256 tiles), 0.93 (G 1, 1280 tokens, 320 tiles), 0.99 (no difference; G 1, 4096 tokens, 1024 tiles), 0.87 (G 8, 4096 tokens, N 2048, 2048 tiles); K 2048: 0.97 (G 1, 1920 tokens, N 8192, 480 tiles); control 1.001 check: checks/moe__grouped_tile_pricing__03_3_few_tokens_per_group_when_block_m_128_/check_2.py
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only ISA dump, run again on a second GPU] half-N variant behind a `readfirstlane` branch on the last block: MFMAs in the variant body 192 (N 336, K 1024), 1536 (N 144, K 4096), 0 (N 480, K 1024, dead waves idle); VGPRs full body only against full body + variant 344 / 344, 344 / 352, 364 / 364, no spill in any; outputs bit-identical to the full body (FlyDSL bf16 GEMM with a ring of LDS stages) check: checks/moe__grouped_tile_pricing__04_4_boundary_half_tiles_what_to_delete_wha/check_3.py
- E47 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer with the cache flushed, paired rounds, run again on a second GPU] a second kernel (1 or 256 workgroups, one store each) after aiter's bf16 GEMM, µs added: 4.15 / 4.19 at N 3584, K 7168, M 7 (GEMM alone 11.0 µs, ratio 1.37 / 1.38), 4.20 / 4.22 at M 256 (29.2 µs), 4.25 / 4.32 at M 4096 (144.1 µs), 4.19 / 4.20 at N 1024, K 512, M 1 (4.3 µs, ratio 1.98); controls 1.000–1.002 check: checks/moe__grouped_tile_pricing__04_4_boundary_half_tiles_what_to_delete_wha/check_2.py
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer with the cache flushed, paired rounds, run again on a second GPU] dense bf16 GEMM, 128×128 tile, 2×2 waves, BLOCK_K 64, every tile a boundary tile: full 128×128 body over a 128×64 body on 64 live columns 1.13 / 1.08 / 1.05 / 1.06 and over a 128×32 body on 32 live columns 1.43 / 1.40 / 1.34 / 1.41 at K 512 / 2048 / 8192 / 32768 (8 / 32 / 128 / 512 K phases, M 32768, 256 tiles); saved per launch: half-N 2.25 / 5.29 / 12.03 / 61.84 µs, quarter-N 6.05 / 20.43 / 66.33 / 301.26 µs; at K 2048: half-N 1.04 / 1.27 and quarter-N 1.39 / 1.51 at M 8192 / 131072 (64 / 1024 tiles); outputs 55.6 dB against an fp32 reference; control 1.000 check: checks/moe__grouped_tile_pricing__05_5_tail_bodies_compute_the_hit_rate_first/check_1.py
- E49 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, CUDA-graph timer with the cache flushed, paired rounds, run again on a second GPU] aiter's Triton bf16 grouped GEMM, 128×128×64, G weights, over the same kernel and config at E = 1 (one weight, same FLOPs): 1.02 (no difference) / 1.03 / 1.17 / 1.20 at G 8 with 4096 / 2048 / 1024 / 512 rows per group (N 4096, K 4096); 1.25 at G 8, 256 rows, N 7168, K 2048; 1.05 at G 8, 2048 rows, K 512; 1.44 at G 32, 128 rows, N 4096, K 4096 (212.8 µs); 3.57 at G 64, 32 rows, N 2048, K 4096 (199.3 µs); time to read the G weights (half a device copy of them) 195.3 and 195.4 µs at those two; the same kernel at E = 1 148.2 µs against hipBLASLt 93.5 µs at M 4096, N 4096, K 4096; outputs above 40 dB against an fp32 per-group reference; control 1.000 check: checks/moe__grouped_tile_pricing__00_route_here_when/check_1.py
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph timer with the cache flushed, paired rounds, run again on a second GPU] dense fp8 GEMM with blockwise scales, N 4096, 128×128 tile, 2 LDS stages (64 KiB, 2 workgroups per CU): at M 1024 (256 tiles) wall 8.01 / 11.19 / 17.53 / 30.77 / 57.27 µs at K 512–8192 (4–64 K iterations of 128), fit F 4.56 µs, P 0.822 µs, F 26% of the wall; equal FLOPs, short over long: 2048 × 8 iterations over 256 × 64 0.97, 1024 × 8 over 256 × 32 0.96, 1024 × 4 over 256 × 16 1.25, 2048 × 8 over 512 × 32 1.42; wall at 1 / 2 / 4 / 8 tiles per CU 11.22 / 16.54 / 29.42 / 55.96 µs (K 1024) and 30.73 / 39.33 / 74.78 / 145.89 µs (K 4096), one more tile per CU 6.45 and 16.89 µs (fit); output bit-identical to the baseline; control 1.000 check: checks/moe__grouped_tile_pricing__06_6_short_tiles_where_grouped_loses_to_den/check_1.py
