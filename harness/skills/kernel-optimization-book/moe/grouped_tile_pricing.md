---
title: "Grouped GEMM — tile, occupancy and boundary bodies per layout, priced before building"
kind: topic
lever: grouped_tile_pricing
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", transposed-operand, variable-k, small-m, ragged-tail, register-saturated]
flydsl: 0.3.2
basis: "measured N=3 where an evidence line ends with a check (flushed graph timer, compile-only ISA counts, bitwise gates, rerun on a second GPU); other lines and the Unverified records are field records; kernel descriptions read from source"
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:2487
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:2553
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:3921
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:1689
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:1716
  - cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md
  - cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/mxfp4_moe_gluon_dim6144.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# Pricing the tile, the occupancy and the boundary bodies of a grouped GEMM

> Primus-Turbo's grouped GEMMs reuse the dense 256×256 tile, and on MXFP4 NT the main loop ran at dense speed (§6):
> the group dimension changes the price of everything around the loop (more tiles per FLOP, more ragged tiles, a
> per-tile group lookup). MoE expert GEMMs are the NT layout; in a sorted-token kernel tile-M is also the sort unit
> (`grouped_sorted_tokens.md` §5). Round counting, split-K, the fixed-cost fit and body carry cost:
> `../gemm/grid_pricing.md`; registers and the K loop: `../gemm/mainloop.md`. "FP8" and "MX4" are Primus-Turbo's
> `primus_turbo/flydsl/grouped_gemm/grouped_gemm_{fp8,mxfp4}_kernel.py` at `ca1fdd67`.

## Route here when
- You want a bigger tile, more waves per SIMD, or a smaller tile for few tokens per group.
- An M-split grouped GEMM with few tokens per group is far from roofline.
- Output dimensions are not multiples of 256 and the last tile of a group or of N is mostly padding.
- A grouped kernel runs its main loop at dense speed and still trails dense by 10% or more.
- A MoE expert GEMM's tiles run only a few K iterations (a short K, as stage 2 at a small inter dim): §6.

**Somewhere else if:** group lookup and dead workgroups → `grouped_group_mapping.md`; tile order and tiles per
workgroup → `grouped_scheduling.md`; K varying per group → `grouped_variable_k.md`; MX scale layout →
`grouped_lowprec.md`.

## 1. The register wall comes before LDS
256×256 is the largest tile that fits, for both large-tile loop designs (`../gemm/mainloop.md` §1). On aiter's
FlyDSL bf16 GEMM, 256×256 compiles without a spill with 8 waves (246 of 256 registers flat, 232 half-tile
interleaved) and with 4 (426 of 512); the next tile up, 256×320 or 320×256, spills with both *(field, E40)*.
- **8 waves, 2 per SIMD:** 128 fp32 accumulators per lane at 256×256; doubling a side is far out of reach.
- **4 waves, 1 per SIMD:** `BM × BN ≤ 4 waves × 64 lanes × 256 AGPRs = 65536`, exactly 256×256. In the MXFP4 grouped
  kernel BM must also be a multiple of 256 (scale-slab layout, `grouped_lowprec.md` §4).
- **So the operand fill cannot shrink by tiling:** a `buffer_load … lds` costs the cache lines it covers
  (`../gemm/datapath.md` §6); lines per unit of MFMA work go as `(BM + BN) / (BM · BN)`, independent of BLOCK_K.
- **Past the wall a spill costs more than its count suggests.** One step past 256×256 lost at 11 of 14 places
  (1.33–2.70× the time; 5 spills cost 1.36–1.43×) and won only where it removed a round of tiles on 256 CUs (320 →
  256 tiles: 0.79–0.92×; 1280 → 1024 still lost, 1.33×) *(field, E41)*. The half-tile-interleaved 256×256 body beat
  each spilling tile it was timed against, winners included. Time a spilling tile only when it removes a round, against the best non-spilling body.
- **Gate on a compile-only ISA dump** (0.9–4.8 s per configuration *(field, E40)*): `.vgpr_count`, `.agpr_count`,
  `vgpr_spill_count`, `group_segment_fixed_size`, the `s_barrier` count (`../gemm/mainloop.md` §10;
  `../flydsl/gemm.md` § mainloop §10).

## 2. Waves per SIMD: decide per layout
- **1 wave per SIMD is a transpose-read device, not an NT one.** It paid on fp8 grouped kernels where both operands
  are transpose-read (wgrad, NN dgrad; `grouped_variable_k.md` §8). A dense fp8 NT GEMM forced from 2 waves per SIMD
  to 1 was 8.7–24.6% slower, no different only where the grid had fewer workgroups than CUs *(field, E42)*. Do not
  move an NT kernel to 1 wave per SIMD without measuring it.
- **The grid decides the workgroup's wave count:** on that GEMM, with 160 or fewer 8-wave workgroups on 256 CUs the 4-wave kernel
  was faster (0.43–0.87× the time), with 200 or more the 8-wave one (1.11–1.43×) *(field, E42)*; between, measure.
  (The arms also differ in tile and B staging.)
- **1 wave per SIMD with AGPR accumulators is a direction to test, not a rule;** freed registers buy nothing by
  themselves (`../gemm/mainloop.md` §4).
- **On MXFP4 NT, splitting the tile for more waves per SIMD costs feed** (halved MFMA streams, more `ds_read` →
  MFMA bubbles, one LDS read port). Turbo keeps its MXFP4 wgrad at `OCC = 1` (MX4:1689).
- **Of the 8-wave NT barriers that look removable, some order LDS reuse and some only align phases.** On a dense fp8
  NT ping-pong GEMM, dropping the barrier after each MFMA cluster made the output wrong on every call; dropping the
  two bare pre-MFMA rendezvous stayed bit-exact and was 2.6–4.6% slower at K 7168 and no different at K 1024
  *(field, E43)*. Before deleting a
  barrier, ask whether it orders something (`../gemm/mainloop.md` §2, `grouped_correctness.md` §8), check the output
  bit-exact over repeated calls, then time it.

## 3. Few tokens per group: when BLOCK_M = 128 pays
- Halving BLOCK_M pays while the whole 128-row grid fits in one round:
  `G · ceil(pm / 128) · ceil(N / 256) ≤ N_CU` with `pm = M_total // G`. Inside that gate BLOCK_M = 256 took 1.38–1.72×
  the time of 128 on a bf16 Triton M-split grouped GEMM *(field, E44, E45)*. Turbo's fp8 dgrad does the same
  (`_np_regime`, FP8:2487-2494; FP8:2553-2555).
- Past the gate BLOCK_M = 128 won nowhere on that kernel (from no difference to 18.7% slower, by shape) *(field, E44, E45)*: start
  from the 256-row tile and time both if it matters.
- **Recompute the grid bound from BLOCK_M** (`ceil(M_pad / BM) + G`). A bound sized for 256-row tiles launched half
  the 128-row tiles: 2.00× "faster" and wrong output *(field, E44)*. Show the full grid ran before believing a tile
  change (`grouped_correctness.md`).

## 4. Boundary half tiles: what to delete, what to keep
When `OUT % BLOCK ≠ 0` and `OUT % BLOCK ≤ BLOCK / 2`, the back half of the last block is padding. Pick the variant with a scalar branch on
`readfirstlane(block == last)`; on a FlyDSL bf16 GEMM it added 0–8 VGPRs and no spill *(field, E46)*.
- **Start by deleting only `ds_read` + MFMA**, every g2s, `s_barrier` and `vmcnt` kept, so no new race surface;
  stores can stay unconditional. MXFP8 wgrad: 6.25–8.16% of the MFMAs on paper, +1.3–4.1% measured *(field, E16)*.
- **Count on 20–50% of the MFMAs saved:** on fp8 wgrad 6.25% fewer MFMAs returned 0.6–1.2% (L2 hit and MFMA busy fell)
  *(field, E17)*.
- **Deleting the dead half's g2s and lowering `vmcnt` by that count is not safe by itself; prove it by repetition.**
  The whole half-N body gained +3.8% geomean on MXFP4 *(field, E20)*, the g2s part about a quarter of it, and
  `vmcnt(WLV − n_deleted)` raced at all four shapes tried; Turbo keeps the g2s and drains to `vmcnt(min(WLV, nsb))`
  (`primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py:1382-1386`) *(field, E38)*. On MXFP8 NT with the deleted pool
  issued last, drain 6 → 4 worked *(field, E21)*; on fp8 NN dgrad the reduced counts raced at small K, and keeping
  the loads won *(field, E23, E24)*. Prove a changed count at small K and wide N (`../gemm/correctness.md` §3).
- **The two M halves of a tile sit on different waves:** re-assign the waves to live rows rather than idling
  `wave_m == 1` (`../gemm/grid_pricing.md` §8): +0.4–3.1% on MXFP4 wgrad *(field, E27)*; Turbo does the N re-tile
  (MX4:1716-1722).
- **Is the boundary tile on the makespan?** One that finishes early saves nothing. Turbo's fp8 wgrad keeps its M-side
  boundary body only below 8 rounds ("pays off shallow, not deep", FP8:3921-3925; `_WGRAD_AFF_ROUNDS`, FP8:4660).
  Measure at the deployed depth.
- **A second launch cost a fixed ~4.2 µs on the earlier timer** (4.15–4.32 µs whatever its size; +37% on an
  11.0 µs GEMM) *(field, E47)*; the timer since it signals only the timed kernels reads a one-workgroup empty kernel
  at about 2.2 µs, more for a larger grid (`../pitfalls/profiled_timer_floor.md` E9, E10). A second launch pays only
  where it saves more (`../gemm/grid_pricing.md` §1–§2, `../gemm/small_m.md` §1).

## 5. Tail bodies: compute the hit rate first
Carry cost of a body variant: `../gemm/grid_pricing.md` §8. The group dimension makes the hit rate depend on the
layout and the token histogram:
- A ragged variable-K output (`OUT_M`, `OUT_N`) is compile-time: every call hits the tail body.
- **A narrower body's saving grows with K and with depth:** on a dense bf16 GEMM with every tile a boundary tile, the
  full body took 1.05–1.13× the half-N body's time at 256 tiles and 1.34–1.43× the quarter-N body's at every K, and 1.04× / 1.08× /
  1.27× the half-N body's at 64 / 256 / 1024 tiles at K 2048 *(field, E48)*; gaps of
  1.04–1.05× can differ by GPU. Fit the saving over a K sweep of your kernel at its
  deployed tile count.

## 6. Short tiles: where grouped loses to dense
Fit `T_tile = F + n · P` from a K sweep (`../gemm/grid_pricing.md` §6; pitfalls `../gemm/attribution.md` §7).
- **Compare against the weight read first, then the same kernel at one group.** On aiter's Triton bf16 grouped GEMM
  the group dimension cost 17–25% at 256–1024 rows per group and nothing at 4096; at 32–128 rows it ran at 1.02–1.09×
  the time of reading its G weights, so the gap there is bytes *(field, E49)*. Name the dense reference: that kernel
  at E = 1 took 148.2 µs where hipBLASLt took 93.5 µs *(field, E49)*.
- **Price tile length on the grid, not per tile:** on a dense fp8 GEMM, F = 4.56 µs per tile and P = 0.822 µs per K
  iteration; many short tiles lost (1.25–1.42×) only where the long-tile arm filled both workgroup slots of a CU or the
  tiles ran 4 iterations, and an extra tile per CU cost less than F + n · P (co-residence hides part) *(field, E50)*.
  Measure wall against tiles per CU at the deployed tile count before predicting from F's share.
- F holds the group lookup (`grouped_group_mapping.md` §5), dead workgroups (§3 there), ragged tiles (§4 here) and,
  expected but not measured, a cold L2 per group slab (`grouped_scheduling.md` §9).
- With K varying per group G sets the last-round fill (144 tiles per group: 18.0 rounds at G = 32, 13.5 at G = 24):
  count rounds for every deployed G (`../gemm/grid_pricing.md` §1).

## 7. Store-bound short contractions
A variable-K wgrad writes G full output slices whatever the token split, so few-token groups make it store-bound:
`grouped_variable_k.md` §6.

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

- §1: at the wall anything that lengthens a live range spills (MXFP8 NT at 246/256: 18–44 spilled VGPRs, 19% to
  about 50% slower) *(field, E2, E4)*.
- §2: the fastest 8-bit grouped reference ran 4 waves, 1 per SIMD, 0.13 sync instructions per MFMA against 0.93 for
  8-wave MXFP8 NT *(field, E6)*; a 4-wave move keeping the 8-wave phase skeleton lost 31–41% (gate: ≤3 `s_barrier`
  per K iteration, no `s_setprio`) *(field, E7)*; at 32 groups of 4096 rows 4 waves lost 12–30% *(field, E8)*.
- §2: removing MXFP8 NT pre-MFMA rendezvous cost 3.3%, a steady-state barrier 6.1% *(field, E10, E11)*. Deleting the
  last K steps' rendezvous raced (`grouped_correctness.md` §8); a `vmcnt(0)` drain before the second-to-last one let
  the last go *(field, E37)*.
- §4: variants pinning register windows share one allocation; one variant made the whole kernel spill 16 VGPRs
  (−2.8% geomean) *(field, E18, E19)*. Check the spill count after adding any variant.
- §4: deleting the dead g2s on MXFP8 wgrad (pool one iteration ahead, issued first): 0.09% slower *(field, E22)*.
- §4: the barrier pair around an empty phase can go with its quadrant (+1.0–1.5% on NT down configs, flat on wgrad)
  *(field, E25, E26)*; `a_halves = 1` on the last M block +4.5–5.8% *(field, E28)*.
- §4: leave boundary tiles where they are: moving them cost 0.8–1.0 points of band locality, peeling them into a
  second dispatch 2.9% *(field, E29, E30)*.
- §5: a ragged M tail depends on the group lengths: a runtime M-tail body gained on skewed cells and lost the carry
  on balanced ones, geomean −0.13% *(field, E32)*; disabling an MXFP4 half-N body cost 1.79 points *(field, E33)*.
- §6: on MXFP4 grouped the steady state ran at dense speed (P = 1.565 against 1.59 µs) and the loss was all in F
  *(field, E34)*; on MXFP8 NT F was 15.7% of the wall against ≤3.7% for the reference *(field, E35)* (launch,
  decode, store, cold fill *(field, E36)*). The gap lay in F and tile length (`../gemm/small_m.md` §6,
  `grouped_scheduling.md` §6–§7), not the loop rate.

## Evidence

`FlyDSL ?`: the run did not print its FlyDSL version. "Turbo" is Primus-Turbo; "gm" is a tuning run's geomean score;
gpt-oss shapes are G=32 experts, 131072 routed tokens, hidden 2880 (padded to 2944), except in E4, E6, E7, E11, E30,
E35 and E36, which ran G=4.

- E2 [2026-07, gfx950, FlyDSL ?, N=?, ISA dump] `kernel_grouped_mxfp8_nt_1`: num_vgpr 254, num_agpr 0, spill 0; a 2026-08 build of the same kernel sat at 246/256 with 10 VGPRs to spare (Turbo MXFP8 grouped NT, gpt-oss)
- E4 [2026-08, gfx950, FlyDSL ?, N=?, compile-only ISA gate, then isolated timing probes against a baseline of about 0.835 ms] at 246/256 arch VGPRs: each quadrant's store moved right after its last MFMA phase, vgpr 256 / spill 18, 0.9951 ms (−19%); one workgroup walking 2 tiles, spill 25, 1.0528 ms (−26%); an A fragment kept live across the iteration, vgpr 256 / spill 44, 1.2504 against 0.8365 ms (−50%); the run's summary lists the three as +24 / +25 / +44 and −19 … −26%, its 24 being the VGPRs still live at the store fold point; one body 244 / spill 0, two identical bodies 244 / 0, one full plus one paired body 256 / spill 23 (Turbo MXFP8 grouped NT, gpt-oss)
- E6 [2026-08, gfx950, FlyDSL ?, N=?, ISA instruction census of both kernels] synchronization and scheduling instructions per MFMA: 0.933 for the 8-wave MXFP8 NT against 0.126 for `kernel_grouped_tn_wgrad_4wave_0` (4 waves, 1 wave per SIMD, LDS 163840, 256 AGPR accumulators) (Turbo MXFP8 grouped NT against the fp8 per-tensor grouped wgrad, gpt-oss)
- E7 [2026-08, gfx950, FlyDSL ?, N=2, tuning run bench] 4-wave geometry with the 8-wave synchronization skeleton (6.39 `s_barrier` per K iteration, `s_setprio`): −31% (an earlier attempt) and −41% (a later one) (Turbo MXFP8 grouped NT, gpt-oss)
- E8 [2026-08, gfx950, FlyDSL ?, N=?, the runs' own timing] 4 waves at one wave per SIMD with AGPR-tied accumulators, against the 8-wave build at 246 arch VGPRs: the wgrad variant passed the compile gate (arch VGPRs 184, spill 0) and measured 22–30% slower (MFMA pipe utilization 44.5% against 70.0%); the NT variant (arch VGPRs 192, 256 AGPRs, spill 0) read 8.36 ms, 11.9% slower on all six configurations; the wgrad variant was deleted and the NT variant reverted to the 8-wave default (Turbo MXFP8 grouped GEMM, G=32, 4096 tokens per expert)
- E10 [2026-07, gfx950, FlyDSL ?, N=1, tuning run score: geomean of t_tw / t_mx over 14 configurations, kernel-only] pre-MFMA rendezvous barriers removed (8 → 5 per K iteration): gm 1.06572 → 1.03039 (−3.3%), all 8 NT configurations −2.6 to −6.9%, SNR and determinism passing; MFMA phases merged (8 → 4 barriers per K iteration): 1.0610 → 1.04424 (−1.6%) (Turbo MXFP8 grouped NT, gpt-oss)
- E11 [2026-08, gfx950, FlyDSL ?, N=?, tuning run bench] the steady-state barrier after c11 removed: gm −6.1%, min −8.7% (Turbo MXFP8 grouped NT, gpt-oss)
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
