---
title: "GEMM — the main loop: 2-stage ping-pong, 8-wave pipeline, 4-wave designs"
kind: topic
lever: gemm_mainloop
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, int8, mxfp4, mxfp8, bf16, fp16]
regimes: [large-M, large-K, "M 256-4096 (bf16)"]
flydsl: 0.3.2
basis: measured N=3
sources:
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/utils/gemm_helper.py
  - ROCm/FlyDSL@dd8373349:kernels/gemm/preshuffle_gemm.py
  - ROCm/FlyDSL@dd8373349:kernels/gemm/gemm_a16w16_gfx950.py
  - ROCm/FlyDSL@dd8373349:kernels/gemm/fp8_gemm_8wave.py
  - ROCm/FlyDSL@dd8373349:kernels/gemm/fp8_gemm_4wave.py
  - ROCm/FlyDSL@dd8373349:.claude/skills/gemm-optimization/SKILL.md
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bf16_n2560_k5120_whole_k_strip.md
  - cases/bmm_bf16_one_launch.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fused_moe_interleave_swiglu.md
  - cases/fused_moe_interleave_swiglu_hidden7168.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
---

# The GEMM main loop

> Three loop designs are in use for GEMMs on gfx950: FlyDSL's 2-stage LDS ping-pong
> (`preshuffle_gemm`, explained step by step in `../flydsl/guides.md` § gemm-optimization (FlyDSL's §2 and §4–§6)), the 8-wave
> pipeline (FlyDSL's `fp8_gemm_8wave.py`; Primus-Turbo's fp8 and MXFP8 GEMMs) and the 4-wave designs (FlyDSL's
> `fp8_gemm_4wave.py` and `fp4_gemm_4wave.py`; Primus-Turbo's whole-loop inline asm). Primus-Turbo's kernels are
> built for large M (small M is in `small_m.md`). "FP8" below means Turbo's
> `gemm/gemm_fp8_kernel.py`, "FP4" means `gemm/gemm_mxfp4_kernel.py` and "GH" means `utils/gemm_helper.py`, all
> under `primus_turbo/flydsl/` at main `7615a5a2`. All of them run on FlyDSL v0.3.2. What to know when calling
> FlyDSL's kernels is in `../flydsl/gemm.md` § mainloop §8.
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end.
> Use them for direction and order of magnitude, not as targets.

**What bounds a large-M bf16 GEMM, measured at N 3072, K 1024.** The call's MFMAs alone, on register operands
spread over 256 workgroups of 4 waves (one round of 256 CUs), take 3.57 / 9.20 / 61.0 µs at m 512 / 2048 / 16384,
and storing the output alone 4.33 / 5.19 / 16.3 µs. The fastest kernel measured there (4 waves, one 64×96 /
128×192 / 256×256 tile a workgroup, an LDS-DMA ring) takes 6.85 / 13.8 / 79.6 µs, and 5.05 / 10.5 / 62.9 µs with
its A/B loads dropped *(field, E49)*: the time above the MFMAs is in hiding the operand loads, not in issuing the
MFMAs. A register-only loop with no LDS stage, loading one K step ahead, was slower than that kernel at m 512 and
2048 (11.1, 14.7 µs) and faster at m 16384 (73.8 µs) *(field, E49)*. On this timer an empty kernel reads
3.95–3.99 µs and two empty kernels 7.54–7.66 µs (`../pitfalls/profiled_timer_floor.md`), so a second kernel in the
call (a split-K fold, a prologue) has to save more than about 3.6 µs there *(field, E49)*.

Timing the same kernel at K 512–4096 splits its time at K 1024 into a part that does not grow with K, 2.46 / 2.55 /
4.28 µs at m 512 / 1024 / 2048 (tiles 64×96, 128×96, 128×192), and a main loop of 4.50 / 6.69 / 9.66 µs
*(field, E50)*. Without K-start rotation across XCDs it took 1.176 / 1.134 / 1.056× at m 512 / 1024 / 2048, with a
3-deep ring instead of 4 1.064× at m 512, with a 2-way K split on twice-larger tiles 1.78–1.87×; not overlapping
the C store with the last K step made no difference at m 512 and 1024 and took a small 1.038× at m 2048, to be timed
at your own shape *(field, E51)*. At a new shape, time the kernel against K before choosing what to change: a large
part that does not grow with K points at the launch, the first fills and the store, a slow K step at the loop.

## Route here when
- You are choosing or writing the K loop of a GEMM: wave count, LDS buffering, where the waits go,
  and whether the loop should be one inline-asm region.
- An inline-asm MFMA or loop compiles and runs but produces wrong numbers on some shapes.
- You are deciding between AGPR and VGPR accumulators, or between MFMA atoms.

Grid, tile and split-K pricing are in `grid_pricing.md`. Wait counts, priority and tile order
are in `schedule_and_locality.md`. LDS layout, global→LDS DMA and M0 are in
`datapath.md`. The C store is in `epilogue.md`.

## The baseline: FlyDSL's 2-stage ping-pong (`preshuffle_gemm`)

FlyDSL's guide walks through this design in detail (`../flydsl/guides.md` § gemm-optimization); the essentials:
- **Four waves split `tile_n` (two when `tile_n` = 32); B never touches LDS.** B is preshuffled on the host into the MFMA register
  layout and loaded straight to VGPRs (guide §4.2, §12). LDS holds only A, in two buffers by default (guide §2;
  `lds_stage=1` keeps one).
- **Each loop iteration covers two K tiles, one per buffer.** For each: load the next A tile into the idle
  buffer and the next B tile into registers, run the MFMAs on the current buffer, then `s_waitcnt` + barrier
  (guide §2.3, §4.4).
- **Scheduling-group hints spread the loads over the MFMAs**, one group per instruction class (VMEM reads, LDS
  reads, LDS writes, MFMAs), with counts that come from this tile (guide §5; `schedule_and_locality.md` §3).
- **Async copy (gfx950).** Moving A global→LDS by DMA frees A's staging VGPRs (guide §11).
  On aiter's FlyDSL fp8 `preshuffle_gemm` (4 waves, 2 stages, N 6144 unless stated) DMA beat staging A through
  VGPRs + `ds_write` by a small margin with a 128×256×128 tile at every place tested: staged over DMA time 1.031 at
  m 16384, K 7168 (615.2 against 593.2 µs), 1.029 at m 2048, K 7168, 1.043 at m 16384, K 1024 and 1.042 at m 4096,
  N 512, K 1024; with a 64×256×128 tile (m 16384 and 128, K 7168) no difference *(field, E1)*. A gain of 3–4% can
  differ by GPU: time both at your tile and m. The tile counted for more: at m 16384 the 64-row tile took 736–749
  against 593 µs *(field, E1)*.
- Budget it with the guide's formulas: MFMAs per tile (§1.5), LDS per stage (§2.4), VGPRs (§10).

The 8-wave and 4-wave designs below put both operands through LDS and use larger tiles.

In FlyDSL: `../flydsl/gemm.md` § mainloop The baseline: FlyDSL's 2-stage ping-pong (`preshuffle_gemm`).

## 1. Two large-tile loop designs — race them, do not pick by rule

Which design wins depends on the builder more than on the wave count. At m 512–2048 on bf16 N 3072, start from a
4-wave kernel with one tile a workgroup, a 3–4-deep LDS-DMA ring and K-start rotation across XCDs: aiter's FlyDSL
kernels (4-wave multi-stage full tile at m ≤ 1024, 8-wave two-stage half-tile ping-pong above) took 1.105 / 1.173 /
1.097× its time at m 512 / 1024 / 2048, K 1024 (tiles 64×96, 128×96, 128×192: 256 tiles each), 1.136× at m 1024, K
4096 and 1.090× at N 6144, m 2048 *(field, E74)*. At m 4096–16384 its lead was small, 1.029–1.047× at K 512–1024, a
margin that can differ by GPU, and gone at m 4096 with K 4096 and 8192 *(field, E74)*; against the 8-wave kernel it
was 1.095× and 1.084× at m 2048, K 2048 and 4096, a small 1.030× at m 4096 and 8192, K 2048 (a gap that can differ
by GPU), and nothing at m 8192 and 16384, K 4096 *(field, E54)*. The lead is the builder's (K-start rotation and
ring depth are worth 1.06–1.18× at m 512–2048, above), not the wave count's: in aiter's builder the same tile ran
faster as the 8-wave ping-pong than as the 4-wave full tile at every m 1024–16384 and K 512–4096, 8-wave over 4-wave
time 0.949 at m 1024 (128×192, K 1024), 0.904 at m 2048, 0.673 at m 4096 (256×192), 0.765 at m 16384 (256×256,
persistent), and at m 4096 0.746 at K 512 and 0.595 at K 4096 *(field, E53)*. With long K at m ≥ 4096, race the
8-wave ping-pong against the best 4-wave kernel you have, at your K and m.

Count the tiles against the 256 CUs when choosing the tile. At N 3072, K 1024, the tile that gives exactly 256
tiles, one a CU (64×96 at m 512, 128×96 at m 1024, 256×192 at m 4096), was faster in both kernels above than the
next tile up (fewer tiles than CUs) or down (twice as many): the neighbour took 1.07–1.36× as long. At m 16384
256×256 (768 tiles) beat 256×192 (1024 tiles) by 1.11× in the 4-wave one-tile kernel and by a small 1.045× in
aiter's 8-wave kernel, a gap that can differ by GPU *(field, E55)*.

Count the 8-wave tile's workgroups too before choosing between the designs. On a dense fp8 GEMM with per-row ×
per-column scales, a 4-wave kernel was faster with 160 or fewer 8-wave workgroups on 256 CUs and the 8-wave kernel
with 200 or more (`../moe/grouped_tile_pricing.md` §2). Two fp8 block-scaled FlyDSL kernels that launch 1024
workgroups at m 4096 (N 4096 × K 4096 on 128×128 tiles with a two-stage ring, N 4096 × K 1024 on 64×256 tiles) read
0.79 and 0.73 of aiter 0.1.30's speed there (`../pitfalls/speedup_from_another_ruler.md` E11, E6); at the K 1024
shape aiter's tuned table runs a FlyDSL 256×256×128 tile, 256 workgroups.

| | 8-wave software pipeline | 4-wave whole-loop |
|---|---|---|
| Threads / wave grid | 512, waves 2×4 (`wave_m = wid//4`, `wave_n = wid%4`) | 256, waves 2×2 |
| Occupancy | 2 waves per SIMD | 1 wave per SIMD (the whole 512-register file is one wave's) |
| K loop | compiler-scheduled, fully unrolled (`K_ITERS-2` iterations) | one inline-asm region with a hardware loop |
| LDS | 8 buffers: A/B × cur/next × two halves | operand pools of mixed depth (A 2-deep, B 3-deep) |
| Measured against each other (one builder, bf16, 256×256×64, both K loops compiler-scheduled; below) | faster than that 4-wave build at every place, K 512–16384, 64–1024 tiles | that build (2 LDS stages) was slower everywhere; the delivered 4-wave ring kernels (§1, first paragraph) and an asm whole loop are other 4-wave designs: race them |
| Turbo source | FP8 `_compile_dense_nt` (:85) | FP8 `_dense_nt_wave4_asm` (:2187), `_dense_tn_wave4_asm` (:1401); FP4 `MfmaScaleFp4` |

A 4-wave design can also keep a compiled K loop: the same 2×2 wave split (a 128×128 block per wave, quadrants
c00/c01/c10/c11) with an 8-buffer, depth-2 LDS ping-pong, and one inline-asm block per MFMA to keep the
accumulator in AGPRs. Turbo's 4-wave design runs all of K as one asm region (§3). The LDS count below holds
for every 2×2 split; it did not make a compiled-loop 4-wave tile faster.

**What the 4-wave split saves and what it costs.** A 2×2-wave split of a 256×256 tile gives each wave a 128×128
block: 64 MACs per operand element per K step, against 42.7 for the 8-wave's 128×64 wave blocks, so 1.5× fewer LDS
reads per MAC (estimated). It also leaves one wave per SIMD instead of two. In one FlyDSL bf16 builder (256×256×64
tiles, the 8-wave loop a 2×4 half-tile ping-pong, the 4-wave loop a 2×2 full tile with 2 LDS stages and its K loop
unrolled at compile time), 8-wave over 4-wave time was 0.763 at K 512, 0.716 at K 1024, 0.689 at K 2048, 0.688 at
K 4096 and 0.679 at K 16384 (m = n = 4096, 256 tiles; 397.6 against 582.6 µs at K 16384), 0.714 at m = n = 8192,
K 8192 (1024 tiles) and 0.520 at m = n = 2048, K 8192 (64 tiles on 256 CUs: 139.9 against 269.0 µs) *(field, E52)*.
The 8-wave lead grows with K, and is largest when the tiles leave most CUs idle: the second wave per SIMD hides the
latency there. Do not expect the LDS saving alone to pay for the lost wave.

**Short K, and the race.** At one wave per SIMD nothing overlaps the epilogue. Turbo therefore only offers its asm whole
loop when `ceil(K/128) >= 16` (`_NT4_MIN_K_ITERS`, FP8:3203). Above that it compiles both designs and races them on the
first call for each shape (`_autotune_nt_dispatch`, FP8:3210; see `autotune.md`). The compiled-loop 4-wave tile above
(one builder, 256×256×64, 2 LDS stages) lost at K 512–16384 and 64–1024 tiles. That closes neither the 4-wave ring
kernel that led at m 512–2048 (above) nor an asm whole loop (§3, not timed here): race both at your K and tile count.

In FlyDSL: `../flydsl/gemm.md` § mainloop §1.

## 2. The 8-wave pipeline (FP8 `_compile_dense_nt`)

- **LDS.** Eight LDS buffers: A/B × cur/next × two halves (FP8:134-142).
  A 256×256×128 fp8 tile uses 128 KiB.
- **Quadrants.** Each wave owns four accumulator quadrants, c00/c01/c10/c11. One iteration interleaves
  four S2R fragment loads, the next tiles' G2S fills and four MFMA clusters (FP8:264-310):
  ```
  b0 = S2R(b_cur0); a0 = S2R(a_cur0); G2S(a_next1, k+1); s_barrier
  s_setprio(1); c00 = mfma(a0, b0); s_setprio(0); s_barrier
  b1 = S2R(b_cur1); G2S(b_cur0, k+2); s_barrier
  ... c01, c10 ...
  G2S(b_cur1, k+2); wait_barrier(2*nA + nB)          # s_waitcnt vmcnt(n); s_barrier
  s_setprio(1); c11 = mfma(a1, b1); s_setprio(0); s_barrier
  s_waitcnt vmcnt(3)                                   # end-of-iteration drain
  swap cur/next names in Python
  ```
- **Not every barrier is load-bearing, and the docstring does not say which one is.** On aiter's FlyDSL port of this
  loop (fp8, 4096×4096×2048, 256×256 tile, 16 K steps), removing the `s_barrier` after the MFMA clusters made 998–999
  of 1000 outputs differ bitwise from the shipped kernel's in each of 3 runs; removing any one of the barriers after
  the three LDS fragment reads, or the one of the loop-end `wait_barrier`, left 1000 of 1000 equal in each run
  *(field, E4)*. Cut one barrier at a time and gate each cut with a bitwise repetition run at every tile you ship;
  two cuts at once, other tiles and the time a cut saves were not measured.
- **Count the barriers per K tile of the loop you port; merging two phases is not deleting a barrier.** aiter's fp8
  block-scaled 8-wave loop (`aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave.py`, aiter 0.1.30) runs each
  128-wide K tile as 8 phases of 4 MFMAs, each phase between its own pair of `s_barrier`: 16 barriers per K tile
  (S1), against the 8 per K step of the per-row-scaled loop above, on which removing barriers broke the output or
  cost time (`../moe/grouped_tile_pricing.md` §2). A merge runs two or four phases between one pair: every LDS
  fragment they read is read before the interval, which takes registers of its own for the bottom A half (the loop
  reads both A halves into one fragment, S1), and the next tiles' DMAs go out after it. This was not measured:
  build it, gate it with a bitwise repetition run at every tile you ship (`correctness.md` §3), then time it.
- **The end-of-iteration drain is a tuning knob, and a full drain is expensive.** On aiter's FlyDSL port of this
  loop (fp8, loop-end `vmcnt(6)` at 256×256, `vmcnt(4)` at 128×256), no drain and `vmcnt` 0, 3, 4, 5, 6 all kept
  1000 of 1000 outputs bitwise equal in 3 runs (m×N×K 4096×4096×2048 at both tiles, 8192×3072×1536) *(field, E71)*.
  `vmcnt(0)` / `vmcnt(1)` over `vmcnt(3)`: 1.063 / 1.054 at 4096×4096×2048 (256 tiles, 16 K steps), 1.152 / 1.128 at
  its 128×256 tile, 1.127 / 1.104 at 2048×6288×7168 (56 K steps), 1.052 / a small 1.044 at 8192×3072×1536 (12 K
  steps; a gap this small can differ by GPU). `vmcnt(3)` against no drain: no difference at 4096×4096×2048 and
  2048×6288×7168, within the run-to-run spread at 8192×3072×1536; the loop's own wait count against none, no
  difference at all four *(field, E70)*. Gate each drain depth with a bitwise repetition run (`correctness.md` §3).
- **`s_setprio(1)` … `s_setprio(0)` around MFMA clusters: race the placement, do not port it.** On a FlyDSL bf16
  8-wave loop at two waves per SIMD (N 1280, K 7168, 192×256×64 tile, 112 K steps), priority around the clusters of
  the first of two k-substeps, as shipped, beat priority around every cluster by small gaps that can differ by GPU:
  1.020 / 1.034 / 1.025 at m 2732 / 9397 / 16384 (75 / 245 / 430 tiles); no priority took a small 1.029 at m 9397
  and made no difference at m 2732 and 16384 *(field, E56)*. Time the placement at your own shape.
  - Nor remove a shipped priority unraced. On aiter's port of the fp8 loop (`s_setprio` and `s_barrier` around each
    cluster), removing the priority, barrier kept, took 1.066 at m×N×K 4096×4096×2048 (256 tiles, 16 K steps) and
    1.064 at 8192×6288×7168 (800 tiles, 56 K steps); small gaps (they can differ by GPU) of 1.049 at 1024×7168×512
    (112 tiles, 4 K steps) and 1.043 at 2048×6288×7168 (200 tiles); no difference at 4096×7168×512 (448 tiles),
    within the run-to-run spread at 2048×7168×512 (224 tiles) *(field, E72)*. It paid most at 16+ K steps and 256+ tiles.
- **If a third full stage overflows LDS, give one operand a third stage.** *(field, E10)* ~11% on a bf16
  192×256×64 tile at M=9397, against a ~13% ceiling with the loop-top wait removed; deepening A or B gained the same.
  *(field, E11)* On 224–352-row bf16 tiles of another kernel either operand's third stage was neutral to 4% slower: race it.
  *(field, E33)* At K=512 (8 K-blocks per tile) on bf16 GEMMs: at N=28672 one-round launches read faster with three
  stages for both operands and C staged in a B stage the last K-block freed (m=256, 11.17 → 10.88 µs in-process) and
  with A 2 / B 3 (m=512, the run's bench harness 18.60 → 17.91–17.97; in-process 15.46 against 15.49), but a separate in-process run
  read both slower (12.09 against 11.79, 16.99 against 16.92); the change, with computed load waits, was recorded at
  +19.2% and +9.0% at those m. At N=7168, m=2048 a bundle of A 2 / B 3, A-before-B loads, vmcnt(4), out-of-K B-load
  zeroing and C in A's stage 0 read 1.2–1.8% faster in the tuning run, and *(field, E36)* 0.970% faster (CI −1.015% to
  −0.925%) in paired sessions of the same two sources rebuilt; B's third stage was not timed alone. *(field, E33)* At
  m=1024 a third A stage read slower in one run and was not timed again: race it rather than rule it out.
  At N=3584, m=4096 A 3 / B 2 paid 2.5%, and A 5 / B 4 at m=256 failed the 16-CU stress check, cause not found.
  Do not halve the K tile to make room for more stages (`datapath.md`).
- *(field, E57)* On the same bf16 N 1280 8-wave loop (192×256×64, 2 stages), a third stage for A or for B paid at
  short K too: 18.68 µs with two stages against 17.56 (A) and 17.59 (B) at K 512, m 9397 (8 K steps, 245 tiles);
  15.26 against 13.67 and 13.61 at K 512, m 2732 (75 tiles); 29.64 against 26.76 and 26.96 at K 1024 and 51.56
  against 45.46 and 45.65 at K 2048 (m 9397). Between A and B there was no difference at any of these places.
- **Edge cases the prologue must cover.** The prologue primes k=0 and k=1. When `K_ITERS == 2` the main
  loop is skipped, so the prologue's own wait must drain what the epilogue reads (FP8:257-262).
- **Code size grows with K** because the loop is fully unrolled. That is acceptable for an 8-wave tile
  at moderate K. It is one reason the whole loop exists.

In FlyDSL: `../flydsl/gemm.md` § mainloop §2.

## 3. The 4-wave whole loop: one inline-asm region for all of K

The K loop is one inline-asm region. The loop label and back edge are part of the asm string
(`s_add_u32 cnt; s_cmp_lt_u32; s_cbranch_scc1 1b`, FP8:2355-2359).

What this buys:
- No compiler-generated code between iterations, so the compiler cannot insert a conservative `vmcnt(0)` or
  move instructions across the phases. Every wait is the one you wrote. A compiler loop fenced with
  `sched_barrier(0)` every 2 MFMAs can keep the same property: in a 4-wave bf16 GEMM (N 6144, K 7168) whose K loop
  is an `scf.for`, the final ISA keeps only the two `s_waitcnt vmcnt(0) lgkmcnt(0)` per 224-MFMA loop body that the
  source writes, and the DMAs and `ds_read`s in their emit order *(field, E68)*. Read the final ISA before paying
  for the asm rewrite.
- Code size does not grow with K. The trip count can be a compile-time constant or a runtime SGPR.

How Turbo structures it (FP8:1133-1230, 2187-2412):
- **Operand pools.** A macro tile is described as `(side, width, nbuf)` pools. The NT square tile is
  `((A,128,2),(A,128,2),(B,128,3),(B,128,3))` (FP8:2049). The B pools are 3 deep so their loads stay in
  flight across a phase drain. Deep pools are issued last, so their loads are the youngest in flight: a
  partial `vmcnt(N)` drain waits for the shallow pools and leaves the deep pools' loads outstanding
  (assert, FP8:2323).
- **Passes and phases.** One pass is `lcm(nbuf)` phases, here 6 K-blocks, so every pass ends with every
  pool back on buffer 0 and the loop body is identical each pass (`_tn4_phases`, FP8:1187; assert
  FP8:2324).
- **Inside a phase.** MFMAs run in a code-generated order: srcA pool outermost, walking a diagonal
  (`_tn4_mfma_order`, FP8:2165). Each operand fragment is re-read from LDS right after its last
  consuming MFMA. The G2S fills for a later phase are spread evenly over the MFMA slots that have no
  refill (FP8:2306). An `s_nop 0` goes between instruction groups (`_tn4_pad`, FP8:1175): at one wave per
  SIMD, memory issue arriving in bursts back-pressures the matrix pipe.
- **Phase boundary.** `s_waitcnt vmcnt(n_flight) lgkmcnt(drain_lgkm)` then `s_barrier`. `n_flight`
  counts only the fills nothing reads before a later phase. The barrier is required because a wave's
  `ds_read`s consume chunks that every wave's DMA wrote.
- **Peeled first and last phases.** The first pass is peeled so its opening MFMAs take `src2=0` and
  write the accumulators directly. That removes the zero-fill: one VALU per accumulator dword, 256 per
  tile in FP4. The closing phase is handed back as SSA values, so the epilogue can be scheduled between
  its MFMAs (FP8:2366-2368, 2703-2708).
- **Persistent carry.** When a workgroup walks several tiles, the closing phases prefetch the next tile's
  first K-blocks into buffers the next tile does not re-prime (`_nt4_carry_bufs`, FP8:2512).
- **Buffer select is free.** Each pool keeps one set of per-lane addresses. The buffer and tile deltas
  go into the 16-bit `ds_read` offset field (`_Tn4Pool` asserts the sum stays below 65536, FP8:1208).

In a 4-wave loop (one wave per SIMD), where the G2S fills go decides several percent and where the fragment
re-reads go does not. Measured on a 4-wave bf16 GEMM, N 6144, K 2048 and 7168, m 1024–16384 (120–1536 output tiles
on 256 CUs), each arm one change of its order, which spreads the fills evenly over the MFMA slots; its K loop is a
compiler loop fenced every 2 MFMAs, not one asm region *(field, E68, E69)*:

| Perturbation | Time over fills spread by MFMA slot |
|---|---|
| All G2S fills at the head of the phase | slower at every place: 1.153 at 120 tiles and 1.178 at 240 (m 1024, 2048); 1.094 / 1.101 / 1.118 / 1.132 at 456 / 1008 / 1320 / 1536 tiles (K 7168); 1.071 at K 2048 (1008 tiles). A run of `buffer_load … lds` stalls the MFMA stream |
| Fills spread by instruction count (MFMAs and `ds_read`s) instead of by MFMA slot | 1.024 / 1.026 at 456 / 1008 tiles (K 7168), small gaps that can differ by GPU; no difference at 120, 240, 1320 and 1536 tiles (K 7168) and at K 2048 (1008 tiles) |
| Each fragment re-read two MFMAs later (to avoid a read-after-write) | no difference at any place (0.999–1.002) |

Spread the fills by MFMA slot: no place favoured spacing by instruction count; re-read offsets made no difference here.

*(field, E13)* One perturbation is recorded only on Turbo's 4-wave whole loop of a grouped fp8 GEMM (its
weight-gradient pass), a kernel no test case here covers:

| Perturbation | Effect on the weight-gradient group's geomean speed ratio against a frozen MXFP8 kernel (0.9696 before) |
|---|---|
| Separate each `m0` write from its `buffer_load` by one slot | −0.7 pp |

At two waves per SIMD the head burst costs far less. On a FlyDSL 8-wave bf16 GEMM (N 6144, K 7168, 2×4 waves) whose
step issues every G2S DMA at its head under a `sched_group_barrier` list, one DMA per MFMA took a small 0.977 and
0.978 of that time at m 893 and 4096 (256, 384 tiles) and made no difference at m 2732, 9397, 16384; one per 4 MFMAs
made none anywhere. Against the head burst under `sched_barrier(0)` fences one DMA per MFMA took a small 0.954–0.974
at m 893–9397, nothing at m 16384 *(field, E73)*. The burst costs 7.1–17.8% at one wave per SIMD, at most 2–5% at
two: spread the fills one per MFMA at one wave per SIMD; at two, time it at your shape. In FlyDSL an inline-asm
`buffer_load … lds` ignores `sched_group_barrier` hints (a hint-only arm compiled to the same DMA positions): emit
the DMAs between the MFMAs, fenced with `sched_barrier(0)`. That drops the list, worth a small 2.4% at m 893 and
nothing at m 2732–16384 *(field, E73)*.

After the order is right, the next gain comes from changing the work (tile shape, quadrants, boundary
bodies), not from re-ordering.

In FlyDSL: `../flydsl/gemm.md` § mainloop §3.

## 4. Register plan and inline-asm constraints

**The plan.** Accumulators are `"=a"` outputs in AGPRs, up to 64 `vector<4xf32>` (256 AGPRs, FP8:1123).
Any beyond that go to a pinned arch-VGPR window. Operand fragments sit in a pinned VGPR window starting
at `v8` (FP8:1122). The loop counter and the per-pool soffsets are early-clobber SGPR outputs.

**Constraint rules.** Breaking rule 2, 5 or 6 has produced silently wrong output and breaking rule 4 a memory fault, none with a compile error; rules 1 and 3 rest on Turbo's source comments:
1. **A zero accumulator is a literal `src2=0`, never a VALU-zeroed register tied in.** The compiler inserts no
   wait states around an MFMA inside inline asm, so a VALU write of `src2` lands wherever the scheduler puts it.
   In a HIP microkernel on gfx950 (K 2048, one wave), four zeroing `v_mov`s right before the asm MFMA (0 wait
   states) left 25% of outputs wrong in every launch; with 1 or 2 wait states (`s_nop 0`, `s_nop 1`), with the
   literal 0, and with the compiler's own zeroing tied in, every output was exact *(field, E58)*. The compiler's
   zeroing was exact because of where it happened to land, which nothing guarantees. The other direction fails
   the same way: a VALU copy reading the asm MFMA's arch-VGPR result right after the asm left no output exact;
   ending the asm with three `s_nop 7` made every output exact *(field, E58)*. Turbo's `asm_mma_do` checks for a
   zero-fill vector and emits `0` (GH:1597-1635; the comment cites CDNA4 ISA §7.6, Table 38).
2. **An output that lives in arch VGPRs must be early-clobber (`=&v` / `=&{v[a:b]}`) when the asm reads any input
   after its first write of that output** (a second MFMA, a `ds_read` base, a voffset). Without `&` the allocator
   may place such an input inside the output range, and the asm then overwrites it. In a HIP microkernel on gfx950
   (K 2048), an asm of two MFMAs whose second read its inputs after the first had written an untied `=v` output left
   no output exact in 60 launches; with `=&v`, every output was exact. With the overlapped input read only by the
   instruction that writes the output, or with one MFMA per asm, `=v` happened to be exact *(field, E59)*, so
   passing on some shapes proves nothing. `&` and a tied operand (`"0"`) can be combined (Turbo's `asm_mma_do`
   uses `"=&v,v,v,0"`, GH:1627), exact in every arm: the tied output shares its input's register, and `&` keeps
   every other input out of it (`correctness.md` §7).
3. **An unwritten `=&s` output is a register-allocation hazard** (FP8:1430). Write every declared output.
4. **A loop inside the asm needs `~{scc}` in the clobbers.** Without it LLVM can keep an outer loop's
   exit condition in SCC across the blob. In a HIP microkernel on gfx950 (K 2048), a rolled K loop around an asm
   loop without the clobber faulted in every run; with `~{scc}` it was exact, and a fully unrolled caller (8 K steps)
   was exact either way *(field, E16)*, so the bug stays latent until a loop is rolled. Check the ISA for an `s_cmp`
   between the end of the asm and the loop's branch.
5. **Waits that order an intrinsic DMA must be side-effecting asm (`has_side_effects=True`, as Turbo's `wait_barrier`, GH:484-491) or carry `~{memory}`** *(field, E42)*: a wait with neither was scheduled after the LDS read it guarded. Asm `ds_read`s must drain their own
   `lgkmcnt` before their consumer (`datapath.md` §4).
6. **An untied "pin" (`"=a,v"`) deletes the operand.** See `correctness.md` §7.

**AGPR or VGPR accumulators.** Judge by the shuttle traffic (`v_accvgpr_read/write/mov` counts in the
hot loop) and by wall time, not by `accum_offset` or register totals.
- A scaled MFMA needs `dst` and `src2` in the same file but takes srcA/srcB from either. FP4 therefore
  swaps register files: the accumulator slices live in arch VGPRs and the A/B fragments in AGPRs, so the
  C store packs straight out of arch VGPRs with no shuttle (`_MXFP4_ARCH_ACC`, FP4:578-582).
- The same trade on the fp8 NT whole loop "measured a wash" (FP8:2045-2047): an MFMA writing an arch
  VGPR that a VALU then reads needs wait states that the single wave per SIMD has nothing to fill.
- **At unchanged occupancy, freed registers are not a gain by themselves.** In a HIP microkernel on gfx950 at one
  wave per SIMD, re-reading an operand from LDS (46 VGPRs) instead of holding it (80–92 VGPRs) was slower at every
  place where one MFMA or two covered each extra `ds_read`: 1.079 and 1.068× the time at one (256 and 1024
  workgroups), 1.034 and 1.031× at two (a small gap that can differ by GPU); at four there was no difference
  *(field, E17)*. The cost shrinks as more MFMAs cover each extra read. Name the
  gain the headroom is for (a second wave per SIMD, a deeper prefetch, a spill avoided) before building it, and
  check in the ISA that it happened.

**Setting `amdgpu-agpr-alloc` and friends.** Without the attribute the compiler may give inline-asm `"=a"`
accumulators far fewer AGPRs than they hold and shuttle them through arch VGPRs around each asm MFMA. In a HIP
microkernel on gfx950 at `waves_per_eu=2`, accumulators of 32, 64 and 128 AGPRs all got `.agpr_count` 4; at
`waves_per_eu=1`, 64 and 128 AGPRs got all of theirs, and so did 128 with the attribute set to 128 *(field, E60)*.
Whether the output is then wrong depends on where the shuttle copies land (rule 1): 78% and 83% of the outputs
were exact at 32 and 64 AGPRs, all of them at 128, so a passing test does not show that the allocation is right.
Set the attribute to the accumulators' AGPR count, and declare every AGPR the asm string names, as an operand or a
clobber: an undeclared `a[0:3]` was given to the compiler's own accumulator and 0.4% of outputs were exact, with
the attribute inferred or set to 8; declared, every output was exact *(field, E60)*. After setting any kernel
attribute, read `.agpr_count`, `.vgpr_count`, the waves-per-eu fields and the `v_accvgpr_read/write` count of the
loop from the ISA (§10).

In FlyDSL: `../flydsl/gemm.md` § mainloop §4.

## 5. MFMA atom choice

- FlyDSL's guide lists the atom per dtype (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §6.2)).
- fp8 and MX formats on gfx950 use `v_mfma_f32_16x16x128_f8f6f4`, or its scaled form for MX. The
  operand formats come from `cbsz` (A) and `blgp` (B); the operand tuple width must match the format
  (fp4 takes 4 dwords).
- **bf16 MFMA atoms: race 16x16x32 and 32x32x16 on the target kernel and ruler, including at the power cap.**
  In the recorded swap the accumulator count, operand bytes and `ds_read` count stayed unchanged; fewer
  accumulator register-file bytes per MAC is a proposed mechanism, not an isolated energy measurement.
  *(field, E18)* In one bf16 grouped GEMM with 256×256 tiles at the power cap, the
  swap raised the clock from 1.37–1.40 GHz (a recorded baseline) to 1.667 GHz and cut the Down projection's
  dispatch time 10.8% (the scored gain over both projections was +9.2%), while cycles per dispatch rose 8% and
  MFMA utilization fell from 84% to 77%.
  `SQ_VALU_MFMA_BUSY_CYCLES` was bit-identical across the swap. The gain came with the clock, which fits a power
  effect, but register-file energy was not measured: race both atoms rather than prefer one.
  - **Rank atoms on wall time and energy, never on utilization counters.**
- *(field, E61)* In a FlyDSL bf16 GEMM, 8-wave 256×256×64 tile, 32x32x16 over 16x16x32 time was 1.052 at 1536 tiles
  (m 16384, N 6144, K 2816), a small 1.033 and 1.036 at 384 tiles (m 4096, N 6144, K 2816 and 512; small gaps can
  differ by GPU), none at 192 tiles (N 3072) or in a 4-wave 128×128×64 tile (N 6144, K 1536, m 512, 1024).

In FlyDSL: `../flydsl/gemm.md` § mainloop §5.

## 6. K tails inside the kernel

An over-read past K is legal only when every term it contributes has a factor that is exactly zero by
construction. The three ways to get that zero:
- **K-contiguous operands** (stored `[·, K]`, as in NT). Run `ceil(K/128)` iterations. A partial last block over-reads into the
  next row, not past the descriptor, so zero A's out-of-range K bytes in registers (`mask_a_tail`,
  GH:1551-1577; FP8:362, 384, 2712-2717). This relies on quantized operands containing no NaN encodings.
- **K-row operands** (stored `[K, ·]`: B in NN, A and B in TN). The buffer descriptor's `num_records` bound makes out-of-range loads return
  zero.
- **MX formats.** Set the packed E8M0 scale to zero past K on both operands: the tail terms are scaled by 2⁻¹²⁷
  twice and underflow to exactly zero, provided the tail bytes hold no NaN or Inf encoding: FP4 and FP6 have none,
  FP8 and BF8 do (`../hardware/gfx950/cdna4/ch07_matrix_arithmetic_instructions.md`, Table 30). In aiter's Triton
  MXFP4 and MXFP8 GEMMs on gfx950 (m 1–256, K 1024–7168, tails of 32–128 K), garbage FP4 tails with both scales
  zero left the bf16 output equal to that of K alone (at m 256, K 7168 it differed by 4–8, one bf16 ulp, as much as
  with an all-zero tail: summation order), and an FP8 tail of 0x7F (NaN) made the output NaN even with both scales
  zero *(field, E62)*. A zero on one operand is not enough: the exponents add, so A's 2⁻¹²⁷ with B's 2¹²⁷ let the
  garbage in at full size (max error 187–451, against 168–434 with no zero at all) *(field, E62)*. A 128-K sub-step
  that is entirely padding costs time when it adds a K-block iteration: computing it took 1.420× at m 16, N 7168,
  K 4096, where K 4224 adds a third, mostly empty K-block iteration, and made no difference at m 64, N 4096, K 512
  *(field, E62)*. Drop it rather than compute it.
- Row strides that are not a multiple of the 128 B cache line cost bandwidth even when the tail is
  correct. See `datapath.md` §10.

In FlyDSL: `../flydsl/gemm.md` § mainloop §6.

## 7. Occupancy and allocation knobs

- 8-wave candidates race `waves_per_eu=2` with different AGPR budgets: Turbo's NT table lists
  32, 48 and 64 (`_NT_CANDIDATES`, FP8:3193).
- **A `waves_per_eu` hint above what a loop's registers allow does not move the loop to that tier.** On FlyDSL bf16
  GEMMs, a hint of 3 on a 230- and a 226-VGPR persistent loop (N 28672, K 512, m 2048 and 4096) and a hint of 5 on
  102- and 104-VGPR tiles (N 2304, K 1536, m 893 and 2732) compiled to the same register counts, with no spills,
  and the time showed no difference *(field, E63)*. Only fewer live registers move a loop to the next tier; after
  any hint, read `.vgpr_count` and `.vgpr_spill_count` of the final ISA.
- **Fully unrolling a short K loop pays only where the unrolled body fits without spills, and not always then.** On
  FlyDSL bf16 GEMMs, N 2304, K 1536 (~100-VGPR tiles, one tile a workgroup, an LDS-DMA ring), rolled over unrolled
  time was 1.090 at m 2732 and 1.070 at m 4096 (24 K steps) and a small 1.032 at m 893 (12 K steps; it can differ by
  GPU), no spills; the 256-VGPR tile at m 9397 spilled 2483 VGPRs unrolled and took 485.5 against 53.7 µs rolled. At
  N 128, K 6144 (K split over waves, 12–24 K steps a wave, up to 216 VGPRs unrolled, no spills) m 512–2048 showed no
  difference *(field, E64)*. Read `.vgpr_spill_count` before keeping an unroll: a spill rules it out.
- **Two loop bodies in one launch: values the tail body derives from the thread id can stay live across the head
  loop.** In a persistent FlyDSL bf16 GEMM (N 28672, K 512), building the tail body from an opaque copy of the
  thread id (inline-asm `v_mov_b32` with side effects) lowered the VGPRs at m 2048 (250 → 230) and 3072 (252 → 238),
  added 2 spilled VGPRs at m 1024 (255 against 250) and changed nothing at m 512 and 4096; the time showed no
  difference at any of the five m *(field, E65)*. Use the copy only where the plain build spills (read
  `.vgpr_spill_count` of both builds at each m), and race it.
- The 4-wave whole loop runs at `waves_per_eu=1` and uses the full register file (FP8:1992). FP4 also sets
  `amdgpu-agpr-alloc=256` (FP4:3095).
- Arch VGPRs and AGPRs share one 512-entry file per SIMD. Allocation is in granules of 8, and the
  occupancy tiers are 64/72/80/96/128/168/256 total registers (8 down to 2 waves per SIMD).
  Arch registers are rounded up to 4 before the AGPRs are added: 101 arch + 21 AGPR is 125 total.
  FlyDSL's guide has the same model with a worked VGPR estimate for a `preshuffle_gemm` tile
  (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §10)).

In FlyDSL: `../flydsl/gemm.md` § mainloop §7.

## 8. FlyDSL's own GEMM kernels (v0.3.2): what to know when calling or tuning them

In FlyDSL: `../flydsl/gemm.md` § mainloop §8.

## 9. Throughput arithmetic

```
TFLOP/s = 2·M·N·K / t
bytes   = M·K·a_bytes + N·K·b_bytes + M·N·c_bytes  (+ scales)
```

The datasheet ridge is `peak / 8 TB/s`: about 312 FLOP/B for bf16 and 625 for fp8 (vendor theoretical dense
peaks at MI355X clocks: 2.5 PFLOP/s bf16/fp16, 5 PFLOP/s fp8, 10 PFLOP/s MXFP4/MXFP6; 8 TB/s HBM). Kernels reach
less, and not in that proportion: aiter's tuned bf16 GEMM at N = K = 8192 (weights read from HBM, cache flushed)
read at most 3.44 TB/s (at m 64) and computed at most 1555 TFLOP/s (at m 8192), a working ridge of 452 FLOP/B
*(field, E66)*. With N and K much larger than M, a GEMM's intensity is about M FLOP/B (bf16) or 2M (fp8). Compare
against the best kernel on the same box, never against the datasheet peak.

FlyDSL's guide gives the same formulas with per-dtype byte counts, including MX scales
(`../flydsl/guides.md` § gemm-optimization (FlyDSL's §8.1–§8.2)), and the rule of thumb "M ≤ 512 is memory-bound" (§8.3).
Neither a fixed M nor the datasheet ridge decides: for bf16 at N = K = 8192 the working ridge puts the crossover
near M = 509 (the datasheet's near 300), and the time grew 1.48× from m 64 to m 256 and 2.46× to m 512 (17.8× to
m 8192), so the change is gradual *(field, E66)*. Compute the intensity `2MNK / (M·K·a + N·K·b + M·N·c)` for your
shape and compare it with the ridge of the best kernel on your box: its TB/s at small M and its TFLOP/s at large M.
fp8's working ridge was not measured.

## 10. Reading the ISA

- Count instructions inside the hot loop's label range only. Compare them with the plan: MFMAs per phase, `ds_read`s
  per fragment, `buffer_load … lds` per fill, and one `s_waitcnt`/`s_barrier` per phase. FlyDSL's guide gives the
  expected per-tile counts for `preshuffle_gemm` and target ratios such as "MFMA ≥ 40% of the loop"
  (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §9)). Use the ratios to spot a loop body far from its plan,
  not to rank small changes: on FlyDSL fp8 GEMMs (N 6288, K 7168) with SALU and `s_nop` instructions added to the
  unrolled K loop, +4.5–5.9% of the loop's instructions made no difference at m 320–8192; in the MFMA-bound 8-wave
  kernel +23.6% took 1.063× at m 2048 and a small 1.041× at m 8192 (a gap that can differ by GPU), and +94.3% 1.547×
  and 1.320×; in the 4-wave kernel at m 320 and 1024, which waits on memory, even +70.7% made no difference
  *(field, E20)*. Time the edit; do not infer its effect from the count (`attribution.md` §4).
- Check `.agpr_count`, `.vgpr_count`, `.amdhsa_next_free_vgpr` and the scratch size after every
  register-plan or attribute change (§4).
- For a whole-loop kernel, check that the back edge has its `s_cmp` and that no compiler `s_waitcnt`
  sits between the asm phases.

In FlyDSL (`FLYDSL_DUMP_IR=1` dumps the IR and the final ISA): `../flydsl/gemm.md` § mainloop §10.

## 11. Narrow N at M 256–4096: K over waves, each with a private LDS ring

For bf16 GEMMs with N 64–256, K 4096–16384 and M 256–4096, a one-round grid (`grid_pricing.md` §1) leaves each
workgroup a small output tile and the whole K. Give each workgroup one tile and split its K over its KW waves: each
wave streams its slice through its private LDS-DMA ring, waits on its own `vmcnt` and runs no `s_barrier` in the K
loop. The fp32 partials meet in LDS, are added in wave order and rounded once, so the output repeated bitwise at all
six places measured *(field, E67)*.

What the split is worth is decided by how many workgroups the grid has against 256 CUs. On the same tile, BK and
stages, one wave streaming the whole K took 1.669 / 2.590 / 1.907× the time of the kept K waves at N 64, K 4096,
m 256 / 1024 / 2048 and 3.223× at K 16384, m 256 (256 workgroups each), but 1.094× at N 64, m 4096 (512 workgroups
of 32×16) and 1.133× at N 256, K 6144, m 1024 (1024 workgroups of 16×16) *(field, E26)*. From about 512 workgroups
a K split across workgroups beats more waves in one: at N 64, K 4096, m 4096 a split-K fold kernel (64-row tile, K
split 4 ways over workgroups) took 9.66 against 14.17 µs for the best private-ring row *(field, E26)*, and at
N 256, K 6144, m 1024 the kernel that also splits K 4 ways over workgroups took 11.02 µs *(field, E67)* against
18.81 µs for the best private-ring arm (4 K waves, 16×16 tile) *(field, E26)*.

The final kernels of this design beat aiter's tuned bf16 GEMM at every place tested: aiter over the kernel's time
1.214 at N 64, m 256 (5.27 against 4.31 µs) and 1.224 at m 4096, 1.486 at N 128, m 256 and 1.226 at m 2048, 1.085 at
N 256, m 256 and a small 1.048 at m 1024, a gap that can differ by GPU (N 64 at m 4096 and N 256 also split K across
workgroups); `torch.matmul` took 1.23–1.80× their time *(field, E67)*.

Inside it no setting of BK, ring depth, K waves or loop order won at every row: race each at your row. Each wave has
its whole ring in flight with no barrier to drain, unlike the shared ring of `small_m.md` §5, and the rings share
the 160 KiB of LDS: KW × stages × (tile rows + tile columns) × BK × 2 bytes must fit, so at 8 waves and BK 128 a
16×16 tile fits only 2 stages, and a 32×16 tile at 4 waves only 3 (estimated from that sum). Measured, time of the
changed arm over the kept row's; gaps of 2–5% below can differ by GPU and are to be timed at your own shape:
- **BK 128 (256 B per bf16 row) or BK 64.** BK 64 took 1.072× at N 64, K 4096, m 1024 (16×16 tile, 8 waves),
  1.100× at K 16384, m 256 (8×8, 8 waves) and 1.021× at N 128, K 6144, m 2048 (32×32, 3 waves, 3 stages; no
  difference at 5); BK 256 with 2 waves there 1.107× *(field, E26, E67)*. No difference at N 64, K 4096, m 256 and
  4096. BK 64 was faster at N 64, m 2048 (32×16, 4 waves: BK 128 at the 3 stages that fit 7.625 against 7.152 µs
  for BK 64 at 4) and at N 256, K 6144, m 1024 (16×16, 8 waves: 0.921×) *(field, E26)*.
- **Ring depth.** At N 64, K 4096, m 256 (8 waves, BK 128) 2, 3 and 4 stages made no difference; at m 2048 (4 waves,
  BK 64) 3 stages took 1.024× and 6 stages 1.050× the time of 4; at m 4096 3 stages took 0.979× of 4, 5 no
  difference; at K 16384, m 256, 2 stages 0.978× of 3 *(field, E26)*. At N 128, K 6144, m 256, 3 stages with UNROLL
  took 1.045× of 2, UNROLL at 2 stages no difference *(field, E67)*.
- **K waves per workgroup.** What moves the best count is the BK tiles each wave walks and the workgroups per CU.
  At N 128, K 6144, m 256 (256 workgroups, 48 BK-128 tiles) 12 waves took 1.081× and 4 waves 1.131× the time of 8;
  at m 512, 4 waves (4 stages) and 8 no difference *(field, E67)*. At N 64, K 4096 (32 BK-128 tiles), m 1024: 16
  waves at BK 64 1.089× and 4 waves 1.116× of 8 at 2 stages, 4 waves at 4 stages no difference; m 2048 (64 BK-64
  tiles): 8 waves at 2 stages 1.074× of 4; m 256: 4 and 8 waves no difference. More waves won where K is long and the
  grid one round: K 16384, m 256 (128 tiles), 16 waves at 2 stages 0.967× of 8, 4 waves 1.119×. Fewer won where the
  grid is four rounds: N 256, K 6144, m 1024 (1024 workgroups), 4 waves 0.897× of 8 *(field, E26)*.
- **Who folds the partials: no difference at the five places timed.** Wave 0 alone against all 256 threads with
  packed stores (N 256 kernel, K not split over workgroups): 1.001 / 1.002 at N 256, K 6144 / 8192, m 256, 0.997 at
  N 128, K 6144, m 256 *(field, E31)*; against the waves in turn, N 128, K 6144, m 1024 / 2048: 1.002 / 1.004
  *(field, E67)*. N 64, and N 256 above m 256, were not timed: race it there.
- **Loop order: race it.** Giving wave w the K tiles w, w + KW, … in place of a contiguous slice took 1.056× at
  N 64, K 4096, m 2048 (32×16 tile, 4 waves, BK 64, 4 stages) and 1.040× at N 256, K 6144, m 1024 (16×16, 4 waves);
  at N 64, m 1024 (16×16, 8 waves, 2 stages) the arms were within the run-to-run spread; at m 256 (K 4096 and 16384)
  no difference. Issuing the next tile's DMA before the wait (`lgkmcnt(0)`, issue, `vmcnt((S − 1) · loads)`) kept
  the output as accurate and bitwise repeatable; it took 1.068× at N 64, m 1024 and made no difference at N 64,
  m 256, m 2048, K 16384 or N 256, m 1024 *(field, E31)*. All on the N 64 kernel's builder.

At these M the next levers were a K split across workgroups as well (`grid_pricing.md` §2) and
kernel-argument preload (`grid_pricing.md` §6). At N 1024–2048 a K split
did not decide large M (`../cases/bf16_k4096_splitk_hgemm.md` § Counter-signals).

## Related
`grid_pricing.md` · `schedule_and_locality.md` · `datapath.md` ·
`epilogue.md` · `autotune.md` · `correctness.md` ·
`../flydsl/debug-flydsl-kernel.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- (§1) *(field, E2, E3)* On an MXFP4 GEMM at M=N=8192 (Turbo's 4-wave whole loop against its 8-wave intrinsic
  build), the 8-wave/4-wave LDS instruction ratio was 1.49×. The 4-wave lead grew with K, from 6.4% at K=8192 to
  10.5% at K=28672.
  Turbo's own comment gives the mechanism on a power-capped part: "the whole-loop moves a third less LDS
  traffic per MFMA, which buys clock" (FP8:3200). Sharing an operand between two such wave groups does not buy that
  back: *(field, E25)* on a fused-MoE fp8 × MXFP4 stage 1, two 4-wave 64×256 groups sharing B through LDS (8 waves,
  128 VGPRs, 44 spilled) issued 1.5–1.6× the LDS instructions of one 4-wave group at 234 VGPRs, with the same MFMA busy
  cycles, and ran 14–18% slower; with two waves per group (256 VGPRs, no spill), still 2–5% slower.
- (§2) One barrier per phase can be enough if every refill still comes after all waves' reads of its slot and every
  read after all waves' DMAs into it *(field, E39)*.
- (§2) **`s_setprio(1)` … `s_setprio(0)` around each MFMA cluster.** At two waves per SIMD, with both waves' clusters
  wrapped as Turbo wraps them, the raise does not let the wave that reached its MFMAs first keep the matrix pipe: the
  two are at equal priority and the older wave takes it, as without the raise *(field, E40)*; what it changes in a
  loop with LDS and VMEM traffic was not isolated. Always drop priority afterwards. The whole-loop kernels at
  one wave per SIMD use none.
- (§3) A fully unrolled K loop can outgrow the instruction cache: a source comment puts one 4-wave MXFP4 loop at
  "full unroll -> 111KB > 32KB I-cache" (FlyDSL's `kernels/gemm/fp4_gemm_4wave.py:651`).
- (§3) *(field, E12)* On Turbo's MXFP4 4-wave dense kernel, the whole-loop rewrite was a key lever.
- (§3) *(field, E24)* At two waves per SIMD, on a fused-MoE stage 1, moving the last 4 of a step's 12 VMEM loads behind
  the first MFMA group gained 1.1%, while spreading all 12 over five groups lost 0.6% at one of two sizes.
- (§6) Turbo's fp8 kernel accepts any K ≥ 129 without a padding copy; its MXFP4 kernel needs K % 64 == 0, and
  its MXFP8 kernel needs K % 128 == 0 and K ≥ 256.
- (§7) **Reach a register tier by shortening A's live range, not by a hint; race the extra wave, it can cost more than it gives.** When A's registers set the occupancy tier,
  read A from LDS in 16-row groups one to three ahead of their MFMAs instead of a whole K tile ahead. On fused-MoE
  fp8 × MXFP4 expert GEMMs: 202 → 168 VGPRs (2 → 3 waves per SIMD) and 7.6–7.9% off the call, where
  `waves_per_eu=3` on the old loop spilled 210 VGPRs and ran 2.4× slower *(field, E23)*; 202 → 148 VGPRs and
  −6.1/−6.8% MoE time *(field, E22)*; 146 → 122 VGPRs, after which, with the change extended to the last K tile, `waves_per_eu` 4 built at 128 VGPRs with no spill
  where it had spilled 19–43 *(field, E21)*. In a HIP bf16 GEMM the same change reached 3 waves per SIMD with no spill yet ran 16–17% slower than at 2 *(field, E44)*.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The Kimi-K3 tuning runs installed `flydsl==0.3.2`. The month is the run's where the record dates it; where it
does not, the line says which date it is. "Turbo" is Primus-Turbo.

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] A staged by DMA against global→VGPR→`ds_write`, staged over DMA time: 128×256×128 tile 1.0309 at m 16384, K 7168 (615.174 against 593.196 µs), 1.0286 at m 2048, K 7168 (102.378 / 99.484), 1.0431 at m 16384, K 1024 (170.099 / 162.517), 1.0422 at m 4096, N 512, K 1024 (11.532 / 11.074); 64×256×128 tile 0.9841 at m 16384, K 7168 (735.617 / 749.239; no difference), 1.0097 at m 128 (no difference); control 0.9997 (aiter's FlyDSL fp8 `preshuffle_gemm` with and without async copy, 4 waves, 2 stages; N 6144 unless stated) check: checks/gemm__mainloop__01_the_baseline_flydsl_s_2_stage_ping_pong_/check_1.py
- E2 [2026-07, gfx950, FlyDSL ?, N=?, rocprofv3 PMC] SQ_INSTS_LDS of the 8-wave intrinsic build against the 4-wave whole loop: 1.49× (Turbo MXFP4 dense GEMM, M=N=8192; unverified)
- E3 [2026-07, gfx950, FlyDSL ?, N=?, ruler not recorded] 4-wave whole loop against the 8-wave intrinsic build: +6.4% at K=8192, +10.5% at K=28672 (Turbo MXFP4 dense GEMM, M=N=8192; unverified)
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] one main-loop barrier removed at a time, outputs of 1000 calls differing bitwise from the shipped kernel's: after the MFMA clusters 998–999 in each of 3 runs; after the first, second or third LDS fragment read, or of the loop-end `wait_barrier`, 0 in each run (aiter's FlyDSL port of Turbo's 8-wave fp8 dense NT loop, 4096×4096×2048, 256×256 tile, loop `vmcnt(6)`) check: checks/gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_/check_2.py
- E10 [2026-10, gfx950, FlyDSL 0.3.2, N=?, harness alternating the kernel and the variants on the per-kernel CUDA-graph timer, 8 timing sets] a third LDS stage for A or for B at m=9397: 132.77 and 133.20 µs against canonical 150.03 (−11.5%, −11.2%); canonical with the loop-top vmcnt wait removed (wrong output) 130.47 against 150.04 (−13.0%) (bf16 GEMM N 1280 × K 7168, tuning run; 192×256 tile, BK 64, 2×4 waves, 2 stages)
- E11 [2026-10, gfx950, FlyDSL 0.3.2, N=5, per-kernel CUDA-graph timer in process with the incumbent, median of 5] A×2 + B×3: m=16384 1068.40 against 1054.24 µs, m=9397 624.52 against 624.95, m=2732 183.66 against 183.31; A×3 + B×2: m=16384 1077.02 against 1035.32, m=9397 635.73 against 625.21 (−0.1% to +4.0%) (bf16 GEMM N 6016 × K 7168, tuning run; tiles 352×192, 224×256, 256×256, 2×4 waves)
- E12 [2026-07, gfx950, FlyDSL ?, N=?, ?] the whole-loop bare-asm rewrite is reported as the key lever of Turbo's MXFP4 4-wave kernel, from 3583 (intrinsic) to 5401, stated as +16%; the two throughputs give +51%, and neither the shape nor the run is stated; unverified, and the month is the record's (Turbo MXFP4 4-wave dense GEMM)
- E13 [2026-07, gfx950, FlyDSL ?, N=?, tuning run ruler: geomean of t_mx / t_tw against a frozen MXFP8 kernel, arms interleaved in one process, median] emit-order perturbations of the 4-wave whole loop, as the wgrad group's ratio: baseline 0.9696; refill two MFMAs later 0.9604; all G2S at the head of the phase −15% (overall 0.93161 against 0.98644); fills spaced by instruction count −8%; each `m0` write one slot ahead of its load 0.9629 (gpt-oss tensorwise fp8 grouped GEMM, weight-gradient pass (TN, variable K), `kernel_grouped_tn_wgrad_4wave`; that step's harness timed out, so these are the step's own readings)
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] inline-asm loop in a rolled K loop without `~{scc}`: memory fault in every run (3 of 3); with the clobber, all outputs exact in 30 of 30; fully unrolled caller (8 K steps), exact with and without (HIP microkernel, K 2048, one wave) check: checks/gemm__mainloop__05_4_register_plan_and_inline_asm_constrain/check_rule4.py
- E17 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] A re-read from LDS (46 VGPRs) against held in VGPRs, re-read over held time: one MFMA per extra `ds_read_b128` 1.0786 (256 workgroups, 23.985 against 25.862 µs) and 1.0676 (1024 workgroups), two 1.0335 and 1.0311 (84 VGPRs held), four 1.0168 and 1.0175 (92 VGPRs held; no difference); control 1.0003 (HIP microkernel, LDS-fed MFMA loop, one wave per SIMD, 80–92 VGPRs held) check: checks/gemm__mainloop__05_4_register_plan_and_inline_asm_constrain/check_rule259.py
- E18 [2026-08, gfx950, FlyDSL ?, N=1, rocprofv3 PMC run of 10 dispatches against a recorded baseline; the tuning run score for the whole step, 3 reads] Mfma32x32x16 → Mfma16x16x32 in the 8-wave 256×256 forward NT tile: the Down projection's dispatch 1803 → 1608.9 µs (−10.8%), sclk 1.40 → 1.667 GHz at a pinned 1400 W (the same record also gives the baseline as 1.37 and as 1.37–1.40 GHz), cycles per dispatch up ~8%, MFMA utilization 84% → 77%, SQ_VALU_MFMA_BUSY_CYCLES 2.12337e9 on both; tuning run score +9.17% (1283.9 → 1401.7 TF/s geomean over 8 configurations) (bf16 grouped GEMM forward, gpt-oss-20b MoE: 32 experts, M=131072, K=2880, N=5760 and 2880; Primus-Turbo ed8d7af4 (Primus-Turbo#486))
- E20 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] SALU/`s_nop` added to the unrolled K loop, padded over delivered time: 8-wave m 2048 +5.9% of the instructions 1.0075, +23.6% 1.0632, +94.3% 1.5473 (68.360 → 105.376 µs); 8-wave m 8192 1.0003, 1.0412, 1.3203; 4-wave m 320 +4.5% 0.9979, +17.7% 0.9980, +70.7% 1.0044; 4-wave m 1024 1.0004, 0.9993, 1.0090; control 1.0004 (FlyDSL fp8 GEMMs N 6288 × K 7168, the delivered 4-wave and 8-wave kernels) check: checks/gemm__mainloop__11_10_reading_the_isa/check_1.py
- E21 [2026-10, gfx950, FlyDSL 0.3.2, N=?, ranges over repeated reads, stage-2 kernel time in one process and ISA resources] row-group-major MFMAs with each 16-row group's A `ds_read` issued one group ahead (two groups live instead of four, BM 64): 122 against 146 VGPRs, no spills, 175.4–176.3 against 180.9–181.6 µs, output bit-identical; the same extended to the last K tile with `compile_hints["waves_per_eu"]` 4: 128 VGPRs, 0 spills, no scratch, kept at +0.29% (+0.25…+0.34%); the hint without it: 128 VGPRs with 43 spilled (0.5498 against 0.4411 ms) and 19 spilled (fused_moe situv2 fp8 activations × MXFP4 down weights, 896 experts, top-16, n_tokens 2732, stage 2 BM64 BN256 BK128)
- E22 [2026-10, gfx950, FlyDSL 0.3.2, N=1–2, stage 1: the run's bench harness (warmup 3, 20 iterations), one run of the base and two of the change; stage 2: torch-profiler kernel time, 10 calls, cache cleared] stage 1, whole A tiles preloaded from LDS into VGPRs and carried across the ping-pong halves (aiter's `prefetch_full_a_from_lds`, `aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py:1312`) at 202 VGPRs: 1.1423 / 1.7838 ms; A read per 16-row slice one phase ahead at 148 VGPRs: 1.0728–1.0737 / 1.6618–1.6629 ms at 9397 / 16384 tokens; the run's ablation of that round +7.53% (bounds +7.20% … +7.86%); stage 2, the same change: 146 → 122 VGPRs, 418.6 → 384.9 / 586.1 → 547.4 µs (fused MoE, fp8 activations × MXFP4 experts, 896 experts, top-k 16, inter 384, model dim 3584, stage 1 tile 64×128×256)
- E23 [2026-10, gfx950, FlyDSL 0.3.2, N=2, the run's bench harness (warmup 3, 20 iterations), whole call at n_tokens 9397 / 16384; registers from the ISA] A streamed from LDS in 16-row × 128-K sub-tiles, 3 in flight, against the whole A tile read from LDS one step ahead: 0.796 / 1.247 (re-run 0.797 / 1.246) against 0.864 / 1.350 ms, main kernel 202 → 40 + 128 = 168 VGPRs, scratch 0; ablation, 3 pairs: the version without it +8.50% [+8.26, +8.75]; `compile_hints={"waves_per_eu": 3}` on the old loop: 168 VGPRs, 210 spilled, 380 B private segment, 2.059 / 3.217 against 0.861 / 1.352 ms (fused MoE SiTUv2 EP8 stage 1, 64×128×256 tile, LDS 50,176 B)
- E24 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm (the kept arm: ablation, 3 pairs), the run's bench harness, whole call at n_tokens 9397 / 16384; ISA not read] 12 VMEM loads per K step (A scales, w1 scales, w1 k0, w1 k1) at 240 VGPRs: all at the step head 0.7198 / 1.1069 ms; 8 at the head and 4 after MFMA group 0: 0.7165 / 1.0912; (4,2,2,2,2,0) over five groups: 0.7244 / 1.1052; ablation of the kept split: +1.12% [+1.05, +1.19] (fused MoE SiTUv2 EP8 stage 1, 64×256×256 tile)
- E25 [2026-10, gfx950, FlyDSL 0.3.2, N=2 sequential rounds per comparison on one GPU, torch.profiler stage-1 kernel time with L2 flushed; rocprofv3 PMC on one call per build] the pair tile (two 64-row groups sharing W1 through LDS, 8 waves, 128 VGPRs, 44 spilled, 180 B scratch, 81,920 B LDS) against the 4-wave 64×256×256 tile (234 VGPRs, 50,176 B LDS): 549 / 793–810 against 479–481 / 684–689 µs at n_tokens 9397 / 16384, and 553 / 814 against 472 / 697 in a separate measurement; pair ÷ 4-wave: MFMA instructions and busy cycles 1.00, GRBM_GUI_ACTIVE 1.20 / 1.22, LDS instructions 1.59 / 1.51, SQ_WAIT_INST_LDS 2.80 / 2.14; the pair with 2 waves per group (`waves_per_eu=2`, 256 VGPRs, no scratch): 536.4 / 749.9 and 531.2 / 740.8 against 513.5 / 738.0 and 504.8 / 729.4 µs (fused MoE SiTUv2, fp8 activations × MXFP4 weights, 112 of 896 experts local, top-16, model dim 3584, inter 3072)
- E26 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] one knob changed from a kept row of the N 64 kernel's builder (K over waves, private LDS rings), arm over kept time: one wave streaming the whole K at the same tile, BK and stages N 64 K 4096 m 256 / 1024 / 2048 / 4096 1.6695 / 2.5895 / 1.9068 / 1.0939 (4.321 against 7.276 µs at m 256), K 16384 m 256 3.2225, N 256 K 6144 m 1024 (16×16 tile) 1.1325; BK 64 over BK 128 m 256 0.9950, m 1024 1.0720, K 16384 m 256 1.1002, N 256 m 1024 0.9210; m 2048 (32×16 tile, 4 waves) BK 128 at 3 stages 7.625 against BK 64 at 4 stages 7.152 µs (kept over BK 128 0.9340), m 4096 BK 128 over BK 64 0.9898; stages m 256 2 / 4 over 3 0.9995 / 1.0008, m 2048 3 / 6 over 4 1.0241 / 1.0505, m 4096 3 / 5 over 4 0.9792 / 1.0033, K 16384 m 256 2 over 3 0.9779; K waves m 256 4 over 8 0.9954, m 1024 4 over 8 1.1156 (4 waves at 4 stages 1.0074), 16 at BK 64 over 8 1.0891, m 2048 8 over 4 1.0739, K 16384 m 256 4 / 16 over 8 1.1186 / 0.9665, N 256 m 1024 4 over 8 0.8966 (18.806 µs); split-K fold kernel (64-row tile, K split 4) at N 64 m 4096 9.661 against 14.171 µs (1.4510); control 0.9994 (FlyDSL bf16 GEMM, N 64 K 4096 builder at N 64–256) check: checks/gemm__mainloop__12_11_narrow_n_at_m_256_4096_k_over_waves_e/check_1.py
- E31 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] arm over a contiguous K slice per wave with wait-then-issue, on the N 64 kernel's builder: K tiles interleaved over waves N 64 K 4096 m 256 / 1024 / 2048 0.9976 / 0.9820 (the GPUs disagree) / 1.0555, K 16384 m 256 0.9986, N 256 K 6144 m 1024 1.0400; next DMA issued before the wait 1.0005 / 1.0676 / 1.0017, 1.0100, 0.9836, output as accurate as the kept order and bitwise repeatable; on the N 256 kernel (K not split over workgroups), wave 0 folding over all 256 threads folding with packed stores: N 256 K 6144 / 8192 m 256 1.0005 / 1.0021, N 128 K 6144 m 256 0.9969; control 0.9997 (FlyDSL bf16 GEMMs, K over waves with private LDS rings) check: checks/gemm__mainloop__12_11_narrow_n_at_m_256_4096_k_over_waves_e/check_3.py
- E33 [2026-11, gfx950, FlyDSL 0.3.2, N=1–5, in-process runs and the run's bench harness (N=28672), interleaved probes on the per-kernel CUDA-graph timer (N=7168, N=3584); ablation 3 pairs] N=28672: m=256 3 + 3 stages with C aliased onto a B stage 11.17 → 10.88 (11.34 → 10.90 generalized), m=512 A 2 / B 3 bench harness 18.60 → 17.91 / 17.97, in-process 15.46 against 15.49; a separate in-process run (3 repetitions) read candidate against canonical m=256 12.09 against 11.79 and m=512 16.99 against 16.92; ablation (with the computed load waits) +5.66% [+5.52, +5.79], m=256 +19.17%, m=512 +9.01%; N=7168 m=2048 A2/B3 + A-before-B loads + vmcnt(4) + out-of-K B-load zeroing + C-in-A-stage-0 bundle +1.68 / +1.15 / +1.76% (not a B-stage-only ablation; original-source/configuration recompile in E36); A 3-deep at m=1024 10.641 against 10.577 (one run; that build's source was not kept); N=3584 m=4096 A 3 / B 2 −0.473 µs over 5 pairs, ablation +0.63%, m=4096 +2.48%; m=256 with separate A and B depths failed the stress check on 16 CUs (2 bad runs of 20), cause not found
- E36 [2026-11, gfx950 MI355X, FlyDSL 0.3.2, N=24 sequential sessions × 3 cyclic readings; per-kernel CUDA-graph timer with L2 cold, rep=20, 90 s GPU ramp; session-mean latency ratios, t(23) Bonferroni 95% familywise CI over candidate + AA] N=7168 K=512 M=2048, original canonical vs candidate sources/configurations recompiled: A2/B3 + A-first + vmcnt(4) + out-of-K B-load zeroing + C-in-A-stage-0 bundle −0.970% latency [−1.015, −0.925]; AA −0.012% [−0.033, +0.009], inside the ±0.15% gate. GPU ISA: both 163840 B LDS, 204 VGPRs, no spills/scratch; bundle vmcnt(4) is present. Three input seeds pass the comparison with a float64 reference within the dot-product error bound and are cross-arm bitwise equal. The bundle as a whole, at this M only; B's third stage not timed alone. The interval treats the sequential sessions as independent; one process, no restarts.
- E39 [2026-11, gfx950 (MI355X), HIP 7.15, N=100 launches per arm, per-thread checksum compared bitwise with a global-memory reference, `s_sleep` skew] 4 waves, a two-slot LDS ring filled by buffer-load-to-LDS, each wave reading another's share: one barrier per phase, after the DMA wait (refilling the slot read a phase earlier) or before the in-place refill (each DMA drained a phase ahead, one more barrier before the loop), 0 of 100 wrong; the latter barrier removed, 100 of 100 (HIP microbenchmark)
- E40 [2026-11, gfx950 (MI355X), HIP 7.15, N=100 launches × 8 rounds per configuration, cluster time from `s_memtime`] two waves on one SIMD, each cluster 256 independent `v_mfma_f32_16x16x32_bf16` wrapped in `s_setprio 1` / `s_setprio 0` on both waves, the other wave starting about 800 ticks in: the older wave ran its cluster uninterrupted either way, a younger one that started first took 8208 ticks against 4152–4160 alone (1.97×); every reading the same within 4 ticks without the raise (HIP microbenchmark)
- E42 [2026-11, gfx950 (MI355X), HIP 7.15 (only the wait's two asm flags edited in the LLVM IR), N=200 launches per arm and code shape, per-thread checksum compared bitwise with a global-memory reference; wait placement from the ISA] buffer-load-to-LDS DMA, asm `s_waitcnt vmcnt(0)` + `s_barrier`, then a compiler-visible LDS read of another wave's share: the wait side-effecting (Turbo's `wait_barrier`), with `~{memory}`, or both: every read after it, 0 of 200 wrong; neither: the wait scheduled after the reads, 200 of 200 wrong (HIP microbenchmark, 4 waves, 2048 workgroups)
- E44 [2026-11, gfx950 (MI355X), HIP 7.15, N=9 rounds, hipEvent, median of 30 calls per arm per round, arms interleaved; registers from the ISA] bf16 GEMM with A through LDS in K tiles of 128, M=512, N=98304, K=1024, outputs bitwise equal: A read one to three 16-row groups ahead instead of a whole K tile, 182 → 142–150 VGPRs (2 → 3 waves per SIMD), no scratch, 0.2699 → 0.3144–0.3153 ms, 1.159–1.172× in every round (HIP microbenchmark, 256 threads, 64 × 64 per wave)
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] m 512 / 2048 / 16384: compute probe (the call's MFMAs on register operands, 256 workgroups of 4 waves) 3.568 / 9.200 / 61.045 µs; write probe (out stored by 1024 workgroups) 4.333 / 5.192 / 16.321 µs; the 4-wave LDS-DMA-ring kernel 6.848 / 13.835 / 79.638 µs, with its A/B loads dropped 5.046 / 10.536 / 62.889 µs; register-only read+compute loop 11.108 / 14.674 / 73.785 µs; one empty kernel 3.992 / 3.950 / 3.973 µs, two 7.658 / 7.548 / 7.542 µs; control (aiter's bf16 GEMM under two labels) 0.9999–1.0004 (bf16 GEMM N 3072 × K 1024; tiles 64×96, 128×192, 256×256) check: checks/probe__gemm_large_m/check_1.py
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] the 4-wave LDS-DMA-ring kernel at K 512 / 1024 / 2048 / 4096: m 512 (64×96) 4.88 / 6.868 / 11.3 / 20.55 µs, m 1024 (128×96) 6.192 / 9.124 / 15.56 / 29.41, m 2048 (128×192) 9.192 / 13.88 / 23.5 / 42.93; fitted part that does not grow with K 2.46 / 2.55 / 4.281 µs, main loop at K 1024 4.504 / 6.687 / 9.658 µs; control 1.0071 (bf16 GEMM N 3072, 256 workgroups at each m) check: checks/structure__gemm_large_m_n3072_k1024/check_4.py
- E51 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] the 4-wave LDS-DMA-ring kernel without one feature, over the kernel's time: no K-start rotation 1.1758 / 1.1344 / 1.0557 at m 512 / 1024 / 2048; ring 3 deep instead of 4 1.0637 (m 512); C store not overlapped 1.0022 / 1.0149 / 1.0381 (no difference at m 512 and 1024); split-K 2 on twice-larger tiles with an fp32 workspace 1.7772 (m 512, 12.202 against 6.884 µs) / 1.8678 (m 1024); control 0.9994 (bf16 GEMM N 3072 × K 1024) check: checks/structure__gemm_large_m_n3072_k1024/check_5.py
- E52 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] 8-wave 2×4 half-tile ping-pong (2 waves per SIMD) over 4-wave 2×2 full tile (1 wave per SIMD, 2 stages, K loop unrolled at compile time) time, 256×256×64: m = n = 4096 K 512 0.7627 (18.960 / 24.534 µs), K 1024 0.7164, K 2048 0.6891, K 4096 0.6876, K 16384 0.6794 (397.609 / 582.587 µs); m = n = 8192, K 8192 0.7141 (743.096 / 1038.613); m = n = 2048, K 8192 0.5202 (139.933 / 269.039); control 1.0000 (FlyDSL bf16 GEMM, one builder for both loops) check: checks/gemm__mainloop__02_1_two_large_tile_loop_designs_race_them_/check_1.py
- E53 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] same tile in aiter's FlyDSL bf16 GEMM, 8-wave two-stage half-tile ping-pong over 4-wave multi-stage full tile time: m 1024 (128×192, 4 stages) 0.9487 (14.404 / 15.196 µs), m 2048 0.9044, m 4096 (256×192, 2 stages) 0.6731, m 16384 (256×256, 8-wave persistent) 0.7648, m 4096 K 512 0.7465, m 4096 K 4096 0.5947 (72.395 / 121.984); control 1.0004 (bf16 GEMM N 3072, K 1024 unless stated) check: checks/structure__gemm_large_m_n3072_k1024/check_2.py
- E54 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] aiter's FlyDSL 8-wave half-tile ping-pong over a 4-wave one-tile kernel with a 3–4-deep LDS-DMA ring and K-start rotation, time: m 2048 K 2048 1.0947 (25.668 / 23.468 µs), K 4096 1.0841 (46.614 / 42.891); m 4096 K 2048 1.0295; m 8192 K 2048 1.0295, K 4096 1.0040 (no difference); m 16384 K 4096 0.9879 (274.827 / 278.502; no difference); control 1.0002 (bf16 GEMM N 3072, tiles 128×192, 256×192, 256×256) check: checks/structure__gemm_large_m_n3072_k1024/check_6.py
- E55 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] the next tile up or down over the tile of the m, time: 4-wave one-tile kernel m 512 1.1822, m 1024 1.3053 and 1.3326, m 4096 1.1785 and 1.1653, m 16384 1.1129; aiter's FlyDSL GEMM m 512 1.3554, m 1024 1.2962 and 1.3412, m 4096 1.0691 and 1.2336, m 16384 1.0449; control 1.0004 (bf16 GEMM N 3072 × K 1024; tiles 64×96, 128×96, 128×192, 256×192, 256×256 with each tile's own knobs) check: checks/structure__gemm_large_m_n3072_k1024/check_3.py
- E56 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] shipped placement (`s_setprio` around the clusters of k-substep 0 of 2) against priority around every cluster, other over shipped time: m 2732 1.0203, m 9397 1.0343 (149.716 / 155.870 µs), m 16384 1.0250; against no priority 1.0128 (no difference), 1.0285, 1.0194 (no difference); control at m 9397 1.0108 (0.973–1.050) (FlyDSL bf16 8-wave GEMM N 1280 × K 7168, 192×256×64, 112 K steps) check: checks/gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_/check_4.py
- E57 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] A 3 / B 2 and A 2 / B 3 LDS stages against A 2 / B 2: K 512 m 9397 17.562 / 17.588 against 18.682 µs; K 1024 26.758 / 26.960 against 29.642; K 2048 45.455 / 45.647 against 51.562; K 512 m 2732 13.666 / 13.614 against 15.262; A against B 0.9986–1.0035; control 1.0005 (FlyDSL bf16 8-wave GEMM N 1280, 192×256×64) check: checks/gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_/check_5.py
- E58 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] fraction of outputs exact per launch, 60 launches each: literal 0 as src2 1; compiler-placed zero tied in 1; VALU zero written just before the asm 1; zeroing `v_mov`s inside the asm with 0 wait states 0.75, with `s_nop 0` 1, with `s_nop 1` 1; asm MFMA output read by a VALU copy right after the asm 0, with the asm ending in 3× `s_nop 7` 1 (HIP microkernel, `v_mfma` in inline asm, K 2048, one wave) check: checks/gemm__mainloop__05_4_register_plan_and_inline_asm_constrain/check_rule1.py
- E59 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] fraction of outputs exact per launch, 60 launches each: two MFMAs in one asm, the second reading its inputs after the first wrote the output, `=v` 0, `=&v` 1; first MFMA reading the inputs it overlaps, `=v` 1; accumulator untied or tied `"0"`, `=v` or `=&v` 1; one MFMA per asm, `=v` 1 (HIP microkernel, K 2048) check: checks/gemm__mainloop__05_4_register_plan_and_inline_asm_constrain/check_rule2.py
- E60 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] tied `"=a"` accumulators, attribute absent: `waves_per_eu=1` 64 and 128 AGPRs needed, `.agpr_count` 64 and 128, exact; `waves_per_eu=2` 32 / 64 / 128 needed, `.agpr_count` 4, fraction exact 0.7822 / 0.8284 / 1; attribute 128: 128, exact; `a[0:3]` named in the asm string next to a compiler-allocated accumulator, undeclared 0.0039 exact (attribute inferred or 8), declared as clobbers 1 (HIP microkernel, K 1024, 30 launches per arm) check: checks/gemm__mainloop__05_4_register_plan_and_inline_asm_constrain/check_rule262.py
- E61 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] 32x32x16 over 16x16x32 bf16 atom time: 8-wave 256×256×64 m 4096 N 6144 K 2816 1.0330 (158.726 / 153.792 µs), N 3072 1.0015 (no difference), K 512 1.0358, m 16384 1.0519; 4-wave 128×128×64 N 6144 K 1536 m 1024 1.0006, m 512 0.9846 (no difference at either); control 0.9997 (FlyDSL bf16 GEMM, 2 stages) check: checks/gemm__mainloop__06_5_mfma_atom_choice/check_1.py
- E62 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] max |y(K + tail) − y(K)| of the bf16 output, FP4 garbage tail of 32 / 64 / 128: E8M0 0 on both 0 at m 64, N 1024, K 1024 and m 1, N 4096, K 4096, 4–8 at m 256, N 512, K 7168 (zero tail bytes: 4–8); E8M0 0 on A only with B's tail scale 2¹²⁷ 187–451, B's tail scale 1 the same as both zero; tail scale 1 on both 168–434; FP8 0x7F tail with both scales 0: NaN at every place, finite FP8 tail 0. Padding sub-step computed over dropped, time: m 64, N 4096, K 512 1.0114 (no difference; 1.0111 with K's own config pinned), m 16, N 7168, K 4096 1.4197 (1.4198 pinned); control 0.9995 (aiter's Triton `gemm_afp4wfp4` and `gemm_afp8wfp8` MX GEMMs) check: checks/gemm__mainloop__07_6_k_tails_inside_the_kernel/check_1.py
- E63 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] `waves_per_eu` hint one tier above the loop's registers: persistent loop N 28672, K 512 hint 2 → 3, 230 / 226 VGPRs either way, no spills, hint over none 1.0004 (m 2048), 1.0001 (m 4096); tiles N 2304, K 1536 hint 5, 102 / 104 VGPRs either way, 1.0001 (m 893), 1.0000 (m 2732); control 1.0000 (FlyDSL bf16 GEMMs) check: checks/gemm__mainloop__08_7_occupancy_and_allocation_knobs/check_3.py
- E64 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] rolled over fully unrolled K loop time: N 2304, K 1536 m 893 (12 K steps, 80 → 102 VGPRs) 1.0323, m 2732 (24, 102 → 104) 1.0902, m 4096 (24, 102 → 104) 1.0697, m 9397 (256 VGPRs, 2483 spilled unrolled) 0.1114 (53.748 against 485.520 µs); N 128, K 6144 m 512 (24, 108 → 108) 0.9999, m 1024 (12, 58 → 100) 1.0012, m 2048 (16, 76 → 216) 0.9982; control 1.0000 (FlyDSL bf16 GEMMs) check: checks/gemm__mainloop__08_7_occupancy_and_allocation_knobs/check_1.py
- E65 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] tail body from tid over tail body from an opaque tid copy, time (VGPRs and spills plain / copy): m 512 1.0007 (232 / 232), m 1024 0.9855 (250 / 255, 2 spilled), m 2048 0.9958 (250 / 230), m 3072 0.9974 (252 / 238), m 4096 0.9999 (226 / 226), no difference at any m; control 1.0004 (persistent FlyDSL bf16 GEMM N 28672 × K 512) check: checks/gemm__mainloop__08_7_occupancy_and_allocation_knobs/check_2.py
- E66 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] aiter's tuned bf16 GEMM, N 8192 × K 8192, m 64–8192: achieved 3.438 TB/s at m 64, 2.438 at m 256, 1.554 at m 512, 1.109 at m 2048, 0.5694 at m 8192; best 1555 TFLOP/s; ridge (best FLOP/s over best B/s) 452.4 FLOP/B; crossover M 508.6; t(m) / t(64) 1.482 at m 256, 2.457 at m 512, 4.574 at m 2048, 17.83 at m 8192; control 0.9972 check: checks/gemm__mainloop__10_9_throughput_arithmetic/check_1.py
- E67 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] aiter's bf16 GEMM over the narrow-N kernel's time: N 64 K 4096 m 256 1.2141 (5.272 / 4.308 µs), m 4096 (split-K fold path) 1.2236; N 128 K 6144 m 256 1.4862, m 2048 1.2258; N 256 K 6144 (K also split over workgroups) m 256 1.0851, m 1024 1.0481; `torch.matmul` over the kernel 1.2284–1.7958; output bitwise equal on a repeat at all six places; N 256 m 1024 11.020 µs; on the N 128 kernel's builder, arm over kept time: m 256 12 / 4 K waves 1.0812 / 1.1308, 3 stages with UNROLL 1.0453, UNROLL at 2 stages 1.0005; m 512 4 waves at 4 stages 1.0126; m 1024 / 2048 wave 0 folding over the waves in turn 1.0024 / 1.0044; m 2048 BK 64 at 3 / 5 stages 1.0209 / 1.0183, BK 256 with 2 waves 1.1074; control 1.0002 (FlyDSL bf16 GEMMs, K over waves with private LDS rings) check: checks/gemm__mainloop__12_11_narrow_n_at_m_256_4096_k_over_waves_e/check_2.py
- E68 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] time over the order that spreads the G2S fills evenly over the MFMA slots, N 6144 K 7168 m 4224 / 9397 / 12288 / 16384 (456 / 1008 / 1320 / 1536 tiles) and K 2048 m 9397 (1008 tiles): all fills at the phase head 1.0937 / 1.1006 / 1.1181 / 1.1316 and 1.0714 (639.706 against 580.013 µs at K 7168 m 9397); fills spaced by instruction count 1.0238 / 1.0263 / 1.0106 / 1.0093 and 1.0186; fragment re-reads two MFMAs later 0.9990 / 1.0015 / 1.0007 / 0.9998 and 1.0005; control 1.0003; final ISA of each arm: two `s_waitcnt vmcnt(0) lgkmcnt(0)` per 224-MFMA loop body, as written, and DMAs and `ds_read`s in emit order (FlyDSL 4-wave bf16 GEMM, one wave per SIMD, `scf.for` K loop fenced with `sched_barrier(0)` every 2 MFMAs) check: checks/gemm__mainloop__04_3_the_4_wave_whole_loop_one_inline_asm_r/check_1.py
- E69 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] the same arms with fewer tiles than CUs, N 6144 K 7168 m 1024 / 2048 (120 / 240 tiles): all fills at the phase head 1.1530 / 1.1776 (171.384 against 145.487 µs at m 2048); fills spaced by instruction count 0.9937 / 0.9890; fragment re-reads two MFMAs later 1.0006 / 1.0017; control 1.0002 (FlyDSL 4-wave bf16 GEMM, one wave per SIMD) check: checks/gemm__mainloop__04_3_the_4_wave_whole_loop_one_inline_asm_r/check_3.py
- E70 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] end-of-iteration `s_waitcnt vmcnt(N)` after the last MFMA cluster, time over `vmcnt(3)`: 4096×4096×2048 256×256 `vmcnt(0)` 1.0627 (34.999 against 32.943 µs), `vmcnt(1)` 1.0542, no drain 0.9909, the loop's own count `vmcnt(6)` over no drain 0.9997; 128×256 1.1524 / 1.1279 / 0.9978, `vmcnt(4)` over none 1.0018; 8192×3072×1536 1.0524 / 1.0435 / 1.0133 (the GPUs disagree), `vmcnt(6)` over none 0.9976; 2048×6288×7168 1.1267 / 1.1041 / 0.9879 (78.917 against 80.056 µs), `vmcnt(6)` over none 0.9998 (aiter's FlyDSL port of Turbo's 8-wave fp8 dense NT loop, m×N×K as given) check: checks/gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_/check_1.py
- E71 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] outputs of 1000 calls differing bitwise from the shipped kernel's, with no drain and with `vmcnt` 0, 3, 4, 5, 6: 0 in each of 3 runs for every arm (aiter's FlyDSL port of Turbo's 8-wave fp8 dense NT loop; 4096×4096×2048 at 256×256 and 128×256, 8192×3072×1536 at 256×256) check: checks/gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_/check_2.py
- E72 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] `s_setprio` removed from each MFMA cluster (the `s_barrier` kept), time over shipped: 1024×7168×512 1.0493 (14.461 against 13.789 µs), 2048×7168×512 1.0292 (the GPUs disagree), 4096×7168×512 1.0015, 2048×6288×7168 1.0425, 8192×6288×7168 1.0643, 4096×4096×2048 1.0662; control at 2048×7168×512 0.9994 (aiter's FlyDSL port of Turbo's 8-wave fp8 dense NT loop, 256×256 tile, m×N×K as given) check: checks/gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_/check_1.py
- E73 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] time over the delivered step (all G2S DMAs at the step head under its `sched_group_barrier` list) at m 893 / 2732 / 4096 / 9397 / 16384 (256 / 256 / 384 / 864 / 1504 tiles): one DMA per MFMA 0.9768 / 0.9834 / 0.9778 / 0.9821 / 0.9894 (72.245 against 74.193 µs at m 893); one per 4 MFMAs 0.9834 / 0.9946 / 0.9916 / 0.9945 / 1.0070; head placement under `sched_barrier` fences instead of the list 1.0238 / 1.0099 / 1.0159 / 1.0116 / 1.0058; over that fenced head, one DMA per MFMA 0.9540 / 0.9737 / 0.9625 / 0.9708 / 0.9837, one per 4 MFMAs 0.9606 / 0.9848 / 0.9760 / 0.9831 / 1.0012; control at m 2732 1.0003; an arm changing only the `sched_group_barrier` hints compiled to the same DMA positions (FlyDSL 8-wave bf16 GEMM N 6144 × K 7168, 2×4 waves, two waves per SIMD) check: checks/gemm__mainloop__04_3_the_4_wave_whole_loop_one_inline_asm_r/check_2.py
- E74 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, CUDA-graph replays timed by a kernel tracer built on rocprofiler-sdk with the cache flushed before each call, run again on a second GPU] aiter's FlyDSL bf16 GEMM (4-wave multi-stage full tile at m ≤ 1024, 8-wave two-stage half-tile ping-pong above, persistent at m 8192, 16384) over a 4-wave one-tile kernel with a 3–4-deep LDS-DMA ring and K-start rotation, each with its own tile and knobs per m, time: N 3072 K 1024 m 512 1.1051 (7.700 / 6.904 µs), m 1024 1.1734, m 2048 1.0966, m 4096 1.0373, m 8192 1.0390, m 16384 1.0290; K 4096 m 1024 1.1359; K 512 m 4096 1.0471; K 4096 m 4096 0.9968 and K 8192 m 4096 1.0091 (no difference); N 6144 K 1024 m 2048 1.0895; control 0.9998 (bf16 GEMM; tiles 64×96, 128×96, 128×192, 256×192, 256×256) check: checks/structure__gemm_large_m_n3072_k1024/check_1.py
- S1 ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave.py:737 every phase is its fragment reads, DMAs and waits, then `lgkmcnt(0)`, `s_barrier`, 4 MFMAs with the 16 FMAs that retire the previous partial, `s_barrier` (:489-498, :725); 8 phases per 128-wide K tile, two M slices of four (:742-746); the top and the bottom A half are read into the same register fragment (:503-509)
