---
title: "Grouped GEMM with K varying per group: run-time K loops, split-K over deep groups, beta=1 accumulation"
kind: topic
lever: grouped_variable_k
ops: [grouped_gemm]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["contraction over tokens", variable-k, skew, split-k, beta-accumulate]
flydsl: 0.3.2
basis: measured N=3 on two GPUs for §3-§5 and §7-§12 (E40 N=2); §1, §2, §6 and Unverified records rest on field records
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py
---

# Grouped GEMM with K varying per group

> `out[g] = A_gᵀ · B_g` over the rows `[offs[g], offs[g+1])` of `A [M_total, OUT_M]` and `B [M_total, OUT_N]` (a
> grouped weight gradient, wgrad): every group has the same output tiles, and a tile's contraction length is its
> group's token count. "FP8", "BF16", "MX8", "MX4" are Primus-Turbo's `grouped_gemm_{fp8,bf16,mxfp8,mxfp4}_kernel.py`
> under `primus_turbo/flydsl/grouped_gemm/` at `ca1fdd67`.

## Route here when
- A grouped GEMM whose K varies per group is the slowest of its backward, or the only one that degrades under skew.
- You are writing a K loop whose trip count is a run-time per-group value.
- One deep group, many tiny groups or empty groups dominate a skewed launch.
- The output accumulates into an existing buffer (beta=1), or its layout differs from its operands'.

**Somewhere else if:** XCD order and longest-first → `grouped_scheduling.md`; tile bodies →
`grouped_tile_pricing.md`; scale packing → `grouped_lowprec.md`; race and cache mechanics →
`grouped_host_autotune.md`; gates → `grouped_correctness.md`.

## 1. Why the gap sits where K varies per group
- M-split layouts (forward, dgrad) keep a tile's cost fixed under skew; in wgrad skew moves each tile's cost. Forward
  and dgrad held 0.91–1.01 of balanced speed while a tensorwise fp8 wgrad ran one-hot at 0.33 on the down projection
  *(field, E1)*.
- The token axis is the contraction axis: tensorwise/bf16 operands `[M_total, OUT]` are K-row on both sides and need
  transpose reads (`../gemm/datapath.md` §9). MX wgrad takes column-quantized `[OUT, M_total]` operands, K-contiguous
  (MX8:1459-1460), at the price of §3.

## 2. A K loop with a run-time trip count
- **Runtime chunk loop**: an outer run-time loop over unrolled chunks of the pipeline body. Keep CHUNK even so the
  buffers are back in their roles at every chunk boundary (MX8:1428; BF16 CHUNK=4, BF16:277-343; FP8 8,
  FP8:2264-2300). The remainder runs on descriptor zeros (§3) or as an unrolled tail under a wave-uniform
  `k_abs < k_iters` guard (MX8:1574-1615). Chunk size 8, 4 or 2 was neutral on a tensorwise masked wgrad
  *(field, E3)*.
- **Whole loop with a run-time count**: one inline-asm region (`../gemm/mainloop.md` §3) takes the trip count in an
  SGPR; FP8's 4-wave wgrad runs the largest multiple of 6 K blocks and a 0–5 tail in the same asm block, a short group
  only the tail (FP8:2797-2798, 3434-3437). MX4 passes the raw 256-block count (MX4:1887).

In FlyDSL: `../flydsl/moe.md` § grouped_variable_k §2.

## 3. K tails: let the descriptor zero them, except where it cannot
- **Token-outer operands (tensorwise, bf16).** Fold `m_start · OUT` into the descriptor base and bound `num_records`
  to `max(M_g · OUT − tile_offset, 0)`: reads past the group return zero, no predicate (`_wgrad_rebase`,
  FP8:2072-2085, 3443-3451). The clamp at zero keeps an empty group legal (`grouped_group_mapping.md` §7–§8).
- **Token-inner operands (MX, `[OUT, M_total]`).** **Trap:** the record count bounds the whole row band, so a tile whose
  group length is not a multiple of the K block reads the next group's tokens. Pad each group to the K block (MX8:1481)
  or mask the last step to the group's end. Unguarded, a bf16 wgrad read 12.8–17.0 dB SNR wherever a length was not a
  multiple of the K block (equal groups of 1027 included) and ~130 dB where every length was, skewed or not; the guard
  cost no time *(field, E36)*. A gate therefore needs lengths that are not multiples of the kernel's K block
  (`grouped_correctness.md` §1).
- Over-reading past K is legal only when every added term is exactly zero: `../gemm/mainloop.md` §6.

## 4. MX: the lever is when the scales are loaded
- With independent accumulators the scaled MFMA issues at the unscaled rate (16x16x128 fp8 32.03 → 32.22 cycles, fp4
  16.28 → 16.47) *(field, E35)*.
- On one dependent chain the scaled 16x16x128 costs cycles (fp8 32.04 → 33.53, fp4 19.03 → 20.03), and fp4/fp6
  chains pay even unscaled (19.03 against 16.28); 32x32x64 shows no difference *(field, E35)*. Give a 16x16x128 on
  fp4 or fp6 independent accumulators to interleave.
- Chip-wide, scaled 16x16x128 fp4/fp6 loops took 2.8–3.5% longer, more than their cycles moved (a lower clock,
  inferred) *(field, E35)*: time it at your own loop.

In FlyDSL: `../flydsl/moe.md` § grouped_variable_k §4.

## 5. Dispatch order: variable-K tiles are not equivalent
With K varying per group, skew changes what each tile costs, not how many a group has. XCD mechanics:
`grouped_scheduling.md`.
- **Hardware round-robin plus a longest-first walk makes skew free**: on a bf16 Triton wgrad at 990 tiles per group a
  472:1 skew ran 4957.8 µs against 5051.9 µs balanced *(field, E37)*. Build that order first.
- **Keep the hardware round-robin (`bid % 8`, `num_xcd = 1`) under skew**; take L2 reuse from a `group_m`/`group_n`
  band inside a group (Turbo's candidates are all `num_xcd = 1`, FP8:4654-4656; its XCD-affine variant sizes the
  super-block to one group, FP8:3897-3902). **Trap:** contiguous XCD slicing hands whole groups to one XCD: under the
  472:1 skew `num_xcd` 2 / 4 / 8 took 1.54× / 2.79× / 4.33× the round-robin time at 990 tiles per group
  *(field, E6)*. A remap won only on balanced loads (0.861× at G=4, 2.25 rounds of 256 CUs; 2.2–3.0% for `num_xcd` 2
  and 4 at 123.75 rounds, where `num_xcd` 8 lost, 1.075×). Race remaps on every histogram the deployment sees, skewed
  ones included.
- **Group-major order is longest-first only if the histogram decreases with the group index**: choose the walk
  direction or rank groups on the device (`grouped_scheduling.md` §5). The wrong direction took 1.20–1.30× under skew,
  nothing when balanced *(field, E37)*.
- **Group-interleaved band order** helped under skew at `num_xcd = 1` and caused the skew collapse on top of a
  contiguous XCD remap (`grouped_scheduling.md` §3).
- **Do not copy NT dispatch defaults to the variable-K path** (`grouped_scheduling.md` §1): the NT default of eight
  contiguous XCD slices is the 4.33× loss above (4.28–4.69× at 144 tiles per group) *(field, E6)*; only the XCD remap
  was measured on this path.

## 6. Short contractions turn store-bound
- The output `[G, OUT_M, OUT_N]` is the same size whatever the tokens: an MXFP4 wgrad fell from 0.94 to 0.22 of a
  large-M reference at 159:1 skew *(field, E7)*.
- Switch blocking for short contractions and store C non-temporally (`_GMXFP4_WGRAD_CFG_SHORT`, MX4:1124): gate_up
  916 → 3969 TF/s at 159:1 skew *(field, E8)*.

## 7. Two K-loop bodies: choose by per-group M, not by M_total
- **Build the exact-trip body first** (unmasked chunks and one masked tail): on a Triton fp8 tensorwise grouped wgrad
  it was never slower than a masked chunked body *(field, E38)*. With a register-bound 256×256 tile the masked body
  took 1.343–1.365×; with 128×128 tiles no difference at any M_g, ragged groups included, except two small gains of
  the exact body. On that kernel neither M_total nor M_g needed a gate; gate on M_total / G only where two bodies are
  measured to cross over.
- A single whole-loop body with a run-time count and a fused tail (§2) removes the choice; FP8 keeps the masked kernel
  as a fallback for 64-bit traversal and failed builds.

## 8. Four waves beat eight on per-tensor fp8 with K varying per group
- On a 256×256 tile 4 waves issue one operand row read per 16×16 MFMA, 8 waves 1.5 (estimated); that matters most with
  both operands transpose-read, as in wgrad. Check LDS-read and bank-conflict counters on your kernel.
- The wave count does not carry over to NT *(field, E39)*: on a dense fp8 NT GEMM the 8-wave 256×256 kernel took
  2.913× the 4-wave time at M 256 (25 workgroups on 256 CUs) and won from M 2048 (0.724×); the arms differ in tile
  size and B path as well as in waves. Below one round of tiles its time is set by the K walk. Race both at your M,
  contraction and tile count.

## 9. Deep groups: deterministic split-K
- **Layout.** The piece at K=0 writes C; later pieces write scratch bands at C's pitch, so the store only swaps the
  descriptor base (FP8:3425-3433). A reduce kernel on the same stream folds the bands into C in ascending order, in
  fp32, no atomics: bit-reproducible (`kernel_grouped_tn_wgrad_reduce`, FP8:4450; launch FP8:4617).
- **Band store cache bits** *(field, E34)*, in a HIP microbenchmark with no GEMM in the writer: `nt` loses while C
  plus bands fit the 256 MiB MALL (default 0.81–0.91 of `nt`'s time) and wins above it (default 1.13–1.19×); `sc1`
  was never slower than default. Near 256 MiB, or beside a GEMM's own traffic, race them. Dense split-K:
  `../gemm/epilogue.md` §5.
- **Dense split-K forms worth racing**: reduce in the same launch by the last arrival on a per-tile counter
  (`../gemm/grid_pricing.md` §2); counters zeroed per call and 24-bit packed partials (`../gemm/small_m.md` §4); each
  XCD on a contiguous run of one split's tiles (`../gemm/schedule_and_locality.md` §2).
- **Scratch for CUDA graphs**: persistent per (shape, device), sized for the deepest geometry (FP8:3758-3775).
- **Every output format keeps the split**: tight C and fp32 need bands at C's pitch and dtype; 8 fp32 lanes exceed
  `buffer_store_dwordx4`, so FP8 halves the vector (FP8:3989).
- **Fold grid**: size it as tiles × workgroups per tile against 256 CUs, at least 4 per CU: 4 per tile took 1.339× the
  time of 8 at 32 tiles and the same from 256 tiles *(field, E31)*. Non-power-of-two piece counts break the chunk
  geometry.
- **A run-time divisor needs full coverage**: a reciprocal table must cover every slice count the policy can reach;
  assert it at compile time (`grouped_correctness.md` §9).

In FlyDSL: `../flydsl/moe.md` § grouped_variable_k §9.

## 10. beta = 1: accumulating into an existing output
- The read-back scales with the accumulator dtype (fp32 twice 16-bit). Keep it out of the main loop at one wave per
  SIMD (64 fp32 VGPRs, `grouped_tile_pricing.md` §1); pipeline it in the epilogue (`../gemm/epilogue.md` §7).
- **Race at the caller's beta when contractions are short**: the beta=0 time was 0.58–0.70 of beta=1's at K = 128 and
  0.80–0.98 at K = 8192 *(field, E40)*, and at 2880×2880, K = 512 that reordered tile configurations (128×128 led at
  beta=0, 64×128 at beta=1); at K ≥ 2048 both betas picked the same winner. FP8 ranks at the caller's beta and keeps
  its numeric gate at beta=0 (FP8:4934-4945; `grouped_host_autotune.md` §6).
- beta changes code paths beyond the epilogue: the empty-group zero pass exists only at beta=0 (§11).

## 11. Empty groups
- At beta=0 with the split active FP8 stops dispatching empty groups (FP8:4408) and zero-fills them flat in the reduce
  pass (`_zero_fill`, FP8:4558; FP8:4001). A separate zero-fill launch costs about max(4.5 µs, MiB × 0.135 µs)
  (estimated from *(field, E41)*): small write-only passes are launch-bound. Inside an existing pass only the bytes term
  applies.
- At beta=1 an empty group's output is left as it was, so FP8 keeps its tiles. BF16 runs its prologue only when
  `group_tokens > 0` and then stores the zero accumulators (BF16:256-275). Descriptor clamps:
  `grouped_group_mapping.md` §8.

## 12. Output layout
- **Pad free dims in the producer, to the tile.** A free dim 64 mod 128 leaves every other 1-byte row straddling two
  lines (`../gemm/datapath.md` §10) and the last tile ragged; padding in the quantizer and slicing the result is
  byte-correct. Where the pad makes every tile whole the unpadded kernel took 1.070× (2880 → 2944 at 128×128×128,
  store bounds compiled out, 4096 tokens per expert); where it does not (128×256×128) dropping a store bound lost
  (0.883–0.899) *(field, E29)*. Drop a bound only where the pad completes the last tile for your tile, and time both
  arms.
- **`trans_c` is a different store path** (BF16:350-369): benchmark the layout each caller requests.

## Verify
- The gate includes skewed, one-hot and empty-group distributions and a shape that forces the deepest split branch,
  against an fp32 reference, not only bitwise run-to-run.
- Dispatch order and `num_xcd` were judged on skewed cells as well as balanced ones.
- The MX last chunk is guarded.
- beta=1 was timed at the caller's accumulator dtype, read-back in the epilogue.
- A tight-C or fp32 output reaches the same split path as the default output.

In FlyDSL: `../flydsl/moe.md` § grouped_variable_k Verify.

## Related
`grouped_scheduling.md` · `grouped_tile_pricing.md` · `grouped_lowprec.md` · `grouped_host_autotune.md` ·
`grouped_correctness.md` · `grouped_measurement.md` · `../gemm/mainloop.md` · `../gemm/grid_pricing.md` ·
`../gemm/epilogue.md` · `../flydsl/debug-flydsl-kernel.md` · `../attention/gradients.md`

## Unverified records

Recorded once, no test case; measure before acting.

- §1. MXFP8 wgrad took 1.16–1.35× a dense wgrad of equal FLOPs with no memory stalls: MFMA idle at group boundaries
  (prologues, epilogues, pipeline restarts) *(field, E2)*.
- §4. Prefetching MXFP8 wgrad scales one step ahead of their MFMAs gained about 9%, together with an accumulator
  rework that alone gained nothing *(field, E4)*; scale loads must be few and wide (a whole-loop kernel with 16
  `buffer_load_ubyte` per phase: 811 against 479 µs for the chunked one) *(field, E5)*: pack four E8M0 per dword
  (`grouped_lowprec.md` §3).
- §6. The short/regular blocking crossover moves with the shape (about 85–120 tokens per output tile on two shapes
  *(field, E9)*, no crossover up to 640 at 64 tiles per group *(field, E33)*): measure it per deployed shape (MX4's
  fitted `_GMXFP4_WGRAD_SHORT_MG = 8192`, MX4:1152, 2083-2091).
- §8. The 4-wave whole loop won 28/28 wgrad points (+3–17%), short contractions included *(field, E13)*; flat or
  negative on it: more waves, smaller tiles, store-defer, wider epilogue stores, cross-tile overlap *(field, E15)*;
  paid: both B pools three deep, +2–4% *(field, E17)* (drain all deep pools, `../gemm/correctness.md` §4).
- §9. Under skew the deepest group, not wave quantization, sets the tail (`../gemm/grid_pricing.md` §2). A variant
  choosing the window and slice count at run time gained 7.57% on a six-cell score *(field, E18)*; re-measure the
  host path (`grouped_host_autotune.md` §2).
- §10. Ranking at beta=0 picked a 2.4% slower config for a beta=1 caller in 4 of 6 runs *(field, E27)*.
- §12. **Decouple C's pitch from the operands'** (`m_real` / `n_real` / `c_tight`, FP8:3851-3853): every C addressing
  site moves together (store pitch and bound, split band row, reduce offset, descriptors, host allocation, cache key);
  missing the band row gave relative error 1.42 *(field, E28)*. A fallback that writes only the padded pitch must refuse
  a tight C (FP8:4826-4828).

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. "Turbo" is Primus-Turbo, and `Turbo <rev>` the base, HEAD or frozen commit the record names. A line whose
only reference is a note gives the month of that note ("recorded by"); such notes rarely state N.

- E1 [2026-08, gfx950, FlyDSL ?, Turbo 527e62c7 (frozen build), N=3 baseline reads, skewed/balanced throughput ratio per op, the tuning run's in-process bench] forward and dgrad robust to skew (0.91–1.01); the frozen tensorwise fp8 wgrad ran a one-hot distribution at 0.327–0.330 (down) and 0.654–0.670 (gate_up) of its balanced throughput (gpt-oss-20b, G=32, M_total=131072, H=I=2880)
- E2 [2026-07, gfx950, FlyDSL ?, N=?, per-component times dense vs grouped at total_M=32768; rocprofv3 PMC] MXFP8 grouped wgrad 1.16–1.35× the time of the dense wgrad (+200–270 µs absolute); var-K vs dense NT wgrad at 4096×7168: MemStall ≈0, same occupancy (LDS 128 KB, one workgroup per CU), VGPR and LDS nearly equal, MFMA utilization 45.5% vs 61% (Turbo MXFP8 grouped GEMM, MoE training shapes, not named per cell; recorded by 2026-07-05)
- E3 [2026-07, gfx950, FlyDSL ?, N=?, ?] chunk size 8 → 4 → 2 on the masked chunked wgrad: all neutral (Turbo grouped fp8 tensorwise TN wgrad, masked body; shapes not named; recorded by 2026-07-05)
- E4 [2026-07, gfx950, FlyDSL ?, N=?, ?] MXFP8 variable-K wgrad with chunk-local SSA accumulators and per-step scale prefetch: 930/1047/530/307 → 851/936/478/274 µs (~9%); SSA accumulators alone 0, scale prefetch alone ≈ all of it (Turbo MXFP8 grouped wgrad, four shapes not named; recorded by 2026-07-05)
- E5 [2026-07, gfx950, FlyDSL ?, N=?, cache cleared] whole-loop (4-wave bare-asm) MXFP8 grouped wgrad with scales: 811 µs (another reading 817) against 479 µs for the chunked production kernel; without the 16 `buffer_load_ubyte` per phase 807 → 448 µs; scale VGPRs 16 → 2: 807 → 506 µs (B=8, M=4096, N×K=4096×4096; the whole-loop kernel was deleted on 2026-07-05 and never committed; recorded by 2026-07-05)
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] XCD remap `id → (id % nx)·(grid / nx) + id // nx` against the hardware round-robin (`num_xcd` 1), remap / round-robin time pooled over the GPUs' runs: 472:1 geometric skew, G=32, ~4084 mean tokens per group: `num_xcd` 2 1.536 (990 tiles per group), 1.717 / 1.751 (144 tiles, histogram decreasing / increasing); `num_xcd` 4 2.792, 2.922 / 2.828; `num_xcd` 8 4.328 (21482 against 4958 µs), 4.687 / 4.282; balanced, G=32, 4096 tokens per group, 990 tiles (123.75 rounds of 256 CUs): `num_xcd` 2 0.970, 4 0.978, 8 1.075; 144 tiles (18 rounds): 0.994, 1.002, 0.990; 512 tokens per group, 144 tiles: 0.984, 0.991, 0.976; G=4, 144 tiles (2.25 rounds): 0.986, 0.868, 0.861; control 0.999; every arm's output bitwise equal to round-robin's (Triton bf16 variable-K wgrad, one 128×128 tile per workgroup with the whole group's contraction in its loop, GROUP_M 2; outputs 2816×5760 and 1536×1536) check: checks/moe__grouped_variable_k__05_5_dispatch_order_variable_k_tiles_are_no/check_1.py
- E7 [2026-08, gfx950, FlyDSL ?, Turbo a8079ca7, N=3, median of 3 bench repeats, cache cleared, spread 0.8%; deploy/large-M throughput ratio interleaved in one process] MXFP4 grouped wgrad ratio balanced .94, canon (10×) .52, moderate (36×) .31, heavy (159×) .22 (gate_up); deploy TF/s ~3800 balanced to ~870 heavy while the reference held ~3800–4100; forward and dgrad .83–1.01 (gpt-oss-20b MXFP4 grouped GEMM, G=32, M_total=131072)
- E8 [2026-08, gfx950, FlyDSL ?, Turbo a8079ca7 base, N=3, bench repeats (per-cell TF/s from the run log)] short-contraction wgrad config (XCD de-interleave off, N band, `nt` C store) vs the baseline: gate_up heavy 915.8 → 3968.7 TF/s, moderate 1287.5 → 4001.5, canon 2133.0 → 3970.8; the large-M reference cell 4137.5 → 4363.2 (gpt-oss-20b MXFP4 grouped wgrad, G=32; 2026-08-11)
- E9 [2026-08, gfx950, FlyDSL ?, N=1, each per-group token count measured once per forced config (SHORT / SPAN / CFG)] G=32, 2048–32768 tokens per group: the SHORT → regular crossover at 24576–32768 for gate_up (276 tiles per group) and 12288–16384 for down (144 tiles per group); the upper ends are ≈119 and ≈114 tokens per tile (gpt-oss-20b MXFP4 grouped wgrad; recorded 2026-08-12)
- E13 [2026-07, gfx950, FlyDSL ?, N=?, direct-compile harness and probes, per-shape TF/s] 4-wave vs 8-wave over 28 points (per-group m 1024/2048/4096/8192 × 7 production shapes): wgrad 28/28 (+3–17%), short contractions (m_total/G ≤ 1536) included, dgrad 6/28 (up to +3%), forward NT 1/28 (Turbo grouped fp8 tensorwise; 2026-07-05)
- E15 [2026-07, gfx950, FlyDSL ?, N=?, ?] on the 4-wave tensorwise wgrad: store-defer ×2 neutral, ×3 −18.6%; plain `ds_read_b64` instead of `ds_read_b64_tr_b8` 0; epilogue write128 / tr16 −2 to −7.7%; cross-tile overlap −5%; epilogue double buffering −1 to −3.5%; swizzle × xcd × vmcnt on the worst shape <2% (Turbo grouped fp8 tensorwise TN wgrad, 4 waves; recorded by 2026-07-05)
- E17 [2026-07, gfx950, FlyDSL ?, N=?, same GPU, 7 shapes, 30000-iteration race check] both B pools three buffers deep against the production build with one: +2–4% at m2048 (Turbo grouped fp8 tensorwise 4-wave wgrad; 2026-07-04)
- E18 [2026-08, gfx950, FlyDSL ?, Turbo bc5e4fdf, N=3, raw scores of 3 repeats; in-process interleaved ratio wgrad / frozen forward, gm over 6 configs] runtime single-window split-K with a narrow reduce: +7.57% on the score over gate_up/down × balanced/moderate/heavy; same-day base 0.9113 → 0.9970 (gpt-oss tensorwise fp8 grouped wgrad, 4 local experts)
- E27 [2026-09, gfx950, FlyDSL ?, N=6, six race runs on the down G=24 case; every candidate timed at both betas (TF/s)] beta=0 winner vs beta=1 winner: down G=24 (1,4) vs (4,2); gate_up G=24 (1,4) vs (1,3); G=32 the same winner; on down the beta=0 race chose a config measured 2.4% slower in 4 of 6 runs, ranking at the caller's beta the best one 6 of 6; cold autotune roughly doubled (gpt-oss-20b tensorwise fp8 grouped wgrad, B=24)
- E28 [2026-08, gfx950, FlyDSL ?, N=4, relative error against the reference; determinism over 4 runs] tight-C wgrad with the split-K `band_row` still at `OUT_M`: rel 1.42, det 0/4 (gpt-oss-20b down projection, tensorwise fp8 grouped wgrad)
- E29 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] unpadded operands at the real pitch with bounds compiled against free dims padded 2880 → 2944, unpadded / padded time pooled over the GPUs' runs: 128×128×128 tile, 2880×2880, 4096 tokens per expert: padded C with no bounds 1.070 (712.4 against 665.7 µs), tight C (real pitch) with a store bound 1.042; 1024 tokens per expert 1.041, 1.022; 128×256×128 tile (on padded C the M bound dropped, the N bound kept): 2880×2880 at 4096 tokens 0.883, tight C 1.006; at 16384 tokens 0.899, 1.005; 2880×5760 at 4096 tokens 0.885, 1.004; an aligned 2816×2816 at 128×128×128 0.996, 0.997; control 1.000; every arm 55.6 dB against an fp32 reference of the same fp8 inputs (Triton tensorwise fp8 grouped wgrad, 4 experts, operands `[tokens, free]` with the free dim contiguous) check: checks/moe__grouped_variable_k__12_12_output_layout/check_1.py
- E31 [2026-11, gfx950 (MI355X), HIP microbenchmark (no FlyDSL kernel), N=3, paired CUDA-graph replay times of writer plus fold with the cache flushed before each call, run again on a second GPU] fold workgroups per 128×128 tile, 4 / 8 time pooled over the GPUs' runs, default band stores, 8 fp32 pieces per tile: 32 tiles (128 / 256 workgroups) 1.339, 128 tiles 1.052, 256 tiles 0.983, 512 tiles 0.999, 768 tiles 0.986, 1024 tiles 1.013 (the band-fold microbenchmark of E34) check: checks/moe__grouped_variable_k__09_9_deep_groups_deterministic_split_k/check_1.py
- E33 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=12 paired rounds per point; a point goes to one blocking when ≥ 10 of 12 ratios agree and the median is ≥ 0.5% from 1] Turbo ca1fdd67 MXFP4 grouped wgrad, G=32, equal groups, short-span over regular blocking: 2048×2048 (64 tiles per group) 0.961–0.981 at 5120–7168 tokens per group, the regular one ahead at no point up to 40960 (a tie there); 4096×7168 (448 tiles) 0.989 at 8192, then 1.013–1.039 from 12288 to 98304, ties at 32768 and 61440
- E34 [2026-11, gfx950 (MI355X), HIP microbenchmark (no GEMM), N=3, paired CUDA-graph replay times of writer plus fold with the cache flushed before each call, run again on a second GPU] a writer stores each 128×128 fp32 tile's C and 7 bands at C's pitch, all pieces of a tile on one XCD, a second kernel on the same stream folds them (4 workgroups per tile) on that XCD or the next; time ratios pooled over the GPUs' runs at C plus bands of 16 / 64 / 128 / 256 / 384 / 512 MiB (32–1024 tiles): default / `nt` 0.816, 0.807 (fold on the next XCD 0.806, pieces spread over XCDs 0.809), 0.876, 0.889 (0.906, 0.893), 1.127, 1.194; default / `sc1` 1.070, 1.033 (1.033, 1.040), 1.029, 1.012 (1.011, 1.010), 1.022, 1.010; pieces spread / on one XCD with default stores 1.002 at 64 MiB, 0.994 at 256; at 256 MiB default 81.8, `nt` 91.3, `sc1` 80.8 µs; control 1.000; every arm folds to the closed-form C exactly check: checks/moe__grouped_variable_k__09_9_deep_groups_deterministic_split_k/check_1.py
- E35 [2026-11, gfx950 (MI355X), HIP microbenchmark (no FlyDSL kernel), N=3, per-wave `s_memtime` cycles per MFMA at one wave per SIMD over 16 paired rounds, and paired CUDA-graph replay times of the launch with the cache flushed before each call, run again on a second GPU] 64 back-to-back MFMAs per loop trip, 12800 (16x16x128) or 6400 (32x32x64) per wave, `v_mfma_scale_f32_*_f8f6f4` against the unscaled encoding on the same operands, cycles unscaled → scaled: independent accumulators 16x16x128 fp8 32.03 → 32.22, fp6 16.28 → 16.47, fp4 16.28 → 16.47; 32x32x64 fp8 64.09 → 64.09, fp6 and fp4 32.09 → 32.59; one dependent chain 16x16x128 fp8 32.04 → 33.53, fp6 18.04 → 20.03, fp4 19.03 → 20.03; 32x32x64 fp8 64.07 → 64.07, fp6 and fp4 33.07 → 33.57; launch time scaled / unscaled pooled over the GPUs' runs, independent accumulators at 1 / 2 waves per SIMD: 16x16x128 fp4 1.035 / 1.034, fp6 1.031 / 1.028, fp8 1.013 / 1.019; 32x32x64 fp4 1.021 / 1.017, fp6 1.018 / 1.017, fp8 1.010 / 1.011; dependent chain 16x16x128 fp8 1.046, fp6 1.076, fp4 1.051, 32x32x64 1.008–1.019; controls 1.000 and 1.001 check: checks/moe__grouped_variable_k__04_4_mx_the_lever_is_when_the_scales_are_lo/check_1.py
- E36 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8, N=3, SNR against an fp32 reference over 2 calls per process with NaN-filled outputs, and paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] token-inner `[OUT, M_total]` operands, loads bounded by the row band only (no guard) / masked at run time to the group's end (guard) / groups zero-padded to the K block, SNR in dB: K block 64: balanced, lengths multiples of 64 (8192 tokens) 130.4 / 130.4 / 130.4; balanced, 1027 tokens per group 12.83 / 130.4 / 130.4; skewed, lengths multiples of 64 (8064 tokens) 129.8 / 129.8 / 129.8; skewed random lengths 16.51 / 129.1 / 129.1; one-hot with empty groups 16.98 / 119.5 / 119.5; half the tokens in one group 13.97 / 125.5 / 125.5; groups of 1088 tokens 130.1 / 130.1 / 130.1 at K block 64, 12.89 / 130 / 130 at K block 128; time no guard / guard pooled over the GPUs' runs 0.990 (balanced, lengths multiples of 64) and 0.990 (skewed random), controls 1.000 (Triton bf16 token-inner variable-K wgrad, fp32 accumulation, G=8, 1024×1024 output) check: checks/moe__grouped_variable_k__03_3_k_tails_let_the_descriptor_zero_them_e/check_1.py
- E37 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] group walk under the hardware round-robin, reverse / group-major time pooled over the GPUs' runs: 472:1 geometric skew decreasing with the group index 1.198 (990 tiles per group), 1.302 (144 tiles); increasing 0.769 (144 tiles); balanced 1.001 (990 tiles), 1.001 (144 tiles), 1.002 (G=4), 1.007 (512 tokens per group); group-major round-robin times on the first GPU, skewed against balanced at the same total tokens: 4957.8 against 5051.9 µs (990 tiles), 636.9 against 637.4 µs (144 tiles) (the Triton bf16 variable-K wgrad of E6, G=32 unless named) check: checks/moe__grouped_variable_k__05_5_dispatch_order_variable_k_tiles_are_no/check_1.py
- E38 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] masked chunked K body against an exact-trip body (unmasked chunks, one masked tail), masked / exact time pooled over the GPUs' runs: 128×128 tile, 8 warps, 2 stages, 2048×2048 per group, G=8: M_g 256 1.006, 512 1.015, 1024 1.014, 2048 1.010, 4096 1.009; ragged M_g 37–1000 (mean 512) 1.0197; 1024×1024 per group M_g 512 1.005, 4096 1.015; M_total 4096 at G = 2 / 32 (M_g 2048 / 128) 1.014 / 1.018; 4 warps, 3 stages: G=8 M_g 512 1.013, 4096 1.0200; G=2 M_g 2048 1.015; G=32 M_g 128 1.043; 256×256 tile, 8 warps: M_g 512 1.343 (218.7 against 162.9 µs), 4096 1.365 (1615 against 1184 µs); control 1.000; both bodies 55.6 dB against fp32 on the same fp8 inputs (Triton fp8 e4m3 tensorwise grouped wgrad, fp32 accumulation, bf16 output) check: checks/moe__grouped_variable_k__07_7_two_k_loop_bodies_choose_by_per_group_/check_1.py
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] 8-wave 256×256 tile with A and B in LDS (2 waves per EU, XCD swizzle 8) against the 4-wave 128×128 tile with B to registers, 8-wave / 4-wave time pooled over the GPUs' runs: M 256 2.913 (66.9 against 23.0 µs), 1024 1.338, 1536 0.957, 2048 0.724 (70.0 against 96.5 µs), 4096 0.854, 8192 0.904; 8-wave times 66.9 / 67.4 / 68.1 / 70.0 µs at M 256 / 1024 / 1536 / 2048; control 1.000; every arm ≥ 96 dB against the baseline (dense fp8 GEMM, per-token × per-channel scales, preshuffled B, N 6288, K 7168) check: checks/moe__grouped_variable_k__08_8_four_waves_beat_eight_on_per_tensor_fp/check_1.py
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=2, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] beta=1 reads a persistent fp32 accumulator in the epilogue; time ratios pooled over the GPUs' runs; beta=0 / beta=1 per tile (256×256, 256×128, 128×256, 128×128, 64×128): 2880×2880 K 128 0.696, 0.598, 0.585, 0.624, 0.659; K 512 0.769, 0.739, 0.718, 0.753, 0.819; K 2048 0.838, 0.904, 0.880, 0.901, 0.923; K 8192 0.860, 0.979, 0.964, 0.979, 0.971; 5760×2880 K 512 0.729, 0.749, 0.716, 0.756, 0.768; K 2048 0.793, 0.890, 0.865, 0.903, 0.902; K 8192 0.795, 0.969, 0.963, 0.979, 0.971; 128×128 / 64×128 at beta 0 / 1: 2880×2880 K 128 1.029 / 1.087, K 512 0.975 / 1.060, K 2048 0.940 / 0.964, K 8192 0.915 / 0.908; 5760×2880 K 512 0.953 / 0.967, K 2048 0.886 / 0.886, K 8192 0.669 / 0.664; 128×128 / 256×256 0.21–0.53 at every place; control 1.000; every arm > 40 dB against the baseline (Triton bf16 GEMM with one expert's wgrad output, K = the expert's tokens) check: checks/moe__grouped_variable_k__10_10_beta_1_accumulating_into_an_existing_/check_1.py
- E41 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] flat fp32 zero store in one launch (PyTorch's fill kernel), µs per MiB: 4.486 at 1 MiB, 1.225 at 4, 0.381 at 16, 0.172 at 64 (10.98 µs), 0.131 at 256, 0.135 at 1024; flat copy / zero store time pooled over the GPUs' runs: 1.012 at 1 MiB, 0.988 at 4, 1.261 at 16, 2.202 at 64, 2.698 at 256, 2.819 at 1024; control 1.000 check: checks/moe__grouped_variable_k__11_11_empty_groups/check_1.py
