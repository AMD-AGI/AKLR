---
title: "Grouped GEMM with K varying per group: run-time K loops, split-K over deep groups, beta=1 accumulation"
kind: topic
lever: grouped_variable_k
ops: [grouped_gemm]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["contraction over tokens", variable-k, skew, split-k, beta-accumulate]
flydsl: 0.3.2
basis: measured N=3 (§3-§5 and §7-§12, paired CUDA-graph replay times with the cache flushed, every check run again on a second GPU; E40 N=2); §1, §2, §6 and Unverified records rest on field records, each with its N under Evidence
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp8_kernel.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py
---

# Grouped GEMM with K varying per group

> A grouped GEMM whose contraction runs over each group's own rows: `out[g] = A_gᵀ · B_g`, where `A_g` and `B_g`
> are the rows `[offs[g], offs[g+1])` of `A [M_total, OUT_M]` and `B [M_total, OUT_N]` (the weight gradient of a
> grouped GEMM, wgrad, has this form). Every group has the same number of
> output tiles; the contraction length of a tile is its group's token count. This card covers what that changes:
> the loop, the K tail, MX scale timing, dispatch order, short and deep groups, split-K, beta=1 accumulation and
> the output layout. "FP8", "BF16", "MX8", "MX4" are Primus-Turbo's `grouped_gemm_{fp8,bf16,mxfp8,mxfp4}_kernel.py`
> under `primus_turbo/flydsl/grouped_gemm/` at main `ca1fdd67`. FlyDSL facts are v0.3.2.
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end. Use
> them for direction and order of magnitude, not as targets.

## Route here when
- A grouped GEMM whose K varies per group (a weight gradient) is the slowest of the grouped GEMMs run with it (the
  dgrad and wgrad of a backward, for instance), or the only one that degrades under token skew.
- You are writing a K loop whose trip count is a run-time per-group value.
- One deep group, many tiny groups or empty groups dominate a skewed launch.
- The output accumulates into an existing buffer (beta=1, as a gradient accumulation does), or its output layout
  differs from its operands'.

**Somewhere else if:** XCD order and longest-first across all layouts → `grouped_scheduling.md`; tile and
boundary bodies → `grouped_tile_pricing.md`; scale packing and quantization → `grouped_lowprec.md`;
race and cache mechanics → `grouped_host_autotune.md`; gates → `grouped_correctness.md`.

## 1. Why the gap sits where K varies per group
- M-split layouts (MoE expert GEMMs, forward, dgrad) parallelize over M: total M is fixed, so skew moves tile
  counts, not the cost of a tile. A per-group contraction (wgrad) is the one layout whose per-tile cost follows
  the token distribution. *(field, E1)* With forward and dgrad
  robust to skew (skewed/balanced 0.91–1.01), a tensorwise fp8 wgrad ran a
  one-hot distribution at 0.33 (down projection; 0.65–0.67 on gate_up) of its balanced speed.
- Layout. The token axis is the contraction axis, so the tensorwise/bf16 operands `[M_total, OUT]` are K-row on
  both sides and both go through transpose reads, which cost more LDS instructions per MAC than K-contiguous
  reads (`../gemm/datapath.md` §9). MX wgrad instead takes column-wise quantized operands
  `[OUT, M_total]`, because the E8M0 blocks run along the tokens; its loads are K-contiguous (MX8:1459-1460), at
  the price of §3.

## 2. A K loop with a run-time trip count
Two forms are in use.
- **Runtime chunk loop.** An outer loop over chunks with a run-time trip count, each chunk the unrolled
  distance-2, 4-buffer pipeline body. Keep CHUNK even so the cur/next buffers are back in their starting roles at
  every chunk boundary (MX8:1428 asserts it; BF16 uses CHUNK=4, BF16:277-343; FP8's masked kernel 8,
  FP8:2264-2300). The remainder either runs on zeros from the descriptor (§3) or, in MX8, as an unrolled tail whose
  steps sit under a wave-uniform `k_abs < k_iters` guard (MX8:1574-1615). *(field, E3)* Chunk sizes 8, 4 and 2 were
  all neutral on a tensorwise masked wgrad: rounding up to a chunk is not where skew costs.
- **Whole loop with a run-time count.** One inline-asm region (`../gemm/mainloop.md` §3) takes the
  trip count in an SGPR. FP8's 4-wave wgrad runs the largest multiple of 6 K blocks (one pass of its pool
  depths) and the 0–5 remainder as a tail fused into the same asm block; a group shorter than one pass runs only
  the tail (`nval_can_be_zero`, FP8:2797-2798, 3434-3437). MX4 passes the raw 256-block count (MX4:1887).

In FlyDSL: `../flydsl/moe.md` § grouped_variable_k §2.

## 3. K tails: let the descriptor zero them, except where it cannot
- **Token-outer operands (tensorwise, bf16).** Fold `m_start · OUT` into the 64-bit descriptor base and bound
  `num_records` to `max(M_g · OUT − tile_offset, 0)`: reads past the group's last row return zero, so the last
  chunk or tail needs no predicate (`_wgrad_rebase`, FP8:2072-2085; FP8:3443-3451). The clamp at zero is what
  keeps an empty group legal (`grouped_group_mapping.md` §7–§8).
- **Token-inner operands (MX, `[OUT, M_total]`).** A record count bounds the whole row band, not one group's token
  range, so a tile whose group length is not a multiple of the kernel's K block reads the next group's real
  tokens and accumulates them. Pad each group with zeros to the K block (128 tokens in MX8, MX8:1481) or mask the
  last step at run time to the group's end (`k_abs < k_iters`). What exposes a missing guard is the group length
  modulo the kernel's own K block, not skew *(field, E36)*: on a bf16 Triton token-inner wgrad (G=8, 1024×1024
  output, 8064–8704 tokens), the unguarded kernel read 12.8–17.0 dB SNR against an fp32 reference wherever a group
  length was not a multiple of the K block, equal groups of 1027 tokens included, and 129.8–130.4 dB wherever
  every length was, skewed lengths that are multiples of 64 included. Groups of 1088 tokens passed at a 64-token K
  block (130.1 dB) and failed at a 128-token one (12.9 dB). The guard and the padding both read 119.5–130.4 dB at
  every place, and the guard cost no time (no difference at a balanced and a skewed 8192-token launch). A gate
  therefore needs group lengths that are not multiples of the kernel's K block, balanced or skewed
  (`grouped_correctness.md` §1).
- Over-reading past K is legal only when every term it adds is exactly zero: `../gemm/mainloop.md` §6.

## 4. MX: the lever is when the scales are loaded
- The scaled MFMA issues at the unscaled rate when its accumulators are independent *(field, E35)*. In a HIP
  microbenchmark of MFMA-only loops (cycles per MFMA by `s_memtime`, one wave per SIMD),
  `v_mfma_scale_f32_16x16x128_f8f6f4` and `_32x32x64_f8f6f4` against the unscaled encoding on the same operands
  showed no difference: 16x16x128 fp8 32.03 → 32.22 cycles, fp4 and fp6 16.28 → 16.47; 32x32x64 fp8
  64.09 → 64.09, fp4 and fp6 32.09 → 32.59.
- On one dependent accumulator chain the scaled 16x16x128 costs cycles: fp8 32.04 → 33.53, fp6 18.04 → 20.03,
  fp4 19.03 → 20.03 *(field, E35)*. At 32x32x64 there is no difference (fp8 64.07 → 64.07, fp4 and fp6
  33.07 → 33.57). The chain costs fp4 and fp6 even unscaled: 19.03 and 18.04 cycles per 16x16x128 against 16.28
  independent, 33.07 against 32.09 at 32x32x64, while fp8 pays nothing (32.04 against 32.03). Give a 16x16x128
  on fp4 or fp6 independent accumulators to interleave.
- Unscaled fp4 and fp6 issue at twice the fp8 rate at both shapes: 16.28 against 32.03 cycles per 16x16x128,
  32.09 against 64.09 per 32x32x64 *(field, E35)*.
- Launch time grows more than the cycles: a chip-wide 16x16x128 fp4 or fp6 loop with independent accumulators took
  2.8–3.5% longer scaled, at one and two waves per SIMD, while its cycles per MFMA moved 0.9–1.2%, so the rest is
  a lower clock (inferred, not read) *(field, E35)*; 32x32x64 fp4 at one wave per SIMD took 2.1% longer. Gains
  this small can differ by GPU; time them at your own loop before relying on them. fp8 launches, and every other
  32x32x64 launch, showed no difference.

In FlyDSL: `../flydsl/moe.md` § grouped_variable_k §4.

## 5. Dispatch order: variable-K tiles are not equivalent
In NT every tile of a launch costs the same and skew changes how many tiles a group has. With K varying per group
every group has the same tiles and skew changes what each costs. The mechanics of XCD orders are in
`grouped_scheduling.md`; what follows is specific to K varying per group.
- **Hardware round-robin plus a longest-first walk makes skew free.** On a bf16 Triton variable-K wgrad (one
  128×128 tile per workgroup, G=32, same total tokens) a 472:1 geometric skew ran 4957.8 µs against 5051.9 µs
  balanced at 990 tiles per group, and 636.9 against 637.4 µs at 144 tiles per group *(field, E37)*. Build that
  order first; the bullets below say what breaks it.
- **Never slice the tile list contiguously across XCDs when the histogram can be skewed.** Slicing hands whole
  groups to one XCD. On that kernel, under the 472:1 skew, eight contiguous slices (`num_xcd = 8`) took 4.33× the
  round-robin time at 990 tiles per group and 4.28–4.69× at 144 (histogram increasing or decreasing)
  *(field, E6)*. On balanced loads the sign follows the dispatch rounds, G · tiles per group / 256 CUs: 1.075× at
  123.75 rounds (990 tiles, G=32), no difference at 18 rounds (144 tiles, G=32, 4096 tokens per group), 0.976× at
  18 rounds with 512 tokens per group (a 2.4% gain, small enough to differ by GPU: time it at your own shape),
  0.861× at G=4 (2.25 rounds), where the L2 locality of a slice pays.
- **Keep the hardware round-robin (`bid % 8`, `num_xcd = 1`) on the variable-K path**, which spreads every group
  evenly over the XCDs, and take L2 reuse from a `group_m`/`group_n` band inside a group. Turbo's tensorwise
  candidates are all `num_xcd = 1` ("xcd=1 keeps group-major LPT order", FP8:4654-4656); its XCD-affine variant
  keeps the hardware split and sizes the super-block to one group "so every XCD holds the same fraction of every
  group's K" (FP8:3897-3902). Every coarser remap puts the skew on fewer XCDs, and its loss grows with its
  coarseness *(field, E6)*: under the 472:1 skew `num_xcd` 2 / 4 / 8 took 1.54× / 2.79× / 4.33× the round-robin
  time at 990 tiles per group and 1.72–1.75× / 2.83–2.92× / 4.28–4.69× at 144. A remap won only on balanced loads:
  at G=4 (2.25 rounds) `num_xcd` 4 and 8 took 0.868× and 0.861× (`num_xcd` 2: no difference); at 990 tiles per
  group `num_xcd` 2 and 4 took 0.970× and 0.978×, gains of 3.0% and 2.2% that can differ by GPU and are to be
  timed at your own shape; at 144 tiles per group nothing beyond 2.4%. Choose a remap only after timing every
  histogram the deployment sees, skewed ones included: a race on balanced inputs alone picks the wrong arm.
- **Group-major order is longest-first only if the token histogram decreases with the group index.** Choose the
  walk direction or rank the groups on the device from the group table (`grouped_scheduling.md` §5), so the
  deepest groups start first. On the same kernel under the 472:1 skew, walking the wrong way took 1.20× the time
  at 990 tiles per group and 1.30× at 144, with the histogram decreasing or increasing; on balanced loads the
  direction made no difference *(field, E37)*.
- **Group-interleaved band order** (band b of every group, then band b+1) is a different mechanism from the XCD
  band-cyclic remap. It helped under skew at the hardware XCD order (`num_xcd = 1`) and caused the skew collapse
  on top of a contiguous XCD remap (`grouped_scheduling.md` §3).
- **Do not copy NT dispatch parameters or defaults to the variable-K path** (`grouped_scheduling.md` §1). Each path
  gets its own candidates, raced on skewed histograms of its own. The NT default of eight contiguous XCD slices
  took 4.28–4.69× the round-robin time on the variable-K wgrad under the 472:1 skew and 1.075× on a balanced G=32
  load at 990 tiles per group; it won only on a balanced G=4 launch of 2.25 rounds (0.861×) *(field, E6)*. Only
  the XCD remap was varied; other NT constants were not measured on this path.

## 6. Short contractions turn store-bound
- The output `[G, OUT_M, OUT_N]` has a size set by G alone: an 8-token group writes as many bytes as an
  8192-token one. *(field, E7)* MXFP4 wgrad, G=32, constant total tokens: from balanced to a 159:1 skew, the ratio to a
  large-M reference fell from 0.94 to 0.22 (~3800 → ~870 TF/s); forward and dgrad were immune.
- Switch blocking for short contractions and store C non-temporally (`_GMXFP4_WGRAD_CFG_SHORT`, MX4:1124).
  *(field, E8)* gate_up at 159:1 skew 916 → 3969 TF/s, at 36:1 1288 → 4002, at 10:1 2133 → 3971; the reference cell
  rose too.

## 7. Two K-loop bodies: choose by per-group M, not by M_total
- **Build the exact-trip body first.** On a Triton fp8 tensorwise grouped wgrad (G 2–32, M_g 128–4096,
  2048×2048 or 1024×1024 per group), an exact-trip body (unmasked chunks and one masked tail) was never slower
  than a masked chunked body *(field, E38)*. With a register-bound 256×256 tile in 8 warps the masked body took
  1.343× the exact time at M_g = 512 (218.7 against 162.9 µs) and 1.365× at M_g = 4096: per-chunk masks cost
  registers, and the cost follows register pressure, not M_g. With 128×128 tiles the two showed no difference at
  any M_g, ragged groups (M_g 37–1000, mean 512) included, except two gains of the exact body with 4 warps and 3
  stages, 4.3% at G=32, M_g = 128 and 2.0% at G=8, M_g = 4096, small enough to differ by GPU: time them at your own
  shape. At M_total 4096 the result did not change with G (2, 8, 32), so on that kernel neither M_total nor M_g
  needs a gate; a gate on M_total / G pays only where two bodies are measured to cross over in M_g.
- A single whole-loop body with a run-time count and a fused tail (§2) removes the choice; FP8 uses one 4-wave body
  for every length and keeps the masked kernel as the fallback for 64-bit traversal and for a
  candidate that fails to build.

## 8. Four waves beat eight on per-tensor fp8 with K varying per group
- Reads per MFMA, worked out (estimated, not measured): on a 256×256 tile, 4 waves hold a 128×128 block each and
  issue one operand row read per 16×16 MFMA, 8 waves hold 128×64 and issue 1.5, about a third more. That matters
  most when both operands are transpose-read, as in wgrad; that LDS read-port contention is what decides the
  wave count there was not measured. Check it with LDS-read and bank-conflict counters on your kernel.
- The wave count does not carry over to an NT layout *(field, E39)*. On a dense fp8 NT GEMM (per-token ×
  per-channel scales, preshuffled B, N 6288, K 7168), an 8-wave 256×256 kernel with A and B in LDS against a
  4-wave 128×128 kernel feeding B to registers took 2.913× the 4-wave time at M 256 (25 against 100 workgroups on
  256 CUs) and 1.338× at M 1024 (100 against 400), then 0.957× at M 1536 (a 4.3% gain, small enough to differ by
  GPU: time it at your own shape), 0.724× at M 2048, 0.854× at 4096 and 0.904× at 8192. The 8-wave kernel ran
  66.9–70.0 µs from M 256 to 2048 (25 to 200 workgroups): below one round of tiles its time is set by the K walk,
  not by M. The two arms differ in tile size and B path as well as in waves, so race both at your own M,
  contraction length and tile count against 256 CUs.

## 9. Deep groups: deterministic split-K
- **Layout.** The piece that starts at K=0 writes C; every later piece writes a scratch band at C's pitch, so the
  store only swaps the descriptor base (FP8:3425-3433). Swapping only the base keeps C's cache bits on the band.
  What the band's own bits do, with a second kernel folding the bands as here, in a HIP microbenchmark with no GEMM
  in the writer (8 fp32 pieces per 128×128 tile, writer plus fold time) *(field, E34)*: `nt` band stores lose
  while C plus bands fit in the 256 MiB MALL (default stores took 0.81–0.91 of the `nt` time from 16 to 256 MiB)
  and win above it (default took 1.13× the `nt` time at 384 MiB, 1.19× at 512). Compare C plus bands against
  256 MiB; near it, or with a GEMM's own traffic beside the stores, race `nt` against default. `sc1` band stores
  were not slower than default at any size from 16 to 512 MiB: default took 1.07× the `sc1` time at 16 MiB,
  1.029–1.040× at 64 and 128 MiB and 1.022× at 384 MiB (gains this small can differ by GPU: time them at your own
  shape), with no difference at 256 and 512 MiB. Folding on the writer's XCD or the next one, and spreading a
  tile's pieces over XCDs, changed neither result, and spreading made no difference by itself. The dense split-K
  case is in `../gemm/epilogue.md` §5. A reduce kernel launched by the same host launcher, on
  the same stream, folds the bands into C in ascending chunk order, in fp32, with no atomics: bit-reproducible
  (`kernel_grouped_tn_wgrad_reduce`, FP8:4450; launch FP8:4617). Its grid is the compile-time tile space, and a
  launch that cut nothing exits at once.
- **Dense split-K forms worth racing here:** the reduce in the same launch, done by the last split to arrive on a
  per-tile counter, never by a workgroup that waits for another (`../gemm/grid_pricing.md` §2); counters
  in per-call scratch, zeroed before the GEMM launch, and fp32 partials packed to 24 bits
  (`../gemm/small_m.md` §4); and each XCD on a contiguous run of one split's tiles
  (`../gemm/schedule_and_locality.md` §2).
- **Scratch for CUDA graphs.** Keep it persistent per (shape, device) and size it for the deepest geometry any
  candidate can pick, so replay sees fixed addresses (`_wgrad_split_ws`, FP8:3758-3775).
- **Every output format keeps the split.** Tight C and an fp32 accumulator need bands at C's pitch and dtype and a
  reduce vector the store can issue: 8 fp32 lanes are 256 bits, beyond `buffer_store_dwordx4`, so FP8 halves the
  vector for fp32 (FP8:3989).
- **Granularity.** Piece counts that are not powers of two break the power-of-two chunk geometry. The number of
  fold workgroups per tile matters only while the fold grid does not fill the device *(field, E31)*: in the same
  microbenchmark, 4 workgroups per tile took 1.339× the time of 8 at 32 tiles (128 against 256 workgroups on
  256 CUs) and 1.052× at 128 tiles (512 against 1024), and the two showed no difference from 256 to 1024 tiles
  (1024 or more workgroups at 4 per tile). Size the fold grid as tiles × workgroups per tile against 256 CUs, at
  least 4 per CU, rather than fixing the count per tile.
- **A run-time divisor needs full coverage.** When the slice count is chosen at run time and the division uses a
  precomputed reciprocal table, the table must cover every S the policy can reach, and its exactness check must use
  the true dividend range. Assert the coverage at compile time; the gate that catches a gap is in
  `grouped_correctness.md` §9.

In FlyDSL: `../flydsl/moe.md` § grouped_variable_k §9.

## 10. beta = 1: accumulating into an existing output
- **The read-back is a physical cost and scales with the accumulator dtype.** An fp32 accumulator is read at twice
  the bytes of a 16-bit one.
- **Keep the read-back out of the main loop at one wave per SIMD:** one quadrant's read-back would hold 64 fp32
  VGPRs across the loop, at the register wall (`grouped_tile_pricing.md` §1). Pipeline it in the epilogue
  (`../gemm/epilogue.md` §7).
- **Ranking: race at the caller's beta where the read-back is a large share of the time.** On a Triton bf16 GEMM
  with one expert's wgrad output (2880×2880 and 5760×2880, K 128–8192, five tile configurations), reading an fp32
  accumulator back in the epilogue made the beta=0 time 0.58–0.70 of the beta=1 time at K = 128, 0.72–0.82 at
  K = 512, 0.79–0.92 at K = 2048 and 0.80–0.98 at K = 8192 *(field, E40)*. Where that share is large it reorders
  tile configurations: at 2880×2880, K = 512, the 128×128 tile was 2.5% ahead of 64×128 at beta=0 (a gap small
  enough to differ by GPU) and 64×128 was ahead at beta=1 (128×128 took 1.060× its time). At K = 128 64×128 led at
  both betas (1.029× and 1.087×); at K ≥ 2048, and at 5760×2880 for every K from 512, 128×128 won at both. The
  256×256 tile (144 tiles on 256 CUs at 2880×2880, against 529 for 128×128) lost at every place: 128×128 took
  0.21–0.53 of its time. If the caller runs beta=1 with short contractions (K per group ≤ 512 here), race at the
  caller's beta, or re-time the top beta=0 candidates at beta=1; at K ≥ 2048 a beta=0 race picked the same winner
  at every place measured. Ranking per beta lets a beta=0 caller and a beta=1 caller run different
  configurations of one shape; which a race uses is the owner's choice. FP8 ranks at the caller's beta and keeps
  its numeric gate at beta=0 (FP8:4934-4945); race mechanics are in `grouped_host_autotune.md` §6.
- beta can change code paths beyond the epilogue: the empty-group zero pass exists only at beta=0 (§11).

## 11. Empty groups
- With the split active at beta=0, FP8 stops dispatching empty groups (FP8:4408) and zero-fills them flat in the
  reduce pass (`_zero_fill`, FP8:4558; `_ZERO = _SPLIT and not beta_is_one`, FP8:4001). As a GEMM tile body the
  zero store has no MFMA to hide under. A flat fp32 zero store in one launch (PyTorch's fill kernel) wrote
  0.131 µs/MiB at 256 MiB and 0.135 at 1 GiB; below that a fixed time of about 4.5 µs per launch sets it: 4.49 µs/MiB
  at 1 MiB, 1.23 at 4, 0.381 at 16, 0.172 at 64 (11.0 µs) *(field, E41)*. A flat copy of the same size showed no
  difference from the zero store at 1 and 4 MiB and took 1.26× its time at 16 MiB, 2.20× at 64 and 2.82× at 1 GiB:
  a small write-only pass is launch-bound, not bandwidth-bound. Budget a zero fill that runs as its own launch at
  about max(4.5 µs, MiB × 0.135 µs) (estimated from these points); inside an existing pass only the bytes term
  applies.
- At beta=1 an empty group's output is left as it was, so FP8 keeps its tiles in the GEMM. Descriptor clamps for
  empty groups: `grouped_group_mapping.md` §8; gates: `grouped_correctness.md`.

## 12. Output layout
- **Pad free dims in the producer, and pad to the tile.** A free dim that is 64 mod 128 elements leaves every other
  1-byte operand row straddling two 128 B lines (`../gemm/datapath.md` §10) and the last output tile ragged.
  Padding that dim in the quantizer and slicing the result is byte-correct for any pad value, since the pad lands
  in sliced-off output columns. What it gains depends on the tile *(field, E29)*: on a Triton tensorwise fp8 grouped
  wgrad (4 experts, free dims 2880 padded to 2944), at a 128×128×128 tile, where 2944 makes every tile whole, the
  unpadded kernel took 1.070× the time of the padded one with the store bounds compiled out at 4096 tokens per
  expert (712.4 against 665.7 µs) and 1.041× at 1024; with padded operands and C at its real 2880 pitch under a
  store bound, 1.042× and 1.022×. Except the first, these are gains of 2–5% that can differ by GPU: time them at
  your own shape. At a 128×256×128 tile, where 2944 is still 11.5 N tiles, padded operands with the real C pitch
  showed no difference (2880×2880 and 2880×5760, 4096 and 16384 tokens), while padded C with the M bound dropped
  but the N bound kept lost: the unpadded kernel took 0.883–0.899 of its time.
  An already aligned dim (2816) showed no difference in any arm. Drop a store bound only where the pad makes the
  last tile whole for the tile you run, and time the padded and unpadded arms there.
- **`trans_c` is a different store path.** A bf16 grouped wgrad writing `[G, N, K]` goes through the
  transposed store (BF16:350-369) instead of `[G, K, N]`. Benchmark the layout
  each caller requests.

## Verify
- The gate includes skewed, one-hot and empty-group distributions and a large-M shape that forces the deepest
  split branch, compared with an fp32 reference, not only bitwise run-to-run.
- Dispatch order and `num_xcd` were judged on skewed cells as well as balanced ones.
- The MX last chunk is guarded.
- beta=1 was timed at the accumulator dtype the caller uses, with the read-back in the epilogue.
- A tight-C or fp32 output reaches the same split path as the default output.

In FlyDSL: `../flydsl/moe.md` § grouped_variable_k Verify.

## Related
`grouped_scheduling.md` · `grouped_tile_pricing.md` · `grouped_lowprec.md` ·
`grouped_host_autotune.md` · `grouped_correctness.md` · `grouped_measurement.md` ·
`../gemm/mainloop.md` · `../gemm/grid_pricing.md` · `../gemm/epilogue.md` ·
`../flydsl/debug-flydsl-kernel.md` · `../attention/gradients.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §1. *(field, E2)* On MXFP8 at 32768 total tokens, wgrad took 1.16–1.35× the time of the dense wgrad with the same
  FLOPs (+200–270 µs), the largest structural gap of the backward. Memory stalls were ≈0, occupancy, VGPR and LDS
  were the same (one workgroup per CU at 128 KB LDS); wall-averaged MFMA utilization was 45.5% against 61%. The gap
  is MFMA idle time at group boundaries (per-group prologue and epilogue, pipeline restarts), not bandwidth.
- §4. *(field, E4)* MXFP8 variable-K wgrad loaded the A/B scales in the same step as the MFMAs that use them, which
  put the scale `ds_read` latency on the MFMA path. A change that prefetched them one step ahead, as the dense NT
  kernel does, took four shapes from 930/1047/530/307 to 851/936/478/274 µs (about 9%). The change also reworked
  how the accumulators are held, which alone gained nothing; the prefetch gave about all of it
  (`_wgrad_ssa_chunk`, MX8:166).
- §4. Scale loads must be few and wide. *(field, E5)* A whole-loop MXFP8 wgrad that fetched scales with 16
  `buffer_load_ubyte` per phase into 16 scattered VGPRs ran 811 µs against 479 µs for the chunked kernel. From an
  807 µs reading, removing those loads alone gave 448 µs; cutting the scale registers from 16 to 2 gave 506 µs.
  Pack four E8M0 per dword, per group: `grouped_lowprec.md` §3.
- §6. **The crossover moves with the shape, not in proportion to tiles per group.** *(field, E9)* Sweeping
  2048–32768 tokens per group at G=32, the short/regular crossover was 24576–32768 for a 276-tile-per-group shape
  and 12288–16384 for a 144-tile one: about 85–120 tokens per output tile in both (one reading per point; the sweep
  brackets the crossover). *(field, E33)* At 64 tiles per group the short blocking still won at 80–112 tokens per
  tile and did not lose up to 640; at 448 it lost 1.3–3.9% from 27 on. Measure the crossover on each deployed shape
  (MX4 uses a fitted `_GMXFP4_WGRAD_SHORT_MG = 8192`, MX4:1152, selector MX4:2083-2091).
- §6. **The skew tax that remains.** With split-K active, one expert holding nearly all the tokens can still cost
  the main kernel more than a balanced load: 31 near-empty groups each compute a full output, and eight pieces
  cannot spread the deep group over 256 CUs.
- §7. *(field, E11)* Tensorwise wgrad with a masked chunked body and an exact-trip body (2-stage prefetch, runs
  exactly `M_g`): at `M_g = 512` the exact body was 60% faster (856 → 1369 TF/s); it won by 3–20% at
  `M_g ≤ 1024`, the two were within ±4% between 1024 and 2048, and masked won by 5–15% at `M_g ≥ 2048`.
- §7. Gate on `M_total / G`. *(field, E12)* A gate on `M_total` sent G=8, `M_g`=512 (`M_total` 4096) to the
  masked body, where the exact body was 13% faster.
- §8. *(field, E13)* Tensorwise fp8 grouped, 28 points (4 token counts × 7 shapes): the 4-wave whole loop (256
  threads, one wave per SIMD, 256×256 tile, AGPR accumulators) won 28/28 on wgrad (+3–17%), 6/28 on dgrad and 1/28
  on the forward NT. Its wgrad wins include short contractions: keep them in the 4-wave race.
- §8. Flat or negative on that 4-wave kernel *(field, E15)*: more waves per SIMD, smaller tiles, store-defer
  (−18.6% once it cost LDS), plain `ds_read_b64` instead of transpose reads (0), wider epilogue stores (−2 to
  −7.7%), cross-tile overlap (−5%), epilogue double buffering (−1 to −3.5%), swizzle × XCD × `vmcnt` sweeps (<2%).
  Persistent against one tile per workgroup: `grouped_scheduling.md` §6.
- §8. What paid on it *(field, E17)*: both B pools three buffers deep instead of only one of them, +2–4%. The
  partial drain must count the in-flight fills of every deep pool (`../gemm/correctness.md` §4). Also the wave
  bank swizzle (`../gemm/datapath.md` §2) and the lgkm-side partial drain
  (`../gemm/schedule_and_locality.md` §4).
- §9. Under skew one group's contraction outlasts the rest and the launch ends with one window running while the
  other CUs idle. The device is full, so the dense wave-quantization gate (`../gemm/grid_pricing.md` §2) never
  fires; the trigger is the deepest group. Determinism by fixed-order reduce is the same idea as the in-launch
  split-K reduce of `../gemm/grid_pricing.md` §2 and of `../attention/gradients.md` §1.
- §9. **Decide on the device, from `group_offs`.** FP8 fixes the piece count from the static shape (tiles per
  group against CUs; `_wgrad_split_geom`, FP8:3688-3704) and cuts a group only if its own contraction clears a bar
  (`_wgrad_is_cut`, FP8:3747). A variant chose one window and its slice count S at run time. *(field, E18)* That
  variant gained 7.57% on a six-cell score (two projections × balanced, moderate and heavy skew) of a tensorwise
  wgrad; a dispatch layer like the one it added costs host time, so re-measure the host path
  (`grouped_host_autotune.md` §2).
- §10. *(field, E27)* Timing every candidate at both betas on Turbo's tensorwise fp8 wgrad (two projections ×
  G = 24 and G = 32), the beta=0 winner differed from the beta=1 winner in two of four cases, both at G = 24. A
  race at beta=0 picked a config 2.4% slower in 4 of 6 runs on one case; ranking at the caller's beta picked the
  better one 6 of 6, at one extra compile per surviving candidate (cold autotune about doubled).
- §11. Store zeros and skip the fetch pipeline. BF16 runs its prologue only when `group_tokens > 0` and then stores
  the zero accumulators (BF16:256-275); in MX8 a zero step count leaves the loop empty and the epilogue stores
  zeros. Turbo's note puts the zero-store burst of a GEMM tile body at ~0.27 µs/MB (FP8:3996-4000).
- §12. **Decouple C's pitch from the operands'.** Operands stay padded for the fill addressing; C gets the real
  extents (FP8's `m_real` / `n_real` / `c_tight`, FP8:3851-3853). Every C addressing site moves together: the
  store's row pitch, its row bound `(g + 1) · C_M`, the split band row, the reduce's element offset and column
  predicate, the C and scratch descriptors, the host allocation of output and scratch, and the cache key. A
  fallback that can only write the padded pitch must refuse a tight C (FP8:4826-4828). *(field, E28)* Missing one
  site, the split band row, gave a relative error of 1.42 and non-reproducible output.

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
- E11 [2026-07, gfx950, FlyDSL ?, N=?, ?] masked chunked body vs exact-trip body (2-stage prefetch): M_g=512 856 → 1369 TF/s (+60%); exact body +3–20% at M_g ≤ 1024, ±4% between 1024 and 2048, masked +5–15% at M_g ≥ 2048 (Turbo grouped fp8 tensorwise wgrad; shapes not named; recorded by 2026-07-05)
- E12 [2026-07, gfx950, FlyDSL ?, N=?, ?] the old gate `m_total <= 2048` sent G=8, M_g=512, m_total=4096 to the masked body; the exact-trip body measured +13% there (Turbo grouped fp8 tensorwise wgrad; recorded by 2026-07-05)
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
