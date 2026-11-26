---
title: "Grouped GEMM — MoE expert GEMMs over sorted token ids: sorted-token mapping, persistence, cache policy, stage 2"
kind: topic
lever: grouped_sorted_tokens
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, int8, int4, mxfp4]
regimes: [sorted-token-ids, "few tokens per expert", "many tokens per expert", skew]
flydsl: 0.3.2
basis: measured N=3 (kernel time of CUDA-graph replays with the cache flushed, every check run again on a second GPU) for the §3 and §7 lines whose evidence names a check; the other measured lines are field runs
sources:
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_sorting_kernel.py:3-21
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_sorting_kernel.py:43
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_gemm_2stage/gemm1.py:62-72
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_gemm_2stage/gemm1.py:394-423
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_gemm_2stage/gemm1.py:518-535
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_gemm_2stage/gemm2.py:384
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_gemm_2stage/gemm2.py:434-443
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_gemm_2stage/gemm2.py:595-619
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_gemm_2stage/moe_reduce.py:164-203
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/__init__.py:4-17
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/gemm1.py:59-67
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/gemm1.py:120-122
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/gemm1.py:748-774
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/gemm2.py:105
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/gemm2.py:230-289
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/gemm2.py:315-319
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/host.py:110
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/host.py:125-138
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_2stage_a16wmix/gemm2.py:34-41
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_2stage_a16wmix/gemm2.py:495-505
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_2stage_a16wmix/gemm2.py:630-641
  - cases/fused_moe_interleave_swiglu.md
  - cases/fused_moe_interleave_swiglu_hidden7168.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_shuffled_16x16_few_tokens.md
---

# MoE expert GEMMs over sorted token ids

> The one card on MoE expert GEMMs whose rows are gathered by sorted token ids, at any token count: tokens are
> sorted by expert into blocks of tile-M rows, and each
> workgroup runs one (M-block, N-block) of one expert — stage 1 is gate + up with the activation, stage 2 the down
> projection with the routing weights. FlyDSL facts are for v0.3.2 (`kernels/moe/`);
> the copies the baseline aiter ships differ in places (`../flydsl/moe.md`
> § grouped_sorted_tokens §1). "BM" in FlyDSL's code is tile-M.
> Numbers marked `*(field, E<n>)*` are measured values from MoE kernels of this family, except where a sentence
> names another kernel: a4w4 at 8–128 tokens in the GLM-5.2 runs (E7–E12, E15, E18), 8-bit activations × MXFP4 in
> the comm-fused stage 2 (E13–E14) and in the Kimi-K3 MoEs at 8–16384 tokens (E19–E20, E22–E41). Their conditions
> are listed under Evidence at the end. Use them for direction and order of magnitude. E4–E6, E21, E44, E47 and
> E48 were measured by test cases on FlyDSL 0.5.0 and run again on a second GPU; each ends with its check. aiter's
> FlyDSL MoE families, their entry points and knobs are in
> `../flydsl/kernels/flydsl_kernel_library.md`; a worked case is `few_tokens.md`. The other grouped-GEMM
> cards of this package take group offsets over contiguous rows; where they treat the NT layout they apply to these
> GEMMs as well, and `INDEX.md` § Techniques that apply routes each problem to its section.

## Route here when
- You are writing, calling or tuning a MoE stage 1 or stage 2, or the token sort in front of them, at any token
  count.
- You are choosing tile-M, tile-N, grid order, the weights' cache policy, atomics or a reduce, or a persistent
  stage 2.
- A MoE GEMM is fast at one batch size and slow at another.
- For the same GEMMs' tile and occupancy, XCD placement, low precision, measurement and gates: `INDEX.md`
  § Techniques that apply.

## 1. What FlyDSL v0.3.2 ships

FlyDSL v0.3.2's `kernels/moe/` has three MoE GEMM families for gfx950 (a fourth file, `moe_a8w4_mxscale_gfx1250.py`,
targets another architecture), which the sections below name bare: `moe_gemm_2stage`
(fp8, int8 or int4 weights; stage 2 by atomics, or by partials plus a reduce), `mxfp_moe` (a4w4 and a8w4 on gfx950,
with its own sort contract, `mxfp_moe/__init__.py:4-17`) and `moe_2stage_a16wmix` (`a16wmix`: bf16 activations ×
MXFP4, int4 or bf16 weights). Its token sort is `moe_sorting_kernel.py`. The baseline aiter's `flydsl_moe1_*` and
non-layout `flydsl_moe2_*` rows run aiter's *mixed builders* (`mixed_moe_gemm_2stage_common.py`, which v0.3.2 no
longer ships), except its bf16-activation rows (`_abf16_wfp4`, `_abf16_wint4`), which run aiter's copy of
`moe_2stage_a16wmix`. CShuffle is the epilogue that stages C through LDS to reshuffle it into wide, coalesced stores.

In FlyDSL: `../flydsl/moe.md` § grouped_sorted_tokens §1.

## 2. How the work is mapped

- **The sort is the contract.** FlyDSL's sorting kernel is a counting sort in LDS (histogram, prefix sum,
  scatter) with three paths by token count: one kernel for small batches, two kernels (two phases fused) up to
  2048 tokens, four beyond. Token ids are packed as `(slot << 24) | token`; padding is `(topk << 24) | M`. The
  unit is the GEMM's tile-M (`UNIT_SIZE = 32`, "block_size in CK") (`moe_sorting_kernel.py:3-21`, `:43`). It
  produces sorted token ids, one expert id per M-block, and the number of valid ids.
- **One expert per M-block, read once and wave-uniform.** `moe_gemm_2stage` reads `expert_ids[e_idx]` for the
  block's BM sorted rows (`gemm1.py:399-403`), so the sort unit must equal its tile-M. `mxfp_moe` broadcasts
  the expert id with `readfirstlane` (`gemm1.py:120-122`).
- **Over-launch, exit on the device.** Grids come from an upper bound on M-blocks: in `mxfp_moe`,
  `(tokens·topk + active·(BM − 1) + BM − 1) // BM` with `active = min(tokens·topk, experts)` (all experts at
  BM 128), since each active expert pads at most BM − 1 rows (`gemm1.py:59-67`). Surplus workgroups exit when
  `e_idx · BM` reaches the valid count (`moe_gemm_2stage/gemm2.py:384`, `gemm1.py:394`), or when `bx` reaches
  `bound = cumsum[0] / BM · n_blocks` computed on the device (`mxfp_moe/gemm1.py:748-750`). No host read of the
  counts.
- **Under expert parallelism, sort and size by the local experts.** aiter pads the sort buffers, and so stage 1's
  grid, for every global expert: it passes `expert_mask.numel()` (`aiter/fused_moe.py:767-769`, `:983`, padding
  `:221`; grid `aiter/ops/flydsl/moe_kernels.py:1625`). With 112 of 896 experts local, 9% of 45,696 stage-1
  workgroups had work at 112 tokens, and a local sort cut the sort 24.5 → 9.5 µs and stage 1 174.4 → 160.6 µs
  *(field, E30)*; at 893 / 2732 tokens local sizing cut a call 2.0–3.7% and a local-only sort 3.0–3.4% more *(field, E33)*.
  The saving depends on the sort kernel *(field, E43)*: on aiter dbd8bf5 at 112 tokens local sizing took the FlyDSL
  sort 22.3 → 8.8 µs but aiter's default Opus sort only 10.6 → 8.9 µs, and at 40 tokens aiter switched to a slower
  one-kernel sort (10.5 → 12.3 µs).
  One way to sort locally: a global → local table in LDS, −1 dropping a route to another rank's expert; at 8–16 tokens
  it cut 11–16 µs per call *(field, E25)*.
- **Under expert parallelism, cap that grid.** The bound counts every route and every global expert's padding, so
  most rows exit. *(field, E37)* On an fp8 × MXFP4 stage 1 at 9397 and 16384 tokens, 1.25 × the expected local
  M-blocks + one per local expert, with an 8-row tail launch striding over the rest, cut 4.3–4.9%; the same cap as
  a stride loop in one kernel (202 → 264 VGPRs) ran 17–20% slower.
- **Sorted ids staged in LDS, used twice.** `moe_gemm_2stage` loads the block's sorted ids into LDS once and
  reads them for the A gather and again for the output scatter. The gather and scatter layouts read up to
  `256 / (tile_k / 16)` rows, more than BM when BM is small (the tiles used at a few tokens), so every readable
  slot is first seeded with the
  out-of-range id M — the buffer bound drops those accesses — before the real ids are written; an unseeded slot
  decodes to token 0 and piles garbage onto it (`gemm1.py:412-423`).
- **Exit on the raw id, then remap.** `mxfp_moe` tests `bx < bound` first; only then does it map `bx` through a
  bijection over `[0, bound)` that gives each of the 8 XCDs a contiguous slice of the tile order, followed by an
  M-group swizzle of `xcd_swizzle` blocks. Stage 1 does this only when `xcd_swizzle > 0` (off by default); stage 2
  always applies the XCD part. Remapping before the exit would put all dead ids on one XCD
  (`grouped_group_mapping.md` §4). The contiguous slice is not measured here; *(field, E1, E2)* on a dense
  read-once stream, one contiguous slice per XCD lost 2–10% where runs of 8 tiles gained
  (`../gemm/small_m.md` §6): race the remap against the hardware order.
- **aiter's mixed builders remap tiles across XCDs before the validity test, and not one-to-one.** The remap runs
  over the padded bound, not `num_valid_ids` (`mixed_moe_gemm_2stage_common.py:540-574`, stage 2 :3741), the test
  `bx_m < num_valid` comes after it (:727, :3966), and with `num_workgroups // 8` per XCD the last `grid % 8` tiles
  get no workgroup. *(field, E27)* Stage-1 `xcd_swizzle` 2–8 ran 1.3–3.4× slower; *(field, E22)* a bijection over the
  valid count instead took 6–12% off stage 1 at 9–16k tokens.
- **Persistent stage 2, capped at the CU count.** `mxfp_moe` (MXFP4-out epilogue only, `gemm2.py:105`; aiter's copy
  also for the plain non-atomic one) and `moe_2stage_a16wmix` (optional) launch `min(work, NUM_CU)` workgroups when
  the padded upper-bound work exceeds `4 · NUM_CU`, and stride through `[0, bound)` by the grid
  (`mxfp_moe/gemm2.py:315-319`, `a16wmix/gemm2.py:495-505`); with many experts the padded grid would otherwise
  over-launch mostly empty workgroups (`a16wmix/gemm2.py:34-36`). A barrier at the top of the loop keeps the previous
  tile's epilogue LDS apart from the next tile's A DMA (`a16wmix/gemm2.py:630-641`). *(field, E3)* A persistent loop
  with no barrier between tiles, C staged per wave, beat one tile per workgroup by 3–5% on a dense GEMM
  (`../gemm/grid_pricing.md` §10): race that form too.
- **The non-persistent atomic stage 2 is HBM-bound**: each tile reads a full fp4 weight column block with about 4%
  L2 reuse; FlyDSL's `mxfp_moe` applies the XCD remap above to it to balance HBM channels (`gemm2.py:262-289`).
- **Mask the padding rows out of the atomic scatter.** Padding ids decode to token M (above). *(field, E42)* By its
  source comment, FlyDSL's `a16wmix` stage 2 ran ~13× slower at 896 experts, 39 → ~490 µs, when that guard was
  lost and its atomics fired on the padding rows (`moe_2stage_a16wmix/gemm2.py:39-41`).
- Per-expert 64-bit bases: `grouped_group_mapping.md` §7.

In FlyDSL: `../flydsl/moe.md` § grouped_sorted_tokens §2.

## 3. Grid shape when the tokens fill only a few M-blocks

- **Narrow stage 2's N tile while each expert fits in one M-block; widen it once experts fill a second.** With
  tile-M at the sort unit, routes per expert (tokens · top-k / experts) against tile-M decides. On an a4w4 (MXFP4 ×
  MXFP4) atomic stage 2 of a FlyDSL fused MoE (tile-M 32, K 2048, N 6144, 65 experts, top-9, K split over 2
  workgroups; stage 2 timed alone), at 4–128 tokens (0.55–17.7 routes per expert) tile-N 128 took 1.2–3.9% longer
  than 64 and 256 took 3.0–6.1% longer than 128: 54.4 / 56.5 / 58.6 µs for tile-N 64 / 128 / 256 at 16 tokens
  *(field, E4)*. The order reverses once experts fill a second M-block: 107.8 / 102.3 / 100.5 µs at 256 tokens (35
  routes per expert), 160.7 / 148.3 / 142.0 µs at 512 (71), where 256 is 11.6% faster than 64 *(field, E4)*. Every
  tile-N gave over 860 workgroups, far above 256 CUs, so filling a dispatch round did not set the crossover; it lies
  between 17.7 and 35 routes per expert. A kernel that fixes one tile-N for every token count loses on one side of it:
  race 64 / 128 / 256 below and above tile-M routes per expert. Tile-N 32 did not build in that kernel's builder.
- **An in-block K split lost with a full grid and paid at few routes per expert; 4 ways lost wherever measured.** The
  split divides K across the waves of one block (`k_wave`, partials summed in LDS; each level doubles the block's
  waves). With a full grid it lost: on a fused-MoE stage 1 (MXFP8 × MXFP4, 896 experts, top-16, K 3584, tile
  64×128×256, 2732 tokens, 48.8 routes per expert) a 2-way split made the whole call 8.4% slower, 508.1 against 468.9
  µs *(field, E5)*. On an MXFP4 fused MoE (513 experts, top-11, K 4096, inter 512, 32-row expert blocks, 32×64 stage-1
  tiles) a 2-way split (4 waves) against none (2 waves) made no difference at 88–320 tokens (1.9–6.9 routes per
  expert, stage 1 within 0.5%); it made stage 1 5.4% faster at 16 tokens (0.34 routes per expert: 56.5 against 59.5
  µs, 3.3% of the call) and 1.3% faster at 512 (11 routes per expert; the call within 1%) *(field, E44)*. A 4-way
  split (8 waves) was 7.6–10.5% slower than 2-way at every count from 16 to 512 *(field, E44)*. Count the waves the
  stage-1 grid keeps resident: a 2-way split is worth a race where few live expert blocks leave that count low. Check
  its output too: aiter's stage-1 `k_wave` path in the 896-expert builder returned non-finite output at 16 and 2048
  tokens and −30.5 dB at 1536, and matched the unsplit kernel only at 2732.
- **Keep the grid N-fastest, but expect little from it.** N-fastest keeps the N-blocks that share one
  A tile running together, so the A tile stays in L2 and MALL (the last-level Infinity Cache). Both FlyDSL grids are
  N-fastest (`moe_gemm_2stage/gemm1.py:518-535`, `mxfp_moe/gemm1.py:120-121`). On the 896-expert fused MoE above (6 N
  tiles of 128; stage-1 tile 32×128×256 up to 893 tokens, 64×128×256 above; whole call timed), an M-fastest stage 1
  made the call 2.1% slower at 893 tokens (15.9 routes per expert), 363.0 against 355.4 µs; at 16, 128, 1536 and 2732
  tokens (0.3, 2.3, 27.4 and 48.8 routes per expert) the two orders made no difference *(field, E6)*. The output of
  both orders differed only by the order of the bf16 atomics.
- **Keep an M-block's N tiles on one XCD (M-block 8s + x takes every N tile on XCD x) once experts hold many
  routes.** On the same stage 1 it cut the whole call against the hardware order by 1.8% at 893 tokens (15.9 routes
  per expert), 1.7% at 1536 (27.4) and 2.4% at 2732 (48.8): 469.0 against 480.2 µs; at 16 and 128 tokens (0.3 and 2.3
  routes per expert) it made no difference *(field, E21)*. aiter's contiguous chunk per XCD + `GROUP_M` 8
  (`xcd_swizzle` 8) was the slowest order from 128 tokens up, 4.2% behind the XCD-local order at 128 and 12–18% at
  893–2732 (555.2 µs at 2732), and made no difference at 16 *(field, E21)*. Below a few routes per expert, tile order
  is not worth racing.
- **Padding rows that all read one row cost nothing to read.** Where the stage-2 gather maps every padding row's A to
  one route row, sending those loads out of range (bounded buffer loads return zero) made no difference: on the a4w4
  stage 2 above (tile-M 32, tile-N 64) at 4–128 tokens (0.55–17.7 routes per expert, most rows of each block padding)
  the two were within 0.2% *(field, E48)*. Padding rows that each read a distinct row: § Unverified records.

In FlyDSL: `../flydsl/moe.md` § grouped_sorted_tokens §3.

## 4. Cache policy on the weights

- **FlyDSL's switch.** `mxfp_moe` stage 1 (its BM-32 variant) streams B non-temporally at small M, where no tile
  reuses another's weights, and switches to cached loads once total M-blocks ≥ experts (on average at least one
  padded block per expert); consecutive M-blocks of one expert reuse weight columns only past tile-M rows per
  expert (§8). Its note: L2 hit ~34% streaming against ~59% cached, ~22% faster at an effective M of 8192
  (`host.py:125-138`). On dense small-M GEMMs
  the B policy also coupled with the K tile (`../gemm/small_m.md` §6).
- **aiter's mixed stage 2 ignores the tuned row's `b_nt`.** Its fp4 and fp8 stage-2 builder takes `b_nt` and drops
  it, so a row named `_bnt2` loads w2 cached like `_bnt0` (the source, and two ways to restore it:
  `../flydsl/moe.md` § grouped_sorted_tokens §4). *(field, E46)* On an MXFP4 fused MoE (hidden 6144,
  128 experts, top-4, inter 768, an atomic stage 2 that asks for `b_nt` 2 up to 1024 tokens and 0 above), the whole
  call at 512 tokens took 217.5 µs with `nt` on the w2 loads and 256.8 µs without (1.18×); at 3112 tokens, where it
  asks for 0, 359.2 and 358.5 µs.
- **Non-temporal is a property of each load, not of the operand.** *(field, E8)* Choosing per M-block — cached when a
  neighbour in sorted order has the same expert (`sorted_expert_ids[blk ± 1] == expert`), non-temporal otherwise —
  gained 1.82% over all-non-temporal on an a4w4 score over 8–128 tokens. Conditions:
  - the reuse exists only if same-expert neighbours share an XCD: with the hardware XCD order (no remap),
    adjacent M-blocks of an N-fastest grid are `grid.x` workgroups apart, so `grid.x` must be a multiple of 8;
    a contiguous XCD remap such as `mxfp_moe` stage 2's keeps them on one XCD except where a slice ends;
  - one neighbour on each side is enough: in a run of two or more same-expert blocks, every block has one;
  - compile the branch only when the host knows a repeat is possible (tokens > block M): the if/else duplicates
    the GEMM body, and *(field, E9)* small batches that could not repeat a block paid up to 2.1% for it.
- **A skip-the-block bound can underestimate reuse.** *(field, E10)* A probe that skipped the repeated blocks bounded
  the gain at 1.0 µs at 64 tokens and 9.9 µs at 128; the cached version saved 1.82 µs at 64 tokens, beyond the
  bound, but 6.66 µs at 128, under it.
- **Keep scale loads cached when several waves read parts of one 128 B line.** *(field, E11)* Marking the
  B-scale loads non-temporal on single-read blocks lost 1.7%. *(field, E45)* In a microbenchmark, 4-byte `nt` loads
  whose lines were split across 4 waves sent 1.5–2.1× the TCP→TCC requests and ran 3–27% slower; read as whole
  lines by one load they gained up to 10%: the load width does not decide it. A and its scales stay cached as well — all the
  N-blocks of a row share the A tile.
- **Dead alternatives.** *(field, E12)* One workgroup walking two M-blocks of an expert (turning cross-workgroup reuse
  into same-workgroup reuse) halved the workgroup count and scored 8.5% lower than the all-non-temporal
  baseline; an XCD swizzle that grouped same-expert blocks scored 16.6% lower. Bypassing L1 (`sc0`/GLC) on
  the cached blocks scored the same as plain cached: the reuse is across CUs. *(field, E38)* On an fp8 × MXFP4
  stage 1 at 9397 and 16384 tokens, a software L2 prefetch of the weights (a one-dword touch load per lane, 2–3 K
  steps ahead) lost 7.5–9.4%.
- **Warming stage 2's weights from an earlier launch.** *(field, E28)* Spare stage-1 workgroups reading w2 slowed stage 1
  more than stage 2 sped up at every share of w2 tried (¼: +7.6 against −2.6 µs at 8 tokens).

In FlyDSL: `../flydsl/moe.md` § grouped_sorted_tokens §4.

## 5. Tile-M equals the sort unit

- Each sorted block holds one expert's rows. A tile-M smaller than the block splits it into several M-tiles, and
  every M-tile streams the expert's weight slab again: weight traffic ∝ M-tiles × N-tiles × (tile-N · K bytes).
  *(field, E13)* A comm-fused MoE stage 2 (a8w4, the down GEMM and its cross-rank collective in one kernel) running
  tile-M 16 against a 32-row sort unit read every weight byte twice; tile-M 32 cut its time by 16–34% at the larger
  batches.
- **Tile-M, the B cache policy and the K tile move together.** *(field, E14)* Non-temporal B lost on tile-M 16 (three
  of four batch sizes much slower) and paid on tile-M 32; a 256-deep K tile lost on its own and paid on tile-M 32
  with non-temporal B. Sweep them as one axis.
- A tile-M larger than the sort unit is not available when the unit must be a multiple of tile-M; to try one,
  change the sort unit with it.
- **Skip the padding rows a capped sort leaves.** *(field, E19)* On an fp8 × MXFP4 MoE at 8–32 tokens whose sort
  capped each 32-row block at 16 routes, 16-row stage-2 tiles strided 32 rows cut stage 2 by 0.8–2.4% (unstrided:
  +68–73%), and skipping stage 1's MFMAs on the padding rows, occupancy re-raced, gained 1.6%.

## 6. Stage 2: atomics or split + reduce

- **`moe_gemm_2stage`: atomics by output dtype, or partials and a reduce** (`gemm2.py:595-619`). f16 packed (half2)
  atomics are fast but can overflow to ±inf; bf16 uses buffer atomics; f32 scalar atomics are slower and avoid the
  overflow. The non-atomic form writes per-(token, slot) partials, and a separate reduce kernel sums them over a
  (tokens, model_dim blocks) grid (`moe_reduce.py:164-203`).
- **Count the local routes per token before choosing.** With all 16 of a token's routes local (TP, 896 experts, 9–16k
  tokens), the atomic stage 2 made the whole MoE 31–42% slower than split + reduce *(field, E23)*. With about 2 local
  routes per token (EP8, 112 of 896 experts local, 893 and 2732 tokens), fp8 route rows plus a reduce kernel took
  123 / 153 µs where the atomic stage 2 took 110 / 125–127 *(field, E36)*. That contention per output element decides
  it is estimated, not measured.
- **Where the accuracy bar is a bound on output SQNR, the route rows can be MXFP4.** Stage 2 packs each row to e2m1 with
  an E8M0 scale per 32 (`v_cvt_scalef32_pk_fp4_bf16`), the reduce unpacks it (`v_cvt_scalef32_pk_f32_fp4`). With all
  16 routes per token local, rows shrank 3712 → 1920 B, the reduce 190 → 104 µs at 16384 tokens, and the call gained
  10.35%; the output read 17.97 dB SQNR against the fp8-row kernel's, against a 13 dB bound *(field, E39)*.
- **Keep the reduce its own launch on the same stream.** Folding it into stage 2, the last workgroup of a token to
  arrive on an atomic counter summing its rows, took stage 2 from ~305 to 526–547 µs against a 62 µs reduce; the
  reduce on a second stream, overlapping stage 2, made the call 0.6–1.8% slower *(field, E40)*.
- **Keep packed atomics coalesced.** FlyDSL's stage 2 keeps the CShuffle layout channel-major (32 lanes walk
  contiguous channels of one row) and `e_vec = 2` on the atomic path, so the 32 lanes cover 64 contiguous
  channels; its note puts the wider form at 4.25× the atomic traffic and 4.8× slower (`gemm2.py:434-443`).
- **Atomics are not bit-reproducible**; gate on a tolerance against an independent reference
  (`../gemm/correctness.md` §8). A fused MoE whose accuracy bar is a bound, here
  output SQNR ≥ 13 dB, can use atomics; an op whose output must be bitwise reproducible
  cannot. A port's equivalence is judged
  by SQNR (`few_tokens.md` §3). The FlyDSL MoE kernels of the case pages use both forms, some switching with the
  token count; a kernel's case page (`../cases/INDEX.md`) says which form runs at each token count.

In FlyDSL: `../flydsl/moe.md` § grouped_sorted_tokens §6.

## 7. The small kernels around the GEMMs

- **Price sorting and quantization kernels by launching them again** (`grouped_measurement.md` §6).
  *(field, E15)* One sorting phase cost 2.3–2.4 µs per extra launch under graph replay; shortening the loops inside it
  moved the score by 0.03%, inside the noise; merging two sorting phases into one kernel gained 1.08%. Removing a
  whole kernel pays most; trimming inside one paid only above the timer's ~4 µs per-kernel floor (below), so
  price each phase by deleting it. One wave per expert instead of one workgroup each (936 → 152 workgroups) took a sort kernel from 7.3–7.8 to
  6.5 µs, +0.54% of the MoE call *(field, E20)*; deleting phases took another from 7.65 to 5.32 µs against a 4.4 µs
  floor *(field, E32)*. FlyDSL v0.3.2's mid-size sorting path runs two kernels (`moe_sorting_kernel.py:12-14`).
  *(field, E16, E17)* On the per-kernel CUDA-graph timer (`../gemm/measurement.md` §1) a graph node cost ~4 µs
  (measured through Kineto on an empty
  kernel and on add + RMSNorm, with `GPU_FORCE_QUEUE_PROFILING` forced), and folding the sort into
  stage 1 removed one (`few_tokens.md` §1–§2). Through a rocprofiler-sdk tracer, which does not force
  it, the floor holds too (`../gemm/small_m.md` §1).
- **A prologue launch is a few percent of a call; its share is largest at few tokens.** On an MXFP4 fused MoE (513
  experts, top-11, model dim 4096, inter 512), one launch for the route sort, token quantization and output zeroing
  took 4.9 µs at 16 tokens, 5.6% of the three-launch call, and 5.5 / 6.2 / 6.9 / 8.3 / 9.7 µs at 88 / 176 / 256 / 320
  / 512 tokens, 2.4–3.4% *(field, E47)*: folding it into stage 1 can hide at most that work, plus its launch.
- **Or fold the per-token kernels into the sort launch.** *(field, E24)* Token quantization and the sorted-scale scatter
  as extra sort blocks, one per token, removed two nodes: 6.9–8.0 µs per call at 8–32 tokens.
- **Merging kernels turns an inter-kernel order into an intra-kernel race.** One phase seeded a table with −1
  and the next overwrote the local experts' entries; the kernel boundary ordered the two. Once merged, a workgroup
  barrier (`s_barrier`) does not order the global stores: it synchronizes the waves of one workgroup.
  Make the two writes disjoint (seed only the entries the scatter never writes). Replacing a kernel boundary with
  a flag needs the polling rules of `../gemm/correctness.md` §4.

## 8. Measuring at a few tokens per call

- A call of a few tokens (as in decode) reads cold weights, runs under graph replay and pays a per-node floor:
  rotate weight copies past the
  MALL, time a replayed graph, and price through the deployed entry (`../gemm/small_m.md` §1). The
  per-kernel CUDA-graph timer replays a graph with a cache flush per call; time aiter's MoE through
  `aiter.fused_moe.fused_moe`
  (`../flydsl/kernels/flydsl_kernel_library.md` § Other FlyDSL families in the baseline aiter).
- *(field, E18)* A MoE scorer over 8–128 tokens read ~0.2% in-batch noise, but identical code drifted 0.3–0.4%
  between batches.
  Decide on interleaved pairs within one batch; use cross-batch values for direction only. *(field, E35)* Unchanged
  code also moved 9% within one session, and a null change was recorded at +6%: even direction needs a fresh pair.
- Cover several batch sizes, from a few tokens (single M-block per expert, non-temporal B) to above
  `experts · tile-M / top-k` tokens (over tile-M rows per expert: repeated blocks, cached B); the policy flips
  between them. Total M-blocks ≥ experts already holds at one block per expert, where *(field, E34)* cached B
  cost a stage 2 ~15%. At three to five blocks per expert non-temporal weights lost: the call took 26% longer with
  W1 non-temporal in stage 1 and 6–9% longer with W2 non-temporal in stage 2 *(field, E41)*.

## Verify
- [ ] The sort unit equals tile-M (or is a multiple of it), and the tile-M sweep includes the unit itself.
- [ ] The grid is N-fastest, exits on the raw id before any XCD rotation, and bounds its work on the device.
- [ ] The weights' cache policy was raced per batch size, with the repeated-block condition and its host gate.
- [ ] Atomic stage 2 is gated on a tolerance, and the atomic layout keeps 32 lanes on contiguous channels.
- [ ] Small kernels were priced by extra launches, and merged kernels write disjoint regions.

## Related
`few_tokens.md` · `../flydsl/kernels/flydsl_kernel_library.md` ·
`../gemm/small_m.md` · `../gemm/grid_pricing.md` · `grouped_scheduling.md` ·
`grouped_measurement.md` · `INDEX.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository, and no test case covers them; do not
act on them without measuring.

- §3. **Wider channel blocks pay until the grid runs out.** FlyDSL's fp8/int8 stage 1 uses a 128-channel block (half
  the blocks and waves, less barrier and LDS-sync overhead) but caps it at 128 so tile-N 256 stays two blocks per
  row, because one 256-channel block made a 256-wide intermediate ~40% slower (grid too small, register pressure)
  (`moe_gemm_2stage/gemm1.py:62-72`).
- §3. *(field, E7)* Halving stage 2's A-tile LDS (packing fp4 at its real width) was neutral: that stage 2 was not limited
  by LDS occupancy.
- §3. **Send padding rows' A loads out of range where each reads a distinct row.** Out-of-range buffer reads return
  zero (`../hardware/gfx950/memory_and_sync.md` §2.3; the bounded descriptor, `../flydsl/language/limits.md`). A stage 2 that reads A by
  sorted row gained: +1.0%, 0.9–1.0 µs at 8 and 12 tokens *(field, E26)*; 58.7 → 57.0 µs at 40 tokens *(field, E31)*.
  A stage 1 that maps padding to token 0 gained nothing: every padding row already hits one cached row.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. `aiter fork rev ?`: the GLM-5.2 runs used a fork of aiter, at a commit their
records do not give. The Kimi-K3 runs installed FlyDSL 0.3.2.

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=3–4, per-kernel CUDA-graph timer, arms interleaved in one process] one contiguous band of tiles per XCD: 16.45 against 16.06 µs at m=14 and 16.92 against 15.40 µs at m=12 (dense bf16 GEMM n=163840, k=256, a Kimi-K3 shape)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=4–6, per-kernel CUDA-graph timer, arms interleaved in one process] runs of 8 tiles per XCD against plain order at m=5–10: 14.55 against 14.92 µs at m=5 … 14.51 against 14.94 at m=10 (1.4–2.9%) (dense bf16 GEMM n=163840, k=256, a Kimi-K3 shape)
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, own CUDA-graph harness, all arms in one process, 10 launches per graph, median of 10 replays] the same 256×256 body as a persistent 256-workgroup grid against one tile per workgroup: 0.1143 against 0.1200, 0.3019 against 0.3183, 0.9738 against 1.0022 ms at m = 35107 / 104093 / 342073 (−2.8% to −5.2%) (dense bf16 GEMM n=3072, k=512, a Kimi-K3 shape)
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage 2 alone, tile-N 64 / 128 / 256: 33.28 / 34.53 / 35.56 µs at n_tokens 4 (0.55 routes per expert), 54.40 / 56.51 / 58.57 at 16 (2.2), 67.44 / 69.49 / 73.35 at 64 (8.9), 70.73 / 71.55 / 75.91 at 128 (17.7), 107.82 / 102.29 / 100.52 at 256 (35.5), 160.72 / 148.33 / 142.03 at 512 (70.9); same-arm control 1.0001 (a4w4 MXFP4 × MXFP4 FlyDSL fused MoE in aiter's 16×16 preshuffle, model dim 6144, 65 experts, top-9, inter 2048; atomic stage 2, tile-M 32, K 2048 split over 2 workgroups) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage 1 K split 2 ways across the waves of a block (`k_wave` 2) against the whole K per block: 508.15 against 468.92 µs for the whole call (1.0838); same-arm control 1.0001; `k_wave` 2 gave non-finite output at 16 and 2048 tokens and −30.5 dB at 1536 against the unsplit kernel, bit-identical at 2732 (fused MoE SiTUv2, MXFP8 activations × MXFP4 weights, 896 experts, top-16, model dim 3584 = stage-1 K, inter 384, stage 1 64×128×256, n_tokens 2732) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_3.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call, stage-1 grid N-fastest (hardware order) against M-fastest: 93.29 / 92.88 µs at n_tokens 16, 291.74 / 294.27 at 128, 355.37 / 363.00 at 893 (1.0214), 418.88 / 422.74 at 1536, 480.31 / 484.15 at 2732; same-arm control 1.0001; outputs within the order of the bf16 atomics of each other (fused MoE SiTUv2, MXFP8 × MXFP4, 896 experts, top-16, model dim 3584, inter 384, 6 stage-1 N tiles, stage 1 32×128×256 up to 893 tokens and 64×128×256 above) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_4.py
- E7 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=1 pair per tile-N, same batch, MoE decode score] stage 2's fp4 A tile packed at its real width (16 → 8 KB of LDS per workgroup): 1.10187 against 1.10077 at tile-N 64, 1.09246 against 1.09149 at tile-N 128 (GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E8 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=3 pairs, same-batch interleaved A/B, MoE decode score] B cached on M-blocks with a same-expert neighbour and non-temporal elsewhere, against all non-temporal: 1.11075 → 1.13092 (+1.82%), every pair positive (A 1.11089 / 1.10991 / 1.11146, B 1.12989 / 1.13224 / 1.13064) (GLM-5.2 TP4/EP4 a4w4 MoE decode, stage 1 and stage 2)
- E9 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=?, MoE decode score, before and after the host gate] compiling the branch for every batch size cost +1.76 µs (+2.1%) at 16 tokens and +0.35 µs at 8; with the host gate both returned to the baseline (GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E10 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=?, MoE decode score] a probe that skipped the repeated blocks scored 1.13649, a bound of +2.11% (64 tokens −1.0 µs, 128 tokens −9.9 µs); the cached version moved 64 tokens 176.13 → 174.31 µs and 128 tokens 211.37 → 204.71 µs (GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E11 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=?, MoE decode score] B-scale loads non-temporal on single-read blocks and cached on repeated ones: 1.10968, −1.7% (GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E12 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=?, MoE decode score against the all-non-temporal 1.11075] one workgroup walking two M-blocks (`persist_m=2`) 1.01627 (−8.5%); an XCD swizzle grouping same-expert blocks (`xcd_swizzle=1`) 0.92692 (−16.6%); sc0/GLC on the cached blocks 1.13120 against 1.13137 for plain cached (GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E13 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=?, 4-rank graph ruler with the real runner] at 8 / 16 / 64 / 128 tokens, tile-M 16 ran 97.25 / 94.87 / 122.5 / 204.2 µs and tile-M 32 92.43 / 92.02 / 102.3 / 135.4 µs; tile-M 16 splits each 32-row sort block in two and streams the w2 slab twice (805 against 402 MB) (comm-fused MoE stage-2 megakernel, a8w4, GLM-5.2 TP4/EP4)
- E14 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=?, 4-rank graph ruler] non-temporal B on tile-M 16: 127.54 / 119.35 / 147.56 / 190.64 µs against 97.25 / 94.87 / 122.5 / 204.2; tile_k 256 alone 104.63 against 102.53 µs at 64 tokens (an earlier candidate; that base matches tile-M 32's 102.3 µs at 64 tokens rather than tile-M 16's 122.5, while the next candidate's record reads the loss as a tile-M 16 result); on tile-M 32 with non-temporal B, tile_k 256 took 64 tokens 96.4 → 94.7 µs and 128 tokens 127.8 → 115.5 µs (that next candidate) (comm-fused MoE stage-2 megakernel, a8w4, GLM-5.2 TP4/EP4)
- E15 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=3 pairs for the merge, same-batch interleaved, MoE decode score under graph replay] launching one sorting phase once more cost +2.29 µs at 64 tokens and +2.41 µs at 128; subtractive probes that shortened its loops read +0.03% each; merging the two phases into one kernel took the score 1.0982 → 1.1124 (+1.08%), every pair positive (GLM-5.2 TP4/EP4 a4w4 MoE decode sorting)
- E16 [2026-10, gfx950, FlyDSL 0.3.2, N=3–9, per-kernel CUDA-graph timer (Kineto) in an in-process harness, median of 3–9 rounds] a fully empty kernel read 4.21 µs at m=8 (timed in place of a dense bf16 GEMM, N 2112 × K 7168)
- E17 [2026-10, gfx950, FlyDSL ?, N=?, per-kernel CUDA-graph timer (Kineto)] add + RMSNorm at hidden 6144 took 3.9–4.5 µs from 1 to 256 tokens, for both kernels compared
- E18 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=? (two reads at each end of a session), MoE decode score] in-batch noise 0.2%; code-identical trees read 1.1019 / 1.1017 at a session's start and 1.0977 / 1.0980 at its end (−0.4%), and 1.09795 against 1.10117 in two batches of the next session (+0.29%) (GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E19 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm for stage 2, 3 pairs for stage 1, Kineto per-kernel time with L2 flushed (stage 2); ablation ladder (stage 1)] stage 2 BM 16, m_stride 32, BN 256: 21.79 / 29.63 / 33.65 / 49.26 / 61.22 against BM 32 22.18 / 30.25 / 34.47 / 50.42 / 61.69 µs at 8 / 12 / 16 / 24 / 32 tokens; BM 16 unstrided 37.20 and 106.85 µs at 8 and 32 tokens; stage 1 with the MFMAs of rows 16–31 skipped (122 VGPRs at 8/16/24/32 tokens, 108 at 12), its waves per EU re-raced: +1.57% (one-sided 95% bounds +1.55 … +1.59%, 5 of 5 token counts faster) (fp8-activation × MXFP4 SiTUv2 fused MoE, 896 experts, top-16, inter 384, model dim 3584, 8–32 tokens)
- E20 [2026-10, gfx950, FlyDSL 0.3.2, N=1 (median of 30 calls per arm), per-kernel Kineto time, 1 GiB read flush before each call] a fused MoE sort + MXFP8 quant kernel, one 512-thread workgroup per expert against one wave per expert (8 per workgroup): 936 → 152 workgroups at 40 tokens, 7.26–7.78 → 6.52 µs; 1008 → 224 at 112 tokens, 8.78 → 7.88 µs; that change, which also moved the output zeroing to the kernel start, gained +0.54% (one-sided 95% bounds +0.53…+0.54%, 8 of 8 token counts up) on the whole call under the run's graph timer (896 experts, top-16, model dim 3584, inter 384)
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call, stage-1 tile order XCD-local (M-block 8s + x takes every N tile on XCD x) / hardware order / aiter `xcd_swizzle` 8: 93.57 / 93.30 / 92.67 µs at n_tokens 16, 289.54 / 291.73 / 301.57 at 128, 349.06 / 355.31 / 399.62 at 893, 411.72 / 418.78 / 461.32 at 1536, 468.97 / 480.19 / 555.24 at 2732; same-arm control 1.0001 (fused MoE SiTUv2, MXFP8 × MXFP4, 896 experts, top-16, model dim 3584, inter 384, 6 stage-1 N tiles) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_2.py
- E22 [2026-10, gfx950, FlyDSL 0.3.2, N=1, torch-profiler stage-1 median over 10 calls; the run's bench harness for the op; the run's ablation ladder] stage 1 765.6 → 673.9 µs at 9397 tokens and 1007.3 → 946.5 µs at 16384; op 1.229 → 1.150 / 1.835 → 1.790 ms; ablation +4.71% (bounds +4.48% … +4.94%); the bijection `x·(n//8) + min(x, n%8) + id//8` over `ceil(num_valid_ids / BM)` M-blocks, the tail keeping its id and exiting (fused MoE, fp8 activations × MXFP4 experts, 896 experts, top-k 16, inter 384, model dim 3584, stage 1 tile 64×128×256, `xcd_swizzle` 4)
- E23 [2026-10, gfx950, FlyDSL 0.3.2, N=2 sessions, one run of the bench harness (warmup 3, 20 iterations) per arm per session] the v2 stage 2 with its `atomic` epilogue against `reduce` + `moe_reduce`: 1.4022 / 2.3576 against 1.0717 / 1.6639 ms (an earlier session), 1.388 / 2.308 against 1.0556 / 1.6441 ms (a later session) at 9397 / 16384 tokens (same MoE as E19, stage 2 64×256×128)

E24–E28: a8w4 SiTUv2 fused MoE, 112 of 896 experts local, top-16, model dim 3584, inter 3072, at 8 / 12 / 16 / 24 / 32
tokens; the ruler is the per-kernel CUDA-graph timer (`../gemm/measurement.md` §1), median of the readings.

- E24 [2026-10, gfx950, FlyDSL 0.3.2, N=1, per-kernel CUDA-graph timer] token quant and sorted-scale scatter folded into the one-shot sort launch: 55.4 / 72.0 / 107.0 / 131.0 / 180.0 → 48.5 / 64.5 / 99.4 / 123.0 / 172.1 µs
- E25 [2026-10, gfx950, FlyDSL 0.3.2, N=1, per-kernel CUDA-graph timer] sort over the 112 local experts against over 896 with the mask: 70.1 / 86.9 / 126.7 → 58.9 / 73.9 / 110.9 µs at 8 / 12 / 16 tokens, one-shot sort on both sides; 156.2 → 138.6 and 207.3 → 189.7 at 24 / 32, where it also replaced the two-kernel sort
- E26 [2026-10, gfx950, FlyDSL 0.3.2, N=? pairs, per-kernel CUDA-graph timer, the kept version beside the one before it, remeasured] stage-2 refills of padding rows pointed past the A buffer (prologue preload unchanged): +1.02% [+0.92, +1.13], 5 of 5 cases up; 44.23 / 59.79 → 43.34 / 58.77 µs at 8 / 12 tokens, level at 16–32
- E27 [2026-10, gfx950, FlyDSL 0.3.2, N=1, per-kernel CUDA-graph timer] stage-1 `xcd_swizzle` {4, 2, 8, 4, 2}: 147.13 / 156.26 / 174.18 / 186.33 / 214.19 against 43.36 / 58.77 / 93.70 / 116.59 / 167.39 µs; that the live tiles land on one XCD is estimated from the source, not measured
- E28 [2026-10, gfx950, FlyDSL 0.3.2, N=1, probe with random inputs, torch profiler, cache flushed per call] w2 DMA'd from 512 extra stage-1 workgroups: stage 1 / stage 2 at 8 / 16 / 32 tokens 36.9 / 19.0, 71.1 / 37.0, 114.7 / 60.0 µs without; with ¼ of w2 44.5 / 16.4, 82.6 / 30.1, 137.9 / 44.9; with all of it 61.4 / 12.7, 127.6 / 24.2, 203.9 / 41.6
- E30 [2026-10, gfx950, FlyDSL 0.3.2, N=1, Kineto kernel times over 20 calls, staging-only arms] sort sized by 896 global experts: padded rows 30,448, stage-1 grid 48 × 952 = 45,696 workgroups, 4,224 (9%) with a valid M-block; topk_ids remapped to the 112 local ids (remap outside the timed window): sort 24.48 → 9.47 µs, stage 1 174.38 → 160.64 µs, kernel sum 285.53 → 256.97 µs (−10.0%) at 112 tokens; −11.3% at 40; stage-1 grid alone cut to the valid blocks: 175.7 → 157.9 µs (fused MoE fp8 × MXFP4, SiTUv2, EP8: 112 of 896 experts, top-16, model 3584, inter 3072)
- E31 [2026-10, gfx950, FlyDSL 0.3.2, N=3 pairs, Kineto median over 40 calls, L2 flushed per call] stage 2 (BM 32, BN 128, fp8 A read by sorted row, ~4.5% of 32-row tile rows real) with the padding rows' A DMA sent out of range: 57.0 against 58.7 µs at 40 tokens; 79.6 against 79.9 at 112 with BN 256. Stage 1 (padding gathers token 0) with padding rows pointed out of range, graph medians of 3: 151.9 against 152.8 µs at 112 tokens, equal at 40, 60, 96 (EP8 fused MoE as E19)
- E32 [2026-10, gfx950, FlyDSL 0.3.2, N=3, median of graph-replay kernel times, L2 flushed per call] one-launch sort + token-quant kernel at 112 tokens: 7.65 µs; its column scan deleted 5.96; only loads, quant and zeroing kept (wrong outputs) 4.4; after replacing the scan with per-expert bitmasks (LDS atomic OR, popcount), one packed prefix sum, batched lookups and loads hoisted before stores: 5.32 µs (6.29 → 5.04 at 40 tokens); that change, with a 0.24–0.56 µs stage-1 change, paid +0.97% (one-sided 95% +0.90 … +1.03%, 8 of 8 token counts) (EP8 fused MoE as E19)
- E33 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, the run's bench harness (warmup 3, 20 iterations)] sort buffers and GEMM grids sized for the 112 local experts instead of 896: 0.3689 → 0.3616 ms at 893 tokens, 0.4600 → 0.4432 ms at 2732; then the sort run over the 112 local experts (a global → local table in LDS, non-local routes dropped) instead of the masked 896-expert sort: 0.3608 → 0.3484 ms, 0.4333 → 0.4203 ms (fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, inter 3072, top-16, 112 of 896 experts local)
- E34 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, Kineto per-kernel median after a read flush; and the run's bench harness, paired with the run just before] stage-2 B loads cached instead of non-temporal: 126.3 against 110.0–110.2 µs at 893 tokens (112 M-blocks of 32 rows), 144.2 against 125.3 µs at 2732 (115 M-blocks of 64 rows), over 112 local experts; per call 0.3459 / 0.4024 against 0.3289 / 0.3837 ms (fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, inter 3072, top-16, 112 of 896 experts local)
- E35 [2026-10, gfx950, FlyDSL 0.3.2, N=1–2 per reading, the run's bench harness] the same build read 0.3513 ms at 2732 tokens at a session's start and 0.3837 later in it, 0.3833 after a cache clear; in a separate measurement 2732 timed alone read 0.3832 ms and in the full suite about 0.353; a change kept at +6.04% over the recorded best re-measured at −0.02% (−0.08 … +0.04%) beside it (fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, inter 3072, top-16, 112 of 896 experts local)
- E36 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, Kineto per-kernel median after a read flush] stage 2 writing fp8 per-route rows plus a reduce kernel: 112.7 + 10.6 µs at 893 tokens, 129.2 + 24.0 µs at 2732; the atomic bf16 stage 2 110.0–110.2 and 125.3–126.5 µs in the same session (fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, inter 3072, top-16, 112 of 896 experts local)
- E37 [2026-10, gfx950, FlyDSL 0.3.2, N=1–3 per arm, the run's bench harness, whole call, n_tokens 9397 / 16384] stage-1 grid capped at 480 / 752 M-rows (from 3245 / 4992) with an 8-row tail launch: 0.863 / 1.345 ms (re-run 0.862 / 1.352) against 0.902 / 1.414 uncapped; the same cap as `scf.for` over the blocks inside the kernel: 1.054 / 1.693 ms, 202 → 264 VGPRs, 0 spills; folding the tail into the capped kernel later lost again (stage 1 679.6 / 987.8 against 584.3 / 899.6 µs; 292 VGPRs, 0.856 / 1.328 against 0.750 / 1.166 ms) (fused MoE SiTUv2, fp8 × MXFP4, 112 of 896 experts local, top-16, model_dim 3584, inter 3072, BM 64)
- E38 [2026-10, gfx950, FlyDSL 0.3.2, N=1–2 per arm, the run's bench harness, whole call, n_tokens 9397 / 16384] w1 touched two steps ahead: 0.817 / 1.253 against 0.7497 / 1.1655 ms; one LDS-DMA dword per lane three steps ahead into a dummy slot: 0.8205 / 1.2639 (with sc1 0.8213 / 1.2631) against 0.7500 / 1.1664; one line per wave (diagnostic) 0.7534 / 1.1726; a B-hot oracle bounded the possible gain at 0.6708 / 1.0933 (same fused MoE as E19, stage 1 at 64×256, two waves per SIMD)
- E39 [2026-10, gfx950, FlyDSL 0.3.2, N=? pairs, ablation ladder row (recorded) on the per-kernel CUDA-graph timer; per-kernel torch.profiler medians, one session] stage-2 route rows packed to e2m1 with an E8M0 scale per 32 (`cvt_scalef32_pk_fp4_bf16`) and unpacked in the reduce, in place of fp8 rows: +10.35% (one-sided 95% +10.30 … +10.40%, 2 of 2 cases); rows 3712 → 1920 B; reduce 107.7 / 189.5 → 57.7 / 104.1 µs and stage 2 312.4 / 497.7 → 277.9 / 447.1 µs at 9397 / 16384 tokens; output 17.97 dB SQNR against the fp8-row kernel's, the accuracy check passed; a torch emulation put the noise e2m1 rows add at 18.15 dB with each scale's exponent that of the block amax minus 2 (15.85 dB with minus 1), against the 13 dB bound (fused MoE SiTUv2, fp8 activations × MXFP4 weights, TP: 896 experts, top-16, model dim 3584, inter 384)
- E40 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, torch.profiler kernel times (fold, 9397 tokens only) and per-call sums (streams)] fold: incumbent stage 2 300–309 µs plus a 61.5 µs reduce; stage 2 with a per-(token, N-tile) agent-scope atomic counter whose last arriver sums the 16 fp4 rows in slot order 526–547 µs, counters and sc1 stores without the sum 364, counters alone 345; two streams (stage 2 and the reduce, overlap seen in the trace): 818.0 → 833.1 µs at 9397 and 1267.5 → 1275.1–1278.4 µs at 16384, stage 2 about 508 µs during the overlap against 425 alone (same MoE as E39)
- E41 [2026-10, gfx950, FlyDSL 0.3.2, N=6 pairs per arm, per-kernel CUDA-graph timer, arms interleaved in one process, ratio base / candidate; the two A/Bs ran at the same time on one GPU] W1 buffer loads non-temporal (cache modifier 2) in stage 1: 0.791 / 0.795; W2 non-temporal in stage 2 (`use_nt=True`): 0.942 / 0.914; W1 with modifier 1: 0.9984 / 0.9978; at n_tokens 9397 / 16384, 3 / 5 64-row blocks per expert for 110 / 109 of the 112 local experts (fused MoE SiTUv2, fp8 × MXFP4, 112 of 896 experts local, top-16, model dim 3584, inter 3072, stage 1 64×256×256, stage 2 64×256×128)
- E42 [2026-08, gfx950 (the source does not name the GPU; its `NUM_CU = 256` is commented as gfx950's), FlyDSL ?, N=?, ruler not stated] FlyDSL's own source comment: without `@flyc.jit` on the atomic bf16 epilogue helper, its `token_id < M` guard runs at trace time and is dropped, so the atomic scatter fires on padded and out-of-range rows: stage 2 ~13× slower, 39 → ~490 µs at 896 experts (FlyDSL `moe_2stage_a16wmix` stage 2, shape not stated; ROCm/FlyDSL#948, commit 47ed57a6, read at dd8373349:kernels/moe/moe_2stage_a16wmix/gemm2.py:39-41)
- E43 [2026-11, gfx950 (MI355X), aiter dbd8bf5, FlyDSL 0.3.2, N=8 rounds at 112 tokens and 6 at 40, Kineto kernel time, arms back to back, order swapped each round] sort buffers sized for the 896 global experts against topk_ids remapped to the 112 local experts plus one discard slot: at 112 tokens the FlyDSL sort 22.32 → 8.85 µs, aiter's default Opus sort 10.57 → 8.93 µs; at 40 tokens the Opus sort 10.54 → 12.34 µs (at 113 experts aiter ran its one-kernel sort) (fused MoE SiTUv2, fp8 activations × MXFP4 weights, 112 of 896 experts local, top-16, model dim 3584, inter 3072)
- E44 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage 1 alone, K split 2 ways across wave groups (`k_wave` 2, 4 waves) / no split (2 waves) / 4 ways (8 waves): 56.49 / 59.53 / 60.88 µs at n_tokens 16, 147.94 / 147.96 / 159.23 at 88, 169.16 / 170.01 / 182.07 at 176, 171.34 / 170.97 / 184.35 at 256, 172.57 / 172.78 / 186.55 at 320, 174.83 / 177.16 / 193.19 at 512; whole three-launch call, 2-way / no split: 88.22 / 91.15 µs at 16, 284.38 / 286.68 at 512, within 0.25% at 88–320; same-arm control 1.0000 (MXFP4 FlyDSL fused MoE, 513 experts, top-11, model dim 4096 = stage-1 K, inter 512, 32-row expert blocks, stage-1 tile 32×64) check: checks/structure__fused_moe_launch_count/check_2.py
- E45 [2026-11, gfx950 (MI355X), HIP 7.15, rocprofv3, N=11 rounds, ratio `nt` / default per round; A-vs-A within 0.49%] 4-byte words streamed once per launch, `nt` the only ISA difference: each 128 B line read whole by one load 0.901 alone and 0.987 beside a 512 MiB `nt` weight stream (16-byte loads 0.905 alone); split across 4 waves 1.272 and 1.030, with `TCP_TCC_READ_REQ` 1.491× and 2.135× (`buffer_load_dword` microbenchmark)
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=60 rounds, one process, the two builds alternating (order swapped on odd rounds), a 1 GiB write before each call, CUDA-event time of the whole call (sort, quantization, stage 1, stage 2), median per build; inputs drawn at random within the op's value ranges] a FlyDSL MXFP4 fused MoE with `cache_modifier=b_nt` on the stage-2 w2 load (stage-2 `b_nt` 2 at n_tokens ≤ 1024 and 0 above) against the same kernel without that argument: n_tokens 512 217.5 against 256.8 µs; n_tokens 3112 359.2 against 358.5; the two builds' outputs differed by no more than the first build's own run-to-run difference (its stage 2 adds atomically) (MXFP4 fused MoE, clamped swiglu, weights in aiter's 16×16 preshuffle, hidden 6144, 128 experts, top-4, inter 768)
- E47 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] the prologue launch (route sort, token quantization, zeroing the output) alone: 4.93 / 5.54 / 6.21 / 6.91 / 8.27 / 9.67 µs at n_tokens 16 / 88 / 176 / 256 / 320 / 512, 5.59 / 2.39 / 2.37 / 2.55 / 2.97 / 3.40% of the three-launch call (MXFP4 FlyDSL fused MoE, 513 experts, top-11, model dim 4096, inter 512) check: checks/structure__fused_moe_launch_count/check_2.py
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage 2 alone, padding rows' A loads sent past the A buffer (read zero) / mapped to route row 0: 33.31 / 33.27 µs at n_tokens 4 (0.55 routes per expert), 54.56 / 54.43 at 16 (2.2), 67.51 / 67.54 at 64 (8.9), 70.59 / 70.71 at 128 (17.7), within 0.2%; same-arm control 1.0003; outputs within the kernel's own SNR against aiter's (a4w4 MXFP4 × MXFP4 FlyDSL fused MoE in aiter's 16×16 preshuffle, model dim 6144, 65 experts, top-9, inter 2048; atomic stage 2, tile-M 32, tile-N 64) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_5.py
