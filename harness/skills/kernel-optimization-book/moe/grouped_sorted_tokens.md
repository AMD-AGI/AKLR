---
title: "Grouped GEMM — MoE expert GEMMs over sorted token ids: sorted-token mapping, persistence, cache policy, stage 2"
kind: topic
lever: grouped_sorted_tokens
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, int8, int4, mxfp4]
regimes: [sorted-token-ids, "few tokens per expert", "many tokens per expert", skew]
flydsl: 0.3.2
basis: measured N=3 (kernel time of CUDA-graph replays with the cache flushed, every check run again on a second GPU) for the lines whose evidence names a check; the other measured lines are field runs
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
> names another kernel. Their conditions are listed under Evidence at the end. The lines that end with a check
> (E4–E6, E21, E44, E47–E63) were measured by test cases on FlyDSL 0.5.0 and run again on a second GPU. The others are
> field runs: a4w4 at 8–128 tokens in the GLM-5.2 runs (E7–E10, E15), 8-bit activations × MXFP4 in the Kimi-K3 MoEs
> at 8–16384 tokens (E20, E25, E26, E28, E31, E32, E37–E40) and an MXFP4 MoE at hidden 6144 (E46); use them for
> direction only. aiter's FlyDSL MoE families, their entry points and knobs are in
> `../flydsl/kernels/flydsl_kernel_library.md`; a worked case is `few_tokens.md`. The other grouped-GEMM
> cards of this package take group offsets over contiguous rows; where they treat the NT layout they apply to these
> GEMMs as well, and `INDEX.md` § Techniques that apply routes each problem to its section.

**The floor at one shape.** On an MXFP4 fused MoE (513 experts, top-11, model dim 4096, inter 512, E8M0 scales per
32) the call cannot beat one read of the routed experts' weights: 3.34 MB an expert (w1, w2 and their scales), 1.46 GB
at 88 tokens (435 experts routed) and 1.71 GB at 256 (509). A probe that only reads those bytes (DMA into LDS, 16
workgroups of 4 waves per expert, 4 loads in flight a wave, non-temporal) took 223.7 µs at 88 tokens and 255.6 µs at
256, 6.51 and 6.66 TB/s; the call's fp4 MFMAs alone took 14.1 and 15.1 µs, an empty kernel 3.9–4.0 µs and a second
empty launch as much again *(field, E63)*. The fastest FlyDSL kernel measured there, two launches, took 228.2 and
263.0 µs, 1.5% and 3.0% above the read *(field, E63)*: 4.5–7.3 µs a call is left, none of it in compute. For a new
shape, estimate the floor as routed experts × bytes per expert / 6.5 TB/s, with routed experts ≈ experts ·
(1 − (1 − top-k / experts)^tokens) under uniform routing, and add about 4 µs for each extra launch.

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
  the expert id with `readfirstlane` (`gemm1.py:120-122`). aiter's copies keep that rule for stage 1 only: their
  stage 2 takes a sort unit that is a multiple of tile-M and reads the expert id of row m at `m / unit`.
- **Over-launch, exit on the device.** Grids come from an upper bound on M-blocks: in `mxfp_moe`,
  `(tokens·topk + active·(BM − 1) + BM − 1) // BM` with `active = min(tokens·topk, experts)` (all experts at
  BM 128), since each active expert pads at most BM − 1 rows (`gemm1.py:59-67`). Surplus workgroups exit when
  `e_idx · BM` reaches the valid count (`moe_gemm_2stage/gemm2.py:384`, `gemm1.py:394`), or when `bx` reaches
  `bound = cumsum[0] / BM · n_blocks` computed on the device (`mxfp_moe/gemm1.py:748-750`). No host read of the
  counts.
- **Under expert parallelism, sort and size by the local experts.** aiter pads the sort buffers, and so stage 1's
  grid, for every global expert: it passes `expert_mask.numel()` (`aiter/fused_moe.py:767-769`, `:983`, padding
  `:221`; grid `aiter/ops/flydsl/moe_kernels.py:1625`), so at 112 of 896 experts local only 95 of 953 padded stage-1
  M-blocks hold routes at 112 tokens. On an fp8 × MXFP4 SiTUv2 fused MoE (model dim 3584, inter 3072, top-16, 112 of
  896 experts local), routes remapped to the local ids plus one discard slot made the whole call faster at every
  token count measured: a FlyDSL fused MoE by 8.2% at 40 tokens, 8.3% at 112, 8.1% at 893 and 5.0% at 2732, aiter's
  `fused_moe` by 1.6% at 40, 6.3% at 112, 4.0% at 893, 2.2% at 2732 and 2.5% at 9397 *(field, E49)*. With 448 of 896
  experts local the FlyDSL call made no difference at 112 tokens (1.0%), though its sort alone ran 1.51× faster
  *(field, E49)*. The sort alone gains more than the call (FlyDSL's sort 1.16–1.80×), and aiter's own sort can lose:
  at 40 tokens it took 15.8 µs sized locally against 10.6 µs sized globally, because at 113 experts it takes its
  one-kernel path *(field, E49)*. Time the whole call when you change the expert count, and expect little once half
  the experts are local. The remap ran outside the timed call; inside the sort, a global → local table in LDS with
  −1 dropping a route to another rank's expert does it (§ Unverified records).
- **Sorted ids staged in LDS, used twice.** `moe_gemm_2stage` loads the block's sorted ids into LDS once and
  reads them for the A gather and again for the output scatter. The gather and scatter layouts read up to
  `256 / (tile_k / 16)` rows, more than BM when BM is small (the tiles used at a few tokens), so every readable
  slot is first seeded with the
  out-of-range id M — the buffer bound drops those accesses — before the real ids are written; an unseeded slot
  decodes to token 0 and piles garbage onto it (`gemm1.py:412-423`).
- **Exit on the raw id, then race the remap against the hardware order.** `mxfp_moe` tests `bx < bound` first; only
  then does it map `bx` through a bijection over `[0, bound)` that gives each of the 8 XCDs a contiguous slice of the
  tile order, followed by an M-group swizzle of `xcd_swizzle` blocks. Stage 1 does this only when `xcd_swizzle > 0`
  (off by default); stage 2 always applies the XCD part. Remapping before the exit would put all dead ids on one XCD
  (`grouped_group_mapping.md` §4). Whether the remap pays depends on how many M-blocks are live and on the tile. On
  aiter's FlyDSL stage 1 of an fp8 × MXFP4 SiTUv2 fused MoE (model dim 3584, top-16), a bijection over the valid
  M-blocks with M-groups of 4, exit first, against the hardware order: with all 896 experts local (inter 384) it was
  1.4% faster at 16 tokens, 6.1% at 2732 (tile 64×256×128) and about 2× faster at 9397 and 16384 tokens with tile
  64×128×256 (979.2 → 505.4 µs, 1511.2 → 789.8 µs; 2716 of 3245 and 4517 of 4992 M-blocks valid); at 112 and 893
  tokens the two were within the run-to-run spread *(field, E50)*. With 112 of 896 experts local (inter 3072), where
  95 of 953 to 338 of 3246 padded M-blocks are valid, it was 13–21% slower at 112, 2732 and 9397 tokens *(field,
  E50)*. The dense case is `../gemm/small_m.md` §6.
- **aiter's mixed builders remap tiles across XCDs before the validity test, and not one-to-one.** The remap runs
  over the padded bound, not `num_valid_ids` (`mixed_moe_gemm_2stage_common.py:540-574`, stage 2 :3741), the test
  `bx_m < num_valid` comes after it (:727, :3966), and with `num_workgroups // 8` per XCD the last `grid % 8` tiles
  get no workgroup. On the stage 1 above (M-groups of 4) the bijection over the valid M-blocks beat it at every
  place: by 3.0% at 16 tokens, 6.5–27% at 112–16384 tokens with 896 experts, and 4.1–5.4× with 112 of 896 local
  *(field, E50)*. Against the hardware order aiter's remap lost 9.9–20% at 112–2732 tokens and 4.9–6.5× with 112 of
  896 local, but was 1.76× and 1.80× faster at 9397 and 16384 tokens with tile 64×128×256 *(field, E50)*: there any
  M-grouped order beats the hardware one. Under expert parallelism do not use its `xcd_swizzle` as it is.
- **A persistent stage 2 capped at the CU count lost to one tile per workgroup.** `mxfp_moe` (MXFP4-out epilogue
  only, `gemm2.py:105`; aiter's copy also for the plain non-atomic one) and `moe_2stage_a16wmix` (optional) can launch
  `min(work, NUM_CU)` workgroups when the padded upper-bound work exceeds `4 · NUM_CU`, and stride through
  `[0, bound)` by the grid (`mxfp_moe/gemm2.py:315-319`, `a16wmix/gemm2.py:495-505`), with a barrier at the top of the
  loop between the previous tile's epilogue LDS and the next tile's A DMA (`a16wmix/gemm2.py:630-641`). On aiter's
  copy of the `a16wmix` stage 2 (bf16 × MXFP4, atomic, tile 32×256, 896 experts, top-16, model dim 3584, inter 384)
  that form was 2.2–2.3× slower than one tile per workgroup over the padded grid at 16–893 tokens and 1.9× at 9397,
  and 1.3–1.4× slower with 112 of 896 experts local (inter 3072) at 112 and 2732 tokens, where the padded grid held
  12,656–78,316 tiles, most of them empty *(field, E51)*. Workgroups that exit at once cost almost nothing, so the
  over-launch is not the cost to remove. A persistent loop with no barrier between tiles (`../gemm/grid_pricing.md`
  §10, a dense GEMM) was not measured on a MoE stage 2.
- **The non-persistent atomic stage 2 streams its weights near HBM speed only while routes per expert are few.**
  Counting each touched expert's w2 and scales once, aiter's port of `mxfp_moe`'s fp8 × MXFP4 stage 2 moved 5.6 / 5.9 /
  5.0 TB/s at 16 / 112 / 893 tokens over 896 experts (0.3–16 routes per expert) and 5.9 TB/s at 112 tokens over 112
  local experts, but 3.6 TB/s at 2732 tokens over 112 local (49 routes per local expert); the `a16wmix` stage 2 moved
  4.6–5.2 TB/s at 16–893 tokens and 0.78 TB/s at 9397 (168 routes per expert) (top-16, model dim 3584, peak 8 TB/s)
  *(field, E51)*. Past a few tens of routes per expert the tile and the atomic epilogue, not HBM, set its time.
  FlyDSL's `mxfp_moe` applies the XCD remap above to it to balance HBM channels (`gemm2.py:262-289`).
- **Mask the padding rows out of the atomic scatter.** Padding ids decode to token M (above), so their atomics all
  land on one row. On aiter's copy of the `a16wmix` stage 2 (bf16 × MXFP4, 896 experts, top-16, inter 384) letting
  them through cost 13.2× at 16 tokens (34.3 → 451.9 µs), 13.6× at 112, 7.0× at 893 and 2.0× at 9397; with 112 of 896
  experts local (inter 3072) 2.4× at 112 and 1.23× at 2732 *(field, E51)*: the cost follows the padding share of the
  sorted rows. FlyDSL 0.3.2 dropped the guard silently when its helper lacked `@flyc.jit`
  (`moe_2stage_a16wmix/gemm2.py:39-41`); FlyDSL 0.5.0 refuses to trace that form.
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

- **FlyDSL's switch fires early: key it on blocks per expert, not on total blocks.** `mxfp_moe` stage 1 (its BM-32
  variant) streams B non-temporally at small M and switches to cached loads once total M-blocks ≥ experts
  (`host.py:125-138`). Weights are reused only when one expert has two M-blocks (more than tile-M rows per expert,
  §8). On aiter's MXFP4 fused MoE stage 1 (whole call timed), with exactly one M-block per expert non-temporal
  weights still won: by 4.8% at 512 tokens and 8.6% at 1024 (hidden 6144, 128 experts, top-4, inter 768, 128
  blocks) and 4.5% at 2048 tokens (hidden 4096, 513 experts, top-11, inter 512, 516 blocks); below one block per
  expert (513 experts at 128 tokens, 476 blocks) by 5.4%; cached won by 3.4% at 1.47 blocks per expert (128 experts,
  2048 tokens, 188 blocks) *(field, E52)*. Between 1 and 1.5 blocks per expert, race both. Those inputs routed
  evenly, one block per expert exactly; a served batch is skewed and repeats blocks at fewer tokens. On dense small-M
  GEMMs the B policy also coupled with the K tile (`../gemm/small_m.md` §6).
- **aiter's mixed stage 2 ignores the tuned row's `b_nt`.** Its fp4 and fp8 stage-2 builder takes `b_nt` and drops
  it, so a row named `_bnt2` loads w2 cached like `_bnt0` (the source, and two ways to restore it:
  `../flydsl/moe.md` § grouped_sorted_tokens §4). *(field, E46)* On an MXFP4 fused MoE (hidden 6144,
  128 experts, top-4, inter 768, an atomic stage 2 that asks for `b_nt` 2 up to 1024 tokens and 0 above), the whole
  call at 512 tokens took 217.5 µs with `nt` on the w2 loads and 256.8 µs without (1.18×); at 3112 tokens, where it
  asks for 0, 359.2 and 358.5 µs.
- **Non-temporal is a property of each load, not of the operand.** *(field, E8)* Choosing per M-block — cached when a
  neighbour in sorted order has the same expert (`sorted_expert_ids[blk ± 1] == expert`), non-temporal otherwise —
  gained 1.82% over all-non-temporal on an a4w4 score over 8–128 tokens. Conditions:
  - same-expert neighbours need not share an XCD: with the hardware XCD order adjacent M-blocks of an N-fastest grid
    are `grid.x` workgroups apart, on one XCD only when `grid.x` is a multiple of 8, yet on aiter's mixed MXFP4
    stage 2 (hidden 7168, 33 experts, top-9, inter 2048) cached w2 beat non-temporal by 3.3% at 128 tokens and 8.3%
    at 256 with `grid.x` 28 (tile-N 256, neighbours 4 XCDs apart), against 4.9% and 8.2% with `grid.x` 56 (tile-N
    128) *(field, E53)*; the MALL is shared by all XCDs. Do not choose tile-N for this;
  - one neighbour on each side is enough: in a run of two or more same-expert blocks, every block has one;
  - compile the branch only when the host knows a repeat is possible (tokens > block M): the if/else duplicates
    the GEMM body, and *(field, E9)* small batches that could not repeat a block paid up to 2.1% for it.
- **A skip-the-block bound can underestimate reuse.** *(field, E10)* A probe that skipped the repeated blocks bounded
  the gain at 1.0 µs at 64 tokens and 9.9 µs at 128; the cached version saved 1.82 µs at 64 tokens, beyond the
  bound, but 6.66 µs at 128, under it.
- **Keep loads cached where several waves read parts of one 128 B line.** In a FlyDSL microbenchmark streaming 4-byte
  buffer loads once (1024 workgroups of 4 waves), non-temporal loads whose lines were split across the 4 waves ran
  1.54× slower than cached over 512 MiB and 1.95× over 64 MiB; read whole by one wave's load they were 9.2% and 2.8%
  faster *(field, E54)*: the lane-to-line map decides, not the load width. Scale loads are the usual split-line
  case, but marking the w2-scale loads non-temporal on aiter's mixed MXFP4 stage 2 (w2 itself non-temporal) made no
  difference at any of 6 places, 16–3112 tokens (hidden 6144, 128 experts, top-4, inter 768; 33 experts, top-9, inter
  2048) *(field, E55)*: it costs only where the scale traffic matters. A and its scales stay cached as well — all the
  N-blocks of a row share the A tile.
- **Dead alternatives.** On aiter's mixed MXFP4 stage 2 with w2 non-temporal (whole call, 512 tokens on 128 experts
  top-4; 16 and 256 tokens on 33 experts top-9), one workgroup walking two M-blocks of an expert (turning
  cross-workgroup reuse into same-workgroup reuse) was 1.7%, 3.7% and 8.7% slower than one M-block per workgroup;
  aiter's XCD swizzle with group 1 was 10.8%, 2.5% and 11.7% slower than the hardware order; bypassing L1 (`sc0`/GLC)
  on cached w2 loads made no difference at any of the three: the reuse is across CUs *(field, E55)*.

In FlyDSL: `../flydsl/moe.md` § grouped_sorted_tokens §4.

## 5. Tile-M equals the sort unit

- Each sorted block holds one expert's rows. A stage-2 tile-M smaller than the block splits it into several M-tiles,
  and every M-tile streams the expert's weight slab again: weight traffic ∝ M-tiles × N-tiles × (tile-N · K bytes).
  On an MXFP8 × MXFP4 SiTUv2 fused MoE (model dim 3584, inter 3072, 112 of 896 experts local, top-16, atomic stage 2),
  tile-M 32 inside a 64-row sort unit (2 M-tiles per block) made the whole call 15.3% slower than tile-M 64 at 128
  tokens, 14.3% at 512, 12.0% at 2048 and 9.5% at 8192 (2.3–146 routes per local expert) with cached weights, and
  18.8–22.9% slower with non-temporal weights *(field, E56)*.
- **Tile-M and the B cache policy move together.** On that MoE non-temporal weights lost on the split tile at every
  count: 5.7%, 5.1%, 4.6% and 16.0% at 128 / 512 / 2048 / 8192 tokens. With tile-M equal to the unit they gained 1.8%
  at 512 and 1.5% at 2048 tokens (9.1 and 36.6 routes per local expert), made no difference at 128 (2.3), and lost
  6.0% at 8192 (146), where an expert spans several sort blocks that re-read its slab *(field, E56)*. A 256-deep K
  tile against 128 made no difference in any of 12 comparisons (within 0.7%) *(field, E56)*. Mark weights
  non-temporal only where each weight byte is read once, and sweep tile-M and the B policy as one axis.
- A tile-M larger than the sort unit is not available when the unit must be a multiple of tile-M; to try one,
  change the sort unit with it. On the MoE above, unit and tile-M 32 beat unit and tile-M 64 by 3.6% at 128 tokens
  and 2.5% at 512 (2.3 and 9.1 routes per local expert) and lost by 11.5% at 2048 and 10.9% at 8192 (36.6 and 146)
  *(field, E56)*.
- **Skip the padding rows a capped sort leaves.** On an MXFP8 × MXFP4 SiTUv2 fused MoE (model dim 3584, inter 384,
  896 experts, top-16) whose sort caps each 32-row block at 16 routes, a 16-row stage-2 tile strided 32 rows made the
  whole call 1.2% faster than the 32-row tile at 8 tokens (49.5 against 50.1 µs at tile-N 128, the same at tile-N
  256) and no different at 16 and 32 tokens (0.4–0.9%); skipping stage 1's MFMAs on the padding rows made it 1.7%
  faster at 8 tokens and 2.5% at 16, and no different at 32 (0.9%) *(field, E57)*. A 16-row tile can be strided only
  where its scale layout allows: in aiter's MXFP4 stage 2 a 16-row tile owns a whole 32-row scale chunk, and
  unstrided it computes wrong output.

## 6. Stage 2: atomics or split + reduce

- **`moe_gemm_2stage`: atomics by output dtype, or partials and a reduce** (`gemm2.py:595-619`). f16 packed (half2)
  atomics are fast but can overflow to ±inf; bf16 uses buffer atomics; f32 scalar atomics are slower and avoid the
  overflow. The non-atomic form writes per-(token, slot) partials, and a separate reduce kernel sums them over a
  (tokens, model_dim blocks) grid (`moe_reduce.py:164-203`).
- **Race the atomic stage 2 against route rows + a reduce: stage 2's K and the token count decide, not the local
  route count alone.** On an fp8 × MXFP4 SiTUv2 fused MoE (model dim 3584, top-16, whole call, only stage 2's
  epilogue swapped), with inter 3072 the atomic bf16 stage 2 won at every place: MXFP8 route rows + reduce took 9.3%
  longer at 893 tokens, 20.8% at 2732 and 24.1% at 16384 with 2 local routes per token (112 of 896 experts local),
  9.2% at 2732 with 8 (448 local), and 1.1–1.7% at 2732 and 16384 with all 16 local *(field, E58, E59)*. With inter
  384 and all 16 routes local, MXFP8 rows + reduce won by 21.9% at 2732 tokens (418.3 against 510.1 µs) and lost by
  3.3% at 893 *(field, E58)*. Route rows add a write and a re-read of tokens × local routes × model dim: a large share
  of the call when K (the inter dim) is small and tokens are many. bf16 route rows took 3.6–19% longer than MXFP8
  rows at every place, and longer than atomics everywhere but inter 384 at 2732 tokens *(field, E58, E59)*. MXFP8
  rows cost accuracy: 31.4 dB output SNR against 53–54 dB for the atomic and bf16-row forms (112 of 896 local)
  *(field, E58)*.
- **Keep packed atomics coalesced.** FlyDSL's stage 2 keeps the CShuffle layout channel-major (32 lanes walk
  contiguous channels of one row) and `e_vec = 2` on the atomic path, so the 32 lanes cover 64 contiguous
  channels; its note puts the wider form at 4.25× the atomic traffic and 4.8× slower (`gemm2.py:434-443`).
- **Atomics are not bit-reproducible; route rows with a fixed-order reduce are.** On the SiTUv2 MoE at 2732 tokens a
  repeat call on the same inputs changed 3.66 M of 9.79 M bf16 output elements with 16 local routes per token (896
  experts, inter 384) and 0.21 M with 2 (112 of 896 local, inter 3072); both reduce forms were bit-identical in all
  21 calls *(field, E60)*. Gate atomics on a tolerance against an independent reference (`../gemm/correctness.md`
  §8). A fused MoE whose accuracy bar is a bound, here output SQNR ≥ 13 dB, can use atomics; an op whose output must
  be bitwise reproducible needs the reduce form. A port's equivalence is judged by SQNR (`few_tokens.md` §3). The
  FlyDSL MoE kernels of the case pages use both forms, some switching with the token count; a kernel's case page
  (`../cases/INDEX.md`) says which form runs at each token count.

In FlyDSL: `../flydsl/moe.md` § grouped_sorted_tokens §6.

## 7. The small kernels around the GEMMs

- **Price sorting and quantization kernels by launching them again** (`grouped_measurement.md` §6), on the
  per-kernel CUDA-graph timer with a flush per call. On an a4w4 FlyDSL fused MoE (model dim 6144, 257 experts,
  top-9, inter 256), launching aiter's two-kernel sort once more cost 4.1–4.2 µs per sort kernel at 8–128 tokens,
  about a near-empty kernel node (3.9–4.0 µs), and 6.9 µs per kernel at 1024 tokens and 6.0 at 4096 (four kernels
  there), where the sort does work; 4.4 µs at 64 tokens on 513 experts (top-11, model dim 4096, inter 512) *(field,
  E61)*. As a share of the call that is 20% at 8 tokens (41.9 µs), 6.5% at 64, 2.3% at 128 and 3.0–4.0% at
  1024–4096 *(field, E61)*. Removing a whole kernel saves at least that ~4 µs node; trimming work inside a kernel near
  the floor saves at most its time above it (`few_tokens.md` §1–§2, `../gemm/small_m.md` §1). FlyDSL v0.3.2's
  mid-size sorting path runs two kernels (`moe_sorting_kernel.py:12-14`).
- **A prologue launch is a few percent of a call; its share is largest at few tokens.** On an MXFP4 fused MoE (513
  experts, top-11, model dim 4096, inter 512), one launch for the route sort, token quantization and output zeroing
  took 4.9 µs at 16 tokens, 5.6% of the three-launch call, and 5.5 / 6.2 / 6.9 / 8.3 / 9.7 µs at 88 / 176 / 256 / 320
  / 512 tokens, 2.4–3.4% *(field, E47)*: folding it into stage 1 can hide at most that work, plus its launch.
- **Or fold the per-token kernels into the sort launch.** Token quantization and the sorted-scale scatter as extra
  sort blocks remove their two nodes. On the 257-expert MoE above two small nodes cost 8.3 µs at 8 tokens, 8.1 at 64
  and 8.4 at 128, 8.8 µs at 64 tokens on 513 experts, and 13.8 µs at 1024 tokens, where they do work *(field, E61)*:
  a fold saves that minus what its extra blocks add to the sort launch, which was not measured.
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
- Decide on paired, interleaved rounds in one process, and repeat in fresh processes. On the flushed CUDA-graph
  timer (fp8 × MXFP4 SiTUv2 fused MoE, 112 of 896 experts local, 8–16384 tokens) the same arm under two labels read
  within 0.11%, and identical code moved 0.04–0.32% between three processes *(field, E62)*: treat a gap under 1% as
  no difference, and time both arms together rather than against a recorded number.
- Cover several batch sizes, from a few tokens (one M-block per expert, non-temporal B) to above
  `experts · tile-M / top-k` tokens (over tile-M rows per expert: repeated blocks, cached B); the policy flips
  between them. On that MoE (model dim 3584, inter 3072, top-16, whole call) non-temporal W1 and W2 won at 8–2732
  tokens (0.1–48.8 rows per local expert, at most one M-block of 32 or 64 rows): W1 by 2.4% at 8 tokens and 2.9–5.5%
  at 112–2732, W2 by 1.1% at 8 and 2.4–3.2% at 112–2732. Cached won from 4096 tokens (73 rows, two 64-row blocks) to
  16384 (293 rows): non-temporal W1 cost the call 2.9% at 4096 and 17.5–19.9% at 6144–16384, W2 3.1–4.3% *(field,
  E62)*. The flip lay between 49 and 73 rows per local expert, about one tile-M of rows; total M-blocks ≥ experts
  does not mark it.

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

- §2. *(field, E25)* Sorting over the local experts with a global → local table in LDS, −1 dropping a route to
  another rank's expert, cut 11–16 µs per call at 8–16 tokens.
- §2. **Under expert parallelism, cap that grid.** The bound counts every route and every global expert's padding, so
  most rows exit. *(field, E37)* On an fp8 × MXFP4 stage 1 at 9397 and 16384 tokens, 1.25 × the expected local
  M-blocks + one per local expert, with an 8-row tail launch striding over the rest, cut 4.3–4.9%; the same cap as
  a stride loop in one kernel (202 → 264 VGPRs) ran 17–20% slower.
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
- §4. *(field, E38)* On an fp8 × MXFP4 stage 1 at 9397 and 16384 tokens, a software L2 prefetch of the weights (a
  one-dword touch load per lane, 2–3 K steps ahead) lost 7.5–9.4%.
- §4. **Warming stage 2's weights from an earlier launch.** *(field, E28)* Spare stage-1 workgroups reading w2 slowed
  stage 1 more than stage 2 sped up at every share of w2 tried (¼: +7.6 against −2.6 µs at 8 tokens).
- §6. **Where the accuracy bar is a bound on output SQNR, the route rows can be MXFP4.** Stage 2 packs each row to e2m1
  with an E8M0 scale per 32 (`v_cvt_scalef32_pk_fp4_bf16`), the reduce unpacks it (`v_cvt_scalef32_pk_f32_fp4`). With
  all 16 routes per token local, rows shrank 3712 → 1920 B, the reduce 190 → 104 µs at 16384 tokens, and the call
  gained 10.35%; the output read 17.97 dB SQNR against the fp8-row kernel's, against a 13 dB bound *(field, E39)*.
- §6. **Keep the reduce its own launch on the same stream.** Folding it into stage 2, the last workgroup of a token to
  arrive on an atomic counter summing its rows, took stage 2 from ~305 to 526–547 µs against a 62 µs reduce; the
  reduce on a second stream, overlapping stage 2, made the call 0.6–1.8% slower *(field, E40)*.
- §7. *(field, E15)* Shortening the loops inside one sorting phase moved a MoE score by 0.03%, inside the noise;
  merging two sorting phases into one kernel gained 1.08%.
- §7. One wave per expert instead of one workgroup each (936 → 152 workgroups) took a sort kernel from 7.3–7.8 to
  6.5 µs, +0.54% of the MoE call *(field, E20)*; deleting phases took another from 7.65 to 5.32 µs against a 4.4 µs
  floor *(field, E32)*.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. `aiter fork rev ?`: the GLM-5.2 runs used a fork of aiter, at a commit their
records do not give. The Kimi-K3 runs installed FlyDSL 0.3.2.

- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage 2 alone, tile-N 64 / 128 / 256: 33.28 / 34.53 / 35.56 µs at n_tokens 4 (0.55 routes per expert), 54.40 / 56.51 / 58.57 at 16 (2.2), 67.44 / 69.49 / 73.35 at 64 (8.9), 70.73 / 71.55 / 75.91 at 128 (17.7), 107.82 / 102.29 / 100.52 at 256 (35.5), 160.72 / 148.33 / 142.03 at 512 (70.9); same-arm control 1.0001 (a4w4 MXFP4 × MXFP4 FlyDSL fused MoE in aiter's 16×16 preshuffle, model dim 6144, 65 experts, top-9, inter 2048; atomic stage 2, tile-M 32, K 2048 split over 2 workgroups) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage 1 K split 2 ways across the waves of a block (`k_wave` 2) against the whole K per block: 508.15 against 468.92 µs for the whole call (1.0838); same-arm control 1.0001; `k_wave` 2 gave non-finite output at 16 and 2048 tokens and −30.5 dB at 1536 against the unsplit kernel, bit-identical at 2732 (fused MoE SiTUv2, MXFP8 activations × MXFP4 weights, 896 experts, top-16, model dim 3584 = stage-1 K, inter 384, stage 1 64×128×256, n_tokens 2732) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_3.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call, stage-1 grid N-fastest (hardware order) against M-fastest: 93.29 / 92.88 µs at n_tokens 16, 291.74 / 294.27 at 128, 355.37 / 363.00 at 893 (1.0214), 418.88 / 422.74 at 1536, 480.31 / 484.15 at 2732; same-arm control 1.0001; outputs within the order of the bf16 atomics of each other (fused MoE SiTUv2, MXFP8 × MXFP4, 896 experts, top-16, model dim 3584, inter 384, 6 stage-1 N tiles, stage 1 32×128×256 up to 893 tokens and 64×128×256 above) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_4.py
- E7 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=1 pair per tile-N, same batch, MoE decode score] stage 2's fp4 A tile packed at its real width (16 → 8 KB of LDS per workgroup): 1.10187 against 1.10077 at tile-N 64, 1.09246 against 1.09149 at tile-N 128 (GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E8 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=3 pairs, same-batch interleaved A/B, MoE decode score] B cached on M-blocks with a same-expert neighbour and non-temporal elsewhere, against all non-temporal: 1.11075 → 1.13092 (+1.82%), every pair positive (A 1.11089 / 1.10991 / 1.11146, B 1.12989 / 1.13224 / 1.13064) (GLM-5.2 TP4/EP4 a4w4 MoE decode, stage 1 and stage 2)
- E9 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=?, MoE decode score, before and after the host gate] compiling the branch for every batch size cost +1.76 µs (+2.1%) at 16 tokens and +0.35 µs at 8; with the host gate both returned to the baseline (GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E10 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=?, MoE decode score] a probe that skipped the repeated blocks scored 1.13649, a bound of +2.11% (64 tokens −1.0 µs, 128 tokens −9.9 µs); the cached version moved 64 tokens 176.13 → 174.31 µs and 128 tokens 211.37 → 204.71 µs (GLM-5.2 TP4/EP4 a4w4 MoE decode)
- E15 [2026-09, gfx950, FlyDSL ?, aiter fork rev ?, N=3 pairs for the merge, same-batch interleaved, MoE decode score under graph replay] launching one sorting phase once more cost +2.29 µs at 64 tokens and +2.41 µs at 128; subtractive probes that shortened its loops read +0.03% each; merging the two phases into one kernel took the score 1.0982 → 1.1124 (+1.08%), every pair positive (GLM-5.2 TP4/EP4 a4w4 MoE decode sorting)
- E20 [2026-10, gfx950, FlyDSL 0.3.2, N=1 (median of 30 calls per arm), per-kernel Kineto time, 1 GiB read flush before each call] a fused MoE sort + MXFP8 quant kernel, one 512-thread workgroup per expert against one wave per expert (8 per workgroup): 936 → 152 workgroups at 40 tokens, 7.26–7.78 → 6.52 µs; 1008 → 224 at 112 tokens, 8.78 → 7.88 µs; that change, which also moved the output zeroing to the kernel start, gained +0.54% (one-sided 95% bounds +0.53…+0.54%, 8 of 8 token counts up) on the whole call under the run's graph timer (896 experts, top-16, model dim 3584, inter 384)
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call, stage-1 tile order XCD-local (M-block 8s + x takes every N tile on XCD x) / hardware order / aiter `xcd_swizzle` 8: 93.57 / 93.30 / 92.67 µs at n_tokens 16, 289.54 / 291.73 / 301.57 at 128, 349.06 / 355.31 / 399.62 at 893, 411.72 / 418.78 / 461.32 at 1536, 468.97 / 480.19 / 555.24 at 2732; same-arm control 1.0001 (fused MoE SiTUv2, MXFP8 × MXFP4, 896 experts, top-16, model dim 3584, inter 384, 6 stage-1 N tiles) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_2.py

E25–E28: a8w4 SiTUv2 fused MoE, 112 of 896 experts local, top-16, model dim 3584, inter 3072, at 8 / 12 / 16 / 24 / 32
tokens; the ruler is the per-kernel CUDA-graph timer (`../gemm/measurement.md` §1), median of the readings.

- E25 [2026-10, gfx950, FlyDSL 0.3.2, N=1, per-kernel CUDA-graph timer] sort over the 112 local experts against over 896 with the mask: 70.1 / 86.9 / 126.7 → 58.9 / 73.9 / 110.9 µs at 8 / 12 / 16 tokens, one-shot sort on both sides; 156.2 → 138.6 and 207.3 → 189.7 at 24 / 32, where it also replaced the two-kernel sort
- E26 [2026-10, gfx950, FlyDSL 0.3.2, N=? pairs, per-kernel CUDA-graph timer, the kept version beside the one before it, remeasured] stage-2 refills of padding rows pointed past the A buffer (prologue preload unchanged): +1.02% [+0.92, +1.13], 5 of 5 cases up; 44.23 / 59.79 → 43.34 / 58.77 µs at 8 / 12 tokens, level at 16–32
- E28 [2026-10, gfx950, FlyDSL 0.3.2, N=1, probe with random inputs, torch profiler, cache flushed per call] w2 DMA'd from 512 extra stage-1 workgroups: stage 1 / stage 2 at 8 / 16 / 32 tokens 36.9 / 19.0, 71.1 / 37.0, 114.7 / 60.0 µs without; with ¼ of w2 44.5 / 16.4, 82.6 / 30.1, 137.9 / 44.9; with all of it 61.4 / 12.7, 127.6 / 24.2, 203.9 / 41.6
- E31 [2026-10, gfx950, FlyDSL 0.3.2, N=3 pairs, Kineto median over 40 calls, L2 flushed per call] stage 2 (BM 32, BN 128, fp8 A read by sorted row, ~4.5% of 32-row tile rows real) with the padding rows' A DMA sent out of range: 57.0 against 58.7 µs at 40 tokens; 79.6 against 79.9 at 112 with BN 256. Stage 1 (padding gathers token 0) with padding rows pointed out of range, graph medians of 3: 151.9 against 152.8 µs at 112 tokens, equal at 40, 60, 96 (EP8 fp8-activation × MXFP4 SiTUv2 fused MoE, 896 experts, top-16, inter 384, model dim 3584)
- E32 [2026-10, gfx950, FlyDSL 0.3.2, N=3, median of graph-replay kernel times, L2 flushed per call] one-launch sort + token-quant kernel at 112 tokens: 7.65 µs; its column scan deleted 5.96; only loads, quant and zeroing kept (wrong outputs) 4.4; after replacing the scan with per-expert bitmasks (LDS atomic OR, popcount), one packed prefix sum, batched lookups and loads hoisted before stores: 5.32 µs (6.29 → 5.04 at 40 tokens); that change, with a 0.24–0.56 µs stage-1 change, paid +0.97% (one-sided 95% +0.90 … +1.03%, 8 of 8 token counts) (EP8 fp8-activation × MXFP4 SiTUv2 fused MoE, 896 experts, top-16, inter 384, model dim 3584)
- E37 [2026-10, gfx950, FlyDSL 0.3.2, N=1–3 per arm, the run's bench harness, whole call, n_tokens 9397 / 16384] stage-1 grid capped at 480 / 752 M-rows (from 3245 / 4992) with an 8-row tail launch: 0.863 / 1.345 ms (re-run 0.862 / 1.352) against 0.902 / 1.414 uncapped; the same cap as `scf.for` over the blocks inside the kernel: 1.054 / 1.693 ms, 202 → 264 VGPRs, 0 spills; folding the tail into the capped kernel later lost again (stage 1 679.6 / 987.8 against 584.3 / 899.6 µs; 292 VGPRs, 0.856 / 1.328 against 0.750 / 1.166 ms) (fused MoE SiTUv2, fp8 × MXFP4, 112 of 896 experts local, top-16, model_dim 3584, inter 3072, BM 64)
- E38 [2026-10, gfx950, FlyDSL 0.3.2, N=1–2 per arm, the run's bench harness, whole call, n_tokens 9397 / 16384] w1 touched two steps ahead: 0.817 / 1.253 against 0.7497 / 1.1655 ms; one LDS-DMA dword per lane three steps ahead into a dummy slot: 0.8205 / 1.2639 (with sc1 0.8213 / 1.2631) against 0.7500 / 1.1664; one line per wave (diagnostic) 0.7534 / 1.1726; a B-hot oracle bounded the possible gain at 0.6708 / 1.0933 (fp8-activation × MXFP4 SiTUv2 fused MoE, 896 experts, top-16, inter 384, model dim 3584, stage 1 at 64×256, two waves per SIMD)
- E39 [2026-10, gfx950, FlyDSL 0.3.2, N=? pairs, ablation ladder row (recorded) on the per-kernel CUDA-graph timer; per-kernel torch.profiler medians, one session] stage-2 route rows packed to e2m1 with an E8M0 scale per 32 (`cvt_scalef32_pk_fp4_bf16`) and unpacked in the reduce, in place of fp8 rows: +10.35% (one-sided 95% +10.30 … +10.40%, 2 of 2 cases); rows 3712 → 1920 B; reduce 107.7 / 189.5 → 57.7 / 104.1 µs and stage 2 312.4 / 497.7 → 277.9 / 447.1 µs at 9397 / 16384 tokens; output 17.97 dB SQNR against the fp8-row kernel's, the accuracy check passed; a torch emulation put the noise e2m1 rows add at 18.15 dB with each scale's exponent that of the block amax minus 2 (15.85 dB with minus 1), against the 13 dB bound (fused MoE SiTUv2, fp8 activations × MXFP4 weights, TP: 896 experts, top-16, model dim 3584, inter 384)
- E40 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, torch.profiler kernel times (fold, 9397 tokens only) and per-call sums (streams)] fold: incumbent stage 2 300–309 µs plus a 61.5 µs reduce; stage 2 with a per-(token, N-tile) agent-scope atomic counter whose last arriver sums the 16 fp4 rows in slot order 526–547 µs, counters and sc1 stores without the sum 364, counters alone 345; two streams (stage 2 and the reduce, overlap seen in the trace): 818.0 → 833.1 µs at 9397 and 1267.5 → 1275.1–1278.4 µs at 16384, stage 2 about 508 µs during the overlap against 425 alone (same MoE as E39)
- E44 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage 1 alone, K split 2 ways across wave groups (`k_wave` 2, 4 waves) / no split (2 waves) / 4 ways (8 waves): 56.49 / 59.53 / 60.88 µs at n_tokens 16, 147.94 / 147.96 / 159.23 at 88, 169.16 / 170.01 / 182.07 at 176, 171.34 / 170.97 / 184.35 at 256, 172.57 / 172.78 / 186.55 at 320, 174.83 / 177.16 / 193.19 at 512; whole three-launch call, 2-way / no split: 88.22 / 91.15 µs at 16, 284.38 / 286.68 at 512, within 0.25% at 88–320; same-arm control 1.0000 (MXFP4 FlyDSL fused MoE, 513 experts, top-11, model dim 4096 = stage-1 K, inter 512, 32-row expert blocks, stage-1 tile 32×64) check: checks/structure__fused_moe_launch_count/check_2.py
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=60 rounds, one process, the two builds alternating (order swapped on odd rounds), a 1 GiB write before each call, CUDA-event time of the whole call (sort, quantization, stage 1, stage 2), median per build; inputs drawn at random within the op's value ranges] a FlyDSL MXFP4 fused MoE with `cache_modifier=b_nt` on the stage-2 w2 load (stage-2 `b_nt` 2 at n_tokens ≤ 1024 and 0 above) against the same kernel without that argument: n_tokens 512 217.5 against 256.8 µs; n_tokens 3112 359.2 against 358.5; the two builds' outputs differed by no more than the first build's own run-to-run difference (its stage 2 adds atomically) (MXFP4 fused MoE, clamped swiglu, weights in aiter's 16×16 preshuffle, hidden 6144, 128 experts, top-4, inter 768)
- E47 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] the prologue launch (route sort, token quantization, zeroing the output) alone: 4.93 / 5.54 / 6.21 / 6.91 / 8.27 / 9.67 µs at n_tokens 16 / 88 / 176 / 256 / 320 / 512, 5.59 / 2.39 / 2.37 / 2.55 / 2.97 / 3.40% of the three-launch call (MXFP4 FlyDSL fused MoE, 513 experts, top-11, model dim 4096, inter 512) check: checks/structure__fused_moe_launch_count/check_2.py
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage 2 alone, padding rows' A loads sent past the A buffer (read zero) / mapped to route row 0: 33.31 / 33.27 µs at n_tokens 4 (0.55 routes per expert), 54.56 / 54.43 at 16 (2.2), 67.51 / 67.54 at 64 (8.9), 70.59 / 70.71 at 128 (17.7), within 0.2%; same-arm control 1.0003; outputs within the kernel's own SNR against aiter's (a4w4 MXFP4 × MXFP4 FlyDSL fused MoE in aiter's 16×16 preshuffle, model dim 6144, 65 experts, top-9, inter 2048; atomic stage 2, tile-M 32, tile-N 64) check: checks/moe__grouped_sorted_tokens__03_3_grid_shape_when_the_tokens_fill_only_a/check_5.py
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call sized by the local experts (topk_ids remapped to the local ids plus one discard slot, outside the timed window) against sized by the 896 global experts, global / local: FlyDSL fused MoE 1.0823 at n_tokens 40, 1.0827 at 112, 1.0807 at 893, 1.0495 at 2732; aiter `fused_moe` 1.0158 / 1.0630 / 1.0400 / 1.0222 / 1.0250 at 40 / 112 / 893 / 2732 / 9397; FlyDSL sort alone 1.80 / 1.73 / 1.39 / 1.27 / 1.16 at 40 / 112 / 893 / 2732 / 9397; aiter's sort alone 10.65 against 15.79 µs at 40 (0.6731), 1.10–1.28 elsewhere; with 448 of 896 local at 112 tokens the FlyDSL call 1.0100 (runs a/a/tie), its sort 1.51, aiter's sort 1.20; same-arm controls 0.9991–1.0022 (fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, inter 3072, top-16, 112 of 896 experts local; sort unit 32, 128 at 2732, 64 at 9397) check: checks/moe__grouped_sorted_tokens__02_2_how_the_work_is_mapped/check_2.py
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=2, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage 1 alone, hardware order / bijection over the valid M-blocks with M-groups of 4 (exit first) / aiter's remap over the padded bound with M-groups of 4: 896 experts, inter 384: 54.88 / 54.13 / 55.68 µs at n_tokens 16 (tile 32×128×256), 173.90 / 174.48 / 191.15 at 112, 210.34 / 210.53 / 242.19 at 893, 254.17 / 238.56 / 303.21 at 2732 (64×256×128), 979.20 / 505.35 / 557.95 at 9397 (64×128×256), 1511.20 / 789.81 / 842.66 at 16384; hardware order against the bijection within the run-to-run spread at 112 and 893 (the second GPU named the other winner); 112 of 896 local, inter 3072: 189.42 / 225.79 / 934.56 at 112 (95 of 953 M-blocks valid), 300.06 / 339.92 / 1829.56 at 2732 (112 of 1239, tile 128×128×256), 528.74 / 641.25 / 3435.84 at 9397 (338 of 3246); same-arm controls 0.9946–1.0006 (aiter's FlyDSL mixed stage 1, fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, top-16) check: checks/moe__grouped_sorted_tokens__02_2_how_the_work_is_mapped/check_1.py
- E51 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] aiter's copy of the `a16wmix` stage 2 alone, one tile per workgroup over the padded grid / persistent min(work, 256) / padding rows not masked: 34.27 / 78.07 / 451.91 µs at n_tokens 16, 109.29 / 253.17 / 1491.75 at 112, 142.40 / 313.02 / 995.67 at 893, 841.97 / 1599.71 / 1689.38 at 9397 (896 experts, inter 384, tile 32×256×128, 12,656–78,316 padded tiles); 107.15 / 140.87 / 255.12 at 112 and 199.05 / 283.23 / 246.00 at 2732 (112 of 896 local, inter 3072, tile 32×256×256); w2 bytes of the touched experts over stage-2 time: fp8 × MXFP4 stage 2 (aiter's port of `mxfp_moe`'s) 5.61 / 5.90 / 5.04 TB/s at 16 / 112 / 893 (896 experts), 5.94 at 112 and 3.64 at 2732 (112 local); `a16wmix` 4.76 / 5.22 / 4.60 at 16 / 112 / 893, 0.78 at 9397, 5.19 at 112 and 3.29 at 2732 (112 local); same-arm controls 0.9998–1.0003 (bf16 or fp8 activations × MXFP4 weights, model dim 3584, top-16) check: checks/moe__grouped_sorted_tokens__02_2_how_the_work_is_mapped/check_3.py
- E52 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage-1 weight loads non-temporal against cached, whole call: 184.55 against 193.90 µs at n_tokens 512 (128 M-blocks for 128 experts), 190.50 against 206.34 at 1024 (128), 278.39 against 268.87 at 2048 (188 blocks, 1.47 per expert) (hidden 6144, 128 experts, top-4, inter 768); 267.02 against 281.43 at 128 (476 blocks), 392.59 against 410.19 at 2048 (516 blocks) (hidden 4096, 513 experts, top-11, inter 512); the inputs route evenly (aiter's MXFP4 fused MoE, FlyDSL stage 1 rows with only the non-temporal flag changed) check: checks/moe__grouped_sorted_tokens__04_4_cache_policy_on_the_weights/check_1.py
- E53 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] stage-2 w2 cached on every block / cached on repeated blocks only / non-temporal on every block, whole call: 198.46 / 197.05 / 211.53 µs at n_tokens 128 and 229.49 / 228.74 / 253.92 at 256 with tile-N 128 (`grid.x` 56); 217.98 / 222.13 / 227.84 and 248.53 / 253.81 / 277.54 with tile-N 256 (`grid.x` 28); same-arm control 1.0110 at 256 (aiter's mixed MXFP4 stage 2, hidden 7168, 33 experts, top-9, inter 2048, tile-M 32, 59 and 92 M-blocks) check: checks/moe__grouped_sorted_tokens__04_4_cache_policy_on_the_weights/check_4.py
- E54 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] 4-byte buffer loads streaming a buffer once, non-temporal / cached: lines read whole by one load 85.31 / 93.16 µs over 512 MiB and 13.03 / 13.40 over 64 MiB; lines split across the 4 waves 196.52 / 127.56 and 31.01 / 15.87; same-arm control 1.0002 (FlyDSL microbenchmark, 1024 workgroups of 4 waves) check: checks/moe__grouped_sorted_tokens__04_4_cache_policy_on_the_weights/check_5.py
- E55 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call, w2 non-temporal: w2-scale loads non-temporal against cached 0.9982–1.0046 at 6 places (n_tokens 512, 1024, 3112 on hidden 6144, 128 experts, top-4, inter 768; 16, 256, 2048 on 33 experts, top-9, inter 2048); two M-blocks per workgroup against one 183.01 / 179.96 µs at 512, 137.55 / 132.56 at 16, 238.28 / 219.19 at 256; aiter's XCD swizzle group 1 against the hardware order 199.18 / 179.96, 135.90 / 132.56, 242.85 / 219.19; `sc0` against plain cached w2 0.9992, 1.0001, 0.9984 (aiter's mixed MXFP4 stage 2, tile 32×128×256) check: checks/moe__grouped_sorted_tokens__04_4_cache_policy_on_the_weights/check_2.py
- E56 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call, stage-2 tile-M 64 in a 64-row sort unit / tile-M 32 in the same unit (2 M-tiles a block), cached weights: 345.36 / 398.06 µs at n_tokens 128, 399.08 / 456.19 at 512, 448.43 / 501.86 at 2048, 929.75 / 1018.35 at 8192; non-temporal weights: 342.26 / 420.80, 392.02 / 479.33, 441.76 / 524.96, 989.78 / 1182.74; K tile 256 against 128 within 0.997–1.007 in all 12 pairs; unit and tile-M 32 (stage 1 following): 333.00, 389.18, 500.06, 1031.57; same-arm control 1.0010 (FlyDSL fused MoE SiTUv2, MXFP8 activations × MXFP4 weights, model dim 3584, inter 3072, 112 of 896 experts local, top-16, atomic stage 2) check: checks/moe__grouped_sorted_tokens__05_5_tile_m_equals_the_sort_unit/check_1.py
- E57 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call, stage-2 tile-M 16 strided 32 against tile-M 32 on the 32-row blocks the sort caps at 16 routes: 49.46 / 50.09 µs at n_tokens 8 (tile-N 128), 49.84 / 50.45 (tile-N 256), 84.40 / 84.95 at 16, 138.66 / 139.93 at 32; stage 1 with / without the MFMAs on the padding rows skipped: 49.46 / 50.29 at 8, 84.40 / 86.49 at 16, 138.66 / 139.99 at 32; same-arm control 1.0006 (FlyDSL fused MoE SiTUv2, MXFP8 activations × MXFP4 weights, model dim 3584, inter 384, 896 experts, top-16) check: checks/moe__grouped_sorted_tokens__05_5_tile_m_equals_the_sort_unit/check_2.py
- E58 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call, atomic bf16 stage 2 / MXFP8 route rows + reduce / bf16 route rows + reduce: 896 experts, inter 384 (16 local routes per token): 335.66 / 346.86 / 363.48 µs at n_tokens 893, 510.05 / 418.32 / 474.60 at 2732; 112 of 896 local, inter 3072 (2 local routes): 345.04 / 377.18 / 393.73 at 893, 364.47 / 440.17 / 524.20 at 2732, 1469.79 / 1824.81 / 2169.20 at 16384; output SNR against an independent reference at 112 local: 53–54 / 31.4 / 53 dB; same-arm controls 1.0000 and 1.0002 (FlyDSL fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, top-16, only stage 2's epilogue swapped) check: checks/moe__grouped_sorted_tokens__06_6_stage_2_atomics_or_split_reduce/check_1.py
- E59 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] the same three forms, inter 3072: 448 of 896 local (8 local routes per token) 1427.74 / 1559.11 / 1645.08 µs at n_tokens 2732; 896 local (16) 2677.63 / 2706.36 / 2804.17 at 2732, 10862.59 / 11039.46 / 11536.22 at 16384 (FlyDSL fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, top-16) check: checks/moe__grouped_sorted_tokens__06_6_stage_2_atomics_or_split_reduce/check_2.py
- E60 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] output elements of 9,791,488 that differ bitwise between two calls on the same inputs, 7 calls a run: atomic bf16 stage 2 3.66 M (2.54–5.21 M) with 16 local routes per token (896 experts, inter 384) and 0.21 M (0.17–0.30 M) with 2 (112 of 896 local, inter 3072); bf16 and MXFP8 route rows + reduce 0 in every call (FlyDSL fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, top-16, n_tokens 2732) check: checks/moe__grouped_sorted_tokens__06_6_stage_2_atomics_or_split_reduce/check_3.py
- E61 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call with aiter's sort launched once more against without: 41.91 → 50.20 µs at n_tokens 8, 124.59 → 132.72 at 64, 366.33 → 374.68 at 128, 458.02 → 471.88 at 1024 (2 sort kernels), 592.03 → 616.14 at 4096 (4 kernels); per sort kernel 4.14 / 4.06 / 4.20 / 6.90 / 5.95 µs; a near-empty kernel node 4.04 / 3.91 / 4.00 / 4.43 / 4.47 µs; on 513 experts, top-11, model dim 4096, inter 512 at 64 tokens 207.61 → 216.38, 4.41 µs per kernel (a4w4 FlyDSL fused MoE, model dim 6144, 257 experts, top-9, inter 256, per-1×32 scales) check: checks/moe__grouped_sorted_tokens__07_7_the_small_kernels_around_the_gemms/check_1.py
- E62 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] whole call, stage-1 W1 cached / non-temporal: 62.62 / 61.12 µs at n_tokens 8, 260.91 / 248.43 at 112, 352.37 / 332.87 at 893, 389.37 / 378.69 at 2732, 566.96 / 583.89 at 4096, 562.28 / 660.77 at 6144, 733.36 / 879.44 at 9397, 1144.72 / 1359.25 at 16384; stage-2 W2 cached / non-temporal: 61.79 / 61.12, 253.71 / 248.43, 343.02 / 332.87, 391.88 / 378.69, 559.26 / 583.89, 562.28 / 579.49, 733.36 / 764.53, 1144.72 / 1190.03; same arm under two labels within 0.11%, per-process medians of one build 0.04–0.32% apart over 3 processes (FlyDSL fused MoE SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, inter 3072, top-16, 112 of 896 experts local; tile-M 32 up to 893 tokens, 64 above) check: checks/moe__grouped_sorted_tokens__08_8_measuring_at_a_few_tokens_per_call/check_1.py
- E63 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] probes and a real kernel at n_tokens 88 / 256: a read of the routed experts' weights and scales once (DMA into LDS, 16 workgroups of 4 waves per expert, 4 loads in flight a wave, non-temporal, one launch for w1, one for w2) 223.67 / 255.65 µs, 6.51 / 6.66 TB/s; the same read in one launch 231.89 / 254.31 (the two GPUs named different winners at 88; 0.36% at 256); the call's fp4 MFMAs on register operands 14.08 / 15.06; an empty 2052-workgroup kernel 3.94 / 3.95, two of them 7.64 / 7.66; a two-launch FlyDSL kernel 228.16 / 262.97; same-arm controls 0.9998 and 1.0007 (MXFP4 fused MoE, 513 experts, top-11, model dim 4096, inter 512, 435 / 509 experts routed, 1.46 / 1.71 GB) check: checks/probe__fused_moe_inter512/check_1.py
