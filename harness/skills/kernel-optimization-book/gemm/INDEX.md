---
title: Dense GEMM on gfx950 — package map
kind: index
gens: [gfx950, gfx942]
pinned_source: ROCm/FlyDSL@dd8373349 (v0.3.2; kernels/gemm, .claude/skills/gemm-optimization); AMD-AGI/Primus-Turbo@7615a5a2 (primus_turbo/flydsl/{gemm,utils})
---

# Dense GEMM — package map

What makes a dense GEMM fast on gfx950 (MI350/MI355X), whatever the language: fp8 (per-tensor, per-row and 128-wide
block scales), MXFP4, MXFP8, bf16/fp16 and int8, layouts NT/NN/TN. The cards state the mechanisms and their numbers; the
FlyDSL side (calls, FlyDSL's compiler, and the FlyDSL kernels of FlyDSL, aiter and Primus-Turbo) is in
`../flydsl/gemm.md`. Grouped and MoE expert GEMMs build on these cards and have their own package,
`../moe/INDEX.md`.

Unless a sentence names another language or a microbenchmark, the measured numbers (`*(field, E<n>)*`) come
from FlyDSL kernels; the evidence lines name the toolchain where it was recorded. The mechanisms are stated in ISA
and LLVM terms and should carry over to Triton or HIP, but the numbers have not been checked there.
The rulers the evidence lines name (per-kernel CUDA-graph timer, lower-bound speedup, bench harness, ablation
ladder) are defined once, in `measurement.md` §1.

**Three sources, used together.**
- **FlyDSL's own GEMM guide and kernels.** `../flydsl/guides.md` § gemm-optimization walks through how a FlyDSL GEMM is
  built, on `preshuffle_gemm`: tiling, the 2-stage LDS ping-pong, the XOR swizzle, `hot_loop_scheduler`, direct
  and CShuffle epilogues, B preshuffle, register budget. `../flydsl/guides.md` § lds-optimization and
  `../flydsl/guides.md` § prefetch-data-load cover the general LDS and prefetch transformations.
- **Primus-Turbo's FlyDSL GEMMs** (`primus_turbo/flydsl/{gemm,utils}` at main `7615a5a2`), built for large-M
  shapes. Their comments record why each choice was made, and the cards cite them by file and line.
- **Measured FlyDSL GEMM work**, marked `*(field, E<n>)*`: what moved wall time and what did not.

What each code base's kernels cover, and how they differ: `../flydsl/gemm.md` § INDEX Kernel map.

The cards in this package start from what FlyDSL's guide already says and add the rest. Read the guide first if
you have not built a FlyDSL GEMM before.

**Small M (M ≤ 256, as in decode)** is in `small_m.md`: the kernels there are the baseline aiter's bf16
FlyDSL GEMMs (`splitk_hgemm`, `small_m_hgemm`). Primus-Turbo does not target small M.

Numbers marked `*(field, E<n>)*` are measured values; `E<n>` names the line under the card's `## Evidence` that gives the conditions. Use them for direction and order of magnitude, not as targets.

## Start here

| You are… | Read |
|---|---|
| looking for a kernel to start from at your dtype, N × K and M | § Kernels to start from: the case page nearest to your shape, and the whole kernels it carries |
| building your first FlyDSL GEMM, or learning how the pieces fit | `../flydsl/guides.md` § gemm-optimization, then `workflow.md` |
| starting work on a GEMM, or deciding what to do next | `workflow.md` |
| about to choose a tile, split-K or boundary body, or wanting the ceiling of an idea | `grid_pricing.md` |
| working on a GEMM with M ≤ 256 (as in decode or speculative verify), or aiter's FlyDSL bf16 tuned rows | `small_m.md` |
| designing or editing the K loop (2-stage ping-pong, 8-wave pipeline, 4-wave designs, waits, registers) | `mainloop.md` |
| working on LDS, swizzle, global→LDS DMA, B preshuffle, descriptors, transpose reads, MX scales | `datapath.md` (with `../flydsl/guides.md` § lds-optimization) |
| ordering tiles across XCDs, writing scheduling hints, mapping waves | `schedule_and_locality.md` |
| working on the C store, CShuffle, beta=1, or a fused epilogue | `epilogue.md` |
| putting several configurations behind one entry point; launch overhead; CUDA graphs | `autotune.md` |
| finding out where the time goes before changing anything | `attribution.md` (with `../profile.md` § kernel-trace-analysis) |
| writing or trusting a correctness gate | `correctness.md` |
| measuring an A/B, setting a noise floor, deciding which of a series of changes paid | `measurement.md` |
| debugging a wrong result | `../flydsl/debug-flydsl-kernel.md` |

## Kernels to start from

A run starts from a whole kernel a case page carries (`../SKILL.md` § The book over a run). § Case pages below names
every case page of a dense or batched GEMM with the shapes and the M it covers: a page that states your N × K is the
start. § By M says, for a bf16 shape no page states, which structure to port and time first at each M.

### By M (bf16, row-major B)

What to port and time first at each M, from the comparisons the cards hold. Each was measured on the shapes its
section names (the large-M rows at N 3072 and N 6144), so a row is the first candidate to time beside the baseline
at your shape, not a result.

| M | Port and time first | Where |
|---|---|---|
| ≤ 16 | a kernel with a column strip per workgroup and whole K, one wave a workgroup, the strip width that gives one round of 256 workgroups; aiter's skinny kernel where the container has it | `small_m.md`, scope and §3; `../cases/bf16_n2560_k5120_whole_k_strip.md` §1, its per-m table (the page keeps no kernel: unverified) |
| 32–256 | the same strip, or a column band whose waves share one LDS ring, on a one-round grid; race it against K split across workgroups with a fold in which no workgroup waits | `small_m.md` §3–5; `wait_free_fold.md` |
| 512–2048 | a four-wave kernel, one tile a workgroup, a 3–4-deep LDS-DMA ring, K-start rotation across XCDs, the tile that gives one round of 256 tiles | `mainloop.md` §1 |
| ≥ 4096 | aiter's 8-wave two-stage half-tile ping-pong, and the four-wave ring kernel of the row above on 256-row tiles in whole rounds: race the two. Not aiter's four-wave full-tile body, and not a smaller tile carried up from a lower M | `mainloop.md` §1; `workflow.md` § Verifying a change |

### Case pages

Every case page of a dense or batched GEMM, by dtype. A row says what the page's title says: the shapes, the M the
page covers, the language its kernels are written in and their structure. A page's own table lists the whole kernels it carries under `cases/sources/<page>/`
(`python maintenance/book_sources.py <page>`, run from the book's folder with the page's file name without `.md`,
writes them; where that script is not in the checkout, a file is the `kernel.sources` of the definition
`analysis/cases/<page>.json` names for it; a copy of the book taken on its own has them already). A kernel's entry is the function `run` of its
file, of `kernel.py` in a folder (a package: import it with its parent folder on the path); its signature names the
op's operands and it is called with them by keyword. Where a page's table says a file is one source of a kernel, it
names the entry beside it. A HIP kernel is a folder with a `kernel.hip`, built as a torch extension whose op is
`run` (`../hip/SKILL.md` § Build and timing). A range of sizes in a row is the span of the sizes the page's
kernels stored or measured, not every size in it: the page's § Applies when lists them.

For a task's own shapes, `python analysis/advise.py <schema.json>` lists the nearest of these pages
(`../SKILL.md` § Start with the task's numbers). By hand, where no row states your N × K: among the pages of your
dtype and B layout that cover your M, take the one whose N and K are the fewest octaves from yours
(|log2 of the N ratio| + |log2 of the K ratio|). A row with your two numbers the other way round is another shape:
its tiles divide another N and its K loop another K.

**bf16.** The pages whose M stops at 512 or below first, then those that also cover large M, then large M only.

| N × K | M | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| N 6144 × K 4096 and K 6144 | 1–128 | FlyDSL | one narrow column strip of B per workgroup on a full round, its waves splitting every K tile; at K 6144, m 64–128, K split four ways across workgroups and folded in a second launch | `../cases/bf16_small_m_column_strip.md` |
| N 6144 × K 16384 | 1–512 | FlyDSL | a column strip of B per workgroup at m ≤ 16; from m 32, K split 4 or 8 ways across workgroups and folded inside the launch by the last split to count in | `../cases/bf16_n6144_k16384_counter_fold.md` |
| N 4096 × K 8192; its twin N 8192 × K 4096; N 2304 × K 8192 | 1–8; 1–16; 7–3073 | FlyDSL | whole-K column strips whose waves read one LDS ring that DMA refills, and the barrier that keeps the refill off a slot still being read; at N 2304, K split 8 ways with reducer workgroups to m 192 and four-wave AGPR tiles above | `../cases/bf16_ring_refill_barrier.md` |
| very wide N: N 19360 × K 6144, N 25256 × K 8192, N 62080 and N 124160 × K 4096 | 1–256; 1–128 at N 62080 and N 124160 | HIP; N 19360 × K 6144 also in FlyDSL | the weight read once: a run of B rows per workgroup, B and A in two LDS DMA rings filled by different waves, the product computed transposed, K split in two on one XCD past m 64; the FlyDSL kernel is a column strip | `../cases/bf16_hip_weight_stream_wide_n.md` |
| N 6144 × K 2048; N 2624 × K 6144 | 2–64; 2–8 and 64 | plain Triton | one N tile per workgroup over all rows of `a`, the row-major weight read once with `.cg`, N tiles in runs per XCD; split-K 6 with a fixed-order reduce kernel at N 2624 × K 6144, M 64 | `../cases/bf16_triton_small_m.md` |
| N 2560 × K 5120 | 1–16384 | FlyDSL (no kernel kept: unverified) | one tiled kernel with a per-m table; at m ≤ 8 a 10-column strip of B per workgroup, whole K per workgroup through a four-stage LDS ring, one wave each, no K split | `../cases/bf16_n2560_k5120_whole_k_strip.md` |
| N 3648 × K 7168 and N 3584 × K 7168; N 1536 × K 1536 | 1–16384; 2–600 | FlyDSL | one entry over tables of tile classes: a column strip per CU at m ≤ 32 (N 3648; the N 3584 text splits K 4 ways from m 1), K split 2–4 ways with the last split to arrive folding on a launch-tagged counter to m 960, four-wave tiles above; N 1536 × K 1536 on whole-K column bands | `../cases/bf16_n3648_k7168_tile_classes.md` |
| N 256–2048 × K 4096, and later kernels built from the same designs for other N, K and m | 1–4096 | FlyDSL | K split over waves or workgroups, folded in a fixed order | `../cases/bf16_k4096_splitk_hgemm.md` |
| narrow N (32–256) × K 6144; N 64 × K 4096; in plain Triton N 32 × K 4096, N 32 × K 7168 and N 128 × K 7168 | 2–4096; 4–128 at N 64 × K 4096; 1–256 in plain Triton | FlyDSL, plain Triton | whole dot products per wave or workgroup at M ≤ 8, split-K with a fixed-order fold at M ≥ 2048; N 64 × K 4096 with the whole K in one workgroup; the same structure in plain Triton | `../cases/bf16_glm52_narrow_n.md` |
| wide N (2624–6144) × K 2048–6144 | 1–4096 | FlyDSL | one wave per output column on the unpacked weight at M ≤ 2; a weight repack per call loses above; N 6144 × K 4096 at m 6–96 on a column strip per workgroup with no repack | `../cases/bf16_glm52_wide_n.md` |
| N 7168 × K 768–4224, N 18432 / 20480 × K 1536 / 7168; N 4096 × K 2048 and N 6144 × K 1536 at m 1–128 | 1–128, 893–16384 | FlyDSL | one column band of B per workgroup at m ≤ 112, a tiled 8-wave grid that turns persistent at m 9397 and 16384 | `../cases/k3_bf16_band_stream.md` |
| N 144–3584 × K 7168 | 1–600, 893–16384 | FlyDSL | K split 4–16 ways across workgroups at m ≤ 112 and folded in a fixed order inside the launch; tiled or lightly split grids at m ≥ 893; a fold that does not wait at N 1024 and 2048 (m 1–128) and at N 384 (m 256) | `../cases/k3_bf16_splitk_narrow_n.md` |
| N 1536 × K 7168 | 1–16384 | FlyDSL | which delivered text holds which m band: a kernel per m with K split 8 ways to m 112, per-wave LDS rings or per-shape split-K rows to m 512, four-wave tiles with m a kernel argument above; the sizes under 1.05 and what to try there | `../cases/bf16_n1536_k7168_m_bands.md` |
| N 64, 144, 384, 512, 1024 and 1280 × K 7168 | 1–16384 | FlyDSL | which delivered text holds which m band at each N: K split 14 ways with a last split that waits (N 144), the whole K over a workgroup's waves (N 1024 to m 128), K split across XCDs with a fold that does not wait (N 512, N 64 from m 1024); the sizes under 1.05 and what to try there | `../cases/bf16_narrow_n_k7168_m_bands.md` |
| N 6144 and N 6288 × K 7168; N 7168 × K 768, 1792 and 3584 | 1–16384 | FlyDSL | which delivered text holds which m band at each shape: a kernel per m with K split 2–4 ways and a last split that waits (N 6144), four-wave tile rows from m 7680 (N 6288), skinny, per-wave-ring and tiled builders per m (K 768), column bands with L2-prefetch workgroups (K 3584); the sizes under 1.05 and what to try there | `../cases/bf16_n6144_n6288_k7168_n7168_short_k_m_bands.md` |
| N 2304 × K 1536 and N 7168 × K 1536 | 1–16384 | FlyDSL | which delivered text holds which m band at each N: whole-K column bands with m a kernel argument to m 480 (N 2304) or 768 (N 7168), four-wave tiles with m a kernel argument above, a kernel per m on one file at N 2304; the sizes under 1.05 and what to try there | `../cases/bf16_k1536_n2304_n7168_m_bands.md` |
| N 6016–8448 × K 7168; N 7168 × K 35840; N 6144 × K 30720 | 8–112, 893–16384; 1–640 at K 30720 | FlyDSL | K split 2–8 ways at m ≤ 112 with an in-launch fixed-order fold, a 4-wave AGPR tile or a split tail at large m; at K 30720 the fold is a second launch | `../cases/k3_bf16_splitk_wide_n.md` |
| short K or large M only: N 1536 × K 128, N 163840 × K 256, N 2304 × K 1536, N 3072 × K 512; N 7168 and 3584 × K 512 at m 2–128; N 200064 × K 256 at m 1–128 | 1–14, 2–128, 893–16384, 35107–342073 | FlyDSL | the whole K in one tile or one workgroup's waves, persistent grids at the largest M; at N 200064 A staged once in LDS | `../cases/k3_bf16_short_k_large_m.md` |
| N 2048–28672 × K 512–2048; on other texts N 7168 × K 768–4224 and N 8192 × K 1024 | 256–4096, N 6144 × K 1536 stops at m 1024; on the other texts 1–16384 at N 7168 × K 768 and K 1536 (K 1536 on two texts close to the page's `kernel_5/`), 2–600 at N 7168 × K 1024, 1792 and 4224, 7–6248 at N 8192 × K 1024 | FlyDSL | whole-K MFMA tiles fed by LDS DMA rings on one round of 224–256 workgroups, persistent where the tiles outnumber the CUs, no split-K; the other texts: tile classes with m a kernel argument, a column band of B per workgroup at N 7168 × K 1024–4224 below m 1024; a kernel per m at N 8192 × K 1024 | `../cases/bf16_large_m_whole_k_tiles.md` |

**fp8.** Block scales unless the row says otherwise.

| Scales, B layout, N × K | M | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| shuffled B: N 4096 × K 256–8192, N 8192 / 32768 × K 1024, N 16384 / 65536 × K 1536, N 7168 × K 384 (m 64 and 128 only) | 1–4096 | FlyDSL | one structure per shape; skinny paths at large N and small m | `../cases/a8w8_n4096_k_sweep.md` |
| shuffled B: N 3072 × K 5120 | 1–16384 | FlyDSL | a split-K kernel of one small tile per workgroup to m 1024 in the first of two kernels (to m 32 in the second), and a port of aiter's 8-wave kernel from m 2048 in the first, from m 4096 in the second | `../cases/a8w8_n3072_k5120_m1_16384.md` |
| shuffled B: N 512–1536 × K 4096 | 1–4096 | FlyDSL | K split over the waves of one workgroup | `../cases/a8w8_small_n_large_k.md` |
| shuffled B, a row-major a_scale | 1–4096 | FlyDSL | the scales read in the caller's layout | `../cases/a8w8_row_major_a_scale.md` |
| shuffled B, few rows: N 6144 × K 3072 / 4096 and N 128 × K 6144 in FlyDSL; N 6144 × K 2048 and N 2048 × K 2048 in Gluon; N 2048 × K 7168, N 7168 × K 2048 and N 8192 × K 1536 as code objects without source | 1–256 in FlyDSL; 1–80 in Gluon; 7–224 as code objects | FlyDSL, Gluon | in FlyDSL four waves along N, no K split (what its grid is at N 7168 × K 2048: the page's porting note); in Gluon K groups folded into the MFMA rows, operands straight into registers | `../cases/a8w8_shuffled_b_n6144_n2048.md` |
| row-major B and a row-major a_scale, e4m3 operands with fp32 block scales, bf16 out: N 3072 × K 1536; N 7168 × K 2048 | 1–8193; 1–256 | Gluon | one launch, one output tile per program over all of K, a unit-scale `mfma_scaled` partial per 128-K group folded in fp32 | `../cases/a8w8_gluon_n3072_n7168.md` |
| one scale per row of a and one per output column, shuffled B: N 6288 × K 7168 | 8–8192 | FlyDSL | two-wave tiles to m 24 and four-wave tiles to m 240 on an LDS-DMA ring (a two-slot ping-pong from m 165), K split over two workgroups from m 25 and folded by the lane that arrives second; a one-round four-wave grid at m 320–640; 8-wave tiles from m 1049 | `../cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md` |

**Batched and grouped GEMM, group quantization, and a GEMM joined with the op after it.**

| Op and shape | Sizes | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| bf16 batched GEMM (bmm): N 512 × K 128 with B stored (K, N), batch 96; N 128 × K 512 with B stored (N, K), batch 12 | m 8–112 | FlyDSL | one launch, a batch element's tile per workgroup with its whole K in LDS, C stored from registers, per-m tables for the DMA wait and the wave layout | `../cases/bmm_bf16_one_launch.md` |
| bf16 batched GEMM with a sigmoid gate in its epilogue (an MLA value absorption: 12 heads, K 512, N 128) | 1–256 rows | Gluon | one launch of 192 or 384 programs: K folded 2 or 4 ways into the MFMA's spare rows and columns up to 16 rows, the whole K through LDS from 32 | `../cases/bmm_bf16_output_gate_gluon.md` |
| bf16 → e4m3 group quantization as its own op, per 128 values with an fp32 scale (hidden 7168 and 16384) and per 32 with a power-of-two e8m0 scale (hidden 7168); the per-32 rule as the epilogue of a grouped bf16 GEMM (4 groups, N 1024 × K 4096) | 448–16384 tokens (per 128), 1792–16384 (per 32); 5–60 rows (the GEMM) | HIP (the quantization), plain Triton (the GEMM) | the GEMM's K split 4 ways and folded in the launch by tags | `../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md` |
| the MLA qkv_a projection with the q and KV latent RMS norms: a bf16 GEMM of N 2624 × K 6144, or its fp8 form on a 16 × 16 shuffled weight | 1–256 tokens (bf16 weight), 1–80 (fp8 weight) | Gluon | a split-K GEMM storing fp32 partials, then one launch that adds the splits in order, rounds and normalizes: the norm rides in the fold, not in the GEMM's epilogue | `../cases/mla_qkv_a_norm_gluon_hidden6144.md` |
| MLA weight absorption with an fp8 weight at one scale per tensor (8 or 16 heads, latent 512): the value absorption; the query absorption with RoPE and the KV-pool write | 2–256 tokens; 256 | Gluon | activations quantized per 128 group in the launch; a group a warp on plain fp8 MFMAs at few tokens, 128-K panels through LDS from 128 | `../cases/mla_absorb_fp8_weight_gluon.md` |

The router, shared-expert and expert GEMMs of a MoE layer are in the MoE pages: `../moe/INDEX.md` § Kernels to
start from.

## Kernel map

In FlyDSL: `../flydsl/gemm.md` § INDEX Kernel map.

## FlyDSL version

In FlyDSL: `../flydsl/gemm.md` § INDEX FlyDSL version.

## Cards

| Card | One line |
|---|---|
| `workflow.md` | order of operations, reading the evidence, one change per round, escalation |
| `grid_pricing.md` | dispatch rounds, last-round fill, split-K variants, alternative tiles, persistent tiles, fixed per-tile cost |
| `mainloop.md` | 2-stage ping-pong, 8-wave pipeline, 4-wave designs, inline-asm register plan and constraints, MFMA atom, K tail |
| `datapath.md` | LDS layout and swizzle, DMA and M0, i64 descriptors, transpose reads, row alignment, MX scales |
| `schedule_and_locality.md` | wave placement, XCD/L2 tile order, scheduling hints, wait strategy |
| `epilogue.md` | 64 B write requests, store classes, overlap with the last MFMAs, cache policy, beta=1, fusion |
| `autotune.md` | first-call race, never-regress margins, cache keys, launch path, CUDA graphs |
| `attribution.md` | regime probes, subtractive and additive arms, energy at the power cap, wave-cycle budget |
| `correctness.md` | gates that reach the changed path, races, waits, bounds, register classes |
| `measurement.md` | rulers, arm order, warm-up, noise floors, statistics, closing a series of changes |
| `small_m.md` | GEMM with M ≤ 256: cold rulers, dispatch rounds, split-K reduction cost, tile/stage/cache-policy choices, aiter tuned rows |
| `wait_free_fold.md` | a split-K fold in which no workgroup waits: the last split to arrive folds, in split order |

## gfx942 (MI300X)

`gfx942.md`: where FlyDSL's own skills cover gfx942 (CDNA3: MI300X, MI308) — the LDS budget and its
32 banks, the combined register budget, the synchronous-copy schedule, BF16/FP16 MFMA forms, peak figures — as
links, with this book's notes from FlyDSL v0.3.2's source (the K=16 path of a bf16-activation kernel, DMA
and transpose reads). Not re-measured here.
