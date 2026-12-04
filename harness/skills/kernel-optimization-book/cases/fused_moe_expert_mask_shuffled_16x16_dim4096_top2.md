---
title: "MXFP4 fused MoE under an expert mask, 32 of 257 experts local, top-2, hidden 4096, inter 4096, 16×16-shuffled weights, 8–65536 tokens — only routed rows quantized, into expert-sorted tiles; three launches on 16- or 32-row tiles to 4096 tokens, five on 128-row tiles above; a store for a token with one local route, else atomics; 16 of 81 under 1.05"
kind: case
ops: [moe, fused_moe]
dtypes: [mxfp4, bf16]
regimes: ["tokens 8-128", "tokens 192-4096", "tokens 8192-65536"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernel, one run; the rest is read from the kernel's source"
measured:
  - {metric: "speedup over aiter's fused MoE with an expert mask, as stored with the kernel, one run", value: "1.299, 1.21, 1.075, 1.054, 1.114 at 8, 16, 32, 64, 128 tokens; 1.047–1.072 at the 5 sizes from 192 to 448; 1.031–1.07 at the 13 from 512 to 1280; 1.022–1.232 at the 28 from 1344 to 4096; 1.048–1.14 at the 6 from 8192 to 13528; 1.029, 1.02, 1.014 at 16384, 16432, 20480; 1.124–1.317 at the 21 from 24576 to 65536; 16 of 81 sizes under 1.05, none under 1", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts in aiter's 16×16 preshuffle, SiLU, MXFP4 activations, hidden 4096, inter 4096, top-2 over 257 global experts of which 32 are on the rank behind a mask; 81 token counts from 8 to 65536", date: "2026-12"}
---

# MXFP4 fused MoE under an expert mask (32 of 257 experts on the rank, top-2, hidden 4096, inter 4096)

One FlyDSL file for one rank's fused MoE under expert parallelism: every token arrives with global expert ids and
a mask over 257 experts, 32 local; a route counts only when its expert is local (about one in eight, estimated,
uniform routing). So the file quantizes only routed rows, straight into the tile layout the first GEMM reads, and
stores a token's output directly when it has exactly one local route; three plans by token count. A route is a
(token, expert) pair; a row a local route in its expert's sorted list. With the pre-expert norm inside:
[cases/mxfp4_moe_norm_per_route_dim4096](mxfp4_moe_norm_per_route_dim4096.md); unmasked kernels on this layout:
[cases/fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md).

| File under `sources/fused_moe_expert_mask_shuffled_16x16_dim4096_top2/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, MXFP4 MoE under an expert mask, hidden 4096, inter 4096, top-2, 32 of 257 experts local: three plans by token count (16-, 32- and 128-row tiles; 3 or 5 launches); 8–65536 tokens (81 stored sizes) | 1,600 |

## Applies when

- **Op.** A token's row rounded to MXFP4 (fp4 e2m1, one E8M0 scale per 32). For each local route: gate =
  x · W1[rows 0–4095], up = x · W1[rows 4096–8191]; y = SiLU(gate) · up, rounded to bf16 then MXFP4; output y · W2.
  `out` (bf16) sums routing weight × output over local routes; no local route gives zeros.
- **Operands.** `hidden_states` bf16 (tokens × 4096); `w1` (32 × 8192 × 4096), `w2` (32 × 4096 × 4096) fp4 in
  aiter's 16×16 preshuffle with shuffled E8M0 scales per 1 × 32; `topk_ids` int32 (tokens × 2), global, distinct;
  `topk_weights` fp32; `expert_mask` int32 (257), 1 for the rank's experts in `w1`'s order.
- **Baseline.** aiter's `fused_moe` with SiLU, `per_1x32`, separated gate and up rows, MXFP4 activations, the mask.
- **Sizes.** 8, 16, 32, 64, 128; every 64 from 192 to 2048; every 128 from 2176 to 4096; 30 counts 8192–65536.
- **Accuracy.** `bounded`: `out` SQNR ≥ 10 dB against float32 with these rounding points; two local routes are
  summed with bf16 atomics (`../moe/grouped_sorted_tokens.md` §6). Passed at all 81 sizes. FlyDSL 0.3.2+.

## Counter-signals

- **16 of 81 sizes under 1.05, none under 1:** 448 tokens 1.047; 896 and 1024–1280 (six sizes) 1.031–1.049;
  1792–1984 (four) 1.022–1.034; 2688 1.043; 8208 1.048; 16384, 16432, 20480 1.029, 1.02, 1.014 *(field, E1)*. 1728
  stored 1.05, 320 and 1664 1.051. Gains of 1–5% may differ by
  GPU (one run, one GPU; `../moe/few_tokens.md` §2).
- **16384–20480 tokens: an expert's rows pass one 128-row tile; try a tail body for the partial tile
  (`../moe/grouped_tile_pricing.md` §5) or a 64-row tile (`../moe/grouped_sorted_tokens.md` §5), neither timed.**
  Above 4096 tokens a tile with any live row runs all 128 MFMA rows in stage 1 and whole 64-row halves in stage 2.
  An expert holds 2 · tokens / 257 rows on average (estimated): 105 at 13528, 127.5 at 16384, 159 at 20480, 191 at
  24576 tokens. Kernel 247.0, 309.0, 360.0, 364.0 µs, baseline about 282, 318, 365, 418 (computed): the kernel
  steps when the second tile starts, stays within 360.0–371.0 µs to 28672 tokens (223 rows, 1.275) while the
  baseline rises to about 473, and steps again at 32768 (255 rows, 441.0 µs) *(field, E1)*.
- **896–1280 tokens: six of the last seven sizes of the 16-row plan (not 960, 1.064).** At 1344
  the plan moves to 32-row tiles whose waves no longer split K and stored 1.098 (149.0 µs after 156.0 at 1280)
  *(field, E1)*; where the switch pays best was not timed, and `_config` gives no reason for 1344.
- **192–4096 tokens: route-and-gather reads every id in every workgroup** (8 routes a workgroup, routes / 256 ids
  a thread: 1024 workgroups × 32 loads at 4096 tokens); above 4096 a launch of its own sorts.
- **The workspace is sized as if every route were local:** one `torch.empty` a call for (32 + (routes − 32) // tile
  rows) tiles, 41.1 MB at 4096 tokens, 164.2 at 16384, 605.0 at 65536, about one route in eight written
  (estimated). Allocated every call (`../pitfalls/state_kept_across_calls.md`); graph replays leave that host time
  out (`../pitfalls/eager_call_host_time.md`).
- **At most 64 local experts, checked on the fused plan only** (counts one a lane, § Code 3); the other plans would
  read the first 64 counts only.
- **`run` checks nothing of the call:** activation, quantization and gate mode are received, not read.
- **Above 4096 tokens an expert's rows come in no fixed order** (LDS-atomic ranks, an atomic base); only a row's
  place in a tile changes. Two runs were not compared.
- **Branches no plan takes:** the route-row reduce launch, the 32 × 32 MFMA, fp8 or fp32 route rows, the DMA load,
  the two-buffer LDS, the unsorted gather. A port can drop them.
- **Not covered:** 1–7 tokens and counts between the stored ones; another top-k or mask density; any port; a
  second GPU.

## Mechanism

**Shared.** Both GEMMs on `mfma_scale_f32_16x16x128_f8f6f4` fp4 × fp4 with both E8M0 scales, a lane holding 32
values of one row (`../gemm/mainloop.md` §5). Tile activations are tile-major per 32-value K block (rows side by
side, 16 bytes each: one load a lane's operand); the gather quantizes a routed row into it (§ Code 4, four adjacent
lanes one MX block); stage 1's epilogue writes SiLU output as MXFP4 in the same layout. Tile lookups start from the
32 per-expert counts (§ Code 3). Stage 2 multiplies by the routing weight and writes `out`: a store for exactly one
local route, a packed-bf16 atomic add otherwise (§ Code 5); rows with no or two local routes are zeroed earlier
(gather or stage 1).

**8–128 tokens (at most 256 routes): three launches, the routing inside the gather.**

- **Gather**, min(1024, tile rows) workgroups: each routes all ids itself (mask → local slots by a prefix scan,
  ranks by ballots, `ctpop` and an LDS scan, in route order), then quantizes its rows two a pass.
- **Stage 1**, tiles × 64 workgroups of 1024 threads: (16-row tile, 64 gate + 64 up columns), 16 waves = 4 column
  groups × 4 K quarters, partials added in order through LDS; weights at cache policy 2
  (`../moe/grouped_sorted_tokens.md` §4). **Stage 2**, tiles × 64 of 512 threads: 4 column groups × 2 K halves.

**192–4096 tokens: three launches, route and gather in one.**

- **Route and gather** (§ Code 2), routes / 8 workgroups. Workgroup b counts every route per local expert with LDS
  atomics, adding 0x10001 for a route before its own 8, so one word holds the count and the count ahead; "off-rank
  routes add to 64 spare words, so no lane waits on a branch or a shared word". Token rows load before the counts
  complete and are quantized after.
- **Stage 1** from 1344: 32-row tiles, 4 waves each a 16-column group over all of K, two K steps ahead. **Stage 2**
  from 512: 256 threads, 2 column groups × 2 K halves, a wave two 16-column groups "that share its A operands".
- **Tall bodies:** a workgroup takes two consecutive tiles of an expert with at least two, "so each weight load
  feeds up to 2 * BM rows", dispatched first; a body per count of live 16-row blocks.

**8192–65536 tokens: five launches on 128-row tiles.**

- **Clear** (one 64-thread workgroup zeroes the counts), **sort** (routes / 4096 workgroups, LDS histogram ranks,
  an atomic base), **gather** (1024 workgroups, writes each tile's expert and first row).
- **Stage 1** (§ Code 6), tiles × 32 workgroups: (128-row tile, 128 gate and up columns), XCD-contiguous tile runs,
  complete groups of 4 row tiles of one expert walked column block by column block; K steps of 256 through LDS,
  next weights loading under compute; MXFP4 bytes through LDS so one lane "writes one complete packed scale group".
  From 16384 tokens it also zeroes `out` (≤ 64 rows a workgroup, "clearing them here overlaps the stores with the
  GEMM"); below, and where the live workgroups at 64 rows each do not cover the tokens, the gather does.
- **Stage 2**, tiles × 2 × 32: 64 rows × 128 columns, "SPLIT row tiles of BM share one activation tile", next
  activation step in registers under compute; results through LDS as bf16, one 16-byte store or four atomics.

**The grids** (from the file's formulas; tiles are the bound 32 + (routes − 32) // tile rows, not the live tiles):

| Tokens | Tile rows | Launches | First launch, workgroups | Stage 1, workgroups × threads | Stage 2 |
|---|---|---|---|---|---|
| 8 | 16 | 3 | 256 | 1024 × 1024 | 1024 × 512 |
| 128 | 16 | 3 | 736 | 2944 × 1024 | 2944 × 512 |
| 192 | 16 | 3 | 48 | 3456 × 1024 | 3456 × 512 |
| 1280 | 16 | 3 | 320 | 12160 × 1024 | 12160 × 256 |
| 1344 | 32 | 3 | 336 | 7360 × 256 | 7360 × 256 |
| 4096 | 32 | 3 | 1024 | 18368 × 256 | 18368 × 256 |
| 8192 | 128 | 5 | 1, 4, 1024 | 5088 × 256 | 10176 × 256 |
| 65536 | 128 | 5 | 1, 32, 1024 | 33760 × 256 | 67520 × 256 |

A workgroup past the live tile count reads the counts, or the tile total, and ends
(`../moe/grouped_group_mapping.md` §3).

**Taken from the call, written in** (read from the source; no port made or timed). From the call: token count
(one compile each), hidden and inter from the shapes, local experts from `w1`, global experts from the mask's length
(ids not range-checked), top-k from `topk_ids`. Written in: plan thresholds 128, 512, 1344, 4096, 16384 (§ Code 1);
hidden a multiple of 2048; ≤ 64 local experts; a top-k dividing 8 on route-and-gather; ≤ 256 routes on the fused
plan and under 65536 in the packed word; tiles, load depths, cache policy in `_config`; MXFP4, SiLU, bf16 `out`.

- **Another mask density or top-k.** The tile thresholds sit where one route in eight is local: an expert holds
  2 · tokens / 257 rows on average (estimated), 10 at the 1344-token switch and 32 at 4096. Re-derive both from
  the routes per local expert, not from tokens (`../moe/grouped_sorted_tokens.md` §2, §5).
- **No mask.** Every route is then local, no token has "exactly one local route" unless top-k is 1, and all of
  `out` goes through atomics; the direct store is what this file adds for a sparse rank.

**Moving to another model dim or local expert count** (read from the source; not built or timed). `run` takes `D`
from `hidden_states` and `E` from `w1`, both keys of `_build`; nothing checks either.
- **Model dim `D`.** `_gather_input`, `_route_gather` load a row in `D // 2048` passes (`HALVES`) of 256 threads ×
  8 values; `_gemm1`'s zeroing stores `D // 8 // THREADS` vectors a row; stage 2 runs `D // BN2` (`_gemm2`) or
  `D // (16 * WN2 * NC2)` (`_stage2_small`) column tiles; weight and scale offsets (`_w1_operands` into
  `_weight_offset`, `_w2_scale`) take K = D as `K // 8`, `K // 128`, `K // 256`. All floors, no assert: columns
  past the last whole pass or tile are skipped, not refused.
- **Local experts `E`.** A wave holds an expert a lane: `_map_expert_tile` and `_map_expert_pairs` scan the
  per-expert tile counts over 64 lanes (`lane < E`) and take a tile's expert as `64 - popcount(ballot(prefix >
  tile))`; `_gather_input` and `_route_gather` read the counts the same way, and `_clear` zeroes them with 64
  threads. Experts past the 64th are dropped, not refused: `_build` gates only the fused route-and-gather on
  `E <= 64`; a wider count needs the block scan of `../moe/grouped_group_mapping.md` §5. E sizes the count arrays
  (`E * 4` and `E * R * 4` of the workspace, `E * 64` LDS words in `_gather_input`) and `first = min(E, R)`.

## Code

Port from `sources/fused_moe_expert_mask_shuffled_16x16_dim4096_top2/kernel_1.py`.

### 1. The plan by token count

`_config` (line 1505) sets the tiles per count; `_build` (line 1526) derives grids and the fused, multi-launch and
tall switches from it.

```python
        if M >= 1344:
            c.update(BM=32, WK1=1, LOADS1=2, RING1=True, TLOADS1=2)
    else:
        c.update(BM=128, BN1=128, PF1=True, KSTEP1=2, QSHUFFLE=True,
                 GROUP_M=4, BN2=128, KSTEP2=2, ROW_MAJOR2=True, SPLIT2=2, ZERO1=M >= 16384)
```

### 2. Route and gather in one launch: counts and the count ahead in one LDS word

`_route_gather` (line 1052): the histogram adds from line 1113, the unpacking and row placement from line 1138.

```python
        _atomic_add(fx.add_offset(hist, (e >= 0).select(e, E + lane)), (c * 256 + tid < start).select(fx.Int32(0x10001), fx.Int32(1)))
```

### 3. A tile's expert from the per-expert counts: a wave scan and a ballot

`_map_expert_tile` (line 236) (`../moe/grouped_group_mapping.md` §5).

```python
    mask = fx.Uint64(rocdl.ballot(T.i64, prefix > tile))
    expert = fx.Int32(64) - fx.Int32(fx.ctpop(mask))
```

### 4. MXFP4 quantization of a loaded row: four adjacent lanes own one scale block

`_quantize_loaded` (line 217).

```python
    a = _amax_reduce(a, 2, True)
```

### 5. Stage 2's epilogue: a store for a token with one local route, an atomic add otherwise

`_atomic_add_bf16x2` (line 817), `_local_routes` (line 823, counts off-rank routes by sign bits), the epilogue of
`_stage2_small` (line 1463).

```python
                            if n_local == 1:
                                _store(P, (token * D + n) // 2, fx.Vector.from_elements([fx.BFloat16(value), fx.BFloat16(high)]).bitcast(fx.Int32)[0])
                            if n_local != 1:
                                _atomic_add_bf16x2(P, (token * D + n) // 2, value, high)
```

### 6. 128-row tiles: zero `out` in stage 1, a contiguous run of tiles per XCD, row-tile groups

`_chiplet_order` (line 157); `_gemm1` (line 288; zeroing from line 313, row-tile groups from line 335). Tile order
across XCDs: `../gemm/schedule_and_locality.md` §2.

```python
    return chiplet * quotient + (chiplet < remainder).select(chiplet, remainder) + pid // 8
```

## Result

Per size in E1.

| Tokens | Sizes | Plan | Stored speedup | Under 1.05 | Kernel, µs |
|---|---|---|---|---|---|
| 8–128 | 5 | 3 launches, routing in the gather, 16-row tiles | 1.054–1.299 | none | 24.5–96.7 |
| 192–448 | 5 | 3 launches, route and gather, 16-row tiles | 1.047–1.072 | 448 | 121.0–145.0 |
| 512–1280 | 13 | the same, 256-thread stage 2 | 1.031–1.07 | 896 and the 5 from 1024 | 145.0–156.0 |
| 1344–4096 | 28 | the same, 32-row tiles | 1.022–1.232 | 1792–1984, 2688 | 149.0–184.0 |
| 8192–13528 | 6 | 5 launches, 128-row tiles | 1.048–1.14 | 8208 | 225.0–247.0 |
| 16384–20480 | 3 | the same, `out` zeroed in stage 1 | 1.014–1.029 | all 3 | 306.0–360.0 |
| 24576–65536 | 21 | the same | 1.124–1.317 | none | 360.0–721.0 |

On 32-row tiles the value rises with the tile's fill: 1.022–1.098 at 1344–2944 tokens, 1.071–1.122 at 3072–3584,
1.161–1.232 at 3712–4096, where an expert holds about 29 to 32 rows (estimated).

Not timed: any launch alone; the plans at each other's sizes; a tile height other than `_config`'s; the baseline's
own launches; a token with two local routes against one; any port; a second GPU.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] hidden 4096, inter 4096, top-2, 32 of 257 experts on the rank behind a mask, baseline aiter's fused MoE with SiLU on MXFP4 activations and the mask; tokens: speedup (µs), 8: 1.299 (24.5); 16: 1.21 (31.5); 32: 1.075 (44.3); 64: 1.054 (72.7); 128: 1.114 (96.7); 192: 1.072 (121.0); 256: 1.069 (122.0); 320: 1.051 (138.0); 384: 1.054 (145.0); 448: 1.047 (141.0); 512: 1.052 (146.0); 576: 1.058 (145.0); 640: 1.056 (145.0); 704: 1.052 (147.0); 768: 1.07 (147.0); 832: 1.055 (148.0); 896: 1.036 (149.0); 960: 1.064 (149.0); 1024: 1.041 (152.0); 1088: 1.031 (155.0); 1152: 1.049 (153.0); 1216: 1.048 (154.0); 1280: 1.044 (156.0); 1344: 1.098 (149.0); 1408: 1.091 (150.0); 1472: 1.072 (152.0); 1536: 1.072 (153.0); 1600: 1.068 (153.0); 1664: 1.051 (154.0); 1728: 1.05 (157.0); 1792: 1.03 (159.0); 1856: 1.034 (158.0); 1920: 1.033 (158.0); 1984: 1.022 (161.0); 2048: 1.068 (162.0); 2176: 1.073 (164.0); 2304: 1.057 (164.0); 2432: 1.069 (164.0); 2560: 1.054 (167.0); 2688: 1.043 (168.0); 2816: 1.061 (171.0); 2944: 1.052 (172.0); 3072: 1.103 (171.0); 3200: 1.071 (173.0); 3328: 1.1 (173.0); 3456: 1.118 (177.0); 3584: 1.122 (175.0); 3712: 1.161 (177.0); 3840: 1.185 (181.0); 3968: 1.188 (181.0); 4096: 1.232 (184.0); 8192: 1.109 (225.0); 8208: 1.048 (230.0); 8640: 1.075 (232.0); 9152: 1.111 (230.0); 12288: 1.134 (243.0); 13528: 1.14 (247.0); 16384: 1.029 (309.0); 16432: 1.02 (306.0); 20480: 1.014 (360.0); 24576: 1.149 (364.0); 24584: 1.157 (360.0); 26984: 1.227 (370.0); 28672: 1.275 (371.0); 32768: 1.159 (441.0); 36864: 1.124 (505.0); 40960: 1.144 (540.0); 41064: 1.163 (541.0); 41280: 1.169 (535.0); 45056: 1.189 (561.0); 49152: 1.198 (601.0); 49232: 1.21 (599.0); 53248: 1.203 (644.0); 57344: 1.243 (654.0); 57368: 1.254 (653.0); 57672: 1.26 (653.0); 58184: 1.276 (652.0); 59144: 1.283 (656.0); 61440: 1.317 (672.0); 65032: 1.282 (715.0); 65536: 1.266 (721.0); the accuracy check stored with every size reads passed (MXFP4 fused MoE under an expert mask)
