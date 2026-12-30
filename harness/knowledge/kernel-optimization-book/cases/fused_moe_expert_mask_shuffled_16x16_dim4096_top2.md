---
title: "MXFP4 fused MoE under an expert mask, 32 of 257 local, top-2, hidden 4096, inter 4096, 8–65536 tokens: only routed rows quantized"
kind: case
ops: [moe, fused_moe]
dtypes: [mxfp4, bf16]
regimes: ["tokens 8-128", "tokens 192-4096", "tokens 8192-65536"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, one run; the rest is read from the kernel's source"
measured:
  - {metric: "speedup over aiter's fused MoE with an expert mask, one run", value: "1.184, 1.149, 1.05, 1.015, 1.098 at 8, 16, 32, 64, 128 tokens; 1.036–1.055 at the 5 sizes from 192 to 448; 1.029–1.058 at the 13 from 512 to 1280; 1.032–1.23 at the 28 from 1344 to 4096; 1.063–1.169 at the 6 from 8192 to 13528; 1.028, 1.025, 1.015 at 16384, 16432, 20480; 1.129–1.313 at the 21 from 24576 to 65536; 21 of 81 sizes less than 5% faster, none slower", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts in aiter's 16×16 preshuffle, SiLU, MXFP4 activations, hidden 4096, inter 4096, top-2 over 257 global experts of which 32 are on the rank behind a mask; 81 token counts from 8 to 65536", date: "2026-12"}
---

# MXFP4 fused MoE under an expert mask (32 of 257 experts on the rank, top-2, hidden 4096, inter 4096)

One FlyDSL kernel for one rank's fused MoE under expert parallelism: every token arrives with global expert ids and
a mask over 257 experts, 32 local; a route counts only when its expert is local (about one in eight, estimated,
uniform routing). So it quantizes only routed rows, straight into the tile layout the first GEMM reads, and
stores a token's output directly when it has exactly one local route; three plans by token count. A route is a
(token, expert) pair; a row a local route in its expert's sorted list. With the pre-expert norm inside:
[cases/mxfp4_moe_norm_per_route_dim4096](mxfp4_moe_norm_per_route_dim4096.md); unmasked kernels on this layout:
[cases/fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md).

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

- **21 of 81 sizes less than 5% faster than the baseline, none slower:** 64 tokens 1.015; 192 and 320–448 (four sizes)
  1.036–1.049; 640, 704 and 896–1280 (nine) 1.029–1.048; 2688–2944 (three) 1.032–1.047; 3200 1.049; 16384, 16432,
  20480 1.028, 1.025, 1.015 *(field, E2)*. 32 measured 1.05, 576 and 2176 1.051. Gains of 1–5% may differ by
  GPU: nine sizes near 1.05 fell on both sides of it on two GPUs *(field, E2)*; `../moe/few_tokens.md` §2.
- **16384–20480 tokens: an expert's rows pass one 128-row tile; try a tail body for the partial tile
  (`../moe/grouped_tile_pricing.md` §5) or a 64-row tile (`../moe/grouped_sorted_tokens.md` §5), neither timed.**
  Above 4096 tokens a tile with any live row runs all 128 MFMA rows in stage 1 and whole 64-row halves in stage 2.
  An expert holds 2 · tokens / 257 rows on average (estimated): 105 at 13528, 127.5 at 16384, 159 at 20480, 191 at
  24576 tokens. Kernel 239.0, 300.0, 353.0, 358.0 µs, baseline about 279, 308, 358, 412 (computed): the kernel
  steps when the second tile starts, stays within 356.0–367.0 µs to 28672 tokens (223 rows, 1.268) while the
  baseline rises to about 465, and steps again at 32768 (255 rows, 435.0 µs) *(field, E2)*.
- **640–1280 tokens: nine of the last eleven sizes of the 16-row plan (not 768, 832).** At 1344
  the plan moves to 32-row tiles whose waves no longer split K and measured 1.069 (151.0 µs after 157.0 at 1280)
  *(field, E2)*; where the switch pays best was not timed, and `_config` gives no reason for 1344.
- **192–4096 tokens: route-and-gather reads every id in every workgroup** (8 routes a workgroup, routes / 256 ids
  a thread: 1024 workgroups × 32 loads at 4096 tokens); above 4096 a launch of its own sorts.
- **The workspace is sized as if every route were local:** one `torch.empty` a call for (32 + (routes − 32) // tile
  rows) tiles, 41.1 MB at 4096 tokens, 164.2 at 16384, 605.0 at 65536, about one route in eight written
  (estimated). Allocated every call (`../pitfalls/state_kept_across_calls.md`); graph replays leave that host time
  out (`../pitfalls/eager_call_host_time.md`).
- **At most 64 local experts** (counts one a lane, § Code 3).
- **SiLU, MXFP4 and the gate mode are written in:** `run` receives them, not reads them.
- **Above 4096 tokens an expert's rows come in no fixed order** (LDS-atomic ranks, an atomic base); only a row's
  place in a tile changes. Two runs were not compared.
- **Branches no plan takes:** the route-row reduce launch, the 32 × 32 MFMA, fp8 or fp32 route rows, the DMA load,
  the two-buffer LDS, the unsorted gather. A port can drop them.
- **Not covered:** 1–7 tokens and counts between the measured ones; another top-k or mask density; any port; a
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

**The grids** (from the kernel's formulas; tiles are the bound 32 + (routes − 32) // tile rows, not the live tiles):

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
  `out` goes through atomics; the direct store is what this kernel adds for a sparse rank.

**Moving to another model dim or local expert count** (read from the source; not built or timed). `run` takes `D`
from `hidden_states` and `E` from `w1`, both keys of `_build`.
- **Model dim `D`.** `_gather_input`, `_route_gather` load a row in `D // 2048` passes (`HALVES`) of 256 threads ×
  8 values; `_gemm1`'s zeroing stores `D // 8 // THREADS` vectors a row; stage 2 runs `D // BN2` (`_gemm2`) or
  `D // (16 * WN2 * NC2)` (`_stage2_small`) column tiles; weight and scale offsets (`_w1_operands` into
  `_weight_offset`, `_w2_scale`) take K = D as `K // 8`, `K // 128`, `K // 256`. All floors: `D` must divide by
  each.
- **Local experts `E`.** A wave holds an expert a lane: `_map_expert_tile` and `_map_expert_pairs` scan the
  per-expert tile counts over 64 lanes (`lane < E`) and take a tile's expert as `64 - popcount(ballot(prefix >
  tile))`; `_gather_input` and `_route_gather` read the counts the same way, and `_clear` zeroes them with 64
  threads. Built for ≤ 64 local experts; a wider count needs the block scan of `../moe/grouped_group_mapping.md` §5. E sizes the count arrays
  (`E * 4` and `E * R * 4` of the workspace, `E * 64` LDS words in `_gather_input`) and `first = min(E, R)`.

## Code

### 1. The plan by token count

`_config` sets the tiles per count; `_build` derives grids and the fused, multi-launch and
tall switches from it.

```python
        if M >= 1344:
            c.update(BM=32, WK1=1, LOADS1=2, RING1=True, TLOADS1=2)
    else:
        c.update(BM=128, BN1=128, PF1=True, KSTEP1=2, QSHUFFLE=True,
                 GROUP_M=4, BN2=128, KSTEP2=2, ROW_MAJOR2=True, SPLIT2=2, ZERO1=M >= 16384)
```

### 2. Route and gather in one launch: counts and the count ahead in one LDS word

`_route_gather`'s histogram adds.

```python
        _atomic_add(fx.add_offset(hist, (e >= 0).select(e, E + lane)), (c * 256 + tid < start).select(fx.Int32(0x10001), fx.Int32(1)))
```

### 3. A tile's expert from the per-expert counts: a wave scan and a ballot

`_map_expert_tile` (`../moe/grouped_group_mapping.md` §5).

```python
    mask = fx.Uint64(rocdl.ballot(T.i64, prefix > tile))
    expert = fx.Int32(64) - fx.Int32(fx.ctpop(mask))
```

### 4. MXFP4 quantization of a loaded row: four adjacent lanes own one scale block

`_quantize_loaded`.

```python
    a = _amax_reduce(a, 2, True)
```

### 5. Stage 2's epilogue: a store for a token with one local route, an atomic add otherwise

`_atomic_add_bf16x2`, `_local_routes` (counts off-rank routes by sign bits), the epilogue of `_stage2_small`.

```python
                            if n_local == 1:
                                _store(P, (token * D + n) // 2, fx.Vector.from_elements([fx.BFloat16(value), fx.BFloat16(high)]).bitcast(fx.Int32)[0])
                            if n_local != 1:
                                _atomic_add_bf16x2(P, (token * D + n) // 2, value, high)
```

### 6. 128-row tiles: zero `out` in stage 1, a contiguous run of tiles per XCD, row-tile groups

`_chiplet_order`; `_gemm1` (zeroing, then row-tile groups). Tile order across XCDs: `../gemm/schedule_and_locality.md` §2.

```python
    return chiplet * quotient + (chiplet < remainder).select(chiplet, remainder) + pid // 8
```

## Result

Per size in E2, read after aiter and the timer changed: a move from earlier readings is theirs as much as the kernel's.

| Tokens | Sizes | Plan | Speedup | Less than 5% faster | Kernel, µs |
|---|---|---|---|---|---|
| 8–128 | 5 | 3 launches, routing in the gather, 16-row tiles | 1.015–1.184 | 64 | 24.8–95.6 |
| 192–448 | 5 | 3 launches, route and gather, 16-row tiles | 1.036–1.055 | all but 256 | 121.0–145.0 |
| 512–1280 | 13 | the same, 256-thread stage 2 | 1.029–1.058 | 640, 704, 896–1280 | 145.0–157.0 |
| 1344–4096 | 28 | the same, 32-row tiles | 1.032–1.23 | 2688–2944, 3200 | 149.0–182.0 |
| 8192–13528 | 6 | 5 launches, 128-row tiles | 1.063–1.169 | none | 220.0–239.0 |
| 16384–20480 | 3 | the same, `out` zeroed in stage 1 | 1.015–1.028 | all 3 | 297.0–353.0 |
| 24576–65536 | 21 | the same | 1.129–1.313 | none | 356.0–709.0 |

On 32-row tiles the value rises with the tile's fill: 1.032–1.082 at 1344–2944 tokens, 1.049–1.107 at 3072–3584,
1.148–1.23 at 3712–4096, where an expert holds about 29 to 32 rows (estimated).

Not timed: any launch alone; the plans at each other's sizes; a tile height other than `_config`'s; the baseline's
own launches; a token with two local routes against one; any port; a second GPU.

## Evidence

- E2 [2026-12, gfx950 (MI355X), FlyDSL version not recorded, N=1, the speedup over the baseline and the kernel time, one run per kernel, after aiter moved to 1bba3f6f; a kernel tracer that signals only the timed kernels, its other settings not recorded] hidden 4096, inter 4096, top-2, 32 of 257 experts on the rank behind a mask, baseline aiter's fused MoE with SiLU on MXFP4 activations and the mask; tokens: speedup (µs), 8: 1.184 (24.8); 16: 1.149 (31.1); 32: 1.05 (44.1); 64: 1.015 (72.1); 128: 1.098 (95.6); 192: 1.049 (121.0); 256: 1.055 (121.0); 320: 1.042 (137.0); 384: 1.036 (145.0); 448: 1.041 (141.0); 512: 1.056 (145.0); 576: 1.051 (146.0); 640: 1.048 (147.0); 704: 1.048 (149.0); 768: 1.058 (149.0); 832: 1.052 (150.0); 896: 1.043 (150.0); 960: 1.046 (151.0); 1024: 1.039 (153.0); 1088: 1.037 (155.0); 1152: 1.033 (155.0); 1216: 1.035 (155.0); 1280: 1.029 (157.0); 1344: 1.069 (151.0); 1408: 1.074 (151.0); 1472: 1.071 (153.0); 1536: 1.07 (153.0); 1600: 1.072 (150.0); 1664: 1.082 (149.0); 1728: 1.062 (152.0); 1792: 1.056 (154.0); 1856: 1.064 (153.0); 1920: 1.058 (153.0); 1984: 1.053 (154.0); 2048: 1.074 (156.0); 2176: 1.051 (159.0); 2304: 1.059 (158.0); 2432: 1.071 (159.0); 2560: 1.064 (161.0); 2688: 1.047 (161.0); 2816: 1.036 (171.0); 2944: 1.032 (172.0); 3072: 1.081 (169.0); 3200: 1.049 (172.0); 3328: 1.083 (172.0); 3456: 1.102 (174.0); 3584: 1.107 (174.0); 3712: 1.148 (175.0); 3840: 1.18 (178.0); 3968: 1.178 (179.0); 4096: 1.23 (182.0); 8192: 1.114 (221.0); 8208: 1.063 (220.0); 8640: 1.092 (225.0); 9152: 1.096 (223.0); 12288: 1.121 (235.0); 13528: 1.169 (239.0); 16384: 1.028 (300.0); 16432: 1.025 (297.0); 20480: 1.015 (353.0); 24576: 1.152 (358.0); 24584: 1.151 (356.0); 26984: 1.23 (360.0); 28672: 1.268 (367.0); 32768: 1.163 (435.0); 36864: 1.129 (498.0); 40960: 1.151 (533.0); 41064: 1.151 (536.0); 41280: 1.159 (532.0); 45056: 1.174 (561.0); 49152: 1.184 (594.0); 49232: 1.203 (594.0); 53248: 1.184 (642.0); 57344: 1.232 (652.0); 57368: 1.246 (650.0); 57672: 1.259 (647.0); 58184: 1.277 (647.0); 59144: 1.274 (652.0); 61440: 1.313 (668.0); 65032: 1.3 (708.0); 65536: 1.276 (709.0); accuracy passed at every size; confirmed on two GPUs (2026-12, MI355X, FlyDSL 0.5.3, aiter 0.1.30.post2) at 8 tokens; at 192, 576, 896, 1856, 2048, 2176, 2432, 2688 and 2816 tokens the two GPUs fell on both sides of 1.05, a tie
