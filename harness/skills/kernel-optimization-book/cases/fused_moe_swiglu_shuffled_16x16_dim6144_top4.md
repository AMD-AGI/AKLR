---
title: "MXFP4 fused MoE with gpt-oss's clamped SwiGLU on bf16 activations, hidden 6144, 128 experts, top-4, inter 384 or 768, 16×16-shuffled weights, 1–248 tokens — fp4 weights converted in registers for bf16 MFMAs; a workgroup row per route up to 16 tokens, four launches on 16-row expert tiles above; inter 768 under aiter at all 32 sizes from 24 tokens"
kind: case
ops: [moe, fused_moe]
dtypes: [mxfp4, bf16]
regimes: ["tokens 1-16", "tokens 17-248"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's fused MoE with SwiGLU on bf16 activations, as stored with the kernel, one run", value: "5.306, 5.041, 3.59, 3.275, 2.584, 2.358, 1.778 at 1, 2, 4, 5, 8, 9, 16 tokens (two launches); 1.232, 1.243, 1.225, 1.173, 1.124 at 17, 24, 32, 64, 128 (four launches)", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts in aiter's 16×16 preshuffle, gate and up rows separated, SwiGLU limit 7.0, hidden 6144, 128 experts, top-4, inter 384; 12 token counts from 1 to 128", date: "2026-12"}
  - {metric: "speedup over aiter's fused MoE with SwiGLU on bf16 activations, as stored with the kernel, one run", value: "2.244, 1.728, 1.508, 1.316, 1.19, 1.251, 1.038 at 1, 2, 4, 5, 8, 9, 16 tokens (two launches); 0.899–0.994 at the 32 sizes from 24 to 248 (four launches), all 32 under 1.0, the lowest 0.899 at 240, the highest 0.994 at 32", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts in aiter's 16×16 preshuffle, gate and up rows separated, SwiGLU limit 7.0, hidden 6144, 128 experts, top-4, inter 768; 39 token counts from 1 to 248", date: "2026-12"}
---

# MXFP4 fused MoE with gpt-oss's clamped SwiGLU on bf16 activations (hidden 6144, 128 experts, top-4)

Two FlyDSL kernels, one text but for the offsets of `w2`'s scales, for gpt-oss's MoE at inter 384 and 768 below 256
tokens, where the activations stay bf16: each fp4 weight word is converted to bf16 in registers for bf16 MFMAs. Up to
16 tokens two launches with a workgroup row per route; from 17 four launches on 16-row expert tiles. A route is one
(token, expert) pair. The SiLU layer on the same weights with MXFP4 activations:
[cases/fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md); which precision aiter keeps: `../moe/INDEX.md` § What
it computes.

| File under `sources/fused_moe_swiglu_shuffled_16x16_dim6144_top4/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, gpt-oss SwiGLU on bf16 activations, hidden 6144, 128 experts, top-4, inter 384: bf16 MFMAs on fp4 weights converted in registers; two launches up to 16 tokens, four on 16-row tiles above; 1–128 tokens (12 sizes) | 612 |
| `kernel_2.py` | FlyDSL, the text of `kernel_1.py` for inter 768, its `w2` scale offsets written for a multiple of 256; 1–248 tokens (39 sizes), under the baseline at all 32 sizes from 24 tokens | 609 |

## Applies when

- **Op.** In each of a token's 4 experts: gate = x · W1[rows 0 to inter − 1], up = x · W1[the next inter rows]; gate
  clamped from above at `swiglu_limit`, up to ± `swiglu_limit`; y = gate · sigmoid(1.702 · gate) · (up + 1), rounded
  to bf16; output y · W2. `out` is the routing-weighted sum over the token's routes, bf16. Below 256 tokens neither x
  nor y is rounded to an MX format.
- **Operands.** `hidden_states` bf16 (tokens × 6144); `w1` fp4 e2m1 (128 × 2 · inter × 6144) and `w2` (128 × 6144 ×
  inter) in aiter's 16×16 preshuffle, an E8M0 scale per 1 × 32 in the shuffled layout with columns padded to a
  multiple of 8 (at inter 384 `w2` has 12 scale blocks a row in 16 columns); `topk_weights` fp32, `topk_ids` int32
  (tokens × 4, distinct); `swiglu_limit` fp32, 7.0 at every stored size. No expert mask.
- **Baseline.** aiter's `fused_moe` with SwiGLU, `per_1x32`, gate and up rows separated, routing weight in stage 2;
  bf16 activations below 256 tokens, MXFP4 from 256.
- **Sizes.** Inter 384: 12 token counts, 1–128; inter 768: 39, 1–248. Both raise at 256 tokens and more.
- **Accuracy** `bounded`: SQNR ≥ 10 dB against a float32 reference that rounds only y to bf16; no atomics into `out`;
  passed at all 51 sizes. FlyDSL 0.3.2 or later.

## Counter-signals

- **Inter 768 from 24 to 248 tokens: under the baseline at all 32 sizes, 0.899–0.994, on the four-launch plan.** 0.923
  at 24, the highest 0.994 at 32, 0.899–0.93 from 176 up *(field, E2)*; the two-launch plan stored 1.038–2.244 to 16
  tokens, under 1.05 only at 16. Kernel minus baseline (baseline estimated as stored speedup × stored kernel time) is
  0.7 µs at 32 tokens to 18.8 at 240; for 1.05 the kernel would need 94.1 µs at 24 tokens, 136.8 at 64, 158.6 at 128,
  160.3 at 248: 6.0–26.7 µs less, 5–14%. What to try there is listed under § Result. What the plan does there, read from the source:
  - **Four launches**: routing (one workgroup), stage 1, stage 2, a combine. Stage 2 writes every route's 6144 outputs
    as fp32 for the combine to read back: 2.36 MB at 24 tokens, 24.4 MB at 248, against 0.29 and 3.05 MB of `out`.
  - **16-row tiles, mostly padding**: an expert holds tokens / 32 routes on average (estimated, uniform routing), 0.75
    at 24 tokens, 7.75 at 248; rows past the count gather the tile's first route again and are computed and dropped
    (`../moe/grouped_sorted_tokens.md` §5; `../moe/grouped_tile_pricing.md` §5).
  - **Four bf16 MFMAs and 16 conversions per 128 values of K and 16-column tile** (§ Code 1); the scaled atom takes
    128 values of K in one MFMA, on MX operands only: 16 cycles with fp4 activations, 32 with fp8, against 4 × 16
    (`../hardware/gfx950/matrix_core.md` §1).
  - **Grids sized to a bound**: (routes + 15 · min(routes, 128) + 15) // 16 tile rows, 96 at 24 tokens and 182 at 248;
    rows past the tile count read it and end (`../moe/grouped_group_mapping.md` §3).
- **The same text at inter 384 stored 1.124–1.243 on the same plan** (17–128 tokens) *(field, E1)*: at 768 stage 1 has
  twice the column tiles and stage 2 twice the K. Which stage loses the time, and the baseline's launches, were not
  timed or read.
- **The plan switches at routes ≤ 64 (17 tokens) and the time steps there**: inter 384 40.3 µs at 16 tokens, 59.3 at
  17, the baseline about 71.7 and 73.1 µs (computed) *(field, E1)*; inter 768 1.038 (75.3 µs) at 16, 0.923 (107.0 µs)
  at 24 *(field, E2)*. A per-route plan past 64 routes was not built (§ Code 5).
- **256 tokens and more: refused.** `run` raises; the routing launch gives each route a thread of one workgroup (1020
  routes at 255 tokens); from 256 the reference rounds activations to MXFP4, which this design does not do.
- **Hidden size is not checked**: the two-launch stage 1 loads hidden / 512 dwords a thread in 16-byte loads; a hidden
  size not a multiple of 2048 leaves columns unread without an error.
- **A route's row in its tile is its arrival order** (LDS atomics), so it changes between runs; each route keeps its
  own MFMA row and the combine sums in route order. Two runs were not compared.
- **Host work in every call**: five scratch tensors allocated per call ("two streams calling one Point at once must not
  share the route counters"; `../pitfalls/state_kept_across_calls.md`), which graph-replay timing leaves out
  (`../pitfalls/eager_call_host_time.md`). One compile per token count.
- **No record behind** "Per-route stage 1 reads its weights cached at five tokens, non-temporally elsewhere (raced
  per M)". Not covered: 256 tokens and more, an expert mask, another top-k, any port, a second GPU.

## Mechanism

**bf16 MFMAs on fp4 weights** (§ Code 1). A lane loads 16 bytes of a weight tile (32 fp4 of one row) and one dword of
E8M0 scales (two K chunks × two 16-row tiles); each word becomes eight bf16 by four `cvt_scalef32_pk_bf16_fp4`,
which scale as they convert; `mfma_f32_16x16x32_bf16` on the token's bf16 accumulates in fp32; clamp and SwiGLU on the
fp32 sums (`exp2`, one division), y stored bf16.

**Up to 16 tokens (≤ 64 routes): two launches.**

- **Stage 1**, grid (inter / 16, routes), 256 threads: four waves each a quarter of K (12 chunks of 128), the expert
  from `topk_ids`, no sort. The token row goes through LDS ("each wave reads back only the token-row dwords it wrote
  itself, so no barrier is needed"); all 12 weight chunks issued before the first MFMA; the waves' partials summed in
  LDS in wave order (`../gemm/small_m.md` §5; on MX-fp8:
  [cases/fused_moe_interleave_swiglu_hidden7168](fused_moe_interleave_swiglu_hidden7168.md)).
- **Stage 2**, grid (384, tokens): 16 output columns of one token, one wave per route, partials added in route order
  by 16 threads, bf16 store; no atomic, no zeroing of `out`.

**From 17 tokens: four launches on 16-row expert tiles.**

- **Routing** (§ Code 2), one workgroup, a thread per route (≥ 256 threads): ranks from LDS atomic adds, a routes
  table per expert, the first 128 threads scan the tile counts so tiles come in expert order.
- **Stage 1** (§ Code 3), grid (inter / 64, tile bound): four 16-column tiles, one a wave, over all 48 chunks of K;
  the tile's 16 rows through an LDS ring of two windows of two chunks, each issued "just ahead of" its weights, which
  run four chunks ahead of the MFMAs; non-temporal weight loads.
- **Stage 2** (§ Code 4), grid (24, tile bound): 16 routes × 256 columns; all of y's K (3 or 6 chunks) to LDS behind
  one barrier; live rows stored × routing weight as fp32.
- **Combine** (§ Code 4), tokens × 6 workgroups: the token's 4 rows added in route order, bf16
  (`../moe/grouped_sorted_tokens.md` §6; launch cost: `../moe/few_tokens.md` §1).

Grids (from the file's formulas, tile rows the bound): inter 768 16 tokens 3072 + 6144 workgroups; 24 tokens 1152,
2304, 144 combine; 248 tokens 2184, 4368, 1488; inter 384 128 tokens 912, 3648, 768 (12.6 MB of fp32 rows).

**Porting** (read from the sources; no port was made or timed). Taken from the call: token count (one compile each),
hidden, inter, experts (from `w1`), top-k, the limit. Written in: fewer than 256 tokens and two launches while
tokens × top-k ≤ 64; hidden a multiple of 2048, unchecked; 16 routes a tile, the load-ahead depths; bf16 and fp4
dtypes, unchecked.

- **Another inter dim: take `kernel_1.py`** (a multiple of 128): its scale offsets pad to 8 columns; `kernel_2.py`
  reads `w2`'s scales as inter / 32 columns, right only for a multiple of 256 (§ Code 6).
- **More experts or routes**: the routing workgroup's thread count is the route count and its scan is unrolled over
  the experts; more needs a multi-workgroup sort (`../moe/grouped_sorted_tokens.md` §7).
- **MX activations** (from 256 tokens): the scaled fp4 MFMA replaces § Code 1, as in
  [cases/fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md).

## Code

Port from the files; entries 1–5 point into `kernel_2.py` (entries 1–3 are the same lines in `kernel_1.py`), 6 into
`kernel_1.py`.

### 1. fp4 weights to bf16 in registers, and the gate and up MFMAs of one K chunk

`_fp4x8` (line 42) converts one dword with four `cvt_scalef32_pk_bf16_fp4`; `_gate_up` (line 76) runs four gate and
four up MFMAs per chunk. Not in a card: `../gemm/mainloop.md` §5 only names the scaled atom; rates in
`../hardware/gfx950/matrix_core.md` §1, §4; in Gluon, timed against quantized activations: `../triton/gluon/mfma.md` §2.2.

```python
    for sel in range_constexpr(4):
        pair = rocdl.cvt_scalef32_pk_bf16_fp4(v2bf16, _raw(word), _raw(scale), sel)
        words.append(fx.Vector(pair).bitcast(fx.Int32)[0])
```

### 2. The routing launch: ranks from LDS atomics, tiles in expert order

`_route` (line 124): a route's rank on its expert from a workgroup-scope atomic add, then a scan of the per-expert tile
counts; the route of rank 0, 16, 32, … writes its tile's (expert, first rank) into `MAP`.

```python
    if act:
        if slot % BM == 0:
            tile = tb[e] + slot // BM
            _p(MAP, fx.Int32)[tile * 2] = e
            _p(MAP, fx.Int32)[tile * 2 + 1] = slot
```

### 3. Stage 1 on a tile: the rows through a two-window LDS ring

`_k_walk_lds` (line 91): `W` = 2 chunks a window, `PF` = 4 chunks of weights in flight; a window is issued with its
first chunk's weights so it lands with them.

```python
    def issue(c):
        if c % W == 0:
            xr[c // W] = [_vec4(X, xbase + (c + q) * 64) for q in range(W)]
        w[c] = _weights(wsrc, sc, c)
```

### 4. Stage 2 on a tile stores weighted fp32 rows; a last launch sums them in route order

The fp32 store at line 481 and `_combine` (line 485, 4 columns a thread, `out[t, c]` the in-order sum of the token's
`TOP` rows).

```python
                    _p(Z, fx.Float32)[rj * D + (nbase + b) * 16 + lane % 16] = accs[b][j] * wj
```

### 5. The plan: per route up to 64 routes, tiles above

`_build` (line 504) picks the plan and sizes five scratch tensors; the launches at line 544.

```python
    DIRECT = R <= 64
    # Per-route stage 1 reads its weights cached at five tokens, non-temporally elsewhere (raced per M).
    NT1 = 0 if DIRECT and M == 5 else 2
    max_tiles = (R + (BM - 1) * min(R, E) + BM - 1) // BM
```

### 6. `kernel_1.py`: `w2`'s scale columns padded to 8

`_w2_offsets` (line 297 in both files); `kernel_2.py` line 305 writes `e * (D * (I // 32))` and `I // 256 * 256`.

```python
    # I=384 has 12 logical blocks but 16 physical columns, not 12.
            (e * (D * ((I + 255) // 256 * 8)) + (n16 // 2) * ((I + 255) // 256 * 256) + (lane // 16) * 64 + (lane % 16) * 4) >> 2
```

## Result

Stored with each kernel, one run per kernel, the ruler's settings not stored *(field, E1, E2)*; per size in E1, E2.

| Inter, plan | Tokens | Speedup | Kernel, µs |
|---|---|---|---|
| 384, two launches | 1–16 | 5.306 at 1 to 1.778 at 16 | 10.3 to 40.3 |
| 384, four launches | 17–128 | 1.232, 1.243, 1.225, 1.173, 1.124 | 59.3, 62.3, 66.4, 90.6, 98.9 |
| 768, two launches | 1–16 | 2.244 at 1 to 1.038 at 16 | 11.5 to 75.3 |
| 768, four launches | 24–248 | all 32 under 1.0: 0.923 at 24, highest 0.994 at 32, lowest 0.899 at 240 | 107.0 at 24 to 185.0 at 248 |

At 128 tokens the kernels stored 98.9 µs (inter 384) and 171.0 µs (768), the baseline about 111.2 and 166.6 µs
(estimated): doubling inter cost the kernel 1.73×, the baseline 1.50×.

Not timed: either stage, the routing or the combine alone; the two-launch plan past 16 tokens; the baseline's
launches. **To try at inter 768 from 24 to 248 tokens** (a gain is of the kernel named, against its version before;
a stored speedup is over that layer's own baseline):

- **Stage 2 adds into `out`** by packed bf16 atomics, `out` zeroed first: no combine, no fp32 rows. +4.0% to +5.6% at
  64–256 tokens on hidden 4096, 256 experts, top-6, inter 256 (`fused_moe_interleave_swiglu.md` § Mechanism, its
  E11). Route rows or atomics, and two runs' bits: `../moe/grouped_sorted_tokens.md` §6.
- **The routing inside stage 1**: a launch fewer; on an MXFP4 SiLU MoE (257 experts, top-9, inter 256) it saved
  3.5–5.3 µs at 4–64 tokens, 5.7 and 8.7 µs at 128 and 256; a near-empty launch read about 4 µs on the earlier
  tracer (`../moe/few_tokens.md` §1–§2, its E12 and E14); an empty kernel reads about 2.2 µs on the ruler's timer
  since it signals only the timed kernels (`../pitfalls/profiled_timer_floor.md` E9).
- **MX-fp8 activations on the scaled MFMA** in place of § Code 1: +9.5%, +6.1%, +3.1% at 1, 2, 4 tokens on hidden
  7168, 384 experts, top-6, inter 768 (`fused_moe_interleave_swiglu_hidden7168.md` § Mechanism, its E7). Not known:
  whether `out` stays in this layer's bound below 256 tokens.
- **K starts staggered** by expert block: +2.8% to +7.7% at 16–256 tokens on hidden 4096, 32 of 256 experts local,
  inter 2048 (`fused_moe_interleave_swiglu.md` § Mechanism, its E10).
- **24–64 tokens: two launches, routes grouped by expert**: the hidden 5120, 129-expert, top-4, inter 640 kernel runs
  up to 4 routes of an expert as MFMA rows of one stage-1 workgroup (ballots), then a per-token stage 2: 1.246–1.386
  stored at 25–50 tokens (`fused_moe_interleave_swiglu_hidden7168.md` § Applies when, § Mechanism, its E13). A rebuild
  on this file's bodies, not a run: it takes gate/up-interleaved weights and SiLU(gate)·up on MX-fp8 and checks
  neither, so here it returns wrong output, no error.
- **72–248 tokens: stage 1 per expert on route lists, an expert-major atomic stage 2**: the inter-256 kernel of
  `fused_moe_interleave_swiglu.md` §3, §4 and § Mechanism, +10.4% to +21.5% at 32–256 tokens, from 64 over aiter's
  kernels (its E11); 1.182, 1.152 and 1.086 stored at 64, 128 and 256 *(field, E3)*. Also a rebuild: it asserts hidden
  4096 and inter 256, runs MX-fp8, and its switches are route counts set for 256 experts.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] hidden 6144, 128 experts, top-4, inter 384, SwiGLU limit 7.0, baseline aiter's fused MoE with SwiGLU on bf16 activations; tokens: speedup (µs), 1: 5.306 (10.3); 2: 5.041 (11.2); 4: 3.59 (16.2); 5: 3.275 (18.3); 8: 2.584 (23.9); 9: 2.358 (27.8); 16: 1.778 (40.3); 17: 1.232 (59.3); 24: 1.243 (62.3); 32: 1.225 (66.4); 64: 1.173 (90.6); 128: 1.124 (98.9); the accuracy check stored with every size reads passed (MXFP4 fused MoE with gpt-oss's SwiGLU)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] the same layer and baseline at inter 768; tokens: speedup (µs), 1: 2.244 (11.5); 2: 1.728 (16.4); 4: 1.508 (24.3); 5: 1.316 (29.8); 8: 1.19 (42.7); 9: 1.251 (47.2); 16: 1.038 (75.3); 24: 0.923 (107.0); 32: 0.994 (113.0); 40: 0.942 (130.0); 48: 0.975 (137.0); 56: 0.962 (140.0); 64: 0.927 (155.0); 72: 0.959 (160.0); 80: 0.969 (162.0); 88: 0.979 (164.0); 96: 0.981 (167.0); 104: 0.966 (172.0); 112: 0.974 (169.0); 120: 0.973 (171.0); 128: 0.974 (171.0); 136: 0.953 (174.0); 144: 0.949 (175.0); 152: 0.951 (176.0); 160: 0.943 (177.0); 168: 0.942 (177.0); 176: 0.922 (178.0); 184: 0.93 (179.0); 192: 0.929 (179.0); 200: 0.927 (180.0); 208: 0.916 (181.0); 213: 0.921 (184.0); 214: 0.922 (182.0); 216: 0.912 (182.0); 220: 0.918 (182.0); 224: 0.922 (182.0); 232: 0.908 (183.0); 240: 0.899 (186.0); 248: 0.91 (185.0); the accuracy check stored with every size reads passed (MXFP4 fused MoE with gpt-oss's SwiGLU)
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over aiter's fused MoE and the kernel time stored with that kernel as of this month, one run; the ruler's settings are not stored with the values] another layer and kernel, the inter-256 kernel of cases/fused_moe_interleave_swiglu (clamped SwiGLU on gate/up-interleaved weights, hidden 4096, 256 experts, top-6, inter 256, MX-fp8 activations): speedup 1.303, 1.19, 1.182, 1.152, 1.086 at 16, 32, 64, 128, 256 tokens; kernel 25.1, 41.7, 56.7, 67.6, 75.2 µs; the accuracy check stored with every size reads passed
