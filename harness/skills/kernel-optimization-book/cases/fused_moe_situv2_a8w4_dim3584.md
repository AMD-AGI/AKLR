---
title: "MXFP4 fused MoE with SiTUv2 on MXFP8 activations, hidden 3584, top-16: 896 experts at inter 384, or 112 of 896 behind a mask at inter 3072, 4–16384 tokens — nine drivers, a plan by token range over copies of aiter's two-stage MoE: the sort folded into stage 1 to 64 tokens, atomics or route rows and a reduce"
kind: case
ops: [moe, fused_moe]
dtypes: [mxfp4, fp8, bf16]
regimes: ["tokens 4-112", "tokens 893-2732", "tokens 6144-16384"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' driver files"
measured:
  - {metric: "speedup over aiter's fused MoE with SiTUv2 on MXFP8 activations, as stored with each kernel, one run per kernel", value: "896 experts, inter 384: 1.038–1.179 at 4–64 tokens; 1.067 at 893, 1.369 at 2732; 1.377–1.594 from 6144 to 16384", gpu: MI355X, workload: "hidden 3584, 896 experts, top-16, inter 384, SiTUv2 (beta 4.0, linear beta 25.0); 17 token counts from 4 to 16384", date: "2026-12"}
  - {metric: "speedup over the same baseline with the expert mask, as stored with each kernel, one run per kernel", value: "112 of 896 experts local, inter 3072: 3.586 at 8 tokens, 1.089–1.166 at 12–112; 1.238 at 893, 1.504 at 2732; 1.314–1.415 at 9397 and 16384", gpu: MI355X, workload: "the same layer, 112 local experts of 896 behind a mask, inter 3072; 17 token counts from 8 to 16384", date: "2026-12"}
---

# MXFP4 fused MoE with SiTUv2 on MXFP8 activations (hidden 3584, top-16; 896 experts, or 112 of 896 behind a mask)

Ten FlyDSL kernels on nine driver texts for Kimi-K3's experts with 8-bit activations: all 896 experts at inter 384,
and 112 local experts of 896 behind a mask at inter 3072. Each driver is a `kernel.py` of 274–512 lines over its own
copies of 24 modules of aiter's FlyDSL two-stage MoE (12 identical in all nine); no aiter import at run time. A route
is one (token, expert) pair, 16 a token; a sort block is 32 or 64 sorted rows of one expert. The same layer on MXFP4
activations, with a head launch instead of a plan table: [cases/fused_moe_situv2_a4w4_dim3584](fused_moe_situv2_a4w4_dim3584.md);
SGLang's form in Gluon: [cases/mxfp4_latent_moe_gluon_dim7168](mxfp4_latent_moe_gluon_dim7168.md).

| Driver | Shape | Tokens stored | Stored speedup |
|---|---|---|---|
| T1 | 896 experts, inter 384 | 4, 8, 16, 24, 32, 48, 64 | 1.069–1.179 |
| T2 | the same | 8, 12, 16, 24, 32 | 1.038–1.079 |
| T3 | the same | 893, 2732 | 1.067, 1.369 |
| T4 | the same (two kernels, one text) | 6144, 7680, 9397, 15360, 16384; 8192, 8832 | 1.377–1.594 |
| E1 | 112 of 896 local, inter 3072 | 8, 12, 16, 24, 32 | 3.586; 1.108–1.166 |
| E2 | the same | 40, 48, 56, 60, 64, 80, 96, 112 | 1.089–1.137 |
| E3 | the same | 893, 2732 | 1.238, 1.504 |
| E4 | the same | 9397, 16384 | 1.415, 1.335 |
| E5 | the same | 9397, 16384 | 1.391, 1.314 |

| File under `sources/fused_moe_situv2_a8w4_dim3584/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (25 files, entry `kernel.py`) | FlyDSL, driver T1 over its copies of aiter's two-stage MoE modules: 896 experts at inter 384; the sort, the token quantization (into the LDS A tiles) and the zeroing of `out` folded into stage 1 up to 64 tokens, in sort blocks of at most 16 routes; stored at 4–64 tokens | 20,044 |

## Applies when

- **Op.** A token's row is rounded to MXFP8 (e4m3, one E8M0 scale per 32). Per expert: g = beta · tanh(gate / beta) ·
  sigmoid(gate), u = linear_beta · tanh(up / linear_beta), y = g · u rounded to bf16 and again to MXFP8, output
  y · W2; `out` (bf16) sums routing weight × output over the token's routes. Under the mask ids are global and only
  the rank's experts contribute.
- **Operands.** `hidden_states` bf16 (tokens × 3584); fp4 e2m1 `w1` (896 × 768 × 3584, or 112 × 6144 × 3584) and
  `w2` (896 × 3584 × 384, or 112 × 3584 × 3072), gate and up rows interleaved, E8M0 scale per 1 × 32;
  `topk_weights` fp32, `topk_ids` int32 (tokens × 16, distinct per token); `expert_mask` int32 (896) when masked;
  `beta` 4.0, `linear_beta` 25.0.
- **Baseline.** aiter's `fused_moe` with `ActivationType.Situv2`, `QuantType.per_1x32` and `AITER_SITUV2_A8W4=1`
  (the environment, not the call, selects 8-bit activations): SGLang's path for these experts.
- **Accuracy.** SQNR ≥ 20 dB on `out` against a float32 reference with these rounding points; passed at all 40
  stored values. aiter's own output read −3.0 dB against an MXFP8 reference at 16 and 64 tokens
  (`../moe/INDEX.md` § What it computes): check against the reference, not the baseline.

## Counter-signals

- **896 experts, 24 and 32 tokens: T2 stored 1.049 and 1.038**, T1 1.069 and 1.084 *(field, E1)*. Start from T1: it
  stored above T2 at every shared size (8, 16, 24, 32 tokens; separate runs); the two differ in three rows of the per-count table
  (§ Code 1), the fold bound (64 against 32) and unread module copies. The book reads these kernels within 1–6% of a
  read-only stream of the touched weights from 40 tokens (`../moe/INDEX.md` § Bottleneck by regime): little is left
  for a plan change; 2–5% gains differ by GPU (`../moe/few_tokens.md` §2).
- **896 experts, 893 tokens: 1.067** (T3, 32-row tiles, atomic stage 2) against 1.369 at 2732 (64-row tiles, reduce)
  *(field, E1)* and 1.238 masked at 893 *(field, E2)*. A 32-row sort block holds 16 routes on average at 893 tokens
  (estimated: 16 · tokens / 896).
- **Masked, 8 tokens: 3.586 is the baseline's time.** E1 stored 47.3 µs at 8 and 75.9 at 12; the baseline follows
  as about 169.6 and 85.2 µs, slower at 8 than at 12 *(field, E2)*. The book's own timing read 3.20 at 8 and 1.134
  at 40 (`../moe/INDEX.md` § Bottleneck by regime). From 12 tokens E1 stored 1.108–1.166.
- **Masked, 9397 and 16384: start from E4**, 2.3% and 0.9% less kernel time than E5, one run each *(field, E2)*;
  whether the gaps hold in a second run was not checked.
- **A plan row belongs to its module copies.** Only `k_wave` and stage-2 `spart` exist in every driver; `a_jit`,
  `grid_m`, `occupancy`, `b_depth2`, `tsplit`, `lanes`, `ks`, `spa`, `real_rows`, `jita`, `static_n` exist only in
  the copies that pass them: moving a row needs the module code behind it.
- **Comments that state a measurement give no run** (§ Code 4, 5). **T4 raises** when tokens × 16 × the MXFP6 route-row bytes reach 2 GiB (32-bit byte offsets).
- **Host work in every call**: `forward` allocates sort tables, quantized rows and route rows per call (safe across
  streams, `../pitfalls/state_kept_across_calls.md`); graph-replay timing leaves it out
  (`../pitfalls/eager_call_host_time.md`).
- **Not covered:** 1–3 tokens; 65–892 tokens unmasked and 113–892 masked (a row nothing was stored for); another
  top-k; any port.

## Mechanism

`_plan(tokens, inter)` returns the sort-block rows, stage-1 tile and knobs, and stage-2 tile and epilogue (inter ≤ 512
selects the 896-expert rows). `forward` runs: the routing sort into per-expert blocks; MXFP8 quantization of each
token row once, scales in sorted-row order; stage 1 (gate/up GEMM fp8 × fp4, SiTUv2 and MXFP8 quantization in the
epilogue, one row per sorted route); stage 2 (down GEMM) adding weighted routes into `out` with atomics, or writing
one row per route that a reduction sums in fixed order (`../moe/grouped_sorted_tokens.md` §6). Rows each driver's
stored sizes take (stage 1 is rows × columns × K):

| Driver | Tokens | Block | Stage 1 | Stage 2 | Sort and quantization |
|---|---|---|---|---|---|
| T1 | 4–64 | 32 | 32 × 128 × 256; waves per EU 3 or 4, XCD swizzle by token count; `b_nt` 2 | 16 × 128 × 128, row stride 32, atomic, `nt` | folded into stage 1, to 64 tokens |
| T2 | 8–32 | 32 | the same, its own table | the same | folded, to 32 tokens |
| T3 | 893 | 32 | 32 × 128 × 256, 4 waves/EU, XCD-local order, `b_nt` 2 | 32 × 256 × 128, atomic, `nt` | one sort-and-quantize call |
| T3 | 2732 | 64 | 64 × 128 × 256, 3 waves/EU, `b_nt` 2, A from LDS just in time | 64 × 256 × 128, MXFP8 route rows + reduce, 8 m-blocks a partitioner group | the same; `out` not zeroed |
| T4 | 6144–16384 | 64 | 64 × 256 × 128, 3 waves/EU, `b_nt` 0, XCD swizzle 1 | 64 × 256 × 128, MXFP6 route rows + reduce | the sort, may quantize; `out` not zeroed |
| E1 | 8 | 32 | 32 × 64 × 256, K over 2 wave groups, 3 waves/EU | 32 × 256 × 256, atomic, only A rows holding a route | sort maps ids to local, quantizes |
| E1 | 12–32 | 32 | 32 × 256 × 256 at 12, 24; 32 × 128 × 256 at 16, 32; 2 waves/EU at 12, else 3 | 32 × 128 × 256 at 12, 24, 32; 32 × 256 × 128 at 16; atomic | the same |
| E2 | 40–112 | 32 | 32 × 128 × 256, 3 waves/EU, grid capped | 32 × 128 × 256, K in thirds, atomic, padding rows of A skipped | sort over local experts; its last kernel quantizes |
| E3 | 893 | 32 | 32 × 256 × 512, 3 waves/EU | 32 × 256 × 128, atomic | sort over local experts, quantizing and zeroing |
| E3 | 2732 | 64 | 64 × 256 × 256, 2 waves/EU, `b_nt` 3, grid rows from expected routes, A just in time | 64 × 256 × 128, atomic | the same |
| E4, E5 | 9397, 16384 | 64 | 64 × 256 × 256, 4 waves/EU, `b_nt` 0, grid capped | 64 × 256 × 128, atomic, an expert's blocks walked per XCD range | quantizer launch, then sort; stage 1 zeroes `out` |

- **The fold (T1, T2; § Code 2).** No mask, 32-row blocks, hidden % 256 == 0 and tokens ≤ the bound (64 in T1, 32 in
  T2): stage 1 sorts, quantizes the tokens into LDS and zeroes `out`; two launches in all. Stage 2 runs 16-row tiles
  at the head of each 32-row block. The MXFP4 form with its code:
  [cases/fused_moe_situv2_a4w4_dim3584](fused_moe_situv2_a4w4_dim3584.md) §5; why a launch matters here:
  `../moe/few_tokens.md` §1.
- **Per-count knobs.** T1 and T2 take waves per EU and XCD swizzle from a table by exact count, (3, 0) otherwise
  (§ Code 1); E1 picks widths and stage-2 K in four comparisons (§ Code 3); see `../moe/grouped_host_autotune.md` §5.
- **Sorting over the local experts** (E1–E3). The sort runs over the 112 local experts, mapping to global ids through
  the mask, and grids are sized from that bound: E2 caps stage 1 at 112 + routes / 32 blocks; E3 at 2732 launches
  the rows the expected routing fills and strides over any further ones (`../moe/grouped_sorted_tokens.md` §2). In
  E1 (up to 32 tokens, each expert's routes fit one block) the sort also quantizes.
- **Stage 2 by reduce** (T3 at 2732, T4): route rows in MXFP8 or MXFP6 without the routing weight, which the reduction
  applies; unmasked, the reduction writes every element of `out`, so nothing zeroes it.
- **E4 against E5** (§ Code 6). Above 2048 tokens both quantize before the sort; in E4 that launch also builds the
  sort's mesh rows and route counts, in E5 it zeroes them and a further launch lays the scales out in sorted order.
  Stage-1 grid cap: expected blocks + one partial block per expert in whole XCD groups (E4), or a quarter over that
  (E5); a tail launch covers skew.

**Porting.** Tokens, hidden, inter, experts (`w1` or mask) and top-k come from the call; written in: the range bounds
1024 and 4096, the per-count tables, inter ≤ 512 for unmasked rows, the fold's hidden % 256, T3's power-of-two top-k
in its fused sort, the tiles and knobs, SiTUv2 and the dtypes. An expert holds 16 · tokens / 896 routes on average
(estimated): 1 at 56 tokens, 16 at 896, 293 at 16384; another expert count or mask density moves the tile heights.

## Code

Entries 1 and 2 are from T1's `kernel.py` under `sources/fused_moe_situv2_a8w4_dim3584/kernel_1/` (the fold itself is
in its `mixed_moe_gemm_2stage_common.py`, `_fold_sort`, `fold_tokens`); entries 3–6 are from drivers not carried.
A stage-1 entry is `tile_m`, `tile_n`, `tile_k`, `waves_per_eu`, `b_nt` (weight-load cache modifier; 2 is
non-temporal in the book's other FlyDSL MoE kernels), `xcd_swizzle`; `_layout2(rows, columns, K, epilogue, …)` is
stage 2.

### 1. T1: stage-1 knobs by exact token count, and the row for up to 1024 tokens

`_TP8_SMALL_WAVES_XCD` maps a count to (waves, swizzle): `8: (3, 64)`, `16: (4, 8)`, 32–64 `(4, 0)`, 12 and 24
`(3, 0)`; T2's table differs in `8: (3, 4)`, `16: (4, 0)`, `32: (3, 0)`. `_plan`, the row:

```python
            waves, xcd = _TP8_SMALL_WAVES_XCD.get(tokens, (3, 0))
            stage1 = dict(tile_m=32, tile_n=128, tile_k=256, waves_per_eu=waves, b_nt=2, xcd_swizzle=xcd)
            return 32, stage1, _layout2(32, 256, 128, "atomic", nt=True)
```

### 2. T1: the sort folded into stage 1

`forward`, from `sort_max = FOLD_SORT_MAX_TOKENS if inter <= 512 else LDS_SORT_MAX_TOKENS`:

```python
if expert_mask is None and block_m == 32 and tokens <= sort_max and dim % 256 == 0 and layout:
    if inter <= 512:
        # stage 1 sorts, quantizes the tokens into LDS and zeroes ``out``: a1 and its scales only fill arguments
        fold = (hidden_states, topk_ids, topk_weights, sorted_weights, out)
        stage2 = dict(stage2, BM=FOLD_BLOCK_ROUTES, SBM=FOLD_BLOCK_ROUTES, BN=128, m_stride=block_m, spart=0,
                      eid_gate=True)
```

### 3. E1: the masked row up to 1024 tokens, picked by token count; the sort that quantizes

The sort quantizes when `local_sort = expert_mask is not None and tokens <= block_m`.

```python
if tokens <= 1024:
    s1_wpe = 3 if tokens <= 32 and not (8 < tokens <= 12) else 2
    stage1 = dict(tile_m=32, tile_n=128, tile_k=256, waves_per_eu=s1_wpe, b_nt=2, xcd_swizzle=0, b_depth2=True)
    if tokens <= 8:
        stage1.update(k_wave=2, tile_n=64)
    elif tokens <= 24 and tokens != 16:
        stage1.update(tile_n=256)
    bn = 128 if (8 < tokens <= 12) or (16 < tokens <= 32) else 256
    bk = 128 if 12 < tokens <= 16 else 256
    return 32, stage1, _layout2(32, bn, bk, "atomic", nt=True, real_rows=True)
```

### 4. E2: stage 2 split over K in thirds, and the stage-1 grid cap

```python
stage1 = dict(tile_m=32, tile_n=128, tile_k=256, waves_per_eu=3, b_nt=2, xcd_swizzle=0)
# 128-column tiles split over K in thirds: finer units balance the CUs, and with the padding rows of A
# unread the extra units cost no A bytes (measured over every EP8 token count)
return 32, stage1, _layout2(32, 128, 256, "atomic", nt=True, ks=3, spa=2)
```

```python
# valid blocks number at most sum(ceil(c_e / block_m)) <= routes / block_m + local experts, packed first
s1_blks = min(sorted_expert_ids.shape[0], w1.shape[0] + -(-(tokens * topk) // block_m))
```

### 5. T3 and T4: the rows above 1024 tokens with a reduce

T3's stage-1 row is the table's (`"a_jit": True`, commented "A read from LDS just in time frees the VGPRs for three
workgroups per CU"), its stage 2 `_layout2(64, 256, 128, "reduce", nt=True, spart=108, fp8_route=True, jita=True)`.
T4's stage 2 and its test for skipping the zeroing of `out`:

```python
return 64, stage1, _layout2(64, 256, 128, "reduce", spart=2401, fp6_route=True, static_n=True)
```

```python
# the MXFP6 route-out reduction writes every row of ``out`` when no expert is masked, so the sort skips zeroing it
full_reduce = (
    stage2["kind"] == "layout"
    and stage2["epilog"] == "reduce"
    and stage2.get("fp6_route")
    and expert_mask is None
)
```

### 6. E3 and E4: stage-1 grids sized from the expected routes

E3's row for 1025–4096 tokens is the table's with `"grid_m": "routes"`, `"occupancy": 2`, `"a_jit": True` and stage 2
`_layout2(64, 256, 128, "atomic", nt=True, spart=801, lanes=64, tsplit=(2, 768))`, its grid rows `grid_m=local +
-(-tokens * topk * local // (n_experts * block_m))`. E4's cap:

```python
if stage1.pop("grid_cap", False):
    # the expected blocks plus one partial block per expert, in whole XCD groups; a tail launch covers any skew
    n_local = w1.shape[0]
    exp_routes = tokens * topk * n_local // n_experts
    exp_blocks = -(-exp_routes // block_m) + n_local
    stage1["m_grid_cap"] = min(
        -(-padded // block_m), -(-exp_blocks // S1_XCD_GROUPS) * S1_XCD_GROUPS
    )
```

## Result

Aiter's time over the kernel's, per size, as stored with each kernel, one run each, ruler not stored; every value per
size is in E1 and E2.

| Shape, driver | Tokens | Speedup | Kernel, µs |
|---|---|---|---|
| 896 experts, T1 | 4–64 | 1.069 (24) – 1.179 (4) | 27.6–209.0 |
| T2 | 8–32 | 1.038 (32) – 1.079 (8) | 49.0–146.0 |
| T3 | 893, 2732 | 1.067, 1.369 | 342.0, 443.0 |
| T4 | 6144–16384 | 1.377 (6144) – 1.594 (9397) | 638.0–1300.0 |
| masked, E1 | 8; 12–32 | 3.586; 1.108–1.166 | 47.3; 75.9–149.0 |
| E2 | 40–112 | 1.089 (112) – 1.137 (56) | 153.0–263.0 |
| E3 | 893, 2732 | 1.238, 1.504 | 341.0, 384.0 |
| E4; E5 | 9397, 16384 | 1.415, 1.335; 1.391, 1.314 | 726.0, 1130.0; 743.0, 1140.0 |

At 16384 tokens the book's own timing read 1.417 and 1.375 for the two shapes, on another build and ruler
(`../moe/INDEX.md` § Bottleneck by regime). Not timed: any launch alone; the fold against a sort launch; the atomic stage 2 against the reduce at one size; one
driver's row at another driver's sizes.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] hidden 3584, 896 experts, top-16, inter 384, beta 4.0, linear beta 25.0, baseline aiter's fused MoE with SiTUv2 on MXFP8 activations; five kernels on four driver texts, tokens: speedup (µs); T1, 4: 1.179 (27.6); 8: 1.128 (46.1); 16: 1.082 (82.1); 24: 1.069 (109.0); 32: 1.084 (137.0); 48: 1.078 (173.0); 64: 1.083 (209.0); T2, 8: 1.079 (49.0); 12: 1.068 (67.8); 16: 1.06 (84.9); 24: 1.049 (111.0); 32: 1.038 (146.0); T3, 893: 1.127 (326.0); 2732: 1.334 (463.0); T4 in one kernel, 6144: 1.377 (638.0); 7680: 1.463 (741.0); 9397: 1.594 (825.0); 15360: 1.568 (1260.0); 16384: 1.561 (1300.0); T4 in a second, 8192: 1.459 (778.0); 8832: 1.478 (811.0); the accuracy check stored with every size reads passed (MXFP4 fused MoE with SiTUv2 on MXFP8 activations)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] the same layer under an expert mask, 112 of 896 experts local, inter 3072, the baseline given the mask; five kernels on five driver texts, tokens: speedup (µs); E1, 8: 3.586 (47.3); 12: 1.123 (75.9); 16: 1.166 (84.7); 24: 1.108 (118.0); 32: 1.121 (149.0); E2, 40: 1.131 (153.0); 48: 1.121 (185.0); 56: 1.137 (193.0); 60: 1.125 (205.0); 64: 1.132 (198.0); 80: 1.118 (220.0); 96: 1.108 (253.0); 112: 1.089 (263.0); E3, 893: 1.238 (341.0); 2732: 1.504 (384.0); E4, 9397: 1.415 (726.0); 16384: 1.335 (1130.0); E5, 9397: 1.391 (743.0); 16384: 1.314 (1140.0); the accuracy check stored with every size reads passed (MXFP4 fused MoE with SiTUv2 on MXFP8 activations)
