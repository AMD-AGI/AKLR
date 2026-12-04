---
title: "MXFP4 fused MoE, hidden 4096, 513 experts, top-11, inter 256 or 512, 16×16-shuffled weights, 4–160 tokens — two launches: every stage-1 workgroup rebuilds the routing sort in LDS on 16-row expert blocks and quantizes its gathered rows to MXFP4, an atomic stage 2 walked XCD-major; inter 512 stored 0.998 at 4 tokens, 0.973 at 8, 1.047 at 48 and 1.04 at 96"
kind: case
ops: [moe, fused_moe]
dtypes: [mxfp4, bf16]
regimes: ["tokens 4-160"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the files of the carried kernel"
measured:
  - {metric: "speedup over aiter's fused MoE, as stored with the kernel, one run", value: "1.129, 1.12, 1.12 at 48, 56, 64 tokens; 1.251–1.284 at the 8 sizes from 72 to 128", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts in aiter's 16×16 preshuffle, SiLU, MXFP4 activations, hidden 4096, 513 experts, top-11, inter 256; 11 token counts from 48 to 128", date: "2026-12"}
  - {metric: "speedup over the same baseline, as stored with the kernel, one run", value: "0.998 at 4 tokens, 0.973 at 8, 1.278 at 12, 1.12–1.19 at the 5 sizes from 16 to 32, 1.04–1.083 at the 9 from 40 to 160; 4 of 17 sizes under 1.05 (4, 8, 48, 96), two under 1", gpu: MI355X, workload: "the same layer at inter 512; 17 token counts from 4 to 160", date: "2026-12"}
---

# MXFP4 fused MoE with the routing sort inside stage 1 (hidden 4096, 513 experts, top-11, inter 256 or 512)

Two FlyDSL kernels for one MoE layer at inter 256 and 512, 10 files of 5,484 lines each, differing in three lines
of `kernel.py` (a docstring line, `_I`, the counts of `_FOLD`). The design is the fold of
[cases/fused_moe_shuffled_16x16_few_tokens](fused_moe_shuffled_16x16_few_tokens.md) (hidden 6144, 257 experts,
top-9, explained step by step there): two launches, no sort launch; every stage-1 workgroup rebuilds the part of the
routing sort it needs in LDS, the stage-1 grid zeroes `out`, gathered rows are quantized to MXFP4 inside stage 1,
stage 2 adds into `out` with atomics. A route is a (token, expert) pair, 11 a token; a sort block is 16 sorted
rows of one expert, the last padded.

| File under `sources/fused_moe_shuffled_16x16_dim4096_experts513_top11/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (10 files, entry `kernel.py`) | FlyDSL, MXFP4 fused MoE with SiLU, hidden 4096, 513 experts, top-11, inter 512, 16 × 16 shuffled weights: routing sort inside stage 1 on 16-row expert blocks, atomic stage 2, two launches; 4–160 tokens (17 sizes); the inter-256 kernel is this with `_I = 256` and its own `_FOLD` (48–128 tokens, 11 sizes) | 5,484 |

`kernel.py` (1,149 lines) holds both launches, the plan and `run`; it reaches 633 lines of the other nine files
(descriptors and loads of `buffer_ops.py`, size formulas of `mxfp4_gemm_common.py`, a few helpers).
`mxfp4_gemm1.py`/`mxfp4_gemm2.py` also hold stage kernels the driver does not call, the second under the names of
the driver's own (`_gemm2_body`, `_atomic_bf16_epilog`): read the bodies in `kernel.py`.

## Applies when

- **Op.** A token's row rounded to MXFP4 (fp4 e2m1, one E8M0 scale per 32). In each of its 11 experts: gate =
  x · W1[rows 0 to inter − 1], up = x · W1[next inter rows]; y = SiLU(gate) · up, rounded to bf16 then MXFP4;
  output y · W2. `out` (bf16) sums routing weight × output over the token's routes.
- **Operands.** `hidden_states` bf16 (tokens × 4096); `w1` (513 × 2 · inter × 4096), `w2` (513 × 4096 × inter) fp4
  in aiter's 16×16 preshuffle with shuffled E8M0 scales per 1 × 32; `topk_weights` fp32, `topk_ids` int32
  (tokens × 11), distinct per token; no expert mask.
- **Baseline.** aiter's `fused_moe` with SiLU, `per_1x32`, separated gate and up rows, MXFP4 activations.
- **Sizes.** Only the counts of `_FOLD`: `run` raises for any other. At inter 512, 88 and 176–320 tokens are a
  task with no kernel (end of § Result).
- **Accuracy.** `bounded`: `out` SQNR ≥ 10 dB against float32 with these rounding points; nothing asked across
  runs (atomics, `../moe/grouped_sorted_tokens.md` §6). Passed at all 28 sizes. FlyDSL 0.3.2+.

## Counter-signals

- **Inter 512: 4 tokens 0.998 (29.2 µs), 8 tokens 0.973 (52.6), 48 tokens 1.047 (181.0), 96 tokens 1.04 (241.0);
  64, 72, 80 just over at 1.056, 1.055, 1.058** *(field, E2)*. No class changes at a weak size: `_FOLD` gives all
  17 counts the same flags, so each runs 16-row tiles on 256-column n-blocks over all 16 K tiles, two launches, on
  grids sized to a bound on the sort blocks. Read from the source, not timed:
  - **4, 8 tokens:** stage 1 is 176 and 352 workgroups against 256 CUs (stage 2 768, 1408) for 44 and 88 routes.
    An expert holds at most one route a token, so each touched expert is one 16-row block with one to four live
    rows at 4 tokens, one to eight at 8 (1.03 and 1.08 on average, estimated); padding rows "gather token n_tokens:
    out of bounds, read as zero" and are computed. K is not split, even where workgroups are fewer than CUs.
  - **48–96 tokens:** stage 1 2056–2188 workgroups, stage 2 8320–8832 (8.0–8.5 and 32.5–34.5 × the CUs). The bound
    counts a partial block per expert (514–547 blocks); 332–449 experts are touched with 1.6–2.4 live rows each, so
    64–82% of either grid holds a live tile (estimated: 513 · (1 − (1 − 11/513)^tokens), uniform routing).
  - **The sort head runs in every workgroup before its tile:** an LDS-atomic histogram of 513 experts, a workgroup
    scan, and in a live workgroup one more scan per 256 routes (3 passes at 48–64 tokens, 4 at 72–80, 5 at 96).
- **The stored times follow the touched bytes, and the baseline's do too.** The estimate (`../moe/INDEX.md`
  § Bottleneck by regime: touched experts' weights, 3.34 MB an expert, at 6.5 TB/s plus two launches of 4.2 µs, the
  floor of the earlier tracer the stored times were measured on)
  gives 30.3, 50.4, 179.0, 206.3, 216.8, 225.6, 239.3 µs at 4, 8, 48, 64, 72, 80, 96 tokens; the kernel stored 0.96,
  1.04, 1.01, 0.97, 0.99, 0.98, 1.01 of it, 0.94–1.04 at all 17 sizes (estimated). The baseline (speedup × kernel time) is
  0.96–1.06 of it: a kernel exactly at the estimate would store 1.02–1.06 at 48–96 tokens. From 64 to 72 tokens
  kernel and baseline step 14.0 and 14.6 µs where bytes account for 10.5. The kernel's lead at 48–96, 8.5–12.9 µs
  (estimated), is about aiter's sort node alone on this routing at 88 tokens, 9.65 µs (`../moe/few_tokens.md` §1,
  E14); the baseline's own launches were not read.
- **What to try (none timed here; a gain below is of the kernel its sentence names).**
  - **8, 48, 96 tokens: time again first.** They stored 4%, 1%, 1% above the estimate where 1.05 needs 0.97, 1.01,
    1.00 of it; 4, 12, 40, 56 tokens sit 3–5% under (`../moe/INDEX.md` § Bottleneck by regime).
  - **4 tokens: time the baseline again first.** 1.05 needs 27.8 µs (0.998 × 29.2 / 1.05), 0.92 of the estimate;
    the baseline's time follows as 0.96 of it: out of reach on this one stored run. At 8 tokens 1.05 needs 48.7 µs,
    0.97 of the estimate, inside the 0.94–0.99 stored at 12 other sizes.
  - **4–8 tokens: K split 2 ways over a stage-1 block's waves.** On this layer's shape in a three-launch kernel
    (32-row blocks, 32 × 64 tiles) stage 1 was 5.3% faster and the call 3.3% at 16 tokens, no difference at 88–512;
    4 ways lost 7.6–10.4% (`../moe/grouped_sorted_tokens.md` §3).
  - **Stage 2 on 128 or 64 output columns a workgroup:** on another layer's atomic stage 2, timed alone, 256 columns took
    3.4–6.0% longer than 128 at 4–128 tokens (same §3). Here 4 waves × 4 column tiles map 256 columns: a rewrite.
  - **4, 8 tokens: a route a workgroup row, K split over waves, no sort** (`../gemm/small_m.md` §5;
    [cases/fused_moe_interleave_swiglu_hidden7168](fused_moe_interleave_swiglu_hidden7168.md)). The per-route
    `sources/fused_moe_interleave_swiglu/kernel_1.py` of [cases/fused_moe_interleave_swiglu](fused_moe_interleave_swiglu.md)
    (top-6 of 256, another activation and baseline) stored 21.3 µs for 24 routes and 35.6 for 48 *(field, E3)*:
    0.89 and 0.74 µs a route against 0.66 and 0.60 here (estimated), no faster. It asserts ≤ 511 experts and goes per-route
    up to 64 routes (the 44 of 4 tokens, not the 88 of 8).
  - **Not the tile orders** (XCD-local made no difference at 16–893 tokens on 896 experts,
    `../moe/grouped_sorted_tokens.md` §3); **the head only after pricing it** (run twice it added 0.20–0.23 µs at
    8–64 tokens on 257 experts, `../moe/few_tokens.md` § Cost and risk; here 513 experts, up to 4× the workgroups).
- **4–8% gains, as at 40–160 tokens, may differ by GPU** (one run, one GPU; `../moe/few_tokens.md` §2).
- **Inter 256's step at 64 → 72 tokens is mostly the baseline's:** 1.12 to 1.251 with kernel times 100.0 and 113.0
  µs, the baseline's about 112.0 and 141.4 *(field, E1)*; why was not read.
- **`run` checks only the token count.** Hidden, inter, top-k and experts are constants of `kernel.py`; activation,
  quantization, gate mode and mask are received and not read.
- **Stage 2 reads expert ids past the sort's blocks** (grid rounded to groups of 8; read "inside the expert-id
  slot's alignment", `torch.empty` scratch, discarded on the row count).
- **Both XCD orders rest on round-robin dispatch** (`../gemm/schedule_and_locality.md` §2); the other orders are
  taken at no delivered size.
- **Host work every call:** jitted launchers and one `torch.empty` workspace a call (keeps two streams apart,
  `../pitfalls/state_kept_across_calls.md`); graph replays leave this out (`../pitfalls/eager_call_host_time.md`).
- **Not covered:** counts outside `_FOLD`, an expert mask, another top-k, any port, a second GPU.

## Mechanism

The steps are those of the few-tokens page's § Mechanism (code in its § Code 1–8); why the sort is folded:
`../moe/few_tokens.md` §2. What this driver does:

**Stage 1**, sort-block bound × n-blocks workgroups of 256 threads; an n-block is 128 gate and 128 matching up
columns (4 at inter 512, 2 at 256).
- **Head, in every workgroup.** Each thread loads its share of tokens × 11 ids and weights, 256 a pass (1 pass up
  to 23 tokens, 7 at 160), zeroes its stripe of `out`, adds its routes to an LDS histogram with relaxed
  workgroup-scope atomics. Leading kernel arguments are preloaded "so the topk loads that open the head wait on no
  s_load" (`../gemm/small_m.md` §6).
- **Blocks per expert** (§ Code 2): thread t owns experts 2t, 2t + 1; one workgroup scan gives block offsets; expert
  512 follows the rest. A workgroup at or past live blocks × n-blocks ends; the others map their id so each XCD
  takes one contiguous run of live tiles.
- **Weights before ranks** (§ Code 3): "The weight stream needs only the expert id, so it starts before the sort's
  LDS-only rank and publish steps": two K tiles of weights and scales issued (non-temporal, as every weight load),
  then the rank pass keeps rows lo to lo + 15 of the expert (token, token | slot << 24, weight); n-block 0 writes
  them for stage 2.
- **Gather and quantize:** hidden rows loaded two K tiles ahead; a 256-value K tile quantized per lane
  (`cvt_scalef32_pk_fp4_bf16`, max over four lanes) into LDS with its scales.
- **GEMM and epilogue:** per K tile and 16-column weight tile two `mfma_scale_f32_16x16x128_f8f6f4` fp4 × fp4 under
  `s_setprio(1)`; SiLU(gate) · up from LDS, four lanes share an E8M0 scale, MXFP4 rows and shuffled scales stored
  for stage 2.

**Stage 2** (§ Code 4): sort blocks rounded to a multiple of 8 × 16 n-blocks of 256 columns. Workgroup bx is sort
block 8 · (bx // 8 // 16) + bx % 8, n-block bx // 8 % 16, "so an m-block's activations are read through one L2".
All K tiles of the block's rows to LDS up front, all loads issued before the first MFMA, the epilogue adds pairs of
bf16 columns into `out` with atomics. `enable-post-misched` off.

**The grids** (`_fold_plan`, § Code 5; the sort-block count is a bound, a partial block per expert):

| Inter | Tokens | Routes | Sort blocks, bound | Stage 1 | Stage 2 | Workspace |
|---|---|---|---|---|---|---|
| 512 | 4 | 44 | 44 | 176 | 48 × 16 = 768 | 0.23 MB |
| 512 | 8 | 88 | 88 | 352 | 88 × 16 = 1408 | 0.46 MB |
| 512 | 48 | 528 | 514 | 2056 | 520 × 16 = 8320 | 2.70 MB |
| 512 | 160 | 1760 | 591 | 2364 | 592 × 16 = 9472 | 3.10 MB |
| 256 | 48 | 528 | 514 | 1028 | 520 × 16 = 8320 | 1.65 MB |
| 256 | 128 | 1408 | 569 | 1138 | 576 × 16 = 9216 | 1.82 MB |

**What a port finds in the entry** (read from `kernel_1/`; no port made or timed). `run` reads only the token
count (a `ValueError` listing the served counts if not in `_FOLD`; no default plan). Stage 1 is built per count,
stage 2 once; a token id is below 2²⁴. Written in: `_D` 4096 and `_I` 512 as K tiles of 256 (16 in stage 1, which
needs 4 or more; `_I` / 256 in stage 2, all loaded before its first MFMA), `_NE` 513, `_TOPK` 11, 16-row tiles,
256 threads, 8 XCDs; `w1`, `w2` and scales non-temporal (`_NT = 2`) at every size; MXFP4, SiLU, bf16 `out`. Two
launches a call on the current stream, grids from `_fold_plan`'s bound with no read of the routing.

- **Another token count.** Add it to `_FOLD`; grids and workspace follow from `_fold_plan`. Read for 176–320
  tokens, not built: 8–14 route passes of 256 (11 at 256) against 7 at 160 (88 tokens: 4), each loaded and counted
  in every stage-1 workgroup; a thread then holds 16–28 loaded values across the first weight issue. Stage 1
  2408–2804 workgroups, stage 2 9728–11264 (2168 and 8704 at 88). At 256, 288, 320 tokens 0.02, 0.10, 0.34 experts
  a call pass 16 routes (a second block) against 0.00004 at 160 (estimated, binomial over uniform routing).
- **An expert of two blocks.** Non-temporal weights fit an expert read once. On aiter's MXFP4 fused MoE with a
  FlyDSL stage 1 on this layer's shape, evenly routed, they won by 4.9% at 128 tokens and 4.3% at 2048 on stage-1
  loads and 3.3% at 128 on w2 loads (no difference at 2048) at ≤ 1 block an expert, whole calls, gains small enough
  to differ by GPU; cached
  stage-1 loads won by 3.6% at 1.47 blocks an expert on another layer (`../moe/grouped_sorted_tokens.md` §4, E52).
  A count whose experts pass 16 routes races the two.

**Moving to another model dim, expert count or top-k** (read from `kernel.py`; not built or timed):
- **Model dim `_D`.** `_gemm1_body_fold` takes it as K in `KTP = _D // 256` tiles (floor, no assert); its
  `issue_b_scale_load` picks one of two bases by `K_C // 16`, so tiles from 32 have none. Stage 2 takes it as N:
  `num_n_blocks_for(_D, 256)` n-blocks (floor), weight rows at `e * _D + n_block * 256 + ...` (`_gemm2_body`),
  output rows at `token_id * _D` (`_atomic_bf16_epilog`); stage 1 zeroes `n_tokens * (_D // 2)` words of `out`.
- **Experts `_NE`.** 256 sort threads own `_EPT = (_NE - 1) // 256` each (asserted: 257 works, 256 or any count
  not 256 · n + 1 needs the map rewritten); the last expert is counted apart (`nb_last`), claimed by thread 0
  (`gemm1_kernel_fold`). `_W_CNT` (`_NE` rounded to 16 words), weight descriptor sizes and `_fold_plan`'s
  `active = min(_NE, items)` follow. Weight offsets are Int32 products (`(e * N_OUT + col) * K_HALF`, stage 2
  `(e * _D + ...) * K_HALF`): experts × 2 · inter × model dim / 2 bytes stay under 2³¹ (here about half).
- **Top-k `_TOPK`.** `MT = n_tokens * _TOPK` routes in `⌈MT / 256⌉` passes (`_fold_stage1`); route i is token
  `i // _TOPK`, slot `i % _TOPK`, stored as `tok | slot << 24` (`_TOK_BITS`), stage 2 reads the token from the low
  24 bits; `_fold_plan` bounds sorted rows from `items = n_tokens * _TOPK`.

## Code

Port from `kernel_1/kernel.py` (inter 512).

### 1. The constants: experts a sort thread, the served token counts, the sort's LDS words

`_NE` (line 89), `_FOLD` (line 96), the LDS word layout from `_W_CNT` (line 111).

```python
_EPT = (_NE - 1) // 256  # experts per sort thread; the last expert is added on
assert _EPT * 256 + 1 == _NE
```

### 2. Blocks per expert with two experts a thread, the live test, the tile per XCD, the block's expert

From `nb_e` (line 563); the XCD-contiguous tile map from line 579. Scan and rank pass:
[cases/fused_moe_shuffled_16x16_few_tokens](fused_moe_shuffled_16x16_few_tokens.md) §2–§4.

```python
                xc = _umod(bx_i32, _NXCD)
                xr = _umod(bound, _NXCD)
                tile = (
                    xc * _udiv(bound, _NXCD)
                    + fx.Int32(arith.minsi(_raw(xc), _raw(xr)))
                    + _udiv(bx_i32, _NXCD)
                )
```

### 3. The weight stream starts before the rank pass; hidden rows load ahead of their quantization

The stage-1 body from line 348; `head_hook` is the rank-and-publish step.

```python
    for kc in range_constexpr(kStages):
        issue_b_stage(kc)
    rocdl.sched_barrier(0)
    head_hook()
```

### 4. Stage 2: every 8th sort block on one XCD

From line 995.

```python
            xm_x = bx_i32 % fx.Int32(_NXCD)
            xm_l = bx_i32 // fx.Int32(_NXCD)
            xm_j = _udiv(xm_l, num_n_blocks)
            xm_n = xm_l - xm_j * fx.Int32(num_n_blocks)
            xm_m = xm_j * fx.Int32(_NXCD) + xm_x
```

### 5. The plan for a token count

`_fold_plan` (line 1054): the sort-block bound, stage 2 rounded to whole XCD groups, the workspace offsets.

```python
    max_sorted = (items + active * (_FBM - 1) + _FBM - 1) // _FBM * _FBM
    n_blocks = max_sorted // _FBM
```

## Result

Per size in E1, E2.

| Kernel | Tokens | Stored speedup | Kernel, µs |
|---|---|---|---|
| inter 256 | 48–64 | 1.12–1.129 | 89.2–100.0 |
| inter 256 | 72–128 | 1.251–1.284 | 113.0–125.0 |
| inter 512 | 4, 8 | 0.998, 0.973 | 29.2, 52.6 |
| inter 512 | 12–40 | 1.083–1.278 | 65.1–155.0 |
| inter 512 | 48–160 | 1.04–1.072 | 181.0–260.0 |

At the seven counts both store the inter-512 kernel took 1.89 to 2.03 times the inter-256 time, for twice the
weights. The 1.278 at 12 tokens stands between 0.973 at 8 and 1.12 at 16: kernel 52.6, 65.1, 86.9 µs, baseline
about 51.2, 83.2, 97.3 (computed); one run does not say which moved.

Not timed: the head, rank pass, either GEMM or the zeroing alone; the XCD orders against the plain ones; a per-route
plan at 4 and 8 tokens; the baseline's launches; any port; a second GPU.

**88 and 176–320 tokens at inter 512: no delivered text, and `kernel_1/` raises.** Kernels the op cards timed on
this layer, none delivered, on FlyDSL 0.5.0 (graph replays, cache flushed, three runs, a second GPU; no baseline,
so no speedup):

| µs at tokens | 88 | 176 | 256 | 320 | Measured in |
|---|---|---|---|---|---|
| Whole call, a kernel with its lookups pinned | 225.7 | 260.3 | 268.2 | 266.9 | `../moe/grouped_group_mapping.md` §6, E24 |
| Two independent kernels of the op | 227.2, 231.2 | | | 267.1, 272.3 | `../moe/grouped_host_autotune.md` §2, E11 |
| Stage 1 alone, three-launch kernel, 32-row blocks, 32 × 64 tiles, K not split | 148.0 | 170.0 | 171.0 | 172.8 | `../moe/grouped_sorted_tokens.md` §3, E44 |
| The prologue launch alone (sort, token quantization, zeroing) | 5.54 | 6.21 | 6.91 | 8.27 | `../moe/grouped_sorted_tokens.md` §7, E47 |

The estimate gives 233.0, 266.4, 271.2, 271.9 µs there; the first two rows are 0.97–1.00 of it (estimated): it holds to 6.9
routes an expert, where a 257-expert kernel took 16–19% more at 9 (`../moe/INDEX.md` § Bottleneck by regime). The
fold against a prologue launch at 88–320 was not timed here; that launch was 2.4–3.0% of its call, and on 257
experts three nodes took 1.068 and 1.070 times the fold at 256 and 512 tokens (`../moe/few_tokens.md` §1, E13).

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] hidden 4096, 513 experts, top-11, inter 256, baseline aiter's fused MoE with SiLU on MXFP4 activations; tokens: speedup (µs), 48: 1.129 (89.2); 56: 1.12 (95.0); 64: 1.12 (100.0); 72: 1.251 (113.0); 80: 1.251 (114.0); 88: 1.256 (117.0); 96: 1.252 (119.0); 104: 1.266 (121.0); 112: 1.265 (123.0); 120: 1.284 (123.0); 128: 1.279 (125.0); the accuracy check stored with every size reads passed (MXFP4 fused MoE with the routing sort inside stage 1)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] `kernel_1/`: the same layer and baseline at inter 512; tokens: speedup (µs), 4: 0.998 (29.2); 8: 0.973 (52.6); 12: 1.278 (65.1); 16: 1.12 (86.9); 20: 1.19 (95.4); 24: 1.18 (113.0); 28: 1.174 (123.0); 32: 1.125 (142.0); 40: 1.083 (155.0); 48: 1.047 (181.0); 56: 1.066 (188.0); 64: 1.056 (200.0); 72: 1.055 (214.0); 80: 1.058 (222.0); 96: 1.04 (241.0); 128: 1.063 (252.0); 160: 1.072 (260.0); the accuracy check stored with every size reads passed (MXFP4 fused MoE with the routing sort inside stage 1)
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over aiter's fused MoE and the kernel time stored with that kernel as of this month, one run; the ruler's settings are not stored with the values] another layer and kernel, the per-route kernel of cases/fused_moe_interleave_swiglu (clamped SwiGLU on gate/up-interleaved weights, hidden 4096, 256 experts, top-6, inter 512; a workgroup per route and 16 columns, bf16 MFMAs, two launches, no sort): speedup 3.311, 2.534, 1.751, 1.388 at 1, 2, 4, 8 tokens; kernel 9.72, 13.4, 21.3, 35.6 µs; the accuracy check stored with every size reads passed
