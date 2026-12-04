---
title: "MXFP4 fused MoE with SiTUv2 on MXFP4 activations (4-bit weights and activations), hidden 3584, 896 experts, top-16, inter 384, 1–255 tokens — aiter's two FlyDSL stages behind a head launch that sorts the routes, quantizes each token once and zeroes `out`, the head folded into stage 1 up to 16 tokens; builds by token range; 1.028–1.16 over aiter"
kind: case
ops: [moe, fused_moe]
dtypes: [mxfp4, bf16]
regimes: ["tokens 1-16", "tokens 17-63", "tokens 64-255"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's fused MoE with MXFP4 activations, as stored with each kernel, one run per kernel; the best stored value per token count", value: "1.064–1.16 at the 9 counts from 1 to 16 tokens, 1.028–1.06 at the 13 from 18 to 60, 1.054–1.086 at the 23 from 64 to 155, 1.046–1.061 at the 20 from 160 to 255; 21 of the 65 token counts under 1.05, the lowest 1.028 at 20 tokens, none under 1", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts in aiter's a16w4 shuffle with gate and up rows not interleaved, SiTUv2 (beta 4.0, linear beta 25.0), MXFP4 activations, hidden 3584, 896 experts, top-16, inter 384; 65 token counts from 1 to 255", date: "2026-12"}
  - {metric: "speedup over the same baseline, as stored with the kernel that plans per token count and folds only at 8 and 10 tokens, one run", value: "1.091, 1.02, 1.035, 1.028, 1.047, 1.039, 1.06 at 8, 10, 16, 20, 30, 40, 60 tokens, where the kernel that plans by token range stored 1.114, 1.078, 1.078, 1.028, 1.046, 1.047, 1.06", gpu: MI355X, workload: "the same layer; 8, 10, 16, 20, 30, 40, 60 tokens", date: "2026-12"}
---

# MXFP4 fused MoE with SiTUv2 on MXFP4 activations (hidden 3584, 896 experts, top-16, inter 384)

FlyDSL kernels on four source texts for one MoE layer whose weights and activations are both MXFP4, 1–255 tokens.
Each text is a driver `kernel.py` beside its own copies of aiter's FlyDSL two-stage MoE modules (aiter
0.1.21.dev66+gdbd8bf5; no aiter imported at run time). The driver adds a head launch in front of aiter's two stages,
rebuilds aiter's stage-1 builder so that it reads activation scales in token order, and at few tokens moves the head
into stage 1's entry. A route is one (token, expert) pair, 16 a token; a sort block is 32 consecutive sorted rows of
one expert. The same layer on MXFP8 activations: [cases/fused_moe_situv2_a8w4_dim3584](fused_moe_situv2_a8w4_dim3584.md);
SGLang's whole layer in Gluon: [cases/mxfp4_latent_moe_gluon_dim7168](mxfp4_latent_moe_gluon_dim7168.md).

| File under `sources/fused_moe_situv2_a4w4_dim3584/` | Kernel |
|---|---|
| `kernel_1/` (22 files, entry `kernel.py`) | FlyDSL driver over aiter copies: builds by token range, head folded into stage 1 up to 16 tokens on a 16-row tile, a head launch above; 1–63 tokens (20 stored sizes) |
| `kernel_2/` (22 files) | `kernel_1/`'s driver with two more ranges, to 159 and 255 tokens; 64–255 tokens (43 stored sizes) |
| `kernel_3/` (22 files) | plan per token count; folded at 8, 10, 14, 16, 18 only, 32-row stage-1 tiles, relaxed histogram adds, two weight tiles issued before the quantize, a guarded second stage-2 pass at 18; stored at 14, 16, 18 |
| `kernel_4/` (22 files) | plan per token count, fold at 8 and 10 only, 32-row stage-1 tiles; stored at 7 sizes 8–60, lower than `kernel_1/`'s text at 8, 10, 16, 40, within 0.001 of it at 20, 30, 60 |

Read `kernel.py` in each folder: the four differ there. `kernel_4/` and `kernel_3/` also differ from `kernel_1/` in
the stage-1 builder `mixed_moe_gemm_2stage_common.py`, `moe_kernels.py` and `stages.py`; `kernel_3/` further in the
stage-2 files `mxmoe_dispatcher.py`, `mxmoe_gemm_v2.py` and `mxfp4_kname.py` (§ Code 7).

## Applies when

- **Op.** Per expert: gate = x · W1[rows 0–383], up = x · W1[rows 384–767]; g = beta · tanh(gate / beta) ·
  sigmoid(gate); u = linear_beta · tanh(up / linear_beta); y = bf16(g · u); output y · W2; `out` = bf16 sum of
  routing weight × output. The token row and y are each rounded to MXFP4 (e2m1, E8M0 per 32) before their linear.
- **Operands.** `hidden_states` bf16 (tokens × 3584); `w1` (896 × 768 × 3584) and `w2` (896 × 3584 × 384) e2m1 with
  E8M0 per 1 × 32, aiter's a16w4 shuffle, gate and up not interleaved, scales 2-D; `topk_weights` fp32, `topk_ids`
  int32 (tokens × 16, distinct per token); `beta` 4.0, `linear_beta` 25.0 at every stored size; `out` bf16.
- **Baseline.** aiter's `fused_moe` with `ActivationType.Situv2`, `QuantType.per_1x32`, `gate_mode="separated"`,
  under `AITER_SITUV2_A4W4=1`, `AITER_SITUV2_A8W4=0`, `AITER_FLYDSL_STAGE2_FP8=1` (vLLM's path for Kimi-K3's
  experts); the environment, not the call, selects the activation format.
- **Sizes.** 65 token counts 1–255 stored; nothing at 256 or more.
- **Accuracy.** `bounded`: whole `out` SQNR ≥ 25 dB against a float32 reference with the rounding points above;
  nothing asked across runs (stage 2 adds with atomics, `../moe/grouped_sorted_tokens.md` §6). FlyDSL 0.3.2 or later.

## Counter-signals

All speedups and times are stored, one run per kernel, the ruler's settings not stored *(field, E1, E2)*.

- **21 token counts under 1.05** (best stored value per count, then the µs the kernel must lose for 1.05, estimated
  as stored speedup × time / 1.05; times above 100 µs are stored to 1 µs): 18: 1.039, 1.0 µs; 20: 1.028, 2.2; 25:
  1.03, 2.2; 30: 1.047, 0.4; 35: 1.03, 2.8; 36: 1.029, 3.0; 40: 1.047, 0.5; 45: 1.033, 2.8; 46: 1.047, 0.5; 55: 1.044,
  1.1; 56: 1.041, 1.7; and 1.046–1.049 at 165, 170, 205, 210, 220, 225, 230, 235, 245, 250, 0.3–1.1 µs.
- **160–255: time the ten again first.** The same text's other kernel stored 1.055–1.061 at 160, 180, 200, 240, 255
  between them; at 20–46 the two kernels of `kernel_1/`'s text do not differ that way (1.028–1.047 vs 1.029–1.047). Gains
  of 2–5% are small enough to differ by GPU (`../moe/few_tokens.md` §2).
- **20–56 tokens: three launches; try the head folded into stage 1 past 16 tokens** in `kernel_3/`'s form (32-row tiles,
  one thread a token; § Mechanism), not timed: no stored size ran folded above 18 tokens, and that form stored 1.029 and
  1.039 at 16 and 18. On the fp8 × MXFP4 form of this layer the fold against a prelude kernel read 1.198, 1.095, 1.069
  at 4, 8, 16 tokens and 1.038 at 32 (a fold that stops at 32 tokens; not on this kernel), the sort chain repeated per
  workgroup adding 0.53–2.97 µs (`../moe/few_tokens.md` § Counter-signals, § Cost and risk); its kernel folded to 64
  tokens is whole in `sources/fused_moe_situv2_a8w4_dim3584/kernel_1/`
  ([cases/fused_moe_situv2_a8w4_dim3584](fused_moe_situv2_a8w4_dim3584.md) § Code), another op with its own baseline.
- **25–56 tokens: a tile change has a few percent at most to win** (estimated): the op index prices a call as touched
  experts' weight bytes / 6.5 TB/s + 4.2 µs a launch, 2.19 MB an expert in its row for this layer's fp8 form
  (`../moe/INDEX.md` § Bottleneck by regime); with 325 experts touched at 25 tokens and 569 at 56 under uniform routing,
  that is 122–204 µs, and the stored 117.0–194.0 µs are 94–96% of it (6.36–6.46 TB/s at 45–56, against a read-only
  stream's 6.54–6.64 in the index). A launch read 4.2 µs on the ruler's earlier tracer that stored these, where 1.05
  needs 0.4–3.0; the ruler's timer since it signals only the timed kernels reads an empty one at about 2.2 µs, more
  with the grid (`../moe/grouped_sorted_tokens.md` §7).
- **Stage tiles differ from aiter's tuned table** (copy in `kernel_3/`, `kernel_4/`): stage 2 is the 128-column tile at
  17–47 where the table names 256; stage 1 is 32 × 64 × 256 at 33–64 where it names 32 × 32 × 256, `w4` at 129–159 where
  it names `w3`. So 20–30 differ in stage 2, 35–46 in both, 55 and 56 in stage 1, 165–250 in neither (what the installed
  baseline picks was not read; no arm without the head or on the table's tiles was timed).
- **15 tokens** is folded, two launches (10–16 row), and stores 1.067, over 1.05; the same row stored 1.078 at 10 and
  16 in the other run. **18** is `kernel_3/` alone, folded. At 20–56 the other files run `kernel_1/`'s builds or
  the table's rows as they are.
- **Plan per token count stored lower than plan by range at 8, 10, 16, 40 tokens, within 0.001 at 20, 30, 60** (§ Result). At 16 tokens:
  86.3 µs (`kernel_4/`, three launches), 87.7 (`kernel_3/`, folded, 32-row tile), 83.3 (`kernel_1/`, folded, 16-row
  tile); the first is 1.4 µs under the second and the baseline 0.9 µs apart between the runs, so on one run each the
  stored times do not say whether the fold costs more or less than the head launch there (the two files' comments disagree).
- **The head stops at 255 tokens** (one thread a token, 8-bit packed counts; § Code 2); `run` raises past 63 in
  `kernel_1/`, 255 in `kernel_2/`. The folded builds need every route in one workgroup: ≤ 16 tokens.
- **The stage-1 builder is rebuilt by editing its source text** (regex on two loads, an insert after an anchor, match
  counts asserted, § Code 4). A changed builder fails the asserts at first compile; a port re-derives each anchor. The
  same method on aiter's stage-2 builder: [cases/fused_moe_interleave_swiglu_hidden7168](fused_moe_interleave_swiglu_hidden7168.md) §1.
- **Folded workgroups write the same words** (a block's sorted ids, weights, expert id; a token's MXFP4 row): each
  "reads back only bytes it wrote itself", waits with `s_waitcnt vmcnt(0) lgkmcnt(0)` + `s_barrier`, no cache
  invalidation. Not run under contention or beside a second call.
- **The 16-row tile rests on distinct ids**: up to 16 tokens rows 16–31 of every sort block are padding. Repeated ids
  within a token break it; `kernel_3/` at 18 runs a guarded second pass (§ Code 7), `kernel_1/` moves to 32-row tiles.
- **Host work in every call**: six scratch tensors in `run` plus the intermediate in the stage wrappers, which keeps
  two streams apart (`../pitfalls/state_kept_across_calls.md`); graph-replay timing leaves it out
  (`../pitfalls/eager_call_host_time.md`).
- **Source comments that state a measurement give no run** (the 128-column `nt` tile "0.3-0.5 us under" the 256 one
  at 20–40 tokens; aiter's stage-1 tile "loses to" 32 × 64 on two K halves).

## Mechanism

**Three launches, or two.** From 17 tokens: head, stage 1, stage 2. Up to 16 tokens in `kernel_1/`, `kernel_2/` (8,
10, 14, 16, 18 in `kernel_3/`; 8, 10 in `kernel_4/`) the head runs at the entry of every stage-1 workgroup
(`../moe/few_tokens.md` §1; the same fold on a SiLU MoE:
[cases/fused_moe_shuffled_16x16_few_tokens](fused_moe_shuffled_16x16_few_tokens.md)).

**The head** (`_compile_fast_head`; 224 workgroups of 256 threads, 4 experts each):
- **Sort.** Thread t < tokens loads its 16 ids and weights; every workgroup builds an LDS histogram of all 896
  experts with LDS atomics, so no workgroup reads another's writes. A thread packs, 8 bits each, its routes to the
  workgroup's 4 experts. Two prefix scans on one barrier give each expert's block offset and each token's rank; row =
  offset × 32 + rank, id = token | slot << 24 (§ Code 2). Padding rows get a sentinel id and weight 0.
- **Quantization once per token**: one 32-value block a thread (112 threads a token); amax floored at 1e-10, aiter's
  round-up E8M0, `cvt_scalef32_pk_fp4_f32`; scales in token order, each 8-block group stored k0 k4 k1 k5 k2 k6 k3 k7 so
  stage 1 reads a lane's two blocks as one 16-bit word (§ Code 3).
- **Zeroing** `out` in 16-byte stripes for stage 2's adds.

**Stage 1** is aiter's builder with the scale read replaced (§ Code 4): each lane looks up its two rows' tokens in the
sorted ids and loads their scale bytes from the token-order scales, so the head writes 112 scale bytes a token instead
of a row per route. The GEMM: A gathered by sorted id, `mfma_scale_f32_16x16x128_f8f6f4` on fp4 × fp4 with both E8M0
scales, SiTUv2 in the epilogue (`exp2`, `rcp`), MXFP4 output. **Stage 2** is aiter's, with packed bf16 atomics.

**The fold** (`_fold_prologue`, § Code 5): workgroup (x, y) serves sort block y; at entry it zeroes its stripe of
`out`, rebuilds histogram and block scan in LDS, finds its block's expert, writes the block's ids, weights, expert id
and the valid count, and quantizes only its block's live tokens (and token 0). Expert and count stay in registers.
- `kernel_1/`, `kernel_2/`: up to 16 tokens, one thread a route; stage 1 on a 16-row tile at the head of each 32-row
  block (`sbm32`), stage 2 16 × 128 with row stride 32 (`ms32`).
- `kernel_3/`: 32-row stage-1 tiles; relaxed workgroup-scope histogram adds; the first two weight tiles issued before
  the quantize so "the weight stream starts while the hidden rows load" (§ Code 6); its comment says the prologue
  "costs less than the head launch it removes". `kernel_4/`'s comment says the opposite from 16 tokens. Neither gives
  a run.

**Builds by size** (§ Code 1; rows × columns × K, `w<n>` waves per EU, `kw2` K over two wave groups, `nt`
non-temporal weights):

| Tokens | Text | Launches | Stage 1 | Stage 2 |
|---|---|---|---|---|
| 1–9 | `kernel_1/` | 2 | 16 × 64 × 256, `w3`, `kw2`, in 32-row sort blocks | 16 × 128 × 128, atomic, `nt` |
| 10–16 | `kernel_1/` | 2 | 16 × 128 × 256, `w3` | the same |
| 17–47 | `kernel_1/` | 3 | 32 × 64 × 256, `w4`, `kw2` | 32 × 128 × 128, atomic, `nt` |
| 48–63 | `kernel_1/` | 3 | the same | 32 × 256 × 128, atomic, `nt` |
| 64–159 | `kernel_2/` | 3 | the same | the same |
| 160–255 | `kernel_2/` | 3 | 32 × 64 × 256, `w3`, `kw2` | the same |
| 14, 16 | `kernel_3/` | 2 | 32 × 64 × 256, `w4`, `kw2` | 16 × 128 × 128, atomic, `nt` |
| 18 | `kernel_3/` | 2 | aiter's tuned row for 32, the same tile | the 16-row tile with the second pass |

`warm_up` compiles one call per range (8, 12, 24, 60; `kernel_2/` also 120, 240); `kernel_3/`, `kernel_4/` look up
aiter's tuned rows at the count padded to a power of two.

**Porting** (read from the sources; not made or timed):

| | Taken from the call | Written in |
|---|---|---|
| Tokens | the count; the build by range or by count | ≤ 255 (head), 63 in `kernel_1/`. Fold in `kernel_1/`/`kernel_2/`: ≤ 16, checked by `run`; in `kernel_3/`/`kernel_4/` only the listed counts, and the prologue's wave-0 scan bounds it at 64 |
| Experts | `w2`'s shape | multiple of 4, ≤ 1024 (≤ 256 workgroups); ≤ 899 in the fold (LDS offsets from word 900) |
| Top-k | `topk_ids` | 16, asserted; slot in id bits 24 up, so tokens < 2²⁴ |
| Hidden | `w2`'s shape | multiple of 256; tokens a workgroup quantizes × hidden / 32 ≤ 256 threads: ≤ 4096 with 224 workgroups |
| Inter, tiles, dtypes | shapes; none; checked | nothing beyond the tiles; the menu of § Code 1; MXFP4 weights, bf16 `out` |

- Another expert count or hidden size: workgroups = experts / 4, tokens a workgroup quantizes = ⌈255 / workgroups⌉,
  threads = that × hidden / 32; at hidden 7168 that needs ≥ 255 workgroups, 1020 experts (estimated from the asserts).
- Another top-k: id/weight loads are vectors of 4, packed counts 8 bits; the fold's one-route-per-thread histogram
  bounds tokens × top-k at 256.
- Another builder version: every anchor of § Code 4 and of the fold, and the `_fold<n>` kernel-name suffix.
- The tiles: menu and `warm_up` name 896 experts, hidden 3584, inter 384 (`../moe/grouped_sorted_tokens.md` §5).

## Code

Whole kernels under `sources/fused_moe_situv2_a4w4_dim3584/kernel_1/` to `kernel_4/`; port from the files. Entries
1–5 are from `kernel_1/kernel.py`, 6 and 7 from `kernel_3/`.

### 1. The builds by token range

`_MENU` (line 768) and `_bucket` (line 777): (last token count, folded, stage-1 kernel, stage-2 kernel); `kernel_2/`
adds `(159, …)` and `(255, …)` rows (its line 775). Not this: a plan per token count (`kernel_4/`), which stored lower
or within 0.001 at every shared size. Per-size configuration: `../moe/grouped_host_autotune.md` §5.

```python
    (9, True, "flydsl_moe1_afp4_wfp4_bf16_t16x64x256_w3_kw2_fp4_sbm32", _NT2_16),
    (16, True, "flydsl_moe1_afp4_wfp4_bf16_t16x128x256_w3_fp4_sbm32", _NT2_16),
    (47, False, _T64_W4, _NT2_128),
    (63, False, _T64_W4, _NT2),
```

### 2. The head: the histogram in every workgroup, packed counts, a route's row

`_compile_fast_head` (line 57): the histogram adds at line 168, the packed counts after, and the row written at line
228 (`pexcl` the exclusive scan of the packed counts, `own_ob[j]` expert j's block offset). Not this past 255 tokens
(8-bit fields, a token a thread). The sort rebuilt per workgroup: `../moe/few_tokens.md` §2.

```python
        pexcl = pk_w + pk_x - packed
        for _j in range_constexpr(_EPW):
            ob = own_ob[_j]
            hit = ((packed >> fx.Int32(8 * _j)) & fx.Int32(255)) != c0
            rnk = (pexcl >> fx.Int32(8 * _j)) & fx.Int32(255)
            pos = ob * fx.Int32(unit) + rnk
```

### 3. The head: one MX block a thread, the scale written in token order

The quantization from line 255 (E8M0 at line 265) to the token-order scale store (line 282).

```python
        ky = qk // fx.Int32(8)
        kk = qk % fx.Int32(8)
        pos = qt * fx.Int32(scale_cols) + ky * fx.Int32(8) + (kk % fx.Int32(4)) * fx.Int32(2) + kk // fx.Int32(4)
        buffer_ops.buffer_store(e8_b, ssc_r, pos, mask=q_ok)
```

### 4. Stage 1 with another scale read: the builder's source rebuilt at the first compile

`_gather_stage1_module` (line 361): `_GX_SETUP`, inserted after `_GX_ANCHOR`, defines `_gx_load`; the regex replaces
the two scale loads; the result is executed as a new module. Not this without the asserts: an anchor that no longer
matches would leave the builder reading per-row scales the head does not write. Explained in `../flydsl/moe.md`
§ grouped_sorted_tokens §4.

```python
    src = inspect.getsource(base)
    assert src.count(_GX_ANCHOR) == 1
    src = src.replace(_GX_ANCHOR, _GX_ANCHOR + _GX_SETUP)
    src, n_sub = pat.subn(r"_gx_load(\1, \2)", src)
    assert n_sub == 2, n_sub
```

### 5. The fold: a workgroup finds its own sort block, and waits for its own stores

`_fold_prologue` (line 408): from line 523 the owning thread leaves the block's expert and index in LDS; the prologue
ends at line 636 with the wait on its own stores. Not this past 16 tokens: the routes no longer fit one workgroup.

```python
    ob = nb_w + nb_x - nb_sum
    for _j in range_constexpr(_EPW):
        nbj = (cnts[_j] + fx.Int32(unit - 1)) // fx.Int32(unit)
        own = (ob <= bx) & (bx < ob + nbj)
```

### 6. `kernel_3/`: relaxed histogram adds, and two weight tiles issued before the quantize

`lds_add1` of `kernel_3/kernel.py` (line 446) replaces `memref.atomic_rmw` (acq_rel) with monotonic workgroup-scope
adds; `_FOLD_HOIST` (line 745) is text substituted into the builder: load hidden rows, issue two weight tiles and
their scales, then quantize and wait (`../gemm/schedule_and_locality.md` §3).

```python
                _FOLD_QUANTIZE(_fold_state, pre=True)
                rocdl.sched_barrier(0)
                k0_b = body_k_base_idx // arith.constant(b_byte_div, index=True)
                gate_w0, up_w0 = load_b_tile(k0_b)
```

### 7. `kernel_3/`: the second pass of the 16-row stage-2 tile

`kernel_3/mxmoe_dispatcher.py` (line 405), set by the `_p2` kernel-name suffix: rows 16–31 run only when row 16 is a
real route. Not this: the 16-row tile alone where an expert can hold more than 16 routes.

```python
                    if (fx.Int32(row16) & fx.Int32(0xFFFFFF)) < fx.Int32(i32_M):
                        gpu.barrier()  # the A slots alias pass 0's C region, still read by its epilogue
                        issue_all_a_loads(m_row0 + fx.Int32(16))
```

## Result

Stored per kernel, one run each *(field, E1, E2)*; full values in E1 and E2.

| Text | Design at these sizes | Tokens | Sizes | Stored speedup | Kernel, µs |
|---|---|---|---|---|---|
| `kernel_1/` | folded, 16-row tiles | 1–16 | 8 | 1.064–1.16 | 16.8–83.3 |
| | head launch, 128-column stage 2 | 20–46 | 8 | 1.028–1.047 | 103.0–173.0 |
| | head launch, 256-column stage 2 | 50–60 | 4 | 1.041–1.06 | 182.0–207.0 |
| `kernel_2/` | head launch | 64–155 | 23 | 1.054–1.086 | 209.0–278.0 |
| | head launch, `w3` stage 1 | 160–255 | 20 | 1.046–1.061 | 283.0–305.0 |
| `kernel_3/` | folded, 32-row stage-1 tiles | 14, 16, 18 | 3 | 1.082, 1.029, 1.039 | 77.0, 87.7, 93.6 |
| `kernel_4/` | folded | 8, 10 | 2 | 1.091, 1.02 | 51.2, 60.4 |
| | head launch | 16–60 | 5 | 1.028–1.06 | 86.3–207.0 |

Plan per token count (`kernel_4/`) against plan by range (`kernel_1/`'s text) at the sizes both store:

| Tokens | 8 | 10 | 16 | 20 | 30 | 40 | 60 |
|---|---|---|---|---|---|---|---|
| `kernel_1/`'s text, µs | 48.7 | 57.5 | 83.3 | 103.0 | 131.0 | 159.0 | 207.0 |
| `kernel_4/`, µs | 51.2 | 60.4 | 86.3 | 105.0 | 131.0 | 161.0 | 207.0 |
| `kernel_1/`'s text, speedup | 1.114 | 1.078 | 1.078 | 1.028 | 1.046 | 1.047 | 1.06 |
| `kernel_4/`, speedup | 1.091 | 1.02 | 1.035 | 1.028 | 1.047 | 1.039 | 1.06 |

From 20 tokens `kernel_4/` stored 0–2.0 µs more, but its baseline also ran 0–2.1 µs higher (estimated), so the
runs are not on one ruler; at 8–16 tokens, where `kernel_1/` folds on 16-row tiles, its times are 2.5–3.0 µs lower.
The baseline at 16 tokens: 90.2, 89.8, 89.3 µs in the three runs that stored it (estimated). Not timed: head, fold
and scale gather as separate arms; the baseline's own launches; 256 tokens and more; any port; a second GPU.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] hidden 3584, 896 experts, top-16, inter 384, beta 4.0, linear beta 25.0, baseline aiter's fused MoE with SiTUv2 on MXFP4 activations; five kernels on three texts, 66 values: the range-plan text for 1–63 tokens, tokens: speedup (µs), 1: 1.125 (16.8); 4: 1.064 (31.1); 5: 1.103 (34.4); 6: 1.16 (42.8); 15: 1.067 (80.9); 25: 1.03 (117.0); 35: 1.03 (147.0); 36: 1.029 (149.0); 45: 1.033 (170.0); 46: 1.047 (173.0); 50: 1.056 (182.0); 55: 1.044 (194.0); 56: 1.041 (193.0) in one kernel and 8: 1.114 (48.7); 10: 1.078 (57.5); 16: 1.078 (83.3); 20: 1.028 (103.0); 30: 1.046 (131.0); 40: 1.047 (159.0); 60: 1.06 (207.0) in a second; the range-plan text for 64–255 tokens, 64: 1.054 (210.0); 70: 1.08 (221.0); 75: 1.083 (223.0); 80: 1.086 (231.0); 100: 1.076 (252.0); 120: 1.066 (267.0); 127: 1.085 (266.0); 128: 1.066 (272.0); 160: 1.058 (287.0); 180: 1.055 (297.0); 200: 1.057 (298.0); 240: 1.056 (304.0); 255: 1.061 (305.0) in one kernel and 30 sizes from 65 to 250 in a second, 1.046–1.084 (209.0–296.0 µs), of which ten are under 1.05: 165: 1.048 (286.0); 170: 1.049 (283.0); 205: 1.046 (290.0); 210: 1.049 (292.0); 220: 1.047 (293.0); 225: 1.046 (294.0); 230: 1.049 (293.0); 235: 1.049 (295.0); 245: 1.048 (295.0); 250: 1.049 (296.0); the text folded at 8, 10, 14, 16 and 18 tokens, 14: 1.082 (77.0); 16: 1.029 (87.7); 18: 1.039 (93.6); the accuracy check stored with every size reads passed (MXFP4 fused MoE with SiTUv2 on MXFP4 activations)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] the kernel that plans per token count and folds at 8 and 10 tokens only, the shape and baseline of E1, tokens: speedup (µs), 8: 1.091 (51.2); 10: 1.02 (60.4); 16: 1.035 (86.3); 20: 1.028 (105.0); 30: 1.047 (131.0); 40: 1.039 (161.0); 60: 1.06 (207.0); the accuracy check stored with every size reads passed (MXFP4 fused MoE with SiTUv2 on MXFP4 activations)
