---
title: "DeepSeek-V2 MoE layer in Gluon, fp8 experts with 128 × 128 block scales and a shared expert, model dim 6144, 256 routed experts in one group, top-8, bf16 or fp32 correction bias, intermediate dim 256 or 512 — 33 kernels from 1 to 32768 tokens, dims taken from the call; one hands its gate-up GEMM to FlyDSL from 16384 tokens"
kind: case
ops: [moe, fused_moe, grouped_gemm]
dtypes: [fp8, bf16, fp32]
regimes: ["tokens 1-16", "tokens 14-512", "tokens 4096-32768"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1: the speedups stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over what SGLang runs for the layer on aiter, as stored with each kernel, one run per kernel", value: "0.956–2.831; 0.956 at 64 tokens", gpu: MI355X, workload: "bf16 correction bias, intermediate dim 256, 40 token counts from 1 to 256", date: "2026-12"}
  - {metric: "speedup over what SGLang runs for the layer on aiter, as stored with each kernel, one run per kernel", value: "1.101–2.446", gpu: MI355X, workload: "bf16 correction bias, intermediate dim 512, 8 token counts from 1 to 16384", date: "2026-12"}
  - {metric: "speedup over what SGLang runs for the layer on aiter, as stored with each kernel, one run per kernel", value: "1.087–3.008 over both intermediate dims; the kernel with a FlyDSL gate-up stores none", gpu: MI355X, workload: "fp32 correction bias, intermediate dim 256 (12 counts, 1–16) and 512 (17 counts, 1–32768)", date: "2026-12"}
---

# DeepSeek-V2 MoE layer in Gluon with fp8 experts (model dim 6144, 256 routed experts in one group, a shared expert)

Thirty-three Gluon kernels (20 distinct texts) for SGLang's `DeepseekV2MoE` layer on one rank, fp8 experts, model
dim 6144, the 256 routed experts one group; four variants (bias bf16 or fp32 × intermediate dim 256 or 512), each
kernel written for one or a few token counts. Against the model-dim-7168 family
([cases/fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md)): no group step, two bias dtypes, dims from the call, and a
kernel is several modules (`kernel.py`, `_common.py`, `_decode.py`, `_prefill.py`, `_grouped.py`). Terms (route,
slot, job) are [triton/moe](../triton/moe.md)'s; the MXFP4 layer is
[cases/mxfp4_moe_gluon_dim6144](mxfp4_moe_gluon_dim6144.md).

| File under `sources/fp8_moe_gluon_dim6144/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (3 files, entry `kernel.py`) | either bias, intermediate dim 256, 1 token: per-route programs that recompute their expert, the token's 16 K groups as the rows of one `mfma_scaled`; four launches | 918 |
| `kernel_2/` (3 files, entry `kernel.py`) | fp32 bias, intermediate dim 512, 9–16 tokens: one expert × one column tile over all its tokens on `mfma_scaled`, six launches | 696 |
| `kernel_3/` (3 files, entry `kernel.py`) | bf16 bias, intermediate dim 256, 32, 64, 128, 256 tokens: a one-workgroup LDS sort into 16- or 32-row expert tiles, fp8 cast to bf16 for the MFMA; six launches | 520 |
| `kernel_4/` (3 files, entry `kernel.py`) | bf16 bias, intermediate dim 256, 18 counts from 22 to 192: `kernel_3/`'s design with 16-row tiles, a split-K router, the sort run by the last selection workgroup; five launches | 803 |
| `kernel_5/` (6 files, entry `kernel.py`) | fp32 bias, intermediate dim 512, 4096–32768 tokens, no stored timing: a counting sort and 8-wave grouped GEMMs; from 16384 tokens the gate-up is an 8-wave 256 × 256 × 128 FlyDSL GEMM | 2,056 |

Of 13 other texts only the host entry was read; of two, nothing.

## Applies when

- **Op.** Router logits rounded to bf16, sigmoid scores, plus the correction bias, rank the 256 experts (one group):
  a token's routes are its 8 best biased scores, lower index first among equals, weighed by the unbiased scores
  renormalized over the 8 × `routed_scaling_factor` 2.5. The shared expert (slot 256) is a ninth route at weight 1.
  Each expert: down(silu(gate(x)) · up(x)), each linear's bf16 input quantized per 1 × 128 group to fp8 at amax / 448.
- **Operands.** Hidden bf16 (tokens × 6144); router bf16 (256 × 6144); bias (256) bf16 or fp32; e4m3 weights in
  aiter's 16 × 16 shuffled layout with fp32 128 × 128 block scales: gate-up (257 × 2·I × 6144), down
  (257 × 6144 × I), I = 256 or 512; `out` bf16.
- **Baseline.** SGLang's `DeepseekV2MoE.forward_normal` on aiter: tuned router GEMM, `biased_grouped_topk` with one
  group, the shared expert appended, `fused_moe` at `per_128x128` over 257 slots, 9 routes a token. The timed bias is
  LeCun-normal (fan-in 6144) in the bf16 variants and about 8 (log-uniform 2^2.99–2^3.01) in the fp32 ones.
- **Sizes.** 113 token counts stored: bf16/256: 1–12, 62 from 14 to 512, 8192, 16384; bf16/512: 1, 2, 4, 8, 256,
  8193, 12288, 16384; fp32/256: 1, 2, 4, 8–16; fp32/512: those and 4096, 8192, 16384, 24576, 32768.
- **Accuracy.** `bounded`: SQNR ≥ 30 dB against the reference, nothing across runs
  ([triton/numerics](../triton/numerics.md) §1). Triton 3.8 or later; `kernel_5/` also FlyDSL 0.5.0 or later.

## Counter-signals

- **64 tokens, bf16 bias, I 256 (`kernel_3/`): 0.956; 1.047 and 1.05 at 128 and 256** *(field, E1)*. The source:
  from 64 tokens the entry takes 32-row expert tiles (§ Code 3) while 512 routes on 256 experts average 2 an expert
  (estimated), so a tile is mostly padding; both GEMMs cast fp8 to bf16 `mfma` ([triton/gluon/mfma](../triton/gluon/mfma.md)
  §2.1, §2.3); six launches. **Try first `kernel_4/`'s design**: 16-row tiles, split-K router, sort inside the
  selection launch, five launches; it stores 1.158 and 1.131 at 60 and 72 tokens (170 and 181 µs against 206 at 64)
  *(field, E1)*. Which difference costs the time was not timed; `kernel_4/`'s own text is now also delivered at 22–352 tokens
  and stores 1.101 at 64.
- **9–16 tokens, fp32 bias, I 512 (`kernel_2/`): 1.238 at 9 falling to 1.1 at 14 and 1.087 at 16 (122 → 172 µs)**
  *(field, E4)*. One schedule, written for 16 tokens. Growing with tokens: grids sized by the routes,
  64 × (8 · tokens + 1) × 6 one-wave gate-up programs and 192 × (8 · tokens + 1) down programs (49536 and 24768 at
  16 tokens, computed); each first reads every token's 8 ids and exits unless its route is its expert's first
  (§ Code 5); split-K gate-up, so SwiGLU + quantization and the combine are launches of their own (six; the
  docstring's "Four launches" is the 4-token kernel's, [triton/moe](../triton/moe.md) §12). Not timed which costs
  the margin. The same counts at I 256 are another text, 1.191–1.435 *(field, E3)*.
- **Near the bar:** 1.087 at 16 tokens and 1.1 at 14 (fp32, I 512), 1.101 at 8 tokens (bf16, I 512) *(field, E2, E4)*.
- **16384 tokens, I 512: bf16-bias kernel 1.132 (4070 µs), fp32-bias Gluon kernel 1.504 (3050 µs)** *(field, E2,
  E4)*: the first runs `_up` and `_down_async` on 64-row blocks with four waves, the second `_up_grouped` on 128-row
  blocks with eight. Try `kernel_5/`'s launches on the bf16 bias: nothing in them is specific to fp32 (not run).
- **The FlyDSL gate-up kernel stores no speedup, time or accuracy**; a comment says it was "timed faster from 16384
  tokens". The all-Gluon kernel for those counts stores 1.474–1.59 *(field, E4)*; up to 8192 they differ only in the
  router's tile.
- **The dims come from the call, the picks do not.** `kernel_2/` and `kernel_5/` test for the delivered shape
  (`decode`, `optimized`: § Code 5, 7) and take their per-size schedules only there; elsewhere they run untimed
  branches ([triton/moe](../triton/moe.md) §12). The 1-token kernel at I 512 asserts model dim 6144.
- **The routing is written in:** `run` receives `num_expert_group`, `topk_group`, `renormalize`, `scoring_func`,
  `out_dtype` and ignores them; eight groups need [cases/fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md) §2. `topk`
  and `routed_scaling_factor` come from the call.
- **Row order from atomics:** `kernel_3/`–`kernel_5/` rank an expert's routes with an LDS `atomic_scatter_add`, and
  `kernel_4/` elects the sorting workgroup with `gl.atomic_add`; values are still summed in slot order
  ([triton/moe](../triton/moe.md) §6, [triton/numerics](../triton/numerics.md) §8).

## Mechanism

What each kernel launches (names as in each source; speedups per size in § Evidence; "either": one text for both
bias dtypes):

| Tokens | Bias, I | Launched, in order |
|---|---|---|
| 1 | either, 256 | `_prepare` → `_local_up` → `_local_down` → `_combine` (`kernel_1/`) |
| 1 | either, 512 | `_prepare` → `_project_up` → `_activate_quant` → `_down_packed`; the entry asserts its shape |
| 2; 3 (bf16) | either, 256 | `_prepare_vector` → `_project` → `_act_quant` → `_down_packed` |
| 2 | either, 512 | the four of the row above, another line of `run` |
| 4; 5, 6, 7 (bf16) | either, 256 | `_prepare` → `_gate_up` → `_act_quant` → `_down_compact` |
| 9, 10, 11, 12 | bf16, 256 | `_prepare` → `_select_rank` → `_gate_up` → `_act_quant` → `_down_grouped` → `_combine` |
| 8 | either, 256 | `_prepare` → `_up_projection` → `_activation_quant` → `_down_projection` → `_combine` |
| 4 | either, 512 | `_prepare_pair` → `_project` → `_activate_quant` → `_down_packed` (`kernel_2/`'s text but for two lines) |
| 8; 9–16 (fp32) | either, 512 | `_prepare_mfma` → `_select_routes` → `_project` → `_activate_quant` → `_project` → `_combine` (`kernel_2/`) |
| 9–16 | fp32, 256 | `_prepare` → `_select_mfma_routes` → `_up_project` → `_activation_quant` → `_grouped_down` → `_combine` |
| 16 | bf16, 256 | the six of the row above; the text differs in its size check and one helper |
| 14, 18, 20, 24, 28 | bf16, 256 | `kernel_3/`'s text with its 32-token entry only: 16-row tiles |
| 32, 64, 128, 256 | bf16, 256 | `_prepare` → `_select` → `_align` → `_up` → `_down` → `_finish` (`kernel_3/`) |
| 22–352 (43 counts) | bf16, 256 | `_prepare` → `_select`, whose last workgroup runs `_align` → `_up` → `_down` → `_finish` (`kernel_4/`) |
| 256 | bf16, 512 | `_prologue` → `_select` → `_pack` → `_project` (gate-up) → `_project` (down) → `_combine` |
| 8193, 12288, 16384 | bf16, 512 | `_router` → `_quant_hidden` (8193 only) → `_select` → the sort's four → `_up` → `_down_async` → `_finish_shared` (12288 another text) |
| 4096–32768 | fp32, 512 | `_router` → `_quant_hidden` (to 8192) → `_select` → the sort's four → `_up_grouped` → `_down_grouped` → `_finish_shared`; `kernel_5/` from 16384: … → FlyDSL `grouped_up` → `_quant_rows` → `_down_rescale` → `_finish_shared` |

A module name shared by two kernels is not one function: the 33 carry 9 different `_common.py`, 10 `_decode.py`,
4 `_prefill.py`, 3 `_grouped.py`. Seven texts are delivered unchanged for both bias dtypes.

- **`kernel_1/` (1 token, 268, 865, 864, 96 programs):** `_prepare` computes each expert's logit with
  `v_dot2_f32_bf16` (no MFMA) and stores an order-preserving key of sigmoid + bias; 12 programs quantize the row.
  `_local_up`: program 0 selects; each of the other 864 is a route × 16-column tile × one of 3 K splits that finds
  its expert itself from the keys (selection and gate-up share a launch, [triton/moe](../triton/moe.md) §4.1); one
  `mfma_scaled` [16, 16, 128] takes the token's 16 K groups as A's rows and keeps the diagonal (§ Code 6).
  `_local_down` sums the 3 partials, SwiGLU, quantizes, one route × 64 columns; `_combine` adds in slot order.
- **`kernel_2/` (9–16):** router on bf16 `mfma` over 16 K splits; `_select_routes` sums them in order, rounds once,
  takes 8 maxima of packed keys: 32-bit keys only when every score is below 2.0 and 8 or more are ≥ 0.5, else 64-bit
  ([triton/moe](../triton/moe.md) §5.3) — with a bias near 8 that test fails (read, not run). `_project`: the leader
  program runs its expert over all its tokens on `mfma_scaled` [16, 16, 128], weight tiles by `buffer_load` in the
  operand layout, 6 K splits; the down on 32-column tiles with `.cg`.
- **`kernel_3/` (32–256):** router over all of K on bf16 `mfma`; `_select` (§ Code 2); `_align` sorts routes into
  per-expert tiles in one workgroup's LDS; `_up` stages fp8 rows and weight tiles to LDS by async copies in the
  shuffled order ([triton/gluon/memory](../triton/gluon/memory.md) §13), each 128-K group a bf16 product folded with
  row × block scale (§ Code 3), SwiGLU in the epilogue; the shared expert's tiles in the same launch (`.ca`, routed
  `.cg`); `_down` loads both K groups before the first MFMA and quantizes per 128-group as it uses it
  ([triton/moe](../triton/moe.md) §8); `_finish` adds the 8 routed rows in slot order in fp32, shared last.
- **`kernel_4/` against `kernel_3/`:** no sort launch (§ Code 4); router split over K (6, 3 or 4 splits) summed in
  order and rounded once; 16-row tiles at every size; 64 gate columns at some sizes; 128-column down tiles to 60
  tokens; down program ids remapped so a tile's column blocks share an XCD
  ([triton/gluon/memory](../triton/gluon/memory.md) §14); scale floored at fp32's smallest normal.
- **`kernel_5/` (4096–32768):** `_router` on 32 × 64-expert tiles (128 from 16384), quantizing the hidden tile
  itself from 10000 tokens; `_select` by eight `gl.max`/`gl.min` rounds on fp32 scores; a four-launch counting sort
  (histogram per chunk, per-expert scan, block starts, scatter with LDS `atomic_scatter_add`; the shared expert's
  rows are the tokens in order, [triton/moe](../triton/moe.md) §6). Gate-up to 8192: `_up_grouped`, 8 waves, 128-row
  blocks × 128 gate + 128 up columns, two-slot async LDS ring, `mfma_scaled` [32, 32, 64], SwiGLU + fp8 quant in the
  epilogue, live tiles in XCD runs (§ Code 8). From 16384: 256-row blocks into one FlyDSL launch adapted from aiter's
  8-wave 256 × 256 × 128 fp8 block-scale GEMM ([cases/a8w8_n3072_k5120_m1_16384](a8w8_n3072_k5120_m1_16384.md)),
  bf16 SwiGLU out, then `_quant_rows`. Down: `_down_grouped` (64-row halves, [16, 16, 128]) to 8192;
  `_down_rescale` (128-row halves, [32, 32, 64], accumulator kept divided by the group's scale) from 16384.
  `_finish_shared` reads rows with 64-bit offsets: the buffer passes 2 GiB from 24576 tokens
  ([triton/gluon/memory](../triton/gluon/memory.md) §3). Token and route counts are run-time arguments
  (`do_not_specialize`).

**Porting between variants** (read from the source; not made, not timed):

- **Bias dtype:** no line changes (the bias is loaded and added to an fp32 score). The same text stores 2.3–7.6%
  more with the fp32 bias at each of its 8 sizes, times within 3% (computed from E1–E4): re-time, and check a
  selection that assumes a score range (`kernel_2/`).
- **Intermediate dim:** no text is delivered at both; all take it from `w2.shape[2]` as a constexpr, but:

| Kernel | Written in, or keyed to the delivered shape | To re-derive |
|---|---|---|
| 1 | 5 token-count schedules; 1 token: 3 K splits, packs of 16 K groups, 16-column tiles | K groups per split a multiple of the pack (`static_assert`): 48 hold, model dim 7168's 56 do not |
| 2 | `decode`: model dim 6144, I 512, 256 experts, top-8; compact keys assume 256 experts and scores in [0.5, 2) | at I 256 `decode` is false and a generic schedule runs: add the shape and its schedules |
| 3, 4 | asserts: shared expert, ≤ 256 experts, top-k a power of two, dims multiples of 128; picks by token count | at 512 the down loads four K groups before its first MFMA, the gate-up has twice the tiles: compile, then race the picks |
| 5 | `optimized`: I 512 and model dim 6144; finish: I 256 or 512, model dim a multiple of 512, even top-k | at 256 the host takes untimed 64-row launches: widen `optimized`; the FlyDSL builder asserts its 256 × 256 × 128 tile |

- Against other families: the model-dim-7168 prefill kernel has every dim a literal
  ([cases/fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md) §1); a MiniMax-M2 fp8 kernel ran unchanged at another
  intermediate dim ([cases/fp8_moe_gluon_dim3072](fp8_moe_gluon_dim3072.md)). These would launch, on untimed branches.

## Code

### 1. The dims from the call, and what the host entry checks

`kernel_3/kernel.py`, the host function, from line 196. The shuffled offset of (n, k), `_weight_offset` of
`_common.py`, is `n // 16 * K * 16 + k // 16 * 256 + n % 16 * 16 + k % 16`.

```python
    assert shared_expert and expert_offset == 0 and (e == ge + 1) and (ge <= 256)
    assert m > 0 and 0 < topk <= ge and (topk & topk - 1 == 0)
    assert h % 128 == 0 and f % 128 == 0 and (0 < f <= wf)
```

Not this: the model-dim-7168 form, `7168 * 16` in the offset ([cases/fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md) §1, §4).

### 2. Selection over all 256 experts: four keys a lane, sorted once, eight pops

`_select` of `kernel_3/kernel.py`, from line 54: biased scores to order-preserving integers, a five-compare network
per lane's four, then 8 rounds of max over lane heads, lowest id among equals ([triton/moe](../triton/moe.md) §5.3).

```python
    score += gl.load(Bias + e, e < E, 0)
    bits = gl.where(score == 0, 0.0, score).to(gl.int32, bitcast=True)
    original = gl.where(e < E, bits ^ bits >> 31 & 2147483647, -2147483648)
```

### 3. The picks by token count, and fp8 operands on the bf16 MFMA

`_policy` of `kernel_3/kernel.py` (line 34): `expert_rows=16 if compact_expert_tiles and m <= 32 else 32`, and
`compact_expert_tiles` is true in the 32-token entry only. `_scaled_group` of its `_decode.py` (line 55): every call
in `kernel_3/` and `kernel_4/` passes `NATIVE` false.

```python
    else:
        a, b = (a.to(gl.bfloat16), b.to(gl.bfloat16))
        partial = cdna4.mfma(a, b, zero)
    return acc + partial * sa[:, None] * sb[None, :]
```

[triton/gluon/mfma](../triton/gluon/mfma.md) §2.1, §2.3; per-size configuration: [triton/tuning](../triton/tuning.md) §14.

### 4. The sort in one workgroup's LDS, run by the last selection workgroup to arrive

`kernel_4/kernel.py`: the end of `_select` (line 171) and `_align` (from line 176): per-expert tickets in LDS,
padded bases by a scan, `Plan` word 0 the padded total.

```python
    if gl.atomic_add(Counter, 1, sem="acq_rel", scope="gpu") == gl.cdiv(M, W) - 1:
        _align(Ids, Plan, M, E, TOPK, BM, W)
    rank = tickets.atomic_scatter_add(gl.full((B,), 1, gl.int32, ld), e, 0, mask=r < R)
```

[triton/moe](../triton/moe.md) §2, §6.

### 5. One expert over its tokens, and the shape test that picks the schedule

`_token_routes` of `kernel_2/kernel.py`, from line 291: per token the route to `expert`, and their minimum, the
`leader`; a program whose route is not the leader exits. `LOCAL` is the host's `decode`.

```python
        match = (ids - OFFSET == expert) & (token[:, None] < M)
        route = gl.min(gl.where(match, token[:, None] * RP + slot[None, :], M * RP), 1)
    leader = gl.min(route, 0)
```

[triton/moe](../triton/moe.md) §2, §4.1.

### 6. One token: 16 K groups as the 16 rows of one MFMA

`_w13_packed` of `kernel_1/kernel.py`, from line 306; `diagonal` keeps, per column, the row of its own group.

```python
    gl.static_assert(STEPS % G == 0)
            diagonal = gl.sum(gl.gather(partial, (col // U.tile)[None, :], 0), 0)
```

Few rows on a 16-row instruction: [triton/moe](../triton/moe.md) §7.

### 7. Thousands of tokens: the shape test, the block height and the gate-ups

The host entry of `kernel_5/kernel.py`, from line 50; the FlyDSL branch at line 84.

```python
    optimized = f == wf == 512 and h == 6144
    fly = optimized and m >= _FLY_MIN
    bm = 256 if fly else 128 if optimized and m >= 4096 else 32 if optimized and m < 4096 else 64
```

`_flyrun.py` compiles the launcher with `flyc.compile(launch, *args)` and does not call the result then: that call
has run the launcher once ([flydsl/attention](../flydsl/attention.md)).

### 8. A down GEMM that accumulates in place across block scales, on live tiles in XCD runs

`_down_rescale` in `kernel_5/_grouped.py`, from line 199; `_live_tile` (line 11) gives program `pid` tile
`(pid % 8) * per + min(pid % 8, rem) + pid // 8`, one XCD a contiguous run. Not timed against the fold per group
([triton/gluon/mfma](../triton/gluon/mfma.md) §2.1, [triton/gluon/memory](../triton/gluon/memory.md) §14).

```python
            cs = sa * sw
                acc = gl.amd.cdna4.mfma_scaled(a, None, 'e4m3', b, None, 'e4m3', acc * (ps / cs)[:, None])
            ps = cs
```

## Result

Nothing was timed for this page: speedup over the baseline and kernel time stored with each kernel, one run per
kernel, ruler's settings not stored, 77 sizes *(field, E1, E2, E3, E4)*. Under 1.0: 64 tokens (0.956); under 1.05:
128 tokens bf16/256 (1.047). Up to 3.008 at 1 token (fp32, I 256) and 1.474–1.59 at 4096–32768 tokens (fp32, I 512).
Not timed: the FlyDSL gate-up kernel; any kernel on another bias dtype, intermediate dim or model dim.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 10 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): 1: 2.831 (19.5); 2: 2.382 (26.6); 3: 2.088 (32.6); 4: 2.012 (37.0); 5: 1.995 (45.1); 6: 1.78 (51.9); 7: 1.654 (56.6); 8: 1.472 (65.1); 9: 1.277 (76.2); 10: 1.246 (77.6); 11: 1.197 (83.2); 12: 1.16 (86.6); 14: 1.134 (95.4); 16: 1.113 (101.0); 18: 1.288 (113.0); 20: 1.263 (115.0); 22: 1.406 (105.0); 24: 1.222 (124.0); 26: 1.298 (118.0); 28: 1.166 (134.0); 30: 1.243 (127.0); 32: 1.097 (150.0); 36: 1.186 (138.0); 42: 1.107 (163.0); 48: 1.118 (159.0); 60: 1.158 (170.0); 64: 0.956 (206.0); 72: 1.131 (181.0); 84: 1.137 (188.0); 96: 1.136 (192.0); 108: 1.107 (198.0); 120: 1.1 (200.0); 128: 1.047 (220.0); 132: 1.123 (207.0); 144: 1.159 (207.0); 156: 1.202 (212.0); 168: 1.152 (210.0); 180: 1.223 (213.0); 192: 1.217 (215.0); 256: 1.05 (255.0); the accuracy check stored with every one of the 40 sizes reads passed (DeepSeek-V2 fp8 MoE, model dim 6144, one expert group, bf16 correction bias, intermediate dim 256)
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 7 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): 1: 2.446 (24.6); 2: 1.785 (40.3); 4: 1.481 (63.2); 8: 1.101 (105.0); 256: 1.196 (432.0); 8193: 1.264 (2150.0); 12288: 1.215 (3030.0); 16384: 1.132 (4070.0); the accuracy check stored with every one of the 8 sizes reads passed (DeepSeek-V2 fp8 MoE, model dim 6144, one expert group, bf16 correction bias, intermediate dim 512)
- E3 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 5 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): 1: 3.008 (19.3); 2: 2.563 (26.5); 4: 2.088 (36.9); 8: 1.547 (64.7); 9: 1.435 (71.2); 10: 1.335 (78.6); 11: 1.312 (79.2); 12: 1.252 (87.4); 13: 1.219 (90.4); 14: 1.219 (92.9); 15: 1.191 (95.5); 16: 1.211 (97.1); the accuracy check stored with every one of the 12 sizes reads passed (DeepSeek-V2 fp8 MoE, model dim 6144, one expert group, fp32 correction bias, intermediate dim 256)
- E4 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 6 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): 1: 2.596 (25.3); 2: 1.878 (39.9); 4: 1.551 (61.4); 8: 1.126 (106.0); 9: 1.238 (122.0); 10: 1.244 (126.0); 11: 1.243 (131.0); 12: 1.203 (139.0); 13: 1.171 (147.0); 14: 1.1 (161.0); 15: 1.128 (155.0); 16: 1.087 (172.0); 4096: 1.575 (1080.0); 8192: 1.59 (1700.0); 16384: 1.504 (3050.0); 24576: 1.477 (4520.0); 32768: 1.474 (5890.0); a seventh kernel, with a FlyDSL gate-up, for 4096 / 8192 / 16384 / 24576 / 32768 tokens, stores no speedup, time or accuracy; the accuracy check stored with every one of the 17 sizes reads passed (DeepSeek-V2 fp8 MoE, model dim 6144, one expert group, fp32 correction bias, intermediate dim 512)
