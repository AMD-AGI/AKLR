---
title: "DSA indexer preparation in Gluon, dim 6144, 32 heads, 1–16384 tokens — projection, LayerNorm, RoPE, Hadamard and fp8 quantization, two launches at most sizes"
kind: case
ops: [attention, indexer_prepare]
dtypes: [bf16, fp8, fp32]
regimes: ["tokens 1-16", "tokens 32-512", "tokens 1024-16384"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over what SGLang runs for the key-only preparation on aiter, one run per kernel", value: "39 values at 30 token counts, 0.879–2.873; 0.879, 0.965 and 1.043 at 9216, 10240, 11264 tokens", gpu: MI355X, workload: "hidden states (tokens, 6144) bf16, key projection (128, 6144), a cache of ceil(tokens / 64) pages", date: "2026-12"}
  - {metric: "speedup over what SGLang runs for the query-and-key preparation on aiter, one run per kernel", value: "73 values at 64 token counts, 1.843–5.005", gpu: MI355X, workload: "the key-only operands and a query latent (tokens, 2048) bf16, query projection (4096, 2048), head-weight projection (32, 6144)", date: "2026-12"}
---

# DSA indexer preparation in Gluon: query heads, head weights and index keys (model dim 6144, 32 heads of 128)

Forty-one Gluon kernels for two ops of SGLang's DSA indexer on one rank: 20 store the tokens' index keys, 21 also
produce the fp8 query heads and their head weights. Docstrings tag a deployment ("TP8" or "TP4"); the shapes are the
same under both. The scores and top-k are other pages: [cases/fp8_paged_mqa_logits](fp8_paged_mqa_logits.md)
(logits over the same operand formats), [cases/dsa_sparse_mla_gluon](dsa_sparse_mla_gluon.md) and
[cases/dsa_sparse_mla_8_heads](dsa_sparse_mla_8_heads.md) (the sparse attention). Family map:
[triton/kernels/kernel_library](../triton/kernels/kernel_library.md) §2.

Five are read whole: a small key kernel (keys alone, 12, 24, 40, 48, 56 tokens), a large key kernel (keys alone,
5120–16384), a 1-token kernel (query heads and keys), a mid query kernel (1024–4096; the 400–512 kernel has its
source) and a large query kernel (5120–16384). Of the other 36 only the host entry was read (launched functions,
grids, wave counts; evaluated on a CPU).

## Applies when

- **The key (both ops).** Per token: `x · wk^T` → bf16; LayerNorm over 128 values (weight, bias, epsilon) → bf16;
  interleaved RoPE on the first 64 values at the token's position → bf16; 128-point Hadamard (Sylvester order)
  × 128^-0.5 → bf16; fp8 at scale 2^ceil(log2(max(amax, 1e-4) / 448)), written with the fp32 scale at the token's slot.
- **Query heads and head weights (second op).** Per token and head: 128 values of `q_lora · wq_b^T` → bf16, turned
  and transformed as the key (no LayerNorm), quantized at the head's own scale into `q_fp8`; head weight =
  bf16(bf16(`x · weights_proj^T`) · 32^-0.5) × that scale × 128^-0.5, fp32.
- **Operands.** Hidden states bf16 (tokens × 6144); `wk` bf16 (128 × 6144); cos/sin bf16 (positions × 32); positions,
  slots int64; cache fp8 (pages × 64 × 132): 64 keys × 128 fp8 in 16 × 16 tiles, then 64 fp32 scales, 8448 bytes a
  page. Second op adds query latent bf16 (tokens × 2048), `wq_b` (4096 × 2048), `weights_proj` (32 × 6144); writes
  `q_fp8` (tokens × 32 × 128) and head weights fp32 (tokens × 32).
- **Only this variant**: LayerNorm with bias, interleaved RoPE on 64 of 128, Hadamard keys, `ue8m0` scales, aiter's
  preshuffled 64-key pages.
- **Baseline.** SGLang 0.5.23 on HIP with aiter, `Indexer.forward_cuda` up to the scores (keys alone:
  `Indexer._forward_cuda_k_only`), replayed: aiter GEMMs, `layernorm2d_fwd`, `RotaryEmbedding.forward_hip`,
  `rotate_activation`, `act_quant`, `indexer_k_quant_and_cache(preshuffle=True)` and a `torch.compile`d head-weight
  function.
- **Sizes.** Keys alone: 30 token counts (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 128, 256, then 1024 to 16384
  in steps of 1024). Query heads and keys: 64 token counts. Later kernels add others (6–512).
- **Accuracy.** `bitwise` ([triton/numerics](../triton/numerics.md) §1, §8): no atomics; split-K partials go to
  scratch and a later launch adds them in fixed order. Against the reference: `q_fp8` SQNR ≥ 12 dB, head weights
  10 dB, cache bytes within 2 plus 0.25 (a key at twice or half the scale counts). Every accuracy check passed
  *(field, E1, E2)*.

## Counter-signals

- **Keys alone, 9216 / 10240 / 11264 tokens: 0.879, 0.965, 1.043.** The large key kernel measured these *(field, E3)*; its time
  steps from 34.3 µs at 8192 to 58.1 at 9216 and back to 46.2 at 12288. Only here does the projection launch exceed 256
  programs (288, 320, 352 four-wave programs; 192–256 elsewhere, § Code 6). Estimated: 96 KiB LDS a program allows one
  per CU ([gemm/grid_pricing](../gemm/grid_pricing.md) §1, counted there on FlyDSL kernels), so these grids need a
  second dispatch round. The 128-row tile the kernel takes from 12288 would give 144, 160 and 176 programs; no run
  changed the tile here.
- **Keys alone, 16384 tokens: the one-launch form is not the fast one.** 1.077 at 63.6 µs, against 1.294–1.364 at
  46.2–52.3 µs for the two-launch sizes 12288–15360 *(field, E3)*. Split count and tile differ too; no run compares
  one launch with two at one size.
- **Second op, 7168 (1.843, 148.0 µs) and 5120 (1.954, 111.0 µs)** *(field, E2)*. 7168 is the only size with three
  launches: the large query kernel keys its paths on literal counts and 7168 falls to the remaining arm.
- **Second op, 56–384 and 400–512 tokens: a kernel run below its tuned size.** The 56–384 kernel is the source of a
  256-token kernel: 20.9 µs at 56 tokens where the 64-token kernels measured 12.0 and 14.1, 2.269–2.886 over its sizes,
  lowest at 232 *(field, E2)*. 400–512 run the mid query kernel off its table: 33.6–34.9 µs *(field, E4)*, against 33.2 at 1024 in E2's run.
- **Two kernels at a size are one run each, not a ranking**: 2.873 vs 2.346 (keys, 256 tokens), 4.31 vs 3.687
  (second op, 64) *(field, E1, E2)*.
- **Keys alone, 1–64 tokens: time does not move with size**, 8.6–9.2 µs, two launches each *(field, E1)*. On a
  profiler with a per-kernel floor of about 4 µs ([triton/tuning](../triton/tuning.md) §1) the ratio there would count
  launches (E1 does not record the ruler); a kernel tracer reads an empty kernel at about 2.2 µs
  (`../pitfalls/profiled_timer_floor.md` E9).
- **Cache past 2^31 − 2 bytes (> 254,200 pages) not exercised.** Measured sizes have 1 to 256 pages. Buffer stores at
  32-bit offsets drop silently past 2^31 − 2 bytes ([triton/gluon/memory](../triton/gluon/memory.md) §3); gate the
  buffer path on the cache size (§ Code 3).
- **Untaken branches** (4192/4193-token arms, key-only modes inside the query kernels and the reverse) are not
  evidence ([triton/tuning](../triton/tuning.md) §14).
- **The shape is written in** (§ Mechanism, Porting): a port to another model dim re-derives the splits and the
  gate offsets (read, not run).

## Mechanism

**Common to the five kernels.** bf16 `mfma` on `AMDMFMALayout(version=4, instr_shape=[16, 16, 32])`, fp32 accumulators;
rounding where the reference rounds. LayerNorm by `gl.rsqrt`; scale `gl.exp2(gl.ceil(gl.log2(max(amax, 1e-4) /
448)))`. Every launch that normalizes, turns or transforms passes `enable_fp_fusion=False` so products and sums round
separately as the reference does ([triton/numerics](../triton/numerics.md) §6). None sets `waves_per_eu`.

**Launch structure** *(field, E1, E2)*. Two launches at every size but two: keys alone at 16384 (one,
`_fused_key_projection`) and the second op at 7168 (three). Each kernel carries its own copy of shared names.

**Project, then one program per row block**: up to 512 tokens, and for the keys up to 15360. Launch 1 holds every
projection in one grid (§ Code 1; [triton/moe](../triton/moe.md) §3): row tile × column tile × K split, fp32
partials to scratch; launch 2 adds a row's partials in fixed order, rounds and finishes the row
([triton/gemm](../triton/gemm.md) §9).

- **1 token, second op**: 672 one-wave programs, then 33. 512 project the query, 8 of 4096 columns each
  on one row of the 16-row instruction ([triton/gluon/mfma](../triton/gluon/mfma.md) §8), K steps of 512 through
  two padded LDS slots; 160 are 16 K splits × (8 key + 2 gate tiles), `buffer_load` straight into operand layouts.
  Key partials laid `[split // 4][token][column][split % 4]` so the finish reads four splits in one 16-byte access.
  Finish: program 0 the key, 1–32 a head each (§ Code 2).
- **12–56 tokens, keys**: one-wave programs, 16 tokens × 16 columns × one of 16 K splits of 384; the
  whole split is copied into LDS before the first MFMA, three panels, no refill (§ Code 5). Finish one wave a token.
- **400–512 tokens, second op** (the mid query kernel off its table): `gl.load` per 128-K step, no LDS; query to bf16
  scratch; `_finish_both` exchanges across lanes by `gl.gather`.

**From 1024 tokens the second op finishes a query head where it is projected**: a query program holds whole heads in
registers after the last MFMA, and its epilogue rounds, turns, transforms, quantizes and stores `q_fp8`, writing the
head's scale to scratch. No bf16 query scratch, no second pass.

- **1024–4096**: query and key-and-gate programs in one grid, four waves; query 128 tokens × one head
  (192 at 3072, 256 at 4096), K steps of 64 through LDS (padded layouts from
  `compute_efficient_padded_shared_layout`, [triton/gluon/layouts](../triton/gluon/layouts.md) §6.4); `q_fp8` stored
  `.cs` up to 3072. Key and gate share one hidden-state tile per K split.
- **5120–16384**, four paths: a query program takes two 128-token row tiles against one head's
  weight tile (§ Code 8); key-and-gate 128 tokens × (128 + 32) columns through an LDS ring (§ Code 7). 5120: split-K
  key-and-gate first, query epilogue writes head weights. 6144/8192: query and split-K in one launch, then key rows
  and head weights. 7168: three launches. 12288/16384: no split; key-and-gate programs finish their keys in place.
- **Keys alone from 5120**: 64 or 128 tokens × 128 columns × 2–4 K splits through a four-slot ring;
  at 16384 one launch does both. Per-size picks: § Code 6.

**Hadamard**: seven butterfly stages (stage 0 folded into RoPE's output), written three ways (§ Code 4): a
`DistributedLinearLayout` per stage moved by `gl.convert_layout` (small key and 1-token kernels;
[triton/gluon/layouts](../triton/gluon/layouts.md) §2, §7); register adds plus inline DPP `v_mov_b32` across lanes
(large key, mid and large query kernels; [triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6.6); `gl.gather`
in the mid query kernel's finish. LDS layouts differ by kernel (swizzled, XOR on the global side, padded): costs in
[triton/gluon/memory](../triton/gluon/memory.md) §9.

**Porting: what is written in** (read, not run). Strides, table stride, LoRA rank and (except the small key
kernel's projection) the token count are constexprs from the call.

| Quantity | Where it is written in | Another value |
|---|---|---|
| Model dim 6144 | Small key: `static_assert(K == CONFIG.splits * 384)`. 1-token: `split * 384`, `+ 256` unmasked, gate base `16 * M * 128` vs `SPLITS * M * 128` in the finish. Large key, large query: `K % SPLITS == 0`, K per split a multiple of the ring. Mid query: `K % (128 * SPLIT) == 0` | 7168 (not compiled): the small key kernel stops; the large key kernel stops at 5120 tokens (3 splits); the mid query kernel at 2048, 4096 (6 splits); the large query kernel at 5120. The 1-token kernel: re-derive the splits and the gate base |
| LoRA rank 2048 | query K loops (steps of 512 in the 1-token kernel, 64 elsewhere) by floor division; the mid query kernel asserts except on its one-slot path | a multiple of 512 (1-token) or 128 runs; re-derive the loops for another |
| 32 heads | Mid query: `static_assert(HEADS == 32)`, gate tile `[BK, 32]`. Large query: `GATE_N = 32`, masks, key programs of 16384 at literal id 1536. 1-token: gate tiles of 16 heads unmasked | mid query does not compile; 1-token needs a multiple of 16; large query masks up to 32 |
| 128 values a head, 64 turned | every kernel: `128`, `0.08838834764831845`, seven stages, `[64]` lanes | all of them |
| Pages of 64 keys | four kernels take `PAGE` from the cache shape beside literals `132`, `33`, `2048`, `256`, `16` (§ Code 3); mid query: `8448`, `2112`, `// 64` | another multiple of 16 follows the call in four kernels; mid query needs every literal |
| Token count | literal-count tables in the hosts and jit functions of the large key, mid and large query kernels | another count takes the default arm ([triton/tuning](../triton/tuning.md) §14) |
| Query operands of a key-only kernel | `run` of both key kernels passes `x[:, :2048]`, `wk.view(-1, 2048)`, `wk[:32]` | 128 × model dim must be a multiple of 2048 |

## Code

### 1. One grid for the three projections, and where a split's partials go

The 1-token kernel, `_projections` and the tail of `_key_gate_tile`: query tiles first, then key and gate tiles
per K split; key partials stored four splits to a 16-byte group.

```python
            if tile_n < 8:
                _key_gate_tile(X, WK, KG, M, SX, SWK, 128, BM, tile_n, split)
            else:
                _key_gate_tile(X, WG, KG + 16 * M * 128, M, SX, SWG, HEADS, BM, tile_n - 8, split)
```

Another split count re-derives both: `16 * M * 128` is the 16 splits of 6144 / 384, and `_finish` reads the gate
partials at `KG + SPLITS * M * 128`.

### 2. One query head: gate partials, rounding points, scale, head weight

The 1-token kernel, `_query` (finish program (token, head + 1)). Rounding points: [triton/numerics](../triton/numerics.md) §1.

```python
    gate_value = gl.sum(gate_partials, 0).to(gl.bfloat16).to(gl.float32)
    gate = (gate_value * HEADS ** (-0.5)).to(gl.bfloat16).to(gl.float32)
    q = _merge_projection(Q, m, h * 128, M, HEADS * 128, 1)
    q = _rotate_hadamard(q, Cos, Sin, Positions, m, SC, M == 1)
    scale, inverse_scale = _scale_and_inverse(q)
    d = gl.arange(0, 128, q.type.layout)
    gl.store(Out + (m * HEADS + h) * 128 + d, (q * inverse_scale).to(gl.float8e4nv))
    gl.store(Weights + m * HEADS + h, gate * scale * 0.08838834764831845)
```

### 3. The scale, the fp8 values and the store into a preshuffled page

The large key kernel, tail of `_finish_key_tile`: 16 × 16 tiles first (`offset // 16` × 2048 bytes, `d // 16` × 256), then
the scales in fp32 units (`PAGE * 33` a page, `PAGE * 32` its values). The buffer path is taken behind
`gl.static_assert(BUFFER_SLOTS * 132 < 2**31)`.

```python
    dst = (
        page[:, None] * PAGE * 132
        + offset[:, None] // 16 * 2048
        + d[None, :] // 16 * 256
        + offset[:, None] % 16 * 16
        + d[None, :] % 16
    )
```

Not this: the buffer path with no bound (§ Counter-signals, [triton/gluon/memory](../triton/gluon/memory.md) §3).

### 4. The Hadamard transform: a layout per stage, or register butterflies and DPP

Small key kernel: `_butterfly_layout` / `_static_butterfly` (one key a wave); large key kernel: `_hadamard128` (ROWS keys,
`_hadamard_shuffle` an inline `v_mov_b32` from the lane 1, 2, 4 or 8 away). See
[triton/gluon/layouts](../triton/gluon/layouts.md) §2, §7 and [triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6.6.

```python
    for bit in gl.static_range(LOG_VEC, 6):
        other = _hadamard_shuffle(x, bit - LOG_VEC + 2)
        x = gl.where(d[None, :] & 1 << bit == 0, x + other, other - x)
    x = _register_butterfly(x, ROWS, 6)
    return (x * 0.08838834764831845).to(gl.bfloat16).to(gl.float32)
```

### 5. A K split in LDS before the first MFMA: three panels, the swizzle on the global side

The small key kernel, `_copy_panel` (copies into an unswizzled view, XOR on the global offsets) and
`_preloaded_projection_tile`. See [triton/gluon/memory](../triton/gluon/memory.md) §9, §11.

```python
    panels_a, panels_b = _prefetch_panels(xa, wb, M - pm * BM, SX, SW, CONFIG, 3)
    acc = gl.zeros((BM, BN), gl.float32, mma)
    for stage in gl.static_range(3):
        async_copy.wait_group(2 - stage)
        gl.barrier()
        a = async_copy.load_shared_relaxed(panels_a[stage], dot_a)
        b = async_copy.load_shared_relaxed(panels_b[stage], dot_b)
        acc = gl.amd.cdna4.mfma(a, b, acc)
```

### 6. The per-size picks of the key-only kernel for 5120–16384 tokens

The large key kernel's host entry after its 16384-token branch, and what the picks come to *(field, E3)*. Per-size
configuration: [triton/tuning](../triton/tuning.md) §6, §14.

```python
    splits = 3 if m < 6144 else 2
    block_m = 64 if m < 12288 else 128
    if m == 6144:
        block_m, splits = (128, 4)
```

| Tokens | K splits | Row tile | Projection programs × waves | Speedup |
|---|---|---|---|---|
| 5120 | 3 | 64 | 240 × 4 | 1.552 |
| 6144 | 4 | 128 | 192 × 8 | 1.558 |
| 7168, 8192 | 2 | 64 | 224, 256 × 4 | 1.313, 1.356 |
| 9216, 10240, 11264 | 2 | 64 | 288, 320, 352 × 4 | 0.879, 0.965, 1.043 |
| 12288 | 2 | 128 | 192 × 8 | 1.364 |
| 13312–15360 | 2 | 128 | 208–240 × 4 | 1.294–1.306 |
| 16384 | none | 64 | one launch, 256 × 4 | 1.077 |

### 7. Key and gate projections on one hidden-state tile, through an LDS ring

The large query kernel, the K loop of `_key_gate_tile`: `DEPTH` slots each of the hidden-state tile, key weight and gate
weight; one async group per K step; a slot refilled after its relaxed reads and a barrier
([triton/gluon/memory](../triton/gluon/memory.md) §11, §12).

```python
            a = gl.amd.cdna4.async_copy.load_shared_relaxed(aa[stage], da)
            b = gl.amd.cdna4.async_copy.load_shared_relaxed(bb[stage], db)
            g = gl.amd.cdna4.async_copy.load_shared_relaxed(gg[stage], db)
            acc = gl.amd.cdna4.mfma(a, b, acc)
            gate = gl.amd.cdna4.mfma(a, g, gate)
            gl.barrier()
```

### 8. A query program: one weight tile against two row tiles, finished in the epilogue

The large query kernel, `_query_lookahead` (one slot of the head's weight tile, refilled as soon as it is in registers; two
slots each of two 128-row tiles) and `_finish_query_tile` (round, turn, transform, quantize, store `q_fp8`). The same
pairing in an MoE gate-up: [cases/fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md) §4.

```python
            b = gl.amd.cdna4.async_copy.load_shared_relaxed(bs, db)
            gl.barrier()
            offset = (2 * step + stage + 1) * 64
            gl.amd.cdna4.async_copy.buffer_load_to_shared(bs, w + offset, bo)
            gl.amd.cdna4.async_copy.commit_group()
            a0 = gl.amd.cdna4.async_copy.load_shared_relaxed(a0s[stage], da)
            acc0 = gl.amd.cdna4.mfma(a0, b, acc0)
```

## Result

One run per kernel; the ruler's settings not recorded and nothing repeated *(field, E1, E2, E3, E4)*. E3 and E4 came after the
baseline's framework and the timer changed: a move from E1 and E2 is theirs as much as the kernel's. Keys alone: 2.415–2.562 at 1–64 tokens (8.6–9.2 µs), 2.299–2.873 at 128 and 256, 1.742–2.849 at
1024–4096, and from 5120 tokens 1.077–1.558 but for 0.879, 0.965 and 1.043 at 9216–11264. Query heads, head weights
and keys: 4.485–5.005 at 1–16 tokens (9.35–10.6 µs), 3.116–4.591 at 32–256 in their own kernels, 2.269–2.886 at the
31 sizes of the 56–384 kernel, 1.932–2.034 at 400–512, 2.27–2.953 at 1024–4096, 1.843–2.254 from 5120.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton version not recorded (each kernel states that it requires 3.8 or later), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] keys alone, model dim 6144, rotary tables of 131072 rows, a cache of ceil(tokens / 64) pages, LayerNorm epsilon 1e-6; tokens: speedup (µs); the nine sizes with two kernels, the one whose docstring says TP8 first, then the TP4 one: 1: 2.42 (8.72), 2.422 (8.68); 2: 2.464 (8.64), 2.478 (8.6); 4: 2.443 (9.2), 2.415 (8.84); 8: 2.45 (8.91), 2.454 (8.89); 16: 2.447 (9.02), 2.424 (8.84); 32: 2.548 (9.05), 2.562 (9.01); 64: 2.537 (8.83), 2.535 (9.01); 128: 2.604 (8.76), 2.299 (9.88); 256: 2.873 (8.87), 2.346 (11.2); one kernel a size: 12: 2.454 (8.73); 24: 2.51 (8.74); 40: 2.472 (8.84); 48: 2.461 (8.88); 56: 2.533 (8.77); 1024: 2.849 (11.1); 2048: 2.322 (15.1); 3072: 2.126 (18.8); 4096: 1.742 (23.2); 5120: 1.62 (28.2); 6144: 1.694 (27.5); 7168: 1.331 (35.8); 8192: 1.41 (34.0); 9216: 0.885 (60.2); 10240: 0.987 (58.3); 11264: 0.995 (62.2); 12288: 1.383 (46.3); 13312: 1.301 (49.8); 14336: 1.265 (52.3); 15360: 1.307 (52.1); 16384: 1.12 (62.0); accuracy passed at all 39 values (DSA indexer key preparation, GLM-5.2)
- E2 [2026-12, gfx950 (MI355X), Triton version not recorded (each kernel states that it requires 3.8 or later), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] query heads, head weights and keys, model dim 6144, q LoRA rank 2048, 32 heads, rotary tables of 131072 rows, a cache of ceil(tokens / 64) pages, LayerNorm epsilon 1e-6; tokens: speedup (µs); the nine sizes with two kernels, the one whose docstring says TP8 first, then the TP4 one: 1: 5.005 (9.35), 4.819 (9.54); 2: 4.953 (9.43), 5.005 (9.86); 4: 4.92 (9.65), 4.988 (9.45); 8: 4.833 (9.81), 4.864 (9.91); 16: 4.621 (10.3), 4.485 (10.6); 32: 4.184 (11.9), 4.591 (10.7); 64: 3.687 (14.1), 4.31 (12.0); 128: 3.542 (15.1), 3.43 (16.0); 256: 3.402 (17.8), 3.116 (19.7); one kernel a size: 56: 2.531 (20.9); 72: 2.423 (21.7); 80: 2.469 (21.1); 88: 2.37 (22.1); 96: 2.491 (21.1); 104: 2.372 (22.5); 112: 2.395 (22.2); 120: 2.365 (22.7); 136: 2.39 (23.1); 144: 2.454 (22.5); 152: 2.387 (23.2); 160: 2.45 (22.6); 168: 2.384 (23.2); 176: 2.471 (22.6); 184: 2.513 (23.4); 192: 2.606 (23.0); 200: 2.35 (24.5); 208: 2.368 (24.3); 216: 2.305 (25.0); 224: 2.316 (25.0); 232: 2.269 (25.7); 240: 2.31 (25.4); 248: 2.37 (25.8); 272: 2.886 (25.9); 288: 2.868 (26.1); 304: 2.451 (29.4); 320: 2.389 (30.1); 336: 2.472 (30.3); 352: 2.482 (30.5); 368: 2.464 (31.0); 384: 2.398 (31.8); 400: 2.203 (33.9); 416: 2.137 (34.7); 432: 2.173 (34.0); 448: 2.146 (34.8); 464: 2.081 (34.6); 480: 2.129 (35.3); 496: 2.172 (34.9); 512: 2.135 (34.8); 1024: 2.953 (33.2); 2048: 2.606 (49.4); 3072: 2.289 (69.4); 4096: 2.27 (82.5); 5120: 1.954 (111.0); 6144: 2.254 (109.0); 7168: 1.843 (148.0); 8192: 2.135 (140.0); 9216: 2.089 (170.0); 10240: 2.017 (189.0); 11264: 2.096 (200.0); 12288: 2.004 (214.0); 13312: 2.159 (231.0); 14336: 2.049 (258.0); 15360: 2.006 (267.0); 16384: 2.031 (272.0); accuracy passed at all 73 values (DSA indexer query and key preparation, GLM-5.2)
- E3 [2026-12, gfx950 (MI355X), Triton version not recorded, N=1, the speedup over the baseline and the kernel time, one run per kernel, after the framework moved to SGLang 1.0.0; a kernel tracer that signals only the timed kernels, its other settings not recorded] the large key kernel, keys alone, the operands of E1; tokens: speedup (µs): 5120: 1.552 (26.4); 6144: 1.558 (27.3); 7168: 1.313 (33.5); 8192: 1.356 (34.3); 9216: 0.879 (58.1); 10240: 0.965 (59.2); 11264: 1.043 (59.5); 12288: 1.364 (46.2); 13312: 1.306 (49.5); 14336: 1.3 (50.9); 15360: 1.294 (52.3); 16384: 1.077 (63.6)
- E4 [2026-12, N=1, as E3] the mid query kernel off its table, query heads, head weights and keys, the operands of E2; tokens: speedup (µs): 400: 2.034 (33.6); 416: 1.97 (34.4); 432: 2.01 (33.7); 448: 1.981 (34.6); 464: 1.932 (34.2); 480: 1.945 (34.9); 496: 2.012 (34.4); 512: 1.975 (34.6)
