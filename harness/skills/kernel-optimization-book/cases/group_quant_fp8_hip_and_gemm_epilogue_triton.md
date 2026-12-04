---
title: "bf16 → e4m3 group quantization as its own op in HIP, per 128 values with an fp32 scale (hidden 7168 and 16384) and per 32 with a power-of-two e8m0 scale (hidden 7168), and the per-32 rule as the epilogue of a grouped bf16 GEMM in plain Triton (4 groups, N 1024 × K 4096, 5–60 rows), its K split 4 ways and folded in the launch by tags"
kind: case
ops: [quant, bmm]
dtypes: [bf16, fp8]
regimes: ["tokens 448-16384 (per 128, hidden 7168 and 16384)", "tokens 1792-16384 (per 32, hidden 7168)", "rows 5-60 (grouped GEMM, 4 groups, N 1024 × K 4096)"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
hip: 7.15
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup of the per-128 quantization over aiter's `per_group_quant_hip`, as stored with each kernel, one run per kernel", value: "1.051–1.186 at hidden 7168 and 16384", gpu: MI355X, workload: "bf16 rows of 7168 or 16384 values, e4m3 codes, an fp32 scale per 128 values stored group-major", date: "2026-12"}
  - {metric: "speedup of the per-32 quantization over aiter's `per_1x32_mx_quant_hip`, as stored with the kernel, one run", value: "1.073, 1.104, 1.119 at 1792, 2752, 16384 tokens", gpu: MI355X, workload: "bf16 rows of 7168 values, e4m3 codes, an e8m0 exponent byte per 32 values", date: "2026-12"}
  - {metric: "speedup of the grouped GEMM with the per-32 epilogue over SGLang 0.5.23's fork of aiter's batched GEMM with that epilogue, as stored with the kernel, one run", value: "1.544–1.951 at 5–60 rows", gpu: MI355X, workload: "4 groups, N 1024 × K 4096 per group, bf16 operands with strided input rows, 17 row counts from 5 to 60", date: "2026-12"}
---

# bf16 → e4m3 group quantization: its own op in HIP, and the epilogue of a grouped GEMM in Triton

Two HIP kernels that are the whole op (per 128 with fp32 scales; per 32 with e8m0 bytes, MXFP8), and a plain-Triton
grouped GEMM ending in the per-32 rule, so its output is the next GEMM's MXFP8 operand with no quantization launch. The
per-128 rule in Gluon: [cases/fp8_moe_gluon_dim3072](fp8_moe_gluon_dim3072.md) §3, [triton/numerics](../triton/numerics.md)
§2; the rounded-up exponent on MXFP4: [cases/mxfp4_moe_gluon_dim3072](mxfp4_moe_gluon_dim3072.md) §8. HIP notes:
`../hip/SKILL.md`.

| File under `sources/group_quant_fp8_hip_and_gemm_epilogue_triton/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (1 files, entry `kernel.hip`) | HIP, bf16 to e4m3 per 128 values, fp32 scales stored group-major: four lanes a group, one of four traversals picked from rows and columns; delivered with the same text at hidden 7168 and 16384, 448–16384 tokens | 112 |
| `kernel_2/` (1 files, entry `kernel.hip`) | HIP, bf16 to e4m3 per 32 values with an e8m0 exponent byte (MXFP8): two lanes a group, the amax on bf16 bit patterns, the tensor walked flat; hidden 7168, 1792–16384 tokens | 65 |
| `kernel_3.py` | Triton, grouped bf16 GEMM (4 groups, N 1024 × K 4096) with the per-32 MXFP8 epilogue: one launch, K split 4 ways per tile on one XCD, partials folded in the launch by tags; 5–60 rows | 142 |

## Applies when

- **Per 128 (HIP).** `x` bf16 (tokens, hidden), hidden a multiple of 128. Per group: amax floored at 1e-10, scale =
  amax · (1/448) fp32, codes = x · (1/scale) e4m3; `scales` fp32 group-major (groups, tokens). Replaces aiter's
  `per_group_quant_hip` with a transposed scale.
- **Per 32 (HIP).** Scale = the smallest power of two at or above amax · (1/448) (the product's exponent, plus one
  when its mantissa is not zero); codes = x / scale; `scales` uint8 (tokens, groups), scale = 2^(byte − 127).
  Replaces aiter's `per_1x32_mx_quant_hip` with e8m0 scales and no shuffle.
- **Grouped GEMM (Triton).** `o` bf16 (rows, 4, 4096), rows possibly strided; `wo_a` bf16 (4, 1024, 4096); y[t, g ·
  1024 + r] = Σ_d o[t, g, d] · wo_a[g, r, d] → bf16, then per 32 with the exponent clamped to [1, 254]. Replaces
  SGLang 0.5.23's `wo_a_fp8_grid_matmul` (its fork of aiter's batched GEMM, quantizing in the epilogue).
- **Sizes.** Per 128: hidden 7168 at 448, 2048, 16384 tokens; hidden 16384 at 448, 1608, 2048. Per 32: hidden 7168 at
  1792, 2752, 16384. GEMM: 17 row counts from 5 to 60.
- **Accuracy.** All `bitwise`. Per 128: codes and scales within dtype tolerance. Per 32: exponent bytes exact. GEMM:
  codes SQNR ≥ 25 dB, exponent bytes within 1 (another summation order can move a group's amax across a power of two).

## Counter-signals

- **Per 128 at 448 tokens (1.051 hidden 7168, 1.082 hidden 16384), per 32 at 1792 tokens (1.073): thin margins**
  *(field, E1, E2)*. At 448 tokens the kernel stores 4.87 and 5.44 µs, near the floor of about 4 µs of the
  ruler's earlier tracer that stored them; the ruler's timer since it signals only the timed kernels no longer holds
  such sizes there ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md) E9).
- **Another hidden size: follow `run` to the traversal it takes and time that one.** Neither source holds a hidden
  size; the six stored sizes take three of the per-128 kernel's four traversals. The fourth, a flat walk (fewer than
  64 rows; 1024 rows or more with groups not a multiple of 8; 64–1023 rows over 8192 columns with an odd group count),
  has no stored time and no stored accuracy check. The per-32 kernel walks flat, switching workgroup size at 2²⁵
  elements.
- **Per-128 reciprocal is `__builtin_amdgcn_rcpf` with one Newton step** where the reference divides; the stored check
  passed at six sizes, agreement at every scale was not checked.
- **Neither HIP entry checks its tensors** (`data_ptr()` indexed flat): non-contiguous or non-multiple-of-group input
  is not rejected. Stores are plain; system-scope bits on stores like these lost on an MXFP8 quantization in HIP
  ([hip/memory_bound](../hip/memory_bound.md) §1).
- **GEMM: the fold rests on launch tags read through atomics** (conditions:
  [gemm/wait_free_fold](../gemm/wait_free_fold.md), launch-tagged slots); the scratch is a `torch.empty` of the call,
  1.0–4.0 MiB here (estimated), holding whatever was there. Two limits for a port: the atomics are `scope="cta"`,
  which by Triton's documentation covers one thread block; the slices are separate workgroups, and sharing an XCD
  does not widen that scope, so the source relies on its L2 rather than on a device-scope protocol (use
  `scope="gpu"` publication in a port). And every slice can publish before any reads, so several can see four tags
  and store the same tile and scale bytes at once: identical bytes, still a store race (elect one reducer, or fold
  in a separate launch).
- **GEMM: a store that raced**: by the source's comment a store of the reduced exponent-byte layout "raced in
  testing" (cause not given), so the bytes are stored from the codes' layout under a one-in-32 mask.
- **GEMM above 64 rows: nothing stored** (one K slice, no fold). The step from 1.544–1.575 (35–48 rows) to 1.951 and
  1.937 (50, 60) at nearly the same kernel time (13.8 µs at 48, 13.9 at 50) is the baseline's *(field, E3)*.

## Mechanism

**Per 128, HIP, one launch** (§ Code 1, 2): four lanes a group, 32 values each; amax by `v_maximum3_f32` and two
`__shfl_xor`; codes by `cvt_pk_fp8_f32`. A workgroup's groups form a band of rows over a few group columns, so scale
stores are consecutive words and the lanes' loads cover a contiguous 64 values.

| Traversal (threads, band rows) | Taken when | A workgroup covers | Stored sizes on it |
|---|---|---|---|
| 256, 8 | 1024 rows or more, groups a multiple of 8 | 8 rows × 8 groups | hidden 7168 at 2048 and 16384 tokens (1792 and 14,336 workgroups); hidden 16384 at 1608 and 2048 (3216, 4096) |
| 64, 16 | 64–1023 rows, at most 8192 columns | 16 rows × 1 group | hidden 7168 at 448 tokens (1568) |
| 64, 8 | 64–1023 rows, wider, an even group count | 8 rows × 2 groups | hidden 16384 at 448 tokens (3584) |
| 64, none | anything else | 16 groups in row-major order | none |

**Per 32, HIP, one launch** (§ Code 3): half a group a thread, integer max of sign-cleared bf16 patterns, a DPP swap
with the neighbour lane; 256-thread workgroups below 2²⁵ elements, 128 from there.

**Grouped GEMM, Triton, one launch**: a program owns a row tile, a group, a column tile and a K slice, running the
slice through `tl.dot` in steps of 256, the weight loaded `.cg`.

| Rows | Row tile × column tile | K slices | Warps | Tiles | Programs | Stored sizes |
|---|---|---|---|---|---|---|
| up to 16 | 16 × 32 | 4 of 1024 | 4 | 128 | 512 | 5, 6, 10, 12, 15 |
| 17–32 | 32 × 32 | 4 of 1024 | 2 | 128 | 512 | 18, 20, 24, 25, 30 |
| 33–64 | 64 × 64 | 4 of 1024 | 8 | 64 | 256 | 35, 36, 40, 42, 48, 50, 60 |
| above 64 | 64 × 64 | 1, K step 128 | 4 | — | — | none |

- **A tile's slices on one XCD** (§ Code 5): ids go to XCDs by id mod 8 ([triton/tuning](../triton/tuning.md) §12);
  the four slices of a tile share that residue so its partials and tags stay in one L2.
- **Fold**: a slice stores its fp32 plane `.wt`, waits `vmcnt(0)`, swaps its launch tag in and reads the tile's four;
  whoever sees four equal tags adds the planes (`.cv`) in slice order and runs the epilogue: same bytes whoever folds, but more than one may fold
  (Counter-signals).
- **Epilogue** (§ Code 4): bf16 round trip, groups of 32, the per-32 rule on the scale's bits, codes clamped to ±448.

**Taken from the call, written in** (read; no port made or timed):

| | `kernel_1/` (per 128) | `kernel_2/` (per 32) | `kernel_3.py` (GEMM) |
|---|---|---|---|
| Rows and widths | from the call | the element count alone | groups, N and K from the call as constexprs; the row count and the input's row and group strides as arguments |
| Group size | 128: four lanes × 32 values, in the index arithmetic | 32: two lanes × 16 values | 32, in the epilogue's reshape; N tiles of 32 or 64 |
| Scales | fp32 at [group, row] | byte at [row, group] | byte at [row, column / 32], clamped to [1, 254] |
| Grid | a traversal from rows, columns and groups | 256 or 128 threads by element count | a table by row count |

- **Another N, K or group count (GEMM)**: no assert guards them: K must divide into slices and the 256 step (4096 = 4
  × 4 × 256), N into the column tile; the tile count is padded to a multiple of 8. The row table's split is there "to
  fill the machine": recount the programs (512 or 256 here). No per-128 path in the epilogue.

## Code

### 1. `kernel_1/kernel.hip`: a group's amax over four lanes, the scale, a refined reciprocal

After the `v_maximum3_f32` loop and two `__shfl_xor` steps: the scale and the reciprocal with one Newton step.

```cpp
const float scale = maximum * (1.0f / 448.0f);
if (lane == 0) scales[int64_t(column) * rows + row] = scale;
const float r = __builtin_amdgcn_rcpf(scale);
const float correction = __builtin_fmaf(-scale, r, 1.0f);
const float inverse = __builtin_fmaf(correction, r, r);
```

### 2. `kernel_1/kernel.hip`: the traversal picked from the shape, and a thread's (row, group) in a band

```cpp
    if (rows >= 1024 && groups % 8 == 0) launch<256, 8>(x, quantized, scales);
    else if (rows >= 64 && rows < 1024 && columns <= 8192) launch<64, 16>(x, quantized, scales);
    else if (rows >= 64 && rows < 1024 && groups % 2 == 0) launch<64, 8>(x, quantized, scales);
    else launch<64, 0>(x, quantized, scales);
```

### 3. `kernel_2/kernel.hip`: the amax on bf16 bit patterns and the power-of-two scale

DPP 0xB1 swaps neighbouring lanes. Not this where a NaN may arrive; the op's inputs are finite ([cases/fp8_moe_gluon_dim3072](fp8_moe_gluon_dim3072.md) §3).

```cpp
const float amax = fmaxf(1e-10f, __builtin_bit_cast(float, max_bits << 16));
const uint32_t unrounded = __builtin_bit_cast(uint32_t, amax * (1.0f / 448.0f));
const uint32_t exponent = (unrounded >> 23) + ((unrounded & 0x7FFFFFu) != 0);
const float scale = __builtin_bit_cast(float, exponent << 23);
const float inverse = 1.0f / scale;
```

### 4. `kernel_3.py`: the per-32 rule as a Triton epilogue

`_epilogue`, on `acc`, the tile's fp32 sum; then the exponent-byte store under a one-in-32 mask.

```python
        bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        scale = (exp << 23).to(tl.float32, bitcast=True)
        q = tl.reshape(tl.clamp(x3 / scale[:, :, None], -448.0, 448.0).to(tl.float8e4nv), (BM, BN))
```

### 5. `kernel_3.py`: a tile's K slices on one XCD, and the fold by tags

After the K loop: the plane store, the tag exchange, the fold. Not this: a tag read before the slice's own stores are
acknowledged; `_wait_vm` is an `s_waitcnt vmcnt(0)` the tag store depends on.

```python
tl.atomic_xchg(TAGS + slot + plane_acked * 0, tag, sem="relaxed", scope="cta")
base = tile * S
tags = tl.atomic_or(TAGS + base + tl.arange(0, S), tl.zeros((S,), tl.int64), sem="relaxed", scope="cta")
if tl.sum((tags == tag).to(tl.int32)) == S:
```

## Result

Baseline time over kernel time, as stored with each kernel: one run per kernel, the ruler's settings not stored.

| Kernel | Size | Stored speedup | Kernel, µs |
|---|---|---|---|
| per 128, hidden 7168 *(field, E1)* | 448, 2048, 16384 tokens | 1.051, 1.186, 1.156 | 4.87, 9.46, 55.5 |
| per 128, hidden 16384 *(field, E1)* | 448, 1608, 2048 tokens | 1.082, 1.09, 1.099 | 5.44, 14.8, 17.6 |
| per 32, hidden 7168 *(field, E2)* | 1792, 2752, 16384 tokens | 1.073, 1.104, 1.119 | 8.13, 11.0, 50.9 |
| GEMM *(field, E3)* | 5–15, 18–30, 35–48, 50–60 rows | 1.563–1.643, 1.63–1.673, 1.544–1.575, 1.937–1.951 | 8.55–9.09, 10.2–10.7, 13.4–13.8, 13.9–14.1 |

No stored size is under 1.05. Not timed: the flat traversal, any other hidden size, the GEMM above 64 rows or at
another shape, eager calls.

## Evidence

- E1 [2026-12, gfx950 (MI355X), HIP 7.15 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] bf16 to e4m3 per 128 values with fp32 scales stored group-major, baseline aiter's `per_group_quant_hip` (group size 128, transposed scale); hidden 7168, tokens: speedup (µs): 448: 1.051 (4.87); 2048: 1.186 (9.46); 16384: 1.156 (55.5); hidden 16384: 448: 1.082 (5.44); 1608: 1.09 (14.8); 2048: 1.099 (17.6); the accuracy check stored as passed at all six
- E2 [2026-12, gfx950 (MI355X), HIP 7.15 or later as the kernel requires (the version of the run is not recorded), N=1, as E1 for one kernel] bf16 to e4m3 per 32 values with e8m0 exponent bytes, hidden 7168, baseline aiter's `per_1x32_mx_quant_hip` (e8m0 scales, no shuffle); tokens: speedup (µs): 1792: 1.073 (8.13); 2752: 1.104 (11.0); 16384: 1.119 (50.9); the accuracy check stored as passed at all three
- E3 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, as E1 for one kernel] grouped bf16 GEMM, 4 groups of N 1024 × K 4096, input rows strided, output quantized per 32 columns to e4m3 with e8m0 exponent bytes, baseline SGLang 0.5.23's fork of aiter's batched GEMM with the quantization in its epilogue; rows: speedup (µs): 5: 1.643 (8.55); 6: 1.64 (8.57); 10: 1.622 (8.69); 12: 1.616 (8.73); 15: 1.563 (9.09); 18: 1.673 (10.2); 20: 1.67 (10.2); 24: 1.668 (10.3); 25: 1.646 (10.4); 30: 1.63 (10.7); 35: 1.574 (13.4); 36: 1.575 (13.4); 40: 1.568 (13.5); 42: 1.564 (13.6); 48: 1.544 (13.8); 50: 1.951 (13.9); 60: 1.937 (14.1); the accuracy check stored as passed at all 17
