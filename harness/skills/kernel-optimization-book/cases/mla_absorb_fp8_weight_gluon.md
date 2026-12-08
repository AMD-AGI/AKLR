---
title: "MLA weight absorption with an fp8 weight at one scale per tensor, in Gluon (GLM-5.2: 8 or 16 heads, latent 512): the value absorption at 2–256 tokens, the query absorption with RoPE and the KV-pool write at 256 — activations quantized per 128 group in the launch; a group a warp on plain fp8 MFMAs at few tokens, 128-K panels through LDS from 128"
kind: case
ops: [mla, attention, gemm]
dtypes: [fp8, bf16]
regimes: ["tokens 2-8", "tokens 128-256"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's a8w8 batched GEMM with per-token-group prequantization as SGLang calls it for the value absorption, as stored with each kernel, one run per kernel", value: "16 heads: 1.087, 1.082, 1.194, 1.361 at 4, 8, 128, 256 tokens; 8 heads: 1.054, 1.069, 1.162 at 2, 4, 256 tokens; every kernel time is 4.26–4.44 µs", gpu: MI355X, workload: "latent 512 → 256 value channels a head, fp8 weight at one scale per tensor, bf16 in and out; 8 and 16 heads", date: "2026-12"}
  - {metric: "speedup over aiter's fused fp8 BMM, RoPE and KV-cache write as SGLang calls it, as stored with the kernel, one run", value: "1.149 at 256 tokens; kernel time 10.5 µs", gpu: MI355X, workload: "16 heads, query 192 + 64, latent 512, a pool of 257 fp8 rows of 576, rotary tables of 65536 positions", date: "2026-12"}
---

# MLA weight absorption with an fp8 weight at one scale per tensor, in Gluon (8 or 16 heads, 2–256 tokens)

MLA multiplies each head's query by the key half of its KV up-projection before attention, and each head's output by
the value half after it. With that projection in fp8 at one scale per tensor, SGLang quantizes each activation to fp8
per 128-wide group and runs an fp8 batched GEMM. Here: six Gluon kernels for the value absorption and one for the
query absorption fused with RoPE and the KV-pool write (GLM-5.2, 8 or 16 heads a rank). With a bf16 weight see
[cases/bmm_bf16_one_launch](bmm_bf16_one_launch.md) and [cases/bmm_bf16_output_gate_gluon](bmm_bf16_output_gate_gluon.md).

| File under `sources/mla_absorb_fp8_weight_gluon/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | value, 16 heads, 4 tokens: one 128-K group a warp on plain fp8 `mfma` [16, 16, 32], partials folded through LDS, 256 programs | 209 |
| `kernel_2.py` | value, 16 heads, 128 tokens: 16 rows × 128 columns a program, four 128 × 128 weight panels to LDS in two groups, `mfma_scaled` [16, 16, 128]; a packing launch for strided operands | 350 |
| `kernel_3.py` | value, 16 heads, 256 tokens: 32 rows × 128 columns on 8 waves, panels and quantized rows through LDS | 325 |
| `kernel_4.py` | value, 8 heads, 256 tokens: 16 rows × 128 columns as two 64-column halves; a grouped path for other strides | 380 |
| `kernel_5.py` | query (192 → 512) with RoPE and the fp8 pool write, 16 heads, 256 tokens: 256 projection and 256 rotation programs in one launch, then a torch cast to fp8 | 586 |

The value kernels for 16 heads at 8 tokens and 8 heads at 2 and 4 tokens are not copied.

## Applies when

- **Value absorption.** `attn_output` bf16 (tokens × heads × 512); `w_vc` fp8 e4m3 (heads × 256 × 512); `w_scale`
  fp32 scalar; out bf16 (tokens × heads · 256). Per token, head and 128 group: scale = max(amax, 1e-10) / 448, codes
  = fp8(clamp(x · (1 / scale), ±448)); out = Σ groups (codes · `w_vc`) × scale × `w_scale`, rounded to bf16.
- **Query absorption with RoPE and pool write.** `q` bf16 (tokens × 16 × 256: 192 position-free, 64 rotary); `w_kc`
  fp8 (16 × 512 × 192); the token's latent bf16 (512) and rotary key (last 64 columns of a bf16 row of 2624); cos/sin
  bf16 (positions × 32); int64 positions and slots; pool fp8 (slots × 576). `q_cat` fp8 (tokens × 16 × 576) = the 192
  position-free values (quantized in groups of 128 and 64) absorbed through `w_kc` into 512 latent channels, then the
  64 rotated; the pool row takes latent and rotated key, fp8 unscaled. Slot 0
  is padding: nothing written, `q_cat` 0.
- **Baseline.** SGLang 0.5.22/0.5.23 `forward_absorb_rocm_core` on aiter:
  `batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant` (group 128) and
  `fused_fp8_bmm_rope_cat_and_cache_mla`.
- **Accuracy.** `bitwise`. Against an fp32 reference quantizing the same way: value out 2⁻⁹ abs + 2⁻⁸ + 2⁻⁷ rel;
  `q_cat` and pool rows 2⁻⁵ abs + 2⁻³ + 2⁻³ rel; passed at all eight sizes. Triton 3.8 or later (the stored runs' version not
  recorded).

## Counter-signals

- **The seven value times are one number:** 4.26–4.44 µs from 2 to 256 tokens *(field, E1)* while the multiply grows
  128-fold. An empty kernel reads about 4 µs on a queue-profiling ruler, and read about that on the earlier tracer
  the stored values were taken on ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)): the
  speedups (1.054–1.361) may be the baseline's time over a floor and say little about which design is faster. The
  ruler's timer since it signals only the timed kernels reads an empty kernel at about 2.2 µs (E9 there) and no
  longer holds such sizes at that floor. No kernel was timed back to back or against another.
- **Lowest:** 1.054 at 2 tokens and 1.069 at 4 (8 heads); none under 1.05 *(field, E1)*.
- **No stored size at 16–64 tokens, nor for the query step below 256.** Every file holds more branches than its stored
  size (`kernel_1.py` row tiles 1, 2, 8, 16; `kernel_2.py` a 256-token schedule; `kernel_4.py` a 128-token function);
  only the stored branch was checked and timed ([triton/tuning](../triton/tuning.md) §14).
- **Fast paths depend on the tensors:** `kernel_2.py` adds a packing launch and `torch.empty` buffers when a K stride
  is not 1 or a stride/offset is not a multiple of 8 (16 for the weight); `kernel_4.py` takes its 256-program path only
  at strides (4096, 512, 1) and (131072, 512, 1), else the grouped path with no message (§ Code 4); `kernel_3.py` and
  `kernel_5.py` switch on the K stride. Which path the stored runs took is not stored.
- **`kernel_5.py` is two launches and an allocation:** a bf16 buffer per call, then `q_cat.copy_` casts to fp8 (query
  rounded to bf16, then fp8); 10.5 µs is the whole entry *(field, E2)*. A kernel storing fp8 itself was not built.
- **The value bound's absolute 2⁻⁹** is because the fp8 MFMA does not add a group's products as an fp32 sum (the
  bound's note); not measured here.
- **Not covered:** a weight scale per block or row; latent ≠ 512 or value head ≠ 256 in `kernel_2.py`–`kernel_4.py`
  (asserted); NeoX-order rotary pairs (held in `kernel_5.py`, not selected by its entry).

## Mechanism

| Step | Heads | Tokens | Stored speedup | Kernel, µs | Programs × waves | Source |
|---|---|---|---|---|---|---|
| value | 8 | 2; 4 | 1.054; 1.069 | 4.42; 4.43 | 128 × 4 | not copied |
| value | 16 | 4; 8 | 1.087; 1.082 | 4.37; 4.44 | 256 × 4 | `kernel_1.py`; not copied |
| value | 16 | 128; 256 | 1.194; 1.361 | 4.32; 4.26 | 256 × 4; 256 × 8 | `kernel_2.py`; `kernel_3.py` |
| value | 8 | 256 | 1.162 | 4.44 | 256 × 4 | `kernel_4.py` |
| query, RoPE, pool | 16 | 256 | 1.149 | 10.5 | 512 × 4, then a torch cast | `kernel_5.py` |

Values *(field, E1, E2)*. One Gluon launch, no atomic, no inter-program scratch; the value kernels launch 256 programs, one
round of 256 CUs (`../gemm/grid_pricing.md` §1), or 128 at 8 heads, 2–4 tokens; the query step 512.

**Quantization in the launch:** each program loads bf16 rows, takes each 128 group's max, forms
`clamp(x * (1 / scale), ±448)` as e4m3; the group scale multiplies the group's fp32 partial after the MFMA, `w_scale`
the sum once ([triton/numerics](../triton/numerics.md) §4).

**Few tokens, one 128-K group a warp** (`kernel_1.py`; § Code 1): a program is one head, 16 columns, a row tile of
min(16, next power of two of tokens); the 4 K groups are a leading dim laid over the 4 warps, each running plain
`mfma` [16, 16, 32] on a rank-3 layout ([triton/gluon/mfma](../triton/gluon/mfma.md) §2.1, §4). The four scaled
partials fold through a (4, rows, 16) fp32 LDS block; then `w_scale`, bf16, `.wt` store. LLVM `max-ilp` scheduler.

**128 and 256 tokens, 128 columns a program, weight panels through LDS, one `mfma_scaled` [16, 16, 128] a group:**
- `kernel_2.py` (§ Code 2): panels copied by `buffer_load_to_shared`, XOR-swizzled; two issued first, rows quantized
  meanwhile, the other two issued behind a memory-clobbering asm; `wait_group(1)`, groups 0 and 1, then
  `s_waitcnt vmcnt(0)` ([triton/gluon/memory](../triton/gluon/memory.md) §8, §12).
- `kernel_3.py` (§ Code 3): 8 waves, `waves_per_eu` 4, all four panels before one wait; groups 2, 3 before 0, 1; sum
  (p0 + p1) + (p2 + p3).
- `kernel_4.py`: two 64-column halves; the second half's copy issued after the first half's MFMAs, then the first half
  stored; partials joined by `gl.fma(partial, scale, total)`.

**The query step** (`kernel_5.py`; § Code 5): programs 0–255 project 32 tokens × 256 latent columns of one head
(`mfma_scaled` [32, 32, 64], the 64 tail by `gl.fma`), zero padded or negative-position rows, store bf16 `.cs`;
programs 256–511 rotate one token's 16 heads and write its pool row. Each rotation product is rounded to bf16 before
the add. Below 256 tokens the entry selects a one-warp schedule no stored size runs.

**Porting** (read; no port timed). Token count is a constexpr everywhere (a build per count). Group width 128 is a
literal (`kernel_5.py` adds a 64 tail).
- **Heads:** `kernel_1.py`, `kernel_3.py`, `kernel_5.py` take them (re-derive the grid against a round of CUs);
  `kernel_2.py` hard-codes 16 (`% 16`, `// 16`, pitch 4096, packing size 2,097,152 B); `kernel_4.py`'s fast paths
  hard-code 8 (pitches 4096, 2048, `* 8`, grid 256).
- **Latent width:** four warps as four groups is K = 512 exactly; `kernel_1.py` loops over 512-blocks and masks, the
  others assert. **Value head:** `kernel_1.py` any multiple of 16; the panel kernels two 128-column tiles a head.

## Code

### 1. `kernel_1.py`: one K group a warp, quantized in the program, folded through LDS

`kernel_1.py`, the kernel's K loop and fold: quantize per group, plain `mfma` with the group as batch dim, then the
fp32 partials through LDS into a layout where one thread holds an element's four groups.

```python
        scales = gl.maximum(maxima, 1e-10) * (1.0 / 448.0)
        quantized = gl.clamp(values * (1.0 / scales[:, :, None]), -448.0, 448.0).to(gl.float8e4nv)
        a = gl.convert_layout(quantized, gl.DotOperandLayout(0, mma, KW))
        b = gl.convert_layout(w, gl.DotOperandLayout(1, mma, KW))
        partial = gl.amd.cdna4.mfma(a, b, gl.full((4, BM, BN), 0, gl.float32, mma))
```

One partial per 128-K group: [triton/gemm](../triton/gemm.md) §2.

### 2. `kernel_2.py`: two weight panels in flight behind the first two

`kernel_2.py`, at `M == 128`: panels 2 and 3 copied after an asm memory clobber, `wait_group(1)`; after groups 0 and 1,
an inline `s_waitcnt vmcnt(0)` tied to `p0` before panels 2 and 3 are read.

```python
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(1)
    else:
        gl.amd.cdna4.async_copy.wait_group(0)
```

Not this without the wait: `load_shared_relaxed` does not wait for the copy it reads
([triton/gluon/memory](../triton/gluon/memory.md) §11).

### 3. `kernel_3.py`: a group's scaled MFMA from LDS

`kernel_3.py`, `_project_dense_group`: the group's scales from LDS, one `mfma_scaled` with no scale operand, the scale
applied after.

```python
    partial = gl.amd.cdna4.mfma_scaled(a, None, "e4m3", b, None, "e4m3", gl.zeros([BM, 128], gl.float32, mma))
    product = partial * scale[:, None]
```

### 4. `kernel_4.py`: the fast path keyed on literal strides

`kernel_4.py`, the end of the host function; anything else runs `_project_grouped_strided` (entry 1's design, 32-row
tiles).

```python
    dense_prefill = (
        m in (128, 256)
        and (h, n) == (8, 256)
        and (latent.stride() == (4096, 512, 1))
        and (weight.stride() == (131072, 512, 1))
    )
```

Not this as a guarantee of the fast path: a view of the same shape with other strides runs the grouped kernel, which
no stored size is known to have timed.

### 5. `kernel_5.py`: the schedule by token count, the bf16 rotation, the cast after the launch

`kernel_5.py`: `_select_profile` picks (rows, columns, warps, MFMA side, `waves_per_eu`, heads a rotation program) by
strides and `m < 256`; `_rotate_bf16` rounds each product to bf16; the entry ends with `q_cat.copy_(query)`.

```python
def _select_profile(m, h, query_strides, weight_strides):
    if query_strides[2] != 1 or weight_strides[2] != 1:
        return (32, 64, 4, 16, 3, 8)
    if m < 256:
        return (16, 64, 1, 16, 3, 8)
```

## Result

Nothing was timed for this page; stored values are in § Mechanism's table *(field, E1, E2)*. Not timed: any kernel
back to back or against an empty kernel; grouped against panel design at one token count; `kernel_2.py`'s two-group
wait against one wait; the query step with an fp8 store in the kernel; 9–127 tokens; any port.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the six kernels, one run per kernel; the ruler's settings are not stored] value absorption, latent 512 → 256 value channels a head, fp8 weight at one scale per tensor, baseline aiter's a8w8 batched GEMM with per-token-group prequantization as SGLang calls it; heads, tokens: speedup (µs): 8, 2: 1.054 (4.42); 8, 4: 1.069 (4.43); 16, 4: 1.087 (4.37); 16, 8: 1.082 (4.44); 16, 128: 1.194 (4.32); 16, 256: 1.361 (4.26); 8, 256: 1.162 (4.44); none below 1.05; accuracy passed at every size
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel, one run; the ruler's settings are not stored] query absorption with RoPE and the KV-pool write, 16 heads, query 192 + 64, a pool of 257 rows, 65536 positions, baseline aiter's fused fp8 BMM, RoPE and cache write as SGLang calls it: 1.149 (10.5 µs) at 256 tokens; accuracy passed
