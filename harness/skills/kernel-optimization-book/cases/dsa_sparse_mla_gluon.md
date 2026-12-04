---
title: "DSA sparse MLA in Gluon, one query token per sequence over 2048 gathered fp8 cache rows of 576 values, 64, 16 or 8 heads, bf16 out — key splits written as records and merged in a fixed order by a separate launch; one of the 8-head kernels runs one workgroup per token with no merge at 256 tokens"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["tokens 8-32 (64 heads)", "tokens 1-256 (16 heads)", "tokens 12-256 (8 heads)"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: measured N=1
measured:
  - {metric: "speedup over SGLang's triton_sparse_mla_decode_splitk, per size, a reference run of the ruler", value: "64 heads 1.030 (8 tokens), 1.699 (12), 1.840 (16), 2.188 (24), 1.966 (32); 8 heads 1.062 (32 tokens), 1.196 (128), 1.050 (256)", gpu: MI355X, workload: "fp8 q (tokens, heads, 576) and cache (rows, 576), top-k 2048, bf16 output (tokens, heads, 512); caches of 65536 rows, 262144 at 128 tokens and 524288 at 256", date: "2026-11"}
  - {metric: "speedup over SGLang's triton_sparse_mla_decode_splitk, as stored with the kernel, one run", value: "0.721–1.457; 7 of 27 sizes under 1.05 (12, 24 and 216–248 tokens), 4 under 1", gpu: MI355X, workload: "8 heads as delivered (`kernel_5/`), 12–248 tokens (27 sizes), caches of 65536–507904 rows", date: "2026-12"}
  - {metric: "speedup over SGLang's triton_sparse_mla_decode_splitk, as stored with the kernel, one run", value: "0.679–1.076; 21 of 29 sizes under 1.05 (12, 24, 56, 72, 112, 120 and 136–248 tokens), 2 under 1", gpu: MI355X, workload: "16 heads as delivered (`kernel_6/`), 12–256 tokens (29 sizes), caches of 65536–524288 rows", date: "2026-12"}
---

# DSA sparse MLA in Gluon, one query token per sequence: 64 heads at 8–32 tokens, 16 at 1–256, 8 at 12–256

The sparse MLA of SGLang's DSA backend, one query token per sequence: each token's 64, 16 or 8 heads attend 2048 rows
of an fp8 latent cache (576 values: 512 latent, 64 RoPE) named by top-k indices, q in e4m3, `kv_b_proj` absorbed,
bf16 out. A family of the library that [triton/kernels/kernel_library](../triton/kernels/kernel_library.md) maps;
techniques in [triton/attention](../triton/attention.md) §2–5, §10, §12. Baseline: SGLang's
`triton_sparse_mla_decode_splitk`. The FlyDSL kernels are on [dsa_sparse_mla_8_heads.md](dsa_sparse_mla_8_heads.md)
and [dsa_sparse_mla_16_heads.md](dsa_sparse_mla_16_heads.md); op card [../attention/INDEX.md](../attention/INDEX.md).

| File under `sources/dsa_sparse_mla_gluon/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (2 files, entry `kernel.py`) | 64 heads; 12 tokens | 655 |
| `kernel_2/` (2 files, entry `kernel.py`) | 64 heads; 24 tokens | 692 |
| `kernel_3.py` | 64 heads; 32 tokens | 809 |
| `kernel_4.py` | 64 heads; 16 tokens | 770 |
| `kernel_5/` (2 files, entry `kernel.py`) | 8 heads; 12–248 tokens read at run time: 4 key splits per token to 128 tokens, 2 above, a merge launch, fp8 q read directly | 265 |
| `kernel_6/` (2 files, entry `kernel.py`) | 16 heads; 12–256 tokens at run time: `kernel_5/`'s splits, each 128-key tile async-copied to LDS, 16 heads on the MFMA rows | 288 |
| `kernel_7/` (2 files, entry `kernel.py`) | 16 heads; 16 tokens: 16 splits of 128 keys, settings per 1–16 tokens, a merge launch | 475 |
| `kernel_8.py` | 16 heads; 64 tokens: 8 splits per token, one 256-key tile to 32 tokens and two 128-key tiles above | 447 |

At 16 heads run the FlyDSL kernel of [dsa_sparse_mla_16_heads.md](dsa_sparse_mla_16_heads.md) first: it stores a
lower time at every size of `kernel_6/`–`kernel_8.py`. The three 8-head kernels this page measured (32, 128, 256 tokens)
are not carried; what the page says of 8 heads (a `q.to` launch, async panels with raw waits, QK on bf16 q, entries 4
and 8) is of them, not of `kernel_5/`.

- **`kernel_5/`** (from its source): always a producer and a merge launch, no `q.to`; above 256 tokens a default (one
  8-warp fp32 program per (token, head), no stored size). A producer runs an unmasked body when all its slots are live,
  else clamps a −1 slot to row 0 and masks it; 128 keys a step, rows via `buffer_load` to registers then LDS; latent QK
  on `mfma_scaled` e4m3 `[16, 16, 128]`, RoPE QK `[16, 16, 32]` fp8, P·V fp16; no async copy, raw wait or atomic.
- **`kernel_6/`** is `kernel_5/`'s plan at 16 heads: no idle producer; a −1 slot's rows masked in the copy; tiles run
  up to the last live slot via `async_copy.buffer_load_to_shared`, `wait_group(0)` before QK; partials bf16 at 128 and
  256 tokens; the merge writes a token with at most one live slot directly.
- **The five other 16-head texts** (not carried) *(field, E17)*: 1 token 1.311 (9.1 µs), 2 1.435 (8.91), 4 1.53 (9.02),
  near `kernel_7/`, 32 splits of 64 keys; 8 tokens 1.589 (9.75), `kernel_4/` of
  [dsa_sparse_mla_speculative_steps.md](dsa_sparse_mla_speculative_steps.md); 32 tokens 1.251 (16.7), near
  `kernel_8.py`, 8 splits of one 256-key tile.

## Applies when

- q `[tokens, heads, 576]` fp8 e4m3, cache `[rows, 576]` fp8, 2048 slots per token (−1: none), out
  `[tokens, heads, 512]` bf16, 0 for a token that reads no row; no scales. GLM-5.2's attention at 64 heads per rank
  (TP1), 16 (TP4) or 8 (TP8), by the sources.
- Path replaced: SGLang's `DeepseekSparseAttnBackend._forward_triton_decode` (sglang 0.5.22, no speculative decoding).
- One kernel per head and token count: 64 heads at 8, 12, 16, 24, 32 tokens; 8 heads at 32, 128, 256 (plus the
  run-time-count texts above).
- `bitwise`: no atomic; 40 runs of each of the eight measured kernels byte-identical *(field, E1)*; every size passed its error bound
  *(field, E2)*.

## Counter-signals

- **Thinnest measured margins:** 64 heads at 8 tokens 1.030, 8 heads at 256 tokens 1.050 and at 32 tokens 1.062
  *(field, E2)* (counted from 1.03 then; from 1.05 after 2026-11-12, [triton/tuning](../triton/tuning.md) §1).
- **The three measured 8-head kernels (32, 128, 256 tokens) are not the fastest measured at their sizes.** An earlier
  build of the FlyDSL kernel of [dsa_sparse_mla_8_heads.md](dsa_sparse_mla_8_heads.md) measured 1.536, 1.319, 1.198 over these Gluon kernels *(field, E4)*; the newer Gluon kernels (fp8 q read
  directly) 1.143 and 1.113 at 32 and 128 tokens and 0.925 at 256 *(field, E4)*. Repeat: 1.062, 1.196, 1.05 *(field, E3)*.
- **`kernel_5/` (8 heads), 7 of 27 sizes under 1.05, 4 under 1** *(field, E15)* (baseline time estimated as stored
  speedup × stored time):
  - **12 and 24 tokens, 0.721 (20.9 µs) and 0.865 (22.8):** 4 splits of 512 keys in four serial steps on 48 and 96
    working programs for 256 CUs; stored time flat at 20.9–23.8 µs over 12–48 tokens while the baseline goes 15.1 µs →
    19.7 → 25.9 at 40. **Try more, shorter splits** (not timed there): delivered texts fill 256 programs with 16 splits of 128 keys at 16
    tokens (11.2 µs, 1.431) and 8 of 256 at 32 (FlyDSL 11.9 µs, 1.677); on aiter's Gluon split-K decode at 8 heads,
    doubling splits under one workgroup per CU took 20–24% off (`../attention/split_kv.md` §5); the speculative-steps
    op stores 10.7 µs at 12 tokens with 16 splits (192 programs)
    ([dsa_sparse_mla_speculative_steps.md](dsa_sparse_mla_speculative_steps.md) § Mechanism).
  - **216–248 tokens, 1.044, 1.04, 1.002, 0.997, 0.978 (57.9, 56.0, 60.3, 59.0, 60.4 µs):** from 136 tokens a program
    runs 1024 keys in eight steps; time steps 32.5 µs at 120 → 48.1 at 136, then grows to 60.4 at 248 while the
    baseline stays 56.6–60.4: the kernel moves. **Try one workgroup per token, no merge** (not timed there): at 256 tokens
    the FlyDSL kernel stored 48.4 µs (1.237) and the older Gluon one 57.0 (1.051), against 61.6 (0.973) for two splits
    of the newer Gluon kernel *(field, E15)*, which measured 0.925 against the older one *(field, E4)*; the FlyDSL source runs one split from 129 tokens.
- **`kernel_6/` (16 heads), 21 of 29 sizes under 1.05, 2 under 1** *(field, E17)*:
  - **12 and 24 tokens, 0.679 (23.3 µs) and 0.834 (23.9):** 48 and 96 producers of four serial tiles; flat 23.3–26.1 µs
    over 12–48 tokens; baseline 15.8 → 19.9 µs.
  - **56, 72, 112, 120 tokens, 1.016, 1.045, 1.047, 1.04:** time steps 27.5 µs at 56 (224 producers) → 31.3 at 72
    (288); here the low ratio is the baseline's (estimated 32.7–36.8 µs at 16 heads against 40.0–43.2 at 8).
  - **136–248 tokens, 1.014–1.036 (49.3–59.0 µs):** eight tiles per producer; step 35.4 µs at 128 → 49.3 at 136.
  - **Try** (none timed): the FlyDSL kernel of [dsa_sparse_mla_16_heads.md](dsa_sparse_mla_16_heads.md) at every size (10.3 and 11.3
    µs at 12 and 24 tokens; `kernel_6/` takes 2.26 and 2.12 times that, 1.26–1.48 at the other weak sizes); else
    `kernel_5/`'s remedies (the split count is one host line, a constexpr of both launches); `kernel_7/` gives 12 and 24
    tokens its 16-token record (192, 384 producers); `kernel_8.py` gives 56 and 72 tokens 8 splits on 448 and 576.
- **Do not start a 64-head kernel from the 8-token kernel:** it differs in many choices (16-head groups of 4 warps,
  async-copied rows, bf16 hi + lo P, fp32 partials, the extra `q` cast) and measured 1.030 *(field, E2)*.
- **Copy a size's whole configuration:** at 24 tokens 4 splits in place of 8 alone fails to compile (§ Code 7); arms and
  tables for other counts are not run at the written size ([triton/tuning](../triton/tuning.md) §14).
- **The ruler's inputs miss empty tiles:** each token's 2048 slots are distinct with at most one −1, so a missing guard
  passes: the 24-token kernel without the guards of entries 1 and 3 passes its check *(field, E5)*. Test with −1 tails
  covering whole tiles, a split and a token; masked bodies and `kernel_6/`'s skip and direct-write paths are untimed.
  No index locality either: test `../attention/split_kv.md` §7's locality levers with production-like indices.
- **Buffer range:** caches checked are 65536–524288 rows, under the 2^31 − 2 bytes of Triton 3.8.0's descriptor
  *(field, E2)*; larger caches take the 24-token kernel's `gl.load` path (§ Code 5); entry 4's `INT_MIN` holds only for
  1-byte elements.
- **64-head grids are measured choices:** 192, 256, 256 producers beat 96, 128, 512 at 12, 16, 32 tokens (time ratios
  1.414, 1.456, 1.098; the changed arms also changed tiles and merge width, at 16 and 32 tokens the P·V mode too)
  *(field, E6)*; at 24 tokens 384 producers ran 1.08–1.09× slower than 192 *(field, E7)*.
  Residency was not measured ([triton/attention](../triton/attention.md) §3).
- **Settings with no measured gain:** without `waves_per_eu=2` the 24-token call took 18.71 µs against 18.89
  *(field, E8)*; without the 32-token refill −0.7% to +0.7% *(field, E7)*; `allow_flush_denorm=True` changes no
  instruction of the 12–32-token kernels, B/A 0.9970–1.0033 *(field, E9)*.
- **Raw `vmcnt` waits (8 heads, 128 and 256 tokens)** go stale silently when the copies change: re-derive N from the
  compiled code ([triton/gluon/memory](../triton/gluon/memory.md) §11, [triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §8).
- **The 24-token kernel imports a sibling module relatively:** compile it inside a package
  ([triton/authoring](../triton/authoring.md) §10).

## Mechanism

| Tokens (heads) | Launches | Decomposition |
|---|---|---|
| 8 (64) | 3 | `q.to(torch.bfloat16)`; 256 producers × 4 warps; a merge of 512 programs |
| 12–32 (64) | 2 | 192–256 programs of 8 warps per (token, 32- or 64-head tile, key split), 256 gathered rows per LDS tile (two at 32 tokens, 4 splits), QK on `mfma_scaled` e4m3 unit scales; a merge |
| 32, 128 (8) | 3 | `q.to`; a producer (16 splits at 32, 2 per token at 128); a merge |
| 256 (8) | 2 | `q.to`; one workgroup per token over all 2048 keys, no merge |
| 12–248 (8), `kernel_5/` | 2 | 16 × ⌈tokens / 16⌉ × splits programs × 4 warps; merge tokens × 2 × 4 warps |
| 12–256 (16), `kernel_6/` | 2 | tokens × splits programs × 4 warps, 16 heads each; merge tokens × 2 × 8 warps |
| 16 (16), `kernel_7/` | 2 | 256 producers, 16 splits of 128 keys, fp16 records; merge 256 × 4 warps |
| 64 (16), `kernel_8.py` | 2 | 512 producers, 8 splits of two 128-key tiles, bf16 records; merge 1024 × 1 warp |

- **Head tile and split count follow the token count;** at 64 heads 192–256 programs, one LDS-heavy workgroup per CU
  ([../attention/split_kv.md](../attention/split_kv.md) §4, §5). Partials merge in a separate launch in a fixed order
  (bitwise, [triton/attention](../triton/attention.md) §2); enough tokens to fill the machine drop the merge.
- **8 heads:** the 128- and 256-token kernels stage rows in double-buffered async panels per 64 keys with a live-tile
  ballot bitmap. Doubling the QK MFMAs cost 0.6–1.0% at 32 tokens and 4.2–4.7% at 128 *(field, E11)*: the gather, not
  the MFMA, plausibly bounds them (inferred).
- **Precision** ([triton/attention](../triton/attention.md) §10): 64 heads at 12–32 tokens QK `mfma_scaled` e4m3
  `[32, 32, 64]`, bf16 P (fp16 at 12), bf16 partial numerators, fp32 statistics; at 8 tokens fp32 partials, bf16 hi +
  lo P; 8 heads QK on bf16 `[16, 16, 32]` (entry 8).
- **Resources** *(field, E10)*: VGPR 23–228, LDS 0–160 KiB, no spills.

## Code

Start from the 24-token kernel's host code (`kernel_2/`, [triton/attention](../triton/attention.md) §4):
`head_tile = 64 if rows == 24 and heads == 64 else 32`, `splits = 8 if rows <= 16 or head_tile == 64 else 4`, grid
`(rows, heads // head_tile, splits)`.

### 1. Merge the splits' records in a fixed order (64 heads, 24 tokens)

`kernel_2/`, the merge: split s weighed by exp(m_s − M), summed in fixed order, divided once; `safe_max` and the
guarded division make an empty token 0. `_softmax_exp` is `gl.exp2(x * log2 e)`, 2 VALU instructions against 9.

```python
    maximum = gl.max(maximums, 0)
    safe_max = gl.where(maximum == -float("inf"), 0, maximum)
    correction = _softmax_exp(maximums - safe_max[None, :])
    denominator = gl.sum(denominators * correction, 0)
```

Not this: `maximum` in place of `safe_max`: with this and entry 3's guard removed an all −1 token came out NaN
*(field, E5)*.

### 2. A split's numerator stored straight from the MFMA accumulator (64 heads, 24 tokens)

`kernel_2/`, the producer: the numerator stored bf16 from the transposed 32 × 32 accumulator in
`[channel // 8][head][channel % 8]` order, once per half of the 512 channels; `RECORD_VALUE` 512 (544 at 12 and 16
tokens). The `split * 4` XOR is unexplained; no record layout is measured.

```python
    groups = channels[None, :] // 8
    if HEAD_TILE == 64:
        groups = groups ^ split * 4
    offsets = (groups * HEAD_TILE + local_heads[:, None]) * 8 + channels[None, :] % 8
```

### 3. The running max guarded in the producer (64 heads, 24 and 32 tokens)

`kernel_2/` and `kernel_3.py`, the producer: exponentials against `safe_max` (−inf replaced by 0) so empty tiles,
splits and tokens survive.

```python
        safe_max = gl.where(next_max == -float("inf"), 0, next_max)
        probability = gl.where(valid_scores[None, :], _softmax_exp(scores - safe_max[:, None]), 0)
```

Not this: `next_max` in the exponentials: at 32 tokens the token whose first split has two empty tiles was NaN
*(field, E5)*.

### 4. A −1 slot as an out-of-range offset, with no mask (8 heads, 128 and 256 tokens)

The 256-token 8-head kernel (not carried) turns a −1 slot into offset `INT_MIN`: out of the buffer's range as unsigned,
so the fp8 gather needs no mask. The 64-head kernels clamp and mask (entry 5).

```python
    row_offsets = gl.where(selected >= 0, selected * KV_ROW, -2147483648).to(gl.int32)
```

Not this: the same sentinel for 2- or 4-byte elements: the multiply by the element size makes it 0 (S1); use a mask.

### 5. A 256-row tile gathered 16 bytes per lane, then stored to LDS (64 heads, 24 tokens)

`kernel_2/`, the producer: the 256 × 512-byte tile gathered by `buffer_load_dwordx4` into registers (16 loads issued
before the first `ds_write_b128`), stored to LDS once, read as QK operand through `.permute((1, 0))` and as P·V operand.
`CACHE_BUFFER` (`cache.numel() * cache.element_size() < 2**31`) gates the buffer path; else `gl.load` with 64-bit
offsets. Passing `other` costs a select per word ([triton/gluon/memory](../triton/gluon/memory.md) §4).

```python
        if CACHE_BUFFER:
            base = gl.maximum(slot, 0) * WIDTH
```

Not this: `buffer_load` with no gate: an access past byte 2^31 − 2 from its base silently reads 0 *(field, E12, E13)*.

### 6. A row max or sum across 8 warps, reduced in two levels (64 heads, 32-head tile)

`kernel_2/`'s key-reduction module, `_key_reduce`: each warp reduces its keys in registers, writes partials to a 2 KiB
LDS scratch, a fold layout reads them back: 2 `s_barrier` against 7 for `gl.max`/`gl.sum` (compiled; not timed).

```python
    shared = storage.slice(0 if MAXIMUM else KEY_WAVES, KEY_WAVES, dim=1)  # the max or the sum half
    shared.store(partial)
```

### 7. The LDS tile that a constexpr chain defines on some branches only (64 heads, 24 tokens)

`kernel_2/`, the producer: `TILES = cdiv(TOPK, SPLITS * 256)`; 4 splits give 2 tiles and allocate `cache0`/`cache1`,
while the 64-head path still reads `cache_shared`. For two tiles per program start from the 32-token kernel.

```python
TILES: gl.constexpr = triton.cdiv(TOPK, SPLITS * 256)  # TOPK 2048: 8 splits give 1 tile, 4 splits 2
```

Not this: 4 splits at 24 tokens with the 64-head tile kept: `NameError('cache_shared is not defined')` in each of 4
runs *(field, E8)*; the 16-token kernel guards it with `gl.static_assert(TILES == 1 or PANEL_CACHE)`
([triton/debugging](../triton/debugging.md) §6).

### 8. fp8 keys read from LDS in the operand's lane order and upcast to bf16 for QK (8 heads, 256 tokens)

The 256-token 8-head kernel (not carried): q an exact bf16 copy of the fp8 q, K upcast from fp8 (exact for all finite
e4m3), read from LDS in a layout whose 16 fp8 per lane equal the bf16 operand's, so the convert stays in registers
(`assert_trivial=True` passes) as `v_cvt_scalef32_pk_bf16_fp8`; five panels per tile
([triton/gluon/mfma](../triton/gluon/mfma.md) §2.3).

```python
_QK_OPERAND = gl.constexpr(gl.BlockedLayout([16, 1], [4, 16], [1, 4], [1, 0]))  # 16 fp8 of K per lane, as the operand

@gluon.jit
def _qk_panel(query, key_smem, score):
    rhs_layout: gl.constexpr = gl.DotOperandLayout(1, score.type.layout, 16)
    key = gl.amd.cdna4.async_copy.load_shared_relaxed(key_smem.permute((1, 0)), _QK_OPERAND).to(gl.bfloat16)
    return gl.amd.cdna4.mfma(query, gl.convert_layout(key, rhs_layout), score)
```

## Result

Speedups over the baseline, 1.030 (64 heads, 8 tokens) to 2.188 (64 heads, 24 tokens) *(field, E14)*:

| Heads | Tokens: speedup (ruler, *(field, E2)*) | Second run *(field, E2)* | Carried files, stored (µs) *(field, E16)* |
|---|---|---|---|
| 64 | 8: 1.030; 12: 1.699; 16: 1.840; 24: 2.188; 32: 1.966 | 12–32: 1.737, 1.839, 2.159, 1.978 | 1.757 (14.6), 1.887 (14.3), 2.164 (19.0), 2.011 (21.8) |
| 8 | 32: 1.062; 128: 1.196; 256: 1.050 | | |

A ratio across sizes also ranks the baseline (1.72–1.73 µs per token at 24 tokens, 1.37 at 32) *(field, E11)*: compare
designs within a size. Stored, one run each: `kernel_5/` 0.721–1.457 *(field, E15)*; `kernel_6/` 0.679–1.076,
`kernel_7/` 1.44 at 16 tokens, `kernel_8.py` 1.288 at 64 *(field, E17)*. Ruler: [triton/tuning](../triton/tuning.md) §1.

## Evidence

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, each kernel at its size: 40 runs compared byte by byte; sources scanned for atomics] the 8 DSA kernels byte-identical over 40 runs, none with an atomic, semaphore or spin
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler, speedups as [triton/tuning](../triton/tuning.md) §1 defines them] DSA sparse MLA with one query token per sequence, accuracy passed at each: 64 heads (pool of 65536 rows) 1.030 at 8 tokens, 1.699 at 12, 1.840 at 16, 2.188 at 24, 1.966 at 32; in a second run of the ruler 1.03, 1.737, 1.839, 2.159 and 1.978; 8 heads 1.062 at 32 tokens (pool 65536 rows), 1.196 at 128 (262144), 1.050 at 256 (524288)
- E3 [2026-11, gfx950, Gluon, N=1, a repeat measurement, ruler not stated in the record] speedups over the baseline of the three older Gluon kernels: at (32, 65536) 1.062, at (128, 262144) 1.196, at (256, 524288) 1.05; accuracy passed
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=1, one-sided Student-t lower bound of the geometric mean of the per-round time ratios, 16 rounds per size of CUDA-graph replays with a 1 GiB read flush before each call, every participant timed once per round in a seeded order] an earlier build of the FlyDSL kernel of [dsa_sparse_mla_8_heads.md](dsa_sparse_mla_8_heads.md) and the two newer Gluon kernels, each paired with the baseline and with the older Gluon kernel of its size; bounds over the older Gluon kernel: FlyDSL 1.536, 1.319, 1.198 at 32, 128, 256 tokens; the newer Gluon kernel for 32 tokens 1.143; the newer Gluon kernel for 128 and 256 tokens 1.113 at 128, 0.925 at 256; all accuracy passed
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the unmodified kernels and ablated copies against a float64 copy of the op's reference] DSA 24 tokens: −1 tails over tiles, a split, a single key and a whole token: 0 non-finite values, the all −1 token exactly 0; both guards removed: that token NaN in every head and channel, and the accuracy check on the ruler's distinct slots still passes; at 32 tokens with only the producer guard removed: NaN in the token whose first split has two empty tiles, no other
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=6 counterbalanced rounds per arm in one session, the ruler, paired-log 99% t CIs of call time] DSA 64 heads, modified over unmodified: 96/128/512 producers against 192/256/256 at 12/16/32 tokens 1.414/1.456/1.098; every timed arm accurate
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 runs, the ruler, 4 alternated pairs per arm in each run, one GPU] DSA 64 heads at 24 tokens: the 32-head tile at 8 splits (384 programs) against 4 splits (192 programs), ratios 1.089, 1.085 and 1.077; 32 tokens, refill off: B/A 1.007, 1.002, 0.993, accuracy passing
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler, 4 alternated runs per arm, one GPU; the split change also compiled without a GPU] DSA 64 heads at 24 tokens: `waves_per_eu=2` → 0 on the producer launch: call 18.89 → 18.71 µs, the unset arm faster in all 4 pairs; KV splits 8 → 4 with the 64-head tile kept: `NameError('cache_shared is not defined')`, without a GPU and in each of the 4 timed runs
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto) on one GPU, 4 alternated runs per arm] `allow_flush_denorm` removed from the split and merge launches of the DSA 64-head kernels at 12, 16, 24 and 32 tokens: B/A 1.0007, 1.0033, 0.9986, 0.9970, accuracy ok, the 8 compiled kernels identical with and without it
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, every kernel built and run once, the cached `.amdgcn` and `.json` read] the 15 compiled DSA kernels: VGPR 23–228, AGPRs in 1, LDS 0–160 KiB, no spills
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 runs, the ruler, 4 alternated pairs per arm in each run, one GPU] the baseline 25.63–25.73, 27.02–27.11, 41.28–41.47 and 43.67–43.83 µs at 12, 16, 24 and 32 tokens (1.72–1.73 µs per token at 24, 1.37 at 32); 8 heads with the QK MFMAs issued twice, whole call: B/A 1.006–1.010 at 32 tokens, 1.042–1.047 at 128; accuracy passed in every arm
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, probe kernels reading one 4.5 GiB uint8 tensor with `buffer_load` and with `gl.load`] `buffer_load` returns the data up to byte 2147483645 and 0 from byte 2^31 − 2 on, where `gl.load` returns the data (a probe)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 repeats, `buffer_load` from three scalar bases] no width read data at or above 2^31 − 2; the edge moved with the scalar base (a probe)
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, stored speedup against the op's baseline] DSA sparse MLA decode: lowest 1.030 at 64 heads, 8 tokens, highest 2.188 at 64 heads, 24 tokens
- E15 [2026-12, gfx950 (MI355X), Triton 3.8 or later and FlyDSL 0.3.2 or later (the versions were not recorded), N=1, the speedup over SGLang's `triton_sparse_mla_decode_splitk` and the kernel time stored with each of the 13 kernel definitions of the 8-head shape as of this month, one run per definition; the ruler's settings are not stored with the values] 8 heads, top-k 2048, `sm_scale` 0.0625, caches of max(tokens, 32) × 2048 rows; the accuracy check stored with every size reads passed; `kernel_5/`, tokens: speedup (µs): 12: 0.722 (20.7); 24: 0.872 (22.6); 40: 1.157 (22.3); 48: 1.128 (24.0); 56: 1.094 (25.0); 72: 1.46 (27.9); 80: 1.422 (28.2); 88: 1.402 (28.8); 96: 1.394 (29.4); 104: 1.368 (30.1); 112: 1.357 (31.8); 120: 1.323 (32.3); 136: 1.194 (48.0); 144: 1.179 (48.8); 152: 1.183 (48.6); 160: 1.178 (49.1); 168: 1.137 (49.9); 176: 1.126 (50.5); 184: 1.16 (50.5); 192: 1.108 (51.5); 200: 1.141 (52.0); 208: 1.091 (53.1); 216: 1.058 (57.6); 224: 1.055 (55.4); 232: 1.004 (60.9); 240: 1.005 (58.7); 248: 0.983 (60.1); the Gluon texts for 1, 2, 4, 8, 16, 32 and 64 tokens, one each: 1: 1.432 (8.99); 2: 1.46 (8.95); 4: 1.501 (9.16); 8: 1.557 (9.39); 16: 1.431 (11.2); 32: 1.225 (16.4); 64: 1.24 (22.3); the newer Gluon kernel for 128 and 256 tokens: 128: 1.342 (33.0); 256: 0.973 (61.6); the three older Gluon kernels: 32: 1.079 (18.5); 128: 1.189 (36.9); 256: 1.085 (56.9); the FlyDSL kernel of [dsa_sparse_mla_8_heads.md](dsa_sparse_mla_8_heads.md): 32: 1.67 (11.9); 128: 1.595 (27.7); 256: 1.28 (47.6)
- E16 [2026-12, gfx950 (MI355X), Triton 3.8 or later, N=1, stored with each of the four carried 64-head kernels, one run per kernel; the ruler's settings are not stored] `kernel_1/` 12 tokens: 1.757 (14.6); `kernel_4.py` 16: 1.887 (14.3); `kernel_2/` 24: 2.164 (19.0); `kernel_3.py` 32: 2.011 (21.8)
- E17 [2026-12, gfx950 (MI355X), Triton 3.8 or later and FlyDSL 0.3.2 or later (the versions were not recorded), N=1, the speedup over SGLang's `triton_sparse_mla_decode_splitk` and the kernel time stored with each of the 9 kernel definitions of the 16-head shape as of this month, one run per definition; the ruler's settings are not stored with the values] 16 heads, top-k 2048, `sm_scale` 0.0625, caches of max(tokens, 32) × 2048 rows; the accuracy check stored with every size reads passed; `kernel_6/`, tokens: speedup (µs): 12: 0.679 (23.3); 24: 0.834 (23.9); 40: 1.071 (25.1); 48: 1.05 (26.1); 56: 1.016 (27.5); 72: 1.045 (31.3); 80: 1.054 (31.7); 88: 1.058 (32.1); 96: 1.058 (32.4); 104: 1.057 (33.1); 112: 1.047 (34.2); 120: 1.04 (35.4); 128: 1.076 (35.4); 136: 1.014 (49.3); 144: 1.016 (50.0); 152: 1.025 (49.5); 160: 1.027 (50.5); 168: 1.029 (51.0); 176: 1.031 (51.2); 184: 1.029 (51.9); 192: 1.033 (52.3); 200: 1.032 (52.9); 208: 1.036 (53.3); 216: 1.035 (54.3); 224: 1.031 (55.3); 232: 1.03 (56.6); 240: 1.034 (57.8); 248: 1.036 (59.0); 256: 1.064 (58.5); `kernel_7/`: 16: 1.44 (11.6); `kernel_8.py`: 64: 1.288 (22.4); the Gluon texts for 1, 2, 4, 8 and 32 tokens, one each: 1: 1.311 (9.1); 2: 1.435 (8.91); 4: 1.53 (9.02); 8: 1.589 (9.75); 32: 1.251 (16.7); the FlyDSL kernel of [dsa_sparse_mla_16_heads.md](dsa_sparse_mla_16_heads.md): 1: 1.376 (8.71); 2: 1.45 (8.9); 4: 1.563 (9.01); 8: 1.686 (9.3); 12: 1.561 (10.3); 16: 1.582 (10.6); 24: 1.771 (11.4); 32: 1.657 (12.7); 40: 1.361 (19.9); 48: 1.361 (20.3); 56: 1.366 (20.6); 64: 1.38 (20.8); 72: 1.529 (21.5); 80: 1.521 (22.1); 88: 1.501 (22.8); 96: 1.455 (23.7); 104: 1.415 (24.8); 112: 1.368 (26.2); 120: 1.333 (27.8); 128: 1.317 (29.1); 136: 1.506 (33.4); 144: 1.505 (33.9); 152: 1.499 (34.4); 160: 1.493 (34.8); 168: 1.486 (34.8); 176: 1.462 (35.9); 184: 1.445 (36.4); 192: 1.416 (37.6); 200: 1.392 (38.7); 208: 1.367 (40.1); 216: 1.345 (41.3); 224: 1.336 (42.2); 232: 1.317 (44.1); 240: 1.312 (45.3); 248: 1.293 (46.9); 256: 1.295 (48.3)
- S1 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/BufferOpsEmitter.cpp:104 `num_records` = INT_MAX − 1; select unless `other` is a zero constant 121-122; DMA via async LDS intrinsic 126-149; 32-bit byte offset, masked lanes INT_MAX + 1 280-283
