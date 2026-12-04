---
title: "DSA sparse MLA in Gluon with a query per token of a sequence, 1024–32768 tokens over 2048 gathered fp8 cache rows of 576 values, 8, 16 or 64 heads — one program per token (per pair of tokens at 8 heads up to 4096), no key split, no merge launch; at 8 and 16 heads only the live key tiles run, through one LDS tile refilled by async copies under P·V"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["tokens 1024-2048 (64 heads)", "tokens 3072-4096 (8 and 16 heads)", "tokens 5120-32768 (8 and 16 heads)"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over SGLang's triton_sparse_mla_fwd, as stored with each kernel, one run per kernel", value: "64 heads: 2.908, 2.877 at 1024, 2048 tokens; 16 heads: 1.71 at 3072, 1.551 at 4096, 1.64–1.333 at 5120–16384; 8 heads: 1.857, 1.757 at 3072, 4096, 1.625–1.344 at 5120–16384", gpu: MI355X, workload: "fp8 q (tokens, heads, 576) and cache (1835008 rows, 576), top-k 2048 of one new sequence (token i names min(i + 1, 2048) slots), bf16 output (tokens, heads, 512)", date: "2026-12"}
  - {metric: "speedup over SGLang's tilelang_sparse_fwd, as stored with the kernel, one run", value: "16 heads: 8.83, 5.376, 4.161, 3.762 at 1024, 2048, 3072, 4096 tokens; 3.509–2.928 at 5120–16384; 2.962–2.753 at 17408–32768", gpu: MI355X, workload: "the same operands, 32 token counts from 1024 to 32768 in steps of 1024", date: "2026-12"}
---

# DSA sparse MLA in Gluon with a query per token of a sequence: 1024–32768 tokens, 8, 16 or 64 heads

Seven Gluon kernels for the sparse MLA of SGLang's DSA backend when every token of a call is a query (by the
docstrings GLM-5.2 at 64 heads per rank, 16 at TP4, 8 at TP8). One query token per sequence, up to 256 a call, is on
[cases/dsa_sparse_mla_gluon](dsa_sparse_mla_gluon.md), [cases/dsa_sparse_mla_8_heads](dsa_sparse_mla_8_heads.md) and
[cases/dsa_sparse_mla_16_heads](dsa_sparse_mla_16_heads.md), which split a token's keys over workgroups and merge;
speculative steps on [cases/dsa_sparse_mla_speculative_steps](dsa_sparse_mla_speculative_steps.md). Here the tokens
outnumber the CUs and every kernel keeps a token's keys in one program.

| File under `sources/dsa_sparse_mla_many_tokens_gluon/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Gluon, 16 heads, key dim 576, top-k 2048: one program per token, 64-key tiles, a prefix of full tiles by async copy into two LDS panels refilled between the P·V calls, tiles with holes masked, bf16 P; delivered at 5120–16384 tokens (6 sizes) and, with `run` taking one more argument, at 1024–32768 tokens (32 sizes) against another baseline | 354 |
| `kernel_2/` (2 files, entry `kernel.py`) | Gluon, 16 heads, key dim 576, top-k 2048: one program per token, 128-key tiles walked by a bit map, an anchor that moves only on a wave ballot, P as fp16 plus an fp8 residual, each LDS part refilled after its V read; delivered at 3072 tokens | 750 |
| `kernel_3/` (2 files, entry `kernel.py`) | Gluon, 64 heads, key dim 576, top-k 2048: one program per token holding all 64 heads, QK on the fp8 scaled MFMA `[32, 32, 64]`, all 32 tiles of 64 keys, fp16 P, warp-pipeline stages; delivered at 1024 and 2048 tokens | 598 |
| `kernel_4/` (2 files, entry `kernel.py`) | Gluon, 8 heads, key dim 576, top-k 2048: two launches, the slot lists of two tokens merged into events, then one program per pair with both tokens' heads as the 16 MFMA rows, fp16 P; delivered at 3072 and 4096 tokens | 755 |
| `kernel_5.py` | Gluon, 8 heads, key dim 576, top-k 2048: one program per token, the 16 MFMA rows as two banks of 8 (two halves of q for QK, bf16 P and its residual for P·V), live 64-key tiles by a bit map, rescale on a ballot; delivered at 5120–16384 tokens (6 sizes) | 437 |

## Applies when

- **Op.** The attention of [cases/dsa_sparse_mla_gluon](dsa_sparse_mla_gluon.md): each head of each token attends the
  cache rows its 2048 slots name (−1: none) with scores q · row × `sm_scale`; the output is the softmax-weighted sum of
  the rows' 512 latent values, 0 for a token that reads no row.
- **Operands.** q `[tokens, heads, 576]` and the cache `[rows, 576]` fp8 e4m3, unscaled (512 latent, then 64 RoPE);
  slots `[tokens, 2048]` int32; `sm_scale` fp32; output `[tokens, heads, 512]` bf16.
- **Baseline.** SGLang's `triton_sparse_mla_fwd` as `DeepseekSparseAttnBackend.forward_extend` calls it (sglang 0.5.22
  and 0.5.23); for one kernel, `tilelang_sparse_fwd` as `_forward_tilelang` calls it. Neither was read for this page.
- **Stored inputs.** A cache of 1,835,008 rows (1,056,964,608 bytes), `sm_scale` 0.0625, the slots of one new
  sequence: token i names its i + 1 positions in order while they are at most 2048, else 2048 of them in random order.
- **Accuracy** `bitwise` (no atomics), SQNR 20 dB against float32; passed at all 50 sizes. Triton 3.8 or later.

## Counter-signals

- **No size is under 1.05; the lowest are at the most tokens: 16384 tokens 1.333 (16 heads) and 1.344 (8), 12288
  1.375 and 1.39; against tilelang 2.753 at 32768.** The ratio falls from 1.64 to 1.333 over 5120–16384 tokens at 16
  heads, 1.625 to 1.344 at 8 *(field, E1, E2)*.
- **16 heads at 3072 and 4096 tokens: the delivered kernels stored more time than `kernel_1.py`'s text.** `kernel_2/` stored 214 µs at 3072 and its
  sibling 317 µs at 4096; the text of `kernel_1.py`, delivered there against tilelang, stored 196 and 288 µs *(field,
  E1, E2)*: one run each, not timed against each other.
- **Serving inputs are untested.** The stored sequence gives the first 2048 tokens short lists in slot order (empty
  tiles skipped, full tiles unmasked) and later tokens full lists in random order. Not timed: tokens appended to a
  cached prefix, several sequences a call, lists in a serving indexer's order ([attention/split_kv](../attention/split_kv.md) §7).
- **8 heads, `kernel_4/`: the pair shares a slot only at the same column or one apart** (§ Code 5). Two full lists in
  different orders share nothing by that test even when they hold nearly the same rows: up to 4096 events, each
  scored for both tokens and masked for one. Event counts of the stored sizes were not counted.
- **64 heads, `kernel_3/`: all 32 key tiles run for every token**, no live-tile map; at 1024 tokens of a new sequence
  most tiles are empty. To try: a skip (not built or timed).
- **Arms the delivered sizes do not take are not evidence** ([triton/tuning](../triton/tuning.md) §14): `kernel_1.py`'s
  repacked cache (`PACK_N`, set to 0: "repacking a serving pool (millions of rows) per call costs more than the
  attention"); `kernel_2/`'s arms at 1024, 2048, 4096 (delivered at 3072); `kernel_3/`'s split-and-merge for ≤ 16
  tokens; `kernel_4/`'s unpaired path below 2048 tokens and its event scratch in the output for caches ≤ 16384 rows;
  `kernel_5.py`'s 16-bit slot copies under 65536 rows; docstring ranges ("1024-4192 tokens", "4193-16384 tokens").
- **Wave priority and reverse token order are untimed.** Four texts set `s_setprio` around loads and softmax, the fifth
  gives its pipeline stages priorities; four give program p token `tokens − 1 − p` so the longest lists start first.
  On a FlyDSL fp8 MLA, level-1 windows were within 0.6% of level 0 ([attention/schedule_sync](../attention/schedule_sync.md) §5).
- **Cache past 2³¹ − 2 bytes: only `kernel_3/` falls back to 64-bit `gl.load`**; the others read through 32-bit buffer
  offsets ([cases/dsa_sparse_mla_gluon](dsa_sparse_mla_gluon.md) §5). `kernel_3/` and `kernel_5.py` bound it at 2³¹,
  the same caches for 576-byte rows at a stride of 576 (computed).

## Mechanism

The family, with the speedup and time stored with each kernel *(field, E1, E2)*:

| Heads | Tokens | Against | Source | Launches | Stored speedup | Stored time, µs |
|---|---|---|---|---|---|---|
| 64 | 1024, 2048 | `triton_sparse_mla_fwd` | `kernel_3/` | 1 | 2.908, 2.877 | 189.0, 386.0 |
| 16 | 3072 | `triton_sparse_mla_fwd` | `kernel_2/` | 1 | 1.71 | 214.0 |
| 16 | 4096 | `triton_sparse_mla_fwd` | a sibling of `kernel_2/`, not carried | 1 | 1.551 | 317.0 |
| 16 | 5120–16384 (6 sizes) | `triton_sparse_mla_fwd` | `kernel_1.py` | 1 | 1.64 to 1.333 | 373.0 to 1410.0 |
| 16 | 1024 to 32768 by 1024 | `tilelang_sparse_fwd` | the text of `kernel_1.py` | 1 | 8.83, 5.376, 4.161, 3.762 at 1024–4096; 3.509–2.928 at 5120–16384; 2.962–2.753 above | 36.2, 103.0, 196.0, 288.0; 380.0–1420.0; 1490.0–3010.0 |
| 8 | 3072, 4096 | `triton_sparse_mla_fwd` | `kernel_4/` | 2 | 1.857, 1.757 | 191.0, 271.0 |
| 8 | 5120–16384 (6 sizes) | `triton_sparse_mla_fwd` | `kernel_5.py` | 1 | 1.625 to 1.344 | 366.0 to 1340.0 |

**Against the few-token kernels.** One four-warp program per token (per 64-head block in `kernel_3/`; per pair, two
warps, after a merge launch in `kernel_4/`): 1024 to 32768 programs, no key split, no merge, the softmax state in
registers and the output stored once. The slot list is scanned whole first into bit maps of the key tiles
(`kernel_3/` aside): a tile with no slot is skipped (most tiles of a new sequence's first 2048 tokens), a tile with
no hole runs unmasked. One 64- or 128-row tile in LDS, refilled part by part while its own P·V runs. q is converted
to bf16 on load at 8 and 16 heads, used as fp8 at 64.

- **`kernel_1.py`, 16 heads** (§ Code 1, 2). Two `reduce_or` maps (live, holed) and scalar bit scans give the first
  live tile, the end of the full prefix and the last. q resident as bf16 A operands. A full tile's 512 latent values
  sit in two 256-column LDS panels, each its own `buffer_load_to_shared` commit group; QK is five bf16 `[16, 16, 32]`
  calls on keys upcast in registers ([triton/gluon/mfma](../triton/gluon/mfma.md) §2.3); the rescale is unbranched,
  the denominator 16 partial sums a head ([triton/attention](../triton/attention.md) §12); P·V eight `mfma` calls on
  bf16 P. The next tile's copy into a panel is issued at `s_setprio 1` once that panel's V is in registers; plain
  `.load`s, no barrier: the compiler orders them ([triton/gluon/memory](../triton/gluon/memory.md) §11). Tiles with
  holes: masked loads, no async copy. Output via a `[16, 512]` LDS exchange, `.cs` store (§15). `num_warps=4`,
  `waves_per_eu=3`, `enable_fp_fusion=False`; q with `.cg` from an 8 MiB cache.
- **`kernel_2/`, 16 heads at 3072** (§ Code 3, 4). All-valid tokens run 16 unmasked 128-key tiles; others walk a
  16-bit map (`v_ffbl_b32`, `bits & bits − 1`: [triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6.8), masking the
  first, last and holed tiles. A −1 slot is the offset `INT_MIN` ([cases/dsa_sparse_mla_gluon](dsa_sparse_mla_gluon.md)
  §4). The anchor moves only when a score passes it by 0.5 (a ballot per wave, four bytes of LDS); P may exceed 1
  until then. P is `fp16(P)` plus `e4m3((P − high) · 2¹⁹)` added by `mfma_scaled` with scale code 108
  ([triton/gluon/mfma](../triton/gluon/mfma.md) §2.2). Each LDS part is refilled after its V read and a `gl.barrier()`
  (relaxed reads; [triton/gluon/memory](../triton/gluon/memory.md) §11, §12). Tokens from the end, in blocks of 128
  programs with ids equal mod 8 on 16 consecutive tokens, one XCD (§14; the source states no reason).
- **`kernel_3/`, 64 heads, fp8 q** (§ Code 7; `_prefill_wide` above 16 tokens). QK on `mfma_scaled` `[32, 32, 64]`,
  e4m3 × e4m3 unscaled, warps `[2, 2]`; 64-row tiles by masked `buffer_load` and `.store`, next slots loaded under QK;
  the anchor moves past 4.0 or from −inf; P·V two fp16 `[32, 32, 16]` calls; `gl.amd.warp_pipeline_stage` marks
  `gather`, `qk`, `softmax`, `pv` at priorities 0, 3, 0, 1; `.wt` store; tokens in order.
- **`kernel_4/`, 8 heads at 3072, 4096, two tokens a program** (§ Code 5). Launch one writes each pair's events (a
  slot and two membership bits, packed by `gl.associative_scan`) and two 64-bit event-tile maps into two
  `torch.empty` tensors per call. Launch two puts both tokens' 8 heads on the 16 MFMA rows and walks the events 64 at
  a time, a score valid by its event's bit; P·V four fp16 calls with the rescale folded in. `num_warps=2`,
  `waves_per_eu=2`, `amdgpu-agpr-alloc` 0 ([triton/tuning](../triton/tuning.md) §8, §9).
- **`kernel_5.py`, 8 heads at 5120–16384** (§ Code 6). The spare 8 MFMA rows carry the other half of q for QK (banks
  summed and written back to both) and bf16(P − bf16(P)) for P·V, the bf16 residual of
  [triton/gluon/mfma](../triton/gluon/mfma.md) §8 in rows h and h + 8; softmax once after a trivial layout change;
  rescale on a `v_cmp_neq_f32 1.0` ballot. A host table sets cache modifiers, priorities and where V is upcast,
  switching at 8192 and 12288 tokens ([triton/tuning](../triton/tuning.md) §14).

**Porting** (read from the sources; no port was made or timed). Shape constants: `kernel_1.py` asserts 16 heads,
top-k 2048 (32 tiles of 64), row 576, cache under 2³¹ − 2; `kernel_2/` the same by `static_assert`, 16 tiles of 128;
`kernel_3/` takes heads and top-k as constexprs (blocks of 64 heads, the last masked) and asserts 512; `kernel_4/`
pairs 8 heads from 2048 tokens (else blocks of 8), top-k at most 2048; `kernel_5.py` asserts 8 heads, 2048, 576.

- **Another head count**: `kernel_3/` and `kernel_4/`'s unpaired path (no stored size runs it) take it from the call;
  at 8 heads the designs are banks (`kernel_5.py`) or pairs (`kernel_4/`).
- **Another top-k**: the maps are one bit per tile and the scans load 2048 slots; `kernel_4/`'s 64-bit maps hold two
  lists of 2048.
- **Another row width** changes the panel splits (256 + 256, four of 128), the RoPE offset 512 and, in `kernel_2/`, the
  output staged in the key tile's bytes.

## Code

Port from the whole sources.

### 1. The slot scan: two tile maps and three bounds from scalar bit scans (16 heads, 5120–16384 tokens)

`kernel_1.py` `_tile_bounds` (line 22: `v_readfirstlane_b32`, `s_ff1_i32_b32`, `s_flbit_i32_b32` on the two maps give
the first live tile, the end of the full prefix, one past the last) and the scan at line 76
([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6.8).

```python
    bitmap = gl.reduce_or(gl.where(scan_ids >= 0, tile_bit, 0), 0)
    incomplete = gl.reduce_or(gl.where(scan_ids < 0, tile_bit, 0), 0)
    first, prefix_end, last = _tile_bounds(bitmap, incomplete, scan_tiles)
```

### 2. P·V with the next tile's copies issued between its calls (16 heads, 5120–16384 tokens)

`kernel_1.py` line 244: on the prefix (`phase == 0`) panel 0's copy goes out before the third P·V call and panel 1's
before the fifth; a tile with a hole runs the same calls with no copy ([triton/gluon/memory](../triton/gluon/memory.md) §12).

```python
                if phase == 0:
                    if tile + 1 < end:
                        _stage_offsets(KV, kv0_shared, next_offsets, copy_d, PRIORITY=1)
                accumulator2 = gl.amd.cdna4.mfma(p, raw_value2.to(gl.bfloat16), accumulator2)
```

### 3. Does any score pass the anchor: flags, a ballot per wave, four bytes of LDS (16 heads, 3072 tokens)

`kernel_2/kernel.py` `_any_exceeds` (line 78; `guard_mode` 1 at 3072): flags OR-reduced in registers, a
`v_cmp_ne_u32` ballot per wave, the four waves' bytes read as one word ([attention/softmax](../attention/softmax.md)
§6.3, [triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6.1).

```python
        flags = (score - anchor[:, None] > 0.5).to(gl.int32)
        local = gl.reduce(gl.reshape(flags, (16, 2, 4, 4, 4)), 4, _bitwise_or)
```

### 4. P as fp16 and an fp8 residual, each part refilled after its V read (16 heads, 3072 tokens)

`kernel_2/kernel.py` line 216 (the split) and the P·V loop at line 251: per 128 channels an fp16 call adds
`high · V`, an `mfma_scaled` with code `108` (2⁻¹⁹) adds `low · V` on raw fp8 V. Not this: the refill without the
barrier: the reads are relaxed, so nothing else keeps a copy from overwriting rows another wave has not read
([triton/gluon/memory](../triton/gluon/memory.md) §11).

```python
    probability_low = ((probability - probability_high.to(gl.float32)) * 524288.0).to(gl.float8e4nv)
            if refill or rows != 3072:
                gl.barrier()
```

### 5. Two tokens' slot lists as one event list (8 heads, 3072 and 4096 tokens)

`kernel_4/kernel.py` line 46: an event is a slot with a membership mask above bit `INDEX_BITS` (1 first token, 2
second, 3 both). Not this: the test taken for a set intersection: it matches a row held at the same column, or that
the first holds one column after the second (§ Counter-signals).

```python
    same_position = (left >= 0) & (left == right)
    shifted_left = (left >= 0) & (left == previous_right) & ~same_position & (previous_left != previous_right)
    shifted_right = (right >= 0) & (right == next_left) & ~same_position & (next_left != next_right)
    common = same_position | shifted_left
```

### 6. Eight heads on sixteen rows: two halves of q for QK, two parts of P for P·V (8 heads, 5120–16384 tokens)

`kernel_5.py` `_sum_head_banks` (line 143), `_qk_scores` (line 152; rows 0–7 of `resident_queries[fragment]` the
first half of the heads' channels, rows 8–15 the second), the P banks at line 235
([triton/gluon/mfma](../triton/gluon/mfma.md) §8).

```python
    p_high = probability.to(gl.bfloat16)
    p_low = (probability - p_high.to(gl.float32)).to(gl.bfloat16)
    probability_banks = gl.join(p_high, p_low).permute((2, 0, 1)).reshape([16, 64])
```

### 7. An anchor that moves only past a 4.0 margin, voted through four bytes of LDS (64 heads)

`kernel_3/kernel.py` `_wide_softmax` (line 278): a ballot per wave and a packed four-byte vote; only then the row max
crosses LDS and the denominator is corrected ([attention/softmax](../attention/softmax.md) §6.3).

```python
        (wave_anchor[:, None] == -float("inf")) | (maximum > wave_anchor[:, None] + 4.0), (2, BH // 2, 2)
```

## Result

Stored with each kernel, one run per kernel *(field, E1, E2)*: the table of § Mechanism. Against
`triton_sparse_mla_fwd` 1.333 to 2.908, lowest at the most tokens; against `tilelang_sparse_fwd` 2.753 to 8.83. At
the six sizes the text has against both baselines, its time stored against tilelang is 0.7% to 1.9% higher at four
sizes, equal at 12288 and 0.2% lower at 10240 (computed). Per token the text's stored time rises from 35 ns at 1024 tokens to 70 ns at
4096, 80 ns at 8192 and 86 to 92 ns from 16384 on (estimated: stored time over tokens), as the share of tokens with a full list grows. No size attributes a ratio to
one mechanism.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over SGLang's `triton_sparse_mla_fwd` and the kernel time stored with each of the six kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] cache of 1835008 rows, `sm_scale` 0.0625, slots of one new sequence; tokens: speedup (µs). 64 heads: 1024: 2.908 (189.0); 2048: 2.877 (386.0). 16 heads, the kernel for 3072 tokens: 1.71 (214.0); the kernel for 4096 tokens: 1.551 (317.0); the kernel for 5120–16384 tokens: 5120: 1.64 (373.0); 6144: 1.554 (465.0); 8192: 1.47 (649.0); 10240: 1.413 (841.0); 12288: 1.375 (1030.0); 16384: 1.333 (1410.0). 8 heads, the pair kernel: 3072: 1.857 (191.0); 4096: 1.757 (271.0); the kernel for 5120–16384 tokens: 5120: 1.625 (366.0); 6144: 1.553 (453.0); 8192: 1.465 (632.0); 10240: 1.425 (807.0); 12288: 1.39 (985.0); 16384: 1.344 (1340.0); the accuracy check stored with every size reads passed (DSA sparse MLA, a query per token, key dim 576, top-k 2048)
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over SGLang's `tilelang_sparse_fwd` and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] 16 heads, the same inputs; tokens: speedup (µs): 1024: 8.83 (36.2); 2048: 5.376 (103.0); 3072: 4.161 (196.0); 4096: 3.762 (288.0); 5120: 3.509 (380.0); 6144: 3.377 (472.0); 7168: 3.282 (564.0); 8192: 3.202 (658.0); 9216: 3.175 (747.0); 10240: 3.134 (839.0); 11264: 3.076 (935.0); 12288: 3.057 (1030.0); 13312: 3.021 (1120.0); 14336: 2.989 (1220.0); 15360: 2.939 (1330.0); 16384: 2.928 (1420.0); 17408: 2.962 (1490.0); 18432: 2.937 (1600.0); 19456: 2.917 (1690.0); 20480: 2.904 (1790.0); 21504: 2.888 (1880.0); 22528: 2.89 (1970.0); 23552: 2.876 (2070.0); 24576: 2.862 (2170.0); 25600: 2.865 (2260.0); 26624: 2.851 (2360.0); 27648: 2.844 (2460.0); 28672: 2.784 (2610.0); 29696: 2.785 (2690.0); 30720: 2.843 (2800.0); 31744: 2.783 (2880.0); 32768: 2.753 (3010.0); the accuracy check stored with every size reads passed (DSA sparse MLA, a query per token, 16 heads, key dim 576, top-k 2048)
