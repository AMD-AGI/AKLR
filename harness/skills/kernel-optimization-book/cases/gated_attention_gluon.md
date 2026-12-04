---
title: "Qwen3.5 gated attention in Gluon, one query token per sequence, and Qwen3-Next's: 8 or 4 query heads on 1 fp8 KV head of dim 256, a paged KV cache the op writes, output in bf16 or fp8 groups of 128 — a one-wave prologue, split-KV partials scheduled on the device by each row's live length, a merge that gates; three or four launches at 1-256 rows"
kind: case
ops: [attention, norm]
dtypes: [bf16, fp8, fp32]
regimes: ["one query token per sequence", "rows 1-256", "1-131072 keys per row", split-kv, gqa]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over the baseline's six calls, as stored with each kernel, one run per kernel", value: "1.116–2.128 over 31 sizes (1–256 rows, 4096–131072 keys a row)", gpu: MI355X, workload: "Qwen3.5, fp8 group-quantized output: one query token per row, 8 query heads on 1 fp8 KV head of dim 256, 14 row counts from 1 to 256", date: "2026-12"}
  - {metric: "speedup over the baseline's five calls, as stored with each kernel, one run per kernel", value: "1.239–2.522 over 17 sizes", gpu: MI355X, workload: "Qwen3.5, bf16 output: the same shape and row counts", date: "2026-12"}
  - {metric: "speedup over the baseline's chain of calls, as stored with each kernel, one run per kernel", value: "1.234–3.762 over 29 sizes (1–128 rows, maximum context 8192–131072)", gpu: MI355X, workload: "Qwen3-Next, fp8 group-quantized output: 4 query heads on 1 fp8 KV head of dim 256, one row at the maximum context and the others at 4096 keys on average", date: "2026-12"}
---

# Qwen3.5 and Qwen3-Next gated attention in Gluon: one query token per sequence over a paged fp8 KV cache the op writes

57 kernels: Qwen3.5 at 14 row counts, fp8 or bf16 output (14 each); Qwen3-Next fp8 at 1–128 rows for four contexts
(29). Prologue, split-KV partials, merge that gates (Qwen3-Next's also quantizes; Qwen3.5 fp8 adds a fourth launch).
Techniques (measured on nine earlier kernels, § Earlier kernels):
[triton/attention](../triton/attention.md) §2, §6, §7, §10, §12,
[triton/attention/gated_attention_launches](../triton/attention/gated_attention_launches.md); the library:
[triton/kernels/kernel_library](../triton/kernels/kernel_library.md); many query tokens:
[cases/gated_attention_many_tokens_gluon](gated_attention_many_tokens_gluon.md).

| File under `sources/gated_attention_gluon/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (3 files, entry `kernel.py`) | Gluon with a plain-Triton quantization launch, Qwen3.5 (8 query heads), fp8 output: splits of 16 to 256 keys scheduled by the row's live length, a merge of the live records; delivered for 1 row | 843 |
| `kernel_2/` (3 files, entry `kernel.py`) | Gluon with a plain-Triton quantization launch, Qwen3.5, fp8 output: per split one span, three tiles with the first peeled, or cyclic tiles on two K buffers, by live length; neutral records; delivered for 16 rows | 830 |
| `kernel_3/` (3 files, entry `kernel.py`) | Gluon with a plain-Triton quantization launch, Qwen3.5, fp8 output: a contiguous chunk per split, K and V alternating in one LDS tile (two above 64 rows); for 32 rows, its attention file also for 96–256 rows | 876 |
| `kernel_4/` (3 files, entry `kernel.py`) | Gluon with a plain-Triton prologue, Qwen3-Next (4 query heads), fp8 output: 128-key tiles, K and V in two copy groups, bf16 P, the merge gates and quantizes; 8 rows at context 131072, its attention file at 14 sizes | 677 |
| `kernel_5/` (3 files, entry `kernel.py`) | Gluon with a plain-Triton prologue, Qwen3-Next, fp8 output: K and V in padded LDS, P as bf16 high part and two residuals, tiles of 16 to 128 keys by live length; delivered for 16 rows at context 8192 | 1,023 |

## Applies when

- **Op.** One token per row. `projected_qkv` holds each query head's 256 query channels then its 256 gate channels,
  then the key, then the value. Q and K are RMS-normalized per head with weight 1 + norm weight and rounded to bf16;
  the first 64 channels of each head take NeoX RoPE, rounded to bf16 (Qwen3.5: interleaved mRoPE over three position
  rows, sections (11, 11, 10); Qwen3-Next: one position a row). K and V go to the row's slot of the e4m3 pools; each
  query head attends the row's slots (q · k × scale), the softmax-weighted V sum is rounded to bf16, times the sigmoid
  of the gate, rounded to bf16; fp8 output per group of 128 at scale max(amax, 1e-10) / 448.
- **Operands.** `projected_qkv` bf16 rows × 4608 or × 2560; int64 positions and slot; e4m3 pools (slots × 1 × 256);
  int32 `kv_indptr`, `kv_indices`. Out: e4m3 values with fp32 scales (rows × 2 · heads), or bf16 rows.
- **Baseline.** Qwen3.5: SGLang's fused QK norm + gate split, Triton mRoPE, fused fp8 KV write at unit scales, aiter's
  `paged_attention_ragged` (one-token pages, 256-key partitions), `fused_sigmoid_mul`, and aiter's 1 × 128 quant: six
  calls, five for bf16. Qwen3-Next: SGLang's Triton RMSNorm, `rotary_embedding`, then the same chain.
- **Sizes.** Qwen3.5: 1, 2, 4, 8, 16, 32, 64, 96, 120, 128, 136, 144, 192, 256 rows, ragged draws. Qwen3-Next: powers of
  two to 128 rows per maximum context (8192, 16384; 65536 to 64; 131072 to 32), one row at the maximum.
- **Accuracy.** `bitwise` (no atomics in any source). Against a float32 reference: fp8 values SQNR 15 dB, scales 12 dB
  (Qwen3.5) or 20 dB (Qwen3-Next), bf16 output 14 dB, slots to a tolerance; passed at all 77 sizes. Triton 3.8 or later; the stored runs' version is not recorded.

## Counter-signals

- **Long rows at many rows are the lowest; none under 1.05.** Qwen3.5 fp8 at 32768 keys a row: 1.116 (120 rows),
  1.183 (136), 1.233 (144), 1.235 (192), 1.288 (96), 1.291 (128); bf16 1.239 (144 rows, 32768 keys). Qwen3-Next: 1.234
  at 128 rows (context 8192), 1.286 at 64 (65536), 1.396 at 128 (16384) *(field, E1, E2, E3)*. The split count follows
  the row count alone: at 64 rows `kernel_4/`'s file has 8 programs walk the 65536-key row, 64 tiles each (estimated).
- **Neighbours on one source disagree, one run each:** 120, 128, 136, 144 rows stored 533.0, 622.0, 496.0, 545.0 µs at
  32768 keys a row.
- **Qwen3.5's fp8 output is a fourth launch** (`_group_fp8_quant`, rows × 16 one-wave programs): fp8 stored 17.1, 17.4,
  17.8 µs at 1, 2, 4 rows against bf16's 12.9, 13.3, 13.6 *(field, E1, E2)*, about a launch on a profiled timer
  (`../pitfalls/profiled_timer_floor.md`; the stored runs' timer is not recorded). Qwen3-Next quantizes in the merge
  (§ Code 6), as the nine earlier Qwen3.5 kernels did; the delivered Qwen3.5 kernels were not built with it.
- **Producer and merge must agree on which records exist.** `kernel_2/`–`kernel_4/` store a neutral record for an empty
  split (§ Code 2); `kernel_1/` stores nothing, `kernel_5/` skips half the splits up to 2048 keys, and the merge
  re-derives the live records from the row's length. Scratch is `torch.empty`: a threshold changed on one side reads
  stale records.
- **A file holds more branches than its size runs** (`kernel_1/` 1–8 rows, `kernel_2/` 16 and up); the sizes between are
  other files: an untaken branch is not evidence ([triton/tuning](../triton/tuning.md) §14).
- **Only unit KV scales were run.** The Qwen3.5 prologues skip the division at scale 1, else `gl.div_rn` and bf16
  rounding; `kernel_4/` divides by the loaded scale.
- **Quantization differs from the reference's expression** (checks passed): `kernel_4/`, `kernel_5/` clamp the scale
  (max(amax / 448, 1e-10)), the reference clamps amax; Qwen3.5 multiplies by `1.0 / 448.0` and uses `tl.div_rn`.
- **`kernel_5/` silently cuts a row at `gl.minimum(length, MAX_CONTEXT)`** (capacity rounded up to 16).
- **Written and not read:** the Qwen3.5 prologues' bf16 K and V, `kernel_4/`'s bf16 K; the Qwen3-Next merges' bf16 row.
- **Not covered:** row counts between the delivered ones; 64 rows at 131072, 128 rows above 16384; Qwen3-Next bf16
  output; another head dim (`kernel_3/`'s fallback, one program per (row, head), is untimed).
- **Qwen3-Next at 256 rows has no kernel** (none built or timed; grids from the source). Start from `kernel_4/`'s
  attention, which derives 2 splits there (256 × 2 four-wave programs, 1024 × 2 merge programs); on 4 splits it stored
  1.396 (112.0 µs) at 128 rows, context 16384 *(field, E3)*. Or `kernel_3/`'s (256 × 16 programs) plus a quantizing
  merge: 1.488 (162.0 µs) at Qwen3.5's 256 rows (8 heads, 4096 keys, four launches) *(field, E1)*. More than 2 splits: the earlier 256-row Qwen3.5 kernel
  took at 4 splits 0.7052 times its 2-split call time *(field, E7)* (`../triton/attention.md` §7). The prologue of
  `kernel_4/`/`kernel_5/` would launch 256 × 10 programs.

## Mechanism

Every prologue is one launch of one-wave programs, one job of a row each. The partials are flash-decoding
([../attention/split_kv.md](../attention/split_kv.md) §5), four waves a program: per split a numerator with (max,
sum), merged in fixed order by the next launch. Lengths, slots, scales and gates are read on the device.

Qwen3.5, speedup (kernel µs) as stored *(field, E1, E2)*, by mean keys a row:

| Rows | Attention file | fp8, 4096 | fp8, 32768 | fp8, 131072 | bf16, 4096 | Partials → merge grid (waves) |
|---|---|---|---|---|---|---|
| 1 | `kernel_1/` | 2.127 (17.1) | 2.029 (19.0) | 2.065 (26.0) | 2.522 (12.9) | `_grouped_dispatch` 1 × 512 → `_merge_live` 1 × 8 × 32 (4) |
| 2 | its own | 2.128 (17.4) | 1.791 (24.7) | 1.505 (45.1) | 2.454 (13.3) | `_attention` 2 × 512 → `_merge` 2 × 8 × 16 (4) |
| 4 | its own | 2.066 (17.8) | 1.949 (30.9) | 1.301 (72.0) | 2.434 (13.6) | `_grouped_dispatch` 4 × 256 → `_merge_live` 4 × 8 × 8 (2) |
| 8 | its own | 1.934 (21.9) | 1.642 (72.5) | | 2.254 (16.2) | `_grouped_dispatch` 8 × 128 → `_merge_live` 8 × 8 × 4 (4) |
| 16 | `kernel_2/` | 1.975 (26.7) | 1.913 (90.0) | | 2.171 (20.0) | `_dispatch` 16 × 32 → `_merge` 16 × 8 × 4 (1) |
| 32 | `kernel_3/` | 1.776 (44.8) | 1.546 (216.0) | | 1.849 (45.8) | `_paged_attention_split` 32 × 16 → `_merge_output_gate` 32 × 8 × 4 (1) |
| 64 | its own | 1.409 (64.5) | 1.401 (211.0) at 16384 | | 1.776 (56.4) | `_dispatch` 64 × 9 → `_merge` 64 × 8 × 2 (1) |
| 96–256 | that of `kernel_3/` | 1.318–1.542 | 1.116–1.462 (256 at 24576) | | 1.375–1.532 | rows × 16 → rows × 8 × 2 (1) |

Qwen3-Next, speedup range over 1–128 rows by maximum context *(field, E3)*: 8192 1.234–3.762, 16384 1.396–3.683,
65536 1.286–2.93, 131072 1.868–2.627; `kernel_4/` stored 2.108 (66.8) at 8 rows, 131072; `kernel_5/` 2.994 (18.3) at 16
rows, 8192. `kernel_4/`'s attention file serves all 13 kernels at 65536 and 131072 and 128 rows at 16384.

- **`kernel_1/` (1 row).** Prologue 18 programs a row (8 query heads, key, value, 8 gate copies), the pool address made
  wave-uniform by `v_readfirstlane_b32`. `_grouped_dispatch`, 512 programs, picks a schedule from the length: up to
  2048 keys splits of 16; to 8192 of 64; to 16384 256 splits of 64 with all 8 heads; to 65536 512 splits of one
  128-key tile; to 131072 of one 256-key tile; longer, cyclic 64-key tiles. One-tile splits skip the rescale, full
  tiles the mask; the ragged tile repeats a valid slot. QK bf16 MFMA up to 16384 keys, fp8 `mfma_scaled` above; P·V
  in fp16; bf16 numerators. `_merge_live` reduces the 72–512 records its schedule wrote.
- **`kernel_2/` (16 rows).** `_fused`, 192 one-wave jobs; channel and RoPE partner in one thread
  (`DistributedLinearLayout`), the fp8 K row packed by DPP and `v_perm_b32`. `_dispatch` 16 × 32: up to 2048 keys one
  64-key span a split; to 6144 three tiles, the first peeled (`FIRST`); longer cyclic tiles, K double-buffered.
  Per-key sums stay in lanes until the split ends.
- **`kernel_3/` (32 rows; attention also for 96–256).** A split is one contiguous chunk (32 splits to 16 rows, 16 at
  32, 8 at 64, 16 above), 64-key tiles, 128 past 16384 keys (8192 from 64 rows), chosen on the device (§ Code 9). Up
  to 64 rows K and V alternate in one LDS tile behind `wait_group(0)` and a barrier; above, one tile each, next copies
  under this tile's math (§ Code 5). Copies write pre-swizzled columns through a linear alias, 32-bit offsets where
  the host proved the pool under 2^32. QK on a 16-row head tile, rows past the heads masked.
- **`kernel_4/` (Qwen3-Next, 8 rows at 131072).** Plain-Triton prologue `_decoupled_heads`, 10 programs a row.
  `_attention_partials`: 256 splits at 1 row, else the power of two ≥ 512 / rows up to 128; 128-key tiles, contiguous
  below 16 rows, cyclic from 16; K and V in two commit groups (§ Code 12), QK waiting for K alone; full tiles unmasked
  (§ Code 1); P and V bf16. `_merge_gate_quantize` reduces, with ≥ 128 splits, a prefix of 32, 64 or 128 records chosen from the length.
- **`kernel_5/` (Qwen3-Next, 16 rows at 8192).** `_split_attention_adaptive`, 16 × 33 programs (`iterative-ilp`), the
  33rd staging the bf16 sigmoid; tiles of 16–128 keys by length, the next tile's slots loaded between the K and V
  copies (§ Code 4); padded LDS layouts; scores cross LDS so one wave owns a head's keys; P as bf16 high part plus two
  residuals (§ Code 3). `_finish_attention` reduces half the records up to 2048 keys, then § Code 6.

**Porting** (read from the files; no port made). Another head count: start from `kernel_3/` (heads from the call, ≤ 16
query heads a KV head on its 16-row tile) or `kernel_4/` (masks rows past the heads); `kernel_1/`, `kernel_2/` assert
8. Another head dim: 256 is in every LDS shape, record offset and swizzle. Another row count: `kernel_3/`, `kernel_4/`
derive splits; `kernel_1/`, `kernel_2/` test literal counts and length thresholds, prologues are a file per count to
96 rows: a new arm, not raced. Also written in: rotary dim 64, the `f % 3` masks, unit KV scales, groups of 128,
`kernel_5/`'s three P components at exactly 4 heads. bf16 output is `run` minus its last launch.

## Code

Excerpts of the files under `sources/gated_attention_gluon/`; pages named as explaining an entry measured on the
earlier kernels.

### 1. One tile of the online softmax, the masks only in the last tile's variant (`kernel_4/attention.py`)

`_attention_tile` (line 16): full tiles run `FULL_TILE=True`, the row's last partial tile the masked variant; no peel,
since the state starts at max −inf ([triton/attention](../triton/attention.md) §2). From line 81:

```python
    next_maximum = gl.maximum(maximum, gl.max(scores, 1))
    correction = gl.exp(maximum - next_maximum)
    if FULL_TILE:
        probabilities = gl.exp(scores - next_maximum[:, None])
```

### 2. Every split stores a record, a split with no keys a neutral one (`kernel_3/attention.py`, 32 rows)

`_single_buffer_attention` (line 114): an empty split runs no tile and stores max −inf, sum 0, zero numerator, which
the merge weighs by 0, so `torch.empty` scratch needs no zeroing ([triton/attention](../triton/attention.md) §2):

```python
    running_max = gl.full((H,), -float('inf'), gl.float32, gl.SliceLayout(1, mma))
    running_sum = gl.full((H,), 0.0, gl.float32, gl.SliceLayout(1, mma))
```

### 3. P as a bf16 high part and its bf16 residuals in the spare rows of the 16-row MFMA (`kernel_5/attention.py`)

`_pack_probabilities` (line 108): high part, residual and (4 heads, `TRIPLE`) a second residual stacked as adjacent
MFMA rows, so 4 heads fill one [16, 16, 32] P·V; `_fold_numerator` adds them ([triton/attention](../triton/attention.md) §10):

```python
    high = probabilities.to(gl.bfloat16)
    residual = (probabilities - high.to(gl.float32)).to(gl.bfloat16)
```

### 4. K and V copied into two LDS tiles in two commit groups, the next tile's slots between them (`kernel_5/attention.py`)

`_loop_attention_mfma` (line 143): K committed, next slots loaded, V committed, `wait_group(1)` lets QK read K with V
in flight. `_cache_stage` (line 59) gives a lane past the row an out-of-range offset (reads 0; a false copy mask would
leave old LDS bytes) ([triton/gluon/memory](../triton/gluon/memory.md) §4). From line 270:

```python
            gl.amd.cdna4.async_copy.commit_group()
            gl.amd.cdna4.async_copy.wait_group(1)
            gl.barrier()
            keys = key_shared.permute((1, 0)).load(q_dot_b).to(gl.bfloat16)
```

### 5. The next tile's K and V copied under this tile's QK and P·V (`kernel_3/attention.py`, above 64 rows)

`_dual_buffer_attention` (line 35; loop at 83): one commit group; wait, read both tiles to registers between two
barriers, issue the next tile's copies, then compute. Not timed against two groups (the earlier 256-row kernel, copies
issued in the tile that used them: one group QK waited for took 1.102–1.108× two *(field, E6)*; `gated_attention_launches` §1).

```python
    for pos in range(begin, end, B):
        gl.amd.cdna4.async_copy.wait_group(0)
        gl.barrier()
```

### 6. The gate and the fp8 quantization of one group of 128 on the merged row (`kernel_5/attention.py`, 16 rows)

`_merge_gate_quant` (line 579; from 638): attention, sigmoid and product each round to bf16 (the reference rounds the
first and last); division by the scale without `gl.div_rn` ([triton/numerics](../triton/numerics.md) §2,
`gated_attention_launches` §2):

```python
    quant_scale = gl.maximum(gl.max(gl.abs(values), 0) / fp8_max, 1.0e-10)
    quantized = gl.clamp(values / quant_scale, -fp8_max, fp8_max)
```

### 7. A head job: RMSNorm in one wave and the RoPE partner by an XOR gather (`kernel_1/prologue.py`, 1 row)

`_norm_rope` (line 20): the head's 256 channels in one wave (four a lane), the NeoX partner of c < 64 is c ^ 32 by
`gl.gather`; the norm rounds to bf16 before RoPE (`gated_attention_launches` §3):

```python
    partner = gl.gather(n, d ^ 32, 0)
```

### 8. The mRoPE axis of a frequency from two constexpr masks (`kernel_3/prologue.py`, 32 rows)

`_rope_tables` (line 114): f reads `positions[1]` when `f % 3 == 1 and f < 33`, `positions[2]` when `f % 3 == 2 and
f < 30`, else `positions[0]`; constexpr masks cut to the sections, positions stay runtime data (line 119):

```python
        height_mask: gl.constexpr = 0x92492492 & ((1 << min(3 * C.sections[1], 32)) - 1)
        width_mask: gl.constexpr = 0x24924924 & ((1 << min(3 * C.sections[2], 32)) - 1)
```

### 9. The schedule taken on the device from the row's live length (`kernel_3/attention.py`)

`_paged_attention_split` (line 198): grid and scratch depend on the batch shape alone; the tile is a branch on the
length read in the program, so a replayed graph with longer rows takes the other arm
([triton/authoring](../triton/authoring.md) §8):

```python
    # max_context is a capacity, not a live length: this branch must remain
    # on the device so captured graphs also handle capacity-growth replay.
    length = gl.load(IP + row + 1) - gl.load(IP + row)
```

### 10. The unit KV scale both launches read, built once per device (`kernel.py`, every kernel)

`_unit_scale` in each `kernel.py`: built in `run` it would be allocated and filled every call
([triton/authoring](../triton/authoring.md) §5).

```python
@functools.cache
def _unit_scale(device):
```

### 11. The host gate of the buffer path on the pools' byte extents (`kernel_5/attention.py`)

Host function (line 714): buffer offsets are 32-bit against a 2^31 − 2-byte descriptor ([triton/gluon/memory](../triton/gluon/memory.md)
§3), so `cache_span_bytes` (the pools' byte extent) selects the 64-bit copy of § Code 4; Qwen3.5 gates element offsets.

```python
    padded_context = 16 * triton.cdiv(max_context, 16)
    wide = cache_span_bytes > 2**31 - 2
```

### 12. Source offsets pre-swizzled for a copy into a linear alias of the LDS tile (`kernel_4/attention.py`)

`_attention_partials` (line 178): a direct-to-LDS copy writes lanes in order, so the global column is XORed with the
consumer's swizzle and copied into a linear alias ([triton/gluon/memory](../triton/gluon/memory.md) §9).

```python
    linear_shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    key_copy_smem = key_smem._reinterpret(layout=linear_shared)
    value_copy_smem = value_smem._reinterpret(layout=linear_shared)
```

## Result

Baseline time over kernel time, stored with each kernel, one run each, ruler not stored ([triton/tuning](../triton/tuning.md)
§1); per size in § Mechanism and E1–E3: Qwen3.5 fp8 1.116–2.128 (31 sizes), bf16 1.239–2.522 (17), Qwen3-Next
1.234–3.762 (29). Not timed: any port; a file at another size; a second run; split counts, tiles, copy groupings against others.

## Earlier kernels

Nine earlier Qwen3.5 fp8 kernels (prologue, partials, a finish that merged, gated and quantized), no longer delivered;
the technique pages measured these. Stored speedups at 4096 keys a row *(field, E4)*:

| Rows | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| Reference run | 2.182 | 1.699 | 1.671 | 1.803 | 1.708 | 1.789 | 1.401 | 1.204 | 1.066 |
| Second run | 2.221 | 1.685 | 1.668 | 1.842 | 1.729 | 1.785 | 1.398 | 1.206 | 1.085 |

27 kernel functions, `num_warps` 1 (9), 2 (1), 4 (17); VGPR 25–192; LDS 0–70 KiB; no spills *(field, E5)*.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 14 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] Qwen3.5 gated attention with one query token per row, fp8 group-quantized output, QKV dim 4608, pools of keys + rows slots; rows: speedup (µs) at the mean keys per row: 1: 2.127 (17.1) at 4096, 2.029 (19.0) at 32768, 2.065 (26.0) at 131072; 2: 2.128 (17.4), 1.791 (24.7), 1.505 (45.1); 4: 2.066 (17.8), 1.949 (30.9), 1.301 (72.0); 8: 1.934 (21.9) at 4096, 1.642 (72.5) at 32768; 16: 1.975 (26.7), 1.913 (90.0); 32: 1.776 (44.8), 1.546 (216.0); 64: 1.409 (64.5) at 4096, 1.401 (211.0) at 16384; 96: 1.456 (82.0) at 4096, 1.288 (475.0) at 32768; 120: 1.346 (82.2), 1.116 (533.0); 128: 1.511 (115.0), 1.291 (622.0); 136: 1.318 (92.6), 1.183 (496.0); 144: 1.477 (94.9), 1.233 (545.0); 192: 1.542 (119.0), 1.235 (886.0); 256: 1.488 (162.0) at 4096, 1.462 (739.0) at 24576; the accuracy check stored with each of the 31 sizes reads passed
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 14 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] Qwen3.5 gated attention with one query token per row, bf16 output, QKV dim 4608; rows: speedup (µs) at 4096 keys per row on average: 1: 2.522 (12.9); 2: 2.454 (13.3); 4: 2.434 (13.6); 8: 2.254 (16.2); 16: 2.171 (20.0); 32: 1.849 (45.8); 64: 1.776 (56.4); 96: 1.472 (76.3); 120: 1.39 (78.1); 128: 1.487 (90.9); 136: 1.375 (88.4); 144: 1.468 (92.5); 192: 1.532 (128.0); 256: 1.513 (160.0); at 32768: 128: 1.35 (660.0); 144: 1.239 (548.0); at 24576: 256: 1.426 (771.0); the accuracy check stored with each of the 17 sizes reads passed
- E3 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 29 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] Qwen3-Next gated attention with one query token per row, fp8 group-quantized output, QKV dim 2560, maximum context + 4096 × (rows − 1) keys in all, the longest row at the maximum context; rows: speedup (µs) at maximum context 8192 / 16384 / 65536 / 131072: 1: 3.571 (14.0) / 3.614 (13.9) / 2.93 (19.1) / 2.627 (25.3); 2: 3.727 (13.6) / 3.683 (13.9) / 2.62 (22.8) / 2.262 (34.0); 4: 3.762 (13.6) / 3.305 (15.5) / 2.675 (26.7) / 2.491 (39.9); 8: 3.358 (15.1) / 3.106 (17.8) / 2.32 (40.1) / 2.108 (66.8); 16: 2.994 (18.3) / 2.771 (23.8) / 2.138 (61.5) / 1.998 (109.0); 32: 2.448 (27.5) / 2.341 (37.5) / 1.941 (109.0) / 1.868 (201.0); 64: 2.167 (40.4) / 1.815 (62.4) / 1.286 (203.0) / no kernel; 128: 1.234 (93.2) / 1.396 (112.0) / no kernel / no kernel; the accuracy check stored with each of the 29 sizes reads passed
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler, speedups as `../triton/tuning.md` §1 defines them] the nine earlier kernels, no longer delivered: Qwen3.5 gated attention with one query token per row (QKV dim 4608, 1 KV head, head dim 256, 4096 keys per row on average), accuracy passed at each: 2.182 at 1 row, 1.699 at 2, 1.671 at 4, 1.803 at 8, 1.708 at 16, 1.789 at 32, 1.401 at 64, 1.204 at 128, 1.066 at 256; in a second run of the ruler 2.221, 1.685, 1.668, 1.842, 1.729, 1.785, 1.398, 1.206 and 1.085
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, every kernel built and run once, each with its own compile cache, on 4 GPUs; the cached assembly and metadata read] the nine earlier kernels, no longer delivered: 27 compiled kernel functions; `num_warps` 1 in 9, 2 in 1, 4 in 17; `waves_per_eu` 2 in 2, 3 in 1; VGPR 25–192, AGPRs in 1 (63); LDS 0–70 KiB; no spills; `v_mfma_f32_16x16x32_bf16` in 7, the fp16 one in 1
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=6 at 256 rows and N=2 at 128 rows, 4 pairs per run in a fixed A/B order, the ruler] the earlier 128- and 256-row kernels, no longer delivered: K and V (with Q) in one commit group waited with `wait_group(0)` before QK against two groups: 256 rows 1.102–1.108 over 6 runs and 24 pairs, accuracy passed in 5 of the 6 runs; 128 rows 138.9–139.2 against 118.7–119.2 µs (run means 1.167–1.169); no same-size A/A, so no mean-difference uncertainty
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=6 counterbalanced rounds per arm in one session (3 forward, 3 reverse), the ruler, paired-log 99% t CI of call time] the earlier 256-row kernel, no longer delivered (Qwen3.5, 8 query heads, 4096 keys per row on average, 2 splits of 128-key tiles, a contiguous chunk each): 4 splits over its own 2, call time 0.7052 (CI 0.704074–0.706232), every timed arm accurate; the tiles per split and the records merged change with the split count
