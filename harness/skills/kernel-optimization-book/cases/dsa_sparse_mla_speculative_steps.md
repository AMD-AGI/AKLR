---
title: "DSA sparse MLA for the steps of speculative decoding, 1–78 tokens a call over their own top-2048 of fp8 rows of 576, 8 or 16 heads: Gluon producers and a merge launch to 16 tokens, FlyDSL with the merge in the launch from 18"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["tokens 1-16 (8 heads, Gluon)", "tokens 6 and 12 (16 heads, Gluon)", "tokens 18-78 (8 and 16 heads, FlyDSL)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over SGLang's tilelang_sparse_fwd, as stored with each kernel, one run per kernel", value: "8 heads: 1.946–2.154 at 1–16 tokens (Gluon); 2.171–2.725 at 20–32 and 1.404–1.455 at 36–48 (FlyDSL)", gpu: MI355X, workload: "fp8 q (tokens, 8, 576) and cache (rows, 576), top-k 2048, bf16 output (tokens, 8, 512); caches of max(65536, 2048 × tokens) rows", date: "2026-12"}
  - {metric: "speedup over SGLang's triton_sparse_mla_fwd, as stored with each kernel, one run per kernel", value: "8 heads: 1.436–1.594 at 6, 12 tokens (Gluon); 1.66–1.828 at 18–30 and 1.258–1.273 at 36–48 (FlyDSL); 16 heads: 1.383–1.5 at 6, 12 (Gluon); 1.522–1.901 at 18–78 (FlyDSL)", gpu: MI355X, workload: "the same operands with 8 or 16 heads", date: "2026-12"}
---

# DSA sparse MLA for the steps of speculative decoding: 1–78 tokens, each over its own top-2048, 8 or 16 heads

SGLang's DSA sparse MLA as speculative decoding calls it (verify, draft extend, draft steps): a few tokens a call,
each a query over its own 2048 slots, run by SGLang on its many-token kernels. The FlyDSL texts are those of
[cases/dsa_sparse_mla_8_heads](dsa_sparse_mla_8_heads.md) and [cases/dsa_sparse_mla_16_heads](dsa_sparse_mla_16_heads.md)
with a few lines changed (ring, MFMAs, key sort, merge explained there); the Gluon texts are of the family of
[cases/dsa_sparse_mla_gluon](dsa_sparse_mla_gluon.md). 1024+ tokens: [cases/dsa_sparse_mla_many_tokens_gluon](dsa_sparse_mla_many_tokens_gluon.md).

| File under `sources/dsa_sparse_mla_speculative_steps/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, 8 heads: one launch, DMA ring into fp8 MFMAs, a token's key splits merged by the last to arrive; 8 splits to 32 tokens, 2 above; 18–48 tokens | 816 |
| `kernel_2.py` | FlyDSL, 16 heads: one launch, each split merges its own output slice after a bounded wait; 8, 4 (to 64 tokens) and 2 splits; 18–78 tokens | 915 |
| `kernel_3/` (entry `kernel.py`) | Gluon, 8 heads: producers of 32–128 keys on fp8 MFMAs writing fp16 records, then a fixed-order merge launch; schedules for 1, 2, 4, 8, 16 tokens; 1–16 tokens | 324 |
| `kernel_4/` (entry `kernel.py`) | Gluon, 16 heads: producers of 64 or 128 keys on the fp8 scaled MFMA with one async copy of the keys, then a merge launch; 6 and 12 tokens | 261 |

## Applies when

- **Op.** As [cases/dsa_sparse_mla_8_heads](dsa_sparse_mla_8_heads.md): q `[tokens, heads, 576]` and cache
  `[rows, 576]` fp8 e4m3, unscaled; slots `[tokens, 2048]` int32, −1 for none; `sm_scale` fp32; output
  `[tokens, heads, 512]` bf16, 0 for a token that reads no row.
- **Baselines** (sglang 0.5.22 and 0.5.23): `tilelang_sparse_fwd` as `DeepseekSparseAttnBackend._forward_tilelang`
  calls it (top-k padded with −1 to 64 a block), or `triton_sparse_mla_fwd` as `forward_extend` calls it with
  `max_topk_length` 2048. Neither was read.
- **Inputs.** Caches of max(65536, 2048 × tokens) rows, `sm_scale` 0.0625, slots distinct, uniform over −1 and the cache.
- **Accuracy.** `bitwise` between runs (the FlyDSL arrival atomics do not reach the output:
  [cases/dsa_sparse_mla_8_heads](dsa_sparse_mla_8_heads.md) § Mechanism), SQNR 20 dB against float32; the stored
  check passed at all 45 sizes. FlyDSL 0.3.2+ and Triton 3.8+ (stored runs' versions not recorded).

## Counter-signals

- **8 heads, 36–48 tokens (weakest: 1.258–1.273 against Triton, 1.404–1.455 against tilelang): try the 4-split
  step.** `kernel_1.py` drops from 8 splits to 2 above 32 tokens (72–96 workgroups where 32 tokens fill 256): 11.9 µs
  at 32 tokens, 20.4 at 36. `kernel_2.py`'s 4-split step (§ Code 1) stored 14.2–15.4 µs at 36–48 with twice the
  heads *(field, E1, E2)*; not tried at 8 heads. No size is under 1.05.
- **16 heads, 36–60 tokens (4 splits): one run behind the path.** It passed the stored check once per size
  *(field, E2)*; no stress run. [cases/dsa_sparse_mla_16_heads](dsa_sparse_mla_16_heads.md) stressed 16, 8, 2 and 1
  splits and reports a 2-split path that was wrong until run.
- **36, 42, 44, 54, 60, 66, 78 tokens (2 or 4 splits): the merge crosses XCDs.** Token t's splits are workgroups
  t, t + tokens, …; ids equal mod 8 share an XCD ([gemm/schedule_and_locality](../gemm/schedule_and_locality.md)
  §2). At 128 tokens they share one; at these counts they do not (computed, not observed), so the merge rests on
  the `SC1` scope bits alone.
- **Gluon sizes, 8.6–11.4 µs for two launches: check the ruler.** A queue-profiling clock reads about 4 µs for an
  empty kernel ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)), as did the earlier tracer the
  stored values were measured on (its settings not stored); the ruler's timer, since it signals only the timed kernels,
  reads about 2.2 µs for a one-workgroup empty kernel, rising with the grid (that page's E9).
- **`sm_scale` is a constexpr in the Gluon texts:** a new scale builds new binaries, inside a graph capture if it
  first appears there (`../gemm/autotune.md` §6). The FlyDSL texts take scale × log2 e as a launch argument.
- **Arms no delivered size takes.** `kernel_4/` is "Scheduled for 8 tokens" but delivered at 6 and 12: its packed
  records, matched merge grid and interleaved producer grid belong to 1, 4, 8, 16 tokens; `run` does not reach its
  bf16-query arm. `kernel_3/` keeps a per-head fallback without MFMA for heads ≠ 8 or a non-buffer-addressable
  cache. The FlyDSL one-split path starts above 128 tokens ([triton/tuning](../triton/tuning.md) §14).
- **Uniform slots:** serving lists overlap between adjacent tokens ([attention/split_kv](../attention/split_kv.md)
  §7); the 2-split key sort buckets by a cache size timed at one value per token count.
- **Not covered:** 16 heads against tilelang, 64 heads, 8 heads at 17, 19 or above 48 tokens, 16 heads above 78.

## Mechanism

The family *(field, E1, E2)*; "splits" is how many ways a token's 2048 keys are split over producers.

| Heads | Tokens | Source | Launches | Splits, grid | Stored speedup (tilelang / Triton) | Stored µs |
|---|---|---|---|---|---|---|
| 8 | 1–16 | `kernel_3/` | 2 | 64 to 16, 144–256 programs | 1.946–2.154 / 1.594, 1.436 at 6, 12 | 8.6–11.1 |
| 16 | 6, 12 | `kernel_4/` | 2 | 32, 16; 192 programs | — / 1.5, 1.383 | 10.1, 11.4 |
| 8 | 18–32 | `kernel_1.py` | 1 | 8; 144–256 workgroups | 2.171–2.725 / 1.66–1.828 | 10.1–11.9 |
| 8 | 36–48 | `kernel_1.py` | 1 | 2; 72–96 workgroups | 1.404–1.455 / 1.258–1.273 | 20.4–20.9 |
| 16 | 18–30 | `kernel_2.py` | 1 | 8; 144–240 workgroups | — / 1.676–1.848 | 10.7–12.4 |
| 16 | 36–60 | `kernel_2.py` | 1 | 4; 144–240 workgroups | — / 1.644–1.901 | 14.2–17.6 |
| 16 | 66–78 | `kernel_2.py` | 1 | 2; 132–156 workgroups | — / 1.522–1.541 | 21.1–22.2 |

**FlyDSL.** `kernel_1.py` is the 8-head page's file with `run` accepting (and ignoring) the replaced kernel's name;
`kernel_2.py` is the 16-head page's with that change and the 4-split step. 8 heads at 18–32 tokens run that page's
32-token configuration (8 consecutive splits, grid 8 × tokens); at 36–48 its 128-token one (2 splits, key sort).
16 heads at 36–60: 512 keys a workgroup, four 32-key chunks a wave; the source's per-split-count switches put 4
with 8 and 16 for key sort and gather cache policy (no sort, no `SC1`), and with 2 for workgroup order (a token's
splits `tokens` apart) and the last chunk (scored whole); the merge is per slice (128 of 512 columns) with the
bounded wait. Cache size, scale and bucket shift are launch arguments; the build is cached per token count.

**`kernel_3/`: Gluon, 8 heads, a producer and a merge** (§ Code 2, 3). A schedule (20 fields) for 1, 2, 4, 8, 16
tokens; another count takes the next larger from 4 up. Every schedule's grid is 256 programs at its own count:

| Schedule | Keys a split | Splits | Output channels a program owns | Warps | Producers at m tokens | Merge programs |
|---|---|---|---|---|---|---|
| 1 | 32 | 64 | 128 | 2 | 256 | 256 |
| 2 | 64 | 32 | 128 | 4 | 256 | 256 |
| 4 (also 3) | 64 | 32 | 256 | 4 | 64 · m | 64 · m |
| 8 (also 5–7) | 64 | 32 | 512 | 4 | 32 · m | 64 · m |
| 16 (also 9–15) | 128 | 16 | 512 | 4 | 16 · m | 32 · m |

A program is a (token, split, shard): it scores its split for all 8 heads over 576 channels and does P·V only for
its shard of the 512 output channels, so at 1 and 2 tokens four programs repeat a split's QK and softmax to put its
P·V on four CUs (only shard 0 stores max and sum). QK: RoPE part on `mfma` fp8 `[16, 16, 32]`, latent part two
`mfma_scaled` `[16, 16, 128]` (e4m3 × e4m3, no scales), one per 256-channel key panel, each its own commit group;
8 heads fill 8 of 16 rows. Keys by `buffer_load_to_shared` (schedules 1, 2, 16 turn a −1 slot into offset `INT_MIN`,
4 and 8 clamp to 0 and mask: [cases/dsa_sparse_mla_gluon](dsa_sparse_mla_gluon.md) §4). P·V: P to fp16 through
LDS, V from the same panels cast to fp16; numerators stored as fp16 records of 520–608 values. Merge: a one-warp
program per (token, head, 16–128 channels), `exp2` weights, one guarded divide (that page's §1).

**`kernel_4/`: Gluon, 16 heads, 6 and 12 tokens** (§ Code 4, 5). 64 or 128 keys a split, 192 four-warp producers
owning all 512 channels, then 384 or 768 one-warp merge programs of 128 channels. QK on `mfma_scaled` `[16, 16, 128]`
(16 heads fill the rows, RoPE padded to 128). Keys by one async copy into an unswizzled view, the swizzle in the
source offsets; a cache of 2³¹ bytes or more, or not 16-aligned, takes 64-bit `gl.load`s. P·V four fp16 `mfma` of
128 channels, V by relaxed loads one panel ahead. Merge with `gl.exp`; a lone non-zero split weighs exactly 1.

**Taken from the call, written in** (read from the sources; no port made or timed). FlyDSL: a build per token
count (splits, grid, switches); heads 8/16, top-k 2048, row widths 576/512 module constants; `sm_scale` and cache
size launch arguments. Gluon: schedule and grid from the token count; top-k `slots.shape[1]` and `sm_scale`
constexprs; 576/512 asserted and literal; cache under 2³¹ − 2 bytes and 16-aligned (`kernel_3/`, else the
fallback) or under 2³¹ and 16-aligned for the async copy (`kernel_4/`).

- **Another token count** needs no change in the FlyDSL texts or `kernel_3/`; `kernel_4/` takes any through
  `_schedule`, but only the 6- and 12-token arms are behind a stored size.
- **A 4-split step for 8 heads** starts from § Code 1 in `kernel_1.py`'s `_config`; check every switch that file
  sets by split count for 4; its merge is the 8-head page's, not the per-slice one (not built).

**Moving to another head count** (read from the sources; not built or timed). What holds only at 8 or 16:
- `kernel_1.py` (`NH = 8`, `producer`): heads on lanes `lane % 16` of a 16-wide MFMA tile, half live: `hok = lr < NH`
  zeroes the other lanes' query words, which load head `lr % NH`. The LDS wave merge packs tiles 2p and 2p + 1 into
  one store by a DPP `row_shr` of `NH` (`0x110 + NH`) at `(lr % NH) * HP + 16 * (lr // NH)`: NH must be half of 16.
  The merge gives a head `THREADS // NH` threads, a thread `DV // TPH` columns.
- `kernel_2.py` (`NH = 16`): head `lr` on lane `lr`, full tile, no mask. The wave merge (`hrow`) writes heads 0–7
  into a wave's slot-0 ring region and 8–15 into slot 1, `HH = 8` heads of `HP` floats a region, two ring slots. A
  split-merge thread takes `DV // S // (THREADS // NH)` columns (`CPL`).
- `kernel_3/` (8 heads): `sparse_paged_mla` takes the MFMA path only at `heads == 8`; otherwise `_vector_partials`
  and `_merge`, which take the count as an argument. In `_panel_partials`, `_panel_pv`, `_panel_qk` (`_decode.py`),
  `HT = 8` is the row count of every q, score and P tile, and query, record and stats offsets write `row * 8` and
  `* 8` as literals.
- `kernel_4/` (16 heads): `cdiv(HEADS, 16)` head blocks a token in the grid (`_produce`); rows `h >= HEADS` masked
  at the query load (`_stage_operands`) and the partial and stats stores. The packed partial pads heads to a
  multiple of 16 (`padded_heads`) in blocks of 16 × 512 values (8192 in `_partial_offset` and `_merge`). The merge
  grid runs over live heads; `_schedule` reads only the token count.

## Code

Port from the files under `sources/dsa_sparse_mla_speculative_steps/`.

### 1. Splits by token count, with the 4-split step (FlyDSL, 16 heads)

`kernel_2.py`, `_config` (line 45); the second value is waves per workgroup. `kernel_1.py`'s goes from 8 splits at
32 tokens straight to 2. Explained in [attention/split_kv](../attention/split_kv.md) §4, §5.

```python
    if n_tokens <= 64:
        return 4, 4
```

### 2. A schedule for every token count from five (Gluon, 8 heads)

`kernel_3/kernel.py`, `_MATRIX_SCHEDULES` (line 45), `_Schedule.grid` (line 41, axes by `grid_axes`), `_key`
(line 47): a count with no schedule takes the next larger from 4 up, 16 past it ([triton/tuning](../triton/tuning.md) §14).

```python
    return min([k for k in _MATRIX_SCHEDULES if k >= max(m, 4)], default=max(_MATRIX_SCHEDULES))
```

### 3. A program multiplies P by V for its own shard of the output only (Gluon, 8 heads)

`kernel_3/kernel.py`, `_panel_pv` (line 57; the `owned_pv` branch, set at 1 and 2 tokens, line 71).

```python
            offsets = record[:, None] * S.part_pitch + shard * S.value_shard + i * S.pv_tile + ds[None, :]
```

### 4. An async copy into an unswizzled view, the swizzle in the source offsets (Gluon, 16 heads)

`kernel_4/kernel.py`, `_stage_operands` (line 43; async branch line 71): buffers allocated unswizzled, read through
the MFMA's swizzled layouts; the offsets carry its XOR ([triton/gluon/memory](../triton/gluon/memory.md) §9).

```python
        phase = (i & 7)[:, None] * 16
        latent_offset = gl.max_contiguous(gl.multiple_of(base[:, None] + (kd[None, :] ^ phase), [1, 16]), [1, 16])
```

### 5. The merge, with a split that stands alone weighed exactly 1 (Gluon, 16 heads)

`kernel_4/kernel.py`, `_merge` (line 171; from line 195) ([triton/attention](../triton/attention.md) §2).

```python
    only_one = gl.sum((denom > 0).to(gl.int32), 0) == 1
    weight = gl.where(only_one, (denom > 0).to(gl.float32), weight)
```

## Result

Per size in E1, E2; ranges in § Mechanism. The same text stored nearly the same time against either baseline (8 heads, FlyDSL: 10.6 and 10.7 µs at 24 tokens, 20.8 and 20.9 at 48; Gluon: 9.06 and 9.04 at 6,
10.6 and 10.5 at 12), so the higher ratios against tilelang's kernel are that baseline's time. The 2.725 at 28
tokens stands above its neighbours with a kernel time between theirs.

Not timed: FlyDSL against Gluon at one size, a 4-split step at 8 heads, serving slot lists, the 4-split path under
stress, SGLang's one-query-token kernel on these calls.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later and FlyDSL 0.3.2 or later (the versions were not recorded), N=1, the speedup over SGLang's `tilelang_sparse_fwd` and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] 8 heads, caches of max(65536, 2048 × tokens) rows, `sm_scale` 0.0625; tokens: speedup (µs). The Gluon kernel: 1: 2.093 (8.6); 2: 2.102 (8.73); 3: 2.107 (8.7); 4: 2.154 (8.61); 5: 2.096 (8.95); 6: 2.097 (9.06); 7: 2.035 (9.32); 8: 2.063 (9.36); 9: 1.978 (10.3); 10: 1.992 (10.4); 11: 1.984 (10.5); 12: 1.99 (10.6); 13: 1.96 (10.8); 14: 1.973 (10.8); 15: 1.946 (11.1); 16: 1.967 (10.9). The FlyDSL kernel: 20: 2.315 (10.2); 24: 2.272 (10.6); 28: 2.725 (11.2); 32: 2.171 (11.9); 36: 1.404 (20.4); 40: 1.411 (20.5); 44: 1.432 (20.7); 48: 1.455 (20.8); the accuracy check stored with every size reads passed (DSA sparse MLA, a query per token over its own top-k, key dim 576, top-k 2048)
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later and FlyDSL 0.3.2 or later (the versions were not recorded), N=1, the speedup over SGLang's `triton_sparse_mla_fwd` and the kernel time stored with each of the four kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] the same inputs; tokens: speedup (µs). 8 heads, the Gluon kernel: 6: 1.562 (9.36); 12: 1.417 (10.9); the FlyDSL kernel: 18: 1.883 (10.0); 24: 1.816 (10.6); 30: 1.697 (11.5); 36: 1.28 (20.5); 42: 1.267 (20.7); 48: 1.286 (20.9). 16 heads, the Gluon kernel: 6: 1.5 (10.1); 12: 1.383 (11.4); the FlyDSL kernel: 18: 1.848 (10.7); 24: 1.768 (11.5); 30: 1.676 (12.4); 36: 1.901 (14.2); 42: 1.883 (14.6); 48: 1.809 (15.4); 54: 1.732 (16.3); 60: 1.644 (17.6); 66: 1.532 (21.1); 72: 1.541 (21.5); 78: 1.522 (22.2); the accuracy check stored with every size reads passed (DSA sparse MLA, a query per token over its own top-k, key dim 576, top-k 2048)
