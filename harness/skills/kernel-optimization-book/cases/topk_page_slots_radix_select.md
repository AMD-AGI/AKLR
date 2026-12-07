---
title: "Top-k of a long row of fp32 scores, written as page-table slots (the top-k step of a sparse-attention indexer): top-512 of 262,208 in two FlyDSL launches, a threshold per 16,384-score chunk then a radix select; top-2048 of 310,080 in HIP, a memset and four launches over 12 + 12 + 8-bit histograms; five of the HIP kernel's 15 sizes store under 1.05"
kind: case
ops: [topk]
dtypes: [fp32]
regimes: ["256 rows, top-512 of 262208, pages of 64 (FlyDSL)", "1-48 rows, top-2048 of 310080, a page table per sequence (HIP)"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
hip: 7.15
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over SGLang's `topk_transform_paged_v2`, as stored with the kernel, one run", value: "1.847, kernel time 45.1 µs", gpu: MI355X, workload: "256 rows of 262208 scores, top-512, page tables of 4097 pages of 64 positions", date: "2026-12"}
  - {metric: "speedup over `fast_topk_transform_fused` of SGLang's `sgl_kernel`, as stored with the kernel, one run", value: "1.048, 1.102, 1.135, 1.114, 1.115, 1.044, 1.022 at 1–7 sequences; 1.039 at 12, 1.004 at 16, 1.112 at 18, 1.138 at 24, 1.064 at 30, 1.137 at 36, 1.143 at 42, 1.249 at 48; kernel time 31.4–65.3 µs", gpu: MI355X, workload: "one row per sequence, 1–48 sequences of 310080 scores, top-2048, a page table of 310075 slots per sequence", date: "2026-12"}
---

# Top-k of a long score row as page-table slots: threshold selects in FlyDSL and in HIP

Two kernels for the step between a sparse-attention indexer's scores and the attention over the rows it picks: per
query row, the k best of a few hundred thousand fp32 scores, written as slots of that row's page table. Neither sorts:
both map a score to an order-preserving 32-bit key, find the k-th key by counting, and write what lies above it.
Scores from [cases/fp8_paged_mqa_logits](fp8_paged_mqa_logits.md); attention over the slots
[cases/dsa_sparse_mla_gluon](dsa_sparse_mla_gluon.md); a short row (16 of 896 in one wave) is another design,
[cases/biased_topk_eager_host_time](biased_topk_eager_host_time.md).

| File under `sources/topk_page_slots_radix_select/` | Kernel |
|---|---|
| `kernel_1.py` | FlyDSL, top-512, 64-position pages: one workgroup per (row, 16,384-score chunk) keeping at most 1024 candidates, then a 512-lane radix select per row; 256 rows of 262,208 scores (533 lines) |
| `kernel_2/` (entry `kernel.hip`) | HIP, top-2048 through a per-sequence page table: a memset and four launches (two 12-bit histograms, a scatter, a refine) above 16,384 scores a row, one launch below; 1–48 rows of 310,080 scores (454 lines) |

## Applies when

- **Op.** Per row, the k highest of its first `length` scores as int32 slots; a row of at most k scores writes its
  positions in order, then −1. Order inside a full row is free (the check sorts it); among scores equal at the k-th
  place the reference keeps the lower positions, which `kernel_1.py`'s lane-order merge was not checked against.
  `bounded`: the HIP kernel places winners by atomics, so a full row's order depends on arrival.
- **Paged form (FlyDSL).** `scores` fp32 (rows, candidates), `seq_lens` int32, `page_tables` int32 (rows, pages), 64
  positions a page: slot = `page_tables[row, p // 64] · 64 + p % 64`; out int32 (rows, 512). The per-row plan and page
  size arguments are not read. Baseline: SGLang's `topk_transform_paged_v2`.
- **Per-sequence form (HIP).** `score` fp32, `lengths` int32, one page table of page size 1 per sequence, int32
  `cu_seqlens_q`: slot = `page_table[sequence of the row, p]`; out int32 (rows, 2048). Baseline:
  `fast_topk_transform_fused` of SGLang's `sgl_kernel`, without ragged row starts. Neither baseline's source was read.
- **Sizes.** FlyDSL 256 rows × 262,208 scores, 4097 pages (top-512 at 1–256 rows and top-1024 at 1–128: no source,
  no time). HIP one row per sequence, 1–7, 12, 16, 18, 24, 30, 36, 42, 48 × 310,080 scores, 310,075 slots.

## Counter-signals

- **HIP: 1, 6, 7, 12, 16 sequences store 1.048, 1.044, 1.022, 1.039, 1.004** *(field, E2)*, one run each, the ruler's
  settings not stored (none under 1). 1.05 needs the kernel
  0.06, 0.20, 0.99, 0.43, 1.95 µs faster (estimated: baseline = speedup × time), each under what one launch reads on
  a profiled timer: about 2.2 µs and more by the grid on the kernel tracer since it signals only the timed kernels,
  about 4 µs on the earlier tracer (`../pitfalls/profiled_timer_floor.md` E9, E10). What to try (none timed):
  - *The ruler first*: kernel and baseline in paired runs at 1, 6, 7, 12, 16 with 5 and 18 beside them and an empty
    kernel for the floor (`../patterns/delivered_kernel_under_bar.md` § Rule out first). The baseline reads 37.9,
    37.4, 37.9, 36.4 µs at 3–6 sequences, falling with one more row: one run's spread, or a step of its own. At 16 the
    kernel takes 44.5 µs, as at 18 (1.112): the baseline moved, not the kernel.
  - *One stream operation less*: run the refine in the scatter launch by a row's last slice to arrive (its own launch
    is a full grid for one working workgroup a row). On attention kernels such a last arrival lost at 8–64 splits a
    row (Triton 1.30× at 16, 3.71× at 64), tied or won at 2, the losses where its merge was a loop of dependent loads
    or put its registers on the producer; a fence cost 0.4 µs at 64 workgroups, 3.5–8.5 at 512
    (`../attention/split_kv.md` §2–3). Here rows have 21–85 slices and the refine reads kept candidates, not a
    partial per slice: open. Or `kernel_1.py`'s two launches (no memset, one read of the scores) rewritten for
    top-2048 and page size 1 (§ Mechanism, Porting).
  - *The first histogram's split*, half the others' (§ Code 5), gives its slices a second trip from 14 sequences.
- **HIP: the time along the sizes** (read from the source and § Result, not timed). 1–12 sequences run 85 slices a
  row (42 for the first histogram), one trip of 8192 scores each. From 6 to 7 the grids pass a multiple of 256 CUs (252
  → 294, 510 → 595 workgroups) and the time steps 34.9 → 37.2 µs; elsewhere to 18 it rises at most 1.2 µs a
  sequence (whether 256 or 512 workgroups are a dispatch round: undetermined, `../gemm/grid_pricing.md` §1). Above 18 the time steps where a trip count changes (a
  coincidence, not a timed cause): 7.6 µs from 24 to 30 (from 27), 6.3 from 36 to 42 (from 40); 3.9, 2.1, 0.9 elsewhere.
- **HIP: a floor of five stream operations** above 16,384 scores a row: scratch allocated per call (165,120 bytes a
  row, 7.6 MiB at 48), a memset of 34,048 bytes a row, four kernels, three reading every live score: 31.4 µs at 1
  sequence. Each sits on the timer's floor ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md));
  the refine has the passes' grid and all but one workgroup a row return at once unless the row overflowed.
- **Both: the stored inputs are the easy ones.** Scores are a permutation (no ties) and lengths drawn from 0 (uniformly
  in FlyDSL's), so slices past the length return at once. HIP: no check of a length against the table's width (past 310,075 reads
  beyond the row); more than 1024 keys on the 24-bit threshold in a workgroup keeps none and marks the row, past
  16,384 a row is rescanned by every refine workgroup. FlyDSL: the tie branch needs more than 512 equal scores in a
  chunk. Ties and all rows at full length: not timed ([pitfalls/degenerate_points](../pitfalls/degenerate_points.md)).
  HIP's one-launch path (≤ 16,384 scores, a 1024-thread workgroup a row, about 144 KiB of LDS) runs at no stored size.
- **FlyDSL: one stored size**, 256 rows, 1.847 *(field, E1)*. Read from the source: the chunk grid is 17 workgroups a row here, so 17–136 workgroups at 1–8 rows, under the 256 CUs; the merge is one workgroup a row.
- **FlyDSL: host and memory per call**: a `@flyc.jit` launcher (graph-replay timing hides its host time,
  [pitfalls/eager_call_host_time](../pitfalls/eager_call_host_time.md)); the chunk count is a `Constexpr`, so a new
  one compiles at first call, which must not fall inside a capture (`../gemm/autotune.md` §6); scratch `torch.empty`
  of about 34 MiB at the stored size; 32-bit byte offsets, rows × candidates × 4 < 2³¹ (2047 rows here, estimated).

## Mechanism

**Keys**: FlyDSL flips the low 31 bits of a negative float (signed order, padding the key of −∞); HIP `~bits` for
negative, `bits | 0x80000000` otherwise. **FlyDSL, two launches** (one `@flyc.jit` launcher, `waves_per_eu` 4):
- **Chunk**, grid (17, 256), 256 lanes. A lane loads 64 scores (vectors past the length point outside the buffer and
  read −∞) and keeps its top two (`v_med3`); the smallest second-largest is a bound 512 scores reach in a full chunk. While more than
  1024 are at or above it, the bound moves up by interpolation on even steps and bisection on odd ones (§ Code 1);
  a count is a compare, ballot and popcount per wave, summed through LDS with one barrier. Compaction places kept
  scores by wave prefix + running count + `mbcnt`, no atomic (ties fill last), then copies keys and page slots out.
- **Merge**, one 512-lane workgroup a row, 2 keys and 2 slots a lane per chunk. Lower bound: the larger of the
  smallest per-lane maximum and the highest threshold of a chunk that kept 512. A radix select histograms
  `(key − lo) >> shift` into 2048 LDS bins and narrows to the bin holding the rank, at most three passes (§ Code 2);
  a scan gives output slots, ties last.

**HIP above 16,384 scores: a memset and four launches** of 256-thread workgroups over (row, slice), each reading the
previous one's per-row record: memset (two 4096-bin histograms, one of 256, four counters); histogram of bits 31–20
(half the slices; flushes only bins from its own threshold up, § Code 4); histogram of bits 19–8 in the threshold
bin; scatter (keys above the 24-bit threshold reserved by one atomic a workgroup and written through the page
table, keys on it kept as candidates, ≤ 1024 a workgroup, 16,384 a row); refine (one workgroup a row: the last 8
bits, one atomic a wave, § Code 3). A histogram's threshold: per-thread sums of 16 bins, a shuffle scan and one LDS
word per wave. A row's sequence is a binary search of `cu_seqlens_q`.

**Porting** (read from the sources; no port made or timed):

| | `kernel_1.py` (FlyDSL) | `kernel_2/` (HIP) |
|---|---|---|
| k | 512, constant; also the merge's lane count and the lanes' top-2 bound | 2048, constant, asserted on the output width |
| Page size | 64 (`PAGE_BITS` 6), argument not read | 1: `table[position]` |
| Split of a row | chunks of 16,384 = 256 lanes × 64 | slices from the row count (§ Code 5) |
| Caps | 1024 candidates a chunk | 1024 ties a workgroup, 16,384 a row |

- **Another k (FlyDSL)**, five unasserted ties: two values a lane over 256 lanes are k; `CAP` (1024) must exceed k
  and is the copy-out width (4 × 256); the merge runs k lanes, stores `tid & (TOPK − 1)` and loads `CAP // MT` keys a
  lane per chunk; its last scan packs `n_gt + (n_eq << 16)` and reads `base >> 16` signed, so chunks × `CAP` < 32,768
  (17 × 1024 here; 17 × 2048 would not fit).
- **Top-1024 meeting all five** (recomputed, not built): `TOPK` 1024, `NT` 512 (chunks of 32,768 scores, 512 pages,
  `CAP` 2048), `MT` 1024 with 4096 bins and still three passes; 9 chunks a row at 262,208, 18 keys a lane, at most
  18,432 ties. The 1024-lane merge needs static block dims (`../flydsl/language/limits.md` § By design).
- **Another page size**: FlyDSL `PAGE_BITS` and the 256 pages a chunk spans; HIP a paged formula at every
  `table[...]`. **Another HIP row length**: digits (12, 12, 8) and caps stay; the split changes, and below 16,385
  scores the one-launch path runs.

## Code

### 1. `kernel_1.py`: a chunk's threshold, from the lanes' top two and a count-driven search

From line 275: `_top2f`, `_block_minmax`, then the search loop at line 282 (`CAP` 1024, `TOPK` 512).

```python
while (cnt_lo > fx.Int32(CAP)) & (lo + fx.Int32(1) < hi):
    # Even steps aim the count at the middle of [TOPK, CAP] by linear interpolation, odd steps bisect.
    bis = (lo >> fx.Int32(1)) + (hi >> fx.Int32(1)) + (lo & hi & fx.Int32(1))
    span = hi.to(fx.Float32) - lo.to(fx.Float32)
    frac = (cnt_lo - fx.Int32((TOPK + CAP) // 2)).to(fx.Float32) / (cnt_lo - cnt_hi).to(fx.Float32)
    ipl = lo + _uni((span * frac).to(fx.Int32))
    mid = ((it & fx.Int32(1)) == fx.Int32(0)).select(ipl, bis)
```

### 2. `kernel_1.py`: the merge's radix select on LDS histograms

From line 417 (`hist` 2048 LDS bins, `HIST_BITS` 11); the range narrows at line 454.

```python
while done == fx.Int32(0):
    span = hi - lo
    shift = fx.max(fx.Int32(32 - HIST_BITS) - fx.ctlz(span - fx.Int32(1)), fx.Int32(0))
    for c in range_constexpr(NCH * (CAP // MT)):
        d = ik[c] - lo
        if _ult(d, span):
            _lds_add(hist, fx.shrui(d, shift))
```

### 3. `kernel_2/kernel.hip`: an output slot per selected lane with one atomic a wave

`wave_slot` (line 70).

```cpp
    const uint64_t m = __ballot(on);
    if (!m) return 0;
    const int lane = threadIdx.x & 63, first = __builtin_ctzll(m);
    unsigned  base = 0;
    if (lane == first) base = atomicAdd(counter, static_cast<unsigned>(__popcll(m)));
    return __shfl(base, first) + static_cast<unsigned>(__popcll(m & ((1ull << lane) - 1)));
```

### 4. `kernel_2/kernel.hip`: the first histogram flushes only the bins that can hold the row's threshold

`hist0_kernel` (line 182): an LDS histogram of bits 31–20 over the slice, then only bins from the block's own
threshold up are added to the row's (line 200).

```cpp
    const unsigned low  = threshold(bins, TOPK, s).x;
    unsigned      *hist = p.state[blockIdx.x].hist0;
    for (int i = threadIdx.x; i < BINS; i += THREADS)
        if (i >= low && s_hist[i]) atomicAdd(&hist[i], s_hist[i]);
```

### 5. `kernel_2/kernel.hip`: the split of a row by row count, and the five stream operations

From line 432 (`BLOCKS` 1024, `TOPK` 2048): 21–85 slices a row, the first histogram half as many, then the memset
(line 437) and four `hipLaunchKernelGGL`s.

```cpp
const int     per_row = std::clamp(BLOCKS / rows, 21, 85);
const int     split   = static_cast<int>(std::clamp<int64_t>((n + TOPK - 1) / TOPK, 1, per_row));
p.per_block           = static_cast<unsigned>((n + split - 1) / split);
const int split0      = std::max(1, split / 2);
```

## Result

FlyDSL, 256 rows: 1.847, 45.1 µs *(field, E1)*. HIP *(field, E2)*, with the grid § Code 5 gives at 310,080 scores
(slices a row × scores a slice; read from the source). A workgroup walks 8192 scores a trip (256 threads × 32). Not
timed: either kernel against the other, the HIP one-launch path, eager calls, any size not in the table.

| Sequences | First histogram | Other launches | Workgroups in each of those | Stored speedup | Kernel, µs |
|---|---|---|---|---|---|
| 1, 2, 3, 4, 5 | 42 × 7383 | 85 × 3648 | 85–425 | 1.048, 1.102, 1.135, 1.114, 1.115 | 31.4, 32.6, 33.4, 33.6, 34.0 |
| 6 | 42 × 7383 | 85 × 3648 | 510 | 1.044 | 34.9 |
| 7 | 42 × 7383 | 85 × 3648 | 595 | 1.022 | 37.2 |
| 12 | 42 × 7383 | 85 × 3648 | 1020 | 1.039 | 40.8 |
| 16 | 32 × 9690 | 64 × 4845 | 1024 | 1.004 | 44.5 |
| 18 | 28 × 11,075 | 56 × 5538 | 1008 | 1.112 | 44.5 |
| 24 | 21 × 14,766 | 42 × 7383 | 1008 | 1.138 | 48.4 |
| 30 | 17 × 18,240 | 34 × 9120 | 1020 | 1.064 | 56.0 |
| 36 | 14 × 22,149 | 28 × 11,075 | 1008 | 1.137 | 58.1 |
| 42 | 12 × 25,840 | 24 × 12,920 | 1008 | 1.143 | 64.4 |
| 48 | 10 × 31,008 | 21 × 14,766 | 1008 | 1.249 | 65.3 |

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] top-512 of 262208 fp32 scores a row with page tables of 4097 pages of 64 positions, 256 rows, scores a permutation and lengths drawn between 0 and 262208, baseline SGLang's `topk_transform_paged_v2`: 1.847, 45.1 µs, the accuracy check stored as passed
- E2 [2026-12, gfx950 (MI355X), HIP 7.15 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] top-2048 of 310080 fp32 scores a row, one row per sequence, a page table of 310075 slots per sequence, scores a permutation and lengths drawn between 0 and 310075, baseline `fast_topk_transform_fused` of SGLang's `sgl_kernel`; sequences: speedup (µs): 1: 1.048 (31.4); 2: 1.102 (32.6); 3: 1.135 (33.4); 4: 1.114 (33.6); 5: 1.115 (34.0); 6: 1.044 (34.9); 7: 1.022 (37.2); 12: 1.039 (40.8); 16: 1.004 (44.5); 18: 1.112 (44.5); 24: 1.138 (48.4); 30: 1.064 (56.0); 36: 1.137 (58.1); 42: 1.143 (64.4); 48: 1.249 (65.3); the accuracy check stored as passed at all 15
