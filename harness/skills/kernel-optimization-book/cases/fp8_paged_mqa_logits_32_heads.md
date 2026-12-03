---
title: "fp8 paged MQA logits (DeepSeek-V4 indexer), 32 heads, page 64 — FlyDSL at batch 24–192: a band sort, then 16-wave workgroups of one band and one request group, a page loaded once a group, relu by a clamped bf16 convert, the head sum on a bf16 MFMA; HIP at batch 2–30: one launch of 8-wave blocks over page columns, three sizes stored under 1.0"
kind: case
ops: [mla, indexer_logits]
dtypes: [fp8]
regimes: ["one query token per sequence", "paged KV", "batch 2-30 (HIP)", "batch 24-192 (FlyDSL)", "requests sharing pool pages"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.4.0
hip: 7.15
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's deepgemm_fp8_paged_mqa_logits, as stored with the FlyDSL kernel, one run", value: "1.501 at batch 24, 2.213–3.286 at 36–60, 3.351–4.532 at 72–108, 3.972–4.637 at 120–192; kernel time 96.9–263.0 µs", gpu: MI355X, workload: "32 heads, page 64, preshuffled fp8 keys, one query token per request, full contexts, 4845-page block tables drawn uniformly over a 50,264-page pool; batch 24, 36, 42, 48 and 60–192 in steps of 12", date: "2026-12"}
  - {metric: "the same ratio, as stored with the HIP kernel, one run", value: "0.949, 0.948, 1.214, 1.165, 1.233, 0.962 at batch 2, 4, 5, 6, 7, 8; 1.295, 1.183, 1.079, 1.108 at 12, 16, 18, 30; kernel time 19.0–181.0 µs", gpu: MI355X, workload: "the same operands, batch 2, 4, 5, 6, 7, 8, 12, 16, 18, 30", date: "2026-12"}
---

# fp8 paged MQA logits at 32 heads: a page-major band walk in FlyDSL, a page-column walk in HIP

Two delivered kernels for the DeepSeek-V4 indexer's fp8 paged MQA logits at 32 heads, `logits[b, t] = Σ_h
weights[b, h] · relu(q[b, h] · k_t) · scale_t`, one query token per request; "batch" is the requests in a call. The
op, the page layout, request-major against page-major and the sharing ratio r that decides between them are on the
64-head page [fp8_paged_mqa_logits.md](fp8_paged_mqa_logits.md), whose two 32-head files are not these kernels
(§ Mechanism compares them).

| File under `sources/fp8_paged_mqa_logits_32_heads/` | Kernel |
|---|---|
| `kernel_1.py` | FlyDSL: a band sort launch, then 16-wave workgroups of one band and one request group, a page loaded once per group; a slice walk for other batches; batch 24–192 (16 sizes) (726 lines) |
| `kernel_2/` (entry `kernel.hip`) | HIP: one launch of 8-wave blocks of one or six rows, each wave walking every n-th page column, queries in LDS; batch 2–30 (10 sizes) (304 lines) |

## Applies when

- **Operands** (the 64-head page's, 32 heads): q fp8 e4m3 (batch, 1, 32, 128); key pool uint8 (n_pages, 64, 1, 132),
  8192 key bytes in 16 × 16 preshuffled tiles then 64 fp32 scales a page; fp32 weights (batch, 32); int32
  `context_lens`, `block_tables`; fp32 logits (batch, 64 · max_blocks). Both refuse another page size and
  non-preshuffled keys; HIP also another head count and non-contiguous tensors.
- **Baseline.** aiter's `deepgemm_fp8_paged_mqa_logits` (`Preshuffle`, `KVBlockSize` 64, logits width as
  `max_model_len`); its source was not read.
- **Sizes.** 4845-page tables (310,080 logits a request) over a 50,264-page pool, full contexts, entries uniform and
  independent per request. FlyDSL: batch 24, 36, 42, 48, 60–192 in steps of 12 (r 2.57–18.5). HIP: batch 2, 4–8, 12,
  16, 18, 30 (r 1.10–3.06; r estimated from the 64-head page's formula).
- **Accuracy.** Bounded, SQNR ≥ 30 dB; all 26 stored checks passed. FlyDSL 0.4.0, HIP 7.15 or later.

## Counter-signals

Stored values, one run per kernel, the ruler's settings not stored *(field, E1)*.

- **HIP batch 2, 4, 8: 0.949, 0.948, 0.962** (none between 1.0 and 1.05). The source runs them as batch 5, 7 and 16
  (1.214, 1.233, 1.183): one row a block, the staged chunk walk, 510–512 blocks. Kernel time rises evenly (19.0, 32.4,
  38.0, 46.8, 50.3, 55.7 µs at batch 2–8); the baseline, as stored speedup × time, is near 18.0, 30.7, 46.1, 54.5,
  62.0, 53.6 µs (estimated): at 4 and 8 the baseline is quick (at 8 below its own time at 7), and the source shows no
  path of this kernel slow there; what the baseline does there was not read. At batch 2 the kernel's time a request is its highest, 9.5 µs against 7.0–8.1 (computed): a
  wave walks two or three pages after two barriers and an LDS copy of its query. Fewer column blocks there: not timed.
- **HIP's six-row blocks ran on rows that share no page.** Built for one request's six verify rows naming the same
  pages, they took six independent rows at batch 6, 12, 18, 30 (1.165, 1.295, 1.079, 1.108); what sharing gains was
  not timed.
- **FlyDSL: one pool, one table width, uniform tables; the slice walk never ran.** The (bands, groups) table lists
  exactly the 16 stored batches; batch 30, 64 or 200 runs the slice walk. No table-width or context threshold: a short
  table at a tabled batch still pays the sort launch. Pages in few bands leave most workgroups idle; on the 64-head
  page a band path ran at 0.18–0.56 of its slice body when each request owned one contiguous run of pages.
- **The page-major path rounds to bf16 twice** (the relu'd score and the weights, § Code 2); the slice walk keeps
  fp32, so the two paths differ in bits. Other weight or key ranges were not tried.
- **Wait states counted by hand.** The clamped convert is inline asm between MFMAs, so the compiler inserts no waits;
  the source pads with `s_nop 4` and `s_nop 1` (`../attention/schedule_sync.md` §7, `../attention/mfma_layout.md` §6).
  The final ISA was not read for this page: after any change to head groups, tiles or MFMA order, read it and gate on
  run-to-run bit equality.
- **Unchecked inputs.** No page-id range check (FlyDSL indexes the sort's LDS histogram by page id // band width; HIP
  loads from base + page id · 8448); FlyDSL does not check q's head count. Both apply the scale after relu and the head
  sum (equal to the reference only for non-negative scales) and write no logit past a request's last page.
- **FlyDSL builds per shape** (batch, table width, logits width, pool pages, page size, preshuffle, device), compiling
  at a shape's first call, and allocates order and offsets scratch with `torch.empty` each call.

## Mechanism

| Kernel | Batch | Launches; grid | Stored speedup over aiter | Kernel time, µs |
|---|---|---|---|---|
| HIP `kernel_2/` | 2, 4, 5, 7, 8, 16 | 1; 510–512 blocks of 8 waves, one row a block | 0.949, 0.948, 1.214, 1.233, 0.962, 1.183 | 19.0, 32.4, 38.0, 50.3, 55.7, 100.0 |
| | 6, 12, 18, 30 | 1; 510–512 blocks, six rows a block | 1.165, 1.295, 1.079, 1.108 | 46.8, 77.1, 116.0, 181.0 |
| FlyDSL `kernel_1.py` | 24, 36, 42, 48, 60 | 2; a 4-wave sort workgroup a request, then 128 bands × 2 request groups = 256 workgroups of 16 waves | 1.501, 2.213, 2.456, 2.829, 3.286 | 96.9, 108.0, 112.0, 114.0, 120.0 |
| | 72, 84, 96, 108, 120 | 2; sort, then 64 bands × 4 groups = 256 | 3.351, 3.67, 4.033, 4.532, 4.367 | 134.0, 139.0, 148.0, 155.0, 165.0 |
| | 132–192 in steps of 12 | 2; sort, then 128 bands × 6 groups = 768 | 4.215, 4.077, 3.972, 4.151, 4.637, 4.493 | 207.0, 217.0, 228.0, 239.0, 251.0, 263.0 |

**FlyDSL, tabled batches** (§ Code 1, 3). *Launch 1*, a 4-wave workgroup a request: each thread loads its 19 table
entries, counts their bands (393 or 786 pages a band here) in an LDS histogram, a Hillis–Steele scan gives band bounds,
and a second atomic pass scatters (position << 10 | page in band) into the order buffer; it also writes −inf past the
context. *Launch 2*, a 16-wave workgroup per (band, request group), the workgroups of one band 8 apart on one XCD
(`../attention/grid_dispatch.md` §2): queries to LDS in MFMA fragment order (4096 B a request) and weights as bf16
pairs; the group's band entries, 3072 at a time, sorted by page in LDS (histogram with one bin a thread, so bands ≤
1024 pages; `ds_bpermute` scan); then each wave claims pages in order from an LDS counter, issues the page's nine
loads through the band's descriptor and scores it against every entry naming it, keys in registers.

**Relu and the head sum on the matrix pipe** (§ Code 2). Per (page, request) eight 16x16x128 fp8 MFMAs (four token
tiles × two head groups, `../attention/mfma_layout.md` §8), both E8M0 scales 127 − 13, so an accumulator is score ×
2^−26. `v_cvt_pk_bf16_f32 … clamp` packs a lane's eight values into four bf16 pairs, which the source calls relu (the
clamp's range was not checked against the ISA). A 16x16x32 bf16 MFMA with the weights in every A row and the packed
tile as B gives the weighted head sum in every row: no VALU relu, no fma chain, no permlane swap. The 64-head kernel
and its page's 32-head files do these steps in fp32 with permlane swaps.

**FlyDSL, other batches: a slice walk**: batch × min(256, table pages // 16) 4-wave workgroups, the 64-head page's
per-page loads and fp32 head sum.

**HIP: 8-wave blocks over page columns** (§ Code 4). Grid (row groups, column blocks), a row group one row or six when
the batch is a multiple of 6; up to 2 × CUs / row groups column blocks (510–512 on 256 CUs, one round by the source's
comment). Wave w takes columns w, w + waves, …. The block copies its rows' queries and weights into LDS while each
wave's first page loads; per chunk of 8 columns one load a lane brings the page ids, a ballot lists live entries, and
per entry the wave issues eight MFMAs before reading any result, starts the next entry's page into a second register
set and finishes in fp32 (relu, fma, three permlane swaps). A page equal to the one held is not reloaded. Contexts of
at most two entries a wave take a short path with queries from global (no stored size).

**Against the two 32-head files of the 64-head page** (read from the sources; not timed against each other):

| | Delivered `kernel_1.py` | That page's `kernel_1.py` | That page's `kernel_2.py` |
|---|---|---|---|
| Request-major path | batches off the table: 4-wave slices, one page in flight | batch ≤ 8: two pages in flight, `nt` keys at batch 1–2; tuned slice counts above | below batch 8: single-wave workgroups |
| Band mode, request-major | none | batch 12, 16, 24 at tables ≥ 1024 pages: a workgroup per (request, band) | none |
| Page-major path | batch 24–192 by table: 256 or 768 workgroups of 16 waves, one per (band, request group) | batch 36 and 48: 768 bands, a 4-wave workgroup a band | batch ≥ 8: max(256, ⌈pages / 256⌉) workgroups, 12 or 8 waves, a range of pages each |
| Finding references | sort launch, then an LDS sort by page | sort launch plus 128 key-warming workgroups, then an LDS sort | scans the whole table; from batch 24 a bucketing launch |
| Queries | every request of the group in LDS (≤ 32) | a lane-ordered global copy | in LDS up to 36 requests |
| Relu and head sum | clamped bf16 convert, bf16 MFMA | fp32, permlane swaps | fp32, permlane swaps |
| Pool of 2 GiB or more | a descriptor per band | a descriptor per page | raises |

**A port re-derives** (read from the source; not timed). Written in: FlyDSL 32 heads, page 64, 16 waves, 1024 bins,
the 3072-entry list, bands in multiples of 8 and the (bands, groups) table (every buffer bound a build constant); HIP
32 heads, page 64, six rows a block, 8 waves, 8-column chunks, thresholds 2 and 64 (batch, table width and CU count
read per call).
- **Head count.** FlyDSL: one bf16 MFMA's K of 32 holds the 32 heads; at 64 heads twice the converts, a second
  head-sum MFMA chained through C (not built), 8 KiB of LDS a request, the nops recounted. HIP: the query loader and
  head sum are written for two head groups.
- **(bands, groups) by batch.** The pairs make 256 or 768 workgroups; a group holds ≤ 32 requests (asserted; 156,992
  B of LDS at 32, computed), so four groups would hold 33 at batch 132, where the table goes to six. A pool over bands
  × 1024 pages takes ⌈pages / 8192⌉ × 8 bands (112 at 111,670 pages); past 2048 bands the slice walk runs. Below r of
  about 1.5 time the slice walk first (the 64-head page's crossover).
- **Table width.** A sort thread keeps ⌈table pages / 256⌉ ids in registers, 19 here, 65 at the widest (16,448
  pages); registers there not read. **HIP rows**: 6 and `batch % 6` are the caller's; a chunk's 8 × 8 lane layout
  bounds a block at 8 rows.

## Code

### 1. `kernel_1.py`: the batch table and the band geometry

`_PM_TABLE` (line 40) and the geometry at line 244. Workgroup `L` of launch 2 takes `xcd = L % 8`, band `(k //
ngroups) * 8 + xcd` with `k = L // 8`, requests from `(k % ngroups) * G`. Not this: the table's pairs at another pool,
table width or batch. Whole-round grids: `../attention/split_kv.md` §4.

```python
    pm_nb, ngroups = _PM_TABLE.get(batch, (0, 1))
    # Bands of a fixed _BW pages; a pool too large for pm_nb bands of _PM_THREADS pages gets more bands.
    split = max(pm_nb, -(-n_pages // (_PM_THREADS * _XCDS)) * _XCDS)
    _BW = -(-n_pages // split)
    use_pm = 0 < pm_nb and split <= _PM_SPLIT_MAX
    G = -(-batch // ngroups)
```

### 2. `kernel_1.py`: relu by a clamped convert, the head sum on a bf16 MFMA

`_relu_pack` (line 149) emits four `v_cvt_pk_bf16_f32 … clamp` (line 159); its use from line 189 feeds each packed
tile as B of a bf16 MFMA (line 200), then multiplies back the pre-scale (`_RELU_SHIFT` 13). Not this: the same asm at
other head groups or tiles with its waits not re-read in the ISA.

```python
    packed = [
        _relu_pack(accs[j], "s_nop 4\n" if j == 0 else "", "\ns_nop 1" if j == 3 else "")
        for j in range_constexpr(4)
    ]
    rocdl.sched_barrier(0)
```

### 3. `kernel_1.py`: waves claim pages; a page's keys serve every entry of the group

From line 493: `sm.n[63]` is the claim counter (started past the 16 pages the waves begin on); a page no request of
the group holds is loaded past the descriptor (zeros, never scored); the entry loop then runs § Code 2 per entry.

```python
            while pg < width:
                # A page no request of the group holds reads past the descriptor: zeros, never scored.
                pid = (en > st).select(pg, width)
                kfrags, page_scale = _issue_page(keys, lane, r, g, zero_i32, pid * _PAGE_BYTES)
                rocdl.sched_barrier(0)
                # A uniform add folds into one wave-wide ds_add_rtn, so the counter runs in units of a wave.
                pclaim = _lds_atomic_add(sm.n, 63, one_i32)
```

### 4. `kernel_2/kernel.hip`: the grid, and a chunk of page columns

The grid at line 288; the chunk loop at line 220: `pages` holds row r's page at the wave's k-th column in lane 8k + r
(−1: none), `hc` / `hn` the pages whose keys are in `bc` / `bn`, so a repeated page is not reloaded (line 229).

```cpp
    p.rows           = batch % 6 == 0 ? 6 : 1;
    const int groups = (batch + p.rows - 1) / p.rows;
    const int cols   = std::min((max_blocks * p.rows + WAVES - 1) / WAVES, std::max(1, 2 * cus / groups));
    const dim3 grid(groups, cols);
```

## Result

Every stored value is in § Mechanism's table *(field, E1)*.

- **FlyDSL** rises with the batch to 4.532 at 108 and reads 3.972–4.637 from 120. Within a table row 12 more requests
  add 5–12 µs; the time steps where the grid changes, 120.0 → 134.0 µs from batch 60 to 72 (128 × 2 to 64 × 4) and
  165.0 → 207.0 from 120 to 132 (256 to 768 workgroups).
- **Between the two**: FlyDSL 96.9 µs at batch 24, HIP 116.0 at 18 and 181.0 at 30, separate runs. The 64-head page's
  floor read 57.1 µs at batch 12 and 102.6 at 48 on another ruler (`fp8_paged_mqa_logits.md`, its E10), where HIP
  stores 77.1 and FlyDSL 114.0: no ratio is given.
- **Not timed**: the FlyDSL slice walk, the HIP short path, another pool, table width, context length or layout, and
  the three sources of § Mechanism's comparison against each other.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.4.0 or later and HIP 7.15 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] 32 heads, page 64, preshuffled keys, one query token per request, full contexts, 4845-page tables drawn uniformly over a 50,264-page pool, baseline aiter's `deepgemm_fp8_paged_mqa_logits`; batch: speedup (µs). FlyDSL: 24: 1.501 (96.9); 36: 2.213 (108.0); 42: 2.456 (112.0); 48: 2.829 (114.0); 60: 3.286 (120.0); 72: 3.351 (134.0); 84: 3.67 (139.0); 96: 4.033 (148.0); 108: 4.532 (155.0); 120: 4.367 (165.0); 132: 4.215 (207.0); 144: 4.077 (217.0); 156: 3.972 (228.0); 168: 4.151 (239.0); 180: 4.637 (251.0); 192: 4.493 (263.0). HIP: 2: 0.949 (19.0); 4: 0.948 (32.4); 5: 1.214 (38.0); 6: 1.165 (46.8); 7: 1.233 (50.3); 8: 0.962 (55.7); 12: 1.295 (77.1); 16: 1.183 (100.0); 18: 1.079 (116.0); 30: 1.108 (181.0); three of the 26 sizes are below 1.05, all three below 1 (HIP at batch 2, 4 and 8); the accuracy check stored with every size reads passed (fp8 paged MQA logits, 32 heads)
