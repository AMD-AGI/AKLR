---
title: "fp8 paged MQA logits (DeepSeek-V4 indexer), 64 heads, page 64 — 16 fp8 16x16x128 MFMAs per page with the head sum kept in registers, a merge-free split over pages, and a band-sorted grid where requests share pool pages (from batch 64 on these pools)"
kind: case
ops: [mla, indexer_logits]
dtypes: [fp8]
regimes: ["one query token per sequence", "paged KV", "batch 1-4", "batch 8-32", "batch 64-256", "requests sharing pool pages"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3, run again on a second GPU, for § Result, the band path's block-table layouts, 512-page tables, logits past the last page, the small-batch body's pages in flight, the band count, the key-pool layout and accuracy, the grid structure and the floors (32-head kernels); measured N=1 for the speedups stored with the kernels (one run each), the earlier runs and the speedup from another ruler (§ Counter-signals) and the unverified records
measured:
  - {metric: "aiter's deepgemm_fp8_paged_mqa_logits time / this kernel's time, paired CUDA-graph replays with the cache flushed before each call, per size, pooled over the GPUs' runs", value: "both arms on the same tensors at two placements; at a 111,670-page pool: batch 1 no difference and 0.978, 2 1.078–1.080, 4 1.031–1.064, 8 1.022–1.025, 16 1.447–1.449, 32 1.029–1.038, 64 1.394–1.413, 128 1.649–1.683, 256 1.792–1.823, 512 1.074; at 262,144 pages batch 1 0.970–0.974, 16 1.410–1.422, 64 1.227–1.234; at 6,621 pages batch 1 0.910–0.940, 64 1.551–1.554", gpu: MI355X, workload: "64 heads, page size 64, preshuffled fp8 keys, one query token per request, full contexts; batch 1–512, 4097-page block tables", date: "2026-11-26"}
---

# fp8 paged MQA logits: whole pages per wave, no merge

`logits[b, t] = Σ_h weights[b, h] · relu(q[b, h] · k_t) · scale_t` for the DeepSeek-V4 indexer, one query token per
request (decode); "batch" is the requests in a call. Request-major: a workgroup serves one request. The other
structure, page-major (a workgroup serves a range of pool pages and every reference to them), was 1.06–2.42× as fast
on 32-head kernels at batch 4–48 where requests share pages (r ≥ 1.54, § Mechanism), lost at batch 1, and was not
built at 64 heads.

| File under `sources/fp8_paged_mqa_logits/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | 32 heads (`_HEADS = 32`), page 64, not delivered: the older 64-head text plus (request, band) workgroups at batch 12, 16, 24 and a page-major band path at batch 36, 48. Reads a 64-head call as 32 heads | 1,810 |
| `kernel_2.py` | 32 heads (`N_HEADS = 32`), page 64, not delivered: request-major to batch 7, page-major from batch 8 (12-wave workgroups to batch 48, 8-wave past it). Reads a 64-head call as 32 heads | 1,037 |
| `kernel_3.py` | 64 heads, the older delivered text: small-batch, slice and band bodies, scratch kept per shape; 61 sizes on pools of 105,428–262,144 pages; the excerpts and § Result are of it | 963 |
| `kernel_4.py` | 64 heads, the later delivered text (DeepSeek-V4-Pro): the same three bodies, scratch per call, no slice body with compile-time bounds; 41 sizes on pools of 6,621–52,289 pages. Start a 64-head run here | 555 |

The later text differs from the older only in what § Counter-signals names and in spellings (`_CPOL_NT` for
`_KEY_CPOL`, `rocdl.readlane` for `_readlane`, `fx.fma` for `_fma4`, `ii << pid_bits` for `ii * _PSZ`, 8 for `xcd_a`).
Delivered 32-head kernels: [fp8_paged_mqa_logits_32_heads.md](fp8_paged_mqa_logits_32_heads.md).

**Floors** (32-head probes, page 64, 50,264-page pool, 4845-page tables): one launch that reads each distinct page
once and computes every reference takes 9.30, 57.1, 102.6 us at batch 1, 12, 48; the faster 32-head kernel shows no difference
from it at batch 1 and runs 12% and 18% above it at 12 and 48; reading distinct pages once instead of every reference is 1.38× as fast at
batch 12 and 3.77× at 48, 6.5% slower at batch 1 (grid of 256 against 1024 workgroups) *(field, E10)*. An empty launch
reads 4.07–4.18 us and two 1.87–1.88× that, so a prepass kernel adds about 3.5 us a call *(field, E10)*.

## Applies when

- aiter's `deepgemm_fp8_paged_mqa_logits` operands at page 64, preshuffled keys, 64 heads: q fp8 e4m3 (batch, 1, 64,
  128); key pool uint8 (n_pages, 64, 1, 132), a page 8448 contiguous bytes: 64 tokens × 128 fp8 in aiter's 16 × 16
  preshuffled tiles, then 64 fp32 scales; weights fp32 (batch, 64); int32 `context_lens`, `block_tables`; fp32 logits
  (batch, 64 · max_blocks). Read as those tiles, torch logits match aiter at 92.59–93.59 dB; as per-token rows,
  −2.94 to −2.86 dB; as a row-major page, −1.43 to 0.91 dB *(field, E11)*: check the layout this way for another page
  size or without `Preshuffle`.
- Sizes, all with 4097-page tables: older text batch 1–256 on pools of 105,428–123,163 pages plus batch 1, 16, 64 at
  262,144 (61 sizes); later text batch 1–32 on 6,621–52,289 pages, 64 and 128 on the two largest (41 sizes). The
  kernel compiles per exact (batch, table width, logits width, pool size).
- Accuracy: bounded, SQNR ≥ 30 dB; 139.6–140.3 dB against aiter at batch 1, 4, 32, 64, 256 *(field, E11)*.
- Baseline: aiter's `deepgemm_fp8_paged_mqa_logits` (`aiter/ops/triton/attention/pa_mqa_logits.py`) with `Preshuffle`,
  `KVBlockSize` 64, defaults otherwise; its Gluon kernel on gfx950 with Triton 3.5+ (the measuring image's Triton was
  not checked). The only kernel in the book for these 64-head operands.

## Counter-signals

- **Stored under 1.05: batch 1, 8, 32 everywhere; batch 4 on the later text and at four of the older's six pools;
  batch 2 at the later text's three smallest pools.** Stored, one run each:
  - Later text, 27 of 41 *(field, E18)*: batch 1 0.958–1.016 (all 7 pools); batch 2 0.991, 1.001, 1.041 at 12,825,
    15,005, 39,182 pages; batch 4 0.888–1.019; batch 8 0.97–1.014; batch 32 0.956–0.996. Batch 16 1.348–1.421, 64 and
    128 1.469–1.672. At batch 4 the kernel stays at 26.4–28.0 µs while aiter falls from 28.3 to 23.4 µs (estimated,
    speedup × time) as r rises from 1.17 to 2.70.
  - Older text, 27 of 61 *(field, E19)*: batch 1 0.994–1.028, batch 4 1.041–1.048 at 4 of 6 pools, batch 8
    0.998–1.01, batch 32 1.022–1.036. An earlier run read 1.046–1.110 at batch 1, 1.327–1.390 at 4, 1.296–1.311 at 8
    *(field, E5)*, the kernel it replaced 1.024 at batch 1 *(field, E2)*: which sizes clear a bar depends on the run.
- **What to try at those sizes** (r estimated, § Mechanism; at 64 heads only the first is timed):
  - Batch 1 (small-batch body, r 1.01–1.34): one page in flight, 2.8% faster than two at this size *(field, E12)*, and
    a shorter prologue (§ Mechanism). Not page-major: it lost at batch 1 on 32 heads *(field, E8)*.
  - Batch 2, 4 (small-batch body; r 1.11–1.35 at batch 2's weak sizes, 1.17–2.70 at batch 4 on the later pools) and
    8 (slice body; r 1.35–4.99 on the later pools): a page-ordered body from r 1.25, page-major from r about 1.5. On 32
    heads page-major was 1.26× as fast at batch 4 (r 4.08) and 1.60× at 8 (r 3.96), lost at r 1.04–1.08, and was not timed at
    batch 2 *(field, E8)*.
    At batch 4 also keys loaded without `nt` (both texts use `nt` to batch 4, `kernel_1.py` to batch 2 only); at batch
    8 the slice count, which no table entry sets.
  - Batch 32 (slice body; r 2.73–10.2 on the later pools, 1.62–1.75 on the older) and 16 (r 1.75–9.90; its lead is
    aiter's time, § Result): the band path, which both texts take only at batch 64–256, with its band count raced
    again, or a page-major body.
- **The band path pays only where requests share pool pages: pick the body from the block table, not the batch.**
  Sort prepass + 128-band body against the slice body, 200,000-page pool, 4097-page tables *(field, E7)*:
  - Pages shared (tables uniform over the pool, r about 1.8 at batch 64 and 5.3 at 256, estimated): band 296.1 against
    slice 346.8 us at batch 64 (1.17×), 937.6 against 1455.9 at 256 (1.55×); aiter 364.8, 1620.0. § Result's sizes
    are this layout.
  - Each request owning scattered pages (r = 1): slice faster at 64 (54.4 against 62.1 us); no difference at 256.
  - Each request owning one contiguous run: one or two workgroups walk the whole request; band 269.8 against slice
    47.5 us at 64 (0.18 of its speed), 413.3 against 232.3 at 256 (0.56).

  Band and slice outputs are bitwise equal inside the context. Time band against slice on a real serving block table before keeping it.
- **Carry the band path by r, and re-race its grid.** These tables put r at 1.58–9.95 at batch 64–256; a 6,621-page
  pool reaches r 2.7 by batch 4 (both estimated). Time a page-ordered body from r about 1.25, where (request, band) workgroups beat a
  wave a page on 32 heads (153.4 against 165.2 us at batch 24; 41.7 against 39.5 at r 1.05) *(field, E8)*. Equal
  shares of a page-ordered list on a grid of whole rounds (`../attention/split_kv.md` §4) was not timed.
- **Tables of 512 pages: 0.834 at batch 64, 0.832 at 256** *(field, E14)*. The 1024-page band threshold picks the slice
  body; forced on, band is 1.08× as fast at 256 (the threshold is wrong there), 4.6% slower at 64. Time aiter at the
  call's table width first; other widths were not timed.
- **Logits past a request's last page are not written** (−inf only inside the last page); aiter does the same at batch
  2–256 *(field, E15)*. A consumer reading up to `max_seq_len` fills −inf itself.
- **The scale is applied after relu and the head sum**: equal to the reference only for non-negative scales (the timed
  pools keep every byte below 0x40).
- **Scratch:** the older text allocates the band buffers per shape on the current device (`device="cuda"`, no device in
  the cache key), shared by every call of a shape, so two streams on one shape would race; the later allocates per
  call on the query's device, but its build buffers and cache key have the same issue.
- **A shape compiles on its first call** (cached by exact batch, max_blocks, max_seq_len, n_pages): a new pool size first
  seen inside a graph capture compiles there (`../gemm/autotune.md` §6).
- **Untimed code:** the older text's slice body with compile-time bounds; both texts' tuned slice counts for batch
  64–256. The older text's tuning comments (2–4%, 12%, …) were not on this ruler.
- **Pool over 254,200 pages (2 GiB):** a descriptor per page; a comment puts it at about 4% at batch 1 (not on this
  ruler). Only the 262,144-page sizes take it.
- **Another ruler:** the batch ≤ 4 body was reported 1.7×, 2.1×, 2.2× faster at batch 1, 2, 4 *(field, E3)*; lower bounds
  then were 1.041–1.101, 1.211–1.284, 1.272–1.372 *(field, E1)* (`../pitfalls/speedup_from_another_ruler.md`).

## Mechanism

**Request-major or page-major: decide by the sharing ratio** r = page references / distinct pages; for tables drawn
uniformly, r = B·M / (P·(1 − e^(−B·M/P))) at batch B, table width M, pool P. 32-head kernels, page 64 *(field, E8)*:

| Batch | Pool | Table | r | Page-major | Request-major | (request, band) |
|---|---|---|---|---|---|---|
| 1 | 1,200 | 4845 | 4.11 | 9.80 us | 8.50 us | |
| 4 | 250,000 | 4845 | 1.04 | 45.0 us | 31.9 us | |
| 4 | 4,845 | 4845 | 4.08 | 19.2 us | 24.2 us | |
| 8 | 10,000 | 4845 | 3.96 | 29.6 us | 47.3 us | |
| 24 | 250,000 | 1024 | 1.05 | 60.0 us | 39.5 us | 41.7 us |
| 24 | 250,000 | 4845 | 1.25 | 172.7 us | 165.2 us | 153.4 us |
| 24 | 20,000 | 4845 | 5.83 | 58.0 us | 141.0 us | 70.1 us |
| 48 | 250,000 | 4845 | 1.54 | 295.9 us | 312.5 us | |

The crossover lies between r 1.25 and 1.54: page-major streams its distinct bytes more slowly (4.5 against 5.9 TB/s
at batch 24, r 1.25), and a pool inside the 256 MiB MALL does not rescue request-major (161 MiB, r 5.83: 141.0 against
58.0 us). At the older text's sizes r is about 1.01–1.16 at batch 1–8, 1.13–1.34 at 16, 1.27–1.75 at 32, 1.58–9.95 at
64–256 (estimated): from batch 32 time a page-major grid (not measured at 64 heads). Per reference, request-major
fetches the page (8448 B), page-major the query (heads × 128 B: 8 KiB at 64 heads), so above 32 heads the crossover is
open. A page-major kernel needs the queries at hand: in one 32-head page-major kernel staging them in LDS was faster at
every place measured, 1.26–1.34×
at r 2.57–4.67, 6.5% at r 1.44, 3.9% at r 1.54 *(field, E9)*; 160 KiB of LDS holds at most 20 queries at 64 heads
(estimated).

**One page, one wave** (`kernel_3.py`, `_issue_page`). Token t, dim d of a page sit at byte (t // 16) · 2048 +
(d // 16) · 256 + (t % 16) · 16 + d % 16, so two 16-byte loads give a lane 32 dims of one token
(`../gemm/datapath.md` §10). Per page: one 4-byte scale load and eight 16-byte key loads per lane, then 16
`mfma_scale_f32_16x16x128_f8f6f4` (4 token tiles × 4 head groups, unit E8M0 scales; `../attention/mfma_layout.md` §8,
`../gemm/mainloop.md` §5, `../flydsl/attention.md` § mfma_layout §8). Query and weights stay in registers.

```python
for j in range_constexpr(4):  # token tile j: two 16-byte loads give the lane 32 dims of token 16 * j + r
    koff = pbase + (j * 2048 + g * 512 + r * 16)
    klo = fx.Vector(
        rocdl.raw_ptr_buffer_load(T.i32x4, kv_rs, koff, zero_i32, aux=cpol)
    )
```

**Head sum in registers, no LDS.** relu × weight with fma over the four head groups (first peeled), then over lane
groups with `permlane16_swap` / `permlane32_swap`: a fixed tree, no atomics; `sched_barrier(0)` between token tiles
keeps one tile live (`../attention/registers_occupancy.md` §4). Lane l ends holding token l, multiplies by its scale,
writes −inf past the context; one 256-byte non-temporal store per page (`../gemm/epilogue.md` §5).

```python
value = value * page_scale  # the scale after relu and the head sum
token = pos * _PAGE + lane
value = (token < context).select(value, fx.Float32(float("-inf")))
```

**A split over pages with no merge** (`../attention/split_kv.md` §5): each workgroup a disjoint page range of one
request, each wave every fourth page.

| Batch | Body | Grid | Next page |
|---|---|---|---|
| 1, 2, 4 | small-batch | 512 workgroups | slice bounds from the compile-time table width; the slice's 9, 17 or 33 page ids in one VGPR, read by `v_readlane_b32`; two pages in flight, the look-ahead past the slice dropped by the descriptor bound (`../gemm/datapath.md` §8); keys `nt` |
| 8, 16, 32 | slice | 2048, 4096, 4096 (batch 8 untuned) | bounds from the runtime page count; next id loaded at the loop top |
| 64, 128, 256 | sort prepass + band (tables ≥ 1024 pages, packed word within 31 bits) | batch, then 128 × batch | band = page id · 128 // n_pages; LDS histogram, scan, scatter into an order buffer; XCD c takes the bands ≡ c mod 8 |

The batch keys are this kernel's pools, not a rule (carry by r, § Counter-signals).

**Slices against the query each wave loads first.** Every wave holds the whole query, 8 KiB at 64 heads, about one
page; at 512 slices of a 4097-page table a wave walks two pages. Two untimed ways to pay less: fewer, longer slices,
and one query copy per workgroup in LDS (frees 32 VGPRs at 64 heads, estimated; aiter's FlyDSL 32-head kernel does,
`../attention/schedule_sync.md` §10). Race both at your head count (`../attention/split_kv.md` §5).

**Pages in flight in the batch ≤ 4 body** (`kernel_3.py`, the small-batch loop below): one page
against two, 64 heads, 111,670-page pool *(field, E12)*: at 1–2 pages a wave one is faster (2.8% at batch 1 / 4097-page
tables, 3.6% at batch 1 / 1024, 3.5% at batch 4 / 1024); at 4–8 pages a wave two are faster (3.6% at batch 2 / 4097,
2.6% at batch 1 / 16,384; batch 4 / 4097 no difference); at 16 pages a wave, no difference. Time it at your pages a wave; one page also frees the 33
VGPRs of the look-ahead.

```python
    nkf, nps = _issue_page(  # the next page's loads go out before this page's MFMAs
        ctx, _readlane(pids, ahead - wg_base), ahead < stop, _KEY_CPOL
    )
    # Pin the look-ahead burst above this page's compute: left alone the
    # scheduler sinks it below the tile barriers and the pipeline
    # collapses back to one page in flight.
    rocdl.sched_barrier(0)
```

**Band count.** Co-resident workgroups share a few bands, a band stays on one XCD (`../attention/grid_dispatch.md` §2,
`../gemm/schedule_and_locality.md` §2); LDS atomics in the prepass change only which wave computes a page. At a 111,670-page pool and 4097-page tables 128 bands
are 1.15× as fast as 64 at batch 64 and 1.21× at 256; against 256, no difference at 64 and 2.4% faster at 256
*(field, E14)*.

```python
_c = fx.block_idx.x % 8
_blk = fx.block_idx.x // 8
_spy = fx.block_idx.y
b = _blk * 8 + (_c % xcd_s) * xcd_a + _spy % xcd_a  # request
sp = (_spy // xcd_a) * xcd_a + _c // xcd_s  # band
```

**Compile and launch.** A module-level `functools.cache` per shape; `flyc.compile` runs the launch once with zeroed
context lengths (`../flydsl/attention.md` § measurement §6); hot calls pass raw addresses.

**The prologue.** At batch 1 the kernel reads 10.39 us against 4.07–4.18 us for an empty launch, and a third of a
wave's bytes there are the query (estimated). Untimed here: preload pointer arguments into SGPRs (`../flydsl/gemm.md`
§ small_m §6; 2.2–3.8% at m 8–64 on a bf16 GEMM, no different at m 1 and 128, `../flydsl/kernels/flydsl_authoring_method.md` E14), shape scalars as
compile-time constants, first page-id and key loads before anything else.

**Several query rows a request (speculative verify), 32 heads: a delivered kernel not carried here.** 5 rows share a
block-table row; baseline aiter on batch × 5 rows with the table repeated inside the timed call. One launch, grid
(slices, batch) of 4-wave workgroups, slice count a launch argument, about 1,024 workgroups (slices of 16–64 pages, 4
with one or two requests). Stored *(field, E17)*: 1.457–2.01 at batch 1–5 (8.17–17.1 µs), 1.509–2.33 at 6–11 (25.5–27.9 µs),
1.911–2.324 at 12–17. Times step at batch 6, 12, 18, where the grid goes from 220 to 264, 484 to 528 and 748 to
792 workgroups, past a multiple of 256 CUs (`../gemm/grid_pricing.md` §1): a slice count that keeps whole rounds was not timed.

## Result

aiter / older text, CUDA-graph replays, cache flushed, 3 processes × 16 rounds, 64 heads, 4097-page tables, full
contexts, same tensors at two placements (after 0 and 4 GiB); 111,670-page pool *(field, E13)*:

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| Body, workgroups | small, 512 | small, 512 | small, 512 | slices, 2048 | slices, 4096 | slices, 4096 | band, 8192 | band, 16,384 | band, 32,768 |
| aiter / kernel, 0 / 4 GiB | no difference / 0.978 | 1.078 / 1.080 | 1.031 / 1.064 | 1.022 / 1.025 | 1.449 / 1.447 | 1.038 / 1.029 | 1.413 / 1.394 | 1.683 / 1.649 | 1.823 / 1.792 |
| Kernel, 0 GiB | 10.39 us | 15.42 us | 27.49 us | 52.66 us | 94.16 us | 175.4 us | 262.0 us | 442.2 us | 809.6 us |

The band body wins by 1.39–1.82 where tables share pages most. Gaps of 2–4% (batch 4 at one placement, 8, 32; batch 1)
can differ by GPU. Batch 16's lead is aiter's time: aiter 53.9, 136.3, 182.2 us at batch 8, 16, 32 *(field, E13)*.
Placement moves the ratio by up to 3%; the kernel against itself reads 0.9996 *(field, E13)*.

Off that pool *(field, E16)*: 262,144 pages batch 1 0.974 / 0.970, 16 1.422 / 1.410, 64 1.227 / 1.234; 6,621 pages
(inside the MALL) batch 1 0.910 / 0.940, 64 1.551 / 1.554; batch 512 (slice body) 1.074; 512-page tables at batch 64
0.805 / 0.813. SNR ≥ 30 dB at every size *(field, E13)*. Below batch 64, at a pool inside the MALL, or under 1024-page
tables, time against aiter at your own block table. E1, E2, E5 ran on FlyDSL 0.3.2, not the image's
(`../pitfalls/measured_a_different_build.md`).

## Unverified records

- The kernel this one replaced, which differs from it in more than the per-page descriptors, read 1.041–1.884 over its
  58 sizes in an earlier run *(field, E1)*.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, lower bound of the aiter / kernel time ratio in an earlier run, its rounds and flush not in the record] the kernel this one replaced: speedup over aiter 1.041–1.884 per size, 58 of 58 ≥ 1.03; batch 1 1.041–1.101, 2 1.211–1.284, 4 1.272–1.372, 8 1.117–1.165, 16 1.212–1.264, 32 1.195–1.269, 64 1.643–1.714, 128 1.700–1.747, 256 1.794–1.884 (64 heads, page size 64, 58 sizes)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, a separate run; lower bound of the aiter / kernel time ratio, its rounds and flush not in the record] the kernel this one replaced: 1.024–1.891 per size, 57 of 58 ≥ 1.03; batch 1 by pool size 105428 1.055, 109404 1.035, 111670 1.024, 111761 1.073, 115603 1.035, 119349 1.030, 120631 1.037, 123163 1.031 (64 heads, page size 64)
- E3 [2026-10, gfx950, FlyDSL ?, N=?, a timer of CUDA-graph replays, not the ruler of E1] batch 1, 2 and 4 "1.7x, 2.1x and 2.2x faster than aiter" after the depth-2 pipeline (64 heads, page size 64)
- E5 [2026-11, gfx950, FlyDSL 0.3.2 (aiter dbd8bf5's pin), N=1, one-sided lower bound of the aiter / kernel time ratio over CUDA-graph replays with a 1 GiB cache flush before each call, read at 16 rounds and, where a threshold is still undecided, at 32, α = 0.025 per look] this kernel: speedup over aiter 1.046–1.837 per size, 61 of 61 ≥ 1.03, accuracy passed at every size; batch 1 1.046–1.110, 2 1.206–1.301, 4 1.327–1.390, 8 1.296–1.311, 16 1.203–1.257, 32 1.241–1.269, 64 1.434–1.674, 128 1.572–1.727, 256 1.796–1.837
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] this kernel's sort prepass + 128-band body against the same source with the band path off (slice body) and against aiter, times band / slice / aiter on the first GPU, ratios pooled over the GPUs' runs: pages shared (full contexts, tables uniform over the pool) 296.1 / 346.8 / 364.8 us at batch 64 (slice / band 1.171, aiter / band 1.227), 937.6 / 1455.9 / 1620.0 us at 256 (1.549, 1.715); each request owning pages scattered over the pool (contexts uniform in 8,192-49,152 tokens) 62.1 / 54.4 / 61.3 us at 64 (0.880, aiter tie 0.990), 236.3 / 238.6 / 242.5 us at 256 (band against slice tie 1.016, aiter / band 1.029); each request one contiguous run of pages 269.8 / 47.5 / 58.1 us at 64 (0.176, 0.215), 413.3 / 232.3 / 257.3 us at 256 (0.562, 0.619); band and slice outputs bitwise equal inside the context (fp8 paged MQA logits, 64 heads, page 64, batch 64 and 256, 200,000-page pool, 4097-page tables) check: checks/cases__fp8_paged_mqa_logits__01_counter_signals/check_2.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] the sharing ratio r (references / distinct pages) decides between a page-major grid (a workgroup per range of physical pages, queries in LDS) and a request-major one; times on the first GPU, request-major / page-major time ratios pooled over the GPUs' runs: request-major faster at r 1.04-1.25 (batch 4, r 1.04: 31.9 against 45.0 us, 0.707; batch 8, r 1.08: 59.7 against 74.5 us, 0.805; batch 24, r 1.05: 39.5 against 60.0 us, 0.661, (request, band) workgroups 41.7 us, 0.694; batch 24, r 1.25: 165.2 us, 0.961, (request, band) workgroups 153.4 us, 0.892, against 172.7 us), page-major faster at r 1.54-5.83 (batch 48, r 1.54: 295.9 against 312.5 us, 1.064; batch 4, r 4.08: 19.2 against 24.2 us, 1.260; batch 8, r 3.96: 29.6 against 47.3 us, 1.597; batch 24, r 5.83: 58.0 against 141.0 us, 2.420, and 70.1 us, 1.204; batch 48, r 4.17: 40.1 against 61.6 us, 1.524); batch 1, r 4.11: request-major 8.50 against 9.80 us, 0.868; every arm within SNR 138-142 dB of aiter's output (32-head page-major kernel, its own request-major path and a request-major kernel with (request, band) workgroups for L2 reuse; fp8 paged MQA logits, 32 heads, page 64, 1024- and 4845-page tables, pools of 1,200-250,000 pages) check: checks/structure__logits_request_or_page_major/check_2.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] a page-major kernel with its queries staged in LDS against the same kernel loading each reference's query from global memory, global / LDS time pooled over the GPUs' runs: LDS faster at every place, batch 4, r 4.08 (4,845 pages): 1.336; batch 8, r 1.44: 1.065; batch 24, r 2.57: 1.257; batch 36, r 3.58: 1.339; batch 48, r 4.67: 1.260; batch 48, r 1.54 (250,000 pages): 1.039 (32-head page-major kernel, LDS staging on and off; fp8 paged MQA logits, 32 heads, page 64, 4845-page tables, pools of 4,845-250,000 pages, 50,264 where not named) check: checks/structure__logits_request_or_page_major/check_3.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] floor probe (one launch: each distinct page read once, every reference's 8 MFMAs and logit epilogue, its 64 logits stored) 9.30, 57.1 and 102.6 us at batch 1, 12 and 48 on the first GPU; the two 32-head kernels over it, pooled: 1.009 (tie), 1.116 and 1.185, and 1.067, 1.188 and 1.221; read only, every block-table reference (256 workgroups × 4 waves) over distinct pages once (1024 × 4): 0.935 at batch 1, 1.380 at 12, 3.774 at 48 (9.09 against 9.72, 69.3 against 49.9, 269.3 against 70.4 us on the first GPU); one empty launch 4.07-4.18 us, two 1.87-1.88 times that (fp8 paged MQA logits probes and 32-head kernels, 32 heads, page 64, 50,264-page pool, 4845-page tables, batch 1, 12, 48) check: checks/probe__logits_32_heads/check_floor.py
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR of logits against aiter's output, run again on a second GPU] torch logits from the key pool read as 8192 bytes of 16 × 16 tiles (token block outer, dim block inner) then 64 fp32 scales: 92.59-93.59 dB; read as a row-major page: -1.43 to 0.91 dB; read as per-token rows of 128 keys and a 4-byte scale: -2.94 to -2.86 dB; this kernel: 139.6-140.3 dB (fp8 paged MQA logits, 64 heads, page 64, preshuffled; batch 1, 4, 32, 64, 256; pools of 1,024-262,144 pages; tables of 16-4097 pages) check: checks/cases__fp8_paged_mqa_logits__00_applies_when/check_1.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] the batch ≤ 4 body with two pages in flight against the same body with one, one-page / two-page time pooled over the GPUs' runs (times on the first GPU): batch 1 / 4097-page tables 0.973 (9.783 against 10.026 us), batch 1 / 1024 0.964 (4.590 against 4.756 us), batch 4 / 1024 0.965 (9.590 against 9.840 us), batch 2 / 4097 1.036 (15.826 against 15.246 us), batch 1 / 16,384 1.026 (28.004 against 27.251 us), batch 4 / 4097 tie 1.019, batch 4 / 16,384 (16 pages a wave, 1024 workgroups) tie 0.992; outputs of both at SNR 137-141 dB against aiter (fp8 paged MQA logits, 64 heads, page 64, 111,670-page pool, full contexts, tables of 1024, 4097 and 16,384 pages, batch 1, 2, 4) check: checks/cases__fp8_paged_mqa_logits__02_mechanism/check_1.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, 16 rounds per process, run again on a second GPU] this kernel against aiter's deepgemm_fp8_paged_mqa_logits, both arms on the same tensors at two placements (allocated after a 0 GiB and after a 4 GiB filler), aiter / kernel at 0 / 4 GiB, kernel / aiter times at 0 GiB on the first GPU: batch 1 tie 0.990 / 0.978 (10.392 / 10.292 us), 2 1.078 / 1.080 (15.418 / 16.612 us), 4 1.031 / 1.064 (27.486 / 28.330 us), 8 1.022 / 1.025 (52.657 / 53.870 us), 16 1.449 / 1.447 (94.164 / 136.327 us), 32 1.038 / 1.029 (175.446 / 182.179 us), 64 1.413 / 1.394 (262.026 / 370.112 us), 128 1.683 / 1.649 (442.152 / 744.416 us), 256 1.823 / 1.792 (809.571 / 1476.451 us); the kernel against itself 0.9996; SNR of 30 dB or more against aiter at every size (fp8 paged MQA logits, 64 heads, page 64, preshuffled keys, 111,670-page pool, 4097-page tables, full contexts) check: checks/cases__fp8_paged_mqa_logits__03_result/check_1.py
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] at 512-page tables, full contexts: this kernel (slice body, the table under its 1024-page band threshold) against aiter, aiter / kernel 0.834 at batch 64 and 0.832 at 256 (64.4 / 54.8 and 225.9 / 187.7 us on the first GPU); the same source with the band body forced on against the slice body, band / slice time 1.046 at batch 64 (slice faster) and 0.924 at 256 (band faster); at 4097-page tables, 64-band / 128-band time 1.155 at batch 64 and 1.212 at 256 (300.3 / 259.5 and 968.3 / 797.2 us on the first GPU), 256-band / 128-band time tie 1.006 at 64 and 1.024 at 256 (817.6 / 797.2 us) (fp8 paged MQA logits, 64 heads, page 64, 111,670-page pool, full contexts, batch 64 and 256, 512- and 4097-page tables) check: checks/cases__fp8_paged_mqa_logits__01_counter_signals/check_3.py
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, output prefilled with NaN, run again on a second GPU] logits written past a request's last page (64 · ⌈context / 64⌉ onward): 0 of 467,200 at batch 2, 3,636,480 at 16, 14,983,168 at 64 and 59,674,816 at 256, for this kernel (small, slice and band bodies), the same source with the band path off and aiter; the tail inside the last page −inf in each (fp8 paged MQA logits, 64 heads, page 64, 200,000-page pool, 4097-page tables, each request owning scattered pages, contexts uniform in 8,192-49,152 tokens) check: checks/cases__fp8_paged_mqa_logits__01_counter_signals/check_2.py
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, 16 rounds per process, run again on a second GPU] this kernel against aiter's deepgemm_fp8_paged_mqa_logits, both arms on the same tensors at two placements (after a 0 GiB and after a 4 GiB filler), aiter / kernel at 0 / 4 GiB: 262,144-page pool, 4097-page tables: batch 1 0.974 / 0.970 (10.304 / 10.040 us at 0 GiB on the first GPU), 16 1.422 / 1.410, 64 1.227 / 1.234; 6,621-page pool, 4097-page tables: batch 1 0.910 / 0.940 (10.092 / 9.188 us), 64 1.551 / 1.554; 111,670-page pool: batch 512, 4097-page tables, 1.074 / 1.074 (2770.3 / 2975.4 us), batch 64, 512-page tables, 0.805 / 0.813 (64.348 / 51.841 us); SNR of 30 dB or more against aiter at every size (fp8 paged MQA logits, 64 heads, page 64, preshuffled keys, full contexts) check: checks/cases__fp8_paged_mqa_logits__03_result/check_2.py
- E17 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] 32 heads, page 64, preshuffled keys, 5 query rows a request sharing its block-table row, full contexts, 704-page tables (45,056 logits a row), a 131,072-page pool, baseline aiter's kernel on batch × 5 rows with the block table repeated per row inside the timed call; batch 1–20: 1.457 (8.17 µs), 1.637 (10.9), 1.495 (15.9), 1.721 (16.5), 1.99 (17.1), 1.513 (25.4), 1.708 (25.9), 1.92 (26.3), 2.027 (26.8), 2.17 (27.3), 2.316 (28.0), 1.927 (36.8), 2.088 (37.1), 2.088 (37.3), 2.324 (37.8), 2.311 (38.2), 2.303 (38.8), 2.168 (47.2), 2.134 (47.6), 2.154 (48.1); batch 20 at a 262,144-page pool: 2.196 (47.8); none below 1.05; the accuracy check stored with every size reads passed (fp8 paged MQA logits of several query rows a request, 32 heads)
- E18 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] the later text, 41 sizes, 64 heads, page 64, preshuffled keys, one query token a request, 4097-page tables, full contexts, block tables drawn uniformly from the pool, baseline aiter's kernel; pairs are speedup (kernel µs); batch 1 at 6621, 12825, 15005, 39182, 45663, 51442, 52289 pages: 0.958 (9.9), 0.963 (10.0), 0.958 (10.0), 0.993 (10.1), 1.016 (10.1), 0.996 (10.1), 0.995 (10.1); batch 2 at 12825, 15005, 39182, 45663, 51442, 52289 pages: 0.991 (15.2), 1.001 (15.2), 1.041 (15.6), 1.066 (15.6), 1.058 (15.4), 1.068 (15.4); batch 4 at 6621, 12825, 15005, 39182, 45663, 51442 pages: 0.888 (26.4), 0.912 (27.1), 0.918 (27.2), 0.998 (27.7), 1.019 (27.3), 1.009 (28.0); batch 8 at 6621, 12825, 39182, 45663, 51442 pages: 0.97 (42.2), 0.984 (43.4), 1.005 (47.3), 1.012 (48.3), 1.014 (48.9); batch 16 at 6621, 12825, 15005, 39182, 45663, 51442, 52289 pages: 1.378 (76.0), 1.354 (79.7), 1.348 (80.5), 1.406 (84.0), 1.408 (85.5), 1.421 (85.6), 1.419 (85.8); batch 32 at 12825, 15005, 39182, 45663, 51442, 52289 pages: 0.956 (157.0), 0.97 (156.0), 0.979 (162.0), 0.988 (163.0), 0.991 (164.0), 0.996 (164.0); batch 64 at 51442, 52289 pages: 1.469 (213.0), 1.472 (213.0); batch 128 at 51442, 52289 pages: 1.667 (370.0), 1.672 (369.0); 27 of 41 below 1.05; the accuracy check stored with every size reads passed (fp8 paged MQA logits, 64 heads)
- E19 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] the older text, 61 sizes, 64 heads, page 64, preshuffled keys, one query token a request, 4097-page tables, full contexts, block tables drawn uniformly from the pool, baseline aiter's kernel; pairs are speedup (kernel µs); batch 1 at 105428, 109404, 111670, 111761, 115603, 119349, 120631, 123163, 262144 pages: 1.028 (9.87), 1.007 (10.0), 1.027 (9.96), 1.027 (9.88), 1.018 (9.88), 1.023 (9.89), 1.01 (10.0), 1.024 (9.85), 0.994 (10.2); batch 2 at 105428, 109404, 111670, 111761, 115603, 119349, 120631, 123163 pages: 1.104 (14.8), 1.076 (15.1), 1.095 (14.9), 1.079 (14.9), 1.112 (14.9), 1.093 (14.8), 1.076 (15.7), 1.068 (15.7); batch 4 at 105428, 109404, 111670, 115603, 119349, 123163 pages: 1.048 (28.4), 1.044 (28.6), 1.041 (28.5), 1.051 (28.4), 1.047 (28.6), 1.051 (28.6); batch 8 at 105428, 109404, 111670, 115603, 119349, 123163 pages: 0.998 (53.9), 1.005 (53.6), 1.01 (53.5), 1.004 (53.9), 1.001 (54.4), 1.0 (54.3); batch 16 at 105428, 109404, 111670, 111761, 115603, 119349, 120631, 123163, 262144 pages: 1.438 (94.3), 1.442 (89.0), 1.349 (93.5), 1.411 (94.0), 1.403 (94.0), 1.399 (94.2), 1.403 (94.5), 1.404 (95.3), 1.321 (103.0); batch 32 at 105428, 109404, 111670, 111761, 115603, 119349, 120631, 123163 pages: 1.034 (177.0), 1.026 (178.0), 1.035 (179.0), 1.036 (179.0), 1.032 (181.0), 1.034 (182.0), 1.029 (183.0), 1.022 (183.0); batch 64 at 105428, 111670, 111761, 115603, 120631, 123163, 262144 pages: 1.269 (256.0), 1.259 (261.0), 1.258 (261.0), 1.249 (264.0), 1.242 (267.0), 1.237 (269.0), 1.171 (335.0); batch 128 at 111670, 111761, 120631, 123163 pages: 1.707 (434.0), 1.708 (434.0), 1.705 (440.0), 1.7 (445.0); batch 256 at 111670, 111761, 120631, 123163 pages: 1.853 (798.0), 1.86 (798.0), 1.841 (815.0), 1.852 (813.0); 27 of 61 below 1.05; the accuracy check stored with every size reads passed (fp8 paged MQA logits, 64 heads)
