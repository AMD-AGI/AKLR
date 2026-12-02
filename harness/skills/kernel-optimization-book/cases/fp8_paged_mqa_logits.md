---
title: "fp8 paged MQA logits (DeepSeek-V4 indexer), 64 heads, page 64 — 16 fp8 16x16x128 MFMAs per page with the head sum kept in registers, a merge-free split over pages, and a band-sorted grid where requests share pool pages (from batch 64 on these pools)"
kind: case
ops: [mla, indexer_logits]
dtypes: [fp8]
regimes: ["one query token per sequence", "paged KV", "batch 1-4", "batch 8-32", "batch 64-256", "requests sharing pool pages"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3, run again on a second GPU, for § Result, the band path's block-table layouts, 512-page tables, logits past the last page, the small-batch body's pages in flight, the band count, the key-pool layout and accuracy, the grid structure and the floors (32-head kernels); measured N=1 for the batch-1 margin and the speedup from another ruler (§ Counter-signals) and the unverified records
measured:
  - {metric: "aiter's deepgemm_fp8_paged_mqa_logits time / this kernel's time, paired CUDA-graph replays with the cache flushed before each call, per size, pooled over the GPUs' runs", value: "both arms on the same tensors at two placements; at a 111,670-page pool: batch 1 no difference and 0.978, 2 1.078–1.080, 4 1.031–1.064, 8 1.022–1.025, 16 1.447–1.449, 32 1.029–1.038, 64 1.394–1.413, 128 1.649–1.683, 256 1.792–1.823, 512 1.074; at 262,144 pages batch 1 0.970–0.974, 16 1.410–1.422, 64 1.227–1.234; at 6,621 pages batch 1 0.910–0.940, 64 1.551–1.554", gpu: MI355X, workload: "64 heads, page size 64, preshuffled fp8 keys, one query token per request, full contexts; batch 1–512, 4097-page block tables", date: "2026-11-26"}
---

# fp8 paged MQA logits: whole pages per wave, no merge

One FlyDSL kernel for the DeepSeek-V4 indexer's fp8 paged MQA logits, `logits[b, t] = Σ_h weights[b, h] · relu(q[b, h] ·
k_t) · scale_t`, added for DeepSeek-V4-Flash with one query token per request, as in decode. "batch" is the number of
requests in a call.

This kernel is one structure of the op, request-major: a workgroup serves one request. All the code on this page is
for it. The other structure is page-major: a workgroup serves a range of pool pages and every block-table reference
to them. On 32-head kernels page-major was 1.06–2.42× as fast at batch 4–48 where requests share pages (r of 1.54
or more, § Mechanism), which this page's sizes reach from batch 32 up; at batch 1 it lost. It is not closed by this
page and was not built at 64 heads. Two 32-head kernels with a page-major path are
`sources/fp8_paged_mqa_logits/kernel_1.py` and `sources/fp8_paged_mqa_logits/kernel_2.py`.

Floors, measured on 32-head probe kernels and not on this 64-head kernel, at page 64 with a 50,264-page pool and
4845-page tables: one launch reads each distinct page once, computes every block-table reference and stores its logits.
That launch takes 9.30 us at batch 1, 57.1 us at batch 12 and 102.6 us at batch 48 *(field, E10)*. The faster of two 32-head
kernels shows no difference from it at batch 1 and runs 12% and 18% above it at batch 12 and 48 *(field, E10)*. Reading
each distinct page once, instead of each block-table reference, is 1.38× as fast at batch 12 (1.69 references per distinct
page) and 3.77× at batch 48 (4.67). At batch 1 (1.05 references per distinct page) the per-reference read was 6.5% faster:
it ran on 256 workgroups of 4 waves against 1024, so the grid weighs more there than the 5% of pages read twice
*(field, E10)*. Each kernel in a call costs a launch: one empty launch reads 4.07–4.18 us and two read 1.87–1.88× that,
so a prepass kernel, such as the band path's sort, adds about 3.5 us to a call on this ruler *(field, E10)*.

## Applies when

- The operands of aiter's `deepgemm_fp8_paged_mqa_logits` at page size 64 with preshuffled keys and 64 heads: q fp8 e4m3
  (batch, 1, 64, 128); the key pool uint8 (n_pages, 64, 1, 132), a page being 64 tokens × 128 fp8 values in aiter's 16 ×
  16 preshuffled tiles followed by 64 fp32 scales; fp32 weights (batch, 64); int32 `context_lens` (batch,) and int32
  `block_tables` (batch, max_blocks); fp32 logits (batch, max_seq_len) with max_seq_len = 64 · max_blocks. The pool's
  shape is only a byte count: a page is 8448 contiguous bytes, not 64 rows of 132. Read as the tiles above, torch
  logits match aiter's output at 92.59–93.59 dB SNR; read as per-token rows of 128 keys and a 4-byte scale, at
  −2.94 to −2.86 dB, and as a row-major page, at −1.43 to 0.91 dB *(field, E11)*. Check the layout this way for another
  page size or without `Preshuffle`.
- Sizes: batch 1, 2, 4, …, 256, each with 4 to 8 of eight recorded pool sizes (105428–123163 pages), and batch 1, 16 and
  64 with a 262,144-page pool (2.2 GB, one size per body), every one with 4097-page tables (262,208 logits per request):
  61 sizes. § Result times batch 1–256 at the 111,670-page pool, the three 262,144-page sizes, two DeepSeek-V4-Pro
  sizes and batch 512. A call may bring any pool size and table width: the kernel compiles for the call's exact (batch, table
  width, logits width, pool size) (§ Counter-signals).
- Accuracy: bounded, logits within an SQNR of 30 dB of the reference. This kernel reads 139.6–140.3 dB against
  aiter's output at batch 1, 4, 32, 64 and 256, pools of 1,024–262,144 pages and tables of 16–4097 pages *(field, E11)*.
- Yardstick: aiter's `deepgemm_fp8_paged_mqa_logits` (`aiter/ops/triton/attention/pa_mqa_logits.py`) with `Preshuffle`,
  `KVBlockSize` 64 and the logits' width as `max_model_len`; `ChunkK`, `WavePerEU` and the scheduling arguments stay at
  aiter's defaults. On gfx950 that function takes its Gluon kernel when Triton is 3.5 or later (read from the source;
  the Triton of the measuring image was not checked).
- This is the only kernel the book has for these 64-head operands, with none in another language. It is not the
  only structure for them (the paragraph under the title, § Mechanism). DeepSeek-V4-Pro's sizes of the same op, 41
  with pools of 6621–52289 pages, are not among the 61. Two of them, timed in § Result with a 6,621-page pool, split:
  batch 64 runs 1.55× as fast as aiter, batch 1 at 0.910–0.940 of aiter's speed *(field, E16)*.

## Counter-signals

- **The band path pays only when requests share pool pages: pick the body from the block table's layout, not from
  the batch.** What decides is the pages referenced per distinct page (r, § Mechanism) and how many of the 128 bands a
  request's pages fall in, which sets how many of its workgroups have work. Measured on this kernel's sort prepass +
  128-band body against the same source with the band path off (the slice body), batch 64 and 256, a 200,000-page pool,
  4097-page tables *(field, E7)*:
  - Pages shared (full contexts, tables uniform over the pool; r about 1.8 at batch 64 and 5.3 at 256, estimated): band
    296.1 against slice 346.8 us at batch 64 (1.17×) and 937.6 against 1455.9 us at 256 (1.55×); aiter 364.8 and
    1620.0 us. The timed sizes of § Result are this layout: at batch 256 their tables name 8.5–9.4 entries per pool page
    (estimated: 256 · 4097 over 123,163 to 111,670 pages).
  - Each request owning its pages, scattered over the pool (r = 1, contexts uniform in 8,192–49,152 tokens): at batch
    64 the slice body is faster, 54.4 against 62.1 us (aiter 61.3 us, no difference from the band body); at batch 256
    band and slice show no difference, 236.3 and 238.6 us, and band leads aiter (242.5 us) by 2.9%, a gain this small
    that can differ by GPU and is to be timed at the reader's own shape before it is relied on.
  - Each request owning one contiguous run of pages: the run lies in one or two of the 128 bands, so one or two
    workgroups walk the whole request, 64–128 busy workgroups on 256 CUs at batch 64 and 256–512 at 256 (estimated).
    Band 269.8 against slice 47.5 us at batch 64 (0.18 of its speed) and 413.3 against 232.3 us at 256 (0.56); aiter
    58.1 and 257.3 us. The band body is 4.3× slower here than on scattered pages at batch 64 and 1.75× at 256; the
    slice body reads 47.5 against 54.4 and 232.3 against 238.6 us.

  Band and slice outputs are bitwise equal inside the context *(field, E7)*. A serving allocator that hands each request
  contiguous pages is the last case; whether serving's tables look like the timed ones is not established, so time
  band against slice on a real block table before keeping the band path.
- **Carry the band path to another shape by r, and rebuild its grid there.** The batches in this page's tables are
  where its pools put r: 1.58–9.95 at batch 64–256 (§ Mechanism, estimated). A smaller pool reaches that r at a lower
  batch: a 6,621-page pool with 4097-page tables is at r 2.7 by batch 4 (estimated from the formula of § Mechanism).
  Time a page-ordered body from r of about 1.25, the lowest measured r at which (request, band) workgroups beat a
  wave a page on the 32-head kernels: at batch 24, 153.4 against 165.2 us at r 1.25, and 41.7 against 39.5 us at
  r 1.05 *(field, E8)*. The grid does not carry: 128 bands × batch behind a prepass launch was raced at 64 heads on
  this page's pools (§ Mechanism). At another head count, pool or batch race the band count again; a grid of whole
  rounds (`../attention/split_kv.md` §4) whose workgroups each take an equal share of the request's page-ordered
  list, ordered inside the launch, was not timed here.
- **Tables of 512 pages are slower than aiter.** At 512-page tables (32,768-token full contexts, a 111,670-page pool)
  the kernel runs at 0.834 of aiter's speed at batch 64 and 0.832 at batch 256 *(field, E14)*. Its 1024-page band
  threshold picks the slice body there. Forced on, the band body is 1.08× as fast as the slice body at batch 256, so the
  threshold is wrong there; at batch 64 it is 4.6% slower, a gap this small that can differ by GPU and is to be timed at
  the reader's own shape *(field, E14)*. Neither body serves short tables: time aiter at the call's table width first.
- **Batch 1 has the thinnest margin**: 1.046–1.110 over its nine pool sizes in one run *(field, E5)*. In a run of the
  kernel this one replaced, the size at 111670 pages read 1.024 *(field, E2)*. Which batch-1 sizes clear the bar (§
  Result) depends on the run.
- **Logits past a request's last page are not written.** Pages at or past ⌈context / 64⌉ are not visited; −inf is
  written only to the tokens past the context inside the last page. A reference that fills −inf up to `max_seq_len`
  differs there; the timed full contexts do not reach the difference. aiter does the same: with the output prefilled
  with NaN and contexts of 8,192–49,152 tokens, neither it nor any of this kernel's three bodies wrote any of the
  0.47–59.7 million logits past the last page at batch 2–256, and both wrote −inf to the tail inside the last page
  *(field, E15)*. A consumer that reads up to `max_seq_len` fills −inf there itself.
- **The scale is applied after relu and the head sum.** That equals the reference, which scales the keys before relu,
  only for non-negative scales; the timed inputs keep every byte of the pool below 0x40, so their scales are
  non-negative.
- **Scratch per shape, on the current device.** The build function allocates the band path's order and offsets buffers
  and a warm-up buffer with `device="cuda"`, the current device, while its cache key holds no device; scratch belongs on
  the device of an argument. The sort prepass rewrites every entry the band body reads before it reads it, but every
  call of a shape shares them, so two streams calling one shape at once would race.
- **Table widths not timed.** Every timed size is a 4097-page table, but a call may bring any width, and the split and
  the body are picked from it: under 1024 pages batch 64–256 take the slice body instead of the band path, and batches
  without a tuned slice count take an untuned one. Those were not measured with the ruler of § Result.
- **A shape compiles on its first call.** The compiled kernel is cached by the exact (batch, max_blocks, max_seq_len,
  n_pages), so a batch that has run at one shape is not warm at another: a pool size or table width first seen inside a
  CUDA graph capture compiles there. sglang runs each captured shape eagerly first (`../gemm/autotune.md` §6).
- **Code no timed size reaches**: the slice body's variant with compile-time slice bounds (the slice body is launched
  only at batch ≥ 8; batch ≤ 4 has a body of its own), and the tuned slice counts for batch 64, 128 and 256 (the band
  path sets its own split from 1024 pages).
- **Tuning numbers in the kernel's source comments** (2–4%, 12%, 3–12% and others) were not measured with the ruler of §
  Result and are not reproduced here.
- **Pool size.** Byte offsets are 32-bit (`page id · 8448` in `Int32`) inside one buffer descriptor per pool up to 2 GiB
  (254,200 pages); a larger pool gives each page its own descriptor, which a comment in the source puts at about 4 % at
  batch 1 (not measured with the ruler of § Result). The 262,144-page sizes take that path.
- **A number from another ruler.** The change that added the batch ≤ 4 body was reported with batch 1, 2 and 4 as 1.7×,
  2.1× and 2.2× faster than aiter on another timer of CUDA-graph replays *(field, E3)*; the lower bounds of an earlier
  run for that build at those sizes were 1.041–1.101, 1.211–1.284 and 1.272–1.372 *(field, E1)*. What makes the gap is
  not established (`../pitfalls/speedup_from_another_ruler.md`).

## Mechanism

**Request-major or page-major: pick it from the sharing ratio first.** This kernel is request-major: a workgroup
serves one request, so a page that k requests reference is loaded k times unless the re-read hits in L2 (the band path
below exists for that). A page-major grid gives a workgroup a range of physical pages and serves every block-table
reference to them. The sharing ratio decides between the two, not the batch: r = page references / distinct pages of
the call, for block tables drawn uniformly from the pool r = B·M / (P·(1 − e^(−B·M/P))) at batch B, table width M and
P pool pages. Measured on 32-head kernels at page 64, not on this 64-head kernel *(field, E8)*:

| Batch | Pool (pages) | Table (pages) | r | Page-major | Request-major, a wave a page | Request-major, (request, band) workgroups |
|---|---|---|---|---|---|---|
| 1 | 1,200 | 4845 | 4.11 | 9.80 us | 8.50 us | |
| 4 | 250,000 | 4845 | 1.04 | 45.0 us | 31.9 us | |
| 4 | 4,845 | 4845 | 4.08 | 19.2 us | 24.2 us | |
| 8 | 250,000 | 4845 | 1.08 | 74.5 us | 59.7 us | |
| 8 | 10,000 | 4845 | 3.96 | 29.6 us | 47.3 us | |
| 24 | 250,000 | 1024 | 1.05 | 60.0 us | 39.5 us | 41.7 us |
| 24 | 250,000 | 4845 | 1.25 | 172.7 us | 165.2 us | 153.4 us |
| 24 | 20,000 | 4845 | 5.83 | 58.0 us | 141.0 us | 70.1 us |
| 48 | 250,000 | 4845 | 1.54 | 295.9 us | 312.5 us | |
| 48 | 12,000 | 1024 | 4.17 | 40.1 us | 61.6 us | |

At batch 4–24 request-major is 1.24–1.51× as fast at r 1.04–1.08; at r 1.25 the (request, band) kernel is 1.12× as
fast as page-major and the plain one 4.0% faster, a gap this small that can differ by GPU and is to be timed at the
reader's own shape before it is relied on. Page-major is 6.4% faster
at r 1.54 and 1.26–2.42× as fast at r 3.96–5.83, so the crossover lies between r 1.25 and 1.54 *(field, E8)*. It is
above 1 because page-major streams its bytes more slowly: at batch 24, r 1.25, it reads 749 MiB of distinct pages at
4.5 TB/s, where request-major reads r times as many bytes at 5.9 TB/s. A pool that fits the 256 MiB MALL does not
rescue request-major: at 161 MiB and r 5.83 it takes 141.0 us against page-major's 58.0. Batch 1 is the exception:
page-major's fixed cost loses at r 4.11, 9.80 against 8.50 us *(field, E8)*. At this page's sizes r is about 1.01–1.16
at batch 1–8, 1.13–1.34 at 16, 1.27–1.75 at 32 and 1.58–9.95 at 64–256 over pools of 105,428–262,144 pages (estimated
from the formula). From batch 32 up, time a page-major grid against this one; it was not measured at 64 heads. What
each structure fetches per reference moves with the heads: a request-major workgroup keeps the query and fetches
the page, 8448 B; a page-major one keeps the page and fetches the query, heads × 128 B, 4 KiB at 32 heads, 8 KiB at
64 and 16 KiB at 128 (estimated). The crossover above was measured at 32 heads, where the query is half a page;
above 32 heads it is open, so time page-major against this kernel with its visits ordered by page id (the band
path below), not only against the plain slices. The
rest of this section, from **One page, one wave** on, is the request-major kernel's code; none of it is a page-major
grid. What a first page-major build has to get right, as far as this page measures it: the queries at hand (next
paragraph), its fixed cost at batch 1, and its slower byte stream, which is why it wins only from r of about 1.5. What
it costs at 64 heads beyond that is not measured.

A page-major workgroup serves many requests per page, so it needs their queries at hand. In one 32-head page-major
kernel, staging the queries in LDS was faster than loading each reference's query from global memory at every place
measured, and the gain grows with r *(field, E9)*: 1.26–1.34× as fast at r 2.57–4.67 (batch 4 on a 4,845-page pool,
batch 24, 36 and 48 on a 50,264-page pool), 6.5% faster at r 1.44 (batch 8) and 3.9% at r 1.54 (batch 48 on a
250,000-page pool), the last a gain this small that can differ by GPU and is to be timed at the reader's own shape
before it is relied on *(field, E9)*. A query is heads × 128 fp8 bytes,
4 KiB at 32 heads and 8 KiB at 64. So 160 KiB of LDS holds at most 40 requests' queries at 32 heads and 20 at 64
(10 at 128), less the reference lists (estimated). That kernel stages every query beside 3072-entry reference
lists up to batch 24, and writes them over the scan's lists up to batch 36. At batch 48 it stages 35 of 48 and
loads the rest from global memory (read from its source).

**One page, one wave.** A page holds token t, dim d at byte (t // 16) · 2048 + (d // 16) · 256 + (t % 16) · 16 + d % 16,
so two 16-byte loads give a lane the 32 contiguous dims of one token that a 16x16x128 fp8 operand takes (the preshuffled
operand of `../gemm/datapath.md` §10). Per page a wave issues one 4-byte scale load per lane and eight 16-byte key loads
per lane, then 16 `mfma_scale_f32_16x16x128_f8f6f4`: four 16-token tiles × four 16-head groups, A = q, B = keys, unit
E8M0 scales (127) (`../attention/mfma_layout.md` §8, `../gemm/mainloop.md` §5; FlyDSL spelling: `../flydsl/attention.md`
§ mfma_layout §8). C holds one token per lane and four heads per lane group. The request's query (64 heads × 128 fp8)
and weights stay in registers for the workgroup's life.

```python
# one page's loads; lane = thread % 64, r = lane % 16, g = lane // 16; pid is the page id
kv_rs, pbase = kv, pid * _PAGE_BYTES  # _PAGE_BYTES = 8448: 8192 key bytes, then 64 fp32 scales
if live is not None:  # a look-ahead past the slice: aimed past the descriptor's num_records, so dropped
    pbase = live.select(pbase, fx.Int32(kv_bytes))
page_scale = fx.Float32(  # lane l loads the scale of token l of the page
    rocdl.raw_ptr_buffer_load(
        T.f32, kv_rs, pbase + (_KEY_BYTES + lane * 4), zero_i32, aux=cpol
    )
)
kfrags = []
for j in range_constexpr(4):  # token tile j: two 16-byte loads give the lane 32 dims of token 16 * j + r
    koff = pbase + (j * 2048 + g * 512 + r * 16)
    klo = fx.Vector(
        rocdl.raw_ptr_buffer_load(T.i32x4, kv_rs, koff, zero_i32, aux=cpol)
    )
    khi = fx.Vector(
        rocdl.raw_ptr_buffer_load(T.i32x4, kv_rs, koff + 256, zero_i32, aux=cpol)
    )
    kfrags.append(klo.shuffle(khi, [0, 1, 2, 3, 4, 5, 6, 7]))
```

**Head sum in registers, no LDS.** relu, × weight, accumulated over the four head groups with fma (the first group
peeled, so no `+ 0.0`), summed over the lane's four heads, then over the four lane groups with `permlane16_swap` and
`permlane32_swap`: a fixed tree, no atomics. A `sched_barrier(0)` between token tiles keeps one tile's results live at a
time (`../attention/registers_occupancy.md` §4). Lane group g keeps tile g, so lane l holds token l of the page; it
multiplies by that token's scale, writes −inf past the context, and the wave stores the page's 64 logits as one
256-byte non-temporal store (`../gemm/epilogue.md` §5).

```python
tiles = []
for j in range_constexpr(4):  # one token tile at a time
    rocdl.sched_barrier(0)
    kfrag = kfrags[j]
    total = None  # the first head group is peeled: a zero seed leaves `x + 0.0` adds fp32 cannot fold
    for hg in range_constexpr(4):  # 16 heads per MFMA, A = q, B = keys, unit E8M0 scales
        acc = fx.Vector(
            rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                T.f32x4,
                [qfrag[hg], kfrag, zero4, 0, 0, 0, unity, 0, unity],
            )
        )
        relu = fx.Vector(acc.maximumf(zero4))
        total = (
            relu * wfrag[hg] if total is None else _fma4(relu, wfrag[hg], total)
        )
    tiles.append(_lane_group_sum(total.reduce("add")))  # two permlane swaps: sum over the four lane groups
value = tiles[0]
for j in range_constexpr(1, 4):
    value = (g == j).select(tiles[j], value)  # lane group g keeps tile g: lane l holds token l
value = value * page_scale  # the scale after relu and the head sum
token = pos * _PAGE + lane
value = (token < context).select(value, fx.Float32(float("-inf")))
out_rs = _rsrc(  # the page's own descriptor: a row of logits may pass 4 GB
    out, (fx.Int64(b) * max_seq + fx.Int64(_uniform(pos)) * _PAGE) * 4, _PAGE * 4
)
rocdl.raw_ptr_buffer_store(  # 64 lanes × 4 B, non-temporal
    fx.as_ir_value(value),
    out_rs,
    fx.as_ir_value(lane * 4),
    fx.as_ir_value(zero_i32),
    aux=ir.IntegerAttr.get(ir.IntegerType.get_signless(32), _CPOL_NT),
)
```

**A split over pages with no merge.** A logit depends on one page, so workgroups split each request's table into
disjoint page ranges and each wave takes every fourth page of its range; nothing is combined (`../attention/split_kv.md`
§5: an output that is not a reduction splits with zero merge). The host picks one of three bodies from the batch:

| Batch | Body | Grid | How a wave gets its next page |
|---|---|---|---|
| 1, 2, 4 | small-batch body | 512 workgroups: 512, 256 or 128 slices × batch | Slice bounds from the compile-time table width, clamped to the request's page count, so the table read does not wait for `context_lens`; one dword load per lane holds the slice's 9, 17 or 33 page ids in one VGPR, read per page with `v_readlane_b32`; the next page's nine loads are issued before the current page's MFMAs (two pages in flight), the look-ahead past the slice aimed past the descriptor's `num_records`, where it is dropped; keys and scales loaded `nt` |
| 8, 16, 32 | slice body | 256, 256 or 128 slices × batch: 2048, 4096, 4096 workgroups (batch 8's from the untuned slice count) | Slice bounds from the runtime page count; the next page id is loaded at the top of each iteration, pinned there with `sched_barrier(0)` and carried across the loop |
| 64, 128, 256 | sort prepass, then band body (tables of 1024 pages or more, the packed (page id, position) word within 31 bits and n_pages · 128 < 2^31; otherwise the slice body) | batch prepass workgroups, then 128 × batch | The prepass buckets the request's table by band = page id · 128 // n_pages (LDS histogram with LDS atomics, Hillis–Steele scan, scatter of packed (page id, position) words into an order buffer, band bounds into an offsets buffer); workgroup (request, band) walks its bucket, request index fastest, and its block index is relabelled so XCD c takes the bands ≡ c mod 8 |

The batch keys of the table are this kernel's, not a rule: its pools put r at 1.58–9.95 from batch 64 (above). Carry
the band path to another shape by r (§ Counter-signals).

**Size the slices in pages a wave walks, against what a wave loads before its first page.** Every wave keeps the
whole query in registers, heads × 128 B: 4 KiB at 32 heads, 8 KiB at 64, about one page, and 16 KiB at 128
(estimated). At 512 slices of a 4097-page table a wave walks two pages, so it loads one page's worth of query for
two pages of keys; the same table at twice the heads doubles that share (estimated). Two ways to pay less, neither
timed on this kernel: fewer, longer slices, down to one round of one workgroup per CU, and one copy of the query
per workgroup in LDS, which also frees the query's registers (32 VGPRs at 64 heads, estimated; aiter's FlyDSL
32-head kernel keeps query and weights in LDS, `../attention/schedule_sync.md` §10). Race both at your head count:
on a 32-head Gluon logits kernel more splits kept gaining up to 6 workgroups per CU (`../attention/split_kv.md` §5).

The batch ≤ 4 body keeps two pages in flight: the next page's nine loads go out before this page's MFMAs, and the
look-ahead past the slice is dropped through the descriptor bound of `../gemm/datapath.md` §8. Whether that pays is
decided by the pages a wave walks (table pages / slices per request / 4 waves) and the workgroups per CU, and every gap
measured is small. Against the same body with one page in flight, 64 heads, a 111,670-page pool, full contexts
*(field, E12)*:

- 1–2 pages a wave: one page in flight is faster, by 2.8% at batch 1 with 4097-page tables (this kernel's own batch-1
  size), 3.6% at batch 1 with 1024-page tables and 3.5% at batch 4 with 1024-page tables.
- 4–8 pages a wave, 512 workgroups (2 per CU): two pages are faster, by 3.6% at batch 2 with 4097-page tables and 2.6%
  at batch 1 with 16,384-page tables; batch 4 with 4097-page tables shows no difference.
- 16 pages a wave, 1024 workgroups (4 per CU), batch 4 with 16,384-page tables: no difference.

Gaps of 2.6–3.6% can differ by GPU: time one page in flight against two at the reader's own pages a wave before choosing.
The one-page loop also frees the 33 VGPRs the look-ahead carries. `../attention/schedule_sync.md` §10 found the same
on split-KV producers with few query rows per head: a prologue depth of 2 paying on some grids and losing on others.

```python
# small-batch body: the slice's page ids in one VGPR, lane l holding position wg_base + l
wg_base = _cut(sp, max_blocks, split)  # sp * max_blocks // split: needs no context length
pids = fx.Int32(
    rocdl.raw_ptr_buffer_load(T.i32, bt_rs, (wg_base + lane) * 4, zero_i32)
)
hi = _cut(sp + 1, max_blocks, split)
stop = (hi < npages).select(hi, npages)  # npages from context_lens: only the loop bound waits for it
pos0 = wg_base + wave
kf0, ps0 = _issue_page(  # the wave's first page: the nine loads above, with `nt`
    ctx, _readlane(pids, pos0 - wg_base), pos0 < stop, _KEY_CPOL
)
for page, state in range(
    wg_base + wave, stop, _WAVES, init=list(kf0) + [ps0]
):
    pos = fx.Int32(page)
    cur = [fx.Vector(fx.as_ir_value(state[j])) for j in range(4)]
    cur_scale = fx.Float32(fx.as_ir_value(state[4]))
    ahead = pos + _WAVES
    nkf, nps = _issue_page(  # the next page's loads go out before this page's MFMAs
        ctx, _readlane(pids, ahead - wg_base), ahead < stop, _KEY_CPOL
    )
    # Pin the look-ahead burst above this page's compute: left alone the
    # scheduler sinks it below the tile barriers and the pipeline
    # collapses back to one page in flight.
    rocdl.sched_barrier(0)
    _page_compute(ctx, cur, cur_scale, pos)
    yield list(nkf) + [nps]
```

The band path puts co-resident
workgroups on a few bands of the pool and keeps a band on one XCD (`../attention/grid_dispatch.md` §2,
`../gemm/schedule_and_locality.md` §2). The prepass's LDS atomics fix only the order of entries inside a
bucket, which changes which wave computes a page, not any value. The band count sets the grid, bands × batch
workgroups. At a 111,670-page pool, 4097-page tables and full contexts, 128 bands are 1.15× as fast as 64 at batch 64
(8192 against 4096 workgroups on 256 CUs) and 1.21× at batch 256; against 256 bands they show no difference at batch
64 and are 2.4% faster at batch 256, a gap this small that can differ by GPU and is to be timed at the reader's own
shape before it is relied on *(field, E14)*.

```python
# sort prepass, per page of the request: count, then scatter, by band = page id * split // n_pages
_lds_atomic_add(hist.h, (pid * split) // n_pages, one_i32)
...
slot = _lds_atomic_add(hist.h, (pid * split) // n_pages, one_i32)
rocdl.raw_ptr_buffer_store(  # the packed (page id, position) word, into the request's bucket
    fx.as_ir_value(pid + ii * _PSZ),
    ord_rs,
    fx.as_ir_value(slot * 4),
    fx.as_ir_value(zero_i32),
)

# band body, grid (batch, split): the low three bits of block_idx.x pick the XCD; with xcd_s = 1 and
# xcd_a = 8 they move from the request axis to the band axis, so XCD c takes the bands that are c mod 8
_c = fx.block_idx.x % 8
_blk = fx.block_idx.x // 8
_spy = fx.block_idx.y
b = _blk * 8 + (_c % xcd_s) * xcd_a + _spy % xcd_a  # request
sp = (_spy // xcd_a) * xcd_a + _c // xcd_s  # band
```

**Compile and launch.** The build function is a module-level `functools.cache` on (batch, max_blocks, max_seq_len,
n_pages, page size, preshuffle); it allocates the order and offsets buffers once per shape and calls `flyc.compile`,
which runs the launch once, here with zeroed context lengths so no page is walked (`../flydsl/attention.md` §
measurement §6). The entry point calls the compiled object with raw addresses, the form that section recommends for hot
calls.

**What a wave does before its first page.** At batch 1 the kernel reads 10.39 us (§ Result) against 4.07–4.18 us
for an empty launch (the floors under the title), and a third of the bytes a wave loads there are the query (above,
estimated), so the prologue counts. Three things shorten it, none timed on this kernel: preload the pointer
arguments into SGPRs (`../flydsl/gemm.md` § small_m §6; on a bf16 GEMM it was 2.2–3.8% faster at m 8–64 and no
different at m 1 and 128, gains small enough to differ by GPU, `../flydsl/kernels/flydsl_authoring_method.md` E14);
keep the shape scalars compile-time constants of the per-shape build; and issue the first page-id and key loads
before anything they do not depend on, as the batch ≤ 4 body does for `context_lens` (table above).

## Result

The yardstick at every size is aiter's kernel, called as in § Applies when; the ratio is aiter's time over this
kernel's, CUDA-graph replays with the cache flushed before each call, 3 processes of 16 rounds, 64 heads, page 64,
4097-page tables, full contexts. Both arms read the same tensors, at two placements in memory (allocated after 0 and
after 4 GiB of other allocations). At a 111,670-page pool, one of the recorded pool sizes of every batch *(field, E13)*:

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| Body | small | small | small | slices | slices | slices | band | band | band |
| Workgroups | 512 | 512 | 512 | 2048 | 4096 | 4096 | 8192 | 16,384 | 32,768 |
| aiter / kernel, 0 GiB / 4 GiB placement | no difference / 0.978 | 1.078 / 1.080 | 1.031 / 1.064 | 1.022 / 1.025 | 1.449 / 1.447 | 1.038 / 1.029 | 1.413 / 1.394 | 1.683 / 1.649 | 1.823 / 1.792 |
| Kernel time, 0 GiB placement | 10.39 us | 15.42 us | 27.49 us | 52.66 us | 94.16 us | 175.4 us | 262.0 us | 442.2 us | 809.6 us |

The band body wins by a wide margin, 1.39–1.82 at batch 64–256, where the tables share pages most (r, § Mechanism).
Batch 2 wins by 7.8–8.0% and batch 4 by 6.4% at one placement. Batch 4 at the other (3.1%), 8 (2.2% and 2.5%) and 32
(3.8% and 2.9%) win by gaps this small that they can differ by GPU and are to be timed at the reader's own shape before
they are relied on. At batch 1 the two show no difference at one placement and aiter is 2.2% faster at the other, a gap
of the same small size *(field, E13)*. The lead at batch 16 is
aiter's time, not a body of this kernel: aiter reads 53.9, 136.3 and 182.2 us at batch 8, 16 and 32, this kernel 52.7,
94.2 and 175.4 us *(field, E13)*. Where the same tensors sit in memory moves the ratio by up to 3% (batch 4: 1.031
against 1.064); the kernel against itself reads 0.9996 *(field, E13)*.

The kernel is not faster than aiter at every size. Off the 111,670-page pool *(field, E16)*:

- 262,144 pages (one descriptor per page, § Counter-signals): batch 1 0.974 and 0.970, aiter faster by a gap this
  small that it can differ by GPU; batch 16 1.422 and 1.410; batch 64 1.227 and 1.234. Batch 1 reads 10.30 us, the
  same as at 111,670 pages.
- 6,621 pages (56 MB, inside the 256 MiB MALL; a DeepSeek-V4-Pro size): batch 1 0.910 and 0.940, aiter faster;
  batch 64 1.551 and 1.554, more than at 111,670 or 262,144 pages.
- Batch 512, past the band body's batches, takes the slice body: 1.074 at both placements, against 1.79–1.82 at 256.
- 512-page tables (32,768-token contexts) at batch 64: 0.805 and 0.813, aiter faster (§ Counter-signals).

Every timed size reads an SNR of 30 dB or more against aiter's output *(field, E13)*. Below batch 64, at a pool that
fits the MALL, or with tables under 1024 pages, time the kernel against aiter at your own batch, pool and block table
before serving it.

The runs of E1, E2 and E5 used FlyDSL 0.3.2, not the FlyDSL of the image they ran in
(`../pitfalls/measured_a_different_build.md`).

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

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
