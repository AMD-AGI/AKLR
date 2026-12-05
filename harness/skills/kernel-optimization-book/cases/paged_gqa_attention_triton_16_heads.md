---
title: "GQA attention over a paged bf16 KV cache in plain Triton, 16 query heads on 2 KV heads, head dim 64, one or up to 8 query tokens a request — a split-KV producer and a two-pass merge launch, the split read from a per-batch table; 7 query tokens under a 2047-token window weakest at batch 98–122, where a table row halves the segments"
kind: case
ops: [attention]
dtypes: [bf16]
regimes: ["batch 1-128, 7 or 8 query tokens per request", "batch 1-98, one query token per request", "paged KV, contexts up to 32768 tokens", split-kv, gqa, "sliding window 2047"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups and times, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's Triton `unified_attention`, as stored with each kernel, one run per kernel", value: "8 query tokens: 0.987–2.961 with no window, 0.869–2.014 with window 2047; 7 query tokens, window 2047: 0.86–1.479, 32 of 128 sizes under 1 (§ Counter-signals)", gpu: MI355X, workload: "16 query heads on 2 KV heads, head dim 64, 16-token blocks, a 65,536-block pool, 2048-block tables, batch 1–128 with 7 or 8 query tokens a request", date: "2026-12"}
  - {metric: "speedup over aiter's `paged_attention_v1`, as stored with the kernel, one run", value: "1.031–1.324; 10 of the 77 sizes from 1.00 to under 1.05 and none under 1", gpu: MI355X, workload: "one query token a request, 16 query heads on 2 KV heads, head dim 64, 16-token blocks, a 65,536-block pool, 2048-block tables, no window, 77 batch sizes from 1 to 98", date: "2026-12"}
---

# GQA attention over a paged bf16 KV cache in plain Triton (16 query heads on 2 KV heads, head dim 64)

Four plain-Triton kernels on two source texts for vLLM's attention over its paged KV cache when a request brings few
query tokens: 16 query heads on 2 KV heads, head dim 64, 16-token blocks, bf16. `kernel_1.py` serves up to 8 new
tokens a request, causal, with or without a 2047-token window (three kernels: 8 tokens with no window, 8 and 7 with
the window, byte for byte one text); `kernel_2.py` one token a request. Both are one design: a producer whose
programs each run an online softmax over one segment of one request's keys into fp32 partials, a merge launch, and
a per-batch table that says how a request is cut. Other paged cases:
[cases/fp8_paged_mqa_logits](fp8_paged_mqa_logits.md), [cases/mla_causal_bf16_fixed_rows](mla_causal_bf16_fixed_rows.md)
(no split, a counter-example), [cases/mla_cprr_split_kv](mla_cprr_split_kv.md); plain `tl.*`:
[triton/authoring](../triton/authoring.md) §2.

| File under `sources/paged_gqa_attention_triton_16_heads/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Triton (plain `tl.*`), up to 8 query tokens a request, window 2047 or none: 64 rows per (request, KV head, segment), segments from a per-batch table, a merge launch; 16 query / 2 KV heads, head dim 64; batch 1–128 | 244 |
| `kernel_2.py` | Triton (plain `tl.*`), one query token a request: a request's 16 heads over both KV heads in one program, fixed-size segments from a per-batch table, a merge launch; 16 query / 2 KV heads, head dim 64; batch 1–98 | 165 |

## Applies when

- **Op, several query tokens.** Request i owns query rows `cu_seqlens_q[i]` to `cu_seqlens_q[i + 1]` and the first
  `seqused_k[i]` tokens its `block_table` row names, its new tokens last. Query j of n new tokens sits at
  `seqused_k[i]` − n + j and reads the tokens at or before it; with `window_size[0]` = w ≥ 0 only those at most w
  before it. Query head h reads KV head h // 8; logit = q · k × `softmax_scale`.
- **Op, one query token.** Query head h of request i reads KV head h // 8 of the first `context_lens[i]` tokens of
  its `block_tables` row, with `sliding_window` > 0 only the last `sliding_window`; logit = q · k × `scale`.
- **Operands.** q bf16 (query rows × 16 × 64) and `out` of its shape; K and V bf16 (blocks × 16 tokens × 2 heads ×
  64), strided views of vLLM's (blocks, heads, tokens, 128) cache, a block 8 KiB contiguous; block table int32
  (batch × width); lengths int32; query offsets int32 (batch + 1).
- **Baseline.** aiter's Triton `unified_attention` (several tokens; `max_seqlen_k` the table's width in tokens) and
  aiter's `paged_attention_v1` (one token; partitions of 256 tokens, unit KV scales), as vLLM's `ROCM_AITER_FA`
  backend calls them.
- **Sizes.** Batch 1–128 with 7 or 8 query tokens in every request (384 sizes); 77 batch sizes from 1 to 98 with one
  token. Every size: a 65,536-block pool, 2048-block tables (32,768 tokens), scale 0.125, contexts uniform up to
  32,768, block ids uniform over the pool with repeats.
- **Accuracy.** `bounded`: atol = rtol = 1e-2 against float32 ([triton/numerics](../triton/numerics.md) §1); all
  461 stored sizes read passed. Triton 3.8 or later.

## Counter-signals

Stored speedups *(field, E1, E2, E3, E4)*; "the baseline's time" below is stored speedup × stored time, an
estimate, not a measured time (a stored speedup is a bound over paired rounds, [triton/tuning](../triton/tuning.md)
§1).

- **7 tokens, window, batch 98–122: 0.86–0.886 (lowest 0.86 at 101, 105 and 113). Time the window table's 4-segment row
  against its 2-segment row at batch 98.** At batch 98 the table goes from 4 segments a request and `num_stages` 1
  to 2 segments and `num_stages` 3 (§ Code 4): the producer falls from 776 programs to 392 and the time rises from
  32.1 to 37.5 µs (7 tokens) and 32.6 to 38.4 µs (8 tokens) *(field, E2, E3)*. The row was not timed against 4
  segments. The 7- and 8-token kernels run the same code (`BLOCK_Q` 8 for both) and store times within 1.0 µs at
  125 of 128 batches; what differs is the baseline: 32.3–34.6 µs with 7 tokens at batch 98–122, the last sizes
  before its step at 123, and 56.8–58.7 µs with 8 tokens at 98–128, where the 8-token kernel stores 1.476–1.501.
- **7 tokens, window, batch 9, 79 and 86–122 under 1.05 (also 1.056 at 17): read the ratio beside both arms' times.**
  The 8-token kernel, the same code, stores 1.162, 1.942, 1.476–1.818 and 1.389 there. The baseline's time steps up at
  batch 9, 17, 33 and 65 with 8 tokens (13.3 → 15.9, 16.7 → 22.4, 25.6 → 28.7, 30.9 → 45.2 µs) and at 10, 18, 35
  and 123 with 7 (13.2 → 15.8, 16.5 → 21.8, 24.7 → 28.7, 34.0 → 56.0 µs; estimated)
  ([attention/measurement](../attention/measurement.md) §8). What changes in the baseline was not read.
- **Window, batch 86–97: 0.998–1.016 with 7 tokens (0.998–0.999 at 89, 91 and 93).** Both windowed kernels store
  1.3–1.5 µs more from batch 86 (29.5 → 30.8 µs with 7 tokens, 29.5 → 31.0 with 8), a step the source does not show:
  the table's row runs from 65 to 97 and the launch grows by 8 programs.
- **Window, batch 1, 2, 4, 5: 0.869–0.975 in both kernels (batch 3 and 8: 1.01–1.047).** These are the two fixed-count
  rows: 64 segments of 32-token chunks, and 32 segments of 32-token tiles. A context covering the window walks 65 or 66
  chunks, so 33 of the 64, or 22 of the 32, programs per (request, KV head) have keys; the rest return at once. The
  producer is 128, 256, 258, 256 and 320 programs at batch 1 to 5 on 256 CUs, of which 66, 132, 198 or 204, 176 and 220
  have keys (computed from § Code 2). Batch 4–5 stored 13.4–13.8 µs, more than batch 6–7 on the next row (12.0–12.5 µs).
  The stored 10.6–13.8 µs at batch 1–8 are two launches; a profiling clock reads about 4 µs for an empty launch, as
  the ruler's earlier tracer that stored them did; since the tracer signals only the timed kernels an empty one reads
  about 2.2 µs, more with the grid ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md) E9). On a
  Triton kernel of this op, shape and window the grid card measured 0.27× of the speed the kept keys predict from the
  unwindowed call at batch 8 and 0.70× at batch 64 ([attention/grid_dispatch](../attention/grid_dispatch.md) § Route here when).
- **No window, batch 1: 0.987** (16.3 µs; batch 2 also under 1.05, 1.048): 128 segments a request, 256 producer programs, 128
  merge programs each reading up to 128 partials.
- **No window, the program-count rows store steps in time**: 102.0 → 122.0 µs at batch 39 → 40 (16 → 6 segments),
  128.0 → 176.0 at 56 → 57 (8 → 4), 252.0 → 337.0 at 111 → 112 (4 → 2); 142.0 → 113.0 at 47 → 48. With 2 segments a
  32,768-token request is two programs of 128 tiles each, the longest request has the longest programs, and the
  speedups there are still 1.303–1.911. One chunk size for all rows took 9–25% off per-row chunk sizes on a FlyDSL
  MLA kernel ([attention/split_kv](../attention/split_kv.md) §4); not built here.
- **One token: 10 of 77 sizes under 1.05, none under 1, all at batch 39 or more** (1.031–1.046 at 39, 40, 71, 74, 78,
  80, 81, 83, 89, 98; every size from batch 78 up). All 10 use one warp: the row from batch 24 (2 of them) differs from
  the one before in `num_warps` alone (2 → 1). None is on the row from 44 (1.065–1.157), whose 12 tiles a segment need
  86 segments for the table's width while the grid launches 128 a request; 8 on the last row, 16 tiles a segment from
  batch 56. A call names about batch × 8 MiB of K and V, 312 MiB at batch 39 and 512 MiB, the pool, at 64
  (estimated). Both texts take the request from `tl.program_id(0)`, unrotated (cards timed tiles a segment and a
  rotation: § Result).
- **One token from batch 24: only 28, 32, 48 and 64 store 1.13 or more (1.165, 1.255, 1.157, 1.198), where the
  baseline's time jumps** to 57.8, 69.4, 84.7, 115.0 µs against 47.5–49.6, 54.9–59.2, 75.1–82.4 and 88.7–94.2 beside
  them (estimated).
- **Untimed**: requests under 7 tokens; `kernel_2.py`'s window; block locality ([attention/split_kv](../attention/split_kv.md)
  §7; contexts span the whole range, unlike [pitfalls/degenerate_points](../pitfalls/degenerate_points.md)); from batch
  147 `kernel_1.py`'s one-segment, one-launch branch ([triton/tuning](../triton/tuning.md) §14).
- **The entries ignore** `causal`, `softcap`, descales, `window_size[1]` (`kernel_1.py`) and `alibi_slopes`,
  `logits_soft_cap`, the cache dtype and layout (`kernel_2.py`, which checks nothing); `kernel_2.py` lays a tile out
  for two KV heads: more are silently not read.
- **No stored value**: one token at batch 25, 41, 49, 54, 59, 77, 79, 82, 84–88, 90–97 and above 98; several tokens
  above batch 128, 1–6 tokens, another window; fp16 (not rejected), any other shape.

## Mechanism

- **Producer.** A program walks one segment in tiles: block ids from the table row, `tl.dot` for the scores, −inf
  where a row may not read, a running max guarded against −inf, `tl.math.exp2` on scores × scale × log2 e, the fp32
  accumulator rescaled by `exp2(old max − new max)`, P in bf16 through `tl.dot` with V (§ Code 1, 5;
  [attention/softmax](../attention/softmax.md) §2, §6.2; [triton/attention](../triton/attention.md) §2).
- **Segments are cut on the device**, so the grid depends on shapes only ([triton/authoring](../triton/authoring.md) §8).
- **Partials and merge.** Per (query row, head, segment) 64 fp32 values and (max, sum) in `torch.empty` buffers; an
  empty segment writes nothing and the merge recomputes how many have keys (§ Code 3). Two-pass merge, guarded for
  an empty row, at most 4096 partial values a program ([attention/split_kv](../attention/split_kv.md) §1). No
  program waits for another, no atomic (§2, §3 there).

**`kernel_1.py`.** A program is (request, KV head, segment) with `BLOCK_Q` × `GROUP` = 8 × 8 = 64 rows, so a K and V
tile serve all of them; 7 tokens run the 8-token binary with 8 rows masked. A request's walk (from 0, or under a
window from its first query − window rounded down to a chunk) is cut into `NUM_SEG` segments of ⌈chunks /
`NUM_SEG`⌉ chunks: the batch fixes the segment count, the request the length (§ Code 2). Scores are masked only
where a tile crosses an edge. The table gives per first batch the tile, chunk, `num_stages`, and a segment count or
a program count (segments = `round(programs / (batch × KV heads))`; § Code 4). No window, 8 tokens *(field, E1)*:

| Batch | Tile, tokens | `num_stages` | Segments a request | Producer programs | Merge programs | Stored speedup | Stored time, µs |
|---|---|---|---|---|---|---|---|
| 1–5 | 64 | 1 | 128 | 256–1280 | 128–640 | 0.987–1.536 | 16.3–24.6 |
| 6–7 | 64 | 2 | 43, 37 | 516, 518 | 768, 896 | 1.697–1.756 | 27.8–30.5 |
| 8–15 | 128 | 1 | 32 | 512–960 | 512–960 | 1.458–2.423 | 33.8–49.0 |
| 16–20 | 128 | 1 | 16 | 512–640 | 512–640 | 1.571–1.907 | 59.2–63.9 |
| 21–22 | 256 | 1 | 12 | 504, 528 | 672, 704 | 1.83–2.02 | 61.3–66.1 |
| 23–31 | 128 | 1 | 16 | 736–992 | 736–992 | 2.014–2.541 | 62.1–81.5 |
| 32–39 | 64 | 1 | 16 | 1024–1248 | 1024–1248 | 1.952–2.317 | 85.4–102.0 |
| 40–47 | 128 | 3 | 6; 5 at batch 47 | 470–552 | 640–752 | 1.838–2.288 | 115.0–142.0 |
| 48–56 | 128 | 1 | 8 | 768–896 | 768–896 | 2.334–2.961 | 113.0–132.0 |
| 57–64 | 128 | 3 | 4 | 456–512 | 456–512 | 2.056–2.254 | 161.0–182.0 |
| 65–111 | 128 | 1 | 4 | 520–888 | 520–888 | 1.626–2.022 | 206.0–255.0 |
| 112–128 | 128 | 3 | 2 | 448–512 | 896–1024 | 1.303–1.911 | 330.0–352.0 |

Window 2047 *(field, E2, E3)*; "with keys" is the segments of a request whose context covers the window:

| Batch | Tile, tokens | `num_stages` | Segments a request | With keys | Producer programs | 8 tokens, stored | 7 tokens, stored |
|---|---|---|---|---|---|---|---|
| 1–2 | 64, chunk 32 | 1 | 64 | 33 | 128, 256 | 0.936, 0.962; 10.7, 11.0 | 0.933, 0.975; 10.6, 10.8 |
| 3 | 64 | 2 | 43 | 33 or 34 | 258 | 1.044; 11.2 | 1.047; 11.0 |
| 4–5 | 32 | 1 | 32 | 22 | 256, 320 | 0.869, 0.939; 13.6, 13.8 | 0.87, 0.939; 13.4, 13.7 |
| 6–15 | 64 | 2 | 21, 18, 16, 14, 13, 12, 11, 10, 9, 9 | 17 at 6–7, 9–12 at 8–15 | 252–270 | 1.01–1.162; 12.2–15.3 | 1.002–1.191; 12.0–14.8 |
| 16 | 64 | 2 | 16 | 11 or 12 | 512 | 1.083; 15.4 | 1.06; 15.2 |
| 17–19 | 128 | 1 | 32 | 17 or 18 | 1088–1216 | 1.381–1.389; 16.1–16.5 | 1.056–1.373; 15.6–15.9 |
| 20–23 | 64 | 2 | 13, 12, 12, 11 | 9–12 | 504–528 | 1.342–1.403; 16.1–17.5 | 1.326–1.397; 15.8–17.0 |
| 24–27 | 128 | 1 | 16 | 9 | 768–864 | 1.323–1.343; 17.8–18.4 | 1.27–1.291; 17.4–17.9 |
| 28–47 | 64 | 2 | 9 at 28, 5 at 47 | 5–9 | 470–552 | 1.288–1.499; 17.6–23.1 | 1.26–1.479; 17.3–22.9 |
| 48–56 | 128 | 1 | 8 | 6 | 768–896 | 1.231–1.319; 22.0–24.6 | 1.215–1.269; 23.3–24.3 |
| 57–64 | 128 | 3 | 4 | 4 | 456–512 | 1.109–1.125; 27.1–27.7 | 1.091–1.107; 26.9–27.4 |
| 65–97 | 128 | 1 | 4 | 4 | 520–776 | 1.627–2.014; 27.8–32.6 | 0.998–1.072; 28.2–32.1 |
| 98–128 | 128 | 3 | 2 | 2 | 392–512 | 1.476–1.501; 38.1–39.5 | 0.86–1.449; 37.5–40.0 |

**`kernel_2.py`.** A program is (request, segment) with the 16 query heads as the rows of one tile; a step loads 32
tokens of both KV heads as one 64-row K tile and one V tile and masks to −inf the half where a query head meets the
other KV head, so P · V is one `tl.dot` (§ Code 5). Segments have a fixed size; the grid is (batch, `NUM_SEG`),
`NUM_SEG` the power of two, 32 or more, covering the table's width; contexts of 2560 tokens or fewer are cut into
128-token segments (§ Code 6). The merge is (batch, 16), holding `NUM_SEG` × 64 values: 32,768 at batch 1–7, 4096
from batch 56 *(field, E4)*:

| Batch | Tiles a segment (tokens) | `num_warps` | `NUM_SEG` | Producer programs | Stored sizes | Stored speedup | Stored time, µs | Batches under 1.05 |
|---|---|---|---|---|---|---|---|---|
| 1–7 | 2 (64) | 2 | 512 | 512–3584 | 7 | 1.204–1.324 | 13.0–20.7 | none |
| 8–15 | 4 (128) | 2 | 256 | 2048–3840 | 8 | 1.136–1.229 | 22.2–33.0 | none |
| 16–23 | 8 (256) | 2 | 128 | 2048–2944 | 8 | 1.109–1.173 | 36.2–45.0 | none |
| 24–43 | 8 (256) | 1 | 128 | 3072–5504 | 18 | 1.031–1.255 | 43.9–66.2 | 39, 40 |
| 44–55 | 12 (384) | 1 | 128, 86 needed | 5632–7040 | 10 | 1.065–1.157 | 66.5–81.1 | none |
| 56–98 | 16 (512) | 1 | 64 | 3584–6272 | 26 | 1.034–1.198 | 79.5–139.0 | 71, 74, 78, 80, 81, 83, 89, 98 |

**What is taken from the call, what is written in** (read from the sources; not timed):

| | `kernel_1.py` | `kernel_2.py` |
|---|---|---|
| From the call | query rows, heads, KV heads, head dim (64, 128 or 256), block size, batch; the strides of q, K, V and `out` (the head dim's is checked to be 1) and the table's row stride; the scale, a runtime float | batch, heads, head dim, block size, the table's width; the same strides, unchecked; the scale and the window, runtime |
| Constexprs, a binary per value | `WINDOW`, `BLOCK_Q`, `GROUP`, `HEAD`, `BS`, `TILE`, `CHUNK`, `NUM_SEG`, `N_HEADS`, with `num_stages`: a program-count row compiles a binary per segment count, 9 of them over batch 6–15 under the window | `N_HEADS`, `GROUP`, `HEAD`, `BS`, `TILE`, `SEG_TILES`, the three short-context sizes, `NUM_SEG`, with `num_warps` |
| Written in | both tables, "tuned on MI355X (256 CUs) at 16 Q / 2 KV heads, head_dim 64, query length 8"; 4 warps in both launches; the merge's 4096 values | two KV heads (`2 * TILE`, `cols // TILE`); the table, "tuned on MI355X at 16 Q / 2 KV heads, head_dim 64, block 16, contexts 1..32768", with 32-token tiles in every row; `_SHORT` 2560, 32 segments, 128 tokens; 4 warps in the merge and its 4096 values |

**Porting** (read from the sources; not made, not timed):

- **Head dim, block size**: from the call; the tables were tuned at 64 and 16: race the rows again.
- **Other head counts.** `kernel_1.py`: rows are `BLOCK_Q` × query heads per KV head; fixed-count rows launch batch ×
  KV heads × segments, program-count rows divide by the KV heads. `kernel_2.py`: rewrite the tile; n KV heads need
  n × `TILE` K rows and mask (n − 1)/n of the scores, 1/2 at the delivered 2 (computed).
- **Other query counts or window.** The tables were tuned at 8 query tokens and window 2047, where a full window is
  65 or 66 chunks of 32 against rows of 64 and 32 segments: recompute that. To time one row against another, call
  `unified_attention` with `tile`, `chunk`, `num_seg` and `stages` (`run` does not pass them on).
- **Another table width** (`kernel_2.py`): `NUM_SEG`, the grid and the partials scale with the width whatever the
  contexts: batch × 16 × `NUM_SEG` × 64 fp32 values, 28.8 MB at batch 55.

## Code

Port from `kernel_1.py` and `kernel_2.py`; the entries are the pieces a port has to touch.

### 1. One tile of the online softmax, the masks only where a tile crosses an edge

`_tile_step` of `kernel_1.py` (line 22). Not this: `m_new` in place of `m_safe` in the two `exp2`: a row that has
read no key has a max of −inf, and −inf − (−inf) is NaN ([triton/attention](../triton/attention.md) §2). Explained
in [attention/softmax](../attention/softmax.md) §2, §6.2.

```python
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.math.exp2(sc * qk_scale - m_safe[:, None])
    alpha = tl.math.exp2(m_i - m_safe)
```

### 2. A request cut into a fixed number of segments, on the device

The head of `_attn_segment` in `kernel_1.py` (line 48; the cut at line 72). With one segment the program writes
`out` itself; no stored size takes that branch.

```python
    lo = (lo // CHUNK) * CHUNK
    n_chunks = tl.cdiv(L - lo, CHUNK)
    per_seg = tl.cdiv(n_chunks, NUM_SEG)
    seg_lo = lo + s * per_seg * CHUNK
    seg_hi = tl.minimum(seg_lo + per_seg * CHUNK, L)
```

### 3. The merge: the segments with keys recomputed, two passes

`_merge_segments` in `kernel_1.py` (line 122; `n_act` at line 139). Not this: a merge that loads all `NUM_SEG`
partials: the buffers are `torch.empty` and an empty segment stored nothing
([triton/authoring](../triton/authoring.md) §6). Explained in [attention/split_kv](../attention/split_kv.md) §1.

```python
    n_act = tl.cdiv(n_chunks, tl.cdiv(n_chunks, NUM_SEG))
```

### 4. The per-batch tables and the launches they produce

`_PLAN_GLOBAL` and `_PLAN_WINDOW` (lines 161, 166), `plan` (line 174), the launches in `unified_attention` (line
207). Not this: a row read as tuned for a batch it was not raced at (§ Counter-signals). Per-size configuration:
[triton/tuning](../triton/tuning.md) §14; the split by batch: [attention/split_kv](../attention/split_kv.md) §5.

```python
_PLAN_WINDOW = (
    (1, 64, 32, 1, 64, 0), (3, 64, 64, 2, 0, 256), (4, 32, 32, 1, 32, 0), (6, 64, 64, 2, 0, 256),
    (16, 64, 64, 2, 0, 512), (17, 128, 128, 1, 32, 0), (20, 64, 64, 2, 0, 512), (24, 128, 128, 1, 16, 0),
    (28, 64, 64, 2, 0, 512), (48, 128, 128, 1, 8, 0), (57, 128, 128, 3, 0, 480), (65, 128, 128, 1, 4, 0),
    (98, 128, 128, 3, 0, 440),
)
```

### 5. One token a request: both KV heads in one tile, the cross terms masked

`_segment` in `kernel_2.py` (line 39; `own` at line 62).

```python
    cols = tl.arange(0, 2 * TILE)
    kvh = cols // TILE
    own = (rows // GROUP)[:, None] == kvh[None, :]
```

### 6. One token a request: fixed-size segments, the table, the worst-case grid

`_split` (line 24), called by producer and merge; `_PLAN` (line 121); the sizing in `paged_decode` (line 132).
Explained in [attention/split_kv](../attention/split_kv.md) §4, §5 and
[attention/grid_dispatch](../attention/grid_dispatch.md) §2.

```python
_PLAN = ((1, 32, 2, 2), (8, 32, 4, 2), (16, 32, 8, 2), (24, 32, 8, 1), (44, 32, 12, 1), (56, 32, 16, 1))
```

## Result

Nothing was timed for this page; values are stored with each kernel, one run each *(field, E1, E2, E3, E4)*:

| Kernel | Range | Under 1 | 1.00 to under 1.05 |
|---|---|---|---|
| 8 tokens, no window | 0.987–2.961 | batch 1 | 2 |
| 8 tokens, window 2047 | 0.869–2.014 | batch 1, 2, 4, 5 | 3, 8 |
| 7 tokens, window 2047 | 0.86–1.479 | 1, 2, 4, 5, 89, 91, 93, 98–122 | 3, 8, 9, 79, 86–88, 90, 92, 94–97 |
| 1 token, no window | 1.031–1.324 | none | 10 sizes from batch 39 |

Cards timed Triton kernels of this op and shape on their graph timers (not recorded as these texts). With up to 8
tokens under the window the attention map read 10.5, 15.2 and 27.5 µs at batch 1, 16 and 64
([attention/INDEX](../attention/INDEX.md) § Route by symptom), where 8 tokens store 10.7, 15.4 and 27.6 µs
*(field, E2)*. With one token, of 2, 4, 8 and 16 tiles a segment the table's count was fastest at batch 1, 8, 32 and
64 (at 32, 4 tiles took 12.3% and 16 tiles 25.1% more; at 64, 8 tiles 8.2% more), but at batch 96 its 16 tiles took
8.7% more than 8, 171.4 against 157.7 µs ([attention/split_kv](../attention/split_kv.md) §5); the grid took 4.3%,
5.7%, 7.8% and 5.8% more time at batch 8, 32, 64 and 80 than with the request rotated by the segment index, 2.5% at
44, no more at 16 and 30 ([attention/grid_dispatch](../attention/grid_dispatch.md) §2).

Not timed: a table row against its neighbour at one batch; a rotated grid in `kernel_1.py`; one warp against two
in `kernel_2.py`; any port; a second GPU.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the clock's settings are not stored with the values] 8 query tokens in every request, no window, baseline aiter's Triton `unified_attention`: 128 sizes, batch 1–128; 0.987 at batch 1 (16.3 µs), 1.048 at 2, 1.183–2.961 at 3–128, the highest at batch 54; times 16.3–352.0 µs, per table row as in § Mechanism, 102.0 / 122.0 at batch 39 / 40, 142.0 / 113.0 at 47 / 48, 128.0 / 176.0 at 56 / 57, 252.0 / 337.0 at 111 / 112; the accuracy check stored with every size reads passed (16 query heads on 2 KV heads, head dim 64, 16-token blocks, a 65,536-block pool, 2048-block tables, scale 0.125, contexts drawn from 8 to 32,768 tokens)
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the clock's settings are not stored with the values] 8 query tokens in every request, window 2047, the baseline of E1: 128 sizes, batch 1–128; 4 under 1 (0.936, 0.962, 0.869, 0.939 at batch 1, 2, 4, 5), 2 from 1.00 to under 1.05 (1.044 at 3, 1.01 at 8), 1.071–2.014 at the other 122, the highest at batch 68; 1.749–1.818 at 86–97 and 1.476–1.501 at 98–128; times 10.7–39.5 µs, per table row as in § Mechanism, 13.2 / 13.7 at batch 8 / 9, 15.4 / 16.1 at 16 / 17, 19.4 at 32 and 33, 27.6 / 27.8 at 64 / 65, 29.5 / 31.0 at 85 / 86, 32.6 / 38.4 at 97 / 98; the accuracy check stored with every size reads passed (the shape and inputs of E1)
- E3 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the clock's settings are not stored with the values] 7 query tokens in every request, window 2047, the baseline of E1: 128 sizes, batch 1–128; 32 under 1 (0.933, 0.975, 0.87, 0.939 at batch 1, 2, 4, 5; 0.999, 0.998, 0.998 at 89, 91, 93; 0.86–0.886 at 98–122, the lowest 0.86 at batch 101, 105 and 113, 37.9, 38.3 and 38.7 µs), 13 from 1.00 to under 1.05 (1.047 at 3, 1.015 at 8, 1.002 at 9, 1.049 at 79, 1.0–1.016 at 86–88, 90, 92 and 94–97), 1.053–1.479 at the other 83, the highest at batch 36; 1.183–1.449 at 123–128; times 10.6–40.0 µs, per table row as in § Mechanism, 13.2 / 13.3 at batch 9 / 10, 15.6 / 15.9 at 17 / 18, 19.5 / 19.8 at 34 / 35, 29.5 / 30.8 at 85 / 86, 32.1 / 37.5 at 97 / 98, 38.9 / 38.9 at 122 / 123; the accuracy check stored with every size reads passed (the shape of E1, contexts drawn from 7 to 32,768 tokens)
- E4 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the clock's settings are not stored with the values] one query token a request, no window, baseline aiter's `paged_attention_v1`: 77 sizes, batch 1–98; 1.204–1.324 at batch 1–7, 1.136–1.229 at 8–15, 1.109–1.173 at 16–23, 1.031–1.255 at 24–43, 1.065–1.157 at 44–55, 1.034–1.198 at 56–98; 10 from 1.00 to under 1.05 and none under 1 (the lowest 1.031 at batch 40, 60.4 µs); times 13.0–139.0 µs, per table row as in § Mechanism, and batch: speedup (µs) 27: 1.068 (44.5), 28: 1.165 (49.6), 29: 1.088 (45.6), 31: 1.084 (50.6), 32: 1.255 (55.3), 33: 1.117 (53.0), 47: 1.073 (76.8), 48: 1.157 (73.2), 50: 1.081 (69.5), 63: 1.074 (82.6), 64: 1.198 (96.0), 65: 1.073 (87.8); the accuracy check stored with every size reads passed (16 query heads on 2 KV heads, head dim 64, 16-token blocks, a 65,536-block pool, 2048-block tables, scale 0.125, contexts drawn from 1 to 32,768 tokens)
