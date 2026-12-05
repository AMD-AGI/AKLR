---
title: "Benchmark sizes with degenerate inputs let a kernel win on a path serving does not take"
kind: pitfall
scope: [benchmark sizes and the distributions that draw their inputs, kernels with a fast path keyed on input values (per-request lengths, pool sizes), case pages that cite a speedup measured on such inputs]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (flushed graph timer, rerun on a second GPU); the fast-path test read from the kernel's code
sources:
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/paged_gqa_attention_triton_16_heads.md
  - cases/topk_page_slots_radix_select.md
---

# Benchmark sizes with degenerate inputs

## Symptom

A kernel passes accuracy and wins at every benchmark size, yet is several times slower than the baseline on the
inputs serving sends. A bf16 FlashMLA decode kernel (96 heads, 8 query tokens, page size 1) with a fast path for
8 KV rows per request was 1.27–2.31× faster than aiter's Gluon MLA decode at batch 1, 4, 8 and 14 (the sizes timed) when every request
held 8 rows, as every benchmark size gives it; at batch 8 the
baseline was 1.31× faster already at a mean of 16 rows a request and 4.8× at a mean of 4352. Both stayed within the
accuracy bounds *(field, E3)*. The per-request length decides, not the pool size or the batch.

## Root cause

- **The kernel bets on the benchmark's inputs.** It computes every request as if it held exactly 8 KV rows from
  entry 8·b of the page table; a request that differs sets `slow` and is recomputed serially in 8-row chunks, one
  wave per (request, query, 16 heads), with no split over the keys (`../cases/mla_causal_bf16_fixed_rows.md` §1).
- **Every benchmark size gives every request exactly 8 rows.** The 11 workloads set table width and pool to
  8 × batch; the length sampler gives each request the minimum (the query length, 8) and spreads only the spare
  rows (total − requests × minimum), which is 0. So only the fast path is timed. Accuracy does not reveal it: the
  slow path is right too (70–86 dB SNR against the baseline, 94–96 dB on the fast path) *(field, E4)*.
- **One spare row is enough to leave the fast path.** With table width 8b + 1 the spare row goes to the last
  request alone, and that one serial request slows the call 1.76× at batch 4: the baseline is then 1.37× faster
  there, while at batch 8 the kernel keeps a 1.06× lead *(field, E4)*. For a length drawn this way, compute the spare at every benchmark size; where it is 0 at all
  of them, add a size with spare > 0 at serving's per-request lengths and time kernel and baseline there.
- What misleads is the recorded speedup, and any page or decision that quotes it: the benchmark's pools hold 8–112
  one-row pages, a serving KV pool far more.

## How to detect

- For each input a kernel branches on (lengths, offsets, page tables, pool size), read how the benchmark draws it:
  a spare of 0, or a pool sized to exactly the rows used, gives every call the same input shape.
- Look in the kernel for a fast path guarded by a test on the input's layout (`slow = …`, a length equal to a
  constant) and ask whether any benchmark size reaches the other branch.
- Time kernel and baseline on lengths drawn as serving sees them, both checked against the reference (E3's
  long-length places). A ratio that flips against the benchmark's is this trap.

## Fix or workaround

- Give the benchmark realistic pool sizes and per-request lengths.
- A case page does not cite a speedup measured only on degenerate inputs; it states the input condition, and the
  time on realistic inputs if measured.

## Scope

- Any benchmark whose input distributions can collapse to one input shape; observed on one FlyDSL MLA decode
  kernel on MI355X.
- Not this trap: benchmark sizes that miss a whole shape the deployment runs (`../attention/measurement.md` §8).

## Evidence

- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph timer, rerun on a second GPU] baseline time / kernel time with every request at 8 KV rows (table width 8 × batch): 2.312 / 1.274 / 1.685 / 1.868 at batch 1 / 4 / 8 / 14 (batch 4: kernel 4.868 µs, baseline 6.192; batch 8: 6.356, 10.710), 1.677 at batch 8 with a 65536-page pool; at batch 8 with 9–26 rows a request (mean 16) 0.766 (14.049 against 10.760 µs) and with 250–798 rows (mean 512) 0.249 (196.4 against 48.8 µs); at a mean of 4352 rows a request, batch 4 (949–6982 rows) 0.110 (1643.8 against 180.4 µs) and batch 8 (786–14384 rows) 0.209 (3368.0 against 703.4 µs); both kernels within the accuracy bounds at every place (kernel output ≥ 73 dB SNR against the baseline); control 1.0004 (bf16 FlashMLA decode with a fixed-8-row fast path and a serial slow path against aiter's `mla_gluon`, 96 heads, 8 query tokens, page size 1, batch 1–14) check: checks/pitfalls__degenerate_points__00_symptom/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, flushed graph timer, rerun on a second GPU] fraction of requests on the fast path (start 8b, length 8): 1.0 at all 11 benchmark sizes (batch 1–8, 10, 12, 14, table width and pool 8 × batch, spare 0), 0.75 / 0.875 with one spare row (table width 8b + 1) at batch 4 / 8, 0 at a mean of 64 and of 4096 rows a request; kernel with spare 0 over the same kernel with one spare row 1.761 / 1.596 at batch 4 / 8; baseline time / kernel time: spare 0 1.283 / 1.687 (4.800 against 6.160 µs; 6.344 against 10.728), one spare row 0.731 / 1.061 (8.462 against 6.188 µs; 10.128 against 10.756), mean 64 rows 0.237 / 0.330, mean 4096 rows 0.109 / 0.212 (1545.2 against 169.2 µs; 1705.3 against 361.6) at batch 4 / 8; kernel output SNR against the baseline 93.9 / 95.7 dB with spare 0, 84.3 / 85.8 with one spare row, 70.4 / 70.3 at 64 rows, 78.8 / 79.4 at 4096 rows, lse 136–137 dB throughout; control 0.9998 (bf16 FlashMLA decode with a fixed-8-row fast path against aiter's `mla_gluon`, 96 heads, 8 query tokens, page size 1) check: checks/pitfalls__degenerate_points__01_root_cause/check_1.py
