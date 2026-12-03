---
title: "Benchmark sizes with degenerate inputs let a kernel win on a path serving does not take"
kind: pitfall
scope: [benchmark sizes and the distributions that draw their inputs, kernels with a fast path keyed on input values (per-request lengths, pool sizes), case pages that cite a speedup measured on such inputs]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (graph timer with the cache flushed, every check run again on a second GPU); the first bullet of Root cause is read from the kernel's code
sources:
  - cases/mla_causal_bf16_fixed_rows.md
---

# Benchmark sizes with degenerate inputs

## Symptom

A kernel passes accuracy and wins at every benchmark size, yet is several times slower than the baseline on the
inputs serving sends. A bf16 FlashMLA decode kernel (96 heads, 8 query tokens, page size 1) with a fast path that
assumes 8 KV rows per request was 1.27–2.31× faster than aiter's Gluon MLA decode at batch 1, 4, 8 and 14 (the
sizes timed) when every request
held 8 rows, as every benchmark size gives it, and stayed so with a 65536-page pool (1.68× at batch 8). With longer
requests it lost: at batch 8 the baseline was 1.31× faster already at 9–26 rows a request (mean 16; 14.05 against
10.76 µs) and 4.0× faster at 250–798 rows; at a mean of 4352 rows it was 9.1× faster at batch 4 (949–6982 rows;
1644 against 180 µs) and 4.8× at batch 8 (786–14384 rows). Both kernels stayed within the accuracy bounds at every
place *(field, E3)*. The per-request length decides, not the pool size or the batch: from a mean of 16 rows a
request up the baseline was faster at every place measured. A single spare row already made it faster at batch 4,
but at batch 8 the kernel kept a 1.06× lead *(field, E4)* (§ Root cause).

## Root cause

- **The kernel bets on the benchmark's inputs.** It first computes every request as if it held exactly 8 KV rows
  starting at entry 8·b of the page table, and stores that; a request whose rows differ sets `slow` and is
  recomputed serially in 8-row chunks, one wave per (request, query, 16 heads), with no split over the keys
  (`../cases/mla_causal_bf16_fixed_rows.md` §1).

- **Every benchmark size gives every request exactly 8 rows.** Each of the 11 workloads (batch 1–8, 10, 12, 14)
  sets the page table's width and the pool to 8 × batch, and the per-request lengths (`cu_seqlens_k`) are drawn with
  a minimum of the query length (8) and a total of the table's width. The sampler gives each request the minimum and
  spreads only the spare rows, total − requests × minimum, which is 0 here: every request starts at entry 8b and holds
  8 rows, and all of them pass the kernel's fast-path test at all 11 sizes. So the benchmark times only the fast path.
  Accuracy does not reveal it, because the slow path is right too: its output is 70–86 dB SNR against the baseline,
  against 94–96 dB on the fast path *(field, E4)*.
- **One spare row is enough to leave the fast path.** The sampler floors each request's share of the spare rows, so
  with a table width of 8b + 1 the one spare row goes to the last request alone (0.75 of requests stay on the fast
  path at batch 4, 0.875 at batch 8). That one serial request slows the whole call 1.76× at batch 4 and 1.60× at
  batch 8; the baseline is then 1.37× faster at batch 4 (8.46 against 6.19 µs), and at batch 8 the kernel keeps 1.06×
  of its 1.69× lead. With a mean of 64 rows a request no request is on the fast path and the baseline is 4.2× / 3.0×
  faster (batch 4 / 8); at a mean of 4096 rows, 9.1× / 4.7× *(field, E4)*. For a length drawn this way, compute the
  spare at every benchmark size; where it is 0 at all of them, add a size with spare > 0 at the per-request lengths
  serving sends, and time the kernel and the baseline there.
- **Where it runs.** The benchmark's pools hold 8–112 one-row pages; a serving KV pool is
  far larger. What misleads is the recorded speedup, and any page or
  decision that quotes it.

## How to detect

- For each input a kernel branches on (lengths, offsets, page tables, pool size), read how the benchmark draws
  it: a distribution whose spare is 0, or a pool sized to exactly the rows the requests use, gives every
  call the same shape of input.
- Time the kernel and the baseline on the same batch with lengths drawn as serving sees them, both checked against
  the reference (E3's long-length places). A ratio that flips against the benchmark's is this trap.
- Look in the kernel for a fast path guarded by a test on the input's layout (`slow = …`, a length equal to a
  constant), and ask whether any benchmark size reaches the other branch.

## Fix or workaround

- Give the benchmark realistic pool sizes and per-request lengths: the workload and its distribution decide what is
  timed.
- A case page does not cite a speedup measured only on degenerate inputs; it states the input condition, and the
  time on realistic inputs if measured.

## Scope

- Any benchmark whose input distributions can collapse to one input shape; observed on one FlyDSL MLA
  decode kernel on MI355X.
- Not this trap: a set of benchmark sizes that misses a whole shape the deployment runs (`../attention/measurement.md` §8).

## Evidence

- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] baseline time / kernel time with every request at 8 KV rows (table width 8 × batch): 2.312 / 1.274 / 1.685 / 1.868 at batch 1 / 4 / 8 / 14 (batch 4: kernel 4.868 µs, baseline 6.192; batch 8: 6.356, 10.710), 1.677 at batch 8 with a 65536-page pool; at batch 8 with 9–26 rows a request (mean 16) 0.766 (14.049 against 10.760 µs) and with 250–798 rows (mean 512) 0.249 (196.4 against 48.8 µs); at a mean of 4352 rows a request, batch 4 (949–6982 rows) 0.110 (1643.8 against 180.4 µs) and batch 8 (786–14384 rows) 0.209 (3368.0 against 703.4 µs); both kernels within the accuracy bounds at every place (kernel output ≥ 73 dB SNR against the baseline); control 1.0004 (bf16 FlashMLA decode with a fixed-8-row fast path and a serial slow path against aiter's `mla_gluon`, 96 heads, 8 query tokens, page size 1, batch 1–14) check: checks/pitfalls__degenerate_points__00_symptom/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] fraction of requests on the fast path (start 8b, length 8): 1.0 at all 11 benchmark sizes (batch 1–8, 10, 12, 14, table width and pool 8 × batch, spare 0), 0.75 / 0.875 with one spare row (table width 8b + 1) at batch 4 / 8, 0 at a mean of 64 and of 4096 rows a request; kernel with spare 0 over the same kernel with one spare row 1.761 / 1.596 at batch 4 / 8; baseline time / kernel time: spare 0 1.283 / 1.687 (4.800 against 6.160 µs; 6.344 against 10.728), one spare row 0.731 / 1.061 (8.462 against 6.188 µs; 10.128 against 10.756), mean 64 rows 0.237 / 0.330, mean 4096 rows 0.109 / 0.212 (1545.2 against 169.2 µs; 1705.3 against 361.6) at batch 4 / 8; kernel output SNR against the baseline 93.9 / 95.7 dB with spare 0, 84.3 / 85.8 with one spare row, 70.4 / 70.3 at 64 rows, 78.8 / 79.4 at 4096 rows, lse 136–137 dB throughout; control 0.9998 (bf16 FlashMLA decode with a fixed-8-row fast path against aiter's `mla_gluon`, 96 heads, 8 query tokens, page size 1) check: checks/pitfalls__degenerate_points__01_root_cause/check_1.py
