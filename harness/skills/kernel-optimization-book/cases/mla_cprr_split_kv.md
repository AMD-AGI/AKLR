---
title: "Causal MLA of 5, 6 or 8 query tokens per request (a token and its drafts) over one rank's round-robin shard of an fp8 KV pool, 128 heads, 576-value rows — a chunk of one row's keys per workgroup on one round of the CUs; a per-batch table of even chunks or a split planned inside the launch; a row's chunks merged in the launch after a bounded wait (2-8 a row) or by a combine launch"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["5, 6 or 8 query tokens per request", "128 heads", "7,500-12,500 KV rows per request on the rank", "batch 1-2", "batch 3-48", "batch 96", "split-kv"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.5.0
basis: "measured N=1 for § Result at query length 5 and 6; everything else is read from the kernels' source"
measured:
  - {metric: "aiter's causal round-robin MLA (the yardstick of § Applies when) time / kernel time, per size, 8 paired rounds on the graph timer with the cache flushed", value: "1.69 at batch 1, 1.40 at 2, 1.26–1.29 at 6–24, 1.13 at 32, 1.29 at 48", gpu: MI355X, workload: "kernel_1/ without its clamp, behind its even-split table, query length 5, 128 heads, 7,500 KV rows a request on the rank, batch 1, 2, 6, 8, 12, 16, 24, 32, 48", date: "2026-12"}
  - {metric: "the same ratio, per size, same ruler", value: "1.60 at batch 1, 1.38 at batch 2", gpu: MI355X, workload: "kernel_3/, query length 6, 128 heads, 12,500 KV rows a request on the rank, batch 1 and 2", date: "2026-12"}
  - {metric: "the same ratio, per size, same ruler", value: "1.16–1.25 at batch 6–96", gpu: MI355X, workload: "kernel_4/, query length 5, 128 heads, batch 6, 10, 16, 24 at 12,500 KV rows a request on the rank and batch 48, 96 at 7,500", date: "2026-12"}
---

# Causal MLA of a token and its drafts on a round-robin KV shard: one chunk of a row per CU

Four FlyDSL sources (five folders) serve aiter's causal MLA on one rank of a decode context-parallel group, 128 heads,
5, 6 or 8 query tokens per request. A request's (query, head) pairs are cut into rows, a row's keys into chunks, one
workgroup per chunk with a CU to itself, a row's chunks merged in chunk order; they differ in what a row is, how the
chunk size is found and where the merge runs. "batch" is the requests of a call, a "step" 32 keys, a "local row" a KV
row of a request this rank holds; "estimated" marks a number worked out from the source.

| Folder under `sources/mla_cprr_split_kv/` | Structure | Query length | Built for (local rows a request) |
|---|---|---|---|
| `kernel_1/` (1,519 lines) | 12 waves, a row of 128 heads; table or planner | 5 | batch 3–47 but 6, 8, 12, 16, 24, 32 (7,500). Batch 1, 2, 6, 8, 12, 16, 24, 32, 48 (7,500) run the same source without its clamp of negative table entries |
| `kernel_5/` | `kernel_1/` with `QLEN = 8`, the planner at every batch | 8 | batch 3–8, 10–30 in steps of 2, 40, 44, 48 (12,500) |
| `kernel_2/` (1,490 lines) | 8 waves, a row of 64 pairs | 8 | batch 1, 2 (12,500) |
| `kernel_3/` (1,204 lines) | 8 waves, two workgroups a chunk | 6 | batch 1, 2 (12,500) |
| `kernel_4/` (1,421 lines) | `kernel_1/` with a 4-tile ring (`DMAD` 2), `TAU` 8 and `MERGEKS` 5; a merging chunk publishes its whole partial from every thread and reads all k partials from memory; no key reads carried across the step barrier; no clamp of negative table entries | 5 | batch 6, 10, 16, 24 (12,500); batch 48, 96 (7,500) |

## Applies when

- **The op**: aiter's `mla_decode_fwd` with `g_kv_indptr`, `cp_world_size`, `cp_rank`, `causal=True` (vLLM's draft
  verify under decode context parallelism). q fp8 (batch, query_length, 128, 576), KV pool fp8 (n_slots, 1, 1, 576),
  fp32 one-element scales read on the device, o bf16 (…, 512), lse fp32. Local row j sits at j · cp_world_size +
  cp_rank; query i of G global tokens at G − query_length + i reads the local rows at or before it (none: o 0, lse −inf).
- **Shapes built**: 5–8 queries × 128 heads against 7,500 or 12,500 local rows a request, gathered from a pool of
  16,777,216 rows; cp_world_size 8, cp_rank 7, requests of equal length (`../attention/split_kv.md`).
- **Where the structure fits**: rows × chunks on one round of the CUs: up to about 250 rows at one chunk a row, and at
  fewer rows 8 steps or more on every CU, 65,536 keys a call on 256 CUs (estimated from the planner's floor).
- **Accuracy**: bounded; o within 20 dB SQNR of fp32, lse within 1e-3 absolute and relative.
- **Yardstick**: aiter's `mla_decode_fwd` behind `get_mla_metadata_v1` planned once per `kv_indptr` (fast mode,
  `is_cp_round_robin`, page size 1, `kv_granularity` 16, as many splits as CUs), as vLLM's aiter MLA backend calls it.

## Counter-signals

- **Query length 5, batch 32: 1.13, the lowest timed** (planner, 256 workgroups, combine launch) against 1.26–1.29 on
  the table's in-launch merges at 6–24 *(field, E1)*; stored, the lowest is 1.074 at batch 40 *(field, E3)*. Batch
  32 has no table entry: 160 rows give 160 row-aligned chunks and the planner goes row-spanning (§ Mechanism table).
- **`kernel_4/` at batch 6–24 (12,500 rows): 1.16–1.19** *(field, E2)*.
- **A grid past the CUs turns the in-launch merge into a loss.** One workgroup per CU, so a row's chunks run at once
  only while rows × chunks ≤ CUs; the table keeps merged batches at 240 or 250 workgroups, but nothing checks it. On a
  FlyDSL MLA decode of this shape producer plus combine took 3.1–5.9% more than the in-launch merge at 240 workgroups
  (small enough to differ by GPU), the merged launch 22% and 42% more at 270 and 300 (`../attention/split_kv.md` §2, E62, E63); so does a CU-limited stream.
- **Unequal request lengths were not built for.** The even split cuts each row's own steps into k chunks, so the
  longest request sets the wall; only the planner sizes chunks from the batch's summed steps. On a 96-head fp8 decode
  with one query and lengths uniform in 1–112431, one chunk size took 9–25% off per-row sizes (`../attention/split_kv.md` §4, E70):
  time `split=0` on mixed lengths.
- **Short KV, and two rounds.** The 8-step floor fills 150 of 256 workgroups at batch 1 with 7,500 local rows
  (estimated); from 256 rows the grid is 512
  (batch 96: 480), two rounds (estimated); two rounds took 21% more than one at batch 8, 6.5% at 32, none at 64–96 on
  the 96-head decode (`../attention/split_kv.md` §4, E70).
- **`kernel_1/`, `kernel_4/` do not check q's query length and heads** (`QLEN`, `QHEADS` are module constants; `run`
  reads `q.shape[0]`): another query length indexes other rows silently. `kernel_2/` asserts them; `kernel_3/` reads
  the length from q. Their `merge_slice` stores padding heads where query_length × heads is not a multiple of
  `NHEAD` (the built shapes have none).
- **A new key compiles on its first call** (`_build` cached on sm_scale, rows, table length rounded to a power of two,
  device, cp_rank, cp_world_size, split; `kernel_2/` the exact table length), possibly inside a CUDA-graph capture
  (`../gemm/autotune.md` §5, §6): call every key once before capture.
- **Per call: scratch, a launcher, a silent merge hazard.** `torch.empty` partials (§ Code 8), `@flyc.jit` host time
  (`../flydsl/attention.md` § measurement §6); uncleared arrival words (not `kernel_3/`'s fold): words equal to the tag, or colliding
  tags, merge early; device-scope stores and loads (aux 16) needed (`../attention/split_kv.md` §2, §3, E64).
- **Table entries that name no row.** A request with no row on this rank reads row 0, masked. Only `kernel_1/` and
  `kernel_5/` clamp a negative entry (vLLM fills −1 under full CUDA graphs); the others address 576 bytes before the
  pool for −1.
- **Paths no built size reaches.** `kernel_2/` past 32 rows takes its combine and at 256 rows divides by grid − rows
  (the CU count); `kernel_3/` past 3 requests builds a per-row table on every call and runs the 96-head one-query
  kernel (`decode_large.py`) in launches of at most 64 rows; past 448 rows `kernel_1/`'s planned split declares more
  than 160 KiB of LDS (estimated).

## Mechanism

**Rows.** `kernel_1/` cuts a request's query_length × 128 pairs, query-major, into rows of `NHEAD` = 128 (`RPR` rows a
request, one query a row; § Code 2). Query i sees min(L, ⌊(G − QLEN + i − cp_rank) / cp_world_size⌋ + 1) local rows
(§ Code 4); while queries span fewer positions than ranks, a request's rows read prefixes at most one key apart
(estimated), so they share keys.

**One workgroup, one chunk, two roles a step apart** (`kernel_1/`; 12 waves, 3 a SIMD):
- Keys: waves 5–10 DMA a step's 32 rows into a piece-major LDS tile, `DMAD` (3) steps ahead, table entries likewise;
  64-bit pool addresses; explicit `vmcnt` waits, since async marks make LLVM split VGPRs with AGPRs (`../flydsl/language/limits.md`).
- Logits: waves 0–3 hold 32 heads of q each and issue nine `mfma_scale_f32_32x32x64_f8f6f4` a step at unit scale,
  three tile reads in flight (`../attention/mfma_layout.md` §8).
- Softmax: the cross-lane max and alpha only when a ballot finds a head more than `TAU` (log2) above the reference
  (`../attention/softmax.md` §6.3; the files use 8, 12 and 15); fp16 weights to LDS, the row sum adding the
  fp16-rounded weights (`../attention/softmax.md` §5).
- Values: waves 4–11 a step behind read the tile transposed (`ds_read_b64_tr_b8`, `../attention/lds.md` §1–3), fp8
  → fp16 exactly, `mfma_f32_16x16x32_f16`, rescaling only where a ballot finds alpha ≠ 1; at the chunk end the
  normalized fp16 partial is staged over the dead ring, lse −1e30 for a chunk that read no key.
- One barrier a step; the ring holds `DMAD` + 2 tiles. On a 96-head fp8 decode with one query one tile too few took the output from
  57 dB to −0.2 dB SNR (`../attention/schedule_sync.md` §10, E43).

**LDS and residency.** 153 KiB in `kernel_1/` (128 the staged partial over the 90 KiB ring), 91 and 82 in `kernel_2/`,
`kernel_3/` (estimated): one workgroup per CU, the grid counted in rounds (`../attention/split_kv.md` §4).

**Three splits** (§ Code 1, 3): `split` 1, a workgroup a row writing the output; k > 1, k even chunks of ⌈steps / k⌉;
0, the planner (a batch the table does not name; every batch at query length 8). Under an even split each XCD takes
a contiguous run in (request, chunk, row) order so rows reading the same keys share an L2 (§ Code 6); plain order
took 3.5% longer at 198 MiB of keys (batch 48), 3.1% at 264 MiB (both small enough to differ by GPU) and 5.7% at
396 MiB (batch 96; none there with 4 chunks a row), no different at 33–132 MiB
(`../attention/grid_dispatch.md` §2, E41).

**The planned split** (§ Code 4, 5). Grid: the smallest multiple of the CU count above the rows. Every wave computes
the same plan, a row a lane: the smallest S ≥ `MINSTEPS` for which Σ max(1, ⌈steps / S⌉) fits, by bisection. From
`SPANROWS` rows, row-spanning chunks: rows back to back in a virtual step space, each behind `SEGC` phantom steps,
chunk b taking [b·A, (b + 1)·A), up to `MAXSEG` row segments a chunk. Worked for equal requests (estimated; 235 steps
a row at 7,500 local rows, 391 at 12,500):

| Query length, batch | Rows | Grid | Row-aligned S, chunks | Row-spanning A | Plan used |
|---|---|---|---|---|---|
| 5, batch 1 | 5 | 256 | 8, 150 | not built under 28 rows | row-aligned, `MINSTEPS` binds |
| 5, batch 9 | 45 | 256 | 47, 225 | 43 | row-spanning |
| 5, batch 32 | 160 | 256 | 235, 160 | 152 | row-spanning |
| 8, batch 4 | 32 | 256 | 49, 256 | 50 | row-aligned: A + `SPANMIN` > S |
| 8, batch 40 | 320 | 512 | 391, 320 | 250 | row-spanning, two rounds |
| 8, batch 48 | 384 | 512 | 391, 384 | 300 | row-spanning, two rounds |

**Merging a row's chunks.** One chunk: the workgroup writes o and lse. 2 to `MERGEKS` (8; 5 in `kernel_4/`) under an
even split: in the launch (§ Code 7; protocol in `../attention/split_kv.md` §2 Bounded wait, §3 Arrival words): a
chunk publishes with write-through stores, `vmcnt(0)`, then lane 0 ORs the launch tag and its bit into the row's
64-bit word; the completing chunk zeroes it, the others poll; each merges heads [c·128 / k, (c + 1)·128 / k) over all
k partials in order; a waiter past `WAIT_TICKS` (2000 ticks) publishes its slice, sets its abandon bit and leaves. Each chunk merging its slice was 10.3%
faster than the last arrival merging the whole row at 30 rows × 8, no different at 2–6 (`../attention/split_kv.md`
§2, E62). More chunks, or any planned split: a combine launch, a workgroup per (row, head) under `WIDEROWS` rows,
4 heads a workgroup from it.

**The 8-wave kernels for batch 1 and 2.** `kernel_2/` (§ Code 9): rows of 64 pairs, 4-tile ring, partial stored from
the accumulators, key-range-major XCD order (`_keymajor`), q loaded for a host guess of the plan (`_spec_plan`), SGPR
preloaded arguments (`../flydsl/gemm.md` § small_m §6), in-launch merge up to 32 rows. `kernel_3/` (§ Code 10): two
workgroups a chunk; no DMA (keys via registers into 592-byte-pitched tiles); fp8 `mfma_scale` 16x16x128 over the
latent, `mfma_f32_16x16x32_fp8_fp8` over rope; in-launch merge from 12 rows (≤ 32 chunks), below a combine.

**Porting to another query length, head count or batch** (start from `kernel_1/`):

| What | For another shape |
|---|---|
| `QLEN`, `QHEADS` (§ Code 2) | set them; `QHEADS` a multiple of 32 so a logit wave's heads are one query's (not asserted) |
| `NHEAD` → `RPR`, `NQT`, `NQW` | rows a request = ⌈QLEN · QHEADS / NHEAD⌉; logit waves NHEAD / 32; (`NWT` − `NQW`) · `PDV` · 16 must stay 512 and `NWT` · 16 ≥ NHEAD (not asserted); `NGW` · `PPW` · 32 = 576 (asserted); staged partial NHEAD KiB |
| the entry's table (§ Code 1) | max(1, ⌊256 / rows⌋) chunks (24 where 25 fits at batch 2); 2–`MERGEKS` merge in the launch; leave a batch out for the planner |
| `MINSTEPS`, `SEGC`, `SPANROWS`, `SPANMIN`, `MERGEKS`, `WIDEROWS`, `WAIT_TICKS`, `TAU`, `NR` | no measurement in the source: race them (`../attention/split_kv.md` §1–§4, `../attention/softmax.md` §6.3, `../attention/schedule_sync.md` §10) |

Silent fallbacks: an unnamed batch runs the planner; row-spanning drops to row-aligned when it saves fewer than
`SPANMIN` steps or a chunk would hold a fourth segment (§ Code 5); `WUNR` falls to `CUNR`; in `kernel_2/` a wrong
guess turns the speculative q load off.

## Code

Each folder's `kernel.py` imports `decode_large.py` (`kernel_1/`, `kernel_4/`, `kernel_5/`) or `decode_small.py`
(`kernel_2/`, `kernel_3/`), the file excerpted unless `kernel.py` is named; § Result predates the `end > 0` of `kv_row`.

### 1. The entry's table of even chunks, and the argument that picks the split

`kernel_1/kernel.py` line 7: chunks a row by batch, 1 a workgroup a row, an unnamed batch 0 (the planner); `run` passes
`split=SPLIT.get(q.shape[0], 0)`. `kernel_5/kernel.py` passes `split=0`. Rows are 5 · batch: 240 workgroups, 250 at
batch 10, 480 at 96.

```python
SPLIT = {2: 24, 6: 8, 8: 6, 10: 5, 12: 4, 16: 3, 24: 2, 48: 1, 96: 1}
```

### 2. The shape constants: rows, waves, ring, and the split and merge thresholds

`kernel_1/` from line 21 to `MERGEKS` (82): only `QLEN` and `QHEADS` follow the op's shape; also `NR = 5`, `NWT = 12`,
`PDV = 4`, `MINSTEPS = 8`, `TAU = 12.0`, `MAXSEG = 3`, `SEGC = 8`, `SPANROWS = 28`, `SPANMIN = 2`, `MERGEKS = 8`.

```python
NHEAD = 128
QLEN = 5  # causal queries a request
QHEADS = 128  # heads a query
```

### 3. What a build fixes: split mode, grid, merge path, LDS

`kernel_1/` `_build` (line 116; `Shared` at 138): `nblk` is a multiple of `ncu` above `rows` for the planner, else
`rows * split`; `MERGE` builds the in-launch merge, `FULLPUB` its 8-chunk form (its "~1.5-2%" states no ruler).

```python
    WHOLE = split == 1
    KS = split if split > 1 else 0
    PLAN = not split
    if PLAN:
        nblk = ncu
```

### 4. How many keys a row reads, and the planner's chunk length

`kernel_1/`: `_seen` (line 216) gives a query's local rows; the bisection bounds from line 265, for the smallest S
whose chunk counts fit `nblk`:

```python
        lo = (tot + fx.Int32(nblk - 1)) // nblk
        lo = (lo < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), lo)
        hi = (tot + fx.Int32(nblk - rows - 1)) // (nblk - rows)
        hi = (hi < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), hi)
```

### 5. Row-spanning chunks, and the two tests that send the launch back to row-aligned ones

`kernel_1/` from line 397: `A` from the rows' summed steps with `SEGC` charged each; then a count of chunks that would
hold more than `MAXSEG` segments (`nbad`) must be 0:

```python
            A = (vbase + fx.Int32(nblk - 1)) // nblk
            A = (A < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), A)
            spans = A + fx.Int32(SPANMIN) <= S
```

### 6. The block order of the table's splits, and an even chunk's key range

`kernel_1/` from line 332 (any split but the planner): XCD `b % 8` takes a contiguous run of (request, chunk, row);
an even chunk's range from line 507 (`sS = (sst + KS - 1) // KS` steps).

```python
        if const_expr(not PLAN):
            # Each XCD runs a contiguous run of the CTAs in request-chunk-major order, so the RPR CTAs reading the
            # same keys share its L2.
            xx = b % NXCD
```

### 7. The in-launch merge: publish, arrive, complete or wait

`kernel_1/` `merge_row` (line 546): `flush_out` publishes, `s_waitcnt(vmcnt=0)` and a barrier before the arriving OR;
`completer` zeroes the word, `waiter` polls up to `WAIT_TICKS` and may abandon; at line 677:

```python
                mres = fx.Int32(_if_else(arrived == full, completer, waiter, [T.i32])[0])
```

Not this: a load of a partner's partial or lse issued before the wait: 0.20–1.56 million wrong elements over 4 calls
at every split count tested on the FlyDSL MLA decode of this shape (`../attention/split_kv.md` §2, E64).

### 8. What a call launches and allocates

`kernel_1/` `launch_all` (line 1471): `nblk` workgroups of 768 threads, then no combine, `comb_kernel` from
`WIDEROWS` rows, or `comb_wide`; `po` (a 128 KiB partial per slot), `pl` and the arrival words `mt` allocated every
call, not cleared (line 1490):

```python
        mt = torch.empty((rows * (FLP if MERGE else 2),), dtype=torch.int32, device=q.device)
```

### 9. The 64-pair-row kernel: its wave table and what its build decides

`kernel_2/` (line 21, `VTILES` at 39, `FOLD` at 181): `VTILES` the 16-value tiles of the six value waves (sum 32,
even for the paired store; `VTILES_LASTPOLL` where the last wave polls); `FOLD` the in-launch merge up to `SC1ROWS` 32.

```python
VTILES = (6, 6, 2, 2, 8, 8)
VTILES_LASTPOLL = (8, 8, 2, 2, 6, 6)
```

### 10. The two-workgroups-a-chunk kernel: its wave tables and where its merge runs

`kernel_3/decode_small.py` (line 20): `HS` workgroups a chunk, `VPAIRS` the piece pairs a value wave gathers,
`MAXCH` 32 chunks a row (one 32-bit arrival word), `FOLD = rows >= FOLDROWS` (12, line 138).

```python
NHEAD = 128
HS = 2  # CTAs a chunk, each half of the heads
```

## Result

aiter's time over the kernel's, per size, on the graph timer; "Launched" is the partial kernel's grid. Query length
5, 7,500 local rows, `kernel_1/` behind the table (batch 10 not timed; the others on the source without the clamp)
*(field, E1)*:

| Batch | 1 | 2 | 6 | 8 | 12 | 16 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|---|---|---|
| Split, launched, merge | planner, 256, combine | 24, 240, combine | 8, 240, launch | 6, 240, launch | 4, 240, launch | 3, 240, launch | 2, 240, launch | planner, 256, combine | 1, 240, none |
| aiter / kernel | 1.69 | 1.40 | 1.29 | 1.26 | 1.26 | 1.26 | 1.27 | 1.13 | 1.29 |
| Kernel µs | 31.1 | 38.1 | 60.4 | 71.1 | 92.8 | 114.8 | 156.0 | 226.1 | 282.0 |

`kernel_3/` (query length 6, 12,500) and `kernel_4/` (query length 5; 12,500 at batch 6–24, 7,500 at 48, 96)
*(field, E2)*:

| File, batch | `kernel_3/` 1 | `kernel_3/` 2 | `kernel_4/` 6 | 10 | 16 | 24 | 48 | 96 |
|---|---|---|---|---|---|---|---|---|
| Split, launched, merge | planner, 256, combine | planner, 256, launch | 8, 240, combine | 5, 250, launch | 3, 240, launch | 2, 240, launch | 1, 240, none | 1, 480, none |
| aiter / kernel | 1.60 | 1.38 | 1.16 | 1.18 | 1.19 | 1.18 | 1.25 | 1.20 |
| Kernel µs | 30.9 | 46.0 | 88.4 | 121.5 | 177.4 | 252.1 | 293.4 | 580.6 |

Query length 8 (`kernel_2/`, `kernel_5/`) was not timed for this page. o agrees with aiter's to 48 dB or more, lse
116 dB or more *(field, E1, E2)*. Stored with the five carried kernels, one later run each: 1.074–2.004 at 69 sizes,
none under 1.05 *(field, E3)*.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, paired readings of the library's graph timer (the call replayed in a CUDA graph, the cache flushed before each call), 8 rounds after one discarded, kernel and aiter in one process on one GPU] `kernel_1/` without its clamp of negative table entries, behind `kernel_1/kernel.py`, against aiter's `mla_decode_fwd` (causal, round-robin shard, schedule planned once per `kv_indptr`), batch 1 / 2 / 6 / 8 / 12 / 16 / 24 / 32 / 48: aiter / kernel 1.69 / 1.40 / 1.29 / 1.26 / 1.26 / 1.26 / 1.27 / 1.13 / 1.29; kernel µs 31.1 / 38.1 / 60.4 / 71.1 / 92.8 / 114.8 / 156.0 / 226.1 / 282.0; aiter µs 52.7 / 53.2 / 77.9 / 89.7 / 117.0 / 144.3 / 197.5 / 256.0 / 364.3; o SNR 52 dB or more, lse 120 dB or more (query length 5, 128 heads, 7,500 KV rows a request on the rank, cp_world_size 8, cp_rank 7, pool of 16,777,216 rows)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, the ruler of E1] `kernel_3/` at batch 1 / 2 (query length 6, 12,500 KV rows a request on the rank): aiter / kernel 1.60 / 1.38, kernel µs 30.9 / 46.0, aiter µs 49.2 / 63.4; `kernel_4/` at batch 6 / 10 / 16 / 24 (query length 5, 12,500) and 48 / 96 (query length 5, 7,500): aiter / kernel 1.16 / 1.18 / 1.19 / 1.18 / 1.25 / 1.20, kernel µs 88.4 / 121.5 / 177.4 / 252.1 / 293.4 / 580.6, aiter µs 102.2 / 144.0 / 211.4 / 296.9 / 366.8 / 693.6; o SNR 48 dB or more, lse 116 dB or more (128 heads, cp_world_size 8, cp_rank 7, pool of 16,777,216 rows)
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 5 carried kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_1/`, batch, n_indices, n_offsets: speedup (µs): (3, 22500, 4): 1.305 (44.2); (4, 30000, 5): 1.352 (48.8); (5, 37500, 6): 1.24 (54.4); (7, 52500, 8): 1.22 (68.6); (9, 67500, 10): 1.188 (83.5); (10, 75000, 11): 1.355 (75.7); (11, 82500, 12): 1.165 (97.5); (13, 97500, 14): 1.137 (110.0); (14, 105000, 15): 1.14 (117.0); (15, 112500, 16): 1.137 (123.0); (17, 127500, 18): 1.159 (131.0); (18, 135000, 19): 1.103 (143.0); (19, 142500, 20): 1.128 (147.0); (20, 150000, 21): 1.193 (156.0); (21, 157500, 22): 1.083 (165.0); (22, 165000, 23): 1.095 (170.0); (23, 172500, 24): 1.087 (177.0); (25, 187500, 26): 1.088 (181.0); (26, 195000, 27): 1.105 (193.0); (27, 202500, 28): 1.079 (204.0); (28, 210000, 29): 1.09 (210.0); (29, 217500, 30): 1.091 (216.0); (30, 225000, 31): 1.087 (223.0); (31, 232500, 32): 1.087 (230.0); (33, 247500, 34): 1.085 (243.0); (34, 255000, 35): 1.108 (243.0); (35, 262500, 36): 1.18 (255.0); (36, 270000, 37): 1.086 (262.0); (37, 277500, 38): 1.09 (268.0); (38, 285000, 39): 1.101 (272.0); (39, 292500, 40): 1.086 (281.0); (40, 300000, 41): 1.074 (290.0); (41, 307500, 42): 1.092 (293.0); (42, 315000, 43): 1.077 (303.0); (43, 322500, 44): 1.081 (312.0); (44, 330000, 45): 1.083 (315.0); (45, 337500, 46): 1.079 (323.0); (46, 345000, 47): 1.077 (329.0); (47, 352500, 48): 1.078 (336.0); `kernel_2/`, batch, n_indices, n_offsets: speedup (µs): (1, 12500, 2): 2.004 (29.5); (2, 25000, 3): 1.69 (44.3); `kernel_3/`, batch, n_indices, n_offsets: speedup (µs): (1, 12500, 2): 1.618 (30.2); (2, 25000, 3): 1.376 (45.8); `kernel_4/`, batch, n_indices, n_offsets: speedup (µs): (6, 75000, 7): 1.262 (81.8); (10, 125000, 11): 1.247 (117.0); (16, 200000, 17): 1.193 (178.0); (24, 300000, 25): 1.156 (260.0); (48, 360000, 49): 1.224 (301.0); (96, 720000, 97): 1.173 (603.0); `kernel_5/`, batch, n_indices, n_offsets: speedup (µs): (3, 37500, 4): 1.648 (71.5); (4, 50000, 5): 1.202 (86.3); (5, 62500, 6): 1.7 (106.0); (6, 75000, 7): 1.755 (123.0); (7, 87500, 8): 1.794 (141.0); (8, 100000, 9): 1.14 (149.0); (10, 125000, 11): 1.616 (189.0); (12, 150000, 13): 1.769 (220.0); (14, 175000, 15): 1.538 (257.0); (16, 200000, 17): 1.101 (273.0); (18, 225000, 19): 1.756 (327.0); (20, 250000, 21): 1.601 (353.0); (22, 275000, 23): 1.447 (394.0); (24, 300000, 25): 1.366 (421.0); (26, 325000, 27): 1.225 (472.0); (28, 350000, 29): 1.146 (512.0); (30, 375000, 31): 1.088 (538.0); (40, 500000, 41): 1.467 (719.0); (44, 550000, 45): 1.325 (802.0); (48, 600000, 49): 1.219 (873.0); the accuracy check stored with every size reads passed
