---
title: "MLA of one query token per request over a table-named pool of 576-value fp8 rows, 96 heads, batch 1–112 (FlashMLA's API, bf16 query; aiter's, fp8 query): a chunk per 8-wave workgroup, logit and value waves a step apart, the split found in the launch, then a combine"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["one query token per request", "96 heads", "batch 1-20", "batch 24-64", "batch 5-112", "4K-131K KV rows per request", "split-kv"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's Gluon MLA kernel (`mla_gluon`) on the same block table, as stored with each kernel, one run per kernel", value: "2-D table read up to per-request lengths: 3.449–8.76 at batch 5–40 and 4.052–9.178 at batch 8–112; flat table cut by cumulative lengths: 5.383–18.858 at batch 8–60", gpu: MI355X, workload: "bf16 query (batch × 1 × 96 × 576), fp8 pool of 0.76–1.38 million one-row pages; 84 stored sizes", date: "2026-12"}
  - {metric: "speedup over aiter's assembly MLA kernel (`mla_decode_fwd`) behind its persistent schedule of 64 splits a request, as stored with each kernel, one run per kernel", value: "1.111–1.744 at batch 1–20 (lowest 1.111 at batch 4 with 65,536 rows a request); 1.216–1.413 at batch 24–64 (lowest 1.216 at batch 32 with 131,072 rows a request)", gpu: MI355X, workload: "fp8 query (batch × 96 × 576), fp8 pool of 16,777,216 rows, device-read query and KV scales; 26 stored sizes", date: "2026-12"}
---

# MLA of one query token per request over an fp8 pool, 96 heads: a chunk per 8-wave workgroup, split inside the launch

All four sources: a partial launch where an 8-wave workgroup takes one chunk of a request's rows (three waves on
logits, five on values one step behind), then a combine launch; a "step" is 32 keys. 128 heads, several causal
query tokens: [cases/mla_cprr_split_kv](mla_cprr_split_kv.md); op card [attention/split_kv](../attention/split_kv.md).

| File under `sources/mla_one_query_fp8_pool_96_heads/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlashMLA's API, 2-D block table with per-request lengths: chunks inside one request, keys widened to bf16 in LDS, bf16 MFMAs, every request through the combine; batch 5–112 (75 sizes) | 834 |
| `kernel_2.py` | FlashMLA's API, flat table cut by cumulative lengths: as `kernel_1.py`, plus chunks spanning up to 3 requests from 44 requests; batch 8–60 (9 sizes) | 1,012 |
| `kernel_3.py` | aiter's API, 64-bit pool addresses: raw fp8 keys in LDS, logits on fp8 16x16x128 MFMAs, values widened to f16; one round of the CUs, two workgroups a chunk up to 4 requests; batch 1–20 (14 sizes) | 938 |
| `kernel_4.py` | aiter's API: a ring of 4 raw fp8 tiles filled by DMA two steps ahead, logits on fp8 32x32x64 MFMAs, chunks spanning requests from 28; batch 24–64 (12 sizes) | 1,058 |

## Applies when

- **Op.** 96 query rows against 4,096–131,072 gathered pool rows a request. Request b reads the pool rows its table names; logit = q · row × scales over 576 values (rotary last);
  value = the row's first 512 × `kv_scale`; `output` the softmax-weighted sum, `lse` the natural log-sum-exp. A
  request with no row gets 0 and −inf.
- **FlashMLA's API** (`kernel_1.py`, `kernel_2.py`): `q` bf16 (batch × 1 × 96 × 576); pool fp8 e4m3, one row a
  page; int32 `block_table` (batch × width) read to `cache_seqlens[b]`, or flat cut by `cu_seqlens_k`; `sm_scale`,
  `kv_scale` host floats; `output` bf16 (batch × 1 × 96 × 512), `lse` fp32. Baseline aiter's `mla_gluon`.
- **aiter's API** (`kernel_3.py`, `kernel_4.py`): `q` fp8 (batch × 96 × 576); pool (slots × 1 × 1 × 576); int32
  `kv_indptr`, `kv_indices`; `q_scale`, `kv_scale` one-element fp32 tensors; `o` bf16, `lse` fp32. Baseline aiter's
  assembly `mla_decode_fwd`, persistent schedule (fast mode, 64 splits a request) planned outside the timed call.
- **Accuracy** `bounded`: FlashMLA's API `output` within 1e-2 absolute plus 1e-2 + 2⁻⁷ relative; aiter's `o` SQNR
  20 dB against fp32; `lse` within 1e-3 absolute and relative. Passed at all 110 sizes. FlyDSL 0.3.2+.

## Counter-signals

- **Batch 4 at 65,536 rows a request (1.111) and batch 32 at 131,072 (1.216): the longest requests are the weakest.**
  The same kernels stored 1.744 at 4,096 rows and 1.354 at 23,678 (batch 4), 1.369 at 4,096 (batch 32)
  *(field, E3)*. No stored size is under 1.05.
- **The two speedup sets have different baselines** (`mla_gluon` for E1, E2; the planned assembly kernel for E3);
  the FlashMLA and aiter-API sources were not timed against each other: the margins do not rank the designs.
- **Every call allocates scratch:** three `torch.empty` (partials, their log-sum-exps, the chunk table) before the
  two launches (§ Code 5); the cost in an eager call was not timed; keep the buffers in a serving path.
- **A build per shape** (scales, batch, table size; `sm_scale`, and `kv_scale` in the FlashMLA sources, are folded in).
  `kernel_3.py`/`kernel_4.py` round the table length to a power of two; `kernel_2.py` keys on the flat table's
  exact length, so another total length compiles both kernels again.
- **32-bit pool offsets in the FlashMLA sources** (int32 words, 32-bit element offsets); the aiter-API sources form
  64-bit row addresses, "it may span more than 2^31 words". Stored FlashMLA pools: 0.76–1.38 million rows.
- **No short requests stored** (mean request ≥ 4,096 rows): the plan and combine at a few hundred rows are in no
  stored number (`../attention/measurement.md` §8).
- **Not covered:** several query tokens, causal mask, heads other than 96 (a literal in every file), pages of more
  than one row, sinks.

## Mechanism

*(field, E1, E2, E3)*; rows a request = table length over batch.

| Source | Batch | Rows a request (mean) | Stored speedup | Kernel, µs | Baseline |
|---|---|---|---|---|---|
| `kernel_1.py` | 5–40 (16 counts × 4 pools) | drawn from 1–131,073 | 3.449–8.76 | 67.9–537.0 | Gluon |
| `kernel_1.py` | 8–112 (11 counts) | drawn from 1–112,431 | 4.052–9.178 | 109.0–1200.0 | Gluon |
| `kernel_2.py` | 8–60 (9 counts) | 23,678 | 5.383–18.858 | 52.2–259.0 | Gluon |
| `kernel_3.py` | 1–20 (12 counts) | 23,678 | 1.323–1.705 | 19.0–86.8 | assembly |
| `kernel_4.py` | 24–64 (10 counts) | 23,678 | 1.29–1.413 | 99.6–231.0 | assembly |

**The partial launch, common to the four** (§ Code 1–3).
- **8 waves on one chunk**, 32 keys a step. Waves 0–2: logits and softmax of two 16-head tiles each (one each
  where two workgroups share a chunk). Waves 3–7: the previous step's value GEMM, 7 or 6 of the 32 value tiles of
  16 dims, and between steps they bring in the keys ahead (table entry, then 16-byte pieces of the row; by DMA in
  `kernel_4.py`).
- **One barrier a step;** key tiles rotate in LDS (two steps back is overwritten); weights reach the value waves
  in two alternating LDS copies. The running max is raised only when a ballot finds a head that gained more than
  2⁸ (`TAU`); value waves skip a factor of 1.0 ([attention/softmax](../attention/softmax.md) §6).
- **The split is found inside the launch, by every wave.** A lane per request length; a wave reduction gives the
  total steps, a bisection (≤ `NBIS` rounds) the fewest steps S for which request-internal chunks fit the grid, a
  prefix scan places the workgroup's chunk. No host plan, no planning launch, no table between calls
  ([attention/split_kv](../attention/split_kv.md) §4, §5). Workgroups past the last chunk exit.
- `kernel_3.py`'s value waves raise `s_setprio` around their MFMAs: "the value GEMM bounds the step". A chunk's
  partial is divided by the rounded weights the value GEMM read, "so normalizing cancels their rounding".

| | `kernel_1.py`, `kernel_2.py` | `kernel_3.py` | `kernel_4.py` |
|---|---|---|---|
| Keys in LDS | widened to bf16 (`cvt_scalef32_pk_bf16_fp8`), three tiles | raw fp8 at a 592-byte pitch, three tiles | raw fp8, piece-major, ring of four, DMA two steps ahead |
| Logits | `mfma_f32_16x16x32_bf16` | four `mfma_scale_f32_16x16x128_f8f6f4` + rotary on two `mfma_f32_16x16x32_fp8_fp8` | nine `mfma_scale_f32_32x32x64_f8f6f4` a step, 32 keys × 32 heads |
| Values | bf16 MFMA, bf16 weights | fp8 widened exactly to f16, `mfma_f32_16x16x32_f16` | as `kernel_3.py` |
| Partials | bf16 | f16; write-through (`sc1`) up to 6 requests | f16 |

**Chunks and grid** (§ Code 4).
- `kernel_1.py`: chunks inside one request; rounds of one workgroup per CU: 1 up to 16 requests, 2 to 32, 1 to 40,
  2 to 64, 3 to 80, else 4. Every request goes through the combine.
- `kernel_2.py`, `kernel_4.py`: 1 round up to 64 requests, 3 to 80, else 4. From 44 (`kernel_2.py`) or 28
  (`kernel_4.py`) requests a second split lays requests back to back in a virtual step space, each behind 15 phantom
  steps that "charge a chunk the fixed cost of starting a row", cut into equal chunks; used when it saves at least
  12 steps (2 in `kernel_4.py`) and no chunk holds more than 3 request segments. A request's only chunk writes
  `output` and `lse` itself.
- `kernel_3.py`: one round; up to 4 requests two workgroups share each chunk, half the heads each; shortest chunk 6
  steps at 1 request, 8 above; a request's only chunk writes the output.

**Combine.** A workgroup per (request, head), or (request, 4 heads) in `kernel_4.py` from 32 requests; lane groups
merge chunks online and meet in a fixed tree, "so the merge is the same bits on every run"; `kv_scale` and the bf16
rounding are applied here. Cost: [attention/split_kv](../attention/split_kv.md) §1.

**Taken from the call, written in** (read from the sources). Batch is a build constant, its thresholds (rounds,
44/28, 4 and 6, 32) written in; request lengths are read on the device; table size bounds the bisection; CUs from
the device. Written in: the 32-key step, shortest chunk, 96 heads, the row (576 = 512 + 64, 36 pieces of 16 bytes;
value tiles 7 + 7 + 6 + 6 + 6), `sm_scale`.

- **Moving to another head count** (read from the sources; not built or timed). 96 is the wave plan, cut into
  whole 16-head tiles by floor divisions with no assert and no head-row mask:
  - Logit waves: `NQT = NHEAD // 16` tiles, `TPW = 2` a wave, `NQW = NQT // TPW` waves (module constants of all
    four). A logit wave loads query rows `(uw * TPW + j) * 16 + lr` (`kernel_1.py`, `kernel_2.py`, `kernel_3.py`),
    or `uw * 32 + hl` for its one 32-head tile (`kernel_4.py`). `kernel_3.py` recomputes them per build
    (`HC = NHEAD // HS` heads a workgroup, two a chunk up to `HSPLIT` rows; `NQT = HC // 16`, `TPW = NQT // NQW`),
    so HC / 16 must be a multiple of NQW.
  - Value waves are the `NWT - NQW` others of 8; their split of the 32 value tiles is by hand: `PDV = 7`, branches
    by wave index (from `NQW` or `NWT`) pick who takes `PDV` or `PDV - 1`. Key-piece tables follow NQW:
    `KTH = NQW * 64 // 32` threads a key and `R7 = DQK // 16 - NW6 * KTH` under `assert R7 % KTH7 == 0`
    (`kernel_1.py`, `kernel_2.py`); `P6 = (6, 6, 0)` for waves `NQW`, `NWT - 2`, `NWT - 1` (`kernel_3.py`);
    `NGW = NWT - NQW - 2` gathering waves under `assert PPW * NGW * 32 == DQK` (`kernel_4.py`).
  - Sized by NHEAD: epilogue loops of `NHEAD * DV // 8 // THREADS` (`kernel_2.py`, `kernel_4.py`), `VTW`
    (`kernel_3.py`, `kernel_4.py`), `ib`, the partial buffers, the combine grid (`kernel_4.py`'s narrow combine:
    `HG = 4` heads a workgroup, `rows * (NHEAD // HG)`). Wider: [cases/mla_cprr_split_kv](mla_cprr_split_kv.md).
- **Another row width:** re-derive the piece tables (`P6`, `R7`, `NW7` in `kernel_3.py`; `NW6`, `KTH7` in the bf16
  sources; asserted on 576) and the 592-byte pitch.
- **The other query dtype:** bf16-query sources widen keys (bf16 MFMAs), fp8 ones keep fp8; neither built the other way.
- **Thresholds** were set on these sizes and one GPU model: race them again.

## Code

Port from `sources/mla_one_query_fp8_pool_96_heads/`.

### 1. The split, found by bisection in every wave

`kernel_3.py`, line 308: `_plan` gives the per-request state and bounds, `_fits` tests a chunk of `mid` steps.

```python
            fit = _fits(pl, mid)
            bres = yield [fit.select(lo_, mid + fx.Int32(1)), fit.select(mid, hi_)]
```

### 2. fp8 logits: four wide-K MFMAs and the rotary pair, reads three ahead

`kernel_3.py`, line 567: ten key units a step, `bb < 4` on the 16x16x128 MFMA, the rotary unit on two 16x16x32
fp8 ones; a read is issued `QLA` (3) units ahead. fp8 atoms: [attention/mfma_layout](../attention/mfma_layout.md) §8.

```python
                        if u + QLA < 10:
                            kvs.append(kread(kbase, unit(u + QLA)))
```

### 3. The rescale only when a head gained more than `TAU`

`kernel_3.py`, line 606; `_keep_branch` is an empty side-effecting asm that "keeps LLVM from if-converting the
enclosing branch into selects".

```python
                        fx.Int64(rocdl.ballot(T.i64, mloc[j] > mr[j] + fx.Float32(TAU))) != fx.Int64(0)
```

### 4. `kernel_4.py`: chunks that span requests, in a virtual step space

`kernel_4.py`, line 325: each request costs its steps plus `SEGC`; `A` is the virtual chunk, `S` the
request-aligned one ([attention/split_kv](../attention/split_kv.md) §5).

```python
            spans = A + fx.Int32(SPANMIN) <= S
```

### 5. Two launches behind three allocations

`kernel_3.py`, `launch_all` (line 902) and `launch` (line 910): the three tensors are new in every call.

```python
        po = torch.empty((NSLOT * NHEAD * DV,), dtype=torch.float16, device=q.device)
```

## Result

Per size in E1–E3. `kernel_1.py`: lowest 3.449 at batch 5, highest 8.76 at batch 24 (pools of 1.048–1.050 million
pages); 4.052 at batch 8 to 9.178 at batch 24 (760,149 pages). `kernel_2.py`: 5.383 at batch 8 to 18.858 at 24.
`kernel_3.py`: 1.705 at batch 1 down to 1.323 at 20, `kernel_4.py`: 1.29–1.413 over batch 24–64, both at
23,678 rows a request (longer requests: § Counter-signals).

Not timed: the in-launch plan against a host plan, request-spanning against request-aligned chunks at one batch,
the DMA ring against register gathers, fp8 against bf16 logits on one API, the combine apart from the partial
launch, requests of a few hundred rows, a second GPU, any port.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with the two delivered kernels of one source text as of this month, one run each; the ruler's settings are not stored with the values] bf16 query, 96 heads, 2-D block table read up to per-request lengths, baseline aiter's `mla_gluon`; 64 sizes at batch 5, 6, 8, 10, 12, 15, 16, 18, 20, 24, 25, 30, 32, 35, 36, 40 × pools of 1,048,006, 1,048,747, 1,049,488 and 1,049,855 pages, table width 131,073: 3.449–8.76, 67.9–537.0 µs; 11 sizes at batch 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, a pool of 760,149 pages, table width 112,431: 4.052, 6.119, 9.178, 6.426, 6.254, 7.747, 5.658, 6.326, 5.196, 5.319, 4.578 (109.0–1200.0 µs); none below 1.05; the accuracy check stored with every size reads passed (MLA, one query token a request, fp8 pool, 2-D block table)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] bf16 query, 96 heads, flat block table of 23,678 × batch entries cut by cumulative lengths, a pool of 1,376,021 pages, baseline aiter's `mla_gluon`; batch: speedup (µs): 8: 5.383 (52.2); 12: 7.571 (67.6); 16: 9.513 (82.6); 24: 18.858 (113.0); 32: 14.307 (146.0); 40: 10.797 (179.0); 48: 12.261 (212.0); 56: 9.702 (240.0); 60: 11.084 (259.0); the accuracy check stored with every size reads passed (MLA, one query token a request, fp8 pool, flat block table)
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] fp8 query, 96 heads, a pool of 16,777,216 rows, `sm_scale` 0.0722, baseline aiter's `mla_decode_fwd` on its persistent schedule of 64 splits a request; batch 1–20, 23,678 rows a request: 1.705 (19.0 µs), 1.598 (24.3), 1.443 (29.8), 1.354 (34.8), 1.468 (36.5), 1.465 (38.8), 1.395 (47.2), 1.418 (52.5), 1.387 (60.1), 1.393 (65.9), 1.347 (73.9), 1.323 (86.8) at batch 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20; batch 4 with 4,096 and 65,536 rows a request: 1.744 (18.2), 1.111 (70.1); batch 24–64, 23,678 rows a request: 1.413 (99.6), 1.3 (113.0), 1.298 (125.0), 1.331 (136.0), 1.321 (150.0), 1.335 (160.0), 1.329 (174.0), 1.312 (201.0), 1.302 (213.0), 1.29 (231.0) at batch 24, 28, 32, 36, 40, 44, 48, 56, 60, 64; batch 32 with 4,096 and 131,072 rows a request: 1.369 (42.5), 1.216 (651.0); none below 1.05; the accuracy check stored with every size reads passed (MLA, one query token a request, fp8 query and pool)
