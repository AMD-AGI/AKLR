---
title: "MXFP4 MoE experts with the pre-expert RMSNorm inside, one unweighted bf16 row per route: model dim 4096, intermediate dim 4096, top-8, 32 of 256 experts on the rank — four FlyDSL kernels by token count from 1 to 8192: three launches (a norm-and-quantize gather that places rows with an atomic counter, two split-K GEMMs on 16- or 32-row tiles) up to 1691 tokens in one file and up to 512 in another; five launches above 512 tokens in the files that reach 8192, on 128-row tiles from 1024 or 1504"
kind: case
ops: [moe, fused_moe, grouped_gemm, norm]
dtypes: [mxfp4, bf16]
regimes: ["tokens 1-16", "tokens 24-512", "tokens 520-8192"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 (the speedups stored with the four kernels, one run per kernel); the rest is read from the kernels' source"
measured:
  - {metric: "speedup over what vLLM 0.34.0 runs for the op on aiter (its RMSNorm-and-expand Triton kernel, then aiter's fused_moe at per_1x32), as stored with kernel_1.py, one run", value: "1.179–2.234 at the 134 sizes from 1 to 1691 tokens", gpu: MI355X, workload: "model dim 4096, intermediate dim 4096, top-8, 32 of 256 routed experts on the rank (mask of 257), MXFP4 weights in aiter's 16×16 preshuffle", date: "2026-12"}
  - {metric: "speedup over the same baseline, as stored with kernel_2.py, one run", value: "1.057–1.96 at the 81 sizes from 1 to 8192 tokens", gpu: MI355X, workload: "the same layer", date: "2026-12"}
  - {metric: "speedup over the same baseline, as stored with kernel_4.py, one run", value: "1.538–1.82 at the 29 sizes from 4048 to 8192 tokens", gpu: MI355X, workload: "the same layer", date: "2026-12"}
---

# MXFP4 MoE experts with the pre-expert RMSNorm, one bf16 row per route (model dim 4096, intermediate dim 4096, top-8, 32 of 256 experts on the rank)

The experts of vLLM's Muse Spark MoE layer on one expert-parallel rank, from the pooled rows (before their RMSNorm)
to each route's unweighted expert output; the router, the routing weights and the sum over a token's routes stay with
the caller. "m" is the tokens in a call; a route is one (token, expert) pair, 8 a token; a local route is one whose
expert this rank holds.

| File under `sources/mxfp4_moe_norm_per_route_dim4096/` | What it is |
|---|---|
| `kernel_1.py` | FlyDSL, three launches at every size: a per-token gather that places rows with a global atomic counter, then the two expert GEMMs; 134 sizes, 1–1691 tokens. Port from it up to 1691 |
| `kernel_2.py` | FlyDSL, the plainest file: the routing inside the gather up to 512 tokens (three launches), five launches with 128-row tiles from 1024; 81 sizes, 1–8192 |
| `kernel_3.py` | FlyDSL, `kernel_2.py` with one build per 256-token bucket above 512, grids sized by the rows that can be local, small-tile GEMMs up to the 1280 bucket; 151 sizes, 520–8192 |
| `kernel_4.py` | FlyDSL, `kernel_3.py` with, from the 4096 bucket, padding row blocks skipped, an expert's partial last tiles grouped, a gather of the routed rows only; 29 sizes, 4048–8192. Port from it from 4048 |

Each file has its host entry `run` at its end; `kernel_2.py` is 50 diff lines from `kernel_3.py`, 241 from
`kernel_1.py`; `kernel_3.py` 827 from `kernel_4.py`. Nearest pages ([moe/INDEX](../moe/INDEX.md)):
[fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md), [its few-tokens fold](fused_moe_shuffled_16x16_few_tokens.md),
[fused_moe_interleave_swiglu](fused_moe_interleave_swiglu.md), [fp8_moe_gluon_dim3072](fp8_moe_gluon_dim3072.md),
[fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md).

## Applies when

- **Op.** Per row, RMSNorm in fp32, `x · rsqrt(mean(x²) + eps) · (norm_weight + gain_center)`, rounded to
  bf16. Per local route, `down(silu(gate(x)) · up(x))` on that expert's MXFP4 weights, the row quantized to MXFP4
  (e2m1, one E8M0 scale per 32) and the intermediate rounded to bf16 and quantized the same way; the result is that
  route's row of `out`, no routing weight. A route to another rank's expert gets a row of zeros.
- **Operands.** `hidden_states` bf16 (m, 4096); `norm_weight` bf16 (4096); `topk_ids` int32 (m, 8), global ids 0–255,
  distinct within a row; `expert_mask` int32 (257): 1 for the rank's 32 experts (the weights hold them in mask order),
  0 for the others and the last slot (no expert); `w1` fp4 (32, 8192, 4096), gate rows then up rows, `w2` (32, 4096,
  4096), both in aiter's 16×16 preshuffle; `w1_scale` (32, 8192, 128), `w2_scale` (32, 4096, 128), E8M0 per 1 × 32,
  shuffled; `eps` 1e-6, `gain_center` 1.0; `out` bf16 (m, 8, 4096), the caller's buffer.
- **Baseline.** vLLM 0.34.0's `MuseSparkMoE._pool` calls `fused_rmsnorm_expand` (a Triton kernel writing each
  normalized row once per route), then `MuseSparkAiterExperts.apply` passes those m × 8 rows to aiter's `fused_moe`,
  each with its route's id and the mask's last slot, unit weights. The baseline is a copy of that Triton kernel, then
  `aiter.fused_moe.fused_moe` with `per_1x32`, SiLU, gate and up separated, the expert mask, dispatch policy 0.
- **Accuracy.** `bounded`: `out` within an SQNR of 10 dB or more of a reference with the same roundings and
  quantizations at weight one; the check stored with each size reads passed *(field, E1, E2, E3, E4)*.
- **About one local route a token** under uniform routing (8 distinct of 256, 32 local; estimated): about m rows go
  through the GEMMs, and about 7 of a token's 8 rows of `out` are zeros the op writes.
- **Sizes.** Only the stored token counts (§ Mechanism); a build per count, or per 256-token bucket above 512.

## Counter-signals

- **1024 tokens in `kernel_2.py`: 1.057, the family's lowest; then 1.094 at 160 and 1.104 at 136–152.** Use the file the
  stored values rank first: `kernel_1.py` up to 1691 tokens (its value is the highest at each of its 134 sizes; at
  1024 1.276 (172.0 µs) against 1.175 (189.0) in `kernel_3.py` and 1.057 (208.0) in `kernel_2.py`), `kernel_4.py`
  from 4048 (highest at each of its 29; at 4096 1.626 against 1.46 and 1.445 in the others). From 2016 to 3584 only
  `kernel_2.py` and `kernel_3.py` store values, close to each other: 1.324 and 1.343 at 2048, 1.51 and 1.514 at 3072
  *(field, E1, E2, E3, E4)*.
- **Weakest of each file:** `kernel_1.py` 1.179 at 112, 1.184 at 96, 1.188 at 104; `kernel_3.py` 1.154 at 944, 1.156
  at 528, 1.157 at 608, 912, 968, 984; `kernel_4.py` 1.538 at 4184, 1.546 at 4168, 1.549 at 4104 *(field, E1, E3, E4)*. Each is one run.
- **The ratio steps at 1026 tokens, and the step is the baseline's.** `kernel_1.py` 1.276 at 1024 (172.0 µs), 1.511
  at 1026 (173.0 µs); `kernel_2.py` 1.057 (208.0) and 1.252 (208.0) *(field, E1, E2)*. The kernel times barely move:
  the baseline goes from about 220 to 261 µs (estimated: ratio × kernel time). Do not put ratios from 1026 on one curve
  with those below.
- **`kernel_1.py` keeps a counter tensor between calls** (per device; the down launch zeroes it): calls on one device
  must not overlap; untested (§ Code 9; `../pitfalls/state_kept_across_calls.md`). The other files keep nothing.
- **Row order within an expert is arrival order** (atomics) in `kernel_1.py` and above 512 tokens in the other
  three; no sum depends on it (read from the source); bitwise
  repeatability across runs was not checked.
- **The bf16 atomic add into `out` is never reached:** a row has one real id and the mask's last slot, so one local
  route or none; `kernel_1.py` passes the constant 1 for the count.
- **Limits that do not raise:** route counts sit one expert a lane (64-bit ballots), at most 64 experts on the rank;
  `_route_masked` takes the mask's prefix sum one entry a thread of 1024, at most 1024 mask entries.
- **Built and checked only at the stored sizes**, none above 8192 tokens; each file carries paths no stored size
  reaches (in all four `_reduce_masked` and several `_gemm1`/`_gemm2` options): treat them as untested.
- **Not timed:** each launch alone, the zero stores of `out` (512 MiB at 8192 tokens, estimated), any port.

## Mechanism

The four kernels by token count: launches, tiles, and the stored speedup range and kernel time *(field, E1, E2, E3,
E4)*. A cell of the fourth column names what differs from the row above. Above 512 tokens `kernel_1.py`, `kernel_3.py`
and `kernel_4.py` build for the count rounded up to a multiple of 256 (the bucket); `kernel_2.py` for the count.

| Kernel | Stored token counts | Launches | Row tile; gate-up; down | Stored speedup, lowest – highest (at) | Stored time, µs |
|---|---|---|---|---|---|
| `kernel_1.py` | 1, 2, 4 | 3: `_gather_atomic` → `_stage1_small` → `_stage2_small` | 16 rows, a tile or a pair; 16 waves, K in 4 slices; 8 waves, K in 2 | 2.035, 2.234, 1.86 | 21.9, 22.9, 24.7 |
| | 8 | the same 3 | down: one wave per 64 columns, whole K | 1.444 | 52.6 |
| | 16–56 (6 sizes) | the same 3 | as at 1–4 | 1.202 (56) – 1.324 (16) | 63.1–122.0 |
| | 64–160 (13) | the same 3 | down: 4 waves of two 16-column groups, K in 2 | 1.179 (112) – 1.23 (136) | 121.0–143.0 |
| | 168–384 (20) | the same 3 | 32 rows; gate-up: 4 waves, whole K, up to 4 tiles (128 rows) a workgroup | 1.229 (224) – 1.289 (384) | 143.0–150.0 |
| | 400–512 (8) | the same 3 | 16 rows; gate-up: up to 8 tiles (128 rows) a workgroup | 1.267 (496) – 1.304 (416) | 150.0–156.0 |
| | 520–1024 (64; buckets 768, 1024) | the same 3 | 32 rows; gate-up as at 168; down: one wave per 64 columns | 1.251 (600) – 1.314 (640) | 159.0–174.0 |
| | 1026–1691 (19; buckets 1280–1792) | the same 3 | the same | 1.436 (1691) – 1.555 (1256) | 173.0–204.0 |
| `kernel_2.py` | 1–16 (5) | 3: `_gather_input` with the routing inside → `_stage1_small` → `_stage2_small` | 16 rows, a tile or a pair; 16 waves, K in 4; 8 waves, K in 2 | 1.239 (16) – 1.96 (2) | 25.1–66.5 |
| | 24–56 (5) | 3: `_route_gather` → `_stage1_small` → `_stage2_small` | the same | 1.136 (56) – 1.221 (24) | 83.9–130.0 |
| | 64–160 (13) | the same 3 | down: 4 waves of two 16-column groups | 1.094 (160) – 1.144 (72) | 129.0–160.0 |
| | 168–512 (28) | the same 3 | 32 rows; gate-up: 4 waves, whole K | 1.123 (496) – 1.198 (256) | 153.0–177.0 |
| | 1024–1691 (6) | 5: `_clear` → `_route_masked` → `_gather_input` → `_gemm1` → `_gemm2` | 128 rows × 128 gate + 128 up columns; down on 64-row halves × 128 columns | 1.057 (1024) – 1.332 (1536) | 208.0–219.0 |
| | 2048–8192 (24) | the same 5 | the gate-up launch also zeroes rows of `out` | 1.324 (2048) – 1.743 (7171) | 233.0–476.0 |
| `kernel_3.py` | 520–1272 (76; buckets 768–1280) | 5: `_clear` → `_route_masked` → `_gather_input` → `_stage1_small` → `_stage2_small` | the stages of `kernel_2.py` at 168–512 | 1.154 (944) – 1.236 (864) to 1024; 1.374 (1144) – 1.441 (1264) from 1056 | 172.0–199.0 |
| | 1504–8192 (75; buckets 1536–8192) | the 5 of `kernel_2.py` from 1024 | the stages of `kernel_2.py` from 1024 | 1.316 (1528) – 1.324 (1520) to 1528; 1.319 (2040) – 1.71 (7168) from 2016 | 217.0–473.0 |
| `kernel_4.py` | 4048–8192 (29; buckets 4096–8192) | the same 5 | padding row blocks skipped | 1.538 (4184) – 1.82 (7168) | 289.0–444.0 |

**Shared by the four files.**
- **Rows in pairs.** Inside the files a row of `out` has two ids, its route's expert and the mask's last slot, as the
  baseline passes them: `TOPK` is that 2, `REP` the model's top-k. An id's local slot is the count of set mask
  entries before it, −1 where its own entry is 0 (§ Code 2).
- **The gather is the norm, the first quantization and the sort's scatter.** A 256-thread workgroup holds a row, 8
  columns a thread per 2048; the sum of squares goes through a wave reduction and LDS; the result is rounded to bf16 in
  fp32 (§ Code 3). Four lanes' amax gives a 32-group's E8M0 exponent and `cvt_scalef32_pk_fp4_f32` packs 8 values a
  thread, stored straight into the gate-up's operand layout `[tile][K group of 32][row]`. No normalized bf16 copy and
  no token-order fp4 copy is written (`../moe/grouped_sorted_tokens.md` §7).
- **Tile to expert on the device** with a scan, a ballot and a popcount (`../moe/grouped_group_mapping.md` §5); grids
  are host upper bounds, the host reads no count back (`../moe/grouped_sorted_tokens.md` §2).
- **Scaled fp4 MFMA from global memory.** `mfma_scale_f32_16x16x128_f8f6f4`, fp4 both sides, fp32 accumulation; a
  lane loads its 32 fp4 values (16 B) straight into the operand from the shuffled weight; a scale dword holds four
  E8M0 bytes (rows n and n + 16, K groups kg and kg + 4) (§ Code 4; `../gemm/datapath.md` §10, §11,
  `../gemm/mainloop.md` §5).
- **Host.** One `flyc.compile` object per build launches the call's kernels (`../flydsl/gemm.md` § autotune §6).

**`kernel_1.py`** (§ Code 2, 9). `_gather_atomic` runs one workgroup per token: wave 0 takes the 8 ids one a lane,
finds each slot from five ballots of the mask, and takes a local route's row number from a global `atomicrmw add` on
the expert's counter; the four waves normalize and quantize once and store once per local route; expert e's tiles
start at e · ⌈tokens / tile rows⌉, so no prefix over the other experts is needed; the workgroup also zeroes the `out`
rows of non-local routes. `_stage1_small` copies the counters for the down launch, which stores zeros back. From 168
tokens up to 128 rows of one expert go to one gate-up workgroup, so a weight load feeds up to eight 16-row blocks.

**`kernel_2.py`: the routing three ways.** 1–16 tokens: every gather workgroup ranks all ids itself with ballots,
the sorted list in LDS. 24–512 (`_route_gather`): a workgroup reads every id into an LDS histogram, one integer atomic
each (0x10001 for an id before its own: high half = count before this workgroup); no sort launch. From 1024: `_clear`,
`_route_masked` (LDS atomic rank plus a global atomic base), `_gather_input` over the live tiles' rows.

**The small stages** (`_stage1_small`, `_stage2_small`; § Code 5–7).
- **Workgroup.** One tile, a pair, or (`kernel_1.py`'s gate-up) up to 128 rows of one expert, × 64 gate + 64 up or 64
  output columns. Experts with two or more tiles get the first workgroups. One body per count of 16-row blocks; a
  run-time branch takes the fewest that hold the live rows (`../moe/grouped_tile_pricing.md` §5).
- **K over waves.** With 16 waves the gate-up gives each of 4 column groups 4 slices of 8 K steps; slices past the
  first add through LDS (48 KiB at 16 waves) in slice order (`../gemm/small_m.md` §5).
- **Loads and epilogues.** Global straight into operands, no LDS; `_prefetch` queues step ks + n's loads (n 0–3 by
  size); weight loads carry `nt`. Gate-up epilogue through padded LDS, down stores bf16 pairs (§ Code 5–7).

**The 128-row stages** (`_gemm1`, `_gemm2`; § Code 8).
- **`_gemm1`.** Four waves on 128 rows × 128 gate + 128 up columns; K 4096 as 16 passes of two MFMA K steps;
  activations global → registers → LDS (20 KiB with scales) per pass, next weights issued before the current MFMAs;
  epilogue quantizes in registers. `_gemm2`: a 64-row half × 128 columns.
- **Tile order.** `_chiplet_order` (`../gemm/schedule_and_locality.md` §2); inside an expert a group of 4 row tiles
  takes consecutive workgroups per column tile (an expert's last incomplete group too in `kernel_4.py`).
- **Zero rows.** From 2048 tokens the gate-up zeroes the non-local `out` rows, "clearing them here overlaps the stores
  with the GEMM".

**What `kernel_3.py` and `kernel_4.py` add.** `kernel_3.py`: buckets; grids and scratch sized by the m × 8 rows that
can be local (at 8192 tokens 17,376 gate-up workgroups against 33,760 in `kernel_2.py`, 319,788,032 B of scratch
against 605,004,800, the builders' arithmetic); the small stages up to the 1280 bucket. `kernel_4.py`, from the 4096
bucket: bodies for 8, 4, 2, 1 live row blocks in `_gemm1` (4, 2, 1 in `_gemm2`); a gather of the routed rows only; a
tile's two down halves on consecutive workgroups.

**Against the other FlyDSL MoE pages.** The norm costs no launch and no copy (the few-tokens fold, §6 there,
quantizes inside stage 1); no launch sums routes and no data atomic runs; K is 4096 in both GEMMs, so both small
stages split K over waves. The atomics are integer, for row places (`../hardware/gfx950/memory_and_sync.md` §2.4).

**Porting** (read from the source; no port was made or timed). The token count, dims, top-k, experts on the rank,
mask length, eps and gain_center are build constants. Written in:

| Literal | In | Stands for | To re-derive |
|---|---|---|---|
| `K = 2`, `r // 2`, `r % 2`, `(token * REP + lane) * 2` | `_build`, `_pair_id`, `_gather_atomic` | two ids a row, the second the mask's last slot | another pairing: all of them and the down epilogues' count of local routes |
| `lane < E`, the 64-bit ballots | the tile maps, the gathers | one expert of the rank per lane | more than 64 experts on the rank: a scan over several waves; `kernel_1.py`'s input scratch grows as experts × ⌈tokens / tile rows⌉ tiles |
| `lane < REP`, the thresholds of `_config` | `_gather_atomic`, each file | a token's ids on wave 0; picks by routes, m × 8, made at this shape | top-k up to 64; another top-k or expert count: race the picks again (1344 routes is 168 tokens at top-8) |
| `D // 2048`, 256 threads, `range(1, 4)` | the gathers | a row over four waves, 8 columns a thread per 2048 | model dim a multiple of 2048, 8 more fp32 values a thread per 2048 columns; it also sets the gate-up's K steps, unrolled in the small stages (32 a body at K 4096 with one slice), and the down's grid |
| `(K // 8)`, `kg * 64`, `(I // 128)`, `(I // 256) * 64`, `n + I` | `_weight_offset`, `_scale_word`, the gate-up | aiter's 16×16 shuffle and its packed scales; up rows after gate rows | another weight layout: both functions. Intermediate dim a multiple of 256; it also sets the gate-up's grid (`I // 64` or `I // 128` column tiles) and the down's K steps |

## Code

Line numbers are of `kernel_1.py` unless named; shared functions sit at nearly the same lines in all four.

### 1. The picks by route count

`_config(M)`, line 1694; `M` is routes, tokens (or the bucket) × 8. `BM` tile rows, `WN*` × `WK*` column groups × K
slices, `LOADS*` the K steps prefetched, `ROWS1` the rows a gate-up workgroup takes; above 14336 routes the 128-row
stages. Race the thresholds again at another top-k or expert count (`../moe/grouped_host_autotune.md` §3, §5).

```python
        if 40 <= M <= 64 or M >= 5120:
            # one wave per 64 output columns: its A operands feed four column groups
            c.update(WN2=1, WK2=1, NC2=4, TLOADS2=2)
```

### 2. A token's routes: local slot, a place from an atomic counter, the tile-major store

`_gather_atomic`, line 1144: wave 0 finds each id's local slot from mask ballots (line 1169) and takes a row place
from `atomicrmw add` on the expert's counter; then the store per local route:

```python
                tile = experts[k] * ((NT + BM - 1) // BM) + positions[k] // BM
                    dst = (tile * (D // 32) + c8 // 4) * BM + positions[k] % BM
                    _store(A, dst * 4 + c8 % 4, packed)
```

### 3. RMSNorm over a workgroup, rounded to bf16 in fp32

`_normalize_rows`, line 99, shared: per-wave `warp_reduce` of the sum of squares, four wave sums through LDS, then:

```python
        rstd = fx.rsqrt(total * (1.0 / D) + _float_bits(EPS))
        normalized.append([[_round_bf16(v * rstd * g) for v, g in zip(vals, gains[h])] for h, vals in enumerate(row)])
```

### 4. Weight and scale addresses in the 16×16 shuffle, and the MFMA

`_weight_offset` line 184, `_mfma` line 196, `_scale_word` line 253, shared (offsets in dwords; `../gemm/datapath.md`
§10, §11):

```python
def _scale_word(WS, e, n, kg, D, I):
    # Packed scale word of _w2_scale, loaded on its own.
    return _load(WS, e * D * (I // 128) + (n >> 5) * (I // 256) * 64 + (kg >> 3) * 64 + (kg & 3) * 16 + (n & 15))
```

### 5. The K loop of a small stage: a trace-time load queue, K slices over waves

`_stage2_small`, line 1571; `fetch` at 1617, the queue at 1624. The taller body's `sched_barrier(0)` is given the
register budget as reason; the build without it was not timed (`../gemm/small_m.md` §5).

```python
queue = _prefetch(fetch, KS, TLOADS, True) if MR > BM // 16 else _prefetch(fetch, KS, LOADS, RING)
```

### 6. The gate-up's epilogue: SiLU, bf16, MXFP4

`_stage1_small`, line 1406, from line 1539: 16 lanes quantize a row's 32-column group, 2 values each, with
`cvt_scalef32_pk_fp4_f32` (`../gemm/epilogue.md` §8).

```python
        q = fx.Int32(rocdl.cvt_scalef32_pk_fp4_f32(T.i32, fx.Int32(0), x0, x1, scale, 0))
        dst = ((atile + row // BM) * (I // 32) + (nbase + col) // 32) * BM + row % BM
        _store(Q, dst * 16 + col % 32 // 2, q, fx.Uint8)
```

### 7. The down's epilogue: a bf16 pair per even lane into the route's row of `out`

`_stage2_small`'s `epilogue`, line 1652. The `fadd` branch is not taken with one real id a row
(`../moe/grouped_sorted_tokens.md` §6).

```python
                    if n_local == 1:
                        _store(P, (token * D + n) // 2, fx.Vector.from_elements([fx.BFloat16(value), fx.BFloat16(high)]).bitcast(fx.Int32)[0])
                    if n_local != 1:
                        _atomic_add_bf16x2(P, (token * D + n) // 2, value, high)
```

### 8. The 128-row stages: an expert's row tiles grouped per column tile

`kernel_4.py`, `_group_tiles`, line 221, after `_chiplet_order` (its text is in
[fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md) § Mechanism; `../gemm/schedule_and_locality.md` §2).

```python
    member = (rb // BM) % GROUP_M
    size = (size < GROUP_M).select(size, fx.Int32(GROUP_M))
    local = member * NB + ordered % NB
    return tile - member + local % size, first_row + (local % size) * BM, (local // size) * BN
```

### 9. The counters kept between calls

`kernel_1.py`, `_state`, line 1813 (`../pitfalls/state_kept_across_calls.md`).

```python
def _state(device, E):
    """_gather_atomic's per-expert counts: zero between calls, as each call leaves them.
    One per device, so the calls on a device must not overlap (one stream at a time).
```

## Result

Stored speedup (kernel µs), one run per kernel, the ruler's settings not stored *(field, E1, E2, E3, E4)*; the ranges
of every other size are in § Mechanism.

| Tokens | 1 | 8 | 128 | 512 | 1024 | 1691 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|---|
| `kernel_1.py` | 2.035 (21.9) | 1.444 (52.6) | 1.197 (139.0) | 1.27 (156.0) | 1.276 (172.0) | 1.436 (204.0) | – | – | – |
| `kernel_2.py` | 1.797 (25.1) | 1.293 (59.0) | 1.115 (150.0) | 1.127 (176.0) | 1.057 (208.0) | 1.328 (219.0) | 1.324 (236.0) | 1.46 (322.0) | 1.653 (473.0) |
| `kernel_3.py` | – | – | – | – | 1.175 (189.0) | – | 1.343 (236.0) | 1.445 (327.0) | 1.66 (473.0) |
| `kernel_4.py` | – | – | – | – | – | – | – | 1.626 (291.0) | 1.771 (444.0) |

The stored time is not monotonic at 16–32 tokens: 63.1, 85.1, 76.6 µs at 16, 24, 32 in `kernel_1.py` *(field, E1)*.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL and aiter versions not recorded (the kernel is declared for FlyDSL 0.3.2 or later), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] tokens: speedup (µs): 1: 2.035 (21.9); 2: 2.234 (22.9); 4: 1.86 (24.7); 8: 1.444 (52.6); 16: 1.324 (63.1); 24: 1.31 (85.1); 32: 1.285 (76.6); 40: 1.232 (106.0); 48: 1.229 (109.0); 56: 1.202 (122.0); 64: 1.21 (121.0); 72: 1.215 (122.0); 80: 1.191 (133.0); 88: 1.191 (142.0); 96: 1.184 (136.0); 104: 1.188 (138.0); 112: 1.179 (134.0); 120: 1.195 (143.0); 128: 1.197 (139.0); 136: 1.23 (139.0); 144: 1.229 (143.0); 152: 1.222 (143.0); 160: 1.22 (143.0); 168: 1.231 (143.0); 176: 1.232 (143.0); 184: 1.233 (143.0); 192: 1.23 (143.0); 200: 1.238 (143.0); 208: 1.238 (143.0); 216: 1.231 (143.0); 224: 1.229 (143.0); 232: 1.235 (144.0); 240: 1.23 (145.0); 248: 1.233 (145.0); 256: 1.288 (146.0); 272: 1.284 (145.0); 288: 1.274 (147.0); 304: 1.28 (146.0); 320: 1.278 (148.0); 336: 1.269 (148.0); 352: 1.287 (147.0); 368: 1.281 (149.0); 384: 1.289 (150.0); 400: 1.274 (151.0); 416: 1.304 (151.0); 432: 1.291 (150.0); 448: 1.285 (153.0); 464: 1.271 (154.0); 480: 1.287 (154.0); 496: 1.267 (156.0); 512: 1.27 (156.0); 520: 1.274 (160.0); 528: 1.261 (159.0); 536: 1.258 (161.0); 544: 1.273 (160.0); 552: 1.274 (160.0); 560: 1.263 (160.0); 568: 1.262 (161.0); 576: 1.277 (160.0); 584: 1.26 (163.0); 592: 1.257 (161.0); 600: 1.251 (164.0); 608: 1.298 (159.0); 616: 1.26 (163.0); 624: 1.266 (163.0); 632: 1.275 (162.0); 640: 1.314 (159.0); 648: 1.286 (162.0); 656: 1.311 (159.0); 664: 1.286 (163.0); 672: 1.301 (160.0); 680: 1.275 (163.0); 688: 1.287 (164.0); 696: 1.261 (165.0); 704: 1.267 (166.0); 712: 1.284 (164.0); 720: 1.287 (163.0); 728: 1.283 (164.0); 736: 1.292 (164.0); 744: 1.282 (164.0); 752: 1.294 (164.0); 760: 1.291 (165.0); 768: 1.277 (166.0); 776: 1.286 (163.0); 784: 1.29 (165.0); 792: 1.282 (165.0); 800: 1.295 (164.0); 808: 1.292 (164.0); 816: 1.292 (165.0); 824: 1.304 (165.0); 832: 1.301 (165.0); 840: 1.301 (165.0); 848: 1.3 (165.0); 856: 1.306 (165.0); 864: 1.297 (165.0); 872: 1.292 (167.0); 880: 1.304 (166.0); 888: 1.306 (165.0); 896: 1.292 (167.0); 904: 1.294 (168.0); 912: 1.288 (168.0); 920: 1.299 (167.0); 928: 1.29 (169.0); 936: 1.288 (169.0); 944: 1.285 (169.0); 952: 1.286 (170.0); 960: 1.286 (169.0); 968: 1.297 (170.0); 976: 1.29 (170.0); 984: 1.277 (171.0); 992: 1.287 (171.0); 1000: 1.275 (171.0); 1008: 1.287 (172.0); 1016: 1.278 (174.0); 1024: 1.276 (172.0); 1026: 1.511 (173.0); 1056: 1.499 (174.0); 1064: 1.51 (174.0); 1072: 1.507 (175.0); 1080: 1.523 (175.0); 1120: 1.541 (176.0); 1128: 1.522 (177.0); 1136: 1.517 (176.0); 1144: 1.547 (176.0); 1248: 1.546 (182.0); 1256: 1.555 (181.0); 1264: 1.552 (181.0); 1272: 1.548 (181.0); 1504: 1.508 (189.0); 1512: 1.52 (187.0); 1520: 1.553 (188.0); 1528: 1.542 (188.0); 1536: 1.539 (188.0); 1691: 1.436 (204.0); eps 1e-6 and gain_center 1.0 at every size; the accuracy check stored with every size reads passed (`kernel_1.py`; MXFP4 MoE experts with the pre-expert RMSNorm, one row per route, model dim 4096, intermediate dim 4096, top-8, 32 of 256 experts on the rank)
- E2 [2026-12, gfx950 (MI355X), FlyDSL and aiter versions not recorded (the kernel is declared for FlyDSL 0.3.2 or later), N=1, the stored values of E1] tokens: speedup (µs): 1: 1.797 (25.1); 2: 1.96 (27.3); 4: 1.635 (28.7); 8: 1.293 (59.0); 16: 1.239 (66.5); 24: 1.221 (91.3); 32: 1.192 (83.9); 40: 1.159 (113.0); 48: 1.154 (118.0); 56: 1.136 (130.0); 64: 1.143 (129.0); 72: 1.144 (130.0); 80: 1.12 (141.0); 88: 1.126 (150.0); 96: 1.124 (143.0); 104: 1.114 (147.0); 112: 1.113 (142.0); 120: 1.117 (153.0); 128: 1.115 (150.0); 136: 1.104 (155.0); 144: 1.104 (158.0); 152: 1.104 (159.0); 160: 1.094 (160.0); 168: 1.146 (153.0); 176: 1.15 (153.0); 184: 1.151 (153.0); 192: 1.152 (153.0); 200: 1.147 (157.0); 208: 1.156 (156.0); 216: 1.146 (156.0); 224: 1.156 (156.0); 232: 1.147 (157.0); 240: 1.149 (157.0); 248: 1.151 (157.0); 256: 1.198 (157.0); 272: 1.172 (162.0); 288: 1.161 (162.0); 304: 1.172 (163.0); 320: 1.173 (163.0); 336: 1.169 (161.0); 352: 1.164 (163.0); 368: 1.16 (164.0); 384: 1.183 (163.0); 400: 1.148 (169.0); 416: 1.164 (168.0); 432: 1.147 (168.0); 448: 1.133 (172.0); 464: 1.133 (175.0); 480: 1.126 (175.0); 496: 1.123 (177.0); 512: 1.127 (176.0); 1024: 1.057 (208.0); 1026: 1.252 (208.0); 1080: 1.268 (208.0); 1144: 1.302 (209.0); 1536: 1.332 (215.0); 1691: 1.328 (219.0); 2048: 1.324 (236.0); 2054: 1.359 (233.0); 2560: 1.453 (254.0); 3072: 1.51 (264.0); 3073: 1.511 (264.0); 3373: 1.516 (270.0); 3584: 1.489 (293.0); 4096: 1.46 (322.0); 4608: 1.363 (379.0); 5120: 1.432 (385.0); 5133: 1.451 (384.0); 5160: 1.435 (385.0); 5632: 1.526 (389.0); 6144: 1.618 (392.0); 6154: 1.614 (392.0); 6656: 1.68 (401.0); 7168: 1.714 (412.0); 7171: 1.743 (409.0); 7209: 1.742 (412.0); 7273: 1.741 (413.0); 7393: 1.73 (432.0); 7680: 1.7 (444.0); 8129: 1.629 (476.0); 8192: 1.653 (473.0); eps 1e-6 and gain_center 1.0 at every size; the accuracy check stored with every size reads passed (`kernel_2.py`; the same layer)
- E3 [2026-12, gfx950 (MI355X), FlyDSL and aiter versions not recorded (the kernel is declared for FlyDSL 0.3.2 or later), N=1, the stored values of E1] tokens: speedup (µs): 520: 1.171 (172.0); 528: 1.156 (174.0); 536: 1.174 (172.0); 544: 1.159 (174.0); 552: 1.172 (173.0); 560: 1.171 (173.0); 568: 1.159 (176.0); 576: 1.167 (175.0); 584: 1.163 (175.0); 592: 1.171 (176.0); 600: 1.16 (177.0); 608: 1.157 (177.0); 616: 1.163 (177.0); 624: 1.161 (179.0); 632: 1.165 (176.0); 640: 1.202 (174.0); 648: 1.19 (176.0); 656: 1.201 (174.0); 664: 1.193 (174.0); 672: 1.208 (174.0); 680: 1.189 (175.0); 688: 1.18 (178.0); 696: 1.18 (178.0); 704: 1.177 (179.0); 712: 1.182 (178.0); 720: 1.181 (179.0); 728: 1.181 (177.0); 736: 1.189 (177.0); 744: 1.174 (180.0); 752: 1.189 (179.0); 760: 1.189 (179.0); 768: 1.191 (179.0); 776: 1.21 (177.0); 784: 1.201 (176.0); 792: 1.195 (179.0); 800: 1.214 (175.0); 808: 1.209 (178.0); 816: 1.221 (176.0); 824: 1.218 (178.0); 832: 1.199 (180.0); 840: 1.225 (175.0); 848: 1.221 (178.0); 856: 1.213 (177.0); 864: 1.236 (174.0); 872: 1.217 (177.0); 880: 1.171 (184.0); 888: 1.174 (184.0); 896: 1.172 (184.0); 904: 1.161 (186.0); 912: 1.157 (186.0); 920: 1.168 (185.0); 928: 1.168 (185.0); 936: 1.159 (187.0); 944: 1.154 (188.0); 952: 1.16 (188.0); 960: 1.164 (188.0); 968: 1.157 (189.0); 976: 1.16 (189.0); 984: 1.157 (189.0); 992: 1.161 (189.0); 1000: 1.189 (185.0); 1008: 1.191 (184.0); 1016: 1.196 (184.0); 1024: 1.175 (189.0); 1056: 1.383 (190.0); 1064: 1.38 (190.0); 1072: 1.379 (190.0); 1080: 1.382 (191.0); 1120: 1.385 (192.0); 1128: 1.387 (192.0); 1136: 1.385 (192.0); 1144: 1.374 (193.0); 1248: 1.378 (199.0); 1256: 1.42 (194.0); 1264: 1.441 (193.0); 1272: 1.407 (199.0); 1504: 1.317 (217.0); 1512: 1.32 (217.0); 1520: 1.324 (217.0); 1528: 1.316 (218.0); 2016: 1.327 (236.0); 2024: 1.336 (235.0); 2032: 1.35 (234.0); 2040: 1.319 (240.0); 2048: 1.343 (236.0); 2072: 1.346 (241.0); 2080: 1.337 (242.0); 2088: 1.361 (238.0); 2096: 1.363 (240.0); 2136: 1.378 (242.0); 2144: 1.369 (243.0); 2152: 1.362 (244.0); 2160: 1.359 (246.0); 2264: 1.399 (246.0); 2272: 1.398 (247.0); 2280: 1.406 (246.0); 2288: 1.395 (247.0); 2520: 1.435 (253.0); 2528: 1.435 (253.0); 2536: 1.416 (255.0); 2544: 1.432 (254.0); 3032: 1.506 (263.0); 3040: 1.507 (264.0); 3048: 1.508 (263.0); 3056: 1.514 (264.0); 3072: 1.514 (264.0); 3088: 1.526 (264.0); 3096: 1.526 (265.0); 3104: 1.487 (266.0); 3112: 1.519 (266.0); 3152: 1.524 (265.0); 3160: 1.539 (264.0); 3168: 1.504 (265.0); 3176: 1.538 (265.0); 3280: 1.554 (269.0); 3288: 1.472 (290.0); 3296: 1.477 (290.0); 3304: 1.519 (269.0); 3536: 1.49 (292.0); 3544: 1.475 (293.0); 3552: 1.549 (271.0); 3560: 1.48 (293.0); 4048: 1.473 (321.0); 4056: 1.445 (327.0); 4064: 1.457 (327.0); 4072: 1.45 (323.0); 4096: 1.445 (327.0); 4104: 1.378 (349.0); 4112: 1.44 (330.0); 4120: 1.405 (345.0); 4128: 1.46 (327.0); 4168: 1.375 (350.0); 4176: 1.357 (360.0); 4184: 1.373 (353.0); 4192: 1.388 (356.0); 4296: 1.405 (355.0); 4304: 1.361 (362.0); 4312: 1.383 (351.0); 4320: 1.399 (356.0); 4552: 1.366 (378.0); 4560: 1.38 (377.0); 4568: 1.356 (381.0); 4576: 1.389 (374.0); 5064: 1.42 (385.0); 5072: 1.439 (384.0); 5080: 1.432 (382.0); 5088: 1.418 (386.0); 5120: 1.444 (385.0); 6144: 1.631 (391.0); 7168: 1.71 (410.0); 8192: 1.66 (473.0); eps 1e-6 and gain_center 1.0 at every size; the accuracy check stored with every size reads passed (`kernel_3.py`; the same layer)
- E4 [2026-12, gfx950 (MI355X), FlyDSL and aiter versions not recorded (the kernel is declared for FlyDSL 0.3.2 or later), N=1, the stored values of E1] tokens: speedup (µs): 4048: 1.647 (289.0); 4056: 1.611 (293.0); 4064: 1.634 (289.0); 4072: 1.621 (289.0); 4096: 1.626 (291.0); 4104: 1.549 (312.0); 4112: 1.627 (292.0); 4120: 1.574 (306.0); 4128: 1.643 (291.0); 4168: 1.546 (310.0); 4176: 1.557 (314.0); 4184: 1.538 (317.0); 4192: 1.585 (312.0); 4296: 1.559 (317.0); 4304: 1.577 (314.0); 4312: 1.558 (313.0); 4320: 1.583 (316.0); 4552: 1.57 (326.0); 4560: 1.576 (329.0); 4568: 1.557 (328.0); 4576: 1.582 (327.0); 5064: 1.615 (338.0); 5072: 1.609 (341.0); 5080: 1.608 (339.0); 5088: 1.611 (341.0); 5120: 1.608 (342.0); 6144: 1.718 (366.0); 7168: 1.82 (384.0); 8192: 1.771 (444.0); eps 1e-6 and gain_center 1.0 at every size; the accuracy check stored with every size reads passed (`kernel_4.py`; the same layer)
