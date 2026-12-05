---
title: "bf16 GEMM, wide N (2624–6144) × K 2048–6144 — one wave per output column on the unpacked weight at M ≤ 2; a weight repack per call loses above; N 6144 × K 4096 at m 6–96 on a column strip per workgroup with no repack, six sizes stored under 1.05"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-2", "M 4-4096", "M 6-96 (N 6144 × K 4096, column strips)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size", value: "0.250–1.465; 2 of 13 sizes ≥ 1.03 (m 1, 2)", gpu: MI355X, workload: "N 3072 × K 6144, FlyDSL, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-10-25"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size", value: "0.418–1.208; 2 of 13 sizes ≥ 1.03 (m 1, 2)", gpu: MI355X, workload: "N 6144 × K 3072, FlyDSL, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-10-28"}
  - {metric: "speedup over the baseline, as stored with the kernel, one run", value: "0.993–1.267; 10 of 16 sizes at or above 1.05 (not m 36, 42, 48, 66, 72, 78); kernel time 9.06–16.7 µs", gpu: MI355X, workload: "N 6144 × K 4096, FlyDSL, the column-strip text (`kernel_4.py`), m 6–96 in steps of 6 (16 sizes)", date: "2026-12"}
---

# bf16 GEMM at wide N: a wave per output column at M ≤ 2

> **Which aiter.** The speedups this page measured (E1–E7) are against aiter `dbd8bf5`; the stored ones (E8–E10) do
> not say which. A task runs aiter 0.1.30, whose tuned tables name FlyDSL kernels at many GEMM shapes
> (`analysis/advise.py` part 3 lists them), so at some shapes the newer baseline is the faster one. Time the baseline
> at your shape.

FlyDSL kernels for `out = a @ b.T` on GLM-5.2 shapes, one per shape ("m" is M). N 2624 × K 6144 (QKV projection; its
FlyDSL kernel is not carried) and N 6144 × K 2048 (output projection) also have a Triton kernel; the latter is
`kernel_1.py` of [bf16_triton_small_m](bf16_triton_small_m.md).

| File under `sources/bf16_glm52_wide_n/` | Kernel |
|---|---|
| `kernel_1.py` | FlyDSL, N 3072 × K 6144, m 1–4096 (13 sizes). At m 1 and 2: one wave per output column on the unpacked weight, 768 workgroups, one launch. At m ≥ 4: a pack launch that rewrites the weight on every call, then MFMA tiles on the packed copy (the counter-example) |
| `kernel_2.py` | FlyDSL, N 6144 × K 2048, m 1–4096 (13 sizes). At m 1 and 2: one wave per output column, 1536 workgroups, a 6-step xor-shuffle reduction. At m ≥ 4: the pack launch on every call, then MFMA tiles |
| `kernel_3.py` | FlyDSL, N 6144 × K 3072, m 1–4096 (13 sizes). At m 1 and 2: one wave per output column, 4 waves a workgroup at m 1 and 8 at m 2, both rows' loads issued together at m 2. At m ≥ 4: the pack launch on every call, then MFMA tiles |
| `kernel_4.py` | FlyDSL, N 6144 × K 4096, m 6–96 in steps of 6 (16 sizes). No pack: one launch of 256 workgroups of four waves, each streaming a strip of 24 columns of `b` through an LDS ring into MFMA tiles (from m 33 a strip of 48 columns, two workgroups taking its two row halves), the waves splitting every K tile and folded in wave order. `kernel_1.py` of [bf16_small_m_column_strip](bf16_small_m_column_strip.md) with three lines changed (§ Mechanism) |
| `kernel_5.py` | FlyDSL, N 6144 × K 4096, m 256, 512 and 1024 (3 sizes, stored 1.144, 1.21, 1.189 *(field, E10)*; any other m runs the library). No pack: 128-row tiles on four-stage LDS rings fed by DMA, 96 columns on 4 waves at m 256 and 192 columns on 8 waves above, 256 workgroups, B `sc0 nt`. At m 256 and 512 K is split in two halves across workgroups: each publishes a 24-bit-packed partial and swaps a launch tag into its tile's word, and the half that arrives second folds; no workgroup waits |

## Applies when

- `a` (m, k) and `b` (n, k) bf16, row-major, not preshuffled, no bias, bf16 `out`; two runs must give the same bytes
  (the winning FlyDSL paths keep each output's whole K in one wave; the Triton N 2624 kernel at m = 64 splits K six
  ways and a second kernel adds the slices in slice order).
- N × K = 2624 × 6144, 3072 × 6144, 6144 × 2048, 6144 × 3072: a weight of 30.75, 36, 24 and 36 MiB, a streaming row
  bound by the read of `b` (`../gemm/small_m.md` §2).
- m = 1 and 2 only: the FlyDSL kernel is the fastest at N 2624 m 1, N 3072 m 1, 2, N 6144 × K 2048 m 1, N 6144 × K
  3072 m 1, 2; Triton at N 2624 m 2, 4, 8, 64 and N 6144 × K 2048 m 2–64; aiter elsewhere. Judge against the fastest.
- N 6144 × K 4096 (48 MiB) is `kernel_4.py` and `kernel_5.py`, which pack nothing.

## Counter-signals

- **Every size that repacks the weight on every call loses: N 2624 at m ≥ 2, the other three at m ≥ 4** (0.418–0.996,
  0.250–0.735, 0.355–0.861, 0.418–0.711 *(field, E1, E2, E3, E4)*). A pack launch rewrites the whole `b` into MFMA
  order before the GEMM (§ Code 3): about three passes over 24–36 MiB instead of one, plus a launch (estimated). The
  pack alone takes 13–16 µs, 56–64% of the call at m = 16 and 10% at N 6144 × K 3072 m = 4096; with it skipped the
  GEMM reads 1.27 at N 2624 m = 1024 and about 1.0 at N 6144 × K 3072 m = 16, but still 0.87 and 0.78 at m = 256 and
  4096 *(field, E7)*. A kernel that may not depend on an earlier call cannot keep the copy (`../pitfalls/state_kept_across_calls.md`) and the
  caller hands over only the row-major weight; the preshuffle of `../gemm/datapath.md` §10 pays only when done once.
  Read `b` in its (n, k) layout. The N 6144 × K 2048 docstring says packed weights are reused; the code packs every call.
- **At m 2–64 the Triton kernels win where they exist**, reading the unpacked weight once (the N 6144 × K 2048 one
  at m ≤ 16: one N tile per workgroup over all rows, all of K, no split): N 2624 m 2, 4, 8, 64 at 1.077–1.195 *(field, E5)*, N 6144 × K 2048
  m 2–64 at 1.078–1.285 *(field, E6)*. At N 6144 × K 2048 m = 2 the FlyDSL path reads 1.075 *(field, E3)* against
  Triton's 1.139 *(field, E6)*, about 0.94× (estimated).
- **Compilation and scratch allocation run inside the first call at each m** (launches kept in a module-level dict).
- **`kernel_4.py` (N 6144 × K 4096) stores under 1.05 at m 36–48 and 66–78, under 1.0 at m 36** *(field, E9)*: 0.993
  (12.7 µs), 1.008 (13.0) and 1.024 (13.1) at m 36, 42 and 48; 1.0 (15.3), 1.011 (15.6), 1.006 (15.9) at m 66–78; one run each.
  - **What runs** (read from the source): one launch of 256 workgroups, K split only over a workgroup's four waves. m 36–60: K tiles of 256,
    4-slot ring, 128 strips of 48 columns, two workgroups a strip on 32-row tiles (18, 21 and 24 live rows at m 36, 42, 48).
    m 66–96: K tiles of 128, 5 slots, 48-row tiles (33–39 live at m 66–78).
  - **The stored time steps with the table row** (`../patterns/delivered_kernel_under_bar.md` § Likely causes, cause
    2): 11.1 µs at m 30 (one 32-row tile), 12.7–13.5 at m 36–60, 15.3–16.7 at m 66–96. The baseline (estimated,
    speedup × time) moves less at m 36 and 66 (−0.5, +0.9 µs against the kernel's +1.6, +1.8) and more at m 54 and 84
    (+3.5, +1.1), which is why m 54 stores 1.261 and m 84–96 1.066–1.091.
  - **What to try** (none timed on this kernel): read which tuned row the baseline runs at m 36–48, 66–78 (its lookup
    tries m, the next multiple of 16, then the next power of two; aiter 0.1.30 ships rows at m 84 and 96, 16.90 and
    17.84 µs at m 84, `../gemm/small_m.md` §7, its E168); 1.024 at m 48 and 1.066 at m 84, near the bar, are one run each. At m 36–48
    drop the row split: the asserts hold with K tiles of 128 and up to 8 slots, `b` fetched by one workgroup (not
    built; on a band kernel at N 7168 × K 768 the split lost 5.0% and 6.2% at m 48 and 64, `../gemm/small_m.md` §3).
    At m 66–78 split K across workgroups with a fold (`../gemm/INDEX.md` § By M, m 32–256): at N 7168 × K 4224 96-column
    tiles split 3 ways gained a recorded 5.8–10.4% at m 60–96 ([k3_bf16_band_stream](k3_bf16_band_stream.md) § Mechanism, its
    E11; its fold's flaw in its § Counter-signals) and stored 1.088 (16.1 µs) at m 80; at N 6144 × K 6144 a 4-way
    split with a fold launch beat the strip from m 64 (`../gemm/small_m.md` §5) and stored 0.914 (19.8 µs) at m 64.
    The shape's m 1–128 delivery is this builder, 1.194 (13.6 µs) at m 64 *(field, E9)*.

## Mechanism

At every size of § Result's table where a FlyDSL kernel is the fastest: **one wave owns one output column and reads
that column's weight row, unpacked, once.** Lanes issue 16 B loads of the `b` row and each `a` row straight into
registers (no LDS, no MFMA), accumulate in a few independent fp32 chains, and the wave reduces them; one launch, no
split, a fixed sum order. The weight is read once at full width (`../gemm/small_m.md` §2); the grid is N/4 or N/8
workgroups, 656–1536, more than the 256 CUs (`../gemm/grid_pricing.md` §1).

| | N 2624 × K 6144 m 1 | N 3072 × K 6144 m 1, 2 | N 6144 × K 2048 m 1 | N 6144 × K 3072 m 1, 2 |
|---|---|---|---|---|
| Workgroup | 4 waves, 4 columns | 4 waves, 4 columns | 4 waves, 4 columns | 4 waves (m 1) or 8 (m 2), one column each |
| Workgroups | 656 | 768 | 1536 | 1536 (m 1), 768 (m 2) |
| K steps per lane | 12 × 16 B, all 12 issued before the first dot | 12 × 16 B | 4 × 16 B | 6 × 16 B; at m 2 both rows' `a` loads issued with the `b` load |
| Products | `v_dot2_f32_bf16` into 4 fp32 chains | m 1: fp32 FMA on 8-wide vectors; m 2: `v_dot2_f32_bf16` into 4 chains, the weight base in a scalar buffer descriptor | `v_dot2_f32_bf16` into 4 chains | `v_dot2_f32_bf16` into 4 chains |
| Wave reduction | DPP `row_shr` / `row_bcast` adds, the sum in lane 63 | `fx.coop.warp_reduce` | 6-step xor shuffle | balanced local sum, then `warp_reduce` |

**Porting `kernel_1.py`–`kernel_3.py`** (read from the source; not timed). m, N and K come from the tensors' shapes as
compile-time constants; the plan per m is written in.
- `kernel_1.py`: m 4, 8, 16 take the pack and a small MFMA kernel; any other m ≤ 4 the wave-per-column path when N is
  a multiple of 4 and K of 512 (§ Code 1); from m 32 rows keyed by m and by exact triples such as `(1024, 3072, 6144)`.
- `kernel_2.py`: the wave-per-column path only where `(n, k) == (6144, 2048)` (`DOT_MAX_M` 2, else 0); at another
  shape every m takes the pack, silently.
- `kernel_3.py`: m ≤ 2 with K a multiple of 512 the wave-per-column path (§ Code 2); m 4, 8, …, 4096 a pack (§ Code 3);
  other multiples of 64 from 128 the tiled kernel with no pack. N a multiple of 64 and K of 32 are checked.
- Re-derive the K steps (K / 512 of 64 lanes × 16 B: 12, 4 and 6; unrolled in `kernel_1.py`, `kernel_2.py`), the grid
  against the 256 CUs, and every row keyed to an exact (n, k) or (m, n, k), which falls back silently. Port nothing of
  the pack paths.

**`kernel_4.py`** is `kernel_1.py` of [bf16_small_m_column_strip](bf16_small_m_column_strip.md) (its § Mechanism,
§ Code 1–2 and porting notes apply), with three lines changed for a row split where m / 2 is not a multiple of 16:
the second half starts at row m / 2, not rounded up to 16, and a half's store drops its tile's rows from m / 2 on. The
two store the same rows at m ≤ 32 and at m 64, 96, 128; at another m run `kernel_4.py`. `b`'s shape is not checked, an
odd m above 32 fails an assert at build, m above 128 runs `torch.matmul`.

## Code

`lane` is the thread's lane in its wave.

### 1. One wave per output column on the unpacked weight (N 3072 × K 6144, m 1 and 2)

`kernel_1.py`, `_small_dot` line 13, the K loop from line 45; grid `N // (4 * COLS)`, block `256 * KSPLIT`, at m 1 and
2 `COLS` 1 and `KSPLIT` 1 (768 workgroups of 4 waves). `PACKED` selects `v_dot2_f32_bf16` pair products into 4 fp32
chains (m 2) against an fp32 FMA on 8-wide vectors (m 1); it does not mean a packed weight.

```python
for row in fx.range_constexpr(M):
    for j in fx.range_constexpr(COLS):
        total = acc[row * COLS + j].reduce(fx.ReductionOp.ADD)
        total = fx.coop.warp_reduce(total, fx.ReductionOp.ADD, width=64)
```

### 2. Which m take that path, and on how many waves (N 6144 × K 3072)

`kernel_3.py`: the builder rows from line 1228 (`_sweep_const` returns its default, the value kept), `_tiny_product`
line 41. `THREADS` 256 at m 1 and 512 at m 2 give 1536 and 768 workgroups. The same decision elsewhere: `dot_max`,
`dot_packed`, `dot_cols`, `dot_split`, `uniform_wave` in `kernel_1.py`; `DOT_MAX_M`, `DOT_WAVES`, `DOT_COL_LANES` in
`kernel_2.py`. Print what each m runs before timing ([gemm/workflow](../gemm/workflow.md), Step 0).

```python
    use_tiny = _sweep_const(f"TINY_{m}", m <= 2 and k % 512 == 0)
```

### 3. Not this: the whole weight packed again on every call (N 6144 × K 3072, m 4–64)

`kernel_3.py`: `_pack_weights` line 701 (N × K / 2048 workgroups of 256 threads, 16 B each into MFMA order), launched
at line 728, called before the GEMM at line 1221. At m 16 the call as built took 23.51 µs and the pack alone 15.03,
against 9.99 for the GEMM on a copy packed beforehand and 10.33 for aiter *(field, E7)*. The other two files do the
same (`compiled_pack` in `kernel_1.py`, `pack` in `kernel_2.py`).

```python
            if packed_b:
                _run_pack_weights(b, packed, n, k, stream=fx.Stream(torch.cuda.current_stream()))
```

## Result

A lower bound of the CUDA-graph time ratio aiter / kernel; bold: the fastest kernel at that size, from 1.03. FlyDSL
0.3.2, a pin over an image that ships 0.3.4.1 (not checked in the logs; `../pitfalls/measured_a_different_build.md`).

| Kernel | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | Fastest at |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FlyDSL N 2624 × K 6144 *(field, E1)* | **1.148** | 0.437 | 0.432 | 0.438 | 0.418 | 0.422 | 0.555 | 0.615 | 0.795 | 0.765 | 0.996 | 0.871 | 0.822 | 1 of 13 |
| Triton N 2624 × K 6144 *(field, E5)* | – | **1.081** | **1.077** | **1.100** | – | – | **1.195** | – | – | – | – | – | – | 4 of 4 |
| FlyDSL N 3072 × K 6144 *(field, E2)* | **1.465** | **1.331** | 0.250 | 0.257 | 0.265 | 0.303 | 0.301 | 0.315 | 0.370 | 0.431 | 0.606 | 0.626 | 0.735 | 2 of 13 |
| FlyDSL N 6144 × K 2048 *(field, E3)* | **1.198** | 1.075 | 0.383 | 0.425 | 0.378 | 0.355 | 0.375 | 0.459 | 0.548 | 0.635 | 0.766 | 0.685 | 0.861 | 1 of 13 |
| Triton N 6144 × K 2048 *(field, E6)* | – | **1.139** | **1.146** | **1.285** | **1.137** | **1.078** | **1.105** | – | – | – | – | – | – | 6 of 6 |
| FlyDSL N 6144 × K 3072 *(field, E4)* | **1.208** | **1.119** | 0.420 | 0.418 | 0.435 | 0.421 | 0.424 | 0.491 | 0.532 | 0.564 | 0.711 | 0.696 | 0.701 | 2 of 13 |

"–": not built for that size. Stored with the kernels, one later run each, ruler not stored *(field, E8)*:
`kernel_1.py` 0.202–1.356 (m 4–4096 under 1.05), `kernel_2.py` 0.324–1.156 (m 1–2048 under 1.05), `kernel_3.py`
0.364–1.073 (m 2–4096 under 1.05). `kernel_4.py`: 0.993–1.267 at its 16 sizes *(field, E9)*.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, lower bound of the CUDA-graph time ratio aiter / kernel] speedup over aiter per size 0.418–1.148, 1 of 13 sizes ≥ 1.03 (m 1); m ≥ 2 (weight repacked per call) 0.418–0.996 (N 2624 × K 6144, FlyDSL, m 1–4096)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter per size 0.250–1.465, 2 of 13 sizes ≥ 1.03 (m 1, 2); m ≥ 4 (repacked) 0.250–0.735 (N 3072 × K 6144, FlyDSL, m 1–4096)
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter per size 0.355–1.198, 2 of 13 sizes ≥ 1.03 (m 1, 2); m ≥ 4 (repacked) 0.355–0.861 (N 6144 × K 2048, FlyDSL, m 1–4096)
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter per size 0.418–1.208, 2 of 13 sizes ≥ 1.03 (m 1, 2); m ≥ 4 (repacked) 0.418–0.711 (N 6144 × K 3072, FlyDSL, m 1–4096)
- E5 [2026-10, gfx950, Triton, N=1, the ruler of E1] speedup over aiter per size 1.077–1.195 at m 2, 4, 8, 64, the fastest kernel at each (N 2624 × K 6144, Triton)
- E6 [2026-10, gfx950, Triton, N=1, the ruler of E1] speedup over aiter per size 1.078–1.285 at m 2–64, the fastest kernel at each (N 6144 × K 2048, Triton)
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=6, per-kernel times of CUDA-graph replays summed per call, median per arm per round] the call as built (pack, then GEMM) / the same GEMM on a copy packed beforehand / the pack launch alone / aiter, µs: N 6144 × K 3072 m 16 23.51 / 9.99 / 15.03 / 10.33, m 256 41.74 / 24.92 / 14.64 / 21.68, m 4096 160.79 / 145.90 / 15.51 / 113.87; N 2624 × K 6144 m 1024 59.79 / 46.75 / 13.22 / 59.35, m 16 23.08 / 10.44 / 13.04 / 9.66
- E8 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of `kernel_1.py`–`kernel_3.py` as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_1.py`, m: speedup (µs): 1: 1.356 (8.04); 2: 1.239 (8.88); 4: 0.202 (46.6); 8: 0.24 (47.7); 16: 0.255 (48.2); 32: 0.29 (51.4); 64: 0.304 (57.5); 128: 0.318 (59.9); 256: 0.373 (66.5); 512: 0.429 (80.9); 1024: 0.601 (86.5); 2048: 0.628 (124.0); 4096: 0.723 (150.0); `kernel_2.py`, m: speedup (µs): 1: 0.937 (5.93); 2: 0.842 (6.64); 4: 0.327 (17.1); 8: 0.324 (18.1); 16: 0.328 (18.5); 32: 0.339 (20.5); 64: 0.367 (25.7); 128: 0.461 (25.5); 256: 0.544 (27.2); 512: 0.615 (33.4); 1024: 0.815 (40.6); 2048: 0.73 (61.1); 4096: 1.156 (95.2); `kernel_3.py`, m: speedup (µs): 1: 1.073 (7.54); 2: 0.986 (8.27); 4: 0.372 (22.2); 8: 0.364 (23.2); 16: 0.39 (23.6); 32: 0.375 (27.7); 64: 0.42 (31.0); 128: 0.492 (33.2); 256: 0.482 (41.3); 512: 0.53 (55.2); 1024: 0.762 (60.6); 2048: 0.733 (86.8); 4096: 1.007 (159.0); the accuracy check stored with every size reads passed
- E9 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later and Triton 3.8 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with `kernel_4.py` and with four other delivered kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_4.py`, m: speedup (µs): 6: 1.203 (9.06); 12: 1.267 (9.27); 18: 1.186 (9.86); 24: 1.183 (10.4); 30: 1.182 (11.1); 36: 0.993 (12.7); 42: 1.008 (13.0); 48: 1.024 (13.1); 54: 1.261 (13.4); 60: 1.065 (13.5); 66: 1.0 (15.3); 72: 1.011 (15.6); 78: 1.006 (15.9); 84: 1.066 (16.0); 90: 1.091 (16.5); 96: 1.085 (16.7); at m 64, the same builder as delivered for m 1–128 of N 6144 × K 4096: 1.194 (13.6); the N 6144 × K 6144 strip kernel, K split four ways across workgroups with a fold launch: 0.914 (19.8); the Triton N 6144 × K 2048 kernel: 1.081 (8.7); at m 80, the N 7168 × K 4224 kernel, 96×96 tiles with K split three ways: 1.088 (16.1); the accuracy check stored with every size reads passed
- E10 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with `kernel_5.py` as of this month, one run; the ruler's settings are not stored with the values] `kernel_5.py`, m: speedup (µs): 256: 1.144 (22.0); 512: 1.21 (30.3); 1024: 1.189 (46.1)
