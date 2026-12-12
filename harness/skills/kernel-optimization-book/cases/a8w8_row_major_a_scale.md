---
title: "fp8 block-scaled GEMM with a row-major a_scale, shuffled B — read the scales in the caller's layout; the margin at m ≥ 2 includes the baseline's relayout"
kind: case
ops: [gemm]
dtypes: [fp8]
regimes: ["M 1-64", "M 128-512", "M 1024-4096"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned fp8 block-scaled GEMM, per size", value: "1.486–5.571", gpu: MI355X, workload: "N 512 × K 4096, row-major a_scale, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-10-28"}
  - {metric: "speedup over aiter's tuned fp8 block-scaled GEMM, per size", value: "1.375–3.298", gpu: MI355X, workload: "N 1024 × K 4096, row-major a_scale, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-10-28"}
  - {metric: "speedup over aiter's tuned fp8 block-scaled GEMM, per size", value: "1.025–2.611 (K 256) and 0.993–2.266 (K 512)", gpu: MI355X, workload: "N 4096 × K 256 and N 4096 × K 512, row-major a_scale, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-10-28"}
---

# fp8 block-scaled GEMM with a row-major a_scale and shuffled B

> **Which aiter.** The speedups here were measured against aiter `dbd8bf5`. Checked on aiter 0.1.30: its tuned
> tables name FlyDSL kernels at many GEMM shapes, so at some shapes the newer baseline is the faster one. Time the baseline at your shape.

## Applies when

- a (m, k) and b (n, k) fp8 e4m3fn, b in aiter's 16×16 `shuffle_weight` order; a-scales row-major,
  `S_a[i, kb] = a_scale_flat[i·SK + kb]` with SK = K / 128 (one row's scales contiguous); one fp32 b-scale per
  128×128; `out = (a·S_a) @ (b·S_b).T`, no bias, bf16 out.
- (N, K) = (512, 4096), (1024, 4096), (4096, 256), (4096, 512), a kernel each, built for m = 1, 2, 4, …, 4096. The
  same shapes with column-major a-scales: [a8w8_small_n_large_k.md](../cases/a8w8_small_n_large_k.md),
  [a8w8_n4096_k_sweep.md](../cases/a8w8_n4096_k_sweep.md).
- Accuracy: atol = rtol = 1e-2 against a reference. Reductions run in a fixed order; run-to-run bit equality is not
  measured.

## Counter-signals

- **At m ≥ 2 the measured margin includes a copy in the baseline.** The baseline is aiter called with
  `x_scale.T.contiguous().T`, because aiter's preshuffled-B GEMM reads `x_scale` column-major: a copy kernel inside
  each timed call, except at m = 1 where the (1, SK) a_scale is contiguous both ways and no copy runs. Same kernel
  configuration at m = 1 and 2: the four kernels read 4.569, 2.285, 1.025 and 0.993 at m = 1 against 5.571, 3.220,
  1.942 and 1.922 at m = 2 *(field, E1, E2, E3, E4)*; the column-major kernels show no such step (m = 1 / m = 2: 4.638
  / 4.504, 2.383 / 2.400, 1.039 / 1.035, 0.986 / 0.996) *(field, E5)*. With aiter dbd8bf5 the copy adds about 4.1 µs
  to a 4.4 µs call at N 4096, K 256, m = 2 and 16 *(field, E7)*, so that shape's 1.942 at m = 2 would be about 1.01
  without it (estimated); elsewhere the copy's share is not measured. Against a baseline handed its own scale
  layout, re-measure all four before trusting their m ≥ 2 margins.
- **N 4096 at m = 1 is less than 5% faster than the baseline:** K 256 1.025, K 512 0.993 *(field, E3, E4)*; across
  five runs K 256 reads 1.006–1.033 and K 512 0.989–1.009 *(field, E6)*. At m = 1 K 512 runs its register body, four
  16×16×32 fp8 MFMAs per K block on a 16×16 tile.
- **The N 1024 × K 4096 kernel is built for FlyDSL ≥ 0.3.2 and < 0.3.4 and has no later run** at any of its 13
  sizes *(field, E8)*; its source gives no reason, and its numbers here are of the 0.3.2 run *(field, E2)*: build
  it on your FlyDSL and time it before starting from it.

## Mechanism

**The row-major scales.** A row's K-block scales are adjacent, so one 16-byte load fetches four. N 512 × K 4096 and
N 1024 × K 4096 (m ≥ 1024) multiply them by the b-scales once per workgroup into an LDS table the K loop reads;
N 4096 × K 512's register body loads one 16-byte vector per lane and row block covering all
four K blocks. The column-major index `a_scale_flat[kb·m + i]` is how aiter reads `x_scale`, hence the baseline's copy.

Shared with the column-major kernels: B straight from the 16×16 preshuffle into MFMA operand registers on most paths
(`../gemm/datapath.md` §10); one MFMA step per 128-wide K block folded with S_a·S_b (`../gemm/mainloop.md` §5); A
through XOR-swizzled LDS on the paths that stage it (`../gemm/datapath.md` §2), by DMA on some (`../gemm/datapath.md`
§5); a configuration per m from a table.

**N 512 × K 4096.**
- Tiles 32×64 (m ≤ 256 and 1024), 32×32 with 2 waves (512), 64×64 (2048), 64×128 (4096); otherwise 4 waves along N.
- A from global into registers 3–6 K tiles ahead, then into LDS with `Swizzle<3,4,4>`, 2–4 K tiles a stage, one
  barrier per stage; B into registers 2–4 tiles ahead; the K loop unrolled.
- K split across workgroups: 8 ways at m ≤ 128, 4 at 256 (64–256 workgroups). Each thread stores its fp32 partial to
  its own workspace slot with sc0|sc1, bumps its own counter (`raw_ptr_buffer_atomic_fadd` of 1.0), and the last
  arriver sums the partials in split order, writes bf16 and resets the counter (`publish` and `final_sum`;
  `../gemm/grid_pricing.md` §2, `../gemm/small_m.md` §4). Not the last arriver starting from its own partial in
  registers, as the column-major N 4096 × K 8192 kernel does at m 64 and 128
  ([a8w8_n4096_k_sweep.md](../cases/a8w8_n4096_k_sweep.md)): the output bits then depend on who arrives last. A
  K split kept inside the workgroup needs no counter ([a8w8_small_n_large_k.md](a8w8_small_n_large_k.md)).
- K split inside the workgroup: two wave groups at m = 512, 2048, 4096, summed through LDS in group order (§ Code 2).

**N 1024 × K 4096**, one builder for m ≤ 128, another above.
- m ≤ 128: a workgroup per (16- or 32-row tile, 16 columns), K over 4 waves (m 1, 2) or 8 (m 4–128); A and B loaded
  up front, A through per-wave LDS at m ≥ 4; wave 0 sums the partials in wave order; no workspace or atomic; XCD remap
  at m = 128; 64 to 256 workgroups.
- m ≥ 256: MFMA with B first, so a lane holds one row's 4 adjacent columns: one a-scale per 16-row block, 8-byte bf16
  stores (`../gemm/epilogue.md` §3). Two 256-thread groups split K (m 256–2048) and exchange row halves through LDS;
  at m = 4096 two groups stacked along N share one A ring. A through a 4-stage swizzled LDS ring (DMA at m 256, 512,
  2048; register-staged at 1024, 4096); B two K tiles ahead; each XCD a compact block of tiles; 256 workgroups.
  m = 256 also splits K 2 ways across workgroups, the last arriver adding the two planes in plane order.

**N 4096 × K 256**, the whole K per tile. Weights are the MFMA A operand, so a lane packs two tiles into 8 adjacent
columns and one 16-byte store with sc1. m ≤ 256: weights straight into registers, wave tiles of 32 or 64 columns × 16
or 32 rows, 64 to 512 workgroups. m ≥ 512: a workgroup copies its 128-column weight slice into LDS once (64-byte pad
per 16 columns) and walks 1, 2, 4 or 8 M tiles, keeping 256 workgroups; above m = 1024 each wave transposes its
output through private LDS so a quarter-wave stores one 256-byte row segment.

**N 4096 × K 512.**
- m ≤ 128, register body: MFMA as (B, A), four `v_mfma_f32_16x16x32_fp8_fp8` per K block into a fresh accumulator,
  then `acc + p·(S_a·S_b)`; A and B from global with a 1–3 block prefetch; 256 workgroups.
- m 256, 512: 32×128 / 64×128 tile, a 3-stage LDS ring filled by buffer→LDS DMA for A and B, XOR-swizzled 16-byte
  order; one `v_mfma_scale_f32_16x16x128_f8f6f4` per K block; stores with sc1.
- m ≥ 1024: 128×128 tile, 2×2 waves, a 2-stage ring; two M tiles a workgroup at m = 4096; part of the last K block's
  output leaves through the free LDS stage as full 128-byte rows; 256 or 512 workgroups.

**Porting** (read from the source; not timed). All four build once per m. The two N 4096 kernels hold N, K and
the scale-block counts as literals and refuse another shape; the N 512 and N 1024 kernels take n and k from the call,
with per-m rules that name no N or K.
- N 512: tile, `KS_MAP`, wave groups and waves are thresholds on m (§ Code 1); the 4 K tiles of a stage and
  prefetch distances 6 and 4 are literals capped by the K tiles of a split. It asserts K is `KS` × `WS` whole runs of
  128-wide tiles and that the scale table is a whole number of rounds of a group's threads.
- N 1024: `_select_decode`, `_select_tiles` are thresholds on m (§ Code 3); asserts waves, groups and splits
  divide the K tiles, each XCD remap is a permutation, and (from m 256) at most 64 K blocks.
- K 256: `_cfg_for_m` (§ Code 4), the two K blocks unrolled. K 512: three bodies by m (§ Code 4),
  scale vectors written as 16 bytes = the four K blocks of K 512.
- Another K: re-derive the splits and groups against K / 128 (first two) or the K-block count the scale loads and the
  unrolled loop assume (last two). Another N: re-derive the tiles and, in the N 1024 kernel, every XCD block;
  `_check_remap` (§ Code 3) fails at build when a block no longer tiles the grid.

## Code

### 1. N 512 × K 4096: the per-m rules for the tile, the K splits and the wave groups

`_pick_config` (tile rows, tile columns, rolled, K tiles a stage, A and B prefetch), `KS_MAP`, `_pick_ksplit`,
`_pick_wsplit`, `_pick_nw` (`../gemm/grid_pricing.md` §2, `../gemm/small_m.md` §4).

```python
KS_MAP = ((64, 8), (128, 8), (256, 4))
```

```python
    tpg = k // 128 // ks // ws_
```

### 2. N 512 × K 4096: the K tiles of a (split, wave group) and the fold of the groups

The K range, then the in-workgroup fold: groups 1..WS-1 park their fp32 partials
in LDS and group 0 adds them in group order, then `publish`/`final_sum` or the plain epilogue
(`../gemm/correctness.md` §8).

```python
    num_tiles = K // tile_k // KS // WS
```

### 3. N 1024 × K 4096: the per-m rules of the two builders, and the check of an XCD remap

`_select_decode` (m ≤ 128), `_select_tiles`, `_check_remap`, run at build on (row tiles, column tiles, K splits). An unchecked remap that is not a
bijection leaves a tile uncomputed (`../gemm/schedule_and_locality.md` §2).

```python
def _check_remap(grid, remap):
    """Assert the XCD remap used in the kernel is a bijection onto the grid."""
```

### 4. N 4096 × K 256 and K 512: the per-m tables

K 256, `_cfg_for_m`: (`TN`, `TM`, waves along N, along M[, M tiles walked, weights in LDS]). K 512: `_small_cfg`
(the LDS body of m 256 and 512), from `_LDS_MIN_M` = 1024 the 128×128 body, `_pick_config` for the register body
(m ≤ 128). Walking tiles inside a workgroup keeps one round of 256
(`../gemm/grid_pricing.md` §1, §10).

```python
    if m <= 512:
        return 8, 1, 1, 4, 1, 1
    if m <= 1024:
        return 8, 1, 1, 4, 2, 1
```

## Result

Baseline: aiter's `gemm_a8w8_blockscale_bpreshuffle`, timed with the a_scale copy at m ≥ 2 (§ Counter-signals).
Ruler: one-sided lower bound (α = 0.05) of the aiter / kernel ratio over 32 rounds of CUDA-graph replays, L2 flushed.
FlyDSL 0.3.2 (not checked in the logs; `../pitfalls/measured_a_different_build.md`).

| Kernel | m 1 | m 2–64 | m 128–512 | m 1024–4096 |
|---|---|---|---|---|
| N 512 × K 4096 | 4.569 *(field, E1)* | 4.677–5.571 *(field, E1)* | 2.967–4.190 *(field, E1)* | 1.486–2.532 *(field, E1)* |
| N 1024 × K 4096 | 2.285 *(field, E2)* | 2.747–3.298 *(field, E2)* | 1.678–2.560 *(field, E2)* | 1.375–1.653 *(field, E2)* |
| N 4096 × K 256 | 1.025 *(field, E3)* | 1.912–1.969 *(field, E3)* | 1.989–2.180 *(field, E3)* | 1.818–2.611 *(field, E3)* |
| N 4096 × K 512 | 0.993 *(field, E4)* | 1.866–1.924 *(field, E4)* | 1.900–2.266 *(field, E4)* | 1.661–2.125 *(field, E4)* |

All 52 pass the accuracy check. One later run each *(field, E8)*: N 512 × K 4096 4.264 at
m 1, 4.228–5.189 at m 2–128, 3.116–3.141 at m 256, 512, down to 1.482 at 4096; N 4096 × K 256 1.011 at m 1,
1.792–2.552 above; N 4096 × K 512 1.011 at m 1, 1.346–2.224 above; the two m 1 sizes again the only ones under 5%.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-sided lower bound (α = 0.05) of the aiter / kernel time ratio over 32 rounds of CUDA-graph replays with L2 flushed before each call, the row-major a_scale copied to aiter's layout inside each timed aiter call] speedup over aiter 1.486–5.571 per size; m 1 4.569, m 2 5.571, m 2–64 4.677–5.571, m 128–512 2.967–4.190, m 1024–4096 1.486–2.532 (N 512 × K 4096, row-major a_scale, m 1–4096)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter 1.375–3.298 per size; m 1 2.285, m 2 3.220, m 2–64 2.747–3.298, m 128–512 1.678–2.560, m 1024–4096 1.375–1.653 (N 1024 × K 4096, row-major a_scale, m 1–4096)
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter 1.025–2.611 per size; m 1 1.025, m 2 1.942, m 2–64 1.912–1.969, m 128–512 1.989–2.180, m 1024–4096 1.818–2.611 (N 4096 × K 256, row-major a_scale, m 1–4096)
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter 0.993–2.266 per size; m 1 0.993, m 2 1.922, m 2–64 1.866–1.924, m 128–512 1.900–2.266, m 1024–4096 1.661–2.125 (N 4096 × K 512, row-major a_scale, m 1–4096)
- E5 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1, no copy in the aiter call] column-major a_scale, m 1 / m 2: N 512 × K 4096 4.638 / 4.504, N 1024 × K 4096 2.383 / 2.400, N 4096 × K 256 1.039 / 1.035, N 4096 × K 512 0.986 / 0.996 (the kernels of the same four shapes for column-major a-scales)
- E6 [2026-10, gfx950, FlyDSL 0.3.2, N=5, the ruler of E1; FlyDSL of the runs not read from their logs] m = 1 across five runs, in order: N 4096 × K 256 1.025, 1.006, 1.013, 1.033, 1.025; N 4096 × K 512 1.004, 0.989, 1.009, 0.996, 0.993 (the row-major N 4096 × K 256 and N 4096 × K 512 kernels)
- E7 [2026-11, gfx950 (MI355X), aiter dbd8bf5, N=5, per-kernel times of CUDA-graph replays summed per call, median] aiter's baseline copying the row-major a_scale inside the timed call / given scales copied beforehand, N 4096 × K 256 (default CK): m 2 8.456 / 4.392 µs, m 16 8.528 / 4.406 µs (aiter `gemm_a8w8_blockscale_bpreshuffle`)
- E8 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] N 512 × K 4096, m: speedup (µs): 1: 4.264 (4.51); 2: 5.18 (4.54); 4: 5.188 (4.54); 8: 5.189 (4.54); 16: 5.152 (4.62); 32: 5.167 (4.67); 64: 4.707 (4.67); 128: 4.228 (5.1); 256: 3.116 (6.8); 512: 3.141 (6.68); 1024: 2.581 (8.23); 2048: 1.86 (11.7); 4096: 1.482 (17.1); N 4096 × K 256, m: speedup (µs): 1: 1.011 (4.24); 2: 1.976 (4.24); 4: 1.993 (4.23); 8: 1.992 (4.21); 16: 1.993 (4.23); 32: 1.984 (4.24); 64: 2.009 (4.2); 128: 1.996 (4.22); 256: 2.041 (4.21); 512: 2.118 (4.22); 1024: 2.552 (4.39); 2048: 2.125 (7.2); 4096: 1.792 (12.0); N 4096 × K 512, m: speedup (µs): 1: 1.011 (4.52); 2: 1.943 (4.59); 4: 1.947 (4.6); 8: 1.936 (4.6); 16: 1.944 (4.6); 32: 1.943 (4.62); 64: 1.929 (4.67); 128: 1.921 (4.67); 256: 2.023 (4.46); 512: 2.224 (4.6); 1024: 2.052 (6.19); 2048: 2.026 (9.2); 4096: 1.346 (15.9); accuracy passed at every size; the N 1024 × K 4096 kernel, which requires FlyDSL 0.3.2 or later and below 0.3.4, records no speedup, time or accuracy at any of its 13 sizes
