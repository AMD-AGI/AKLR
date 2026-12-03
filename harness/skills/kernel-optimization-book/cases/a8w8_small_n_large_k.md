---
title: "fp8 block-scaled GEMM, N 512–1536 × K 4096, shuffled B — K split over the waves of one workgroup"
kind: case
ops: [gemm]
dtypes: [fp8]
regimes: ["M 1-64", "M 128-512", "M 1024-4096"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned fp8 block-scaled GEMM, per size", value: "1.278–4.638; 13 of 13 sizes ≥ 1.03", gpu: MI355X, workload: "N 512 × K 4096, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-10-28"}
  - {metric: "speedup over aiter's tuned fp8 block-scaled GEMM, per size", value: "0.966–2.400; 12 of 13 sizes ≥ 1.03", gpu: MI355X, workload: "N 1024 × K 4096, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-10-28"}
  - {metric: "speedup over aiter's tuned fp8 block-scaled GEMM, per size", value: "1.323–4.461; 13 of 13 sizes ≥ 1.03", gpu: MI355X, workload: "N 1536 × K 4096, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-10-28"}
---

# fp8 block-scaled GEMM at N 512–1536, K 4096: split K inside the workgroup

| File under `sources/a8w8_small_n_large_k/` | Kernel |
|---|---|
| `kernel_1.py` | FlyDSL, fp8 block-scaled GEMM, shuffled B, N 512 × K 4096, m 1–4096 (13 sizes): at every size K over 4, 8 or 16 waves of one workgroup, a contiguous range of K blocks each, summed through LDS |
| `kernel_2.py` | FlyDSL, fp8 block-scaled GEMM, shuffled B, N 1024 × K 4096, m 1–4096 (13 sizes): K over 4 or 8 waves of one workgroup at m ≤ 2048, wave 0 adding the others in wave order; an unsplit four-wave body at m 4096 |
| `kernel_3.py` | FlyDSL, fp8 block-scaled GEMM, shuffled B, N 1536 × K 4096, m 1–4096 (13 sizes): K blocks dealt in turn to 4 or 2 waves of one workgroup at m ≤ 2048, summed through LDS; two waves along N on one A tile at m 4096 |

## Applies when

- a (m, k) and b (n, k) fp8 e4m3fn, b in aiter's 16×16 `shuffle_weight` order, one fp32 a-scale per 1×128 of a,
  column-major (`S_a[i, kb] = a_scale_flat[kb·m + i]`), one fp32 b-scale per 128×128 of b,
  `out = (a·S_a) @ (b·S_b).T`, no bias, bf16 out. The row-major a-scale form:
  [a8w8_row_major_a_scale.md](a8w8_row_major_a_scale.md).
- Few output columns, long K: N = 512, 1024 or 1536, K = 4096 (32 scale blocks); a kernel each, built for m = 1, 2,
  4, …, 4096.
- At m ≤ 16 a grid of 16×16 tiles has only 32, 64 or 96 workgroups, so 160–224 of 256 CUs stay idle
  (`../gemm/grid_pricing.md` §1, `../gemm/small_m.md` §3). The K split adds waves to those CUs: confined to exactly
  that many CUs, the kernels take the same time *(field, E5)*.
- Accuracy: atol = rtol = 1e-2 against a reference; every reduction in a fixed order, no atomics on data; run-to-run
  bit equality not measured.

## Counter-signals

- **N 1024 at m = 4096: 0.966, below aiter** *(field, E2)*, below 1.0 in each of five runs *(field, E4)*. It runs
  `kernel_2.py`'s unsplit main body: 64×128 tile, four waves along N, A from registers into a 2-stage swizzled LDS
  ping-pong, B two tiles ahead in registers, no K split, 2-byte stores, 512 workgroups. What the other two do at
  m = 4096, and read 1.278 and 1.449 *(field, E1, E3)*, is what to try: N 512 keeps its four-wave K split (64×128, A
  by DMA, 8-byte stores); N 1536 runs a 64×192 tile whose two waves share one A tile in LDS, with transposed 8-byte
  stores.
- **The margin shrinks as m grows:** 3.802–4.638 (N 512), 1.999–2.400 (N 1024), 3.233–4.461 (N 1536) at m ≤ 64 to
  1.278–1.959, 0.966–1.416 and 1.323–1.449 at m ≥ 1024 *(field, E1, E2, E3)*.
- **Cross-workgroup split-K is in `kernel_1.py` and `kernel_2.py` but no measured size reaches it.** Its arrival
  counters are zeroed once per shape (`torch.zeros`) and live between calls, so a call depends on what the call
  before it left; a variant that needs those paths needs that rework first. `kernel_2.py`: an m not in
  `_SMALL_TABLE` takes that path up to m 256.

## Mechanism

Shared by the three kernels:
- **One 16×16×128 fp8 MFMA per 128-wide K block** into a zeroed fp32 partial (`v_mfma_scale_f32_16x16x128_f8f6f4`
  with unit or zero scale operands), then `acc = fma(partial, S_a·S_b, acc)` once per K block (`../gemm/mainloop.md`
  §5).
- **B straight to registers**: the 16×16 preshuffle is already MFMA operand order, two 16-byte loads per lane per K
  block, no LDS (`../gemm/datapath.md` §10, §7).
- **K split across the waves of one workgroup**: each wave runs its share of the 32 K blocks into its own
  accumulators; after one barrier the partials are summed through LDS in a fixed wave order. No workspace, no
  counter, one launch (`../gemm/grid_pricing.md` §2, `../gemm/small_m.md` §4, `../gemm/correctness.md` §8; `kernel_2.py`
  line 819). The cross-workgroup alternative keeps counters between calls (the row-major kernel's Counter-signals).
- **A through a wave-private LDS area for most sizes**, XOR-swizzled (N 512, 1024) or padded to a 144-byte row
  (N 1536) (`../gemm/datapath.md` §2, §3), filled by DMA in N 512 at m ≥ 1024 and N 1024 at m 128–2048, else from
  registers (`../gemm/datapath.md` §5).
- **A configuration per m from a table**, compiled in an `lru_cache` function on first call; XCD tile order remapped
  at mid and large m (`../gemm/schedule_and_locality.md` §2).

**N 512 × K 4096**, the in-workgroup split at every size.
- Tile 16×16 with K over 4 waves (m 1, 2), 16 (4, 8), 8 (16–64), 4 (128); 16×32 (256), 32×32 (512), 32×64 (1024),
  64×64 (2048), 64×128 (4096) with 4 waves. Wave w takes a contiguous range of K blocks. 32–256 workgroups.
- A: m = 2 straight into operand registers; m = 1 and 4–512 load 128-byte rows and re-lay them through LDS, chunk c of
  row r at c ⊕ (r >> 1), read with `ds_read_b128` (line 372); m ≥ 1024 DMA A into the same layout with hand-placed
  `s_waitcnt`, keeping the other slot's DMA in flight.
- Scales: the b-scale row across lanes, picked by `v_readlane`; at m ≤ 64 and 512 the S_a·S_b products of the wave's
  K range formed once and picked by `ds_bpermute`; at m ≥ 1024 a-scales staged in LDS and the fold trailing the MFMAs
  by 3 (m 1024, 4096) or 5 (2048).
- MFMA with B first, so a lane holds 4 adjacent columns: one 8-byte bf16 store (`../gemm/epilogue.md` §3).
- Reduction (line 782): wave w sums accumulators w, w + KW, … in wave order; m 1024 and 2048 a fixed pairwise tree.
- XCD order: an 8×4 block of tiles per XCD at m 512, 1024, 4×8 at 2048.

**N 1024 × K 4096**, the in-workgroup split for m ≤ 2048, the unsplit body at 4096 (§ Counter-signals).
- Tile 16×16 (m ≤ 64), 32×32 (128, 256), 32×64 (512), 64×64 (1024, 2048); K over 4 waves (m ≤ 4, m ≥ 128) or 8
  (8–64), a contiguous run each through an 8-, 4-, 2- or 1-deep ring; wave 0 adds the others in wave order.
  64–512 workgroups.
- A: m ≤ 4 straight into registers; m 8–64 through the wave's swizzled LDS (`Swizzle(3,4,4)`); m ≥ 128 async DMA
  (`BufferLoadAsyncLDS128b`, `asyncmark` / `wait_asyncmark`) into a wave-private swizzled ring.
- Standard MFMA orientation (`MFMA_Scale` via `fx.gemm`), 2-byte stores; XCD 2×4 (m 256, 512) or 4×2 (1024, 2048).

**N 1536 × K 4096**, a configuration per m plus per-m flags.
- Tile 16×16 (m ≤ 32), 16×32 (64), 16×64 (128), 16×96 (256), 32×96 (512), 64×96 (1024, 2048), 64×192 (4096). K over
  4 waves (m ≤ 64, 256–1024) or 2 (128, 2048), interleaved (wave wk takes wk, wk + WK, …); none at 4096. From m 256
  every size launches 1024 waves, one per SIMD (the reason for the 96-column waves, by the source's comment).
- A: m = 1 32 bytes a lane into registers; m 2–2048 each wave double-buffers whole rows two K blocks ahead in LDS
  (144-byte stride, no swizzle); m = 4096 one A tile per workgroup shared by its two waves.
- The fold trails its MFMA by 16, 8 or 6; a 96-column wave straddling two scale blocks walks its tiles rotated so the
  block change falls at a fixed tile.
- Stores: transposed 8-byte at m ≤ 128 and 4096; at 512–2048 each thread sums 4 or 8 adjacent columns from the LDS
  partials and stores them packed; 2-byte at 256.

**Porting** (read from the source; not timed). All three build once per m; the 128-wide scale block is a literal.
`kernel_1.py` and `kernel_3.py` hold N, K and scale counts as literals and refuse another shape; `kernel_2.py` takes
n and k from the call unchecked, with a table keyed by m alone.
- `kernel_1.py`: `_pick_intra` (§ Code 1) per upper bound of m; also keyed to m: XCD blocks (asserted to tile the
  grid 8 ways), one LDS slot at m 4, 8, 128, eight staged rows at m ≤ 8, a-scales in LDS from 1024, the pairwise fold.
- `kernel_2.py`: `_SMALL_TABLE` keyed by exact m (§ Code 3), asserting tiles of 16, 32 or 64 and waves dividing the
  32 K blocks.
- `kernel_3.py`: `_pick_config` (§ Code 4) by upper bounds of m, flags at m ≤ 128, ≥ 256, 1024 and 2048; asserts N a
  whole number of tiles and waves dividing the K blocks.
- `kernel_1.py` and `kernel_2.py` allocate a workspace and counters per m that no delivered size reads.
- Another K: re-derive the waves per size so they divide K / 128, and every K-block count per m (prefetch, ring
  slots, fold lag). Another N: re-derive the tiles for the grid they give, the XCD blocks, and in `kernel_3.py` the
  wave width.

## Code

### 1. N 512 × K 4096: the per-m plan of the in-workgroup split

`kernel_1.py`, `_pick_intra` line 166 ((`MR`, `NR`, `KW`, `U`): tile 16·`MR` × 16·`NR`, `KW` K-split waves, `U` K
blocks unrolled), called by `_compile` line 199 (`../gemm/grid_pricing.md` §2, `../gemm/small_m.md` §3, §4).

```python
    if m <= 8:
        return (1, 1, 16, 2)
    if m <= 64:
        return (1, 1, 8, 4)
```

### 2. N 512 × K 4096: the K blocks of a wave, the grid and the tile block of an XCD

`kernel_1.py`, `_compile_cfg` line 207; the XCD block from line 297, `kb0` at line 342. A `kw` that does not divide
the K blocks is not asserted, and the blocks past `kw` × `KB_PER` are then not read
(`../gemm/schedule_and_locality.md` §2).

```python
    KB_PER = SK // kw if INTRA else SK // S
```

### 3. N 1024 × K 4096: the per-m table, what it asserts, and a wave's first K block

`kernel_2.py`: `_SMALL_TABLE` line 881 ((tile rows, tile columns, ring depth, K-split waves, cross-workgroup splits)),
asserts from line 539, `k_base` line 652, the fallback to `_select_tiles` at line 929 (`../gemm/autotune.md` §6).

```python
_SMALL_TABLE.update({512: (32, 64, 2, 4, 1), 1024: (64, 64, 2, 4, 1),
                     2048: (64, 64, 1, 4, 1)})
```

### 4. N 1536 × K 4096: the per-m rows, the waves of a workgroup and the K blocks a wave walks

`kernel_3.py`: `_pick_config` line 781 ((`TA`, `TB`, `WM`, `WN`, `WK`, …)), `KPW` line 168, the interleaved prefetch
at line 607 (`../gemm/schedule_and_locality.md` §1; the trailing fold: `../gemm/mainloop.md` §5).

```python
    return (4, 6, 1, 2, 1, 6, 1, True, 2, 8, 0, 1, {"SBR": 1, "TR": 1, "PUT_AT": 1, "GET_AT": 2})
```

## Result

Baseline: aiter's `gemm_a8w8_blockscale_bpreshuffle`. Ruler: one-sided lower bound (α = 0.05) of the aiter / kernel
ratio over 32 rounds of CUDA-graph replays, L2 flushed; won from 1.03. FlyDSL 0.3.2, a pin over an image that ships
0.3.4.1 (not checked in the logs; `../pitfalls/measured_a_different_build.md`).

| Kernel | m 1–64 | m 128–512 | m 1024–4096 | At 1.03 or more |
|---|---|---|---|---|
| N 512 × K 4096 | 3.802–4.638 *(field, E1)* | 2.430–2.922 *(field, E1)* | 1.278–1.959 *(field, E1)* | 13 of 13 |
| N 1024 × K 4096 | 1.999–2.400 *(field, E2)* | 1.289–1.553 *(field, E2)* | 1.180–1.416 (m 1024, 2048); 0.966 (m 4096) *(field, E2)* | 12 of 13 |
| N 1536 × K 4096 | 3.233–4.461 *(field, E3)* | 1.600–2.448 *(field, E3)* | 1.323–1.449 *(field, E3)* | 13 of 13 |

All 39 pass the accuracy check. Stored with the kernels, one later run each, ruler not stored *(field, E6)*:
`kernel_1.py` 1.281–4.353, `kernel_2.py` 0.955–2.373 (m 4096 the one under 1.05), `kernel_3.py` 1.339–4.382.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-sided lower bound (α = 0.05) of the aiter / kernel time ratio over 32 rounds of CUDA-graph replays with L2 flushed before each call] speedup over aiter 1.278–4.638 per size, 13 of 13 sizes ≥ 1.03; m 1–64 3.802–4.638, m 128–512 2.430–2.922, m 1024–4096 1.278–1.959 (N 512 × K 4096, m 1–4096)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter 0.966–2.400 per size, 12 of 13 sizes ≥ 1.03; m 1–64 1.999–2.400, m 128–512 1.289–1.553, m 1024–2048 1.180–1.416, m 4096 0.966 (N 1024 × K 4096, m 1–4096)
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter 1.323–4.461 per size, 13 of 13 sizes ≥ 1.03; m 1–64 3.233–4.461, m 128–512 1.600–2.448, m 1024–4096 1.323–1.449 (N 1536 × K 4096, m 1–4096)
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=5, the ruler of E1; FlyDSL of the runs: a pin installed over the image's, not read from the runs' logs] N 1024 × K 4096 at m = 4096: 0.968, 0.968, 0.958, 0.966, 0.966 in five runs (N 1024 × K 4096, m 4096)
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, torch 2.11.0+rocm10.0.0, N=6, torch profiler kernel time, median of 30 calls with L2 flushed, per round] at m 1, 8 and 16 each kernel on a stream masked to exactly as many CUs as it has workgroups (32, 64, 96) takes 0.981–1.000 of its time on all 256 CUs (N 512, N 1024 and N 1536 × K 4096)
- E6 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 3 carried kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_1.py`, m: speedup (µs): 1: 4.245 (4.35); 2: 4.261 (4.36); 4: 4.233 (4.44); 8: 4.25 (4.49); 16: 4.275 (4.5); 32: 4.353 (4.53); 64: 3.876 (4.52); 128: 3.192 (5.44); 256: 2.851 (6.06); 512: 2.524 (6.75); 1024: 1.992 (8.61); 2048: 1.573 (11.3); 4096: 1.281 (16.6); `kernel_2.py`, m: speedup (µs): 1: 2.373 (4.31); 2: 2.356 (4.37); 4: 2.356 (4.31); 8: 2.348 (4.39); 16: 2.196 (4.66); 32: 2.151 (4.76); 64: 1.998 (5.0); 128: 1.528 (6.73); 256: 1.46 (6.8); 512: 1.279 (8.5); 1024: 1.416 (11.3); 2048: 1.182 (18.2); 4096: 0.955 (30.8); `kernel_3.py`, m: speedup (µs): 1: 4.382 (4.44); 2: 4.311 (4.52); 4: 4.275 (4.57); 8: 4.265 (4.59); 16: 4.135 (4.74); 32: 4.233 (4.65); 64: 3.41 (5.33); 128: 2.48 (7.22); 256: 1.915 (9.17); 512: 1.644 (10.5); 1024: 1.49 (13.6); 2048: 1.339 (21.1); 4096: 1.453 (34.0); the accuracy check stored with every size reads passed
