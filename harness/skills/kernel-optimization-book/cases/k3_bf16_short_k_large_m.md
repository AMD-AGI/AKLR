---
title: "bf16 GEMM, short K or large M only (Kimi-K3: N 1536 × K 128, N 163840 × K 256, N 2304 × K 1536, N 3072 × K 512) — the whole K in one tile or one workgroup's waves, persistent grids at the largest M; N 7168 and 3584 × K 512 at m 2–128; N 200064 × K 256 at m 1–128, A staged once in LDS"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-14", "M 2-128", "M 893-16384", "M 35107-342073"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, lower bound of the CUDA-graph time ratio, one run, per size", value: "1.023–1.716 over the four kernels; 25 of 35 sizes ≥ 1.03 in a repeat measurement", gpu: MI355X, workload: "N 1536 × K 128 m 8–16384, N 163840 × K 256 m 1–14, N 2304 × K 1536 m 893–16384, N 3072 × K 512 m 35107–342073", date: "2026-10-26"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, one-sided lower bound of the time ratio over 16 rounds of CUDA-graph replays with L2 flushed before each call, per size", value: "1.092–1.353 (N 7168, m 2–64); 1.181–1.303 (N 3584, m 32–128); all at or above 1.03 in a separate run", gpu: MI355X, workload: "N 7168 × K 512 and N 3584 × K 512", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run", value: "1.001–2.197; under 1.05 at m 14–16 only", gpu: MI355X, workload: "N 200064 × K 256, m 1–128 (67 sizes)", date: "2026-12"}
---

# bf16 GEMM at short K or large M only (Kimi-K3): no K loop to split, a persistent grid where M is large

> **Which aiter.** The speedups here were measured against aiter `dbd8bf5`. A task runs aiter 0.1.30, whose tuned
> tables name FlyDSL kernels at many GEMM shapes, so time the baseline at your shape.

FlyDSL kernels for `out = a @ b.T`, one per (N, K), each built for a list of m; none splits K across workgroups.
n163840, n2304, n3072 are N 163840 × K 256, N 2304 × K 1536, N 3072 × K 512. n2304 and the N 3584 × K 512 kernel
(a copy of aiter's HGEMM) are not carried. n2304's and n3072's builders also run N 3584 and 28672 × K 512 at
m 256–4096: [bf16_large_m_whole_k_tiles.md](bf16_large_m_whole_k_tiles.md).

| File under `sources/k3_bf16_short_k_large_m/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | N 1536 × K 128, m 8–16384 (17 sizes): the whole K in one LDS tile (one DMA round, one wait, four MFMA K steps); one-wave 16-column tiles on 96 workgroups at m ≤ 112, four-wave XCD-grouped tiles at m 893–16384 | 336 |
| `kernel_2.py` | n163840, m 1–14 (11 sizes): one 16-row block × 16 or 32 columns per workgroup, K over 4 or 8 waves folded through LDS in wave order, B straight into registers | 216 |
| `kernel_3.py` | n3072, m 35107–342073 (3 sizes): 256×256 tiles, 8 waves, two LDS stages of K 64; a persistent grid from the device's CU count walks head tiles, then 128-row tail items | 540 |
| `kernel_4.py` | N 7168 × K 512, m 2–64 (6 sizes): all of K for a tile DMA'd into LDS as 8 chunks of 64, waited on one at a time; waves split rows and columns, not K; 112 or 224 workgroups | 227 |
| `kernel_5.py` | N 200064 × K 256, m 1–128 (67 sizes): all of A staged once in LDS, whole-K strips of B into registers a tile ahead; 6252 workgroups to m 13, then 241 or 447 that walk 13 or 7 tiles | 160 |

## Applies when

- `a` (m, k), `b` (n, k) bf16, row-major, not preshuffled, `out = a @ b.T`, no bias, bf16 `out`. Two runs give
  the same bytes; SQNR ≥ 45 dB against fp32. Every output is one fp32 sum in a fixed order.
- N 1536 × K 128 (384 KiB weight, K fits one LDS tile) at m 8–16384; N 163840 × K 256 (80 MiB, read once) at
  m 1–14; N 2304 × K 1536 at m 893–16384 and N 3072 × K 512 at m 35107–342073 (compute-bound tiles); N 7168 and
  3584 × K 512 at m 2–128; N 200064 × K 256 at m 1–128.
- Yardstick: aiter's tuned bf16 GEMM; a size counts as won from 1.03.

## Counter-signals

- **N 1536 × K 128 at m 8–112 sits on the threshold.** 1.023–1.038 in the latest one-run measurement, 5 of 13 under
  1.03 *(field, E1)*; 1.010–1.038 and 1.021–1.123 in other runs *(field, E2)*; 10 of 13, then 3 (m 12, 16, 60) at or
  above 1.03 in two repeats *(field, E17)*. These sizes run a 16-column one-wave tile on 96 workgroups for 256 CUs
  (code read): the grid is under half a round. A retune of the three largest m buckets did not pay: 14 and 12 of 17
  sizes at a lower bound of 1.02 against the final kernel's 14 and 16 *(field, E11)*; the paired ablation bench still
  scores that version as the best.
- **N 200064 × K 256, m 11, 12, 13: 1.097, 1.082, 1.067**, the end of the one-wave row (16.9 µs at m 1 growing to
  18.3 at m 13); m 14–16 run `torch.matmul` (1.001–1.004), the only sizes under 1.05 *(field, E21)*. The steps
  between m 32, 34, 48, 51, 64, 67 are on one row of the table: they are the baseline's.
- **N 7168 × K 512 at m 1 (1.022) and 128 (0.978), N 3584 × K 512 at m 1–16 (1.020–1.036)** are left out of the
  kernels' sizes *(field, E12, E13)*. No K split at K 512: splitting K = 512 to fill the grid cost 15–18% on
  another kernel (`../gemm/small_m.md` §4), so at m ≤ 16 N 7168 runs 112 workgroups, under half a round.
- **Against aiter 0.1.30, N 7168 × K 512 falls under at m 2–8**, where that aiter's table runs its FlyDSL HGEMM on
  16×32 tiles (S9): 0.926–0.954 over 3 paired trials, stored 0.925–0.948; one baseline reading gave 0.979–1.000.
  m 1 1.078–1.093, m 16–64 1.276–1.397, m 128 1.031–1.033 *(field, E22)*.
- **Near 4.2–4.4 µs the profiled per-kernel timer stops moving with m:** N 7168 read 4.22–4.30 µs at m 2–64
  against aiter's 4.64–5.77; N 3584 4.16–4.32 against 4.32–4.46 at m 1–16 *(field, E14, E15)*; spin kernels of
  1.8–4.4 µs read 4.52–4.57. Back to back with B cold N 7168 goes from 3.63 µs at m 2 to 4.34 at m 64, aiter 0.81–0.89
  µs slower at m 2–16 *(field, E19)* (`../pitfalls/profiled_timer_floor.md`).
- **The N 3584 baseline is aiter's own dispatch** (which kernel it ran was not recorded), and the kernel is a copy
  of aiter's HGEMM at dbd8bf5bd: a later aiter fix reaches it only through a new copy.
- **n2304's two-tile walk builds only at m a multiple of 512** (`m % BM == 0` with 256-row tiles and
  `(TILES // 2) % 8 == 0`); m 16384 is the only size that takes it. n3072 sizes its grid from the current device's
  CU count at compile time and staggers half of each XCD's workgroups only up to m 200000 (`_STAGGER_MAX_M`).
- No flags, counters or workspace: nothing crosses a workgroup or lives between calls (code read).

## Mechanism

- **MFMA `mfma_f32_16x16x32_bf16` with B as the first operand**, so a lane holds four consecutive output columns
  (`../gemm/epilogue.md` §3), fp32 accumulators; a per-m configuration compiled in a `functools.cache` function.
- **Pointer arguments preloaded into SGPRs:** all three in N 1536 × K 128 and n163840 (count 6); in n2304 only the
  first (2 SGPRs, though its count is 16: each pointer is followed by a 16-byte by-value struct); none in n3072
  *(field, E18)* (`../gemm/small_m.md` §6).
- **N 1536 × K 128:** K = 128 is one LDS tile: one round of buffer→LDS DMAs (XOR-swizzled 16-byte chunks), one
  `s_waitcnt vmcnt(0)` + barrier, four MFMA K steps, no K loop (`../gemm/datapath.md` §2, §5). m ≤ 112: T × 16
  tiles, one wave, 96 workgroups, B `nt`. m 893: 32×192, 224 workgroups; 2732: 64×96, 688; 9397: 128×128, 888;
  16384: 128×192, 1024 (XCD groups of 4–16 block rows). C through LDS with `sc1`; at m 9397, 16384 B's rows are
  fetched permuted so C goes out as 16-byte stores straight from registers.
- **n163840** (m ≤ 16 asserted): one 16-row block × 16 or 32 columns; m 1: 4 waves each a quarter of K, 10240
  workgroups; m 2, 3: 8 waves each an eighth; m 4–14: 2 column halves × 4 K quarters, 5120 workgroups. B straight
  into registers, every K step's load issued before the first MFMA (each B element feeds one wave: LDS adds no
  reuse); A direct at m ≤ 3, through padded LDS from m 4. Adjacent column tiles go to one XCD in groups of 8
  (`kernel_2.py`, `_grouped_tile`, line 47; `../gemm/small_m.md` §6).
- **n2304** (per-m table; grids sized to whole rounds of 256 CUs, `../gemm/grid_pricing.md` §1, §10):

| m | Tile, waves | Stages, K tile | Workgroups | Also |
|---|---|---|---|---|
| 893 | 64×128, 8 | 3, 128 | 252 | XCD groups of 7, fragment prefetch, unrolled K loop, C `sc1` |
| 2732 | 144×192, 12 | 3, 64 | 228 | refills issued inside the compute, unrolled, C `nt` |
| 9397 | 448×192, 8 | 2, 64 | 252 | C in two passes; scheduler `iterative-ilp` |
| 16384 | 256×288, 8 | 2, 64 | 256 for 512 tiles | two tiles per workgroup, the second walks K in reverse over the slices the first left in L2; `iterative-minreg` |

  The scheduler strategy goes in through `amdgpu-sched-strategy` (`../gemm/schedule_and_locality.md` §3).
- **n3072:** 256×256 tiles, 8 waves, two LDS stages of K 64, `waves_per_eu` 2. A persistent grid of G = 256 walks
  head tiles pid, pid + G, … over P whole 256-row panels, then 128-row tail items, first to the workgroups with one
  head tile fewer (m 35107: P 128, 228 tail items; 104093: P 405, 48; 342073: P 1337, none). No barrier between
  items: each K block's barrier sits mid-block, the block after next is filled behind it, each wave stages its own C
  rows and stores them `nt`. At m ≤ 200000 odd workgroups of each XCD start late, so epilogues run out of phase.
- **N 7168 × K 512:** every chunk's DMAs issued before the first MFMA (64–96 KiB of LDS); chunk c waits only for its
  own (`s_waitcnt vmcnt((CHUNKS − 1 − c) × PER_CHUNK)`) and its MFMAs run while later chunks land
  (`../gemm/datapath.md` §5). LDS rows XOR-swizzled with key `(row / 2) mod 8`. Waves split M × N: 16×64 (m ≤ 16,
  112 workgroups), 32×32 (m 32, 224), 32×64 (m 64, 224). At m ≤ 16 and 64 B's LDS rows come from permuted columns
  so a lane stores 8 adjacent columns as one 16 B write (`kernel_4.py` line 130). Stress gave the output of the
  call alone at every size *(field, E16)*.
- **N 3584 × K 512:** aiter's FlyDSL HGEMM at split-K 1, from copies of aiter's files at dbd8bf5bd and a 39-line
  wrapper that chooses the tile (32×32, K tile 256, m 32 and 64; 32×64, K tile 128, B through LDS, m 128). It passes
  null in the bias, semaphore and signal slots, bound only with split-K > 1 and `HAS_BIAS` (S8). Knobs:
  `../flydsl/kernels/flydsl_knob_space.md`.
- **N 200064 × K 256 (`kernel_5.py`):** N over the waves, not K, so nothing is folded. A workgroup stores all of A
  (padded rows) to LDS once, the first tile's B loads issued before those stores; a wave loads the whole K of its 32
  B columns a tile ahead; Cᵀ = B·Aᵀ on permuted B rows, so a lane stores 16 B. m is a build constant; m > 128
  raises; tiles past N store past C, where the descriptor drops them.

**What each part bought** (paired ablations): N 1536 × K 128 single-pass kernel with per-m tiles and preloaded
pointers +0.6–4.4% at m ≤ 112, +22.3–42.4% above; `sc1` C +3.1–5.0% / +8.3–20.3% *(field, E6)*; register-direct C
+5.9% / +3.8% at m 16384 / 9397 *(field, E7)*. n163840 port +18.8–41.3%, preload +1.6–3.0%, final over start
+49.7–62.7% *(field, E8)*. n2304 BK 128 with 3 stages +6.2% at m 893, scheduler +2.3% / +0.7% at m 9397 / 16384,
persistent walk +0.9% at 16384, final over start +9.5–23.2% *(field, E9)*. n3072 persistent loop with per-wave C
+5.3–10.0%, tail items +2.3% at 35107, start delay +2.9% / +1.1% at 35107 / 104093, final over start +13.8–31.5%
*(field, E10)*.

**Porting `kernel_1.py`–`kernel_4.py`** (read from the source):

- From the call: m only. N and K are literals `_N`, `_K`, never compared with the call's. `kernel_1.py`,
  `kernel_2.py`, `kernel_4.py` take the first `_CONFIGS` row whose bound is ≥ m; `kernel_3.py` has one
  configuration, its grid from the CU count and its head/tail split from `_plan`.
- K is in the structure: `kernel_1.py` has no K loop (LDS holds (tile rows + columns) × K × 2 B, K / 32 MFMA steps
  behind one wait); `kernel_4.py` holds K / 64 chunks in LDS at once; `kernel_2.py` issues every B load of a wave's
  K slice before its first MFMA.
- Asserted: N a multiple of the tile (`kernel_1.py`, `kernel_4.py`); K a multiple of waves × 32 (`kernel_2.py`);
  LDS within 160 KiB (`kernel_3.py`, `kernel_4.py`); in `kernel_4.py` (K / 64 − 1) × a chunk's DMAs ≤ 63.
- A port re-derives: in `kernel_1.py` the LDS sum, 80 KiB for 128×192 at K 128 and twice that at K 256
  (estimated), past which the operands need a ring; in `kernel_2.py` K / waves in whole 32s; in `kernel_3.py`
  `_TAIL_COST` and `_STAGGER_MAX_M`; in `kernel_4.py` both asserts: at K 1024 the rows of m ≤ 16 and 64 fail the
  wait count (75 and 90 loads) and the rows of m 64 and 128 the LDS (192 and 256 KiB).

## Code

### 1. The whole K as one LDS tile: the plan per m, one round of DMAs, one wait (N 1536 × K 128)

`kernel_1.py`: `_CONFIGS` from line 26 (row: tile, waves along M and N, XCD group, B `nt`[, C from registers]);
the DMA round and its one wait from line 260, then `WARP_K_STEPS` = K / 32 MFMA steps.

```python
        ldg_sts_async(a_rsrc, a_lds_i64, m_offset, LDG_REG_A_COUNT, A_BITS)
        ldg_sts_async(b_rsrc, b_lds_i64, n_offset, LDG_REG_B_COUNT, B_BITS, C_DIRECT)
        llvm.InlineAsmOp(
            None, [], "s_waitcnt vmcnt(0)\n\ts_barrier", "", has_side_effects=True
        )
        for kk in range_constexpr(WARP_K_STEPS):
```

`../gemm/datapath.md` §4, §5; `../gemm/grid_pricing.md` §1.

### 2. K over the waves of one workgroup, B straight into registers, the fold in wave order (N 163840 × K 256)

`kernel_2.py`: `_CONFIGS` from line 20 (waves, 16-column groups per wave, column halves, A direct, packed stores),
`_build_skinny`'s sizes from line 87, the LDS fold in wave order from line 197.

```python
    assert m <= 16
    kslice = k // waves
    steps = kslice // 32
    assert steps * 32 * waves == k
                    for w in range_constexpr(1, waves):
                        total = total + fx.ptr_load(
```

`../gemm/small_m.md` §5; fixed order: `../gemm/correctness.md` §8.

### 3. The persistent grid from the device's CU count, and the tile order of the heads (N 3072 × K 512)

`kernel_3.py`: `_launcher` from line 109, the counts from line 140, `tile_mn` from line 189, the head and tail walk
from line 492. `_plan(m, G)` returns (128, 128), (405, 128), (1337, 0) at the three m with G 256.

```python
    G = max(_XCDS, min(n_cu, mb * (_N // _TN)) // _XCDS * _XCDS)
    P, tm_t = _plan(m, G)
    return _build(m, G, P, tm_t, _STAGGER if m <= _STAGGER_MAX_M else 0)
    T_EXTRA = TOTAL % G
            q = (fx.Int32(pid) + (G - T_EXTRA)) % G
```

`../gemm/grid_pricing.md` §10; `../gemm/schedule_and_locality.md` §2; the same builder at N 28672 × K 512:
[bf16_large_m_whole_k_tiles.md](bf16_large_m_whole_k_tiles.md) §4.

### 4. All of K in LDS before the first MFMA: the plan per m and the two limits it must pass (N 7168 × K 512, m 2–64)

`kernel_4.py`: `_CONFIGS` from line 23, the sizes `_build_whole` derives and its two asserts from line 80, the
per-chunk wait at line 181.

```python
    LDS_TOTAL = CHUNKS * CHUNK_BYTES
    assert LDS_TOTAL <= _LDS_BYTES
    assert (CHUNKS - 1) * PER_CHUNK <= _VMCNT_MAX
            wait_barrier((CHUNKS - 1 - c) * PER_CHUNK)
```

`vmcnt`'s 63: `../gemm/schedule_and_locality.md` §4, `../gemm/correctness.md` §4.

## Result

One run each on MI355X, FlyDSL 0.3.2, lower bound of the CUDA-graph time ratio aiter / kernel. The repeat column:
the one-sided bound over 16 graph rounds with L2 flushed, earlier repeats for n2304 and n3072 with the ruler not
stated *(field, E17)*; both on FlyDSL 0.3.2, aiter dbd8bf5's pin, not the image's 0.3.4.1
(`../pitfalls/measured_a_different_build.md`).

| Kernel | Sizes | Lower bound per size | ≥ 1.03, one run | ≥ 1.03, repeat |
|---|---|---|---|---|
| N 1536 × K 128 *(field, E1)* | m 8–112 | 1.023–1.038 | 8 of 13 | 3 of 13 |
| | m 893, 2732, 9397, 16384 | 1.243, 1.716, 1.432, 1.435 | 4 of 4 | 4 of 4 |
| N 163840 × K 256 *(field, E3)* | m 1–14 | 1.527–1.628 | 11 of 11 | 11 of 11 |
| N 2304 × K 1536 *(field, E4)* | m 893, 2732, 9397, 16384 | 1.322, 1.165, 1.153, 1.087 | 4 of 4 | 4 of 4 |
| N 3072 × K 512 *(field, E5)* | m 35107, 104093, 342073 | 1.294, 1.248, 1.113 | 3 of 3 | 3 of 3 |

## N 7168 and 3584 × K 512 at m 2–128: all of K in one workgroup, at decode sizes

N 7168 × K 512 (m 2–64, 7 MiB weight) and N 3584 × K 512 (m 32–128, 3.5 MiB): no K split across workgroups or
waves; each workgroup reads its A and B rows over all of K once (§ Mechanism). On the one-sided bound over 16 graph
rounds with L2 flushed: N 7168 1.092–1.353, N 3584 1.181–1.303 (on the build that imported the HGEMM from aiter),
both highest at m 64 *(field, E12, E13)*; all at or above 1.03 in a separate run too *(field, E20)*.

## N 200064 × K 256 at m 1–128: A staged once in LDS, whole-K strips of B, a walk of tiles per workgroup

`kernel_5.py`, a 98 MiB weight, on n163840's scaffolding (§ Mechanism). Stored values, one run *(field, E21)*:

| m | Row | Stored speedup | Kernel, µs |
|---|---|---|---|
| 1–10; 11; 12; 13 | one wave, 6252 workgroups | 1.105–1.133; 1.097; 1.082; 1.067 | 16.9–18.3 |
| 14–16 | `torch.matmul` | 1.001–1.004 | 19.5–19.7 |
| 18–32; 34–48; 51–64; 67–96 | two waves, 241 workgroups × 13 tiles | 1.603–1.7; 2.007–2.197; 1.283–1.363; 1.62–1.727 | 19.9–27.2 |
| 102–128 | two waves, 447 workgroups × 7 tiles | 1.439–1.509 | 28.3–30.8 |

## Evidence

"One-run ratio bound" is a lower bound of the CUDA-graph time ratio aiter / kernel per size, from one run on
MI355X.

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] N 1536 × K 128: m 8 1.025, 12 1.023, 16 1.024, 24 1.031, 32 1.023, 40 1.032, 48 1.030, 56 1.038, 60 1.037, 64 1.024, 80 1.033, 96 1.033, 112 1.032, 893 1.243, 2732 1.716, 9397 1.432, 16384 1.435
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] N 1536 × K 128 at m ≤ 112: 1.010–1.038 in the run that accepted its first version; 1.048–1.123 and 1.021–1.103 for that version and the large-m rework side by side in another run; the final ISA of the two was compared at m ≤ 893
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] N 163840 × K 256: m 1 1.628, 2 1.588, 3 1.591, 4 1.573, 5 1.575, 6 1.573, 7 1.569, 8 1.566, 10 1.562, 12 1.551, 14 1.527
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] N 2304 × K 1536: m 893 1.322, 2732 1.165, 9397 1.153, 16384 1.087
- E5 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] N 3072 × K 512: m 35107 1.294, 104093 1.248, 342073 1.113
- E6 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it, as recorded] N 1536 × K 128: single-pass kernel +2.0, 0.6, 1.2, 1.8, 1.6, 2.1, 2.1, 4.4, 3.5, 2.7, 2.8, 2.9, 3.5% at m 8–112, +22.3, 42.4, 26.4, 25.4% at 893, 2732, 9397, 16384; `sc1` C +3.1–5.0% at m ≤ 112, +10.0, 20.3, 8.7, 8.3% above
- E7 [2026-10, gfx950, FlyDSL 0.3.2, N=3, paired bench of each step against the version before it] N 1536 × K 128 C from registers with permuted B rows: +5.9% at m 16384, +3.8% at 9397, +1.3% at 2732
- E8 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] N 163840 × K 256: port +18.8–41.3% (recorded); preload +1.6–3.0% (recorded); XCD grouping +0.0–1.6%; two-half workgroup +0.1–2.6% at m 4–14; all changes off +49.7–62.7%
- E9 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] N 2304 × K 1536: grouping + vector C staging + `nt` C +7.9, 8.1, 2.5, 2.6% (recorded); BK 128 +6.2% at 893; unroll +1.2 / +3.2% at 893 / 2732; scheduler strategy +2.3 / +0.7% at 9397 / 16384; persistent +0.9% at 16384; all changes off +23.2, 15.8, 15.6, 9.5% at m 893, 2732, 9397, 16384
- E10 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] N 3072 × K 512 at m 35107 / 104093 / 342073: port +9.2 / 16.7 / 6.4% (recorded); persistent loop +10.0 / 7.3 / 5.3% (recorded); tail items +2.3 / 0.1 / 0.0%; start delay +2.9 / 1.1 / 0.0%; mid-block barrier + fragment prefetch + kb+2 fill +0.6 / 2.2 / 1.1%; all changes off +28.2 / 31.5 / 13.8%
- E11 [2026-10, gfx950, FlyDSL 0.3.2, N=2, one-run ratio bound, one window per run] N 1536 × K 128, final version beside the dropped last step: 14 and 16 of 17 sizes at a lower bound of 1.02 or more against 14 and 12
- E12 [2026-11, gfx950, FlyDSL 0.3.2, N=16, one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays with L2 flushed before each call, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd] the N 7168 × K 512 kernel, built for m 1 and 128 as well: 1.022, 1.100, 1.092, 1.108, 1.132, 1.239, 1.353, 0.978 at m 1, 2, 4, 8, 16, 32, 64, 128; m 128 judged not faster than aiter; accuracy passed
- E13 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the ruler of E12; 32 rounds at m 2] an earlier build of the N 3584 × K 512 kernel (built for m 1–16 as well; its wrapper imported the HGEMM from that aiter and passed B's pointer in the bias, semaphore and signal slots, where the final kernel carries copies of aiter's files and passes a null pointer): 1.036, 1.020, 1.026, 1.030, 1.031, 1.181, 1.303, 1.286 at m 1, 2, 4, 8, 16, 32, 64, 128; m 2 judged not faster than aiter; accuracy passed
- E14 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the run of E12] per-round times, kernel against aiter: m 1 4.22–4.28 against 4.32–4.37 µs; m 2 4.22–4.25 against 4.64–4.70, m 4 4.25–4.30 against 4.66–4.72, m 8 4.26–4.30 against 4.72–4.78, m 16 4.25–4.28 against 4.80–4.86, m 32 4.23–4.26 against 5.25–5.31, m 64 4.23–4.26 against 5.73–5.77; m 128 4.86–4.92 against 4.78–4.84
- E15 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the run of E13] per-round times, kernel against aiter: m 1–16 4.16–4.32 against 4.32–4.46 µs; m 32–128 4.29–4.40 against 5.08–5.67
- E16 [2026-11, gfx950, FlyDSL 0.3.2, N=20, eager and op-level CUDA-graph stress on one MI355X, each try compared byte for byte with an eager call alone] N 7168 × K 512 and the N 3584 × K 512 build of E13 (at m 32–128), every size: streams limited to 16 and 64 CUs; a second concurrent call on the same inputs; one captured graph replayed on the same inputs, 20 tries each; one graph replayed 24 times with three input sets rotated into its buffers; two calls at once on two streams with different inputs, unrestricted and both on the same 64 CUs, 20 tries each: 0 tries differ
- E17 [2026-11, gfx950, FlyDSL 0.3.2 (the pin of aiter dbd8bf5, installed over the image for these runs; read from the runs' setup, not from a log), N=1, repeat measurements; the latest on the ruler of E12] sizes at or above 1.03 in the latest repeat: N 1536 × K 128 7 of 17 (m 12, 16, 60, 893–16384; m 8–112 0.964–1.034), N 163840 × K 256 11 of 11; N 2304 × K 1536 4 of 4 and N 3072 × K 512 3 of 3 from earlier repeats, ruler not stated; N 1536 × K 128 in an earlier repeat: 14 of 17, m 8–112 1.018–1.037, not m 24, 48, 80
- S8 ROCm/aiter@dbd8bf5bd:aiter/ops/flydsl/kernels/splitk_hgemm.py:1094 `launch_hgemm_kernel(C, A, B, BIAS, m, semaphore, signal, stream)`; semaphore and signal bound only under `IS_SPLIT_K` at :342, the bias only under `HAS_BIAS` at :263 and :1083; without `B_TO_LDS` only A has LDS storage at :197-209
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=1, one compile per kernel; `.amdhsa_user_sgpr_kernarg_preload_length` read from the final ISA and from the code object's kernel descriptor, which agree] SGPRs preloaded: N 1536 × K 128 6 and N 163840 × K 256 6, all three pointers of a 24-byte kernarg; N 2304 × K 1536 2 of a 72-byte kernarg with `amdgpu-kernarg-preload-count` 16; N 3072 × K 512 0 (no count set)
- E19 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, FlyDSL 0.3.2, aiter dbd8bf5, N=8 rounds, medians; the profiled per-kernel timer of CUDA-graph replays (L2 flushed per call) and back-to-back calls in one CUDA graph rotating 96 operand copies (704 MB of B)] N 7168 × K 512 back to back 3.625 µs at m 2 to 4.341 at m 64, 4.330–4.398 under the profiled timer; same-grid spin kernels of 1.82–4.40 µs back to back read 4.52–4.57 µs under the profiled timer; aiter `gemm_a16w16` 0.81–0.89 µs slower than the kernel back to back at m 2–16; every output within tolerance
- E20 [2026-11, gfx950, FlyDSL 0.3.2, N=?, a separate run; ruler not stated in the record] N 7168 × K 512: 1.082, 1.089, 1.101, 1.120, 1.223, 1.349 at m 2, 4, 8, 16, 32, 64, all 6 sizes at or above 1.03; N 3584 × K 512: 1.139, 1.263, 1.237 at m 32, 64, 128, all 3 at or above 1.03; accuracy passed at each
- E21 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] N 200064 × K 256, 67 stored sizes at m 1–128: 1.001–2.197; below 1.05 only at m 14, 15, 16 (1.001, 1.004, 1.002), which run `torch.matmul`; per row of the kernel's table as in § N 200064 × K 256; the accuracy check stored with every size reads passed
- E22 [2026-12, gfx950, FlyDSL 0.5.0, aiter 0.1.30 (a6c759b1f), N=3 kernel readings against one baseline reading, the call's kernel time over CUDA-graph replays behind a read that empties L2 and MALL] `kernel_4.py` unchanged: 3.496, 3.532, 3.601, 3.661, 3.807, 3.884, 4.140, 4.920 µs against aiter 3.820, 3.532, 3.540, 3.584, 4.856, 5.316, 5.784, 5.080 at m 1, 2, 4, 8, 16, 32, 64, 128 (1.093, 1.000, 0.983, 0.979, 1.276, 1.369, 1.397, 1.033); accuracy passed; stored with the kernel against the same aiter, one run: 0.948, 0.931, 0.925 at m 2, 4, 8 (3.54, 3.60, 3.66 µs); the geometric mean of 3 trials, each timing both once in a 20 ms CUDA graph: 1.078, 0.954, 0.939, 0.926, 1.031 at m 1, 2, 4, 8, 128
- S9 ROCm/aiter@a6c759b1f:aiter/configs/model_configs/glm5_bf16_tuned_gemm.csv:279 gfx950 (256 CUs) rows for M 8 (:279), 4 (:291), 2 (:301) at N 7168 × K 512: `flydsl_hgemm_abf16_wbf16_bf16_t16x32x64x9_ks1_w1x2x1`; M 1 and 128 name Triton (`kimik2_bf16_tuned_gemm.csv:93`, `kimi_bf16_tuned_gemm.csv:16`)
