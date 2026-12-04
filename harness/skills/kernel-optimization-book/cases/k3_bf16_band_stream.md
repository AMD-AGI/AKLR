---
title: "bf16 GEMM, N 7168 × K 768–4224 and N 18432 / 20480 × K 1536 / 7168 (Kimi-K3) — one column band of B per workgroup at m ≤ 112, a tiled 8-wave grid that turns persistent at m 9397 and 16384; N 4096 × K 2048 and N 6144 × K 1536 at m 1–128 on the k1792 band kernel; a later N 20480 × K 7168 text on tile classes with m a kernel argument (m 2–600)"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-128", "M 893-16384", "M 1-640 (N 20480 × K 7168, tile classes)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, lower bound of the CUDA-graph time ratio, one run, per size", value: "per kernel in § Result; 94 of their 115 sizes ≥ 1.03 in a repeat measurement", gpu: MI355X, workload: "N 7168 × K 768, 1536, 1792, 3584, 4224; N 18432 × K 1536; N 20480 × K 7168; m 7–16384", date: "2026-10-26"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, one-sided lower bound of the time ratio over 16 rounds of CUDA-graph replays with L2 flushed before each call, per size", value: "N 4096 × K 2048 1.118–1.449; N 6144 × K 1536 1.427–1.592; all 8 sizes of each at or above 1.03, in a separate run too", gpu: MI355X, workload: "N 4096 × K 2048 and N 6144 × K 1536, m 1, 2, 4, 8, 16, 32, 64, 128", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run per stored copy", value: "0.954–2.103; under 1.05 at 16 of its 17 sizes to m 128 (§ Counter-signals)", gpu: MI355X, workload: "N 20480 × K 7168, tile classes with m read at run time; stored twice, m 32–384 (93 sizes) and m 2–600 (18 sizes)", date: "2026-12"}
---

# bf16 GEMM at N 7168, 18432 and 20480 (Kimi-K3): a column band of B per workgroup, then a tiled grid

> **Which aiter.** The speedups here were measured against aiter `dbd8bf5`. A task runs aiter 0.1.30, whose tuned
> tables name FlyDSL kernels at many GEMM shapes (`analysis/advise.py` part 3), so a margin here is not the one a
> task will see, and at some shapes the newer baseline is faster. Time the baseline at your shape.

Seven FlyDSL kernels for `out = a @ b.T` are the Kimi-K3 set, one per (N, K), each built for a list of m: at N 7168
named by K (k768, k1536, k1792, k3584, k4224), the others by N (n18432: N 18432 × K 1536; n20480: N 20480 × K 7168).
Not carried: k768, k3584, k4224, n18432, n20480. k1536's tiled builder and k768's tiled and pipelined builders also
run N 6144 × K 1536 and N 7168 × K 512 at m 256–4096: [bf16_large_m_whole_k_tiles.md](bf16_large_m_whole_k_tiles.md).

| File under `sources/k3_bf16_band_stream/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, N 7168 × K 1792 (k1792), m 7–98 (11 sizes): one column band of B per workgroup with the whole K inside it, an A ring and a B ring in LDS, 224 band workgroups plus 32 L2-prefetch workgroups at m 28–98; where its waves split K, one wave per fragment folds in wave order | 420 |
| `kernel_2.py` | FlyDSL, N 7168 × K 1536 (k1536), m 8–16384 (17 sizes): whole-K tiles fed by LDS DMA, a row of the plan per m. 224 workgroups at m ≤ 112; an 8-wave pipeline at m 2732; a persistent 256×256 grid on 256 workgroups at m 9397 (with a tail launch) and 16384 | 756 |
| `kernel_3.py` | FlyDSL, N 4096 × K 2048, m 1–128 (8 sizes): the band kernel of `kernel_1.py` with a table of its own; 256 workgroups of four waves on 16- or 32-column bands, no prefetch workgroups, a band's rows split between two workgroups from m 17 | 339 |
| `kernel_4.py` | FlyDSL, N 6144 × K 1536, m 1–128 (8 sizes): the band kernel of `kernel_1.py` with a table of its own; 192 band workgroups on 32- or 64-column bands plus 64 prefetch workgroups from m 9, a band's rows split between two workgroups from m 33 | 389 |
| `kernel_5/` (3 files, entry `kernel.py`) | FlyDSL, N 20480 × K 7168, m a kernel argument in twelve classes, each compiled once (111 stored sizes, m 2–600), 256 workgroups to m 640: one 64×80 tile each to m 64 and 96×80 to m 96, K unsplit; 128×160 and 160×160 tiles at m 97–128 and 129–160, K split 2 ways and folded by the last split to arrive on a launch-tagged counter; four-wave tiles of 96–320 rows × 160 columns in two row blocks at m 161–640; a default configuration at m 641–1024 | 1,960 |

## Applies when

- `a` (m, k) and `b` (n, k) bf16, row-major, not preshuffled, `out = a @ b.T`, no bias, bf16 `out`; bitwise across
  runs, SQNR at least 45 dB against an fp32 `a @ b.T`. Baseline: aiter's tuned bf16 GEMM; a size is won from 1.03.
- N × K = 7168 × 768, 1536, 1792, 3584, 4224 (10.5–57.75 MiB of weight), 18432 × 1536 (54 MiB), 20480 × 7168 (280
  MiB): at m ≤ 112 each call streams the whole weight once (`../gemm/small_m.md` §2). k1792, n18432, n20480 have
  only m ≤ 112; the other four also m 893, 2732, 9397, 16384.

## Counter-signals

- **`kernel_5/`, N 20480 × K 7168, m ≤ 128: under 1.05 at 16 of 17 stored sizes (not m 40, 1.136), under 1 at 7**
  *(field, E26)*; 1.23–2.103 from m 131. Time by class, 256 workgroups: 44.1–45.4 µs at m 2–38, 45.8–47.7 at m
  40–60 (64-row tile), 53.1 at m 80 (96-row), 54.9–57.4 at m 100–128 (K split 2). Both sit on the 280 MiB weight
  stream: to m 38 the kernel takes B at 6.5–6.7 TB/s, the baseline 6.4–6.7 (44.0–46.0 µs), and 50.7–57.0 µs at m
  80–128 (estimated, the baseline as stored speedup × stored time). Where the ratio leaves 1 the baseline moved:
  52.0 µs at m 40, 93.4–98.3 at m 131–160 (1.544–1.582 on 60.5–62.9 µs).
  **Try (not timed):** 1.05 needs 41.9–43.8 µs to m 38, B at 6.7–7.0 TB/s (estimated): first measure the read
  ceiling at this B (`../gemm/small_m.md` §1); nearby shapes' kernels stored B at 6.3–6.7 TB/s at m ≤ 32 and won
  only on a slower baseline, estimated the same way ([bf16_hip_weight_stream_wide_n](bf16_hip_weight_stream_wide_n.md)). The shape's other
  texts stored within 1 µs of it, less only at m 80 (52.4 against 53.1 µs) *(field, E26)*. In the split-K tile: a
  K-start stagger (+0.2–8.4% on k1792 at m ≥ 35 *(field, E9)*); at m 97–128 the unsplit 80-column tile of m ≤ 96,
  without planes (20 MiB at split 2).
- **`kernel_5/` at m 641–1024 runs an untimed default**: `_default_cfg` gives 128×64 tiles on 2 waves, K unsplit, B
  `sc0`: 1,920 and 2,560 workgroups, 7.5 and 10 rounds (`../gemm/grid_pricing.md` §1); above 1024, chunks of 1024
  rows. No file imports `hgemm.py`.
- **Other texts that hold the best stored value at a size under 1.05** (read from their sources; stored speedup
  (kernel µs) *(field, E27)*). k3584: m 40 1.04 (11.8), m 48 1.04 (12.1), m 96 1.031 (16.0), rows 42, 48 and 96 of
  its band table; the baseline moved (estimated 12.3, 12.6, 16.5 µs; 15.4, 17.7 at m 56, 80). k4224: m 35 1.047
  (13.2), m 48 1.047 (14.0), rows 42 and 48 of its band table. Per-shape texts of `kernel_5/`'s family at m 16384,
  K 3584 and K 4224: 0.995 (565.0), 0.972 (672.0), four-wave 256×256 tiles on the same persistent grid. One for
  m 80–336 at K 4224 stores 1.053 (22.7) at m 160. K 4224 at m 480, 1.028 (38.0), is `kernel_5/` of
  [bf16_large_m_whole_k_tiles](bf16_large_m_whole_k_tiles.md): 64 bands of 112 columns, 4 workgroups a band.
- **Below 1.03 in the one-run measurement** (repeat counts in § Result):
  - k768 at m 8–64, 96 and 112: 0.994–1.027 *(field, E1)*, on the skinny, ring and small-tile paths; the kernel's
    author notes that aiter is tuned for this shape. Sizes this close cross 1.03 between runs: m 32 read 1.002 in
    one run, 1.029 and 1.038 in the two arms of another, on the same final ISA *(field, E1)*.
  - k1536 at m 32 (1.005), 893 (1.025) and 16384 (0.999) *(field, E2)*; k3584 at 16384 (0.945) *(field, E4)*; k4224
    at 2732 (1.020) and 16384 (0.935) *(field, E5, E6)*. At m 16384 all three run the persistent 256×256 grid.
- **k4224 at m 56–112: a split-K fold on flags whose tag does not change between calls.** The last split polls flag
  words (a fixed constant XOR the tile index XOR `split << 16`) in a `torch.empty` workspace, at most 65536 polls
  with `s_sleep 1`, stores NaN if a producer has not arrived, and clears the flags with plain stores. The result is
  bitwise stable, but a flag word is read before this call writes it: after an aborted or timed-out launch a later
  call can return NaN or a fold of stale planes. Zero the flags on every call (`../gemm/small_m.md` §4).
- **A cross-workgroup split lost on k1792's grid**: split-K 2 with a flag hand-off measured 9.89 µs at m 7 to 15.76
  µs at m 98, worse at every size than the single-pass kernel (6.13–11.55 µs) *(field, E18)*.
- **m 9397 is two launches** (head over 9216 rows, tail over 181) in k768, k1536, k3584, k4224.
- **Hard-coded 256 CUs** (grids of 256, `256 − 224` prefetch workgroups, tiles 256 apart): on fewer CUs the result
  is right but one workgroup per CU no longer holds (read in the code).
- **Untimed rows:** k3584's 128 and 2731, k4224's 128, k1536's 2731; k1792's m ≤ 48 branch.

## Mechanism

Shared by the seven kernels:

- **`mfma_f32_16x16x32_bf16` with B as first operand**, so a lane's 4 fp32 results are adjacent columns of one row
  and C leaves in 8 or 16 B stores (`kernel_1.py` line 271; `../gemm/epilogue.md` §3); k4224's split-K keeps A first.
- **A and B into LDS by buffer→LDS DMA** (`buffer_load_dwordx4 … lds`), XOR-swizzled by 16-byte chunk, in
  multi-stage rings (`../gemm/datapath.md` §2, §5); k768's skinny path (m ≤ 16) stages A once and reads B from
  global into registers.
- **No K split across workgroups** except k4224 at m 56–112. Where waves split K, an owner wave adds the partials
  from LDS in wave order (`kernel_1.py`, `owner = p % wk` at line 361): each output one fp32 sum in a fixed order.
  K-start staggers (k1792, k3584, k4224, n18432, n20480) are the same every call.
- **A per-m configuration table**, compiled in a `functools.cache` function on a size's first call.

**m ≤ 112: one workgroup per column band, the whole K inside it.**

| | k1792 (all sizes), k3584 (m ≤ 112), k4224 (m ≤ 48) | k768 (m ≤ 112) | k1536 (m ≤ 112) | n18432, n20480 (all sizes) |
|---|---|---|---|---|
| Builder | one band builder (k3584's is k1792's kernel line for line) | a skinny builder (m ≤ 16), a ring builder (24, 32), a tiled builder (40–112) | a tiled builder | a tiled builder |
| Grid | 224 bands of 32 columns (64 split by rows between two workgroups of one XCD at m ≥ 84 / 80), + 32 L2-prefetch workgroups from m 28 / 24 | 224 workgroups | 224 workgroups | 256, one per CU; workgroup i stores 64 line-aligned columns plus an 8- (n18432) or 16-column (n20480) slice of a strip region, the slices of one XCD adjacent |
| Waves, K split | 4 or 8 waves; K over 2 or 4 waves at most m, none at m 21 and 98 (k1792) | 4 waves each a quarter of K (m ≤ 16); 3 waves each a third, wave-private DMA ring of 4 step pairs, `s_setprio` around the MFMAs (24, 32); 2–4 waves, tiles 48×32, 64×32, 48×64, 64×64, 4–5 stages (40–112) | 16×32 to 64×64 tiles, 2–8 waves, 4–6 stages | tile 16–128 × 96 (80 at m ≥ 98), 2–4 waves, 5 stages (m ≤ 32) or 3 |
| Loads | separate A and B rings (depths 8 to 3 by m); B `nt` | m ≤ 16: A once into LDS, B straight from global into registers; m ≥ 24: A and B by DMA (`sc0`) | B `nt` at most sizes | A `sc0`, B `sc0 nt`; each stage's DMAs spread over the first two K steps, A first; fragments read one K step ahead |
| Other | K start staggered per band (×3 mod K tiles) from m 35 / 40; partials placed clear of the last tile's ring slots so the fold needs no extra barrier; kernel pointers preloaded into SGPRs | — | operand-swapped stores | K start staggered per workgroup; waves with no rows below m skip the last A DMA at m 33–64; kernel pointers preloaded |

The L2-prefetch workgroups (`kernel_1.py` from line 276) DMA later B tiles of their XCD's bands into LDS and discard
them, so the compute workgroups find them in L2 (`../gemm/small_m.md` §6). k4224 at m 56–112 instead splits K 3 ways
(64×96 or 96×96 tiles, 225 workgroups) or 2 ways (112×64, 224 workgroups) (`../gemm/grid_pricing.md` §2).

**m 893–16384 (k768, k1536, k3584, k4224): a tiled async-LDS HGEMM, persistent at the two largest m.**

| m | k768 | k1536 | k3584 | k4224 |
|---|---|---|---|---|
| 893 | 128×128, 8 waves, 2 stages; 392 workgroups | 128×128, 4 waves, 2 stages; 392 | 128×224, 8-wave pipeline, 3 stages; 224 | 112×224, 7 waves, 3 stages; 256 |
| 2732 | 160×128, 4 waves, 2 stages; 1008 | 160×256, 8-wave pipeline, 3 stages; 504 | 160×256, 8-wave pipeline, 3 stages; 504 | 160×256, 8-wave pipeline, 3 stages; 504 |
| 9397 | persistent 256×256 over the first 9216 rows (1008 tiles on 256 workgroups) + a 96×64 tail launch over 181 rows | same | same | same |
| 16384 | persistent 256×256, 1792 tiles, 7 per workgroup | same | same | same |
| C stores `nt` | m 893, 2732, 16384 | m 2732–16384 | every tiled size | every tiled size |

- **The 8-wave pipeline** interleaves the next stage's DMAs with the first K step's MFMA clusters, reads fragments
  one cluster ahead, raises `s_setprio` and pins the order with `sched_group_barrier` (`../gemm/mainloop.md` §2,
  `../gemm/schedule_and_locality.md` §3).
- **The persistent walk** (`kernel_2.py`, from line 626): 256 workgroups take tiles 256 apart; after the last K
  stage's barrier each loads the next tile's first stage, then finishes its tile, each wave staging its C sub-tile
  through its own LDS slice, so the epilogue needs no workgroup barrier (`../gemm/grid_pricing.md` §10).
- **Tile order:** each XCD takes a contiguous run of tiles, a few block rows (3–7) at a time
  (`../gemm/schedule_and_locality.md` §2); k768 and k1536 keep the linear order at m 893.

**What each part bought** (each kept step timed beside the version before it):

| Kernel | Step: gain |
|---|---|
| k1792 *(field, E9)* | single-pass ring + fixed-order K-wave fold +3.5% (m 98) to +50.6% (m 35); K-start stagger +0.2–8.4% at m ≥ 35; row split at m 84, 98 in one step with L2 prefetch and a leaner epilogue +6.4–6.6% for the step; per-m wave layouts +12.9% at m 98; argument preload +2.0–4.3%; `nt` B +0.6–3.4% to m 84; L2-prefetch workgroups −3.3% to +2.6% |
| k3584 *(field, E10, E14)* | skinny/tiled pair +17.2–45.7% at m ≤ 112; persistent grid +1.5% (m 9397), +0.9% (16384) |
| k4224 *(field, E11, E17)* | k3584 design +24.2–107.5% at m ≤ 893; split-K over one M block +3.6–10.4% at m 56–112; one-round 112×224 tile +6.7% at m 893; persistent grid +1.4% (9397), +2.6% (16384) |
| k768 *(field, E12, E14)* | A in LDS with fewer waves +6.7–46.1% at m ≤ 112; per-wave DMA ring +6.7–13.6% at m 24–112; small-tile deep pipelines +1.9–7.7% at m 56–112; 8-wave tile +5.4% at m 9397; persistent grid +6.1% (9397), +6.5% (16384) |
| k1536 *(field, E13, E14)* | aiter's async-LDS HGEMM with a per-m table +17.0–42.9% at m ≤ 112; 3-stage 160×256 8-wave tile +25.2% at m 2732; head + tail +4.4% at m 9397; `nt` C +1.0–2.4% at m ≥ 2732; persistent grid +3.5% (9397), +3.6% (16384) |
| n18432 *(field, E15, E16)* | one-workgroup-per-CU port +7.5–113.4%; 72-column blocks, A first, in a step that also retiled m 112, +17.2% there; line-aligned block plus strip, in a step that also dropped an epilogue barrier, −0.4% to +3.1%; n20480 is that kernel at K 7168 |

**Porting the carried kernels** (read from the source; not timed):

- **`kernel_1.py`–`kernel_4.py` take m only**: N, K, 256 CUs and 8 XCDs are literals, never checked; a `_config` or
  `_CONFIGS` row is picked by m (§ Code 1, 3, 4). Derived at build: the `vmcnt` count before each K tile (asserted
  at most 63) and the LDS place of the K partials. Asserted: K a multiple of BK, N of the band, LDS within 160 KiB,
  the prefetch grid a multiple of 8 dividing the band workgroups.
- **What the two ports changed against `kernel_1.py`**: `_N`, `_K`, every `_config` row; the K-start stagger (by
  band, by the band's place in its XCD in `kernel_4.py`, both under a mask in `kernel_3.py`; § Code 3).
  `kernel_3.py` has no prefetch workgroups, keeps the XOR swizzle key within row mod 16 (its BK 256 row has 32
  chunks) and reads a tile's fragments before the refill DMAs at m 64 and 128; `kernel_4.py` adds an A-before-B
  issue order per row, loads only A's real rows, and with the row split sends a prefetch DMA's rows past its half
  band out of range.
- **A port to a neighbouring N or K re-derives:** N / band width (twice that with the row split) against 256, which
  decides the CUs left for prefetch (224 + 32, 256 + 0 and 192 + 64 in the three files); K / BK, the K tiles (14; 8
  or 16; 12), which the stagger, the first prefetched tile and both ring depths count in; in `kernel_2.py` each
  row's tile against whole rounds and the row multiple of its tail split.
- **`kernel_5/` is another design**, nearest `kernel_6/` of [bf16_n3648_k7168_tile_classes](bf16_n3648_k7168_tile_classes.md)
  (same `tiled.py`, a class table for N 20480; m, N, K from the call; no stagger; A the MFMA's first operand).

## Code

### 1. The plan per m of the band kernel, and the grid it gives (N 7168 × K 1792)

`kernel_1.py`: `_config` (line 50) and the head of `_kernels` (line 76) (`../gemm/small_m.md` §2, §3, §6).

```python
    compute_wgs = n // bn * (2 if msplit else 1)
    # Workgroups for the CUs the compute grid leaves idle, an equal number per XCD.
    pf_wgs = _CUS - compute_wgs if pf_t0 else 0
    per_pf = compute_wgs // pf_wgs if pf_wgs else 0
    assert pf_wgs == 0 or (pf_wgs % _XCDS == 0 and compute_wgs % pf_wgs == 0)
```

### 2. The band a workgroup owns, its staggered K walk, and the two rings (N 7168 × K 1792)

`kernel_1.py`: the band from line 160, `tile_byte` (line 204), `issue_b` (line 216). Waits around LDS DMA:
`../gemm/datapath.md` §4, §5, `../gemm/correctness.md` §4; XCD sharing: `../gemm/schedule_and_locality.md` §2.

```python
def issue_b(t):
    b_lds = lds_base + (b_ring + (t % sb) * b_elems) * 2 + wave * 1024
    tb = tile_byte(t, start_tile(band))
    # B is read once per CU, so load it non-temporally; A is re-read by every CU.
    for j in range_constexpr(nb):
        dma(br, b_off[j] + tb, b_lds + j * threads * 16, " nt")
```

### 3. What a port of the band kernel changed: the tables and the stagger at N 4096 × K 2048 and N 6144 × K 1536

`kernel_3.py` `_config` (line 45; stagger at line 175) and `kernel_4.py` `_config` (line 47; `start_tile` at line
197). The rows as tables: § N 4096 × K 2048 and N 6144 × K 1536 below. Starting a port from a reference kernel:
[gemm/workflow](../gemm/workflow.md), Step 0.

```python
        s0, s1 = stagger
        band_start = (band * s0 + (band >> _XCD_BITS) * s1) & (tiles - 1)

        def tile_byte(t):
            return ((band_start + t) & (tiles - 1)) * (bk * 2)
```

### 4. The plan per m of the tiled kernel, and its head and tail launches (N 7168 × K 1536)

`kernel_2.py`: `_CONFIGS` (line 26), `_TAIL_SPLITS` (line 84), `_launcher` (line 88); the builder turns the 8-wave
pipeline on for 256-column tiles at BK 64 on 2 × 4 waves (`../gemm/grid_pricing.md` §1, §10).

```python
    split = _TAIL_SPLITS.get(bound)
    if split is None or m <= split[0] or m % split[0] == 0:
        return _build_tiled(m, *cfg)
    main = m // split[0] * split[0]
    head = _build_tiled(main, *cfg)
    tail = _build_tiled(m - main, *split[1])
```

## Result

The one-run ratio bound of § Evidence; the last column counts sizes at or above 1.03 in a repeat (one-sided lower bound over
16 rounds of CUDA-graph replays with L2 flushed; for n18432 an earlier repeat whose ruler is not stated) on FlyDSL
0.3.2 pinned over the image's 0.3.4.1, read from the run's setup, not its log *(field, E23)*
(`../pitfalls/measured_a_different_build.md`).

| Kernel | m ≤ 112 | m 893 | m 2732 | m 9397 | m 16384 | ≥ 1.03 in one run | ≥ 1.03 in the repeat |
|---|---|---|---|---|---|---|---|
| k768 *(field, E1)* | 0.994–1.056 | 1.092 | 1.127 | 1.162 | 1.106 | 5 of 17 | 6 of 17 |
| k1536 *(field, E2)* | 1.005–1.273 | 1.025 | 1.088 | 1.102 | 0.999 | 14 of 17 | 13 of 17 |
| k1792 *(field, E3)* | 1.256–1.634 | – | – | – | – | 11 of 11 | 11 of 11 |
| k3584 *(field, E4)* | 1.096–1.366 | 1.194 | 1.039 | 1.061 | 0.945 | 16 of 17 | 14 of 17 |
| k4224 *(field, E5, E6)* | 1.069–1.256 | 1.126 | 1.020 | 1.049 | 0.935 | 15 of 17 | 14 of 17 |
| n18432 *(field, E7)* | 1.284–2.000 | – | – | – | – | 13 of 13 | 13 of 13 |
| n20480 *(field, E8)* | 1.071–1.417 | – | – | – | – | 23 of 23 | 23 of 23 |

"–": no such size. k4224's m ≤ 2732 values are from the version before the persistent grid, m 9397 and 16384 from the
final one *(field, E5, E6)*. In the repeat k4224 read 0.876–3.429, below 1.03 at m 2732, 9397 and 16384
*(field, E24)*.

## N 4096 × K 2048 and N 6144 × K 1536 at m 1–128: the k1792 band kernel

`kernel_3.py` and `kernel_4.py` run edited copies of k1792's band builder (the first column of the m ≤ 112 table)
with tables of their own: N 4096 × K 2048 (16 MiB of weight) and N 6144 × K 1536 (18 MiB), m 1, 2, 4, …, 128. Over
aiter: N 4096 × K 2048 1.118–1.449, highest at m 16 *(field, E19)*; N 6144 × K 1536 1.427–1.592, highest at m 1
*(field, E20)*; all 8 of each at or above 1.03 in a separate run too *(field, E25)*. Under stress every size gave
the output of the call alone *(field, E21)*. The two workgroups of an M split get ids 8 apart, so they share an XCD.

N 4096 × K 2048: 256 workgroups of four waves at every m.

| m | Band, BK | Waves (wm, wn, wk) | A / B slots | M split | First K tile |
|---|---|---|---|---|---|
| 1–16 | 16 columns, 256 | 1, 1, 4 | 8 / 8 | no | (3·band + band/8) mod 8 |
| 32 | 32, 128 | 1, 2, 2 | 16 / 6 | 2 | (band + 2·(band/8)) mod 16 |
| 64, 128 | 32, 128 | 2, 2, 1 | 4 / 14 (m 64), 4 / 11 (m 128) | 2 | (5·band + 2·(band/8)) mod 16 |

At m 64 and 128 the waves split rows and columns only and read a tile's fragments from LDS before its refill DMAs.

N 6144 × K 1536: BK 128 (12 K tiles), 192 band workgroups, plus 64 prefetch workgroups from m 9, which DMA later K
tiles of their bands (cached, not `nt`) into LDS nobody reads, 18–36 loads a thread before one final wait.

| m | Band | Waves (wm, wn, wk) | A / B slots | M split | Prefetch from K tile | First K tile | DMA order |
|---|---|---|---|---|---|---|---|
| 1–8 | 32 | 2 (1, 2, 1) | 8 / 8 | no | none | 0 | A first |
| 9–16 | 32 | 4 (1, 2, 2) | 6 / 5 | no | 9 | 0 | B first |
| 17–32 | 32 | 4 (1, 2, 2) | 6 / 5 | no | 6 | 7·(band/8) mod 12 | A first |
| 33–95 | 64 | 8 (2, 2, 2) | 4 / 4 | 2 | 5 | 7·(band/8) mod 12 | B first |
| ≥ 96 | 64 | 16 (2, 4, 2) | 3 / 4 | 2 | 4 | 11·(band/8) mod 12 | A first |

- **The thinnest margin** is N 4096 × K 2048 at m 128, 1.118 *(field, E19)*.
- **No K split or prefetch at m ≤ 8 of N 6144 × K 1536, by a thin margin**: two waves over columns read 4.51, 4.648,
  4.727 µs at m 1, 4, 8 against 4.529, 4.68, 4.775 for the row they replaced; at m 1, four waves splitting K four
  ways read 4.592, two splitting it two ways 4.621 *(field, E22)*.

## Evidence

"One-run ratio bound": a lower bound of the CUDA-graph time ratio aiter / kernel per size (cap 2.000), one MI355X run.

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] k768, final version: m 8 0.994, 12 1.000, 16 1.005, 24 0.994, 32 1.002, 40 1.013, 48 1.015, 56 1.011, 60 1.004, 64 1.005, 80 1.056, 96 1.027, 112 1.010, 893 1.092, 2732 1.127, 9397 1.162, 16384 1.106; in another run with the earlier version and the large-m rework side by side, m 32 read 1.038 and 1.029, m ≤ 112 0.998–1.064 and 0.996–1.065; the final ISA of the two was compared at m ≤ 893
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] k1536: m 8 1.273, 12 1.094, 16 1.077, 24 1.077, 32 1.005, 40 1.073, 48 1.075, 56 1.052, 60 1.046, 64 1.035, 80 1.061, 96 1.033, 112 1.037, 893 1.025, 2732 1.088, 9397 1.102, 16384 0.999
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] k1792: m 7 1.517, 14 1.490, 21 1.422, 28 1.387, 35 1.634, 42 1.611, 49 1.569, 56 1.547, 70 1.508, 84 1.488, 98 1.256
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] k3584: m 8 1.366, 12 1.173, 16 1.177, 24 1.234, 32 1.260, 40 1.257, 48 1.230, 56 1.176, 60 1.146, 64 1.142, 80 1.186, 96 1.135, 112 1.096, 893 1.194, 2732 1.039, 9397 1.061, 16384 0.945
- E5 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] k4224 before the persistent grid: m 8 1.214, 12 1.199, 16 1.184, 24 1.121, 32 1.069, 40 1.191, 48 1.204, 56 1.245, 60 1.254, 64 1.249, 80 1.251, 96 1.256, 112 1.187, 893 1.126, 2732 1.020, 9397 1.041, 16384 0.923
- E6 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] k4224, final version: 15 of 17 sizes ≥ 1.03, m 9397 1.049, m 16384 0.935
- E7 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n18432: m 8 2.000, 12 2.000, 16 2.000 (the bound's cap), 24 1.350, 32 1.336, 40 1.380, 48 1.373, 56 1.354, 60 1.346, 64 1.284, 80 1.521, 96 1.287, 112 1.416
- E8 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n20480: m 7 1.299, 8 1.170, 12 1.114, 14 1.146, 16 1.159, 21 1.071, 24 1.076, 28 1.078, 32 1.071, 35 1.217, 40 1.147, 42 1.171, 48 1.210, 49 1.264, 56 1.195, 60 1.172, 64 1.155, 70 1.417, 80 1.395, 84 1.147, 96 1.109, 98 1.242, 112 1.193
- E9 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] k1792 ladder: ring + K-wave fold (recorded) +39.7, 36.8, 29.2, 24.7, 50.6, 48.2, 42.6, 38.6, 40.5, 25.8, 3.5% (m 7–98); stagger +0.2–8.4% at m 35–98; row split +6.6/+6.4% at m 84/98; wave layouts +12.9% at m 98; preload +2.0–4.3% (recorded); B `nt` +0.6–3.4% at m ≤ 84; L2 prefetch −3.3 to +2.6%
- E10 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench against the starting kernel, as recorded] k3584 skinny/tiled pair +17.2–45.7% at m 8–112, +9.9% at 893, −7.3% at 16384 against the starting kernel
- E11 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] k4224: port +26.3–107.5% at m ≤ 112 and +24.2% at 893 (recorded); split-K over one M block (recorded) +3.6, 5.8, 6.4, 9.0, 10.4, 6.7% at m 56, 60, 64, 80, 96, 112; 112×224 tile +6.7% at 893
- E12 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] k768: A in LDS with fewer waves +6.7–46.1% at m ≤ 112 (recorded); DMA ring +6.7–13.6% at m 24–112 (recorded); deep-pipeline small tiles +3.3, 4.6, 3.4, 1.9, 3.1, 7.7% at m 56, 60, 64, 80, 96, 112 (remeasured)
- E13 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] k1536: HGEMM port +17.0–42.9% at m ≤ 112 (recorded); 3-stage 160×256 8-wave tile +25.2% at 2732; head + tail at 9397 +4.4%
- E14 [2026-10, gfx950, FlyDSL 0.3.2, N=3, paired bench of each step against the version before it] persistent grid: k768 +6.1/+6.5%, k1536 +3.5/+3.6%, k3584 +1.5/+0.9% at m 9397/16384; k768 8-wave tile +5.4% at 9397; k1536 `nt` C +2.4/+1.0/+1.6% at 2732/9397/16384
- E15 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n18432: port +7.5–113.4% (recorded); 72-column blocks + A first +0.1–17.2%, +17.2% at m 112 (recorded); line-aligned block + strip −0.4 to +3.1%
- E16 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench against the starting kernel, as recorded] n20480: its one kept step, the n18432 design at N 20480, +7.9–42.9% over the starting kernel
- E17 [2026-10, gfx950, FlyDSL 0.3.2, N=?, same-process paired bench] k4224 persistent grid against the version before: outputs bitwise equal, +1.4% at m 9397, +2.6% at m 16384
- E18 [2026-10, gfx950, FlyDSL 0.3.2, N=?, the tuning run's own bench, timer not stated] k1792: split-K 2 in one launch with a flag hand-off 9.89 µs at m 7 to 15.76 µs at m 98 against 6.13–11.55 µs for the single-pass kernel
- E19 [2026-11, gfx950, FlyDSL 0.3.2, N=16, one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays with L2 flushed before each call, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd] N 4096 × K 2048: 1.372, 1.407, 1.395, 1.434, 1.449, 1.362, 1.297, 1.118 at m 1, 2, 4, 8, 16, 32, 64, 128; accuracy passed
- E20 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the ruler of E19] N 6144 × K 1536: 1.592, 1.579, 1.567, 1.546, 1.491, 1.486, 1.427, 1.449 at m 1, 2, 4, 8, 16, 32, 64, 128; accuracy passed
- E21 [2026-11, gfx950, FlyDSL 0.3.2, N=20, eager and op-level CUDA-graph stress on one MI355X, each try compared byte for byte with an eager call alone] N 4096 × K 2048 and N 6144 × K 1536, every size: streams limited to 16 and 64 CUs; a second concurrent call on the same inputs; one captured graph replayed on the same inputs, 20 tries each; one graph replayed 24 times with three input sets rotated into its buffers; two calls at once on two streams with different inputs, unrestricted and both on the same 64 CUs, 20 tries each: 0 tries differ
- E22 [2026-11, gfx950, FlyDSL 0.3.2, N=7, a configuration probe, medians of 7 interleaved readings] N 6144 × K 1536: the final m ≤ 8 row, waves (1, 2, 1), 4.51, 4.648, 4.727 µs at m 1, 4, 8 against 4.529, 4.68, 4.775 for the row it replaced; at m 1 waves (1, 1, 4) 4.592 and (1, 1, 2) 4.621
- E23 [2026-11, gfx950, FlyDSL 0.3.2 (the pin of aiter dbd8bf5, installed over the image for these runs; read from the runs' setup, not from a log), N=1, a repeat measurement; the ruler of E19 for all but n18432] sizes at or above 1.03: k768 6 of 17 (m 64, 80, 893–16384), k1536 13 of 17 (not m 32, 893, 2732, 16384), k1792 11 of 11, k3584 14 of 17 (not m 2732–16384), k4224 14 of 17 (not m 2732–16384), n20480 23 of 23; n18432 13 of 13 from an earlier repeat, ruler not stated
- E24 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the repeat measurement of E23, on the ruler of E19] k4224: 1.187, 1.216, 1.203, 3.429, 3.260, 1.196, 1.210, 1.239, 1.244, 1.272, 1.242, 1.228, 1.162 at m 8, 12, 16, 24, 32, 40, 48, 56, 60, 64, 80, 96, 112; 1.126, 0.876, 0.986, 1.009 at m 893, 2732, 9397, 16384; 14 of 17 sizes at or above 1.03; accuracy passed at each
- E25 [2026-11, gfx950, FlyDSL 0.3.2, N=?, a separate run; ruler not stated in the record] N 4096 × K 2048: 1.360, 1.401, 1.392, 1.426, 1.426, 1.346, 1.284, 1.126 at m 1, 2, 4, 8, 16, 32, 64, 128; N 6144 × K 1536: 1.589, 1.589, 1.585, 1.561, 1.519, 1.481, 1.440, 1.460 at the same m; all 8 sizes of each at or above 1.03; accuracy passed at each
- E26 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with each kernel as of this month, one run per stored copy; the ruler's settings are not stored with the values] N 20480 × K 7168, `kernel_5/` in its two stored copies (93 sizes at m 32–384 and 18 at m 2–600; 16 of the 111 below 1.05 and 7 below 1, all at m ≤ 128), m: speedup (µs): 2: 0.999 (44.2); 8: 0.997 (44.2); 16: 0.995 (44.2); 20: 1.001 (44.1); 26: 1.0 (44.4); 30: 1.001 (44.8); 32: 1.004 (44.8); 35: 1.014 (45.1); 36: 1.013 (45.2); 38: 1.013 (45.4); 40: 1.136 (45.8); 50: 1.012 (46.8); 60: 1.018 (47.7); 80: 0.954 (53.1); 100: 0.976 (54.9); 120: 0.981 (56.8); 128: 0.993 (57.4); 131: 1.545 (60.5); 132: 1.544 (60.5); 135: 1.55 (60.5); 136: 1.549 (60.6); 137: 1.551 (60.9); 140: 1.558 (60.9); 142: 1.552 (61.4); 144: 1.548 (61.7); 147: 1.546 (62.0); 148: 1.555 (62.0); 150: 1.582 (60.9); 151: 1.578 (61.1); 152: 1.578 (61.3); 155: 1.58 (61.5); 156: 1.58 (61.7); 157: 1.578 (61.7); 160: 1.563 (62.9); then by class 1.25–1.3 (75.7–82.3 µs) at m 162–192 (15 sizes), 1.557–1.653 (79.3–88.1 µs) at m 195–256 (29 sizes), 1.386–1.492 (88.2–93.7 µs) at m 260–320 (16 sizes), 1.305–1.395 (94.2–99.5 µs) at m 324–384 (15 sizes); 480: 1.23 (113.0); 600: 2.103 (134.0); the K3 n20480 text, its one stored size: 56: 1.125 (48.4); the per-shape text of `kernel_5/`'s family for m 80–336: 80: 0.967 (52.4); 100: 0.96 (55.8); 120: 0.973 (57.5); 160: 1.576 (62.7); 200: 1.586 (80.2); 240: 1.744 (80.9); 336: 1.325 (98.3); the kernels of the two nearest shapes, carried by `bf16_hip_weight_stream_wide_n.md` (they require FlyDSL 0.4.0 or HIP 7.15, or later): N 19360 × K 6144 in FlyDSL 1.106–1.429 (36.0–37.7 µs) at m 1–32 (20 sizes), 1.225–1.401 (44.0–47.0 µs) at m 72–96 (3 sizes); N 19360 × K 6144 in HIP 1.402–1.407 (44.1–46.2 µs) at m 72–96 (2 sizes); N 25256 × K 8192 in HIP 1.282–1.452 (61.4–62.6 µs) at m 6–32 (20 sizes), 1.075–1.307 (67.3–69.2 µs) at m 65–96 (15 sizes); the accuracy check stored with every size reads passed
- E27 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with each kernel as of this month, one run per stored copy; the ruler's settings are not stored with the values] texts not carried here, m: speedup (µs). k3584, 17 stored sizes, 4 below 1.05: 40: 1.04 (11.8); 48: 1.04 (12.1); 56: 1.201 (12.8); 80: 1.144 (15.5); 96: 1.031 (16.0); 112: 1.099 (17.1); 16384: 0.963 (576.0); k4224: 48: 1.047 (14.0); 16384: 0.957 (681.0); its second stored copy (10 sizes, m 35–110): 35: 1.047 (13.2); `kernel_8/` of `bf16_large_m_whole_k_tiles.md` at N 7168 × K 4224: 48: 1.039 (14.1). Per-shape texts of `kernel_5/`'s family: the four-wave text at N 7168 × K 3584: 2732: 1.356 (99.9); 9397: 1.141 (318.0); 16384: 0.995 (565.0); at N 7168 × K 4224: 2732: 1.342 (117.0); 9397: 1.125 (378.0); 16384: 0.972 (672.0); the text for m 80–336 at N 7168 × K 4224: 120: 1.105 (20.0); 160: 1.053 (22.7); 200: 1.173 (25.9). The band text with m a kernel argument at N 7168 × K 4224, carried by `bf16_large_m_whole_k_tiles.md` as `kernel_5/`: 300: 1.13 (32.5); 480: 1.028 (38.0); 600: 1.353 (44.7); the accuracy check stored with every size reads passed
