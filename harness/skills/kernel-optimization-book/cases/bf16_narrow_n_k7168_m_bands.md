---
title: "bf16 GEMM, N 64 / 144 / 384 / 512 / 1024 / 1280 × K 7168, m 1–16384 — which kernel is fastest in which m band at each N: K split 14 ways with a last split that waits (N 144), the whole K over a workgroup's waves (N 1024 to m 128), K split across XCDs with a fold that does not wait (N 512; N 64 from m 1024); 27 of 74 measured (N, m) less than 5% faster than the baseline"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-256", "M 257-16384"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, the best per (N, m) over every kernel, one run per kernel", value: "N 64: 0.994–1.124, 2 of 4 m less than 5% faster than the baseline; N 144: 0.986–1.895, 4 of 17; N 384: 0.918–1.154, 13 of 24; N 512: 1.046–1.076, 2 of 3; N 1024: 0.825–1.338, 5 of 11; N 1280: 0.917–1.591, 1 of 15", gpu: MI355X, workload: "K 7168, N 64–1280, 74 measured sizes on eight kernels, m 1–16384", date: "2026-12"}
---

# bf16 GEMM at K 7168 and narrow N: which kernel is fastest in which m band

FlyDSL kernels for `out = a @ b.T` at K 7168 and N 64, 144, 384, 512, 1024, 1280 ("m" is M). Each N has
one or two kernels; no two were measured at the same (N, m). N 384 at m 7–256 is the N 384 kernel of
[k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md), which describes it (and N 1280's rows, § Mechanism there).
Named here: the N 144 kernel (a kernel per m: to m 112 K split 14 ways (7 at m 112) on 16-column strips, operands
straight into registers, the last split waits and folds; LDS-ring tiles above); the N 1024 whole-K kernel (m 1–128: a
GEMV at m 1 and 2; above, the whole K over four waves on private LDS rings, 256 workgroups); the N 512 kernel (four
waves on private two-stage rings, K split 2 or 4 ways across XCDs, the last split to count in folds; no workgroup
waits); the N 64 kernel (the whole K over eight waves on private rings at m 256, 512; K split 8 ways across
workgroups and folded on a tagged counter at m 1024, 2048).

## Counter-signals

- **N 1024, m 16–128 (0.825–1.034): try K split across workgroups first.** The N 1024 whole-K kernel keeps the whole K in
  each of its 256 workgroups *(field, E1)*; at N 896 × K 7168 split-K kernels measured 7.03 µs at m 64 and
  8.20–9.08 at m 128 (`../gemm/small_m.md` §4–§5).
- **N 144, m 12, 16, 60, 64 (0.986–1.013): time both arms back to back first.** The kernel measured 4.40–5.33 µs there and
  the estimated baseline is 4.46–5.31, near a profiled timer's reading of an empty kernel; then try a fold spread
  over the splits in place of one split that reads 13 planes *(field, E1)*.
- **N 512 m 256, 512 and N 64 m 2048 (1.046–1.049): time them again first**; one run does not separate a gap that
  small from noise, and the book calls a gap under 2% a tie (CONTRIBUTING.md § Evidence). N 64 m 512 (0.994): the
  kernel's own fold rows, which it runs from m 1024 *(field, E1)*.
- **N 1024 m 256 (0.958), N 384 m 1024 (0.918), N 1280 m 9397 (0.917): no other kernel was measured there**; see the table
  *(field, E2)*. N 384 at m 42–224: [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md).
- **Per band, 27 of the 74 measured (N, m) are less than 5% faster than the baseline and 17 slower** *(field, E1,
  E2)*. Nothing was timed side by side; an estimated baseline = speedup × kernel time.

  | N; m | Best measured, m: speedup (µs) | What runs there (read from the source) | Try first (not timed) |
  |---|---|---|---|
  | 144; 12, 16 | the N 144 kernel: 12: 1.013 (4.4); 16: 1.001 (4.56) | its row for m 8–32 (§ Code 1): one 16-row tile on 9 strips of 16 columns; a workgroup's four waves take 128 of K each, every load issued before the first MFMA; K split 14 ways, 9 × 14 = 126 workgroups; split 13 polls the other 13 flags with no bound, then adds the 13 planes and its own in split order (§ Code 2) | the kernel measured 4.40–4.71 µs at every m from 8 to 32 while the estimated baseline is 4.46–4.95 µs at m 12–32 (8.41 at m 8, where the same row measured 1.895). The lowest time measured for a bf16 GEMM at K 7168 is 4.18 µs (N 32 in plain Triton, [bf16_glm52_narrow_n](bf16_glm52_narrow_n.md)), and both arms sit near a profiled timer's reading of an empty kernel (`../pitfalls/profiled_timer_floor.md`): time both back to back before changing the kernel |
  | 144; 24 | the N 144 kernel: 1.051 (4.71) | the same row on two 16-row tiles (rows past 24 load row 23 and are not stored): 18 × 14 = 252 workgroups | it measured 4.56 µs at m 32 on the same grid (1.081), and the estimated baseline is 4.95 µs at m 24 and 4.93 at m 32: the ratio moves with the kernel's time. Time it again first |
  | 144; 60, 64 | the N 144 kernel: 60: 0.986 (5.32); 64: 0.997 (5.33) | its row for m 40–64: two 32-row tiles (two 16-row MFMA tiles a wave), 252 workgroups, a `sched_barrier(0)` after the up-front loads; the same fold | it measured 5.18 µs at m 56 on the same row (1.162), and the estimated baseline falls from 6.02 µs at m 56 to 5.25 at m 60 and 5.31 at m 64. That fence made no difference at m 16–64 on this shape (`../gemm/schedule_and_locality.md` §3, E50 there). One split reads 13 planes here: a fold spreading the sum over the splits beat a single folding split by 6.7–10.4% at N 3648 × K 7168, split 4, m 40–48, 80–240 (`../gemm/wait_free_fold.md` § Counter-signals, E41 there) |
  | 384; 42–224 (12 m) | the m 7–256 kernel: 0.923–1.045 | the N 384 kernel of [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md), its row in § Counter-signals there | there, and its § N 384 |
  | 384; 1024 | the m 512–4096 kernel: 0.918 (17.3) | its row: four waves, 64×48 tiles, K split 2 ways, the XCDs split 4 ways along M; [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md) reads 16 M-tiles and 256 workgroups | the same kernel measured 11.1 µs at m 512 with K split 4 ways (1.079). The N 512 kernel measured 16.5 µs at N 512, m 1024 on the same split (1.076), but its asserts need a power-of-two count of column tiles (XCD boxes of power-of-two sides, 8 XCDs in all), which no tile of N 384 gives (24, 12, 6 or 3 tiles of 16–128 columns): a port re-derives its XCD map |
  | 512; 256 | the N 512 kernel: 1.048 (9.19) | 32×32 tiles, 8 × 16 of them, K split 2 ways, split s on four XCDs: 256 workgroups; four waves each walk every fourth 128-wide K tile of the split's 3584 (7 tiles) through a private two-stage ring, no barrier in the K loop; per wave, the second of the pair to exchange the tag word folds (§ Code 4) | time it again first. At this tile only two stages of BK 128 fit its LDS assert (4 waves × stages × 64 rows × BK × 2 B ≤ 160 KiB); BK 64 fits up to five (estimated), without the offset trick of this row, which asserts BK 128. BK and ring depth moved a narrow-N private-ring kernel by 2–10% either way (`../gemm/mainloop.md` §11) |
  | 512; 512 | the N 512 kernel: 1.046 (12.0) | 64×64 tiles, 8 × 8, K split 4 ways (split s on two XCDs), BK 64, 7 K tiles a wave; each wave counts in on its word by compare-and-swap, the fourth adds the four partials in split order | time it again first |
  | 64; 512 | the N 64 kernel: 0.994 (6.56) | 16×8 tiles, 32 × 8 = 256 workgroups of eight waves, each wave 896 of K through a private two-slot ring of BK 128 (7 tiles); wave 0 adds the eight partials in order; the MFMA's 16 columns repeat the tile's 8 (§ Code 5) | [bf16_k4096_splitk_hgemm](bf16_k4096_splitk_hgemm.md) § N 64–256 suggests BK 64 with 4 slots, as at m 256. This kernel's fold builder, which it runs from m 1024 (7.18 µs there, on twice the rows), accepts 32-row tiles with K split 16 ways at BK 64 at m 512: 16 tiles × 16 = 256 workgroups, 7 K tiles a split (estimated from its asserts) |
  | 64; 2048 | the N 64 kernel: 1.049 (10.2) | 64-row tiles over all 64 columns, four waves (2 × 2) on one four-stage ring, K split 8 ways (896 each), 32 × 8 = 256 workgroups; the split that counts in last on the tile's tagged counter loads all eight planes before the first add | time it again first. At K 4096 the private-ring row measured 0.958 at m 2048 ([bf16_k4096_splitk_hgemm](bf16_k4096_splitk_hgemm.md)) |
  | 1024; 16 | the N 1024 whole-K kernel: 1.034 (6.01) | two 8-row M-blocks × 8-column tiles, 2 × 128 = 256 workgroups; the whole K over four waves (1792 each) through private six-slot rings with no barrier in the K loop, workgroup p starting at K line p mod 28; the waves' partials added in wave order through LDS (§ Code 3) | the N 896 small-m kernel of [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md) (fp32 out: four workgroups split K per 16-column tile, folded on launch-tagged slots) measured 1.972 (5.74) at m 16 |
  | 1024; 32, 64, 128 | the N 1024 whole-K kernel: 32: 0.913 (7.42); 64: 0.902 (8.55); 128: 0.825 (11.8) | the same builder, 256 workgroups, no K split across workgroups: two 16-row M-blocks × 8 columns (m 32), four 16-row × 16 (m 64), four 32-row × 16 with a 4-slot ring and K starts 27 lines apart (m 128) | K split across workgroups first: at N 896 × K 7168 a whole-K kernel of this kind took 19–60% longer than split-K kernels at m 8–256 (`../gemm/small_m.md` §4, E173 there), and split-K kernels there took 7.03 µs at m 64 and 8.20–9.08 at m 128 (§4–§5, E174, E176 there) on 7/8 of N 1024's columns. At m 32, on a four-wave kernel that splits K inside the workgroup, four 8-row M-blocks of 16-column tiles measured 7.16 against 7.62 µs for this kernel's form (§3, E182 there; a small gain) |
  | 1024; 256 | the m 256–1024 kernel: 0.958 (12.7) | its row: 64×64 tiles, K split 4 ways, waves 2 × 4; the waves share one DMA-filled LDS ring and the last split to arrive folds the launch-tagged partials in split order (its docstring) | at N 896 × K 7168 split-K kernels took 11.53–11.69 µs at m 256 with K split 4 ways; split 8 and 64×32 or 128×64 tiles cost 24–50% there, and an arrival counter with the splits spread over the XCDs was 6.6% faster than with them on one (`../gemm/small_m.md` §4–§5, E172, E174, E176 there) |
  | 1280; 9397 | the N 1280 kernel: 0.917 (129.0) | its row for m 4097–12288: 192×256 tiles on 2 × 4 waves, BK 64, K not split, two LDS stages and a third for A; 49 × 5 = 245 workgroups | its m 16384 row (256×320 on 4 × 2 waves, 256 workgroups) measured 1.05 (206.0). The third A stage is the step `../gemm/mainloop.md` §2 measured at about 11% on this tile at this m (E10 there); next, the M ≥ 4096 row of `../gemm/INDEX.md` § By M: aiter's 8-wave two-stage half-tile ping-pong against a four-wave ring kernel on 256-row tiles in whole rounds |

- **The N 144 kernel's folds wait for other workgroups, with no bound** (m ≤ 112: the last split polls; m 893–16384:
  every split waits for all). The grid is asserted to fit 256 workgroups and taken to be resident at once; with
  part of it not resident a poll spins on (wait-free forms: `../gemm/wait_free_fold.md` § How to write it). The
  raised flag is one NaN bit pattern, the same every call, in a `torch.empty` workspace the folder clears ("Flags
  read before this call writes them", same section there).
- **The N 512 and N 64 kernels fold on tagged words in a `torch.empty` workspace**: right while no leftover
  word equals this launch's tag, (dispatch id · H1 + queue address · H2) cut to 59 bits in the N 512 kernel, dispatch
  id + queue address · H cut to 56 in the N 64 kernel (`../gemm/wait_free_fold.md` § Cost and risk).
- **Entries that read only the shape.** The N 144 kernel ignores `b`'s shape, `trans_b`, `bias` and `out_dtype`: a
  wrong input gives a wrong result without an error. The N 512 kernel checks contiguity and m a multiple of its tile
  rows; m other than 256, 512, 1024, 2048 raises, with no fallback.
- **The N 144 kernel at an m off its table** (§ Code 1): m ≤ 112 runs one tile of ⌈m / 16⌉ · 16 rows, K split 28
  ways (252 workgroups); above 112 (but 893, 2732, 9397, 16384) unsplit 64-row tiles, ⌈m / 64⌉ workgroups (2 at
  m 128, 64 at m 4096). No measured size runs either.
- **Not covered**: an m off the tables at N 64, 384, 1024 (sent to `torch.matmul`) and N 512 (raises), so N 64
  and N 512 below m 256; a bias; an fp32 `out`.

## Applies when

- **Op.** `a` (m, 7168) and `b` (N, 7168) bf16, row-major, contiguous, `b` not preshuffled; `out` (m, N) bf16; no
  bias. The N 64 kernel and the N 384 and N 1024 kernels send anything else to `torch.matmul`; the N
  1280 kernel asserts `trans_b`, no bias and K; the N 144 and N 512 kernels check little (§ Counter-signals).
- **Baseline.** aiter's tuned bf16 GEMM (`gemm_a16w16`, `b` as (n, k)), its own kernel by size; version not recorded.
- **Accuracy.** `bitwise`, SQNR ≥ 45 dB against `a @ b.T` in fp32; every fold adds in a fixed order; accuracy
  passed at each of the 74 sizes. One launch per call; FlyDSL 0.3.2 or later.

## Mechanism

| Kernel | Design at its N | Explained in |
|---|---|---|
| the N 144 kernel | a kernel per m from a table (§ Code 1); to m 112 split-K on register operands with one waiting folder, above it LDS-DMA rings with owners that fold | below; the n144 rows of § Mechanism of [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md) |
| the N 1024 whole-K kernel (m 1–128) | GEMV, then the whole K over four waves on private rings (§ Code 3) | § N 1024 and 2048 × K 7168 of [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md) |
| the N 512 kernel | private rings per wave, K split across XCDs, a fold that does not wait (§ Code 4) | below; `../gemm/mainloop.md` §11, `../gemm/wait_free_fold.md` |
| the N 64 kernel | private rings over eight waves, then split-K 8 on a tagged counter (§ Code 5) | § N 64–256 at m 256–4096 of [bf16_k4096_splitk_hgemm](bf16_k4096_splitk_hgemm.md), its last paragraph |
| N 384, m 7–256 | per-wave rings on narrow tiles, a tagged split grid at m 168–256 | the N 384 kernel of [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md), § N 384 there |
| N 384, m 512–4096 | four waves split each workgroup's K over one tile; K split 4, 2 or not across workgroups, launch-tagged partials folded in split order (its docstring and table) | this page only |
| N 1024, m 256–1024 | the waves share one DMA-filled ring; K split 4 ways; the last split folds launch-tagged partials in split order (its docstring) | this page only |
| N 1280 | waiting split-K folds to m 2732, tiles above | the n1280 rows of § Mechanism of [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md) |

**The N 144 kernel.** m ≤ 112 (`_build`): K loaded straight into registers (`ptr_load` of 8 bf16), every load
before the first MFMA; grid (tiles × 9, SK) remapped so each XCD gets a contiguous run of (split, tile); the last
split folds (§ Code 2). m 893–16384 (`_build_large`): BM-row tiles over all 144 columns, buffer→LDS DMA into an
XOR-swizzled ring of 3–4 stages, K split 8, 7, 4 or 2 ways (224, 245, 236, 256 workgroups); each fragment's owner
adds the planes in split order.

**The N 512 kernel** (§ Code 4). Workgroup `pid` is taken to run on XCD `pid & 7`; split s takes 8 / S XCDs,
tiles in boxes with m tiles / box × column tiles / box × S = 8 (asserted). Four waves on private two-stage rings,
no barrier in the K loop. Lane 0 of each wave counts in on its own 64-bit word: at S = 2 by exchanging the launch
tag in, at S = 4 by a compare-and-swap chain; the last adds in split order; the word goes back to a sentinel.

**Porting to another N or K** (read from the source; not timed). The N 144 kernel: `N_COLS`, `K_DIM`, 256 resident
workgroups and 8 XCDs are constants; NS divides N into 16-column strips (9 at N 144) and K / (4 · SK) sets each
wave's unrolled loads (4 MFMA steps at SK 14); the split grid must fit 256 workgroups, the LDS staging of the waves'
tiles 160 KiB and SK − 1 the 32 flag slots. The N 512 kernel: the column-tile count must be a power of two for its XCD
boxes, BN / 4 a power of two, K a multiple of S × 4 × BK and the four waves' rings within 160 KiB. The N 1024 whole-K kernel:
tiles of 4, 8 or 16 columns, K a multiple of 4 × 64, the grid N / TN × M-blocks chosen as 256 ("each M gets one
workgroup per CU"). The N 64 kernel: as on [bf16_k4096_splitk_hgemm](bf16_k4096_splitk_hgemm.md), K a multiple of
waves × BK or splits × BK and the rings within 160 KiB.

## Code

### 1. The rows per m, and what any other m builds (the N 144 kernel)

`_CONFIG` ((MW, KW, SK, NS, UNROLL) per m; m 8–96 differ only in MW, m 112 is `(2, 4, 7, 9, 8)`),
`_pick` for an m with no row, `_LARGE` ((BM, WM, WN, SK, NBUF)): 893 `(32, 2, 2, 8, 4)`, 2732
`(80, 5, 1, 7, 4)`, 9397 `(160, 2, 2, 4, 3)`, 16384 `(128, 4, 1, 2, 4)`.

```python
def _pick(m):
    cfg = _CONFIG.get(m)
    if cfg is not None:
        return cfg
    if m <= max(_CONFIG):
        return (_ceil_div(m, MFMA_M), 4, 28, 9, 2)
    return (4, 4, 1, 1, 4)
```

### 2. The last split waits for the others, with no bound (the N 144 kernel, m ≤ 112)

Splits 0 to SK − 2 store their planes and raise their flag; split SK − 1 polls (`_flags_pending`, a
`ballot` of the lanes whose flag is not `MAGIC`). Not this where part of the grid may not be resident: a split not
yet running never raises its flag, and the poll spins on.

```python
else:
    slot = (lane < fx.Int32(SK - 1)).select(lane, fx.Int32(SK - 2))
    if wid == fx.Int32(0):
        while _flags_pending(
            wbase, flag_off + slot * fx.Int32(8)
        ) != fx.Int64(0):
            _wait_all()
    gpu.barrier()
```

### 3. The rows of N 1024 × K 7168 at m 1–128 (the N 1024 whole-K kernel)

m 1 and 2 run the GEMV (`_GEMV_M`); the others `_build_skw`. TME = 8: an M-block takes 8 rows; ROT:
each workgroup's K walk starts ROT lines further on.

```python
# (W, TN, R, TM, TME, ROT) per M: each M gets one workgroup per CU, so every CU streams B.
_SKW_CONFIG = {
    # ...
    16: (4, 8, 6, 16, 8, 1),
    32: (4, 8, 6, 16, None, 1),
    64: (4, 16, 6, 16, None, 1),
    128: (4, 16, 4, 32, None, 27),
}
```

### 4. Private rings, K split across XCDs, and the two-split exchange (the N 512 kernel)

`_CONFIGS`; `_exchange` at S = 2 (`../gemm/wait_free_fold.md` § How to write it, step 5).

```python
# Per m bucket: (BM, BN, BK), XCD box of (m, n) tiles, K splits, A/B rebased to share the DMA offsets.
_CONFIGS = {
    256: (32, 32, 128, (4, 8), 2, True),
    512: (64, 64, 64, (4, 8), 4, False),
    1024: (64, 64, 64, (8, 4), 2, False),
    2048: (64, 64, 64, (8, 4), 1, False),
}
```

### 5. The rows of N 64 × K 7168 (the N 64 kernel)

Keyed by the exact (m, N, K); any other size runs `torch.matmul`.

```python
_CONFIGS = {
    (256, 64, 7168): ("gemm", (8, 8, 64, 8, 4, 5)),
    (512, 64, 7168): ("gemm", (16, 8, 128, 8, 2, 5)),
    (1024, 64, 7168): ("fold", (32, 128, 8, 4)),
    (2048, 64, 7168): ("fold", (64, 128, 8, 4)),
}
```

## Result

Speedups (aiter's time over the kernel's; one run per kernel, in separate runs; per size in E1, E2)
*(field, E1, E2)*, by the kernel holding the best value in each band of m:

| N; m (measured m) | Kernel with the best measured value | Its speedups |
|---|---|---|
| 64; 256–2048 (4) | the N 64 kernel | 0.994–1.124 |
| 144; 8–112 (13) | the N 144 kernel | 0.986–1.895 |
| 144; 893–16384 (4) | the N 144 kernel | 1.096–1.449 |
| 384; 7–256 (21) | the m 7–256 kernel | 0.923–1.154 |
| 384; 512–4096 (3) | the m 512–4096 kernel | 0.918–1.079 |
| 512; 256–1024 (3) | the N 512 kernel | 1.046–1.076 |
| 1024; 1–128 (8) | the N 1024 whole-K kernel | 0.825–1.338 |
| 1024; 256–1024 (3) | the m 256–1024 kernel | 0.958–1.1 |
| 1280; 8–16384 (15) | the N 1280 kernel | 0.917–1.591 |

Not timed: two kernels side by side, two rows at one m, the first call at a size (which compiles), a busy grid.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings and the baseline's version not recorded] baseline aiter's tuned bf16 GEMM; m: speedup (µs). N 144 × K 7168, the N 144 kernel (17 sizes, 2 below 1): 8: 1.895 (4.44); 12: 1.013 (4.4); 16: 1.001 (4.56); 24: 1.051 (4.71); 32: 1.081 (4.56); 40: 1.187 (5.13); 48: 1.177 (5.36); 56: 1.162 (5.18); 60: 0.986 (5.32); 64: 0.997 (5.33); 80: 1.715 (5.8); 96: 1.679 (5.94); 112: 1.538 (6.57); 893: 1.449 (10.5); 2732: 1.191 (16.7); 9397: 1.143 (34.9); 16384: 1.096 (53.1). N 1024 × K 7168, the N 1024 whole-K kernel (8 sizes, 3 below 1): 1: 1.338 (4.54); 2: 1.19 (5.02); 4: 1.14 (5.22); 8: 1.055 (5.72); 16: 1.034 (6.01); 32: 0.913 (7.42); 64: 0.902 (8.55); 128: 0.825 (11.8). N 512 × K 7168, the N 512 kernel (3 sizes): 256: 1.048 (9.19); 512: 1.046 (12.0); 1024: 1.076 (16.5). N 64 × K 7168, the N 64 kernel (4 sizes, 1 below 1): 256: 1.124 (5.17); 512: 0.994 (6.56); 1024: 1.08 (7.18); 2048: 1.049 (10.2). Accuracy passed at every size
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings and the baseline's version not recorded] baseline aiter's tuned bf16 GEMM; m: speedup (µs). N 384 × K 7168, the m 7–256 kernel (21 sizes, 8 below 1): 7: 1.056 (4.61); 14: 1.09 (4.7); 21: 1.107 (4.97); 28: 1.154 (4.95); 35: 1.143 (5.2); 42: 1.043 (5.84); 49: 1.017 (5.8); 56: 1.045 (5.86); 70: 1.044 (6.06); 84: 0.96 (6.82); 98: 1.064 (6.93); 112: 1.058 (7.02); 126: 1.071 (6.98); 140: 0.982 (7.48); 154: 0.952 (7.88); 168: 0.923 (8.34); 182: 0.987 (8.41); 196: 0.94 (8.44); 210: 0.946 (8.45); 224: 0.964 (8.48); 256: 1.078 (8.54). N 384 × K 7168, the m 512–4096 kernel (3 sizes, 1 below 1): 512: 1.079 (11.1); 1024: 0.918 (17.3); 4096: 1.057 (37.6). N 1024 × K 7168, the m 256–1024 kernel (3 sizes, 1 below 1): 256: 0.958 (12.7); 512: 1.075 (17.9); 1024: 1.1 (25.1). N 1280 × K 7168 (15 sizes, 1 below 1): 8: 1.591 (6.93); 16: 1.576 (7.47); 24: 1.411 (7.91); 32: 1.466 (8.02); 40: 1.297 (8.72); 48: 1.311 (8.9); 56: 1.578 (9.46); 64: 1.574 (9.57); 80: 1.426 (10.5); 96: 1.324 (11.5); 112: 1.127 (12.4); 893: 1.228 (25.8); 2732: 1.127 (54.7); 9397: 0.917 (129.0); 16384: 1.05 (206.0). Beside them: N 896 × K 7168 with fp32 out, the small-m kernel of k3_bf16_splitk_narrow_n, 16: 1.972 (5.74); N 32 × K 7168 in plain Triton, the lowest measured time of a bf16 GEMM at K 7168, 7: 2.009 (4.26) and 14: 2.022 (4.18). Over the eight kernels of this page: 74 measured sizes at 74 distinct (N, m), 27 less than 5% over the baseline and 17 below 1 at their best. Accuracy passed at every size
