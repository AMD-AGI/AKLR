---
title: "bf16 GEMM, N 3648 × K 7168 and N 3584 × K 7168 at m 1–16384, N 1536 × K 1536 at m 2–600 — one entry over tables of tile classes: a column strip per CU at m ≤ 32 (N 3648), K split 2–4 ways folded by the last split on a launch-tagged counter to m 960 (N 3584: from m 1 to 1152), four-wave tiles with m a kernel argument above; N 1536 × K 1536 on whole-K column bands"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-32", "M 33-960", "M 961-16384", "M 2-600 (N 1536 × K 1536)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run per delivery", value: "1.269–1.276 at m 1–4, 1.035–1.096 at m 5–12, 0.977–1.013 at m 13–16, 0.82–0.971 at m 17–30, 0.884, 0.934, 0.948 at m 50, 80, 120, 0.939–0.987 at m 165–190, 0.933–0.951 at m 260–285, 1.258–1.479 at m 325–430, 1.575–1.586 at m 450–460, 0.969–1.041 at m 3000–16384; kernel time 9.81–595 µs", gpu: MI355X, workload: "N 3648 × K 7168, the kernel that reads m at run time, m 1–16384 (49 sizes) and m 130–470 (64 sizes)", date: "2026-12"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with each kernel, one run per delivery", value: "the kernel of N 3584: 0.955–1.025 at m 1–32, 0.94–0.951 at m 35–64, 0.899, 0.951, 1.045 at m 80, 100, 120, 1.101–1.6 at m 240–3000, 0.988–1.027 at m 4000–4100; its variant with ten split-K classes: 1.122–1.586 at m 80–1030, 1.253–1.822 at m 260–480; kernel time 10.9–543 µs", gpu: MI355X, workload: "N 3584 × K 7168, m read at run time, m 1–16384 (59 sizes), m 1–8192 (18) and m 85–480 (136)", date: "2026-12"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with each kernel, one run per kernel", value: "column bands: 0.943–1.236 at m 2–600, and 0.932 at m 128, 1.061–1.233 at m 132–252; tiles with no K split: 1.039–1.122 at m 4–240; kernel time 4.26–9.01 µs", gpu: MI355X, workload: "N 1536 × K 1536, the band kernel at m 2–600 (12 sizes) and m 128–252 (30 sizes), a tile kernel at m 4–240 (7 sizes)", date: "2026-12"}
---

# bf16 GEMM at N 3648 and N 3584 × K 7168 and N 1536 × K 1536: one entry, tile classes by m

FlyDSL kernels for `out = a @ b.T` ("m" is M). All but `kernel_3.py` are one family: an entry looks (m, N, K) up in
tables and runs one module in one launch, outputs summed in a fixed order. Modules: a column strip per CU, a
split-K tile folded on a launch-tagged counter, a four-wave tile, a column band, a copy of aiter's FlyDSL HGEMM.

| File under `sources/bf16_n3648_k7168_tile_classes/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (4 files, entry `kernel.py`) | N 3648, m 1–16384 (49 sizes, and m 130–470 delivered again), m read at run time: strip to m 32, split-K tiles on the tagged counter to m 960, four-wave tiles above; each class compiled once | 2,300 |
| `kernel_2/` (3 files, entry `kernel.py`) | N 3648 and N 3584, m 4–64 (7 sizes), a kernel per m: 16-column tiles, K over four waves at m 4, 8; 64-column tiles, K split 4 with the counter fold from m 16 | 1,773 |
| `kernel_3.py` | N 3648, m 8–240 (15 sizes), a kernel per m: K over 2 or 4 workgroups on one LDS ring, folded by an exchange-arrival tree or by shares after a bounded wait, fp32 or 24-bit partials | 1,407 |
| `kernel_4/` (3 files, entry `kernel.py`) | N 1536 × K 1536, m 2–600 (12 sizes), m at run time: one column band of B per workgroup over all of K, eight band classes to m 1023 | 2,657 |
| `kernel_5/` (3 files, entry `kernel.py`) | N 1536 × K 1536, m 4–240 (7 sizes), a kernel per m: the split-K tile with one split, 16×16 to 48×32 tiles, no fold | 1,507 |
| `kernel_6/` (3 files, entry `kernel.py`) | N 3584, m 1–16384 (59 sizes), m at run time: no strip; split-K tiles from m 1 to 1152 on each class's largest-m grid; four-wave tiles above; two launches in four m ranges | 1,973 |
| `kernel_7/` (3 files, entry `kernel.py`) | N 3584, m 1–8192 (18 sizes) and m 85–480 (136): `kernel_6/` with ten split-K classes at m 65–384 for its three, the counter read before the main loop, planes stored with `sc1` | 1,985 |
| `kernel_8/` (3 files, entry `kernel.py`) | N 3648, m 4096–7688 (13 sizes), m at run time on the four-wave tile only: seven classes over m 4096–8191, K unsplit, one launch | 1,849 |

**Which to run.** N 3584: `kernel_2/` at m 4 and 8 (9.73 and 9.98 µs against `kernel_6/`'s 11.0 and 11.0),
`kernel_7/` at m 65–384 (15.7 and 18.0 µs at m 80 and 120 against 19.6 and 19.3) *(field, E2)*, either elsewhere.
N 3648 at m 4096–8191: `kernel_1/`, whose tile is `kernel_8/`'s but at m 6144–6240 (228 µs against 239 at m 6144)
*(field, E1, E3)*.

## Applies when

- **Op.** `a` (m, k), `b` (n, k) bf16, row-major, contiguous, `b` not preshuffled; `out` (m, n) bf16; no bias
  (else a raise or `torch.matmul`, by entry). Any m 1–16384 at K 7168; N 1536 × K 1536 to m 1023 on the bands.
- **Baseline.** aiter's tuned bf16 GEMM (`gemm_a16w16`), which picks its kernel by size; not read.
- **Accuracy.** `bitwise`; SQNR ≥ 45 dB against fp32 `a @ b.T`. Partials added in wave order inside a workgroup and
  split order across, whoever folds. Passed at all 242 sizes and N 3584's 254. FlyDSL 0.3.2+.

## Counter-signals

Of 193 stored sizes at N 3648, 68 are under 1 and 102 under 1.05; of 49 at N 1536 × K 1536, 7 and 14 *(field,
E1)*; of 254 at N 3584, 37 and 86 *(field, E2)*. By design:

- **N 3648, m 17–30: the 32-row strip, 0.971 at m 17 falling to 0.82 at m 30 (all 14 under 1).** The 16-row strip
  reads 1.269–1.276 at m 1–4, 1.047 and 1.035 at m 11, 12 and 0.977–1.013 at m 13–16. The m 1–8192 entry stops the strip at m 16 and runs
  split-K tiles above: 1.021 and 1.013 at m 22 and 30 (separate runs).
- **N 3648, m 165–190 (0.939–0.987) and 260–285 (0.933–0.951): the first sizes of a split-K class** (from m 161
  and 257). Time steps from 22.2 µs at m 155 to 26.6 at 165 and from 28.0 at 255 to 34.1 at 260, then moves by at
  most 2.7 µs across a class: a class's tile is sized for its largest m (at m 165 two 128-row tiles compute 256
  rows).
- **N 3648, m 48–120: 0.884–1.031 over 18 sizes in every kernel, 15 under 1, no cause named** (per kernel in
  § Result and E3). Four texts store 15.4–16.5 µs at m 80 and 17.7–19.1 at m 120; the baseline (estimated here and
  below as speedup × kernel time) 15.4–15.6 and 18.1–18.2 *(field, E3)*. At N 3584 three texts store 1.078–1.203 at
  m 70–128.
- **N 3648, m 3000 and up:** 0.969–1.041 over ten sizes of `kernel_1/`, seven under 1 (m 4096–7688 below).
- **N 1536 × K 1536, m ≤ 100:** 0.943–1.011 on the band kernel at m 8–100 (1.065 at m 2), 1.039–1.047 at m 4–32 on the tile kernel (1.043 at
  m 120), at 4.26–4.43 µs to m 32: near a profiled clock's empty-kernel reading
  ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)); the ruler is not stored.
- **N 3584, `kernel_6/`: 47 of 59 under 1.05, 22 under 1** *(field, E2)*: all 40 at m 1–100 (0.899–1.025), 1.045
  at m 120, 0.988–1.027 at m 4000–4100, 1.026, 1.009 and 1.018 at m 8000, 8192, 8300. From m 1 it runs split 4 on 64-column tiles (10.9–11.2
  µs at m 1–12, against the N 3648 strip's 9.81–10.8). One 128-row class serves m 65–128: 14.8 µs at m 64, then
  19.6, 19.7, 19.3 at m 80, 100, 120 (0.899, 0.951, 1.045). No cause named for the six large sizes. What to try
  (nothing timed beside `kernel_6/`; one run per kernel *(field, E2)*):
  - m 65–128: `kernel_7/`'s 96×64 (K tile 128, 3 stages), 112×64 on 1×4 waves and 128×64 (K tile 64, 4 stages):
    15.7 and 18.0 µs at m 80, 120 (1.123, 1.122), 16.3–19.0 at m 85–128; the per-shape m 80–336 entry (K tile
    64): 16.3, 17.9, 18.6 µs at m 80, 100, 120 (1.088, 1.035, 1.083).
  - m 1–12: `strip.py` under a (3584, 7168) row of `kernel_1/`'s `_SK_CLASSES`: 14 columns a strip (`SW`).
  - m 4–64: `kernel_2/` as is: 9.73, 9.98 µs at m 4, 8 (1.116, 1.153; 14-column tiles, 256 workgroups),
    11.0–14.5 µs at m 16–64 against 11.3–14.8 (0.977–1.043).
  - m 7–98: `kernel_4.py` of [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md), the lowest stored time at seven
    of the eight sizes it shares (m 14: 11.2 µs against 11.1): 10.0 µs at m 7, 11.1–13.5 at m 14–56 (`kernel_6/` 11.1, 11.1–14.5); 1.05–1.203 at m 7,
    21, 28, 70, 98, 1.013–1.046 at m 14, 35–56, 84. Its folds poll with a bound and store NaN past it; an unlisted
    m builds on the next listed row, untimed.
  - No delivered text stores 1.05 at m 1–3, 5, 6, 9–20, 22–27, 29–64, 84–96, 100, 4000–4100, 8000–8300 (others within 1.1 µs
    of `kernel_6/`, the per-shape entry 1.8 µs under at m 100; `kernel_7/` 0 and 1 µs under at m 4100, 8192).
- **N 3584, `kernel_7/`: under 1.05 at 13 of 18 (m 1–8192, 7 under 1) and 13 of 136 (m 85–480, 7 under 1)**
  *(field, E2, E4)*. At m 1–56, 4100 (256×256, 238 workgroups for 256 CUs), 8192 (256×224, 512: two whole rounds)
  its rows are `kernel_6/`'s (times within 0.5 µs, 0 and 1 at large m). The others end two classes of 224
  workgroups: m 85–96 (0.964–0.997; 96×64) and m 180–192 (0.995–1.017; 96×128, eight waves), where the kernel does
  not step (17.2 µs at m 104; 21.9, 22.3 at m 164, 176) but the estimated baseline drops: 15.8–16.6 µs against 18.7
  at m 104, 22.8–23.0 against 30.3 at m 176 and 27.8 at m 195.
- **N 3648, m 4096–7688: `kernel_8/` under 1.05 at 11 of 13, 8 under 1; the second text at 10 and 8**
  *(field, E3)*: 0.925–1.071 at twelve of thirteen sizes each, 1.227 and 1.224 at m 6240. Four-wave tiles, K
  unsplit: 256×256 at m 4096 (240 workgroups), 320×224 at m 4624–4712 (255), 320×256 at m 5120 (240), 288×160 at
  m 6144–6240 (506, a second round of 250), 256×224 at m 7672, 7680 (510), 352×160 at m 7688 (506). Estimated, the kernel
  takes 35.6–37.3 ns a row (38.5–38.9 at m 6144–6240), the baseline 141 µs at m 4096, 166–167 at m 4624–4704, 175
  at 4712, 225 and 226 at 6144 and 6232, 294 at 6240: at m 4712 and 6240 the ratio rose with the baseline. The last column
  block is part dead (64 of 256 or 224 columns live, 128 of 160).
- **N 3648 texts not carried** *(field, E3)*: the m 1–8192 entry under 1.05 at m 14 (strip), 22, 30 (32×64, 228
  workgroups), 50, 80, 120 (228) and 8192 (256×256, 480); the m 80–336 entry at m 80, 100, 120 (96-, then 128-row
  tiles; at N 3584 it stores 1.035 at m 100); the m 320–16384 entry 1.024 at m 16384 (576 µs; 256×320, 768
  workgroups, one launch) where `kernel_1/` stores 0.979 at 595 µs in two. What to try (none timed side by side)
  *(field, E2, E3)*:
  - m 6144–6240: `kernel_1/`'s m 5377–6656 class, 256×192 with K walks from two points and no dead column block
    (456 workgroups at m 6144): 228 µs against 239 and 237.
  - m 4096–5120, 7672–7688: no text has another class. The K rotation is unsettled: 149 against 152 µs at m 4096,
    167–168 against 170–171 (C store policy differs too), but 183 against 180 at m 5120; on a four-wave bf16 kernel
    at N 3072 × K 1024 leaving it out cost 1.176, 1.134, 1.056× at m 512, 1024, 2048 (`../gemm/mainloop.md`, E51).
  - m 100: N 3584's `kernel_7/` 112×64 class (17.2 µs at m 104, 1.087) for the per-shape 128×64. No N 3648 text has
    a 112×64 tile; none stores 1.05 at m 14–120 (`kernel_3.py` 1.036 at m 16).
- **Ring barriers wait `vmcnt` only** (split-K and `strip.py` K loops, and `strip.py`'s partial stores), refilling
  the slot read one stage earlier, as in [bf16_ring_refill_barrier](bf16_ring_refill_barrier.md), whose such build
  was wrong beside a second process. ISA not checked, no such run recorded.
- **Two launches at the largest m:** `kernel_1/` at m 8705–10816 and above 13056 (§ Code 3): 0.993, 0.979 at m 16000, 16384;
  `kernel_6/` in four ranges: 1.018 at m 8300, 1.11 and 1.078 at m 16000, 16384.
- **Unlisted m gets `_default_cfg`, untimed** (a 64-column tile of 16–128 rows on 1×2 waves, K split 4 to m 128,
  unsplit from m 257): in `kernel_2/`, `kernel_5/`, the m 80–336 entry, `kernel_8/` outside m 4096–8191
  (`_RT_RANGE`), `kernel_6/`/`kernel_7/` above m 16384 (`_n3584_index` returns `None`). The m 320–16384 entry and
  `kernel_3.py` send it to `torch.matmul`.
- **Scratch is `torch.empty` per call:** a stale counter word is reset by compare-and-swap; one whose upper 56
  bits equal this launch's 55-bit tag would be counted on; untested (`../gemm/wait_free_fold.md` § Counter-signals).
- **`kernel_3.py`'s share fold waits up to 2000 ticks**; how often was not counted. Timed on its card beside the
  tree at m 24–240, against an earlier baseline (`../gemm/wait_free_fold.md` § Counter-signals, E41, E22 there).
- **Carried and not reached:** `hgemm.py` (every folder but `kernel_4/`) serves m 893 at N 7168 × K 1536; no N 1536
  size runs the `tiled.py` of `kernel_4/` or `kernel_5/`; in `kernel_6/`/`kernel_7/` no m picks `_N3584_LO`'s last
  row `(4095, "j", 0)` (`_n3584_index` reads it to m 3584; m 3585–4095 take `_N3584`'s 224×256, then 256×224).
- **Not covered:** a bias, an fp32 `out`, an untransposed `b`; N 1536 × K 1536 above m 600.

## Mechanism

**The entry**: a row per (m, N, K) built for the exact m ("raced offline"; `kernel_2/`, `kernel_5/`, the m 80–336
and 320–16384 entries), or classes with m a kernel argument (`kernel_8/` on the four-wave tile; `kernel_1/` at
every m, § Code 1), each compiled once for its largest m with arguments preloaded (`../gemm/small_m.md` §6):

| m | Module | Tile, waves, ring | K across workgroups |
|---|---|---|---|
| 1–16, 17–32 | `strip.py` | 256 workgroups of 14 or 15 columns; 16 or 32 rows; 4 waves split each K tile of 256 or 128; 8 or 9 stages | none |
| 33–64 | split-K tile | 64×64, 1×2 waves, K tile 128, 3 stages, B `sc0 nt` | 4 |
| 65–160 | split-K tile | 96, 128 or 160 rows × 64, 2×2 waves, 4 stages, B `sc0 nt` | 4 |
| 161–256 | split-K tile | 128×96, 2×2 waves, 3 stages | 3 |
| 257–480, 481–960 | split-K tile | 160×192, 2×4 waves, 3 stages | 4, then 2 |
| 961–1536 | `tiled.py` | 192×192, then 192×256, B through a three-stage ring | 2 |
| 1537–4095 | `tiled.py` | 128–320 rows × 160 or 192, seven classes | none |
| 4096–16384 | `tiled.py` | 256–384 rows × 160–256, twelve ranges of m | none |

**The split-K tile** (§ Code 2, 3). `buffer_load … lds` DMA into XOR-swizzled rings, `mfma_f32_16x16x32_bf16`
(`../gemm/datapath.md` §2, §5); a (tile, split) grid remapped "so the splits of one tile start together on one XCD
and reach the fold at about the same time" (`../gemm/schedule_and_locality.md` §2). Each split stores its fp32
plane `sc0 sc1`; thread 0 resets a stale 64-bit tile counter by compare-and-swap and adds 1; the split that reads
`SPLIT − 1` adds the planes in split order, rounds once, stores C through LDS; no workgroup waits
(`../gemm/wait_free_fold.md` § How to write it, § Cost and risk). With m at run time the grid is ⌈m / `BM`⌉ row
blocks × column blocks; rows past m load row 0 and are not stored.

**The strip** (`strip.py`): one workgroup a CU, N / 256 columns each over all of K, four waves a quarter of every K
tile, partials added in wave order: [bf16_small_m_column_strip](bf16_small_m_column_strip.md) with m a kernel
argument; `kernel_2/` runs it at m 4, 8 on 16 live columns (228 workgroups; § Code 4).

**The four-wave tile** (`tiled.py`): a wave owns a quarter of `BM × BN` in 16×16 fp32 fragments (past 64, "in arch
VGPRs through inline-asm MFMAs"), a two-stage LDS ring, one barrier per 64-wide K step (`../gemm/mainloop.md` §3).
Options: `A3`/`B3` three-stage rings, `KROT` K-walk start points by XCD, XCD-major groups, `EARLY`/`EPF` epilogue
under the last half K step, a persistent grid (`../gemm/grid_pricing.md` §10), a two-way K split, which in
`kernel_1/` (m 961–1536) polls a ready word with no bound: "its peer is already running and waits on nothing".

**Other N 3648 texts.** `kernel_8/`: m at run time only on the four-wave tile at m 4096–8191 (`kernel_1/` has the
same configuration at m 4096, 4353–5120, 6657–8191), one split, no strip, no `_RT_CHUNK`; its second text drops
`KROT` to m 5120. The m 1–8192 text is `kernel_1/` with the counter read early, the strip to m 16 only, and its own
split-K table (32×64 on 1×4 waves, 12 stages at m 17–32; 64×192 to 128×192 split 4 at m 161–384). The m 80–336
and 320–16384 texts have `kernel_2/`'s `tiled.py` (m a build constant, no three-stage ring, rotation or early
epilogue).

**`kernel_3.py`** (§ Code 5). From m 16, K over 2 or 4 workgroups sharing one ring, and an **exchange-arrival
tree** (m 16–32 fp32, m 56, 64 24-bit: the wave reading the tag back arrived second and climbs; the second at the
root adds the planes in a fixed tree) or a **share fold** (m 40, 48 fp32; m 80–240 24-bit: tagged arrival bits, a
wait up to 2000 ticks, a timed-out split handing its share to the one completing the mask).

**N 3584 × K 7168.** `kernel_6/` against `kernel_1/`: split 4 on 56 tiles of 64 columns from m 1 (16-, 32-, 64-,
128-row classes), split-K to m 1152 (split 3 at m 257–480, 2 from 513), a split-K class launching its largest m's
grid (`GRID`); `tiled.py` without ready word, A and B both three deep at m 1153–2560; two launches at m 6337–6464,
8193–8704, 12289–13312, 13825–16384. `kernel_7/` differs in the split-K tile only (ten classes at m 65–384,
224–256 workgroups; counter read early; planes `sc1` alone). `kernel_1/` has no N 3584 class (default split-K but
at m 7680, 8192, 10240, 16384); `kernel_3.py` sends it to `torch.matmul`.

**N 1536 × K 1536.** `kernel_4/` runs `band.py` to m 1023 (§ Code 6): a workgroup streams one band of B over all of
K for its rows, 192 workgroups (240 at m 513–640); bands 8 columns to m 64, then 16, 32, 64 with 2, 4, 8 or 10
workgroups of one XCD splitting a band's rows: the band kernel of [k3_bf16_band_stream](k3_bf16_band_stream.md).
`kernel_5/`: one split, 16×16 tiles on one wave to m 32, 32×16 at 64, 32×32 at 120, 48×32 at 240, K tile 128.

**Porting to another N, K** (read from the sources; not timed): a split-K row needs `BM`, `BN` multiples of 16 ×
the waves, K / K tile / split ≥ the ring depth, `(STAGES − 2)` stages of DMAs under 63 (`_fits`); every class bound,
tile and option is a table entry to re-derive, with no timing of the alternatives recorded.
- **Moving to another N.** N is a table key with K: `_RT_CLASSES`, `_SK_CLASSES`, `_RT_RANGE`, `_RT_CHUNK` in `run`
  of `kernel_1/kernel.py`, (m, N, K) rows in every entry, `_BAND_CLASSES` in `kernel_4/`; `kernel_3.py`'s
  `_launcher` takes its table only on `n == 3648 and k == 7168`. A miss gets `_default_cfg` (the first of its BN
  list that divides N) or, in `kernel_3.py`, `torch.matmul`.
- **Strip** (`strip.py`, `_build`): a grid of `_CUS = 256`; strip t starts at `t * SW + min(t, WIDE)`, `SW = n //
  256`, the first `WIDE = n % 256` one column wider, under `assert SW + (WIDE > 0) <= TILE_N and SW >= 1` (16).
- **Split-K tile** (`_build` of each `kernel.py`): `assert N_BLOCKS * BN == n`; the 192-wide classes cover N 3648
  "exactly (19 blocks, no dead last block)". Only `kernel_2/` takes a tail (`NPAD`: dead B rows read row 0, dead
  columns not stored; `n % 8 == 0`); its `_build_kw` puts `NL` live columns in a 16-wide tile, `⌈n / NL⌉`
  workgroups. **Four-wave tile** (`tiled.py`, `_build`): `N_BLOCKS = ⌈n / BN⌉`, B rows past n read zero, C columns
  past n dropped (`N_TAIL`); in `kernel_1/`, `kernel_4/`, `kernel_8/` column groups (no `ROW_GROUPS`) assert
  `N_BLOCKS % GROUP_N == 0`. `kernel_3.py`'s `_sk_build_skw`, `_sk_build_sk`: `n % TN == 0` asserted, `n // TN`
  column tiles. **Band** (`band.py`, `_kernels`): `n // bnr * ms` workgroups, `n % bnr == 0`, `bnr` the stored
  width of a `bn`-wide tile, a multiple of 8 · ms when `ms > 1`.

## Code

Port from `sources/bf16_n3648_k7168_tile_classes/`.

### 1. The classes below m 4096, m read at run time (N 3648 × K 7168)

`kernel_1/kernel.py`, `_SK_CLASSES` (line 160): (largest m, (module, configuration)); split-K is (`BM`, `BN`, `WM`,
`WN`, stages, split, B cache policy, K tile).

```python
        (256, ("splitk", (128, 96, 2, 2, 3, 3, "sc0", 64))),
```

### 2. The fold: a tagged counter reset by compare-and-swap, counted by one atomic add (split-K tile)

`kernel_1/kernel.py` from line 525 (reset at line 545). Not a split that polls for the others.
`../gemm/wait_free_fold.md` § How to write it; `../flydsl/gemm.md` § wait_free_fold How to write it.

```python
            expect = std_arith.SelectOp(stale, cur, _i64c(-1)).result
```

### 3. The grid from m at launch, and the two calls at the largest m (N 3648 × K 7168)

`kernel_1/kernel.py`: the split-K launch (line 619); `_RT_CHUNK` (line 189, read in `run` at line 697): "a launch
whose last round would hold few tiles is slower than the whole rounds plus a small-m launch for the rest".

```python
            grid = ((fx.Int32(M) + fx.Int32(BM - 1)) // fx.Int32(BM) * fx.Int32(N_BLOCKS), SPLIT, 1)
```

### 4. Per-shape rows at m ≤ 64, and the narrow tiles of m 4 and 8 (N 3648 × K 7168)

`kernel_2/kernel.py`: `_small_m_cfg` (line 63) and `_KWAVES` (line 99, live columns, K tile, stages).

```python
    (4, 3648, 7168): (16, 256, 9),
```

### 5. Exchange arrival: the second wave at a node climbs, the second at the root folds (m 16–32, 56, 64)

`kernel_3.py`: `arrive` (line 1059) swaps the tag into the node word; `climb` (line 1266).

```python
                # Exchange arrival at this level's node; the wave second at the root sums every plane.
```

### 6. The band classes by m (N 1536 × K 1536)

`kernel_4/kernel.py`, the (1536, 1536) rows (line 221): largest m, then row tile, band width, K tile, waves, A and
B stages, workgroups per band, wave grid, A DMAs first, real band width, B non-temporal, K start offset, DMA priority.

```python
        (512, (64, 64, 128, 8, 3, 3, 8, (1, 2, 4), 1, 0, 0, 1, 2)),
```

## Result

Speedup over aiter's tuned bf16 GEMM, one run per kernel, ruler settings not stored *(field, E1, E2)*; a range is over the stored sizes of the row. N 3648,
`kernel_1/` (49 sizes) and its second delivery (m 130–470, 64 sizes):

| m | Class | Stored speedup | Kernel, µs |
|---|---|---|---|
| 1–4; 5–12; 13–16 | strip, 16 rows | 1.269–1.276; 1.035–1.096; 0.977–1.013 | 9.81–11.5 |
| 17–30 (14 sizes) | strip, 32 rows | 0.82–0.971 | 12.0–14.6 |
| 50; 80; 120 | split 4 on 64-column tiles | 0.884; 0.934; 0.948 | 14.5; 16.5; 19.1 |
| 130–155 (6) | split 4, 160×64 | 1.085–1.116 | 21.3–22.2 |
| 165–190 (6); 195–255 (12) | split 3, 128×96 | 0.939–0.987; 1.032–1.096 | 26.5–28.0 |
| 260–285 (6); 290–315 (6) | split 4, 160×192 | 0.933–0.951; 1.043–1.061 | 34.1–35.8 |
| 325–430 (21); 435–445; 450–460; 465–475 | split 4, 160×192 | 1.258–1.479; 1.036–1.046; 1.575–1.586; 1.11–1.115 | 35.2–36.8 |
| 1030; 1536 | four-wave tile, split 2 | 1.134; 1.24 | 58.5; 71.8 |
| 2000; 2100 | four-wave tile, 192×160 | 1.183; 1.206 | 87.9; 88.1 |
| 3000; 4000 | four-wave tile, 256×192; 320×192 | 0.969; 0.986 | 118; 147 |
| 4100; 6144; 8000; 8192; 8300 | four-wave tile | 1.041; 0.99; 1.0; 0.976; 1.025 | 149–302 |
| 12288; 16000; 16384 | 256×256; two calls at 16000 and 16384 | 0.972; 0.993; 0.979 | 439; 579; 595 |

Other kernels (E3 has the N 3648 texts not listed here, E2 and E4 every N 3584 size):

| Kernel | m | Stored speedup | Kernel, µs |
|---|---|---|---|
| `kernel_2/` | 4; 8; 16; 24; 32; 48; 64 | 1.294; 1.083; 1.006; 1.016; 1.016; 0.958; 0.946 | 9.82–14.4 |
| `kernel_3.py` | 8; 16; 24; 32; 40; 48 | 1.086; 1.036; 1.02; 1.021; 0.968; 0.976 | 10.1–12.9 |
| | 56; 64; 80; 96; 112; 120 | 0.931; 0.965; 0.999; 1.031; 1.023; 1.023 | 14.1–17.7 |
| | 160; 200; 240 | 1.162; 1.153; 1.164 | 21.1–25.7 |
| `kernel_4/`, bands | 2; 8; 16; 20; 30; 40; 60; 100 | 1.065; 1.011; 0.996; 0.99; 0.998; 1.007; 0.943; 0.986 | 4.26–5.5 |
| | 160; 240; 480; 600 | 1.2; 1.069; 0.992; 1.236 | 5.66–9.01 |
| its second delivery | 128; 132–192 (15); 196–252 (14) | 0.932; 1.183–1.233; 1.061–1.139 | 5.52–6.7 |
| `kernel_5/`, no K split | 4; 8; 16; 32; 64; 120; 240 | 1.039; 1.042; 1.047; 1.046; 1.122; 1.043; 1.114 | 4.37–6.23 |

Not timed: any two kernels side by side, a class against its neighbour at one m, a first call, a busy grid.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 12 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] baseline aiter's tuned bf16 GEMM; N 3648 × K 7168: 193 stored sizes over 9 kernels, 68 below 1 and 102 below 1.05; N 1536 × K 1536: 49 stored sizes over 3 kernels, 7 below 1 and 14 below 1.05; per kernel and m as in § Result; the accuracy check stored with every size reads passed (bf16 GEMM, N 3648 × K 7168 at m 1–16384, N 1536 × K 1536 at m 2–600)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 9 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] baseline aiter's tuned bf16 GEMM; N 3584 × K 7168: 254 stored sizes over 9 kernels, 37 below 1 and 86 below 1.05; m: speedup (µs). `kernel_6/` (59 sizes, 22 below 1 and 47 below 1.05): 1: 0.955 (11.0); 2: 0.959 (10.9); 3: 0.957 (11.0); 4: 0.963 (11.0); 5: 1.025 (11.0); 6: 1.025 (11.0); 7: 1.005 (11.1); 8: 1.022 (11.0); 9: 1.013 (11.1); 10: 1.023 (11.1); 11: 1.018 (11.1); 12: 0.976 (11.2); 13: 1.022 (11.1); 14: 1.022 (11.1); 15: 1.018 (11.3); 16: 1.016 (11.3); 17: 0.997 (11.7); 18: 0.995 (11.7); 19: 1.0 (11.7); 20: 1.011 (11.7); 21: 1.002 (11.7); 22: 0.996 (11.8); 23: 1.0 (11.8); 24: 0.988 (11.8); 25: 1.002 (11.9); 26: 1.0 (11.9); 27: 1.0 (12.0); 28: 0.994 (12.0); 29: 0.994 (12.0); 30: 0.999 (12.1); 32: 1.004 (12.1); 35: 0.951 (13.2); 42: 0.943 (13.6); 48: 0.942 (14.0); 49: 0.943 (14.0); 50: 0.94 (14.1); 56: 0.949 (14.5); 64: 0.948 (14.8); 80: 0.899 (19.6); 100: 0.951 (19.7); 120: 1.045 (19.3); 240: 1.101 (26.2); 475: 1.501 (33.8); 1030: 1.6 (58.5); 1536: 1.354 (72.8); 2000: 1.15 (84.9); 2100: 1.423 (92.1); 3000: 1.202 (111.0); 4000: 1.027 (140.0); 4096: 1.011 (144.0); 4100: 0.988 (150.0); 6144: 1.275 (201.0); 7672: 1.076 (268.0); 8000: 1.026 (274.0); 8192: 1.009 (282.0); 8300: 1.018 (290.0); 12288: 1.086 (399.0); 16000: 1.11 (534.0); 16384: 1.078 (543.0). `kernel_7/`, which differs from it in the split-K tile, its delivery for m 1–8192 (18 sizes, 7 below 1 and 13 below 1.05): 1: 0.965 (10.9); 2: 0.967 (10.9); 3: 0.962 (11.0); 4: 0.966 (11.0); 6: 1.018 (11.0); 8: 1.017 (11.1); 12: 0.985 (11.1); 20: 1.014 (11.6); 28: 1.009 (11.8); 42: 0.973 (13.2); 56: 1.007 (14.0); 80: 1.123 (15.7); 120: 1.122 (18.0); 240: 1.171 (24.4); 475: 1.489 (34.3); 1030: 1.586 (58.8); 4100: 0.989 (150.0); 8192: 1.008 (281.0); its delivery for m 85–480 at m 85–128 (17 of 136 sizes): 85: 0.964 (16.4); 88: 0.981 (16.3); 90: 0.994 (16.4); 92: 0.993 (16.4); 95: 0.991 (16.5); 96: 0.997 (16.6); 104: 1.087 (17.2); 105: 1.09 (17.1); 108: 1.1 (17.3); 110: 1.099 (17.4); 112: 1.103 (17.5); 115: 1.078 (18.1); 116: 1.082 (18.2); 124: 1.09 (18.6); 125: 1.096 (18.6); 126: 1.091 (18.9); 128: 1.092 (19.0). The text of `kernel_2/` (7 sizes): 4: 1.116 (9.73); 8: 1.153 (9.98); 16: 1.043 (11.0); 24: 1.01 (11.7); 32: 1.011 (12.0); 48: 1.007 (13.3); 64: 0.977 (14.5). The per-shape entry for m 80–336: 80: 1.088 (16.3); 100: 1.035 (17.9); 120: 1.083 (18.6). The single file for m 7–98 (11 sizes): 7: 1.122 (10.0); 14: 1.021 (11.2); 21: 1.059 (11.1); 28: 1.05 (11.4); 35: 1.046 (12.1); 42: 1.029 (12.5); 49: 1.013 (13.0); 56: 1.013 (13.5); 70: 1.203 (14.4); 84: 1.029 (15.4); 98: 1.138 (16.2). The four-wave entry for m 4096–7688: 4096: 1.002 (143.0). The accuracy check stored with every size reads passed (bf16 GEMM, N 3584 × K 7168 at m 1–16384)
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 7 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] baseline aiter's tuned bf16 GEMM; N 3648 × K 7168, m: speedup (µs). `kernel_8/` (13 sizes, 8 below 1 and 11 below 1.05): 4096: 0.946 (149.0); 4624: 0.995 (168.0); 4632: 0.99 (168.0); 4696: 0.995 (167.0); 4704: 0.994 (168.0); 4712: 1.044 (168.0); 5120: 0.976 (183.0); 6144: 0.94 (239.0); 6232: 0.943 (240.0); 6240: 1.227 (240.0); 7672: 1.054 (277.0); 7680: 1.041 (278.0); 7688: 1.003 (287.0). The second text for m 4096–7688 (13 sizes, 8 below 1 and 10 below 1.05): 4096: 0.925 (152.0); 4624: 0.958 (170.0); 4632: 0.96 (170.0); 4696: 0.958 (171.0); 4704: 0.961 (171.0); 4712: 1.014 (171.0); 5120: 0.977 (180.0); 6144: 0.948 (237.0); 6232: 0.945 (238.0); 6240: 1.224 (238.0); 7672: 1.071 (274.0); 7680: 1.064 (274.0); 7688: 1.03 (281.0). The text for m 1–8192 (18 sizes, 4 below 1 and 7 below 1.05): 1: 1.276 (9.65); 2: 1.276 (9.7); 3: 1.278 (9.73); 4: 1.279 (9.76); 6: 1.103 (9.9); 8: 1.094 (10.1); 10: 1.082 (10.3); 14: 1.01 (11.1); 22: 1.021 (11.6); 30: 1.013 (11.9); 50: 0.949 (13.5); 80: 0.975 (16.0); 120: 0.976 (18.5); 240: 1.1 (26.9); 475: 1.11 (36.8); 1030: 1.142 (58.0); 4100: 1.063 (153.0); 8192: 0.972 (302.0). The per-shape text for m 80–336 (7 sizes, 3 below 1 and 3 below 1.05): 80: 0.949 (16.3); 100: 0.918 (18.4); 120: 0.961 (18.9); 160: 1.102 (22.3); 200: 1.12 (25.2); 240: 1.094 (27.6); 336: 1.335 (34.0). The per-shape text for m 320–16384 (7 sizes, 0 below 1 and 1 below 1.05): 320: 1.19 (31.2); 400: 1.444 (35.6); 480: 1.125 (36.8); 520: 1.107 (41.9); 600: 1.154 (44.4); 2048: 1.12 (93.3); 16384: 1.024 (576.0). `kernel_1/` at five of its sizes: 80: 0.934 (16.5); 120: 0.948 (19.1); 4100: 1.041 (149.0); 6144: 0.99 (228.0); 16384: 0.979 (595.0). `kernel_3.py` at three of its sizes: 16: 1.036 (10.9); 80: 0.999 (15.4); 120: 1.023 (17.7). The accuracy check stored with every size reads passed (bf16 GEMM, N 3648 × K 7168 at m 1–16384)
- E4 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] baseline aiter's tuned bf16 GEMM; N 3584 × K 7168, `kernel_7/`'s delivery for m 85–480 (136 sizes, 7 below 1 and 13 below 1.05; E2 has the 17 at m 85–128), the 119 at m 130–480, m: speedup (µs): 130: 1.31 (21.0); 132: 1.31 (21.0); 135: 1.323 (21.0); 136: 1.323 (21.1); 140: 1.318 (21.2); 144: 1.316 (21.3); 145: 1.32 (21.3); 148: 1.328 (21.4); 150: 1.316 (21.6); 152: 1.313 (21.8); 154: 1.319 (21.8); 155: 1.31 (21.9); 156: 1.321 (21.8); 164: 1.361 (21.9); 165: 1.362 (21.9); 168: 1.359 (22.0); 170: 1.367 (22.1); 172: 1.363 (22.2); 175: 1.36 (22.3); 176: 1.359 (22.3); 180: 1.017 (22.5); 182: 1.016 (22.6); 184: 1.012 (22.6); 185: 1.011 (22.6); 188: 1.005 (22.8); 190: 1.001 (22.8); 192: 0.995 (23.0); 195: 1.16 (24.0); 196: 1.147 (24.2); 204: 1.143 (24.5); 205: 1.135 (24.7); 208: 1.143 (24.6); 210: 1.141 (24.7); 212: 1.143 (24.7); 215: 1.128 (25.0); 216: 1.131 (24.9); 220: 1.135 (24.9); 224: 1.141 (24.9); 225: 1.175 (24.2); 228: 1.175 (24.2); 230: 1.172 (24.3); 232: 1.18 (24.2); 235: 1.175 (24.3); 236: 1.156 (24.8); 244: 1.167 (24.8); 245: 1.151 (25.1); 248: 1.156 (25.1); 250: 1.157 (25.1); 252: 1.156 (25.2); 255: 1.152 (25.3); 256: 1.154 (25.2); 260: 1.773 (26.3); 264: 1.773 (26.6); 265: 1.775 (26.6); 268: 1.781 (26.8); 270: 1.786 (26.8); 272: 1.776 (27.3); 275: 1.796 (27.1); 276: 1.808 (27.2); 280: 1.813 (27.4); 284: 1.82 (27.4); 285: 1.822 (27.5); 288: 1.822 (27.4); 290: 1.498 (27.8); 292: 1.498 (27.8); 295: 1.495 (27.9); 296: 1.489 (27.9); 300: 1.486 (28.1); 304: 1.482 (28.1); 305: 1.482 (28.1); 308: 1.479 (28.3); 310: 1.481 (28.4); 312: 1.484 (28.4); 315: 1.51 (28.3); 316: 1.511 (28.4); 320: 1.517 (28.5); 324: 1.421 (30.8); 325: 1.437 (30.6); 328: 1.439 (30.7); 330: 1.436 (30.9); 332: 1.445 (30.9); 335: 1.469 (30.8); 340: 1.481 (30.9); 344: 1.5 (30.9); 345: 1.512 (30.7); 348: 1.51 (31.1); 350: 1.523 (31.0); 352: 1.533 (31.1); 355: 1.568 (30.4); 356: 1.568 (30.6); 360: 1.581 (30.6); 364: 1.572 (31.1); 365: 1.582 (31.2); 368: 1.579 (31.4); 370: 1.58 (31.6); 372: 1.581 (31.6); 375: 1.584 (31.8); 376: 1.59 (31.9); 380: 1.595 (32.1); 384: 1.6 (32.1); 385: 1.262 (33.9); 390: 1.261 (33.9); 395: 1.253 (34.1); 400: 1.263 (34.2); 405: 1.264 (34.2); 410: 1.285 (34.2); 415: 1.297 (34.1); 420: 1.316 (33.9); 425: 1.33 (33.9); 430: 1.348 (34.0); 435: 1.367 (33.9); 440: 1.389 (33.8); 445: 1.414 (33.7); 450: 1.434 (33.6); 455: 1.453 (33.6); 460: 1.466 (33.8); 465: 1.477 (34.0); 470: 1.491 (34.0); 480: 1.499 (34.2). The accuracy check stored with every size reads passed (bf16 GEMM, N 3584 × K 7168 at m 85–480)
