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
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run per delivery", value: "1.272–1.278 at m 1–4, 1.053–1.108 at m 5–12, 0.983–1.027 at m 13–16, 0.834–0.978 at m 17–30, 0.893, 0.944, 0.949 at m 50, 80, 120, 0.931–0.984 at m 165–190, 0.924–0.939 at m 260–285, 1.282–1.478 at m 325–430, 1.577–1.597 at m 450–460, 0.952–1.043 at m 3000–16384; kernel time 9.78–601 µs", gpu: MI355X, workload: "N 3648 × K 7168, the kernel that reads m at run time, m 1–16384 (49 sizes) and m 130–470 (64 sizes)", date: "2026-12"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with each kernel, one run per delivery", value: "the kernel of N 3584: 0.958–1.024 at m 1–32, 0.948–0.975 at m 35–64, 0.93, 0.985, 1.053 at m 80, 100, 120, 1.087–1.599 at m 240–3000, 0.982–1.034 at m 4000–4100; its variant with ten split-K classes: 1.093–1.608 at m 80–1030, 1.242–1.821 at m 260–480; kernel time 10.9–549 µs", gpu: MI355X, workload: "N 3584 × K 7168, m read at run time, m 1–16384 (59 sizes), m 1–8192 (18) and m 85–480 (136)", date: "2026-12"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with each kernel, one run per kernel", value: "column bands: 0.939–1.246 at m 2–600, and 0.932 at m 128, 1.061–1.233 at m 132–252; tiles with no K split: 1.039–1.122 at m 4–240; kernel time 4.37–9.01 µs", gpu: MI355X, workload: "N 1536 × K 1536, the band kernel at m 2–600 (12 sizes) and m 128–252 (30 sizes), a tile kernel at m 4–240 (7 sizes)", date: "2026-12"}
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

**Which to run.** N 3584: `kernel_2/` at m 4 and 8 (9.66 and 9.83 µs against `kernel_6/`'s 11.1 and 11.2),
`kernel_7/` at m 65–384 (16.1 and 18.6 µs at m 80 and 120 against 19.1 and 19.3) *(field, E2)*, either elsewhere.
N 3648 at m 4096–8191: `kernel_1/`, whose tile is `kernel_8/`'s but at m 6144–6240 (232 µs against 240 at m 6144)
*(field, E1, E3)*.

## Applies when

- **Op.** `a` (m, k), `b` (n, k) bf16, row-major, contiguous, `b` not preshuffled; `out` (m, n) bf16; no bias
  (else a raise or `torch.matmul`, by entry). Any m 1–16384 at K 7168; N 1536 × K 1536 to m 1023 on the bands.
- **Baseline.** aiter's tuned bf16 GEMM (`gemm_a16w16`), which picks its kernel by size; not read.
- **Accuracy.** `bitwise`; SQNR ≥ 45 dB against fp32 `a @ b.T`. Partials added in wave order inside a workgroup and
  split order across, whoever folds. Passed at all 242 sizes and N 3584's 252. FlyDSL 0.3.2+.

## Counter-signals

Of 193 stored sizes at N 3648, 66 are under 1 and 100 under 1.05; of 49 at N 1536 × K 1536, 7 and 15 *(field,
E1)*; of 252 at N 3584, 38 and 84 *(field, E2)*. By design:

- **N 3648, m 17–30: the 32-row strip, 0.978 at m 17 falling to 0.834 at m 30 (all 14 under 1).** The 16-row strip
  reads 1.272–1.278 at m 1–4 and 0.983–1.027 at m 13–16. The m 1–8192 entry stops the strip at m 16 and runs
  split-K tiles above: 1.021 and 1.013 at m 22 and 30 (separate runs).
- **N 3648, m 165–190 (0.931–0.984) and 260–285 (0.924–0.939): the first sizes of a split-K class** (from m 161
  and 257). Time steps from 21.9 µs at m 155 to 26.6 at 165 and from 28.2 at 255 to 34.5 at 260, then moves by at
  most 2.3 µs across a class: a class's tile is sized for its largest m (at m 165 two 128-row tiles compute 256
  rows).
- **N 3648, m 48–120: 0.893–1.01 over 18 sizes in every kernel, 17 under 1, no cause named** (per kernel in
  § Result and E3). Four texts store 15.6–16.5 µs at m 80 and 18.2–19.2 at m 120; the baseline (estimated here and
  below as speedup × kernel time) 15.5–15.6 and 18.0–18.2 *(field, E3)*. At N 3584 four texts store 1.053–1.222 at
  m 70–128.
- **N 3648, m 3000 and up:** 0.952–1.043 over ten sizes of `kernel_1/`, five under 1 (m 4096–7688 below).
- **N 1536 × K 1536, m ≤ 100:** 0.939–1.009 on the band kernel, 1.039–1.047 at m 4–32 on the tile kernel (1.043 at
  m 120), at 4.37–4.71 µs to m 32: near a profiled clock's empty-kernel reading
  ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)); the ruler is not stored.
- **N 3584, `kernel_6/`: 45 of 59 under 1.05, 23 under 1** *(field, E2)*: all 40 at m 1–100 (0.93–1.024),
  0.982–1.034 at m 4000–4100, 1.036 and 1.027 at m 8192, 8300. From m 1 it runs split 4 on 64-column tiles (11.1–11.3
  µs at m 1–12, against the N 3648 strip's 9.78–10.8). One 128-row class serves m 65–128: 14.8 µs at m 64, then
  19.1, 19.1, 19.3 at m 80, 100, 120 (0.93, 0.985, 1.053). No cause named for the five large sizes. What to try
  (nothing timed beside `kernel_6/`; one run per kernel *(field, E2)*):
  - m 65–128: `kernel_7/`'s 96×64 (K tile 128, 3 stages), 112×64 on 1×4 waves and 128×64 (K tile 64, 4 stages):
    16.1 and 18.6 µs at m 80, 120 (1.107, 1.093), 15.8–18.9 at m 85–128; the per-shape m 80–336 entry (K tile
    64): 15.7, 17.3, 18.1 µs at m 80, 100, 120 (1.114, 1.066, 1.117).
  - m 1–12: `strip.py` under a (3584, 7168) row of `kernel_1/`'s `_SK_CLASSES`: 14 columns a strip (`SW`).
  - m 4–64: `kernel_2/` as is: 9.66, 9.83 µs at m 4, 8 (1.116, 1.127; 14-column tiles, 256 workgroups),
    10.9–14.0 µs at m 16–64 against 11.3–14.8 (0.995–1.047).
  - m 7–98: `kernel_4.py` of [k3_bf16_splitk_narrow_n](k3_bf16_splitk_narrow_n.md), the lowest stored time at all
    eight sizes it shares: 9.81 µs at m 7, 11.0–13.2 at m 14–56 (`kernel_6/` 11.3, 11.3–14.4); 1.062–1.222 at m 7,
    21, 70, 98, 1.026–1.047 at m 14, 28, 35–56, 84. Its folds poll with a bound and store NaN past it; an unlisted
    m builds on the next listed row, untimed.
  - No delivered text stores 1.05 at m 1–3, 5, 6, 9–20, 22–64, 84–96, 4000–4100, 8192, 8300 (others within 1.4 µs
    of `kernel_6/`; `kernel_7/` 2 and 4 µs under at m 4100, 8192).
- **N 3584, `kernel_7/`: under 1.05 at 13 of 18 (m 1–8192, 9 under 1) and 13 of 136 (m 85–480, 5 under 1)**
  *(field, E2, E4)*. At m 1–56, 4100 (256×256, 238 workgroups for 256 CUs), 8192 (256×224, 512: two whole rounds)
  its rows are `kernel_6/`'s (times within 0.2 µs, 2 and 4 at large m). The others end two classes of 224
  workgroups: m 85–96 (0.986–1.005; 96×64) and m 180–192 (0.994–1.025; 96×128, eight waves), where the kernel does
  not step (16.7 µs at m 104; 21.8, 22.3 at m 164, 176) but the estimated baseline drops: 15.6–16.3 µs against 18.7
  at m 104, 22.8–23.0 against 30.2 at m 176 and 27.9 at m 195.
- **N 3648, m 4096–7688: `kernel_8/` under 1.05 at 10 of 13, 8 under 1; the second text the same 10 and 8**
  *(field, E3)*: 0.925–1.071 at twelve of thirteen sizes each, 1.221 and 1.224 at m 6240. Four-wave tiles, K
  unsplit: 256×256 at m 4096 (240 workgroups), 320×224 at m 4624–4712 (255), 320×256 at m 5120 (240), 288×160 at
  m 6144–6240 (506, a second round of 250), 256×224 at m 7672, 7680 (510), 352×160 at m 7688 (506). Estimated, the kernel
  takes 35.6–36.8 ns a row (38.5–39.1 at m 6144–6240), the baseline 142 µs at m 4096, 165–166 at m 4624–4704, 177
  at 4712, 227 at 6144 and 6232, 293 at 6240: at m 4712 and 6240 the ratio rose with the baseline. The last column
  block is part dead (64 of 256 or 224 columns live, 128 of 160).
- **N 3648 texts not carried** *(field, E3)*: the m 1–8192 entry under 1.05 at m 14 (strip), 22, 30 (32×64, 228
  workgroups), 50, 80, 120 (228) and 8192 (256×256, 480); the m 80–336 entry at m 80, 100, 120 (96-, then 128-row
  tiles; at N 3584 it stores 1.066 at m 100); the m 320–16384 entry 1.025 at m 16384 (577 µs; 256×320, 768
  workgroups, one launch) where `kernel_1/` stores 0.984 at 601 µs in two. What to try (none timed side by side)
  *(field, E2, E3)*:
  - m 6144–6240: `kernel_1/`'s m 5377–6656 class, 256×192 with K walks from two points and no dead column block
    (456 workgroups at m 6144): 232 µs against 240 and 237.
  - m 4096–5120, 7672–7688: no text has another class. The K rotation is unsettled: 149 against 152 µs at m 4096,
    169–170 against 170–171 (C store policy differs too), but 182 against 180 at m 5120; on a four-wave bf16 kernel
    at N 3072 × K 1024 leaving it out cost 1.176, 1.134, 1.056× at m 512, 1024, 2048 (`../gemm/mainloop.md`, E51).
  - m 100: N 3584's `kernel_7/` 112×64 class (16.7 µs at m 104, 1.121) for the per-shape 128×64. No N 3648 text has
    a 112×64 tile; none stores 1.05 at m 14–120 but `kernel_3.py` at m 16 (1.052).
- **Ring barriers wait `vmcnt` only** (split-K and `strip.py` K loops, and `strip.py`'s partial stores), refilling
  the slot read one stage earlier, as in [bf16_ring_refill_barrier](bf16_ring_refill_barrier.md), whose such build
  was wrong beside a second process. ISA not checked, no such run recorded.
- **Two launches at the largest m:** `kernel_1/` at m 8705–10816 and above 13056 (§ Code 3): 1.0, 0.984 at m 16000, 16384;
  `kernel_6/` in four ranges: 1.027 at m 8300, 1.102 and 1.081 at m 16000, 16384.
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
| 1–4; 5–12; 13–16 | strip, 16 rows | 1.272–1.278; 1.053–1.108; 0.983–1.027 | 9.78–11.6 |
| 17–30 (14 sizes) | strip, 32 rows | 0.834–0.978 | 12.1–14.7 |
| 50; 80; 120 | split 4 on 64-column tiles | 0.893; 0.944; 0.949 | 14.6; 16.5; 19.2 |
| 130–155 (6) | split 4, 160×64 | 1.11–1.128 | 20.8–21.9 |
| 165–190 (6); 195–255 (12) | split 3, 128×96 | 0.931–0.984; 1.029–1.09 | 26.4–28.2 |
| 260–285 (6); 290–315 (6) | split 4, 160×192 | 0.924–0.939; 1.036–1.052 | 34.5–35.7 |
| 325–430 (21); 435–445; 450–460; 465–475 | split 4, 160×192 | 1.282–1.478; 1.037–1.043; 1.577–1.597; 1.098–1.122 | 35.3–36.8 |
| 1030; 1536 | four-wave tile, split 2 | 1.122; 1.217 | 59.1; 74.0 |
| 2000; 2100 | four-wave tile, 192×160 | 1.184; 1.21 | 89.6 |
| 3000; 4000 | four-wave tile, 256×192; 320×192 | 0.952; 0.958 | 119; 150 |
| 4100; 6144; 8000; 8192; 8300 | four-wave tile | 1.043; 1.005; 1.015; 0.978; 1.022 | 151–305 |
| 12288; 16000; 16384 | 256×256; two calls at 16000 and 16384 | 0.994; 1.0; 0.984 | 444; 585; 601 |

Other kernels (E3 has the N 3648 texts not listed here, E2 and E4 every N 3584 size):

| Kernel | m | Stored speedup | Kernel, µs |
|---|---|---|---|
| `kernel_2/` | 4; 8; 16; 24; 32; 48; 64 | 1.286; 1.079; 1.025; 1.023; 1.017; 0.974; 0.968 | 9.76–14.0 |
| `kernel_3.py` | 8; 16; 24; 32; 40; 48 | 1.098; 1.052; 1.026; 1.014; 1.006; 0.988 | 10.2–13.0 |
| | 56; 64; 80; 96; 112; 120 | 0.936; 0.96; 0.994; 1.01; 0.998; 0.995 | 14.2–18.2 |
| | 160; 200; 240 | 1.153; 1.146; 1.163 | 21.3–25.9 |
| `kernel_4/`, bands | 2; 8; 16; 20; 30; 40; 60; 100 | 1.0; 1.003; 0.994; 0.999; 0.973; 1.009; 0.939; 0.993 | 4.57–5.45 |
| | 160; 240; 480; 600 | 1.199; 1.063; 0.991; 1.246 | 5.74–9.01 |
| its second delivery | 128; 132–192 (15); 196–252 (14) | 0.932; 1.183–1.233; 1.061–1.139 | 5.52–6.7 |
| `kernel_5/`, no K split | 4; 8; 16; 32; 64; 120; 240 | 1.039; 1.042; 1.047; 1.046; 1.122; 1.043; 1.114 | 4.37–6.23 |

Not timed: any two kernels side by side, a class against its neighbour at one m, a first call, a busy grid.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 12 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] baseline aiter's tuned bf16 GEMM; N 3648 × K 7168: 193 stored sizes over 9 kernels, 66 below 1 and 100 below 1.05; N 1536 × K 1536: 49 stored sizes over 3 kernels, 7 below 1 and 15 below 1.05; per kernel and m as in § Result; the accuracy check stored with every size reads passed (bf16 GEMM, N 3648 × K 7168 at m 1–16384, N 1536 × K 1536 at m 2–600)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 8 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] baseline aiter's tuned bf16 GEMM; N 3584 × K 7168: 252 stored sizes over 8 kernels, 38 below 1 and 84 below 1.05; m: speedup (µs). `kernel_6/` (59 sizes, 23 below 1 and 45 below 1.05): 1: 0.959 (11.1); 2: 0.963 (11.1); 3: 0.958 (11.1); 4: 0.965 (11.1); 5: 0.995 (11.2); 6: 1.006 (11.2); 7: 1.002 (11.3); 8: 1.021 (11.2); 9: 1.01 (11.3); 10: 1.012 (11.3); 11: 1.018 (11.3); 12: 0.991 (11.3); 13: 1.024 (11.3); 14: 1.024 (11.3); 15: 1.004 (11.4); 16: 1.015 (11.3); 17: 0.997 (11.6); 18: 0.997 (11.6); 19: 1.002 (11.6); 20: 1.0 (11.7); 21: 0.999 (11.7); 22: 1.002 (11.7); 23: 1.001 (11.7); 24: 0.995 (11.7); 25: 1.002 (11.7); 26: 0.997 (11.8); 27: 1.0 (11.8); 28: 0.998 (11.8); 29: 0.991 (11.9); 30: 1.003 (12.1); 32: 1.013 (12.1); 35: 0.956 (13.3); 42: 0.948 (13.6); 48: 0.955 (14.0); 49: 0.961 (14.0); 50: 0.962 (14.1); 56: 0.952 (14.4); 64: 0.975 (14.8); 80: 0.93 (19.1); 100: 0.985 (19.1); 120: 1.053 (19.3); 240: 1.087 (26.4); 475: 1.484 (34.3); 1030: 1.599 (58.7); 1536: 1.352 (72.6); 2000: 1.154 (84.8); 2100: 1.424 (91.7); 3000: 1.203 (111.0); 4000: 1.034 (140.0); 4096: 1.021 (144.0); 4100: 0.982 (151.0); 6144: 1.326 (201.0); 7672: 1.091 (269.0); 8000: 1.054 (275.0); 8192: 1.036 (281.0); 8300: 1.027 (292.0); 12288: 1.109 (402.0); 16000: 1.102 (541.0); 16384: 1.081 (549.0). `kernel_7/`, which differs from it in the split-K tile, its delivery for m 1–8192 (18 sizes, 9 below 1 and 13 below 1.05): 1: 0.963 (10.9); 2: 0.962 (10.9); 3: 0.965 (11.0); 4: 0.965 (11.0); 6: 1.001 (11.0); 8: 1.02 (11.0); 12: 0.986 (11.1); 20: 1.01 (11.6); 28: 0.999 (11.8); 42: 0.98 (13.4); 56: 0.986 (14.2); 80: 1.107 (16.1); 120: 1.093 (18.6); 240: 1.158 (24.8); 475: 1.503 (34.0); 1030: 1.608 (58.3); 4100: 0.986 (149.0); 8192: 1.035 (277.0); its delivery for m 85–480 at m 85–128 (17 of 136 sizes): 85: 0.986 (15.8); 88: 0.992 (15.9); 90: 0.993 (16.0); 92: 0.996 (16.1); 95: 1.0 (16.2); 96: 1.005 (16.2); 104: 1.121 (16.7); 105: 1.122 (16.7); 108: 1.134 (16.8); 110: 1.131 (17.0); 112: 1.129 (17.2); 115: 1.112 (17.7); 116: 1.111 (17.8); 124: 1.124 (18.1); 125: 1.125 (18.2); 126: 1.086 (18.9); 128: 1.086 (18.9). The text of `kernel_2/` (7 sizes): 4: 1.116 (9.66); 8: 1.127 (9.83); 16: 1.047 (10.9); 24: 1.021 (11.4); 32: 1.0 (11.7); 48: 1.006 (13.0); 64: 0.995 (14.0). The per-shape entry for m 80–336: 80: 1.114 (15.7); 100: 1.066 (17.3); 120: 1.117 (18.1). The single file for m 7–98 (11 sizes): 7: 1.131 (9.81); 14: 1.041 (11.0); 21: 1.062 (11.0); 28: 1.047 (11.3); 35: 1.045 (11.9); 42: 1.04 (12.3); 49: 1.026 (12.8); 56: 1.032 (13.2); 70: 1.222 (14.1); 84: 1.042 (14.9); 98: 1.165 (15.8). The four-wave entry for m 4096–7688: 4096: 1.02 (143.0). The accuracy check stored with every size reads passed (bf16 GEMM, N 3584 × K 7168 at m 1–16384)
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 7 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] baseline aiter's tuned bf16 GEMM; N 3648 × K 7168, m: speedup (µs). `kernel_8/` (13 sizes, 8 below 1 and 10 below 1.05): 4096: 0.955 (149.0); 4624: 0.974 (170.0); 4632: 0.975 (169.0); 4696: 0.974 (170.0); 4704: 0.974 (170.0); 4712: 1.039 (170.0); 5120: 0.985 (182.0); 6144: 0.946 (240.0); 6232: 0.947 (240.0); 6240: 1.221 (240.0); 7672: 1.07 (277.0); 7680: 1.059 (277.0); 7688: 1.027 (283.0). The second text for m 4096–7688 (13 sizes, 8 below 1 and 10 below 1.05): 4096: 0.925 (152.0); 4624: 0.958 (170.0); 4632: 0.96 (170.0); 4696: 0.958 (171.0); 4704: 0.961 (171.0); 4712: 1.014 (171.0); 5120: 0.977 (180.0); 6144: 0.948 (237.0); 6232: 0.945 (238.0); 6240: 1.224 (238.0); 7672: 1.071 (274.0); 7680: 1.064 (274.0); 7688: 1.03 (281.0). The text for m 1–8192 (18 sizes, 4 below 1 and 7 below 1.05): 1: 1.276 (9.65); 2: 1.276 (9.7); 3: 1.278 (9.73); 4: 1.279 (9.76); 6: 1.103 (9.9); 8: 1.094 (10.1); 10: 1.082 (10.3); 14: 1.01 (11.1); 22: 1.021 (11.6); 30: 1.013 (11.9); 50: 0.949 (13.5); 80: 0.975 (16.0); 120: 0.976 (18.5); 240: 1.1 (26.9); 475: 1.11 (36.8); 1030: 1.142 (58.0); 4100: 1.063 (153.0); 8192: 0.972 (302.0). The per-shape text for m 80–336 (7 sizes, 3 below 1 and 3 below 1.05): 80: 0.985 (15.7); 100: 0.959 (17.6); 120: 0.985 (18.3); 160: 1.12 (21.8); 200: 1.144 (24.3); 240: 1.112 (27.0); 336: 1.352 (33.4). The per-shape text for m 320–16384 (7 sizes, 0 below 1 and 1 below 1.05): 320: 1.176 (31.3); 400: 1.449 (35.3); 480: 1.115 (37.0); 520: 1.118 (42.1); 600: 1.187 (43.9); 2048: 1.122 (95.8); 16384: 1.025 (577.0). `kernel_1/` at five of its sizes: 80: 0.944 (16.5); 120: 0.949 (19.2); 4100: 1.043 (151.0); 6144: 1.005 (232.0); 16384: 0.984 (601.0). `kernel_3.py` at three of its sizes: 16: 1.052 (10.9); 80: 0.994 (15.6); 120: 0.995 (18.2). The accuracy check stored with every size reads passed (bf16 GEMM, N 3648 × K 7168 at m 1–16384)
- E4 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] baseline aiter's tuned bf16 GEMM; N 3584 × K 7168, `kernel_7/`'s delivery for m 85–480 (136 sizes, 5 below 1 and 13 below 1.05; E2 has the 17 at m 85–128), the 119 at m 130–480, m: speedup (µs): 130: 1.345 (20.6); 132: 1.345 (20.6); 135: 1.342 (20.7); 136: 1.341 (20.7); 140: 1.338 (20.9); 144: 1.332 (21.1); 145: 1.332 (21.1); 148: 1.328 (21.4); 150: 1.329 (21.4); 152: 1.323 (21.6); 154: 1.325 (21.7); 155: 1.322 (21.7); 156: 1.317 (21.9); 164: 1.358 (21.8); 165: 1.359 (21.9); 168: 1.359 (22.0); 170: 1.367 (22.0); 172: 1.362 (22.2); 175: 1.361 (22.3); 176: 1.355 (22.3); 180: 1.025 (22.4); 182: 1.023 (22.5); 184: 1.017 (22.6); 185: 1.016 (22.5); 188: 1.006 (22.8); 190: 1.002 (22.8); 192: 0.994 (22.9); 195: 1.161 (24.0); 196: 1.163 (23.8); 204: 1.161 (24.1); 205: 1.151 (24.3); 208: 1.157 (24.2); 210: 1.157 (24.3); 212: 1.155 (24.3); 215: 1.14 (24.6); 216: 1.148 (24.5); 220: 1.147 (24.6); 224: 1.155 (24.5); 225: 1.194 (23.7); 228: 1.201 (23.6); 230: 1.199 (23.7); 232: 1.197 (23.8); 235: 1.195 (23.8); 236: 1.183 (24.1); 244: 1.187 (24.2); 245: 1.179 (24.4); 248: 1.181 (24.4); 250: 1.175 (24.6); 252: 1.175 (24.7); 255: 1.169 (24.8); 256: 1.171 (24.8); 260: 1.798 (26.3); 264: 1.788 (26.8); 265: 1.787 (26.9); 268: 1.797 (26.9); 270: 1.805 (27.0); 272: 1.801 (27.1); 275: 1.805 (27.3); 276: 1.813 (27.1); 280: 1.81 (27.4); 284: 1.817 (27.5); 285: 1.813 (27.6); 288: 1.821 (27.6); 290: 1.509 (27.7); 292: 1.506 (27.8); 295: 1.502 (27.8); 296: 1.492 (28.0); 300: 1.493 (28.0); 304: 1.493 (28.1); 305: 1.487 (28.2); 308: 1.489 (28.1); 310: 1.488 (28.2); 312: 1.485 (28.4); 315: 1.508 (28.4); 316: 1.513 (28.4); 320: 1.493 (28.6); 324: 1.424 (30.1); 325: 1.434 (30.0); 328: 1.44 (30.2); 330: 1.448 (30.2); 332: 1.46 (30.2); 335: 1.479 (30.1); 340: 1.507 (30.0); 344: 1.531 (30.0); 345: 1.533 (30.0); 348: 1.551 (29.9); 350: 1.564 (29.9); 352: 1.573 (29.9); 355: 1.561 (30.6); 356: 1.563 (30.8); 360: 1.582 (30.7); 364: 1.587 (30.9); 365: 1.584 (31.1); 368: 1.596 (31.2); 370: 1.599 (31.3); 372: 1.595 (31.6); 375: 1.6 (31.7); 376: 1.604 (31.7); 380: 1.598 (31.9); 384: 1.602 (32.0); 385: 1.242 (34.0); 390: 1.243 (34.1); 395: 1.246 (34.0); 400: 1.264 (33.9); 405: 1.273 (33.9); 410: 1.288 (33.8); 415: 1.305 (33.7); 420: 1.315 (33.8); 425: 1.33 (33.7); 430: 1.344 (33.9); 435: 1.363 (33.7); 440: 1.387 (33.6); 445: 1.409 (33.7); 450: 1.422 (34.0); 455: 1.442 (34.0); 460: 1.46 (34.1); 465: 1.474 (34.2); 470: 1.482 (34.3); 480: 1.497 (34.4). The accuracy check stored with every size reads passed (bf16 GEMM, N 3584 × K 7168 at m 85–480)
