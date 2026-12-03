---
title: "bf16 GEMM, N 144–3584 × K 7168 (Kimi-K3) — K split 4–16 ways across workgroups at m ≤ 112 and folded in a fixed order inside the launch; tiled or lightly split grids at m ≥ 893; N 1024 and 2048 × K 7168 at m 1–128 with the same in-workgroup ring and a fold that does not wait; N 384 × K 7168 (DeepSeek-V4-Pro) at m 7–256 on narrower tiles, with that fold at m 256"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-600", "M 893-16384", "M 1-16384 (N 896 × K 7168, fp32 out)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, lower bound of the CUDA-graph time ratio, one run, per size", value: "0.962–2.000; 14 of 15 sizes ≥ 1.03 (not m 9397); 14 of 15 in a repeat measurement", gpu: MI355X, workload: "N 1280 × K 7168, m 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 893, 2732, 9397, 16384", date: "2026-10-25"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, lower bound of the CUDA-graph time ratio, one run, per size", value: "0.956–1.594; 15 of 17 sizes ≥ 1.03 (not m 9397, 16384); 15 of 17 in a repeat measurement", gpu: MI355X, workload: "N 1536 × K 7168, m 8–16384 (17 sizes)", date: "2026-10-25"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run; the baseline's version is not stored", value: "0.853–1.188; 14 of 17 sizes under 1.05, 9 under 1", gpu: MI355X, workload: "N 2112 × K 7168 as delivered (`kernel_8.py`), m 8–16384 (17 sizes)", date: "2026-12"}
---

# bf16 GEMM at N 144–3584, K 7168 (Kimi-K3): split K across workgroups, fold it inside the launch

> **Which aiter.** Speedups here were measured against aiter `dbd8bf5`. A task runs aiter 0.1.30, whose tuned
> tables name FlyDSL kernels at many GEMM shapes (`analysis/advise.py` part 3), so at some shapes the newer
> baseline is the faster one. Time the baseline at your shape.

FlyDSL kernels for `out = a @ b.T` at K 7168; the Kimi-K3 set is n144, n768, n1280, n1536, n2112, n3584 ("m" is M).
Wide N and K 35840: [k3_bf16_splitk_wide_n.md](../cases/k3_bf16_splitk_wide_n.md).

| File under `sources/k3_bf16_splitk_narrow_n/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, N 2048 × K 7168, m 1–128 (8 sizes): § N 1024 and 2048 | 493 |
| `kernel_2.py` | FlyDSL, N 2048 × K 7168, m 7–224 (20 sizes): `kernel_1.py`'s builders, K split 4 ways from m 14 (2 from m 196), folded with no wait on per-split tags (m 14, 35) or a launch-tagged counter word per (tile, wave) | 598 |
| `kernel_3.py` | FlyDSL, N 896 × K 7168 with fp32 output (an MoE router), m 2–32 (16 sizes): four waves split K at m 2, 3, 4, 6, 9; at even m 8–32 four workgroups split K per 16-column tile, folded on the launch-tagged slots of § Code 1 | 673 |
| `kernel_4.py` | FlyDSL, N 3584 × K 7168, m 7–98 (11 sizes), a kernel per m: n3584 as delivered | 686 |
| `kernel_5/` (4 files, entry `kernel.py`) | FlyDSL, N 2112 × K 7168, m 8–384 (14 sizes; delivered again for m 148–380, 54 sizes), m read at run time: the split-K tile of [bf16_n3648_k7168_tile_classes](bf16_n3648_k7168_tile_classes.md) folded on a tagged counter, a class per row tile, 64-column tiles (96 at m 257–384) with K split 7 ways to m 160 and 3 ways to m 384, `tiled.py` above; its tables also serve N 1536 × K 7168, to m 512 on `skw.py`: `kernel_1.py`'s ring and fold with m a kernel argument | 2,513 |
| `kernel_6.py` | FlyDSL, N 384 × K 7168, m 7–256 (21 sizes), a kernel per m: § N 384 | 634 |
| `kernel_7/` (2 files, entry `kernel.py`) | FlyDSL, N 896 × K 7168 with fp32 output, m 1–16384 (49 sizes), m read at run time: the whole K on a workgroup's private per-wave rings to m 1728, no K split across workgroups; `tiled.py`'s four-wave tile above, K split 4 or 2 ways to m 7168 and folded on a tagged counter | 1,204 |
| `kernel_8.py` | FlyDSL, N 2112 × K 7168, m 8–16384 (17 sizes), a kernel per m: n2112 as delivered (§ Mechanism) | 1,025 |
| `kernel_9/` (4 files, entry `kernel.py`) | FlyDSL, N 1536 × K 7168, m read at run time; delivered for m 8–384 (12 sizes), m 105–480 (53 sizes) and m 144: `kernel_5/` with other tables, and `tiled.py`'s 96×96 tile with K split 4 ways at m 257–384 (§ Counter-signals' table) | 2,485 |

**Which to run first**, by stored kernel time (one run each; E28–E32): N 2112 `kernel_8.py` at m ≤ 112 (7.98–11.3 µs
against `kernel_5/`'s 8.16–12.2), `kernel_5/` at m 113–384, `kernel_8.py` above m 384. fp32 output: `kernel_3.py` at
even m 2–32 (4.78–6.78 µs against `kernel_7/`'s 5.1–7.86), else `kernel_7/`. `kernel_1.py` and `kernel_2.py` share no
size; either sends the other's to `torch.matmul`.

`kernel_5/`, `kernel_9/` (the tile-classes page's family): a class launches its largest m's grid and masks rows
past m; `kernel_5/`'s m 1057–1152 fall to a default 128×64, unsplit, 297-workgroup configuration. `skw.py` (N 1536, to m 512): whole
K to m 4, then K split 4 ways (2 from m 257), each XCD one K split from m 17. `kernel_7/` keeps fp32 sums unrounded; a bf16 `out` or
m above 16384 raises.

## Applies when

- `a` (m, k), `b` (n, k) bf16 row-major, not preshuffled, `out = a @ b.T`, no bias, bf16 `out` (fp32 at N 896).
  Bitwise across runs; SQNR ≥ 45 dB against fp32 (50 dB for fp32 `out`). Every fold adds in an order fixed by index.
- K 7168 with N 144, 768, 1280, 1536, 2112 or 3584: at m ≤ 112 only 9–224 column tiles for 256 CUs, so K is split
  across workgroups (`../gemm/small_m.md` §3, §4; `../gemm/grid_pricing.md` §1, §2).
- Sizes: n768, n3584 m 7–98 (11); n144, n1536, n2112 m 8–16384 (17); n1280 m 8–16384 (15). Yardstick: aiter's tuned
  bf16 GEMM, won from 1.03. 83 of 88 sizes read ≥ 1.03 in a repeat (§ Result); as delivered, five of the six store
  less at most sizes; n768 is not delivered.

## Counter-signals

- **n1280 m 9397 (0.962), n1536 m 9397 (0.956) and 16384 (0.976)**, one-run measurement: unsplit 192×256 (245
  workgroups) *(field, E3)*; unsplit 224×256 (252) and 256×192 (512, two rounds) *(field, E4)*.
- **As delivered, 110 sizes store their best value under 1.05 on a text other than `kernel_1.py`–`kernel_4.py`**,
  not counting N 3584's other texts nor N 2112 m 8–32 (best on the tile-classes page's `kernel_2/`) (stored values, one run per kernel; ruler's settings and baseline version not stored; a baseline time is
  estimated as stored speedup × stored kernel time) *(field, E29, E30, E31, E32)*:

  | Text | What it is | Under 1.05 where it is the best stored, m: speedup (µs) | What runs there (read from the source) |
  |---|---|---|---|
  | `kernel_5/`, N 2112 | carried. Its classes, all on 64-column tiles but the last: 16-, 32-, 48-, 64-, 96-, 128-, 144- and 160-row tiles with K split 7 ways (231 workgroups); to m 224 two 112-row blocks, to m 256 two 128-row blocks, to m 384 three blocks of 128×96 tiles, split 3 (198) | 128: 0.948 (14.0); 152, 156: 1.038, 1.033 (16.2, 16.5); 164–192: 0.961–1.036 (19.6–19.7) | m 128: the 128×64 class, split 7, 231 workgroups. m 152, 156: the 160-row class (1.056 at m 148, 1.054 at m 160). m 164–192: the first sizes of the m 161–224 class, which computes 224 rows (two 112-row blocks, split 3, 198 workgroups): the time steps from 16.5 µs at m 160 to 19.6 at m 164 and stays 19.6–19.9 to m 220, while the estimated baseline time goes from 18.8 µs at m 164 to 20.4 at m 192 and 21.9 at m 196 (1.112 there, on 19.7 µs) |
  | N 2112, a later text of that family for m 600–4712 (4 files, 2,506 lines; it requires FlyDSL 0.4.2) | `kernel_5/` with other tables and the fold counters zeroed in each call: 90%, 97% and 99% of the lines of its `kernel.py`, `skw.py` and `tiled.py` | 1030: 1.049 (48.3) | `tiled.py`, 96×192 tiles with K split 2 ways, 242 workgroups |
  | `kernel_8.py`, n2112 | carried; § Mechanism | 12: 1.024 (7.99); 40–64: 0.962–1.004 (9.38–9.92); 80: 1.044 (10.9); 112: 0.986 (12.5); 9397: 0.853 (219.0); 16384: 0.88 (382.0) | the rows of § Mechanism. m 12: 16×64, the last split folds, 231 workgroups. m 40–112: 231 producers and 132 or 198 appended reducers. m 9397: one round of 253 unsplit 416×192 tiles; m 16384: persistent, two rounds. E5 read 1.034–1.587 at these sizes against the earlier baseline (§ Result) |
  | `kernel_6.py`, N 384 | carried; § N 384 | 42–70: 1.017–1.045 (5.8–6.06); 84: 0.96 (6.82); 140, 154: 0.982, 0.952 (7.48, 7.88); 168–224: 0.923–0.987 (8.34–8.48) | m 42–70: its first 16-column rows (8-row M-blocks; 144, 168, 168, 216 workgroups): 5.2 µs at m 35 on 8 columns and 240 workgroups, 5.84 at m 42. m 84: the first 16×16 row, 144 workgroups (6.06 µs at m 70). m 140, 154: 16×16, 216 and 240. m 168–224: m 256's split grid (192 workgroups, 256 rows computed), 8.34–8.48 µs against 8.54 at m 256 (1.078); the estimated baseline time is 7.7–8.3 µs at m 168–224 and 9.2 at m 256 |
  | N 384, m 512–4096 (one file, 399 lines) | `kernel_6.py`'s split-K builder alone (88% of its lines) | 1024: 0.918 (17.3) | 64×48 tiles in 16 M-tiles, K split 2 ways, 256 workgroups |
  | `kernel_7/`, N 896 with fp32 output | carried | 475: 0.94 (21.3); 1536–3000: 0.956–0.989 (36.1–51.0); 4100: 0.979 (65.7); 6144: 1.023 (80.2); 8192–16384: 1.001–1.041 (91.6–151.0) | m 475: 64×32 ring tiles on 56-row blocks, 252 workgroups; m 1536: 96×64, 224. m 2000–6144: `tiled.py` with K split 4 ways (2000, 2100) or 2, 238–256 workgroups; m 8192–16384 unsplit, 208–256. m 2100, 4100 and 8300 are the first stored sizes of a class: 40.9 → 44.2 µs from m 2000, 58.0 → 65.7 from m 4000 (1.085 there), 91.6 → 98.4 from m 8192 (1.041, under the bar too; 1.069 at m 8000). m 1030 stores 1.019 (27.8), the second delivery's 1.025 the best there |
  | N 896 with fp32 output, a second delivery, m 1–1030 (2 files, 1,205 lines) | `kernel_7/` with other ring rows (97% of the lines of its `kernel.py`, the same `tiled.py`): at m 33–504 each workgroup starts its K walk 7 lines after the one before; classes ending at m 216 and 432 | 40–120: 0.787–0.938 (7.8–12.2); 160: 1.028 (14.4); 320: 0.991 (18.2); 480: 1.004 (20.0); 1030: 1.025 (27.8) | m 40–120: 16-column ring tiles on 16- to 32-row blocks, 224 workgroups (168 at m 40). Both deliveries store under 1 there (`kernel_7/`: 0.781–0.811 at m 50, 80, 120): the estimated baseline time is 7.1–9.8 µs at m 40–120, against 11.4 at m 30–32 and 14.8–17.1 at m 160–240; the kernel's is 7.97 µs at m 32 and 12.2 at m 120. m 160: 32-column ring tiles on 24-row blocks, 196 workgroups; m 1030: 64×64, 238, as in `kernel_7/`. Its stored time falls where the grid grows: 8.68 → 7.8 µs from m 40 to 50 (168 → 224 workgroups), 14.4 → 13.6 from m 160 to 200 (196 → 252), 18.2 → 17.1 from m 320 to 400 (224 → 252) |
  | `kernel_9/`: N 1536, the four-file family, delivered for m 8–384, 105–480 and 144 (2,485 lines) | carried. `kernel_5/` with other tables (the same `hgemm.py`; 87%, 94%, 96%): 15 `skw.py` classes, those of m 97–128, 193–256 and 385–512 on `kernel_5/`'s rows (there m 65–128, 129–256 and 385–512). At m 257–384 the two differ: this text runs `tiled.py`'s 96×96 tile, K split 4 ways and counted in on the tagged counter; `kernel_5/` runs a `skw.py` class of 96×48 tiles with K split 2 ways, and its `tiled.py` asserts a split of 2, so `kernel_5/` timed at m 257–384 is not this path. In the `skw.py` classes of m 17–256 and 385–512 the folder takes its own partial from LDS and issues every partner load before the first sum | 105–128: 0.993–1.006 (11.2–11.9); 245–256: 0.925–0.932 (16.2–16.3); 290: 1.043 (19.1) | m 105–128: `skw.py`'s 64×48 class in two M-tiles, K split 4 ways, 256 workgroups, 128 rows computed; m 245–256: 64×96 in four M-tiles, split 4, 256 workgroups, 256 rows computed. m 290: the 96×96 `tiled.py` class, split 4: 256 workgroups and 384 rows computed (192 and 288 to m 288, where m 260–285 store 1.063–1.075). m 385–480, not under 1.05 (1.133–1.166, 20.8–22.3 µs; 19.2 µs at m 380): `skw.py`'s 64×96 class in eight M-tiles, K split 2 ways, 256 workgroups, 512 rows computed. For 1.05 the kernel needs an estimated 10.6–11.3 µs at m 105–125, 14.3–14.4 at m 245–255 and 19.0 at m 290 (stored speedup × stored kernel time / 1.05); the baseline's steps are under the table |
  | N 1536, the same family, delivered for m 1–8192 (2,399 lines) | `kernel_5/` with other tables (89%, 98%, 100%): no class for m ≤ 4; 80×48 and 96×48 classes for m 129–192 | 4–14: 1.016–1.049 (6.45–6.87); 22: 0.948 (7.72); 30: 0.921 (8.2); 100: 0.973 (11.3); 160: 1.008 (13.5); 240: 0.904 (16.7); 8192: 0.987 (127.0) | m 4–14: 16×32 tiles on two waves, K split 4 ways, per-lane tagged slots, 192 workgroups. m 22, 30: 32×32 on four waves (24 rows loaded at m 22), 192. m 100: the 64×48 class, 256. m 160: 80×48 in two M-tiles, 256. m 240: 64×96 in four M-tiles, split 4, 256. m 8192: `tiled.py`, 256×192 unsplit, 256 |
  | N 1536, the same family, delivered for m 1–16384 (2,389 lines) | `kernel_5/` with other tables (90%, 100%, 100%): nine `skw.py` classes | 8000: 0.965 (123.0); 10240: 0.961 (150.0); 12288: 0.992 (178.0); 16000, 16384: 0.962, 0.987 (246.0, 246.0) | `tiled.py`, unsplit, one tile a workgroup: 192×256 (252 workgroups), 256×256 (240), 192×384 (256), and 256×192 at m 16000 and 16384 (504 and 512: two rounds of the CUs) |
  | N 1536, the four-wave entry for m 4096–7688 (3 files, 1,850 lines) | of the tile-classes page's family (§ Mechanism there: m a kernel argument on the four-wave tile): 90% and 95% of the lines of the `kernel.py` and `tiled.py` of its `kernel_6/` | 6240: 1.046 (105.0); 7672–7688: 0.972–0.982 (122.0–123.0) | `tiled.py`, unsplit, m at run time: 160×256 (234 workgroups) at m 6240, 192×256 (240 or 246) at m 7672–7688; 98.5 µs at m 6144, 105.0 at m 6232, the first stored size of its class |
  | N 1536 and N 2112, the per-shape entry for m 80–336 (3 files, 1,532 lines) | a text of the tile-classes page (§ Mechanism there, a row per (m, N, K)), delivered for six N: 85% and 100% of the lines of the `kernel.py` and `tiled.py` of its `kernel_2/` | N 1536: 120: 0.975 (12.0); 200: 0.869 (16.3). N 2112: 100: 0.904 (13.0); 120: 0.878 (14.8) | the split-K tile, a kernel per m. N 1536: 64×64 tiles (m 120) and 128×64 (m 200; at m 240 its 0.902 (16.5) is under the m 1–8192 text's 0.904), split 5, 240 workgroups. N 2112: 112×64 split 7 on 231 (m 100), 64×96 split 5 on 220 (m 120) |
  | n1536, the one-file text of § Mechanism (867 lines) | not carried; no carried file holds more than 23% of its lines | 40, 48: 1.033, 1.024 (7.8, 8.0); 56–64: 0.929–0.948 (8.78–8.86); 112: 1.027 (11.0); 9397: 0.898 (154.0) | the rows of § Mechanism. m 40, 48: the last sizes on (value, tag) pairs (48×48, split 8, 256 workgroups); m 56–64: its first sizes on flagged planes (64×48, split 8, 256). m 9397: 224×256 unsplit, 252. E4 read 1.278, 1.313, 1.269–1.284, 1.326 and 0.956 |
  | n144 (one file, 705 lines) | not carried; no carried file holds more than 16% | 12, 16: 0.971, 0.989 (4.59, 4.58); 24: 1.042 (4.74); 60, 64: 0.994, 0.999 (5.28, 5.26) | the m ≤ 112 rows of § Mechanism: 126 workgroups at m 12 and 16, 252 at m 24, 60 and 64. The kernel's time is 4.53–5.32 µs over m 8–64; the estimated baseline time is 8.7 µs at m 8 (1.931), 4.5–5.3 at m 12–32 and 60–64, and 9.9 at m 80 (1.748). E1 read 1.999–2.000 there |
  | n1280 (one file, 1,567 lines) | not carried; 48% of its lines are in `kernel_1.py` of [bf16_k4096_splitk_hgemm](bf16_k4096_splitk_hgemm.md) | 9397: 0.917 (129.0) | unsplit 192×256 (245 workgroups), as in § Mechanism; E3 read 0.962. m 16384 (256×320 unsplit, 256) stores 1.05 (206.0) |
  | N 1024, m 1–128 (one file, 345 lines) | the N 1024 kernel of § N 1024 and 2048; 78% of its lines are in `kernel_3.py`, 75% in `kernel_6.py` | 16: 1.034 (6.01); 32: 0.913 (7.42); 64: 0.902 (8.55); 128: 0.825 (11.8) | the whole K on two 8-row M-blocks × 8 columns, 16×8, 16×16 and 32×16 ring tiles, 256 workgroups each; E13 read 1.225, 1.071, 1.129 and 1.069 |
  | N 1024, m 256–1024 (one file, 428 lines) | a design no page carries (46% of its lines are in `kernel_6.py`): the waves of a workgroup (eight at m 256) on one ring, K split 4 ways, launch-tagged partials folded by the last split to arrive (its docstring) | 256: 0.95 (12.8) | 64×64 tiles, 64 tiles × 4 splits = 256 workgroups |
  | N 512, m 256–1024 (one file, 535 lines) | a design no page carries (no carried file holds more than 25%): four waves on private two-stage rings, K split across workgroups on different XCDs, which count in on a launch-tagged word (an atomic exchange at split 2, compare-and-swap above); the last to arrive folds | 256: 1.048 (9.19); 512: 1.046 (12.0) | 32×32 tiles split 2 ways (m 256), 64×64 split 4 ways (m 512): 256 workgroups each |
- **The baseline steps at N 1536** (estimated): 15.2 µs at m 256 to 19.8 at m 260, 20.8 at m 320 to 22.4 at m 325,
  where the padded M of `../gemm/small_m.md` §7 changes (256 to 288, 320 to 352); m 245–255 are the last sizes
  before it leaves 256. An inference from that rule, not read from the baseline.
- **What to try at those sizes** (none timed beside these kernels):
  - N 2112, m 8–112: `kernel_8.py`, but at m 8, 16, 24, 32 the tile-classes page's `kernel_2/` text (7.94, 8.12,
    8.69, 8.87 µs against 7.98, 8.18, 8.74, 8.92). `kernel_5/` m 164–192: a row class between 160 and 224 rows; m
    128, 152, 156: a fold spread over the splits, 6.7–10.4% faster at N 3648, split 4 (`../gemm/wait_free_fold.md` § Counter-signals).
  - N 1536, m ≤ 112: n1536 (lowest stored time at its eight shared sizes, 6.43–9.77 µs against 6.54–10.6; any m by
    formula; m 105, 110 on its m 112 row, 11.0 µs, 1.027). `sched_barrier(0)` before its wait: 2.4% faster at M 112,
    a gain that can differ by GPU (`../gemm/schedule_and_locality.md` §3).
  - N 1536, m 115–125, 245–255: `kernel_4.py` of [bf16_ring_refill_barrier](bf16_ring_refill_barrier.md) (split 8,
    144-column tiles; 144 does not divide 1536, so re-derive the tiles; its folds store NaN if 65536 polls run out), against split 4, which beat split 8 by 24% on
    N 896 at m 256 (`../gemm/small_m.md` §5): time both. Fold: a tagged counter, as in `kernel_2.py`, was 4.7% / 2.4%
    faster (gains that can differ by GPU) than per-wave tag slots at N 2048 m 126 / 128 (`../gemm/wait_free_fold.md` § Folding without a counter).
  - fp32 output, m 40–120 and 475: the second delivery's rotated K walks (7.8, 9.37 µs at m 50, 80 against
    `kernel_7/`'s 9.1, 10.6; 20.0 at m 480 against 21.3 at m 475). m 8000 and up: `kernel_5/`'s N 2112 class for m
    8065–16384 (224×352 tiles) is stored at no size.
- **Every fold of the one-file texts waits on other workgroups:**

  | Kernel | Fold (sizes) | Tag a waiter matches | Poll bound | When the bound is hit | Every split must be resident |
  |---|---|---|---|---|---|
  | n144 | last split (m ≤ 112); every split waits for all, each fragment's owner folds (m ≥ 893) | one NaN bit pattern, the same every call | none | the wave spins on | yes: at m ≤ 112 the XCD remap can dispatch the folding split before its producers (grid ≤ 256 asserted); at m ≥ 893 every split waits for all |
  | n768 | reducer workgroups appended to the grid (m 14–98) | a fixed constant ^ `split<<16` ^ sub-tile, the same every call | 65536 polls, `s_sleep 1` | stores NaN | no |
  | n1280 | appended reducers (m 16–112, 893); owner + tail (2732) | the same every call | 65536 | stores NaN | no |
  | n1536 | every workgroup folds its share after all arrive (m ≤ 112, 893, 2732) | this launch's `dispatch.id ^ queue.ptr` | 2²² polls, `s_sleep 0` | sums whatever the slots hold and stores it | yes, 256 workgroups |
  | n2112 | last split (8–32), appended reducers (40–112), each of 4 splits folds a quarter (893) | the same every call | 65536 | stores NaN | at m 893 (220) |
  | n3584 | each of 4 splits folds a quarter of the tile's rows (21–98) | the same every call | 65536 | stores NaN | each tile's 4 splits (224 workgroups in all) |

  A grid not resident at once turns these waits into a hang (n144), NaN, or a silently wrong sum (n1536); an idle
  GPU hides it (`../gemm/small_m.md` §4). Where the tag is the same every call, the `torch.empty` workspace relies on
  the previous call's clear. `kernel_5/`, `kernel_6.py`, `kernel_7/` wait for no workgroup; their `torch.empty`
  scratch is right only while no leftover word equals the launch's tag.
- **24-bit partials** (n1280 m 56–112, 893 and the 2732 tail; n3584 m 21–56): at most 2⁻¹⁶ of each partial, about
  96 dB under it against a 45 dB bound (computed). Deterministic.
- **n1280's docstring is stale**: m 16–112 load into registers, m 2732 runs two workgroups a tile, m 16–48 keep fp32.
- **Code no measured size reaches**: n144's fallbacks; n1280's two-launch split; n1536's branches for m 897–1024,
  2817–4096 and 113–896 (K split 16 at m 113–224, 8 at 225–448); `kernel_8.py` builds an unlisted m on the next
  listed row (m 113–192 on the m 893 row: 44 workgroups); `kernel_5/`'s default for m 1057–1152.

## Mechanism

The six one-file texts, a kernel per m (`kernel_5/` and its N 1536 deliveries: above). Shared:

- **`mfma_f32_16x16x32_bf16` into fp32** (n768 at m 7: `mfma_f32_4x4x4bf16_1k`).
- **At m ≤ 112 K is split S ways across workgroups** (S 14 or 7 in n144, 16 in n768 and n1280, 8 in n1536, 7 in
  n2112, 4 in n3584), mostly also across waves; n768 m 7, n1280 m 8, n3584 m 7 and 14 split K only across waves.
  fp32 (or 24-bit, `_pack24` in n3584: four values in three dwords, the tag in the fourth) partials go to a
  `torch.empty` workspace, folded in the launch in split order, rounded once (`../gemm/small_m.md` §4,
  `../gemm/correctness.md` §8). No atomics on data.
- **Hand-off**: partials stored `sc1` or `sc0 sc1`, `vmcnt(0)`, then a flag; waiters poll with `sc1` loads (n144:
  agent-scope atomic 64-bit loads). n3584 uses no cache bits: all splits of a tile meet in one XCD's L2.
- **Splits placed on XCDs** (`../gemm/schedule_and_locality.md` §2): split-major runs per XCD (n144, n2112 and n1280
  at m 893), a contiguous eighth of K per XCD (n768), or all four splits of a tile on one XCD (n3584):

  ```python
  j = bid // XCDS  # XCDS = 8, KS the number of K splits
  ks = j % KS
  n_tile = (j // KS) * XCDS + bid % XCDS
  ```
- **A per-m configuration table**, compiled in a `functools.cache` function on a size's first call.

| | m ≤ 112 | m 893 | m 2732 | m 9397 | m 16384 |
|---|---|---|---|---|---|
| n144 | 9 strips of 16 columns × 16–48 rows; 4 waves split K; S 14 (7 at m 112); operands straight from global into registers; 126 or 252 workgroups; split S−1 folds | one 32-row tile spans all 144 columns, S 8; async DMA into a 4-stage LDS ring; 224 workgroups; every split waits for all, owners fold | 80 rows, S 7; 245 | 160 rows, S 4; 236 | 128 rows, S 2; 256 |
| n768 | m 7: 3 columns per workgroup, K over 8 waves, 256 workgroups, no cross-workgroup split. m 14–98: (16–112) × 48 tiles, 7 waves split K inside, S 16, 256 producers + 24–168 appended reducer workgroups with one reducer wave per 16×16 sub-tile; operands straight into registers | – | – | – | – |
| n1280 | m 8: 16×8 tiles, K over 7 waves with a private 6-slot ring each, 160 workgroups. m 16–112: (16–112) × 80 tiles, 7 waves split K, S 16, appended reducers; operands straight into registers | 128×256, S 7, 245 producers + 140 reducers, 24-bit planes | 128×256: an owner computes K 0–3711, a tail workgroup the rest and publishes a 24-bit partial the owner adds; 256 workgroups | 192×256 unsplit; 245 | 256×320 unsplit; 256 |
| n1536 | (16–112) × 48, 3 waves, S 8, 256 workgroups; m ≤ 48: (value, tag) pairs per output; m 56–112: fp32 planes + one tagged flag per split; every workgroup folds its share | 112×192, 12 waves, S 4; 256 | 176×192, S 2, each XCD one K half; 256 | 224×256 unsplit; 252 | 256×192 unsplit; 512 |
| n2112 | 16–128 × 64, 2–4 waves, S 7; last split at m 8–32 (231 workgroups); appended reducers at m 40–112 (363–429); B `nt` | 192×192, 8 waves, S 4, each split folds a quarter; 220 | 128×192 unsplit; 242 | 416×192 unsplit; 253 | persistent: 256 workgroups, two rounds of 384×192 and 320×192 |
| n3584 | m 7, 14: 256 workgroups of 14 columns, K over 4 waves, no cross-workgroup split. m 21–98: 56 tiles of 64 columns × S 4 = 224 workgroups; each wave owns 16 columns, so no in-workgroup fold; split s folds rows s·⌈m/4⌉… of the tile from planes laid out on whole 128-byte lines, its own rows from LDS; m 21–56 poll tags stored inside 24-bit-packed partials, m 70–98 per-reader flags | – | – | – | – |

At m ≥ 893 A and B go by buffer→LDS DMA into XOR-swizzled rings (`../gemm/datapath.md` §2, §5); n1280's 8-wave loop
raises `s_setprio` around its first K step's MFMAs (`../gemm/mainloop.md` §2).

**What each part bought** (each kept step timed beside the one before):
n144 in-launch fold +5.3–94.0% at m ≤ 112, all changes off +26.2–148.8% *(field, E7)*; n768 6.4–9.7 µs against
aiter's 10.4–14.8 on its own bench *(field, E8)*; n1280 in-launch reducers +5.2–33.0% at m 16–112, one-round re-tiles +10.0% / +23.0% at m
9397 / 16384, owner + tail +5.0% at m 2732 (off: m 16384 unchanged *(field, E26)*) *(field, E9)*; n1536 dispatch-
tagged single-launch fold +33.9–84.9% at m ≤ 112 *(field, E10)*; n2112 flag-gated fold +39.1–82.2% at m ≤ 112, split-major XCD
order +22.8% at m 893 *(field, E11)*; n3584 224-workgroup split +15.1–76.1%, all off +23.2–125.2% *(field, E12)*.

## Code

### 1. A fold in which no split waits: one launch tag per (tile, wave) slot (N 2048 × K 7168, m 16–128)

`kernel_1.py`, its m 16–128 path: after its plane and `vmcnt(0)` each wave stores this launch's tag into its split's
slot, reads all `S` slots once, and folds only where every tag is this launch's (`../gemm/wait_free_fold.md` § Folding
without a counter: launch-tagged slots; `../flydsl/gemm.md` § wait_free_fold How to write it).

```python
tag = std_arith.XOrIOp(did, qrot).result  # 64 bits, new in every launch
tag_lo = std_arith.TruncIOp(T.i32, tag).result
tag_hi = std_arith.TruncIOp(T.i32, std_arith.ShRUIOp(tag, _i64c(32)).result).result
grp_i32 = fx.Index(SLOT_BASE // 4) + (fx.Index(tile) * W + fx.Index(wid)) * SLOT_WORDS
tagv = _vector.FromElementsOp(T.vec(2, T.i32), [tag_lo, tag_hi]).result
buffer_store(tagv, ws_rsrc, grp_i32 + fx.Index(s_idx) * 2, cpol=CPOL_SYS)  # this split's slot
```

Not this: a split that polls another split's flag until it appears, as every fold in the table under
§ Counter-signals does; with part of the grid not resident that ends in a hang, NaN or a wrong sum.

## Result

One-run ratio bounds (Evidence); the last column is a repeat (for n1280 an earlier one, ruler not stated) on FlyDSL
0.3.2, aiter dbd8bf5's pin, not the image's 0.3.4.1 (read from the setup, not a run's log;
`../pitfalls/measured_a_different_build.md`) *(field, E19)*.

| Kernel | m ≤ 112 | m 893 | m 2732 | m 9397 | m 16384 | ≥ 1.03 in one run | ≥ 1.03 in the repeat |
|---|---|---|---|---|---|---|---|
| n144 *(field, E1)* | 1.695–2.000 | 1.420 | 1.300 | 1.535 | 1.271 | 17 of 17 | 17 of 17 |
| n768 *(field, E2)* | 1.272–2.000 | – | – | – | – | 11 of 11 | 11 of 11 |
| n1280 *(field, E3)* | 1.277–2.000 | 1.309 | 1.188 | 0.962 | 1.096 | 14 of 15 | 14 of 15 |
| n1536 *(field, E4)* | 1.150–1.521 | 1.594 | 1.173 | 0.956 | 0.976 | 15 of 17 | 15 of 17 |
| n2112 *(field, E5)* | 1.059–1.697 | 1.635 | 1.044 | 1.034 | 1.269 | 17 of 17 | 15 of 17 |
| n3584 *(field, E6)* | 1.229–2.000 | – | – | – | – | 11 of 11 | 11 of 11 |

As delivered (stored, one run): n3584 (`kernel_4.py`) 1.026–1.222, 7 of 11 under 1.05 *(field, E28)*; n2112
(`kernel_8.py`) 0.853–1.188, 14 of 17 *(field, E29)*; n144 0.971–1.931 (5 of 17), n1536 0.898–1.398 (8 of 17), n1280
0.917–1.591 (1 of 15) *(field, E30, E32)*; sizes in § Counter-signals.

## N 1024 and 2048 × K 7168 at m 1–128: the same in-workgroup ring, and a fold that does not wait

Built for m 1, 2, 4, …, 128; 256 workgroups at every size; all 8 sizes of each read ≥ 1.03 over aiter, in a separate
run too *(field, E13, E14, E27)*: N 1024 1.069–1.466 (highest at m 1, the GEMV), N 2048 1.114–1.224.

- **N 1024, m 1, 2**: a GEMV from the N 1024 × K 4096 kernel ([bf16_k4096_splitk_hgemm.md](bf16_k4096_splitk_hgemm.md)):
  a wave per output column, lanes split K, every 16 B load issued before the first `v_dot2_f32_bf16`, then a 6-step
  `ds_bpermute` butterfly.
- **N 1024, m 4–128**: n1280's m 8 per-wave ring: four waves of 1792 K, each a private XOR-swizzled LDS ring (8, 6,
  6, 6, 6, 4 slots at m 4–128), waiting only on its own `vmcnt`, no `s_barrier` in the K loop; tiles 16×4 (m 4, 8),
  two 8-row M-blocks × 8 (m 16), 16×8, 16×16, 32×16 (m 32–128); partials folded in wave order through the dead ring.
  From m 16 workgroup p starts at K line p·r mod 28 (r = 1, or 27 at m 128). Kernarg preload reaches only A's pointer.
- **N 2048, m 1–8**: the whole-K ring of the N 2048 × K 4096 kernel, 16×8 tiles, 10 slots a wave.
- **N 2048, m 16–128**: K split four ways across workgroups (splits 8 ids apart), tiles 16×32 to 64×64, the
  tagged-slot fold of § Code 1: no workgroup waits; two waves that fold a fragment write the same bytes.

As delivered both store less at every size but N 2048's m 2 *(field, E32)*; `kernel_1.py`: 1.011, 0.999, 0.961, 0.894
at m 16–128 (estimated baseline 8.0, 8.9, 10.8, 12.7 µs), where E14 read 1.114, 1.180, 1.154, 1.224; N 1024 0.913,
0.902, 0.825 at m 32–128. To try: `kernel_2.py`'s counter-word fold stores 8.44 µs at m 28, 10.6 at m 56 and 13.5 at
m 126 *(field, E28)*; it has no row for m 32, 64, 128.

Counter-signals:
- **The slots are read before this call writes them** (`torch.empty`): right only while no leftover word equals this
  launch's tag. Every stress try matched the call alone *(field, E15)*; not checked: a full decode graph, dispatch-id
  wraparound, a garbage word equal to the tag.
- **N 2048 splits K across workgroups from m 16**: at m 8 a 4-way split read 7.71 µs against 7.00 whole-K
  *(field, E18)*. **The GEMV stops at m 2**: it lost to the ring at m 4 *(field, E16)*. **No K-start rotation at m ≤
  8** (N 1024): 5.27–5.34 µs against 5.246 unrotated at m 4; at m 8 the unrotated 6-slot ring's 5.793 beat the best rotation,
  5.856 *(field, E17)*.
- **Fallback** to `torch.matmul` outside the tables. At N 384 a split won at m 8 (§ N 384); why was not measured.

## N 384 × K 7168 at m 7–256 (DeepSeek-V4-Pro's router): N 1024's ring on narrower tiles, a tagged fold at m 256

One kernel (5.25 MiB of weight) for 21 of the 27 router sizes at TP8: m = 7 × b to 224, and 256; other m go to
`torch.matmul` (m 512, 1024, 4096: a second text, § Counter-signals). Rows tuned at m 1, 2, 4, …, 256, then raced
over a few candidates per m (`../gemm/autotune.md` §2).

- **m 7–154**: N 1024's per-wave ring on tiles narrow enough for 144–240 workgroups in one round (16×2 at m 7,
  8-row M-blocks × 4–16 columns at m 14–70, 16×16 at m 84–154); XCD-blocked order at m 42, 84, 126.
- **m 168–256**: m 256's split grid: 32×64 tiles, 8 M-tiles whatever m (rows past m read zero), K split 4 ways, 48
  tiles × 4 splits, each XCD a 2 × 3 block of tiles with all their splits. Each lane stores two 16 B slots per
  fragment (two fp32 sums beside a 64-bit `dispatch.id` · H1 + `queue.ptr` · H2 tag, `../gemm/wait_free_fold.md`
  § How to write it, step 5), waits `vmcnt(0)`, reads the other splits' slots and writes the split-ordered sum where
  all tags match. No workgroup waits.

Kept steps *(field, E20)*: XCD-blocked order m 256 +17.2%; kernarg preload +0.3–1.4%, noise floor 0.4% (`../flydsl/gemm.md` § small_m
§6; `../flydsl/language/limits.md` § By design); the m 256 split with the 2 × 3 block 9.44–9.47 → 8.48–8.50 µs (on 3
ring slots 8.55 with 2 × 3, 11.17 with 1 × 6) *(field, E21)*. Fewer workgroups lost at m 35, 70, 140, 154: 120 read
1.07–1.13, 216–240 read 1.23–1.26 *(field, E25)*. Result: 1.142–1.360 over aiter (16 rounds) *(field, E22)*; as delivered (`kernel_6.py`) 0.923–1.154, under
1.05 at twelve sizes *(field, E31)*. Every stress try matched the call alone *(field, E24)*.

Counter-signals:
- **m 7–224 rows come from rows tuned at other m and a short race**, not step-by-step tuning at those m.
- **m 168–224 compute 256 rows** (12–34% of the MFMA work on zero rows); still faster than whole-K tiles *(field, E25)*.
- **Not kept or not raced**: one K split per XCD at m 128 read 6.43 µs against 6.92 *(field, E21)*; N 2048's split-K
  builder (split 8, one wave, 192 workgroups) read 4.38–4.44 µs at m 1 and 4.56 at m 8 *(field, E23)* and measured
  1.247 at m 8 against this kernel's earlier 1.205, each on its own *(field, E22)*; not raced at m 7 and 14.
- **Tags in a `torch.empty` workspace**, as N 2048's: right only while no leftover word equals the tag; a slot seen
  half written (new tag, old sums) would be wrong, and no test forces that.

## Evidence

"One-run ratio bound" is a lower bound of the CUDA-graph time ratio aiter / kernel per size, capped at 2.000, from
one run on MI355X.

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n144: m 8 1.994, 12 2.000, 16 2.000, 24 2.000, 32 2.000, 40 1.995, 48 2.000, 56 1.965, 60 2.000, 64 1.999, 80 1.871, 96 1.795, 112 1.695, 893 1.420, 2732 1.300, 9397 1.535, 16384 1.271
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n768: m 7 2.000, 14 1.712, 21 1.550, 28 1.573, 35 1.445, 42 1.440, 49 1.336, 56 1.347, 70 1.272, 84 1.619, 98 1.495
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n1280: m 8 2.000, 16 1.589, 24 1.412, 32 1.453, 40 1.277, 48 1.302, 56 1.622, 64 1.614, 80 1.470, 96 1.352, 112 1.387, 893 1.309, 2732 1.188, 9397 0.962, 16384 1.096
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n1536: m 8 1.150, 12 1.173, 16 1.180, 24 1.238, 32 1.287, 40 1.278, 48 1.313, 56 1.272, 60 1.269, 64 1.284, 80 1.466, 96 1.521, 112 1.326, 893 1.594, 2732 1.173, 9397 0.956, 16384 0.976
- E5 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n2112: m 8 1.059, 12 1.119, 16 1.109, 24 1.582, 32 1.226, 40 1.587, 48 1.346, 56 1.556, 60 1.427, 64 1.446, 80 1.406, 96 1.697, 112 1.547, 893 1.635, 2732 1.044, 9397 1.034, 16384 1.269
- E6 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-run ratio bound] n3584: m 7 1.306, 14 1.229, 21 1.541, 28 1.535, 35 1.627, 42 1.619, 49 1.531, 56 1.763, 70 2.000, 84 1.486, 98 1.685
- E7 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n144: one-kernel fold +62.0, 88.7, 94.0, 77.8, 77.0, 57.4, 60.3, 47.2, 48.1, 49.6, 13.9, 7.3, 5.3% at m 8–112 (recorded); LDS-staged large-m loop +32.4, 48.4, 61.6, 66.2% at m 893–16384 (recorded); XCD remap + hand-off +2.4–25.9% at m ≤ 112, +1.1–11.9% at m ≥ 893 (recorded); spread fold +6.1, 12.3, 17.7, 3.0% at m 893–16384 (recorded); all off +26.2–148.8%
- E8 [2026-10, gfx950, FlyDSL 0.3.2, N=?, the tuning run's own bench, timer not stated] n768 per size, aiter → kernel: m 7 14.48 → 6.41 µs, 14 11.33 → 6.70, 21 10.54 → 6.83, 28 10.94 → 6.96, 35 10.47 → 7.23, 42 10.77 → 7.36, 49 10.41 → 7.71, 56 10.71 → 7.86, 70 10.76 → 8.46, 84 14.84 → 9.16, 98 14.75 → 9.70; the ablation record holds per-step means only
- E9 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n1280: in-launch reducers +5.2–33.0% at m 16–112 (recorded); re-tiles +10.0 / +23.0% at 9397 / 16384 (recorded); XCD remap + 8-wave pipe +5.1 / +7.1% at 893 / 2732; owner + tail +5.0% at 2732; load order +9.4, 2.7, 2.8, 3.1, 2.1% at m 16–48; 24-bit packing arm failed
- E10 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n1536: single-launch fold +33.9–84.9% at m ≤ 112 (recorded); XCD-grouped order + tiles +17.6, 19.2, 3.6, 17.3% at m 893–16384 (recorded); 256 flagged workgroups +4.2–15.6% at m ≤ 112 (recorded); 12-wave split tiles +20.7 / +8.2% at 893 / 2732
- E11 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n2112: pipelined kernel + fold +39.1–82.2% at m ≤ 112 (recorded); reducer workgroups +3.9, 3.7, 4.7, 4.7, 5.1, 6.1, 6.9, 9.8% at m 40–112 (recorded); split-major order +22.8% at 893; per-XCD tiles +7.3, 18.1, 4.4% at 2732, 9397, 16384 (recorded); larger tiles +8.3 / +10.5% at 9397 / 16384
- E12 [2026-10, gfx950, FlyDSL 0.3.2, N=?, paired bench of each step against the version before it; remeasured steps 3 pairs] n3584: K-split kernel +15.1–76.1% (recorded); reduce-scatter +4.6, 1.4, 2.0, 2.7, 1.5, 2.1, 7.8, 11.9, 11.3% at m 21–98; `nt` B + A first +2.9–6.4% (recorded); columns over waves +2.7–4.5% at m 21–98 (recorded); whole-line planes +0.3–1.4%; all off +23.2–125.2%
- E13 [2026-11, gfx950, FlyDSL 0.3.2, N=16, one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays with L2 flushed before each call, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd] N 1024 × K 7168, measured on the build before the last, whose one difference was `torch.cuda.current_stream()` without `a.device`: 1.466, 1.323, 1.305, 1.203, 1.225, 1.071, 1.129, 1.069 at m 1, 2, 4, 8, 16, 32, 64, 128; accuracy passed
- E14 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the ruler of E13] N 2048 × K 7168: 1.183, 1.184, 1.199, 1.159, 1.114, 1.180, 1.154, 1.224 at m 1, 2, 4, 8, 16, 32, 64, 128; accuracy passed
- E15 [2026-11, gfx950, FlyDSL 0.3.2, N=20, eager and op-level CUDA-graph stress on one MI355X, each try compared byte for byte with an eager call alone] N 1024 × K 7168 (the build of E13) and N 2048 × K 7168, every size: streams limited to 16 and 64 CUs; a second concurrent call on the same inputs; one captured graph replayed on the same inputs, 20 tries each; one graph replayed 24 times with three input sets rotated into its buffers; two calls at once on two streams with different inputs, unrestricted and both on the same 64 CUs, 20 tries each: 0 tries differ
- E16 [2026-11, gfx950, FlyDSL 0.3.2, N=?, per-kernel times of CUDA-graph replays with L2 flushed before every call, a configuration sweep; readings per configuration not recorded] N 1024 × K 7168: m 1 GEMV 4.48 against the ring (4 waves, 4 columns, 8 slots) 5.02 µs; m 2 two-row GEMV 4.89 against 5.13; m 4 ring 5.13 against the GEMV 7.32
- E17 [2026-11, gfx950, FlyDSL 0.3.2, N=7, per-kernel times of CUDA-graph replays with L2 flushed before each call, medians of 7 readings] N 1024 × K 7168 ring: m 4 rotated starts (multipliers 1, 3, 5, 9, 13 and two other forms) 5.27–5.34 against 5.246 µs unrotated; m 8 first form 5.86–6.01 against 5.985 unrotated, best rotation (1, 8) 5.856 against the unrotated 4-wave, 4-column, 6-slot ring 5.793
- E18 [2026-11, gfx950, FlyDSL 0.3.2, N=5, per-kernel times of CUDA-graph replays with L2 flushed before every call, median of 5 readings, one measurement per configuration] N 2048 × K 7168 m 8: split 4 across workgroups 7.71 against the whole K in one workgroup 7.00 µs
- E19 [2026-11, gfx950, FlyDSL 0.3.2 (the pin of aiter dbd8bf5, installed over the image for these runs; read from the runs' setup, not from a log), N=1, repeat measurements; the latest on the ruler of E13] sizes at or above 1.03 in the latest repeat: n144 17 of 17, n768 11 of 11, n1536 15 of 17 (not m 9397, 16384), n2112 15 of 17 (not m 9397, 16384), n3584 11 of 11; n1280 14 of 15 (not m 9397) from an earlier repeat, ruler not stated
- E20 [2026-11, gfx950, FlyDSL 0.3.2, N=3–4 pairs, paired bench on per-kernel times of CUDA-graph replays, each kept step timed beside the step before it] N 384 × K 7168, per size at m 1, 2, 4, 8, 16, 32, 64, 128, 256: the port of N 1024's kernel with narrowed tiles, over the starting `torch.matmul`: 2.023, 1.973, 1.921, 1.790, 2.301, 2.220, 1.487, 1.535, 1.161; the XCD-blocked order at m 64–256 and 16×2 tiles at m 8: 1.014, 1.011, 1.001, 1.076, 1.000, 1.000, 1.025, 1.040, 1.172; the kernarg preload: 1.004, 1.009, 1.003, 1.003, 1.014, 1.014, 1.013, 1.006, 1.006; the split across workgroups at m 256: 0.981, 0.991, 1.000, 1.001, 1.001, 1.003, 1.001, 1.000, 1.114
- E21 [2026-11, gfx950, FlyDSL 0.3.2, N=2–3 readings per arm, each a median of 5 calls on per-kernel times of CUDA-graph replays with L2 flushed before every call, interleaved with the kept kernel] N 384 × K 7168 m 256: the kept whole-K path (XCDs split 2 ways along M) 9.44–9.47 µs; split 4 across workgroups, 32×64 tiles, 2 ring slots, XCDs split 4 ways along M: 8.48–8.50; with 3 slots, XCDs split 4 / 8 ways along M (2 × 3 / 1 × 6 tiles per XCD): 8.55 / 11.17; without the XCD block (64×32 tiles, three tries), the split at m 256 paired against the kept kernel: 1.025, 1.045, 1.044, each below the bar for keeping a step; m 128: the kept whole-K path 6.92–6.95, split 4 with one K slice per XCD on 32×32 tiles 6.43; m 8: the kept ring 4.684; the paired bench's noise floor 0.0043
- E22 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the ruler of E13, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd, each kernel measured on its own] N 384 × K 7168 at m 7, 14, 21, 28, 35, 42, 49, 56, 70, 84, 98, 112, 126, 140, 154, 168, 182, 196, 210, 224, 256: 1.297, 1.283, 1.285, 1.303, 1.264, 1.142, 1.227, 1.251, 1.237, 1.154, 1.248, 1.260, 1.322, 1.273, 1.236, 1.184, 1.260, 1.225, 1.258, 1.321, 1.360; its earlier build at m 1, 2, 4, …, 256: 1.244, 1.250, 1.251, 1.205, 1.269, 1.316, 1.296, 1.327, 1.359; a kernel built on N 2048's split-K builder at every m, not kept: 1.245, 1.238, 1.253, 1.247, 1.280, 1.223, 1.224, 1.318, 1.333; all accuracy passed
- E23 [2026-11, gfx950, FlyDSL 0.3.2, N=1–2 readings per configuration, the run's own timing (timer not recorded)] N 384 × K 7168 with N 2048's builders ported: the whole-K ring (16×8 tiles, 48 workgroups), best of four rows, m 1 / 8: 5.55 / 6.09 µs; the split-K builder, one wave per workgroup, split 8 on 16×16 tiles (192 workgroups), 14 ring slots: m 1 4.38 and 4.44, m 8 4.56; split 7, 16 slots: 4.41 / 4.50
- E24 [2026-11, gfx950, FlyDSL 0.3.2, N=3–24 (3 tries for each of a stream limited to 16 CUs, a stream limited to 64 CUs and a second call on the same inputs; 24 graph replays; 20 tries for each of the two two-stream conditions); each byte-compared with the call alone] N 384 × K 7168 at all 21 sizes: a stream limited to 16 CUs, one limited to 64 CUs and a second call on the same inputs, 3 tries each, 0 differ; one captured graph replayed 24 times with three input sets (outputs differ between sets) rotated into its buffers, 0 differ; two calls at once on two streams with different inputs, unrestricted and both on the same first 64 CUs, 20 tries each, 0 differ
- E25 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the ruler of E13, each build measured on its own] rows of the same kernel at the 21 sizes: 120 workgroups at m 35, 70, 140, 154 (8-row × 16, 16×16, 32×16, 32×16 tiles): 1.069, 1.132, 1.067, 1.002 (0.995 in another run); 216–240 workgroups (8-row × 8, 8-row × 16, 16×16, 16×16): 1.262, 1.240, 1.255, 1.227; m 168, 182, 196, 210, 224 with 32×16 whole-K tiles (144–168 workgroups): 1.080, 1.106, 1.095, 1.105, 1.077; on m 256's split grid: 1.191, 1.262, 1.227, 1.257, 1.330
- E26 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=20, per-kernel times of CUDA-graph replays with L2 flushed, arms in random order] n1280 with the owner + tail split switched off in its m 2732 row against the final kernel: m 16384 time ratio 0.999 (95% interval 0.998–1.000), the same final ISA and bitwise-identical output
- E27 [2026-11, gfx950, FlyDSL 0.3.2, N=?, a separate run; ruler not stated in the record] N 1024 × K 7168: 1.385, 1.325, 1.296, 1.201, 1.219, 1.050, 1.111, 1.066 at m 1, 2, 4, 8, 16, 32, 64, 128; N 2048 × K 7168: 1.187, 1.173, 1.194, 1.161, 1.111, 1.165, 1.140, 1.218 at the same m; all 8 sizes of each at or above 1.03; accuracy passed at each
- E28 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of three kernels as of this month, one run per kernel; the ruler's settings and the baseline's version are not stored with the values] baseline aiter's tuned bf16 GEMM; m: speedup (µs). `kernel_4.py` (n3584 as delivered, 11 sizes, 7 below 1.05): 7: 1.131 (9.81); 14: 1.041 (11.0); 21: 1.062 (11.0); 28: 1.047 (11.3); 35: 1.045 (11.9); 42: 1.04 (12.3); 49: 1.026 (12.8); 56: 1.032 (13.2); 70: 1.222 (14.1); 84: 1.042 (14.9); 98: 1.165 (15.8). `kernel_2.py` (N 2048 × K 7168, 20 sizes, 19 below 1.05): 7: 1.133 (6.97); 14: 1.021 (7.86); 21: 1.018 (8.16); 28: 1.033 (8.44); 35: 0.969 (9.03); 42: 0.968 (9.37); 49: 1.003 (10.2); 56: 0.995 (10.6); 70: 1.002 (11.6); 84: 0.973 (12.1); 98: 0.953 (12.5); 112: 0.931 (13.1); 126: 0.938 (13.5); 140: 1.035 (14.4); 154: 0.99 (14.7); 168: 0.999 (15.5); 182: 1.016 (15.8); 196: 0.933 (17.1); 210: 1.031 (17.2); 224: 1.002 (17.9). `kernel_3.py` (N 896 × K 7168, fp32 out, 16 sizes): 2: 2.649 (4.78); 4: 2.624 (4.85); 6: 2.534 (5.03); 8: 2.444 (5.24); 10: 2.029 (5.4); 12: 2.034 (5.51); 14: 2.03 (5.59); 16: 2.021 (5.66); 18: 2.224 (5.98); 20: 2.128 (6.22); 22: 2.108 (6.34); 24: 1.71 (6.4); 26: 1.698 (6.53); 28: 1.704 (6.62); 30: 1.693 (6.78); 32: 1.676 (6.88). The accuracy check stored with every size reads passed
- E29 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (0.4.2 for the m 600–4712 text; the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of six kernels as of this month, one run per kernel; the ruler's settings and the baseline's version are not stored with the values] baseline aiter's tuned bf16 GEMM; m: speedup (µs). N 2112 × K 7168. `kernel_5/` (14 sizes, 10 below 1.05): 8: 0.982 (8.16); 16: 0.983 (8.4); 24: 0.936 (9.01); 40: 0.936 (9.85); 48: 0.893 (9.99); 56: 0.906 (10.7); 64: 0.872 (10.9); 80: 0.971 (11.7); 96: 0.985 (12.2); 128: 0.948 (14.0); 144: 1.21 (15.0); 160: 1.054 (16.5); 224: 1.134 (20.0); 384: 1.448 (25.7). Its second delivery (54 sizes, 10 below 1.05): 148: 1.056 (16.1); 152: 1.038 (16.2); 156: 1.033 (16.5); 164: 0.961 (19.6); 168: 0.97 (19.7); 172: 0.98 (19.7); 176: 0.992 (19.6); 180: 1.006 (19.6); 184: 1.022 (19.6); 188: 1.034 (19.7); 192: 1.036 (19.7); 196: 1.112 (19.7); 204: 1.122 (19.7); 208: 1.128 (19.8); 212: 1.136 (19.8); 216: 1.136 (19.8); 220: 1.143 (19.9); 228: 1.082 (21.3); 232: 1.082 (21.3); 236: 1.083 (21.3); 244: 1.102 (21.3); 248: 1.106 (21.3); 252: 1.113 (21.3); 256: 1.114 (21.4); 260: 1.426 (24.5); 264: 1.454 (24.4); 268: 1.474 (24.3); 272: 1.471 (24.7); 276: 1.509 (24.3); 280: 1.498 (24.7); 284: 1.524 (24.4); 288: 1.516 (24.6); 292: 1.41 (24.3); 296: 1.391 (24.7); 300: 1.419 (24.3); 304: 1.417 (24.7); 308: 1.445 (24.5); 312: 1.437 (24.8); 316: 1.477 (24.4); 320: 1.461 (24.8); 324: 1.523 (24.2); 328: 1.531 (24.4); 332: 1.536 (24.4); 340: 1.423 (24.5); 344: 1.422 (24.5); 348: 1.415 (24.7); 352: 1.42 (24.7); 356: 1.435 (24.6); 360: 1.471 (24.3); 364: 1.483 (24.3); 368: 1.501 (24.4); 372: 1.509 (24.5); 376: 1.515 (24.6); 380: 1.515 (24.8). `kernel_8.py`, n2112 as delivered (17 sizes, 14 below 1.05): 8: 1.003 (7.98); 12: 1.024 (7.99); 16: 1.014 (8.18); 24: 0.974 (8.74); 32: 0.979 (8.92); 40: 0.991 (9.38); 48: 0.995 (9.52); 56: 1.004 (9.92); 60: 0.962 (9.83); 64: 0.978 (9.83); 80: 1.044 (10.9); 96: 1.067 (11.3); 112: 0.986 (12.5); 893: 1.188 (38.7); 2732: 1.105 (80.8); 9397: 0.853 (219.0); 16384: 0.88 (382.0). The later text of `kernel_5/`'s family (3 sizes, 1 below 1.05): 600: 1.194 (37.8); 1030: 1.049 (48.3); 4712: 1.524 (111.0). The per-shape entry for m 80–336 (7 sizes, 4 below 1.05): 80: 0.969 (11.8); 100: 0.904 (13.0); 120: 0.878 (14.8); 160: 0.994 (17.4); 200: 1.121 (19.6); 240: 1.123 (20.6); 336: 1.474 (25.4). The text of `kernel_2/` of bf16_n3648_k7168_tile_classes (7 sizes, 6 below 1.05): 4: 1.122 (7.22); 8: 1.017 (7.94); 16: 1.019 (8.12); 24: 0.984 (8.69); 32: 0.991 (8.87); 48: 0.974 (9.79); 64: 0.969 (10.7). The accuracy check stored with every size reads passed
- E30 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of eight kernels as of this month, one run per kernel; the ruler's settings and the baseline's version are not stored with the values] baseline aiter's tuned bf16 GEMM; m: speedup (µs). N 1536 × K 7168. The four-file family's delivery for m 8–384 (12 sizes, 9 below 1.05): 8: 1.058 (6.54); 16: 1.008 (6.93); 24: 0.939 (7.92); 32: 0.877 (8.66); 40: 0.851 (9.05); 48: 0.87 (9.25); 64: 0.89 (9.51); 96: 1.045 (10.6); 128: 1.0 (11.9); 192: 1.14 (14.6); 256: 0.932 (16.3); 384: 1.207 (19.2). The same text for m 144 (1 size): 144: 1.059 (12.9). The same text for m 105–480 (53 sizes, 8 below 1.05): 105: 0.994 (11.2); 110: 0.993 (11.4); 115: 0.993 (11.5); 125: 1.006 (11.8); 245: 0.925 (16.2); 250: 0.927 (16.3); 255: 0.928 (16.3); 260: 1.065 (18.6); 265: 1.07 (18.7); 270: 1.063 (18.7); 275: 1.07 (18.8); 280: 1.075 (18.9); 285: 1.075 (19.0); 290: 1.043 (19.1); 295: 1.054 (19.1); 300: 1.059 (19.2); 305: 1.065 (19.2); 310: 1.07 (19.3); 315: 1.082 (19.3); 320: 1.077 (19.3); 325: 1.172 (19.1); 330: 1.168 (18.9); 335: 1.158 (18.8); 340: 1.189 (18.7); 345: 1.183 (18.7); 350: 1.174 (19.5); 352: 1.205 (18.8); 355: 1.202 (18.9); 356: 1.223 (18.9); 360: 1.209 (18.9); 365: 1.206 (19.0); 370: 1.21 (19.1); 375: 1.209 (19.2); 380: 1.211 (19.2); 385: 1.156 (20.8); 390: 1.155 (20.9); 395: 1.161 (20.9); 400: 1.151 (21.0); 405: 1.143 (20.9); 410: 1.139 (21.1); 415: 1.149 (21.1); 420: 1.15 (21.2); 425: 1.16 (21.1); 430: 1.159 (21.2); 435: 1.165 (21.2); 440: 1.163 (21.2); 445: 1.166 (21.3); 450: 1.143 (21.4); 455: 1.145 (21.5); 460: 1.143 (21.6); 465: 1.148 (21.8); 470: 1.141 (22.0); 480: 1.133 (22.3). Its delivery for m 1–8192 (18 sizes, 12 below 1.05): 1: 1.063 (6.23); 2: 1.063 (6.27); 3: 1.065 (6.32); 4: 1.041 (6.45); 6: 1.049 (6.55); 10: 1.03 (6.71); 14: 1.016 (6.87); 22: 0.948 (7.72); 30: 0.921 (8.2); 48: 0.871 (9.06); 64: 0.898 (9.56); 100: 0.973 (11.3); 160: 1.008 (13.5); 240: 0.904 (16.7); 475: 1.132 (22.7); 1030: 1.525 (37.2); 4100: 1.222 (79.7); 8192: 0.987 (127.0). Its delivery for m 1–16384 (18 sizes, 7 below 1.05): 1: 1.057 (6.2); 16: 1.003 (7.02); 120: 0.876 (13.2); 475: 1.091 (23.3); 1030: 1.508 (37.8); 1536: 1.387 (42.9); 2000: 1.239 (46.5); 2100: 1.173 (49.6); 3000: 1.229 (60.1); 4000: 1.202 (73.9); 4100: 1.236 (78.0); 6144: 1.07 (96.9); 6232: 1.063 (102.0); 8000: 0.965 (123.0); 10240: 0.961 (150.0); 12288: 0.992 (178.0); 16000: 0.962 (246.0); 16384: 0.987 (246.0). n1536 as delivered, one file (17 sizes, 8 below 1.05): 8: 1.089 (6.43); 12: 1.078 (6.5); 16: 1.071 (6.6); 24: 1.063 (6.98); 32: 1.06 (7.18); 40: 1.033 (7.8); 48: 1.024 (8.0); 56: 0.929 (8.78); 60: 0.932 (8.86); 64: 0.948 (8.8); 80: 1.15 (9.46); 96: 1.118 (9.77); 112: 1.027 (11.0); 893: 1.398 (28.1); 2732: 1.083 (63.0); 9397: 0.898 (154.0); 16384: 0.92 (264.0). The per-shape entry for m 80–336 (7 sizes, 6 below 1.05): 80: 1.003 (11.0); 100: 0.936 (11.7); 120: 0.975 (12.0); 160: 0.973 (14.0); 200: 0.869 (16.3); 240: 0.902 (16.5); 336: 1.153 (20.0). The four-wave entry for m 4096–7688 (13 sizes, 5 below 1.05): 4096: 1.137 (77.5); 4624: 1.183 (83.9); 4632: 1.187 (83.8); 4696: 1.172 (87.0); 4704: 1.188 (86.8); 4712: 1.198 (86.5); 5120: 1.067 (87.6); 6144: 1.072 (98.5); 6232: 1.043 (105.0); 6240: 1.046 (105.0); 7672: 0.972 (122.0); 7680: 0.975 (122.0); 7688: 0.982 (123.0). The accuracy check stored with every size reads passed
- E31 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of four kernels as of this month, one run per kernel; the ruler's settings and the baseline's version are not stored with the values] baseline aiter's tuned bf16 GEMM; m: speedup (µs). N 384 × K 7168: `kernel_6.py` (21 sizes, 12 below 1.05): 7: 1.056 (4.61); 14: 1.09 (4.7); 21: 1.107 (4.97); 28: 1.154 (4.95); 35: 1.143 (5.2); 42: 1.043 (5.84); 49: 1.017 (5.8); 56: 1.045 (5.86); 70: 1.044 (6.06); 84: 0.96 (6.82); 98: 1.064 (6.93); 112: 1.058 (7.02); 126: 1.071 (6.98); 140: 0.982 (7.48); 154: 0.952 (7.88); 168: 0.923 (8.34); 182: 0.987 (8.41); 196: 0.94 (8.44); 210: 0.946 (8.45); 224: 0.964 (8.48); 256: 1.078 (8.54). The text for m 512–4096 (3 sizes, 1 below 1.05): 512: 1.079 (11.1); 1024: 0.918 (17.3); 4096: 1.057 (37.6). N 896 × K 7168, fp32 out: `kernel_7/` (49 sizes, 16 below 1.05): 1: 2.476 (5.08); 2: 2.465 (5.1); 3: 2.449 (5.17); 4: 2.449 (5.19); 5: 2.408 (5.27); 6: 2.354 (5.41); 7: 2.271 (5.59); 8: 2.215 (5.78); 9: 1.785 (6.05); 10: 1.85 (5.94); 11: 1.828 (6.01); 12: 1.824 (6.09); 13: 1.867 (6.09); 14: 1.835 (6.19); 15: 1.808 (6.32); 16: 1.776 (6.46); 17: 1.783 (7.5); 18: 1.795 (7.37); 19: 1.787 (7.5); 20: 1.789 (7.5); 21: 1.787 (7.51); 22: 1.787 (7.52); 23: 1.453 (7.52); 24: 1.457 (7.53); 25: 1.522 (7.15); 26: 1.516 (7.26); 27: 1.493 (7.44); 28: 1.477 (7.61); 29: 1.459 (7.75); 30: 1.445 (7.86); 50: 0.811 (9.1); 80: 0.809 (10.6); 120: 0.781 (12.4); 240: 1.078 (15.7); 475: 0.94 (21.3); 1030: 1.019 (27.8); 1536: 0.96 (36.1); 2000: 0.968 (40.9); 2100: 0.956 (44.2); 3000: 0.989 (51.0); 4000: 1.085 (58.0); 4100: 0.979 (65.7); 6144: 1.023 (80.2); 8000: 1.069 (88.0); 8192: 1.041 (91.6); 8300: 1.03 (98.4); 12288: 1.005 (120.0); 16000: 1.02 (151.0); 16384: 1.001 (150.0). Its second delivery (16 sizes, 10 below 1.05): 1: 2.429 (5.22); 16: 1.762 (6.46); 32: 1.428 (7.97); 40: 0.817 (8.68); 50: 0.938 (7.8); 64: 0.787 (9.7); 80: 0.92 (9.37); 96: 0.813 (11.4); 120: 0.802 (12.2); 160: 1.028 (14.4); 200: 1.236 (13.6); 240: 1.104 (15.5); 320: 0.991 (18.2); 400: 1.335 (17.1); 480: 1.004 (20.0); 1030: 1.025 (27.8). The accuracy check stored with every size reads passed
- E32 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of six kernels as of this month, one run per kernel; the ruler's settings and the baseline's version are not stored with the values] baseline aiter's tuned bf16 GEMM; m: speedup (µs). N 2048 × K 7168: `kernel_1.py` (8 sizes, 4 below 1.05): 1: 1.156 (6.75); 2: 1.411 (6.75); 4: 1.154 (6.83); 8: 1.075 (7.39); 16: 1.011 (7.95); 32: 0.999 (8.95); 64: 0.961 (11.2); 128: 0.894 (14.2). N 1024 × K 7168, m 1–128 (8 sizes, 4 below 1.05): 1: 1.338 (4.54); 2: 1.19 (5.02); 4: 1.14 (5.22); 8: 1.055 (5.72); 16: 1.034 (6.01); 32: 0.913 (7.42); 64: 0.902 (8.55); 128: 0.825 (11.8). N 1024 × K 7168, m 256–1024 (3 sizes, 1 below 1.05): 256: 0.95 (12.8); 512: 1.099 (17.9); 1024: 1.101 (25.1). N 512 × K 7168 (3 sizes, 2 below 1.05): 256: 1.048 (9.19); 512: 1.046 (12.0); 1024: 1.076 (16.5). n144 as delivered (17 sizes, 5 below 1.05): 8: 1.931 (4.53); 12: 0.971 (4.59); 16: 0.989 (4.58); 24: 1.042 (4.74); 32: 1.065 (4.73); 40: 1.212 (5.03); 48: 1.201 (5.32); 56: 1.163 (5.15); 60: 0.994 (5.28); 64: 0.999 (5.26); 80: 1.748 (5.68); 96: 1.73 (5.72); 112: 1.516 (6.57); 893: 1.462 (10.4); 2732: 1.228 (16.2); 9397: 1.154 (34.3); 16384: 1.093 (52.3). n1280 as delivered (15 sizes, 1 below 1.05): 8: 1.591 (6.93); 16: 1.576 (7.47); 24: 1.411 (7.91); 32: 1.466 (8.02); 40: 1.297 (8.72); 48: 1.311 (8.9); 56: 1.578 (9.46); 64: 1.574 (9.57); 80: 1.426 (10.5); 96: 1.324 (11.5); 112: 1.127 (12.4); 893: 1.228 (25.8); 2732: 1.127 (54.7); 9397: 0.917 (129.0); 16384: 1.05 (206.0). The accuracy check stored with every size reads passed
