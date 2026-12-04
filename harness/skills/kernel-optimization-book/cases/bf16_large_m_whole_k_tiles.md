---
title: "bf16 GEMM at m 256–4096, N 2048–28672 × K 512–2048 — whole-K MFMA tiles fed by LDS DMA rings on one round of 224–256 workgroups, persistent where the tiles outnumber the CUs, no split-K; plus four delivered texts of N 7168 × K 768–1792 and N 8192 × K 1024 for other m"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 256-1024", "M 2048-4096", "M 1-255 and above 4096 (the four texts for other m)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size", value: "1.164–1.816; all 5 sizes at or above 1.03", gpu: MI355X, workload: "N 7168 × K 512, m 256, 512, 1024, 2048, 4096", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size", value: "1.156–1.257 at m 256–1024; m 2048 (0.999) and 4096 (0.982) left to aiter", gpu: MI355X, workload: "N 6144 × K 1536, measured on an earlier build with the same kernel code, m 256, 512, 1024, 2048, 4096", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run per delivery", value: "0.974–1.248; 20 of 72 sizes under 1.05: m 2–16 (0.993–1.033), 120 (1.049), 204–256 (1.015–1.047), 480 (0.974); kernel time 4.55–15.9 µs", gpu: MI355X, workload: "N 7168 × K 1024, the column-band text that reads m at run time (`kernel_5/`), m 2–600 (72 sizes in two deliveries)", date: "2026-12"}
---

# bf16 GEMM at m 256–4096: whole-K tiles on one round, persistent past it

> **Which aiter.** E1–E10 are against aiter `dbd8bf5`; E11–E15 do not say which. A task runs aiter 0.1.30, whose
> tuned tables name FlyDSL kernels at many GEMM shapes: time the baseline at your shape.

Five FlyDSL kernels for `out = a @ b.T` at m 256–4096 ("m" is M), one per (N, K), each on the builder of an earlier
kernel: N 2048 × K 2048 that of N 512 × K 4096 ([bf16_k4096_splitk_hgemm.md](bf16_k4096_splitk_hgemm.md)); N 3584 ×
K 512 that of N 2304 × K 1536 and N 28672 × K 512 that of N 3072 × K 512
([k3_bf16_short_k_large_m.md](k3_bf16_short_k_large_m.md)); N 7168 × K 512 the two builders of N 7168 × K 768, and
N 6144 × K 1536 the tiled builder of N 7168 × K 1536 ([k3_bf16_band_stream.md](k3_bf16_band_stream.md)). The
N 6144 × K 1536 kernel is not carried. `kernel_5/`–`kernel_8/` are four other delivered texts inside this page's N
and K, for other m and of other designs, each the best stored at its sizes under 1.05 (§ Counter-signals).

| File under `sources/bf16_large_m_whole_k_tiles/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | N 2048 × K 2048, m 256–4096: 256 workgroups, each XCD a box of tiles; m 256 K over 4 waves + a prefetch wave, m 512–4096 one whole-K tile on a shared 3–5 stage ring, fenced ping-pong | 463 |
| `kernel_2.py` | N 3584 × K 512, m 256–4096: one whole-K tile per workgroup, 224 or 256 workgroups, B first in the MFMA, K loop reading one step ahead | 1,039 |
| `kernel_3.py` | N 7168 × K 512, m 256–4096: one tile on 4 or 8 waves at m 256, 512; an eight-wave pipeline on 256-column tiles from m 1024, persistent (448 tiles on 256) at m 4096 | 956 |
| `kernel_4.py` | N 28672 × K 512, m 256–4096: 256-column tiles on eight waves; from m 1024 a persistent grid of 256 walking head tiles and tail items | 726 |
| `kernel_5/` (3 files, entry `kernel.py`) | N 7168 × K 1024, 1792, 4224, m 1–1023 at run time (stored m 2–600): one column band of B per workgroup over all K (`band.py`), ten band classes by m; also N 7168 × K 1536 (eight classes, then `tiled.py` at m 1024–16384) | 2,637 |
| `kernel_6.py` | N 8192 × K 1024, m 7–6248, a kernel per m: one whole-K tile per workgroup from a 30-row table, 16×32 to 256×256 tiles, no persistent grid | 641 |
| `kernel_7/` (4 files, entry `kernel.py`) | N 7168 × K 768, m 1–16384 at run time: whole-K column tiles to m 64 (`small.py`), a four-stage ring tile to m 512 (`hgemm.py`), four-wave tiles above (`tiled.py`) | 2,971 |
| `kernel_8/` (3 files, entry `kernel.py`) | N 7168 × K 1024 (also K 1536, 1792, 4224), m 4–64, a kernel per m: 16×32 to 64×32 tiles on a 4–8 stage ring, K not split at K 1024–1792 | 1,611 |

`kernel_5/` and `kernel_8/` both take N 7168 × K 1024 at m ≤ 64: run `kernel_5/` first (4.62–5.52 µs at m 20–60
against `kernel_8/`'s 4.98–5.94 at m 24–64; within 0.2 µs at m 8 and 16) *(field, E11, E14)*.

## Applies when

- `a` (m, k) and `b` (n, k) bf16, row-major, not preshuffled, `out = a @ b.T`, no bias, bf16 `out`. Bitwise
  repeatable: each output is one MFMA chain over K in a fixed order (plus a fixed-order fold of four K waves at
  N 2048 × K 2048, m 256); no split-K across workgroups, no atomics.
- K is left whole: from m 256 the output tiles alone fill a round of the GPU.
- Yardstick: aiter's tuned bf16 GEMM, a size won from 1.03. All 23 sizes of the five kernels reach it in § Result and
  in a separate run (1.034–1.798) *(field, E10)*.

## Counter-signals

- **N 6144 × K 1536, m 2048 and 4096: left to aiter; nothing tried beat it.** m 2048 calls `torch.matmul`, 0.999
  (35.20–35.28 against 35.19–35.28 µs) *(field, E5, E6)*; nine FlyDSL configurations (six tile shapes) read
  38.35–55.89 µs against 33.97–34.07, the best later row 36.91 against 34.08 *(field, E7)*. m 4096 (256×384 tiles,
  C staged in two halves) read 0.982 *(field, E5)*.
- **N 2048 × K 2048, m 2048 and 4096 are thin:** 1.071 and 1.041 *(field, E1)*.
- **N 3584 at m 256, separate A and B ring depths:** an earlier build (64×64, BK 64, A 5 / B 4 slots, C through LDS)
  gave 2 bad outputs in 20 runs on each of a 16- and a 64-CU stream; the symmetric ring, or C from registers, gave none; cause
  not found *(field, E8)*. Every stage barrier now also waits `lgkmcnt(0)` (`kernel_2.py`, `barrier`), meant so that
  no wave's read of a stage is in flight when another wave refills it; the configuration run now (A 3, B 4 slots at
  BK 128) passed every stress try *(field, E9)*.
- **Stress, every size of the five kernels:** 16- and 64-CU streams, a concurrent second call, a graph replayed 24
  times with rotated inputs, two streams at once: every try gave the output of the call alone *(field, E9)*. A full
  model's decode graph was not run.
- **A row's tile belongs to its m:** chosen so the tiles fill one round of 224–256 workgroups. For an m above a table's
  last row, choose the tile from the round count again (up to 256 rows), then race the loop designs of
  `../gemm/mainloop.md` §1; a tile tuned for another m took 1.10–2.92× (`../gemm/workflow.md` § Verifying a change).
  Two rounds of narrower tiles, half a round of wider ones and narrowing to fill a partial round all lost
  (`../gemm/grid_pricing.md` §1).
- **C store** (registers or LDS-staged; `nt`, `sc1` or default) is chosen per kernel and m; the winner changed with
  N, m and build (`../gemm/epilogue.md` §3, §5). Moving N 28672's store into the next tile's K loop lost (§4 there).
- **Fallback:** at N 2048 × K 2048, N 3584 and N 6144 × K 1536 an m outside the tables goes to `torch.matmul`; at
  N 28672, m < 256.
- **Other m: where `kernel_5/`–`kernel_8/` store under 1.05** *(field, E11, E12, E13, E14)*: 20 of `kernel_5/`'s
  72 sizes at K 1024, 25 of `kernel_6.py`'s 98, 7 of `kernel_7/`'s 75, 5 of `kernel_8/`'s 7. Estimated baseline =
  stored speedup × kernel time.

| File, shape | m | What runs | Stored speedup (kernel µs) | Est. baseline µs |
|---|---|---|---|---|
| `kernel_5/`, N 7168 × K 1024 | 2–16 | 16×32 tiles, 224 two-wave workgroups | 0.993, 1.011, 1.019, 1.033 at m 2, 8, 12, 16 (4.55–4.69) | 4.64–4.77 |
| | 120 | class to 128: 64×64, two workgroups a band, 224 of eight waves | 1.049 (6.79) | 7.12; 8.93 at m 132 |
| | 204–256 | class to 256: 128×64, two a band | 1.015–1.047 (8.64–9.35); K 1792 m 256: 1.021 (14.3) | 9.05–9.51; K 1792: 14.6 |
| | 480 | class to 512: 128×128, four a band, 256 of 16 waves | 0.974 (13.1); K 1792: 0.997 (19.2) | 12.8; K 1792: 19.1 |
| the same classes, N 7168 × K 1536 | 95; 145–155, 180–192, 256 | class to 96; class to 256; class to 512 | 1.044 (8.89); 1.017–1.034 (10.7–10.9), 0.973–0.988 (11.3–11.5), 1.031 (12.8); the 21 other sizes of m 130–255 1.299–1.578 | 9.28; 11.03–11.09, 11.14–11.21, 13.2; 16.32–16.63 at the others |
| `kernel_6.py`, N 8192 × K 1024 | 21–28 | 32×32 tiles, 256 workgroups of four waves | 1.021, 1.02, 1.03 (4.94–4.97) | 5.04–5.10 |
| | 104–128 | 64×64, 256 of eight waves | 1.049, 1.044, 1.04, 1.049, 1.041, 1.021 at m 104, 105, 112, 120, 126, 128 (6.75–7.29) | 7.08–7.44 |
| | 196–208 | row to 256: 128×64, 256 of eight waves | 1.021, 1.029, 1.04, 1.048 at m 196, 200, 203, 208 (9.0–9.15) | 9.34–9.43 |
| | 385–480 | row to 512: 128×128, 256 of eight waves | 1.042–1.049 at all 10 stored m (12.1–12.6) | 12.64–13.22 |
| | 1339 | row to 1536: 192×256, two stages, 224 workgroups | 1.023 (25.9) | 26.5 |
| | 5160 | row to 5632: 224×256, 768 workgroups in 3 rounds | 1.045 (76.5); 1.05 (76.1) at m 5133 | 79.9 |
| `kernel_7/`, N 7168 × K 768 | 1 | `small.py`: 16×32 tiles, 224 one-wave workgroups | 1.042 (4.38) | 4.56 |
| | 70–90 | `hgemm.py`, class to 128: 64×64, 224 of four waves | 1.049, 1.046, 1.049, 1.046 at m 70, 75, 85, 90 (5.49–5.57) | 5.76–5.83 |
| | 260 | `hgemm.py`, class to 512: 128×128 of eight waves | 1.045 (9.59); 9.45–10.2 µs flat at m 260–480 | 10.02 |
| | 2100 | `tiled.py`, class to 2304: 256×256 tiles, 252 workgroups | 1.03 (23.1) | 23.8 |
| `kernel_8/`, N 7168 × K 1024 | 4–16; 32; 64 | 16×32 … 64×32 tiles, 224 workgroups | 1.015–1.032; 1.017; 1.009 (5.94) | 4.50–4.62; 5.10; 5.99 |

- **Reading the table:** the estimated baseline moves in steps of m; sizes under a baseline step are the weak ones.
  At N 7168 × K 1536 from m 145 and at m 32 and 64 of `kernel_8/` the baseline moved, not the kernel; at m 204–256
  of `kernel_5/` the kernel did (7.8 → 9.35 µs over the class to 256 from m 132, the estimated baseline 8.93 → 9.49),
  and at K 1536 m 95, near the top of the class to 96 (8.89 µs against 8.6 at m 90); at m 70–90 of `kernel_7/`
  neither: its class to 128 stores 1.046–1.064 at every m 65–125. At K 1536 it is low at the
  m aiter's lookup pads to 160 and 192 (`../gemm/small_m.md` §7; an inference). A new row or class costs a step:
  12.8 → 15.3 µs from m 256 to 260 at N 7168 × K 1536, whose table has no class between 256 and 512. At m ≤ 16 the
  4.38–4.69 µs readings sit near a profiled timer's empty-kernel floor (`../pitfalls/profiled_timer_floor.md`).
- **What to try at those sizes** (none timed at the size named) *(field, E11, E12, E13, E14, E15)*:
  - N 7168 × K 1024, m 32 and 64: `kernel_5/` (4.71 µs at m 30, 5.52 at m 60), 0.3–0.4 µs under `kernel_8/`.
  - N 7168, m 193–384: the m 80–336 text (row blocks of 64×112 or 96×112 tiles on 256 workgroups): 1.07 (8.76) at
    m 240 of K 1024 against `kernel_5/`'s 1.025 (9.12); 1.191 (8.86) at m 336 of K 768 against `kernel_7/`'s 1.093
    (9.66) at m 335; 1.172 (14.6) at m 336 of K 1536 against 1.059–1.072 (16.0) at m 335 and 340. It has rows at seven m only.
  - N 7168 × K 1536, m 260–315: add the K 1024/1792/4224 tables' class to 320,
    `(320, (80, 128, 64, 8, 3, 4, 4, (1, 8, 1), 1, 112, 1, 0, 0))`; with it m 256 → 260 stored 9.35 → 10.6 µs at
    K 1024, without it 12.8 → 15.3 here. To m 240 start from the band classes (lower µs at 10 of the 12 shared m,
    m 64 among them: 7.49–7.62 against `kernel_8/`'s 7.67), but at m 80 and 96 the one-file K 1536 text (aiter's
    HGEMM at split-K 1) stores 8.42 and 8.76 against their 8.56 and 8.96.
  - N 7168 × K 1024, m 129–192 and 385–512: `kernel_6.py`'s rows (80×64, 96×64, 128×128 tiles) stored 7.47–8.21 µs
    at m 133–192 and 12.6 at m 480 on the wider N 8192, against `kernel_5/`'s 7.8–8.48 and 13.1.
  - N 7168 × K 768, m 65–128: `small.py`'s whole-K tiles instead of `hgemm.py`; `kernel_3.py` under
    `sources/bf16_n3648_k7168_tile_classes/` stored 1.075 (5.59) at m 96 on 32×64 tiles, 336 workgroups, no lower
    than `kernel_7/`'s 5.59 at m 95.
- **Other delivered texts of these shapes, best stored under 1.05** (not carried) *(field, E12, E15)*:

| Text | Nearest carried file | Sizes under 1.05 and what runs there |
|---|---|---|
| N 7168 × K 1536, two texts (m 1–16384 / 325–380; m 1–8192 / 35–315) | `kernel_5/`, 100% / 98% | `kernel_5/` less the K 1024/1792/4224 band tables (the second sends m 769–1023 to `tiled.py`). First: 0.999 (17.8) at m 475 (class to 512), 1.017 (37.8) at m 2100 (256×256 tiles, 252 workgroups) |
| N 2304 × K 1536, m 1–16384 | `kernel_7/`, 85% | 1.032, 0.991 at m 1, 16 (16-column bands, K over four waves, 144 workgroups); 1.025–1.046 at m 80–96 (three workgroups a 32-column band, 216 in all) |
| N 7168 × K 768–4224, m 80–336 | `kernel_8/`, 89% | rows at seven m, default elsewhere: 1.028 (9.84) at m 100 of K 1792, 1.015 (10.9) at m 160 of K 1536 |
| N 2304 × K 1536 and N 3072 × K 512, m 4096–8191 | `kernel_7/`, 95% | 0.973 (31.8) at m 4712, 0.995 (32.4) at m 5120 on the class for 5120 rows (160×288, 256 workgroups), after 1.096 at m 4704 on 224×192 |
| the same two and N 7168 × K 768, m 4624–16384 | `kernel_7/`, 94% | rows at m 7680, 8192, 10240, 16384 only: m 4624–7688 run the default (128×64 tiles, 1,332–2,196 workgroups) and store 0.342–0.525; N 3072 × K 512 stores 1.025 (30.7) and 1.044 (51.6) on its rows for m 8192 and 16384 |
| N 7168 × K 768, m 8–16384 | `kernel_3.py`, 54% | K over a workgroup's waves to m 32: 1.01, 1.038, 1.023 at m 8, 24, 32; 48×32 and 64×32 tiles at m 40 and 56: 1.044, 1.04 |
| N 2304 × K 1536, m 893–16384 | `kernel_2.py`, 85% | 1.034 (53.6) at m 9397 (448×192 tiles, 252 workgroups) |

## Mechanism

Shared by `kernel_1.py`–`kernel_4.py`:
- **One output tile per workgroup over all of K.** A and B go to LDS by `buffer_load_dwordx4 … lds` into XOR-swizzled
  rows, through 2–5 stage rings shared by the workgroup's waves with one barrier per K block; `mfma_f32_16x16x32_bf16`
  accumulates in fp32 (`../gemm/datapath.md` §2, §5; `../gemm/mainloop.md` §5).
- **One round:** 224 or 256 workgroups; only N 7168 at m 4096 and N 28672 from m 1024 walk more tiles, on a
  persistent grid of 256 that loads the next tile's first K stage as the current one drains
  (`../gemm/grid_pricing.md` §1, §10).
- **Tiles grouped per XCD** so tiles sharing an L2 share A rows or B panels (`../gemm/schedule_and_locality.md` §2),
  not at N 6144 × K 1536 or N 7168 at m 256–512; kernel arguments preloaded into SGPRs, except N 28672 at m 2048.

**N 2048 × K 2048**, BK 64, 256 workgroups:

| m | Tile | Waves | Ring | Loop |
|---|---|---|---|---|
| 256 | 32×64 | 4, one per K quarter, + 1 prefetch wave | 3 slots per wave, private | per-wave K split, no barrier |
| 512 | 64×64 | 2 × 2 | 5 | fenced ping-pong, 2 segments |
| 1024 | 128×64 | 4 × 2 | 5 | ping-pong, 2 segments |
| 2048 | 128×128 | 4 × 2 | 4 | ping-pong, 2 segments, K start staggered per B panel |
| 4096 | 256×128 | 4 × 1 | 3 | ping-pong, 8 segments, K start staggered per A panel |

- m 256: N 512 × K 4096's per-wave K split, partials added in wave order through LDS; a fifth wave touches one dword
  per cache line of the next K tiles into unread LDS, to move only the cold misses ahead of the DMAs.
- m ≥ 512: tile t + 1's `ds_read`s go out with tile t's MFMAs in regions fenced with `sched_group_barrier`, the refill
  DMAs cut into segments between them (`../gemm/schedule_and_locality.md` §3); B's rows permuted in the fill so a
  lane's fragment pairs are adjacent columns, one 4 B store per pair (`../gemm/epilogue.md` §3).

**N 3584 × K 512**, B first in the MFMA, unrolled K loop reading the next step ahead, C `sc1`, XCDs on contiguous
runs of tiles:

| m | Tile, waves | BK; slots | Workgroups | C |
|---|---|---|---|---|
| 256 | 64×64, 4 × 1 | 128; A 3, B 4 | 224 | staged through padded LDS |
| 512 | 64×128, 2 × 2 | 64; 4 | 224 | staged through LDS |
| 1024 | 128×128, 2 × 2 | 64; 3 | 224 | from registers (B rows permuted) |
| 2048 | 128×224, 4 × 2 | 64; 3 | 256 | last slice staged in a freed stage |
| 4096 | 256×224, 4 × 2 | 64; A 3, B 2 | 256 | as m 2048 |

**N 7168 × K 512**: m 256, 512 one 64×128 or 128×128 tile per workgroup, 224 workgroups, C from registers 8 B a
lane. m ≥ 1024: eight waves on 128×256 or 256×256 tiles, A 2 and B 3 stages, `waves_per_eu` 2, `s_setprio 1` around
the first MFMA groups of a K block; at m 4096 448 tiles on 256 persistent workgroups, the 64 that walk one tile fewer
starting 120 `s_sleep` units late so their stores land mid-way through the others' second tile.

**N 28672 × K 512**: 256-column tiles, eight waves, B first, C staged per wave through swizzled LDS. m 256, 512: 224
tiles, one each. m 1024: one 256×256 head and one 192×256 tail item per workgroup, each XCD's head and tail on the
same B panels. m 2048: 768 heads in three rounds then 256 tail items of 128×256. m 4096: 1792 tiles, seven rounds.
From m 1024 odd workgroups of each XCD sleep 1–3 × `s_sleep 32` to put C stores out of phase.

**N 6144 × K 1536** (not carried): 256 workgroups in launch order, B first, C staged in LDS and stored `sc1`; 64×96,
128×96 and 128×192 tiles at m 256, 512, 1024.

**Porting.** `kernel_2.py`–`kernel_4.py` hold N and K as literals `_N`, `_K` and do not check the call's; only m is
read. `kernel_1.py` runs only where m is a `_ROUTE` key and `(n, k) == (2048, 2048)`, and a row must give 8 XCD boxes
with power-of-two sides and K tiles per wave (excludes K 1536 at BK 64). `kernel_3.py` hard-codes 256 CUs (`_CUS`);
`kernel_4.py` reads the CU count, except m 1024's fixed plan. A port to another N or K re-derives: the tile of every m
(one round of 224–256 workgroups), `kernel_1.py`'s XCD box per m, `_N`/`_K`, and the ring's LDS, stages × (tile rows +
tile columns) × BK × 2 B, within a CU's 160 KiB; wait counts stay within `vmcnt`'s 63.

**`kernel_5/`–`kernel_8/`** (read, not timed here): a class or row, not the m, fixes the tile. `kernel_5/` and
`kernel_7/` take m at run time and run the class top's tile (rows past m read as zero); `kernel_6.py` and `kernel_8/`
build for the exact m. `kernel_5/` is the entry of [bf16_n3648_k7168_tile_classes](bf16_n3648_k7168_tile_classes.md)
with N 7168 band tables (§ Mechanism there has `band.py`, `tiled.py` and the split-K tile); `kernel_7/` adds
`small.py` (A and B over all K into LDS in 12 chunks of 64) and `hgemm.py`, aiter's HGEMM at split-K 1. None calls
`torch.matmul`; `kernel_5/` raises above m 1023 at K 1024, 1792, 4224; a shape their tables lack gets an untimed
default split-K configuration. E9's stress runs are not of these four; outside `tiled.py` their rings refill after a `vmcnt`-only wait
and a bare `s_barrier`, except `band.py`'s `gpu.barrier()`, which FlyDSL emits with an `lgkmcnt(0)` wait
(`bf16_ring_refill_barrier.md` §1, `../flydsl/gemm.md` § datapath §4).

## Code

### 1. The plan per m, what a row must satisfy, and the XCD box (N 2048 × K 2048)

`kernel_1.py`, `_ROUTE` and the checks in `_build_gemm`; the XCD remap follows them. Each m has its tile, K split,
ring depth, XCD box and K stagger:

```python
_ROUTE = {
    256: (32, 64, 1, 1, 4, 3, (4, 8), None, 1, 2),
    512: (64, 64, 2, 2, 1, 5, (4, 8), "box", 2, 0),
    1024: (128, 64, 4, 2, 1, 5, (2, 16), "box", 2, 0),
    2048: (128, 128, 4, 2, 1, 4, (8, 4), "b", 2, 0),
    4096: (256, 128, 4, 1, 1, 3, (4, 8), "a", 8, 0),
}
```

Tiles against one round: `../gemm/grid_pricing.md` §1; tile order across XCDs: `../gemm/schedule_and_locality.md` §2.

### 2. One step of the ping-pong ring: refill, read ahead and multiply in fenced segments (N 2048 × K 2048, m 512–4096)

`kernel_1.py`, `step`: each step multiplies the fragments read in the step before, refills their stage and reads
the next stage's fragments, cut into `DSEG` fenced segments.

```python
def end_region(n_rd, n_mfma):
    for i in fx.range_constexpr(max(n_mfma, n_rd)):
        if fx.const_expr(i < n_mfma):
            _rocdl.sched_group_barrier(0x008, 1, 0)
        if fx.const_expr(i < n_rd):
            _rocdl.sched_group_barrier(0x100, 1, 0)
    _rocdl.sched_barrier(0)
```

Scheduling fences: `../gemm/schedule_and_locality.md` §3; waits around LDS DMA: `../gemm/datapath.md` §4, §5.

### 3. A contiguous run of tiles per XCD, and the persistent walk (N 7168 × K 512, m 1024–4096)

`kernel_3.py`, `_build_pipe`: `tile_coords` gives each XCD a contiguous run of tiles in `GROUP_M`-row groups;
workgroup `pid` walks tiles `pid`, `pid + 256`, … and starts the next tile's first K stage before the current
tile's last block.

```python
def tile_coords(tile):
    # Workgroups go round-robin to the XCDs; give each XCD a contiguous run of tiles,
    # walked in GROUP_M-row groups, so the tiles that share an XCD's L2 share A and B.
    T_XCD = TILES // _XCDS
    xcd_tile = (tile % _XCDS) * T_XCD + tile // _XCDS
```

Persistent tiles per workgroup: `../gemm/grid_pricing.md` §10.

### 4. The per-m tables, the grid and the head and tail plan (N 28672 × K 512)

`kernel_4.py`, the module tables and the head of `_launcher`. `_plan(m, G, TM, GM)` returns `(H, P, TM_T, TM0,
BN0)`: `H` head tiles in rounds of `G`, then tail items of `TM_T` rows; with `G` 256 it gives `(768, 8, 128, 1536,
48)` at m 2048 and no tail at m 4096.

```python
_SPLIT_PLAN = types.MappingProxyType({1024: (256, 4, 192, 256, 48)})
# m (non-split plans) whose head tiles are dealt so XCD x owns n-blocks x, x + _XCDS, ... and keeps its
# B panels in L2; the value is the M tiles per group of its walk.
_STRIDED_GM = types.MappingProxyType({256: 1, 512: 1, 2048: 1, 4096: 1})
```

A partial last round: `../gemm/grid_pricing.md` §1.

## Result

One-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays, L2 flushed before every
call, against aiter's tuned `gemm_a16w16`, one MI355X, FlyDSL 0.3.2; every size passed the accuracy check.

| Kernel | m 256, 512, 1024, 2048, 4096 |
|---|---|
| N 2048 × K 2048, the build before, differing only in the stream passed *(field, E1)* | 1.214, 1.231, 1.224, 1.071, 1.041 |
| N 3584 × K 512 *(field, E2)* | 1.625, 1.527, 1.358, 1.538, 1.372 |
| N 7168 × K 512 *(field, E3)* | 1.164, 1.369, 1.816, 1.366, 1.323 |
| N 28672 × K 512 *(field, E4)* | 1.339, 1.408, 1.298, 1.452, 1.173 |
| N 6144 × K 1536 *(field, E5)* | 1.257, 1.172, 1.156; m 2048, 4096 left to aiter |

`kernel_5/`–`kernel_8/` were not run for this page; their values (E11–E15) are stored with the kernels, one run per
delivery, the ruler's settings not stored.

## Evidence

The E1–E6 ruler: one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays with L2
flushed before each call, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd.

- E1 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the lower-bound ruler stated above] N 2048 × K 2048 on the build before the current one, which differs only in passing the stream of the input's device: 1.214, 1.231, 1.224, 1.071, 1.041 at m 256, 512, 1024, 2048, 4096; accuracy passed
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the lower-bound ruler stated above] N 3584 × K 512: 1.625, 1.527, 1.358, 1.538, 1.372 at m 256, 512, 1024, 2048, 4096; accuracy passed
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the lower-bound ruler stated above] N 7168 × K 512: 1.164, 1.369, 1.816, 1.366, 1.323 at m 256, 512, 1024, 2048, 4096; accuracy passed
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the lower-bound ruler stated above] N 28672 × K 512: 1.339, 1.408, 1.298, 1.452, 1.173 at m 256, 512, 1024, 2048, 4096; accuracy passed
- E5 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the lower-bound ruler stated above] N 6144 × K 1536 on an earlier build with the same kernel code that also covered m 2048 and 4096: 1.257, 1.172, 1.156, 0.999, 0.982 at m 256, 512, 1024, 2048, 4096; m 2048 and 4096 judged not faster; accuracy passed
- E6 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the run of E5] per-round times, kernel against aiter: m 2048 (`torch.matmul`) 35.20–35.28 against 35.19–35.28 µs; m 4096 67.46–67.89 against 66.40–66.65
- E7 [2026-11, gfx950, FlyDSL 0.3.2, N=3, a CUDA-graph timer, medians of 3–9 readings (first run) and of 4 (later run), `torch.matmul` re-timed in the same runs] N 6144 × K 1536 at m 2048: 256×192, 128×192, 128×96, 128×256, 256×128 and 128×128 tiles at 2–4 stages read 38.35–55.89 µs against `torch.matmul` 33.97–34.07; later the 256×192 two-stage row with A first, read order and `soffset` 36.91 against 34.08
- E8 [2026-11, gfx950, FlyDSL 0.3.2, N=20, a stress check of the call under contention against the call alone, and a 20-run probe per condition on streams limited to 16 and 64 CUs] N 3584 × K 512, m 256, an earlier build (64×64, BK 64, A 5 / B 4 slots, C staged through LDS): the stress check failed on 16 CUs, and the probe gave 2 bad runs, with and without the row guard; the symmetric ring, separate depths with C from registers, 32×112 with separate depths, and m 1024 either way gave 0; cause not found; the `lgkmcnt(0)` fence on every stage barrier was kept afterwards, and the probe was not rerun with it
- E9 [2026-11, gfx950, FlyDSL 0.3.2, N=20, eager and op-level CUDA-graph stress on one MI355X, each try compared byte for byte with an eager call alone] the N 2048 × K 2048 build of E1 and the N 3584 × K 512, N 7168 × K 512, N 28672 × K 512 and N 6144 × K 1536 kernels, every size: streams limited to 16 and 64 CUs; a second concurrent call on the same inputs; one captured graph replayed on the same inputs, 20 tries each; one graph replayed 24 times with three input sets rotated into its buffers; two calls at once on two streams with different inputs, unrestricted and both on the same 64 CUs, 20 tries each: 0 tries differ, no hang
- E10 [2026-11, gfx950, FlyDSL 0.3.2, N=?, a separate run; ruler not stated in the record] at m 256, 512, 1024, 2048, 4096: N 2048 × K 2048 1.212, 1.234, 1.225, 1.059, 1.034; N 3584 × K 512 1.590, 1.519, 1.356, 1.531, 1.387; N 7168 × K 512 1.155, 1.370, 1.798, 1.351, 1.265; N 28672 × K 512 1.350, 1.481, 1.285, 1.432, 1.157; N 6144 × K 1536 at m 256, 512, 1024: 1.258, 1.175, 1.165; all 23 sizes at or above 1.03, accuracy passed at each
- E11 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later, N=1, stored with four deliveries of `kernel_5/`, one run each] baseline aiter's tuned bf16 GEMM; N 7168 × K 1024, 72 sizes at m 2–600, 20 under 1.05 and 2 under 1.0; m: speedup (µs): 2: 0.993 (4.69); 8: 1.011 (4.63); 12: 1.019 (4.55); 16: 1.033 (4.62); 20: 1.16 (4.62); 28: 1.196 (4.64); 30: 1.196 (4.71); 44: 1.095 (5.11); 52: 1.248 (5.25); 56: 1.223 (5.34); 60: 1.247 (5.52); 68: 1.093 (6.2); 108: 1.059 (6.64); 112: 1.056 (6.73); 116: 1.06 (6.78); 120: 1.049 (6.79); 124: 1.056 (6.86); 128: 1.059 (6.88); 132: 1.145 (7.8); 192: 1.061 (8.48); 204: 1.047 (8.64); 220: 1.034 (8.89); 236: 1.026 (9.1); 240: 1.025 (9.12); 244: 1.022 (9.22); 256: 1.015 (9.35); 260: 1.089 (10.6); 300: 1.072 (11.0); 480: 0.974 (13.1); 600: 1.126 (15.9); N 7168 × K 1792: 256: 1.021 (14.3); 260: 1.117 (15.9); 480: 0.997 (19.2); accuracy passed at every size
- E12 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later, N=1, stored with the four deliveries of the two N 7168 × K 1536 texts, one run each] baseline aiter's tuned bf16 GEMM; the second text's 52 sizes at m 35–315, m: speedup (µs): 90: 1.073 (8.6); 95: 1.044 (8.89); 130: 1.578 (10.4); 144: 1.544 (10.7); 145: 1.034 (10.7); 150: 1.021 (10.8); 155: 1.017 (10.9); 176: 1.459 (11.2); 180: 0.988 (11.3); 185: 0.983 (11.4); 190: 0.977 (11.4); 192: 0.973 (11.5); 195: 1.419 (11.5); 205: 1.394 (11.8); 255: 1.299 (12.8); 256: 1.031 (12.8); 260: 1.075 (15.3); 315: 1.071 (15.9); its 18 sizes at m 1–8192: 64: 1.038 (7.49); the first text's 60 sizes at m 1–16384: 64: 1.035 (7.62); 80: 1.073 (8.56); 96: 1.054 (8.96); 320: 1.07 (15.7); 384: 1.08 (16.5); 475: 0.999 (17.8); 2100: 1.017 (37.8); its 13 sizes at m 325–380: 335: 1.059 (16.0); 340: 1.072 (16.0); accuracy passed at every size
- E13 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later, N=1, stored with `kernel_6.py`, one run] baseline aiter's tuned bf16 GEMM; N 8192 × K 1024, 98 sizes at m 7–6248, 25 under 1.05, none under 1.0; m: speedup (µs): 7: 1.554 (4.6); 21: 1.021 (4.94); 24: 1.02 (4.97); 28: 1.03 (4.95); 104: 1.049 (6.75); 105: 1.044 (6.81); 112: 1.04 (6.89); 120: 1.049 (6.95); 126: 1.041 (7.07); 128: 1.021 (7.29); 133: 1.22 (7.47); 184: 1.133 (8.14); 192: 1.134 (8.21); 196: 1.021 (9.15); 200: 1.029 (9.13); 203: 1.04 (9.04); 208: 1.048 (9.0); 385: 1.045 (12.1); 416: 1.042 (12.2); 480: 1.049 (12.6); 1339: 1.023 (25.9); 5133: 1.05 (76.1); 5160: 1.045 (76.5); 6248: 1.085 (91.9); accuracy passed at every size
- E14 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later, N=1, stored with the two deliveries of `kernel_7/` and three of `kernel_8/`, one run each] baseline aiter's tuned bf16 GEMM; `kernel_7/`, N 7168 × K 768, 75 sizes at m 1–16384, 7 under 1.05, none under 1.0; m: speedup (µs): 1: 1.042 (4.38); 65: 1.056 (5.49); 70: 1.049 (5.49); 75: 1.046 (5.51); 85: 1.049 (5.54); 90: 1.046 (5.57); 95: 1.054 (5.59); 115: 1.064 (5.82); 120: 1.052 (5.88); 125: 1.056 (5.98); 260: 1.045 (9.59); 265: 1.073 (9.53); 315: 1.109 (9.56); 335: 1.093 (9.66); 480: 1.097 (10.2); 2100: 1.03 (23.1); 16384: 1.091 (143.0); `kernel_8/`, N 7168 × K 1024, 7 sizes: 4: 1.015 (4.43); 8: 1.032 (4.46); 16: 1.018 (4.54); 24: 1.101 (4.98); 32: 1.017 (5.01); 48: 1.056 (5.46); 64: 1.009 (5.94); at N 7168 × K 1536: 64: 1.028 (7.67); accuracy passed at every size
- E15 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later, N=1, stored with the deliveries of the texts not carried, one run each] baseline aiter's tuned bf16 GEMM; m: speedup (µs): N 2304 × K 1536, m 1–16384: 1: 1.032 (4.31); 16: 0.991 (4.5); 80: 1.046 (5.48); 85: 1.041 (5.51); 95: 1.025 (5.65); 96: 1.03 (5.66); the m 80–336 text: 240: 1.07 (8.76) at K 1024; 336: 1.191 (8.86) at K 768; 100: 1.028 (9.84) at K 1792; at K 1536 160: 1.015 (10.9); 336: 1.172 (14.6); the m 4096–8191 text at N 2304 × K 1536: 4704: 1.096 (29.5); 4712: 0.973 (31.8); 5120: 0.995 (32.4); the m 4624–16384 text: its 27 sizes on the default configuration 0.342–0.525; at N 3072 × K 512 8192: 1.025 (30.7); 16384: 1.044 (51.6); the one-file N 7168 × K 768 text: 8: 1.01 (4.61); 24: 1.038 (4.66); 32: 1.023 (4.65); 40: 1.044 (4.78); 56: 1.04 (5.1); the one-file N 7168 × K 1536 text (aiter's HGEMM at split-K 1): 80: 1.053 (8.42); 96: 1.053 (8.76); the one-file N 2304 × K 1536 text: 9397: 1.034 (53.6); the single-file text carried by the N 3648 × K 7168 page, at N 7168 × K 768: 96: 1.075 (5.59); accuracy passed at every size named
