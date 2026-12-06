---
title: "fp8 GEMM with one scale per row of a and one per output column, shuffled B: N 6288 × K 7168 at m 8–8192 — two- and four-wave tiles to m 240 on an LDS-DMA ring, K split over two workgroups from m 25 and folded by the lane that arrives second; a one-round four-wave grid at m 320–640; 8-wave tiles from m 1049, where five sizes stored under the baseline"
kind: case
ops: [gemm]
dtypes: [fp8]
regimes: ["M 8-240", "M 320-1024", "M 1049-8192", split-k]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's fp8 GEMM for a preshuffled B with per-row and per-column scales, as stored with each kernel, one run per kernel", value: "1.046–1.545 at the 56 sizes m 8–240, m 8 under 1.05; 1.088–1.881 at m 320–1024; 0.665–1.169 at m 1049–6716, ten sizes under 1.05; 1.108–1.134 at 7685–8192", gpu: MI355X, workload: "N 6288 × K 7168, 83 values of m from 8 to 8192", date: "2026-12"}
---

# fp8 GEMM with per-row and per-column scales at N 6288 × K 7168 (shuffled B)

Four kernel definitions on two source texts for the fp8 GEMM whose scales do not vary along K: the K loop adds raw fp8
products and the two scales meet the sum once, in the epilogue. The op with a scale per 128 of K is another family
([cases/a8w8_n4096_k_sweep](a8w8_n4096_k_sweep.md)).

| File under `sources/a8w8_per_row_scales_n6288_k7168_m8_8192/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (2 files, entry `kernel.py`) | FlyDSL, N 6288 × K 7168, m 8–240 (15 sizes, and 41 in a second definition of this text): one launch, 2- or 4-wave tiles, A on an LDS-DMA ring, K split in two from m 25, folded by the lane that arrives second | 864 |
| `kernel_2/` (3 files, entry `kernel.py`) | FlyDSL, N 6288 × K 7168, m 320–8192 (27 sizes): a four-wave grid of 250 workgroups to m 640 and of more to 1024, 8-wave tiles of 208 or 256 rows above (`gemm8w.py`), a four-wave launch for the rows past 7680 | 1,487 |

`aiter_flydsl.py` (in both) holds helpers copied from aiter. A second definition of `kernel_2/` (8 sizes) lacks only
the three lines that declare m a launch argument.

## Applies when

- **Op.** `out = (a · a_scale) @ (b · b_scale)ᵀ`, no bias: `a` (m, 7168), `b` (6288, 7168) fp8 e4m3fn in aiter's
  16 × 16 `shuffle_weight` order (`../gemm/datapath.md` §10); `a_scale` (m, 1), `b_scale` (6288, 1) fp32; `out`
  bf16. Baseline: aiter's `gemm_a8w8_bpreshuffle` on the same operands.
- **Sizes.** 83 values of m: every multiple of 5 from 10 to 240 and 8, 16, 24, 32, 48, 56, 64, 96, 112; 27 from 320 to
  8192. Nothing stored below 8, at 241–319 or above 8192.
- **Accuracy.** `bitwise` run to run; SQNR ≥ 25 dB against the reference; passed at all 91 stored values. gfx950.
  N is 393 × 16, a multiple of no tile width used here: every grid ends on a ragged column tile.

## Counter-signals

Ten of the eleven sizes under 1.05 (all five under 1) are on the 8-wave tiles of `kernel_2/`, the eleventh is m 8 on
`kernel_1/` *(field, E1)*; what the plan (§ Code 5) runs there, read from the source, not timed against another plan:

- **m 1049, 1244: 0.937, 0.898.** First sizes past `m <= 1024`: 208-row 8-wave tiles, 6 × 25 = 150 workgroups (57.5,
  62.2 µs), against 49.8 µs for the four-wave grid at m 1024 on 400 workgroups. On a GEMM of this op and shape a
  four-wave kernel was the faster one with 160 or fewer 8-wave workgroups (`../moe/grouped_tile_pricing.md` §2,
  `../gemm/mainloop.md` §1).
- **m 2243: 0.665.** 11 × 25 = 275 workgroups, 25 past the one round the 208-row tile is sized for; 65.9 µs at m 2048
  becomes 110.0, and stays 112.0–130.0 up to m 4096 (350–500 workgroups): 0.988, 0.98, 1.029 at m 2725, 3072, 3122.
  Count workgroups per round (`../gemm/grid_pricing.md` §1).
- **m 2048: 1.056 and 1.027** in the two definitions, on the 250 workgroups the tile was sized for.
- **m 5180, 6661, 6716: 1.028, 1.03, 1.023.** One launch of 256-row tiles, 525 and 675 workgroups (200.0–213.0 µs
  against 248.0 for 7685): the four-wave tail is split off only within 640 rows past a multiple of 7680.
- **The plan's thresholds are literals for this N and K** (1024, 4096, 7680, 640, the five-tile rule, the 208-row
  tile, written for 50 and 25 column tiles). A static plan of this kind, tuned at this N and K, took 1.46× the time of
  the 256-row tile off its shape (N 4096 × K 11008, m 4096; `../gemm/autotune.md` §1).
- **Above one round the four-wave grid loses most of its margin:** m 747 and 1024 (300, 400 workgroups) stored 1.136 and
  1.088 against 1.78–1.801 at m 587 and 600 (250).
- **The step at m 517 is the baseline's:** the kernel goes 26.1–26.2 → 27.6–27.7 µs from m 480 to 517, the estimated
  baseline (speedup × time) from about 34 to about 52 µs. A margin at one m says little about the next.
- **m 8–32: 1.046–1.141**, lowest at m 8 (1.046) and 10 (1.061) on 16-row tiles without split; m 25–32 (first
  split row, 32-row tiles) 1.065–1.108; next row (48 rows, K stage 256) 1.176–1.255. Split against no split at one m
  was not timed.
- **The fold's workspace is allocated every call** (about 12.7 MiB with 128 × 128 tiles) and rests on what
  `../gemm/wait_free_fold.md` lists for a tagged exchange: partial acknowledged before the swap, stores and loads
  bypassing the per-XCD L2, a tag no leftover word can equal, exactly two splits.
- **Not covered:** a bias, int8 or e5m2, a row-major `b`; another N or K in `kernel_1/` (`run` checks no shape).

## Mechanism

**`kernel_1/`: one launch, a tile per workgroup, m 8–240.** A configuration per m range from `_TABLE` (§ Code 4); m
and N are launch arguments, so one compile per configuration.
- **K loop.** Four waves along N (two on a 32-column tile); one fp8 16×16×128 MFMA per (16, 16, 128) with B as first
  operand: the accumulator holds C transposed and a lane stores four adjacent columns in 8 bytes (§ Code 1;
  `../gemm/epilogue.md` §3).
- **B** goes from the shuffled layout straight to registers, `nt` where one row of tiles reads B once, no cache bits
  where two share it (`b_cpol`).
- **A** goes to LDS by DMA (`BufferCopyLDS128b`) into an XOR-swizzled tile; the DMA writes LDS linearly, so each lane
  reads the swizzled global address (`../gemm/datapath.md` §2, §5). `a_rows` (m ≤ 8, 17–24) issues only DMAs holding
  live rows.
- **The ring** (3 slots, 4 at m ≤ 8): tile t + slots − 1 loads while t computes; the wait is an explicit `vmcnt` then
  a bare `s_barrier`, because `gpu.barrier`'s release fence "would also wait for every LDS DMA in flight and drain
  the ring at each tile" (§ Code 2; `../gemm/datapath.md` §4). The 112- and 128-row × 128 tiles keep aiter's two-slot
  ping-pong with hints (`../gemm/schedule_and_locality.md` §3).
- **Scales once**, loaded before the last K tile's MFMAs from descriptors bounded to m and N; `(acc · s_a) · s_b` to
  bf16 (`../gemm/epilogue.md` §4). **Ragged edges:** B's descriptor is bounded to 6288 rows (padded columns read 0),
  A's to m; an out-of-range group is stored one past the end of `out`, which the bound drops (`../gemm/datapath.md`
  §8).
- **K split in two from m 25** (§ Code 3). Grid z is the split. A lane stores its fp32 partial into the plane of
  (tile, split) with `sc0 sc1`, waits, then atomically swaps a launch tag (dispatch id XOR rotated queue pointer)
  into its own word; the lane that gets the tag back arrived second, loads the other plane, adds and runs the
  epilogue. No lane waits for another, and a + b is the same bits either way (`../gemm/wait_free_fold.md`).

**`kernel_2/`: a plan of row slices, m 320–8192** (§ Code 5). `run` slices `a`, `a_scale`, `out` by rows and launches
each slice.
- **m ≤ 1024: four-wave kernel.** 128 columns (50 column tiles) and the lowest of five tile heights (64–128) that
  covers m in five rows of tiles: 250 workgroups to m 600. Standard MFMA orientation; only the last column tile
  takes the per-element column check (`../gemm/epilogue.md` §6). To 112 rows A runs a 3-slot ring of untracked async
  DMA (`BufferLoadAsyncLDS128b`, `asyncmark` groups), since a tracked DMA makes the backend wait for every LDS DMA in
  flight; the 128-row tile keeps the tracked ping-pong (§ Code 6).
- **K-start rotation** (§ Code 6): groups of 13 or 7 column tiles start 1 or 2 K tiles apart; row tiles of one column
  tile keep one start and share its B panel in L2 (`../gemm/small_m.md` §6). The grid is remapped in dispatch order
  and re-tiled per XCD in groups of 4–8 row tiles (`../gemm/schedule_and_locality.md` §2); six leading arguments are
  preloaded into SGPRs (not checked in the ISA).
- **m > 1024: `gemm8w.py`, aiter's FlyDSL 8-wave kernel** (`../gemm/mainloop.md` §2) with four changes: snake-order
  MFMAs sharing an operand; B rows paired in the LDS fill so a lane stores two columns as one dword
  (`../gemm/datapath.md` §10); scales to LDS by DMA in the prologue; tiles shorter than 256 rows (§ Code 7): 208 rows
  = 13 fragments, 7 + 6 per LDS half, the odd one under a wave-uniform branch.
- **Tile height by m.** 208 rows to m 4096; 256 above, in one launch or as 7680 rows (750 workgroups) plus a four-wave
  launch on 112-row tiles for up to 640 leftover rows.

**Porting.** `kernel_1/`: N 6288 and K 7168 are module constants compiled in; `compile_preshuffle_gemm` takes both
and checks N % 16, a 32-column tile or a multiple of 64, a K stage a multiple of 128 dividing K over the splits,
rows × K stage a multiple of threads × 16, at most 64 accumulators a lane, 2–4 ring slots, one or two splits.
`kernel_2/` takes N and K from the call but its thresholds count this shape's column tiles: recount workgroups per
branch against the CUs; the K-start groups are "about one XCD's share". An 8-wave tile of another height: a
multiple of 16 rows, each half 2–8 fragments. Per call only `kernel_1/`'s split allocates a workspace.

## Code

Port from the files: entries 1–4 are in `kernel_1/kernel.py`, 5 and 6 in `kernel_2/kernel.py`, 7 in
`kernel_2/gemm8w.py`.

### 1. `kernel_1/`: the MFMA with B as its first operand

`compile_preshuffle_gemm`, the K loop at line 375:

```python
                        acc = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                            T.vec(4, T.f32), [b_op, a_op, frag_C[None, mi, ni].load(), 0, 0, 0, 0, 0, 0]
                        )
```

### 2. `kernel_1/`: the ring's issue and wait

`ring_issue` (line 404), `ring_wait` (415), the loop at 425:

```python
        def ring_wait(t):
            # Wait for tile t's A DMA only (tile t's B and the loads of later tiles stay in flight), then a raw
            # s_barrier so every wave sees the slot and is done with the one the next issue overwrites. gpu.barrier's
            # release fence would also wait for every LDS DMA in flight and drain the ring at each tile.
            later = min(num_tiles - 1, t + lds_stage - 2) - t
            rocdl.s_waitcnt(vmcnt=min(63, num_b_loads + later * loads_per_tile), lgkmcnt=0)
            rocdl_d.s_barrier()
```

Not this: `gpu.barrier()` between ring tiles, which waits for the DMAs the ring keeps in flight.

### 3. `kernel_1/`: publish, swap a launch tag, and the second lane folds

From `plane_off` (line 552) to `_guarded(second, fold2)` (602): store the partial with `CPOL_SYS`, `s_waitcnt(0)`,
a tag from `llvm.amdgcn.dispatch.id` XOR the rotated `queue.ptr`, then the swap:

```python
            prev = llvm.atomicrmw(
                llvm.AtomicBinOp.xchg,
                slot_ptr,
                tag,
                llvm.AtomicOrdering.monotonic,
                syncscope="agent",
                alignment=8,
            )
            second = std_arith.CmpIOp(std_arith.CmpIPredicate.eq, prev, tag).result
```

Not this: the swap before the partial is acknowledged, or a tag a leftover word can equal (`../gemm/wait_free_fold.md`).

### 4. `kernel_1/`: the table by m

`_TABLE` at line 682, `(max m, (tile_m, tile_n, tile_k, xcd_swizzle, lds_stage, kfold, b_cpol, a_rows))`; every row
is in § Result. Its first rows (the 4-slot ring at m 8, `kfold` 2 from the row for m ≤ 32):

```python
    (8, (16, 32, 512, 0, 4, 1, 2, 8)),
    (16, (16, 32, 512, 0, 3, 1, 2, 0)),
    (24, (32, 32, 512, 0, 3, 1, 2, 24)),
    (32, (32, 64, 512, 4, 3, 2, 2, 0)),
    (48, (48, 64, 256, 4, 3, 2, 2, 0)),
```

### 5. `kernel_2/`: the plan of row slices

`_plan` at line 614; `big(r0, r1, waves_per_eu, xcd_swizzle, tile_m, h0)` is an 8-wave slice, `small` a four-wave one:

```python
    if m <= 1024:
        return (small(0, m),)
    if m <= 4096:
        return (big(0, m, 4, 5 if m <= 2048 else 8, 208, 7),)
    head = (m // 7680) * 7680 if m - (m // 7680) * 7680 <= 640 else 0
    if head == m or head == 0:
        return (big(0, m, 1, 8),)
    return (big(0, head, 2, 8), small(head, m, tail=True))
```

### 6. `kernel_2/`: the four-wave rows by tile height, and the K start

`_SMALL` at line 588 (tile_m, XCD group, hints, LDS-read preload, VMEM preload, remap, A stages, B stages, async A,
K-start step, N tiles per K-start group), `_TAIL` at 603, the K start at 143:

```python
    (112, 8, False, 12, 4, True, 3, 2, 1, 1, 7),
    (128, 5, True, 12, 2, True, 2, 2, 0, 2, 7),
)
```

```python
            k_start = ((bid_y // k_rot_div) * k_rot) % num_tiles
```

### 7. `kernel_2/gemm8w.py`: a tile shorter than 256 rows

`compile_fp8_gemm_8w`, line 422 (`extra_mfma` at 539 runs the odd fragment in `wave_m_u == 0`):

```python
    HF = (h0, tile_m // 16 - h0)
    NC = (HF[0] // 2, HF[1] // 2)
    NX = (HF[0] % 2, HF[1] % 2)
    assert BLOCK_M == 256 and HF[0] <= 8 and HF[1] <= 8 and min(NC) >= 1
```

## Result

Baseline time over kernel time, as stored with each kernel, one run each, ruler not stored *(field, E1)*. Workgroups
counted from the source; a range is over the row's sizes and both definitions. `kernel_1/` splits K from m 25. Not
timed: the K split against no split; the ring against the ping-pong at one tile; a port to another N or K.

| m | Source | Tile rows × cols × K stage; waves | WGs | Speedup | µs |
|---|---|---|---|---|---|
| 8 | `kernel_1/` | 16 × 32 × 512; 2; 4-slot ring | 197 | 1.046 | 8.91 |
| 10–16 | | 16 × 32 × 512; 2 | 197 | 1.061–1.083 | 8.94–9.48 |
| 20, 24 | | 32 × 32 × 512; 2 | 197 | 1.141, 1.113 | 9.81, 10.6 |
| 25–32 | | 32 × 64 × 512; 4 | 198 | 1.065–1.108 | 10.9–11.7 |
| 35–48 | | 48 × 64 × 256; 4 | 198 | 1.176–1.255 | 11.2–12.4 |
| 50–64 | | 64 × 64 × 256; 4 | 198 | 1.098–1.182 | 12.2–13.8 |
| 65–80 | | 80 × 64 × 256; 4 | 198 | 1.453–1.545 | 13.4–14.6 |
| 85–96 | | 96 × 64 × 256; 4 | 198 | 1.324–1.422 | 14.6–15.5 |
| 100–112 | | 112 × 64 × 256; 4 | 198 | 1.299–1.348 | 15.5–16.3 |
| 115–125 | | 128 × 64 × 256; 4 | 198 | 1.255–1.285 | 16.4–16.9 |
| 130–160 | | 80 × 128 × 256; 4 | 200 | 1.25–1.293 | 17.9–18.9 |
| 165–220 | | 112 × 128 × 256; 4; ping-pong | 200 | 1.104–1.166 | 21.0–21.9 |
| 225–240 | | 128 × 128 × 256; 4; ping-pong | 200 | 1.089–1.1 | 22.4–22.5 |
| 320 | `kernel_2/`, four-wave | 64 × 128 × 256; async ring | 250 | 1.43–1.431 | 23.0 |
| 400 | | 80 × 128 × 256; async ring | 250 | 1.374–1.375 | 24.6 |
| 480 | | 96 × 128 × 256; async ring | 250 | 1.306–1.309 | 26.1–26.2 |
| 517, 520 | | 112 × 128 × 256; async ring | 250 | 1.87–1.881 | 27.6–27.7 |
| 587, 600 | | 128 × 128 × 256; ping-pong | 250 | 1.78–1.801 | 29.5–29.9 |
| 747 | | 128 × 128 × 256; ping-pong | 300 | 1.136 | 47.2 |
| 1024 | | 128 × 128 × 256; ping-pong | 400 | 1.088 | 49.8 |
| 1049, 1244 | `kernel_2/`, 8-wave | 208 × 256 × 128 | 150 | 0.937, 0.898 | 57.5, 62.2 |
| 1536, 1601 | | 208 × 256 × 128 | 200 | 1.169, 1.101 | 58.6, 59.2 |
| 2048 | | 208 × 256 × 128 | 250 | 1.027–1.056 | 65.9–66.7 |
| 2243 | | 208 × 256 × 128 | 275 | 0.665 | 110.0 |
| 2725, 3072, 3122 | | 208 × 256 × 128 | 350, 375, 400 | 0.988, 0.98, 1.029 | 112.0, 123.0, 118.0 |
| 3589, 4096 | | 208 × 256 × 128 | 450, 500 | 1.12, 1.104–1.116 | 121.0, 128.0–130.0 |
| 5180 | | 256 × 256 × 128 | 525 | 1.028 | 200.0 |
| 6661, 6716 | | 256 × 256 × 128 | 675 | 1.03, 1.023 | 212.0, 213.0 |
| 7685, 7755 | 8-wave + four-wave (2 launches) | 256-row on 7680 rows; 112 × 128 × 256 on the rest | 750 + 50 | 1.134, 1.12 | 248.0, 251.0 |
| 7920 | | the same | 750 + 150 | 1.108 | 254.0 |
| 8192 | | the same | 750 + 250 | 1.111–1.113 | 252.0–256.0 |

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the four kernel definitions as of this month, one run per kernel; the ruler's settings are not stored with the values] N 6288 × K 7168, baseline aiter's fp8 GEMM for a preshuffled B: 91 stored values at 83 sizes, per size as in § Result; 11 values at 11 sizes below 1.05 (m 8, 1049, 1244, 2048 in one of the two definitions, 2243, 2725, 3072, 3122, 5180, 6661, 6716), 5 of them below 1 (0.937, 0.898, 0.665, 0.988, 0.98 at m 1049, 1244, 2243, 2725, 3072), all but m 8 on the 8-wave tiles; the lowest of the 56 sizes at m 8–240 is 1.046 at m 8; the accuracy check stored with every value reads passed (fp8 GEMM with per-row and per-column scales, shuffled B)
