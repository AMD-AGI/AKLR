---
title: "fp8 block-scaled GEMM, shuffled B, few rows: N 6144 × K 3072 / 4096 and N 128 × K 6144 in FlyDSL (four waves along N, no K split, m ≤ 256); N 6144 × K 2048 and N 2048 × K 2048 in Gluon (K groups folded into the MFMA rows, operands straight into registers, m ≤ 80); N 2048 × K 7168, N 7168 × K 2048 and N 8192 × K 1536 as code objects without source"
kind: case
ops: [gemm]
dtypes: [fp8]
regimes: ["M 1-256 (FlyDSL)", "M 1-80 (Gluon)", "M 7-224 (code objects)", "no source: N 7168 × K 768 / 3072 / 4096 / 16384 and N 768 / 1536 / 6144 × K 7168"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over aiter's fp8 block-scaled GEMM for a preshuffled B, as stored with the kernels, one run (FlyDSL)", value: "N 6144 × K 3072: 1.181–1.89; N 6144 × K 4096: 1.07–1.433; N 128 × K 6144: 1.092–1.168", gpu: MI355X, workload: "m 1–256, 1–200 and 1–64 (37, 30, 13 sizes)", date: "2026-12"}
  - {metric: "the same, as stored with the kernels, one run (Gluon)", value: "N 6144 × K 2048: 1.067–1.626; N 2048 × K 2048: 1.107–1.549", gpu: MI355X, workload: "m 1–80 (32 and 30 sizes)", date: "2026-12"}
  - {metric: "the same, as stored with the definitions, one run (code objects)", value: "N 2048 × K 7168: 1.221–2.184; N 8192 × K 1536: 1.166–1.918; N 7168 × K 2048: 1.06–1.794", gpu: MI355X, workload: "m 7–224 (20 sizes each)", date: "2026-12"}
---

# fp8 block-scaled GEMM with a shuffled B at few rows: N 6144, N 2048, N 128, N 8192 and N 7168

Eighteen kernel definitions of the fp8 GEMM with a scale per 128 of K and a 16 × 16 shuffled `b`, at fifteen
(N, K), all for few rows. Three are one FlyDSL text, the N 4096 × K 2048 kernel of
[cases/a8w8_n4096_k_sweep](a8w8_n4096_k_sweep.md) with `_N` and `_K` changed. Two are Gluon kernels, the only
delivered ones of this op for a shuffled `b` (row-major `b`: [cases/a8w8_gluon_n3072_n7168](a8w8_gluon_n3072_n7168.md)).
Three hold precompiled code objects and no device source. Ten are FlyDSL definitions with no source and nothing
stored (§ Result).

| File under `sources/a8w8_shuffled_b_n6144_n2048/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, N 6144 × K 3072, m 1–256 (37 sizes): four waves along N on 16- or 32-row × 64-column tiles, K in stages of 512 with no split, A through a two-stage LDS ping-pong, S_a·S_b staged in LDS; with `_N` 6144 `_K` 4096, or `_N` 128 `_K` 6144, the other two FlyDSL kernels | 637 |
| `kernel_2.py` | Gluon, N 6144 × K 2048, m 1–80 (32 sizes): one wave owns 32 columns of a block of 1–16 rows over all of K, 4 or 2 K groups folded into the rows of a unit-scale `mfma_scaled`, operands straight into registers | 270 |
| `kernel_3.py` | Gluon, N 2048 × K 2048, m 1–80 (30 sizes): a program of 4 or 8 waves owns 8 or 16 columns of 1–8 rows, each wave a slice of K in one batched 16×16×32 MFMA, the waves' scaled partials summed through LDS | 291 |

## Applies when

- **Op.** `out = (a·S_a) @ (b·S_b)ᵀ`, no bias, bf16 out: `a` (m, K) and `b` (N, K) fp8 e4m3fn, `b` in aiter's
  16 × 16 `shuffle_weight` order; fp32 S_a per 1 × 128, column-major (`S_a[i, kb]` at `kb·m + i`); fp32 S_b per
  128 × 128, row-major.
- **Baseline.** aiter's `gemm_a8w8_blockscale_bpreshuffle` on the same operands (source not read).
- **Sizes.** Eight (N, K) with stored speedups at 13 to 37 m each, none above 256 (§ Result). Another N or K has
  no kernel: the FlyDSL launcher raises, the Gluon hosts assert, the code objects are looked up by m.
- **Accuracy.** `bounded`: SQNR 25 dB on the whole output, nothing asked across runs; the check stored with each of
  the 202 stored sizes reads passed. FlyDSL 0.3.2, Triton 3.8, HIP 7.15 or later.

## Counter-signals

- **N 6144 × K 4096 at m 200 (1.07, the FlyDSL kernels' lowest) and m 168–192 (1.093–1.103)** *(field, E1)*; none under
  1.05. Read from the source: `_choose_tiles` (§ Code 1) keeps the 32-row tile to m 256 with the thresholds of the N 4096 kernel (64
  column tiles, at most 512 workgroups). N 6144 has 96: 480 workgroups at m 136–160, 576 at 168–192, 672 at 200;
  the stored time steps 13.5 → 16.2 µs between m 160 and 168 (11.2 → 13.4 µs at K 3072). The 64-row tile of the
  next table row would make 288–384 workgroups at these m; not timed.
- **The dips at m 64, 128, 192, 256 of the FlyDSL kernels are the baseline's.** At N 6144 × K 3072 the kernel
  stored 10.3 µs at m 120 and 10.4 at 128 while the speedup went 1.593 → 1.431: speedup × time (the baseline's,
  estimated) falls from about 16.4 to 14.9 µs *(field, E1)*. At K 4096 the same estimate dips at m 64, 96, 128,
  160 (11.4, 15.1, 15.4, 16.3 µs against 12.6–14.5, 16.5–16.7, 16.9–17.7, 17.7–17.9 on either side), not at 192
  *(field, E1)*.
- **N 128 × K 6144 (1.092–1.168, 11.8–12.6 µs at every m): 2 to 8 workgroups**, each all of K in 12 stages
  *(field, E1)*. The book's design for a narrow N and long K splits K over a workgroup's waves
  ([cases/a8w8_small_n_large_k](a8w8_small_n_large_k.md)); not built or timed here.
- **`kernel_2.py` at m 28 (1.099, blocks of 8) and m 52–60 (1.067–1.076, blocks of 16)**: the last row block is
  ragged on four blocks, 768 one-wave programs with masked loads and stores; m 24, 48, 80, full blocks, stored
  1.295, 1.311, 1.305 *(field, E1)*. Another block size from `_block_rows` (§ Code 4) was not timed there.
- **`kernel_3.py` at m 11, 13, 15 (1.335, 1.206, 1.107), 36, 44, 52 (1.355, 1.197, 1.113), 72, 80 (1.177,
  1.124)** *(field, E1)*: a profile's row panel must divide m (static assert, no masked panel), so an odd m runs
  the one-row profile on 256 × m programs (2816–3840 at m 11–15, against 1.452 and 1.461 at 12 and 14).
- **The Gluon kernels' best sizes, 4.18–4.55 µs, sit near a profiled clock's ~4 µs for an empty kernel**
  ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)) *(field, E1)*; they were stored on the
  earlier tracer, whose floor was about 4 µs, so there the ratio says how far the baseline sits above that reading.
  The ruler's timer since it signals only the timed kernels reads an empty kernel at about 2.2 µs (E9 there) and no
  longer holds such sizes at that floor.
- **The code objects cannot be read or ported**, and those that split K keep their counters between calls (§
  Mechanism). Unexplained steps: 2.184 at m 154 between 1.603 and 1.607 at N 2048 × K 7168 (10.7, 10.8, 12.0 µs)
  *(field, E1)*; at N 7168 × K 2048 the time steps 8.42 → 10.9 µs from m 182 to 196, where the table changes code
  object, and m 196 stored 1.06 against 1.286 at 210 on 10.9 and 11.0 µs (baseline estimated 11.6 and 14.1 µs:
  the kernel's step comes one size before the baseline's) *(field, E2)*.
- **Shape literals past the asserts.** `kernel_3.py` applies its tile walk and rotation only where N = K = 2048.
  In `kernel_2.py` the literal 2048 in the weight offsets is the bytes of one K group in a 16-row block (16 × 128),
  not K, and the tie and clobber masks are bits over its 16 K groups. `kernel_1.py` still names N 4096 × K 2048 in
  its builder, error message and constant-axes table (overwritten from the shapes before use); its "all 16 kb"
  holds for K 2048 only. The Gluon files' tuned knobs per block size carry no number.

## Mechanism

**`kernel_1.py` (FlyDSL)** is the N 4096 × K 2048 structure of [cases/a8w8_n4096_k_sweep](a8w8_n4096_k_sweep.md):
four waves along N; one unit-scale 16×16×128 fp8 MFMA per 128-wide K block folded with S_a·S_b by one FMA
(`../gemm/mainloop.md` §5); A through a two-stage XOR-swizzled LDS ping-pong, B straight to registers
(`../gemm/datapath.md` §2, §10); every K block's scales staged in LDS in the prologue; lane pairs swapping bf16
halves for 4-byte stores (`../gemm/epilogue.md` §3). Only the first two rows of its tile table are reached: 16 × 64
to m 64, 32 × 64 to m 256, K stages of 512 (6, 8, 12 at K 3072, 4096, 6144). With more than one row of tiles and a
column-tile count that is a multiple of 8, the column tiles go on grid x (`../gemm/schedule_and_locality.md` §2):
at N 6144 from m 17, at N 128 at no m. m is compiled in: a launcher per m.

**`kernel_2.py` (Gluon, N 6144 × K 2048): one wave, 32 columns, all of K in registers.** Rows cut into blocks of 1,
2, 4, 8 or 16 (§ Code 4), each with its own tuning row; a ragged last block compiles masked loads and stores; 192
one-wave programs per row block. No LDS: A loaded in the MFMA operand layout, B by buffer loads whose offsets
address the shuffle directly (§ Code 2; the five spellings are one address, a tuned choice). With blocks of 1, 2, 4
rows, four K groups are folded onto the rows of one unit-scale `mfma_scaled` and the diagonal kept
([triton/gemm](../triton/gemm.md) §4); blocks of 8 fold two, blocks of 16 take one per call (§ Code 3). Fold:
`gl.fma(partial, S_a · S_b, acc)` per K group in K order ([triton/gemm](../triton/gemm.md) §2); after the groups a
mask names, an empty tied inline asm fixes where the accumulator lives
([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §8).

**`kernel_3.py` (Gluon, N 2048 × K 2048): K over the waves, summed through LDS** (§ Code 5). `_profile` picks the
profile whose row panel divides m: 8 rows (16 columns, 8 waves) for multiples of 8 from 16, 4 rows (16 columns, 4
waves) for m 8 and other multiples of 4, 2 rows for other even m, 1 row for odd (8 columns, 4 waves); m 4 its own;
(2048 / columns) × (m / rows) programs. The accumulator is rank 3 on `AMDMFMALayout(4, [16, 16, 32], False,
[waves, 1, 1])`, K cut into a slice per wave, K groups folded as in `kernel_2.py` on the plain fp8 MFMA
([triton/gluon/mfma](../triton/gluon/mfma.md) §8); `_readout` sums the waves' slices through LDS in a fixed order
and stores bf16 with `.wt`: [cases/a8w8_small_n_large_k](a8w8_small_n_large_k.md) in Gluon. Program ids map to
column tiles by an odd multiplier or by strips, plus a rotation in one profile ([triton/gemm](../triton/gemm.md) §8).

**The code objects** (no device source): compressed gfx950 code objects, a table from m to code object for the 20
stored sizes, and one 51-line host launching the one for the call's m on a one-dimensional grid:

| N × K | Code objects | Grid, workgroups | Threads a workgroup |
|---|---|---|---|
| 7168 × 2048 | 9: m 7; 14; 21; 28; 35–56; 70, 84; 98–126; 140–182; 196–224 | 224; 256 at m 196–224 | 64 at m 7; 128 at 14–28; 256 at 35–182; 448 at 196–224 |
| 2048 × 7168 | 11: m 7; 14; 21, 28; 35, 42; 49, 56; 70; 84; 98–126; 140, 154; 168, 182; 196–224 | 256 | 256 at m 7; 128 at 14–70; 256 at 84–224 |
| 8192 × 1536 | 10: m 7; 14; 21, 28; 35, 42; 49, 56; 70, 84; 98–126; 140, 154; 168, 182; 196–224 | 256 | 64 at m 7; 128 at 14–28; 256 at 35–224 |

At N 2048 × K 7168 ten of the eleven "split k across workgroups": a scratch buffer of 0.5 to 7 MiB allocated every
call and 32 or 64 KiB of counters zeroed once and kept per device and code object, "that every launch leaves at
zero". At the two other shapes none takes memory of its own.

**Porting.**
- **`kernel_1.py` at another N or K**: set `_N` and `_K`. Nothing asserts the rest: K a multiple of the K stage
  (512 to m 512), N of the tile's columns and of 128 (the `b_scale` bound), or the floor divisions drop the tail.
  Count the grid at the new N before keeping the thresholds (§ Counter-signals).
- **`kernel_1.py` at an m not a multiple of 4 or of the tile's rows**: the grid rounds m up; bounds from the
  compiled-in m make rows past m read zero and drop their stores, but `a_scale` is staged four rows wide, so a read
  past row m lands in the next K blocks' columns or past the bound, and the kernel relies on the range check taking
  each fp32 of a wider read on its own (`../gemm/datapath.md` §8). Only m 1, 2 and 6 of such m were delivered,
  accuracy stored passed *(field, E1)*.
- **`kernel_1.py` at N 7168 × K 2048** (a shape with code objects and an empty FlyDSL definition; computed, not
  timed): 4 K stages, 112 column tiles on grid x from m 17. At the 20 sizes the thresholds give 112 workgroups at
  m 7 and 14, 224 at 21 and 28, 336 or 448 at m 35–126, 560 or 672 at 140–182, 784 at 196–224: 16 sizes above the
  GPU's 256 CUs, where the code objects launch 224 or 256. This text's times at N 6144 rise by at most 0.3 µs from
  192 to 288 workgroups and step from 480 to 576 *(field, E1)*. Time first the next rows of § Code 1: 32 × 64 at
  m 35–56 and 64 × 64 at m 70–126 (224 workgroups); at m 140–224, 64 × 64 (336 or 448) and 64 × 128 with K stages
  of 256 (168 or 224). 12 of the 20 sizes are not multiples of 4 and only m 224 a multiple of its tile's rows: check
  accuracy at each. The time to beat is the code objects' stored 4.38–11.1 µs, not only the baseline's 6.86–14.2 µs
  (estimated as stored speedup × stored time) *(field, E2)*.
- **`kernel_2.py` at another K**: `K // 128` groups must divide by the folded groups times the batch; the masks and
  the early-weight count index this K's groups. At another N the grid is `N // 32` programs per row block.
- **`kernel_3.py` at another shape**: K slices per wave follow from K; `N // columns` must be a multiple of
  `strips`; the 8-wave profile's exchange layout lists its LDS bases as literals.

## Code

### 1. `kernel_1.py`: the tile by m, and the grid order

`_choose_tiles` (line 109; its rows above m 256: 64 × 64 to m 512, 64 × 128 with K stages of 256 to m 1024, 128 ×
128 above); the grid order from line 160.

```python
    if m <= 64:
        return dict(tile_m=16, tile_n=64, tile_k=512, swap_grid=True)
    if m <= 256:
        return dict(tile_m=32, tile_n=64, tile_k=512, swap_grid=True)
```

```python
    _gx = (M + tile_m - 1) // tile_m
    _gy = N // tile_n
    swap_xy = (swap_grid and _gx > 1 and _gy % 8 == 0)
    _grid = (_gy, _gx, 1) if swap_xy else (_gx, _gy, 1)
```

### 2. `kernel_2.py`: a 16 × 16 shuffled `b` addressed from Gluon

`_packed_weight_offsets` (line 70): the byte offset of `W[n, k]`; STYLE 2, 6, 8 and `LINEAR_K` spell the same
address otherwise.

```python
def _packed_weight_offsets(n, k, K: gl.constexpr, LINEAR_K: gl.constexpr=False, STYLE: gl.constexpr=0):
    # ...
    else:
        return n // 16 * (K * 16) + k // 32 * 512 + k // 16 % 2 * 256 + n % 16 * 16 + k % 16
```

### 3. `kernel_2.py`: K groups on the MFMA rows, the diagonal, the fp32 fold

`_consume` (line 128; `_register_tie`, the empty tied asm, at line 39). `PACK` is the K groups folded.

```python
        product = gl.amd.cdna4.mfma_scaled(a, None, 'e4m3', b, None, 'e4m3', zero)
        if PACK > 1:
            fields = product.reshape((M, PACK, PACK, BN)).permute((0, 3, 1, 2))
        for p in gl.static_range(PACK):
            if PACK > 1:
                partial = gl.convert_layout(_select_last(_select_last(fields, p), p), OUT)
            # ...
            acc = gl.fma(partial, sx[:, None] * sw, acc)
```

### 4. `kernel_2.py`: row blocks and the launch

`_BLOCK_ROWS` and `_block_rows` (line 251); `run` (line 260) asserts N 6144 × K 2048 and launches
`(partitions, n // (32 * partitions), ⌈m / rows⌉)`.

```python
_BLOCK_ROWS = {1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 6: 8, 7: 8, 8: 8}


def _block_rows(m):
    if m in _BLOCK_ROWS:
        return _BLOCK_ROWS[m]
    return 16 if m % 16 == 0 or m > 32 else 8
```

### 5. `kernel_3.py`: a slice of K per wave in one MFMA, the fold, the profile by m

`_fold` (line 186); the MFMA from line 257; `_profile` (line 270, Mechanism); `run` asserts N = K = 2048 (line 286).

```python
    mma: gl.constexpr = gl.amd.AMDMFMALayout(4, [16, 16, 32], False, [C.waves, 1, 1])
    # ...
    dot = gl.amd.cdna4.mfma(a, b, gl.zeros((S, C.rows * P.count, C.cols * P.count), gl.float32, mma))
    view = _diagonal(dot, C)
    # ...
    _readout(_fold(view, sa, sw, C), Y, first_m, tile, N, C, reserved)
```

## Result

Stored speedups (baseline's time over the kernel's, one run each) *(field, E1, E2)*, one launch a call; programs and
workgroups counted from the sources; a range is over the row's sizes.

| N × K | Source | m | Tile or block; workgroups or programs | Stored speedup | Kernel, µs |
|---|---|---|---|---|---|
| 6144 × 3072 | `kernel_1.py` | 1–16 | 16 × 64; 96 | 1.744–1.89 | 8.39–9.12 |
| | | 24–64 | 16 × 64; 192–384 | 1.637–1.853 | 8.61–9.14 |
| | | 72–128 | 32 × 64; 288–384 | 1.431–1.732 | 9.3–10.4 |
| | | 136–160 | 32 × 64; 480 | 1.623–1.658 | 10.9–11.2 |
| | | 168–256 | 32 × 64; 576–768 | 1.181–1.37 | 13.4–14.8 |
| 6144 × 4096 | `kernel_1.py`, `_K` 4096 | 1–32 | 16 × 64; 96–192 | 1.092–1.133 | 9.64–9.93 |
| | | 40–64 | 16 × 64; 288–384 | 1.082–1.259 | 10.1–10.5 |
| | | 72–128 | 32 × 64; 288–384 | 1.25–1.433 | 11.4–12.3 |
| | | 136–160 | 32 × 64; 480 | 1.211–1.343 | 13.2–13.5 |
| | | 168–192 | 32 × 64; 576 | 1.093–1.103 | 16.2–16.5 |
| | | 200 | 32 × 64; 672 | 1.07 | 17.0 |
| 128 × 6144 | `kernel_1.py`, `_N` 128, `_K` 6144 | 1–64 | 16 × 64; 2–8 | 1.092–1.168 | 11.8–12.6 |
| 6144 × 2048 | `kernel_2.py` | 1–8, 16 | blocks of 1–16 rows; 192 | 1.577–1.626 | 4.27–4.48 |
| | | 9–15 | blocks of 8; 384 | 1.418–1.466 | 4.8–4.98 |
| | | 18, 20, 24 | blocks of 8; 576 | 1.217–1.295 | 5.32–5.65 |
| | | 28 | blocks of 8; 768 | 1.099 | 6.29 |
| | | 32 | blocks of 16; 384 | 1.234 | 5.58 |
| | | 36–48 | blocks of 16; 576 | 1.181–1.311 | 6.61–7.32 |
| | | 52–60 | blocks of 16; 768 | 1.067–1.076 | 8.1–8.19 |
| | | 68–80 | blocks of 16; 960 | 1.148–1.305 | 8.44–9.56 |
| 2048 × 2048 | `kernel_3.py` | 1, 3, 5, 7, 9 | 1 row × 8 columns, 4 waves; 256–2304 | 1.433–1.45 | 4.46–4.47 |
| | | 11, 13, 15 | the same; 2816–3840 | 1.335, 1.206, 1.107 | 4.83, 5.34, 5.84 |
| | | 2, 6, 10, 14, 18 | 2 rows × 8 columns, 4 waves; 256–2304 | 1.423–1.461 | 4.42–4.55 |
| | | 4 | 4 rows × 8 columns, 4 waves; 256 | 1.448 | 4.45 |
| | | 8, 12, 20, 28 | 4 rows × 16 columns, 4 waves; 256–896 | 1.451–1.549 | 4.18–4.46 |
| | | 36, 44, 52 | the same; 1152–1664 | 1.355, 1.197, 1.113 | 4.79, 5.39, 5.76 |
| | | 16–48 by 8 | 8 rows × 16 columns, 8 waves; 256–768 | 1.502–1.533 | 4.21–4.26 |
| | | 56, 64, 72, 80 | the same; 896–1280 | 1.355, 1.314, 1.177, 1.124 | 4.74, 4.88, 5.5, 5.66 |
| 2048 × 7168 | code objects | 7–224 (20 sizes) | 256 workgroups | 1.221–2.184 | 5.29–13.7 |
| 8192 × 1536 | code objects | 7–224 (20 sizes) | 256 workgroups | 1.166–1.918 | 4.38–8.56 |
| 7168 × 2048 | code objects | 7–182 (17 sizes) | 224 workgroups | 1.305–1.794 | 4.38–8.42 |
| | | 196, 210, 224 | 256 workgroups of 448 threads | 1.06, 1.286, 1.276 | 10.9, 11.0, 11.1 |

FlyDSL definitions with no source and nothing stored, N × K: m. 2048 × 7168 and 8192 × 1536: the code objects' 20
sizes and 256, 512, 1024, 2048; 7168 × 2048: the 20 sizes; 768 × 7168: 1, 2, 4, 8, 16, 32, 64, 128, 256; 1536 ×
7168 and 7168 × 768: 1, 2, 4, 16, 32, 64; 6144 × 7168 and 7168 × 3072: 1, 2, 4, 8, 16, 32; 7168 × 4096: 1, 2, 4,
16, 32; 7168 × 16384: 256, 512, 1024, 2048. Not timed: any port; another tile or block size at the weak sizes.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later, Triton 3.8 or later and HIP 7.15 or later as the definitions require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of seven kernel definitions as of this month, one run per definition; the ruler's settings are not stored with the values] fp8 block-scaled GEMM, shuffled B, baseline aiter's block-scaled fp8 GEMM for a preshuffled B: 182 stored sizes at N 6144 × K 3072 (37), N 6144 × K 4096 (30), N 128 × K 6144 (13), N 6144 × K 2048 (32), N 2048 × K 2048 (30), N 2048 × K 7168 (20) and N 8192 × K 1536 (20), per size band as in § Result; none below 1.05, the lowest 1.067 at N 6144 × K 2048, m 60; the accuracy check stored with every size reads passed
- E2 [2026-12, gfx950 (MI355X), HIP 7.15 or later as the definition requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the definition of code objects as of this month, one run; the ruler's settings are not stored with the values] N 7168 × K 2048, m: speedup (µs): 7: 1.566 (4.38); 14: 1.553 (4.42); 21: 1.545 (4.56); 28: 1.473 (4.78); 35: 1.449 (5.43); 42: 1.48 (5.38); 49: 1.461 (5.37); 56: 1.43 (5.52); 70: 1.794 (6.11); 84: 1.787 (6.21); 98: 1.501 (7.34); 112: 1.498 (7.43); 126: 1.516 (7.4); 140: 1.322 (8.13); 154: 1.32 (8.18); 168: 1.308 (8.29); 182: 1.305 (8.42); 196: 1.06 (10.9); 210: 1.286 (11.0); 224: 1.276 (11.1); the accuracy check stored with every size reads passed (fp8 block-scaled GEMM, shuffled B, code objects, baseline aiter's block-scaled fp8 GEMM for a preshuffled B)
