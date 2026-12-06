---
title: "fp8 block-scaled GEMM, shuffled B: N 4096 × K 256–8192, N 8192 / 32768 × K 1024, N 16384 / 65536 × K 1536, N 7168 × K 384 — one structure per shape; skinny paths at large N and small m; N 4096 with K 256, 512, 1024 at small m sits at aiter"
kind: case
ops: [gemm]
dtypes: [fp8]
regimes: ["M 1-64", "M 128-512", "M 1024-4096", skinny, large-N, short-K]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned fp8 block-scaled GEMM, per size, kernel times from a rocprofiler-sdk kernel tracer", value: "1.010–1.857; 5 of 13 sizes ≥ 1.03", gpu: MI355X, workload: "N 4096 × K 256, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned fp8 block-scaled GEMM, per size, kernel times from Kineto", value: "0.986–1.474; 5 of 13 sizes ≥ 1.03", gpu: MI355X, workload: "N 4096 × K 512, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-11-05"}
  - {metric: "speedup over aiter's tuned fp8 block-scaled GEMM, per size, kernel times from a rocprofiler-sdk kernel tracer", value: "0.809–1.110; 2 of 13 sizes ≥ 1.03", gpu: MI355X, workload: "N 4096 × K 1024, m 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096", date: "2026-11-09"}
---

# fp8 block-scaled GEMM at N 4096 across K, at large N with K 1024 and 1536, and at N 7168 with K 384

> **Which aiter.** Measured against aiter `dbd8bf5`; a task's aiter 0.1.30 names FlyDSL kernels at many GEMM shapes
> (`analysis/advise.py` part 3) and is faster at some. Time the baseline at your shape.

| File under `sources/a8w8_n4096_k_sweep/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, N 4096 × K 256, m 1–4096: the whole K in one tile, the weights as the MFMA's first operand; one wave at m ≤ 16, four above | 590 |
| `kernel_2.py` | FlyDSL, N 4096 × K 4096, m 1–4096: K over 8 or 4 waves at m ≤ 32, two K halves with a DMA ring each at m 64–256, one DMA ring from m 512 | 1,203 |
| `kernel_3.py` | FlyDSL, N 4096 × K 8192, m 1–4096: four waves on a quarter of K each at m ≤ 32; K split 4 or 2 ways across workgroups at m 64–256, folded by the last to arrive | 1,468 |
| `kernel_4.py` | FlyDSL, N 65536 × K 1536, m 1–16: the skinny path, a 16-row slab of A in LDS behind one barrier, four waves of 16 columns, weights streamed into registers | 325 |
| `kernel_5.py` | FlyDSL, N 4096 × K 2048, m 1–4096: no K split; four waves along N, A through a 2-stage swizzled LDS ping-pong, B into registers | 637 |
| `kernel_6.py` | FlyDSL, N 4096 × K 1024, m 1–4096: four waves and no K split, but at m 4, 8, 16 eight waves with a K block each, summed by wave 0 | 720 |
| `kernel_7.py` | FlyDSL, N 4096 × K 512, m 1–4096: no K split; all of K in one 16×64 tile at m ≤ 64, A DMA'd into LDS once a workgroup from m 256 | 920 |
| `kernel_8.py` | FlyDSL, N 32768 × K 1024, m 1–4096: the skinny path at m ≤ 32, 8-wave 128×128 tiles at m 64–256, 4-wave 256×128 from m 512 | 1,493 |

The N 8192 × K 1024, N 16384 × K 1536 and N 7168 × K 384 kernels are described below but not carried.

## Applies when

- a (m, k) and b (n, k) fp8 e4m3fn, b in aiter's 16×16 `shuffle_weight` order, one fp32 a-scale per 1×128 of a from
  a column-major payload (`S_a[i, kb] = a_scale_flat[kb·m + i]`), one fp32 b-scale per 128×128 of b,
  `out = (a·S_a) @ (b·S_b).T`, no bias, bf16 out. Accuracy: atol = rtol = 1e-2 against a reference, not bit for bit.
- Each (N, K) pair has its own kernel. The six N 4096 kernels and the two K 1024 kernels are built for m = 1, 2, 4,
  …, 4096; N 16384 × K 1536 for m = 1, 2, 4, 16, 32, N 65536 × K 1536 for m = 1, 2, 4, 8, 16, N 7168 × K 384 for
  m = 64, 128. N 65536 at m = 32 and N 7168 at m = 1–32 and 256 have no kernel and run aiter.
- Baseline: aiter's tuned fp8 block-scaled GEMM for preshuffled weights; a size is won from 1.03 over it.
- The eleven kernels are eleven designs. N 16384 / 65536 × K 1536 are built like N 32768 × K 1024's skinny path,
  N 7168 × K 384 like N 4096 × K 256's whole-K tile.

## Counter-signals

- **N 4096 × K 256, 512, 1024 at m ≤ 128 (K 1024 also to m 1024): at or near aiter; at the smallest m the kernel sat
  near the earlier timers' floor.** K 256 reads 1.010–1.026 at m ≤ 64 and 1.022 at m = 128
  *(field, E1)*. K 512 reads 0.986–1.000 at m ≤ 128 *(field, E2)*: no K split, one 16×64 tile holds all of K at
  m ≤ 64 (64 workgroups at m ≤ 16); `kernel_7.py` stores 0.988–1.029 at m 1–256 on 4.41–4.65 µs, best 1.006 at m = 2,
  where 1.05 needs 4.23 µs (estimated: stored speedup × stored time, over 1.05), under an empty kernel's 4.34 µs in
  E15's run; at m = 1 it stores 0.998 on 4.42 µs, a row-major a-scale text 1.011 on 4.52 µs *(field, E20)*. K 1024 clears 1.03 only at
  m = 2048, 4096 (1.105, 1.110); its four-wave body reads 0.809–1.005 at m = 1, 2 and 32–1024; its eight-wave split at
  m = 4, 8, 16 reads 0.998–1.000, 1.073–1.080 the run before *(field, E3, E9)* and 1.04–1.05 in a paired run where the
  Kineto and tracer rulers agreed within 0.5% *(field, E15)*. There the kernel takes 4.35–4.37 µs, about an empty
  kernel's 4.34 µs, so the ratio only measures how far aiter sits above that floor. These readings and the stored
  values were taken on the ruler's earlier timers (Kineto, then the earlier tracer), whose floor was about 4 µs; its
  timer since it signals only the timed kernels reads an empty kernel at about 2.2 µs
  (`../pitfalls/profiled_timer_floor.md` E9) and no longer holds such sizes at that floor.
- **N 7168 × K 384 at m ≤ 32 reads 1.020–1.028: no kernel ships there.** The kernel's time is flat, 4.23–4.31 µs at
  m = 1–128, and so is aiter's up to m = 32, 4.38–4.41 µs; the margin opens only where aiter's grows, 4.47 µs at
  m = 64, 4.90 µs at m = 128 *(field, E12)*. At m ≤ 16 a 16×16 one-wave tile (448 workgroups), at m = 32 16×64 four
  waves (224). m = 256 was not measured.
- **Sizes within a few percent of 1.03 cross it between runs: do not count them on one run.** Across six to ten runs
  per kernel: N 4096 × K 256 m ≤ 64 0.986–1.043 (≥ 1.03 only in the first), m = 128 1.002–1.038; K 512 m = 256
  0.997–1.044; K 1024 m = 4, 8, 16 0.998–1.085, below 1.03 in four of ten runs, the latest among them, m = 32
  1.004–1.032; K 2048 m = 2048 1.023–1.073; K 8192 m = 4096 1.005–1.100; N 32768 × K 1024 m = 64 1.016–1.026 in five
  runs, then 1.061 *(field, E9)*. For the three newer kernels, between Kineto and the tracer every time read 0.2–3.2% higher, ratios moved −1.2%
  to +1.0%, and N 7168 × K 384 m = 8 (1.031 → 1.028) and N 65536 × K 1536 m = 32 (1.035 → 1.026) crossed 1.03
  *(field, E13, E11, E12)*.
- **N 32768 × K 1024 m = 64 and N 65536 × K 1536 m = 32, where the skinny path widens to 128 columns: try the 64-row
  slab made correct, or 32-row slabs on two M blocks (`MULTI_M`, unused at 32 rows); none timed.** N 32768 at m = 64
  reads 1.061 against 1.319–1.500 at m ≤ 32 (16- or 32-row slabs, 64 columns, 512 workgroups), 1.016–1.026 in five
  runs before *(field, E8, E9)*; with 64 columns at m = 64 it is about 1% slower *(field, E16)*, so width is not the
  main cause. `kernel_8.py` sets `SKINNY_MAX_M = 32` (line 1347; its comment: the skinny tiles are wrong at m 33–64 on
  FlyDSL 0.4.2), so m = 64 runs m = 128's 128×128 tile (8 waves, 3-stage ring, 256 workgroups), half its rows past
  m: 1.078 (9.04 µs), 92% of m = 128's 9.87 µs, against 1.234 (7.98) at m = 32 *(field, E20)*. aiter's, estimated
  as above, is 9.85, 9.75, 14.7 µs at m 32, 64, 128: 1.05 at m = 64 needs 9.28 µs, which the stored 9.04 µs meets. N 65536 at m = 32 (32-row
  slab, 8 waves, 512 workgroups, 4 K blocks in flight instead of 8) reads 1.026 against 1.047–1.092 at m ≤ 16; its
  time rises from 16.66 to 18.60 µs, aiter's from 18.22 to 19.09 µs *(field, E11)*; 64 columns there are about 2%
  faster, a third of that drop *(field, E16)*.
- **N 65536 × K 1536 m ≤ 16: 5–9% under a read-roof cap; little left.** The kernel reads its 100.7 MB of weights in
  16.50–16.66 µs, an estimated 6.0–6.1 TB/s; aiter, at 17.34–18.22 µs, 5.5–5.8 TB/s *(field, E11)*. The fastest of 17
  read-only kernels over the same bytes reached 6.1 TB/s (6.8 TB/s over ten times the bytes): within about 2% of a
  pure read; a kernel at that speed would be an estimated 1.06–1.11 over aiter *(field, E17)*.
- **N 16384 × K 1536: the margin follows aiter's time, not the kernel's.** The kernel takes 5.17–5.61 µs at all five
  sizes; aiter 9.70–10.73 µs at m = 1, 4, 16 (1.868–1.945), 6.91–7.92 µs at m = 2, 32 (1.328–1.408) *(field, E10)*:
  aiter 0.1.21.dev66+gdbd8bf5bd's table names its Triton kernel at m = 1, 4, 16 and a CK kernel at m = 2, 32 (S12);
  `get_CKGEMM_config` tries M exactly, then padded (`../gemm/small_m.md` §7, S13). Another aiter table moves these.
- **N 4096 × K 8192 at m = 64, 128: split-K 4 across workgroups folded in arrival order; where two runs must give
  the same bytes, use a fixed order** (`../gemm/correctness.md` §8, `../gemm/small_m.md` §4). Each split stores its
  fp32 partial and bumps an agent-scope counter; the last to arrive adds its own partial, then the others from split
  (own + 1) mod 4 (`kernel_3.py` `finish`, line 962), so the output bits can differ between runs. At m = 256 (split 2)
  the sum does not depend on the order. The counters persist between calls: zeroed once per shape (`torch.zeros`),
  the last arriver subtracts the split count; two streams calling the same size at once would share them.
- **m > 4096, or another N or K: re-derive the tables.** A larger m takes a kernel's last row, untimed there. At
  m = 4096 the N 4096 × K 4096 and K 1024 kernels, 1024 workgroups each, read 0.79 and 0.73 of aiter 0.1.30's speed
  (`../pitfalls/speedup_from_another_ruler.md` E11, E6): from m 4096 start from aiter's block-scaled 8-wave kernel
  (`../flydsl/kernels/flydsl_kernel_library.md` § Dense GEMM families; `../gemm/mainloop.md` §1). In the K 4096 kernel
  three paths change without an error at another shape: the batched weight-scale loads compile only where a wave owns
  4 or 8 K blocks, the XCD patch applies only on a grid 32 tiles wide, the tile widths give 256 workgroups only at
  N 4096. After a port, print what each size runs (`../gemm/workflow.md` Step 0).

## Mechanism

Shared by the eleven kernels:

- **One 16×16×128 fp8 MFMA per 128-wide K block** into a zeroed fp32 partial, folded into the accumulator with
  S_a·S_b by one FMA in most bodies (`../gemm/mainloop.md` §5; `kernel_4.py` line 241); N 4096 × K 256 and N 7168 × K 384 keep
  their two or three K-block partials apart and combine them once at the end. S_a·S_b is formed before the K loop,
  in registers or staged in LDS once per workgroup (at some or all sizes of N 4096 × K 512, 2048, 8192, N 8192 and
  32768 × K 1024).
- **B straight to registers** from the 16×16 preshuffled layout, two 16-byte loads per lane per K block
  (`../gemm/datapath.md` §10); N 4096 × K 4096 at m ≥ 64 and N 32768 × K 1024 at m ≥ 128 DMA B into LDS, where
  several waves share it (`../gemm/datapath.md` §7).
- **A through XOR-swizzled LDS** for most sizes (`../gemm/datapath.md` §2, §5); the skinny paths (N 32768 × K 1024 at m ≤ 64,
  N 16384 and 65536 × K 1536) store the whole slab once with its row stride padded by 16 bytes (`../gemm/datapath.md`
  §3).
- **No K split at K ≤ 2048** except N 4096 × K 1024 at m 4–16. K 4096 splits inside the workgroup at m ≤ 256; K 8192
  inside at m ≤ 32 and 256–512, across workgroups at m 64–256 (`../gemm/grid_pricing.md` §2).
- **Configuration per m from a table**, compiled once per size (`lru_cache`, `functools.cache`); XCD-aware tile order
  in five kernels (`../gemm/schedule_and_locality.md` §2).

Per kernel (tiles are rows × columns):

- **N 4096 × K 256**: whole K in one tile; 16×16 one wave (m ≤ 16), 16×64 (32, 64), 32×64 (128, 256), 32×128 (512,
  1024), 64×128 (2048, 4096); 128 to 2048 workgroups. Weights are the MFMA A operand, a lane holds 4 adjacent
  columns. A into registers at m ≤ 4, else into swizzled LDS. Stores: m ≤ 64 direct 8-byte; above, C transposed
  through LDS into 16-byte row stores, sc0|sc1 to m = 1024, nt above (`../gemm/epilogue.md` §3, §5).
- **N 4096 × K 512**: no K split. m ≤ 64 16×64 with all of K in one LDS stage; m = 128 32×64, two 256-deep stages;
  m 256, 512 32×128 and m 1024–4096 64×128, every A K tile DMA'd (`BufferCopyLDS128b`) into its own LDS buffer in the
  prologue, B in 4 register stages; at m 2048, 4096 a workgroup walks 2 and 4 adjacent 128-column subtiles over its
  resident A and issues the next subtile's first MFMA before this one's epilogue.
- **N 4096 × K 1024**: at m 4, 8, 16 a 16×16 tile, 8 waves, one K block each, A and B in registers; wave 0 sums the 8
  partials from LDS in K-block order (§ Code; 256 workgroups). Other m: four waves along N, A through a 2-stage
  swizzled LDS ping-pong, B double-buffered in registers, `preshuffle_gemm`-style interleave hints
  (`../gemm/schedule_and_locality.md` §3, `../flydsl/gemm.md` § mainloop §8, `../flydsl/guides.md` §
  gemm-optimization); tiles 16×64×256 (m ≤ 32) to 64×256×128 (m ≥ 1024), 64–1024 workgroups.
- **N 4096 × K 2048**: no K split; tiles 16×64×512 (m ≤ 64) to 128×128×128 (2048, 4096), four waves along N; S_a·S_b
  for all 16 K blocks in LDS; at 32 ≤ m ≤ 1024 the N tiles run along grid x so workgroups sharing a B panel land on
  one XCD. Epilogue: lane pairs swap bf16 halves with one DPP `quad_perm`, 4-byte stores (`../gemm/epilogue.md` §3).
- **N 4096 × K 4096**: MFMA transposed, 8-byte stores. m ≤ 32: 16×16 or 16×32 tile, K over 8 waves (m 1, 2) or 4,
  reduced from LDS in a fixed order. m 64–256: two K halves per workgroup, each with its own async-DMA LDS ring,
  handing partials over through the idle B ring. m ≥ 512: 64×128 or 128×128, A and B DMA'd into a 5-, 3-, 2-, 2-stage
  ring (m 512–4096); at m 2048, 4096 a tile patch per XCD. 256 workgroups to m = 1024, 512 at 2048, 1024 at 4096.
- **N 4096 × K 8192**: m ≤ 32 16×16 or 32×16, four waves of 16 K blocks each, A by async DMA into a wave-private
  ring, partials summed in wave order (256 workgroups); m 64, 128 split-K 4 across workgroups; m 256 split-K 2 with
  two 4-wave groups per workgroup; m 512 the two groups unsplit; m 1024 64×128; m 2048, 4096 64×256. Each XCD gets
  contiguous (N tile, split) panels, so all K slices of a tile share one L2.
- **N 8192 × K 1024**: no K split, four waves; 32×64 (m ≤ 64) to 128×128 (m ≥ 1024), 128 to 2048 workgroups; MFMA
  transposed except at m = 128; from m = 128 A by async DMA into a 2- or 3-slot permuted, swizzled ring; B two K blocks
  ahead below m = 1024.
- **N 32768 × K 1024**: m ≤ 32 the skinny path (weights as MFMA A in registers, the slab through LDS once behind one
  barrier, a wave per 16-column tile over all of K). m = 128 8 waves, 128×128, 3-stage ring, the two wave groups
  alternating loads and MFMAs at raised priority (`s_setprio`); m = 256 the same swapped; m ≥ 512 4 waves, 256×128,
  two workgroups per CU. From m = 128 both operands DMA'd into LDS; `permlane16_swap` pairs tiles into 16-byte stores.
- **N 16384 × K 1536**: the skinny path compiled per m: 256 workgroups of four waves, one dispatch round on 256 CUs
  (`../gemm/grid_pricing.md` §1), a 16- or 32-row slab at a 1552-byte stride; weights all 12 K blocks up front at
  m ≤ 4, 9 in flight at m 16, 32, `nt` at m ≤ 4 and 32 (`../gemm/small_m.md` §6). Only the slab loads covering the m
  real rows are issued (the buffer range reads zero past m); at m 16, 32 the slab comes in six K slices interleaved
  with the weight loads, each behind its own barrier. Kernarg preload of 5 pointers into SGPRs, checked in the ISA.
- **N 65536 × K 1536**: the same path, one configuration: 1024 workgroups, 16-row slab, `waves_per_eu` 4, 8 of 12
  K blocks of weights in flight, every load `nt` (aux 2); slab rows past m read zero (`../gemm/datapath.md` §8); b-scales
  to SGPRs by `readfirstlane`. Slab and weight stream in § Code.
- **N 7168 × K 384**: N 4096 × K 256's whole-K tile at three K blocks, weights in registers before the first MFMA;
  m = 64 16×64, m = 128 32×64, four waves, 448 workgroups.

**Porting** (read from the source; not timed). All carried kernels build once per m with N, K and the 128-wide scale
block as literals; the three N 4096 kernels of § Code refuse another n, k or scale shape, the N 65536 kernel checks
none. A port to another K re-derives the LDS of a whole-K tile or slab (`kernel_1.py`: tile rows × K bytes;
`kernel_4.py` `_skinny_cfg`, line 284: slab rows × (K + 16)), every wave or workgroup split against K / 128 and the
cover checks (`kernel_2.py`: the two-half body is keyed to exactly m 64, 128 and multiples of 32 in 256–511, the ring
to multiples of 32, 64 or 128 from m 256; a row whose DMA rounds would not cover its tile falls to the next body
without a message), the K tiles of a wave and a split (`kernel_3.py`: the split count must be a power of two; counters zeroed
once per m). In `kernel_1.py` the m thresholds also key A into registers (m ≤ 4), one wave (m ≤ 16), a C tile of its own
(m 512, 1024), the grid's axes swapped (from 2048) and the store's cache policy. A port to another N re-derives the tiles for the grid and both XCD maps: off their grids they fall back
to plain order.

## Code

Port from the whole kernels; the entries are the per-m plans and the workgroup maps. `kernel_5.py` is
[a8w8_shuffled_b_n6144_n2048](a8w8_shuffled_b_n6144_n2048.md)'s `kernel_1.py` but for `_N` and `_K`; its porting notes
are there. Other pieces: the split-K fold `kernel_3.py` line 962, the slab and weight stream `kernel_4.py` lines 93
and 174, the eight-wave sum `kernel_6.py` line 592.

### 1. N 4096 × K 256: the per-m tiles and the plan of the whole-K tile

`kernel_1.py` `_pick_tiles` (line 510) returns (tile rows, weight columns, store cache policy); `_compile` (line 98)
stages tile rows × K bytes of A, with one wave at m ≤ 16 and A straight into registers at m ≤ 4.

```python
    if m <= 16:
        return 16, 16, CPOL_SC1
    if m <= 64:
        return 16, 64, CPOL_SC1
```

Workgroups of a tile: `../gemm/grid_pricing.md` §1. Cache policy on the store: `../gemm/epilogue.md` §5.

### 2. N 4096 × K 4096: the wave split at small m and the rule that picks one of three bodies

`kernel_2.py` `_pick_config` (line 44): a row is (`TM`, `TN`, `WM`, `WN`, `KS`), a wave tile of 16·`TM` × 16·`TN`,
`WM` × `WN` waves side by side, `KS` waves splitting K. The body is chosen at line 1133: two K halves
(`_compile_large_sk2`), the ring (`_compile_large`), else the wave split (`_compile`).

```python
if 256 <= M < 512 and M % 32 == 0 and _sk2_cfg_ok(M, _SK2_CFG):
    exe = _compile_large_sk2(M, *_SK2_CFG)
elif M in _SK2_CFG_SMALL and _sk2_cfg_ok(M, _SK2_CFG_SMALL[M]):
    exe = _compile_large_sk2(M, *_SK2_CFG_SMALL[M])
elif lcfg is not None and _large_cfg_ok(M, lcfg):
    exe = _compile_large(M, *lcfg)
```

Not this after a change of N, K or a tile: trusting that a size still runs the body its row names. A row that fails
its cover check falls through, in the end to the wave-split body, with no message; print what each size runs
(`../gemm/workflow.md` Step 0). A K split inside the workgroup: `../gemm/grid_pricing.md` §2.

### 3. N 4096 × K 4096: the cover check of a ring row and the XCD patch

`kernel_2.py` `_large_cfg_ok` (line 453) rejects a ring row (`BM`, remap, `TM`, `TN`, stages, schedule) whose DMA
rounds would not cover the tile; `_xcd_map` (line 466) gives each XCD (`bid % 8`) a compact 8×8 patch of tiles, on
two grids only (32×32 and 16×32), else plain order.

```python
    if remap and grid_n == 32 and grid_m == 32:
        x = bid % 8
        local = bid // 8
        bm = (x // 2) * 8 + (local % 64) // 8
        bn = (x % 2) * 16 + (local // 64) * 8 + local % 8
        return bm, bn
```

Tile order across XCDs: `../gemm/schedule_and_locality.md` §2. Buffer→LDS DMA rounds: `../gemm/datapath.md` §5.

### 4. N 4096 × K 8192: the tile, the K splits and the wave groups per m, and the panel an XCD owns

`kernel_3.py` `_pick_tiles` (line 234) returns (tile rows, tile columns, K splits across workgroups, 4-wave groups
splitting K inside a workgroup), reached from m 64 (m ≤ 32 takes the skinny builder). `_xcd_remap` (line 197) maps
(row tile, column tile, split) so each XCD owns contiguous (N tile, split) panels, when the panels divide by 8 and
the splits are a power of two.

```python
    if m <= 128:
        return 64, 128, 4, 1
    if m <= 256:
        return 64, 128, 2, 2
```

Not this where two runs must give the same bytes: the fold these splits end in (§ Counter-signals). Pricing a split
across workgroups: `../gemm/grid_pricing.md` §2, `../gemm/small_m.md` §4.

## Result

Baseline aiter `gemm_a8w8_blockscale_bpreshuffle` (dbd8bf5, FlyDSL 0.3.2, read from the runs' setup:
`../pitfalls/measured_a_different_build.md`); the ruler is a one-sided lower bound of the
aiter / kernel time ratio over CUDA-graph replays with L2 flushed, at 16 rounds (32 where undecided), α = 0.025. The
first eight rows come from two runs (tracer-timed, or Kineto-timed for K 512, 2048, 8192), the last three from a
separate tracer-timed run (aiter 0.1.21.dev66+gdbd8bf5bd; the N 65536 × K 1536 row is of the build before the
current one, E11); another run, its ruler not stated, read 1.03 or more at
every size those three are built for *(field, E18)*.

| Kernel | m 1–64 | m 128–512 | m 1024–4096 | ≥ 1.03 |
|---|---|---|---|---|
| N 4096 × K 256 | 1.010–1.026 *(field, E1)* | 1.022 (128), 1.058–1.189 (256, 512) *(field, E1)* | 1.240–1.857 *(field, E1)* | 5 of 13 |
| N 4096 × K 512 | 0.991–1.000 *(field, E2)* | 0.986 (128), 1.044–1.061 (256, 512) *(field, E2)* | 1.177–1.474 *(field, E2)* | 5 of 13 |
| N 4096 × K 1024 | 0.991–1.004 (1–32), 0.956 (64) *(field, E3)* | 0.809–1.005 *(field, E3)* | 0.918 (1024), 1.105–1.110 (2048, 4096) *(field, E3)* | 2 of 13 |
| N 4096 × K 2048 | 1.131–1.215 *(field, E4)* | 1.140–1.302 *(field, E4)* | 1.044–1.112 *(field, E4)* | 13 of 13 |
| N 4096 × K 4096 | 1.447–2.139 *(field, E5)* | 1.193–1.407 *(field, E5)* | 1.151–1.405 *(field, E5)* | 13 of 13 |
| N 4096 × K 8192 | 1.624–2.590 *(field, E6)* | 1.395–1.468 *(field, E6)* | 1.092–1.266 *(field, E6)* | 13 of 13 |
| N 8192 × K 1024 | 1.416–1.626 *(field, E7)* | 1.401–1.486 *(field, E7)* | 1.785–1.847 *(field, E7)* | 13 of 13 |
| N 32768 × K 1024 | 1.319–1.500 (1–32), 1.061 (64) *(field, E8)* | 1.520–1.876 *(field, E8)* | 1.814–2.152 *(field, E8)* | 13 of 13 |
| N 16384 × K 1536 | 1.328–1.945 (1, 2, 4, 16, 32) *(field, E10)* | — | — | 5 of 5 |
| N 65536 × K 1536 | 1.047–1.092 (1–16), 1.026 (32) *(field, E11)* | — | — | 5 of 6 |
| N 7168 × K 384 | 1.020–1.028 (1–32), 1.055 (64) *(field, E12)* | 1.155 (128) *(field, E12)* | — | 2 of 8 |

Every size passes the accuracy check. Stored with the carried kernels, one later run each *(field, E19)*: under 1.05
at m 1–128 on `kernel_1.py` (1.019–1.036), at m 4096 on `kernel_2.py`, `kernel_3.py`, `kernel_5.py` (0.804, 0.741,
0.721), at m 1 on `kernel_4.py` (1.043) and at 12 of 13 sizes of `kernel_6.py` (0.722–1.022); elsewhere 1.059–2.579.

## Evidence

- E1 [2026-11, gfx950, FlyDSL 0.3.2, N=1, one-sided lower bound of the aiter / kernel time ratio over CUDA-graph replays with L2 flushed before each call, kernel times from a rocprofiler-sdk kernel tracer, aiter dbd8bf5] speedup over aiter 1.010–1.857 per size, 5 of 13 ≥ 1.03; m 1–64 1.010–1.026, m 128 1.022, m 256 1.058, m 512 1.189, m 1024–4096 1.240–1.857 (N 4096 × K 256, m 1–4096)
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1 with kernel times from Kineto] speedup over aiter 0.986–1.474 per size, 5 of 13 ≥ 1.03; m 1–64 0.991–1.000, m 128 0.986, m 256 1.044, m 512 1.061, m 1024–4096 1.177–1.474 (N 4096 × K 512, m 1–4096)
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter 0.809–1.110 per size, 2 of 13 ≥ 1.03; m 1 0.991, 2 0.999, 4 0.998, 8 1.000, 16 1.000, 32 1.004, 64 0.956, 128 0.809, 256 0.862, 512 1.005, 1024 0.918, 2048 1.105, 4096 1.110 (N 4096 × K 1024, m 1–4096)
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1 with kernel times from Kineto] speedup over aiter 1.044–1.302 per size, 13 of 13 ≥ 1.03; m 1–64 1.131–1.215, m 128–512 1.140–1.302, m 1024–4096 1.044–1.112 (N 4096 × K 2048, m 1–4096)
- E5 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter 1.151–2.139 per size, 13 of 13 ≥ 1.03; m 1–64 1.447–2.139, m 128–512 1.193–1.407, m 1024–4096 1.151–1.405 (N 4096 × K 4096, m 1–4096)
- E6 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1 with kernel times from Kineto] speedup over aiter 1.092–2.590 per size, 13 of 13 ≥ 1.03; m 1–64 1.624–2.590, m 128–512 1.395–1.468, m 1024–4096 1.092–1.266 (N 4096 × K 8192, m 1–4096)
- E7 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter 1.401–1.847 per size, 13 of 13 ≥ 1.03; m 1–64 1.416–1.626, m 128–512 1.401–1.486, m 1024–4096 1.785–1.847 (N 8192 × K 1024, m 1–4096)
- E8 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter 1.061–2.152 per size, 13 of 13 ≥ 1.03; m 1–32 1.319–1.500, m 64 1.061, m 128–512 1.520–1.876, m 1024–4096 1.814–2.152 (N 32768 × K 1024, m 1–4096)
- E9 [2026-11, gfx950, FlyDSL 0.3.2, N=6–10, every run of the E1 ruler on each kernel, in order; the earliest runs on an earlier version of the ruler, the middle ones with kernel times from Kineto, the latest (E1, E3, E5, E7, E8) from the rocprofiler-sdk tracer] near-threshold sizes: N 4096 × K 256 m 1–64 0.986–1.043 (≥ 1.03 only in the first run), m 128 1.002–1.038 (ten runs); N 4096 × K 512 m 256 0.997–1.044 (seven); N 4096 × K 1024 m 4, 8, 16 0.998–1.085 (below 1.03 in the third, sixth, eighth and tenth of its ten runs; 1.073–1.080 in the ninth), m 32 1.004–1.032 (ten); N 4096 × K 2048 m 2048 1.023–1.073 (eight); N 4096 × K 8192 m 4096 1.005–1.100 (six); N 32768 × K 1024 m 64 1.016–1.026 in its first five runs and 1.061 in the sixth
- E10 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1 in a separate run on one MI355X, 16 rounds per size, aiter 0.1.21.dev66+gdbd8bf5bd] speedup over aiter m 1 1.871, 2 1.328, 4 1.868, 16 1.945, 32 1.408; median kernel / aiter time 5.17 / 9.70, 5.20 / 6.91, 5.23 / 9.78, 5.52 / 10.73, 5.61 / 7.92 µs; worst violation fraction 0 (N 16384 × K 1536, m 1, 2, 4, 16, 32)
- E11 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E10, 16 rounds per size] speedup over aiter m 1 1.047, 2 1.056, 4 1.061, 8 1.065, 16 1.092, 32 1.026; median kernel / aiter time 16.52 / 17.34, 16.50 / 17.46, 16.52 / 17.54, 16.57 / 17.65, 16.66 / 18.22, 18.60 / 19.09 µs; worst violation fraction 0; measured on the build before the current one, which was also built for m 32; the current build moves each slab pass's offset from `soffset` into the lane's offset, the same 295 instructions in a compile-only ISA dump at m 16, and calls the compiled launcher directly (N 65536 × K 1536, m 1–32)
- E12 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E10, 16 rounds per size, 32 at m 8] speedup over aiter m 1 1.021, 2 1.020, 4 1.021, 8 1.028, 16 1.025, 32 1.027, 64 1.055, 128 1.155; median kernel time 4.31, 4.29, 4.29, 4.28, 4.27, 4.29, 4.23, 4.23 µs, aiter 4.40, 4.39, 4.38, 4.40, 4.38, 4.41, 4.47, 4.90 µs; worst violation fraction 0; measured on a build with the same kernel code that was also built for m 1–32 (N 7168 × K 384, m 1–128)
- E13 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E10 with kernel times from Kineto, 16 rounds per size, 32 at N 7168 × K 384 m 1, 8, 16] the same three kernels: N 65536 × K 1536 m 1–16 1.045–1.094, m 32 1.035; N 7168 × K 384 m 1–32 1.020–1.031 (m 8 1.031), m 64 1.055, m 128 1.154; N 16384 × K 1536 m 1, 2, 4, 16, 32 1.894, 1.333, 1.888, 1.966, 1.395; the tracer-timed runs (E10–E12) read every median kernel and aiter time 0.2–3.2% higher
- S12 ROCm/aiter@dbd8bf5:aiter/configs/model_configs/dsv4_a8w8_blockscale_bpreshuffle_tuned_gemm.csv:671 N 16384 × K 1536 on 256 CUs: `triton` at m 1, 4, 8, 16 (:671, :673–675), CK kernel 7 at m 2, 32 (:672, :676); no other bpreshuffle table of that commit lists this (N, K)
- S13 ROCm/aiter@dbd8bf5:aiter/ops/gemm_op_a8w8.py:453 `get_CKGEMM_config` looks up (gfx, cu_num, M, N, K) with M as given, then `get_padded_m` at granularity 0 and 1 (:480); `gemm_a8w8_blockscale_bpreshuffle` (:913) uses it
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=8, per-kernel times of CUDA-graph replays from the rocprofiler-sdk tracer, kernel and aiter paired in each round in one process (the Kineto-timed version in a second process, N=6)] the eight-wave split against aiter at m 4, 8, 16: 1.051, 1.053, 1.041; kernel 4.349–4.370 µs, an empty Triton kernel 4.337 µs; the Kineto-timed version read 0.30–0.48% higher (N 4096 × K 1024)
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=8, the timer of E15, all arms in each round in one process] the skinny path as built (128 columns per workgroup) against the same kernel compiled with 64: N 32768 × K 1024 m 64 9.794 against 9.899 µs; N 65536 × K 1536 (the current build) m 32 18.413 against 17.972 µs, aiter 18.915 µs, m 16 16.628 µs against aiter 18.166 µs
- E17 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=6, the timer of E15, all arms in each round in one process] N 65536 × K 1536 (the current build) m 1–16 16.544–16.791 µs, 6.08–5.99 TB/s on 100.66 MB of weights, aiter 17.348–18.298 µs; the fastest of 17 Triton and HIP read-only kernels over the same 100.66 MB 16.434 µs, 6.125 TB/s, over 1.007 GB 6.84 TB/s; checksums and GEMM outputs correct
- E18 [2026-11, gfx950, FlyDSL 0.3.2, N=?, a separate run; ruler not stated in the record] the three newer kernels at the sizes they are built for: N 16384 × K 1536 1.856, 1.316, 1.849, 1.933, 1.401 at m 1, 2, 4, 16, 32; N 65536 × K 1536 1.047, 1.058, 1.056, 1.061, 1.087 at m 1, 2, 4, 8, 16; N 7168 × K 384 1.044, 1.154 at m 64, 128; all 12 at or above 1.03, accuracy passed at each
- E19 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 6 carried kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_1.py`, m: speedup (µs): 1: 1.02 (4.39); 2: 1.019 (4.42); 4: 1.024 (4.4); 8: 1.024 (4.41); 16: 1.025 (4.41); 32: 1.023 (4.42); 64: 1.027 (4.43); 128: 1.036 (4.43); 256: 1.064 (4.41); 512: 1.149 (4.41); 1024: 1.276 (5.77); 2048: 1.847 (6.22); 4096: 1.464 (12.1); `kernel_2.py`, m: speedup (µs): 1: 2.251 (4.73); 2: 2.231 (4.81); 4: 2.18 (4.9); 8: 1.952 (5.47); 16: 1.874 (5.62); 32: 1.72 (6.15); 64: 1.485 (7.1); 128: 1.229 (9.05); 256: 1.335 (11.7); 512: 1.406 (16.4); 1024: 1.414 (23.0); 2048: 1.182 (38.7); 4096: 0.804 (73.0); `kernel_3.py`, m: speedup (µs): 1: 2.507 (7.82); 2: 2.579 (7.6); 4: 2.564 (7.68); 8: 2.545 (7.73); 16: 2.352 (8.28); 32: 1.866 (10.3); 64: 1.586 (11.9); 128: 1.401 (14.1); 256: 1.458 (19.0); 512: 1.384 (28.2); 1024: 1.239 (47.5); 2048: 1.134 (74.8); 4096: 0.741 (143.0); `kernel_4.py`, m: speedup (µs): 1: 1.043 (16.5); 2: 1.059 (16.5); 4: 1.062 (16.5); 8: 1.066 (16.6); 16: 1.087 (16.7); `kernel_5.py`, m: speedup (µs): 1: 1.187 (5.36); 2: 1.194 (5.35); 4: 1.185 (5.4); 8: 1.173 (5.45); 16: 1.132 (5.62); 32: 1.168 (5.61); 64: 1.176 (5.56); 128: 1.296 (6.02); 256: 1.179 (7.86); 512: 1.127 (11.5); 1024: 1.114 (15.9); 2048: 1.081 (26.2); 4096: 0.721 (46.3); `kernel_6.py`, m: speedup (µs): 1: 0.972 (4.68); 2: 0.979 (4.68); 4: 1.02 (4.49); 8: 1.022 (4.49); 16: 1.014 (4.54); 32: 1.002 (4.7); 64: 0.948 (5.01); 128: 0.819 (6.46); 256: 0.866 (7.08); 512: 1.008 (8.72); 1024: 0.91 (12.8); 2048: 1.109 (17.4); 4096: 0.722 (31.5); the accuracy check stored with every size reads passed
- E20 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of `kernel_7.py`, `kernel_8.py` and another text of the op with a row-major a-scale as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_7.py`, m: speedup (µs): 1: 0.998 (4.42); 2: 1.006 (4.41); 4: 1.003 (4.45); 8: 1.002 (4.42); 16: 1.003 (4.46); 32: 1.001 (4.44); 64: 0.988 (4.5); 128: 0.99 (4.58); 256: 1.029 (4.65); 512: 1.165 (5.38); 1024: 1.272 (6.83); 2048: 1.52 (9.65); 4096: 1.037 (16.9); `kernel_8.py`, m: speedup (µs): 1: 1.36 (7.05); 2: 1.352 (7.09); 4: 1.354 (7.08); 8: 1.365 (7.07); 16: 1.319 (7.36); 32: 1.234 (7.98); 64: 1.078 (9.04); 128: 1.494 (9.87); 256: 1.56 (15.5); 512: 2.006 (22.4); 1024: 2.007 (40.7); 2048: 2.147 (77.3); 4096: 1.849 (152.0); the row-major a-scale text (N 4096 × K 512), m 1: 1.011 (4.52); the accuracy check stored with every size reads passed
