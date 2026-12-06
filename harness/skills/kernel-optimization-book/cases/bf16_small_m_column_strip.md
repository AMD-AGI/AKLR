---
title: "bf16 GEMM, N 6144 × K 4096 and K 6144 at m 1–128 — one narrow column strip of B per workgroup on a full round, its waves splitting every K tile; at K 6144, m 64–128, K split four ways across workgroups and folded in a second launch"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-32", "M 64-128"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size", value: "1.130–1.290; all 8 sizes at or above 1.05", gpu: MI355X, workload: "N 6144 × K 4096, m 1, 2, 4, 8, 16, 32, 64, 128", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size", value: "1.085–1.309; all 7 sizes at or above 1.05; m 64 left out, where the measured build ran a one-launch fold", gpu: MI355X, workload: "N 6144 × K 6144, measured on an earlier build (§ Result), m 1, 2, 4, 8, 16, 32, 128", date: "2026-11-09"}
---

# bf16 GEMM at m 1–128, N 6144 × K 4096 and K 6144: one column strip of B per workgroup

> **Which aiter.** Speedups here were measured against aiter `dbd8bf5`. A task runs aiter 0.1.30, whose tuned
> tables name FlyDSL kernels at many GEMM shapes (`analysis/advise.py` part 3), so at some shapes the newer
> baseline is the faster one. Time the baseline at your shape.

Two FlyDSL kernels for `out = a @ b.T` on 48 and 72 MiB weights, one per (N, K), each built for m 1, 2, 4, …, 128
("m" is M). The K 4096 kernel extends a strip builder first written for N 6144 × K 16384. Band kernels of the same
sizes: [k3_bf16_band_stream.md](k3_bf16_band_stream.md); split-K folds at K 7168:
[k3_bf16_splitk_wide_n.md](k3_bf16_splitk_wide_n.md).

| File under `sources/bf16_small_m_column_strip/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, bf16 GEMM, N 6144 × K 4096, m 1–128 (8 sizes): 256 workgroups, each streaming one strip of 24 or 48 columns of B through an LDS ring, its four waves splitting every K tile, folded in wave order | 350 |
| `kernel_2.py` | FlyDSL, bf16 GEMM, N 6144 × K 6144, m 1–128 (8 sizes): the strip with eight waves at m ≤ 32; at m 64 and 128 K split four ways across workgroups, then a second launch that adds the planes in split order | 556 |

## Applies when

- `a` (m, k), `b` (n, k) bf16, row-major, not preshuffled, `out = a @ b.T`, no bias, bf16 `out`; bitwise across runs
  (every reduction in a fixed order, no atomics on data).
- N 6144 with K 4096 or 6144: 48 or 72 MiB of `b` against at most 1.5 MiB of `a` (estimated), so every CU gets its
  own strip of `b`.
- Yardstick: aiter's tuned bf16 GEMM, won from 1.05; every size of both reaches it in a separate run (§ Result).

## Counter-signals

- **`kernel_2.py` (K 6144) as delivered stores m 32 1.025, m 64 0.914, m 128 0.978** *(field, E6)*; in this page's
  own runs K 6144 m 32 is the thinnest margin, 1.085, and K 4096 m 128 1.130 *(field, E1, E2)*.
- **m 64 and 128 at K 6144 take two launches; the one-launch fold is unsafe as written.** The
  last of the four splits to count in on a launch-tagged counter adding the planes read 18.30 µs against 19.38 for
  the fold launch at m 64, 24.05 against 23.82 at m 128 *(field, E4)*. Summed per call the order holds at m 64, but
  on back-to-back wall time the one-launch fold was slower at both m, 19.29 against 18.50 µs at m 64 *(field, E5)*.
  Its counter word came from an unwritten `torch.empty` workspace, so both sizes take the second launch. At m 64 the
  one-launch fold measured 1.272 over aiter *(field, E2)*.
- **`kernel_1.py` between its stored sizes (powers of two)**: from m 33 a strip's rows split over two workgroups and
  the second starts at the first's tile height (`m_row = kid % MSPLIT * TILE_M`), not the half. At an even m whose
  half is not a multiple of 16 (m 42) rows are left unwritten and the second half's last rows fall outside `out`;
  an odd m from 33 fails `m % MSPLIT == 0` (read, not run). Start such an m from `kernel_4.py` of
  [bf16_glm52_wide_n](bf16_glm52_wide_n.md) (m 6–96), which starts at the half and masks its stores.
- **Fallback**: K 4096 sends m > 128, K 6144 any m outside its tables, to `torch.matmul`.

## Mechanism

Shared by both strip kernels (all of K 4096; K 6144 at m ≤ 32):
- **256 workgroups, each owning a strip of 24 output columns** over all of K (48 at K 4096, m 64 and 128, two
  workgroups on its row halves). A and B go into XOR-swizzled LDS by `buffer_load_dwordx4 … lds` (B `sc0 nt`, A
  `sc0`), one ring read by every wave, an `s_waitcnt` and `s_barrier` per K tile (`../gemm/datapath.md` §2, §5). The
  K 6144 kernel waits `vmcnt(N) lgkmcnt(0)` as `../gemm/datapath.md` §4 asks of a ring refilled after the barrier;
  the K 4096 kernel waits `vmcnt(N)` alone. Port the first.
- **K split inside every K tile**: each of W waves takes 1/W of the tile's K, so each holds partials of the whole
  strip; after the loop the partials go through padded LDS and are added over the waves in order, rounded once
  (§ Code 1 fold; `../gemm/correctness.md` §8). Not this: atomic adds into `out`, whose order varies.
- **`scf.for` K loop** with `sched_vmem`, `sched_dsrd`, `sched_mfma` hints (`../gemm/schedule_and_locality.md` §3).

**K 4096**, four waves: MFMA over 32 columns (48 at m 64, 128); with a 24-column strip, B rows 24–31 read zero
through an offset past the descriptor and are not stored. Ring 12 slots at m ≤ 16, 10 at m 32, 4 at BK 256 (m 64), 5
at BK 128 (m 128). Workgroup t takes kid = (t mod 8)·32 + t/8, so one XCD streams one contiguous slab of B; kid starts
its K walk at tile (kid / G)·R mod the tile count, (G, R) per m in `_SKINNY` (`../gemm/small_m.md` §6). Pointer
arguments preloaded into SGPRs.

**K 6144** (every barrier waits `lgkmcnt(0)` too; MFMA reads stay inside their stage; the measured build had
neither, E2):
- m ≤ 32: eight waves, an eighth of every K tile each; BK 256 with 10 slots (m ≤ 8), 512 with 4 (m 16), 256 with 4
  (m 32). Workgroup b takes strip b; each B stage holds only the 24 strip rows and the row index wraps
  (`r = (j * 16 + lrow) % SW`), so MFMA columns 24–31 reread rows 0–7 and are not stored (the measured build read the
  next stage there: do not port that); workgroups 8r to 8r + 7 start at K tile r.
- m 64 and 128, split-K: 64 column groups of 96 × 4 K slices of 1536 = 256 workgroups; waves 4 × 2, no in-workgroup
  K split; BK 128 with 3 slots (m 64), 64 with 5 (m 128); K slice (b mod 8) / 2, a placement hint. Each workgroup
  writes its fp32 plane to the call's `torch.empty` workspace; a second launch adds the four planes in split order
  and rounds once (256 workgroups at m 64, 512 at m 128), reading only what the first launch wrote. No kernarg preload.

**Taken from the call, written in** (read, not timed):
- `kernel_1.py`: m and device from the call; N, K, 256 workgroups, 8 XCDs, four waves are literals; `_SKINNY` per m
  bound. Asserts: 256 strips no wider than the MFMA width; K tiles a power of two and at least the ring slots (the K
  start wraps with a mask); DMAs in flight under `vmcnt`'s 63; LDS within 160 KiB.
- `kernel_2.py`: m from the call (non-contiguous `a`/`b` run `torch.matmul`); `_STRIP` and `_SPLITK` (§ Code 3); 4 K
  slices, 4 × 2 waves, 32-column MFMA, 256 workgroups literal. Asserts: split-K m a multiple of 64, N / 64 a multiple
  of 32; the same `vmcnt` and LDS limits; its K start wraps with a compare.
- **Porting**: another N re-derives the strip width (N / 256; N / 64 for split-K) against the MFMA width; another K
  the K tile and ring slots of every row: K 6144 is 48 or 24 tiles at the first kernel's BK, which its power-of-two
  assert rejects. The (group, rotation) pairs and the second kernel's rows have no derivation in the source: race them.

## Code

Port from the whole files (table at the top); each entry points into one and shows the lines that are the point.

### 1. First kernel: the per-m table and the plan `_build_skinny` derives from it

`_SKINNY` in `kernel_1.py`: per m bound (K tile, ring slots, MFMA width, K-start group, rotation, row split), from
which `_build_skinny` derives the strip width and the DMA rounds and asserts the limits above. One round of 256
workgroups: `../gemm/small_m.md` §3.

```python
        4: (128, 12, 32, 32, 4, 1),
        8: (128, 12, 32, 64, 7, 1),
        16: (128, 12, 32, 32, 6, 1),
        32: (128, 10, 32, 32, 6, 1),
        64: (256, 4, 48, 8, 1, 2),
        128: (128, 5, 48, 32, 3, 2),
```

### 2. First kernel: the B fill of a strip and the ring slot a K tile goes to

`kernel_1.py`: per DMA round a thread's 16 B chunk of B, XOR-swizzled, rows past the strip sent to `_OOB` (read zero,
`../gemm/datapath.md` §8), and `issue_stage` wrapping the K tile with a mask. Not this at another K: the mask with a
non-power-of-two tile count; the builder's assert stops it.

```python
def issue_stage(kt, stage):
    kt = (fx.Int32(kt) + fx.Int32(k0)) & fx.Int32(K_LOOPS - 1)
    k_bytes = _as_i32(kt * fx.Int32(BLOCK_K * 2))
```

### 3. Second kernel: the two tables and the rule that picks the strip or the split-K builder

`kernel_2.py`: `_STRIP` by m bound (8: (256, 10), 16: (512, 4), 32: (256, 4)), `_SPLITK` by exact m (64: (128, 3),
128: (64, 5)); any other m runs `torch.matmul`. A table per size: `../gemm/autotune.md` §6.

```python
@functools.cache
def _launcher(m):
    if m <= max(_STRIP):
        return False, _build_strip(m, *_STRIP[min(b for b in _STRIP if m <= b)])
    if m in _SPLITK:
        return True, _build_splitk(m, *_SPLITK[m])
    return None
```

### 4. Second kernel: the K slice of a workgroup, its plane, and the fold launch

`kernel_2.py`, the split-K path: the GEMM kernel maps a workgroup to (K slice `q`, column group `g`) and stores its
fp32 plane; the fold kernel's body adds the `KSPLIT` planes in order and rounds once. Not this: a fold inside the first
launch that reads a counter word from the unwritten workspace (§ Counter-signals). Pricing:
`../gemm/grid_pricing.md` §2, `../gemm/small_m.md` §4.

```python
tot = vs[0]
for s in range_constexpr(1, KSPLIT):
    tot = std_arith.AddFOp(tot, vs[s]).result
outv = std_arith.TruncFOp(T.vec(4, T.bf16), tot).result
rocdl_d.RawPtrBufferStoreOp(outv, c_rsrc, fx.arith.unwrap(e * fx.Int32(2)), _c32(0))
```

## Result

One-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays, L2 flushed, aiter's tuned
`gemm_a16w16`, one MI355X, FlyDSL 0.3.2. K 6144 was measured on an earlier build (one-launch fold at m 64, `vmcnt`-only
waits, strip reads into the next stage). A separate run read 1.204–1.316 at K 4096 and 1.081–1.300 at K 6144 (m 64,
the fold launch, 1.117).

| Kernel | Sizes | Speedup over aiter | Highest |
|---|---|---|---|
| N 6144 × K 4096 *(field, E1)* | m 1–128 | 1.130–1.290 | 1.290 at m 4 |
| N 6144 × K 6144 *(field, E2)* | m 1–32, 128 | 1.085–1.309 | 1.309 at m 128 (split-K, two launches) |

Accuracy passed at every size; K 6144 kernel times 12.91 µs (m 1) to 24.23 µs (m 128) *(field, E2)*; under stress every
size gave the output of the call alone, K 6144 on the earlier build *(field, E3)*. Stored with the carried kernels,
one later run each over that run's baseline *(field, E6)*: `kernel_1.py` 1.103–1.252, none under 1.05; `kernel_2.py` 0.914–1.215, three under 1.05.

## Evidence

- E1 [2026-11, gfx950, FlyDSL 0.3.2, N=16, one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays with L2 flushed before each call, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd] N 6144 × K 4096: 1.278, 1.287, 1.290, 1.225, 1.286, 1.251, 1.218, 1.130 at m 1, 2, 4, 8, 16, 32, 64, 128; accuracy passed
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the ruler of E1; times are the median of a size's per-round times] N 6144 × K 6144 on an earlier build, the same code but for a one-launch fold on a launch-tagged counter at m 64, `vmcnt`-only waits at the barriers and strip reads of MFMA columns 24–31 from the next stage: 1.166, 1.106, 1.109, 1.114, 1.194, 1.085, 1.272, 1.309 at m 1, 2, 4, 8, 16, 32, 64, 128; kernel 12.91 µs at m 1, 24.23 at m 128; accuracy passed
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=20, eager and op-level CUDA-graph stress on one MI355X, each try compared byte for byte with an eager call alone] N 6144 × K 4096 and the N 6144 × K 6144 build of E2, every size: streams limited to 16 and 64 CUs; a second concurrent call on the same inputs; one captured graph replayed on the same inputs, 20 tries each; one graph replayed 24 times with three input sets rotated into its buffers; two calls at once on two streams with different inputs, unrestricted and both on the same 64 CUs, 20 tries each: 0 tries differ; a full model's decode graph was not run
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=?, the tuning run's interleaved A/B, timer not stated in the record] N 6144 × K 6144: the one-launch tagged fold with batched loads and its own quarter from registers 18.30 µs against 19.38 for the fold launch at m 64, 24.05 against 23.82 at m 128
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=10 rounds in one process, per-kernel times of CUDA-graph replays summed per call, and the wall time per call of one CUDA graph of 525 back-to-back calls] the N 6144 × K 6144 build of E2, its one-launch tagged fold against the fold launch, outputs bitwise equal: per-kernel 18.34 against 19.46 µs at m 64, the fold launch's second kernel 4.43 µs against 4.39 for a one-element `zero_()`; wall time 19.29 against 18.50 µs at m 64, 26.42 against 25.07 at m 128
- E6 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 2 carried kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_1.py`, m: speedup (µs): 1: 1.225 (8.88); 2: 1.21 (9.02); 4: 1.205 (9.13); 8: 1.174 (9.61); 16: 1.252 (9.6); 32: 1.103 (11.5); 64: 1.194 (13.6); 128: 1.142 (18.4); `kernel_2.py`, m: speedup (µs): 1: 1.21 (13.1); 2: 1.206 (13.1); 4: 1.215 (13.1); 8: 1.177 (13.2); 16: 1.145 (13.7); 32: 1.025 (16.8); 64: 0.914 (19.8); 128: 0.978 (24.7); the accuracy check stored with every size reads passed
