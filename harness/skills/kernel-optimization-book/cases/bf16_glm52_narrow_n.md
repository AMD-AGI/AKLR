---
title: "bf16 GEMM, narrow N (32–256) × K 6144 — whole dot products per wave or workgroup at M ≤ 8, split-K with a fixed-order fold at M ≥ 2048; N 64 × K 4096 at m 4–128 with the whole K in one workgroup; the same structure in plain Triton at N 32 × K 4096, N 32 × K 7168 and N 128 × K 7168, m ≤ 256"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 2-8", "M 16-1024", "M 2048-4096", "M 4-128 (N 64 × K 4096)", "M 1-256 (plain Triton, N 32 and N 128)"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
triton: 3.8.0
basis: measured N=1
measured:
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size, a repeat measurement", value: "0.492–1.907 over the three kernels; 10 of 39 sizes ≥ 1.03", gpu: MI355X, workload: "N 32, 128, 256 × K 6144, m 1, 2, 4, …, 4096", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, per size, one-sided lower bound over 16 rounds of CUDA-graph replays", value: "1.046–1.330 at m 4–128; m 1, 2 (1.014, 1.019) left out of the kernel", gpu: MI355X, workload: "N 64 × K 4096, measured on a build with the same kernel code, apart from taking the current stream without naming the device, that was also built for m 1, 2; m 1, 2, 4, 8, 16, 32, 64, 128", date: "2026-11-09"}
  - {metric: "speedup over aiter's tuned bf16 GEMM, as stored with the kernel, one run", value: "1.014–2.35 over the three kernels; kernel time 4.18–7.52 µs", gpu: MI355X, workload: "plain Triton, N 128 × K 7168 m 1–12, N 32 × K 7168 m 1–16, N 32 × K 4096 m 4–256", date: "2026-12"}
---

# bf16 GEMM at narrow N, K 6144: one dot product per wave at small M

> **Which aiter.** The speedups here were measured against aiter `dbd8bf5`. A task runs aiter 0.1.30, whose tuned
> tables name FlyDSL kernels at many GEMM shapes, so time the baseline at your shape.

Three FlyDSL kernels (GLM-5.2, one per N at K 6144) and one at N 64 × K 4096, not carried; and three plain-Triton
kernels, carried:

| File under `sources/bf16_glm52_narrow_n/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Triton, N 128 × K 7168, m 1–12 (12 sizes): one program per output element, the whole K in two 4096-wide `.cg` loads, fp32 products and one sum; 128 · m programs of 4 warps | 67 |
| `kernel_2.py` | Triton, N 32 × K 7168, m 1–16 (16 sizes): a tile kernel called with one output element per program, K in four 2048-wide steps, products summed in groups of 8; 32 · m programs of 4 warps | 92 |
| `kernel_3.py` | Triton, N 32 × K 4096, m 4–256 (27 sizes): one program per output column and 1, 2 or 4 rows of `a` (m ≤ 40, ≤ 128, above), the whole K in two 2048-wide `.cg` loads | 83 |

## Applies when

- `a` (m, k), `b` (n, k) bf16, row-major, not preshuffled, `out = a @ b.T`, no bias, bf16 `out`; two runs give the
  same bytes (every reduction at a winning size adds in a fixed order).
- K 6144 with N 32, 128, 256 (384 KiB–3 MiB weight): bound by launch, reduction and latency, not by reading `b`
  (`../gemm/small_m.md` §2). Each FlyDSL kernel is built for m = 1, 2, 4, …, 4096.
- Yardstick: aiter's tuned bf16 GEMM. Second kernels for N 128 and N 256 at m 256–2048 / 256–1024, and N 64 × K 4096
  at m 256–4096: [bf16_k4096_splitk_hgemm.md](bf16_k4096_splitk_hgemm.md) § N 64–256 at m 256–4096.

## Counter-signals

- **The middle of the M range, m 16–1024, was below 1.03 in all three K 6144 kernels in the earlier run**: N 128 at m
  ≥ 8 0.565–0.977 *(field, E1)*, N 256 at m 16–1024 0.490–0.970 *(field, E2)*, N 32 at m 16–1024 0.694–1.012
  *(field, E3)*; in the later run N 32 is above it at m 128 (1.081) *(field, E8)*. These run split-K MFMA paths that,
  all but N 256 at m 1024, first pack `b` into MFMA fragment order on every call, a second launch over the whole
  weight, though both docstrings say the pack is redone only for a new or changed weight
  (`../pitfalls/state_kept_across_calls.md`). Packing sizes at 1.03 or more: N 32 at m 2048 (1.062) *(field, E3)* and
  m 128 in the later run *(field, E8)*.
- **m = 1 is at aiter's speed in every kernel** (0.993–1.002 *(field, E1, E2, E3)*), and N 32 at m 2: its 4×4×4 MFMA
  path with 16 K partitions on 128 workgroups reads 0.997 *(field, E3)*.
- **N 128, m 16: a reduction in arrival order — do not copy.** 24 K partitions add fp32 tiles into an fp64
  workspace with `BufferAtomicAdd(Float64)`; fp64 is exact only while all partials fit one 53-bit window (estimated),
  so the output can depend on arrival order (`../gemm/correctness.md` §8). It passed the check and is slower than
  aiter (0.631 *(field, E1)*).
- **State across calls:** N 32's split paths (m 2, 16–2048) zero their counters once per shape and rely on
  `atomicrmw uinc_wrap` returning each to 0; N 128 at m ≥ 512 advances a never-reset generation counter. Launches
  and scratch live in a module-level dict, so compilation runs inside the first call at each m.
- **N 64 × K 4096: 1.046 at m 4 is thin** *(field, E4)*; a separate run read 1.020 there *(field, E10)*, later runs
  0.972–1.048, at or above 1.03 only at m 128 *(field, E11)*. The kernel read 4.08–4.20 µs at every m while aiter
  read 4.19–5.95 *(field, E5)*: the gain is aiter's time growing with m; whether this timer has a floor near 4.1 µs
  was not measured (`../pitfalls/profiled_timer_floor.md`).
- **Plain Triton: N 32 × K 4096 at m 4 (1.014, 128 programs) is the one size under 1.05** *(field, E12)*; from m 104
  its time grows to 7.52 µs and 1.073 at m 256 on 2048 programs of four rows. All three kernels' times are flat
  (4.18–4.7 µs at K 7168, 4.35–4.72 to m 96 at K 4096) near the ~4 µs empty-kernel floor of the earlier tracer that
  stored them ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)); the ratio grows with the
  baseline's time. The ruler's timer, since it signals only the timed kernels, reads a one-workgroup empty kernel at about
  2.2 µs, rising with the grid (that page's E9), and no longer holds such sizes at that floor.
- **The Triton entries read none of `trans_b`, `bias`, `out_dtype`** and check no dtype or shape; `kernel_2.py` takes
  rows K apart (operands must be contiguous) and is a tile kernel with an XCD remap called with one output a program
  and no remap ("the measured route's m <= 16 configuration"); its other settings are not timed.

## Mechanism

**m ≤ 8 (N 128 m 2, 4; N 256 m 2, 4, 8; N 32 m 4, 8): the whole K of an output in one workgroup.** No MFMA, no split
across workgroups, `b` row-major by 16 B buffer loads straight into registers, fp32 accumulation, one launch. An MFMA
tile covers few columns at this N and the grid is small (`../gemm/grid_pricing.md` §1, `../gemm/small_m.md` §3, §5).

| | N 128 | N 256 | N 32 |
|---|---|---|---|
| Per workgroup | one column, 1 row (m 2) or 2 (m 4); 4 waves | one output; 4 waves | one output; 1 wave |
| Workgroups | 256 at m 2 and 4 | m × 256 | m × 32 |
| Inner product | each thread loads its 24 bf16 of the `b` row once for the workgroup's rows; m 4: `v_dot2_f32_bf16` in 4 chains | 3 steps of 16 B; `v_dot2_f32_bf16` into 4 accumulators | 12 steps of 16 B a lane; `v_dot2_f32_bf16` into 4 accumulators |
| Fold | 6-step xor shuffle, then the 4 waves' partials from LDS in wave order | the same | 6-step xor shuffle; lane 0 stores |

```python
for step in range_constexpr(k // (64 * waves * vec)):  # 12 steps of 16 B per lane (N 32)
    bv = Vector(_bload(b_rsrc, col * k + kk, vec, T.bf16))  # b row-major, straight into registers
for bit in range_constexpr(6):  # 6-step xor shuffle: every lane ends with the wave's sum
    total = total + total.shuffle_xor(1 << bit, 64)
```

**m ≥ 2048: split-K MFMA with a fold in a fixed order.**

- N 256, m 2048 / 4096: 64×64 tiles on 4 waves / 128×128 on 8; `a` and `b` unpacked by `BufferLoadAsyncLDS128b` into a
  2-stage LDS ring, `mfma_f32_16x16x32_bf16`; split-K 4 writes fp32 partials, a second launch sums partitions 0–3 in
  order and rounds once (512 and 256 workgroups).
- N 32, m 2048: a 32×32 tile per workgroup, K split over its 8 waves and over 4 workgroups (256 of 512 threads), `b`
  packed per call; wave partials summed through LDS in wave order, then the last of the 4 workgroups to take a ticket
  from a wrapping counter (`atomicrmw uinc_wrap`, agent scope) sums planes 0–3 in order, in the GEMM launch.
- Not this, the N 128 path at m 16: every partition adds into one shared plane as it arrives:

  ```python
  atomic = fx.make_copy_atom(fx.rocdl.BufferAtomicAdd(fx.Float64), fx.Float64)
  ```

Both fixed-order forms are bitwise-stable (`../gemm/grid_pricing.md` §2, `../gemm/small_m.md` §4,
`../gemm/correctness.md` §8).

## Result

Lower bound of the CUDA-graph time ratio aiter / kernel, the earlier of two runs; bold: ≥ 1.03. FlyDSL 0.3.2, pinned
over the image's 0.3.4.1 (`../pitfalls/measured_a_different_build.md`).

| Kernel | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N 128 *(field, E1)* | 1.002 | **1.195** | **1.182** | 0.600 | 0.631 | 0.565 | 0.584 | 0.662 | 0.650 | 0.747 | 0.738 | 0.942 | 0.977 |
| N 256 *(field, E2)* | 0.997 | **1.065** | **1.201** | **1.125** | 0.490 | 0.500 | 0.494 | 0.531 | 0.595 | 0.784 | 0.970 | **1.047** | **1.069** |
| N 32 *(field, E3)* | 0.993 | 0.997 | **1.257** | **1.841** | 0.694 | 0.695 | 0.752 | 1.012 | 0.979 | 0.947 | 0.974 | **1.062** | 0.811 |

10 of 39 at or above 1.03; in the later run 10, not the same: N 256 no longer at m 2048, N 32 also at m 128
*(field, E8)*. Against aiter `a6c759b1` the N 256 kernel read 0.43–1.04 *(field, E9)*.

## N 64 × K 4096 at m 4–128: the whole K in one workgroup, on `v_dot2`

The m ≤ 8 design (no MFMA, no LDS ring, `b` row-major into registers) at m 4, 8, …, 128 (512 KiB of weight).
One-sided lower bound over 16 graph rounds with L2 flushed: 1.046–1.330, highest at m 8 *(field, E4)*; m 1, 2 left
out (1.014, 1.019). Stress gave the call-alone output at every size *(field, E6)*.

- A workgroup owns an R × C block of outputs: 1 × 1 on one wave (m 4, 256 workgroups); 2 × 2 on one wave (m 8, 16,
  32: 128, 256, 512); 4 × 4 and 4 × 8 on eight waves (m 64, 128: 256). Each thread takes strided 8-element K chunks,
  issues all its 16 B loads before the first use, `v_dot2_f32_bf16` in fp32. Workgroup ids are remapped so one XCD's
  ids cover one block of rows × columns (`../gemm/schedule_and_locality.md` §2).
- Fold in a fixed order: six `shuffle_xor` steps at m 4; with several outputs a reduce-scatter by `permlane32_swap`,
  `permlane16_swap`, then DPP; with eight waves, wave sums added in wave order through LDS. One 2-byte `sc0 sc1` store
  per output.
- `amdgpu-kernarg-preload-count` 16 with static-layout `flyc.from_torch_tensor` arguments preloaded all three pointers
  in compiler output read during writing, dynamic layouts only the first *(field, E7)*
  (`../flydsl/language/limits.md` § By design).

## The same structure in plain Triton: N 128 × K 7168, N 32 × K 7168 and N 32 × K 4096

The m ≤ 8 structure at larger m: whole K in one program, no MFMA, no split, no workspace, one fixed-order `tl.sum`,
4 warps a program, the K loop a `tl.static_range` ("up front -- no dependent K loop"). Stored values, one run each
*(field, E12)*. Wider N in Triton: [bf16_triton_small_m](bf16_triton_small_m.md).

| | `kernel_1.py` (N 128 × K 7168) | `kernel_2.py` (N 32 × K 7168) | `kernel_3.py` (N 32 × K 4096) |
|---|---|---|---|
| A program owns | one output | one output | one column, 1, 2 or 4 rows |
| K loop | two 4096-wide loads, `.cg` weight | four 2048-wide loads, default | two 2048-wide loads, `.cg`, shared by the rows |
| Stored speedup | 1.058, 1.223, 1.359, 1.521 at m 1–4; 1.926–2.35 at m 5–12 | 1.09–1.574 at m 1–4; 1.968–2.032 at m 5–16 | 1.014 at m 4; 1.333–1.785 at m 8–128; 1.073–1.416 at m 160–256 |
| Kernel, µs | 4.45–4.7 | 4.18–4.34 | 4.35–4.65 to m 96 (4.72 at m 80); 4.83–7.52 at m 104–256 |

`kernel_1.py` from line 26; its programs "sharing a W row hit it in L2, so HBM still streams W once":

```python
    for kk in tl.static_range(NK):
        ko = kk * BLOCK_K + offs_k
        if (kk + 1) * BLOCK_K <= K:
            w = tl.load(w_ptr + row * stride_wn + ko, cache_modifier=".cg")
```

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, lower bound of the CUDA-graph time ratio aiter / kernel] speedup over aiter per size 0.565–1.195, 2 of 13 sizes ≥ 1.03 (m 2, 4) (N 128 × K 6144, m 1–4096)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter per size 0.490–1.201, 5 of 13 sizes ≥ 1.03 (m 2, 4, 8, 2048, 4096) (N 256 × K 6144, m 1–4096)
- E3 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1] speedup over aiter per size 0.694–1.841, 3 of 13 sizes ≥ 1.03 (m 4, 8, 2048) (N 32 × K 6144, m 1–4096)
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=16, one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays (32 at m 1, 2) with L2 flushed before each call, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd] N 64 × K 4096 on an earlier build (the same kernel except `torch.cuda.current_stream()` without `a.device`, also built for m 1, 2): 1.014, 1.019, 1.046, 1.330, 1.186, 1.207, 1.233, 1.313 at m 1, 2, 4, 8, 16, 32, 64, 128; m 1, 2 judged not faster; accuracy passed
- E5 [2026-11, gfx950, FlyDSL 0.3.2, N=16, the run of E4] per-round times, kernel 4.08–4.20 µs at every m (m 1 4.16–4.20, m 128 4.09–4.16); aiter 4.19–4.33 (m 1), 4.35–4.42 (m 4), 5.43–5.95 (m 8), 5.36–5.52 (m 128)
- E6 [2026-11, gfx950, FlyDSL 0.3.2, N=20, eager and op-level CUDA-graph stress on one MI355X, each try compared byte for byte with an eager call alone] N 64 × K 4096 on the earlier build of E4, whose one difference was `torch.cuda.current_stream()` without `a.device`, every size: streams limited to 16 and 64 CUs; a second concurrent call on the same inputs; one captured graph replayed on the same inputs, 20 tries each; one graph replayed 24 times with three input sets rotated into its buffers; two calls at once on two streams with different inputs, unrestricted and both on the same 64 CUs, 20 tries each: 0 tries differ
- E7 [2026-11, gfx950, FlyDSL 0.3.2, N=1, compiler output read while the kernel was being written, not timed] N 64 × K 4096 with `amdgpu-kernarg-preload-count` 16: dynamic-layout tensor arguments preloaded only the first pointer (`preload_length 2`); static-layout `flyc.from_torch_tensor` arguments preloaded all three (kernarg size 24, user SGPR count 8)
- E8 [2026-11, gfx950, FlyDSL 0.3.2 (the pin of aiter dbd8bf5, installed over the image for the run), N=1, a repeat of the E1–E3 measurement with the ruler of E4] sizes at or above 1.03: N 128 m 2, 4 (0.557–1.094); N 256 m 2, 4, 8, 4096 (0.492–1.195; m 2048 1.021); N 32 m 4, 8, 128, 2048 (0.711–1.907; m 128 1.081)
- E9 [2026-11, gfx950, FlyDSL ?, N=1, a separate run against aiter a6c759b1; ruler not stated in the record] the N 256 × K 6144 kernel: 0.43–1.04 over its 13 sizes (m 1–4096), no size at 1.05; per-size values not in the record
- E10 [2026-11, gfx950, FlyDSL 0.3.2, N=?, a separate run; ruler not stated in the record] N 64 × K 4096: 1.020, 1.286, 1.111, 1.143, 1.159, 1.227 at m 4, 8, 16, 32, 64, 128; 5 of 6 sizes at or above 1.03 (not m 4); accuracy passed at each
- E11 [2026-11, gfx950, FlyDSL ?, N=?, later separate runs; ruler not stated in the record] N 64 × K 4096: 0.990, 0.995, 0.994, 0.972, 0.979, 1.048 at m 4, 8, 16, 32, 64, 128; 1 of 6 sizes at or above 1.03 (m 128), none at 1.05; accuracy passed at each
- E12 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's tuned bf16 GEMM and the kernel time stored with each of the 3 Triton kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] N 128 × K 7168 at m 1–12 (12 sizes): 1.058–2.35; N 32 × K 7168 at m 1–16 (16 sizes): 1.09–2.032; N 32 × K 4096 at m 4–256 (27 sizes): 1.014–1.785, one size below 1.05 (m 4, 1.014), none below 1; per size as in § The same structure in plain Triton; the accuracy check stored with every size reads passed
