---
title: "Small-M GEMM in plain Triton: bf16, M ≤ 64, the weight read once (gfx950)"
kind: topic
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-64", weight-stream, split-k]
gens: [gfx950]
triton: 3.8.0
sources:
  - cases/bf16_triton_small_m.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
---

# Small-M GEMM in Triton (bf16, M ≤ 64, gfx950)

How the library's two plain-Triton bf16 GEMMs ([../kernels/kernel_library.md](../kernels/kernel_library.md) §1) read
their weight once per call, and what moved them, on MI355X with Triton 3.8.0. Both compute `out = a @ b.T`, `a`
(m, k) and `b` (n, k) bf16 row-major, not preshuffled, bf16 `out`: the N 6144 × K 2048 kernel (25 MB weight) and
the N 2624 × K 6144 kernel (32 MB). Times are the ruler's timer ([../tuning.md](../tuning.md) §1) unless a sentence
names another; each Evidence line names its timer. Speedups against aiter: [../gemm.md](../gemm.md) §1 and §9.

## Route here when

- You write or tune a 16-bit GEMM with M ≤ 64 in plain `tl.*` (`tl.dot`): tile, weight view, tile order, K phase,
  split-K when every run must give the same bytes, the M = 1 case.
- A configuration tuned elsewhere loses under the timer that judges the kernel (§8).

Elsewhere: what Triton compiles these kernels to, and the fp8 Gluon GEMMs, [../gemm.md](../gemm.md) §9; the same
regime on FlyDSL, [../../gemm/small_m.md](../../gemm/small_m.md); what one more launch costs under each timer,
[../authoring.md](../authoring.md) §7; how to A/B, [../tuning.md](../tuning.md) §2.

## 1. It is a weight stream: read B once

At M = 2–16 (N 6144 × K 2048: 5.94–6.38 against 5.53–5.61 µs) and M = 2–8 (N 2624 × K 6144, not measured at 16) a
call ran within about 1.2× a plain read of its weight under the same timer; at M = 64 it took 1.52–1.54× (N 6144 × K
2048) and 1.78–1.83× (N 2624 × K 6144) the read *(field, E1)*. Reading B once is the source construction, not a
measured HBM-traffic count.

- One M tile covers all of A: `BLOCK_M = 16` for M ≤ 16, then 32 or 64. On a test GEMM two M tiles took 1.426–1.428× one
  tile at M = 32 and 1.358–1.379× at M = 64 *(field, E2)* (the whole tile-shape change, not HBM traffic alone).
- Each workgroup owns one N tile across all rows of A, walks all of K, accumulates in fp32 and stores once (the
  N 2624 × K 6144 kernel at M = 64 splits K instead, §6). No atomics: each unsplit size gave one output over 50 runs
  *(field, E8)*.

## 2. Load B in the layout `tl.dot` wants

For a row-major (N, K) weight build the `[BLOCK_K, BLOCK_N]` tile directly:
`b_offs = offs_k[:, None] + offs_n[None, :] * K`, then `tl.dot(a, b)` with no `tl.trans`
([cases/bf16_triton_small_m](../../cases/bf16_triton_small_m.md) §1).

Not `[BLOCK_N, BLOCK_K]` plus `tl.trans`: in the N 2624 × K 6144 kernel that added `ds_bpermute_b32` shuffles, kept a
K loop the direct tile fully unrolls, and took 1.09–1.17× the time at M = 2, 4, 8 *(field, E3, E16)*.

Both kernels load B with `cache_modifier=".cg"`: without it they took 1.1–3.4% more with the caches flushed, but
0.58–0.95× the time (1 run) when the next calls re-read the same weight *(field, E17)*; what the hint does:
[../gluon/memory.md](../gluon/memory.md) §6.

## 3. Order the tiles per XCD

On the tested grids, on the default stream, workgroup `i` ran on XCD `i % 8` *(field, E4)*; on a new stream the index
rotates by a constant ([../gluon/memory.md](../gluon/memory.md) §14). Both kernels remap the program id so each XCD
gets N tiles in contiguous runs: one run per XCD in the N 2624 × K 6144 kernel at M ≤ 16 (at M = 64 split-major tile
numbers), runs of `CHUNK = 8` tiles (M = 32, 64) or one run of 24 (M ≤ 16) in the N 6144 × K 2048 kernel
([cases/bf16_triton_small_m](../../cases/bf16_triton_small_m.md) §2, §3). Program order took up to 1.8% more with
caches flushed, but 5–16% less at N 6144 × K 2048, M ≤ 16 with the weight re-read warm *(field, E18)*; other kernels:
[../tuning.md](../tuning.md) §12.

**A remap must be a permutation for every grid size launched**, including one not divisible by 8 (164 tiles); the
N 2624 × K 6144 kernel's (`per` tiles to the first `tall` XCDs, `per - 1` to the rest) is, for 1–4096 tiles.
Timing does not flag a broken one: `xcd * (GRID // 8) + local` on 164 tiles left columns 2560–2623 NaN and computed
four tiles twice, yet timed 0.999× *(field, E5)*. The `CHUNK` remap is not a permutation at 164 tiles either. Check
bijectivity per grid size.

## 4. Start each workgroup's K walk at its own phase

`kphase = ((pid_raw // NXCD) * KROT) % n_kb`, then `kb = ((i + kphase) % n_kb) * BLOCK_K`. At the N 6144 × K 2048
kernel's M = 64 launch `KROT = 0` took 6.5–7.2% longer than `KROT = 1` *(field, E6)*. The kernels use `KROT = 1`
for N 6144 × K 2048 at M = 32, 64 and N 2624 × K 6144 at M ≤ 16, and `KROT = 0` for N 2624 × K 6144 at M = 64;
flipped one at a time, `KROT = 0` cost 11.6% at N 6144 × K 2048, M = 64, 1.1% at M = 32 and 1.6–2.4% at
N 2624 × K 6144, M = 2, 4, 8, while `KROT = 1` at N 2624 × K 6144, M = 64 was inside the A/A threshold
*(field, E19)*.

## 5. Long K, small M: fewer, longer workgroups

At M ≤ 16 the N 2624 × K 6144 kernel uses 16 × 16 tiles, `BLOCK_K = 512`, no K split: 164 workgroups on 256 CUs
*(field, E4)*, 1.14–1.20× a plain read of its weight at M = 2, 4, 8 *(field, E1)*. This is this kernel's
configuration, not a rule (§6).

## 6. Split-K under a bitwise contract

Fewer workgroups than CUs is not a rule for long K: at (M, N, K) = (64, 2624, 12288) split 6 (`BLOCK_N` 64) took
0.470× the time of an 82-workgroup unsplit kernel (`BLOCK_N` 32) *(field, E13)*. At M = 16 the N 2624 × K 6144
kernel's unsplit launch beat split 6 (split / no split 1.240 and 1.244) under the ruler's timer, but not under the
device-graph event timer (0.983 and 0.980, intervals spanning 1) *(field, E13)*.

Both kernels must be bitwise reproducible, so split-K reduces in a fixed order: each split writes its fp32 partial to
scratch (`torch.empty`, sized by a cached host helper), and a second kernel sums them in split order
([cases/bf16_triton_small_m](../../cases/bf16_triton_small_m.md) §4). Not a float atomic into `out`: on a test GEMM
that gave 100 different outputs in 100 runs where the fixed-order reduce gave one; the kernel also runs in a captured
graph with its per-call scratch *(field, E8)*. The second kernel is one more graph node
([../authoring.md](../authoring.md) §7):

| N 2624 × K 6144 | launch | time per call |
|---|---|---|
| M = 64 | 64 × 64 tiles, split 6 (246 workgroups), fixed-order reduce | 12.49 – 12.62 µs *(field, E1)*; 4.2 µs over its GEMM kernel alone under the ruler's timer then (Kineto), that timer's cost per kernel *(field, E9)* (its timer since it signals only the timed kernels reads an empty kernel at about 2.2 µs, `../../pitfalls/profiled_timer_floor.md` E9); 1.87 µs more under the device-graph timer *(field, E11)* |
| M = 32 | none: not tuned or measured | — |
| M ≤ 16 | 16 × 16 tiles, no split (164 workgroups) | 8.01 – 8.39 µs at M = 2 – 8 *(field, E1)* |

**Split count at M = 64.** Swept split ∈ {1, 2, 3, 4, 6, 8, 12} × `BLOCK_N` ∈ {16, 32, 64} (`BLOCK_K=128`, `KROT=0`,
8 warps, 3 stages, `waves_per_eu=2`, `matrix_instr_nonkdim=16`); all accurate and byte-identical. Split 6 /
`BLOCK_N` 64 beat splits 1, 2, 3, 8, 12 (1.085–1.744× its time) *(field, E11)* and split 4 (1.11× on the event
timer, 1.15× on the ruler's) *(field, E21)*. Other N, K and tiles were not searched. Do not compare the event
timer's absolute times with the ruler's.

## 7. M = 1: a 16-row MFMA tile carrying one row

At M = 1 both kernels select a 16-row tile and compile to `v_mfma_f32_16x16x32_bf16`, no `v_dot2`. Triton 3.8.0
turns M = 1 into a constant (S15) and fully unrolls the K loop; with M kept a runtime i32 (`do_not_specialize`) the
N 2624 × K 6144 kernel keeps a loop and took 1.08× the time *(field, E15, E20)*. Neither was tuned for M = 1: FlyDSL
kernels for these shapes (a dot path, `fdot2`) took 0.975× and 0.933× the Triton time at M = 1, while at M = 2 the
Triton tile took 0.917× and 0.40× FlyDSL's *(field, E14)*. A plain-Triton GEMV (`tl.sum` over K) beat the 16-row
tile on 1 of 5 shapes (0.972×) *(field, E14)*. Gluon kernels fill the spare rows instead
([../gluon/mfma.md](../gluon/mfma.md) §8).

## 8. Re-tune under the timer that judges the kernel

A configuration from elsewhere did not carry: at N 6144 × K 2048, M = 64 the source kernel's tier (`BLOCK_K = 128`, 8
warps, no K phase) took 1.05–1.08× the re-tuned one (`BLOCK_K = 256`, 4 warps, `KROT = 1`, the three changed
together) flushed, and 1.08–1.13× with the weight hot *(field, E7)*. How to A/B: [../tuning.md](../tuning.md) §1–§2.

## 9. Kept, not separated

`waves_per_eu = 2` on every launch; `matrix_instr_nonkdim = 16` on all but the N 6144 × K 2048 kernel's M ≤ 16
launch; `schedule_hint="memory-bound-attention"` on its M = 32 launch
([cases/bf16_triton_small_m](../../cases/bf16_triton_small_m.md) §5). Their own effect was not measured.
`num_stages = 3` was: with 1 the N 6144 × K 2048 kernel took 1.469–3.258× the time and the N 2624 × K 6144 kernel
2.21–2.30× at M = 2, 4, 8 *(field, E22)*; what stages compile to: [../authoring.md](../authoring.md) §2.

Triton 3.8.0 ignores `schedule_hint` ("Experimental; right now no effect", S5; byte-identical AMDGCN for the M = 32
kernel); 3.7.0 turns it into the `iterative-ilp` scheduler (S6) *(field, E15)*. To keep that scheduler on 3.8.0 pass
`llvm_fn_attrs=[["amdgpu-sched-strategy", "iterative-ilp"]]` (S14; dropped by 3.7.0) *(field, E15)*, and have the
host refuse a Triton older than 3.8 ([../tuning.md](../tuning.md) §9).

At M = 32 the N 6144 × K 2048 kernel's `UNROLL = 4` (`loop_unroll_factor` of its K `tl.range`) changes neither the
MFMA count nor the absence of a K loop at k = 2048: the K loop is fully unrolled either way *(field, E10)*.

## Evidence

Measured on one MI355X, Triton 3.8.0, `lmsysorg/sglang:v0.5.22-rocm10-mi35x` image. "The ruler's timer": [../tuning.md](../tuning.md) §1.

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, the ruler's timer (Kineto), in runs of the ruler for the GEMMs; a Gluon read-and-sum of the same bytes under the same timer for the plain read] over 4 runs: N 6144 × K 2048 (25.17 MB weight) at m = 2–16 5.94–6.38 µs (3.95–4.23 TB/s), m = 32 7.16–7.22, m = 64 8.53–8.56 µs, plain read 5.53–5.61 µs (4.48–4.55 TB/s); N 2624 × K 6144 (32.24 MB) at m = 2–8 7.98–8.40 µs, m = 64 12.49–12.65 µs, plain read 6.90–7.02 µs; m = 64 over the same run's read 1.52–1.54 (N 6144 × K 2048) and 1.78–1.83 (N 2624 × K 6144). Two of the runs per m: N 6144 × K 2048 m = 2, 4, 8, 16, 32, 64 5.95 / 5.98, 5.98 / 5.98, 6.05 / 6.07, 6.36 / 6.34, 7.21 / 7.19, 8.56 / 8.54 µs, read 5.61 / 5.59; N 2624 × K 6144 m = 2, 4, 8, 64 8.03 / 8.01, 8.12 / 8.09, 8.39 / 8.35, 12.49 / 12.62 µs, read 7.02 / 6.97
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, the ruler's timer (Kineto), median of 5 alternated rounds] a plain-Triton bf16 test GEMM, N 6144 × K 2048, `BLOCK_N` 32, `BLOCK_K` 256, 4 warps: one M tile against two that each re-read B, m = 32: 7.30–7.35 against 10.43–10.48 µs (1.426–1.428×), m = 64: 9.03–9.15 against 12.43–12.50 µs (1.358–1.379×), round ranges disjoint in each run, max relative error 0.25–0.26 % (test kernel)
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, A/B on the ruler's timer (Kineto), 4 alternated rounds; ISA of a stand-alone `tl.dot` test kernel with the two tiers' tile sizes, not of the N 2624 × K 6144 kernel] the N 2624 × K 6144 kernel with B loaded as `[BLOCK_N, BLOCK_K]` and `tl.trans` against its direct tile: time ratio 1.172, 1.163, 1.121, 1.009 at m = 2, 4, 8, 64; the test kernel with B loaded the same two ways, 16 × 16 × 512 tile, 2 warps: 509 against 350 instructions (16 against 0 `ds_bpermute_b32`); 64 × 64 × 128 tile, 8 warps: 331 against 261 (6 against 0)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, XCC and CU ids read from the hardware in each workgroup, launched on the default stream] XCD = workgroup id % 8 with no mismatch on 1-D grids of 8, 100, 2048 and 4096 workgroups and on 6 multi-axis grids (3 launches each), and with offset 0 in 5 further launches of 4096, in each of 3 runs; 256 CUs (`multi_processor_count`, and 32 distinct CU ids on each of 8 XCCs) in each run; the N 2624 × K 6144 kernel's m ≤ 16 grid read from its source: 164
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, CUDA events over 20 back-to-back calls (no flush), median of 9, 5 alternated rounds] the N 2624 × K 6144 kernel at m = 8 with the remap `xcd * (GRID // 8) + local` on 164 tiles: columns 2560 – 2623 NaN in all 8 rows, bitwise equal elsewhere; broken remap / the kernel's own remap 11.93 / 11.94 µs (0.999×; round ranges 11.90 – 12.05 and 11.88 – 12.53), the other run 12.59 / 12.69 µs (0.993×; 12.53 – 12.73 and 12.55 – 12.72)
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, the ruler's timer (Kineto), median of 5 alternated rounds] the N 6144 × K 2048 kernel's m = 64 kernel launched directly with its own options (64 × 32 tiles, `BLOCK_K` 256, 192 workgroups, 4 warps), `KROT` 1 against 0: A shared by all workgroups 8.562 – 8.609 against 9.136 – 9.181 µs, `KROT` 0 / 1 = 1.065 – 1.072 (per run 8.581 / 9.136, 8.609 / 9.166, 8.562 / 9.181, 8.562 / 9.155 µs); A private to each workgroup (A of 192 × 64 rows, each workgroup offset to its own 64 rows by its remapped tile index) 13.47 – 13.50 against 15.05 – 15.08 µs, 1.116 – 1.118 (per run 13.47 / 15.07, 13.50 / 15.07, 13.48 / 15.05, 13.49 / 15.08 µs); output not checked
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, flushed: the ruler's timer (Kineto); hot: one flush and one replay of a 50-call graph, then the next replay timed, median of 15; median of 3 rounds each] the N 6144 × K 2048 kernel at m = 64, the source's tier (`BLOCK_K` 128, 8 warps, `KROT` 0) against the re-tuned launch, one input: flushed tier / re-tuned 1.054 – 1.082 (re-tuned 8.527 – 8.78 µs, tier ≈ 9.04 – 9.27 µs), hot 1.080 – 1.128 (re-tuned 6.989 – 7.046 µs), hot ratio minus flushed ratio 0.021 – 0.052; per run flushed 1.054× (8.78 µs) and hot 1.107× (7.031 µs), 1.060× (8.527 µs) and 1.080× (7.046 µs), 1.082× (8.563 µs) and 1.128× (6.99 µs), 1.076× (8.594 µs) and 1.119× (6.989 µs)
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, repeated calls compared bitwise] the N 6144 × K 2048 kernel at m = 2 – 64 and the N 2624 × K 6144 kernel at m = 2, 4, 8: one distinct output in 50 runs at each of the 9 sizes, inside the accuracy bound, 0 atomics in the sources; a test GEMM with 6 fp32 partial planes [6, 64, 2624] summed in split order by a second kernel: one output in 100 runs, bit-equal to the sequential sum (reverse order differs in 90,596 values), a float-atomic K split 100 distinct outputs in 100 runs; the N 2624 × K 6144 kernel itself at m = 64: one output in 50 runs; captured into a CUDA graph and timed there at m = 64 with its per-call scratch, no finding other than speed
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler's timer (Kineto), median of 3; Kineto trace of a graph replay for the kernel list] the N 2624 × K 6144 kernel at m = 64: whole call 12.57 µs, its GEMM kernel alone 8.374 µs, difference 4.2 µs; the replay runs the GEMM kernel and the reduce kernel at m = 64, the GEMM kernel only at m = 2
- E10 [2026-11, gfx950 (offline), Triton 3.8.0, N=1, compiled-kernel census of an offline build] the N 6144 × K 2048 kernel's m = 32 kernel (`BLOCK_M` 32, `BLOCK_N` 32, `BLOCK_K` 64, k 2048, 4 warps) built with `UNROLL` 4 and 1: 64 `v_mfma` in each, no backward branch in either
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one GPU run, one size, bf16, preallocated device graphs timed by events, 1 GiB flush outside each event window; confirmation by 99 % family-corrected paired-log Student-t intervals against the larger of the local and global A/A floors plus the AB/BA order gap] (M, N, K) = (64, 2624, 6144), `BLOCK_M` 64, `BLOCK_K` 128, `KROT` 0, 8 warps, 3 stages, `waves_per_eu` 2: all 21 split × `BLOCK_N` configurations accurate on 3 seeds and byte-identical over 100 repeats; competitor / split 6 (`BLOCK_N` 64) time 1.744 / 1.242 / 1.085 / 1.215 / 1.178 for splits 1 / 2 / 3 / 8 / 12, 1.095 (1.068–1.123) for split 4, unresolved; split 6 whole / partial 16.140 / 14.273 µs, difference 1.868 µs (1.466–2.269); clocks and package versions not recorded (plain-Triton copies of the N 2624 × K 6144 kernel)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, balanced AB/BA pairs: device-graph calls timed by events (1 GiB flush per call at K = 12288); the ruler's timer (Kineto, 1 GiB flush per call) at M = 16] (64, 2624, 12288): no split, `BLOCK_N` 32, 82 workgroups 48.27 µs against split 6, `BLOCK_N` 64 22.70 µs, split / no split 0.4701 (99 % interval 0.464–0.476), 24 pairs; M = 16, N = 2624, K = 6144: the N 2624 × K 6144 kernel's m ≤ 16 launch (`BLOCK_K` 512, no split) 9.74 and 9.67 µs against split 6 12.09 and 12.04 µs, split / no split 1.240 (1.234–1.247) and 1.244 (1.242–1.247) for two seeds, 16 pairs each; the same launch against split 6 (`BLOCK_N` 64, `BLOCK_K` 128) at N = 2624, K = 6144 in device-graph event timing, 48 pairs per seed, two seeds, 99.875 % intervals, accurate before and after timing: split / no split at M = 16 0.9831 (0.9607–1.0059) and 0.9799 (0.9556–1.0048), 16.18 and 16.23 µs no split; M = 2 1.0949 (1.0768–1.1132) and 1.0867 (1.0702–1.1035); M = 4 1.0371 (0.9849–1.0920) and 1.0638 (1.0398–1.0883); M = 8 1.0371 (1.0089–1.0661) and 1.1042 (0.8659–1.4081) (plain-Triton copies of the N 2624 × K 6144 kernel)
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler's timer (Kineto), 4 alternated rounds per arm; GEMV against MFMA under the same timer, 5 alternated rounds] the N 6144 × K 2048 and N 2624 × K 6144 Triton kernels run at m = 1 and 2 against FlyDSL kernels for N 6144 × K 2048 and N 2624 × K 6144 run at m = 1, 2: FlyDSL / Triton time at m = 1 0.9754 (5.86 against 6.01 µs; pairs 0.973–0.979) and 0.9332 (7.27 against 7.79 µs; pairs 0.926–0.944), FlyDSL lower in every round; at m = 2 Triton / FlyDSL 0.9167 at the N 6144 × K 2048 shape (5.97 against 6.51 µs) and 0.40 at the N 2624 × K 6144 shape (8.03–8.05 against 19.98–20.09 µs per round); a plain-Triton GEMV (fp32 `tl.sum` over all K, `.cg` on B, six (BN, BK) tiles) against the 16-row MFMA tile at m = 1 on five shapes: best GEMV / best MFMA 0.972 at N 6144 × K 2048, 1.174 at (2624, 6144), 1.049 at (4096, 2048), 1.090 at (2048, 7168), 1.019 at (6144, 4096), max error 3.5e-03
- E15 [2026-11, gfx950 (offline), Triton 3.8.0 and 3.7.0, N=4, offline compiles of the two kernels] the m = 1 tiles (`BLOCK_M` 16) compiled with M a runtime i32 and `matrix_instr_nonkdim` 16 on both, not as the kernels' launches call them at m = 1 (E20): 64 (N 6144 × K 2048) and 48 (N 2624 × K 6144) `v_mfma_f32_16x16x32_bf16`, 0 `v_dot2`, in each of 4 runs; the N 6144 × K 2048 kernel's m = 32 kernel on 3.8.0 with and without `schedule_hint="memory-bound-attention"`: byte-identical AMDGCN; on 3.7.0 (3.7.0+gitb4e20bbe.rocm7.14.0a20260608) the hinted LLIR differs only in `"amdgpu-sched-strategy"="iterative-ilp"`, the TTGIR is identical and the AMDGCN differs; `llvm_fn_attrs=[["amdgpu-sched-strategy", "iterative-ilp"]]` gives that attribute on 3.8.0 and none on 3.7.0
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=1, the ruler's timer (rocprofiler-sdk), 30 random-order rounds; ISA of the kernels the N 2624 × K 6144 kernel launches] the N 2624 × K 6144 kernel with B loaded as `[BLOCK_N, BLOCK_K]` and `tl.trans` against its direct tile: time ratio 1.155, 1.148, 1.087, 1.009 at m = 2, 4, 8, 64; `ds_bpermute_b32` 12 (m = 2, 4, 8 tile) and 16 (m = 64 tile) against 0; at m = 2, 4, 8, 48 against 192 `v_mfma_f32_16x16x32_bf16` and one loop back-branch against none
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=1, CUDA events, median of 40 calls × 15 rounds; cold: a 1 GiB flush before each call; warm: one call after the flush, then a spin kernel before each call; graph: 20 back-to-back calls] the two kernels without `cache_modifier=".cg"` on the B load, time over the kernels with it, N 6144 × K 2048 m = 2–64 and N 2624 × K 6144 m = 2, 4, 8, 64: cold 1.011–1.034 (N 6144 × K 2048 m = 32 1.000, not stable), warm 0.728–0.947, graph 0.585–0.875
- E18 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=1, the three timers of E17] the two kernels with program order (`pid = raw`) in place of the XCD remap, time over the remapped kernels: cold at most 1.018 (N 6144 × K 2048 m = 2–64, N 2624 × K 6144 m = 2, 4, 8, 64); N 6144 × K 2048 m = 2, 4, 8, 16 warm 0.913–0.949, graph 0.838–0.910
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=1, the ruler's timer (rocprofiler-sdk), 30 random-order rounds] each kernel's `KROT` flipped, outputs within the accuracy bound, flipped over unflipped time: N 6144 × K 2048, 1 → 0: 1.116 at m = 64, 1.011 at m = 32; N 2624 × K 6144, 1 → 0: 1.016, 1.024, 1.019 at m = 2, 4, 8; m = 64, 0 → 1: 1.004, under that size's A/A threshold of 1.7 %
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=2, the `.amdgcn` of the JIT entry each call compiled; the ruler's timer (rocprofiler-sdk), 30 random-order rounds] the kernels' launches at m = 1 compile M as the constant 1: the N 2624 × K 6144 kernel 192 `v_mfma_f32_16x16x32_bf16` with no loop back-branch, the N 6144 × K 2048 kernel 64, 0 `v_dot2` in both; the N 2624 × K 6144 kernel with `do_not_specialize=['M']`: 48 with one back-branch, outputs bitwise equal, 1.077× the specialized time
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, torch 2.11.0+rocm10.0.0, N=1, two timers: E11's device-graph event timer with a 1 GiB flush (800 rounds) and the ruler's timer (rocprofiler-sdk, 236 rounds); input seeds 3301 and 7717] (M, N, K) = (64, 2624, 6144) at E11's configuration, `BLOCK_N` 64, split 4 over split 6 time: 1.1081 on the event timer and 1.1505 on the ruler's timer, above 1 in every round (the N 2624 × K 6144 kernel's GEMM and reduce kernels)
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 for the N 6144 × K 2048 kernel and N=3 for the N 2624 × K 6144 kernel, the ruler (Kineto) on one GPU, the kernel (A) and a copy with `num_stages` 1 in place of 3 (B), 4 runs per arm alternated A, B, A, B, kernel time as the mean of an arm's 4 runs] the N 6144 × K 2048 kernel with all three of its launches changed, B/A time in the 4 pairs: 1.61–1.625 at m = 2, 1.611–1.62 at m = 4, 1.599–1.604 at m = 8, 1.533–1.542 at m = 16, 3.246–3.258 at m = 32 and 1.469–1.473 at m = 64 (A 5.96, 5.97, 6.05, 6.36, 7.18, 8.53 µs against B 9.63, 9.65, 9.69, 9.77, 23.32, 12.55 µs), no accuracy finding in either arm; the N 2624 × K 6144 kernel with only its m ≤ 16 launch changed, A against B at m = 2, 4, 8 in the three runs: 7.97, 8.11, 8.35 against 18.34, 18.43, 18.49 µs; 8.03, 8.13, 8.36 against 18.45, 18.53, 18.61 µs; 8.00, 8.08, 8.34 against 18.33, 18.43, 18.49 µs (2.21–2.30× the time), its unchanged m = 64 launch 1.003, 1.000, 0.9948 in speedup B/A, no accuracy finding in either arm
- S5 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:104 `schedule_hint`: "Experimental; right now no effect", the field (:105) the only mention of `schedule_hint` in Triton 3.8.0's Python
- S6 triton/backends/amd/compiler.py:393 in the Triton 3.7.0 wheel (3.7.0+gitb4e20bbe.rocm7.14.0a20260608): `memory-bound-attention` in `schedule_hint` adds `amdgpu-sched-strategy` `iterative-ilp` (:394)
- S14 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:110 `llvm_fn_attrs`, set on the kernel function at :479-481
- S15 triton-lang/triton@c01b677:python/src/specialize.cc:274 an integer argument equal to 1 is passed as a constexpr when its parameter is specialized; `do_not_specialize` turns that off (python/triton/runtime/jit.py:412)
