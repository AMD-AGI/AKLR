---
title: "mHC fused post + pre, 4 streams × hidden 4096, with norm weight — post combine, 24-logit projection and a 4×4 Gram in one pass over the residual, the RMSNorm from the Gram; the same design at hidden 7168 in FlyDSL and HIP"
kind: case
ops: [mhc]
dtypes: [bf16, fp32]
regimes: ["tokens 1-64", "tokens 128-512", "tokens 1024-4096"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
hip: 7.15
basis: measured N=1
measured:
  - {metric: "speedup over aiter's mhc_fused_post_pre, one-sided lower bound over 32 rounds of CUDA-graph replays with a 1 GiB flush, per size", value: "1.100–1.510 over 13 sizes", gpu: MI355X, workload: "4 streams × hidden 4096 with norm weight, n_tokens 1–4096 (13 powers of two)", date: "2026-10-28"}
  - {metric: "speedup over aiter's `mhc_fused_post_pre` at hidden 7168, one run per kernel", value: "FlyDSL 1.264–1.521 at 1–128 tokens (8 sizes); HIP 1.243–1.258 at 1, 2, 4, 7, 8, 16 tokens", gpu: MI355X, workload: "4 streams × hidden 7168 with norm weight", date: "2026-12"}
---

# mHC fused post + pre at hidden 4096: one pass over the residual, a Gram for the norm

A FlyDSL kernel for the fused post + pre step of mHC (aiter's `mhc_fused_post_pre`) with a norm weight at hidden
4096, 1–4096 tokens; at hidden 7168 a FlyDSL kernel (1–128 tokens) and a HIP kernel (1, 2, 4, 7, 8, 16 tokens). T is
the number of tokens.

Where two cover a size (hidden 7168 at T 1, 2, 4, 8, 16) start from the FlyDSL one: 7.3, 7.54, 8.11, 8.95, 8.88 µs
against the HIP kernel's 8.87, 8.86, 8.94, 9.05, 9.27 (one run each) *(field, E4)*; T 7 is measured for the HIP kernel only.

## Applies when

- Inputs: bf16 `x` (T, 4096), `residual` (T, 4, 4096); fp32 `post_mix` (T, 4), `comb_mix` (T, 4, 4), projection
  (24, 16384), `mix_scale` (3), `mix_bias` (24); bf16 `norm_weight` (4096); six scalars (eps 1e-6,
  `post_multiplier` 2.0, `sinkhorn_iters` 20 at every size). Outputs: `next_residual` (bf16), then the pre step on it:
  `next_post_mix` (T, 4, 1), `next_comb_mix` (T, 4, 4) fp32, rms-normed `layer_input` (T, 4096) bf16.
- T = 1, 2, 4, …, 4096. Accuracy: atol = rtol = 1e-2 on all four outputs.
- Yardstick: aiter's `mhc_fused_post_pre` (`aiter/ops/mhc.py`): on gfx950 its fused HIP kernel below 1024 tokens,
  `mhc_post` then `mhc_pre` from 1024 (S2). No aiter version is recorded with the values, so which aiter kernel
  they were measured against is not recorded either. aiter 0.1.30's single-launch
  FlyDSL Mega-mHC (`ops/flydsl/mega_mhc_kernels.py`) is the delayed seam with other arguments and is not called by
  `mhc_fused_post_pre` (S3).

## Counter-signals

- **T ≤ 64: the smallest margin**, 1.100–1.185 (1.225 at 128, 1.325–1.510 from 256) *(field, E1)*. Over five runs
  the lowest reading was 1.042 (T 2048, first run), 1.095 in the last three *(field, E2)*. T 1–8 run two
  launches on 4-token rows (table in § Mechanism); hidden 7168 runs T ≤ 4 in one (§ Mechanism, Hidden 7168).
- **Scalars compile inside the launch.** Each new tuple of the six scalars compiles a kernel pair (Sinkhorn unrolled
  `sinkhorn_iters` times); a tuple first seen inside a CUDA-graph capture compiles there. Compile every variant
  before capture (`../gemm/autotune.md` §6).
- **Clamp the Gram form at 0 before the rsqrt.** Where the streams cancel, the fp32 form can round below
  `−4096 · norm_eps`. Both FlyDSL kernels clamp.
- **Keep the 96 KiB LDS reservation and the wave count in a port.** The reservation keeps one projection workgroup per
  CU (the hidden-7168 FlyDSL kernel keeps it at T 32–128).
- **The projection runs in bf16**: the fp32 weight is rounded on every call; nothing pre-rounded is kept.
- **The `@flyc.jit` launcher re-binds arguments every call** (`../flydsl/attention.md` § measurement §6); the
  measured ratio is GPU time in graph replays, so that host cost is outside it.
- **Untested paths.** Hidden 4096: the finish kernel's general body, a Sinkhorn reduction over several waves up to
  T 256, 32 hidden slices except at T 512, a second hidden chunk in the single-wave tile kernel. Hidden-7168 FlyDSL:
  two tiles a wave, the row wrap below 16 tokens, the multi-wave entry for T 256; it is built for its 8 measured T.
  Whether a T ≤ 4 finisher's timeout recompute ever ran is not recorded.

## Mechanism

Two launches: a projection kernel, then a finish kernel.

**Projection kernel: post, projection and Gram in one pass.** A workgroup owns a token tile and a hidden slice. Per
element it computes `next_residual[j] = x · post_mix[j] + Σ_i residual[i] · comb_mix[i][j]` in fp32, rounds to bf16
and stores it (final). From the rounded values it accumulates the 24 mix logits (bf16 MFMAs against the
bf16-rounded projection) and the 10 distinct entries of the Gram `G[a][b] = Σ_h F[a][h] · F[b][h]`
(`v_dot2_f32_bf16`; at T 512 and 2048 16x16x32 MFMAs keeping the diagonal), and writes 34 fp32 partials per (token,
slice), reduced later in fixed order (`../gemm/grid_pricing.md` §2, `../gemm/correctness.md` §8). Gram: `_gram_dot2`.

| T | Projection kernel | NK | Projection WGs | Finish grid, threads |
|---|---|---|---|---|
| 1, 2, 4, 8 | 4-token-row kernel, 1 wave, `mfma_f32_4x4x4bf16_1k`; 2 WGs split the 24 logits | 64 | 128 (256 at 8) | T × 9, 64 |
| 16 | single-wave tile kernel, 16-token tile, `mfma_f32_16x16x32_bf16`, all loads before compute | 128 | 128 | T × 9, 64 |
| 32, 64 | multi-wave, 2 or 4 waves, 1 tile each | 128 | 128 | T × 9, 64 |
| 128, 256 | multi-wave, 4 waves | 64 | 128, 256 | T × 5, 64 |
| 512 | multi-wave, 4 waves | 32 | 256 | T × 2, 256 |
| 1024–4096 | multi-wave, 4 waves, 1, 2 or 4 tiles each | 16 | 256 | T × 1, 192 |

The multi-wave kernel converts its weight slab to bf16 into LDS once and every wave reads B from there
(`../gemm/datapath.md` §7); each tile prefetches the next 32-hidden chunk; packed fp32 FMAs in the combine from T
256; at most 256 workgroups, one per CU under the LDS reservation; slab-sharing workgroups on one XCD at T 512,
adjacent token blocks per XCD at 4096 (`../gemm/schedule_and_locality.md` §2).

**Finish kernel: reduce, gates, Sinkhorn, then the norm from the Gram.** Per token it sums the NK partials in a fixed
tree (per-lane adds, `permlane32_swap` / `permlane16_swap`, DPP over bits 0–3), then: rms from the Gram diagonal;
pre gates `sigmoid(·) + pre_eps`, post gates `sigmoid(·) · post_multiplier`; softmax per row of the 4 × 4 logits,
a column normalisation, then `sinkhorn_iters` − 1 (19) row-then-column rounds, one element per lane of a 16-lane row, row sums by DPP `quad_perm`, column
sums by `row_ror` 4 and 8, no LDS; then `layer_input = (Σ_a pre[a] · next_residual[a]) · rsqrt(Σ_{a,b} pre[a] ·
pre[b] · G[a][b] / 4096 + norm_eps) · norm_weight`. The RMSNorm's sum of squares comes from the reduced Gram, so the
epilogue is element-wise: no second reduction over hidden. The clamp (hidden 4096, finish kernel):

```python
ssq = fx.Float32(_arith.MaximumFOp(fx.as_ir_value(ssq), fx.as_ir_value(_f32(0.0))).result)
nsc = _rsq(ssq * _f32(1.0 / float(D)) + _f32(norm_eps))  # D = 4096
```

Work is split by role: up to T 256 one workgroup per token reduces the 24 Sinkhorn / gate values and 4 or 8 more the
14 the epilogue needs; at T 512 two waves share Sinkhorn beside one epilogue workgroup; from 1024 one workgroup per
token, wave 0 on Sinkhorn, waves 1–2 on the epilogue. No atomics.

**Hidden 7168: the same design in two more kernels** (read from the source; values in § Result).

- **FlyDSL.** The same projection, Gram, Sinkhorn and clamp with `D` 7168. T 8 runs the 4-token-row kernel on 448
  workgroups, T 16–128 the tile kernels on 224, then the finish on T × 15 (T × 8 at 128). **T ≤ 4 is one launch** of
  224 + 15 T one-wave workgroups: producers store partials with `sc0 sc1`, wait `vmcnt(0)`, publish a launch tag; a
  finisher polls the 224 tags for at most 2000 `s_memrealtime` ticks, on timeout recomputes the partials itself, and
  recomputes its `next_residual` rows from the inputs ([gemm/wait_free_fold](../gemm/wait_free_fold.md),
  launch-tagged slots). The limit of 4 is a constant ("above this the tag wait costs more than the second launch"),
  not timed. Porting to T 8: the 224 producers cover one 4-token tile; T 8 needs the second tile's, 448 + 8 × 15 = 568
  workgroups (estimated, not built).
- **Written into the FlyDSL kernel**: 4 streams, hidden 7168, 24 logits, the T thresholds (one launch ≤ 4, 4-token rows ≤
  8, multi-wave at exactly 32–256, buffer descriptors at exactly the 8 measured T), hidden slices of 64 up to T 8 and
  chunks of 32 above, the 2000-tick wait, gfx950. The six scalars are compiled in; a closure is cached per T.
- **HIP.** (⌈T / 16⌉, 2, 112) workgroups of 256 threads, 16 rows × 64 hidden each, then 16 T one-wave workgroups (14
  for `layer_input` column blocks of 512, one per mix). fp32 `mfma_f32_16x16x4f32` against the fp32 projection on the
  unrounded combine; the six off-diagonal Gram sums packed as int16 pairs under their largest magnitude; clamp at 0.

## Result

Speedup = one-sided lower bound (α = 0.05) of aiter / kernel time over 32 rounds of CUDA-graph replays with a 1 GiB
flush, FlyDSL 0.3.2 (`../pitfalls/measured_a_different_build.md`), on an earlier build. The E5 rows are a later
run of the current kernel, one run, ruler not recorded.

| T | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *(field, E1)* | 1.167 | 1.185 | 1.117 | 1.144 | 1.125 | 1.132 | 1.100 | 1.225 | 1.325 | 1.393 | 1.423 | 1.397 | 1.510 |
| later run *(field, E5)* | 1.163 | 1.197 | 1.191 | 1.189 | 1.216 | 1.208 | 1.179 | 1.326 | 1.466 | 1.482 | 1.41 | 1.386 | 1.5 |
| its time, µs | 8.63 | 8.4 | 8.5 | 8.64 | 8.58 | 8.78 | 9.61 | 10.6 | 12.6 | 17.4 | 28.2 | 48.3 | 86.9 |

All 13 sizes pass accuracy. Hidden 7168 *(field, E4)*: FlyDSL 1.264–1.521 at T 1–128 (7.3–12.3 µs, lowest
at T 8), HIP 1.243–1.258 at T 1, 2, 4, 7, 8, 16 (8.87–9.27 µs), one run per kernel.

## Evidence

E1 and E2 measured an earlier build.

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-sided lower bound (α = 0.05) of aiter / kernel time over 32 rounds of CUDA-graph replays with a 1 GiB cache flush before each call] speedup over aiter per size 1.100–1.510; T 1 1.167, 2 1.185, 4 1.117, 8 1.144, 16 1.125, 32 1.132, 64 1.100, 128 1.225, 256 1.325, 512 1.393, 1024 1.423, 2048 1.397, 4096 1.510
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=5, the ruler of E1, five runs] per-size range in run order: 1.042–1.217, 1.134–1.439, 1.095–1.504, 1.134–1.451, 1.100–1.510; the same kernel in all five
- E4 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later and HIP 7.15 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] hidden 7168 with a norm weight, eps 1e-6, `post_multiplier` 2.0, `sinkhorn_iters` 20, baseline aiter's `mhc_fused_post_pre`; T: speedup (µs), FlyDSL: 1: 1.521 (7.3); 2: 1.473 (7.54); 4: 1.371 (8.11); 8: 1.264 (8.95); 16: 1.294 (8.88); 32: 1.296 (9.35); 64: 1.347 (10.6); 128: 1.468 (12.3); HIP: 1: 1.258 (8.87); 2: 1.256 (8.86); 4: 1.246 (8.94); 7: 1.256 (9.0); 8: 1.25 (9.05); 16: 1.243 (9.27); accuracy passed at all 14
- E5 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] hidden 4096 with a norm weight, eps 1e-6, `post_multiplier` 2.0, `sinkhorn_iters` 20, baseline aiter's `mhc_fused_post_pre`; T: speedup (µs): 1: 1.163 (8.63); 2: 1.197 (8.4); 4: 1.191 (8.5); 8: 1.189 (8.64); 16: 1.216 (8.58); 32: 1.208 (8.78); 64: 1.179 (9.61); 128: 1.326 (10.6); 256: 1.466 (12.6); 512: 1.482 (17.4); 1024: 1.41 (28.2); 2048: 1.386 (48.3); 4096: 1.5 (86.9); accuracy passed at all 13
- S2 ROCm/aiter@dbd8bf5:aiter/ops/mhc.py:560 aiter runs `mhc_post` and `mhc_pre` from 1024 tokens on gfx950 (the bound at :555)
- S3 ROCm/aiter@a6c759b1f:aiter/ops/mhc.py:1252 aiter 0.1.30.dev236: the same test, and below it the call of the fused HIP kernel (:1368); the file does not name `ops/flydsl/mega_mhc_kernels.py`, whose header (:4) calls it the host wrapper of the single-launch FlyDSL Mega-mHC seam and whose `flydsl_mega_mhc` (:337) takes the delayed seam's `pre_mix` and `sublayer_out` and returns five values (:360)
