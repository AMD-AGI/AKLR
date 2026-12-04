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
  - {metric: "speedup over aiter's mhc_fused_post_pre, one-sided lower bound over 32 rounds of CUDA-graph replays with a 1 GiB flush, per size", value: "1.100–1.510; 13 of 13 sizes ≥ 1.03", gpu: MI355X, workload: "4 streams × hidden 4096 with norm weight, n_tokens 1–4096 (13 powers of two)", date: "2026-10-28"}
  - {metric: "speedup over aiter's `mhc_fused_post_pre` at hidden 7168, stored with each kernel, one run per kernel", value: "FlyDSL 1.264–1.521 at 1–128 tokens (8 sizes); HIP 1.243–1.258 at 1, 2, 4, 7, 8, 16 tokens", gpu: MI355X, workload: "4 streams × hidden 7168 with norm weight", date: "2026-12"}
---

# mHC fused post + pre at hidden 4096: one pass over the residual, a Gram for the norm

One FlyDSL kernel for the fused post + pre step of mHC (aiter's `mhc_fused_post_pre`) with a norm weight; T is the
number of tokens.

| File under `sources/mhc_fused_post_pre/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | FlyDSL, hidden 4096, norm weight; 1–4096 tokens (13 sizes) | 1,905 |
| `kernel_2.py` | FlyDSL, hidden 7168, norm weight: two launches from 8 tokens, one launch of launch-tagged producers and finishers up to 4; 1–128 tokens (8 sizes) | 1,536 |
| `kernel_3/` (1 files, entry `kernel.hip`) | HIP, hidden 7168, norm weight: fp32 MFMA projection over 112 hidden slices with the Gram beside it, then 16 one-wave workgroups a token; 1, 2, 4, 7, 8, 16 tokens | 610 |

Where two cover a size (hidden 7168 at T 1, 2, 4, 8, 16) start from `kernel_2.py`: 7.3, 7.54, 8.11, 8.95, 8.88 µs
against `kernel_3/`'s 8.87, 8.86, 8.94, 9.05, 9.27 (stored, one run each) *(field, E4)*; T 7 is stored for `kernel_3/` only.

## Applies when

- Inputs: bf16 `x` (T, 4096), `residual` (T, 4, 4096); fp32 `post_mix` (T, 4), `comb_mix` (T, 4, 4), projection
  (24, 16384), `mix_scale` (3), `mix_bias` (24); bf16 `norm_weight` (4096); six scalars (eps 1e-6,
  `post_multiplier` 2.0, `sinkhorn_iters` 20 at every size). Outputs: `next_residual` (bf16), then the pre step on it:
  `next_post_mix` (T, 4, 1), `next_comb_mix` (T, 4, 4) fp32, rms-normed `layer_input` (T, 4096) bf16.
- T = 1, 2, 4, …, 4096. Accuracy: atol = rtol = 1e-2 on all four outputs.
- Yardstick: aiter's `mhc_fused_post_pre` (`aiter/ops/mhc.py`): on gfx950 its fused HIP kernel below 1024 tokens,
  `mhc_post` then `mhc_pre` from 1024 (S2). No aiter version is stored with the values, so which aiter kernel
  they were measured against is not stored either. aiter 0.1.30's single-launch
  FlyDSL Mega-mHC (`ops/flydsl/mega_mhc_kernels.py`) is the delayed seam with other arguments and is not called by
  `mhc_fused_post_pre` (S3).

## Counter-signals

- **T ≤ 64: the smallest margin**, 1.100–1.185 (1.225 at 128, 1.325–1.510 from 256) *(field, E1)*. Over five runs
  the lowest reading was 1.042 (T 2048, first run), 1.095 in the last three *(field, E2)*. T 1–8 run two
  launches on 4-token rows (table in § Mechanism); hidden 7168 runs T ≤ 4 in one (§ Mechanism, Hidden 7168).
- **Scalars compile inside the launch.** Each new tuple of the six scalars compiles a kernel pair (Sinkhorn unrolled
  `sinkhorn_iters` times); a tuple first seen inside a CUDA-graph capture compiles there. Compile every variant
  before capture (`../gemm/autotune.md` §6).
- **Shared scratch in `kernel_1.py`.** Its partials buffer (T × NK × 34 fp32) is allocated once per T on
  `torch.device("cuda")`, no device in the cache key: two streams calling one T at once would race
  (`../pitfalls/state_kept_across_calls.md`). `kernel_2.py` allocates per call on `x`'s device.
- **Clamp the Gram form before the rsqrt.** Where the streams cancel, the fp32 form can round below `−4096 · norm_eps`
  and every `layer_input` element of the token is NaN: with streams that cancel exactly, 1034 of 6400 tokens (T 64), 7616 of
  51200 (T 512) without the clamp, none with it; the random accuracy inputs never hit it *(field, E3)*. Both FlyDSL kernels clamp.
- **The 96 KiB LDS reservation guards correctness.** It keeps one projection workgroup per CU (`kernel_2.py` keeps it
  at T 32–128); the source comment reports wrong `next_residual` with two co-resident, and with 8 waves a workgroup
  (cause not given, not reproduced). A port that drops it or raises the wave count checks `next_residual` bitwise;
  whether the partials were wrong too is not given, so the check does not carry over to a port storing no
  `next_residual`.
- **The projection runs in bf16**: the fp32 weight is rounded on every call; nothing pre-rounded is kept.
- **The `@flyc.jit` launcher re-binds arguments every call** (`../flydsl/attention.md` § measurement §6); the
  measured ratio is GPU time in graph replays, so that host cost is outside it.
- **Untested paths.** `kernel_1.py`: the finish kernel's general body, a Sinkhorn reduction over several waves up to
  T 256, 32 hidden slices except at T 512, a second hidden chunk in the single-wave tile kernel. `kernel_2.py`: two
  tiles a wave, the row wrap below 16 tokens, the multi-wave entry for T 256, any T outside the 8 stored (element
  loads instead of buffer descriptors); T 5–7 would run a grid of one 4-token tile and write tokens 0–3 only (not
  run); whether a T ≤ 4 finisher's timeout recompute ever ran is not recorded.

## Mechanism

Two launches: a projection kernel, then a finish kernel.

**Projection kernel: post, projection and Gram in one pass.** A workgroup owns a token tile and a hidden slice. Per
element it computes `next_residual[j] = x · post_mix[j] + Σ_i residual[i] · comb_mix[i][j]` in fp32, rounds to bf16
and stores it (final). From the rounded values it accumulates the 24 mix logits (bf16 MFMAs against the
bf16-rounded projection) and the 10 distinct entries of the Gram `G[a][b] = Σ_h F[a][h] · F[b][h]`
(`v_dot2_f32_bf16`; at T 512 and 2048 16x16x32 MFMAs keeping the diagonal), and writes 34 fp32 partials per (token,
slice), reduced later in fixed order (`../gemm/grid_pricing.md` §2, `../gemm/correctness.md` §8). Gram: `kernel_1.py`
`_gram_dot2`.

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
epilogue is element-wise: no second reduction over hidden. The clamp (`kernel_1.py`, finish kernel):

```python
ssq = fx.Float32(_arith.MaximumFOp(fx.as_ir_value(ssq), fx.as_ir_value(_f32(0.0))).result)
nsc = _rsq(ssq * _f32(1.0 / float(D)) + _f32(norm_eps))  # D = 4096
```

Work is split by role: up to T 256 one workgroup per token reduces the 24 Sinkhorn / gate values and 4 or 8 more the
14 the epilogue needs; at T 512 two waves share Sinkhorn beside one epilogue workgroup; from 1024 one workgroup per
token, wave 0 on Sinkhorn, waves 1–2 on the epilogue. No atomics.

**Hidden 7168: the same design in two more kernels** (read from `kernel_2.py` and `kernel_3/`; values in § Result).

- **FlyDSL.** The same projection, Gram, Sinkhorn and clamp with `D` 7168. T 8 runs the 4-token-row kernel on 448
  workgroups, T 16–128 the tile kernels on 224, then the finish on T × 15 (T × 8 at 128). **T ≤ 4 is one launch** of
  224 + 15 T one-wave workgroups: producers store partials with `sc0 sc1`, wait `vmcnt(0)`, publish a launch tag; a
  finisher polls the 224 tags for at most 2000 `s_memrealtime` ticks, on timeout recomputes the partials itself, and
  recomputes its `next_residual` rows from the inputs ([gemm/wait_free_fold](../gemm/wait_free_fold.md),
  launch-tagged slots). The limit of 4 is a constant ("above this the tag wait costs more than the second launch"),
  not timed. Porting to T 8: the 224 producers cover one 4-token tile; T 8 needs the second tile's, 448 + 8 × 15 = 568
  workgroups (estimated, not built).
- **Written in `kernel_2.py`**: 4 streams, hidden 7168, 24 logits, the T thresholds (one launch ≤ 4, 4-token rows ≤
  8, multi-wave at exactly 32–256, buffer descriptors at exactly the 8 stored T), hidden slices of 64 up to T 8 and
  chunks of 32 above, the 2000-tick wait, gfx950. The six scalars are compiled in; a closure is cached per T.
- **HIP.** (⌈T / 16⌉, 2, 112) workgroups of 256 threads, 16 rows × 64 hidden each, then 16 T one-wave workgroups (14
  for `layer_input` column blocks of 512, one per mix). fp32 `mfma_f32_16x16x4f32` against the fp32 projection on the
  unrounded combine; the six off-diagonal Gram sums packed as int16 pairs under their largest magnitude; clamp at 0.

## Result

Speedup = one-sided lower bound (α = 0.05) of aiter / kernel time over 32 rounds of CUDA-graph replays with a 1 GiB
flush, FlyDSL 0.3.2 pinned over an image shipping 0.3.4.1 (`../pitfalls/measured_a_different_build.md`), on the build
before the clamp's two lines. The stored rows are a later run of the text with the clamp, one run, ruler not stored.

| T | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *(field, E1)* | 1.167 | 1.185 | 1.117 | 1.144 | 1.125 | 1.132 | 1.100 | 1.225 | 1.325 | 1.393 | 1.423 | 1.397 | 1.510 |
| stored, `kernel_1.py` *(field, E5)* | 1.14 | 1.148 | 1.128 | 1.146 | 1.166 | 1.167 | 1.162 | 1.295 | 1.471 | 1.503 | 1.39 | 1.373 | 1.488 |
| its time, µs | 8.8 | 8.82 | 8.87 | 8.99 | 8.94 | 9.12 | 9.74 | 10.8 | 12.5 | 17.3 | 28.6 | 48.8 | 87.9 |

All 13 sizes ≥ 1.03 and pass accuracy. Hidden 7168 *(field, E4)*: FlyDSL 1.264–1.521 at T 1–128 (7.3–12.3 µs, lowest
at T 8), HIP 1.243–1.258 at T 1, 2, 4, 7, 8, 16 (8.87–9.27 µs), one run per kernel.

## Evidence

E1 and E2 measured the build before the clamp.

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-sided lower bound (α = 0.05) of aiter / kernel time over 32 rounds of CUDA-graph replays with a 1 GiB cache flush before each call] speedup over aiter per size 1.100–1.510, 13 of 13 ≥ 1.03; T 1 1.167, 2 1.185, 4 1.117, 8 1.144, 16 1.125, 32 1.132, 64 1.100, 128 1.225, 256 1.325, 512 1.393, 1024 1.423, 2048 1.397, 4096 1.510
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=5, the ruler of E1, five runs] per-size range and count at or above 1.03 in run order: 1.042–1.217, 1.134–1.439, 1.095–1.504, 1.134–1.451, 1.100–1.510, 13 of 13 each time; the kernel text is the same in all five
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=100 calls per T and input family, the build without the clamp and a copy with the clamp inserted before its rsqrt on the same inputs, outputs checked for non-finite values and against a reference implementation] inputs whose four residual streams cancel exactly (`x` 0, `comb_mix` the identity, equal pre gates: the true form and `layer_input` are 0), norm_eps 1e-6: tokens with a non-finite `layer_input` without the clamp 1034 of 6400 at T 64 and 7616 of 51200 at T 512, with `ssq = max(ssq, 0)` 0; the random inputs of the accuracy check at the same T: none in either build
- E4 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later and HIP 7.15 or later as the kernels require (the versions of the runs are not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] hidden 7168 with a norm weight, eps 1e-6, `post_multiplier` 2.0, `sinkhorn_iters` 20, baseline aiter's `mhc_fused_post_pre`; T: speedup (µs), FlyDSL: 1: 1.521 (7.3); 2: 1.473 (7.54); 4: 1.371 (8.11); 8: 1.264 (8.95); 16: 1.294 (8.88); 32: 1.296 (9.35); 64: 1.347 (10.6); 128: 1.468 (12.3); HIP: 1: 1.258 (8.87); 2: 1.256 (8.86); 4: 1.246 (8.94); 7: 1.256 (9.0); 8: 1.25 (9.05); 16: 1.243 (9.27); the accuracy check stored as passed at all 14
- E5 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the hidden-4096 kernel as of this month, one run; the ruler's settings are not stored with the values] hidden 4096 with a norm weight, eps 1e-6, `post_multiplier` 2.0, `sinkhorn_iters` 20, baseline aiter's `mhc_fused_post_pre`; T: speedup (µs): 1: 1.14 (8.8); 2: 1.148 (8.82); 4: 1.128 (8.87); 8: 1.146 (8.99); 16: 1.166 (8.94); 32: 1.167 (9.12); 64: 1.162 (9.74); 128: 1.295 (10.8); 256: 1.471 (12.5); 512: 1.503 (17.3); 1024: 1.39 (28.6); 2048: 1.373 (48.8); 4096: 1.488 (87.9); the accuracy check stored as passed at all 13
- S2 ROCm/aiter@dbd8bf5:aiter/ops/mhc.py:560 aiter runs `mhc_post` and `mhc_pre` from 1024 tokens on gfx950 (the bound at :555)
- S3 ROCm/aiter@a6c759b1f:aiter/ops/mhc.py:1252 aiter 0.1.30.dev236: the same test, and below it the call of the fused HIP kernel (:1368); the file does not name `ops/flydsl/mega_mhc_kernels.py`, whose header (:4) calls it the host wrapper of the single-launch FlyDSL Mega-mHC seam and whose `flydsl_mega_mhc` (:337) takes the delayed seam's `pre_mix` and `sublayer_out` and returns five values (:360)
