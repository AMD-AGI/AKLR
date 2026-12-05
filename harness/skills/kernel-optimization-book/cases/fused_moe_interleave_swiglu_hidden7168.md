---
title: "MXFP4 fused MoE with clamped SwiGLU on gate/up-interleaved weights, hidden 7168, top-6 (384 experts at inter 384 or 768, or 96 local of 384 at inter 3072) or top-7 (385 experts at inter 384), and hidden 5120 at inter 640 — two FlyDSL launches on MX-fp8 activations with the routes taken one per workgroup row at 1–4 tokens and grouped by expert from 8 tokens (inter 384) or 16"
kind: case
ops: [moe]
dtypes: [mxfp4, bf16, fp8]
regimes: ["tokens 1-4", "tokens 8-64", "tokens 7-70 (385 experts, top-7)", "tokens 1-50 (hidden 5120)"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=4 (on earlier builds; the kernels as described here are not measured yet)
measured:
  - {metric: "speedup over aiter's fused MoE, per token count, of the measured build (the kernel's GPU code at m 16, 32; a fixed-scale fp8 intermediate at m 1, 2): one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays, L2 flushed before each call", value: "1.129–5.140; 4 of 4 token counts ≥ 1.03 (m 1, 2, 16, 32)", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts, gate/up interleaved, SwiGLU limit 10, hidden 7168, top-6, 96 local of 384 experts under an expert mask, intermediate 3072; m 1, 2, 16, 32", date: "2026-11-09"}
  - {metric: "speedup over aiter's fused MoE, per token count, of the measured build (the kernel's GPU code at m 1–64), the same ruler", value: "1.081–3.808; 7 of 7 token counts ≥ 1.03 (m 1, 2, 4, 8, 16, 32, 64); also 1.030 at m 128, which the kernel does not take", gpu: MI355X, workload: "the same operand formats, hidden 7168, top-6, all 384 experts local, intermediate 384; m 1, 2, 4, 8, 16, 32, 64, 128", date: "2026-11-09"}
  - {metric: "speedup over aiter's fused MoE, per token count, of the measured build (the kernel's GPU code), the same ruler", value: "1.151–3.295; 6 of 6 token counts ≥ 1.03 (m 1, 2, 4, 16, 32, 64)", gpu: MI355X, workload: "the same operand formats, hidden 7168, top-6, all 384 experts local, intermediate 768; m 1, 2, 4, 16, 32, 64", date: "2026-11-09"}
  - {metric: "speedup over aiter's fused MoE, as stored with each kernel, one run per kernel, of the inter-384 kernel's GPU code at hidden 5120", value: "129 experts, top-4: 1.239–1.92 at 9 token counts from 5 to 50; 385 experts, top-7: 1.358–2.964 at m 1, 4, 6, 8, 12; none under 1.05", gpu: MI355X, workload: "the same operand formats, SwiGLU limit 10, hidden 5120, intermediate 640, 129 experts with top-4 and 385 experts with top-7", date: "2026-12"}
  - {metric: "speedup over aiter's fused MoE, as stored with the kernel, one run, of the inter-384 kernel's GPU code with 385 experts and top-7", value: "0.954–1.193 at 9 token counts from 7 to 70; under 1.05 at m 21, 28, 42, 49, 56 and 70, under 1 at m 56 and 70", gpu: MI355X, workload: "the same operand formats, SwiGLU limit 10, hidden 7168, 385 experts, top-7, intermediate 384; m 7, 14, 21, 28, 35, 42, 49, 56, 70", date: "2026-12"}
---

# MXFP4 fused MoE with clamped SwiGLU, gate/up-interleaved weights, hidden 7168, top-6

DeepSeek-V4-Pro's MoE (hidden 7168, 384 experts, top-6) in three layer shapes: all 384 local at inter 384 (the
inter-384 kernel) and 768 (the inter-768 kernel), and 96 local of 384 at inter 3072 (the 96-local kernel). "m" is the
tokens in the call; a route is one (token, expert) pair. Weight layout, gate mode, clamp and baseline are those of the
hidden-4096 kernels ([fused_moe_interleave_swiglu.md](fused_moe_interleave_swiglu.md) § Applies when). The kernels as described
are not measured; the numbers of § Result are of earlier builds ("measured builds": same GPU code, except the 96-local kernel at m 1, 2, see
§ Counter-signals); single-change gains (E5–E7) are steps of the optimization ladders, not ablations of the final kernel.

| File under `sources/fused_moe_interleave_swiglu_hidden7168/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | 96 of 384 experts, inter 3072, expert mask and `num_local_tokens`; 1024 tokens; aiter's stages with a patched stage-2 builder (§ Code 1 only) | 286 |
| `kernel_2.py` | the 96-local kernel: expert mask, no `num_local_tokens`; 1, 2, 16, 32 tokens | 857 |
| `kernel_3.py` | the inter-384 kernel: 384 experts, top-6; 1–64 tokens (7 sizes). Start here for 384 experts, top-6 | 565 |
| `kernel_4.py` | the inter-768 kernel; 1–64 tokens (6 sizes) | 1,026 |
| `kernel_5.py` | `kernel_3.py` without the 64-token cap, stage 2 always in stage 1's module, sizes from the call; delivered for hidden 7168, 385 experts, top-7, inter 384 at 7–70 tokens, and hidden 5120, inter 640 with 129 experts top-4 (5–50 tokens) or 385 experts top-7 (1–12). Start here for those | 520 |

## Applies when

- MXFP4 weights in aiter's gate/up-interleaved preshuffle (`w1` (experts, 2 × inter, 7168) with gate and up rows
  interleaved in 16-row tiles, `w2` (experts, 7168, inter), E8M0 scales per 1×32); `gate_mode` interleave with
  `swiglu_limit` (10.0 in every workload); bf16 in and out; routing weight in stage 2. Expert ids of a token distinct
  (the inter-768 kernel ORs a token's bit into each expert's bitmap).
- Expert parallel: `expert_mask` over 384 global experts, 96 local, global ids. Calls with `num_local_tokens`: only
  § Code 1 (`kernel_1.py`). 48 local experts at inter 3072: one delivered source for m 2048 (aiter 0.1.21 to below
  0.1.23; its own sort which zeroes `out`, aiter's MX-fp8 quantization and two FlyDSL stages on 64 × 128 × 256 tiles),
  no stored speedup; not carried.
- Accuracy: bounded, whole-output SQNR ≥ 10 dB (13 dB when measured); the reference keeps activations unrounded, all
  three kernels quantize them to MX-fp8.
- Token counts: m 1, 2, 4, 8, 16, 32, 64 (inter 384); 1, 2, 4, 16, 32, 64 (inter 768); 1, 2, 16, 32 (96 local); won from
  1.03 in this page's runs, 1.05 in stored values. The 96-local kernel takes up to 32 tokens, inter 384 up to 64,
  inter 768 m 1, 2, 3, 4, 16, 32, 64; other calls raise. m 3 and the counts between the measured ones were neither
  measured nor checked for accuracy.
- 385 experts, top-7, inter 384, m 7–70 (steps of 7, no 63): `kernel_5.py`, weak (§ Counter-signals); from m 84 no
  delivered kernel.
- Hidden 5120, inter 640 (`kernel_5.py` unchanged): stored 1.92, 1.571, 1.457, 1.537, 1.38, 1.312, 1.29, 1.239, 1.269 at
  m 5–50 with 129 experts top-4 (21.2–92.5 µs) and 2.964, 1.814, 1.574, 1.642, 1.358 at m 1, 4, 6, 8, 12 with 385 top-7
  (12.5–68.3 µs), none under 1.05 *(field, E13)*. Read from the file: K = 5120 is 10 chunks of 128 per wave; groups of
  4 routes from 48 routes (m ≥ 15 top-4, m 8, 12 top-7); K halves at m 4 top-7 only; load-ahead depth 10 at m 8;
  non-temporal `w2` at m 4; XCD-grouped stage 2 at m 35, 40, 50.
- Baseline: aiter's `fused_moe` with `AITER_BF16_FP8_MOE_BOUND=16` (bf16 activations below 16 rows). A task's baseline
  sets it to 0 (fp8 at every row count), so below 16 rows these ratios are against another aiter family; the MoE card
  reads the re-timed ratios lower.

## Counter-signals

- **385 experts, top-7 (`kernel_5.py`): m 21, 28, 42, 49 store under 1.05, m 56 and 70 under 1.** 1.019 (90.3 µs),
  1.018 (113.0), 1.043 (149.0), 1.029 (167.0), 0.99 (179.0), 0.954 (208.0) at m 21, 28, 42, 49, 56, 70; 1.193, 1.128,
  1.075 at m 7, 14, 35 *(field, E12)*. Every size runs the same class (groups of 4 routes, K over 4 waves, depth 5,
  non-temporal `w1`, cached `w2`), stage 2 XCD-grouped from m 35. Stage 1: 24 tiles × 7m routes (14–46 workgroups a
  CU at m 21–70), each loading all 7m ids and balloting four times before non-leaders exit; stage 2: 224 column blocks
  × m, a wave per route, so `w2` is read once per route. Estimated baseline (speedup × time) 44.6–198.4 µs at m 7–70.
  The bound of `../moe/INDEX.md` § Bottleneck by regime (touched experts' 4.39 MB once at 6.5 TB/s + 4.2 µs a launch,
  uniform routing) is 91.5–196.3 µs at m 21–70; the kernel's times are 0.97–1.06 of it and the baseline's 1.01–1.06:
  both near one pass over the weights, a few percent to win. **To try, none timed there:**
  - `kernel_3.py` (takes the shape up to 64 tokens; differs at m 42, 49, 56 by a separate stage-2 module with
    `waves_per_eu` 6): on 384 experts top-6 it stores 105.0 and 172.0 µs at 192 and 384 routes, against 113.0 and 179.0
    at 196 and 392 here *(field, E14, E12)*.
  - The picks by exact token count, which no multiple of 7 meets: non-temporal `w2`, depths 10 and 4; a per-load
    policy (cached only where a neighbouring block repeats the expert) was never slower on aiter's stage 2
    (`../moe/grouped_sorted_tokens.md` §4).
  - `w2` read once per group, as `w1` (1.19–1.76 routes per touched expert, estimated by `../moe/few_tokens.md`
    § Counter-signals); `kernel_4.py` has such a stage 2 (atomic).
  - Stage 1's LDS: 41,088 B a workgroup, 128 B over a quarter of 160 KiB: 3 workgroups a CU, not 4, if the
    registers allow 4 (`../gemm/grid_pricing.md` §4; registers not read).
- **m 128, 256 at inter 384 not covered**; the measured build read only 1.030 at m 128 *(field, E2)*.
- **Atomics:** the inter-768 kernel adds into `out` with packed bf16 atomics at m 1, 2, 16–64, and ranks groups by LDS
  counter at 32, 64 (arrival order); the others sum routes in a fixed order. For bitwise runs use a fixed-order stage 2
  (`../moe/grouped_sorted_tokens.md` §6).
- **fp8 activations and intermediate.** Token rows go to e4m3 with an E8M0 scale per 32; the intermediate is
  requantized to MX-fp8 in stage 2 (except the 96-local kernel at 16, 32 tokens, bf16), each scale from its own 32
  values, so none depends on `swiglu_limit` (7 up to fp32 max). The 96-local measured build instead used one
  limit-derived scale at m 1, 2, which rounds values below about limit² · 2⁻¹⁷ to zero (estimated); every earlier
  build passed at limit 10, the only limit run (SQNR not recorded) *(field, E1, E2, E3, E4, E9, E10)*.
- **Scratch per shape is shared by concurrent calls.** The per-shape-scratch builds gave wrong output in most tries
  from 2–8 tokens up with two streams on different inputs *(field, E11)*; the kernels here allocate scratch every call,
  and the measured builds (same allocation) passed every stress condition, no hang *(field, E8)*. Not tested: these
  kernels, a full decode graph, > 2 streams, the host cost of per-call allocation.

## Mechanism

**Shared.** MX-fp8 activations (e4m3 with an E8M0 scale per 32, by the lanes holding the group) on
`mfma_scale_f32_16x16x128_f8f6f4` against fp4 weights (`../gemm/mainloop.md` §5); gate and up tiles of `w1` with one
16-byte load each and one scale dword for two K chunks ([fused_moe_interleave_swiglu.md](fused_moe_interleave_swiglu.md)
§ Mechanism); clamp and SiLU(gate)·up in stage 1's epilogue or in stage 2 from fp32 partials. Two launches up to 64
tokens, no routing launch (the expert read from `topk_ids`; under EP its local slot by ballots and `ctpop`), except
the inter-768 group table at 32, 64. Weight loads partly non-temporal. Leading kernel arguments preloaded
(`amdgpu-kernarg-preload-count` 16, or `llvm.inreg` in the 96-local kernel; `../gemm/small_m.md` §6); launch constants
computed in the cached compile function, not the `@flyc.jit` launcher: +28.9% at m 1, +8.4% at m 2 for the 96-local
stage-1 grid size *(field, E5)* (not re-timed; why so large not established).

```python
  # in the cached compile function of the 96-local kernel: launch sizes as Python constants
  # A ternary on these inside the jit launcher made each stage-1 launch slower.
  GX1 = I // 16 // (4 // KW1 if DIRECT else 4)
  GY1 = R if DIRECT else min(R, E)
  NB1 = 256 if DIRECT else 256 * KW1
```

**1–4 tokens: a route per workgroup row, K split over waves or workgroups.**
- Inter 384, m 1, 2, 4: stage 1 (16-column tile, route), 4 waves on K; at m 2, 4 a route's last 10 or 4 tiles run as
  two K halves (fp32 sums folded in stage 2); depth per grid size. Stage 2 (64 or 128 columns, token), a wave per
  route, the intermediate quantized to MX-fp8 in LDS while `w2` loads fly, routes added in order. Staging the token
  row first with per-grid depth: +16.8, +20.8, +10.7% at m 1, 2, 4 *(field, E6)*.
- Inter 768, m 1, 2: stage 1 splits K evenly over a token's workgroups into fp32 partials and zeroes `out`; stage 2
  (columns, route) finishes SwiGLU in LDS as MX-fp8, atomic adds. m 4: 7 waves on K, a per-token stage 2 in route
  order. Both GEMMs on MX-fp8 × MXFP4: +9.5, +6.1, +3.1% at m 1, 2, 4; the even split with atomic stage 2: +7.6, +2.1%
  at m 1, 2 *(field, E7)*.
- 96 local, m 1, 2: stage 1 packs live routes first (ballot), a row per live route, 4 waves on K; stage 2 one
  workgroup per 16 columns walks every live route with 12 waves (`waves_per_eu` 6), quantizing the intermediate to
  MX-fp8 in LDS (`_quant_fp8`, amax over two lanes). Per-wave K ranges with the intermediate in LDS, in a per-token stage 2:
  +5.9, +20.4% at m 1, 2; one workgroup per column block over every token a further +0.9, +4.6% *(field, E5)*; the
  per-32 scales are not measured yet.

  ```python
      ex = am >> 23
      ex = (ex < 8).select(fx.Int32(8), ex)
      sbyte = ex - 7
      inv = ((fx.Int32(254) - sbyte) << 23).bitcast(fx.Float32)  # 1 / scale
  ```

**8–64 tokens: an expert's routes grouped, its weight tile read once per group.**
- Inter 384, m 8–64: from 48 routes a route leads a group when its rank among its expert's routes is a multiple of
  4, and runs up to 4 of them as MFMA rows (others exit); each stage-1 workgroup works its rank and members out from
  `topk_ids` by ballots and `ctpop`; stage 2 XCD-grouped at 32, 64 tokens.

  ```python
  rank = _uniform(rank)
  total = _uniform(total)
  live = live & ((rank & (NR - 1)) == 0)  # the other routes' workgroups exit
  ```
- Inter 768, m 16, 32, 64: groups of 2 (16 tokens) or 4; a one-workgroup group-table launch at 32, 64, a persistent
  stage 1 building it from per-expert bitmaps at 16; stage 2 atomic. Moving m 32, 64 from aiter: +7.5, +8.0%
  *(field, E7)*.
- 96 local, m 16, 32: a stage-1 row per live local expert, routes in groups of 16, an LDS ring padded against bank
  conflicts; stage 1 writes a stage-2 token order (by the first token sharing an expert): +2.4% at m 32 *(field, E5)*;
  routing folded into stage 1, m 16 off aiter: +12.3% *(field, E5)*.

**`kernel_5.py` against `kernel_3.py`** (96% shared lines): sizes from the call's shapes per cached build, no 64-token
cap; asserts hidden % 512 == 0 and ≤ 8192, nothing on inter (stage 2 walks K chunks of 128); one module for both
stages. Thresholds count routes or exact token counts, not the shape: groups of 4 from 48 routes; K halves at m 2, 4;
depth 10 at m 8, 4 at m 32, else 5 above 256 workgroups; non-temporal `w2` at m 2, 4, 16, 32; XCD-grouped stage 2 from
32 tokens where hidden / 32 is a multiple of 8. Other counts take the defaults: re-pick them for a new shape.

## Code

### 1. Give stage 2's weight load its cache policy by patching aiter's builder (96 local of 384 experts, calls with `num_local_tokens`, 1024 tokens)

`kernel_1.py`, `_s2_builder_nt`: aiter's mixed stage-2 builder discards the tuned row's `b_nt` (`del b_nt`), so `w2`
loads carry no cache modifier and a `_bnt2` row loads like `_bnt0`. On the first compile the cached function rewrites
the installed builder's source: drops `del b_nt`, adds `cache_modifier=b_nt` to the `w2` load and `_nt<b_nt>` to the
kernel name (`../gemm/autotune.md` §5), failing if an anchor does not match exactly once. Explained in
`../flydsl/moe.md` § grouped_sorted_tokens §4; worth on another MXFP4 MoE: `../moe/grouped_sorted_tokens.md` §4; not
measured here.

```python
    for old, new in (
        ("    del b_nt\n", ""),  # b_nt is no longer discarded
        (
            "offset_in_bytes=(b_elem_bytes == 1),\n",
            "offset_in_bytes=(b_elem_bytes == 1), cache_modifier=b_nt,\n",  # the w2 load
        ),
        ('f"_vscale_fix3_fp4opt_v1{pm_tag}', 'f"_vscale_fix3_fp4opt_v1_nt{b_nt}{pm_tag}'),  # the kernel name
    ):
        if src.count(old) != 1:
            raise RuntimeError(f"stage-2 patch anchor matched {src.count(old)} times: {old!r}")
```

## Result

Measured builds, MI355X: one-sided Student-t lower bound of aiter / kernel time (α = 0.025 per look), 16 rounds of
CUDA-graph replays with 1 GiB read before each call; a call's time is its GPU kernels' summed durations. FlyDSL 0.3.2,
aiter 0.1.21.dev66+gdbd8bf5bd.

| Measured build of | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| 96 local of 384, inter 3072 *(field, E1)* | 5.140 | 1.890 | – | – | 1.235 | 1.129 | – |
| 384 experts, inter 384 *(field, E2)* | 3.808 | 3.155 | 2.537 | 1.868 | 1.578 | 1.205 | 1.081 |
| 384 experts, inter 768 *(field, E3)* | 3.295 | 2.391 | 1.871 | – | 1.240 | 1.151 | 1.172 |

Every count passed accuracy at limit 10. The 96-local m 1, 2 ran the fixed-scale intermediate, not the kernel here.
Three more runs of the per-shape-scratch builds (same GPU code) reached 1.03 at every covered count *(field, E10, E9,
E4)*; a count's bound moved by up to 5.6% across runs (inter 768 m 1: 3.295, 3.331, 3.155, 3.154), at the smallest
margin by at most 0.01 (inter 384 m 64: 1.081, 1.086, 1.091, 1.087). At one token: 10.69, 9.55, 12.13 µs against
aiter's 55.09, 36.55, 40.01 (medians of the rounds, table order) *(field, E1, E2, E3)*.

## Evidence

- E1 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, one-sided Student-t lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays with 1 GiB read before each call to flush L2, a call's time the summed durations of its GPU kernels, one MI355X, aiter 0.1.21.dev66+gdbd8bf5bd] the measured build of the 96-local kernel (96 local of 384 experts, inter 3072; scratch allocated in every call; at m 1 and 2 an fp8 intermediate under one limit-derived scale): speedup over aiter 5.140, 1.890, 1.235, 1.129 at m 1, 2, 16, 32; median kernel 10.69, 36.65, 134.96, 169.35 µs, aiter 55.09, 69.59, 166.77, 191.37 µs; accuracy passed, worst violation fraction 0
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the ruler of E1] the measured build of the inter-384 kernel (384 experts, inter 384; the same GPU code at m 1–64; it also ran m 128): speedup over aiter 3.808, 3.155, 2.537, 1.868, 1.578, 1.205, 1.081, 1.030 at m 1, 2, 4, 8, 16, 32, 64, 128; median kernel 9.55, 12.55, 19.99, 34.96, 63.14, 102.30, 173.49, 242.68 µs, aiter 36.55, 39.82, 50.84, 65.36, 99.68, 123.59, 188.44, 250.27 µs; accuracy passed, worst violation fraction 0
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the ruler of E1] the measured build of the inter-768 kernel (384 experts, inter 768; the same GPU code): speedup over aiter 3.295, 2.391, 1.871, 1.240, 1.151, 1.172 at m 1, 2, 4, 16, 32, 64; median kernel 12.13, 19.87, 35.31, 119.18, 199.38, 325.28 µs, aiter 40.01, 47.71, 66.30, 147.99, 229.82, 383.28 µs; accuracy passed, worst violation fraction 0
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the earlier version of the ruler of E1] the per-shape-scratch builds (scratch allocated once per shape, otherwise the GPU code of E1–E3), speedup over aiter per token count: of the 96-local kernel 5.103, 1.879, 1.236, 1.129 at m 1, 2, 16, 32; of the inter-384 kernel, measured as a copy with the same kernel code, 3.797, 3.173, 2.444, 1.863, 1.539, 1.201, 1.087, 1.030, 1.041 at m 1, 2, 4, 8, 16, 32, 64, 128, 256; of the inter-768 kernel 3.154, 2.321, 1.839, 1.234, 1.146, 1.151 at m 1, 2, 4, 16, 32, 64; accuracy passed, worst violation fraction 0 at every token count
- E5 [2026-11, gfx950, FlyDSL ?, N=?, ablation ladder: each version on the ladder timed beside the version before it, the earlier version's time over the later one's minus one; recorded = timed when the version joined the ladder, remeasured = timed again by the ablation in 3 pairs] the ladder that produced the per-shape-scratch build of the 96-local kernel: stage-1 grid size set in the cached compile function instead of in the jit launcher +28.9, +8.4% at m 1, 2 (recorded); stage 2 splitting each token's routes into per-wave K ranges with the intermediate in LDS +5.9, +20.4% at m 1, 2 (recorded); routing folded into the per-expert stage 1 and m 16 moved from aiter to that path +12.3% at m 16 (recorded); one stage-2 workgroup per column block covering every token +0.9, +4.6% at m 1, 2 (remeasured); stage-2 token order by the first token sharing an expert +2.4% at m 32 (remeasured)
- E6 [2026-11, gfx950, FlyDSL ?, N=?, ablation ladder, as E5] the ladder that produced the per-shape-scratch build of the inter-384 kernel: token row staged first and stage-1 load-ahead depth set per grid size +16.8, +20.8, +10.7, +8.8% at m 1, 2, 4, 8 (recorded)
- E7 [2026-11, gfx950, FlyDSL ?, N=?, ablation ladder, as E5] the ladder that produced the per-shape-scratch build of the inter-768 kernel: m 32 and 64 moved from aiter to kernels that deduplicate experts in both stages +7.5, +8.0% at m 32, 64 (recorded); both GEMMs on scaled MX-fp8 × MXFP4 MFMAs with activations quantized in LDS +9.5, +6.1, +3.1% at m 1, 2, 4 (recorded); stage 1 split evenly over workgroups with SwiGLU finished in a per-route atomic stage 2 +7.6, +2.1% at m 1, 2 (remeasured)
- E8 [2026-11, gfx950, FlyDSL 0.3.2, aiter 0.1.21.dev66+gdbd8bf5bd, N=20 tries per token count and condition (24 replays for the graph with new inputs), stress, graph-replay and concurrent-call checks] the three measured builds of E1–E3 (scratch allocated in every call): same-input conditions (a stream limited to 16 CUs, one limited to 64 CUs, a second call with the same inputs on another stream) plus replay of one captured CUDA graph, each try against the call alone; one CUDA graph captured on input set 0 and replayed with three input sets copied into its buffers in turn, against an eager call on the same inputs; two calls at once on two streams, each on its own input set and into its own outputs, unrestricted and both on the same first 64 CUs, against an eager call alone: 0 differing tries, no hang
- E9 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds (32 at inter 384, m 128), the ruler of E1] a second run of the per-shape-scratch builds (scratch allocated once per shape): speedup over aiter: of the 96-local kernel 5.164, 1.865, 1.240, 1.128 at m 1, 2, 16, 32; of the inter-384 kernel 3.792, 3.074, 2.500, 1.816, 1.555, 1.162, 1.091, 1.033 at m 1, 2, 4, 8, 16, 32, 64, 128, at m 128 median kernel 243.91 µs against aiter's 251.72, decided at 32 rounds; of the inter-768 kernel 3.155, 2.364, 1.861, 1.232, 1.138, 1.157 at m 1, 2, 4, 16, 32, 64; accuracy passed, worst violation fraction 0 at every token count
- E10 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the ruler of E1] a first run of the per-shape-scratch builds (scratch allocated once per shape): speedup over aiter: of the 96-local kernel 5.165, 1.866, 1.244, 1.124 at m 1, 2, 16, 32; of the inter-384 kernel, measured as a copy with the same kernel code, which also runs m 256, 3.756, 3.149, 2.545, 1.872, 1.578, 1.204, 1.086, 1.030, 1.020 at m 1, 2, 4, 8, 16, 32, 64, 128, 256, median kernel 243.15 and 276.42 µs against aiter's 250.84 and 282.84 at m 128 and 256; of the inter-768 kernel 3.331, 2.321, 1.849, 1.235, 1.151, 1.176 at m 1, 2, 4, 16, 32, 64; accuracy passed, worst violation fraction 0 at every token count
- E11 [2026-11, gfx950, FlyDSL 0.3.2, aiter 0.1.21.dev66+gdbd8bf5bd, N=20 tries per token count and condition, concurrent-call check] the per-shape-scratch builds under two calls at once on two streams, each on its own input set, against an eager call alone; differing tries of 20 with unrestricted streams, then with both streams on the same first 64 CUs: of the 96-local kernel m 1 0, 0; m 2 18, 20; m 16 and 32 20, 20; of the inter-384 kernel m 1 0, 1; m 2 0, 19; m 4 0, 20; m 8, 16, 32 and 64 20, 20; m 128 0, 0; of the inter-768 kernel m 1 0, 0; m 2 0, 20; m 4 16, 20; m 16, 32 and 64 20, 20 (the same builds under a same-input second call and the other same-input conditions of E8, 20 tries each: 0 differing)
- E12 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over aiter's fused MoE and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] hidden 7168, 385 experts, top-7, inter 384, SwiGLU limit 10, the file `kernel_5.py` (the inter-384 kernel's GPU code without its token cap); m: speedup (µs), 7: 1.193 (37.4); 14: 1.128 (64.8); 21: 1.019 (90.3); 28: 1.018 (113.0); 35: 1.075 (127.0); 42: 1.043 (149.0); 49: 1.029 (167.0); 56: 0.99 (179.0); 70: 0.954 (208.0); the accuracy check stored with every size reads passed
- E13 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's fused MoE and the kernel time stored with each kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] hidden 5120, inter 640, SwiGLU limit 10, the file `kernel_5.py` of E12 unchanged; m: speedup (µs); 129 experts, top-4, 5: 1.927 (21.4); 10: 1.594 (34.8); 15: 1.478 (44.0); 20: 1.55 (54.1); 25: 1.386 (66.0); 30: 1.316 (72.2); 35: 1.316 (74.9); 40: 1.246 (82.9); 50: 1.269 (93.5); 385 experts, top-7, 1: 3.013 (12.4); 4: 1.862 (26.6); 6: 1.643 (36.0); 8: 1.677 (46.2); 12: 1.408 (65.5); the accuracy check stored with every size reads passed
- E14 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over aiter's fused MoE and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] hidden 7168, 384 experts, top-6, inter 384, SwiGLU limit 10, the file `kernel_3.py` at its two largest sizes; m: speedup (µs), 32: 1.054 (105.0); 64: 1.092 (169.0); the accuracy check stored with both sizes reads passed
