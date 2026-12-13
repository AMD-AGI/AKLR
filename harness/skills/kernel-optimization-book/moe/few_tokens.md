---
title: "MXFP4 fused MoE at 8–64 tokens per call: count the graph nodes, fold the routing sort into stage 1"
kind: technique
lever: moe_few_tokens
ops: [moe, fused_moe]
dtypes: [mxfp4]
regimes: ["tokens 8-64", small-m, launch-bound]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (flushed graph timer, rerun on a second GPU); When it applies and Unverified records rest on field records
sources:
  - ROCm/aiter@dbd8bf5:aiter/fused_moe.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/moe_sorting.py
  - ROCm/aiter@dbd8bf5:aiter/configs/model_configs/glm5_fp4_tuned_fmoe.csv
  - cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md
  - cases/fused_moe_interleave_swiglu.md
  - cases/fused_moe_interleave_swiglu_hidden7168.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md
  - cases/fused_moe_shuffled_16x16_few_tokens.md
  - cases/fused_moe_situv2_a4w4_dim3584.md
  - cases/fused_moe_situv2_a8w4_dim3584.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/fused_moe_top1_shuffled_16x16_dim4096.md
  - cases/mxfp4_moe_gluon_dim6144.md
---

# MXFP4 fused MoE at 8–64 tokens: one graph node less

The kernel: a FlyDSL fused MoE, MXFP4 weights in aiter's 16×16 preshuffle and MXFP4 activations, 257 experts, top-9,
model dim 6144, inter dim 256, built for 8, 16, 32 and 64 tokens (M): two GEMM kernels, one launch each. Code:
`../cases/fused_moe_shuffled_16x16_few_tokens.md`; the same shape at 1–2 tokens:
[fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md); aiter's MoE kernels:
`../flydsl/kernels/flydsl_kernel_library.md` (MoE).

## What it does

A call of 8–64 tokens lasts a few tens of µs and every graph node costs a fixed amount. Every stage-1 workgroup
rebuilds in LDS the part of the routing sort it needs, and the output zeroing moves into the same launch: two graph
nodes instead of three.

### 1. Count the graph nodes

- The unfolded source (a GLM-5.2 serving wrapper around aiter's fused MoE, no public copy) runs three nodes: aiter's
  MXFP4 routing sort (which also zeroes the output), stage 1 (gate/up, activation, quantization), stage 2 (down,
  weighted accumulation) (S2; read from the source, not from a trace).
- The two-node build was faster than the three-node one at every count measured, 4–512 tokens: 1.129 at 4, 1.054 at
  64, 1.070 at 512 *(field, E13)*. Above 512 tokens measure both.
- A node that does almost no work read about 4 µs on the earlier tracer and node costs added (4.24 µs for one,
  8.11 µs for two) *(field, E14)*. The ruler's timer since it signals only the timed kernels reads an empty kernel at
  about 2.2 µs, more with the grid (`../pitfalls/profiled_timer_floor.md` E9–E10): count nodes × ~2.2 µs or more as the
  call's fixed cost there (estimated; × ~4.2 µs on the earlier tracer) (`../gemm/small_m.md` §1).
- Removing the sort node saved 3.5–5.3 µs per call at 4–64 tokens *(field, E12)*. The node's own work grows with
  tokens (alone 4.35 µs at 8, 36.3 at 1024, 135 at 4096) *(field, E14)*, and the saving with it (13.5 µs at 512)
  *(field, E12)*. At a new token or expert count, time the sort node alone first.

### 2. Fold the routing sort into stage 1

- Every stage-1 workgroup (one per 16-row expert block × 256-column gate/up block) rebuilds the whole padded sort of
  the M × 9 routed items from `topk_ids` in LDS: expert histogram, wave scan of per-expert block counts, rank of each
  item of its own block's expert. No grid barrier, no communication between workgroups.
- n-block 0 of each expert block publishes its sorted token ids, weights and expert id for stage 2; the whole grid
  zeroes the output in stripes (stage 2 adds into it with atomics).
- Stage 1 quantizes its 16 gathered rows to MXFP4 inline: amax over 8 bf16, a DPP quad max, E8M0 round-up,
  `cvt_scalef32_pk_fp4_bf16` into the swizzled LDS A tile.

Fold off (3 nodes) against on, and against aiter; L2 flushed per call *(field, E15)*:

| tokens | 3 nodes (µs) | folded (µs) | 3 nodes / folded | aiter / 3 nodes | aiter / folded |
|---|---|---|---|---|---|
| 2 | 27.79 | 24.03 | 1.151 | 1.066 | 1.227 |
| 8 | 38.48 | 34.82 | 1.107 | 1.028 | 1.138 |
| 16 | 52.84 | 49.19 | 1.076 | no difference | 1.083 |
| 32 | 82.55 | 77.49 | 1.063 | 0.969 | 1.030 |
| 64 | 102.67 | 97.10 | 1.056 | 1.049 | 1.107 |
| 128 | 111.51 | 105.85 | 1.058 | within the run-to-run spread | 1.079 |
| 256 | 133.33 | 125.09 | 1.064 | within the run-to-run spread | 1.042 |

- The fold lost nowhere in 2–256 tokens although every workgroup redoes a sort of 9M items *(field, E15)*.
- The 32- and 256-token gains over aiter are small enough to differ by GPU (another check: no difference at 32,
  1.081 at 256 *(field, E16)*); time them at your shape. A second check read 1.129 at 8 and 1.124 at 64
  *(field, E19)*.
- Without the fold the GEMMs are not clearly ahead of aiter: at 16–32 tokens the fold is the margin. The margin also
  moves with aiter's kernel choice per token count: re-time the baseline at your count.

## How to write it

The head runs at the top of the stage-1 kernel, before and just after the bound check:

| Step | What |
|---|---|
| a | zero `out` as int32 words striped over the whole grid, surplus workgroups included |
| b | load the workgroup's `topk_ids` items and their routing weights into registers; padding items read −1 |
| c | zero a 272-word LDS histogram while those loads fly, then one LDS atomic add per item |
| d | per expert `ceil(count / 16)` blocks; an inclusive DPP scan per wave, the four wave totals through LDS, an exclusive block offset per expert; expert 256 (the 257th) is placed last |
| e | the thread whose expert owns this m-block writes the expert id and the block's index within the expert to LDS |
| f | rank this expert's items in item order (a DPP scan of `item == expert`), keep ranks [lo, lo + 16) as the block's rows: token ids, `(slot << 24) \| token` ids and routing weights |
| g | n-block 0 publishes the block's sorted ids, weights and expert id; block 0 also `num_valid_ids` |

Code in `../cases/fused_moe_shuffled_16x16_few_tokens.md`: steps a–c §1, the wave scan §2, step d §3, step f §4,
the grid bound §5, inline quantization §6, stage 2's accumulation §7. FlyDSL: `../flydsl/moe.md` § few_tokens How to
write it.

- After step d a workgroup at or past `bound = total_m_blocks × 2` n-blocks exits; at 32 tokens the tile id is
  remapped per XCD only after that test (`grouped_sorted_tokens.md` §2).
- Issue the first two weight prologue stages as soon as step e has the expert id, so the head runs under the weight
  stream (effect not measured).
- The token count is a compile-time constant: the sort loops unroll to ⌈9M / 256⌉ passes, and the grid is the upper
  bound on 16-row blocks × 2 n-blocks (144–554 workgroups at 8–64 tokens).
- Stage 1 asserts tile-M 16 with inline quantization for the fold.

## When it applies

- Calls of tens of µs where the sort is a node of its own: 8–64 tokens here, 34.4–95.7 µs folded *(field, E1)*.
- The sort fits one 256-thread workgroup (9M items) and up to 256 + 1 experts as written.
- Tile-M 16, inline activation quantization, one compile per token count (a fixed list of counts).
- Bounded, not bitwise, accuracy: stage 2 adds into `out` with bf16x2 atomics (§3, `grouped_sorted_tokens.md` §6).

## Counter-signals

- **1 and 2 tokens.** The same-shape kernel built for every token count, with no sort, one set of workgroups per
  route and a fixed-order stage 2, read 2.437 and 1.958 over aiter at 1 and 2 tokens; as built it loses from 4
  tokens on (more launches, and a weight repack per call at 4 and 16) *(field, E6)*, a loss of that build, not of the per-route structure (S7).
  Per-route costs weight traffic: m · k / (E · (1 − (1 − k/E)^m)) times the sorted structure's under uniform
  routing, 1.13 at 8 and 1.65 at 32 tokens here (estimated). A two-launch per-route path at 4–16 tokens is not measured: time it.
- **4 tokens, and 128 or more.** With only its token list extended the folded kernel read 0.955 over aiter at 4
  tokens and 1.081 at 256 *(field, E16)* (1.042 in §2's check *(field, E15)*); time both at your shape. Above 512
  tokens measure the fold against a sort node. The source's unfolded path calls aiter's C++ MXFP4 sort, which a
  kernel standing without aiter cannot call (S2).
- **A sort node that is already one small kernel.** On an fp8 × MXFP4 MoE (896 experts, top-16, dim 3584, inter
  384) with a one-kernel prelude, folding it into stage 1 (live rows only, stage 2 at 16 routes per block) gained
  1.198 at 4 tokens down to 3.8% at 32 *(field, E17)*; the gain shrinks as the call grows. That fold stops at 32
  tokens (one bit per token in its LDS route mask).
- **A wide stage 1** (fold forced on above the built inter ≤ 512) shrinks the fold's gain (1.095 at inter 384, no
  difference at 1536; at 3072 with 112 experts 1.020–1.071 or no difference) but did not make it a loss
  *(field, E17)*.
- **A separate counting sort** is untested; aiter's FlyDSL one (`aiter/ops/flydsl/moe_sorting.py`) replaces
  `moe_sorting_fwd`, not `aiter.mxfp4_moe_sort` (S2).
- **What aiter runs there:** its inline-quantizing `f16in` stage 1 at 4–128 tokens, pre-quantized at 1 and 2 (S6).
- **Output that must be bitwise reproducible.** The atomic stage 2 changed 19,000–22,000 of 49,152 output elements
  across 8 calls at 8 tokens; a fixed-order stage 2 (the per-route kernel above) was bit-identical at 1–16 tokens *(field, E6)*. Use one there
  (`grouped_sorted_tokens.md` §6, `../gemm/correctness.md` §8) and price it at your token count.

## How to confirm it took effect

- A kernel trace of one call shows two kernels and no `mxfp4_moe_sort` or `moe_sorting` kernel.
- The call ran the folded kernel, not a fallback (`../pitfalls/measured_a_different_build.md` § How to detect).

### 3. Equivalence under atomics

The atomic stage 2 makes the output differ run to run; the bar is a whole-output SQNR bound (10 dB; 13 dB when these runs
were made), not bit equality.

- When both kernels use atomics, call a port equivalent when its cross-SQNR against the reference lies within its own
  run-to-run SQNR: 46.0–49.1 dB against aiter, inside its own 46.1–50.1 dB *(field, E18)*.
- Where either side is deterministic its run-to-run SQNR is infinite: compare the cross-SQNR with the atomic side's
  run-to-run SQNR, or with the bar (an inter-512 kernel read 18.4 dB against aiter at 4096 tokens, the least
  margin measured) *(field, E18)*.
- Check bit equality of two runs of each kernel at your shape first: whether a kernel uses atomics changes with token
  count.

## Cost and risk

- **Repeated work.** Every stage-1 workgroup runs the head through step d. Here that is cheap (a second head added
  0.20–0.23 µs) *(field, E19)*; on the 896-expert fold a second sort chain cost up to 2.2% *(field, E20)*. The cost
  grows with experts and routed items: at more of either, run the head twice in a copy of stage 1 and time both.
- **LDS:** (352 + 256 · ⌈9M / 256⌉) words of sort scratch; only the 352-word part is read, the item cache can be
  dropped.
- **Idle HBM during the head** until step e names the expert; the early weight issue is the mitigation.
- **Output bits differ run to run** (§3).
- **Compiles:** one stage-1 compile per token count; stage 2 once.

## Unverified records

- On the 896-expert fold, quantizing every row of the block (not only the live rows) lost 0.2–2.3% against the
  prelude kernel *(field, E8)*; 15–27% of the live-row fold's gain at 8–16 tokens came from stage 2 at 16 rows per block
  *(field, E11)*.
- A barrier-free per-wave sort (ballot, DPP prefix) in that fold did not gain *(field, E9)*.
- Port against its source 48.5–51.5 dB SQNR at 8–64 tokens *(field, E7)*.

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, per-kernel CUDA-graph timer (Kineto); one run per arm, aiter re-timed in each arm] the source with the fold off at these counts (three nodes) against the fold on: 8 tokens 39.086 vs 34.376 µs, 16 53.201 vs 49.683, 32 84.284 vs 79.193, 64 102.04 vs 95.673; aiter / candidate 1.007 vs 1.146, 1.015 vs 1.088, 1.058 vs 1.132, 1.043 vs 1.099 (257 experts, inter 256, top-9, the bench's input sets)
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] aiter / candidate pooled over the GPUs' runs, times on the first GPU: the kernel of the same shape built for every token count (no sort at 1–2 tokens, one set of workgroups per route, fixed-order stage 2; weights repacked on every call at 4 and 16 tokens) 2.437 at 1 token (10.86 against 26.39 µs), 1.958 at 2 (15.00 against 29.41), 0.106 at 4 (243.2 against 25.75), 0.922 at 8, 0.184 at 16 (290.7 against 53.39); the folded kernel 1.131 at 8, 1.096 at 16; bf16 output elements differing bitwise over 8 calls on the same inputs: that kernel 0 at 1, 2, 4, 8, 16 tokens, the folded kernel (atomic stage 2) 19,150–22,346 of 49,152 at 8 tokens and 36,680–38,321 of 98,304 at 16 (MXFP4 fused MoE, 257 experts, top-9, model dim 6144, inter 256) check: checks/moe__few_tokens__05_counter_signals/check_2.py
- E7 [2026-10, gfx950, FlyDSL 0.3.2, N=3, three of the bench's input sets per token count, SQNR of the bf16 outputs] port vs aiter 45.88–49.89 dB, source vs aiter 45.85–51.88, port vs source 48.49–51.53, port run 2 vs run 1 48.35–51.87 at 8, 16, 32, 64 tokens
- E8 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, the run's bench harness (warmup 3, 20 iterations), arms back to back in one session; prelude time from Kineto] separate prelude 3.9 / 4.7 / 4.7 / 5.1 / 5.4 µs at 8 / 12 / 16 / 24 / 32 tokens; folded with every row of the block quantized: 54.37 / 72.75 / 87.59 / 116.84 / 141.47 against 53.40 / 72.03 / 87.39 / 115.39 / 138.34 µs; folded with only rows 0–15 loaded and quantized into LDS (plus a swizzle at 8 tokens and one weight tile in flight at 12): 51.29 / 71.14 / 87.70 against 53.46 / 72.72 / 88.07 µs at 8 / 12 / 16 tokens; all 32 rows quantized into LDS read 58.62 / 84.02 / 93.88 against 51.82 / 72.08 / 89.46 µs (Kineto); the kept fold +1.07% of the score in a paired ablation (fp8-activation × MXFP4 SiTUv2 fused MoE, 896 experts, top-16, inter 384, model dim 3584)
- E9 [2026-10, gfx950, FlyDSL 0.3.2, N=1–2, the run's bench harness (warmup 3, 20 iterations), one session] the sort chain (mask clear to placement barrier) run twice per stage-1 workgroup: +0.64 / +0.94 / +0.39 / +1.60 / +1.09 µs over 49.86 / 67.78 / 83.09 / 109.90 / 135.88 µs at 8 / 12 / 16 / 24 / 32 tokens; a per-wave sort with ballot, DPP prefix and no barrier on the load path: 50.15 / 67.67 / 83.38 / 110.92 / 136.38 µs, the same in a second bench (same kernel as E8)
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=9, CUDA-graph replay of 20 back-to-back calls without a flush, arms alternated, ratios paired per round; per-kernel times from Kineto] the fold (stage 1 rebuilds the sort and quantizes only the live rows; stage 2 at 16 rows per block) against the same kernel's 4.64–5.00 µs prelude kernel with the unfolded stage 1: 10.2% / 8.3% / 6.6% / 5.0% / 4.9% less at 8 / 12 / 16 / 24 / 32 tokens; stage 2 1.28 / 1.48 / 0.98 µs of the 5.10 / 5.42 / 6.54 µs difference at 8 / 12 / 16 tokens (fp8-activation × MXFP4 SiTUv2 fused MoE, gate and up rows interleaved, 896 experts, top-16, model dim 3584, inter 384, the kernel built for 8–32 tokens)
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] aiter's MXFP4 sort node launched in front of the folded kernel (results unused) over the folded kernel alone, pooled over the GPUs' runs: 1.109 at 8 tokens, 1.083 at 16, 1.063 at 32, 1.067 at 64; times on the first GPU 39.21 against 35.41 µs at 8, 53.01 / 49.20 at 16, 82.74 / 77.77 at 32, 103.69 / 97.12 at 64; node cost, paired difference 3.81 / 4.18 / 5.03 / 6.55 µs; saving of the fold (fold-off build, three nodes, minus folded, paired) 3.52 / 3.66 / 3.53 / 4.96 / 5.34 / 5.66 / 8.73 / 13.48 µs at 4 / 8 / 16 / 32 / 64 / 128 / 256 / 512 tokens; control 1.000 (MXFP4 fused MoE, 257 experts, top-9, model dim 6144, inter 256) check: checks/moe__few_tokens__01_1_count_the_graph_nodes/check_1.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] the kernel's fold-off build (aiter's MXFP4 sort node, stage 1 built unfolded, the same stage 2: three nodes) over its fold-on build (two nodes), pooled over the GPUs' runs: 1.129 at 4 tokens, 1.105 at 8, 1.072 at 16, 1.062 at 32, 1.054 at 64, 1.053 at 128, 1.068 at 256, 1.070 at 512; times on the first GPU 30.84 / 27.33 µs at 4, 38.42 / 34.73 at 8, 52.72 / 49.20 at 16, 82.39 / 77.41 at 32, 102.18 / 96.83 at 64, 113.00 / 107.33 at 128, 135.07 / 126.30 at 256, 205.44 / 191.96 at 512; outputs 46–50 dB SNR against aiter; control 1.000 (MXFP4 fused MoE, 257 experts, top-9, model dim 6144, inter 256) check: checks/moe__few_tokens__01_1_count_the_graph_nodes/check_3.py
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, per-kernel CUDA-graph timer through a rocprofiler-sdk tracer, run again on a second GPU] a graph node filling one int32 4.24 µs (4.19–4.28), two such nodes in one call 8.11 µs; aiter's MXFP4 sort node (16-row blocks, zeroes the bf16 output) alone 4.32 µs at 1 token, 4.35 at 8, 4.55 at 16, 6.54 at 64, 11.0 at 256, 36.3 at 1024, 135 at 4096 (257 experts, top-9, model dim 6144), and 4.61 / 9.65 / 16.7 µs at 8 / 88 / 320 tokens (513 experts, top-11, model dim 4096); control 1.000 check: checks/moe__few_tokens__01_1_count_the_graph_nodes/check_2.py
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] ratios pooled over the GPUs' runs, times on the first GPU; fold-off build (aiter's sort node, unfolded stage 1, the same stage 2) over the folded kernel: 1.151 at 2 tokens (27.79 against 24.03 µs), 1.107 at 8 (38.48 / 34.82), 1.076 at 16 (52.84 / 49.19), 1.063 at 32 (82.55 / 77.49), 1.056 at 64 (102.67 / 97.10), 1.058 at 128 (111.51 / 105.85), 1.064 at 256 (133.33 / 125.09); aiter's fused MoE over the folded kernel 1.227, 1.138, 1.083, 1.030, 1.107, 1.079, 1.042; aiter over the fold-off build 1.066, 1.028, 1.007 (tie), 0.969, 1.049, and at 128 and 256 tokens the two GPUs disagreed; control 1.000; outputs 37.6–50.7 dB SNR against aiter (MXFP4 fused MoE, 257 experts, top-9, model dim 6144, inter 256) check: checks/moe__few_tokens__02_2_fold_the_routing_sort_into_stage_1/check_1.py
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] aiter's sort node + two stages over the folded kernel (its list of token counts extended to 4, 128 and 256), pooled over the GPUs' runs: 0.955 at 4 tokens (25.90 against 27.13 µs on the first GPU), 1.134 at 8, 1.019 at 32 (tie), 1.107 at 64, 1.082 at 128, 1.081 at 256; control 1.000; outputs ≥ 46 dB SNR against aiter (MXFP4 fused MoE, 257 experts, top-9, model dim 6144, inter 256) check: checks/moe__few_tokens__05_counter_signals/check_3.py
- E17 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] prelude kernel (sort, token quantization, scale scatter, zeroing) + unfolded stage 1 + stage 2 at 32 rows per block, over the fold (sort and live-row quantization in stage 1, stage 2 at 16 routes per block), pooled over the GPUs' runs: inter 384, 896 experts, top-16: 1.198 at 4 tokens (34.02 against 28.38 µs on the first GPU), 1.095 at 8, 1.069 at 16, 1.038 at 32; fold forced on at 8 tokens: inter 768 1.055, inter 1536 1.016 (tie); inter 3072, 112 experts, top-16: 1.022 at 8 tokens, 1.020 at 32; top-2: 1.071 at 8, 0.995 at 32 (tie); control 1.000; arms held to each other, 43.7–44.1 dB SNR at top-16, bit-equal at top-2 (fp8-activation × MXFP4 fused MoE, gate and up rows interleaved, model dim 3584) check: checks/moe__few_tokens__05_counter_signals/check_1.py
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, whole-output SQNR of the bf16 outputs on 3 seeded input sets per place, 3 processes, run again on a second GPU] folded port against aiter 46.0–49.1 dB, port run 2 against run 1 46.1–50.1 dB, aiter run 2 against run 1 46.0–48.8 dB at 8–64 tokens, aiter 46–52 dB at 1–512 tokens; two runs of the port never bit-equal; the kernel of the same shape built for every token count bit-equal run to run at 1, 2, 8, 64, 512, 4096 tokens, 27.7–37.9 dB against aiter; aiter bit-equal at 4096 tokens; an inter-512 kernel of the same shape 48.4–51.5 dB against aiter and 48.6–51.9 run to run at 512 tokens, 18.4 dB against aiter and bit-equal at 4096 (MXFP4 fused MoE, 257 experts, top-9, model dim 6144, inter 256 unless stated) check: checks/moe__few_tokens__07_3_equivalence_under_atomics/check_1.py
- E19 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] the folded kernel with its sort head (histogram clear, LDS atomics, step-d scan) run twice per stage-1 workgroup over once, pooled over the GPUs' runs: 1.007 at 8 tokens (144 workgroups), 1.004 at 16 (288), 1.003 at 32 (518), 1.002 at 64 (554), all ties, +0.225 / 0.211 / 0.214 / 0.202 µs; aiter's fused MoE over the folded kernel 1.129 at 8 tokens, 1.124 at 64; control 1.000 (MXFP4 fused MoE, 257 experts, top-9, model dim 6144, inter 256) check: checks/moe__few_tokens__08_cost_and_risk/check_1.py
- E20 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] the fold's sort chain (mask clear to placement barrier) called twice per stage-1 workgroup over once, pooled over the GPUs' runs: 1.013 at 8 tokens (tie), 1.021 at 12, 1.007 at 16 (tie), 1.020 at 24 (tie), 1.022 at 32; added 0.55 / 1.42 / 0.53 / 2.01 / 2.97 µs over 48.92 / 69.20 / 83.94 / 110.08 / 139.49 µs on the first GPU; control 1.000 (fp8-activation × MXFP4 fused MoE, gate and up rows interleaved, 896 experts, top-16, model dim 3584, inter 384) check: checks/moe__few_tokens__08_cost_and_risk/check_2.py
- S2 the implementation the kernel was ported from (no public copy) folds only at M in {6, 12, …, 42} and otherwise calls aiter's `_fused_moe_impl`, whose sort is `aiter.mxfp4_moe_sort` (`aiter/fused_moe.py:161` of the baseline); the baseline's `aiter/ops/flydsl/moe_sorting.py:4-8` is a drop-in for `moe_sorting_fwd`, with the same signature
- S6 aiter/configs/model_configs/glm5_fp4_tuned_fmoe.csv:52 tokens 4–128 at model_dim 6144, inter_dim 256, 257 experts: `flydsl_mxmoe_g1_a4w4_16x256x256_f16in_nt` (rows 52–57); tokens 1 and 2: `flydsl_moe1_afp4_wfp4_bf16_…_fp4` (rows 50–51)
- S7 the kernel of the same shape built for every token count (no public copy) takes its path with one set of workgroups per route below 32 tokens and groups the routes by expert from 32; that path is two launches at 1 and 2 tokens (stage 1; stage 2 with the route sum), three at 4 (an activation and quantization launch between them), four at 8 and 16 (stage 2 and the route sum apart), and two more at 4 and 16, which repack `w1` and `w2`

## Related

`grouped_sorted_tokens.md` (how MoE expert GEMMs map work; cache policy; stage 2) ·
`../flydsl/kernels/flydsl_kernel_library.md` ·
[fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md) · `INDEX.md`
