---
title: "MXFP4 fused MoE at 8–64 tokens per call: count the graph nodes, fold the routing sort into stage 1"
kind: technique
lever: moe_few_tokens
ops: [moe, fused_moe]
dtypes: [mxfp4]
regimes: ["tokens 8-64", small-m, launch-bound]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (graph timer with the cache flushed, every check run again on a second GPU); When it applies and Unverified records rest on field records, each with its N under Evidence
sources:
  - ROCm/aiter@dbd8bf5:aiter/fused_moe.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/moe_sorting.py
  - ROCm/aiter@dbd8bf5:aiter/configs/model_configs/glm5_fp4_tuned_fmoe.csv
  - cases/fused_moe_interleave_swiglu.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_shuffled_16x16_few_tokens.md
  - cases/mxfp4_moe_gluon_dim6144.md
---

# MXFP4 fused MoE at 8–64 tokens: one graph node less

The kernel this page reads from is a FlyDSL fused MoE with MXFP4 weights in aiter's 16×16 preshuffle and MXFP4
activations (E8M0 scale per 32), 257 experts, top-9, model dim 6144, inter dim 256, SiLU with a separate gate, built
for 8, 16, 32 and 64 tokens: two GEMM kernels, one launch each. Its code excerpts are in
`../cases/fused_moe_shuffled_16x16_few_tokens.md`.
"Tokens" (M in formulas) is the number of tokens in the call. What it measured, and what the
kernel of the same shape does at 1–2 tokens: [fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md).
aiter's MoE kernels, their names and knobs: `../flydsl/kernels/flydsl_kernel_library.md` (MoE).

## What it does

A MoE call of 8–64 tokens (as a decode step makes) lasts a few tens of µs, and every launch in it costs a fixed
amount under graph replay. The
kernel drops the routing-sort launch: every stage-1 workgroup rebuilds, in LDS, the part of the sort it needs, and
the zeroing of the output moves into the same launch. Two graph nodes instead of three.

### 1. Count the graph nodes

- The kernel was ported from an implementation with no public copy, written for serving GLM-5.2's MXFP4 MoE as a
  wrapper around aiter's fused MoE: "the source" on this page.
  The unfolded source runs three nodes at these sizes: aiter's MXFP4 routing sort (per expert, padded to 16-row
  blocks; it also zeroes the output buffer), stage 1 (gate/up GEMM, activation, quantization of the intermediate)
  and stage 2 (down GEMM, weighted accumulation into the output) (S2; read from the source, not
  from a trace).
- The kernel with its fold switched off (aiter's MXFP4 sort node, stage 1 built unfolded, the same stage 2: three
  nodes) took 38.4, 52.7, 82.4 and 102.2 µs at 8, 16, 32 and 64 tokens, and with the fold on (two nodes) 34.7, 49.2,
  77.4 and 96.8 µs. The two-node build was faster at every count measured, 4–512 tokens: three-node over two-node
  time 1.129 at 4 tokens, 1.105 at 8, 1.072 at 16, 1.062 at 32, 1.054 at 64, 1.053 at 128, 1.068 at 256 and 1.070
  at 512 *(field, E13)*. The fold redoes the sort of the 9M routed items in every stage-1 workgroup; above 512 tokens
  measure both structures before relying on it.
- On the per-kernel CUDA-graph timer (`../gemm/measurement.md` §1) a node that does almost no work still reads about
  4 µs, and node costs add: a node filling one int32 read 4.24 µs, two such nodes in one call 8.11 µs, aiter's MXFP4
  sort node at 1 token 4.32 µs *(field, E14)*. Count nodes × ~4.2 µs as the fixed cost of a call before estimating
  what removing one saves; more on the floor: `../gemm/small_m.md` §1.
- Removing the sort node saved 3.5–5.3 µs per call at 4–64 tokens (3.52 µs at 4, 3.66 at 8, 3.53 at 16, 4.96 at
  32, 5.34 at 64); the node itself, timed as aiter's sort launched in front of the folded kernel, cost 3.8–6.5 µs
  at 8–64 tokens, the call with it 1.109, 1.083, 1.063 and 1.067 times as long at 8, 16, 32 and 64 *(field, E12)*.
  The node is the ~4 µs floor plus its work, and its work (the sort and the zeroing of the M × 6144 output) grows
  with tokens: alone it read 4.35 µs at 8 tokens, 4.55 at 16, 6.54 at 64, 11.0 at 256, 36.3 at 1024 and 135 at
  4096, and at 513 experts, top-11, model dim 4096 4.61, 9.65 and 16.7 µs at 8, 88 and 320 tokens *(field, E14)*.
  The fold's saving grows with it: 5.66 µs at 128 tokens, 8.73 at 256, 13.5 at 512 *(field, E12)*. At a new token
  or expert count, time the sort node alone on the graph timer before estimating the saving.

### 2. Fold the routing sort into stage 1

Two nodes instead of three:

- Every stage-1 workgroup (one per 16-row expert block × 256-column gate/up block) rebuilds the whole padded sort of
  the M × 9 routed items from `topk_ids` in LDS: a histogram of the experts, a wave scan of the per-expert block
  counts, the rank of each item of its own block's expert. The work is repeated in every workgroup and needs no grid
  barrier and no communication between workgroups.
- The workgroup with n-block 0 of each expert block publishes that block's sorted token ids, routing weights and
  expert id for stage 2 (block 0 also the valid count), and the whole grid zeroes the output in stripes, since
  stage 2 adds into it with atomics.
- Stage 1 quantizes its 16 gathered hidden rows to MXFP4 inline instead of reading a pre-quantized copy: amax over
  8 bf16 values, a DPP quad max, E8M0 round-up, `cvt_scalef32_pk_fp4_bf16` into the swizzled LDS A tile.

Measured on the kernel with its fold off (aiter's sort node, unfolded stage 1, the same stage 2: three nodes) and
on (two nodes), same inputs, against aiter's fused MoE; time ratios of paired rounds, L2 flushed per call
*(field, E15)*:

| tokens | 3 nodes (µs) | folded (µs) | 3 nodes / folded | aiter / 3 nodes | aiter / folded |
|---|---|---|---|---|---|
| 2 | 27.79 | 24.03 | 1.151 | 1.066 | 1.227 |
| 8 | 38.48 | 34.82 | 1.107 | 1.028 | 1.138 |
| 16 | 52.84 | 49.19 | 1.076 | no difference | 1.083 |
| 32 | 82.55 | 77.49 | 1.063 | 0.969 | 1.030 |
| 64 | 102.67 | 97.10 | 1.056 | 1.049 | 1.107 |
| 128 | 111.51 | 105.85 | 1.058 | within the run-to-run spread | 1.079 |
| 256 | 133.33 | 125.09 | 1.064 | within the run-to-run spread | 1.042 |

- The fold saved 3.6–8.2 µs and lost nowhere in 2–256 tokens, although every workgroup redoes a sort of 9M items
  (18–2304) *(field, E15)*.
- The folded kernel over aiter: 1.227 at 2 tokens, 1.138 at 8, 1.083 at 16, 1.107 at 64 and 1.079 at 128; at 32
  tokens 1.030 and at 256 1.042, gains small enough to differ by GPU, to be timed at the reader's own shape before
  they are relied on *(field, E15)*. On a second check 1.129 at 8 tokens and 1.124 at 64 *(field, E19)*.
- Without the fold the same GEMMs are not clearly ahead of aiter: 2.8% faster at 8 tokens, no difference at 16,
  3.1% slower at 32, 4.9% faster at 64 *(field, E15)*, each a gap small enough to differ by GPU. At 16–32 tokens the
  fold, not the GEMMs, is the kernel's margin over aiter; the margin also moves with aiter's own choice of kernel
  per token count, so re-time the baseline at your token count before counting on it.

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

Steps a–c are in `../cases/fused_moe_shuffled_16x16_few_tokens.md` §1.

The scan of steps d and f, an inclusive add-scan over the lanes of a wave, is in
`../cases/fused_moe_shuffled_16x16_few_tokens.md` §2.

Step d, in which thread t holds expert t's count, is in `../cases/fused_moe_shuffled_16x16_few_tokens.md` §3.

Step f, in which the wave totals go through LDS as in step d, is in
`../cases/fused_moe_shuffled_16x16_few_tokens.md` §4.

- After step d the device computes `bound = total_m_blocks × 2` n-blocks, `total_m_blocks` being the kernel's name
  for the last value that step returns, the call's total of blocks; a workgroup at or past it exits, and at 32
  tokens the tile id is remapped per XCD only after that test
  (`grouped_sorted_tokens.md` §2).
- The first two weight and weight-scale prologue stages are issued as soon as step e has the expert id, before the
  LDS-only steps f and g, so the head runs under the weight stream. Its effect is not
  measured here.
- The token count is a compile-time constant: the sort loops unroll to ⌈9M / 256⌉ passes of 256
  threads (1–3 here), and the grid is the upper bound on 16-row blocks times 2 n-blocks:
  144, 288, 518 and 554 workgroups at 8, 16, 32 and 64 tokens.
- Stage 1 asserts tile-M 16 with inline quantization for the fold.

The grid's upper bound is in `../cases/fused_moe_shuffled_16x16_few_tokens.md` §5.

The inline quantization is in `../cases/fused_moe_shuffled_16x16_few_tokens.md` §6.

In FlyDSL: `../flydsl/moe.md` § few_tokens How to write it.

## When it applies

- Token counts where a call lasts tens of µs and the sort is a node of its own: 8–64 tokens here, 34.4–95.7
  µs folded, on the source *(field, E1)*.
- The sort fits one 256-thread workgroup: 9M items (72–576 here); one thread per expert in the scan, with expert
  256 counted apart, so up to 256 + 1 experts as written.
- Tile-M 16 and inline activation quantization in stage 1. One compile per token count, which suits a caller with a
  fixed list of token counts; a server calling arbitrary token counts would compile per count.
- An accuracy requirement that is bounded, not bitwise: stage 2 adds the weighted rows into `out` with bf16x2
  atomics, and the output is judged by an SQNR bound (§3). A caller that also compares two runs element by element
  within a tolerance asks for more than that bound (`grouped_sorted_tokens.md` §6).

Stage 2's accumulation into `out` is in `../cases/fused_moe_shuffled_16x16_few_tokens.md` §7.

## Counter-signals

- **1 and 2 tokens.** The folded kernel is built for 8–64 tokens. The kernel of the same shape built for every
  token count runs, at 1 and 2 tokens, two launches with no sort, one set of workgroups per route, and stage 2 in a
  fixed order: 10.86 and 15.00 µs against aiter's 26.39 and 29.41 µs, 2.437 and 1.958 over aiter *(field, E6)*.
  From 4 tokens on that kernel is slower than aiter: 0.922 at 8 tokens, and 0.106 and 0.184 at 4 and 16, where as
  built it repacks its weights on every call (243 and 291 µs), while the folded kernel reads 1.131 and 1.096 over
  aiter at 8 and 16 *(field, E6)*. Those losses are of that build, not of the per-route structure: it keeps one set
  of workgroups per route up to 16 tokens, but in three launches at 4 tokens and four at 8 and 16, beside the
  repack (S7). What the structure itself costs is weight traffic: a set of workgroups per route issues an expert's
  weight loads once per route, a sorted structure once per touched expert while an expert's routes fit one block, a
  ratio of m · k / (E · (1 − (1 − k/E)^m)) for E experts, top-k and uniform distinct routing: 1.02 at 2 tokens, 1.05
  at 4, 1.13 at 8, 1.29 at 16 and 1.65 at 32 with 257 experts and top-9 (estimated). Against that it saves the sort,
  a node of its own or the head of a fold (§1, § Cost and risk). A two-launch per-route path at 4–16 tokens is not
  measured here: time one against the folded kernel at your shape before ruling either out.
- **4 tokens, and 128 or more.** The folded kernel builds and is correct (SNR ≥ 46 dB against aiter) at 4, 128 and
  256 tokens with only its list of token counts extended. Against aiter's sort node + two stages it read 0.955 at 4
  tokens (27.13 against 25.90 µs), 1.134 at 8, no difference at 32, 1.107 at 64, 1.082 at 128 and 1.081 at 256
  *(field, E16)*. The loss at 4 tokens is small (4.5%) and can differ by GPU: time it at your own shape; there the
  fold still beats its own unfolded build (1.129, §1), and the difference is aiter's 4-token kernel. The replicated
  sort did not turn the fold into a loss up to 256 tokens (9M = 2304 items in every workgroup), nor against the
  unfolded build up to 512 (§1); above that, measure the fold against a sort node. The source's unfolded path calls
  aiter's C++ MXFP4 sort, which a kernel that stands without aiter cannot call (S2).
- **A sort node that is already one small kernel.** On an fp8 × MXFP4 MoE (896 experts, top-16, model dim 3584,
  inter 384) whose sort, token quantization, scale scatter and output zeroing run as one prelude kernel, folding them
  into stage 1, with stage 1 loading and quantizing only its block's live rows and stage 2 then at 16 routes per
  block, beat the prelude kernel + unfolded stage 1 (stage 2 at 32 rows per block): 1.198 at 4 tokens (28.38
  against 34.02 µs), 1.095 at 8, 1.069 at 16 *(field, E17)*. At 32 tokens the gain is 3.8%, small enough to differ
  by GPU: time it at your shape. The gain shrinks as the call grows, since the saved launch is a fixed cost. This
  kernel's fold stops at 32 tokens (one bit per token in its LDS route mask).
- **A wide stage 1.** On the same fp8 × MXFP4 kernel with its fold forced on at wider inter dims (as built it folds
  only at inter ≤ 512; above, stage 1 runs 32 × 128 tiles, so 2 × inter / 128 n-blocks per row, 48 at inter 3072),
  the fold did not lose at any place measured *(field, E17)*: inter 768 (896 experts, top-16, 8 tokens) 1.055,
  inter 1536 no difference; at inter 3072 with 112 experts, 1.071 at 8 tokens with top-2 and no difference at 32,
  and with top-16 1.022 at 8 and 1.020 at 32 tokens, gains small enough to differ by GPU. The gain falls as stage 1
  widens (1.095 at inter 384, 8 tokens): a wide stage 1 shrinks what the fold saves; it did not make it a loss.
- **A separate counting sort.** A counting-sort kernel in place of the MXFP4 sort node is untested; aiter's FlyDSL one
  (`aiter/ops/flydsl/moe_sorting.py`) is a drop-in for `moe_sorting_fwd`, not for `aiter.mxfp4_moe_sort` (S2).
- **What aiter runs there.** The baseline aiter's table picks its inline-quantizing `f16in` stage 1 for 4–128
  tokens of this shape and a pre-quantized-activation stage 1 at 1 and 2 (S6).
- **Output that must be bitwise reproducible.** The atomic stage 2 adds a token's 9 rows in arrival order: over 8
  calls on the same inputs, 19,000–22,000 of the 49,152 bf16 output elements differed at 8 tokens and
  37,000–38,000 of 98,304 at 16 *(field, E6)*. A fixed-order stage 2, as the kernel of the same shape built for
  every token count runs it (one wave per route and an LDS sum in route order at 1–2 tokens), gave bit-identical
  output at 1, 2, 4, 8 and 16 tokens *(field, E6)*. Use one there (`grouped_sorted_tokens.md` §6,
  `../gemm/correctness.md` §8); that kernel is slower than the atomic fold from 4 tokens on (above), so price the
  fixed-order sum at your token count.

## How to confirm it took effect

- A kernel trace of one call shows two kernels, the GEMM with the fold and the GEMM with the atomics, and no
  `mxfp4_moe_sort` or `moe_sorting` kernel.
- The call ran the folded kernel and not a fallback path
  (`../pitfalls/measured_a_different_build.md` § How to detect).

### 3. Equivalence under atomics

Stage 2's atomic accumulation adds a token's routes in arrival order, so the output differs run to run (the
accuracy bar is a whole-output SQNR bound of 13 dB, not bit equality). Two runs of the same atomic kernel agree to
46–52 dB SQNR on this shape: the folded port 46.1–50.1 dB at 8–64 tokens, aiter 46.0–48.8 dB at 8–64 and 46–52 dB
at 1–512 tokens, on 3 input sets per token count *(field, E18)*.

- When both kernels use atomics, call a port numerically equivalent to its reference when their cross-SQNR lies
  within the port's own run-to-run SQNR. The folded port against aiter read 46.0–49.1 dB at 8–64 tokens, inside its
  own 46.1–50.1 dB: it is equivalent to aiter *(field, E18)*.
- The criterion does not apply where either side is deterministic: its run-to-run SQNR is infinite. The kernel of
  this shape built for every token count is bit-identical run to run at 1–4096 tokens, and aiter itself at 4096
  tokens (inter 256 and 512). That kernel read 27.7–37.9 dB against aiter, below the atomic port's 46–49 dB yet
  above the bar; an inter-512 kernel of the same shape read 18.4 dB against aiter at 4096 tokens, the least margin
  measured *(field, E18)*. For such a pair, compare the cross-SQNR with the atomic side's run-to-run SQNR, or with
  the 13 dB bar.
- Check bit equality of two runs of each kernel at your shape first: whether a kernel uses atomics changes with
  token count.

## Cost and risk

- **Repeated work.** Every stage-1 workgroup, those past the device bound included, loads the items, builds the
  histogram and runs step d's scan: 144–554 workgroups at 8–64 tokens; steps e–g run only in the workgroups below
  the device bound. On this kernel the head is cheap: running it a second time in every workgroup added 0.20–0.23
  µs at 8–64 tokens, no difference in the call *(field, E19)*. On the 896-expert, top-16 fold of Counter-signals
  (128–512 routed items per call) a second sort chain added 0.53–2.97 µs: no difference at 8, 16 and 24 tokens
  (0.55, 0.53, 2.01 µs), the call 2.1% longer at 12 and 2.2% at 32 tokens (1.42, 2.97 µs), gaps small enough to
  differ by GPU *(field, E20)*. The head's cost grows with experts and routed items, not with the GEMM: at more
  experts, more routes per call or a smaller GEMM, run the head twice in a copy of stage 1 and time both.
- **LDS.** (352 + 256 · ⌈9M / 256⌉) words of sort scratch are allocated, 2.4–4.4 KiB at 8–64 tokens, beside the
  GEMM's stages. The head as written keeps the items in registers (step b) and reads only the 352-word part
  (histogram, wave totals, block rows); the 256 · ⌈9M / 256⌉-word item cache can be dropped.
- **Idle HBM during the head**, until step e names the expert; the early weight issue above is the mitigation.
- **Output bits differ run to run** (§3); only where bounded accuracy is accepted.
- **Compiles.** One stage-1 compile per token count; stage 2 is compiled once for all four.

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- On the 896-expert fp8 × MXFP4 MoE of Counter-signals, a fold in which stage 1 quantized every row of its block
  (not only the live rows) lost 0.2–2.3% at 8–32 tokens against the 3.9–5.4 µs prelude kernel *(field, E8)*; of the
  live-row fold's gain at 8–16 tokens, 15–27% came from stage 2 computing 16 rows per block once folded
  *(field, E11)*.
- A barrier-free per-wave sort (ballot, DPP prefix) in that kernel's fold did not gain over the sort with barriers
  *(field, E9)*.
- Against the source the folded port was ported from: the source against aiter 45.8–51.9 dB, port against source
  48.5–51.5 dB, on 3 input sets per token count at 8–64 tokens *(field, E7)*.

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
