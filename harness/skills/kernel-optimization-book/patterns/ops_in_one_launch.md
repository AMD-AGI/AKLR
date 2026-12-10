---
title: "Ops in one launch: two or more ops in a row with a launch and a stored intermediate between them, and how the delivered kernels hand the value on"
kind: pattern
signals: ["a chain of calls whose time stays near one launch's reading per kernel while the work grows",
  "a speedup over a chain of calls that equals the ratio of the launch counts",
  "two builds one launch apart differ by one launch's reading",
  "a kernel trace of one call lists a kernel per op",
  "an intermediate one kernel stores and the next loads; a copy, a cast or torch.empty between two kernels"]
ops: [gemm, bmm, moe, fused_moe, attention, mla, norm, quant, mhc, kda, gdn, attn_residual, decoder_layer]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for most numbers: the speedups and times the cited case pages store, one run per kernel; the rest is what those pages read from source"
sources:
  - cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md
  - cases/a8w8_row_major_a_scale.md
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/bf16_glm52_wide_n.md
  - cases/bmm_bf16_one_launch.md
  - cases/bmm_bf16_output_gate_gluon.md
  - cases/decoder_layer_one_call_flydsl_dim6144_tp8.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim3072.md
  - cases/fp8_moe_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim6144_experts160.md
  - cases/fp8_moe_gluon_dim7168.md
  - cases/fused_moe_interleave_swiglu.md
  - cases/fused_moe_shuffled_16x16_few_tokens.md
  - cases/fused_moe_situv2_a4w4_dim3584.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/gated_attention_gluon.md
  - cases/gated_attention_many_tokens_gluon.md
  - cases/gdn_chunked_gluon.md
  - cases/gdn_step_gluon.md
  - cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md
  - cases/kda_chain_verify_hip.md
  - cases/kda_chunked_flydsl.md
  - cases/kda_conv_bf16_proj1536_width4.md
  - cases/mhc_boundary_partials_triton_hidden5120.md
  - cases/mhc_fused_post_pre.md
  - cases/mla_absorb_fp8_weight_gluon.md
  - cases/mla_causal_output_gate_gluon.md
  - cases/mla_one_query_fp8_pool_96_heads.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/mla_query_heads_fp8_pack.md
  - cases/mla_varlen_many_query_rows.md
  - cases/moe_router_experts_gluon_dim4096.md
  - cases/moe_router_sqrtsoftplus_shared_slot_triton.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md
  - cases/mxfp4_moe_gluon_dim4096.md
  - cases/mxfp4_moe_gluon_dim6144.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
  - cases/rmsnorm_triton_hidden6144.md
---

# Ops in one launch: where the value between two ops lives

Two or more ops in a row (projection and norm, norm and quantization, router and expert GEMMs, a whole decoder layer).
This page indexes what the case pages say of delivered kernels that join such ops; open the named section. One launch's
cost: [patterns/launch_floor_small_m](launch_floor_small_m.md); this page is about what lies between two launches.

## Symptom

- **The time does not move with the size.** A batched GEMM with its gate 4.17–4.4 µs at 1 to 256 rows; a router
  4.4–4.68 µs at all 28 sizes; index keys in two launches 8.6–9.2 µs up to 64 tokens *(field, E2)*:
  `../cases/bmm_bf16_output_gate_gluon.md`,
  `../cases/moe_router_sqrtsoftplus_shared_slot_triton.md`,
  `../cases/dsa_indexer_prepare_gluon_dim6144.md`, § Counter-signals.
- **The ratio is a count of launches.** GatedDeltaNet step at 2 rows: the earlier tracer's launch floors 96–97% of
  both sides, ratio 2.49 = 5/2 launches *(field, E4)* (`../cases/gdn_step_gluon.md` § Counter-signals).
- **One launch more reads as one launch.** A fourth launch for an fp8 output: 4.1–4.2 µs more *(field, E2)*
  (`../cases/gated_attention_gluon.md` § Counter-signals); a routing sort as its own graph
  node: 3.9–6.0 µs on the timer, 2.8–5.8 µs back to back *(field, E8)*
  (`../cases/fused_moe_shuffled_16x16_few_tokens.md` § Result). Both timer readings are from the ruler's earlier
  timers, whose floor was about 4 µs; its timer since it signals only the timed kernels reads an empty kernel at
  about 2.2 µs, more with the grid (`../pitfalls/profiled_timer_floor.md` E9).
- **The clock sets its size.** A chained trivial kernel added 4.04–4.08 µs on a queue-profiling timer, 1.77–1.84 µs on
  a bare graph replay *(field, E5)* (`../pitfalls/profiled_timer_floor.md`).

## Likely causes

| Cause | What the case page says | Case page, section |
|---|---|---|
| A launch for each op | fifteen baseline calls of a decoder layer, about 25 µs of launches back to back (estimated) | `../cases/decoder_layer_one_call_flydsl_dim6144_tp8.md` § Result |
| | near the launch cost, a second launch costs about as much as the kernel | `../cases/bmm_bf16_one_launch.md` § Counter-signals |
| The intermediate is stored, then loaded again | GEMM stores the tokens × 2624 latent in bf16, the norm loads it back | `../cases/mla_qkv_a_norm_gluon_hidden6144.md` § Mechanism |
| | MoE stage 2 writes route outputs as fp32 for a combine: 2.36 MB against 0.29 MB of `out` at 24 tokens | `../cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md` § Counter-signals |
| | the norm in front of a MoE stores each row once per route | `../cases/mxfp4_moe_norm_per_route_dim4096.md` § Applies when |
| A launch that only rearranges an operand | a per-call weight pack: 13–16 µs, 56–64% of the call at m = 16 *(field, E11)* | `../cases/bf16_glm52_wide_n.md` § Counter-signals |
| | a scale-layout copy: about 4.1 µs on a 4.4 µs call *(field, E12)* | `../cases/a8w8_row_major_a_scale.md` § Counter-signals |
| | torch concat, cast, repeat, contiguous in front of attention | `../cases/mla_query_heads_fp8_pack.md` § Counter-signals |
| Host work between the kernels | a `torch.empty` scratch every call (not timed) | `../cases/mla_one_query_fp8_pool_96_heads.md` § Counter-signals |
| | eager: about 1.0 µs host time per tensor argument, which a graph-replay timer omits *(field, E5)* | `../cases/gdn_chunked_gluon.md` § Counter-signals |

## Rule out first

| What makes the join not pay, or not possible | What the case page says | Case page, section |
|---|---|---|
| The baseline already joins the ops | attention residual baselines are one launch | `../cases/attn_residual_inplace_prefix_hidden7168.md` § Applies when; `../cases/attn_residual_prefix_out_hidden7168.md` § Applies when |
| | aiter's mHC post + pre is fused below 1024 tokens | `../cases/mhc_fused_post_pre.md` § Applies when |
| | the grouped GEMM baseline quantizes in its epilogue | `../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md` § Applies when |
| | MLA query absorption's baseline is one fused call | `../cases/mla_absorb_fp8_weight_gluon.md` § Applies when, § Counter-signals |
| | add + RMSNorm against aiter's fused op: 1.024–1.093 *(field, E14)*, about the earlier timer's 4 µs floor *(field, E13)* | `../cases/rmsnorm_triton_hidden6144.md` § Result, § Counter-signals |
| | one KDA recurrence: 1.56–1.941 against vLLM's fused kernels, 3.402–5.975 against a Triton kernel: "the difference is the baseline" *(field, E1)* | `../cases/kda_chunked_flydsl.md` § Counter-signals |
| The ratio is the clock's | near a profiled clock's floor "the ratio follows the launch counts" | `../cases/mla_qkv_a_norm_gluon_hidden6144.md` § Counter-signals |
| The next op needs a value that no one workgroup holds | a row's mean square after K splits are added: the norm goes in the fold launch | `../cases/mla_qkv_a_norm_gluon_hidden6144.md` § Mechanism |
| | gated RMSNorm and fp8 groups span a whole value head that few rows cut over CTAs | `../cases/gdn_step_gluon.md` § Mechanism |
| | MoE activation + quantization needs gate and up columns of a row and the whole K in one program | `../cases/fp8_moe_gluon_dim7168.md` § Mechanism; `../cases/fp8_moe_gluon_dim6144.md` § Counter-signals |
| The way out is a wait, and the wait has conditions | waits end only while all 256 workgroups are resident on all 8 GPUs | `../cases/decoder_layer_one_call_flydsl_dim6144_tp8.md` § Counter-signals |
| | unbounded spins; the kernel asserts whole-grid residency | `../cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md` § Counter-signals |
| | above 4 tokens the tag wait costs more than a second launch (source comment) | `../cases/mhc_fused_post_pre.md` § Mechanism |
| The first op overwrites what the second still reads | conv history shifted before or inside the reader failed; in the second launch it passed *(field, E6)* | `../cases/gdn_step_gluon.md` § Mechanism |
| The caller needs the intermediate | per-slice partials are the op's output | `../cases/mhc_boundary_partials_triton_hidden5120.md` § Applies when |
| | a layer is its own call: stream and top-k pass as tensors | `../cases/decoder_layer_one_call_flydsl_dim6144_tp8.md` § Applies when |
| The joined form stored less | index keys: one launch 1.12, two 1.265–1.383 (not at one size) *(field, E2)* | `../cases/dsa_indexer_prepare_gluon_dim6144.md` § Counter-signals |
| | top-k recompute, SwiGLU epilogue and down + combine together replayed slower than the unfused K-split design at 256 experts, top-8 | `../cases/mxfp4_moe_gluon_dim6144.md` § Counter-signals |
| | folding routing into stage 1 saved 3.5–6.4 µs at 8–64 tokens on one layer *(field, E7)*; another folds to 10 tokens only, the repeated prologue costing more from 16 | `../cases/fused_moe_shuffled_16x16_few_tokens.md` § Result; `../cases/fused_moe_situv2_a4w4_dim3584.md` § Mechanism |

## Candidate techniques

One table per place the value passes. Launches: baseline → kernel. Stored values are one run per kernel.

**In the registers of one workgroup** (waves exchange sums through LDS):

| Case | Launches | Where the value is | Stored | Watch for | Case page |
|---|---|---|---|---|---|
| Attention residual in place: mix → RMS norm → fp8; hidden 7168 | 1 → 1 | the mix in registers, sums across waves through LDS; softmax denominator folded into the norm | bf16 1.177–1.945 at 5–125 tokens, 0.816–1.153 at 130–240 *(field, E1)* | at 130–240 tokens helper workgroups pass one CU round (estimated) | `../cases/attn_residual_inplace_prefix_hidden7168.md` § Mechanism, § Counter-signals |
| Attention residual, separate prefix output | 1 → 1 | same body; 8 rows cross workgroups up to 96 tokens | 1.054–2.32 at 8–128 tokens with 1–7 rows; 0.659–0.983 with 1–4 rows at 8192–16384 *(field, E1)* | past 128 tokens each workgroup reloads the weights | `../cases/attn_residual_prefix_out_hidden7168.md` § Mechanism, § Counter-signals |
| GatedDeltaNet step: conv, gates, delta rule, gated RMSNorm, fp8 | 5 → 2; another model 1–2 | a CTA owns whole heads once rows × heads reach 128; norm and quant in its epilogue | Qwen3.5 1.282–2.507 *(field, E14)* | fewer rows need a second launch | `../cases/gdn_step_gluon.md` § Mechanism |
| MoE sqrt(softplus) routing → shared expert appended | 2 → 1 | a wave per token, one store per output | 1.943–2.048 (128 experts), 1.542–2.841 (384) *(field, E2)* | the stored time is the launch | `../cases/moe_router_sqrtsoftplus_shared_slot_triton.md` § Counter-signals |
| MLA query: concat → fp8 → heads tiled | torch calls → 1 | a thread loads 16 bytes once, stores at each head | 2.161–9.059 (copy), 4.556–7.259 (with the cast) *(field, E1)* | a copy into a kept buffer not timed | `../cases/mla_query_heads_fp8_pack.md` § Mechanism, § Counter-signals |

**Through the LDS of one workgroup:**

| Case | Launches | Where the value is | Stored | Watch for | Case page |
|---|---|---|---|---|---|
| KDA chain verify: conv → gated delta rule over 2–8 drafts → ring writes | 1 → 1; 2 → 1 | q, k of all tokens in LDS, v in registers | 1.128–1.393 vs one launch, 1.642–3.526 vs two *(field, E3)* | every global load before the first global store | `../cases/kda_chain_verify_hip.md` § Mechanism, § Counter-signals |
| MLA absorption on fp8 weight: quant → fp8 GEMM; → RoPE → KV write | 1 → 1; query 1 → 2 | codes formed in the program; query codes and scales via LDS | 1.054–1.361; query 1.149 *(field, E2)* | query kernel storing fp8 itself not built | `../cases/mla_absorb_fp8_weight_gluon.md` § Mechanism, § Counter-signals |

**In the producer's epilogue:**

| Case | Launches | Where the value is | Stored | Watch for | Case page |
|---|---|---|---|---|---|
| Batched GEMM → sigmoid gate | 2 → 1 | the accumulator, gated before the store | 2.462–3.829 *(field, E2)* | gate vs gate launch not timed | `../cases/bmm_bf16_output_gate_gluon.md` § Counter-signals, § Mechanism |
| Causal MLA → output gate | 2 → 1 | the attention row in registers | 1.063–2.581 *(field, E2)* | baseline also rounds q, k, v to fp8 | `../cases/mla_causal_output_gate_gluon.md` § Mechanism, § Counter-signals |
| Gated attention, many tokens: norm, RoPE, KV → attention → gate → fp8 | chain → 3 | the attention program gates, stores, quantizes | fp8 out 1.112–1.927, bf16 out 1.088–1.817 *(field, E2)* | bf16 output still quantizes into scratch | `../cases/gated_attention_many_tokens_gluon.md` § Mechanism, § Counter-signals |
| GatedDeltaNet chunked → gated RMSNorm → fp8 | 5 → 5–8 | norm and quant fused in the last launch | Qwen3.5 0.997–2.638 *(field, E14)* | an avoidable repack launch | `../cases/gdn_chunked_gluon.md` § Mechanism, § Counter-signals |
| Grouped GEMM → MXFP8 quant | 1 → 1 | K split 4 ways; any program seeing four launch tags adds and runs the epilogue: several may | 1.544–1.951 *(field, E2)* | a store that "raced in testing" | `../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md` § Mechanism, § Counter-signals |
| DSA indexer prep: projections → LayerNorm, RoPE, Hadamard, fp8 | chain → 2 | the query program finishes whole heads after the last MFMA | 1.843–2.953 *(field, E2)* | up to 512 tokens, fp32 partials and a second launch | `../cases/dsa_indexer_prepare_gluon_dim6144.md` § Mechanism |
| MoE gate-up → SwiGLU/SiTU → quant | no activation launch | gate-up epilogue holding the whole K of matching gate and up rows | — | else a launch of its own (Rule out first) | `../cases/mxfp4_latent_moe_gluon_dim7168.md` § Mechanism; `../cases/fp8_moe_gluon_dim6144_experts160.md` § Mechanism |
| MoE down → weighted route sum; 1–8 tokens | no combine launch | one program takes all routes of a token | the three-launch schedules 1.511–1.868 *(field, E2)* | from 12 tokens a reduce launch | `../cases/mxfp4_latent_moe_gluon_dim7168.md` § Mechanism, § Result |

**Between workgroups of one launch** (tagged slots, a bounded wait, a recompute):

| Case | Launches | Where the value is | Stored | Watch for | Case page |
|---|---|---|---|---|---|
| Attention residual, 8 rows: 2–4 workgroups a token | 1 | tagged 16 B records, 2000-tick poll, missing share recomputed | 2.396–2.829 *(field, E1)* | no scope bit: a token's splits must share an XCD | `../cases/attn_residual_prefix_out_hidden7168.md` § Mechanism, § Counter-signals |
| Attention residual in place, tokens past 512 on an eighth wave | 1 | partials and tag in a workspace slot | 18.5–20.6 µs against 15.8–15.9 without *(field, E1)* | host zeroes the tags every call | `../cases/attn_residual_inplace_prefix_hidden7168.md` § Counter-signals, § Mechanism |
| mHC post + pre, hidden 7168; up to 4 tokens | 1; 2 from 8 | producers tag, finisher polls, recomputes on timeout | 1.371–1.521 *(field, E1)* | the wait costs more than a launch above 4 tokens (source comment) | `../cases/mhc_fused_post_pre.md` § Mechanism |
| fp8 GEMM, K split in two → row/column scales | 1 | raw fp32 partial planes; the second arriver adds and runs the epilogue | — | — | `../cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md` § Mechanism |

**Through a scratch buffer to another launch** (called "fused"; still two launches or more):

| Case | Launches | Where the value is | Stored | Watch for | Case page |
|---|---|---|---|---|---|
| MLA qkv_a → q and KV RMS norms | bf16 2 → 2; fp8 4 → 2–3 | fp32 K-split partials; the adding launch normalizes | bf16 1.07–1.158; fp8 1.675–2.503 *(field, E2)* | "bf16 saves no launch" | `../cases/mla_qkv_a_norm_gluon_hidden6144.md` § Mechanism, § Counter-signals |
| mHC post + pre, hidden 4096 | 2 | 34 fp32 partials per (token, slice); norm from the Gram | 1.100–1.510 *(field, E10)* | clamp the Gram form at 0 before rsqrt (NaN otherwise) | `../cases/mhc_fused_post_pre.md` § Mechanism, § Counter-signals |
| mHC boundary partials | 1 + caller's reduce | partials in the caller's layout | 1.052–1.166 without the post, 1.124–1.497 with it *(field, E2)* | time the slice width with the reducing launch | `../cases/mhc_boundary_partials_triton_hidden5120.md` § Counter-signals, § Unverified records |
| Gated attention, one token: norm, RoPE, KV → split-KV → gate → fp8 | 6 → 4 | split records in scratch; merge applies the gate | Qwen3.5 fp8 out 1.116–2.128, bf16 out 1.239–2.522; Qwen3-Next 1.234–3.762 *(field, E2)* | producer and merge agree on which records exist | `../cases/gated_attention_gluon.md` § Mechanism, § Counter-signals |
| MXFP4 MoE with RMSNorm per route | 2 → 3 (5 above 512) | gather launch normalizes and quantizes into the gate-up layout | 1.057–2.234 *(field, E1)* | no launch timed alone | `../cases/mxfp4_moe_norm_per_route_dim4096.md` § Mechanism |
| fp8 MoE layer, router to combine; dim 7168 | 3 to 10 by tokens | logits, rows, activations in scratch; shared launches | 1.754–5.518 (1–8 tokens), 1.177–1.4 (16–256), 1.144–1.425 (from 1024) *(field, E2)* | at dim 3072 per-stage FlyDSL kernels took 1.160–1.726× the Gluon time *(field, E15)*; which difference costs it was not measured | `../cases/fp8_moe_gluon_dim7168.md` § Mechanism; `../cases/fp8_moe_gluon_dim3072.md` § Counter-signals |
| MoE router + experts; dim 4096 | 4–7 | logits and activation in scratch; gate-up replays top-k | 1.063–1.172 *(field, E14)* | delivered kernel is a later 3-launch one, untimed there | `../cases/moe_router_experts_gluon_dim4096.md` § Mechanism, § Result |
| MXFP4 MoE, bf16 activations, top-4 | 4 | each route's outputs as fp32 | inter 384 1.124–1.243; inter 768 0.899–0.994 *(field, E1)* | stage 2 adding into `out` not timed | `../cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md` § Counter-signals, § Mechanism |
| KDA conv + SiLU → recurrence | 1 + 4 | convolved q, k, v as tensors | conv alone 2.252–5.455 *(field, E1)* | conv in the recurrence's first launch not timed | `../cases/kda_conv_bf16_proj1536_width4.md` § Result; `../cases/kda_chunked_flydsl.md` § Mechanism |
| MLA long sequence: fp8 cast → attention → merge | 3+; 1 for short | one fp8 buffer for q, k, v | — | short sequences leave CU lists empty | `../cases/mla_varlen_many_query_rows.md` § Counter-signals, § Mechanism |

**Not handed over: every consumer recomputes it:**

| Case | Launches | Where the value is | Stored | Watch for | Case page |
|---|---|---|---|---|---|
| MXFP4 fused MoE: routing sort, zeroing → stage 1; 8–64 tokens | 3 → 2 | each stage-1 workgroup rebuilds its part of the sort in LDS | 3.5–6.4 µs saved, 6–12%, on the implementation it was ported from, one run per arm *(field, E7)* | from 128 tokens the replicated sort grows (estimated) | `../cases/fused_moe_shuffled_16x16_few_tokens.md` § Result, § Counter-signals |
| MXFP4 MoE SiTUv2: head → stage 1; up to 16 tokens | 3 → 2 | the head's work at every workgroup's entry | folded 1.064–1.16; head launch 1.028–1.06 at 20–60 *(field, E1)* | one file's comment: from 16 tokens the repeated prologue costs more | `../cases/fused_moe_situv2_a4w4_dim3584.md` § Mechanism, § Counter-signals |
| MXFP4 MoE clamped SwiGLU: routing → stage 1; up to 128 tokens | aiter's → 1 → 0 | each workgroup rebuilds the sort for its blocks | +12.7% to +4.9%; folded +5.2% to +0.8%; a step may bundle more *(field, E9)* | at 256 tokens a launch stays | `../cases/fused_moe_interleave_swiglu.md` § Mechanism |
| MoE at a few tokens: top-k → gate-up | no selection launch | each program recomputes its route's expert | — | "two selections that must agree"; toy timings only | `../cases/mxfp4_moe_gluon_dim4096.md` § Counter-signals; `../cases/mxfp4_moe_gluon_dim6144.md` § Mechanism, § Counter-signals |
| MLA one query: split plan → partials | 2 | every wave finds its split in the launch | — | vs a host plan not timed | `../cases/mla_one_query_fp8_pool_96_heads.md` § Mechanism, § Result |

**A whole layer in one launch a rank** (resident grid, mailboxes, peer buffers):

| Case | Launches | Where the value is | Stored | Watch for | Case page |
|---|---|---|---|---|---|
| Decoder layer, 8 ranks, 1–8 rows | 15 → 1 | registers and LDS in a task; tagged mailboxes between tasks; mapped peer buffers between GPUs | 1.915–3.483 *(field, E1)* | the waits (Rule out first); no shape checked | `../cases/decoder_layer_one_call_flydsl_dim6144_tp8.md` § Mechanism, § Counter-signals |
| Expert-parallel MXFP4 MoE, 8 GPUs | 1; 2 from 1024 tokens | fixed slots in the destination's buffers; tickets, epochs | 1.06–1.33 to 512 tokens *(field, E1)* | state kept between calls | `../cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md` § Mechanism, § Counter-signals |
| Latent MoE tail, 8 ranks: all-reduce → norm → up → all-reduce | 4 → 1 | (word, tag) pairs in a mapped buffer | 3.082–3.66 *(field, E1)* | every rank must launch it equally often | `../cases/mxfp4_latent_moe_gluon_dim7168.md` § Mechanism |

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later (run versions not recorded), N=1, stored speedup and kernel time, one run per kernel, ruler settings not stored] FlyDSL kernels, by case page and evidence line: attn_residual_inplace_prefix_hidden7168 E1; attn_residual_prefix_out_hidden7168 E1; decoder_layer_one_call_flydsl_dim6144_tp8 E1; fused_moe_situv2_a4w4_dim3584 E1, E2; fused_moe_swiglu_shuffled_16x16_dim6144_top4 E1, E2; kda_chunked_flydsl E1, E2; kda_conv_bf16_proj1536_width4 E1; mhc_fused_post_pre E4 (hidden 7168, FlyDSL); mla_query_heads_fp8_pack E1, E2; mxfp4_latent_moe_gluon_dim7168 E2 (the tail); mxfp4_moe_expert_parallel_flydsl_dim7168_ep8 E1 (8 GPUs); mxfp4_moe_norm_per_route_dim4096 E1–E4
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later, N=1, stored as E1] Triton and Gluon kernels: bmm_bf16_output_gate_gluon E1; dsa_indexer_prepare_gluon_dim6144 E1, E2; fp8_moe_gluon_dim7168 E4; gated_attention_gluon E1–E3; gated_attention_many_tokens_gluon E1, E2; group_quant_fp8_hip_and_gemm_epilogue_triton E3; mhc_boundary_partials_triton_hidden5120 E1; mla_absorb_fp8_weight_gluon E1, E2; mla_causal_output_gate_gluon E1; mla_qkv_a_norm_gluon_hidden6144 E1, E2; moe_router_sqrtsoftplus_shared_slot_triton E1, E2; mxfp4_latent_moe_gluon_dim7168 E1
- E3 [2026-12, gfx950 (MI355X), HIP 7.0 or later, N=1, stored as E1] KDA chain verify: 5 tokens a request against SGLang's own HIP kernel 1.128–1.393 at 6–20 requests, 8 tokens against two launches 1.642–3.526 at 1–48 requests (kda_chain_verify_hip E1, E2)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, tracer, 5 rounds per arm, medians] GatedDeltaNet step vs its five-call baseline, trivial kernel 4.26 µs: 2 rows, 2 launches against 5, ratio 2.486, launch floors 0.959 and 0.966 of each side's time; 16 rows, floors 0.797 and 0.800 (gdn_step_gluon E8)
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (slope repeated in four more runs), chained trivial 1-warp kernels in a CUDA graph, Kineto timer and bare replay wall clock; eager by host clock] 4.045–4.082 µs per added kernel on the timer, 1.766–1.844 µs on a bare replay; eager host time 1.004 µs per tensor argument (toy kernels; gdn_step_gluon E9, the same record as gdn_chunked_gluon E12)
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 executions, 20–100 trials each] GatedDeltaNet step at 1, 2, 4 rows: as delivered 20/20 pass; history shift before the reader 20/20 fail; inside the reader 14/20, 5/20, 17/20 fail (gdn_step_gluon E21)
- E7 [2026-10, gfx950, FlyDSL 0.3.2, N=1, Kineto graph timer, one run per arm] sort as a third graph node vs the fold: 8 tokens 39.086 vs 34.376 µs, 16 53.201 vs 49.683, 32 84.284 vs 79.193, 64 102.04 vs 95.673 (MXFP4 fused MoE, 257 experts, inter 256, top-9; fused_moe_shuffled_16x16_few_tokens E1)
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=5 to 8 paired rounds: back-to-back replay of a 20-call graph unflushed, and the per-kernel graph timer via a rocprofiler-sdk tracer and Kineto] folded kernel with aiter's sort node in front minus alone, 8–64 tokens: back to back 2.80–5.82 µs, the timer 3.96–6.03 µs (tracer) and 3.85–5.80 µs (Kineto) (fused_moe_shuffled_16x16_few_tokens E7)
- E9 [2026-11, gfx950, FlyDSL ?, N=?, paired before/after, a step may bundle more] one launch for sort, quantization and zeroing in place of aiter's: +12.7, +7.6, +5.5, +5.2, +4.9% at m 16, 32, 64, 128, 256; folded into stage 1: +5.2, +1.4, +0.8% at m 16, 32, 64 (fused_moe_interleave_swiglu E8, E9)
- E10 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one-sided lower bound (α = 0.05), 32 flushed graph rounds] mHC post + pre, hidden 4096: 1.100–1.510 over aiter at T 1–4096, 13 of 13 sizes at or above 1.03 (mhc_fused_post_pre E1)
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=6, summed graph-replay kernel times, median] call (pack + GEMM) / pack alone, µs: N 6144 × K 3072 m 16 23.51 / 15.03, m 4096 160.79 / 15.51; N 2624 × K 6144 m 16 23.08 / 13.04 (bf16_glm52_wide_n E7)
- E12 [2026-11, gfx950 (MI355X), aiter dbd8bf5, N=5, as E11] aiter fp8 GEMM with the a_scale copy in the call / copied beforehand, N 4096 × K 256: m 2 8.456 / 4.392 µs, m 16 8.528 / 4.406 µs (a8w8_row_major_a_scale E7)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, Kineto, per-run median] add + RMSNorm at hidden 6144 4.07–4.24 µs against its baseline's 4.19–4.72 µs at its 7 sizes (rmsnorm_triton_hidden6144 E4)
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, stored speedup from a reference run] add + RMSNorm 1.024 (8 tokens) to 1.093 (256) (rmsnorm_triton_hidden6144 E1); router + experts 1.063 at 32 tokens and 1.172 at 1 (moe_router_experts_gluon_dim4096 E2); a GatedDeltaNet step 1.282 at 256 rows to 2.507 at 2, and a second model's 9 kernels 1.151–3.350 in a later run (gdn_step_gluon E25, E6); GatedDeltaNet over chunked sequences 0.997 at 8193 tokens in 5 sequences to 2.638 at 512 in 1, and a second model's best kernel per size 1.233–1.741 in a later run (gdn_chunked_gluon E3, E4)
- E15 [2026-12, gfx950 (MI355X), Triton 3.8 or later, FlyDSL 0.5.0, aiter 0.1.30, N=2, baseline / kernel time, 8 paired rounds of a flushed graph timer, one process, one run on each of two GPUs] fp8 MoE layer, dim 3072, 64 of 256 experts, inter 384, 1024–16384 tokens: FlyDSL kernels of 6 and 9–10 launches took 1.160–1.520 and 1.531–1.726× the Gluon kernel's time (fp8_moe_gluon_dim3072 E19)
