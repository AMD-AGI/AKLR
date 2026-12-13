---
title: "Triton and Gluon kernels on gfx950: the family map"
kind: topic
ops: [gemm, grouped_gemm, moe, fused_moe, attention, mla, gdn, norm]
dtypes: [fp8, mxfp4, bf16, fp32]
regimes: [all]
gens: [gfx950]
triton: 3.8.0
sources:
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/a8w8_shuffled_b_n6144_n2048.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_triton_small_m.md
  - cases/bmm_bf16_output_gate_gluon.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/dsa_sparse_mla_gluon.md
  - cases/dsa_sparse_mla_many_tokens_gluon.md
  - cases/dsa_sparse_mla_speculative_steps.md
  - cases/fp8_moe_gluon_dim3072.md
  - cases/fp8_moe_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim6144_experts160.md
  - cases/fp8_moe_gluon_dim7168.md
  - cases/gated_attention_gluon.md
  - cases/gated_attention_many_tokens_gluon.md
  - cases/gdn_chunked_gluon.md
  - cases/gdn_step_gluon.md
  - cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md
  - cases/kv_compression_metadata_triton_pages4098.md
  - cases/mhc_boundary_partials_triton_hidden5120.md
  - cases/mla_causal_output_gate_gluon.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/moe_router_experts_gluon_dim4096.md
  - cases/moe_router_sqrtsoftplus_shared_slot_triton.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_gluon_dim3072.md
  - cases/mxfp4_moe_gluon_dim4096.md
  - cases/mxfp4_moe_gluon_dim6144.md
  - cases/paged_gqa_attention_triton_16_heads.md
  - cases/rmsnorm_triton_hidden6144.md
---

# Triton and Gluon kernels: the family map

"The library", on this page and the other Triton and Gluon pages, is one set of 154 Triton-language kernels for gfx950 (MI355X) as counted in 2026-11: 150 Gluon (`@gluon.jit`) and 4 plain `@triton.jit`, in eleven families. It later grew to 280 (276 Gluon), "after its growth" on these pages; in 2026-12 the kernel definitions held 493 (474 Gluon, 19 plain). §1–§4 count and measure the 154 unless a sentence gives another date; §2's last two tables give what each family held in 2026-12 and its case page. A family's kernels by size, launches, techniques, code, compiled resources and speedups are on its case page (§5–§14): start a new kernel from the closest one; packaging and checking it: [authoring](../authoring.md) §10, §11. Compiled resources come from one build of every kernel *(field, E2)*.

## Route here when

- You start a Triton or Gluon kernel for a new op or shape and look for the kernel nearest in op, dtype and token count, or need to know that no Triton kernel here covers your op or shape (§3).
- You change or tune a family and need its per-size kernels and launch structure (its case page, §5–§14); the ablations run on these kernels are in [tuning](../tuning.md) §3, §5, §9, §11, §12.
- You want a worked example of a technique: async LDS rings, MXFP4 `mfma_scaled`, atomic-ticket sorts, split-KV merges, fused fp8 group quantization (§4).

## 1. Using a kernel of the library as the starting point

- **How this page names a kernel.** By family and size: "the N 3072 fp8 GEMM for M = 16", "the 24-token DSA kernel"; bf16 GEMMs by both dimensions (N 6144 × K 2048); MoE kernels by the labels of [moe](../moe.md) §1 (DS256, DS512, MM256-FP8, MM64-FP8, MM256-FP4, MM64-FP4). A kernel is one host entry, `run`, with the `@gluon.jit` or `@triton.jit` functions it launches, written for a fixed list of sizes (one value of each variable dimension of its op).
- **One design per size.** 116 of the 154 are written for one size, the others for 2–14. 73 of the 116 single-size kernels keep a host branch for a size they are not written for: follow your size's branch before you copy a constant.
- **The shape is in the code.** Constant axes are literals: N 3072's 12 K groups as `gl.static_range(12)`, N 7168's tile order `tile * 8 - quotient * 223`, top-8 plus the shared expert as `row * 9`. Many kernels assert the shape on the host; no DeepSeek or plain-Triton kernel does, and those ran at other shapes without an error. For another shape read every literal and assert, and recount the grid against the 256 CUs ([tuning](../tuning.md) §6).
- **Buffer accesses silently read 0 at or past byte 2^31 − 2** from their scalar base (`num_records`), per access or per dword of a wider one *(field, E17, E33)*; of the 137 kernels using them, 103 have no host check or `static_assert` against it ([gluon/memory](../gluon/memory.md) §3). MoE traps: [moe](../moe.md) §12.
- **Triton 3.8 APIs.** 12 of the 15 N 3072 kernels call `llvm_fn_attrs`, `compute_efficient_padded_shared_layout` or `gl.amd.slice`, which Triton 3.7 lacks, and none states the Triton it needs (the M = 6144 kernel fails to compile under 3.7.0). The harness skips a kernel whose stated requirement is unmet, without building or timing it *(field, E19)* ([authoring](../authoring.md) §3).
- **Copy a size's whole configuration.** Its constants were chosen together: changing one alone broke the 24-token DSA kernel's build and crashed the 1-token MM256-FP4 kernel; moving a constant with what it feeds: [tuning](../tuning.md) §5. Where one could be moved, no value tried was faster than the library's (gated-attention KV splits 16 → 8: 0.63; fp8 GEMM M = 16 prefetching 3 K groups instead of 5: 0.87) *(field, E1)*. Re-tune by measuring at your size ([tuning](../tuning.md) §2), not with a neighbour's value.
- **Helpers are copied, not shared**: each kernel carries its own helper modules (byte-identical in all 26 GDN prefill kernels).
- **Reading the numbers.** "VGPR" is a compiled kernel's `.vgpr_count`, architectural VGPRs plus AGPRs. A speedup is the ruler's stored value for one size against the op's baseline (§2's table; the ruler: [tuning](../tuning.md) §1, durations from Kineto), one run per kernel: do not rank families by it, and read a kernel's per-size values before starting from it, since family ranges hide weak sizes (N 7168 at M = 128 1.114, DS256 at 128 tokens 1.030, DSA 64 heads at 8 tokens 1.030) *(field, E3, E6, E10)*.

## 2. The families

The library's eleven families as counted in 2026-11. Launches are the kernel nodes of one call. Accuracy is the determinism level ([numerics](../numerics.md) §1, §8): `bitwise`, every run gives the same bytes, or `bounded`, nothing asked across runs; neither replaces each output's error bound. All 31 kernels with an atomic are `bounded`; so is the fp8 GEMM, though it uses none. In the MoE rows a route is one (token, expert) pair, a ticket the position a relaxed `atomic_add` on its expert's counter returns, a job a run of up to BM routes of one expert.

| Family (§) | Shapes | Replaces | Sizes | Source files per kernel | Launches | Language | Accuracy |
|---|---|---|---|---|---|---|---|
| fp8 block-scaled GEMM (§5) | N 3072 × K 1536; N 7168 × K 2048 | aiter `gemm_a8w8_blockscale` | 15 + 9: M 1–8193, 1–256 | 3 (entry, adapter, kernel) at N 3072, 1 at N 7168 | 1 | Gluon | bounded |
| bf16 GEMM, M ≤ 64 (§6) | N 6144 × K 2048; N 2624 × K 6144 | aiter `gemm_a16w16` | 6 + 4: M 2–64 | 1 | 1; 2 at N 2624 × K 6144, M 64 | Triton | bitwise |
| RMSNorm, add + RMSNorm (§6) | hidden size 6144 | aiter `rmsnorm2d_fwd`, `rmsnorm2d_fwd_with_add` | 14: 3–4096; 7: 4–256 | 1 | 1 | Triton | bitwise |
| DeepSeek-V2/GLM MXFP4 MoE (§7) | model dim 6144, 256 routed experts, expert intermediate dim 256 or 512 on this rank | SGLang `DeepseekV2MoE.forward_normal` | 24: 1–4192 | 1–5 | 3–6 | Gluon | bounded |
| MiniMax-M2 MXFP4 MoE (§8) | model dim 3072, 256 routed experts: all 256 on this rank at intermediate dim 512, or 64 of them at 1536 | SGLang `MiniMaxM2MoE.forward_normal` | 30: 1–16384 | 1 | 3–8 | Gluon | bounded |
| MiniMax-M2 FP8 MoE (§9) | model dim 3072, 256 routed experts: all 256 on this rank at intermediate dim 384, or 64 of them at 1536 | SGLang `MiniMaxM2MoE.forward_normal` | 28: 1–16384 | 1 | 3–8 | Gluon | bounded |
| Qwen2-MoE router, fp8 experts, fp8 router + experts (§10) | model dim 4096, 512 routed experts, top-10; experts at intermediate dim 256, 513 with the shared one | SGLang `Qwen2MoeSparseMoeBlock._forward_router_experts` | 7: 8–4096; 3: 8–128; 4: 1–32 | 1 | 2; 3–5; 4–7 | Gluon | bounded |
| DSA sparse MLA, one query token (§11) | 64 or 8 heads, cache rows of 576 values, top-k 2048 | SGLang `DeepseekSparseAttnBackend._forward_triton_decode` | 5 + 3: 8–32, 32–256 | 1–2 | 2–3 | Gluon | bitwise |
| Qwen3.5 gated attention, one query token (§12) | QKV dim 4608, 1 KV head of dim 256, fp8 group-quantized output | SGLang `Qwen3_5AttentionDecoderLayer.self_attention` | 9: 1–256 | 3 | 3 | Gluon | bitwise |
| GatedDeltaNet, one token per step (§13) | Qwen3.5: 16 value heads, key and value dim 128, conv dim 3072, fp8 group-quantized or bf16 output; Qwen3-Next: 8 value heads, conv dim 2048, fp8 group-quantized output | SGLang `Qwen3_5GatedDeltaNet.forward`, `Qwen3GatedDeltaNet.forward` at decode | 8 + 1: 1–256; 9: 1–256 | 1 (3 in the Qwen3-Next template: [gdn](../gdn.md) §1) | 2; 1–2 | Gluon | bitwise |
| GatedDeltaNet, chunked sequences (§14) | the same two layers, fp8 group-quantized output; an op shape per maximum sequence length | the same two `forward` at prefill | 21: 512–16384 tokens in 1–8 sequences; 13: 1024–16384 in 1–16 | 2–3 | 5–8 | Gluon | bitwise |

**Added or grown since** (all Gluon; what the kernel definitions held in 2026-12, with the case page). None has a speedup on this page's ruler; the case pages give the speedups stored with the kernels.

| Family | Shapes | Accuracy | In 2026-12 |
|---|---|---|---|
| GLM-5.2 DSA indexer: key prepare; query and key prepare | model dim 6144; with the query, q LoRA rank 2048 and 32 heads | bitwise | 20; 21 kernels at 30; 64 token counts, 1–16384: [cases/dsa_indexer_prepare_gluon_dim6144](../../cases/dsa_indexer_prepare_gluon_dim6144.md) |
| DSA sparse MLA, one query token, 16 heads; 8 heads (§11) | cache rows of 576 values, top-k 2048 | bitwise | 8; 12 kernels at 36 token counts each |
| Qwen3-Next gated attention, one query token | QKV dim 2560, 1 KV head of dim 256 | bitwise | 29 kernels at 1–128 rows: [cases/gated_attention_gluon](../../cases/gated_attention_gluon.md) |
| Qwen3-Next fp8 router + experts | model dim 2048, 512 routed experts, intermediate dim 128 | bounded | 11 kernels at 16 token counts: [cases/moe_router_experts_gluon_dim4096](../../cases/moe_router_experts_gluon_dim4096.md), its section on model dim 2048 |
| Qwen3.5 fp8 router + experts (§10) | model dim 4096, 512 routed experts, intermediate dim 256 | bounded | 10 kernels at 68 token counts, 1–16384: the same page |
| Qwen3.5 MXFP4 MoE block | model dim 4096, 512 routed experts, intermediate dim 256, shared expert intermediate dim 256 | bounded | 23 kernels at 32 token counts, 1–16384, and one router + experts with an MXFP4 shared expert: [cases/mxfp4_moe_gluon_dim4096](../../cases/mxfp4_moe_gluon_dim4096.md) |
| Qwen3.5 GatedDeltaNet, one token per step (§13): fp8 op; bf16 op (unquantized projections) | 16 value heads, key and value dim 128, conv dim 3072 | bitwise | 6 kernels (1, 2, 4, 8, 16 and 256 rows); 12 at 16 row counts, 1–256 |
| Qwen3-Next GatedDeltaNet, one token per step (§13) | 8 value heads, key and value dim 128, conv dim 2048 | bitwise | 14 kernels at 36 row counts |

**Added, rebuilt or withdrawn after its growth** (2026-12; Gluon unless a row says plain). "none": no Triton kernel in the library.

| Family | In the library | In 2026-12 | Case page |
|---|---|---|---|
| fp8 block-scaled GEMM (§5) | 24 kernels, row-major `b` | still 24; with aiter's 16 × 16 shuffled `b`, one kernel each at N 2048 × K 2048 (30 sizes) and N 6144 × K 2048 (32), M 1–80 | §5's for the 24, [cases/a8w8_shuffled_b_n6144_n2048](../../cases/a8w8_shuffled_b_n6144_n2048.md) for the two |
| bf16 GEMM, plain (§6) | N 6144 × K 2048 and N 2624 × K 6144, a kernel each | N 6144 × K 2048 still one kernel at 6 sizes; N 2624 × K 6144 defined with no kernel; one kernel each at N 32 × K 4096 (M 4–256), N 32 × K 6144 (M 120–192), N 32 × K 7168 (M 1–16) and N 128 × K 7168 (M 1–12) | §6's, with both library kernels' code; [cases/bf16_glm52_narrow_n](../../cases/bf16_glm52_narrow_n.md) for three |
| MLA qkv_a projection (N 2624 × K 6144) with the q and KV latent RMS norms in the launch that folds its K splits | none | 18 kernels on a bf16 weight at 14 token counts, 1–256; one on an fp8 16 × 16 shuffled weight at 33, 1–80 | [cases/mla_qkv_a_norm_gluon_hidden6144](../../cases/mla_qkv_a_norm_gluon_hidden6144.md) |
| DeepSeek-V2/GLM MXFP4 MoE (§7) | 19 kernels, 24 sizes, 1–4192 tokens | 22 kernels, 35 sizes, 1–16384 tokens | §7's, of the 19 |
| DeepSeek-V2 fp8 MoE with a shared expert, model dim 6144, one expert group | none | 33 kernels, 1–32768 tokens | [cases/fp8_moe_gluon_dim6144](../../cases/fp8_moe_gluon_dim6144.md) |
| The same layer at model dim 7168, 8 expert groups | none | 16 kernels, 1–16384 tokens | [cases/fp8_moe_gluon_dim7168](../../cases/fp8_moe_gluon_dim7168.md) |
| Qwen3-MoE fp8, model dim 6144, 160 experts, softmax top-8, no shared expert | none | 11 kernels, 1–16384 tokens | [cases/fp8_moe_gluon_dim6144_experts160](../../cases/fp8_moe_gluon_dim6144_experts160.md) |
| Kimi-K3 latent MoE, model dim 7168: MXFP4 experts on MXFP8 activations, top-16 of 896 | none | 5 kernels, 47 token counts, 1–256 | [cases/mxfp4_latent_moe_gluon_dim7168](../../cases/mxfp4_latent_moe_gluon_dim7168.md) |
| MoE routing by sqrt(softplus) scores with the shared expert appended, plain | none | 2 kernels: 128 experts at 5–320 tokens, 384 at 72–24455 | [cases/moe_router_sqrtsoftplus_shared_slot_triton](../../cases/moe_router_sqrtsoftplus_shared_slot_triton.md) |
| DSA sparse MLA, one query token, 64 heads (§11) | 5 kernels, 8–32 tokens | 6 kernels, 8 token counts, 1–32 | §11's, of the 5 |
| DSA sparse MLA, a query per token of a sequence, 8, 16 or 64 heads | none | 7 kernels, 1024–32768 tokens | [cases/dsa_sparse_mla_many_tokens_gluon](../../cases/dsa_sparse_mla_many_tokens_gluon.md) |
| DSA sparse MLA, the steps of speculative decoding, 8 or 16 heads | none | 3 kernels, 1–16 tokens | [cases/dsa_sparse_mla_speculative_steps](../../cases/dsa_sparse_mla_speculative_steps.md), with the op's FlyDSL kernels |
| Qwen3.5 gated attention, one query token (§12) | 9 kernels, fp8 output | rebuilt: 14 kernels with the fp8 output and 14 with a bf16 output, 14 row counts, 1–256 | [cases/gated_attention_gluon](../../cases/gated_attention_gluon.md) |
| Qwen3.5 gated attention, many query tokens per sequence | none | 16 kernels, 8 per output, 1024–16384 tokens | [cases/gated_attention_many_tokens_gluon](../../cases/gated_attention_many_tokens_gluon.md) |
| Kimi-K3 causal MLA self-attention over packed sequences, the output gate in its epilogue | none | 7 kernels on one source, 1024–8192 tokens | [cases/mla_causal_output_gate_gluon](../../cases/mla_causal_output_gate_gluon.md) |
| bf16 batched GEMM with a sigmoid gate in its epilogue (12 heads, K 512, N 128) | none | 1 kernel, 9 row counts, 1–256 | [cases/bmm_bf16_output_gate_gluon](../../cases/bmm_bf16_output_gate_gluon.md) |
| GQA attention over a paged bf16 KV cache, 16 query heads on 2 KV heads, plain | none | 4 kernels: one query token a request at batch 1–98, up to 8 at batch 1–128 | [cases/paged_gqa_attention_triton_16_heads](../../cases/paged_gqa_attention_triton_16_heads.md) |
| Per-step metadata of compressed KV caches, plain | none | 1 kernel, 1–768 rows | [cases/kv_compression_metadata_triton_pages4098](../../cases/kv_compression_metadata_triton_pages4098.md) |
| mHC sublayer boundary, 4 residual copies × hidden 5120, plain | none | 4 kernels, 1–16384 rows | [cases/mhc_boundary_partials_triton_hidden5120](../../cases/mhc_boundary_partials_triton_hidden5120.md) |
| Grouped bf16 GEMM (4 groups, N 1024 × K 4096) ending in MXFP8 quantization, plain | none | 1 kernel, 17 row counts, 5–60 | [cases/group_quant_fp8_hip_and_gemm_epilogue_triton](../../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md) |
| GatedDeltaNet, chunked sequences (§14) | Qwen3.5 15 kernels, fp8 output; Qwen3-Next 11 | Qwen3.5 25 kernels with the fp8 output and 25 with a bf16 output, 50 sizes each, 512–16384 tokens in 1–16 sequences; Qwen3-Next still 11 at 13 sizes | §14's |
| Kimi-K3 MLA, one query token per sequence over an fp8 latent cache, 12 heads; GLM-5.2's absorbed-MLA value projection, 16 or 8 heads; its query, RoPE and KV-cache write | none | 1 kernel at 72 sizes, 1–256 sequences; 6 kernels, 2–256 tokens; 1 kernel, 256 tokens | none |

## 3. Which family to start from

| Your op | Start from | What you inherit |
|---|---|---|
| GEMM, e4m3 A and B, fp32 scales per 1 × 128 of A and 128 × 128 of B | §5's N 3072 / K 1536 and N 7168 / K 2048 kernels (picking the nearer one for your shape is untested); with aiter's 16 × 16 shuffled `b`: N 2048 × K 2048 and N 6144 × K 2048, and N 2624 × K 6144 fused with the latent norms (§2's last table) | one launch at each of the 24 sizes, a unit-scale `mfma_scaled` per 128-K group with the fp32 scales applied after it, async LDS copies (§4); the N 3072 kernel for M = 6144 rejects independently strided A and B *(field, E20)* |
| GEMM, bf16, M ≤ 64 | §6: N 6144 (K 2048) or N 2624 (K 6144), the second's code still on §6's page | the weight loaded with `.cg`, programs remapped across XCDs, no atomics; split-K with a separate fixed-order reduce kernel at N 2624 × K 6144 only (M = 64) |
| GEMM with MXFP4 operands (e2m1, e8m0 per 32) | the expert GEMMs of §7 or §8 at your token count | `mfma_scaled` on e2m1 with e8m0 scale layouts, MXFP4 activation quantization in the kernel |
| MiniMax router projection, bf16 hidden and fp32 weights | §8 or §9 at your token count | fp32 VALU dots at 1–16 tokens, fp32 or bf16 MFMAs above; sampled projections matched an exact sum at all 58 sizes *(field, E21)*, complete logits no less accurate than a GPU fp32 matmul in L2 on 96 of 96 inputs *(field, E28)* and 25 of 26 at 13 more branches *(field, E29)*: no guarantee for every input or for the top-8 ([numerics](../numerics.md) §5) |
| bf16 router in fp64 products (written against the former float64 reference) | §10's router + experts, the library's four kernels, excerpted on its page | fp64 VALU products at 1–4 tokens, fp64 MFMA at 32; the experts stay mixed-precision under their own bound *(field, E30)* |
| bf16 router with top-k | §10 router, 8–256 tokens (five kernels) | a split-K projection of exactly 256 CTAs, then per-row top-k; outputs bitwise identical over 20 repeats *(field, E25)* |
| MoE layer, MXFP4 experts and a shared expert | §7; with a bf16 shared expert under a sigmoid gate and a softmax top-10 of 512, [cases/mxfp4_moe_gluon_dim4096](../../cases/mxfp4_moe_gluon_dim4096.md); on MXFP8 activations from a latent projection, [cases/mxfp4_latent_moe_gluon_dim7168](../../cases/mxfp4_latent_moe_gluon_dim7168.md) | gate-up launches, grids and W1 sources per size *(field, E20)*; the shared expert as slot 256 at weight 1 (§7), its combine untested |
| MoE layer, MXFP4 experts, no shared expert, all or some experts on this rank | §8 (MM256-FP4, or MM64-FP4 with an expert offset) | gate-up sources, grids and integer buffers per size *(field, E20)*; ticket (MM256-FP4) or wave-ballot (MM64-FP4) sorts from 1024 tokens; the expert offset and job heights untested |
| MoE layer, fp8 experts with 128 × 128 block scales | §9; with a sigmoid-gated shared expert, §10's router + experts; DeepSeek-V2's layer, [cases/fp8_moe_gluon_dim6144](../../cases/fp8_moe_gluon_dim6144.md) and, with expert groups, [cases/fp8_moe_gluon_dim7168](../../cases/fp8_moe_gluon_dim7168.md); a softmax top-8 of 160 experts, [cases/fp8_moe_gluon_dim6144_experts160](../../cases/fp8_moe_gluon_dim6144_experts160.md) | gate-up host paths per size *(field, E20)*; relaxed-atomic job queues, an atomic-free SWAR counting sort in the MM64-FP8 kernel for 1024–16384 tokens; the job counts and the shared gate untested |
| MoE experts, routing given | §10 fp8 experts | per-route split-K (8 tokens), an LDS `atomic_scatter_add` sort (64 and 128 tokens), persistent grid-stride stages (64 tokens) |
| SwiGLU + requantization as its own launch | the activation launch of the DS256 kernel for 2 tokens (§7: SwiGLU, MXFP4 per 32); fp8 per 1 × 128: that of the MM256-FP8 kernel for 32–64 tokens (§9) or of the Qwen2 experts kernel for 8 tokens (§10) | launches inside the MoE kernels ([moe](../moe.md) §8) |
| Attention of one query token per sequence over gathered rows (top-k indices) | §11 | key splits merged by a separate atomic-free launch (7 of 8 kernels), LDS-staged K and V |
| Attention of one query token per sequence over a paged KV cache the op writes, fp8 output | §12 | a prologue task grid, split-KV partials, a finish that writes the fp8 values and their scales; the replacing kernels quantize in a fourth launch ([cases/gated_attention_gluon](../../cases/gated_attention_gluon.md)) |
| Q/K RMSNorm, RoPE or mRoPE, fp8 paged KV-cache write | §12's prologue launch | a task grid of one-wave CTAs, a whole number per token ([gated-attention launches](../attention/gated_attention_launches.md) §3) |
| A per-slot recurrent state stepped once per token, one token per sequence | §13 | the state split over CTAs or owned by one, an in-place history shift |
| A chunked linear recurrence over long sequences | §14 | parallel chunk phases, one sequential launch, then a parallel epilogue |
| Row-wise normalization | §6 RMSNorm (plain Triton; below the bar of these runs ([tuning](../tuning.md) §1) over aiter at 3–18 tokens *(field, E5)*); in Gluon only fused: §12's prologue, the gated RMSNorm of §13 and §14, the latent norms of [cases/mla_qkv_a_norm_gluon_hidden6144](../../cases/mla_qkv_a_norm_gluon_hidden6144.md) | one row per program, grid-stride from 1024 rows |
| Many sizes from one source | a host branch per size (RMSNorm: 14 sizes), or the configuration table of the Qwen3-Next GDN template (§13): the per-size kernels beat it at 7 of 9 sizes *(field, E13)* | one configuration row per token count; an unlisted count raises |
| An output quantized to fp8 per 1 × 128 for the next GEMM | the finish of the Qwen3.5 GDN prefill kernel for 16384 tokens in 2 sequences (§14) or of the library's 32-row gated attention kernel (§12); since then Qwen3-Next's merge quantizes ([cases/gated_attention_gluon](../../cases/gated_attention_gluon.md) §6) | amax, scale and e4m3 codes in the epilogue; that GDN finish matched a reference quantization bit for bit on 100000 random groups *(field, E32)* ([numerics](../numerics.md) §2) |

**Not covered by a Triton kernel.** Start from [authoring](../authoring.md) §10 and borrow:

| Op (kernels in other languages) | Nearest Triton code |
|---|---|
| GEMM with MXFP4 `a` and `b` (none) | the e2m1 `mfma_scaled` step of the gate-up fold in the MM256-FP4 kernel for 1 token (§8), without its routing ([cases/mxfp4_moe_gluon_dim3072](../../cases/mxfp4_moe_gluon_dim3072.md) §7 has only the host code that sets the fold); the nearest shown code is the one-tile listing of [gluon/mfma](../gluon/mfma.md) §3 |
| fp8 quantization per group of 128 as its own op (HIP) | the quantizing store of the Qwen3.5 GDN kernel for 8 rows (§13), bit-equal to the op's reference on random bf16 groups ([numerics](../numerics.md) §2); the op stores its scales group-major; its HIP kernel: [cases/group_quant_fp8_hip_and_gemm_epilogue_triton](../../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md) §1 |
| MXFP8 quantization (e4m3 per group of 32 with an e8m0 scale) as its own op (HIP) | the rule on e4m3 codes, shown whole: [cases/group_quant_fp8_hip_and_gemm_epilogue_triton](../../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md) §3 (the op's HIP kernel) and §4 (the same rule as a plain-Triton grouped GEMM's epilogue, exponent clamped to [1, 254]); on e2m1 codes, the group quantizer of the MM256-FP4 kernel for 64 tokens ([cases/mxfp4_moe_gluon_dim3072](../../cases/mxfp4_moe_gluon_dim3072.md) §8), or the DS256 kernel's, of which [cases/mxfp4_moe_gluon_dim6144](../../cases/mxfp4_moe_gluon_dim6144.md) §2, §7 show only two calls of its function and the byte packer |
| aiter's `biased_grouped_topk` as its own op (FlyDSL) | §7's selection: sigmoid plus fp32 correction bias, top-8 of 256, renormalized × 2.5; by sqrt(softplus) scores plus a bias in plain Triton: [cases/moe_router_sqrtsoftplus_shared_slot_triton](../../cases/moe_router_sqrtsoftplus_shared_slot_triton.md) |
| aiter's `fused_moe`, and expert-parallel MoE across the ranks of a group in one call (FlyDSL) | the MXFP4 expert GEMMs and layers of §7–§8: the FlyDSL `fused_moe` kernels are `per_1x32` only, 14 of 42 taking the 16 × 16 shuffled weights of §7–§8 |
| MLA attention over a paged KV pool with FlashMLA's API (FlyDSL), sparse attention of many query rows over CSR ranges with block-scaled e4m3 (HIP) | §11's gathered-row attention of one query token; since the library: [cases/dsa_sparse_mla_many_tokens_gluon](../../cases/dsa_sparse_mla_many_tokens_gluon.md) (a query per token over gathered rows), [cases/gated_attention_many_tokens_gluon](../../cases/gated_attention_many_tokens_gluon.md) and [cases/mla_causal_output_gate_gluon](../../cases/mla_causal_output_gate_gluon.md) (causal), [cases/paged_gqa_attention_triton_16_heads](../../cases/paged_gqa_attention_triton_16_heads.md) (up to 8 query tokens over a paged bf16 cache) |
| fp8 GEMM with per-token scales (FlyDSL at N 6288 × K 7168), `fp8_paged_mqa_logits`, per-row top-k over paged scores | nothing close |
| Batched bf16 GEMM (FlyDSL), the mHC residual-stream mixes (FlyDSL, HIP) | since the library: [cases/bmm_bf16_output_gate_gluon](../../cases/bmm_bf16_output_gate_gluon.md), [cases/group_quant_fp8_hip_and_gemm_epilogue_triton](../../cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md) §4, §5; the mHC sublayer boundary in plain Triton, [cases/mhc_boundary_partials_triton_hidden5120](../../cases/mhc_boundary_partials_triton_hidden5120.md) |

Price an uncovered size before you implement it: time the op's baseline at your size (a bf16 GEMM at N 16, K 128 took 1.924 µs at M = 1 *(field, E31)*).

For an fp8 block-scaled GEMM at another N or K, start from a ring whose slots do not grow with K (the 8-slot skeleton of [gemm](../gemm.md) §5): §5's N 7168 kernels stream 8 stages of 256 K through 4 A + 6 B LDS slots at M = 16 down to 3 + 3 at M = 64, 64–72 KiB *(field, E2)*. The N 3072 kernels at M = 16 and 32 do not carry over: they give each 128-K group its own LDS slot (48 and 49 KiB at K 1536) *(field, E2)*, about 224 KiB at K 7168 (estimated), above the 160 KiB a work-group may request ([gfx950 memory](../../hardware/gfx950/memory_and_sync.md) §4). Long-K evidence in plain Triton: the bf16 K 6144 GEMM ([gemm/small_m_gemm](../gemm/small_m_gemm.md) §5).

## 4. Techniques across the families

Counts are kernels of the 154 whose sources use the construct (text scan, comments excluded, dead branches included); Example names one kernel that uses it.

| Technique | Where (kernels) | Example | Read |
|---|---|---|---|
| `buffer_load` / `buffer_store` (`gl.amd.cdna4`): scalar base, 32-bit offsets | 137 kernels, every Gluon family | the 24-token DSA kernel, gated on the cache's size | [gluon/memory](../gluon/memory.md) §3 |
| async direct-to-LDS copies (`async_copy.buffer_load_to_shared`, `commit_group`, `wait_group`) | fp8 GEMM 24, DeepSeek 6, Qwen2 router 6 and experts 1, DSA 4, gated attention 3, MiniMax FP8 2; for the 8-token router's hidden tile it gained nothing over `gl.load`s through LDS, the weight's load layout changed with it *(field, E1)* ([tuning](../tuning.md) §5) | the N 3072 fp8 GEMM for M = 6144 | [gluon/memory](../gluon/memory.md) §8, §12 |
| padded LDS layouts (`PaddedSharedLayout`, `compute_efficient_padded_shared_layout`) | fp8 GEMM 14, MiniMax MXFP4 11, DSA 5, Qwen2 router 5, DeepSeek 4, gated attention 3, MiniMax FP8 2 | the N 3072 fp8 GEMM for M = 6144 | [gluon/memory](../gluon/memory.md) §9, [gluon/layouts](../gluon/layouts.md) §4 |
| `mfma_scaled` on e4m3 with `None` scales | fp8 GEMM 24 (each 128-K group's product multiplied by the fp32 block scales), MiniMax FP8 9, Qwen2 router + experts 4 | the N 3072 fp8 GEMM for M = 6144 | [gluon/mfma](../gluon/mfma.md) §2, [numerics](../numerics.md) §4 |
| `mfma_scaled` on e4m3 with `None` scales into a running accumulator | DSA 5 (the 64-head kernels) | the 24-token DSA kernel | [attention](../attention.md) §10 |
| `mfma_scaled` on e2m1 with e8m0 scales | MiniMax MXFP4 23, DeepSeek 19 | the MM256-FP4 kernel for 1 token | [gluon/mfma](../gluon/mfma.md) §2, §3, [numerics](../numerics.md) §3 |
| K groups folded into the MFMA rows at tiny M | all 8 fp8 GEMM kernels at M ≤ 8; the gate-up of the MM256-FP4 kernel for 1 token | the N 3072 fp8 GEMM for M = 1 | [gluon/mfma](../gluon/mfma.md) §8, [gemm](../gemm.md) §4 |
| `gl.inline_asm_elementwise` | 83, most in MiniMax MXFP4 (22) and DeepSeek (19) | the argmax step of the DS256 kernel for 2 tokens (§7) | [gluon/wave_ops](../gluon/wave_ops.md) §1, §2 |
| relaxed global integer atomics (tickets, job counters, bitmasks); LDS `atomic_scatter_*` | DeepSeek 12, MiniMax MXFP4 11, MiniMax FP8 6; LDS: Qwen2 experts 2, MiniMax FP8 1 | the MM256-FP4 kernel for 16384 tokens; the Qwen2 experts kernel for 64 tokens | [moe](../moe.md) §6, [numerics](../numerics.md) §8 |
| fixed-grid graph capture/replay | four MiniMax kernels (MM256-FP4 for 16384, for 8192 and for 2048–4096 tokens; MM64-FP8 for 1024–16384): replayed with new inputs accurately *(field, E24)*; other routings, worst-case sizing and the device early exit untested | the MM256-FP4 kernel for 16384 tokens | [authoring](../authoring.md) §8 |
| several roles in one grid, split by program id | DeepSeek 18 of 19, MiniMax MXFP4 19 of 23, MiniMax FP8 7 of 9, Qwen2 router + experts 4 of 4, gated attention 7 of 9; a finish branch in 6 Qwen3.5 GDN prefill kernels | the DS256 kernel for 1 token | [moe](../moe.md) §3 |
| a fixed-order merge launch instead of float atomics (bitwise outputs) | bf16 GEMM at N 2624 × K 6144, M 64 (a second kernel adds the six partials in order); DSA and gated attention | the 16-token DSA kernel | [attention](../attention.md) §2, [numerics](../numerics.md) §8 |
| program-id tile-order remaps: in a probe with eight readers per chunk, ids congruent mod 8 ran 1.76–2.17× faster than consecutive ones *(field, E18)*; at the library's sizes, below | fp8 GEMM, bf16 GEMM, DeepSeek and MiniMax kernels; the N 2624 × K 6144 bf16 GEMM streams a contiguous N run per XCD and staggers K phases | the N 3072 fp8 GEMMs for M = 1 and M = 16 | [gluon/memory](../gluon/memory.md) §14, [../../gemm/schedule_and_locality.md](../../gemm/schedule_and_locality.md) §2 |
| fp32- or fp64-accurate products | MiniMax routers *(field, E28, E29)*; Qwen2 router + experts at 1–32 tokens, fp64 router products *(field, E30)*; GDN prefill state algebra in fp32, whose error on cancellation inputs reached 721–1192 times a GPU fp32 recurrence's *(field, E30)*. Finite inputs, no general accuracy guarantee | the Qwen2 router + experts kernel for 32 tokens | [numerics](../numerics.md) §5 |
| fused e4m3 quantization of an output or GEMM input | 68 kernels: gated attention, GDN decode and prefill, MiniMax FP8, the Qwen2 experts and router + experts | the Qwen3.5 GDN kernel for 8 rows | [numerics](../numerics.md) §2 |
| `enable_fp_fusion=False` on launches | 42: DeepSeek 19, Qwen3.5 GDN prefill 11, Qwen3-Next GDN prefill 11, DSA 1 | the DS256 kernel for 2 tokens | [numerics](../numerics.md) §6, [tuning](../tuning.md) §9 |
| `llvm_fn_attrs`; `amdgpu-ieee` only in the Qwen2 routers | 26 | the Qwen2 router for 256 tokens | [tuning](../tuning.md) §9 |
| no MFMA at all | 22: GDN decode 18, gated attention at 1–2 rows 2, RMSNorm 2 | the Qwen3.5 GDN kernel for 2 rows | [gluon/mfma](../gluon/mfma.md) §2, [gdn](../gdn.md) §1 |

**Remaps timed at the library's sizes.** Changing only the tile order (B) against the library's (A), 4 balanced AB/BA pairs per size: every B sample was slower at seven GEMM and MoE sizes, by a paired-resolved ≥ 1% at five, most at N 3072 / K 1536, M 64 (mean B/A 1.11993) *(field, E23)*. A `pid % 8` XCD map only estimates locality: some faster orders put a weight tile's readers on fewer XCDs but fill more bytes, and no L2 counter was read. At N 3072 / K 1536, M = 256, dropping a permutation was faster (B/A 0.97012) with a 1 GiB read before each call *(field, E23)* and 1.1% slower with operands in cache *(field, E34)*. Pair signs alone prove neither a difference nor equivalence: two sizes stayed unresolved at 12 pairs *(field, E23)*.

In the compiled-cache records *(field, E2)*: transposing LDS reads (`ds_read_b64_tr_b8`) only in DSA, gated attention, DeepSeek and MiniMax MXFP4; global or buffer atomics only in DeepSeek, MiniMax FP8 and MiniMax MXFP4.

## 5. fp8 block-scaled GEMM

[cases/a8w8_gluon_n3072_n7168](../../cases/a8w8_gluon_n3072_n7168.md). Op card: [../../gemm/INDEX.md](../../gemm/INDEX.md); Triton side: [gemm](../gemm.md).

## 6. Plain Triton: bf16 GEMM at M ≤ 64 and RMSNorm

[cases/bf16_triton_small_m](../../cases/bf16_triton_small_m.md) (bf16 GEMM) and [cases/rmsnorm_triton_hidden6144](../../cases/rmsnorm_triton_hidden6144.md) (RMSNorm and add + RMSNorm). Why plain Triton fits them: [authoring](../authoring.md) §2.

## 7. DeepSeek-V2 / GLM MXFP4 MoE

[cases/mxfp4_moe_gluon_dim6144](../../cases/mxfp4_moe_gluon_dim6144.md). Triton side: [moe](../moe.md); op card: [../../moe/INDEX.md](../../moe/INDEX.md).

## 8. MiniMax-M2 MXFP4 MoE

[cases/mxfp4_moe_gluon_dim3072](../../cases/mxfp4_moe_gluon_dim3072.md). Triton side: [moe](../moe.md).

## 9. MiniMax-M2 FP8 MoE

[cases/fp8_moe_gluon_dim3072](../../cases/fp8_moe_gluon_dim3072.md). Triton side: [moe](../moe.md).

## 10. Qwen2-MoE: router, fp8 experts, fp8 router + experts

[cases/moe_router_experts_gluon_dim4096](../../cases/moe_router_experts_gluon_dim4096.md). Triton side: [moe](../moe.md).

## 11. DSA sparse MLA, one query token per sequence

[cases/dsa_sparse_mla_gluon](../../cases/dsa_sparse_mla_gluon.md). Triton side: [attention](../attention.md) §3–§5.

## 12. Qwen3.5 gated attention, one query token per sequence

[cases/gated_attention_gluon](../../cases/gated_attention_gluon.md): rewritten for the kernels that replaced the library's nine; of the nine it keeps, under Earlier kernels, the speedups and a summary of the compiled resources. Triton side, measured on the nine: [attention](../attention.md) §6–§11, [gated-attention launches](../attention/gated_attention_launches.md). Many query tokens per sequence: [cases/gated_attention_many_tokens_gluon](../../cases/gated_attention_many_tokens_gluon.md).

## 13. GatedDeltaNet, one token per sequence step

[cases/gdn_step_gluon](../../cases/gdn_step_gluon.md). Triton side: [gdn](../gdn.md) §2–§6.

## 14. GatedDeltaNet, chunked sequences of many tokens

[cases/gdn_chunked_gluon](../../cases/gdn_chunked_gluon.md). Triton side: [gdn](../gdn.md) §7–§12.

## Evidence

On the library's 154 kernels unless a line says otherwise; "the ruler" is [tuning](../tuning.md) §1's.

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (router split-K: N=3), the ruler on one GPU, copy and original alternated, 4 rounds per arm] copies of library kernels with one constant changed, ratio of the copy's speedup to the original's: gated attention, 32 rows, KV splits 16 → 8 0.63, 16 → 32 0.95 (the head tile following the split count, 16 → 8 rows in both); Qwen2 router, 256 tokens, split-K 4 → 2 0.75 (9.91 → 13.29 µs a call), 4 → 8 0.97 (9.97 → 10.25 µs, all 4 copy runs below all 4 originals), repeated at 0.748 / 0.967 and 0.749 / 0.961; Qwen2 router, 8 tokens, hidden tile by `gl.load` converted through LDS instead of async copies (the weight's load layout changing with it): 8.447 → 8.45 µs, ratio 0.99; fp8 GEMM N 3072, M 16, K groups prefetched 5 → 3 0.87, 5 → 4 1.00, 5 → 7 1.00 (time ratio 7/5 0.9998 and 0.9968 in two runs); DSA 24 tokens, KV splits 8 → 4 alone: the build failed, a `CompilationError` in the split kernel (`NameError: cache_shared is not defined`) in all 4; MM256-FP4, 1 token, gate fold 4 → 1 alone: the kernel crashed, exit −11, in all 4
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, every kernel built and run once, each with its own `TRITON_CACHE_DIR`, on 4 GPUs; the cached `.amdgcn` and `.json` read] `num_warps`, `waves_per_eu`, VGPR (`.vgpr_count`, AGPRs included), AGPR, LDS, spills, MFMA opcodes and the count of every opcode (loads, stores and atomics included, buffer loads into LDS apart) of every kernel function of the library (a `@gluon.jit` or `@triton.jit` def of a kernel's sources) compiled while running each of the library's 154 kernels once: 897 compiled-cache records among 1709 compiled kernels, one per compilation, not deduplicated; N 3072 fp8 GEMM LDS 9, 9, 12, 36, 48, 49 KiB at M 1, 2, 4, 8, 16, 32; N 7168 at M 16, 32, 64 64.0, 66.1, 72.0 KiB; MM64-FP4 at 2048, 4096, 6144, 8192, 16384 tokens: 0 atomic instructions (global, buffer, flat, ds), popcounts (`s_bcnt`) 4, 2, 4, 8, 8; every GDN prefill kernel (26) holds `v_mfma_f32_16x16x32_bf16` and `v_mfma_f32_16x16x4_f32`; 45 GDN decode compiled kernels, 0 MFMA; RMSNorm loads with the nt bit, stores sc0 sc1 only, 16 B of LDS (all 154 Triton kernels)
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, stored speedup against the op's baseline] fp8 GEMM: lowest 1.114 at N 7168, M 128, highest 1.840 at N 7168, M 8, in two runs of the ruler (fp8 block-scaled GEMM, N 7168 × K 2048)
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, as in E3] RMSNorm 1.006 at 4 tokens to 1.212 at 2048, 1.006–1.024 at 3–64 tokens; add + RMSNorm 1.024 at 8 tokens to 1.093 at 256, in another run; a later run of the ruler: RMSNorm 1.023–1.029 at 3–18 tokens and 1.040 at 64 (hidden size 6144)
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, as in E3] DeepSeek-V2 MXFP4 MoE: lowest 1.030 at DS256, 128 tokens, highest 2.186 at DS256, 2 tokens, in two runs of the ruler (model dim 6144, 256 routed experts, aiter's 16 × 16 shuffled weights)
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, as in E3] DSA sparse MLA decode, both in one run: lowest 1.030 at 64 heads, 8 tokens, highest 2.188 at 64 heads, 24 tokens (64 heads, cache rows of 576 values, top-k 2048)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, as in E3] the 9 Qwen3-Next GDN decode kernels, one later run of the ruler: 1.151 (the replicated-lane kernel, 256 rows) to 3.350 (the 32-row kernel); best kernel per size 1.457 at 256 rows (the table-driven kernel) to 3.350; per-size kernel against the table-driven one at 1, 2, 4, 8, 16, 32, 64 rows: 2.443 / 2.390, 2.538 / 2.450, 2.370 / 2.370, 2.506 / 2.479, 3.222 / 3.101, 3.350 / 3.091, 2.462 / 2.401; at 128 and 256 rows the one-owner kernel 1.782 and 1.425, the replicated-lane kernel 1.466 and 1.151, the table-driven kernel 1.755 and 1.457 (8 value heads, key and value dim 128, conv dim 2048)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, probe kernels reading one 4.5 GiB uint8 tensor with `buffer_load` and with `gl.load`] `buffer_load` returns the data up to byte 2147483645 and 0 from byte 2147483646 = 2^31 − 2 on (also at 2^31, 2^31 + 64, 2^31 + 4096 and 2^32 − 1), where `gl.load` returns the data; the descriptor is built with `num_records` 0x7ffffffe (a probe, not a library kernel)
- E18 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, a Gluon probe of 2048 programs × 4 warps reading bf16 chunks with `buffer_load`, a 1 GiB read before each launch, median of 9 launches per round, 3 rounds alternating consecutive ids and ids congruent mod 8] 8 readers per chunk, consecutive over congruent time per round: 64 KB 1.76–1.82 (21.3–21.6 against 11.7–12.1 µs), 512 KB 2.07–2.17 (154.4–160.5 against 74.1–76.8 µs); one reader per chunk (the congruent map a stride-8 permutation): median ratio over the rounds 1.005, 1.012 and 0.980 by run, 25.2–26.0 against 25.4–25.9 µs (a probe, not a library kernel)
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 GPU run; CPU under Triton 3.7.0, compile only] a copy of the kernel requiring Triton `>=3.9` under 3.8.0, the requirement checked before the build: the run stops with no matching toolchain, no traceback, no size timed and no copy built, and M = 6144 stays with the original kernel; requiring `>=3.8`: one size timed, one build; under 3.7.0 a `>=3.8` requirement is reported unmet, and without it the kernel fails to compile on a missing helper; no GPU run under 3.7 (fp8 GEMM N 3072 / K 1536, M = 6144)
- E20 [2026-11, CPU (target gfx950), Triton 3.8.0, N=1, each kernel's `run` replayed on the host with its launches recorded, no GPU] the 24 fp8 GEMM sizes one launch each, the N 3072 kernel for M = 6144 rejecting independently strided A and B; at the 89 MoE sizes of 58 kernels the gate-up launch, its grid and the source of its W1; the baselines' calls: MiniMax-M2 routers `tgemm.mm` with the first operand cast to fp32, then `moe_fused_gate` and `fused_moe` at `per_1x32` (MXFP4) or `per_128x128` (FP8); GDN decode a conv update, the recurrence, the norm and the quantization; GDN prefill `causal_conv1d_fn`, `fused_gdn_gating`, `chunk_gated_delta_rule`, the norm and the quantization (`per_token_group_quant_fp8` in Qwen3.5)
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one input set per size, the router launch's projection sampled against `math.fsum` with a tolerance per sample, its ISA read; not timed] 58 MiniMax-M2 router projections (hidden bf16 [M, 3072], weight fp32 [256, 3072], M from 1 to 16384): all 8520 sampled comparisons within tolerance, none non-finite; by subset (overlapping): MXFP4 1–16 tokens 10 sizes / 492 comparisons, MXFP4 1024–16384 12 / 912, FP8 1–16 10 / 180, FP8 32–256 8 / 3456, bf16-MFMA routers 18 / 1896; no MFMA in the routers at 1–16 tokens; bf16 MFMA in the MM64-FP4 kernels for 2048, 4096, 6144, 8192 and 16384 tokens, the MM256-FP8 kernels for 256 and for 1024–16384, and the MM64-FP8 kernels for 128–256 and for 1024–16384; fp32 MFMA in every other router above 16 tokens; the three bf16 terms of the MM64-FP4 routers checked on samples, the FP8 routers' inline terms not (MiniMax-M2 MoE kernels)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 run, the ruler with a separate compile cache per arm, 4 balanced AB/BA pairs per size (12 at N 3072 M 1 and M 16 and at N 7168 M 2), 95% t interval of the paired mean ratio] B is A with only the tile order changed: 12 sizes, 58 kernels compiled, no accuracy finding; mean B/A and intervals per size as tabled in §4; N 3072 M 256 B/A 0.97012 (6.0875 → 5.906 µs, interval 0.9689–0.9713); N 7168 M 64 B/A 0.99305 (0.9856–1.0005), inside ±1.5%; N 3072 M 1 1.00434 (0.9895–1.0196) and M 16 1.00803 (0.9953–1.0211), unresolved against ±1.5% and ±1.3%; N 7168 M 2 1.02350 (1.0101–1.0372); tile maps under `pid % 8` estimated on CPU, no L2 counter read (fp8 GEMM and DeepSeek-V2 MoE kernels)
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, each kernel captured into a CUDA graph, replayed and checked for accuracy; eager launches recorded by the profiler] MM256-FP4 for 16384, for 8192 and for 2048–4096 tokens and MM64-FP8 for 1024–16384: captured graphs replayed with new inputs, accurate; eager grids identical at two input sets, 6, 6, 6 and 8 launches; other routings, worst-case sizing and the device early exit not tested
- E25 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the library's routers run 20 times on equal inputs with ties in every row] Qwen2-MoE routers at 8–256 tokens (five kernels): projection grid 256 programs; outputs bitwise identical over the 20 repeats; ids the top-10 of the stored bf16 logits, lower id first on ties; softmax weights within 2.3e-8 of those 10 logits; 2232 and 4096 tokens and once-rounded split sums not tested
- E28 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per input, complete router logits of the library kernel, of a GPU fp32 matmul (IEEE fp32 MFMA, no TF32) and of an fp64 matmul on the same inputs] MM64-FP4 at 2048 and at 4096 tokens and MM256-FP4 at 1024, 4 input distributions × 8 seeds each: the kernel's L2 error against fp64 no larger than the fp32 matmul's in 96 of 96 inputs, its max-abs error in 93 (MiniMax-M2 MXFP4 MoE kernels)
- E29 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per input, as in E28] 13 router branches at selected sizes (among them the VALU routers of MM256-FP8 at 1, 2, 4 and 16 tokens, the fp32 MFMA of MM256-FP8 at 32 and of MM256-FP4 for 2048–4096, for 6144 and for 8192 tokens, the bf16 three-term MFMA of MM64-FP4 for 6144 and for 8192 and of MM256-FP8 and MM64-FP8 for 1024–16384), a seed-0 random and a cancellation input each (26 inputs), plus two inputs built with nonzero weight residuals; on the 26 the kernel's error against fp64 no larger than the fp32 matmul's in L2 on 25 (the cancellation input of MM256-FP4 for 6144 tokens 1.0000934×), in max-abs on 23 (the cancellation inputs of MM256-FP4 for 2048–4096, for 6144 and for 8192 tokens 1.0319×, 1.0018×, 1.0451×), element by element on 3; in the two residual inputs (MM64-FP4 at 6144 and at 8192 tokens) 16 flags and 256 residual entries set, the fp64 correction ran, logits 0 without it and 2^-23 with it, equal to fp64 and to the fp32 matmul: error 0 on both (MiniMax-M2 MoE kernels)
- E30 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the library kernels on their ops' input sets; for GDN prefill also a GPU fp32 eager recurrence and an fp64 one on the same inputs] Qwen2-MoE router + experts at 1, 2, 4 and 32 tokens: all 32 SQNR comparisons passed, the once-rounded bf16 logits matched at 1–4 tokens and the fp64 MFMA router partials at 32 had zero measured error; GDN: all 168 recorded accuracy comparisons passed; GDN prefill delta state of the Qwen3.5 kernels for 512 tokens in 2 sequences and for 8193 in 5, a random and a cancellation input each: within a preset limit of 4 × the fp32 recurrence's error + 4 × eps32 × the fp64 norm only on the random input at 512 in 2 (L2 error 1.75 and max-abs 1.93 times the fp32 recurrence's), the random input at 8193 in 5 over it in max-abs only (4.69 and 37.3 times); on the cancellation inputs L2 and max-abs error 721 and 6116 times the fp32 recurrence's at 8193 in 5, 1192 and 9171 times at 512 in 2; all four accuracy checks passed
- E31 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=12 timing blocks, the op's baseline timed at the size] bf16 GEMM at N 16, K 128, shapes with no library kernel: 1.924 µs at M = 1, 2.787 µs at M = 64
- E32 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the finish of the Qwen3.5 GDN prefill kernel for 16384 tokens in 2 sequences of up to 10000, on random bf16 groups against an fp32 mirror of the reference quantization] 100000 groups of 1 × 128: 0 scale and 0 code mismatches in each of two runs
- E33 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 repeats, `buffer_load` over a 4.25 GiB uint8 tensor from three scalar bases, `num_records` 0x7ffffffe] `_ubyte` and `_ushort` returned data up to byte 2^31 − 3, `_dword` and `_dwordx4` up to 2^31 − 5 and 0 from 2^31 − 4, a `dwordx4` across that edge its first 12 bytes; no width read data at or above 2^31 − 2; the edge moved with the scalar base (a probe, not a library kernel)
- E34 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=15 rounds, CUDA events over a graph of 20 back-to-back calls (operands in cache), orders rotated] the fp8 GEMM N 3072 × K 1536 at M 256 with `pn` (B) against `pn ^ (pm * 2)` (A): B/A 1.011 (interval 1.004–1.017); B bitwise equal to A
