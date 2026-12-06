---
title: "A delivered kernel under the bar at some sizes: the weak sizes of the case pages' kernels and the cause each page states"
kind: pattern
signals: ["a stored or timed speedup under 1.0, or from 1.0 to under 1.05, at some sizes of a delivered kernel",
  "the weak sizes form a run: one path, the sizes after a table threshold, the smallest or the largest sizes",
  "the stored kernel time steps between two neighbouring sizes, or stays flat while the speedup moves"]
ops: [gemm, moe, fused_moe, attention, mla, topk]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1: every number is copied from the case page cited beside it, mostly stored with a delivered kernel, one run each"
sources:
  - cases/a8w8_n3072_k5120_m1_16384.md
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_shuffled_b_n6144_n2048.md
  - cases/a8w8_small_n_large_k.md
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_hip_weight_stream_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bf16_n2560_k5120_whole_k_strip.md
  - cases/bf16_n3648_k7168_tile_classes.md
  - cases/biased_topk_eager_host_time.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/dsa_sparse_mla_gluon.md
  - cases/fp8_moe_gluon_dim6144.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fp8_paged_mqa_logits_32_heads.md
  - cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md
  - cases/fused_moe_interleave_swiglu_hidden7168.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md
  - cases/fused_moe_situv2_a4w4_dim3584.md
  - cases/fused_moe_situv2_a8w4_dim3584.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/fused_moe_top1_shuffled_16x16_dim4096.md
  - cases/gdn_chunked_gluon.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
  - cases/kda_chunked_flydsl.md
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
  - cases/paged_gqa_attention_triton_16_heads.md
  - cases/rmsnorm_triton_hidden6144.md
  - cases/topk_page_slots_radix_select.md
---

# A delivered kernel under the bar at some sizes

Each row is what a case page says about the sizes where its kernel is slower than the baseline or within a few
percent of it; causes are ordered by how many pages state them. **stored**: stored with the delivered kernel, one
run. **measured**: timed on the case page's ruler. **read**: read from the source, not timed.

## Symptom

- A delivered kernel's speedups are under 1.0, or from 1.0 to under 1.05, at some sizes. Case pages count a size as
  won from 1.05 (earlier ones from 1.03: S30, S19), per size, not on the mean (S37).
- The weak sizes form a run: one path of the entry, the sizes after a table threshold, the smallest or largest m.
  The stored kernel time steps between two neighbouring sizes, or stays flat while the speedup falls.

## Likely causes

**1. A launch, a weight repack or host work in every call that the baseline does not pay.** Count the launches a
size issues in the source: the weak sizes are on that path.

| Kernel | Sizes | What the page says | Case |
|---|---|---|---|
| bf16 GEMM, N 2624–6144 × K 2048–6144, FlyDSL | every size above the m ≤ 2 path | a pack kernel rewrites the whole `b` every call: 0.250–0.996; the pack alone is 56–64% of the call at m 16 (measured) | [cases/bf16_glm52_wide_n](../cases/bf16_glm52_wide_n.md) § Counter-signals (S1) |
| bf16 GEMM, N 32–256 × K 6144 | N 128 at m ≥ 8; N 256 and N 32 at m 16–1024 | 0.490–1.012 in the earlier run: split-K paths, most first packing `b` every call (measured) | [cases/bf16_glm52_narrow_n](../cases/bf16_glm52_narrow_n.md) § Counter-signals (S2) |
| bf16 GEMM, N 1024 × K 4096 | m 4, 512, 1024, 2048 | packs the whole 8 MiB `b` in a second launch: 0.584–0.973 (measured); the file's one-launch rows are unreachable (read) | [cases/bf16_k4096_splitk_hgemm](../cases/bf16_k4096_splitk_hgemm.md) § Counter-signals (S3) |
| MXFP4 fused MoE, hidden 6144, 257 experts, inter 256, the kernel for every token count | 4, 16, 128, 512, 1024 tokens | weights and scales repacked every call, two extra launches: 0.137–0.431 (measured) | [cases/fused_moe_shuffled_16x16](../cases/fused_moe_shuffled_16x16.md) § Counter-signals (S4) |
| MXFP4 fused MoE, one expert a token, 256 experts, hidden 4096 | 8, 16, 32, 64 tokens; 256–1536 | 0.796–0.868 (stored): every workgroup first runs a counting sort of all rows (read); 1.005–1.042 at 256–1536 on three launches (stored). Not the tile height at 1024 tokens (measured) | [cases/fused_moe_top1_shuffled_16x16_dim4096](../cases/fused_moe_top1_shuffled_16x16_dim4096.md) § Counter-signals (S5) |
| MXFP4 fused MoE, clamped SwiGLU on bf16 activations, hidden 6144, 128 experts, top-4, inter 768 | 24–248 tokens | 0.899–0.994 (stored): four launches, the last reading back every route's fp32 outputs; 16-row tiles for 0.75–7.75 routes an expert (read; routes estimated); which stage loses the time was not timed | [cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4](../cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md) § Counter-signals (S6) |
| MXFP4 fused MoE, SiTUv2 on MXFP4 activations, hidden 3584, 896 experts, top-16 | 18–56 tokens (not 50); 10 counts from 165 to 250 | 1.028–1.049 (stored): from 20 tokens a head launch, then two GEMM launches; 18 is a folded size, two launches, no cause named (read) | [cases/fused_moe_situv2_a4w4_dim3584](../cases/fused_moe_situv2_a4w4_dim3584.md) § Counter-signals (S7) |
| Top-2048 of 310,080 scores, HIP | 1, 6, 7, 12, 16 sequences | 1.004–1.048 (stored): every call allocates scratch, memsets it and launches four kernels; the 1.004 at 16 sequences is the baseline's (§ Rule out first) | [cases/topk_page_slots_radix_select](../cases/topk_page_slots_radix_select.md) § Counter-signals (S8) |
| DeepSeek-V2 MoE layer in Gluon, fp8 experts, dim 6144 | 64, 128 tokens (inter 256) | 0.956, 1.047 (stored): six launches, tiles sized past the routes (read); which cost the time was not timed | [cases/fp8_moe_gluon_dim6144](../cases/fp8_moe_gluon_dim6144.md) § Counter-signals (S9) |
| Biased top-16 of 896 experts, FlyDSL | 2732, 16384 tokens, called eagerly | 0.18× and 0.68× of aiter: an `@flyc.jit` launcher's host work, which graph-replay speedups do not see (measured) | [cases/biased_topk_eager_host_time](../cases/biased_topk_eager_host_time.md) § Counter-signals (S10) |

**2. A tile, schedule or table row sized for the largest size of its range.** Smaller sizes compute padding rows or
launch a part-filled grid: the kernel's time steps at the range's first size and stays nearly flat across it. In a
MoE compare top-k × tokens / experts with the tile's rows (also S6 and S9; for S5 the tile height was not the cause).

| Kernel | Sizes | What the page says | Case |
|---|---|---|---|
| bf16 GEMM, N 3648 × K 7168, tile classes by m | m 165–190, 260–285; m 17–30; m 48–120 | the first sizes of a split-K class read 0.933–0.987, the time stepping at m 165 and 260; the 32-row strip 0.82–0.971; m 48–120 0.884–1.031, no cause named (stored) | [cases/bf16_n3648_k7168_tile_classes](../cases/bf16_n3648_k7168_tile_classes.md) § Counter-signals (S11) |
| bf16 GEMM, N 6144 × K 30720, K split 8 ways | m 1–64 | 0.98–1.047: one 64-row tile per column block whatever m, then the fold as a second launch (stored) | [cases/k3_bf16_splitk_wide_n](../cases/k3_bf16_splitk_wide_n.md) § N 6144 × K 30720 (S12) |
| bf16 GEMM, N 6144 × K 4096, a column strip of `b` per workgroup, m 6–96 | m 36–48; m 66–78 | 0.993–1.024 (stored): the time steps with the table row, few live rows per tile (read) | [cases/bf16_glm52_wide_n](../cases/bf16_glm52_wide_n.md) § Counter-signals (S1) |
| Latent MoE layer in Gluon, dim 7168, schedules for 32, 64, 128 and 256 rows | 130–224 tokens | 1.024–1.049 (stored, not a paired comparison): a count between two schedules is padded to the next | [cases/mxfp4_latent_moe_gluon_dim7168](../cases/mxfp4_latent_moe_gluon_dim7168.md) § Counter-signals (S13) |
| Expert-parallel MXFP4 MoE on 8 GPUs, the persistent kernel for 1024–8192 tokens | 1024, 4096 tokens a GPU | 0.975 and 0.998 (stored): one configuration, that of the 8192-token capacity, at every count (read) | [cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8](../cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md) § Counter-signals (S14) |
| GatedDeltaNet over chunked sequences in Gluon, Qwen3.5 | 8193 tokens in 5 sequences; 4097 in 3 | 0.997 and 1.029 (measured): the value strip gives the sequential launch 160 and 192 programs | [cases/gdn_chunked_gluon](../cases/gdn_chunked_gluon.md) § Counter-signals (S15) |
| fp8 GEMM with per-row scales, N 6288 × K 7168, 8-wave tiles | m 1049, 1244 | 0.937 and 0.898 (stored): past `m <= 1024`, a tile sized for m 2048 (read) | [cases/a8w8_per_row_scales_n6288_k7168_m8_8192](../cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md) § Counter-signals (S16) |
| MXFP4 fused MoE, hidden 4096, 513 experts, top-11, inter 512 | 4, 8 tokens | 0.998 and 0.973 (stored): a 16-row tile for 1–8 live rows, stage 2 over 768 workgroups for 44 blocks (read) | [cases/fused_moe_shuffled_16x16_dim4096_experts513_top11](../cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md) § Counter-signals (S17) |
| MXFP4 fused MoE under an expert mask, 32 of 257 experts local, top-2 | 16384, 16432, 20480 tokens | 1.014–1.029 where an expert's rows pass one 128-row tile; the time steps there (stored) | [cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2](../cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md) § Counter-signals (S18) |

**3. The largest m of the kernel's table:** one large unsplit tile per workgroup, or a persistent grid. Most pages
name what runs there and no cause.

| Kernel | Sizes | What the page says | Case |
|---|---|---|---|
| bf16 GEMM, N 7168 × K 1536, 3584, 4224 | m 16384; K 4224 also m 2732 | 0.935–0.999 at m 16384 on the persistent 256×256 grid, 1.020 at m 2732 (one run) | [cases/k3_bf16_band_stream](../cases/k3_bf16_band_stream.md) § Counter-signals (S19) |
| bf16 GEMM, N 6016–8448 × K 7168 and N 7168 × K 35840 | m 9397, 16384; N 8448 m 2732, 9397; K 35840 also m 80, 893 | 0.875–1.025 (one run); at K 35840 the final kernel is slower than the starting one at m 893 and 16384 | [cases/k3_bf16_splitk_wide_n](../cases/k3_bf16_splitk_wide_n.md) § Counter-signals (S12) |
| bf16 GEMM, N 1280 and N 1536 × K 7168 | m 9397; N 1536 also m 16384 | 0.956–0.976 on unsplit grids (one run) | [cases/k3_bf16_splitk_narrow_n](../cases/k3_bf16_splitk_narrow_n.md) § Counter-signals (S20) |
| bf16 GEMM, N 3648 × K 7168 | m 3000 and up | 0.969–1.041, seven of ten under 1; the m 4096–7688 kernels 0.925–1.071 (stored) | [cases/bf16_n3648_k7168_tile_classes](../cases/bf16_n3648_k7168_tile_classes.md) § Counter-signals (S11) |
| bf16 GEMM, N 2048 × K 2048; N 6144 × K 1536 | m 2048, 4096; m 4096 | 1.071 and 1.041; the N 6144 row read 0.982 and is not kept (measured) | [cases/bf16_large_m_whole_k_tiles](../cases/bf16_large_m_whole_k_tiles.md) § Counter-signals (S21) |
| bf16 GEMM, N 2560 × K 5120 | m ≥ 4096 | large tiles only tie; 5% slower at m 16384 (measured) | [cases/bf16_n2560_k5120_whole_k_strip](../cases/bf16_n2560_k5120_whole_k_strip.md) § Counter-signals (S22) |
| fp8 block-scaled GEMM, N 1024 × K 4096 | m 4096 | 0.966, below 1.0 in each of five runs, the unsplit 64×128 body on 512 workgroups (measured) | [cases/a8w8_small_n_large_k](../cases/a8w8_small_n_large_k.md) § Counter-signals (S23) |
| fp8 block-scaled GEMM, N 4096 × K 4096 and K 1024 | m 4096 | 0.79 and 0.73 of aiter 0.1.30's speed (measured; see `../pitfalls/speedup_from_another_ruler.md`) | [cases/a8w8_n4096_k_sweep](../cases/a8w8_n4096_k_sweep.md) § Counter-signals (S24) |
| Attention residual with a separate prefix output, 1–4 bank rows | 8192, 16384 tokens | 0.659–0.983 (stored): one workgroup per token past 128 tokens, each loading the weights again | [cases/attn_residual_prefix_out_hidden7168](../cases/attn_residual_prefix_out_hidden7168.md) § Counter-signals (S25) |
| fp8 block-scaled GEMM, N 3072 × K 5120 | large m | where the baseline's tuned row already names the 8-wave kernel, a port of it only ties | [cases/a8w8_n3072_k5120_m1_16384](../cases/a8w8_n3072_k5120_m1_16384.md) § Counter-signals (S40) |

**4. The plan table: a switch between two neighbouring sizes, or a size with no row of its own.** The weak run
starts or ends at a literal of the table, or the size takes a default plan or the baseline's library. Read the
table's keys against the weak sizes and the stored time on both sides of a key.

| Kernel | Sizes | What the page says | Case |
|---|---|---|---|
| GQA attention over a paged bf16 KV cache in Triton, 7 query tokens under a 2047-token window; one query token | batch 98–122; batch 39–98 | 0.86–0.886: at batch 98 the table halves the segments and the producer grid (not timed against 4 segments). One token: every stored size from batch 78 up under 1.05 (stored) | [cases/paged_gqa_attention_triton_16_heads](../cases/paged_gqa_attention_triton_16_heads.md) § Counter-signals (S31) |
| MXFP4 fused MoE under an expert mask | 896, 1024–1280 tokens | 1.031–1.049, the last sizes of the 16-row plan; 1.098 after the switch to 32-row tiles at 1344 (stored) | [cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2](../cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md) § Counter-signals (S18) |
| fp8 block-scaled GEMM, N 65536 × K 1536 | m 32 | 1.026: the skinny path widens to 128 columns, but 64 columns recovers only about 2% (measured) | [cases/a8w8_n4096_k_sweep](../cases/a8w8_n4096_k_sweep.md) § Counter-signals (S24) |
| bf16 GEMM, N 8448 × K 7168, the tile-class entry | m 385–480 | 0.639–0.654 (1.228 at m 384): the class table ends at 384 and larger m gets the default configuration (stored; read) | [cases/k3_bf16_splitk_wide_n](../cases/k3_bf16_splitk_wide_n.md) § Counter-signals (S12) |
| bf16 GEMM, N 2304 × K 1536, N 3072 × K 512, N 7168 × K 768, the entry of m 4624–16384 | m 4624–7688 | 0.342–0.525: no row for these m, the default configuration runs (stored; read) | [cases/bf16_large_m_whole_k_tiles](../cases/bf16_large_m_whole_k_tiles.md) § Counter-signals (S21) |
| bf16 GEMM, N 6144 × K 30720 | m 209–224; m 2856–32768 | an m missing from the tables runs `torch.matmul`: 0.996–1.002 (stored) | [cases/k3_bf16_splitk_wide_n](../cases/k3_bf16_splitk_wide_n.md) § N 6144 × K 30720 (S12) |
| bf16 GEMM, N 6144 × K 1536 | m 2048 | calls `torch.matmul`: 0.999; no FlyDSL configuration beat it (measured) | [cases/bf16_large_m_whole_k_tiles](../cases/bf16_large_m_whole_k_tiles.md) § Counter-signals (S21) |
| Kimi Delta Attention's recurrence over many tokens, FlyDSL | 1024, 2048, 3000 tokens | none under 1.05, but a count off the plan table runs the default plan: 1.074 at 1024 tokens against 1.776 at 1536 (stored) | [cases/kda_chunked_flydsl](../cases/kda_chunked_flydsl.md) § Counter-signals (S32) |
| Sparse MLA in Gluon, 8 heads, one query token a sequence, 12–248 tokens | 232–248 tokens | 0.983–1.005 (stored): above 128 tokens the plan halves the splits and the kernel's time steps; the baseline does not (read; estimated) | [cases/dsa_sparse_mla_gluon](../cases/dsa_sparse_mla_gluon.md) § Counter-signals (S41) |

**5. Small m with K unsplit, or split only inside the workgroup, on fewer workgroups than CUs.** Count the
workgroups against the 256 CUs (`low_cu_utilization.md`).

| Kernel | Sizes | What the page says | Case |
|---|---|---|---|
| bf16 GEMM, N 512 × K 4096; N 1024 × K 4096 | m ≤ 64; m 8–32 | 0.793–0.980: K split inside the workgroup on 32–128 workgroups; N 256 with K split across workgroups read 1.036–1.130 (measured; "two kernels in one run, not a rule") | [cases/bf16_k4096_splitk_hgemm](../cases/bf16_k4096_splitk_hgemm.md) § Counter-signals (S3) |
| fp8 block-scaled GEMM, N 4096 × K 512; K 1024 | m ≤ 128; m 1, 2, 32–1024 | 0.809–1.005: K split nowhere, 64 workgroups at m ≤ 16 (measured) | [cases/a8w8_n4096_k_sweep](../cases/a8w8_n4096_k_sweep.md) § Counter-signals (S24) |
| bf16 GEMM, N 1536 × K 128 | m ≤ 112 | 1.010–1.038 over two runs: a one-wave tile on 96 workgroups (code read) | [cases/k3_bf16_short_k_large_m](../cases/k3_bf16_short_k_large_m.md) § Counter-signals (S26) |
| bf16 GEMM, N 32–256 × K 6144 | m 1; N 32 at m 2 | 0.993–1.002 in every kernel (measured) | [cases/bf16_glm52_narrow_n](../cases/bf16_glm52_narrow_n.md) § Counter-signals (S2) |
| fp8 block-scaled GEMM with a row-major a_scale, N 4096 × K 256 and K 512 | m 1 | 0.989–1.033 over five runs (measured) | [cases/a8w8_row_major_a_scale](../cases/a8w8_row_major_a_scale.md) § Counter-signals (S27) |
| Sparse MLA in Gluon, 8 heads, one query token a sequence | 12, 24 tokens | 0.722 and 0.872 (stored): 48 and 96 working programs for 256 CUs, time flat from 12 to 48 tokens (read; estimated) | [cases/dsa_sparse_mla_gluon](../cases/dsa_sparse_mla_gluon.md) § Counter-signals (S41) |

**6. The grid passes a dispatch round.** A helper workgroup, a workgroup per item or a narrow tile takes the launch
past 256 workgroups, or past the count its tile was sized for. Count the workgroups at the weak size; the time steps
between the last size inside the round and the next.

| Kernel | Sizes | What the page says | Case |
|---|---|---|---|
| Attention residual, prefix updated in place, bf16 out: a 14-wave workgroup per token with a helper workgroup | 130–240 tokens; 516–600 | 130 tokens are 272 workgroups, past one round (estimated): 161 of 414 stored sizes at 130–240 below 1; again past 1024 workgroups at 516 (stored) | [cases/attn_residual_inplace_prefix_hidden7168](../cases/attn_residual_inplace_prefix_hidden7168.md) § Counter-signals (S28) |
| Attention residual with a separate prefix output, 1–2 bank rows | 320–384 tokens | 0.962–1.033, where the grid passes one round (stored) | [cases/attn_residual_prefix_out_hidden7168](../cases/attn_residual_prefix_out_hidden7168.md) § Counter-signals (S25) |
| fp8 GEMM with per-row scales, N 6288 × K 7168, 8-wave tiles | m 2243–3122 | 0.665 at m 2243: 275 workgroups, 25 past the 250 the tile is sized for (stored; read) | [cases/a8w8_per_row_scales_n6288_k7168_m8_8192](../cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md) § Counter-signals (S16) |
| fp8 block-scaled GEMM, N 6144 × K 4096, FlyDSL | m 168–200 | 1.07–1.103 (stored), none under 1.05 since the re-measure: thresholds of an N 4096 kernel, so the grid steps 480 → 576 → 672 (read) | [cases/a8w8_shuffled_b_n6144_n2048](../cases/a8w8_shuffled_b_n6144_n2048.md) § Counter-signals (S29) |
| DSA indexer preparation in Gluon, the key-only op | 9216, 10240, 11264 tokens | 0.885–0.995 (stored): only these grids need a second round, one 96 KiB-LDS program per CU (estimated) | [cases/dsa_indexer_prepare_gluon_dim6144](../cases/dsa_indexer_prepare_gluon_dim6144.md) § Counter-signals (S30) |

**7. A path picked by a threshold that the call's inputs do not fit.** The weak sizes follow the table width, page
layout or request lengths, not m or the batch; the stored sizes may hold only inputs the fast path fits.

| Kernel | Sizes | What the page says | Case |
|---|---|---|---|
| fp8 paged MQA logits, 64 heads | 512-page tables, batch 64 and 256; a 6,621-page pool, batch 1 | 0.832–0.940 of aiter: the page-count threshold picks the slice body; the band body forced is 1.08× as fast at batch 256, but slower on contiguous pages (measured) | [cases/fp8_paged_mqa_logits](../cases/fp8_paged_mqa_logits.md) § Counter-signals, § Result (S33) |
| Causal MLA over a paged bf16 KV pool, 8 query tokens a request, 96 heads | request lengths of 512–8192 rows, batch 4 and 8 | 4.6–8.7× slower: every benchmark size has exactly 8 KV rows a request, the fast path (measured) | [cases/mla_causal_bf16_fixed_rows](../cases/mla_causal_bf16_fixed_rows.md) § Counter-signals (S34) |
| GQA attention over a paged KV cache in Triton, 7 or 8 query tokens under the window | batch 1, 2, 4, 5 | 0.869–0.975 (stored): fixed segment counts leave most programs returning at once (computed) | [cases/paged_gqa_attention_triton_16_heads](../cases/paged_gqa_attention_triton_16_heads.md) § Counter-signals (S31) |

## Rule out first

| Rule out | Kernel, sizes | What the page says | Case |
|---|---|---|---|
| **The baseline moved**: the stored kernel time is flat or rises evenly while the speedup steps | fp8 paged MQA logits, 32 heads, HIP; batch 2, 4, 8 | 0.948–0.962 (stored): the kernel's time rises evenly; at batch 4 and 8 the baseline is quick, at batch 2 the kernel's time a request is its own highest (computed) | [cases/fp8_paged_mqa_logits_32_heads](../cases/fp8_paged_mqa_logits_32_heads.md) § Counter-signals (S35) |
| the same | bf16 GEMM in HIP, N 62080 × K 4096; m 88, 96 | 1.011–1.013 on one tile at a flat time: the ratio falls with the baseline's time (stored) | [cases/bf16_hip_weight_stream_wide_n](../cases/bf16_hip_weight_stream_wide_n.md) § Counter-signals (S36) |
| the same | GQA attention, 7 query tokens under the window; batch 9, 79, 86–122 | the 8-token kernel, the same code, stores 1.162–1.942 there; speedup × time only estimates the baseline (stored) | [cases/paged_gqa_attention_triton_16_heads](../cases/paged_gqa_attention_triton_16_heads.md) § Counter-signals (S31) |
| the same | fp8 block-scaled GEMM, N 16384 × K 1536; m 2, 32 | the kernel's time is flat; aiter's tuned table names a faster kernel at m 2, 32 (measured) | [cases/a8w8_n4096_k_sweep](../cases/a8w8_n4096_k_sweep.md) § Counter-signals (S24) |
| the same | bf16 GEMM, N 3648 × K 7168, m 6232; top-2048 in HIP, 16 sequences | the same kernel time at the neighbouring size stores 1.227 (S11) and 1.112 (S8) (stored) | § Counter-signals of S11 and S8 |
| **The kernel sits on the timer's floor** (`../pitfalls/profiled_timer_floor.md`) | fp8 block-scaled GEMM, N 4096 × K 1024; m 4, 8, 16 | 4.35–4.37 µs against an empty kernel's 4.34 µs: the ratio measures aiter's distance from the floor (measured) | [cases/a8w8_n4096_k_sweep](../cases/a8w8_n4096_k_sweep.md) § Counter-signals (S24) |
| the same | RMSNorm in Triton, 3–64 tokens; bf16 GEMM N 1536 × K 1536, m ≤ 100 | 1.021–1.029 on stored times of 4.44–4.47 µs (S37); 0.943–1.047 on times of 4.26–4.43 µs (stored, S11) | [cases/rmsnorm_triton_hidden6144](../cases/rmsnorm_triton_hidden6144.md) § Counter-signals (S37) |
| **The kernel is near a read of its bytes** | MXFP4 fused MoE, 513 experts, inter 512, 48 and 96 tokens; fp8 block-scaled GEMM, N 65536 × K 1536, m ≤ 16 | 1.047 and 1.04, 1% from the estimate (estimated, S17); 1.047–1.092 within about 2% of a pure weight read (measured, S24) | § Counter-signals of S17 and S24 |
| the same | MXFP4 fused MoE, SiTUv2 on MXFP8 activations, 896 experts; 24, 32 tokens | 1.049 and 1.038 (stored), on kernels within 1–6% of a weight stream from 40 tokens | [cases/fused_moe_situv2_a8w4_dim3584](../cases/fused_moe_situv2_a8w4_dim3584.md) § Counter-signals (S38) |
| the same | MXFP4 fused MoE with clamped SwiGLU on interleaved weights, hidden 7168, 385 experts, top-7; 21–70 tokens | 0.954–1.043: kernel and baseline both near one pass over the touched weights (estimated) | [cases/fused_moe_interleave_swiglu_hidden7168](../cases/fused_moe_interleave_swiglu_hidden7168.md) § Counter-signals (S42) |
| **One stored run**: sizes near the bar cross it between runs | fp8 block-scaled GEMM, N 4096 × K 256 at m ≤ 64, K 1024 at m 4, 8, 16 | 0.986–1.043 and 0.998–1.085 across runs (measured) | [cases/a8w8_n4096_k_sweep](../cases/a8w8_n4096_k_sweep.md) § Counter-signals (S24) |
| the same | bf16 GEMM, N 7168 × K 768, m 32; 65-expert fused MoE, 2 tokens | 1.002–1.038 on one ISA (S19); 0.794–1.049 across five runs of one kernel (S4) (measured) | § Counter-signals of S19 and S4 |
| the same | bf16 GEMM, N 3648 × K 7168, m 6144–7688: two texts running the same code | 0.8–2.1% apart in two runs, as much as their one difference seems to gain (stored) | § Counter-signals of S11 |
| the same | the fused MoE pages with stored gains of 2–5% | one run on one GPU (`../moe/few_tokens.md` §2); one text stored 1.055–1.061 at some counts in one kernel and 1.046–1.049 at others in another, a difference between the two runs (S7, § Result) | § Counter-signals of S18, S17, S7 |
| **Another baseline than the task's** | the GEMM pages measured against aiter `dbd8bf5` | aiter 0.1.30's tuned tables name FlyDSL kernels at many shapes: time the baseline at the task's shape | the head of S21, S24 and the other GEMM pages measured against it |
| the same | bf16 GEMM, N 7168 × K 512; m 2, 4, 8 | 1.092–1.108 against aiter `dbd8bf5`, 0.926–0.954 against 0.1.30 over 3 paired trials, whose table runs a FlyDSL HGEMM there (measured; read) | [cases/k3_bf16_short_k_large_m](../cases/k3_bf16_short_k_large_m.md) § Counter-signals (S26) |
| the same | fp8 block-scaled GEMM with a row-major a_scale, m ≥ 2; the expert-parallel MoE | the margin includes a copy inside the baseline: 1.942 at N 4096 × K 256, m 2, would be about 1.01 without it (estimated, S27); different capacities reserved (S14) | § Counter-signals of S27 and S14 |
| **Another kernel of the page stores more at the size** | bf16 GEMM N 3648 × K 7168, m 22, 30; fused MoE with 257 experts, 8–64 tokens; wide-N bf16 GEMM, m 2–64 | another entry or kernel of the same page stores more there (S11; measured, S4; measured, S1) | § Counter-signals of S11, S4, S1 |
| the same: the pages disagree | two kernels stored at one size | one page says the stored values rank its files (S39), another that they are one run each (S30) | [cases/mxfp4_moe_norm_per_route_dim4096](../cases/mxfp4_moe_norm_per_route_dim4096.md) § Counter-signals (S39) |
| **The kernel stores no value** | fp8 block-scaled GEMM with a row-major a_scale, N 1024 × K 4096; the Gluon MoE layer with a FlyDSL gate-up | delivered with no stored run: build it on the installed toolchain before starting from it (stored: nothing) | § Counter-signals of S27 and S9 |

## Candidate techniques

| Cause | What the page did or names | Timed | Case, and the card it cites |
|---|---|---|---|
| 1 | read the weight in the layout the caller stores: a kernel may not keep a packed copy across calls | the kernels reading the unpacked weight are above 1 at m 2–64 (measured) | S1; `../pitfalls/state_kept_across_calls.md` |
| 1 | fold the routing sort into stage 1; launch through the object `flyc.compile` returns | the fold measured (S4); the launch object not (S10) | S4, S10; `../moe/few_tokens.md` §2; `../pitfalls/eager_call_host_time.md`; `launch_floor_small_m.md` |
| 1 | the top-2048 select: one stream operation less (refine in the last-arriving slice's scatter launch), or a two-launch design | not built or timed on that kernel | S8, § Result; `../attention/split_kv.md` §2–3 |
| 2 | stop a tile at the sizes it fills; a schedule of the call's own height | stored for the 32-row strip only | S11, S13 |
| 2 | MoE: a tail body for the partial expert tile, a 64-row tile, 16-row tiles, a workgroup row per route with K split over its waves at 1–4 tokens | 16-row tiles stored 1.158 and 1.131 at 60 and 72 tokens beside the 0.956 at 64 (S9); the rest not timed here | S18, S9, S17; `../moe/grouped_tile_pricing.md` §5; `../moe/grouped_sorted_tokens.md` §5; `../gemm/small_m.md` §5 |
| 3 | route the largest m to another kernel; above the last row choose the tile from the round count again, then race loop designs | not against the baseline (S22, S21); an fp8 block-scaled GEMM starts from aiter's 8-wave kernel from m 4096 (S24) | S22, S21, S24; `../gemm/mainloop.md` §1 |
| 3 | attention residual: one workgroup a CU walking the tokens, as the in-place form does | not built or timed | S25 |
| 4 | time a table row against its neighbour at one size | no page did; on a Triton decode of the same op the table's count was not always fastest (`../attention/split_kv.md` §5) | S31, S18; `shape_divergence.md` |
| 4 | give the size a plan entry (the SGLang KDA kernel adds 32 and 64 chunks) | faster than the default plan, against another baseline (stored) | S32 |
| 5 | compare split and unsplit versions of the same pipeline before attributing a gain or loss to the split | those results do not isolate the split | S3; `low_cu_utilization.md` |
| 6 | keep the grid inside a round: drop the helper workgroup, or a 7-wave workgroup per token | 11.6–13.3 against 18.2–19.9 µs (stored) | S28; `../gemm/grid_pricing.md` §1 |
| 6 | the next table row's tile (S30, S29) | not timed | S30, S29 |
| 7 | pick the body from the block table's layout, not the batch; time the baseline at the call's table width; read a ratio beside both arms' times | band against slice measured on three layouts (S33) | S33, S31; `../attention/measurement.md` §8 |

## Evidence

Each line names the case page and the statements taken from it; that page's evidence lines hold the conditions.

- S1 cases/bf16_glm52_wide_n.md: every size that repacks the weight on every call loses; Triton at m 2–64 (its E1–E7); the N 6144 × K 4096 strip at m 36–48 and 66–78 (its E9)
- S2 cases/bf16_glm52_narrow_n.md: the middle of the M range below 1.03; m 1 at aiter's speed (its E1–E3, E8)
- S3 cases/bf16_k4096_splitk_hgemm.md: the repack at N 1024; K split only inside the workgroup (its E2–E4); the stored values of the N 1024 text (its E69)
- S4 cases/fused_moe_shuffled_16x16.md: the per-call repack of the kernel for every token count; the fold kernel at m 8–64; 65 experts at m 2 across runs (its E1, E2, E17)
- S5 cases/fused_moe_top1_shuffled_16x16_dim4096.md: under the baseline at 8–64 tokens; 1.005–1.042 at 256–1536; the launches, the cache policy and the timed tile heights (its E1)
- S6 cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md: inter 768 on the four-launch plan; inter 384 on the same plan (its E1, E2)
- S7 cases/fused_moe_situv2_a4w4_dim3584.md: 21 token counts under 1.05; gains of 2–5%; one text in two runs (its E1)
- S8 cases/topk_page_slots_radix_select.md: five of 15 HIP sizes under 1.05; the floor of five stream operations (its E2)
- S9 cases/fp8_moe_gluon_dim6144.md: 0.956 at 64 tokens; 1.047 at 128 tokens; the kernel that stores nothing (its E1, E3, E4)
- S10 cases/biased_topk_eager_host_time.md: called eagerly it is slower than aiter (its E2)
- S11 cases/bf16_n3648_k7168_tile_classes.md: most sizes near the baseline, by design; two launches at the largest m (its E1); the two texts for m 4096–7688 (its E3)
- S12 cases/k3_bf16_splitk_wide_n.md: below 1.03 in the one-run measurement (its E1, E2, E4, E5, E10); N 6144 × K 30720 (its E17); N 8448 × K 7168 on the default configuration (its E18)
- S13 cases/mxfp4_latent_moe_gluon_dim7168.md: a token count between two schedules is padded to the next (its E1)
- S14 cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md: two sizes under the baseline on the persistent kernel; different capacities (its E1)
- S15 cases/gdn_chunked_gluon.md: two Qwen3.5 sizes below the bar (its E3)
- S16 cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md: ten sizes under 1.05 on the 8-wave tiles (its E1)
- S17 cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md: inter 512 at 4 and 8 tokens; 1.047 and 1.04 at 48 and 96 (its E2)
- S18 cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md: 16 of 81 sizes under 1.05; the 128-row tile; the 16-row plan's last sizes (its E1)
- S19 cases/k3_bf16_band_stream.md: below 1.03 in the one-run measurement; won from 1.03 (its E1, E2, E4–E6)
- S20 cases/k3_bf16_splitk_narrow_n.md: below 1.03 in the one-run measurement (its E3, E4)
- S21 cases/bf16_large_m_whole_k_tiles.md: N 6144 × K 1536 at m 2048 and 4096; N 2048 × K 2048; a row's tile belongs to its m; which aiter (its E1, E5–E7); the default configuration at m 4624–7688 (its E15)
- S22 cases/bf16_n2560_k5120_whole_k_strip.md: large m only ties the baseline (its front matter holds the conditions)
- S23 cases/a8w8_small_n_large_k.md: N 1024 at m 4096 is below aiter (its E1–E4)
- S24 cases/a8w8_n4096_k_sweep.md: N 4096 at small m is at or near aiter; between runs; the skinny path; the read roof at N 65536; N 16384 follows aiter's time; m 4096 (its E1–E3, E9–E12, E15–E17)
- S25 cases/attn_residual_prefix_out_hidden7168.md: 1–4 rows at 8192 and 16384 tokens; 1–2 rows at 320–384 (its E1)
- S26 cases/k3_bf16_short_k_large_m.md: N 1536 × K 128 at m ≤ 112 sits on the threshold (its E1, E2, E17); N 7168 × K 512 at m 2–8 against aiter 0.1.30 (its E12, E22)
- S27 cases/a8w8_row_major_a_scale.md: N 4096 at m 1 is below 1.03; the baseline's copy at m ≥ 2; the kernel that stores nothing (its E1–E8)
- S28 cases/attn_residual_inplace_prefix_hidden7168.md: the helper design at 130–240 tokens; the step at 516 (its E1)
- S29 cases/a8w8_shuffled_b_n6144_n2048.md: N 6144 × K 4096 at m 168–200 (its E1)
- S30 cases/dsa_indexer_prepare_gluon_dim6144.md: three key-only sizes below 1.05; two kernels at a size are not a ranking (its E1, E2)
- S31 cases/paged_gqa_attention_triton_16_heads.md: the sizes under 1 and under 1.05; batch 98–122; the baseline's steps; batch 1–5; one token (its E1–E4)
- S32 cases/kda_chunked_flydsl.md: a token count with no plan entry (its E1, E2)
- S33 cases/fp8_paged_mqa_logits.md: tables of 512 pages; the band path by page layout; off the 111,670-page pool (its E7, E14, E16)
- S34 cases/mla_causal_bf16_fixed_rows.md: realistic lengths; every benchmark size takes the fast path (its E1, E2)
- S35 cases/fp8_paged_mqa_logits_32_heads.md: three HIP sizes under 1.0 (its E1)
- S36 cases/bf16_hip_weight_stream_wide_n.md: N 62080 × K 4096 at m 88 and 96 (its E1)
- S37 cases/rmsnorm_triton_hidden6144.md: RMSNorm under 1.05 at 3–64 tokens as stored and in an earlier run; per size, not the mean; the timer; call times (its E1, E4, E12)
- S38 cases/fused_moe_situv2_a8w4_dim3584.md: 896 experts at 8–64 tokens (its E1)
- S39 cases/mxfp4_moe_norm_per_route_dim4096.md: the files overlap, and the stored values rank them (its E1–E4)
- S40 cases/a8w8_n3072_k5120_m1_16384.md: a tuned row that already names the 8-wave kernel at large m: a port of it only ties
- S41 cases/dsa_sparse_mla_gluon.md: the 8-head kernel for 12–248 tokens at 12, 24 and 232–248 tokens (its E15)
- S42 cases/fused_moe_interleave_swiglu_hidden7168.md: 385 experts with top-7 at 21–70 tokens (its E12)
