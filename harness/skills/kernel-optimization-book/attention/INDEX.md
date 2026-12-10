---
title: "Attention on gfx950 — package map"
kind: index
pinned_source: ROCm/FlyDSL@dd8373349 (v0.3.2; kernels/attention)
basis: measured N=3, graph-timed with the cache flushed
---

# Attention — package map

How to make an attention kernel fast and correct on gfx950 (MI350/MI355X), whatever the shape: many query rows per
head against the KV (flash attention, causal, windowed or rectangular), the gradients dQ, dK and dV, and few query
rows per head against a long KV (split KV and a combine, often gathering from a sparse/top-k or paged KV). The cards
hold measured lessons — what moved wall time, what did not, and how to tell which is which before spending a week
on it. They are mechanisms, diagnostics and decision rules, not a catalogue of kernels or configurations. Each card
states the mechanism and its numbers; how to write it in FlyDSL is in `../flydsl/attention.md`, under the card
section it serves.

- FlyDSL facts, here and in `../flydsl/attention.md`, are stated for v0.3.2. Instruction rates and MFMA timings
  were measured on gfx950 with HIP inline-asm microbenchmarks, not inside a kernel.
- Numbers marked `*(field, E<n>)*` were measured on FlyDSL attention kernels unless the sentence names another
  language (Triton, Gluon, HIP) or another kind of measurement (an inline-asm microbenchmark, a PyTorch model, a
  simulator); their conditions are listed under Evidence at the end of each card. The mechanisms are stated in ISA
  and LLVM terms; each number was measured in one language and not re-checked in the others. Read them as
  magnitudes: they show how large an effect was where it was measured, not what it will be on your kernel.
- The rulers the evidence lines name (per-kernel CUDA-graph timer, lower-bound speedup, bench harness, ablation
  ladder) are defined once, in `../gemm/measurement.md` §1.
- Signed percentages of wall time, throughput or a benchmark score are speed changes (+ = faster) unless the
  sentence says faster or slower or the card states otherwise; a sign next to a named quantity (cycles, sclk, a
  counter, bytes, registers, an error norm) is the change of that quantity.
- *Occupancy N* means N co-resident workgroups per CU; waves per SIMD are stated as such. An 8-wave workgroup
  alone on a CU is occupancy 1 at 2 waves per SIMD.
- Some of the attention bodies measured for these cards were latency- or rendezvous-bound rather than
  throughput-bound; others ran at the power cap, where energy sets wall time (`attribution.md` §8). Pin the bound
  of your own body first (`workflow.md`). Several lessons below exist because a throughput explanation looked
  right and was wrong.

## Route by shape

The same mechanisms apply wherever the shape occurs; pick the rows that describe your call. The case pages of each
shape, with the whole kernels a run starts from, are in § Kernels to start from.

| Shape of the call | What usually decides its time | Read |
|---|---|---|
| Many query rows per head against the KV (a long sequence, as in prefill) | MFMA atom, softmax VALU under the MFMAs, transposed LDS reads, occupancy, barriers | `workflow.md`; `mfma_layout.md` §1, §5; `softmax.md` §1–§3; `lds.md` §1–§5; `registers_occupancy.md` §8; `schedule_sync.md` §2–§4 |
| Causal, sliding-window or rectangular (Sq ≠ Skv) masks | unequal work per q-tile, where the padding falls, the axis the grid spreads over, mask conventions | `grid_dispatch.md` §4–§6; `gradients.md` §8; `correctness.md` §9; `measurement.md` §5, §8 |
| Few query rows per head (one or a few query tokens per sequence, as in decode) against a long KV | how the KV range is split, the combine as a fixed cost, CTAs per CU, launch and host time | `split_kv.md` §1–§5; `grid_dispatch.md` §2, §3; `mfma_layout.md` §5; `measurement.md` §6; `schedule_sync.md` §5, §10; `softmax.md` §6.3, §6.5; `registers_occupancy.md` §8 |
| KV rows gathered by index: sparse/top-k selection or a paged pool | unique 128 B lines per row, the index distribution, bytes rather than FLOPs | `split_kv.md` §6–§7; `measurement.md` §5; `attribution.md` §9 |
| Gradients dQ, dK, dV | dQ workspace bytes and its reduce, determinism, the fusion form, masked q-loops | `gradients.md` §1–§8; `grid_dispatch.md` §2, §10; `correctness.md` §5; `measurement.md` §4 |
| GQA: several q heads per kv head | XCD placement of a kv head's sharers, sharer merging, pipelining along the head axis | `grid_dispatch.md` §2, §9–§10 |
| fp8 operands or fp8 P | only the wide-K fp8 MFMAs raise throughput; scales along the contraction; the error budget | `mfma_layout.md` §8; `softmax.md` §6.1, §6.5 |

## Route by symptom

| What you see | Read |
|---|---|
| Body tuning has stopped paying | `workflow.md` Step 2; `grid_dispatch.md` §1 |
| A counter reads "LDS-bound", "latency-bound" or "X% waiting" | `attribution.md` §2–§4; `lds.md` §5 |
| `v_exp_f32` is the largest VALU class | `softmax.md` §1–§2; `schedule_sync.md` §1–§2 |
| Spills, or one more wave per SIMD is wanted | `registers_occupancy.md` §1–§6 |
| The combine or a second launch is a visible share of the call | `split_kv.md` §1–§3 |
| A gathering kernel does not respond to compute-side changes | `split_kv.md` §6–§7; `attribution.md` §9 |
| The dQ workspace, its reduce or an atomic alternative dominates | `gradients.md` §2–§6 |
| A causal, windowed or rectangular shape is slower than its FLOPs suggest | `grid_dispatch.md` §4–§6; `gradients.md` §8 |
| NaN or inf, one output wrong while the others are right, or a metric at exactly 1.000 | `correctness.md` §1–§8; `softmax.md` §4, §6.1 |
| A delta under 2%, a noisy cell, or two rulers that disagree | `measurement.md` §1–§4, §6 |

A delta under 2% is no difference: runs of the same comparison on another GPU do not keep such a winner. A gap of
2–5% is small and is timed again at your own shape before it is relied on. Inside one process on one GPU, both arms
graph-timed with the cache flushed, the floor is lower: on a paged split-KV GQA attention kernel in Triton (8 query
rows per sequence, 16 q heads on 2 KV heads, head dim 64, 16-token pages, a 65,536-page pool, window 2047) at batch
1, 16 and 64 (10.5, 15.2 and 27.5 µs), the same kernel timed twice on the same tensors differed by at most 0.03%, and
the same inputs re-allocated after a 4 GiB filler moved the time by 0.65%, 0.30% and 0.10% *(field, E1)*. A gap that
size comes from where the inputs sit in memory, largest at the shortest call, not from the change under test: time
both arms on the same tensors in one process before reading anything under 2%.

## Start here

| You are… | Read |
|---|---|
| looking for a kernel to start from at your shape, head count and token counts, or working on a layer or small op beside attention (attention residual, mHC, Kimi Delta Attention, GatedDeltaNet, RMSNorm, a whole decoder layer) | § Kernels to start from: the case page nearest to your call, and the whole kernels it carries |
| starting on an attention kernel, or deciding what to try next | `workflow.md` |
| finding out where the time goes (counters, probes, clocks) | `attribution.md` (with `../gemm/attribution.md`) |
| mapping the grid: XCD order, dispatch order, GQA head grouping | `grid_dispatch.md` |
| choosing the MFMA atom, laying out fragments, using S^T | `mfma_layout.md` |
| writing the softmax: exp, LSE, online rescale, numerics | `softmax.md` |
| working on LDS: transpose reads, layouts, bank conflicts | `lds.md` (with `../flydsl/guides.md` § lds-optimization) |
| fighting registers or occupancy, or overlapping MFMA with VALU | `registers_occupancy.md` |
| placing barriers, waits, scheduling hints, prefetch | `schedule_sync.md` (with `../gemm/schedule_and_locality.md`) |
| computing dQ, dK and dV: accumulation, determinism, fusion | `gradients.md` |
| splitting the KV range for few query rows per head, with a combine step | `split_kv.md` |
| measuring an A/B on attention | `measurement.md` (with `../gemm/measurement.md`) |
| writing or trusting a correctness gate | `correctness.md` (with `../flydsl/debug-flydsl-kernel.md`) |
| writing it in FlyDSL: API spellings, the JIT and its cache, FlyDSL's own attention kernels | `../flydsl/attention.md` |

## Kernels to start from

A run starts from a whole kernel a case page carries (`../SKILL.md` § The book over a run). The tables name every
case page of an attention kernel, of the ops around one and of the layers that stand beside it, by the shape of the
call as § Route by shape has it. A row says what the page's title says: the op, the sizes the page covers, the
language its kernels are written in and their structure. A page's own table lists the whole kernels it carries under `cases/sources/<page>/`
(`python maintenance/book_sources.py <page>`, run from the book's folder with the page's file name without `.md`,
writes them; where that script is not in the checkout, a file is the `kernel.sources` of the definition
`analysis/cases/<page>.json` names for it; a copy of the book taken on its own has them already). A kernel's entry is the function `run` of its
file, of `kernel.py` in a folder (a package: import it with its parent folder on the path); its signature names the
op's operands and it is called with them by keyword. Where a page's table says a file is one source of a kernel, it
names the entry beside it. A HIP kernel is a folder with a `kernel.hip`, built as a torch extension whose op is
`run` (`../hip/SKILL.md` § Build and timing). A range of sizes in a row is the span of the sizes the page's
kernels stored or measured, not every size in it: the page's § Applies when lists them.

For a task's own shapes, `python analysis/advise.py <schema.json>` lists the nearest of these pages
(`../SKILL.md` § Start with the task's numbers).

**Many query rows per head.**

| Op | Sizes | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| MLA over one packed variable-length sequence, 12 heads, QK head dim 192, V head dim 128, with and without a log-sum-exp output, fp8 operands | 257–16384 query rows against up to 262144 keys | FlyDSL | aiter's persistent assembly kernel on a per-shape work plan between a FlyDSL cast and a FlyDSL merge, an all-FlyDSL dual-wave kernel for an unmasked prefix chunk, and two fused FlyDSL kernels for short sequences | `../cases/mla_varlen_many_query_rows.md` |
| causal MLA self-attention over packed sequences with the output gate in its epilogue (Kimi-K3: 12 heads, QK 192, V 128, bf16) | 1024–8192 tokens in 1–8 sequences | Gluon | one source, one launch; query tiles of 32, 64 or 128 rows walk their keys unmasked, then through a masked diagonal stage | `../cases/mla_causal_output_gate_gluon.md` |
| Qwen3.5 gated attention with many query tokens per sequence, causal inside fresh sequences of 1024 to 5120 tokens: 8 query heads on 1 fp8 KV head of dim 256, output in bf16 or fp8 groups of 128 | 1024–16384 tokens a call | Gluon | three launches, no split and no merge: a one-wave prologue, K and V packed in the MFMA operands' register order, an attention program per 8 or 4 tokens that also gates and quantizes | `../cases/gated_attention_many_tokens_gluon.md` |

A query per token of a sequence over gathered rows is in the sparse table below, its last row.

**Few query rows per head against a long KV (split KV).**

| Op | Sizes | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| MLA of one query token per request over a pool of 576-value fp8 rows named by a table, 96 heads, with a bf16 or an fp8 query | batch 1–112, 4K–131K KV rows per request | FlyDSL | four sources of one structure: a chunk of a request's rows per 8-wave workgroup, logit and value waves a step apart, the split found in the launch, then a combine | `../cases/mla_one_query_fp8_pool_96_heads.md` |
| MLA of one query token per request over a page-size-1 fp8 latent cache, 12 heads, bf16 query (Kimi-K3) | 1–256 requests | Gluon | one source, a schedule per request count, two launches: fp32 partials over 32 interleaved splits, value blocks sized to keep 256 programs at 1–8 requests; bf16 partials from 24 requests, 8 contiguous splits from 40 | `../cases/mla_one_query_gluon_12_heads.md` |
| causal MLA of 5, 6 or 8 query tokens per request (a token and its drafts) over one rank's round-robin shard of an fp8 KV pool, 128 heads, 576-value rows | batch 1–48 and 96, 7,500–12,500 KV rows per request on the rank | FlyDSL | a chunk of one row's keys per workgroup on one round of the CUs; a per-batch table of even chunks or a split planned inside the launch; a row's chunks merged in the launch after a bounded wait or by a combine launch | `../cases/mla_cprr_split_kv.md` |
| causal MLA over a paged bf16 KV pool, 8 query tokens per request, 96 heads | batch 1–14 | FlyDSL | one wave per (request, query token, 16 heads) with a fast path for requests of exactly 8 KV rows, the only input its benchmark sizes give; any other request walks its rows serially in the same wave | `../cases/mla_causal_bf16_fixed_rows.md` |
| GQA attention over a paged bf16 KV cache, 16 query heads on 2 KV heads, head dim 64, one or up to 8 query tokens a request, with a 2047-token window or none | batch 1–98 (one query token), batch 1–128 (7 or 8 query tokens); contexts up to 32768 tokens | plain Triton | a split-KV producer and a two-pass merge launch, the split read from a per-batch table | `../cases/paged_gqa_attention_triton_16_heads.md` |
| Qwen3.5 gated attention, one query token per sequence, and Qwen3-Next's: 8 or 4 query heads on 1 fp8 KV head of dim 256, a paged KV cache the op writes, output in bf16 or fp8 groups of 128 | 1–256 rows (Qwen3.5), 1–128 rows (Qwen3-Next); 1–131072 keys per row | Gluon | a one-wave prologue, split-KV partials scheduled on the device by each row's live length, a merge that gates; three or four launches | `../cases/gated_attention_gluon.md` |

**KV rows gathered by index: sparse (top-k) MLA.**

| Op | Sizes | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| one query token per sequence on DeepSeek-V4's padded fp8 KV pool, 64 heads, 128 window slots plus 0, 512 or 8256 compressed-cache slots | batch 1–256 | FlyDSL | one dequantised 32-key LDS tile feeds both GEMMs for all 64 heads; a second launch merges the partials | `../cases/mla_sparse_fp8_kv_pool.md` |
| DSA, one query token per sequence, 8 heads, fp8 q and 576-byte KV rows, top-2048 | 32, 128 and 256 tokens | FlyDSL | a wave-private buffer-to-LDS ring feeds fp8 MFMAs; 8, 2 or 1 splits per token, merged inside the launch by the last split to arrive | `../cases/dsa_sparse_mla_8_heads.md` |
| DSA, one query token per sequence, 16 heads, fp8 q and 576-byte KV rows, top-2048 | 1–256 tokens | FlyDSL | the 8-head kernel at 16 heads; 16, 8, 2 or 1 splits per token, each split merging its own slice of the output after a bounded wait | `../cases/dsa_sparse_mla_16_heads.md` |
| DSA, one query token per sequence over 2048 gathered fp8 cache rows of 576 values, 64, 16 or 8 heads, bf16 out | 8–32 tokens (64 heads), 1–256 (16 heads), 12–256 (8 heads) | Gluon | key splits written as records and merged in a fixed order by a separate launch; one of the 8-head kernels runs one workgroup per token with no merge at 256 tokens | `../cases/dsa_sparse_mla_gluon.md` |
| DSA for the steps of speculative decoding, each token a query over its own top-2048 of fp8 cache rows of 576 values, 8 or 16 heads | 1–78 tokens a call: 1–16 in Gluon, 18–78 in FlyDSL | Gluon, FlyDSL | the one-query-token kernels against the many-token kernels: Gluon producers and a merge launch to 16 tokens, FlyDSL with the merge in the launch from 18 and a 4-split step at 16 heads | `../cases/dsa_sparse_mla_speculative_steps.md` |
| DSA with a query per token of a sequence, over 2048 gathered fp8 cache rows of 576 values, 8, 16 or 64 heads | 1024–2048 tokens (64 heads), 3072–32768 (8 and 16 heads) | Gluon | one program per token (per pair of tokens at 8 heads up to 4096), no key split, no merge launch; at 8 and 16 heads only the live key tiles run, through one LDS tile refilled by async copies under P·V | `../cases/dsa_sparse_mla_many_tokens_gluon.md` |

**The indexer of a sparse attention, and the ops on an MLA's query, weights and cache.**

| Op | Sizes | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| fp8 paged MQA logits (DeepSeek-V4 indexer), 64 heads, page 64 | batch 1–256 | FlyDSL | 16 fp8 16x16x128 MFMAs per page with the head sum kept in registers, a merge-free split over pages, and a band-sorted grid where requests share pool pages | `../cases/fp8_paged_mqa_logits.md` |
| fp8 paged MQA logits (DeepSeek-V4 indexer), 32 heads, page 64 | batch 24–192 in FlyDSL, 2–30 in HIP | FlyDSL, HIP | in FlyDSL a band sort, then 16-wave workgroups of one band and one request group, a page loaded once a group, relu by a clamped bf16 convert, the head sum on a bf16 MFMA; in HIP one launch of 8-wave blocks over page columns | `../cases/fp8_paged_mqa_logits_32_heads.md` |
| DSA indexer preparation (GLM-5.2: model dim 6144, 32 query heads of 128 values, q LoRA rank 2048, index-K pages of 64 keys): the keys alone, or query heads, head weights and keys | 1–16384 tokens | Gluon | bf16 projections, LayerNorm, RoPE, a 128-point Hadamard transform and power-of-two fp8 quantization in two launches at all but two sizes; from 1024 tokens a query head is transformed and quantized by the program that projects it | `../cases/dsa_indexer_prepare_gluon_dim6144.md` |
| top-k of a long row of fp32 scores, written as page-table slots (the top-k step of a sparse-attention indexer): top-512 of 262,208; top-2048 of 310,080 | 256 rows in FlyDSL; 15 row counts from 1 to 48 in HIP | FlyDSL, HIP | in FlyDSL two launches, a threshold per 16,384-score chunk then a radix select; in HIP a memset and four launches over 12 + 12 + 8-bit histograms | `../cases/topk_page_slots_radix_select.md` |
| the MLA qkv_a projection with the q and KV latent RMS norms: a bf16 GEMM of N 2624 × K 6144 (q 2048, KV 512, RoPE key 64), or its fp8 form on a 16 × 16 shuffled weight | 1–256 tokens (bf16 weight), 1–80 (fp8 weight) | Gluon | a split-K GEMM storing fp32 partials, then one launch that adds the splits in order, rounds and normalizes: the norm rides in the fold, not in the GEMM's epilogue | `../cases/mla_qkv_a_norm_gluon_hidden6144.md` |
| MLA weight absorption with an fp8 weight at one scale per tensor (GLM-5.2: 8 or 16 heads, latent 512): the value absorption; the query absorption with RoPE and the KV-pool write | 2–256 tokens; 256 | Gluon | activations quantized per 128 group in the launch; a group a warp on plain fp8 MFMAs at few tokens, 128-K panels through LDS from 128 | `../cases/mla_absorb_fp8_weight_gluon.md` |
| the MLA query padded to the head count an fp8 attention kernel takes: 96 heads of 576 values tiled to 128, as bytes or with the 512 latent and 64 rotated bf16 values concatenated and cast to fp8 | 5–480 tokens | FlyDSL | two copy kernels of one launch, every load and store bounded by a buffer descriptor, no branch | `../cases/mla_query_heads_fp8_pack.md` |
| per-step metadata of ratio-4 and ratio-128 compressed KV caches with the ratio-128 page indices: a page table of 4098 pages a row, 8196 int32 index columns | 1–768 rows | plain Triton | one launch, a program per (row, 1024-column block) instead of one per row | `../cases/kv_compression_metadata_triton_pages4098.md` |

A bf16 MLA value absorption with a sigmoid gate in its epilogue is a batched GEMM, and group quantization to fp8 is
listed with it: `../gemm/INDEX.md` § Case pages.

### Other layers and small ops

The residual stream around a sublayer, the delta-rule layers (Kimi Delta Attention, GatedDeltaNet), a norm, and a
whole decoder layer. No card of this package covers these ops: the case page is the start. GatedDeltaNet in Gluon
has a card of its own, `../triton/gdn.md`, and add + RMSNorm in HIP at hidden 6144, `../hip/memory_bound.md`. The
attention residual's rows are a mix joined to its norm; the other kernels that join a norm to the op before it (a
projection, a MoE's gather), and what decides the structure of an op that chains several such steps, are in
`../patterns/ops_in_one_launch.md` (§ Rule out first: the step whose reduction no single workgroup holds).

| Op | Sizes | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| attention residual with a separate prefix output (SGLang's form of Kimi-K3's residual mix): a softmax-weighted mix of 1–8 bank rows and the running prefix, then an RMS norm, hidden 7168, an fp32 score weight, bf16 out | 1–16384 tokens | FlyDSL | one launch; with 1–7 rows a 14-wave workgroup per token, a helper workgroup pulling its bank rows into L2 only up to 128 tokens; with 8 rows four or two workgroups a token that exchange partials through launch-tagged slots up to 96 tokens | `../cases/attn_residual_prefix_out_hidden7168.md` |
| attention residual with the prefix updated in place (vLLM's form of Kimi-K3's residual mix): a softmax-weighted mix of 0–8 bank rows and the running prefix, then an RMS norm, hidden 7168, bf16 or per-token fp8 out | 3–600 and 1024–16384 tokens | FlyDSL | one launch; a 14-wave workgroup per token with a helper workgroup that pulls its bank rows into L2, to 600 tokens; a persistent grid of one workgroup a CU that walks the tokens with the next token's rows in flight; the fp8 quantization on a workgroup maximum in the same launch | `../cases/attn_residual_inplace_prefix_hidden7168.md` |
| mHC (hyper-connection residual streams) fused post + pre, 4 streams × hidden 4096, with norm weight; the same design at hidden 7168 | 1–4096 tokens | FlyDSL, HIP | the post combine, the 24-logit projection and a 4×4 Gram in one pass over the residual; the RMSNorm comes from the Gram, so the finish is element-wise; at hidden 7168 in FlyDSL (one launch up to 4 tokens) and in HIP | `../cases/mhc_fused_post_pre.md` |
| mHC sublayer boundary, 4 residual copies × hidden 5120, with or without a pending post | 1–1024 and 8192–16384 rows | plain Triton | one launch: the post combine, the collapse by the caller's weights and per-slice partials of the 24-row mixing projection (fp32 MFMA) and of the squares; 32- or 64-column slices, chosen for the pair with the launch that reduces the partials | `../cases/mhc_boundary_partials_triton_hidden5120.md` |
| Kimi Delta Attention's recurrence over many tokens (vLLM's and SGLang's forms): a delta rule gated per key channel, 12 heads of 128 × 128 fp32 state, bf16 in and out | 1000–16384 tokens in 1–4 sequences | FlyDSL | 32-token chunks prepared in parallel, segment maps, a scan, an output walk: four launches; a plan table raced per chunk count | `../cases/kda_chunked_flydsl.md` |
| Kimi Delta Attention's chain verify (SGLang's ring mode): 2–8 draft tokens a request from a read-only 128 × 128 fp32 state, the width-4 convolution fused in, 12 heads | 5 tokens a request at 6–20 requests, 8 at 1–48 | HIP | one launch of four-wave workgroups, no serial recurrence: products with the incoming state, then a T × T solve per value column | `../cases/kda_chain_verify_hip.md` |
| Kimi Delta Attention over a window of 5 or 8 tokens a sequence whose per-token states are written (vLLM's form of the speculative window): each token's 128 × 128 fp32 state to its own slot, q, k and v already convolved, 12 heads | 1–120 sequences | FlyDSL | one launch; a workgroup holds a band of 8 or 32 state rows of a (sequence, head) in registers through a serial walk of the window; what does not depend on the state is formed first, side by side | `../cases/kda_chain_verify_hip.md` (its last part; `kernel_3.py`) |
| causal width-4 convolution with SiLU over packed q\|k\|v rows (Kimi Delta Attention's short convolution as vLLM calls it): 3 × 1536 bf16 channels, fp32 taps, a paged 3-row state | 512–8192 tokens in 1–4 sequences | FlyDSL | one launch of one-wave workgroups, 8 tokens × 512 channels each, the window in registers, a workgroup per sequence owning its slot | `../cases/kda_conv_bf16_proj1536_width4.md` |
| GatedDeltaNet stepped one token per sequence: Qwen3.5 (16 value heads, conv dim 3072, fp8 group-quantized or bf16 output) and Qwen3-Next (8 value heads, conv dim 2048, fp8 group-quantized output) | 1–256 rows | Gluon | each head's 128 × 128 fp32 state split over CTAs at few rows and owned whole above; the conv history shifted in place by its one owner, behind a barrier, or in a second launch | `../cases/gdn_step_gluon.md` |
| GatedDeltaNet over chunked sequences of many tokens, fp8 group-quantized output: Qwen3.5 (16 value heads, conv dim 3072) and Qwen3-Next (8 value heads, conv dim 2048) | 512–16384 tokens in 1–8 sequences (Qwen3.5), 1024–16384 in 1–16 (Qwen3-Next) | Gluon | parallel chunk phases, one sequential launch, a parallel epilogue; 5–8 launches a call | `../cases/gdn_chunked_gluon.md` |
| RMSNorm and add + RMSNorm, hidden size 6144 | 3–4096 tokens (RMSNorm), 4–8192 (add + RMSNorm) | plain Triton, HIP | the row as three 2048-wide chunks in registers, one program per row, `.cg` loads and `.wt` stores; from 1024 rows each RMSNorm program takes m // 512 rows with the next row's loads pipelined | `../cases/rmsnorm_triton_hidden6144.md` |
| a decoder layer in one call (GLM-5.3 under SGLang at TP8: model dim 6144, fp8 linears, sparse attention over a top-2048, 256 experts or a dense MLP) | 1–8 rows | FlyDSL | one launch a rank: 256 resident workgroups walk 12–19 stages, hand on through launch-tagged mailboxes and sum over the 8 GPUs through mapped peer buffers | `../cases/decoder_layer_one_call_flydsl_dim6144_tp8.md` |

A MoE with its pre-expert norm inside, a router and an expert top-k: `../moe/INDEX.md` § Kernels to start from.

## FlyDSL's own attention code (v0.3.2, `kernels/attention/`)

In FlyDSL: `../flydsl/attention.md` § INDEX FlyDSL's own attention code (v0.3.2, `kernels/attention/`).

## Cards

| Card | One line |
|---|---|
| `workflow.md` | decision order: pin the bound, audit the grid, count redundant MFMA, then hide latency; what is usually dead |
| `attribution.md` | real clock, counter blind spots, which counter ranks which change, stall pools, subtraction and addition probes, power caps |
| `grid_dispatch.md` | XCD-major mapping, dispatch order as list scheduling, padding, GQA sharer merging |
| `mfma_layout.md` | MFMA timing on gfx950, atom choice per GEMM (the O kernel, the dQ/dK/dV kernels, P·V with few query rows), S^T, row sums through MFMA, fragment layouts, fp8 atoms |
| `softmax.md` | v_exp_f32 cost, how exp2 lowers, LSE formats, online rescale, why a fixed reference max is not a general lever |
| `lds.md` | gfx950 transpose reads and their lane maps, 16-element blocks, row alignment, bank-conflict counters |
| `registers_occupancy.md` | the 512-register pool, occupancy steps, spills, MFMA–VALU co-execution and when dual-wave pays |
| `schedule_sync.md` | sched_barrier and sched_group_barrier (TRANS mask for exp), setprio, LLVM scheduler options, hazards, waits, prefetch, barriers |
| `gradients.md` | determinism by construction, the D/A law for dQ partials, atomics, workspace layout, fusion forms that win and lose, masked loops |
| `split_kv.md` | few query rows per head: combine as a fixed cost, cooperative rendezvous, the CTA/CU cliff, split-K rules, gather locality |
| `measurement.md` | attention-specific A/B protocol, FLOP accounting, host-bound small shapes, coverage traps |
| `correctness.md` | SNR + determinism gates, spike inputs, shared-LSE end-to-end gates, window conventions, probes |

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, kernel time over CUDA-graph replays with the cache flushed before each call, arms paired by round, run again on a second GPU] same-kernel floor: control (same kernel, same tensors) ratio 1.0001 / 1.0002 / 1.0000, inputs re-allocated after a 4 GiB filler 0.9935 / 0.9970 / 0.9990, all ties; kernel time 10.52 / 15.18 / 27.51 µs (paged split-KV GQA attention in Triton, batch 1 / 16 / 64, 8 query rows per sequence, 16 q heads / 2 KV heads, head dim 64, page size 16, 65,536 pages, up to 2048 pages per sequence, window 2047) check: checks/attention__INDEX__01_route_by_symptom/check_1.py
