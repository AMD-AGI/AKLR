---
title: "MoE on gfx950: fused MoE (MXFP4 experts) and the expert grouped GEMM — package map"
kind: op
ops: [moe, fused_moe, grouped_gemm]
dtypes: [mxfp4, bf16, fp8]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (the statements whose evidence lines end with a check: kernel time of CUDA-graph replays with the cache flushed, output SNR against references of each activation precision, every check run again on a second GPU); the activation dtypes aiter picks are read from its source; the rows without a check rest on single records, their N under Evidence"
sources:
  - ROCm/aiter@285579b62:aiter/fused_moe.py (activation dtype per activation, gate mode and token count)
  - cases/biased_topk_eager_host_time.md
  - cases/decoder_layer_one_call_flydsl_dim6144_tp8.md
  - cases/fp8_moe_gluon_dim3072.md
  - cases/fp8_moe_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim6144_experts160.md
  - cases/fp8_moe_gluon_dim7168.md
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
  - cases/moe_router_experts_gluon_dim4096.md
  - cases/moe_router_sqrtsoftplus_shared_slot_triton.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md
  - cases/mxfp4_moe_gluon_dim3072.md
  - cases/mxfp4_moe_gluon_dim4096.md
  - cases/mxfp4_moe_gluon_dim6144.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# MoE — package map: fused MoE and the expert grouped GEMM

Where to start on a fused MoE kernel (its FlyDSL side: `../flydsl/moe.md`): what the op computes, what
bounds it at each token count, which cards to read and which kernels to start from. The expert GEMMs are grouped
GEMMs in the NT layout: `grouped_sorted_tokens.md` covers the sorted-token form
the measured kernels use, and the other grouped-GEMM cards apply to the same GEMMs through the NT layout; § Techniques
that apply routes each problem, at any token count, to the card section that covers it. "m" is the number of
tokens in a call; a route is one (token, expert) pair.

Unless a sentence names another language or a vendor library, the measured numbers (`*(field, E<n>)*`) come from
FlyDSL kernels; each evidence line names its toolchain. The mechanisms, stated in ISA and LLVM terms or by the
FlyDSL, aiter or Turbo source they cite, should carry over to Triton or HIP; the numbers have not been checked there.
The rulers the evidence lines name (per-kernel CUDA-graph timer, lower-bound speedup, bench harness, ablation
ladder) are defined once, in `../gemm/measurement.md` §1.

## What it computes

Fused MoE: for each token and each of its top-k
experts e (`topk_ids`), stage 1 computes act(x · W1_gate,eᵀ, x · W1_up,eᵀ), stage 2 projects that row with W2_e, and
the output row is the sum over the token's k routes of `topk_weights` × that projection.

- `act` is SiLU(gate) · up (`activation` silu), its clamped form with `swiglu_limit` (`gate_mode` interleave), GELU,
  SiTUv2 with `beta` and `linear_beta`, or gpt-oss's gate · sigmoid(1.702 · gate) · (up + 1) (`activation` swiglu),
  which `swiglu_limit` also clamps. Under expert parallelism the ids are global and only the
  experts set in `expert_mask` contribute.
- Weights are fp4 e2m1 with one E8M0 scale per 1 × 32: `w1` (experts, 2 · inter, model_dim), `w2` (experts,
  model_dim, inter). Three weight layouts: row-major, aiter's 16×16 preshuffle with shuffled scales, and gate and up
  rows interleaved with 2-D scales. The activation precision is the kernel's choice, and the output's SNR against
  references computed with bf16, MXFP8 and MXFP4 activations on the same inputs shows which one it made *(field, E15)*:
  - SiLU, gate and up separated, preshuffled weights: MXFP4. aiter and the FlyDSL kernel read 26.5 dB against the
    MXFP4 reference and 13.3 against bf16 (model dim 4096, inter 256, 64 tokens).
  - SiTUv2: fp8 e4m3 with one E8M0 scale per 1 × 32. The FlyDSL kernels read 36.2 / 36.6 dB against the MXFP8
    reference at 16 / 64 tokens (model dim 3584, 896 experts, inter 384); aiter's output reads −3.0 dB against every
    reference there, so check a SiTUv2 kernel against the reference, not against aiter's output.
  - Gate mode interleave: fp8 at every token count measured (1–256), in aiter run with `AITER_BF16_FP8_MOE_BOUND=0`
    and in both FlyDSL interleave kernels: aiter 48.0 dB against MXFP8 and 26.6 against bf16 (model dim 4096, inter
    512, 16 and 256 tokens), 35.5–36.5 against MXFP8 (model dim 7168, inter 384, 1 and 64 tokens); the FlyDSL kernels
    35.6–36.0 (hidden 4096) and 55.2–66.2 (hidden 7168) against MXFP8, 26.2–26.6 against bf16. The same fp8 format
    rounds differently per kernel. aiter keeps bf16 activations below the token count that variable names (256 when
    it is unset) and fp8 from it (S1).
  - gpt-oss SwiGLU (`activation` swiglu, separated): bf16 below 256 tokens, MXFP4 from 256 exactly. aiter reads
    49.2 dB against bf16 at 128 and 248 tokens, 15.4 against MXFP4 and 11.9–12.0 against bf16 at 256 and 512 (model
    dim 6144, inter 768); the FlyDSL kernel built for fewer than 256 tokens reads 82 dB against bf16 and refuses 256.
    aiter's switch is `GPTOSS_SWIGLU_MXFP4_BF16_BOUND`, 256 when unset (S2).
- The token count varies from call to call; model dim, experts, top-k and inter dim are fixed per kernel.
- Accuracy: bounded, not bitwise. One whole-output SQNR bound against the
  reference in the output dtype: 20 dB with MXFP8 activations (8 bits an element), 10 dB
  with MXFP4. Atomic accumulation passes
  the SQNR bound, and so do fp8 partial rows and bf16 truncation
  ([fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md), Counter-signals).
- Every kernel measured here computes it in two GEMM stages. How the routes reach their expert's rows is the main choice at a
  few tokens per call (m 1–64 below): a separate sort kernel, a workgroup set per route with no sort, or a sort
  folded into stage 1.

## Bottleneck by regime

A lead at one or two tokens does not carry to eight on the same kernel. The 257-expert, inter-256 kernel built for
m 1–4096 read aiter / FlyDSL time 2.47 at m 1, 1.94 at m 2 and 0.928 at m 8 (aiter 7% faster there); the 33- and
65-expert inter-2048 kernels read 1.24 / 1.29 at m 1 and 1.06 / 1.07 at m 2 *(field, E13)*. Time such a kernel again
at m 8 before reusing it there. The reading at m 8 is of that build, which runs four launches there against two at
m 1–2, not a limit of its per-route structure (`few_tokens.md`, Counter-signals). A read-only stream of the touched
weights is a weak floor for a call under about 20 µs: a
Triton stream read 10–45 MB at 2.2–5.4 TB/s and 168–321 MB at 6.2–6.7 TB/s *(field, E13)*, so price a small call
against a stream of the same bytes, not against the peak rate.

| Regime | What bounds the time | Read |
|---|---|---|
| m 1–2 (6–18 routes) | With 257 experts at inter 256 there is little work per call and the fixed costs weigh: streaming the 23–45 MB of touched weights is 33–46% of the call; with 33 or 65 experts at inter 2048, streaming the 180–321 MB of touched weights is 67–75% of it *(field, E7)*. At m 1 every kernel measured here runs two launches, no sort and a workgroup set per route, and all four kernel families read 1.26–3.36× over aiter in one run of 2026-10, its ruler not stated in the record *(field, E1)*; at m 2 the 33-expert kernel runs four launches | the two cases |
| m 8–64 with 257 experts | 72–576 routes over 257 experts, so most hit experts are read for one or two routes (estimated); each graph node adds a fixed cost (`few_tokens.md` §1). Folding the sort into stage 1 saved 3.5–6.4 µs of 39–102 µs *(field, E2)* | `few_tokens.md` §1–§2 |
| m 8–128 with 257 experts at inter 256, top-9 (0.3–4.5 routes per expert, estimated) | Bandwidth, then launches: one pass over the touched experts' weights plus a fixed cost per graph node. The folded kernel's times at 8–128 tokens (`few_tokens.md` §2, the table) lie within 6% of touched bytes / 6.5 TB/s + 2 nodes × 4.2 µs, and its three-node build's within 6% of the same with 3 nodes (estimated: touched experts = E · (1 − (1 − k/E)^m) for E experts, top-k and uniform distinct routing, 64–254 of 257 here, at 2.51 MB an expert; 6.5 TB/s is about what the read-only streams of 168 MB and more read in this section, 6.2–6.7; the node cost is that of `few_tokens.md` §1). By that estimate a change that keeps the bytes and the node count, a tile change among them, has only the last few percent to win: time one before working through tiles. With sorted expert blocks the node count follows from the stage-2 form: atomics need no further node, a fixed-order sum of a token's routes is a launch of its own (`grouped_sorted_tokens.md` §6). The estimate does not hold outside that range: the same kernel takes 1.4–1.6× it at 2 tokens and 16–19% more at 256 (9 routes per expert) (estimated); the sort, the rows computed and the output writes are not in it | `few_tokens.md` §1–§2; `grouped_sorted_tokens.md` §6–§7; `../patterns/memory_bound.md` |
| m 10–60 with 64 local experts | Expected bandwidth, as in the next row | `grouped_sorted_tokens.md` §3–§5 |
| Kimi-K3 SiTUv2, fp8 × MXFP4, model dim 3584, top-16, m 8–112: 896 experts at inter 384 (TP) or 112 of 896 local at inter 3072 (EP8) | Bandwidth: the weights of the experts the routes touch, 2.19 MB each at inter 384 and 17.5 MB at inter 3072 (estimated from the layout); count the touched experts from the inputs the kernel is measured on (`../patterns/memory_bound.md`, Rule out first): 121 and 520 of 896 at 8 and 48 tokens, 18, 53 and 90 of 112 at 8, 40 and 112. From 40 tokens up the FlyDSL kernels read them at 6.27–6.52 TB/s, aiter at 5.47–5.93 and a read-only stream of the same bytes at 6.54–6.64 (a 2 GiB Triton stream, int32 loads: 6.73), so 1–6% is left *(field, E11)*. At 8 tokens that stream is 79–81% of the FlyDSL call: the fixed costs around the GEMMs weigh. aiter / FlyDSL time 1.065 at 8 tokens and 1.088 at 48 (TP), 3.20 at 8, 1.134 at 40 and 1.106 at 112 (EP8, where aiter reads the touched 316 MB at 1.66 TB/s at 8 tokens) *(field, E11)*. With 896 experts aiter's output reads −2.9 to −3.1 dB against the FlyDSL TP kernel's at 8, 16 and 48 tokens while two builds of that kernel agree at 43.7 dB *(field, E11, E12)*, and the TP kernel matches the MXFP8 reference where aiter does not *(field, E15)*: check the output against the reference before reading a TP ratio | `../patterns/memory_bound.md`; `grouped_sorted_tokens.md` §2, §7; `few_tokens.md` |
| Kimi-K3 SiTUv2 at m 16384 | Every expert is touched (estimated: 16 routes a token). The FlyDSL call took 1430 µs with 896 experts (aiter 2038 µs, aiter / FlyDSL 1.417) and 1089 µs with 112 of 896 local (aiter 1506 µs, 1.375) *(field, E11)*: 1513 TF/s of useful FLOPs (2 · routes · N · K per GEMM, padding rows not counted; aiter 1062) with 896 experts and about 1990 with 112 local (routes taken as one eighth, estimated). The test case timed the whole call; time stage 1, stage 2 and TP's reduce apart with a per-kernel timer before tuning one of them | `grouped_sorted_tokens.md` §2, §6; `../gemm/mainloop.md` §7 |
| m 64–4096 with 33 local experts (model dim 6144, top-9, inter 2048) | Rows repeat per expert: m · 9 / 33 routes per expert, 17 at m 64 and 1117 at m 4096 (estimated). Tile-M 32–128; from m 512 several row tiles of one expert per weight sweep (2–9 of them), activations staged through LDS. aiter / FlyDSL time 1.181 at m 128, 1.160 at 256, 1.317 at 512, 1.670 at 1024, 1.068 at 2048 and 1.112 at 4096 *(field, E13, E14)*; at m 64 1.045 *(field, E13)*, a gain this small that can differ by GPU and is to be timed at the reader's own shape before it is relied on. Both kernels change structure with the token count, so the lead does not follow m: time a new token count or expert count against aiter | [fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md) |

## Techniques that apply

Problem → card section, for the expert GEMMs of a fused MoE (stage 1 and stage 2, both NT) and the kernels around
them. A row applies at every token count unless its problem names a range or a shape. The grouped cards other than
`grouped_sorted_tokens.md` were measured mostly on Primus-Turbo's kernels over contiguous rows, at hundreds to tens
of thousands of tokens per group (most at 4096, G = 32); `grouped_sorted_tokens.md` on MoE kernels at 8–16384
tokens per call. Reuse the mechanism and re-derive the number.

| Area | Problem | Read |
|---|---|---|
| Launches | A call that lasts tens of µs (a few tokens): decide the launches, count the graph nodes | `few_tokens.md` §1 |
| Launches | Remove the sort launch at 8–64 tokens | `few_tokens.md` §2 |
| Launches | Sort and quantization kernels around the GEMMs; fold per-token kernels into the sort launch | `grouped_sorted_tokens.md` §7 |
| Launches | Price a helper kernel (sort, quantizer, scale repack, reduce) by launching it again, not by its trace duration | `grouped_host_autotune.md` §7, `grouped_measurement.md` §6 |
| Launches | Kernel-argument preload; rows bound by launch and latency | `../gemm/small_m.md` §6, `../patterns/launch_floor_small_m.md` |
| Sorted-token mapping | Map sorted tokens to expert blocks, exit on the device, persistent stage 2 | `grouped_sorted_tokens.md` §2 |
| Sorted-token mapping | Under expert parallelism: sort and size the grid by the local experts, cap the grid | `grouped_sorted_tokens.md` §2 |
| Sorted-token mapping | An over-launched grid: exit on the raw workgroup id, then remap over the live count | `grouped_group_mapping.md` §3–§4, `grouped_sorted_tokens.md` §2 |
| Sorted-token mapping | Find a tile's expert on the device from per-expert counts or offsets (a sort folded into stage 1, or no per-block expert table): wave scan and ballot | `grouped_group_mapping.md` §5, `few_tokens.md` §2 |
| Sorted-token mapping | An expert id, row base or record count that feeds a descriptor; 64-bit per-expert weight bases at large expert counts | `grouped_group_mapping.md` §6–§7 |
| Sorted-token mapping | Experts that receive no route (most of them at a few tokens) | `grouped_group_mapping.md` §8; record-count clamp: `grouped_correctness.md` §3 |
| Per-size configuration | Grid shape and tile-N when the tokens fill only a few M-blocks | `grouped_sorted_tokens.md` §3 |
| Per-size configuration | Tile-M against the sort unit; halving a 256-row tile paid only while its grid fit one dispatch round | `grouped_sorted_tokens.md` §5, `grouped_tile_pricing.md` §3 |
| Per-size configuration | Split K over the waves of one workgroup (few tokens per expert) | `../gemm/small_m.md` §5, `grouped_sorted_tokens.md` §3 |
| Per-size configuration | Cache policy of the weight loads: one block per expert against repeated blocks | `grouped_sorted_tokens.md` §4, §8 |
| Per-size configuration | A configuration per token count: race offline on balanced and skewed routing at every token count it covers; where one compile serves many token counts, key on the static shape | `grouped_host_autotune.md` §3, §5; § Callers that compile per token count and capture the call below |
| Tile and occupancy | Tile size and waves per SIMD for the NT layout; the register wall at 256×256 (measured on another project's grouped GEMMs; the Kimi-K3 FlyDSL MoE kernels use tiles of at most 128×256 with 4 waves, short of it: read the VGPR count from the ISA before applying §1) | `grouped_tile_pricing.md` §1–§2 |
| Tile and occupancy | N (2 · inter dim, or model dim) not a multiple of tile-N: the half-tile body at the N edge | `grouped_tile_pricing.md` §4 |
| Tile and occupancy | An expert's rows not a multiple of tile-M: tail bodies and their hit rate under skew; skip the padding rows' MFMAs | `grouped_tile_pricing.md` §5, `grouped_sorted_tokens.md` §5 |
| Tile and occupancy | Few K iterations per tile (a short K, as stage 2 has at a small inter dim): the per-tile fixed cost, not the main loop | `grouped_tile_pricing.md` §6, `grouped_workflow.md` §5 |
| Tile and occupancy | Persistent grid, one tile per workgroup, or several tiles per workgroup | `grouped_scheduling.md` §6–§7, `grouped_sorted_tokens.md` §2 |
| Tile and occupancy | MFMA atom: scaled fp4, or bf16 on dequantized fp4 | `../gemm/mainloop.md` §5 |
| XCD placement | Tile order across XCDs, the dense rules | `../gemm/schedule_and_locality.md` §2 |
| XCD placement | Keep an M-block's N tiles on one XCD; race any remap against the hardware order | `grouped_sorted_tokens.md` §2–§3 |
| XCD placement | Several M-blocks per expert: an expert's weight slab on one XCD, group-aligned XCD runs, band width against K | `grouped_scheduling.md` §2–§4 |
| XCD placement | Fewer M-blocks per expert than XCDs × band (thin experts): every XCD sees another expert; `nt` on C | `grouped_scheduling.md` §2, `grouped_lowprec.md` §7 |
| XCD placement | Skewed routing: is the skew in the tile count or in the cost per tile | `grouped_scheduling.md` §1, `grouped_workflow.md` §3 |
| XCD placement | One grouped launch trails a dense GEMM of the same size: L2 locality across experts | `grouped_scheduling.md` §9 |
| Low precision | Preshuffled operands and MX scales | `../gemm/datapath.md` §10, §11 |
| Low precision | MX scales of the NT layout: four E8M0 per dword, the scale-load floor, tile heights fixed by the scale layout | `grouped_lowprec.md` §3–§4 |
| Low precision | A per-call scale repack or activation quantizer: what bounds it, its metadata in one prologue, all expert weights in one launch | `grouped_lowprec.md` §2, §5 |
| Low precision | A row pitch ≡ 64 mod 128 B on the contraction axis: pad K | `grouped_lowprec.md` §6 |
| Low precision | The gate/up activation fused into stage 1's epilogue; padded gate and up halves | `grouped_lowprec.md` §10, `../gemm/epilogue.md` §8 |
| Low precision | The C store and its cache bits | `grouped_lowprec.md` §7 |
| Low precision | MXFP4 short of 2× MXFP8: the feed per wave at one wave per SIMD | `grouped_lowprec.md` §9 |
| Stage 2 | Atomics or a fixed-order reduce; MXFP4 route rows; the reduce as its own launch | `grouped_sorted_tokens.md` §6, `../gemm/correctness.md` §8 |
| Correctness | Judge a port whose stage 2 uses atomics against its source | `few_tokens.md` §3 |
| Correctness | Gate inputs: skewed routing, experts with no route, many experts (64-bit offsets), row counts off the tile grid | `grouped_correctness.md` §1–§4 |
| Correctness | The SNR band per dtype; a reference that can see the error; prove a ragged body ran | `grouped_correctness.md` §6–§7 |
| Correctness | Deleting a barrier or a wait; a graded `vmcnt` | `grouped_correctness.md` §8 |
| Correctness | A kernel that passes alone and differs on a CU-limited stream or beside a second call: which condition points at which cause | `grouped_correctness.md` §11 |
| Measurement | A few tokens per call: cold weights, graph replay, the per-node floor, drift between batches | `grouped_sorted_tokens.md` §8, `../gemm/small_m.md` §1 |
| Measurement | The operating point: local experts per GPU, tokens per expert per call, the routing histogram, graph or eager | `grouped_measurement.md` §1–§2 |
| Measurement | A model trace: per-call sizes, FLOPs from tokens × top-k per layer, contention | `grouped_measurement.md` §3 |
| Measurement | Noise per cell under skewed routing; arm order | `grouped_measurement.md` §5 |
| Host path | No device→host reads, graph capture, caches, ragged dims handled in the kernel instead of per-call padding | `grouped_host_autotune.md` §1–§4; § Callers that compile per token count and capture the call below |
| K varying per group | A grouped GEMM that contracts over each group's tokens (a per-expert weight gradient; not part of `fused_moe`): run-time K loop, K tails, split-K over deep groups, beta = 1 | `grouped_variable_k.md` |
| Working order | Where to start on a grouped kernel, and what is usually dead | `grouped_workflow.md` |
| Between GPUs | EP or TP for the MoE layer at a few tokens per GPU (1–96 measured); the dispatch and combine | `../communication/ep_dispatch_combine.md` |

## Kernels to start from

A run starts from a whole kernel a case page carries (`../SKILL.md` § The book over a run). The tables name every
case page of a MoE layer, of its router and of its expert top-k, by the experts' dtype. A row says what the page's
title says: the layer, the token counts the page covers, the language its kernels are written in and their
structure. A page's own table lists the whole kernels it carries under `cases/sources/<page>/`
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

**MXFP4 experts.** The FlyDSL pages first, then the Gluon pages.

| Layer | Tokens | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| hidden 6144, top-9, 16×16-shuffled weights: 257 experts at inter 256 or 512, 65 and 33 experts at inter 2048 | 1–4096 | FlyDSL | no sort and two launches at 1–2 tokens; the sort folded into stage 1 or one prelude launch, mostly with an atomic stage 2, at 4–128; from 256 tokens sorted row tiles whose bf16, fp8 or MXFP4 route rows a separate launch sums in a fixed order, or an atomic stage 2 | [fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md) |
| the same layer with 257 experts at inter 256 | 8, 16, 32 and 64 | FlyDSL | the code of the kernel that folds the routing sort into stage 1: the sort rebuilt in LDS by every stage-1 workgroup, MXFP4 quantization of the gathered rows inside stage 1, an atomic stage 2 | [fused_moe_shuffled_16x16_few_tokens.md](../cases/fused_moe_shuffled_16x16_few_tokens.md) |
| hidden 4096, 513 experts, top-11, inter 256 or 512, 16×16-shuffled weights | 4–160 | FlyDSL | two launches: every stage-1 workgroup rebuilds the routing sort in LDS on 16-row expert blocks and quantizes its gathered rows to MXFP4, an atomic stage 2 walked XCD-major | [fused_moe_shuffled_16x16_dim4096_experts513_top11.md](../cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md) |
| under an expert mask, 32 of 257 experts local, top-2, hidden 4096, inter 4096, 16×16-shuffled weights | 8–65536 | FlyDSL | only routed rows quantized, into expert-sorted tiles; three launches on 16- or 32-row tiles to 4096 tokens, five on 128-row tiles above | [fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md](../cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md) |
| one expert a token (top-1), 256 experts, hidden 4096, inter 512, 16×16-shuffled weights | 8–65536 | FlyDSL | no combine and no atomic into `out`; up to 384 tokens two or three launches whose workgroups each sort the rows in LDS, above a prep launch and two tiled GEMMs | [fused_moe_top1_shuffled_16x16_dim4096.md](../cases/fused_moe_top1_shuffled_16x16_dim4096.md) |
| gpt-oss's clamped SwiGLU on bf16 activations, hidden 6144, 128 experts, top-4, inter 384 or 768, 16×16-shuffled weights | 1–248 | FlyDSL | fp4 weights converted in registers for bf16 MFMAs; a workgroup row per route up to 16 tokens, four launches on 16-row expert tiles above | [fused_moe_swiglu_shuffled_16x16_dim6144_top4.md](../cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md) |
| clamped SwiGLU on gate/up-interleaved weights, hidden 4096, top-6: 256 experts, or 32 / 64 local of 256 | 1–256 | FlyDSL | one workgroup per route and bf16 MFMAs at 1–8 tokens; routes sorted into expert blocks inside stage 1, MX-fp8 activations and a mostly atomic stage 2 at 16–256 | [fused_moe_interleave_swiglu.md](../cases/fused_moe_interleave_swiglu.md) |
| clamped SwiGLU on gate/up-interleaved weights, hidden 7168, top-6: 384 experts at inter 384 or 768, or 96 local of 384 at inter 3072; top-7: 385 experts at inter 384; hidden 5120 at inter 640 (129 experts, top-4, or 385 experts, top-7) | 1–64; 7–70 (top-7); 1–50 (hidden 5120) | FlyDSL | two launches on MX-fp8 activations, the routes taken one per workgroup row at 1–4 tokens and grouped by expert from 8 tokens (inter 384) or 16 | [fused_moe_interleave_swiglu_hidden7168.md](../cases/fused_moe_interleave_swiglu_hidden7168.md) |
| SiTUv2 on MXFP4 activations (4-bit weights and activations), hidden 3584, 896 experts, top-16, inter 384 | 1–255 | FlyDSL | aiter's two FlyDSL stages behind a head launch that sorts the routes, quantizes each token once and zeroes `out`, the head folded into stage 1 up to 16 tokens; builds by token range | [fused_moe_situv2_a4w4_dim3584.md](../cases/fused_moe_situv2_a4w4_dim3584.md) |
| SiTUv2 on MXFP8 activations, hidden 3584, top-16: 896 experts at inter 384, or 112 of 896 behind a mask at inter 3072 | 4–16384 | FlyDSL | nine drivers, a plan by token range over copies of aiter's two-stage MoE: the sort folded into stage 1 to 64 tokens, atomics or route rows and a reduce | [fused_moe_situv2_a8w4_dim3584.md](../cases/fused_moe_situv2_a8w4_dim3584.md) |
| the experts with the pre-expert RMSNorm inside, one unweighted bf16 row per route: model dim 4096, intermediate dim 4096, top-8, 32 of 256 experts on the rank, 16×16-shuffled weights | 1–8192 | FlyDSL | four kernels by token count; three launches up to 1691 tokens in one file and up to 512 in another, the norm and the MXFP4 quantization in a per-token gather that places rows with an atomic counter, the expert GEMMs with K split over waves on 16- or 32-row tiles; five launches above 512 tokens in the files that reach 8192, on 128-row tiles from 1024 or 1504 | [mxfp4_moe_norm_per_route_dim4096.md](../cases/mxfp4_moe_norm_per_route_dim4096.md) |
| expert-parallel, one call on each of 8 GPUs: 48 experts a GPU of 384, hidden 7168, top-6, inter 3072, MX-fp8 activations, clamped SwiGLU | 1–8192 per GPU | FlyDSL | quantization, fixed-slot dispatch, both GEMMs and the combine in one launch up to 512 tokens a GPU; two launches on a compact plan at 1024–8192 | [mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md](../cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md) |
| MiniMax-M2 layer, model dim 3072, top-8 of 256 routed experts: all 256 on the rank at intermediate dim 512, or 64 of them at 1536 | 1–16384 | Gluon | an fp32 VALU router and three launches at 1–16 tokens, job queues from relaxed atomic tickets at 32–256, a ticket or wave-ballot sort before the expert GEMMs from 1024 | [mxfp4_moe_gluon_dim3072.md](../cases/mxfp4_moe_gluon_dim3072.md) |
| Qwen2-MoE block, MXFP4 experts and a bf16 shared expert apart, model dim 4096, 512 routed experts, top-10, intermediate dim 256 | 1–16384 | Gluon | 23 kernels, 3 to 9 launches, the shared expert's GEMMs inside the routed launches; and the router + experts with an MXFP4 shared expert as an eleventh route at 4–40 tokens | [mxfp4_moe_gluon_dim4096.md](../cases/mxfp4_moe_gluon_dim4096.md) |
| DeepSeek-V2 / GLM layer, model dim 6144, 256 routed experts, top-8 and a shared expert, expert intermediate dim 256 or 512 | 1–4192 | Gluon | no sort and the top-k recomputed in the gate-up programs at 1–16 tokens, but for one kernel; ticket-placed expert jobs and a fixed-order reduce at 32–256; sorted expert tiles of run-time height from 1024 | [mxfp4_moe_gluon_dim6144.md](../cases/mxfp4_moe_gluon_dim6144.md) |
| latent MoE layer (Kimi-K3 on one rank of 8): model dim 7168, one bf16 front projection for the shared expert, the router and a 3584-wide latent input, 896 routed MXFP4 experts on MXFP8 activations, top-16, SiTU | 1–256 | Gluon | nine schedules, 3 to 7 launches; 18–240 tokens run padded to 32, 64, 128 or 256 rows | [mxfp4_latent_moe_gluon_dim7168.md](../cases/mxfp4_latent_moe_gluon_dim7168.md) |

**fp8 experts.** With 128 × 128 block scales in the first four rows.

| Layer | Tokens | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| MiniMax-M2 layer, model dim 3072, 256 routed experts, top-8, for a rank that holds all 256 experts or 64 of them | 1–16384 | Gluon | nine kernels by token count: the fp32 router on VALU dots, fp32 MFMAs or three bf16 terms; job queues from relaxed atomics or an atomic-free counting sort; both GEMM inputs quantized to fp8 per 1 × 128 in the kernels | [fp8_moe_gluon_dim3072.md](../cases/fp8_moe_gluon_dim3072.md) |
| DeepSeek-V2 layer with a shared expert, model dim 6144, 256 routed experts in one group, top-8, bf16 or fp32 correction bias, intermediate dim 256 or 512 | 1–32768 | Gluon | 33 kernels, 4 to 10 launches a call, dims taken from the call; one hands its gate-up GEMM to FlyDSL from 16384 tokens | [fp8_moe_gluon_dim6144.md](../cases/fp8_moe_gluon_dim6144.md) |
| Qwen3-MoE layer, model dim 6144, 160 experts, softmax top-8, intermediate dim 640, no shared expert | 1–16384 | Gluon | 11 kernels, 3 to 9 launches; the top-8 recomputed in each gate-up program at 1 token, ticket-placed expert lists at 32, atomic-free sorts from 256, a 256-row down at 10240+ | [fp8_moe_gluon_dim6144_experts160.md](../cases/fp8_moe_gluon_dim6144_experts160.md) |
| DeepSeek-V2 layer with a shared expert, model dim 7168, 256 routed experts in 8 groups, top-8 within the 4 best groups, intermediate dim 256 | 1–16384 | Gluon | sixteen kernels by token count, three to ten launches a call; at 8193–15360 tokens an atomic-free counting sort, a paired gate-up and a down GEMM that keeps a route block in registers over 14 weight tiles; the dims are literals behind an assert | [fp8_moe_gluon_dim7168.md](../cases/fp8_moe_gluon_dim7168.md) |
| Qwen2-MoE block, model dim 4096, 512 routed experts, top-10: the router; the fp8 experts with the routing given; router + experts in one call | 8–4096 (router), 8–128 (experts), 1–32 (router + experts) | Gluon | a split-K router of exactly 256 programs at 8–256 tokens with per-row top-10; router + experts in one call with fp64 logits rounded once | [moe_router_experts_gluon_dim4096.md](../cases/moe_router_experts_gluon_dim4096.md) |

**The router or the expert top-k as its own op, and a MoE inside a larger call.** A split-K router with per-row
top-10 in Gluon is in the last row of the table above.

| Op | Sizes | Language | What the page's kernels do | Page |
|---|---|---|---|---|
| routing by sqrt(softplus) scores with the shared expert appended: 128 experts with 3 routed slots or 384 with 6, plus one shared, bf16 logits and bias | 5–320 tokens (128 experts), 72–24455 (384 experts) | plain Triton | one launch, a wave per token: aiter's sorting network in each lane, a k-way merge over the lanes, one store of each output | [moe_router_sqrtsoftplus_shared_slot_triton.md](../cases/moe_router_sqrtsoftplus_shared_slot_triton.md) |
| biased top-16 of 896 experts per token (aiter's `biased_grouped_topk`, every group kept), bf16 logits and bias | 893 and 2732–16384 tokens | FlyDSL | fast fp32 keys bound the top 16 and the candidates are ranked by the reference's key, in one launch; a `@flyc.jit` launcher that runs Python on every call, slower than aiter when called eagerly | [biased_topk_eager_host_time.md](../cases/biased_topk_eager_host_time.md) |
| a decoder layer in one call at TP8: model dim 6144, fp8 linears, sparse attention over a top-2048, 256 experts or a dense MLP | 1–8 rows | FlyDSL | one launch a rank: 256 resident workgroups walk 12–19 stages, hand on through launch-tagged mailboxes and sum over the 8 GPUs through mapped peer buffers | [decoder_layer_one_call_flydsl_dim6144_tp8.md](../cases/decoder_layer_one_call_flydsl_dim6144_tp8.md) |

Besides the case pages:

- **What a page holds, and three kernels timed again.** What each kernel runs at each token count and how is in
  § Mechanism of its page, the excerpts of its code there or under § Code, and what it measured in § Result. A
  § Result holds at the shapes and token counts it lists, on its build and ruler. Timed again against aiter, the
  257-expert kernel of [fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md) read 2.00× at m 2, as
  its page gives, and the two interleave kernels
  ([fused_moe_interleave_swiglu.md](../cases/fused_moe_interleave_swiglu.md),
  [fused_moe_interleave_swiglu_hidden7168.md](../cases/fused_moe_interleave_swiglu_hidden7168.md)) read less than
  their pages give: 1.57× (hidden 4096, 256 experts, inter 256, m 4) and 2.13× (hidden 7168, 384 experts, inter
  384, m 4) *(field, E16)*. Time a kernel against aiter at your own shape before building on its speedup. What to
  read each kernel for, row by row with its case section: `../flydsl/kernels/flydsl_kernel_library.md` § FlyDSL
  MoE kernels described in the case pages.
- **aiter's FlyDSL MoE families** and their knobs: `../flydsl/kernels/flydsl_kernel_library.md` § Other
  FlyDSL families in the baseline aiter (MoE). aiter is the baseline; price it by calling
  `aiter.fused_moe.fused_moe` (`grouped_sorted_tokens.md` §8) with the environment the task's baseline sets:
  `AITER_SITUV2_A8W4=1` for SiTUv2, `AITER_BF16_FP8_MOE_BOUND=0` for gate mode interleave (fp8 at every m). With
  16, below 16 rows aiter runs its bf16-activation kernels, another family than the one a task is judged against.
- **FlyDSL v0.3.2's `kernels/moe/`** and how aiter's copies differ: `../flydsl/moe.md` § grouped_sorted_tokens
  §1.
- **Primus-Turbo's FlyDSL grouped GEMMs** (group offsets over contiguous rows; NT, NN and K varying per group):
  `../flydsl/moe.md` § INDEX Kernel map, and § Expert GEMM (grouped GEMM) below.

## Expert GEMM (grouped GEMM)

The grouped-GEMM package: the expert GEMMs of a MoE layer are grouped GEMMs, and these cards
cover them. Pinned sources: AMD-AGI/Primus-Turbo@ca1fdd67 (primus_turbo/flydsl/{grouped_gemm,utils}); ROCm/FlyDSL@dd8373349 (v0.3.2; kernels/moe).

How to write and optimize a grouped GEMM on gfx950 (MI350/MI355X; the FlyDSL side: `../flydsl/moe.md`): one launch
that runs G independent GEMMs whose sizes differ per group, as in a mixture-of-experts layer. The cards cover three
layouts, in bf16, fp8 with per-tensor scales, MXFP8 and MXFP4, with GLU/dGLU epilogue fusion:
- M split per group, each group with its own weight: NT, `A[M_total, K] × B[G, N, K]`. Every MoE expert GEMM
  (stage 1 and stage 2, at any token count) has this layout, and so does a forward pass.
- M split per group, contracting the weight along its other axis: NN, or NT on a transposed copy (an input
  gradient, dgrad).
- K varying per group: TN, the contraction runs over each group's tokens (a weight gradient, wgrad).

Expert GEMMs whose rows are gathered by sorted token ids have one card of their own, `grouped_sorted_tokens.md`;
the other cards apply to them wherever they treat the NT layout, at the token counts each section states.

A grouped GEMM is a dense GEMM plus a group dimension. The main loop, MFMA atoms, LDS layout, DMA, scheduling
hints, epilogue basics and the measurement protocol are the same as for dense GEMM and live in `../gemm/`; the
cards here cover what the group dimension adds: mapping tiles to groups, ordering them under token skew, the
per-tile fixed cost that small groups expose, K varying per group, scales and quantization per group, the host
path, and the gates and rulers that a skewed distribution needs.

**Three sources, used together.**
- **Primus-Turbo's FlyDSL grouped GEMMs** (`primus_turbo/flydsl/grouped_gemm/` at main `ca1fdd67`), which take
  group offsets over contiguous rows rather than sorted token ids. They keep group metadata on the device, launch
  a static upper-bound grid, find each tile's group
  on the device (a lane-resident prefix table in the MXFP4 kernels and in the fp8 kernels above eight groups),
  order tiles across XCDs, split deep variable-K groups with a deterministic reduce, and race most
  configurations on balanced synthetic data. The cards cite them by file and line.
- **FlyDSL's own MoE GEMMs** (`kernels/moe/` in v0.3.2): sorted-token, per-M-block expert ids, persistent
  stage 2.
- **Measured grouped-GEMM work**, marked `*(field, E<n>)*`: what moved wall time and what did not.

- FlyDSL facts are stated for v0.3.2.
- Numbers marked `*(field, E<n>)*` are measured values; `E<n>` names the line under the card's `## Evidence` that
  gives the conditions. Read them as magnitudes, not targets.
- Constants in the Turbo and FlyDSL kernels the cards cite (tile tables, band widths, group-count limits, adoption
  margins) were tuned on specific shapes and distributions. Reuse the mechanism and re-derive the number.
- Signed percentages of wall time, throughput or a score are speed changes (+ = faster) unless the sentence says
  faster or slower; a sign next to a named quantity (time, cycles, sclk, a counter, bytes, registers) is the change
  of that quantity. Not every evidence line of the cards follows this: `grouped_measurement.md` E2 (the training
  step) and `grouped_workflow.md` E9 (the upper-bound grid) print changes of time, + = slower. Where an
  evidence line gives the numbers before and after, read the direction from them, not from the sign.
- Occupancy is stated as waves per SIMD or workgroups per CU, explicitly.

In FlyDSL: `../flydsl/moe.md` § INDEX Expert GEMM (grouped GEMM).

### Callers that compile per token count and capture the call

For a fused MoE, whose call takes a whole MoE block, start
at § Techniques that apply above, which routes each problem at any token count to its card section (at a few tokens
first `few_tokens.md`, then `grouped_sorted_tokens.md`). Several grouped cards assume a caller that compiles once
for many token counts and owns its weights. Under a caller that compiles one kernel per token count, may capture any
later call into a CUDA graph, overwrites its weights in place and checks the whole output, read them as follows:
- **Cache keys.** A compile function caches by the full shape, M included: one compile per token count. The rule
  against keying on `M_total` (`grouped_host_autotune.md` §3) is for callers that compile once for many token
  counts, whose token count changes from call to call. Bound a cache with `@functools.lru_cache(maxsize=...)`, not
  with module-level state such as MX4's `_bound_caches`.
- **No tuner in launch code.** A size compiles on its first, uncaptured call, every `beta` variant included, and
  later calls may run inside a graph capture. The capture-time tuner of `grouped_host_autotune.md` §2, the
  races on a call's own data of §5 and the beta ranking of §6 become a configuration chosen from the shape in the
  compile function, raced offline; §8's logged build errors stay in that offline script.
- **Nothing derived from an argument survives a call.** The `(id(weight), weight._version)` cache of
  `grouped_host_autotune.md` §3 and quantizing weights once per weight update (`grouped_lowprec.md`
  §1) are not available: repack on every call. A caller that overwrites weights with `.data.copy_()` keeps
  both the address and `_version`. Handle ragged dimensions in the kernel (`grouped_host_autotune.md` §4).
- **Scratch.** Scratch kept per shape, or captured at a fixed address in a CUDA graph, holds what an earlier call
  left: every scratch element a call reads must have been written by that call. The persistent split-K bands of
  `grouped_variable_k.md` §9, sized for the deepest geometry, meet that when the fold reads band s of a tile only
  where this call's own group offsets cut piece s (the piece count derived on the device from the offsets the GEMM
  used), and fail when the fold sums every band the deepest geometry has. On a torch emulation of a split-K grouped
  weight-gradient GEMM (8 groups, 1024 × 512, 8192 tokens in 1024-token pieces, 112 MiB of fp32 bands), a deep call
  then a balanced one left a relative max error of 2.48 in the second output with the fold over every band (1.54
  heavy then balanced, 1.09 deep then heavy), eager and under graph replay alike, against 2.0–2.5e-6 with the fold
  over this call's cut, with every band written by every call, or with the bands zeroed per call *(field, E17)*. To
  tell which fold a kernel has, run a deep geometry, then a shallow one, and compare with a fresh-scratch reference.
  Zeroing the 112 MiB of bands took 16.5 µs a call *(field, E17)* (about 7 TB/s, estimated): price it by the band
  bytes against the GEMM's time.
- **Every output element is checked.** Write all of the output, zeros for empty groups included; the workaround of
  `grouped_correctness.md` §3, a fingerprint of only the region the kernel is specified to write, does not apply.

### Start here

| You are… | Read |
|---|---|
| starting on a grouped GEMM, or deciding what to try next | `grouped_workflow.md` |
| mapping tiles to groups: grid size, group lookup, empty groups, 64-bit offsets | `grouped_group_mapping.md` |
| ordering tiles across XCDs and groups, handling token skew, choosing persistent or not | `grouped_scheduling.md` |
| choosing a tile, occupancy or boundary body per layout; pricing small groups | `grouped_tile_pricing.md` |
| working on a grouped GEMM whose K varies per group (the contraction runs over each group's tokens), split-K over deep groups, beta=1 accumulation | `grouped_variable_k.md` |
| adding fp8, MXFP8 or MXFP4: scale preshuffle and packing, quantization, stores, GLU fusion | `grouped_lowprec.md` |
| launching without host syncs, CUDA graphs, caching, autotuning across distributions | `grouped_host_autotune.md` |
| benchmarking grouped kernels: shapes, distributions, deployment conditions, noise | `grouped_measurement.md` (with `../gemm/measurement.md`) |
| writing or trusting a correctness gate for grouped kernels | `grouped_correctness.md` (with `../gemm/correctness.md`) |
| working on a MoE expert GEMM over sorted token ids (fused MoE stage 1 or 2, any token count): the sort, work mapping, cache policy, stage 2 | `grouped_sorted_tokens.md`, then § Techniques that apply above for the other cards |
| working on the main loop, LDS, DMA, MFMA atoms or the epilogue itself | `../gemm/INDEX.md` |
| choosing EP or TP for a MoE layer at a few tokens per GPU, or working on the dispatch and combine between GPUs | `../communication/ep_dispatch_combine.md` |

### Kernel map

In FlyDSL: `../flydsl/moe.md` § INDEX Kernel map.

### Cards

| Card | One line |
|---|---|
| `grouped_workflow.md` | what the group dimension changes, working order per layout, what is usually dead |
| `grouped_group_mapping.md` | device-side group metadata, upper-bound grids, tile→group lookups and their cost, empty groups, 64-bit bases |
| `grouped_scheduling.md` | XCD and L2 order across groups, where the skew lives, longest-first, persistent vs one tile per workgroup |
| `grouped_tile_pricing.md` | tile and occupancy per layout, boundary and tail bodies, the per-tile fixed cost of small groups |
| `grouped_variable_k.md` | K varying per group: run-time K loops, scale timing, store-bound short groups, deterministic split-K, beta=1 accumulation |
| `grouped_lowprec.md` | fp8/MX scale preshuffle and packing, quantization share, K padding, store forms, GLU/dGLU fusion |
| `grouped_host_autotune.md` | no host syncs, graph vs eager launch, caching, races on balanced data, beta and ranking |
| `grouped_measurement.md` | shapes and distributions, deployment conditions, FLOP accounting, per-cell noise |
| `grouped_correctness.md` | skewed and empty groups in the gate, out-of-bounds reads, MX probes, determinism vs correctness |
| `grouped_sorted_tokens.md` | sorted-token MoE expert GEMMs at any token count: work mapping, persistent stage 2, cache policy, a few M-blocks per expert |

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one run of 2026-10 on the kernels as they were then, ruler not stated in the record; later builds of the kernels read differently] speedup over aiter at m 1: 2.472 (257 experts, inter 256), 1.258 (33 experts, inter 2048), 1.353 (65 experts, inter 2048), 3.015–3.359 (clamped SwiGLU, four kernels; hidden 4096 with 256 experts, top-6: inter 512 3.089, inter 256 3.015)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=1, per-kernel CUDA-graph timer (Kineto); one run per arm] 39.09–102.04 µs per call with a separate sort node, 34.38–95.67 µs with it folded into stage 1, at m 8–64 (257 experts, inter 256)
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, Triton 3.8.0, aiter dbd8bf5, N=5, graph wall clock, 1 GiB flush per call, flush-only graph subtracted] share of a call's time that a Triton read-only stream of the touched experts' weight bytes takes, less one 1.52 µs empty launch, at m 1 / 2: 257 experts at inter 256 33.1% / 46.3% (22.6 / 45.1 MB); 33 and 65 experts at inter 2048 66.9–75.1% (180.5–320.9 MB)
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] aiter / FlyDSL time 1.065 at 8 tokens, 1.088 at 48 (896 experts, inter 384), 3.20 at 8, 1.134 at 40, 1.106 at 112 (112 of 896 local, inter 3072), 1.417 (896 experts) and 1.375 (112 local) at 16384; touched weight bytes over the call time: FlyDSL 5.41 / 6.51 TB/s at 8 / 48 tokens (896 experts; 121 / 520 touched, 267.1 / 1148.0 MB), 5.33 / 6.27 / 6.52 TB/s at 8 / 40 / 112 (112 local; 18 / 53 / 90 touched, 315.9 / 930.0 / 1579.3 MB); aiter 5.10 / 5.93 and 1.66 / 5.47 / 5.78 TB/s; a read-only stream of the same bytes 6.54–6.71 TB/s, 0.79–0.81 of the FlyDSL call at 8 tokens and 0.94–0.995 from 40; a 2 GiB Triton read-only stream (int32 loads, 8 warps) 6.73 TB/s; the whole call at 16384 tokens 1430 µs (aiter 2038) with 896 experts, 1089 µs (aiter 1506) with 112 local; output SNR against aiter's −3.07 / −2.94 dB at 8 / 48 tokens and 28.5 dB at 16384 (896 experts), 46.1–54.6 dB (112 local); same-arm control 1.0003 (FlyDSL fused MoE against aiter's fused_moe, Kimi-K3 SiTUv2, fp8 activations × MXFP4 weights, model dim 3584, top-16, beta 4, linear beta 25) check: checks/moe__INDEX__01_bottleneck_by_regime/check_2.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b, N=3, whole-output SNR on the same inputs, run again on a second GPU] two builds of the TP kernel against each other 43.7 dB at 8 and 16 tokens, a build against its own repeat 44.3–45.2 dB, each build against aiter −3.07 dB at 8 tokens and −2.96 at 16 (FlyDSL fused MoE, Kimi-K3 SiTUv2, fp8 × MXFP4, model dim 3584, 896 experts, top-16, inter 384) check: checks/moe__INDEX__01_bottleneck_by_regime/check_6.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, aiter a6c759b, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] aiter / FlyDSL time at m 1 / 2 / 8: 2.47 / 1.94 / 0.928 (257 experts, inter 256); at m 1 / 2: 1.243 / 1.058 (33 experts, inter 2048), 1.288 / 1.071 (65 experts, inter 2048); at m 1, clamped SwiGLU, model dim 4096, 256 experts, top-6: 3.30 (inter 512), 2.25 (inter 256); at m 64 / 512 / 4096 with 33 experts: 1.045 / 1.317 / 1.112; a Triton read-only stream of the touched weight bytes: 2.24 TB/s for 10.0 MB, 4.12 for 20.1, 4.35 for 22.6, 5.44 for 45.1, 6.50 for 168.0, 6.23–6.36 for 180.5, 6.65 for 300.8, 6.59 for 320.9 MB; same-arm control 1.0000 (FlyDSL fused MoE against aiter's fused_moe, MXFP4 weights in aiter's 16×16 preshuffle, model dim 6144, top-9) check: checks/moe__INDEX__01_bottleneck_by_regime/check_1.py
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] aiter / FlyDSL time 1.181 / 1.160 / 1.670 / 1.068 at m 128 / 256 / 1024 / 2048; same-arm control 1.0001 (FlyDSL fused MoE against aiter's fused_moe, MXFP4 weights in aiter's 16×16 preshuffle, model dim 6144, 33 experts, top-9, inter 2048) check: checks/moe__INDEX__01_bottleneck_by_regime/check_7.py
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b, N=3, whole-output SNR against references computed with bf16, MXFP8 and MXFP4 activations on the same inputs, run again on a second GPU] SiLU, gate and up separated, preshuffled weights, model dim 4096, inter 256, 64 tokens: aiter and the FlyDSL kernel 26.47 dB against MXFP4, 13.34 against bf16; SiTUv2, model dim 3584, 896 experts, inter 384: the FlyDSL kernels 36.17 / 36.57 dB against MXFP8 at 16 / 64 tokens, aiter −2.99 / −2.96 dB; clamped SiLU, gate mode interleave, aiter run with AITER_BF16_FP8_MOE_BOUND=0: aiter 48.02 / 48.06 dB against MXFP8 and 26.55 / 26.61 against bf16 (model dim 4096, inter 512, 16 / 256 tokens), 36.52 / 35.48 against MXFP8 and 25.94 / 26.44 against bf16 (model dim 7168, inter 384, 1 / 64 tokens); the FlyDSL kernels 35.61 / 35.97 (hidden 4096) and 66.17 / 55.22 (hidden 7168) against MXFP8, 26.15–26.64 against bf16; gpt-oss SwiGLU, separated, model dim 6144, inter 768: aiter 49.19 / 49.23 dB against bf16 and 12.47 / 12.48 against MXFP4 at 128 / 248 tokens, 11.91 / 11.99 against bf16 and 15.44 / 15.39 against MXFP4 at 256 / 512; the FlyDSL kernel built for fewer than 256 tokens 81.77 / 82.64 dB against bf16 at 128 / 248; same-kernel timing control 1.0002 (aiter's fused_moe and FlyDSL fused MoE kernels, MXFP4 weights) check: checks/moe__INDEX__00_what_it_computes/check_1.py
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, aiter a6c759b, N=3, kernel time of CUDA-graph replays with the cache flushed before each call, 16 paired rounds per process, run again on a second GPU] aiter / FlyDSL time: 1.998 (14.89 against 29.73 µs; 16×16-shuffled weights, hidden 6144, 257 experts, top-9, inter 256, m 2); 1.574 (13.66 against 21.48 µs; clamped SwiGLU, gate and up interleaved, hidden 4096, 256 experts, top-6, inter 256, one workgroup per route, m 4); 2.126 (20.23 against 42.92 µs; the same at hidden 7168, 384 experts, inter 384, m 4); same-arm control 1.0002 (the case pages' FlyDSL fused MoE kernels against aiter's fused_moe) check: checks/moe__INDEX__03_kernels_to_start_from/check_1.py
- E17 [2026-11, gfx950 (MI355X), torch 2.11 (a torch emulation, no FlyDSL kernel), N=3, relative max error of the second call's output against a fresh-scratch reference, eager and CUDA-graph replay; the band zeroing as kernel time of CUDA-graph replays, 16 paired rounds per process; run again on a second GPU] second call with persistent bands and a fold over every band: 2.484 (deep then balanced), 1.542 (heavy then balanced), 1.087 (deep then heavy), eager and graph alike; fold over this call's cut, every band written by every call, or bands zeroed per call: 1.955e-6 / 2.514e-6; zeroing 112 MiB of fp32 bands 16.52 µs; same-arm control 1.0000 (split-K grouped weight-gradient GEMM emulated with bmm over gathered pieces, 8 groups, M 1024, N 512, 8192 tokens, 1024-token pieces) check: checks/moe__INDEX__05_callers_that_compile_per_token_count_and/check_1.py
- S1 ROCm/aiter@285579b62:aiter/fused_moe.py:1071 gate mode interleave on gfx950 with interleaved weights: bf16 activations below `AITER_BF16_FP8_MOE_BOUND` tokens, fp8 from it; the bound is 256 when the variable is unset (:1040)
- S2 ROCm/aiter@285579b62:aiter/fused_moe.py:1062 SwiGLU, gate and up separated: bf16 activations below `GPTOSS_SWIGLU_MXFP4_BF16_BOUND` tokens, MXFP4 from it; 256 when unset (:110)
