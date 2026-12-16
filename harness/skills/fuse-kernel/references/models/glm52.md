# GLM-5.2 (SGLang): fusion map

**Scope.** GLM-5.2 FP8 and MXFP4 checkpoints on SGLang 0.5.23 (AKLR's stack image), TP8 on MI355X, the daily e2e
recipe (8K in / 1K out, concurrency 1-48, no speculative decoding: rows per step = requests in flight). Traces:
one rank's torch-profiler windows with AKLR on and `AKLR_TRACE=all`, 2026-11-30, main bbf6a308. Model: hidden 6144,
78 layers (75 with MoE), 64 heads (8 per rank), q latent 2048, kv latent 512, MoE 256 + 1 experts, top-8,
intermediate 256 per rank; the sparse indexer runs in 21 layers. Source read: `sglang` v0.5.23, `aiter` a6c759b1f.

## The step at a glance

| Checkpoint | Requests = rows | Kernels / step | Step ms (tracer removed) | Saved at tier A / A+ / B (share of the step) |
|---|---|---|---|---|
| FP8 | 1 | 1582 | 5.32 | 19% / 24% / 38% |
| FP8 | 8 | 1655 | 8.25 | 14% / 17% / 26% |
| FP8 | 16 | 1885 | 10.14 | 14% / 16% / 25% |
| MXFP4 | 1 | 1198 | 4.13 | 11% / 15% / 34% |
| MXFP4 | 8 | 1124 | 5.79 | 6% / 8% / 22% |
| MXFP4 | 16 | 1279 | 7.00 | 9% / 10% / 22% |

Tiers with the catalogue beside this page (`glm52.catalogue.json`), at 1.6 us a launch. With candidate 1 served
(`block_fp8_linear`: built and measured, not in AKLR) the FP8 step at 1 request is 1240 kernels and 3.82 ms.

88% of an FP8 step's kernels are launch-bound at one request. The gap between A+ and B is the MoE's up -> down
and the chains of several GEMMs: only waits remove those launches. Past 16 requests the kernels' own work takes over.

## Chains of a decode step

| Chain (kernels in launch order) | Per step | Owning function | What each kernel needs of the one before |
|---|---|---|---|
| FP8 attention: `dynamic_per_group_scaled_quant` -> split-K FP8 GEMM (qkv_a) -> `_gemm_a8w8_blockscale_reduce` -> `fused_qk_rmsnorm` -> quant -> FP8 GEMM (q_b) -> `_fused_fp8_bmm_rope_cat_and_cache_mla` -> `_panel_partials` -> `_merge` -> `_batched_gemm_a8w8...` (v absorb) -> quant -> FP8 GEMM (o_proj) | 78 (12 launches) | `forward_absorb_rocm_prepare` (qkv_a to the cache write) and `forward_absorb_rocm_core` (`forward_mla_rocm.py:493`, `:815`); each quant + GEMM is `fp8_utils.aiter_w8a8_block_fp8_linear` (`fp8_utils.py:1648`) | quant: whole (per 1 x 128 group) but only of the rows the GEMM reads; reduce: whole (split parts); rmsnorm: whole; bmm/rope/cache: each head's 256 columns; merge: whole; v absorb: heavy; then an all-reduce ends the chain |
| FP8 MoE: `_prepare` -> `_local_up` -> `_local_down` -> `_combine` (1-5 rows; other kernel sets above) | 75 (4 launches) | AKLR `deepseek_v2_fp8_moe` on `DeepseekV2MoE.forward_normal` | prepare: whole (routing); up, down: heavy; combine: whole |
| MXFP4 attention: `_project_async` -> `_finish` -> `_gemm_a16_w16` (q_b) -> `_fused_fp8_bmm_rope_cat_and_cache_mla` -> `_sparse_mla_split_k` -> `_sparse_mla_reduce` -> `_batched_gemm_a8w8...` -> `_gemm_a16_w16` (o_proj) | 78 (8 launches) | as above; the first two are AKLR `mla_qkv_a_norm` | `_finish`: whole (fold + norms); reduce: whole |
| MXFP4 MoE: `_router_linear` -> `_select_and_up` -> `_activate_quantize` -> `_padded_down` (1-2 rows; 3 launches at 4-18) | 75 (4 launches) | AKLR `deepseek_v2_mxfp4_moe` | router: heavy (GEMV); select: whole; activate+quant: whole per route; down: heavy |
| Indexer: `wv_splitk_small` / `dual_gemv` -> `qk_rope_hadamard_quant` -> `logits_hist_m` -> `k_scatter` | 21 (4 launches) | `dsa_indexer.Indexer.forward_cuda` | not classified yet |

## Already fused: do not redo

- SGLang's `smallm_fp8_blockscale_gfx950` runs quant + FP8 GEMM in one launch for five (N, K) pairs of other
  models; none is GLM-5.2's, so the FP8 chain above still launches 261 quantizers a step.
- q-absorb bmm, RoPE, concat and the KV write are already one kernel (`_fused_fp8_bmm_rope_cat_and_cache_mla`).
- The all-reduce after attention and after the MoE is aiter's fused all-reduce (155 a step): the chain boundary.

## AKLR today (measured: `served` on the run's log, `census`, `opcheck`)

- `deepseek_v2_fp8_moe`: served at rows 1, 2, 4-6, 8-16/4, 24, 32, 128, 256; `no_workload` at 40, 56, 80, ...;
  `not_measured` at 48-192/24; `not_qualified` at 64. Kernel: 4 launches at 1-5 rows, 5 at 8, 6 at 9-12. At 1 row:
  baseline 12 launches, 39.9 us replay; kernel 4 launches, 12.6 us replay (20.0 on validate's clock).
  Listing audit (rows 1-48, main bbf6a308; main c113bd13 has since measured the kernel whose source holds
  `_NARROW_DOWN_TOKENS` at 22-60 rows; the schemas are in `aklr/plugins/sglang/models/deepseek_v2/impls/triton/deepseek_v2_fp8_moe_num_expert_group1_topk_group1_shuffled_16x16_model_dim6144_n_routed256_inter_dim256/`): 13, 15, 17, 19, 21, 23, 25, 27, 29,
  31, 33-35, 37-41 and 43-47 rows are listed by nothing, and that kernel is right at all of them, 1.11-1.56 times
  the baseline (11-40 us a call). The listed kernel is not the fastest committed one at 2 rows (the kernel whose
  source holds `_fused_down_combine`, listed at 1 row: 2.7 us a call less), 8 rows (the same kernel: 6.5 us) and
  14-32 rows (the `_NARROW_DOWN_TOKENS` kernel: 6-9 us; 9.0 us at 16 rows): 0.20, 0.49 and 0.68 ms a step at
  concurrency 2, 8 and 16.
- `deepseek_v2_mxfp4_moe`: kernel 4 launches at 1-2 rows, 3 at 4-18, 5 at 30-256. At 1 row: baseline 8 launches,
  27.6 us replay; kernel 4 launches, 11.3 us replay (17.6 validate). Listed rows up to 18: 1, 2, 4, 6, 8, 12, 16,
  18. At 3, 5, 7, 9-11 and 13-15 rows the op runs the baseline (6 launches, 29-55 us replay), although the 3-launch
  kernel listed at 6 and 18 rows (the schema whose kernel holds `for 6 and 18 tokens`) and the one at 8 and 16 (the
  schema whose kernel holds `for 8 or 16 tokens`; both in `aklr/plugins/sglang/models/deepseek_v2/impls/triton/deepseek_v2_mxfp4_moe_shuffled_16x16_model_dim6144_n_routed256_inter_dim256/`) are right at every
  one of them (`opcheck --also`): 16.0 us replay at 3 rows, 21.0 at 5, 23.7 at 7, 29-30 at 9-10, 34.8 at 11, 34-39 at 13-15,
  1.16-1.75 times the baseline on validate's clock.
- `mla_qkv_a_norm` (BF16 only): MXFP4 served, 2 launches, 4.9-5.8 us replay at 1-16 rows against the baseline's
  8.0-9.2; on FP8 its route returns `out_of_contract`.
- `dsa_sparse_mla_decode`: FP8 served at 1-216 rows by Triton kernels in 2 launches (4.4 us replay at 1 row) and by
  a FlyDSL kernel in 1 launch at 32 rows only; `not_qualified` at 12, 24. On MXFP4 every sparse-attention route
  returns `out_of_contract`: the KV pool passes 2 GB and the contract caps it (`dsa_backend/contract.py`).
- `dsa_indexer` routes and `moe_topk.select_experts`: `out_of_contract` on both checkpoints.

## Candidates, ranked

By return for the effort: 8 first (a longer workload list), then 1 (done), 3, 6. Candidates 2, 4 and 5 were built
and are not worth listing: their launches are stages and folds.

| # | Run | Kind | Launches now -> after | Floor saving (share of the step) | Technique | Difficulty | Main risk |
|---|---|---|---|---|---|---|---|
| 1 | FP8: quant + GEMM (+ reduce) of qkv_a, q_b, o_proj and five smaller linears | across a function (`aiter_w8a8_block_fp8_linear`) | 7 -> 3 per layer (-342 a step) | 9.5% at 1 row by the floor; **done as `block_fp8_linear` (built and measured, not in AKLR): throughput +13.7 / +19.8 / +10.3 / +8.7 / +3.9% at concurrency 1 / 2 / 8 / 16 / 48, median ITL 7.20 -> 5.74 ms at 1** | T1, prologue (quantize the rows the GEMM reads) | done | rows above 64 are not listed |
| 2 | MoE, both checkpoints | inside an AKLR op | 4 -> 1 per layer (-225 a step) | 6.9% (FP8), 8.7% (MXFP4) at 1 row by the floor; **measured: one launch against the fastest committed kernel, replay us: MXFP4 10.96 / 11.06 at 1 row, 12.87 / 13.12 at 2, a loss from 4; FP8 11.68 / 12.08 at 1 row, 18.48 / 18.43 at 2, a loss from 4; at the unlisted MXFP4 rows the committed 3-launch kernel beats it too (except 3 rows: 15.6 against 16.0)** | T5: every stage behind a bounded wait; a stage that gives up is taken over (MXFP4) or recomputed (FP8) | done, not worth listing | a stage boundary inside a launch costs what the launch does |
| 3 | MXFP4 sparse attention not served | coverage gap (not fusion) | - | the op's whole gain on MXFP4 | lift the 2 GB pool cap (64-bit offsets in 13 kernels) | medium | contract change |
| 4 | `mla_qkv_a_norm`: project + finish | inside an AKLR op | 2 -> 1 (-78) | 3.0% by the floor; **measured: a one-launch FlyDSL kernel wins by 0.4 us at 1 row (0.8% of the step), ties at 2, loses from 4** | T4, last finisher runs the fold and the norms | done, not worth listing | the finisher reads the 2624-wide row on one CU |
| 5 | Sparse attention: partials + merge | inside an AKLR op | 2 -> 1 (-78) | 2.4% by the floor; **measured: a one-launch FlyDSL kernel wins 0.5 us at 1-2 rows (0.7% of the step), ties at 4, loses from 8; it is twice as fast as the committed one-launch kernel** | T3, every wave folds one slice, bounded wait | done, not worth listing below 32 rows | the hand-off costs what the merge launch did |
| 6 | FP8: `fused_qk_rmsnorm` between the qkv_a and q_b linears | across a function | 1 -> 0 (-78) | 3.3% of the 3.82 ms step by the floor | prologue (T1), not a last finisher: the q_b linear's workgroups already read whole rows to quantize them, and the norm adds one scale a row; the k norm goes to the cache-write kernel's front or to a few extra workgroups (T6) | medium | needs #1; no single SGLang function holds the norm and q_b: two cooperating routes or a route on the prepare stage |
| 6b | MXFP4: `mla_qkv_a_norm` (project, finish) + the bf16 q_b GEMM | across a function (`forward_absorb_rocm_prepare`) | 3 -> 1 (-156) | 3.9% by the floor; **done as `mla_qkv_a_norm_q_b` (built and measured, not in AKLR; 1-8 rows): 10.87 us against 13.88 at 1 row, 13.91 against 14.26 at 8; median ITL -3.4 / -2.5 / -1.9 / +0.2% at 1 / 2 / 4 / 8 requests** | stages in one launch (tagged mailboxes, the dispatch id as the tag); q_b's weights load behind the norm's wait | done | the q_b stage polls every token's row: no gain at 8 rows |
| 7 | q_b GEMM + `_fused_fp8_bmm_rope_cat_and_cache_mla` | across a function | 2 -> 1 (-78) | 2.4% (FP8), 3.0% (MXFP4) | epilogue per head (a head's 256 columns in one workgroup) | high | the KV write moves into the GEMM launch |
| 8 | MoE workload lists: rows nothing is listed for (MXFP4: 36 of the rows 1-48; FP8: 23), and FP8 rows whose listed kernel is not the fastest (2, 8, 14-32) | coverage gap | - | unlisted rows: 4-19 us a call (MXFP4), 11-40 us (FP8), up to 15-20% of the step at those rows; FP8 at the daily rows 2, 8, 16: 2.7, 6.5, 9.0 us a call = 0.20, 0.49, 0.68 ms a step | add rows to the committed kernels' workload lists (`opcheck --also all` says which kernel where); CI measures and the dispatcher picks the fastest | low | unlisted rows are not on the daily concurrencies, so only the three FP8 rows show in the daily numbers |

## After candidate 1

The FP8 attention chain is 8 launches a layer (`fp8lin` qkv_a -> `fused_qk_rmsnorm` -> `fp8lin` q_b ->
`_fused_fp8_bmm_rope_cat_and_cache_mla` -> `_panel_partials` -> `_merge` -> v absorb -> `fp8lin` o_proj), every
one within the tracer's floor at one request: 16% of the step if it were one launch, 10% more for the index
layers' longer chain and 9% for the MoE's four. All of it is tier B (each GEMM needs the whole output of the one
before), which has not paid (candidate 2), except the norm (candidate 6). What was left on FP8 then was coverage
(8, 3-like gaps) and upstream's whole-layer kernels, not more fusion inside AKLR (superseded below: four fused
attention ops, built and measured on 2026-12-02, not in AKLR).

## The four fused attention ops, built and measured (2026-12-02; not in AKLR)

`mla_qkv_a_norm_q_b` and `mla_vc_o_proj` (MXFP4 checkpoint, bf16 attention weights) and their `_fp8` forms
(block-FP8 checkpoint): the attention front (qkv_a, two norms, q_b) and tail (value absorb, o_proj), one launch
each. None is in AKLR: what follows is the record, not code to open. Daily recipes, TP8, one row a request, same node and tree for a pair of arms, the measured files laid
over or not; median inter-token ms:

| Requests | MXFP4, first kernels (1-8 rows) | MXFP4, second kernels (1-16) | FP8, first kernels | FP8, second kernels |
|---|---|---|---|---|
| 1 | 6.38 -> 5.79 (-9.2%) | 6.41 -> 5.79 (-9.7%) | 6.64 -> 5.84 (-12.1%) | 6.66 -> 5.62 (-15.7%) |
| 2 | 6.70 -> 6.15 (-8.2%) | 6.70 -> 6.13 (-8.5%) | 7.45 -> 6.63 (-11.0%) | 7.47 -> 6.48 (-13.3%) |
| 4 | 7.36 -> 6.88 (-6.6%) | 7.39 -> 6.79 (-8.0%) | 8.25 -> 7.54 (-8.6%) | 8.23 -> 7.40 (-10.1%) |
| 8 | 8.28 -> 7.98 (-3.5%) | 8.28 -> 7.76 (-6.3%) | 10.09 -> 9.58 (-5.1%) | 10.13 -> 9.40 (-7.1%) |
| 16 | not served | 9.86 -> 9.65 (-2.1%) | not served | 12.59 -> 12.23 (-2.8%) |

The first kernels were measured on one node, the second on another the same day; the off arms agree to 0.5%.
The second kernels are the same ops laid out again ([method.md](../method.md), "The same four kernels
re-laid"): 63 workloads validated at 1.22x to 5.32x against sglang's launches, none demoted; the bf16 q_b stops
at 15 rows (1.03x at 16).

## Segments (2026-12-01, `segments` on the traces above)

| Checkpoint | Requests | Attention: share, launches -> fused, worth | MoE: share, launches -> fused, run by |
|---|---|---|---|
| FP8 | 1 / 16 / 48 | 55% / 34% / 32%, 14.0-15.2 -> 7.1, 16-20% / 10-12% / 6-8% | 15% / 53% / 58%, 4-8 -> 3-4, AKLR op up to 16 rows, the framework at 48 (no committed kernel wins there) |
| FP8 with candidate 1 | 1 / 16 / 48 | 46% / 28% / 28%, 9.7-10.7 -> 7.1, 9-10% / 5-6% / 3-4% | 20% / 59% / 62% |
| MXFP4 | 1 / 16 / 48 | 56% / 39% / 44%, 9.2-10.2 -> 6.5, 8-9% / 6-7% / 4-5% | 14% / 43% / 43%, 3-6 -> 3-5, AKLR op |

- The attention segment is the whole remaining plugin-level budget on both checkpoints; candidate 1 took its
  largest piece on FP8 (the step at one request went from 5.33 to 3.82 ms).
- What is left in it on FP8 after candidate 1, by stretch: the 19 index layers' prepare (6 launches, 13.6 us:
  `smallm_fp8_bs`, a 128 x 6144 `fp8lin`, `wv_splitk_small`, `qk_rope_hadamard_quant`, `logits_hist_m`, the 7.5 us
  `k_scatter`), which is the stretch PR #227 (not merged) turns into 2 launches on GLM-5.3 FP8 (9-11.5 us against 39-42 there);
  the q norm between the two linears; the sparse attention's `_merge`.
- On MXFP4 every heavy kernel of the segment is within 1.3x of its floor at one request (o_proj 5.6 us for 25 MB);
  the segment is 8 launches against a depth of 6. PR #402 (not merged) holds the prologue and the indexer prepare.
- Collectives are 27-31% of the step at one request (156 all-reduces of about 10 us): only a kernel that holds
  its own all-reduce removes them (in serving the whole-layer monokernel took 44% off GLM-5.2 FP8's step at one
  request: [ledger.md](../ledger.md), Whole-layer kernels).

## The seams (source read 2026-12-01: SGLang v0.5.23, aiter a6c759b1f, AKLR main c113bd13)

- Both seams are one aiter kernel on HIP: all-reduce, then the residual add, then RMSNorm, bf16 out
  (`GroupCoordinator.fused_allreduce_rmsnorm` -> `ca_comm.custom_fused_ar_rms`), reached from `ffn_boundary.prepare`
  after the attention and from the next layer's `attn_boundary.prepare` after the MoE. One stage up to 128 KiB of
  partial (10 rows at hidden 6144), above that two stages (two kernels in the image's aiter, one from aiter #6270).
  `attn_boundary.finish` and `ffn_boundary.exit` launch nothing.
- What a route can replace: `RMSNorm.forward_with_allreduce_fusion` is looked up at call time and its
  `use_attn_tp_group` argument tells the two seams apart; `fused_ffn_input`, `fused_attn_input`,
  `prepare_qkv_latent` and each layer's `w8a8_block_fp8_linear` are bound when the model is built, so a patch
  after that does nothing. All of it runs inside the decode graph.
- aiter has the all-reduce + add + norm + 1 x 128 FP8 quant kernel (`custom_fused_ar_rms_per_group_quant`, with an
  optional bf16 copy) and `aiter_w8a8_block_fp8_linear` takes a pre-quantized input through `input_scale`; GLM's
  layer never asks for it (its stage facts pass no `fp8_input`, and the helper's tuple order is not the one the
  DeepSeek consumers expect), so qkv_a quantizes in a launch of its own. `block_fp8_linear` (built and measured, not in AKLR)
  removes the same launch from the GEMM's side.
- AKLR's MoE op ends: `_prepare` is the router GEMV and the 1 x 128 FP8 quant of the op's input (no norm, no
  top-k); `_combine` is the weighted sum of the 9 route rows into the bf16 row the all-reduce reads in place. The
  residual is only ever added in aiter's kernel.
- No HIP path hands un-combined MoE rows to the all-reduce, and no AKLR op is routed at these seams. AKLR's
  GLM-5.3 whole-layer monokernel (`aklr/plugins/sglang/monokernels/glm53`, 1-8 rows, `--enable-amd-monokernel`)
  holds both collectives inside its launch, and GLM-5.2 FP8's config passes its checks.
- **MXFP4 on AKLR's whole-layer launch: built and measured 2026-12-02, not in AKLR.**
  Three ops on the checkpoint's own tensors: the experts' stages on the FP4 MFMA with
  their inputs in MXFP4 per 32, as SGLang's own path has them (aiter's A4W4, scale 2^ceil(log2(amax / 6))); the
  attention's, the indexer's and the dense MLP's linears read as bf16, row-major. One spec an architecture, so
  it lives in the GLM-5.3 spec. Daily recipe, both arms on one node: 6.40 -> 4.42, 6.65 -> 4.87, 7.37 -> 5.59,
  8.28 -> 7.50 ms a token at 1 / 2 / 4 / 8 requests. A first variant copied the bf16 matrices to block FP8 in
  the spec and was stopped at review (a lossy conversion; a baseline that is not this checkpoint's layer): it
  read 3.86 ms at one request. The method and the tables:
  [whole_layer.md](../whole_layer.md#a-second-checkpoint-format-on-a-launch-aklr-has). Left: the step above
  8 rows (16 and 48 requests run AKLR's routes), speculative decoding on this checkpoint (the draft layer's
  experts are bf16), and the bf16 GEMV's look-ahead, untuned (6 us a layer over the FP8 copies').

## Open questions

- Which kernel is `_batched_gemm_a8w8...prequant` fed by, and can v absorb ride in o_proj's launch at 1-16 rows?
- The indexer chain (21 a step) is unclassified; its AKLR routes fall back on both checkpoints.
- aiter's tuned-GEMM table has no entry for qkv_a (2624 x 6144) at 2 rows: the default configuration takes 22 us
  there (7 us at 1 row). Candidate 1 hides it; without candidate 1 it is a 1.3 ms a step loss at concurrency 2.
