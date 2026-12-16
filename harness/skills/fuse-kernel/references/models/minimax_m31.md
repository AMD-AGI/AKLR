# MiniMax M3.1 Flash (SGLang and vLLM, TP4): fusion map

**Scope.** MiniMax M3.1 Flash on MI355X, TP4, NVFP4 KV and index caches, DSpark with 7 draft tokens: SGLang serves
`MiniMaxAI/MiniMax-M3.1-Flash` (routed experts through aiter's A16W4 kernels), vLLM the Quark export
`amd/MiniMax-M3.1-Flash-Quark-MXFP4` (W4A4). A decode step has 8 rows per request on both (step annotations in the
traces; vLLM at concurrency 64 runs DSpark 3: 4 rows). Traces: InferenceX AgentX points, concurrency 1-64, one rank's
torch-profiler windows, AKLR off, dev images of 2026-11-18; none of them is an AKLR-on run. Per rank (kernel build names;
`V/mono/config.py:21-50`): hidden 6144, 16 q heads, 1 KV and 1 index head of 128, top-16 blocks of 128 tokens, 128
routed experts top-4 plus a shared one, intermediate 768; 60 sparse-attention layers a step, 57 with MoE, 3 with a
dense FFN. Read: sglang v0.5.23, vllm v0.34.0, aiter a6c759b1f, AKLR bbf6a308, InferenceX recipes 8f29d8dc1. Not in
these tags, so (inferred) from names, counts and the nearest public kernel: every traced vLLM kernel; SGLang's NVFP4
score, attention and `_tiled` insert kernels, `m31_shared_router`, `_swiglu_oai_fp8_kernel`, its boundary kernel and
most kernels seen only from 24 rows. Paths: `m3.py` = sglang `python/sglang/srt/models/minimax_m3.py`, `V/` = vllm
`vllm/models/minimax_m3/amd/`, `A16/` = aiter `aiter/ops/flydsl/kernels/moe_2stage_a16wmix/`, `P/` = `aklr/plugins/`.

## The step at a glance

`bs` counts requests: rows = 8 x bs (4 x bs in the last row, DSpark 3).

| framework | concurrency | step kind, rows | steps | kernels / step | step ms (tracer removed) | launch-bound kernels | saved: runs of light kernels | saved: tier A (kinds guessed from names) | saved: each light run inside the heavy kernel beside it (upper bound) |
|---|---|---|---|---|---|---|---|---|---|
| SGLang | 1 | VERIFY, bs 1 | 3037 | 932 | 5.63 | 74% | 13.4% | 9.7% | 20.5% |
| SGLang | 32 | VERIFY, bs 5-8 | 1388 | 1109 | 11.01 | 73% | 9.5% | 6.9% | 12.4% |
| SGLang | 64 | VERIFY, bs 33-64 | 723 | 1057 | 28.32 | 52% | 1.2% | 2.3% | 3.3% |
| vLLM | 1 | GENERATION, bs 1 | 4217 | 747 | 5.85 | 65% | 9.9% | 8.6% | 12.0% |
| vLLM | 32 | GENERATION, bs 5-8 | 1722 | 732 | 9.22 | 55% | 3.5% | 5.1% | 7.3% |
| vLLM | 64 | GENERATION, bs 33-64 | 635 | 840 | 15.86 | 46% | 1.9% | 3.5% | 4.1% |

The saved columns are the survey's: 1.7 us a launch, kinds guessed from names, the last one every run of light kernels
riding in its neighbour (nearer tier B than A+). With `minimax_m31.catalogue.json`, `chains` (1.6 us a launch) on
concurrency-8 and -32 windows prints tier A / A+ / B: SGLang 10.1 / 10.1 / 21.2% at 8 rows, 4.5 / 4.6 / 8.8% at
72-128, 3.2 / 3.2 / 6.5% at 136-256; vLLM 4.6 / 4.7 / 16.0%, 2.8 / 2.9 / 7.0%, 2.7 / 2.7 / 4.9% (name guesses read two
of its GEMMs as a norm and an element-wise kernel: 9.3% at tier A, 8 rows). 74% and 65% of kernels are launch-bound at
8 rows; from 136 rows A and A+ give about 3%.

## Chains of a decode step

| Chain (kernels in launch order) | Per step | Owning function (file:line) | What each kernel needs of the one before |
|---|---|---|---|
| SGLang attention, 8 and 16 rows: `smallm_fp8_gemm_m1_n1` -> `_sparse_qk_index_gemma_rmsnorm_rope_cache_tiled_kernel` -> `_verify_score_nvfp4_kernel` -> `minimax_decode_topk_block_kernel` -> `_nvfp4_sparse_decode_kernel` -> `_merge_topk_attn_out_kernel` -> `dynamic_per_token_scaled_quant_kernel` -> `smallm_fp8_gemm` | 60 (8 launches) | `MiniMaxM3Attention.forward` (`m3.py:1651`): qkv + index GEMM `:1492`, norm/RoPE/insert `:1421`, backend `_forward` (sglang `python/sglang/srt/layers/attention/minimax_sparse_nvfp4_backend.py:141`: score and top-k `:162`, attention and merge `:163`), o_proj `:1637` (quant sglang `python/sglang/srt/layers/quantization/fp8_utils.py:2637`, GEMM `:2721`) | GEMM heavy; norm/RoPE/insert each (per token and head; writes state: the K/V and index-K caches; a head is 128 columns and a GEMM workgroup owns 16); score heavy, reads the index-K rows just inserted; top-k whole (a score row); attention heavy (split over top-k chunks); merge whole (the split parts); quant whole (amax of the 2048-wide row); GEMM heavy. `all_reduce_norm_quant_kernel` (by its name all-reduce + norm + quant, one launch) cuts the chain at both ends |
| SGLang MoE, 8 and 16 rows: `m31_shared_router_t8` -> `_swiglu_oai_fp8_kernel` -> `smallm_fp8_gemm` -> `gemm1_a16w4_port_a16w4` -> `gemm2_a16w4_port` | 57 (5) | `MiniMaxM3MoE.forward_normal` (`m3.py:607`): shared expert `:725` -> `MiniMaxM3MLP.forward` `:374`, router `:696`, `TopK` `:443`, experts `:656`, sum `:646` | router kernel heavy (inferred: router GEMV, top-4, sort, shared gate_up GEMM); SwiGLU + quant whole (inferred: one FP8 scale per row); shared down GEMM heavy; gemm1 heavy, needs the sort; gemm2 heavy, needs gemm1's whole intermediate. The first three are the shared expert, independent of the routed two |
| SGLang attention, 24 rows and more: `_gemma_add_rmsnorm_fp8_kernel` -> `kernel_gemm_0` -> `_sparse_qk_..._cache_tiled_kernel` -> `_verify_index_topk_partial_kernel` -> `_verify_index_topk_merge_kernel` -> `_nvfp4_sparse_decode_kernel` -> `_merge_quant_kernel` -> `kernel_gemm_0` | 60 (8) | as the first row | norm + quant whole (the all-reduce before it is its own launch here: `cross_device_reduce_2stage`); GEMM heavy; insert each; score + partial top-k heavy; top-k merge whole; attention heavy; merge + quant whole; GEMM heavy |
| SGLang MoE, 24 rows and more: `_gemma_add_rmsnorm_fp8_kernel` -> `kernel_gemm_0` -> `_router_gemv_swiglu_kernel` -> `kernel_gemm_0` -> `_router_triton_kernel` -> `_moe_sorting_small_kernel_sorted` (`_moe_sort_quant_kernel` from 72 rows) -> `gemm1_a16w4_port_a16w4` -> `gemm2_a16w4_port` | 57 (8) | as the second row | norm + quant whole; shared gate_up GEMM heavy; router GEMV sharing a launch with the shared SwiGLU, heavy (inferred); shared down GEMM heavy; top-4 whole; sort whole; gemm1 and gemm2 heavy |
| vLLM attention, 8-64 rows: `mxfp8_qkv_norm_rope_nvfp4_insert` -> `nvfp4_fp8mfma_index_score_page` (other builds too from 16 rows) -> `nvfp4_f16mfma_sparse` -> `flydsl_mxfp8_dec` | 59 (4) | `MiniMaxM3SparseAttention.forward` (`V/model.py:1188`): GEMM `:1194`, insert `:1228`, `_run_attention` `:1476` (score `V/indexer_nvfp4.py:164`, attention `V/sparse_attention_nvfp4.py:172`), o_proj `:1252`; the model carries no `support_torch_compile` | four heavy kernels (inferred for the dev builds): the GEMM carries norm, RoPE and the cache insert (writes state); the score carries the top-16 (writes the shared top-k buffer); the attention's last split merges and writes MXFP8 for o_proj. `_run_attention` is an eager break (`V/model.py:1475`): the host launches score and attention between graph segments on every replay |
| vLLM MoE, 8-64 rows: `router_gemm_bf16x3_direct` -> `router_splitk_biased_top4_mxfp4_mxfp8_quant_sorted_tasks` -> `moe_gemm1_inline_sort_a4w4_swiglu_quant` (`moe_gemm1_id_rows_...` from 16 rows) -> `moe_gemm2_inline_sort_a4w4_partials` | 57 (4) | `MiniMaxM3MoE.forward` (`V/model.py:554`): gate `:568`, experts `:569` | router GEMM heavy, emits split-K parts per token; fold + top-4 + quant + sort whole (all parts, all rows); gemm1 and gemm2 heavy, the shared expert riding in both (`_shared_a8w8_` in the build names). A fused all-reduce + norm kernel (`..._ranks4_gemma_add_rmsnorm...`) follows |
| vLLM, 72 rows and more: attention `flydsl_mxfp8_dec` -> `mxfp8_qkv_norm_rope_nvfp4_insert_reduce` -> `nvfp4_fp8mfma_index_score` -> `nvfp4_f16mfma_sparse_decode` -> `flydsl_mxfp8_dec`; MoE with `sort_a16w4_pairs` before gemm1 in part of the steps | 59 (5); 57 (4-5) | as the two rows above | the qkv GEMM is a launch of its own again and `..._insert_reduce` is whole (inferred: fold, norm, RoPE, insert); the sort is whole. From 3 requests the score can run context-parallel: `nvfp4_fp8mfma_index_score_rank_owned_push` is a cross-GPU step (`V/indexer_nvfp4.py:42`, `:148-163`) |

## Already fused: do not redo

- SGLang: q, k, v, index-q and index-k from one GEMM on weights merged at load (T8; `m3.py:1117-1158`); norm + RoPE +
  cache insert in one kernel (T9's example); the block top-k in one kernel; at 8 and 16 rows only, the layer boundary
  in one kernel and router + top-4 + sort + shared gate_up in `m31_shared_router` (inferred). From 24 rows it runs the
  longer chains: 18 launches a layer against 15. The recipe's `SGLANG_MINIMAX_M3_INDEX_TOPK_FREQ=1`: no shared top-k.
- vLLM: GEMM + norm + RoPE + insert; score + top-16; split attention with the merge by its last split and the MXFP8
  quant for o_proj in the final store (public: `V/ops/nvfp4_sparse_decode/kernel.py:14-23`); each layer boundary as
  one all-reduce + norm kernel; the shared expert inside gemm1 and gemm2.
- vLLM's whole-layer paths (tier C, not this skill; 10 launches a layer -> 1 would be 17.5% of the step at 8 rows by
  the floor) are shut out by the recipe's NVFP4 KV and index caches, DSpark and DBO: `VLLM_ROCM_MINIMAX_M3_MONO=1`
  needs FP8 KV and index caches and 1-16 rows (`V/mono/dispatch.py:69-70`, `:91`); `--monokernel` needs those, EAGLE3
  and no DBO (`V/specialized_decode/runtime/spec.py:16-59`).
- aiter a6c759b1f can run the shared expert as extra workgroups of the A16W4 gemm1 and gemm2 launches
  (`A16/gemm1.py:537-550`, `A16/gemm2.py:507-517`, PR #7773 of 2026-11-16, tuned rows `_sh...` for 8-256 rows in
  `aiter/configs/model_configs/minimax_m3_a16w4_tuned_fmoe.csv`). The traced SGLang builds carry no `_sh`.

## AKLR today

Read from source and the census at AKLR bbf6a308 (the `P/` line numbers are that commit's); none of this page's traces
is an AKLR-on run. Launches per call are the census's. Main has since added two things the bullets below do not count:
per-token FP8 `gemm` kernels of the aiter provider for M3.1's TP4 shapes at 1-16 rows (#590, main 328ceed67; impl
directories `gemm_a8w8_a_float8_e4m3fn_b_shuffled_n1280_k6144`, `..._n1536_k6144`, `..._n2560_k6144` and
`..._n6144_k768` in `aklr/plugins/aiter/provider/gemm/impls/hip/`), and a daily e2e of MiniMax-M3 MXFP4 and MXFP8 on
vLLM at TP4 (#620, main 48a6a30e3: `minimaxm3-fp4` and `minimaxm3-fp8` in `benchmarks/perf/e2e_perf/e2e.yaml`, recipes
`serving.minimaxm3-fp4.json` and `serving.minimaxm3-fp8.json` in `benchmarks/perf/e2e_perf/recipes/MiniMax/mi355x/vllm/`).
- No route targets an M3 function in either framework: `minimax_m2` hooks `MiniMaxM2MoE.forward_normal` on SGLang
  0.5.22/0.5.23 (`P/sglang/models/minimax_m2/api.py:45`), M3.1 runs `minimax_m3.MiniMaxM3MoE`, and its ops would not
  fit: top-k 8 (`contract.py:73`), silu, no shared expert; M3 trips `P/sglang/models/moe_blocks.py:60-61`, `:99-100`.
- `minimax_m2_*_moe`: fp8 3-4 launches at 1-4 rows, 3-6 at 16-256, 6-8 from 1024 (baseline 7-11); mxfp4 3 at 1-16, 5
  at 32-256, 6-8 from 1024 (baseline 9-13).
- aiter-provider `fused_moe`, the TP4 shape (`...model_dim6144_n_experts128_topk4_inter_dim768/`, the schema whose
  kernel holds `FlyDSL MXFP4 fused MoE with gpt-oss clamped SwiGLU`; bf16 x MXFP4, no shared expert): 2 launches at 1, 5, 9 rows; the TP8 sibling
  (`inter_dim384`) 2 at 1 and 16, 4 at 128. It would be served at rows 1, 2, 4, 5, 8, 9 only (1.04x at 16, 0.92-0.99x
  at 24-248): of SGLang's rows, 8. Its census baseline is 5 launches (sort, fill, two CK-tile GEMMs, an activation
  kernel), not the A16W4 pair the traced image runs: its speedups (2.25x at 1 row, 1.17x at 8) do not carry over.
  The TP4 directory's other schema (256+ rows) has no kernel source.
- The provider declines calls with `a1_scale`, `a2_scale`, `quant_dtype_a`, a pinned `block_size_M`, pads or biases
  (`P/aiter/provider/fused_moe/selector.py:70-91`); shared-expert calls reach FHMoE first (`aiter/fused_moe.py:1273`).
- The route on vLLM's `rocm_fp32_router_gemm` takes bf16 gates only (`P/vllm/layers/fused_moe_router.py:42-49`; M3's
  is fp32); SGLang's `moe_topk` route serves sqrtsoftplus only (`P/sglang/layers/moe_topk/api.py:42-44`); no FP8 GEMM
  kernel had M3.1's shapes (#590 added them, above). Routes listed SGLang 0.5.22/0.5.23 and vLLM 0.34.0/0.32.1rc1.dev276 and
  are not installed on other versions (`P/sglang/hook.py:62-72`, `P/vllm/hook.py:94-95`); the traced images were later.
  The SGLang `minimax_m2` route now also lists 1.0.0.

## Candidates, ranked

| # | Run | Kind | Launches now -> tier A / A+ / with waits | Floor saving (share of the step, at which rows) | Technique (T-row of techniques.md) | Difficulty | Main risk |
|---|---|---|---|---|---|---|---|
| 1 | SGLang attention chain | across a framework function (`MiniMaxM3Attention.forward`) | 8 -> 5 / 4 / 1 (`chains` prints 4 at tier A: it lets merge and quant ride as o_proj's prologue, redone in every GEMM workgroup); from 24 rows 8 -> 4 / 4 / 1 | 5.1 / 6.7 / 11.8% at 8 rows; 3.5 / 3.5 / 6.1% at 40-64 rows | norm/RoPE/insert as the GEMM's epilogue (T2); top-k redone by every attention split (T1); merge by the last split (T3), which then quantizes the row (T4): vLLM's kernel is the model. Smallest cut: quant as o_proj's prologue alone (T1), 1.7% at 8 rows, the shape of the measured GLM-5.2 case | high | the NVFP4 kernels exist in the dev image only: reference and baseline cannot be written from the tag; the per-token FP8 rounding; plans are refreshed outside the graph (`minimax_sparse_nvfp4_backend.py:111-123`) |
| 2 | SGLang MoE chain | across a framework function (`MiniMaxM3MoE.forward_normal`) | 5 -> 3 / 3 / 1 (`chains` prints 4: its tiers know no role-split grid); from 24 rows 8 -> 5 / 5 / 1 | 3.2 / 3.2 / 6.4% at 8 rows; 2.5 / 2.5 / 5.8% at 40-64 rows | shared expert as extra workgroups of gemm1 and gemm2 (T6; nearest kernels: aiter's shared tiles, AKLR's 3-launch `minimax_m2` ones); from 24 rows norm + quant, top-4 and sort as prologues (T1) | medium | upstream has the kernels (aiter #7773) and may wire them first; the shared expert goes from FP8 activations to bf16 x MXFP8: numerics change |
| 3 | SGLang from 24 rows: its own 8-16-row kernels (`m31_shared_router`, `smallm_fp8_gemm`, the one-kernel boundary) | framework-side (an upstream path not taken) | 18 a layer -> 15 | 2.6% at 40-64 rows; 1.9% at 72-128 | - | upstream's | why they stop at 16 rows is not known; at concurrency 32 two thirds of the 2-4-request steps ran the long chains |
| 4 | vLLM MoE chain | across a framework function (`MiniMaxM3MoE.forward`) | 4 -> 3 / 3 / 1 | 1.9 / 1.9 / 5.8% at 8 rows; 1.6 / 1.6 / 4.7% at 16-32 rows | fold + top-4 + quant + sort redone as gemm1's prologue (T1; 32 routes at 8 rows) or done by the router GEMM's last finisher (T3, T4); with waits a staged launch (T5) | medium; high with waits | under 2% without waits; kernels not public; the sort spans all rows |
| 5 | vLLM attention chain | across a framework function (`MiniMaxM3SparseAttention.forward`) | 4 -> 4 / 4 / 1 | 0 / 0 / 6.0% at 8 rows; 0 / 0 / 4.9% at 16-32 rows | staged launch with bounded waits (T5) | high | score and attention sit in an eager break and read per-request metadata; the context-parallel score crosses GPUs from 3 requests |
| 6 | AKLR `fused_moe`, the TP4 shape, 1-16 rows | inside an AKLR op | 2 -> 2 / 2 / 1 | 0 / 0 / 1.6% at 8 rows on SGLang, if the op is reached | staged launch (T5) or both stages in one workgroup (T11) | high | under 2%; not shown to be served |
| 7 | Once-per-step chains: 13 light kernels (SGLang); 15, 9 and 9 (vLLM: `vllm/v1/worker/gpu/input_batch.py:357`, `:415`, `:722`, `block_table.py:275`, `:334`) | across framework functions | each -> 1 | 0.3% (SGLang); 0.5% + 0.3% + 0.3% (vLLM) | one light kernel (T9) | low | under 2%: leave |
| 8 | AKLR `fused_moe` on SGLang's routed experts: listed rows 1, 2, 4, 5, 8, 9 against served rows 8 x B | coverage gap (not fusion) | - | not priced: the two routed GEMMs are 28% of the step at 8 rows, but the stored 1.17x there is against a 5-launch baseline the image does not run | `served` on an AKLR-on run of the current image, then `opcheck` against the A16W4 pair | low | the kernel loses from 24 rows (0.92-0.99x); the call may not reach the provider |

Floor = launches removed x 1.6 us x calls per step over the survey's step time at concurrency 8 (SGLang 5.70 ms at 8
rows; vLLM 4.69, and 5.80 at 16-32) and 32 (SGLang 11.0 at 40-64, 15.6 at 72-128). Ranked by the floor at the lowest
tier that removes launches.

## Open questions

- First: serve the current images with AKLR on and `AKLR_TRACE=all`, then `served` and `chains --catalogue`: are the
  2026-11-18 chains still there, which routes hook on the images' versions, is `aiter.fused_moe_` called at all?
- Candidate 1 needs the dev image's NVFP4 backend source: the grid of `_nvfp4_sparse_decode_kernel` (does a row's last
  split hold all 2048 values, as in the public kernel?), what the score reads, how the `_tiled` insert packs.
- Candidate 2: in which format does the image hold the shared expert's weights (the A16W4 shared tiles take bf16 or
  MXFP8, `A16/gemm1.py:541-545`), and does the contract's bound accept bf16 activations there?
- vLLM: what does a host-launched kernel in the eager break cost against 1.6 us in a graph? If several times more,
  candidate 5's floor is understated and a capturable `_run_attention` is worth more than a fusion.
