# Muse Spark (MXFP4): fusion map

**Scope.** Muse Spark Open 816B, checkpoint `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4`: 62 layers, MXFP4 W4A4 experts in layers 1-60, bf16 Triton experts in layers 0 and 61 (`M/muse_moe_runner.py:711-719, :790`). Written 2026-11-30 for two serving set-ups:
- **vLLM v0.34.0, TP8 + EP, DSpark with 7 drafts (8 rows a request), bf16 KV**: AKLR's daily e2e, the only framework AKLR serves Muse on (`benchmarks/perf/e2e_perf/e2e.yaml`'s `musespark-fp4`, recipe `benchmarks/perf/e2e_perf/recipes/Muse/mi355x/vllm/serving.musespark-fp4.json`). Concurrency 1, 2, 8, 16, 48 is 8, 16, 64, 128, 384 rows on every rank. **Written before any vLLM trace of Muse: the undated vLLM statements below are read from source; the dated sections are measured.**
- **SGLang, InferenceX AgentX points** (`musespark-fp4-mi355x-sglang-agentic-dflash`, image `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106`): TP8/EP8 at concurrency 6 and 10 (both with `monokernel-backend: amd`) and 28; TP4/EP4 with HiCache at 28, 36, 40; DFlash2, 8 rows a request, fp8 KV (`agentic.yaml:21-34, 64-189`). AKLR off, one rank's profiler windows. **Every traced run, count and step time on this page is SGLang's.**
- Read: vLLM v0.34.0 (62d4bc3c), aiter at `stack.json`'s aiter pin as read on 2026-11-30 (the baseline of validation), AKLR main bbf6a308, SGLang v0.5.23 (297e54fd), InferenceX 8f29d8dc. Until main d2f3db4e4 (#361, 2026-12-02) the daily Muse run served on the vLLM image's own aiter, v0.1.28.post1 by vLLM's `docker/Dockerfile.rocm_base:13` (the image was not inspected); its recipe now sets `"aiter": "stack"`, so it serves on `stack.json`'s aiter. Aiter statements below were checked at the pin and at v0.1.28.post1 unless marked. The census ran in the SGLang v0.5.23 image, whose aiter (285579b62) is older than both.
- Inferred: the kinds of SGLang's traced kernels and their pairing with vLLM's (the image's kernels are not in v0.5.23, except `_fused_norm_residual_triton_kernel`); the split into 46 sliding-window (window 2047) and 16 full-attention layers (SGLang's kernel counts).

Paths: `M/` = vLLM `vllm/models/muse_spark/amd/`, `C/` = vLLM `vllm/models/muse_spark/common/`, `L/` = vLLM `vllm/model_executor/layers/`, `A/` = AKLR `aklr/plugins/`, `U` = aiter `aiter/ops/triton/attention/unified_attention.py` (aiter line numbers are the pin's). Per rank (`M/mono/decoder.py:49-63`): hidden 8192; QKV + O-gate GEMM 8192 -> 2304 (16 q and 2 KV heads of 64); o_proj 1024 -> 8192; fp32 router 8192 -> 256; pooler 8192 -> 4096 and unpooler 4096 -> 8192, both replicated (64 MiB); 32 local experts of 256, top-8, intermediate 4096.

## The step at a glance

| TP | concurrency | step kind, rows | steps | kernels / step | step ms (tracer removed) | launch-bound kernels | saved: runs of light kernels | saved: tier A (kinds guessed from names) | saved: each light run inside the heavy kernel beside it (upper bound) |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 6 (monokernel) | VERIFY, bs 1 | 8406 | 162 | 6.86 | 50% | 1.4% | 1.8% | 1.9% |
| 8 | 10 (monokernel) | VERIFY, bs 2-4 | 7628 | 168 | 9.52 | 52% | 1.1% | 1.4% | 1.5% |
| 8 | 28 | VERIFY, bs 2-4 | 952 | 1076 | 10.71 | 64% | 6.6% | 9.8% | 10.8% |
| 8 | 28 | VERIFY, bs 5-8 | 3347 | 1148 | 12.47 | 65% | 6.4% | 9.3% | 10.1% |
| 4 | 28 | VERIFY, bs 1 | 36 | 1011 | 9.16 | 62% | 6.9% | 10.4% | 11.6% |
| 4 | 28 | VERIFY, bs 5-8 | 1199 | 1097 | 20.30 | 60% | 3.3% | 4.9% | 5.5% |
| 4 | 36 | VERIFY, bs 9-16 | 2436 | 1168 | 27.72 | 52% | 1.7% | 3.7% | 3.7% |
| 4 | 40 | VERIFY, bs 17-32 | 923 | 1149 | 38.41 | 50% | 1.1% | 2.3% | 2.5% |

SGLang only. `bs` counts requests of 8 rows each (`python/sglang/srt/utils/profile_utils.py:486`); the tier columns price a launch at 1.7 us and guess kinds from names. Without a monokernel the step is 1011-1168 kernels (16-19 a layer), 50-65% of them launch-bound: chains hold 9-11% of a 10.7-12.5 ms step at TP8, and at TP4 10-12% at 1 request, 5% at 5-8, under 4% from 9. Where SGLang's monokernel runs (TP8, 1-2 running requests) 162-168 kernels and under 2% are left. The guessed kinds flatter: on the six runs the survey lists at TP8 c28, 5-8 requests, kinds from `muse.catalogue.json` give 5.6% (tier A) and 6.4% (A+) where guessed kinds give 7.8% and 8.4% (the tool's tier functions on those runs only; rerun `chains --catalogue` on the traces).

## The daily recipe on main 7ce3f948 (2026-12-02)

`musespark-fp4` (vLLM, TP8 with EP, 8 rows a request, the daily command), AKLR on, one rank's windows at one
request: 1446 kernels and 22.39 ms a step with the tracer removed, 81% of the kernels light; 136 all-reduces a
step (`lamportAllReduce*`) cut the chains and hold most of the step, so the launch tiers are small here (tier A
5.1%, tier B 8.4%). Capture: `harness/scripts/fuse_kernel/serve_trace.sh` in the stack's container, with the daily recipe
(`--recipe benchmarks/perf/e2e_perf/recipes/Muse/mi355x/vllm/serving.musespark-fp4.json --conc 1`, `--hub` the node's
copy of the draft model's hub directory); its windows land in `prof/c<C>/*.trace.json.gz`.

| Stretch (traced us) | Per step | Share as it runs |
|---|---|---|
| attention: `gemm` 11.6 -> `_norm_residual_norm_fwd_kernel` 5.4 -> `gemm` 8.4 -> `fusedMuseSparkQKNormRopeKVInsertKernel` 4.6 -> `_unified_attention_gluon_kernel` 5.0 -> `reduce_segments...` 4.6 -> `layer_norm_gated_fwd_kernel` 4.4 -> `gemm` 4.5 | 57 | 2.85% |
| MoE router: `_norm_residual_norm_fwd_kernel` 5.1 -> `_rocm_fp32_router_gemm_kernel` 7.1 -> `gemm` 12.6 | 60 | 0.86% |
| MoE front, inside AKLR's op: `_routing_kernel` 5.1 -> `_gather_atomic` 5.4 -> `_stage1_small` 12.6 | 60 | 0.86% |
| MoE back: `_stage1_small` 12.6 -> `_stage2_small` 9.9 -> `_post_expert_finalize_kernel` 4.5 | 60 | 0.86% |

Operand prologues left: the norm before the qkv GEMM and before the router (123 a step), the gated norm before
the output GEMM (67), the routing and gather before the first expert stage (60). Whether each returns more than
its launch is the question to time first ([method.md](../method.md), "Time the light kernel in front of the
fused kernel").

### Built the same day: three fused ops, and what they returned (built and measured, not in AKLR)

| Op (one launch) | Replaces | Rows | Validation (MI355X, against vLLM's kernel + aiter's GEMM) | A call, us: fused vs what serves today |
|---|---|---|---|---|
| `muse_spark_o_norm_gate_o_proj` | the gated output norm, o_proj | 1-16 | 16 workloads, 1.41-1.84x | 5.82 vs 6.87 at 8 rows |
| `muse_spark_norm_qkv` | the boundary norm before attention, qkv_proj | 1-8 | 8 workloads, 1.41-1.49x | 11.26 vs 11.79 at 8 rows |
| `muse_spark_router_pooler` | the router's logits (fp32 weight), the pooler (bf16 weight), on the same rows | 1-16 | 16 workloads, 1.19-1.43x | 13.65 vs 17.45 at 8 rows |

"What serves today" is vLLM's Triton kernel plus AKLR's serving `gemm` kernel; the contract's baseline is vLLM's
kernel plus aiter's own GEMM, which is why the validation column reads higher. Same node, same tree, the
measured files laid over or not (TP8 + EP, 40 / 40 / 80 requests):

| Requests (rows a rank) | Median inter-token ms, off -> on |
|---|---|
| 1 (8) | 10.03 -> 9.61 (-4.2%) |
| 2 (16) | 11.22 -> 11.10 (-1.1%) |
| 8 (64) | 15.57 -> 15.54 (-0.2%) |

The draft's accepted length swings between 1.9 and 4.0 from one 10 s window to the next in both arms, and the
throughput with it (281 -> 283, 442 -> 423, 1077 -> 1116 tokens/s): only the step time is compared. A token
cycle is about 10 ms at one request, not the 22.4 ms the capture's kernel sum suggested: the estimate's
microseconds held, its percentage did not.

- The two norm + GEMM ops returned little, as their unit tables said: the boundary norm reads 144 KB a row and
  cannot hide behind the weight stream; taking it into the router + pooler kernel was measured at 0.7 us left
  of its 4.0 and not built.
- The router + pooler pair is the op that paid, and stops at 16 rows: stacked row tiles were 0.96x at 32 rows
  and far behind at 64 (the router's per-thread fp32 multiply-adds grow with the rows, and the stacked pooler
  alone is 22.9 us at 64 rows against aiter's 19.1 and AKLR's blocked split-K kernel's 17.1). At 64 rows the
  pair needs another build: AKLR's blocked pooler as the base and the router's three bf16 planes riding as 768
  more weight rows (estimated 20-21 us against 26.8; not built).
- That build was made the same night (`muse_spark_router_planes_pooler`, built and measured, not in AKLR; 17-128 rows: a workgroup owns a block
  of the pooler's weight rows x a K slice and reads the three planes' rows of its experts with it; 19.9 us
  against 26.8 at 64 rows, 23.0 against 31.2 at 128; 112 workloads validated at 1.31-1.41x) and a second on arm
  run on the same node against the same off arm (plus an off point at 16 requests):

  | Requests (rows a rank) | Median inter-token ms, off -> on |
  |---|---|
  | 1 (8) | 10.03 -> 9.59 (-4.4%) |
  | 2 (16) | 11.22 -> 11.08 (-1.2%) |
  | 8 (64) | 15.57 -> 15.17 (-2.5%) |
  | 16 (128) | 19.50 -> 19.06 (-2.3%) |

- A baseline that cloned its input inside the timed region read 2.07-2.52x for the first op; without the clone
  (vLLM writes in place: two launches) it is 1.41-1.84x. A baseline is the framework's launches, counted.
- A route that changes a route already on main keeps that route's releases: the pooler's linear was routed on
  three vLLM releases, and tying it to the new router route's one release would have dropped two.

## Chains of a decode step

Rows 1-4 are runs as the survey printed them for SGLang TP8 c28, 5-8 requests (us = traced time). Their functions are not in source, so the third column says where vLLM runs the same stretch. Rows 5-6 are vLLM's two chains a layer with AKLR on, read from source (kernel names as defined there).

| Chain (kernels in launch order) | Per step | Owning function (file:line) | What each kernel needs of the one before |
|---|---|---|---|
| 1 `_rowmajor_partial` 16.8 -> `_fused_norm_residual_triton_kernel` 7.6 -> `_fp8_rowmajor_partial` 7.0 -> `_sum_scaled` 4.4 -> `_muse_qk_rope_cache` 4.4 -> `_swa_verify_partials` 8.9 -> `_reduce_norm_gate` 6.8 -> `_rowmajor_partial` 5.5 | 42; full-attention layers (x14) end `-> elementwise -> [_plan_kernel ->] muse_verify_fly` 46-88 | vLLM: unpooler in `MuseSparkMoE.forward` `M/model.py:351`, then `MuseSparkDecoderLayer.forward` `:831`, `MuseSparkAttention.forward` `:652`, `.back` `:669` | heavy (unpooler) -> whole (row RMS over 8192) -> heavy (QKV) -> whole (sum of split parts) -> whole (per row and head of 64) -> heavy (attention; reads the K/V just written) -> whole (merge, per-head norm, gate) -> heavy (o_proj) |
| 2 `_joint_epilogue` 7.6 -> `_route_quant_a4` 4.3 -> `_expert_a4` 41.6 | 60 | vLLM: `MuseSparkMoE._pool` `M/model.py:333`, `MuseSparkRouter._compute_routing` `C/moe.py:62`, `MuseSparkAiterExperts.apply` `M/muse_moe_runner.py:466` | whole (row norm, top-8) -> whole (MXFP4 quantize, route sort) -> heavy (expert stage 1) |
| 3 `_fused_norm_residual_triton_kernel` 7.2 -> `_joint_fp8_partial` 16.9 | 60 | vLLM: `MuseSparkDecoderLayer.after_attention` `M/model.py:851`, `MuseSparkMoE.forward` `:351` | whole -> heavy (router and pooler as one GEMM) |
| 4 `_expert_a4` 22.8 -> `muse_moe_finalize_vector_flydsl` 6.2 | 60 | vLLM: `MuseSparkTopKWeightAndReduce.apply` `M/muse_moe_runner.py:175` | heavy (stage 2) -> whole (per-route norm, router weight, sum of 8 routes) |
| 5 vLLM: `_post_expert_finalize_kernel` -> unpooler GEMM -> `_norm_residual_norm_fwd_kernel` -> QKV GEMM -> `fusedMuseSparkQKNormRopeKVInsertKernel` -> `_unified_attention_gluon_kernel` [-> `reduce_segments`] -> `layer_norm_gated_fwd_kernel` -> o_proj GEMM | 62 | `M/muse_moe_runner.py:240`; `M/model.py:365` (unpooler), next layer `:843`, `:658`, `:612`; `vllm/v1/attention/backends/rocm_aiter_fa.py:1440`; `M/model.py:675`, `:696` | whole -> heavy -> whole -> heavy -> whole -> heavy [-> whole] -> whole -> heavy; then the TP all-reduce cuts (`L/linear.py:1851`) |
| 6 vLLM: `_norm_residual_norm_fwd_kernel` -> router GEMM [-> `_reduce_splits_kernel` from 16 rows] -> pooler GEMM -> `_routing_kernel` -> `_gather_atomic` -> `_stage1_small` -> `_stage2_small` | 62 (experts 60) | `M/model.py:855`, `:356` (router: `M/ops/router_bf16x3.py:109, 123` from 16 rows, `GateLinear` below), `:357` (pooler); `L/fused_moe/runner/moe_runner.py:644`; `A/vllm/models/muse_spark/api.py:116` | whole -> heavy [-> whole] -> heavy -> whole -> whole -> heavy -> heavy; then the EP all-reduce cuts (`M/muse_moe_runner.py:237`; from 256 rows reduce-scatter, finalize, all-gather, copy `:226-235, :258-291`) |

- vLLM with AKLR on: 15-17 kernels and 2 all-reduces a layer, each GEMM counted as one launch (aiter's own QKV GEMM, hipBLASLt, is 2 at 259 rows in the census baseline). By the tier rules each of its chains fits in 4 launches (tier A and A+ alike): 8 a layer, 2 with waits, 1 with the collectives inside (the monokernel).
- Stock vLLM is 21 kernels a layer or more: vLLM's norm-to-experts stretch alone is 9 launches at 1 row, 12 at 352 rows, 13 from 520 (census baseline of `muse_spark_moe`: norm, `new_full`, `cat`, then 6-10 in aiter's `fused_moe`).
- The SGLang trace shows no collective by name. v0.5.23 folds its collectives into consumers (`all_gather_norm_residual` `python/sglang/srt/models/muse_spark.py:1033`, GEMM + all-gather `:736-737`, finalize + all-reduce `:674`). If the image's `_fused_norm_residual_triton_kernel`, `_sum_*`, `_reduce_*` or `muse_moe_finalize_vector_flydsl` read other ranks' parts (inferred), a chain is cut there and SGLang's tier numbers are upper bounds.

## Already fused: do not redo

- **vLLM `--monokernel`** (`M/mono/README.md`, `M/mono/decoder.py`): layers 1-60 of a uniform verify step. At 8 or 16 rows one launch a layer (K3; `:37, :659-687`): attention from layer 2, o_proj, both all-reduces, router, pooler, experts, unpooler, both boundaries, the next QKV and KV insert. At 24-128 rows, padded to 32/64/96/128, three launches a layer (HA, HM, HB; `:38, :749-808`) with vLLM's attention op between them from 40 rows (`:45`). Needs TP8 + EP, exactly 7 drafts, bf16 KV in LBHNC, a FULL graph or eager, rows a multiple of 8, no prefill in the step (`:232-281, :420-455`). MoE activations stay bf16, so outputs differ from W4A4 (`README.md:76-82`). **The daily recipe does not pass `--monokernel`: all five points run the ordinary path.** With it, concurrency 1 and 2 would be K3, 8 and 16 HA + HM + HB, 48 (384 rows) still ordinary.
- **vLLM's ordinary path**, one kernel each: post-norm + gated residual + pre-norm, deferred across the layer boundary (`M/model.py:102-138, :866-871, :925`); QK-norm + RoPE + KV insert (`:608-622`); o-norm x sigmoid(gate), the gate read strided from the QKV output (`:671-682`); post-expert norm x router weight + sum of routes (`M/muse_moe_runner.py:239-250`). The router's output multiplier is folded into its weight (`M/model.py:286-295`); the per-route output reaches the finalize without a copy (`M/muse_moe_runner.py:294-312`).
- **AKLR** (`muse_spark_moe@1.0`): the pre-expert norm runs inside the experts' gather, the `new_full` and `cat` of the masked-slot column are gone: 3 launches for a stretch of 9-13.
- **aiter** `unified_attention` can apply `out * sigmoid(output_gate)` in its reduce (`U:464-470, :847-869`; at the pin, not in v0.1.28.post1): the gate only, no RMSNorm, and vLLM's call does not pass it (`rocm_aiter_fa.py:1440-1459`).
- **SGLang**: its monokernel at TP8 with 1-2 running requests (`agentic.yaml:68, :81`). On its ordinary path, by name (inferred): router + pooler as one GEMM (`_joint_fp8_partial`), attention merge + o-norm x gate (`_reduce_norm_gate`), and at TP4 the unpooler's reduce + FFN boundary (`_unpool_reduce_boundary`).

## AKLR today

- **aiter provider: on in the daily run, by the recipe (confirm in the server log).** Muse's recipe sets `"aiter": "stack"` (`benchmarks/perf/e2e_perf/recipes/Muse/mi355x/vllm/serving.musespark-fp4.json`, as both Kimi-K3 recipes do; main d2f3db4e4, #361), which `benchmarks/perf/e2e_perf/launcher.py` hands to the container as `E2E_AITER` and `scripts/install_aklr.sh` takes as its third argument, so both modes serve on `stack.json`'s aiter, which has the `aiter.plugin` interface AKLR serves aiter's ops through (as the MiniMax recipes' notes say of the same stack). On the image's own aiter, v0.1.28.post1, which the recipe served on before, there is no `aiter.plugin` (it landed 2026-11-09, aiter 5f2d2c768) and no route in `tuned_gemm.py`: `enable()` then logs `aklr: this aiter has no plugin interface` (`A/aiter/provider/__init__.py:52-63`), no `gemm@1.0` or `fused_moe@1.0` point is served, and only `muse_spark_moe@1.0` is AKLR's. The vLLM routes fire either way (`A/vllm/__init__.py:45-49`): with AKLR on, `_torch_linear` moves pooler and unpooler from `F.linear` to aiter's tuned GEMM at every row count. The GEMM bullets below say what the provider serves on an aiter that has the interface.
- **Experts**: routes `_defer_norm` (`A/vllm/models/muse_spark/api.py:60-81`) and `_experts_apply` (`:116-219`), vLLM 0.34.0 only (`:12`), op `muse_spark_moe@1.0`, four kernels. The schema whose kernel holds `_map_expert_groups` (the four are in `aklr/plugins/vllm/models/muse_spark/impls/flydsl/muse_spark_moe_shuffled_16x16_model_dim4096_topk8_n_experts32_inter_dim4096_global_experts257/`) serves 8, 16, 64, 128, 384 rows (1.43, 1.32, 1.20, 1.19, 1.29) in 3 launches (census at 1, 648, 1691 rows; its launch plan `kernel.py:1700-1701, :1780-1784` for up to 14336 routes). Of the other three, the one whose kernel holds `SMALL=M <= 4096` also takes 3 at 1 and 352 rows; the one whose kernel holds `MN: fx.Int32, ZERO: fx.Constexpr[bool])` takes 5 from 520 rows and the one whose kernel holds `_group_tiles` 5 from 4048 (census). Workloads up to 512 rows: 1, 2, 4, 8-256 in steps of 8, 272-512 in steps of 16; any other row count is `no_workload` and runs vLLM's norm, then aiter (`:194-217`). It declines without an expert map, with `expert_tokens_meta`, router weight on the input, `a1q_scale`, another activation, experts that are not W4A4, biases, padded dims or a non-contiguous output (`:158-171`); layers 0 and 61 never reach the routes (`M/model.py:321-349`); it raises if the experts get rows other than the pooled ones (`:144-147`); in a graph capture a row count never run eagerly is `NOT_WARMED` and aiter's kernels are captured.
- **Pooler, unpooler**: `_torch_linear` (`:46-57`) sends vLLM's `F.linear` to aiter's `gemm_a16w16` and has no fall-back of its own. `gemm@1.0` serves the pooler (`gemm_n4096_k8192`) at 8 rows only of the five (no workload at 16, 64, 128, 384) and the unpooler (`gemm_n8192_k4096`) at 8 rows only (16 is listed at 1.022, under `AKLR_MIN_SPEEDUP` 1.05, `aklr/core/platform/env.py:41`; no workload at 64, 128, 384). So at concurrency 2-48, provider on or off, both GEMMs run aiter's tuned GEMM, which vLLM avoids for accuracy (`M/model.py:215-216`): by aiter's merged table (`aiter/configs/model_configs/qwen3_5_397b_bf16_tuned_gemm.csv`, merged at `aiter/jit/core.py:818-848`) the pooler gets split-K 4 FlyDSL kernels at 64 and 128 rows and split-K 2 at 384, whose K parts are added atomically into the bf16 output (`aiter/ops/flydsl/kernels/gemm_a16w16_gfx950.py:1606`). One launch a call wherever sampled (census, m 1-896).
- **QKV + O-gate, o_proj**: vLLM's `tgemm.mm` (`L/utils.py:529-532`) -> aiter's routed `_gemm_a16w16` (`aiter/tuned_gemm.py:426`, at the pin) -> `gemm@1.0`. QKV (`gemm_n2304_k8192`) is served at all five (1.56, 1.44, 1.31, 1.17, 1.18); o_proj (`gemm_n8192_k1024`) at 8, 16, 64, 384 (1.55, 1.11, 1.31, 1.12) and not at 128 (1.038). One launch each at decode sizes (census; o_proj takes 2 at 6248 rows). `wvSplitKrc`, and AKLR's route on it (`A/vllm/layers/utils/api.py:11-20`), is reached only by o_proj at 10-16 rows: the QKV shape never passes `CuNeeded <= 256` (`L/utils.py:257-294, :457-470`).
- **Attention**: `unified_attention@1.0` has three kernels for exactly this shape (16 and 2 heads of 64, block 16; 8 rows a request with and without the window, 7 with it) and is **never served: it has no selector, and aiter's `unified_attention` has no `@route`** (`A/aiter/provider/attention/contract.py:181-182`). Each takes 2 launches (`_attn_segment`, `_merge_segments`; census at 3-128 requests). At 1 and 2 requests neither 8-row kernel reaches 1.05 (0.95-1.05), at 8 only the full-layer one (1.44), at 16 and 48 both (1.08-2.39).
- **Router**: no AKLR kernel. `A/vllm/layers/fused_moe_router.py:42-49` keeps vLLM's kernel for an fp32 weight, and Muse's own bf16x3 GEMM from 16 rows (`M/model.py:309-319`) has no route.
- **LM head** (`gemm_n25256_k8192`, HIP, once a step): served at 8, 16, 64 rows; no workload at 128 or 384.
- **SGLang**: no AKLR route for Muse (none under `A/sglang`); the traced points ran with AKLR off on an image AKLR's routes do not list.

## Candidates, ranked

vLLM's ordinary path with AKLR on. Floor = launches removed x 1.6 us x calls a step. Shares are of SGLang's TP8 c28 step, a proxy: 10.71 ms (16-32 rows), then 12.47 ms (40-64 rows).

| # | Run | Kind | Launches now -> tier A / with waits | Floor saving (share of the step, at which rows) | Technique (row of techniques.md) | Difficulty | Main risk |
|---|---|---|---|---|---|---|---|
| 0 | `--monokernel` for layers 1-60: chains 5 and 6 with both all-reduces | framework-side (an upstream path not taken) | 17-19 a layer with the all-reduces -> 1 at 8 and 16 rows, 3 + attention at 64 and 128 rows; 384 rows unchanged | about 1000 launches a step at 8 and 16 rows: 1.6 ms (15%); 840 at 64 and 128 rows: 1.3 ms (11%) | none of the skill's: upstream's tier C kernels behind a serving flag | low (a flag) | MoE activations stay bf16, so outputs differ from W4A4; a serving decision, not an AKLR change; AKLR's experts op then runs only in the steps it does not cover |
| 1 | Router GEMM [+ its split reduce] + pooler GEMM (chain 6) | across a framework function: `MuseSparkMoE.forward` `M/model.py:351` (`_router_logits` `:309`, `_pool` `:333`) | 2 at 8 rows, 3 from 16 -> 1 / 1 | 99 us at 8 rows; 198 us from 16 rows (1.9%, 1.6%) | role-split grid (row 6), the router's split folded by the last finisher (row 3); or one GEMM on weights concatenated at load (row 8) | medium | the router must stay fp32-exact (three bf16 planes, fixed fold order) and the pooler match `F.linear`; a two-route group like `muse_spark.norm_experts` |
| 2 | Experts: `_gather_atomic` -> `_stage1_small` -> `_stage2_small` | inside an AKLR op: `muse_spark_moe@1.0` | 3 -> 2 (the gather as stage 1's prologue) / 1 | 96 us (0.9%, 0.8%) / 192 us (1.8%, 1.5%), 8-384 rows | prologue (row 1) / staged launch with bounded waits (row 5) | high | the gather redone by every stage-1 workgroup of a wide grid (row 1 stops paying: 80.7 against 45.7 us); the per-device counts the kernel keeps between calls (`kernel.py:1813-1825`) |
| 3 | `layer_norm_gated_fwd_kernel` -> o_proj GEMM (chain 5) | across a framework function: `MuseSparkAttention.back` `M/model.py:669` | 2 -> 1 / 1 | 99 us (0.9%, 0.8%), 8-384 rows | prologue (row 1): AKLR's o_proj kernel is split-K 1, a workgroup reads its rows over all 1024 columns | low to medium | the route has to run the TP all-reduce itself (`L/linear.py:1851`); the gate is a strided slice of the QKV output; o_proj is not served at 128 rows |
| 4 | Attention split -> merge: `_attn_segment` -> `_merge_segments` (aiter: `_unified_attention_gluon_kernel` -> `reduce_segments`) | inside an AKLR op: `unified_attention@1.0`, once C2 is closed | 2 -> 2 / 1 (A+) | 99 us (0.9%, 0.8%) while the KV split is on (open question 2) | last finisher (row 3); o-norm x gate can follow as its tail (row 4) | medium | the fold runs on one CU and loses from about 128 rows; nothing to gain where aiter runs unsplit |
| 5 | QKV GEMM -> `fusedMuseSparkQKNormRopeKVInsertKernel` (chain 5) | across a framework function: `MuseSparkAttention.forward` `M/model.py:652` | 2 -> 2 / 1 (A+) | 99 us (0.9%, 0.8%), 8-384 rows | epilogue (row 2) only if a workgroup owns whole 64-column heads at full K; otherwise the last finisher (row 4) | high | it writes the KV cache and must skip `slot < 0`; AKLR's QKV kernel gives a workgroup 9 columns up to 16 rows, and 96 or 144 columns with split-K 8 at 17-192 (`kernel.py:57-70`) |
| 6 | Unpooler GEMM -> `_norm_residual_norm_fwd_kernel` (chain 5) | across a framework function: only `MuseSparkModel.forward` holds both (`M/model.py:973-986`) | 2 -> 2 / 1 (A+) | 99 us (0.9%, 0.8%), 8-384 rows | last finisher does the row norm (row 4) | high | rows x 8192 in fp32 on one CU (row 4's kernel stops at 4 rows); two outputs, one the residual stream; needs C1 |
| 7 | `_routing_kernel` -> `_gather_atomic` (chain 6) | across a framework function: `C/moe.py:62` and `M/muse_moe_runner.py:466` | 2 -> 1 / 1 | 96 us (0.9%, 0.8%), 8-384 rows | prologue (row 1): the gather is already one workgroup a row | medium | contract change (logits and bias in, ids and weights out); vLLM selects before `apply` (`L/fused_moe/runner/moe_runner.py:644`) and its finalize needs the weights |
| C0 (done) | The serving aiter had no plugin interface | a coverage gap (not fusion) | - | no launch; decided whether any `gemm@1.0` kernel runs (248 GEMM calls a step and the LM head) | `"aiter": "stack"` in the Muse recipe, as Kimi-K3's: set in main d2f3db4e4 (#361) | low | it changed the AKLR-off mode's aiter too; before it, AKLR on traded `F.linear` for aiter's tuned GEMM on pooler and unpooler (split-K on the pooler from 32 rows) |
| C1 | Pooler and unpooler at 16-384 rows | a coverage gap (not fusion) | 1 -> 1 | no launch; 124 calls a step leave aiter's tuned GEMM | add workloads for `gemm_n4096_k8192`, `gemm_n8192_k4096` | low | validate's baseline is aiter's GEMM (split-K on the pooler at these rows): check accuracy against `F.linear` too |
| C2 | `unified_attention@1.0` is never served | a coverage gap (not fusion) | aiter 1-2 -> AKLR 2 | no launch saved; one added where aiter runs unsplit | an aiter `@route` on `unified_attention`, then a selector | medium | under 1.05 at 1-2 requests; an added launch unless row 4 follows |
| C3 | o_proj at 128 rows (1.038); experts at 264, 280, ... rows; LM head at 128, 384 rows | a coverage gap (not fusion) | - | no launch | retune or add workloads | low | - |

- Row 0 removes more than rows 1-7 together and is not AKLR's to take (open question 3). SGLang's own points, not a controlled pair, show the size: 9.52 ms with its monokernel against 10.71 ms without, at 2-4 requests. No other row reaches the skill's 2% line on the proxy. Rows 1-7 together remove 552 launches a step from 16 rows: 883 us (8.2%, 7.1%); 306 of them, 490 us (4.6%, 3.9%), need no wait and no last finisher (row 1 with the router's K unsplit, row 2 as a prologue, rows 3 and 7).
- C1 and C2 come first (C0 is done): none needs a new kernel design; row 4 needs C2, and rows 1, 3, 6 build on the GEMM kernels that C0 and C1 put in service. AKLR routes replace a segment that calls aiter only where the op fuses the framework's own work (`A/README.md:44`): rows 3 and 4 as one op (attention, merge, o-norm x gate, o_proj) would qualify without the aiter route.
- Not candidates: the two all-reduces with their neighbours (o_proj -> all-reduce -> boundary norm; experts -> all-reduce -> finalize) are tier C, the monokernel's. The tier rules also fold each boundary norm into the GEMM after it as a prologue; with 8192 fp32 columns a row and the residual stream to write, that is not cheap repeated work.

## Open questions

1. The missing vLLM trace: read a daily run's server log for the provider line and the serving aiter's version; then capture one rank at 8, 16, 64, 128, 384 rows with AKLR on and `AKLR_TRACE=all`, and run `chains --catalogue muse.catalogue.json` and `served`. That gives the step time (every share above is on an SGLang proxy), the attention launch count, and the fall-backs under "AKLR today" as the server logs them.
2. Rows 4, C2: how many launches is attention on vLLM? At the pin and at v0.1.28.post1, windowed verify queries also take the split grid (`U:314-328`), and by the `kv_split` config (`aiter/ops/triton/configs/gfx950/gluon/attention/unified_attention/DEFAULT.json`) both layer kinds are 2 launches up to 32 requests (windowed) and 48 (full). The census, on aiter 285579b62, measured 1 launch on windowed layers (6-128 requests), and on full layers 2 at 3 requests, 1 at 66 and 128. The Triton rule (`U:411-424`), which gfx950's gluon branch precedes (`U:405-406`), would give 1 and 2 by layer kind (inferred). The recipe's `AITER_UNIFIED_ATTN_SHORT_QUERY_3D=1` is read by nothing in either tree.
3. Before any row: is `--monokernel` acceptable (bf16 MoE activations; a serving flag, not an AKLR change)? With it rows 1-7 matter only at 384 rows, in mixed steps and in layers 0 and 61. Uniform verify batches take FULL graphs (`vllm/config/compilation.py:775-784`); the log line "Muse Spark monokernel engaged" (`M/mono/decoder.py:935`) confirms it.
4. C1: the error against `F.linear` of what runs today at 16-384 rows. aiter merges per-model tables: the pooler shape is split-K 2-4 FlyDSL from 32 to 512 rows, the unpooler shape Triton at 16, 64, 128 rows and FlyDSL split-K 1 at 384 (`qwen3_5_397b_bf16_tuned_gemm.csv`); the census baseline names agree (`hgemm_bf16_*_kst4`, `_gemm_a16_w16_kernel`).
5. Row 2: `opcheck` the gather as a prologue on stage 1's grid before choosing prologue or staged launch. The census sampled this op at 1, 648, 1691 rows, not at the five served.
6. Rows 4, C2: `opcheck` AKLR's attention kernels at 1-2 requests on the replay clock: validate's floor cannot rank kernels at 0.95-1.05.
7. SGLang: nothing can be routed without the image's source, and AKLR's daily e2e does not serve Muse on SGLang. Read `layer_types` in the checkpoint config for the 46/16 split.
