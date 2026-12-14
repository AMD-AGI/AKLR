# Kimi-K3 / Kimi-K3.1 (SGLang and vLLM, TP8 + DCP8): fusion map

**Scope.** Kimi-K3 and Kimi-K3.1-Pro on MI355X, TP8 + DCP8, no EP, MXFP4 experts (MXFP8 activations on SGLang, MXFP4
on vLLM), bf16 elsewhere. This header's traces are K3.1's. Sections dated 2026-12-01 on are Kimi-K3's own, except the
K3.1-Pro total8 section (2026-12-04); undated sections from "The step at a glance" on are from the K3.1 traces.
SGLang 0.5.24.dev809 at concurrency 2 and 16: 2026-11-28, one rank, AKLR on from a development tree that hooked 8
functions (not main), chain verify of 5 tokens a request, so 10 rows a step (`_fold10` in the stage-1 kernel's name)
and 80 (inferred). vLLM, K3.1 image of unrecorded version, InferenceX AgentX concurrency 1-48: 2026-11-19, rank 0,
AKLR off, `spec-mtp`, rows a request not in the inputs. Source read: sglang v0.5.23 (297e54fd), vllm v0.34.0
(62d4bc3c), aiter a6c759b1f, AKLR main bbf6a308 and its launch census. They hold K3, not K3.1: (inferred) from names,
trace order and the closest K3 code are SGLang's `_latent_tail_partial`, `k3_ag_attn_res`,
`_indexer_q_quant_head_gate`, `dcp_local_candidates`, `dcp_global_slots`, `_localize_compact`, `sparse_mla_decode`,
`_merge` and vLLM's `_attn_res_regtile`, `_latent_up_proj_partial` / `_finish`, `radix_topk_one_block_decode_mixed`,
`_select_owned_slots`, `_pack_valid_rows`, `_dcp_vup_rs_mask_lse`. A step runs 69 KDA layers, 24 MLA layers and 92
latent MoEs (kernel counts, concurrency-2 trace). Paths: `S/` is `sglang/python/sglang/`, `V/` is `vllm/vllm/`, `P/`
is AKLR's `aklr/plugins/`.

**Which part holds what.**

| Sections | Model | Framework | Date | Catalogue |
|---|---|---|---|---|
| Measured on the daily recipe; Segments on SGLang; SGLang at 8, 16 and 48 requests | Kimi-K3 | SGLang 0.5.23, main's daily recipe | 2026-12-01 to 12-05 | kimi_k3.catalogue.json (its floors marked 12-07 from main's daily traces) |
| Measured on vLLM | Kimi-K3 | vLLM 0.34.0, main's daily recipe | 2026-12-01 | kimi_k3_vllm.catalogue.json |
| Kimi-K3.1-Pro on vLLM, total8 | Kimi-K3.1-Pro | vLLM, AKLR's total8 stack | 2026-12-04 | kimi_k31_vllm.catalogue.json |
| The step at a glance to Open questions (undated) | Kimi-K3.1 traces | SGLang 0.5.24.dev809 / vLLM K3.1 image | 2026-11-19 to 11-28 | kimi_k3.catalogue.json |

## Kimi-K3.1-Pro on vLLM, AKLR's total8 stack (2026-12-04)

The K3.1 ROCm image (020490a) with stack.json's aiter, TP8 + DCP8 a2a, DSpark with 4 drafts (a verify step is 5
rows a request), 8K/1K, the daily client at 1/2/8/16/48; AKLR at commit 293c41b5 with its 269
measured files. The image's torch profiler records no GPU activity: traces are rocprofv3's
(`harness/scripts/fuse_kernel/rocprof_trace.py --tokens 5 --rows-from dsa_prologue:320`: 4 draft tokens + 1 a
request, `dsa_prologue_0` a lane group of 320 a row); kinds in `kimi_k31_vllm.catalogue.json`. Rank 0:

| Rows (requests) | Decode step, no profiler | What runs a layer |
|---|---|---|
| 5, 10 (1, 2) | 10.97, 13.11 ms | KDA layers `kimi_k3_kda_pre` + `kda_decode` + `kimi_k3_layer_post`; MoE layers `kimi_k3_layer_post`; DSA layers AKLR's DSA chain |
| 40 (8) | 20.74 ms | MoE x92: all-reduce + attention residual -> `latent_moe_front_small` -> the routed experts, and beside them on a second stream the shared experts (gate_up, SiTU, down) -> `latent_tail`. KDA x69: all-reduce + attention residual -> in-projection -> `kda_decode` -> o_proj. DSA x24: AKLR's DSA chain |
| 80 (16) | 28.31 ms | as at 40 rows |
| 240 (48) | 50.09 ms | MoE: shared experts, then `latent_moe_routed` (front, stage 1, stage 2) -> `latent_tail` |

Every segment above is served by an AKLR op, by the image's own kernels (the two cross-GPU seams, the experts), or
is off the critical path: the shared experts (13.5 us x 92 a step at 40 rows) run beside the routed experts, and
an op that fused them returned +0.2% ([pitfalls.md](../pitfalls.md), A stretch off the critical path). The rest
of this page predates this stack.

## Measured on the daily recipe (2026-12-01, Kimi-K3 itself, AKLR on)

SGLang 0.5.23 stack image with stack.json's AITER (the recipe's `"aiter": "stack"`), TP8, DCP8, DSpark block 7 (a
verify step is 8 rows per request), 8K/1K, `AKLR_TRACE=all`, one rank's windows; tiers with this page's catalogue at
1.6 us a launch. The undated sections below this one were written from Kimi-K3.1 traces of a newer image and from
source.

Step ms here took about 2.3 us a kernel off for the tracer (an earlier calibration); the tools now take 1.0 us, and
[ledger.md](../ledger.md) reads the same traces as 17.90 / 40.90 / 78.08 ms.

| Requests (rows) | Step kind | Kernels / step | Step ms (tracer removed) | Saved at tier A / A+ / B | Client: tok/s, median ITL ms |
|---|---|---|---|---|---|
| 1 (8) | verify | 2232 | 15.11 | 9.2% / 9.2% / 19.1% | 99, 20.4 |
| 1 | draft | 174 | 1.03 | 15.5% / 16.6% / 20.9% | |
| 2 (16) | verify | 2420 | 17.00 | 10.0% / 10.0% / 18.7% | 188, 23.2 |
| 8 (64) | verify | 2535 | 27.36 | 6.3% / 6.3% / 12.3% | 540, 34.0 |
| 16 (128) | verify | 2558 | 37.04 | 5.7% / 5.7% / 9.2% | 768, 43.8 |
| 48 (384) | verify | 3009 | 74.85 | 3.4% / 3.4% / 5.5% | 1116, 83.8 |

- Kimi-K3 is less launch-bound than GLM-5.2: 69% of a verify step's kernels are light at one request, and the
  whole of tier A is 9% of the step.
- Chains at 8 rows, as tier A would launch them. KDA layer (x57, 12 launches -> 8): `add_rmsnorm_quant` `gemm`
  `add3` | `k_attn_res_rows` | `hgemm_bf16` | `tiny_n_gemm` | `tiny_k_gemm` `compare_scalar` |
  `_causal_conv1d_update` | `fused_sigmoid_gating_delta_rule_update` | `layer_norm_gated_fwd` `gemm`. MLA layer
  (x24, 25 launches -> 6): the same front, then `fused_qk_rmsnorm`, two hipBLASLt GEMMs and eleven torch glue
  kernels before the attention (`CatArrayBatchedCopy`, `float8_copy_kernel_cuda`, `elementwise_kernel_manual_unroll`,
  `FillFunctor`, `set_mla_kv_buffer_kernel`) and four after it: 399 us a step, 2.6% of the step at one request,
  the largest single run (T9: a run of light kernels as one; examined below). MoE (x83, 4 -> 4):
  `k_attn_res_rows` | `_front_decode_4_8` |
  `_m8_experts_and_shared` | `_m8_down_and_reduce`, AKLR's latent MoE in 3 launches, all heavy.
- `served`: `KimiK3MoE._forward_fused` (latent MoE: rows 1, 5, 8-40/8, 64, 80, 128, 240, 256; `no_workload` at 48,
  56, 96 and most rows above; `not_qualified` at 160) and `attn_res` / `add_attn_res` (rows 8-32/8, 48, 64) serve.
  Falling back with `out_of_contract` on all eight ranks: `forward_absorb_rocm_prepare`,
  `KimiK3MLAAttention.forward_absorb_rocm_core` and `forward_normal_core`, the KDA extend route, `select_experts`.
  With the stack's AITER the provider answers too: `gemm` (12 of 13 scenarios have served rows),
  `mla_decode_fwd_cprr` at batch 1 and 2 only (`no_workload` at 3-48), `fused_moe` at 48 rows only; `rmsnorm` (four
  hidden sizes) and `per_group_quant_mxfp8` are asked and have no kernel.
- At 48 requests the MoE is aiter's own chain again (`topk_reg` -> two `opus_moe_sorting_entry` ->
  `gemm1_a4w4_port_fp8`): the latent MoE has no workload at 384 rows.
- First, by price: the row-count holes of the latent MoE and of `mla_decode_fwd_cprr` (coverage, not fusion);
  then the MLA layer's glue run; the latent MoE's launches are 5% of its own time at 8 rows (method.md), not worth
  fusing.

## Segments on SGLang (2026-12-01, `segments` on the daily-recipe traces above)

(Step ms with the earlier 2.3 us a kernel off, as above; shares of the step are about 18% larger than the current
tools' at 1 request, 10% at 16, 4% at 48.)

| Requests (rows) | Step ms | Attention: share, launches -> fused, worth | MoE: share, launches -> fused, run by | Collectives |
|---|---|---|---|---|
| 1 (8) | 15.04 | 49%, 13.3 -> 6.7, 8-12% | 38%, 4 -> 4, AKLR's `kimi_k3_latent_moe` | 11% |
| 8 (64) | 27.66 | 36%, 14.1 -> 7.7, 4-7% | 50%, 6.2 -> 5.0, AKLR op | 12% |
| 16 (128) | 37.55 | 35%, 13.5 -> 6.4, 4-7% | 49%, 7.1 -> 4.1, AKLR op | 13% |
| 48 (384) | 74.11 | 36%, 13.5 -> 6.6, 2-6% | 46%, 12 -> 5, the framework and provider kernels (no plugin kernel at 384 rows) | 16% |

- The MoE segment is at its depth at one request (4 launches) and its front GEMM is at the bandwidth floor at 8-16
  rows from PR #378 on; past them the front is 1.8-2.4x its floor at 64 and 128 rows ([ledger.md](../ledger.md),
  Floors), and at 384 rows the plugin op lists nothing.
- The attention segment is 117 a step: 69 KDA layers of 12-13 launches (63 us at one request), 24 MLA layers of
  25-26 (105 us), and the 24 short tails after the DCP exchange. By stretch, with who holds it:
  the residual prologue (`add_rmsnorm_quant` -> `gemm` -> `add3` -> `k_attn_res_rows`, 4 launches, AKLR's
  attn_res ops and a provider GEMM); the KDA in-projection (`hgemm_bf16`, at its floor); KDA's small projections,
  conv, delta-rule verify and gated norm (6 launches, 32 us: PRs #239 and #372 make them one, the heavy kernel
  from 21 to 8 us); the MLA query's cat, cast and tile (8 torch kernels: PR #373); the key side's 3 (under 1%).
- With the open PRs in, the segment's launches are within 2-3 of its depth on both layer kinds: what remains on
  SGLang is under 3% of the step at one request.

## Measured on vLLM (2026-12-01, the daily recipe, AKLR off)

**Read this section's step times, shares and client throughputs as taken under the profiler, which on the vLLM
image paces the step from the host** ([ledger.md](../ledger.md), First). The same server without profiler windows
(AKLR off): 155.1 and 157.9 tokens a second at one request (median inter-token time 61.8 ms), 687 and 814 at eight
(86.0 ms; the second run's prompts hit the prefix cache). The kernels, their order and their own times below hold;
"the all-reduces are half the kernel time" does not: that is ranks waiting for the one the profiler slows.

vLLM 0.34.0 stack image with `stack.json`'s AITER, the daily e2e recipe (TP8 + DCP8, DSpark with 4 drafts: 5 rows
a request, 8K in / 1K out), main c113bd13, AKLR **disabled**, rank 0's windows (steps read
`execute_context_c(t)_generation_g(rows)`). With AKLR enabled the same server faults one GPU in its warm-up on
this set-up unless two ops are switched off (last bullet; the AKLR-on run follows it).

| Requests (rows) | Kernels / step | Step ms (tracer removed) | Saved at tier A / A+ / B | Client |
|---|---|---|---|---|
| 1 (5) | 2546 | 41.85 | 5.0% / 5.1% / 7.3% | 55 tok/s, median ITL 61.9 ms |
| 8 (40) | 2491 | 89.74 | 1.4% / 1.4% / 3.3% | 309 tok/s, 86.7 ms |
| 48 (240) | 2930 | 55.20 | 3.2% / 3.2% / 6.5% | 1033 tok/s, 178.8 ms |

- Fusion has little to take here: the step is bound by its work and by the cross-rank steps, not by launches
  (16 us a kernel on average at one request, where GLM-5.2's step has 3). At one request 280 all-reduces
  (`lamportAllReduceWaveSplit` x93, `lamportAllReduceTwoShotWaveSplit` x187) hold about half of the traced kernel
  time; at 240 rows the experts do (`mfma_moe1_silu_mul_afp4_wfp4_fp4` 13.5 ms a step, `gemm2_a4w4` 7.2 ms) and
  the all-reduce is `cross_device_reduce_2stage` (x290, 7.5 ms). The step times carry the profiler on all eight
  ranks, which lengthens every wait for a peer: use them for shares, not as absolute times.
- The largest chains at one request, each as one launch: the MoE half (`_attn_res_kernel` ->
  `_rocm_fp32_router_gemm_kernel` -> `wvSplitK` x2 -> `topk_reg_kernel` -> `sort_quant_kernel_impl` -> a
  `triton_poi_fused` copy) 1.4% and 1.2%; the KDA half (`_attn_res_kernel` -> `kernel_gemm` -> ... ->
  `fused_recurrent_kda_packed_decode_kernel`) 1.0%; the MLA prologue 0.5%; the DCP all-to-all with its pack and
  unpack kernels 0.4%. None reaches the 2% line of this trace's step, which the profiler lengthened (SKILL.md step
  1); the KDA decode, built on 2026-12-04, returned 4.7% median ITL at one request.
- With AKLR enabled the server did not get through its warm-up on this set-up: in the first forwards rank 7's GPU
  reports `HSA_STATUS_ERROR_MEMORY_FAULT` (`Memory access fault by GPU node-9`), that rank's process dies, and the
  other seven wait in the DCP `ALLTOALL_BASE` until the NCCL watchdog ends them after 600 s (seven GPUs at 100%,
  one at 0, every worker thread spinning: it looks like a hang). It is the same at bbf6a308 and at c113bd13, with
  and without `AKLR_TRACE`, with and without load-time fillers, with `vllm_dcp_query_gather@1.0` off and with
  `kimi_k3_latent_moe_tail@1.0` off. With `mla_decode_fwd@1.0` and `mla_decode_fwd_cprr@1.0` off it does not
  fault and the server serves; with `mla_decode_fwd_cprr@1.0` alone off it serves too, `mla_decode_fwd` still
  answering (`mla_decode_fwd_n_heads96`, batch 1 and 2, 3.95 M slots, 100 M indices): the fault is in
  `mla_decode_fwd_cprr@1.0`. Every rank had answered the same op points before the fault, so it is the data of
  rank 7, not the dispatch. Whether the daily CI sees it is not known.

### vLLM with AKLR on, without the MLA decode ops (2026-12-01)

Same server, `AKLR_DISABLE=mla_decode_fwd@1.0,mla_decode_fwd_cprr@1.0`, `AKLR_TRACE=all`, concurrency 1 and 8.

- Client medians against the AKLR-off run above (same node, both with profiler windows): ITL 52.1 against 61.9 ms
  at one request and 80.3 against 86.7 at eight; request latency 5.65 against 6.82 s and 11.90 against 12.25 s.
  Throughput totals of runs with windows do not compare (an export stalls the server).
- Kernels a step at one request: 2455 against 2546. `wvSplitK_hf_sml_` (518 a step) is gone: `hgemm_bf16` (383)
  and AKLR's GEMM kernels (131) take its calls; `_attn_res_kernel` goes from 187 to 20 beside 167
  `k_kimi_k3_attn_res`; the DCP query gather moves from RCCL (`ncclDevKernel_Generic`, 29) to `allgather_lastdim`.
  This run's kernel durations are not usable (one family reads 12 ms a call where the client's median ITL is
  52 ms), so no tier shares are given for it.
- **What AKLR serves at the daily row counts** (5 rows a request: 5, 10, 40, 80, 240), of the op scenarios the run
  called: 29 of 55, 32 of 52, 32 of 55, 39 of 55, 27 of 54. Not served:
  - `gemm`: `n8448_k7168`, `n7168_k768`, `n2304_k1536`, `n20480_k7168` at 5 and 10 rows (`no_workload`);
    `n7168_k35840` at 5, 10 and 240; `n1536_k7168` at 5 (`no_workload`) and 10, 40, 240 (`not_qualified`);
    `n3584_k7168` at 5 and 10, `n3648_k7168` at 40 and 80, `n2112_k7168` at 40 and 80 (`not_qualified`);
    `n2880_k7168` has no kernel;
  - `kimi_k3_attn_res` at 240 rows: four scenarios `no_workload`, six `not_qualified`;
  - `kimi_k3_attn_res_fp8`: the `rows1-5_write` scenarios answer at 80 rows only (`rows4_write` also at 5 and
    10); the plain, `rows0_write_no_add`, `rows6` and `rows6-7_write` scenarios at no daily row;
  - `rmsnorm` (both hidden sizes), `rmsnorm_with_add`, `biased_grouped_topk` (no kernel) at every daily row;
    `kimi_k3_latent_moe_tail` at 5 rows.
- The listing audit of the same main found a committed kernel right and 1.08 times the baseline at 64 unlisted
  daily rows of `vllm/models/kimi_k3/attn_res` and 191 of `aiter/provider/gemm`: part of the list above is a
  workload list away ([method.md](../method.md), Pricing).

### The MLA glue run examined (2026-12-01): mostly taken by an in-flight PR, the rest under 2%

The eleven kernels between the two hipBLASLt GEMMs and the attention, mapped to their Python lines
(`forward_mla_rocm.py`, `aiter_backend.py`, `memory_pool.py`): five on the query side (`cat([q_nope, q_pe])`,
`q.to(fp8)`, two copies of `pad_heads` to 128 heads, the transpose copy after the bmm), three on the key side
(`k_nope.to(fp8)`, `k_rope.to(fp8)`, `set_mla_kv_buffer_kernel`), one dead (`k_window = cat(...)`, nobody reads
it on this path) and two constants (`kv_scale`, `q_scale`: 0-dim fills, the same in every layer).

- An in-flight AKLR PR ("Kimi-K3's MLA decode query made by one kernel") already makes the query side one kernel
  and drops the dead and constant ones through its route: six of the eleven. Its own measurement: step time
  -2.7 to -3.8%, end to end +0.6% at 8K/1K. It is not in main and not in this page's trace.
- What it leaves is the key side: 3 launches -> 1, 48 launches a step. By the floor 0.51%, 0.45%, 0.28%, 0.21%,
  0.10% of the step at 1, 2, 8, 16, 48 requests; by the kernels' own time about 0.6%, 0.85%, 0.5%, 0.4%, 0.2%.
  Under 2% everywhere: not worth a route of its own. An op for it (a contract, a route on
  `MLATokenToKVPool._write_mla_kv_buffer`, a byte-exact reference checked against SGLang's code, an untested kernel
  draft) was written and never merged: no AKLR tree holds it.
- The transpose copy after the bmm, which the PR keeps, is larger than the whole key side from 64 rows: about
  0.6%, 0.8%, 1.0% of the step at 64, 128, 384 rows.
- The run is light only at small batches: the `pad_heads` copy reads 5.7 us at 8 rows and 68.7 us at 384, and the
  whole run is about 5.9% of the step at 384 rows where the launch floor says 0.5%. Across the step, the kernels
  that only move, cast or fill data are 393 a step and 6.3% of the step at one request, 6.2% at sixteen
  (`chains` prints this line): Kimi-K3's glue is priced by time, not by launches.

### vLLM, AKLR on, the #499 stack (2026-12-04, 40 and 80 rows)

vLLM 0.34.0 + aiter, #482/#483 and measured schemas; rank 0 under the profiler (kernel times hold). Kinds and
segment labels for this image: `kimi_k3_vllm.catalogue.json` (`ddaAllToAllIpc`, the DCP all-to-all, is a
collective). Per layer:
- MoE layer x92: all-reduce, AKLR `k_kimi_k3_attn_res`, AKLR `latent_moe_front`, then the routed experts on a side
  stream (sort/quant, gemm1, gemm2: about 100 us at 40 rows, 150 at 80) beside the shared experts on the main one
  (gate_up `hgemm_bf16`, Triton SiTU, down), then the latent tail (all-reduce, `add_rmsnorm_quant`, a `Cijk_` addmm,
  all-reduce). `segments` puts the MoE segment at 35% of the step and 30% of it alone.
- KDA layer x69, us at 40 / 80 rows: attn_res 5.8 / 6.0 (15 layers a step run vLLM's own `_attn_res_kernel` at
  10-12), in-projection fp8 (AKLR provider `kernel_gemm`) 12.1 / 15.8, f_b 4.8 (`_gemm_a16_w16`) / 9.9 (a copy of
  f_a and `hgemm_bf16`), aiter's Gluon `fused_recurrent_kda_packed_decode` (conv, recurrence, gated norm; one
  program a request and head) 14.8 / 17.8, o_proj 6.8 / 8.3. The recurrence writes a 768 KB state a token.
- MLA layer x24: qkv_a+g 15.4, qk norm 4.6, q_b 5.4, KV write 4.8, q absorb 7.6, cat+fp8 4.8, copy 4.6 us at 40
  rows, then the DCP exchange.
- Before each step, eagerly: two `FillFunctor<int>` of 55-58 us and two `kn_get_mla_metadata_v1_2` of 75-87 us
  (one workgroup), about 1% of the step at 40 rows and in no segment.
- What AKLR does not answer here: `kimi_k3_kda_pre` and `kimi_k3_layer_post` serve 5 and 10 rows only, and
  `kda_pre` declines this recipe's fp8 in-projection; `kimi_k3_kda_decode` routes `fused_recurrent_kda`, which a
  verify step on this recipe never calls (it runs aiter's spec decode): an op on another path, not a coverage gap.
- hipBLASLt's `Cijk_*` kernels are one family to `segments`: the tail's addmm was read as a KDA op's baseline.
- Built on it: `kimi_k3_kda_core` (f_b and aiter's spec decode in one FlyDSL launch, on main since #527 but committed
  with no measurement, so it serves nothing until CI measures it; measured locally on 12-08, the decode step was
  2.8% and 2.3% shorter at 2 and 16 requests, with `kimi_k3_latent_up_proj` in the same state): replay 1.27-1.96x
  at 5-80 rows; throughput +4.4 / +2.5 / +1.1 / +1.2% at 1 / 2 / 8 / 16 requests against two base arms.

## The step at a glance

| framework, concurrency | step kind, rows (bs counts requests) | steps | kernels / step | step ms (tracer removed) | launch-bound kernels | saved: runs of light kernels | saved: tier A (kinds guessed from names) | saved: each light run inside the heavy kernel beside it (upper bound) |
|---|---|---|---|---|---|---|---|---|
| SGLang 2 | decode (verify), 10 rows | 455 | 2135 | 13.60 | 70% | 12.1% | 10.8% | not printed |
| SGLang 16 | decode (verify), 80 rows | 201 | 2526 | 26.28 | 68% | 7.3% | 7.3% | not printed |
| vLLM 1 | GENERATION, bs 1 | 1675 | 480 | 20.86 | 53% | 1.6% | 1.5% | 2.0% |
| vLLM 16 | GENERATION, bs 5-8 | 960 | 2880 | 51.74 | 67% | 4.1% | 3.3% | 5.8% |
| vLLM 48 | GENERATION, bs 33-64 | 361 | 3231 | 62.08 | 58% | 2.9% | 3.1% | 4.8% |

On SGLang 68-70% of the kernels are launch-bound: tier A is 10.8% of the 13.6 ms step at concurrency 2 and 7.3% of the
26.3 ms step at 16. On vLLM as many kernels sit in a step two to four times longer, so a launch weighs a third to a
half as much: tier A 2.9-3.4% and A+ 4.8-5.8% in the ten buckets of concurrency 16-48, with no fall-off. Kinds are
guessed from names; a launch is priced at 1.5 us in the SGLang rows and 1.7 us in vLLM's.

## Chains of a decode step

| Chain (kernels in launch order) | Per step | Owning function (file:line) | What each kernel needs of the one before |
|---|---|---|---|
| 1 SGLang MoE half: `_agg_kernel -> hgemm_bf16_fp32c -> situ_and_mul_kernel -> hgemm_bf16 -> route_radix4_kernel -> mfma_moe1_silu_mul_afp8_wfp4_fp8 -> gemm2_a4w4_port` (at 80 rows `opus_moe_sorting_entry` x2 `-> gemm1_a4w4_port_fp8` for stage 1) | 92; 89.6 at 80 rows | `ffn_boundary.prepare` (`S/srt/models/kimi_k3.py:2708` -> `S/srt/layers/attn_residual.py:283`), then `KimiK3MoE._forward_fused` (`kimi_k3.py:1347`) | `_agg`: whole rows, one workgroup a token, writes the prefix and a bank row; front GEMM: heavy, reads `_agg`'s rows; situ: each, but gate j and up j+768 lie in different tiles; shared down: heavy, independent of routing; radix4: whole (a token's 896 logits); stages 1 and 2: heavy. All-reduce before and after |
| 2 SGLang KDA layer: `_latent_tail_partial_kernel -> k3_ag_attn_res_kernel -> hgemm_bf16 -> hgemm_bf16 -> kda_verify -> layer_norm_gated_fwd_kernel -> gemm_0` (at 80 rows 10 launches: `add_rmsnorm_quant_kernel -> hgemm_bf16` for the tail, two `elementwise_kernel_manual_unroll` before `hl_kda_verify_kernel`) | 62; 60.4 at 80 rows | tail in the previous layer's `_forward_fused` (`kimi_k3.py:1469-1479`), `attn_boundary.prepare` (`:2701`), `KimiK3DeltaAttention.forward` (`:2095`) | tail: heavy (inferred); `k3_ag_attn_res`: crosses GPUs, then whole rows (inferred); in-proj: heavy; f_b: heavy, one 128 x 128 product a head; verify: heavy per (request, head), reads and writes KDA state; o_norm: whole per (token, head); o_proj: heavy. All-reduce after |
| 3 SGLang MLA prologue: `_latent_tail_partial_kernel -> k3_ag_attn_res_kernel -> hgemm_bf16 -> fused_qk_rmsnorm_kernel -> gemm_band_stream_0 -> hgemm_bf16 -> _gemm_a16_w16_kernel -> _layer_norm_fwd_1pass_kernel -> indexer_k_quant_and_cache_kernel -> _indexer_q_quant_head_gate_kernel -> _gluon_deepgemm_fp8_paged_mqa_logits_preshuffle -> dcp_local_candidates_kernel` | 21.9 | as chain 2, then `forward_absorb_rocm_prepare` (`S/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py:493`) and the indexer (`S/srt/layers/attention/dsa/dsa_indexer.py:881, :1219, :1806`) | qkv_a: heavy; q / k RMSNorm: whole; q_b and wq_b: heavy, same normed q; wk: heavy, needs only the layer input; k-norm, k quant + index-cache write (writes state), q quant + gate: whole per token; logits: heavy, reads the index cache; local top-k: whole. Cut by `allgather_vec` |
| 4 SGLang DCP attention: `dcp_global_slots_kernel -> Cijk_... -> _quantize_k_cache_fast_kernel -> set_mla_kv_buffer_kernel -> _localize_compact_kernel -> _mxfp8_quant_kernel -> sparse_mla_decode_kernel -> _merge_kernel -> Cijk_... -> _dcp_pack_a2a_send_kernel` (no `_merge_kernel` at 80 rows) | 24 | `forward_absorb_rocm_prepare` (q bmm, `forward_mla_rocm.py:723`) and `forward_absorb_rocm_core` (`:815`) | q bmm: heavy; k quant: whole per token, independent of q; KV write: whole, writes state; q MXFP8 quant: whole per 32; attention: heavy; merge: whole (fold of splits); value bmm: heavy per head; pack: each. Cut by the DCP all-to-all |
| 5 SGLang MLA output: `_dcp_lse_combine_kernel -> hgemm_bf16 -> mla_output_gate_kernel -> gemm_0` | 24 | `forward_absorb_rocm_core` (`forward_mla_rocm.py:1024` -> `S/srt/layers/dcp/comm.py:474`), o_proj wrapper (`kimi_k3.py:2298-2317`) | combine: whole (8 ranks' partials per (token, head)); g_proj: heavy, reads only the layer input; gate: each; o_proj: heavy. All-reduce after |
| 6 vLLM MoE half: `_attn_res_regtile_kernel -> Cijk_..._BSS_... -> hgemm_bf16 -> hgemm_bf16 -> topk_reg_kernel -> situ_and_mul_kernel -> sort_quant_kernel_impl -> hgemm_bf16 -> gemm1_a4w4_port_fp4 -> gemm2_a4w4_port` (the last `hgemm_bf16` is `wvSplitKrc_` or `_gemm_a16_w16_kernel` at bs 2-4) | 81 (bs 5-8); 65 + 20 (bs 2-4) | in v0.34.0: `KimiDecoderLayer.forward_attn_residual` (`V/models/kimi_k3/amd/linear.py:733`), `KimiMoE.forward` (`:367`), `ROCmLatentMoERunner._fused_forward` (`V/models/kimi_k3/amd/latent_moe_runner.py:119`) | AttnRes: whole rows, one program a row; router gate, latent down, shared gate_up: heavy, same input; top-k: whole; situ: each; sort + quant: whole; shared down, stages 1 and 2: heavy. Shared gate_up, situ and shared down run on a second stream |
| 7 vLLM latent tail: `_latent_up_proj_partial_kernel -> _latent_up_proj_finish_kernel` | 92 | K3.1 only; closest `_shard_up_proj_tail` (`latent_moe_runner.py:64`) | partial: heavy; finish: whole, folds it (inferred). An all-reduce before and after |
| 8 vLLM DSA: `radix_topk_one_block_decode_mixed -> _select_owned_slots -> _pack_valid_rows -> hgemm_bf16 -> _sparse_mla_... -> _sparse_mla_reduce_... -> _dcp_vup_rs_mask_lse_kernel` | 17 (bs 2-4) | K3.1 ROCm only: v0.34.0 raises for DSA on ROCm (`V/models/kimi_k3/nvidia/dsa.py:440-444`) | top-k: whole; select, pack: per row; `hgemm_bf16`: heavy, independent of top-k (these four inferred); attention: heavy; reduce: whole (aiter's `_sparse_mla`, `_sparse_mla_reduce`). The report reads the last kernel as a reduce-scatter; in the trace the collectives are separate kernels after it |

`chains` does not cut at `k3_ag_attn_res_kernel` (its name misses the collective pattern), so chains 2 and 3 run
through a cross-GPU kernel. Kinds of these families, read from source or marked (inferred): `kimi_k3.catalogue.json`.

## Already fused: do not redo

- Weights merged at load: SGLang's front `[shared gate_up | router | latent down]` (6016 columns;
  `kimi_k3.py:711-758`, `:1368-1372`), its KDA in-proj `[q,k,v,g | f_a | b]` up to 256 rows (off for the fp4
  checkpoint: `do_fuse_qkvbfg` needs `quant_config is None`) (`:1854-1885`, `:2029-2045`) and its indexer `wk` +
  `weights_proj` (`dsa_indexer.py:604-606`); vLLM's qkv_a + g_proj (`linear.py:413`).
- SGLang KDA decode folds f_b and the gated o_norm into its kernel (`kimi_k3.py:1912-1975`, `:2102-2104`,
  `:2124-2133`) only when `forward_mode.is_decode()`: the traced verify step keeps both launches.
- AKLR, to extend and not rebuild: `fused_moe` (up to 64 tokens) and `situv2_a4w4_moe` (up to 16) fold the route sort
  and the token quantizer into stage 1; `kimi_k3_latent_moe` runs the MoE half in 3 launches at 1 and 8 rows; the
  vLLM tail op runs all-reduce, norm, up-projection and all-reduce in one launch.
- vLLM `specialized_decode` (`V/models/kimi_k3/amd/specialized_decode/`; an MLA layer from o_proj through the MoE in
  one launch, `mono/layer.py:1-23`) is opt-in (`runtime/__init__.py:62-65`): at most 16 rows (`:28`, `:260`), no
  ReplaySSM (`:219`), K3 shapes (`:229`), MoE backend AITER_MXFP4_BF16 (`runtime/guards.py:69-72`), dense MLA
  (`:143-144`). The traced K3.1 points (a4w4 MoE, DSA) are outside it.

## AKLR on the 11-28 development tree (superseded: the 2026-12-05 section below and ledger.md's built ops)

Launches per call are the census's; served rows are the workloads at the default `AKLR_MIN_SPEEDUP` of 1.05.
- SGLang 0.5.24.dev809 admits 4 of main's 25 routes (`P/sglang/hook.py:69-72`), two of them Kimi's:
  `kda_verify_gfx950` (`P/sglang/layers/kda_backend_hip/api.py:40`) and `rocm_absorb_v_bmm`
  (`P/sglang/models/forward_mla_rocm/api.py:24`). The other Kimi routes list 0.5.22 and 0.5.23. aiter-provider ops
  are not routes and serve on the image: the trace has AKLR's `fused_moe` stage 1 (10 rows) and AKLR's GEMMs `gemm_0`
  and `gemm_tile_0`.
- `kimi_k3_latent_moe` (`KimiK3MoE._forward_fused`, `P/sglang/models/kimi_k3/api.py:46`): 3 launches at 1 and 8 rows,
  7 at 5, 10, 15, 18, 60, 5 at 16 and 32, 6 at 128 and 256, 9 at 240 (baseline 9-13). The report says 3: the census
  is trusted. Served at 29 row counts in 1-120, at 128, 240, 256, not at 130-220. Falls back on an fp32 front (`:95`,
  as dev809's), `k3_ar_fusion` (`:99`), experts off a8w4 (`:101`), EP (`:102`), `gate_up_interleaved` (`:158`),
  padding.
- `kda_chain_verify_ring`: 1 launch; points 6-20 requests of 5 tokens, ring mode only
  (`kda_backend_hip/api.py:78-89`). Its route adds two `.contiguous()` copies, of strided `mixed_qkv` and `b`
  (`:113-123`; both in the 80-row trace).
- `mla_v_absorb`: 1 launch, points 8, 16, 24, 32: 10 and 80 rows fall back. `kimi_k3_mla_vc_output_gate` (1 launch)
  and `kimi_k3_mla_decode` (2 launches) decline DCP (`kimi_k3/api.py:222`, `P/sglang/layers/mla_decode/api.py:28`);
  `attn_res` / `add_attn_res` (`P/sglang/layers/attn_residual/api.py:43`, 0.5.22 and 0.5.23): 1 launch.
- aiter provider: `fused_moe` 896 experts a8w4, 2 launches at 4-64 rows (baseline 5; the report says 3), points 4, 8,
  12, 16, 24, 32, 48, 64; `situv2_a4w4_moe` (vLLM), 2 launches at 8 and 14 rows, 3 at 30-60, points 8, 10, 14, 16,
  30, 40, 60; `biased_grouped_topk`, `gemm`, `bmm` at K3's shapes: 1 launch at every decode row count.
- vLLM (routes up to 0.34.0): `kimi_k3_attn_res` (`P/vllm/models/kimi_k3/attn_res/api.py:47`), 1 launch in the 24
  schema files the census ran; 117 files (all FP8-output ones) and the tail op were skipped (`flydsl 0.4.0`). Rows 10,
  20, ... 120, not 5, 15, ...; fnuz FP8 falls back (`:69`). `kimi_k3_latent_moe_tail`
  (`P/vllm/models/kimi_k3/latent_moe/api.py:167`): 1 launch by its docstring; even rows 6-14; a first call inside a
  capture falls back (`:189-192`).

## SGLang at 8, 16 and 48 requests, #489's monokernel on (2026-12-05, priced by a fresh agent from this skill)

Base 2d93aa499 (#489 + measured schemas), the daily recipe and `--enable-amd-monokernel`; decode steps at 56-64
and 112-128 rows, prefill a third of the GPU time at 8 and 16 requests, and only 16K-token prefill steps in the
window at 48. Priced per decode step at 8 / 16 requests:
- latent MoE front inside the Triton `kimi_k3_latent_moe` (27 us at 64 rows, 36+5+3 at 128, against 17 / 22):
  3.4 / 5.5%, but only as a FlyDSL rewrite of the whole op, whose FlyDSL expert stages are slower than the
  Triton ones (209 against 182 us at 64 tokens): not built;
- MLA decode attention (`mla_decode_fwd_cprr`, 2 launches, 37.9 / 52.4 us a layer x 24): 2.0-2.9%, a new DCP
  attention kernel of 7 hours or more;
- KDA in-projection: the merged GEMM is off for the fp4 checkpoint (`do_fuse_qkvbfg` needs `quant_config is
  None`), so it runs n6144 GEMM + [f_a|b] and f_b on hipBLASLt: 2.7 / 2.8-3.3%. Built as
  `kimi_k3_kda_in_proj` (2 launches for 3-4; ledger, what built ops returned);
- MoE tail and attn_res: 2.0 / 2.9% by `stretch`; the norm-into-up-projection fusion lost on K3.1 (0.83-0.92x at
  65-384 rows) and won on K3 vLLM (method.md, What still pays past 16 rows);
- every other stretch under 2%. At 48 requests the latent MoE has no committed kernel at 384 rows (aiter's chain,
  385 us a call), but decode steps are rare there.

## Candidates, ranked on the 11-28 traces (superseded as above)

| # | Run | Kind | Launches now -> tier A / with waits | Floor saving (share of the step, at which rows) | Technique (row of techniques.md) | Difficulty | Main risk |
|---|---|---|---|---|---|---|---|
| 1 | SGLang MoE half inside `kimi_k3_latent_moe` (chain 1 without `_agg`) | inside an AKLR op | 7 (5-15 and 18-120 rows), 5 (16, 32), 6 (128, 256) -> 3, as its kernels at 1 and 8 rows / 1 | -4 x 92 = 589 us: 4.3% of the 13.6 ms step, 2.2% of 26.3 ms (K3.1 steps as yardstick: no K3 0.5.23 trace) | epilogue (situ); last finisher does it alone (routing); role-split grid (shared down beside stage 1); prologue (sort, quantizer) | medium | the op is bound by its work: its extra launches are 5-6% of its replay time at 8 and 16 rows (method.md); bit-exact routing; the sort fold stops at 64 tokens |
| 2 | the same chain on SGLang 0.5.24.dev809 | coverage gap (not fusion), then #1 | 10 rows: 6 -> 4 (3) / 1; 80 rows: 8 -> 4 (5 while the Opus sorts stay out of stage 1, else 3) / 2 | -3 x 92 = 442 us: 3.2% at 10 rows; -3 x 89.6: 1.6% at 80 rows, -5: 2.7% | none: version policy and an fp32 front for the route (`kimi_k3/api.py:46`, `:95`) | medium | the route alone gains nothing at 10 rows: the op takes 7 launches, the traced chain 6 |
| 3 | SGLang MoE experts at 5 rows a request | coverage gap (not fusion) | aiter's own 4 (80-row trace) or 5 (census baseline) -> 2 | -2 to -3 x 92 = 294-442 us: 2.2-3.2% at 10 rows | none: `fused_moe` points 5, 10, 15, ... up to 64 | low | the traced tree already serves 10 rows: check in-flight PRs; above 64 rows a kernel is missing, not a point |
| 4 | SGLang MLA prologue (chain 3) | across three framework functions; the weight merges are framework-side | 12 -> 8 (5) / 2 | -7 x 21.9 = 245 us: 1.8% at 10 rows, 0.9% at 80; -10: 2.6% | one GEMM on weights concatenated at load (qkv_a + wk + weights_proj + g_proj; q_b + wq_b); epilogue (k-norm, quant, cache write; q quant, gate); last finisher does it alone (q / k RMSNorm, local top-k) | high | spans two layers; weights merged by the framework; index-cache write order; alt-stream overlap |
| 5 | vLLM MoE half (chain 6 without stage 2) | across a framework function; the weight merge is framework-side | 9 -> 5 (3) / 2 | -6 x 81 = 778 us: 1.5% (bs 5-8), 1.1% (bs 2-4); gate + latent down alone 0.25% | one GEMM on weights concatenated at load (gate + latent down + gate_up, fp32); epilogue (situ); last finisher does it alone (top-k); prologue (sort + quant, as `situv2_a4w4_moe`); role-split grid (shared down) | medium | three kernels already overlap on a second stream: the gain is below the floor |
| 6 | SGLang KDA verify (chain 2 from the in-proj) | across a framework function; the two copies are AKLR's own route | 10 rows: 5 -> 4 (3) / 1; 80 rows: 7 -> 4 (3) / 1 | -2 x 62 = 198 us: 1.5%; -4 x 60.4 = 387 us: 1.5% at 80 rows (copies alone 0.7%); with waits 2.9% and 2.2% | both stages in one workgroup (f_b per head); epilogue (o_norm): both are switches (`kFB`, `kON`) of the kernel AKLR's impl was cut from, off in AKLR's copy (header of `P/sglang/layers/kda_backend_hip/impls/hip/*/` (the schema whose kernel holds `instantiated with kFB = kON = false`)); prologue (read strided rows, no copy) | low to medium | new inputs change `kda_chain_verify_ring`'s contract; disjoint state writes; no point for 1-5 requests |
| 7 | SGLang DCP attention pre-step (chain 4 up to the attention) | across a framework function | 6 -> 2 / 1 | -4 x 24 = 154 us: 1.1% at 10 rows, 0.6% at 80 | prologue or role-split grid (k quant, KV write); epilogue (q MXFP8 quant in the bmm) | medium | cache layout; FP8 and MXFP8 rounding |
| 8 | vLLM latent tail (chain 7) | coverage gap (not fusion) for AKLR's tail op (rows 6-14 on vLLM 0.34.0); else across a framework function | 2 -> 2 (1) / 1; 4 -> 1 with both all-reduces in AKLR's op | -1 x 92 = 147 us: 0.28%; -3 x 92 = 442 us: 0.85% if K3.1 still calls `_shard_up_proj_tail` | last finisher (split fold); staged launch with bounded waits (AKLR's tail kernel) | low / high | waits across ranks fail-stop after 10 s |
| 9 | SGLang attention tail (`sparse_mla_decode -> _merge -> Cijk -> pack`) and MLA output (chain 5) | across a framework function | 4 -> 2 each | -2 x 24 = 77 us each: 0.56% each at 10 rows | last finisher (merge); epilogue (bmm, pack, gate); one GEMM on weights concatenated at load (g_proj, as vLLM) | low | AKLR's `vc_output_gate` declines DCP: no op to start from |
| 10 | vLLM DSA run (chain 8) | across a framework function | 7 -> 3 / 2 | -4 x 17 = 109 us: 0.19% (bs 2-4) | last finisher (reduce); prologue (select, pack) | high | K3.1 ROCm code is not in the checkout |
| 11 | SGLang tail + AttnRes + in-proj; `_agg` + front GEMM | across framework functions, tier C (peer memory): not this skill | 3 -> 3 / 1; 2 -> 1 by the rule, not real (2) / 1 | with waits only: 198 us (1.5%) and 147 us (1.1%) at 10 rows | staged launch with bounded waits, across GPUs; SGLang's own `k3_ar_fusion` does it on SM100 / SM103 only (`S/srt/layers/communication/k3_ar_fusion.py:58-113`) | high | deadlock or fail-stop inside a graph |

Tier A is `launches_without_waits` with `kimi_k3.catalogue.json`; in parentheses the report's count without waits,
which adds weight merges, role-split grids and last-finisher folds (A+) and is what the floors price, at 1.6 us a
launch (the report used 1.54). The rule's 1 for `_agg` + front GEMM is not real: `_agg` writes state and would cost
every GEMM workgroup 115 KB a row. Only #1-#3 reach 2% of a traced step without waits; no vLLM candidate does on the
profiled step (the KDA decode then returned 1.5-4.7% median ITL).

## Open questions

- Rerun `chains` and `served` on main and on the recipe to serve: the SGLang trace ran a development tree (main has
  no 10-row `fused_moe` point) at 5 rows a request; the report assumes 8n rows on SGLang and 5n on vLLM (#1, #3).
- Every (inferred) kernel needs its owning function and signature from the K3.1 image before a route (#4, #7, #9,
  #10), and K3.1's indexer shape is unverified (16 heads x 64 from
  `V/transformers_utils/configs/kimi_linear.py:24-27`).
- vLLM: the image's version against AKLR's route versions; whether K3.1's tail still calls `_shard_up_proj_tail` (#8);
  the KDA layer (x69, five launches from `_attn_res_regtile_kernel` to o_proj), which the report leaves out; why the
  concurrency-1 bucket has 480 kernels a step.
