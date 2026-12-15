# DeepSeek-V4.1-Flash: fusion map

**Scope.** DeepSeek-V4.1-Flash on MI355X at TP2, EP 1, as AKLR's daily e2e serves it: SGLang v0.5.23 and vLLM
v0.34.0, 8K in / 1K out, concurrency 1 and 32 (`benchmarks/perf/e2e_perf/e2e.yaml`'s DeepSeek-V4.1-Flash row, recipes in `benchmarks/perf/e2e_perf/recipes/DeepSeek/`).
Model (InferenceX `attention_models.json`, key `deepseek_v41`): 40 layers, hidden 5120, 4 mHC streams, 64 heads of
512, dense weights FP8 in 32 x 32 MX blocks, 384 FP4 experts top-6 plus one shared, a 3-layer DSpark draft. Both
recipes verify 6 rows per request (block 5 + 1, `S/srt/arg_groups/speculative_hook.py:825`): 6 rows a step at
concurrency 1, up to 192 at 32. **Undated sections predate any V4.1 trace.** Every V4.1 launch count in them is read from
source (2026-11-30: SGLang 297e54fd, vLLM 62d4bc3c, aiter a6c759b1, AKLR bbf6a308), none is traced; every share of
a step is against the step of the traced stand-in for the mHC-style layer, GLM-5.3-Flash on SGLang (TP4, EP4, AKLR
off): another model, an order of magnitude only. Not in source, so inferred: what aiter's `fused_moe` launches for
V4.1's shape. Paths: `S/` SGLang `python/sglang/`, `V/` vLLM `vllm/`, `A/` aiter, `P/` AKLR `aklr/plugins/`.

## The vLLM recipe at five concurrencies (2026-12-11/12)

The daily recipe as it was before the model left the daily e2e (vLLM 0.34.0, TP2, DSpark verifying 6 rows a request,
`--monokernel`), 8K/1K, the daily client at 1, 2, 8, 16 and 48 requests: 6, 12, 48, 96 and 288 rows a call; the
monokernel serves the first three, the ordinary path the last two. Everything here came from the skill's tools on
that recipe; each line names the command that gives it again.

- **Start**: 35-46 minutes from start to ready on a cold node (weights about 17, aiter JIT about 5, graph capture
  13), so `gpu_task.sh run` locks a serve_trace task 90 minutes. Each rank pins 94 GiB of host memory for its Engram
  tables: four servers in one 1 TiB pod, with the weights read ahead into the page cache, were killed for memory.
- **AKLR does not attach with the image's AITER**: it has no `aiter.plugin`, so the provider is never loaded, the log
  has no `[aklr op]` line and the census is empty (`fuse_kernel served LOG` says why). The recipe's `"aiter": "stack"`
  attaches it; the MoE (384 experts, top-6, 1152 a rank; the draft's 128, top-3) is then `no_workload`.
- **Acceptance**: the recipe's speculative config sets a synthetic acceptance of 4.07 tokens; checked at 8 requests
  it is 3.93, so a step's tokens read about 3.6% high. Accuracy runs without it (GSM8K 0.971-0.974, NIAH 99.8-99.9,
  AKLR off and on, and the INT8 all-reduce below).
- **Who sets the pace** (`pace ... --step-ms`): every level is GPU-paced. At 16 requests the host is 11.3 ms a step
  (8.3 of it `hipGraphLaunch`, about 4.9 us a node for 1690 nodes, asynchronous) against a 18.8 ms step with the GPU
  95% busy. The host's time a step is the floor of a level once the GPU's is below it: 2.8, 2.6, 3.7, 11.3 and
  9.1 ms at 1, 2, 8, 16 and 48 requests.
- **Overlap at 96 rows**: the shared expert runs on a second stream at 96 rows (vLLM's
  `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`, 256), so kernel time is 1.15x the busy time there; the dense weights'
  20% of the step by kernel time is 11% alone. Price a line by its time alone (`survey`, `price`).
- **Served routing** (`serve_trace.sh --routes DIR --conc 16,48 --prompts daily`, then `fuse_kernel routes DIR
  --steady`): distinct experts a layer at steady state, 95 at 96 rows and 151 at 288 (uniform routing reads 288 x 6
  over 384: about 380). The first wave of requests, started together, reads fewer (114 at 288 rows), and a run of
  2 x C requests is mostly that wave: capture with the daily count. Graph mode and eager agree within 1% (149 eager).
  At 6-48 rows the monokernel routes inside itself: `--drop --monokernel` serves those rows on the ordinary path for
  the capture: 18, 30 and 69 experts a layer at 6, 12 and 48 rows (the draft's 7, 11 and 22 of 128 at 5, 10 and
  40), where a run settles within a few steps.
- **The dense GEMMs** (`_block32_tiled_kernel` behind vLLM's MXFP8 quantizer `_kernel`, 5 GEMMs and 5 quantizers a
  layer): 73.7 us a layer at 96 rows and 95.8 at 288 against floors of 12.6 and 15.5. The page's earlier estimate for
  folding the quantizer in (0-1%, below) counted launches only.
- **The all-reduce**: vLLM's QuickReduce INT8 (`VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT8`) takes an all-reduce of 2 MB
  or more: 288 rows' 2.95 MB go from 58.1 to 44.9 us (88 a step, 3.8% of the step); 96 rows' 0.98 MB stay on the
  custom all-reduce. GSM8K and NIAH unchanged.
- **The sparse MLA** (`serve_trace.sh --calls` on the backend's call into the library kernel, then `fuse_kernel replay
  --gather`): it reads its gathered 584 B rows at 1.0 TB/s at 96 rows and 1.45 at 286, cold (16-23% of the
  ceiling), 20x the bytes its distinct rows hold: a request's verify rows read the same rows 3-10x, and splitting
  along the tokens (1 to 8 splits) did not help. `price` takes a kernel that reads a request's rows once at 50%.
- **What each line can still take** (`survey.sh --runs <trace> --census <census> --model <safetensors headers>
  --hits <routes --hits> --attention-mb 74`, 64 s on the CPU; realistic at 80% of 6.2 TB/s, sprint 90%):

  | Line (realistic / sprint room, % of the served step) | 1 | 2 | 8 | 16 | 48 |
  |---|---|---|---|---|---|
  | whole layer (the monokernel) | 23.8 / 28.1 | 19.2 / 24.2 | 24.8 / 30.1 | - | - |
  | dense GEMMs | 1.7 / 1.8 | 2.0 / 2.1 | 1.1 / 1.2 | 6.4 / 6.6 | 10.8 / 11.0 |
  | attention | 3.3 / 3.3 | 2.8 / 2.8 | 1.5 / 1.5 | 4.9 / 5.2 | 6.0 / 6.4 |
  | experts | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2.5 | 0 / 3.7 |
  | every line at its floor | +58% / +71% | +46% / +58% | +47% / +60% | +23% / +28% | +41% / +51% |

  The mean over the five is +43% realistic, +53% sprint; with the monokernel as it is and every other line at its
  floor, +20%. The experts are already at their realistic floor at every level: served routing reads few of them,
  and a kernel search scored on the contract's uniform routing would chase what serving never reads. At 16
  requests the GPU's realistic floor (10.6 ms) is under the host's 11.3: the rest of that level comes only with
  fewer graph nodes, and fusing every line's riders removes 1028 of them (6.2 ms of host time left).

## Measured on the served recipe (2026-12-01, after this page was written from source)

SGLang 0.5.23 stack image, the daily e2e recipe (TP2, DSpark block 5, 8K/1K), AKLR on with `AKLR_TRACE=all`, one
rank's windows; tiers with this page's catalogue at 1.6 us a launch. A cycle is one verify step and one draft step.

| Requests (rows) | Step kind | Kernels / step | Step ms (tracer removed) | Saved at tier A / A+ / B |
|---|---|---|---|---|
| 1 (6) | verify | 1033 | 4.66 | 14% / 17% / 29% |
| 1 | draft | 173 | 0.64 | 24% / 26% / 35% |
| 32 (192) | verify | 1040 | 17.82 | 3.8% / 4.5% / 7.8% |

- The source-read layer holds: 2 all-reduces, an 8-launch MoE chain (x40) and an 11-launch attention chain (x27;
  18 and 22 launches on the index layers) per layer, 21 against the 20-23 estimated below.
- MoE chain at 6 rows, as tier A would launch it: `_hc_boundary_partial` | `_rmsnorm_sinkhorn`
  `_router_gemv_split_k` | `_router_gate` `_moe_sorting_small_kernel_sorted` `fused_mx_quant_moe_sort` `mfma_moe1...` |
  `gemm2_a4w4...`: 8 -> 4, 160 launches a step, 5.4% of the verify step by the floor. At 192 rows the router is
  `hgemm_bf16` -> `_fused_router_gate` and the sort is two `opus_moe_sorting_entry`: 9 -> 4, 1.8%.
- Attention chain at 6 rows: `_hc_boundary_partial` | `_rmsnorm_sinkhorn` `_gemm_afp8wfp8_packed` (wqkv_a) |
  `_rmsnorm_fake_quant_fp8` `_gemm_afp8wfp8_packed` (wq_b) | `fused_k_norm_rope_flashmla` `_sparse_mla...` | ...:
  11 -> 6, 135 launches a step, 4.6%.
- `served`: only the router route answers (`deepseek_v4_router`: the draft's 128 experts at 5-320 rows, the target's
  384 experts from 72 rows up, by design not below); `DeepseekV2MoE.forward_normal` returns `out_of_contract` on
  both ranks; no other AKLR route is called. Client: 265 tok/s and 8.3 ms median ITL at 1 request, 2630 tok/s at 32.
- So at 1 request fusion is worth about 15% of a cycle at tier A by the floor; at 32 requests under 4%. The numbers below that
  borrow GLM-5.3's step time should be read against these.

### vLLM, measured (2026-12-01)

vLLM 0.34.0 stack image, the daily e2e recipe (TP2, 6 rows a request), AKLR on with `AKLR_TRACE=all`, rank 0's
windows (vLLM's trace files carry the rank in their name; its steps read `execute_context_c(t)_generation_g(rows)`).

| Requests (rows) | Kernels / step | Step ms (tracer removed) | Saved at tier A / A+ / B | Client |
|---|---|---|---|---|
| 1 (6) | 291 | 5.00 | 4.6% / 4.6% / 8.8% | 105 tok/s, median ITL 5.6 ms |
| 32 (192) | 1592 | 24.09 | 6.4% / 6.4% / 9.3% | 1232 tok/s, median ITL 24.0 ms |

- At 1 request the step is the monokernel, as read from source: 86 `dsv41_mono` launches a step (2 a layer and the
  draft's) hold 82% of the traced time. What is left outside it is once-per-step glue (a run of 40 light kernels
  that prepare the step's inputs, 1.1%; the draft's rejection sampling, 36 kernels, 0.6%): nothing for AKLR to fuse.
- At 32 requests (192 rows, above the monokernel's 48) the ordinary path launches 1592 kernels a step, 40 a layer:
  more than SGLang's 1040 at the same rows. 229 of them are the MXFP8 quantizer (`_kernel`) in front of each
  `_block32_tiled_kernel` GEMM (candidate 2 below, confirmed: 5-6 pairs a layer); 86 `opus_moe_sorting_entry`;
  82 + 85 seam kernels (`_mhc_fused_post_pre_delayed_rmsnorm_main` and `_reduce`); 88 all-reduces.
- Candidate 2 at measured prices: 229 launches are 366 us by the floor (1.5% of the step); if the quantizer's
  work goes with the launch as in GLM-5.2's case (2.75 us a launch for SGLang's kernel, 4.3 for `block_fp8_linear`), 0.63-0.98 ms: 2.6-4.1% of the step at
  192 rows. It is the largest tier A item on vLLM and the same shape as `block_fp8_linear`, in MXFP8.
- `served`: `rocm_fp32_router_gemm` and its `can_use` gate answer at some rows and are `not_qualified` at others,
  `wvSplitKrc` is served, the DCP all-gather route returns `out_of_contract` (the recipe has no DCP). No `[aklr op]`
  line reaches the server log on vLLM: the op-level results have to be read from the plugin lines.
- The tools ran on vLLM's traces unchanged (`chains`, `served`), which they had not been shown to do before.

### Candidates 2 and 5 examined from source (2026-12-01): under 2%, not built

The quantizer-into-GEMM pair (the shape of GLM-5.2's proven case) was taken through locate and pricing on both
frameworks before any kernel was written:

- **SGLang**: the verify step has no quantizer launch of its own to remove. Upstream emits each GEMM's MXFP8
  input from the kernel that produces it: `_rmsnorm_fake_quant_fp8_kernel` for wq_b, `_rmsnorm_sinkhorn_kernel`
  for wqkv_a (which also runs the mHC reduce and Sinkhorn once a row: kind `once`, corrected in the catalogue,
  which takes tier A at one request from 17% to 14%), the wo_a fold for wo_b. Only wq_b's norm could ride in its
  GEMM, 40 launches a step, 1.4% of the step at 6 rows by the floor and 0.36% at 192; and the norm and the GEMM
  are two methods on three prepare paths, so no single function can be routed.
- **vLLM**: one route would cover all five or six GEMMs (the name `rocm_mxfp8_block32_gemm_quant` that
  `rocm_native` imports; the `_impl` under it is a custom op's body and cannot be replaced). 229 launches a step
  at 192 rows are 1.5% by the floor, and the prologue takes it back: at 192 rows the three GEMMs with K of 4096
  and more pay about 2 us a call to redo the quantizer, the three with K near 1200 gain 1-2 us. Expected 0-1%, by
  launches alone: the estimate left out the GEMMs' own distance from their floor, which the five-concurrency run
  priced at about 5x (above, "The vLLM recipe at five concurrencies"): price a GEMM's bytes before its launches.
  Upstream's own fused path stops at 8 rows for the same reason (`_TINY_M_FUSED_QUANT_MAX_M`,
  `rocm_native.py:204-219`). At 6 rows the monokernel serves and the path does not exist.
- An upstream switch (`SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE`, off in 0.5.23) replaces SGLang's three GEMMs with
  aiter's FlyDSL MXFP8 kernels: a newer image changes this map.
- No op for vLLM's block-32 GEMM is in AKLR; `scaffold --from-trace` (below) writes its contract, reference,
  baseline and route from the traces.

### The adapter (`fuse_kernel/adapters/deepseek_v41.py`), for `scaffold --from-trace`

A trace of CUDA graph replays has no shapes; the adapter gives them from the config at the served TP: the dense
linears that run through `rocm_mxfp8_block32_gemm_quant` (and `rocm_mxfp8_block32_gemm`), bf16 rows in, an e4m3
weight (n, k) with an E8M0 scale per 32 x 32 block (`scale_fmt` ue8m0, held as uint8 by vLLM), bf16 out. At TP2, (n,
k): fused wq_a|wkv (q_lora_rank + head_dim, hidden) = (1792, 5120), replicated; wq_b (heads x head_dim / 2,
q_lora_rank) = (16384, 1280); wo_b (hidden, o_groups x o_lora_rank / 2) = (5120, 4096); the shared expert's gate_up
(2 x moe_intermediate / 2, hidden) = (2304, 5120) and down (hidden, moe_intermediate / 2) = (5120, 1152); the
indexer's wq_b (index_n_heads x index_head_dim, q_lora_rank) = (4096, 1280), replicated, on the 8 index-source
layers. All six are keys of vLLM 0.34's tile table (`_TUNED`); a shape that is not is named as running its default
tiles. The c16 and c48 traces of the daily recipe give 96 and 288 rows a call, 229 calls a step, each behind the
quantizer's `_kernel` on the same stream: what picks `_rocm_mxfp8_block32_gemm_quant_impl` over the other two calls
of `_launch`.

    python3 -m fuse_kernel scaffold --from-trace <c16 trace> <c48 trace> --kernel _block32_tiled_kernel \
      --source <vLLM 0.34 source> --contract mxfp8_block32_linear --package layers/mxfp8_block32 \
      --model deepseek_v41 --config <the checkpoint's config.json> --tp 2 --description "<what it computes>"

## The daily TP4 recipe on main 7ce3f948 (2026-12-02)

`dsv41flash-fp4-tp4` (SGLang 0.5.23, TP4, DSpark block 5, the daily command; no `--enable-amd-monokernel`, so
#432's whole-step kernel does not run), AKLR on, rank 0's windows; `chains` with this page's catalogue.

| Requests (rows) | Kernels / step | Step ms (tracer removed) | Light kernels | Tier A / B |
|---|---|---|---|---|
| 1 (6) | 978 | 5.28 | 87% | 13.5% / 24.5% |
| 8 (48) | 1037 | 8.27 | 76% | 9.6% / 16.7% |

- Served: the mHC boundary's partials, the router's top-k, the experts (AKLR's `fused_moe` kernels `_stage1_0`,
  `_stage2_1` at 6 rows; `no_workload` at 48, where aiter's `mfma_moe1` / `mfma_moe2` run), the sparse MLA decode
  and the compression metadata. `wo_a_fp8_grid_matmul` falls back at TP4's shapes (`out_of_contract`,
  `no_workload`); `DeepseekV2MoE.forward_normal` is `out_of_contract`.
- Attention chain, x27 (x36 with the index and compressor layers' variants), traced us at 6 rows:
  `_boundary_kernel` 5.8, `_rmsnorm_sinkhorn_kernel` 6.6, `_gemm_afp8wfp8_packed_kernel` 5.5 (wqkv_a),
  `_rmsnorm_fake_quant_fp8_kernel` 4.3, `_gemm_afp8wfp8_packed_kernel` 4.2 (wq_b), `fused_k_norm_rope_flashmla`
  4.3, `partial_gluon` 9.7, `_combine` 4.4, `_wo_a_partial` 4.6, `_wo_a_reduce` 4.5, `_mxfp8_quant_kernel` 4.4,
  `_gemm_afp8wfp8_packed_kernel` (wo_b): 12 launches, 9.0% of the step by the launch floor.
- MoE chain, x40: `_boundary_kernel` 5.8, `_rmsnorm_sinkhorn_kernel` 6.6, `_router_gemv_split_k_kernel` 4.5,
  `_router_gate_kernel` 4.5, `_stage1_0` 21.0, `_stage2_1` 9.2 at 6 rows; at 48 rows `_dsv4_sort_quant_kernel`
  7.2 and `mfma_moe1_silu_mul_afp8_wfp4_bf16` 48.0 follow the gate, then `fused_mx_quant_moe_sort_kernel` 5.9 and
  `mfma_moe2_afp8_wfp4_bf16_cshuffle` 25.6.
- The operand prologues (method.md, "The operand prologue"): wqkv_a -> norm + quant -> wq_b in
  `MQALayer._forward_prepare` (`srt/models/deepseek_v4.py:2233`; its operand comes from `input_norm_fake_quant`
  in the layer, `deepseek_v4_gfx95_dense.py:124`); wo_a -> quant -> wo_b; norm -> router -> gate -> stage 1.
  PRs #87 (q prep in 2 launches), #88 (boundary + norm in one) and #288 (single ops) are not merged.

### Built the same day: the three operand prologues as one bundle

Never merged: no AKLR tree holds these ops or their route (`fp8_hip.apply_dense` below), and the measured files
were not kept. What follows is the record of the technique and its served A/B, not code to open.

| Op (one launch) | Replaces | Rows | Validation (MI355X) | A call, us: fused vs sglang |
|---|---|---|---|---|
| `deepseek_v4_qkv_a_q_b_mxfp8` | wqkv_a, q_norm with its fp8 quantization, wq_b (3 launches) | 1-16 | 16 workloads, 1.50-1.79x | 8.89 vs 12.21 at 6 rows |
| `deepseek_v4_ffn_norm_router` | the FFN norm with the reduce + Sinkhorn it hosts, the router's split-K GEMV (2) | 1-16, and 17-48 by a second kernel | 32 workloads 1.91-2.10x; 40 workloads 1.47-1.87x | 4.44 vs 8.50 at 6 rows; 6.49 vs 10.02 at 48 |
| `deepseek_v4_wo_a_wo_b_mxfp8` | wo_a (split + reduce), the MXFP8 quantizer, wo_b (4) | 2-16 | 15 workloads, 1.50-1.92x | 9.40 vs 14.09 at 6 rows |

`_rmsnorm_sinkhorn` before wqkv_a, `_combine` (the end of AKLR's sparse attention op) and `_router_gate` stay
launches of their own. Same node, same tree, the measured files laid over or not (TP4 on four GPUs, 40 / 40 / 80
requests, the draft's accepted length 4.07 in both arms; the first three rows of the table, 1-16 rows each):

| Requests (rows a rank) | Median inter-token ms, off -> on | Tokens/s, off -> on |
|---|---|---|
| 1 (6) | 6.52 -> 6.06 (-7.1%) | 579.3 -> 621.1 |
| 2 (12) | 7.28 -> 6.82 (-6.3%) | 982.3 -> 1050.5 |
| 8 (48) | 9.98 -> 10.01 | 2487.1 -> 2487.6 |

Priced beforehand from the unit tables: 120 + 164 + 141 us of a 5.28 ms step, 8% at one request.

A second on arm the same night, against the same off arm, with two additions: the input norm (and the reduce +
Sinkhorn it hosts) taken into the front (`deepseek_v4_norm_qkv_a_q_b_mxfp8`, four launches as one: 11.11 us
against 17.96 at 6 rows, 2.9 us a layer more than the first version; 32 workloads validated at 1.61-1.82x; the
first version stays as the fallback for the same call), and the MoE front's 17-48 rows:

| Requests (rows a rank) | Median inter-token ms, off -> on | Tokens/s, off -> on |
|---|---|---|
| 1 (6) | 6.52 -> 5.92 (-9.2%) | 579.3 -> 634.8 |
| 2 (12) | 7.28 -> 6.66 (-8.5%) | 982.3 -> 1076.1 |
| 8 (48) | 9.98 -> 9.90 (-0.8%) | 2487.1 -> 2508.2 |

The first build of that front op let each of wqkv_a's 224 workgroups normalize and quantize the raw rows itself
(about 1800 instructions a wave): its GEMV stage went from 4.7 to 8.9 us and the op was 1.2 us ahead of the
first version. With the norm on a few workgroups writing a shared buffer and the GEMV's workgroups reading the
codes behind a done flag, the stage is 6.5 us and the op 11.1 against 12.9 (6 rows): heavy computation on few
workgroups, the GEMV's workgroups only load and multiply (about 2 ns an instruction otherwise).

- Routes: the linear method's `apply` (`fp8_hip.apply_dense`) is one route for the bundle, which tries the
  front's step, then the tail's, then sglang's own call. The front and the tail are tied to `MQALayer.forward`
  by the route around it: the DSpark draft's attention calls `_apply_wo_a_bf16_matmul` too
  ([pitfalls.md](../pitfalls.md), "A row left for a caller that was not the only one").
- The tail at 48 rows was measured and not built: sglang's wo_a is `torch.bmm` above 8 rows (18.3-19.9 us the
  four launches at 17-48 rows), and the fused kernel's wo_b stage polls every token's codes (0.09 us a token):
  extrapolated 18.5 us at 48 rows, 1.07x.
- Extending rows, from the MoE front: only the tokens' 1/rms is waited for, so it became a stage of its own, one
  token a wave (four tokens a wave: 6.85 us at 32 rows; one: 5.30), and writing the normalized rows went to the
  router task that already holds them (48 rows: 8.9 -> 6.5 us). Find where the framework's own path changes
  kernel before extending (the MoE front is flat from 16 to 48 rows, the tail jumps 3 us at 17).

## Segments (2026-12-01, `segments` on the traces above)

| Framework | Requests (rows) | Attention: share, launches -> fused, worth | MoE: share, launches -> fused, worth | Run by |
|---|---|---|---|---|
| SGLang | 1 (6) | 50%, 14.5 -> 7.7, 10-13% | 40%, 8 -> 5, 4-5% | the framework's own HIP kernels and aiter; AKLR's router from 72 rows |
| SGLang | 32 (192) | 27%, 13.7 -> 7.7, 2-3% | 51%, 9.3 -> 5.2, 2-3% | the same |
| vLLM | 1 (6) | a whole-layer kernel: 81% of the step, 116 us a layer | | upstream |
| vLLM | 32 (192) | 25%, 16.4 -> 6.0, 3-8% | 52%, 15 -> 5.9, 3-7% | the framework and aiter |

- No AKLR plugin op runs in either segment, and upstream has fused both further than on any other model line:
  the expert stages are at the bandwidth floor (19.5 + 10.0 us at 6 rows for 124 + 62 MB), the attention's heavy
  kernels are 3-8 us each at 6 rows. What a plugin op could still take on SGLang is launches only: the MoE's
  router gate, sort and quantizer as one launch (3 -> 1: 3% of the step at 6 rows, 1% at 192), the split kernels'
  reduces (tier A+, which has not paid).
- A whole-layer kernel (vLLM, 6 rows) and SGLang's 24 launches a layer take the same time (116 and 108 us a
  layer): the launches left on SGLang are not where a large gain is.
- vLLM above 48 rows launches 15 and 16 kernels a segment against SGLang's 9 and 14, with the shared expert on a
  second stream beside the router (kernel times there overlap and are not floors); a collective lasts 49 us.
  `pace` on it: the host is inside the graph launch 7.4 ms of a 25 ms step, which on the vLLM image is the
  profiler's doing ([ledger.md](../ledger.md), First): the vLLM step times and client throughputs on this page
  (105 and 1232 tokens a second) were read with profiler windows open and are lower bounds of serving.

## The step at a glance

Stand-in traces, not V4.1 (one rank, tiers at 1.7 us a launch, kinds guessed from names). `bs` is requests in the
step (`S/srt/utils/profile_utils.py:486`), 6 rows each as in V4.1: bs 1 stands for concurrency 1, bs 17-32 for 32.

| stand-in, concurrency | step kind, bs | steps | kernels / step | step ms (tracer removed) | launch-bound kernels | saved: runs of light kernels | saved: tier A (kinds guessed from names) | saved: each light run inside the heavy kernel beside it (upper bound) |
|---|---|---|---|---|---|---|---|---|
| GLM-5.3-Flash TP4, 1 | VERIFY, bs 1 | 1602 | 1966 | 11.62 | 86% | 20.9% | 18.5% | 24.8% |
| GLM-5.3-Flash TP4, 8 | VERIFY, bs 5-8 | 81 | 2012 | 16.63 | 83% | 13.6% | 12.5% | 17.0% |
| GLM-5.3-Flash TP4, 32 | VERIFY, bs 17-32 | 921 | 1975 | 29.19 | 82% | 7.8% | 6.8% | 9.4% |
| GLM-5.3-Flash TP4, 32 | VERIFY, bs 33-64 | 126 | 1971 | 37.12 | 81% | 6.0% | 5.2% | 7.3% |
| GLM-5.3 TP8, 1 | VERIFY, bs 1 | 5555 | 152 | 5.75 | 40% | 1.5% | 1.8% | 1.8% |
| GLM-5.3 TP8, 10 | VERIFY, bs 5-8 | 1818 | 2130 | 18.17 | 81% | 13.2% | 11.1% | 16.1% |

The stand-in launches about 2000 kernels a step, 79-87% of them launch-bound: tier A is worth 18.5% of the step at
one request, 7% at 17-32 and 5% from 33 up, where it stops mattering; GLM-5.3 at TP8 launches 152 at one request (a
whole-layer path, inferred). V4.1 by source: on vLLM 2 launches per layer up to 48 rows (monokernel), about 27 above;
on SGLang about 22 per layer and rank at 6 rows and 20 at 192, which the tier rules with this page's catalogue take
to 10 at tier A (-480 a step = 768 us: 6.6% of the stand-in's bs 1 step; 2.2% of its bs 17-32 step at 192 rows).

## Chains of a decode step

V4.1 chains are read from source, not traced: names are the kernels' own (vLLM kernels without backticks are named
by what they do), counts are per rank. Kinds: H heavy, W whole, E each.

| Chain (kernels in launch order) | Per step | Owning function (file:line) | What each kernel needs of the one before |
|---|---|---|---|
| SGLang attention, 6 rows (12 launches): `_hc_boundary_partial_kernel` -> `_rmsnorm_sinkhorn_kernel` -> `_gemm_afp8wfp8[_packed]_kernel` (wqkv_a) -> `_rmsnorm_fake_quant_fp8_kernel` -> `_gemm_afp8wfp8[_packed]_kernel` (wq_b) -> `apply_rotary_emb_*_kernel` -> `fused_k_norm_rope_flashmla` (side stream) -> `_compact_attention_kernel` -> `_gfx_sparse_decode_reduce_kernel` -> `_batched_gemm_bf16_split_k_partial_kernel` -> `_batched_gemm_split_k_reduce_kernel` -> `_gemm_afp8wfp8[_packed]_kernel` (wo_b). At 192 rows 10: the attention is one launch from 128 rows, wo_a (`_batched_gemm_bf16_fp8_grid_kernel`) from 65 | 40 (the RoPE launch 38; the 8 index sources add compressor and indexer kernels) | `forward_hc_pre_from_prev_fused_boundary` (`S/srt/models/deepseek_v4_platform_stage.py:666`) holds the layer; attention is `MQALayer.forward` (`S/srt/models/deepseek_v4.py:2607`), its front `_forward_prepare_low_ratio_multi_stream` (`:1955`) | H (pending post, collapse, split-K mix partials) / W (row norm; hosts the partials' reduce + Sinkhorn; emits wqkv_a's MXFP8) / H / W (row norm, emits wq_b's MXFP8) / H / E / W (kv row norm, RoPE, store) / H (split-KV) / W (merge, sink, inverse RoPE) / H (split-K) / W (fold, emits wo_b's MXFP8) / H; then the all-reduce |
| SGLang FFN, 6 rows (about 10): `_hc_boundary_partial_kernel` -> `_rmsnorm_sinkhorn_kernel` -> `_router_gemv_split_k_kernel` -> `_router_gate_kernel` -> aiter `fused_moe` (A8W4, 385 experts, top-7): about 6 kernels (inferred from the census at hidden 7168: `opus_moe_sorting_entry` x2, `fused_mx_quant_moe_sort_kernel`, stage 1, a quant-sort or reduction, stage 2). From 72 rows a router GEMM -> `topk_gating_kernel_opt` -> `_fused_append_shared_experts_kernel` replace the GEMV and the gate | 40 | same function, lines 709-737; the MoE is `DeepseekV2MoE.forward_normal` (`S/srt/models/deepseek_v2.py:1300`) | H / W (norm, reduce + Sinkhorn) / H (split-K) / W (fold, sqrtsoftplus, top-6, shared column) / W W W H W H (inferred); then the all-reduce |
| vLLM attention above 48 rows (12-13): `_mhc_fused_post_pre_delayed_rmsnorm_main_kernel` -> `..._reduce_kernel` -> MXFP8 quant (`_kernel`) -> `_block32_tiled_kernel` (wqkv) -> q/kv norm -> quant -> `_block32_*` (wq_b) -> qnorm-RoPE-KV insert -> aiter sparse MLA (-> its reduce when split) -> wo_a bmm -> quant -> `_block32_*` (wo_b) | 40 | `DeepseekV4DecoderLayer.forward` (`V/models/deepseek_v41/amd/model.py:314`); attention `DeepseekV4Attention.forward` (`V/models/deepseek_v41/attention.py:741`; `amd/rocm.py:682` on index sources) | H / W / W / H / W / W / H / W / H (/ W) / H / W / H; the all-reduce is inside wo_b |
| vLLM FFN above 48 rows (14-15): seam main -> reduce -> router GEMM (`torch.mm` or `F.linear`, `V/.../router/gate_linear.py:542-544`) -> top-k -> aiter `fused_moe` (W4A16, 384 experts; 5-6 kernels, inferred) -> shared expert: quant -> `_block32_*` -> clamp-SiLU-mul -> quant -> `_block32_*` (its place among the MoE kernels not read) | 40 | same; MoE `DeepseekV4MoE.forward` (`V/models/deepseek_v4/amd/model.py:791`), shared expert `DeepseekV4MLP.forward` (`:188`) | H / W / H / W / MoE as in SGLang's / W / H / E / W / H; then the all-reduce |
| Stand-in, traced (GLM-5.3-Flash, bs 5-8): `mhc_post_kernel` -> `mhc_pre_gemm_sqrsum_kernel` -> `mhc_pre_big_fuse_rmsnorm_kernel` -> `dynamic_per_group_scaled_quant_kernel` -> `kernel_gemm_xdl_..._b_preshuffle` -> `_fused_clamp_silu_mul_kernel` -> `kernel_gemm_xdl_..._b_preshuffle` -> `Cijk_..` -> `grouped_topk_kernel` -> `_fill_padded_rows_kernel` x2 -> `opus_moe_sorting_entry` x2 -> `dynamic_per_group_scaled_quant_kernel` -> `kernel_moe_gemm` | 42 (6.0% of the step as one launch) | not V4.1's code: aiter's non-delayed seam in 3 launches (`A/aiter/ops/mhc.py:682,803`), a separate shared expert, grouped top-k, padded rows (EP4) | E / H / W (sums the K splits, Sinkhorn, collapse, norm) / then by name: W / H / E / H / H / W / E E / W W / W / H |

## Already fused: do not redo

- SGLang seam in 2 launches: post + collapse + mix partials, then the reduce + Sinkhorn inside the next RMSNorm
  launch, which also emits wqkv_a's MXFP8 (`S/kernels/ops/layernorm/mhc_boundary_hip.py:213-260,435`). It is delayed:
  the collapse uses the previous seam's pre gate, so the norm does not wait for this seam's GEMM. Recipe: yes.
- SGLang: q_norm and wo_a emit the next GEMM's MXFP8 (`S/srt/models/deepseek_common/amd/deepseek_v4_gfx95_dense.py:100-116,226-234`);
  aiter's group32 GEMM folds its K splits by arrival counters (`A/aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py:205-233`,
  on in a6c759b1's configs; the image pins 285579b6, not read); inverse RoPE is inside the attention launch or its
  reduce (`compact_attention_hip.py:345-356`); q RoPE is inside the K store on layers 0-1 only (`deepseek_v4.py:2476-2543`).
- SGLang all-reduce + mHC post in one kernel: TP4 and at most 8 rows (`deepseek_v4_fused_mhc.py:54-56,504-522`), off
  at TP2. vLLM monokernel (`--monokernel`, in the recipe): 2 persistent launches a layer, all-reduces inside, on
  decode-only steps of at most 48 rows (`V/models/deepseek_v41/amd/mono_decode.py:57,615-648`): all of concurrency 1,
  steps of at most 8 requests at 32. It needs the shared expert unfused (`:413`). SGLang has none registered.
- vLLM above 48 rows: seam in 2 launches, norm folded (1 on the critical path up to 128 rows, `amd/mhc.py:16`); quant
  inside the GEMM up to 8 rows, K splits folded by the last arrival (`V/model_executor/kernels/linear/mxfp8/rocm_block32_gemm.py:83-103,941-1009`);
  the sparse MLA writes wo_a's MXFP8 input with the inverse RoPE (`amd/rocm.py:1157-1169`).

## AKLR today

- `deepseek_v4_router` on `select_experts` (SGLang 0.5.23 only, `P/sglang/layers/moe_topk/api.py:30`): 1 launch
  against the baseline's 2 at 5, 110, 320 rows (128 experts: the draft) and 72, 3671, 24455 rows (384 experts)
  (`census` at main bbf6a308, as every count in this section; validate reads 4.3-4.6 us at decode rows, its floor).
  Its workloads cover every decode size SGLang captures up to 64 requests (`S/srt/arg_groups/cuda_graph_hook.py:519-524`),
  at 5 rows a request for the draft and 6 from 12 requests (72 rows) for the target; below that the target call
  carries split-K partials and the route declines it (`api.py:51-52`): SGLang is already at 2 launches there.
- Whole-MoE route on `DeepseekV2MoE.forward_normal`, the function V4.1 takes (`P/sglang/models/deepseek_v2/api.py:55`):
  falls back on every V4.1 call (FP4 experts in 32 x 32 blocks, `swiglu_limit` 10, `fp8_activations`:
  `P/sglang/models/moe_blocks.py:102-106,114-123`). On its own shapes: 3-6 launches against 6-12 at 1-256 rows.
- aiter `fused_moe`: SGLang's call sets `quant_dtype_a` (`S/srt/layers/moe/moe_runner/aiter.py:310`), declined
  (`P/aiter/provider/fused_moe/selector.py:86`); vLLM's fits the contract (inferred) but there is no `model_dim5120`
  schema. Nearest scenario (hidden 7168, 385 experts, top-7): 2 launches against 6 at 7-35 rows.
- aiter `gemm`: wqkv_a, wq_b, wo_b reach the routed `gemm_a8w8_blockscale` with e8m0 scales per 32, declined
  (`P/aiter/provider/gemm/selector.py:21-23,36`). aiter `mhc_*`: the non-delayed seam at hidden 4096 / 7168, no
  `mhc_post` kernel; V4.1 calls them only for 6 standalone posts a step (SGLang), declined. Where `mhc_fused_post_pre`
  serves: 1 launch at 1 row (FlyDSL 7168, up to 4 rows), else 2 at 1-4096 rows; baseline 2 (3 at 4096 rows).
- Off V4.1's path: `per_group_quant_*` (1 launch at 448-16384 rows), `biased_grouped_topk` (1 at 8-16384; the
  `topk_gating` selector takes sigmoid only), `topk_transform_paged` (2 against 1 at 256 rows; nothing calls it),
  vLLM's `fused_moe_router` (consulted up to 32 rows, `V/.../router/gate_linear.py:538`: the monokernel's rows).

## Candidates, ranked

Floor = launches removed x 1.6 us; shares are of the stand-in's step (11.62 ms at bs 1, 29.19 ms at bs 17-32).

| # | Run | Kind | Launches now -> tier A / with waits | Floor saving (share of the step, at which rows) | Technique (row of techniques.md) | Difficulty | Main risk |
|---|---|---|---|---|---|---|---|
| 1 | SGLang MoE: router GEMV -> gate -> aiter `fused_moe` | across a framework function (`DeepseekV2MoE.forward_normal`: AKLR's route is there and falls back) | about 8 -> 3 / 1 up to 60 rows; -> 5 from 72 (AKLR's `deepseek_v2_mxfp4_moe` kernels: 3-4 at 1-18 rows, 5 at 30-256) | -200 a step = 320 us: 2.8% at bs 1; -120 = 192 us: 0.7% at bs 17-32 | prologue (A) for sort and MXFP8 quant; last finisher does it alone (A+) for the gate after the GEMV | high | aiter quantizes inside `fused_moe`: the reference has to reproduce `quant_dtype_a=fp8`; top-k ties; the 6 is inferred |
| 2 | vLLM above 48 rows: an MXFP8 quant launch before each of 5 GEMMs a layer (wqkv, wq_b, wo_b, shared gate_up, shared down) | across a framework function (`_rocm_mxfp8_block32_gemm_quant_impl`, `rocm_block32_gemm.py:949`, holds quant + GEMM) | 10 -> 5 / 5 | -200 = 320 us: 1.1% at bs 17-32 | prologue (A); or epilogue (A) in each producer (quantize-and-emit) | low to medium | the prologue redoes a row's quant in every N tile: vLLM stops its own at 8 rows; bitwise `mxfp8_e4m3_quantize` |
| 3 | MoE experts only: an AKLR `fused_moe` kernel for hidden 5120 | coverage gap (not fusion) | 6 -> 2 (census, hidden 7168) | SGLang -160 = 256 us: 2.2% at bs 1, 0.9% at bs 17-32; vLLM -120 to -160: 0.7-0.9% at bs 17-32 | none: publish the scenario; SGLang also needs `quant_dtype_a` in the contract | medium | contained in 1; the 6 is inferred |
| 4 | vLLM above 48 rows: shared expert quant -> GEMM -> clamp-SiLU-mul -> quant -> GEMM | across a framework function (`DeepseekV4MLP.forward`) | 5 -> 2 / 1 | -120 = 192 us: 0.7% at bs 17-32 (-40 beyond 2) | prologue (A) + epilogue (A) | medium | upstream's own fusion flag switches the monokernel off (`mono_decode.py:413`) |
| 5 | SGLang attention front: `_rmsnorm_sinkhorn_kernel` -> wqkv_a -> `_rmsnorm_fake_quant_fp8_kernel` -> wq_b -> q RoPE | across a framework function (`input_norm_fake_quant`, then `_compute_q_a`, `_compute_q_b`: `deepseek_v4.py:1775,1786`) | 5 -> 2 / 1 | -118 = 189 us: 1.6% at bs 1, 0.65% at bs 17-32 | prologue (A) for each norm + quant, epilogue (A) for the RoPE, role-split grid (A) for the Sinkhorn rows | medium | needs its own MXFP8 GEMMs (1792 x 5120, 16384 x 1280): aiter's is opaque, AKLR's contract has no e8m0 scales; a row norm redone in every N tile; the indexer still reads the bf16 norms on 8 layers |
| 6 | vLLM seam above 128 rows: main -> reduce | across a framework function (aiter `mhc_fused_post_pre_delayed_rmsnorm`, not a routed op) | 2 -> 2 / 1 at A+ (nobody waits) | -80 = 128 us: 0.4% at bs 17-32 | last finisher does it alone (A+) | high | a 5120-wide norm per row on one CU at 192 rows: AKLR's `k_fused` gives up above 4 rows |
| 7 | SGLang split kernels and their reduces: attention below 128 rows (`_compact_attention_kernel` -> `_gfx_sparse_decode_reduce_kernel`), wo_a up to 64 rows (`..._split_k_partial_kernel` -> `..._split_k_reduce_kernel`) | across a framework function (`compact_attention_hip`, `compact_attention_hip.py:364`; `batched_gemm_bf16_fp8_grid`, `gfx95_batched_gemm_bf16_fp8_grid.py:360`) | 2 -> 2 / 1 at A+, each | -80 = 128 us: 1.1% at bs 1; nothing at 192 rows | last finisher (A+); wo_a's MXFP8 emit as the finisher's epilogue | high (attention), medium (wo_a) | a gluon kernel on packed V41 / V41_FP4 pages to rewrite; both sum their parts in a fixed order |

No candidate is inside an AKLR op: AKLR's one V4.1 kernel (the router: SGLang from 72 rows and the draft) is a single
launch. Only 1 and 3 pass 2% of the stand-in's step, at bs 1; nothing on vLLM does: concurrency 1 is the monokernel's.
Not ranked: all-reduce + next boundary launch (80 a step, SGLang) is tier C; a higher vLLM overlap limit removes none.

## Open questions

- (Done: Measured on the served recipe, 2026-12-01.) Before any candidate: trace V4.1 on both frameworks at concurrency 1 and 32 with AKLR on (`AKLR_TRACE=all`), run
  `chains --catalogue` with this page's catalogue, and `served`. The kernel names here have not been seen in a trace.
- 1, 3: what aiter's `fused_moe` launches at hidden 5120, 385 or 384 experts, intermediate 1152 per rank (its tuned
  `dsv41_fp8fp4` table has 16- and 48-expert rows only); whether fp8 activations at every row count fit a contract.
- 5: the aiter in SGLang's image: without the in-launch fold, wqkv_a, wq_b, wo_b each add a reduce launch. 7: the
  split count is `min(8, slots / 64, CUs / (rows x 2))` (`compact_attention_hip.py:403-407`); 256 CUs assumed.
- 2: the row count from which a quant prologue loses to the separate launch (`opcheck`, 54-192 rows); the share of
  vLLM's steps above 48 rows at concurrency 32. The DSpark draft (3 layers, 5 rows a request) is not mapped.
