# The segment ledger: what a plugin-level op is worth, on every model line

A route of the SGLang or vLLM plugin replaces a stretch of a framework function with one AKLR op. That stretch lies
inside one **segment** or across a **seam** (SKILL.md, the first paragraph, defines both; a decode layer is mostly
two of each), so the whole question of "where to fuse" is a table with a few rows per model and batch size. `python3 -m fuse_kernel segments` and `seams` print it from a rank's trace.

All numbers: MI355X, decode (verify) steps of one rank, the tracer's cost per kernel removed. Measured 2026-11-30 to
2026-12-01 on AKLR main bbf6a308 unless a line says otherwise.

## Reading a ledger

```
by kind of segment (...):
  kind        share  x/step  kernels -> fused  worth         run by: plugin / provider / framework known to a plugin op / to a provider op only / other
  attention   55.5%    78.0     14.0 ->  7.1  16.1-20.1%  11% / 0% / 23% / 49% / 17%
  moe         15.1%    75.0      4.0 ->  3.0   2.3- 3.3%  100% / 0% / 0% / 0% / 0%
```

- **share**: of the step's kernel time (collectives are the rest). **x/step**: segments of this kind a step.
- **kernels -> fused**: launches a segment takes today, and what is left when every light kernel rides with a heavy
  one (a prologue, a heavy kernel, an element-wise tail: `chains.partition` with the model's catalogue). The second
  number is how deep the segment's chain of dependent heavy stages is: no fusion without waits goes below it.
- **worth**: the share of the step a fused op returns with the heavy kernels left as they are, from the removed
  launches at the launch cost alone (1.6 us) to everything the riding kernels take today. A third source is not in
  this column: a heavy kernel that runs far above its own floor (below).
- **run by**: the segment's time by who launches it. `plugin`: kernels of an AKLR op of the framework plugin.
  `provider`: kernels of an AKLR op behind aiter's interface. `framework known to a plugin op`: framework or aiter
  kernels that some plugin op lists as its baseline, so an op exists for this kind of stretch and is not serving
  here. `framework kernels only a provider op knows`: the same for a provider op only. `other`: kernels no AKLR op
  knows. With `--served <the run's AKLR lines>` a kernel counts as an op's only
  if that op served in the run.
- Labels come from the catalogue's `"segments"` table ({label: pattern on kernel family names}), or from guesses
  by name without one. A step with no collective inside a layer (TP1, or a whole-layer kernel that holds its own
  all-reduce) is one segment a layer.

## The ledger of the daily e2e models (AKLR on, the daily recipe, 8K in / 1K out)

| Model, framework | Requests (rows) | Step ms | Kernels | Attention: share, launches -> fused, worth | MoE: share, launches -> fused, worth, run by | Collectives |
|---|---|---|---|---|---|---|
| GLM-5.2 FP8, SGLang | 1 | 7.13 | 1582 | 59%, 14.0 -> 7.1, 12-24% | 16%, 4 -> 3, 2-4%, AKLR op | 23% |
| | 16 | 12.61 | 1885 | 40%, 14.9 -> 7.1, 8-16% | 48%, 7 -> 4, 3-6%, AKLR op | 11% |
| | 48 | 20.10 | 1981 | 36%, 15.2 -> 7.1, 5-11% | 54%, 8 -> 3, 3-6%, framework (no AKLR kernel wins at 48 rows) | 8% |
| the same with `block_fp8_linear` | 1 | 5.41 | 1240 | 50%, 9.7 -> 7.1, 6-12% | 22%, 4 -> 3, 2-5%, AKLR op | 26% |
| GLM-5.2 MXFP4, SGLang | 1 | 5.91 | 1198 | 57%, 9.2 -> 6.5, 6-11% | 18%, 4 -> 3, 2-4%, AKLR op | 23% |
| | 16 | 8.91 | 1279 | 44%, 10.1 -> 6.5, 5-10% | 39%, 4 -> 3, 1-3%, AKLR op | 14% |
| | 48 | 14.19 | 1429 | 46%, 10.2 -> 6.5, 3-7% | 41%, 6 -> 5, 1-2%, AKLR op | 10% |
| DeepSeek-V4.1, SGLang | 1 (6) | 6.28 | 1033 | 52%, 14.5 -> 7.7, 7-17% | 38%, 8 -> 5, 3-7%, framework | 7% |
| | 32 (192) | 19.44 | 1041 | 29%, 13.7 -> 7.7, 2-5% | 50%, 9.3 -> 5.2, 1-4%, framework | 20% |
| DeepSeek-V4.1, vLLM (step times under the profiler: upper bounds) | 1 (6) | 5.30 | 291 | a whole-layer kernel, 80% of the step | | 1% |
| | 32 (192) | 24.54 | 1592 | 25%, 16.4 -> 6.0, 3-9% | 52%, 15 -> 5.9, 3-8%, framework | 19% |
| Kimi-K3, SGLang | 1 (8) | 17.90 | 2232 | 52%, 13.3 -> 6.7, 7-15% | 35%, 4 -> 4, 0%, AKLR op | 11% |
| | 16 (128) | 40.90 | 2544 | 38%, 13.5 -> 6.4, 3-9% | 47%, 7.1 -> 4.1, 1-4%, AKLR op | 12% |
| | 48 (384) | 78.08 | 3003 | 37%, 13.5 -> 6.6, 2-7% | 45%, 12 -> 5, 1-5%, framework and provider | 15% |
| Kimi-K3, vLLM (AKLR off) | 1 (5) | not from this trace | 2546 | 30% of the kernels' work, 11.2 -> 3.1 | 46% of the kernels' work, 10.0 -> 4.5, the framework | the profiler paces this trace ([pace](#first-is-the-trace-a-picture-of-serving)) |

Step times are traced times less 1.0 us of tracer a kernel, which matches the client's median inter-token time on
GLM-5.2 FP8 at 1-16 requests within 0-8% (7.13 against 7.12 ms at one request).

What it says, the same on every line:

- **The MoE segment is nearly done where an AKLR plugin op serves it** (GLM-5.2 both checkpoints, Kimi-K3 on SGLang):
  4-7 launches where the depth of its heavy stages is 3-5, worth 0-6%, and the heavy stages are bandwidth-bound
  (below). DeepSeek-V4.1 has no plugin op for it and SGLang's own chain is within 3 launches of the depth.
- **The attention segment has no op that covers it on any model**: 9-16 launches of framework, aiter and provider
  kernels where 6-8 would do, 25-59% of the step. Pieces of it are AKLR ops (the q/kv prologue, sparse attention, the
  indexer's prepare, KDA's verify). Every plugin-level fusion that has paid end to end is a piece of this segment.
- **Worth falls with the batch**: the same launches are 6-24% of a step at one request and 2-11% at 32-48 (the
  table's attention column).

The other model lines, framework kernels only (AgentX recipes, 2026-11-18, AKLR off; `python3 -m fuse_kernel
segments` on their traces): attention 8-18 launches -> 3-7, worth 8-14% (GLM-5.2 FP8), 7-14% (MiniMax-M3.1 on
SGLang, 1-16 requests), 10-17% (Qwen3.5 at 1-8 requests), 5-9% (GLM-5.3-Flash), 2-7% (Muse Spark at TP4),
0.3-0.5% (MiniMax-M3.1 on vLLM: 4 launches already); MoE 5-17 launches -> 2-6, worth 8-13% (Qwen3.5 MXFP4 at TP2),
7-12% (GLM-5.3-Flash), 5-7% (GLM-5.2 MXFP4 at TP4), under 2% (MiniMax). GLM-5.3 and Muse Spark at TP8 and up to 4
requests run a whole-layer kernel (one launch a layer, 90-130 us).

## The seams

A segment view cuts a step at its collectives and so shows none of them. `python3 -m fuse_kernel seams` lists what
sits on both sides of each collective. On SGLang, AKLR on, the daily recipe:

| Model | Requests (rows) | Collectives a step | Each | Share of the step | Before it | After it |
|---|---|---|---|---|---|---|
| GLM-5.2 FP8, TP8 | 1 | 158 | 10.3 us after the attention, 6.9 after the MoE (aiter's all-reduce + norm, one stage) | 27% | a quantizer + the o_proj GEMM; the MoE's `_combine` | the MoE's `_prepare`; a quantizer + the qkv_a GEMM |
| | 8 / 16 / 48 | 158 | 9-11 us; from 16 rows two kernels (store 7-9, load + norm 2.3) | 19% / 12% / 8% | the same | the same |
| GLM-5.2 MXFP4, TP8 | 1 / 16 / 48 | 158 | 6.6-7.3 us | 27% / 15% / 10% | o_proj; the MoE's down stage | the MoE's router; the attention prologue |
| Kimi-K3, TP8 + DCP8 | 1 (8) | 215 | 4.9-6.4 us; the DCP exchange 18 us, 24 a step | 11% | the MoE's down stage; a gated norm + o_proj | RMSNorm + quant, the up-projection GEMM, a 3-way add; the residual mix |
| | 8 / 16 / 48 | 215 | 11-14 / 14-22 / 32-51 us; the exchange 34 / 53 / 128 us | 12% / 13% / 16% | the same | the same; the up-projection takes 11 / 18 / 33 us |
| DeepSeek-V4.1, TP2 | 1 (6) | 87 | 3.4-3.7 us | 7% | the expert down stage; wo_b | the boundary kernel 5.9 us and the norm + Sinkhorn kernel 3.8 us (15% of the step) |
| | 32 (192) | 86 | 39 us | 21% | the same | the same two, 9.7 and 5.0 us |

- A seam is the collective, the last kernel before it and the one to three light kernels after it: 3-5 launches
  where the NVIDIA paths run one or two ([reference_paths.md](reference_paths.md)).
- The collective's time is mostly the wait for the slowest rank and stays; what a folded seam returns is its
  launch, the light kernels' launches and their passes over the same rows: 2-3 launches at each of 150-215 seams
  a step, 5-15% of the step at one request by the launches alone.
- Two seams have been built in AKLR, neither on a daily SGLang route. Kimi-K3's latent-MoE tail on vLLM
  (`kimi_k3_latent_moe_tail`, PR #302: two RCCL all-reduces, a norm and an addmm, 39-64 us a layer, as one FlyDSL
  launch over peer memory, 10-55 us) is served at 6-14 rows only: in a served step with eight ranks stepping
  together "the waits of the kernel's hand-offs outweigh the launches it saves" elsewhere. Its PR reported +3.9% throughput at 4 requests; at the
  daily recipe's 5 rows a request those are 20 rows, where serving it back to vLLM's own kernels made the step
  21.53 -> 21.02 ms (2026-11-25; it won only at 10 rows, 17.39 -> 18.04 without it), hence the 6-14 rows. GLM-5.3's whole-layer monokernel on SGLang (PR #355, both collectives inside, 1-8 rows): median time
  per token 3.21 -> 1.52 ms at one request and 3.89 -> 2.16 ms at two, against SGLang's own forward.
- The seam on SGLang is leaner than on vLLM (one or two aiter kernels of 7-11 us on GLM against 39-64 us of four
  ops), so a route-level fold there has less to take: the light kernels beside the collective, not the collective.

## Three sources of return, and what each has returned

A plugin-level op on a segment returns from three places. The ledger prices the first two; the third needs the
kernel's shapes.

1. **Launches removed**: 1.6 us each in a graph replay.
2. **The riding kernels' own work**: a quantizer, a norm, a cast, a copy that becomes part of a heavy kernel's
   pass costs less than its own kernel did (often nothing: 2-2.5 us each at one request).
3. **A heavy kernel above its floor**: a fused op rewrites the heavy kernel too. Its floor is the bytes it must
   read over 6.2 TB/s (what a pure-DMA read reaches on MI355X: buffer_load straight into LDS, no math, 256
   workgroups each streaming its own 2 MB from HBM, about 24 GB/s a CU, within 3% over the wave and stage counts;
   the book's formula rate, 6.59, no kernel was seen to read at; GEMMs streaming bf16 weights top out at 5.5-6.1)
   plus one launch, 1.6 us, timed by a replay; in a served trace
   the launch hides under the stream and `gaps` takes the bytes' time alone, at least 1.6 us (gaps.py, floor_us: 86
   MB, 15.5 us here, 13.9 in `gaps`). A kernel within 1.3x of that is done; one at
   2x or more is worth more than every launch around it. Two more floors bind kernels that write or run a chain:
   the bytes written (Kimi-K3's KDA spec decode on vLLM writes a 768 KB state a token: 75 MB at 80 rows, 11 us),
   and a serial chain in each workgroup (the same kernel built without its writes: 7.4 us at every count from 5
   to 40 rows, where the read floor is under 6). A build without the writes tells which one binds. A kernel
   whose rows share their operands (MLA decode: 1,024 query rows a request on each key) is bound by its matrix
   work: Kimi-K3's SGLang MLA decode read 8.6x its bytes floor and 5.4x its compute floor at 8 requests. A GEMM at
   64-384 rows also re-reads its activations from L2 in every workgroup and, split along K, writes and reads its
   partial sums: Kimi-K3's KDA in-projection (90 MB, read floor 15.5 us with the launch) had a split-K kernel's
   main loop alone at 21.3 us cold at 128 rows. Price a GEMM against that sum, not the weights alone.

| Op (model, framework) | What it replaced | Sources | Priced from the trace, before | Measured after |
|---|---|---|---|---|
| `block_fp8_linear` (GLM-5.2 FP8, SGLang) | quantizer + block-scale GEMM, 261 pairs a step | 1, 2 and 3 (aiter's GEMM takes 4-25 us at 1-2 rows; floor 2-4 us) | launches 10% of the step at 1 request, 6% at 16, 3% at 48; with the riding kernels 14%, 8%, 4% | step -28%, -7%, -6%; median inter-token time -20%, -11%, -5.5% (same build, op off and on; throughput +13.7%, +8.7%, +3.9% with profiler windows in both arms) |
| `kimi_k3_sgl_kda_verify` (Kimi-K3, SGLang; PR #372) | mask compare + conv update + delta-rule verify, 69 a step | 3 (the delta-rule kernel: 21.4 us for a few hundred kB of state) | launches 1.5%, riding 1.9%; the heavy kernel at 8 us instead of 21: 6% of the cycle | median ITL -8.1% at 1 request |
| `kimi_k3_mla_verify_q` (Kimi-K3, SGLang; PR #373) | 8 torch kernels that cat, cast and tile the query, 24 a step | 1 and 2 | launches 1.5%, riding 1.9% of the cycle | step -2.7 to -3.8%; median ITL -4.0% at 1 request |
| latent MoE front GEMM split along K (Kimi-K3, SGLang; PR #378) | one bf16 GEMM, 86 MB, 21.1 us at 16 rows | 3 (floor 14.8 us) | 6.3 us x 46 a step | 6.9 us x 46: 2.9% of the step |
| `dsa_indexer_writer_prepare` (GLM-5.3 FP8, SGLang; PR #227) | 6 launches of the indexer's prepare, 21 layers | 1, 2 and 3 | 30 us x 21: 3.6% of the step | verify GPU time -4.4 to -4.9%; throughput +0.7 to +2.0% |
| `hc_mix` (Qwen3.8-Flash-Next, SGLang, TP1; PR #398) | the hyper-connection mix, 105 calls a step at 40 us | 3 (a few MB of weights) | 36% of the step at 1 request, 13-20% at 5-16, times 1 - 1/2.3 | throughput +7.0% at 16 requests |
| `mla_vc_o_proj` (GLM-5.2 MXFP4, SGLang; local branch) | aiter's fp8 value absorb and sglang's bf16 o_proj GEMM, 78 a step | the light kernel's whole time (it runs behind the GEMM's weight stream) | the absorb alone 4.6 us x 78: 5.6% of the step at 1 request | 5.1 / 4.7 / 4.6 / 4.4 us a call at 1 / 2 / 4 / 8 tokens |
| `mla_qkv_a_norm_q_b` (GLM-5.2 MXFP4, SGLang; local branch) | AKLR's qkv_a + norms (2 launches) and sglang's bf16 q_b GEMM, 78 a step | 3 (the q_b GEMM: 5.1 us for 8.4 MB) and work behind a wait; the launches themselves return nothing (two stage boundaries) | 2 launches x 78: 3.9% of the step at 1 request | 3.0 / 2.6 / 1.5 / 0.35 us a call at 1 / 2 / 4 / 8 tokens; median ITL -3.4%, -2.5%, -1.9%, +0.2% at 1, 2, 4, 8 requests |
| `deepseek_v4_hc_boundary` FlyDSL kernels (DeepSeek-V4.1 Flash TP4, SGLang) | AKLR's Triton mHC boundary, 79 a step, at 7-9 us where its bytes take about 2 | 3 | 2.5-2.8 us x 79: 2-2.5% of the step at 8 and 16 requests | median ITL -10.9 to -11.7% and -4.4 to -6.4% at 8 and 16 requests (25-128 rows); -11.8 to -15.0% and -11.6 to -13.7% at 1 and 2 (1-24 rows) |
| `fused_moe` work-list kernel (DeepSeek-V4.1 Flash TP4, SGLang) | aiter's MoE at 30-128 rows, 40 a step; timed on served routing (shared expert in every row, skewed) | 3 | not priced from the trace (the first schema, timed on the contract's routing, made 48 rows 8% slower) | median ITL -5.0 to -10.9% at 8 requests, -2.6 to -4.4% at 16, together with the draft model's MoE |
| `deepseek_v4_sparse_decode` (DeepSeek-V4.1 Flash TP4, SGLang) | sglang's 8-split fp32 sparse attention and its reduce, 38 a step | 1 and 3 (each request's keys read once) | 1.3-1.5x on 6-8% of the step | median ITL -13.4 to -16.2% at 2 requests, -14.9 to -16.6% at 8 |
| the DeepSeek-V4.1 Flash TP4 bundle (SGLang, 2026-12-03/04) | six fused ops, the MoE kernel, the mHC boundary and the sparse decode above, together | 1, 2 and 3 | - | median ITL -16.7 / -18.3 / -15.9 / -8.1% at 1 / 2 / 8 / 16 requests (same node, AKLR on in both arms, the ops' measured files laid over in one) |
| `dsa_sparse_mla_decode` on a wide pool + `deepseek_v2_mxfp4_moe` in one launch (GLM-5.2 MXFP4, SGLang) | sglang's Triton split + reduce (the op declined a 2.18 GB pool); the MoE's four launches at 1-3 rows | 1 and 3 | about 13% of the step at 1 request | median ITL -3.5% at 1 request, -3.7% at 8 |
| `qsa_sparse_decode` (Qwen3.8-Flash-Next TP1, SGLang) | sglang's compact-to-bf16 copy and a one-program-a-row scan over 2048 keys, 15 a step at 70 us | 3 (8x above its floor) | about 8% of the step at 1 request, 9% at 8 | median ITL -8.4% at 1 request, -10.7% at 8 |
| `kimi_k3_shared_mlp` (Kimi-K3.1, vLLM, total8 stack; built by a fresh agent from this skill) | the shared experts' gate_up, SiTU and down, 92 a step, 3 launches to 2 | 1, 2 and 3 (gate_up 1.3-2.5x its floor) | 2.5-2.9% of the step from a trace of an earlier build that showed them serial | throughput +0.2% (geomean of 5 levels), decode step unchanged: they run on a second stream beside the routed experts |
| `kimi_k3_kda_core` (Kimi-K3, vLLM 0.34 + aiter, the #499 stack; built by a fresh agent from this skill) | f_b's GEMM and aiter's fused conv, recurrence and gated norm of the KDA spec decode, 69 a step, 2-3 launches to 1 | 1 and 3 (the recurrence: a serial chain below 40 rows, the state writes at 80) | 2.2% and 1.6% at 8 and 16 requests from the trace (the building agent's price on the trace's step; `stretch`'s line read 1.4-1.5%, a blind agent's adjusted price on the served step 1.45-2.3% at 8: SKILL.md step 6); 5 / 3 / 1.8 / 1% at 1 / 2 / 8 / 16 from the kernel's replay | throughput +4.4 / +2.5 / +1.1 / +1.2% against two base arms before and after it (same node), median ITL -4.7 / -2.2 / -1.9 / -1.5% |
| `kimi_k3_latent_up_proj` (Kimi-K3, vLLM 0.34, main 0deb2054d; a fresh agent from this skill) | the latent tail's norm (aiter) and the rank's 896-column up-projection addmm (hipBLASLt, in place) between its two all-reduces, 92 a step, 2 launches to 1, at the 15-160 rows the tail op does not take | 1 and 3 (the addmm 3-4x its floor) | 2.4-2.6% of the decode cycle at 8 / 16 requests; 2.0 / 1.6% in the before-and-after trace | 0.18 ms a decode step at 16 requests (2 us a call; mean ITL and TPOT -0.35% against two base arms 0.04-0.06% apart, median ITL -0.24%); 0.16-0.40 ms at 8, where the base arms were 0.7-0.9% apart; throughput +0.2% |
| `mla_decode_fwd_cprr` in its `split` mode (Kimi-K3, SGLang, query length 8, 128 heads; a fresh agent from this skill) | the op's part kernel and its combine (32 MB read back), 24 a step, 2 launches to 1 | 1 and 3 | 3.4% of the decode step for the whole stretch; 0.8 / 0.9% for what the kernel removes | median ITL -0.85 / -1.1% at 8 / 16 requests against two base arms 0.5-0.65% apart; served at 5 of 9 batches (dispatch by stored speedups measured at another context length) |
| `kimi_k3_kda_in_proj` (Kimi-K3, SGLang, #489 monokernel on; built by a fresh agent from this skill) | n6144 GEMM, [f_a\|b] and f_b (two on hipBLASLt) of the KDA in-projection, 69 a step, 3-4 launches to 2 | 1, 2 and 3 | 2.7% and 2.8-3.3% of the decode step at 8 and 16 requests (`stretch`); 2.3 / 2.6% in the before-and-after trace | median ITL -1.2 / -2.0% against two base arms 0.1% apart; throughput inside the 6.6 / 3.2% the base arms differ by (acceptance length) |
| `kimi_k3_sgl_kda_verify_gated` with `kimi_k3_kda_in_proj_fa` (Kimi-K3, SGLang 0.5.23, a K3 branch's stack 584e3f57e; built by a fresh agent from this skill) | f_b's GEMM (the in-projection op's second launch), the convolution and delta-rule verify, and the gated o_norm, 69 a step, 3 launches to 1 | 1, 2 and 3 (the verify kernel 15.3 / 18.3 us cold to 11.0 / 11.6) | 1.0-1.25% of the decode step at 8 / 16 requests (1.3-1.45% priced at Kimi-K3.1's built kernel of the same stretch; 1.1-3.3% from the floors) | median ITL -1.6 to -2.6% at 8 requests against three base arms of the night on the node (0.5% apart), within their 1% spread at 16; throughput +0.8 to +1.1% and +0.1 to +1.3%; the route installed, no fallback in the log |

Reading it:
- The two launch-count sources alone under-price every op that also rewrote a heavy kernel, by 1.4-5x. Price the
  heavy kernels of a segment against their floors before ranking it. Not where the rewrite barely beat the kernel it
  replaced: Kimi-K3's latent up-projection on vLLM, 1.2 us under its addmm traced, returned its launch's worth.
- A trace's price held where the rewritten kernel was far above its floor and its saving was the bytes not read
  (Qwen3.8's sparse decode: 8-9% priced, 8.4-10.7% measured); it overshot about 4x where the saving was launches
  and a kernel near its floor (GLM-5.2's pair: 13% priced, 3.5% measured). Read which kind a price is before
  halving it or not.
- Where only sources 1 and 2 apply, the return is the riding kernels' whole time, 1.2-2.5x the launch count.
- No entry is a whole segment. A piece under 2% rides along with the op that owns its stretch; it is not a PR.

### Floors of the heavy kernels that fill the ledger

| Kernel (model) | Reads | Floor | Measured | Verdict |
|---|---|---|---|---|
| MoE expert stages, MXFP4 (GLM-5.2; DeepSeek-V4.1 at 6 rows: 42 expert visits x 2.95 MB + 1.47 MB) | the experts hit | 19 + 9.5 us | 19.5 + 10.0 us | at the floor (90-97%): fusing the MoE returns its light kernels only |
| Kimi-K3 KDA in-projection (`hgemm_bf16`, 6144 x 7168 bf16) | 88 MB | 15 us | 14.7 us traced (one request, 8 rows) | at the floor there; at 128 rows 28.0 us cold (SKILL step 8), and on SGLang's fp4 checkpoint three GEMMs: `kimi_k3_kda_in_proj` took them |
| Kimi-K3 latent MoE front (6016 x 7168 bf16) at 16 rows | 86 MB | 14.8 us | 21.1 us | 1.4x: taken by PR #378 |
| the same front at 64 and 128 rows (SGLang, inside the Triton `kimi_k3_latent_moe`) | 86 MB | 15 us | 26-27, 35-36 us | 1.8-2.4x: open, but only as a FlyDSL rewrite of the whole op |
| Kimi-K3 delta-rule verify at 8 rows | under 1 MB of state | 2-3 us | 21.4 us | 8x: taken by PR #372 |
| GLM-5.2 FP8 block-scale GEMMs at 1-2 rows (aiter) | 4-16 MB | 2-4 us | 4-25 us | 2-6x: taken by `block_fp8_linear` |
| GLM-5.2 MXFP4 o_proj (`_gemm_a16_w16_kernel`, 6144 x 2048 bf16) at 1 row | 25 MB | 5.5 us | 5.6 us | at the floor |
| DeepSeek-V4.1 on vLLM above 48 rows: router GEMM by hipBLASLt (384 x 5120 bf16) | 4 MB | 2-3 us | 19 us | not priced: it overlaps the shared expert on a second stream |

### The tracked recipes against that reading (2026-12-02, AKLR on where a trace exists)

Every heavy kernel of the recipes the daily e2e and the weekly AgentX run track (GLM-5.2 MXFP4 and FP8 on SGLang,
DeepSeek-V4.1 on both, Muse Spark on vLLM, Qwen3.8-Flash-Next on SGLang, Kimi-K3 on both), read for the distance
to its floor and for who has it:

| Recipe | Kernels 2x or more above their floor | Share of the step | Whose |
|---|---|---|---|
| GLM-5.2 MXFP4, SGLang, 1 request | sparse attention (`_sparse_mla_split_k` + reduce, 8.1 us for 1.2 MB) | 6.8% of the kernels' time by AKLR's FP8 kernel's 4.4 us | PR #430 (the pool cap) |
| | the indexer's top-k scatter (`k_scatter`, 7.4 us, 19 a step) | under 2% | none: under the line |
| GLM-5.2 MXFP4, 8 requests | none: the experts (24 us a layer in AKLR's op) are at the floor of the 57 experts hit | | |
| GLM-5.2 FP8 | the block-scale GEMMs at 1-2 rows | measured: median time per token -20% / -11% / -5.5% | `block_fp8_linear`, built, no PR by the owner's call |
| DeepSeek-V4.1, SGLang | the boundary and norm kernels (launch-bound, 15% of the step at one request) | | PR #88; the monokernel of #432 |
| DeepSeek-V4.1, vLLM | none at one request (the monokernel); the MXFP8 quantizers at 192 rows | 0-1%, examined | none |
| Qwen3.8-Flash-Next | the hyper-connection mix (29 us x 100), the GDN verify chain, the MoE front | 18% + | PRs #398, #399, #401, #413 |
| Muse Spark, vLLM | the layer | | the whole-layer op of #221 |
| Kimi-K3 | the KDA verify, the MLA query, the MoE front GEMM | | PRs #372, #373, #378, #239 |

Read on 2026-12-02 no heavy kernel 2x above its floor was left without an op or a PR on these recipes, and what a
route could still take there was launches alone (a seam: one to three a collective, 1.7-3% of a step). Later
rows superseded it at other row counts: Kimi-K3's latent MoE front at 64-128 rows (1.8-2.4x), its vLLM tail addmm
(3-4x) and its fp4 KDA in-projection (the tables above). The launches
themselves are 25-35% of a step at one request (1,100-2,500 kernels at 1.6 us): only a kernel that runs a whole
stretch takes them in bulk, which is what the whole-layer kernels return. MiniMax-M3.1 and Qwen3.5 have heavy
kernels with no AKLR route at all and are in neither tracked run.

## Whole-layer kernels

One launch a layer with the all-reduce inside is tier C ([method.md](method.md)). Where they serve, a layer takes:

| Path | us a layer at one request |
|---|---|
| GLM-5.2 MXFP4, SGLang, 15 launches a layer | 54 |
| GLM-5.2 FP8, SGLang, 20 launches a layer; 16 with `block_fp8_linear` | 69; 49 |
| DeepSeek-V4.1, SGLang, 24 launches a layer (6 rows) | 108 |
| DeepSeek-V4.1, vLLM, whole-layer kernel (6 rows) | 116 |
| GLM-5.3 at TP8, SGLang, whole-layer kernel (verify rows) | 99 |
| Muse Spark at TP8, SGLang, whole-layer kernel | 127 |
| Kimi-K3, SGLang, 24 launches a layer (8 rows) | 163 |
| GLM-5.3 at TP8, SGLang, AKLR's monokernel (PR #355, validate's clock, 1 row) | 48.7 |

Side by side on one model, one build and one node (GLM-5.2 FP8, the daily recipe at TP8, AKLR main c113bd13
with `block_fp8_linear`, no profiler windows, 2026-12-01; median inter-token time in ms, and tokens a second):

| Requests | AKLR off | AKLR's routes (as served) | routes + `block_fp8_linear` | AKLR's whole-layer monokernel |
|---|---|---|---|---|
| 1 | 9.30 (104) | 7.12 (135) | 5.69 (167) | **4.00 (233)** |
| 2 | 11.88 (160) | 9.59 (197) | 6.49 (284) | **4.47 (397)** |
| 8 | 13.68 (501) | 10.74 (622) | 9.22 (706) | **7.74 (814)** |
| 16 | - | 13.12 (923) | **11.85 (997)** | 13.18 (921): past its 8 rows, the routes run |

- At the rows it serves, the whole-layer kernel beats the route-fused chain: 44%, 53% and 28% less time per token
  than the routes, 30%, 31% and 16% less than the routes with the one plugin-level op this skill built. A chain
  fused to its depth does not reach it: the collectives, the launches between dependent stages and the passes over
  the same rows are all inside its one launch a layer.
- Past its rows nothing is lost (the routes serve), and there the plugin-level op is the fastest: the two are
  complements, not rivals. A whole-layer kernel is first where one can be had (1-8 rows here); plugin-level ops
  are for the rows it does not serve and the models that have none.
- GLM-5.3's monokernel serves the GLM-5.2 FP8 checkpoint as it is (same architecture and config); the four arms'
  greedy probes are identical. SGLang's own sgl-amd-mono refuses this recipe (`kv_cache_dtype 'fp8_e4m3'`).
- The MXFP4 checkpoint of the same model (MXFP4 experts, every other matrix bf16) had no AKLR monokernel: the
  spec took block FP8 alone. Sized before building one, with sgl-amd-mono's glm53 at its head (587b24f, which
  serves this checkpoint: the experts on the FP4 MFMA against MXFP8 rows, the bf16 matrices copied to block FP8
  at build, 2.7 GiB a rank) on the daily recipe, one node and container (the image's own AITER), no profiler
  windows, 2026-12-02, median inter-token time in ms and tokens a second:

  | Requests | AKLR's routes (as main serves them) | sgl-amd-mono's whole-layer monokernel |
  |---|---|---|
  | 1 | 6.40 (149) | **3.70 (250)** |
  | 2 | 6.68 (275) | **3.73 (465)** |
  | 8 | 8.30 (757) | **7.20 (855)** |

  42%, 44% and 13% less time per token: what the FP8 checkpoint showed, on a step that has fewer kernels to
  begin with (15 launches a layer against 20). Its numerics are not SGLang's on this checkpoint (FP8 copies of
  bf16 weights; MXFP8 where SGLang quantizes the experts' inputs to MXFP4): a figure for what a launch returns,
  not yet a kernel to ship. Upstream's head read every SGLang name it needs in 0.5.23 but one keyword of
  `register`; it ran with its two GLM specs registered 0.5.23's way.
- Built on AKLR's own launch then, as a first variant that is not one to ship (the experts' stages on the FP4
  MFMA with MXFP4 inputs, as SGLang quantizes them; the bf16 matrices copied to block FP8 by the spec, which a
  spec may not do: the copy is lossy), same recipe, another node, both arms on it:
  6.42 -> 3.86, 6.68 -> 4.28, 7.39 -> 5.04 and 8.31 -> 6.88 ms at 1 / 2 / 4 / 8 requests (40%, 36%, 32% and 17%
  less; 242, 417, 665 and 914 tokens a second). The sizing run's figures held within 5% at one request, and at
  8 requests the launch that serves all 8 rows does better than the one sized
  ([how](whole_layer.md#a-second-checkpoint-format-on-a-launch-aklr-has)).
- The kernel to ship reads the checkpoint's bf16 linears as they are (twice the bytes in the attention, no
  copies), every decoder layer a launch: 6.40 -> 4.42, 6.65 -> 4.87, 7.37 -> 5.59 and 8.28 -> 7.50 ms at
  1 / 2 / 4 / 8 requests (31%, 27%, 24% and 9% less; 214, 372, 610 and 853 tokens a second). What a sizing run
  with copies overstates is the cost of the format it converted away: here a quarter of the gain at one
  request.
- Which container a recipe's arms run in is the recipe's `aiter` key (`image` when absent; `stack` for
  Kimi-K3 alone): in the stack's AITER this same monokernel refused to start (SGLang's fused DSA indexer was
  off there) and the routes read 6.51 ms, neither of them the daily recipe's.
- These client times also calibrate the traces: the tracer adds about 1.0 us a kernel on the SGLang image, not
  the 2.3 us between its floor and an empty launch. A light kernel costs about 2.9 us in a served graph (3.6 us
  on average over the 1,400 kernels under 6 us of a GLM-5.2 step), not the 1.6 us of an empty one: the lower end
  of every "worth" on this page prices a launch at 1.6 us and is a floor, the upper end is nearer what serving
  returns.
- What a whole-layer kernel takes, by a step's make-up (kernels of 6 us and more / light kernels / collectives):
  GLM-5.2 FP8 at one request is 8% / 70% / 22% and the monokernel took 44% off the step, about half of the last
  two; Kimi-K3 on SGLang is 62% / 28% / 10% at one request (8 rows), 72% / 16% / 12% at eight, 79% / 6% / 15% at
  48, so the same kind of kernel is worth about 18% of its step at 1-2 requests and 11-13% at 8-16, if it covers
  every layer kind and those rows (SGLang's own Kimi kernel, which covers the KDA layers at one request, measured
  17% and 7%).

## First: is the trace a picture of serving?

Everything above prices a step that is as long as its kernels: a graph replay hands the step to the GPU and the
host is out of the way. `python3 -m fuse_kernel pace <one trace per rank>` checks that the trace shows such a step:
per rank, the share of the step with a kernel at work, inside collectives, and with no kernel running; the host's
time inside the graph launch; and across ranks, how far apart they reach each collective and who is last.

| Trace (one graph launch a step in every one) | Host inside the launch | GPU at work | In collectives (us each) | No kernel running |
|---|---|---|---|---|
| Kimi-K3, SGLang image, 1 request | 1.2 ms of a 20 ms step | 90% | 10% (9) | 1% |
| GLM-5.2 FP8, SGLang image, 1 request | 0.7 ms of 8.7 | 80% | 20% (11) | 0% |
| Kimi-K3, vLLM image, 1 request, the rank the others wait for | 37.6 ms of 47 | 37% | 5% (8) | 58% |
| Kimi-K3, vLLM image, 1 request, the other seven ranks | 36 ms of 47 | 40% | 57% (85) | 2% |
| Kimi-K3, vLLM image, 48 requests | 33 ms of 60 | 81% | 17% (30) | 2% |
| DeepSeek-V4.1, vLLM image, 32 requests | 7.4 ms of 25 | 79% | 18% (49) | 3% |

A collective ends about 5 us after the last rank starts it, so one that lasts 85 us is 80 us of waiting for
another rank, and a rank whose GPU has no kernel running is waiting for its own host. The vLLM rows look like a
step the host paces. **They are the profiler's doing.** The same server without profiler windows serves Kimi-K3
at 155 tokens a second at one request and 687 at eight; the run with three 8 s windows inside the client's
measurement read 55 and 309, with the same median inter-token time (61.8 ms both). On the vLLM image (torch 2.13,
rocprofiler-sdk) an open profiler window makes the runtime submit a graph node by node from the host; on the
SGLang image (torch 2.11) it does not. Part of the stretch was the bare node: a server that pins host KV there
(the vLLM recipe's CPU offload) migrates pages under the window too, and in a container capped at the CI pod's
memory Kimi-K3's profiled step was 1.32x the served one at 1 request (1.50x bare), 1.46x at 8 (1.75x), 1.01x at
48, its window at 16 requests 111 decode steps where it had held 7 (2026-12-08).

So:
- When `pace` says the host paces a trace, serve once more without profiler windows before believing it. If the
  step without windows is much shorter, it is the tracer; if it is as long, find what the host waits for before
  pricing any kernel.
- From a trace that the profiler paces, take the kernels, their order, their count and each one's own time.
  The step's length, the collectives' share and every share of the step are not serving's; the ledger above gives
  those rows as shares of the kernels' work.
- Client numbers come from runs without windows. In a run with windows the median inter-token time holds (the
  windows are a small part of the run) and the throughput does not; two arms that both carry windows compare
  by their median inter-token times.
