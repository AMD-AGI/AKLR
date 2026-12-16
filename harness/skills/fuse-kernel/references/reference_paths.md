# The NVIDIA paths as the reference design

Both frameworks carry a path per platform for each model (vLLM: `vllm/models/<model>/nvidia` beside `amd`; SGLang:
the `_is_cuda` branches of `srt/models/<model>.py` and the CUDA-only kernels under `kernels/ops`). The NVIDIA
paths are the more complete ones: what they fuse on a model is the list of stretches worth fusing on it, written
by people who measured. Read that list before choosing a stretch on AMD, then price each entry on the AMD trace
(`seams`, `stretch`, `segments`). This page is that reading for the models AKLR serves (vLLM v0.34.0 62d4bc3,
SGLang v0.5.23 297e54f; source only, nothing run; launch counts are the code's or its comments').

## What the NVIDIA paths do, on every model

1. **No kernel runs a whole layer.** The most fused NVIDIA paths (vLLM's `decode_backend=latency_specialized`) are
   chains of 12-14 small kernels a layer. The whole-layer kernels in these trees are AMD's (vLLM's mono kernels
   for DeepSeek-V4.1, Muse Spark and MiniMax-M3).
2. **The largest fusion is the seam, not the segment.** The cross-GPU collective stops being a launch: the
   producer's last kernel publishes its result into the other ranks' memory from its epilogue, and the consumer's
   first kernel sums what arrived and goes on with the residual, the norm and the next GEMM's quantized input.
   What rides into the seam from before it: the MoE's finalize (top-k weighted sum, shared-expert add), the
   output projection. From after it: the residual or hyper-connection post, the norm, the quantizer. SGLang on
   CUDA does six steps in one kernel for DeepSeek-V4.1 up to 384 rows; vLLM folds three collectives a layer into
   the adjacent norm for Muse Spark.
3. **Kernels are chained by programmatic dependent launch (PDL).** Each kernel loads its weights before it waits
   for the one before, and a kernel releases its dependents as soon as it has handed its data on. A chain of
   small kernels then costs little, which is why NVIDIA can stop at a chain.
4. **A stage hands over through a typed handle.** The MoE returns rows that are not finalized, a GEMM returns only
   this rank's column block, a producer returns an activation already quantized for its consumer: the next
   kernel finishes the work. The fusion is a contract between two functions, not one function.
5. **Inside a kernel, stages meet by tile.** A second GEMM does not wait for the first one's grid: it waits for
   a ready count per tile and starts on what is done. Roles are split by workgroup (some select the top-k, the
   others quantize) or by warp.
6. **Branches that are not on the critical path run on a second stream** and are joined at their first reader
   (the next hyper-connection coefficients, the shared expert, the indexer).
7. **Quantization follows the producer** (bit-identical to the separate quantizer), and weights are laid out at
   load time for the kernel that reads them.
8. **Row counts are handled by an envelope and a fallback**: a fused path serves a fixed range of rows (8, up to
   48, up to 384) and everything else runs the stock path; AMD's mono kernels build one variant a row bucket.
9. **Memory is traded for a collective**: a full embedding table on every rank instead of an all-reduce.

## What does not carry over, and what AMD does instead

| NVIDIA uses | On AMD | The AMD form |
|---|---|---|
| PDL (a kernel starts before the one before it ends) | not available (`vllm/platforms/interface.py:1471-1473`, `sglang/kernels/jit/utils/arch.py:195-198`) | the same stretch as one kernel: weights first, then the activation. A chain of small kernels pays every launch on AMD, so a stretch NVIDIA runs as a chain is a plugin-level op here |
| NVLink multicast (one store reaches every rank) | not available | a store to each peer's mapped buffer and polling of tagged slots (AMD's mono kernels and aiter's peer buffer do it); traffic grows with ranks x rows, so a two-stage form from about 64 rows |
| thread-block clusters and distributed shared memory | not available | a task table and flags inside one kernel (AMD's mono kernels) |
| FlashInfer, TRT-LLM experts, DeepGEMM, FlashMLA | CUDA libraries | aiter and FlyDSL kernels; what is missing is an exit that returns un-finalized MoE rows |

Everything in the table but PDL is unwritten on AMD, not impossible.

## By model: the seam and the largest gaps on AMD

| Model | The NVIDIA seam | AMD today | Largest gaps on AMD, in order |
|---|---|---|---|
| DeepSeek-V4.1 | SGLang: MoE finalize + shared add + all-reduce + mHC post + collapse + RMSNorm + MXFP8 quant in one kernel (6 -> 1), TP2/TP4, up to 384 rows (128 with the quantizer). vLLM: publish kernel + consumer (3 -> 2), up to 16 rows by default, 384 specialized | SGLang: all-reduce + post only, TP4, up to 8 rows; then a boundary kernel and a norm kernel. vLLM: inside the mono kernel only (up to 48 rows) | 1 SGLang's MoE-to-attention seam as one kernel; 2 vLLM above 48 rows has no seam fusion at all; 3 SGLang's attention-to-MoE seam; 4 vLLM's MoE front (gate + quant + routing table, 3 -> 1) above 48 rows |
| Muse Spark | vLLM: three collectives a layer folded into the adjacent norm (o_proj all-reduce; unpooler all-gather; MoE combine), up to 48-256 rows; specialized decode at exactly 8 rows | vLLM: inside the mono kernel only (TP8 = EP8, 8-128 rows). SGLang in tree: every fused op is CUDA-only, ROCm runs plain torch | 1 SGLang has no HIP path for any fused op; 2 vLLM seams outside the mono envelope; 3 the drafter and its sampling |
| MiniMax-M3 | vLLM and SGLang: MoE tail through the next norm; the FFN all-reduce deferred into the next input norm (with an MXFP8 epilogue) | whole-layer mono kernel on vLLM for 1-16 tokens at TP4; outside it aiter's one-stage all-reduce + norm, which has no quantized output | 1 MoE tail through the next norm (needs un-finalized MoE output from aiter); 2 the all-reduce + norm kernel emitting MXFP8; 3 one-launch sparse attention |
| Qwen3.5 / Qwen3.8-Flash-Next (SGLang) | Qwen3.5-MoE: MoE finalize + shared add + all-reduce + residual add + next RMSNorm in one kernel (Blackwell, TP2-16); Qwen3.8: a 1-row TP4 kernel for finalize + shared gate + add + all-reduce. Hyper-connection mix as a split-K pair or one persistent kernel for five launches (up to 16-24 rows); combine + next norm in one launch | aiter's all-reduce + norm (+ per-group FP8 quant) exists and is not switched on for Qwen; GDN unpack + conv + state write is 2 launches (1 on CUDA); gated-attention prologue 2 (1 on CUDA) | 1 the MoE-tail seam; 2 the hyper-connection mix and combine + norm (PR #401); 3 the GDN decode chain as one launch; 4 the GDN verify ring (PRs #242, #399) |
| Kimi-K3 | SGLang: the MoE tail's finalize + latent all-reduce + latent RMSNorm in one kernel (3 -> 1); the attention's o_proj all-reduce with the pending residual add (2 -> 1); up_proj as 1/8 of the columns a rank + all-gather + the two adds. vLLM specialized: o_proj + all-reduce + AttnRes in two kernels; the MoE tail from finalize into the next layer's AttnRes in one | SGLang on HIP: a plain all-reduce, then RMSNorm, the up_proj GEMM and `_add3` as separate kernels; side streams and the fused all-reduce are off. vLLM: a mono path exists (`amd/specialized_decode`: 2 launches a layer, TP8, verify steps of up to 16 rows) and the daily recipe does not select it; the default path's MoE tail is four serial steps | 1 SGLang on HIP: both seams and the MoE tail; 2 vLLM outside the mono envelope (17-64 rows); 3 the MoE front in one launch (top-k + id pack + group quant, 3 -> 1); 4 the KDA verify chain in one kernel (PR #372) and the MLA KV write + query concat (PR #373 makes the query in one kernel) |
| GLM-5.2 / GLM-5.3 (SGLang) | all-reduce + residual add + RMSNorm in one kernel at both seams (FlashInfer, on by itself); MoE finalize + shared add + all-reduce + residual + next norm in one kernel (a flag, Blackwell, NVFP4 experts only: not active for the FP8 checkpoint on NVIDIA either); router top-k inside the expert call | the same all-reduce + norm fusion through aiter, on by itself for decode; aiter's all-reduce + norm + FP8 quant exists and GLM's layer does not ask for it, so each layer pays a quantizer after the norm | 1 the MoE tail + seam in one kernel; 2 the router's top-k inside the expert kernel; 3 the all-reduce + norm kernel emitting the next GEMM's FP8 input (unwired only); 4 the sparse attention's split merge inside its kernel |

On GLM the HIP path already fuses more than CUDA inside the attention (input norm + FP8 quant, q/kv norm + q
quant, absorb + RoPE + concat + cache write, the indexer in 4 launches against 6). `glm5_next` in both
frameworks is another model (hidden 4096, 288 experts, KDA layers), kept apart in the survey.

Where AMD is ahead: the whole-layer kernels (vLLM's mono for DeepSeek-V4.1, Muse Spark, MiniMax-M3, Kimi-K3;
AKLR's own monokernel for GLM-5.3 on SGLang, `aklr/plugins/sglang/monokernels/glm53`, whose config checks
GLM-5.2 FP8 passes too),
one-launch FFN and drafter kernels, a producer that emits its consumer's quantized operand (SGLang on gfx950:
input norm, q norm, FFN norm, the wo_a GEMM's epilogue, the activation), the shared expert folded in as one more
routed expert, a one-launch router for 1-8 rows.

## The shared machinery, and whether it runs on ROCm

| Mechanism | On ROCm |
|---|---|
| FlashInfer's all-reduce fusion, the multicast finalize fusion, a GEMM with its collective inside | no: CUDA libraries, NVLink multicast |
| SGLang's push-plane cluster kernels (all-reduce fused with its neighbours) | refused: "fused all-reduce cluster kernels require CUDA SM90 or newer" (`kernels/ops/communication/all_reduce_fusion.py:124-128`); the protocol itself is a store to each peer and a poll |
| aiter's all-reduce + norm (+ FP8 quant) | yes. SGLang switches it on by itself only for GLM's decode; vLLM has it on with a one-stage limit of 80 tokens |
| Side streams | shared code; SGLang leaves them off on HIP by default (Kimi-K3 forces them off), vLLM on AMD forks only inside graph capture |
| PDL and loading weights before the wait | a no-op on ROCm in both frameworks |
| Whole-step executors | separate lines: NVIDIA's megakernel plugin and vLLM's `specialized_decode`; AMD's mono kernels |

## Pricing an NVIDIA fusion on the AMD trace

`python3 -m fuse_kernel seams <rank trace>` lists what sits on both sides of each collective with each kernel's
time; `stretch --kernels a,b,c` prices a named run inside a segment. The seams of the daily models on AMD, each
collective's time and share and what sits before and after it, are in [ledger.md](ledger.md), The seams (it also
holds DeepSeek-V4.1's boundary kernels behind each collective, 15% of the step at 6 rows).

A collective cannot go below the wait for the slowest rank, so the whole share is not on offer: what a folded seam
returns is the collective's launch, the launches of the light kernels beside it, and their passes over the same
rows (ledger.md, The seams). The one seam AKLR has built as a route-level op (Kimi-K3's latent-MoE tail on vLLM,
PR #302) gained only at 6-14 rows, +3.9% throughput at 4 requests, because the hand-offs inside the fused launch
wait where the framework's separate kernels did not; and on SGLang the seam is already leaner than the one that op
replaced.

## How to use this page

1. For the model, list what its NVIDIA path fuses (this page's "What the NVIDIA paths do" and "By model": one row a fusion, with the stretch, the
   way it is done, when it is active and the AMD counterpart). A row with no AMD counterpart is a candidate.
2. Find the candidate's kernels in the AMD trace: `seams` for anything that touches a collective, `segments`
   and `stretch` for the rest.
3. Price it with the three sources ([ledger.md](ledger.md)) and check what AKLR main already holds: on Kimi-K3 the
   NVIDIA list's "KDA verify chain in one kernel" is there (PR #372), and so is a kernel that makes the query of
   "KV write + query concat in one launch" (PR #373).
4. Translate the way it is done, not the code: a PDL chain becomes one kernel, a multicast store becomes a store
   to each peer, a cluster becomes a task table, a typed handle between two stages becomes two ops whose
   contracts agree on the intermediate (un-finalized rows, a quantized operand).
