# Release notes

## v26.52.0 (2026-12-25)

This is AKLR's first release. AKLR plugs into SGLang and vLLM on ROCm. Where one of its validated kernels serves a call faster than the engine, AKLR runs it, and everywhere else the engine runs its own code. This release targets SGLang 1.0.0 and vLLM 0.35.0 on MI355X (gfx950), with aiter at `1bba3f6f`.

### Highlights

- **SGLang 1.0.0 and vLLM 0.35.0.** Every SGLang and vLLM route declares the new release. Where upstream changed a path, the route follows it or hands the call back to the engine.
- **1,348 validated kernels for 57 operators.** 390 serve aiter's operators through AKLR's aiter provider, 639 serve SGLang's routes and monokernels, and 319 serve vLLM's routes. FlyDSL, Triton and HIP are the kernel languages. A kernel serves only once it passes AKLR's correctness check and is measured faster than its baseline.
- **Kernels stay out of the way where they do not fit.** A call that no contract covers, or that no validated kernel serves, runs the engine's own code.

### Breaking changes and upgrading

| | Before | After |
|---|---|---|
| SGLang | 0.5.23, `lmsysorg/sglang:v0.5.23-rocm10-mi35x` | 1.0.0, `lmsysorg/sglang:v1.0.0-rocm10-mi35x` |
| vLLM | 0.34.0, `vllm/vllm-openai-rocm:v0.34.0-rocm100` | 0.35.0, `vllm/vllm-openai-rocm:v0.35.0-rocm101` |
| aiter (`stack.json`) | `a6c759b1` | `1bba3f6f` |

Each image is pinned by digest in `stack.json`.

- **aiter's plugin contracts.** `fused_moe` is served at contract version 2, and `gemm_a8w8_blockscale_bpreshuffle` at version 2 (no `out=`). A `fused_moe` call that carries NVFP4 global scales runs aiter's own code. SGLang 1.0.0's image ships aiter `581579ab`, which has no plugin interface. Inside that image, AKLR's aiter provider stays off, and the SGLang routes and monokernels still serve.
- **SGLang now does DSpark's sharded draft itself.** SGLang 1.0.0 keeps each draft step's logits on the rank's vocabulary shard and accepts on the shards. AKLR's step that did this on 0.5.23 (`speculative/dspark_step_logits.py`) is removed. AKLR's DSpark verify-logits step now runs on SGLang 1.0.0 only.
- **Muse Spark's pooler and unpooler GEMM on vLLM.** vLLM 0.35.0 no longer sends these projections to the method AKLR replaced, so AKLR's route for them is removed on every vLLM release. They run vLLM's default GEMM.
- **New paths fall back to the engine's own code on 0.35.0 and 1.0.0.**
  - vLLM: Kimi-K3's merged MoE front (gfx950), a token-sharded Muse Spark MoE step, vLLM's decode-MoE kernels and a deferred reduce, and Kimi-K3's KDA decode on strided states. aiter `1bba3f6f` does not support strided states, so for that decode vLLM runs its own HIP kernel.
  - SGLang: a monokernel-prepared MLA projection (`_mono_pre`), the gfx1250 fused-RoPE path, a DFlash deferred verify gather, and DeepSeek-V4-Pro's head mix with `eps_outside_sqrt`.

### Known issues

- **Some vLLM routes serve nothing on MI355X under vLLM 0.35.0.** Muse Spark's DSpark Markov draft is now fused by vLLM on gfx950, so AKLR's route there falls back. Kimi-K3's latent MoE front falls back wherever vLLM uses its merged front.
- **Monokernels on SGLang 1.0.0.** The Kimi-K3 and GLM-5.3 monokernel ops follow the decoder layers of SGLang 0.5.23. On 1.0.0 they are checked by validation and by running the model, not yet against 1.0.0's source line by line.

### Pull requests and thanks

The stack upgrade is this release's pull request. Everything before it is on `main` up to `68676c1a` (#567).
