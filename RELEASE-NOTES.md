# Release notes

## v26.12.0 (2026-12-09)

This is the first release of AKLR. It replaces chosen layers of SGLang and vLLM, and chosen ops of
aiter, with kernels that CI measured faster than the original code on AMD Instinct MI355X (gfx950).
Where AKLR has no validated, faster kernel for a call, the call runs the framework's own code.

### Highlights

- **An SGLang plugin** (`AKLR_SGLANG_PLUGIN=1`) routes layers of the DeepSeek V3 family and
  DeepSeek V4, Kimi-K3, MiniMax-M2, Qwen2-MoE, Qwen3-MoE, Qwen3.5 and Qwen3-Next to AKLR's ops:
  MoE blocks and top-k, MLA and sparse MLA, the DSA indexer, QSA sparse decode, KDA, attention
  residuals and hyper-connections.
- **Monokernels for SGLang's `--enable-amd-monokernel`**, which run a model's whole decode step:
  GLM-5.3, Kimi-K3, DeepSeek V4 and DeepSeek V4.1, with the speculative-decoding draft of GLM-5.3
  and of DeepSeek V4 and V4.1. Kimi-K3's monokernel runs only behind that flag. (#566)
- **A vLLM plugin** (`AKLR_VLLM_PLUGIN=1`) for Kimi-K3 (attention residuals, KDA, MLA, latent MoE)
  and Muse Spark (its MoE front, block and tail, and its speculative draft), and for vLLM's fused
  MoE router and MLA query heads.
- **An aiter kernel provider** (`AKLR_AITER_PLUGIN=1`) through aiter's kernel plugin interface:
  aiter asks AKLR first for gemm, fused MoE, MLA, attention, RMSNorm, quantization, top-k, mHC and
  KDA convolution calls, and runs its own kernel for every call AKLR declines.
- **1,349 kernels**, each validated for accuracy against a reference and timed against its baseline
  (the framework's own code, or aiter at the stack's commit) by `AKLR-CI` on MI355X. Its
  measurement is in its schema file.

### Supported stack

| | Version |
|---|---|
| SGLang | 0.5.23, image `lmsysorg/sglang:v0.5.23-rocm10-mi35x` |
| vLLM | 0.34.0, image `vllm/vllm-openai-rocm:v0.34.0-rocm100` |
| aiter | commit `a6c759b1fc700cbe856ebc57770c549ac010ea3b`, from the SGLang image |

A route runs only on the framework versions it declares; on any other version the framework runs
its own code. Some SGLang routes also declare 0.5.22, and some vLLM routes earlier 0.32 and 0.33
builds.

- **Turning it off.** `AKLR_DISABLE=1` falls back for every op, and `AKLR_DISABLE=<contract id>,...`
  for the ops listed. Every `AKLR_*` variable is documented in `docs/env.md`.
- **Fixes to the framework and aiter apply in memory.** When the SGLang or vLLM plugin loads, AKLR
  applies the compatibility fixes the stack needs in memory and leaves the installed packages on
  disk as they are. `AKLR_COMPAT_PATCHES` picks them (`all` by default, `none`, or a list of patch
  ids). (#580)
- **Installing.** Install the wheel attached to this GitHub Release. AKLR is not published to PyPI.

### Kernels

| Op family | Kernels |
|---|---|
| aiter gemm | 280 |
| aiter fused MoE, mega MoE and A4W4 MoE | 51 |
| aiter MLA, MLA prefill and absorbed MLA | 41 |
| aiter attention, RMSNorm, quantization, top-k, mHC and KDA convolution | 18 |
| SGLang model layers (DeepSeek, Kimi-K3, MiniMax-M2, Qwen) | 425 |
| SGLang layers (DSA backend and indexer, sparse MLA, QSA sparse decode, KDA, attention residual, hyper-connection, MoE top-k) | 175 |
| SGLang monokernels (Kimi-K3, GLM-5.3) | 39 |
| vLLM Kimi-K3 | 305 |
| vLLM Muse Spark and MLA query heads | 15 |

### Pull requests and thanks

Everything merged into `main` up to #597. Thanks to everyone who contributed kernels, routes and
measurements.
