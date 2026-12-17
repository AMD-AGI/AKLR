# `aklr/plugins/` — replace inference-framework code with AKLR implementations

A plugin replaces a function of an inference framework (for example, an MoE layer's forward) with an AKLR implementation. When AKLR has a faster op implementation, the AKLR implementation runs; otherwise the call falls back to the original path.

To add an optimization, follow the [SGLang plugin tutorial](../../docs/sglang_plugin_tutorial.md) or the [vLLM plugin tutorial](../../docs/vllm_plugin_tutorial.md). This page is the reference: the layout, the call flow, the rules for routes, validation, and enabling and upgrading.

## Architecture

A plugin has three parts:

- Entry and hooking: `__init__.py` and `hook.py` start AKLR and hook the routes onto the framework's functions.
- Ops: each made of a contract, a reference, a baseline and kernels, written as `aklr/plugins/aiter/README.md` says.
- Routes: code that replaces a framework function and hands the call to an op; when the op does not take the call, it falls back to the framework's original implementation.

The SGLang plugin also has monokernels, which replace a model's whole decode step ([Rules for monokernels](#rules-for-monokernels)).

```
aklr/plugins/
├── sglang/                   the SGLang plugin
│   ├── __init__.py           entry: called at SGLang start-up; initializes AKLR and hooks the routes
│   ├── hook.py               @sglang_route declares a route; install() hooks the routes onto SGLang's functions
│   ├── models/               mirrors SGLang's srt/models/
│   │   └── deepseek_v2/      one package per SGLang source file (here srt/models/deepseek_v2.py)
│   │       ├── contract.py   the op's interface: inputs, outputs, shapes, dtypes and error bounds
│   │       ├── api.py        the op's entry function, and the route that replaces the SGLang function
│   │       ├── reference.py  reference implementation written from the math, used to verify kernel correctness
│   │       ├── baseline.py   SGLang's original implementation, the baseline for kernel performance
│   │       └── impls/        kernel implementations, one JSON file per kernel
│   ├── layers/               mirrors SGLang's srt/layers/, with the same layout
│   ├── monokernels/          specs for SGLang's --enable-amd-monokernel, one package per model: spec.py and its layer ops, or the launches vendored for it
│   └── speculative/          steps around SGLang's speculative decoding (srt/speculative/): its own kernels, launched less often
├── vllm/                     the vLLM plugin (AKLR_VLLM_PLUGIN=1)
│   ├── __init__.py           entry: hooks the routes in each worker once its device is bound
│   ├── hook.py               @vllm_route wraps the function a vLLM function looks up at run time
│   ├── stack.py              runs each vLLM step from a CPython frame chunk of its own
│   ├── layers/               routes from vLLM's layers to aiter's functions, mirrors vLLM's model_executor/layers/
│   └── models/               routes from the model files vLLM runs uncompiled, mirrors vLLM's models/
│       ├── deepseek_v41/     DeepSeek-V4.1-Flash on ROCm (vLLM's models/deepseek_v41/amd): its mono decode's layers
│       └── muse_spark/       Muse Spark on ROCm (vLLM's models/muse_spark/amd)
└── aiter/                    AKLR on aiter's side (aiter/README.md)
    └── provider/             AKLR as a kernel plugin of aiter: its ops, one package per op family
        └── <op>/             contract.py, api.py, reference.py, baseline.py, impls/, and selector.py, which selects the calls of aiter's routed ops
```

## aiter's kernel plugin interface

aiter routes some of its public functions through its kernel plugin interface (`aiter.plugin`, RFC ROCm/aiter#7240): before running its own kernel, aiter asks each enabled provider whether it serves the call. `aklr/plugins/aiter/provider` is AKLR's provider, declared by the `aiter.plugins` entry point. It replaces no function: aiter keeps the call, and the provider answers from AKLR's dispatch table without running anything.

- sglang and vLLM call aiter's functions and nothing under `aklr/plugins/aiter`: aiter reaches AKLR through this provider, and runs its own kernel for a call the provider declines. A route replaces a framework segment that calls aiter only where its op fuses the framework's own work into the same launch (Muse Spark's pre-expert RMSNorm into its experts), or where the framework cannot tell aiter all of the call (vLLM's padded MXFP4 experts, below).
- Enabling: with `AKLR_AITER_PLUGIN=1` the sglang and vLLM plugins call `aklr.plugins.aiter.provider.enable()` at start-up, which puts AKLR first among the providers aiter asks and keeps the others; another host calls it itself. With `AKLR_AITER_PLUGIN=capture` the sglang plugin instead keeps AKLR out of aiter's enabled providers (`aklr.plugins.aiter.provider.disable()`) and enables it only around each `DecodeCudaGraphRunner.capture_one_shape` (the decode graph's warm-ups and capture; `aklr/plugins/sglang/aiter_capture.py`), taking it out again afterwards even if the capture raises: an eager call of an aiter-routed op then takes aiter's own path without asking any provider, about 12-15 µs of Python less a call, while the decode graphs keep AKLR's kernels. The vLLM plugin has no such mode and ends the process on it. aiter's `AITER_PLUGINS=0` turns all routing off. An aiter without the interface leaves its ops to aiter.
- Selecting: one selector per aiter op, registered with `@selector("<aiter op>", version=...)` at the version of aiter's contract. It unpacks the call by aiter's parameter names, declines what the AKLR contract does not take, and asks the op's api `serving(...)`: the kernel `dispatch` would run, or the `FallbackReason`, counted and traced as a fallback. Its `run` takes aiter's parameters exactly, since aiter checks them before the call, and returns what aiter's op returns.
- Not falling back: once `run` starts, aiter does not fall back, so `run` asks the same table `select` asked and raises if it fell back. Inside a CUDA graph capture, a Point never run outside one is declined, so aiter's kernel is captured.
- Validation: AKLR's baselines call aiter's functions, routed ones included, so validate runs with no provider enabled (it never calls `enable()`).

## Call flow

1. When SGLang calls a replaced function, the route runs first.
2. The route checks SGLang's runtime configuration and falls back on any configuration AKLR does not support.
3. The route passes the arguments to the op. The op selects a kernel by shape, dtype and so on; if no kernel has passed validation and is faster than SGLang, it also falls back.
4. Otherwise the kernel computes the result, and the route returns it to SGLang.

In addition, a route is hooked only on the SGLang releases it declares, and inside a torch.compile region the call always falls back.

## Rules for routes

- Declare a route with `@sglang_route("<target>", versions=(...))` on a function with the target's exact parameters; `versions` lists the SGLang releases it was tested on.
- A route replaces the whole original function and must return exactly what it returns: steps the op does not cover (such as the projections before and after, or the all-reduce) are done by the route, calling SGLang's existing functions.
- Shapes, dtypes, token counts and GPU models are the op's to judge; the route does not check them again.
- When preparing the op's inputs is costly (for example, computing projections first), call `op.fallback_reason(...)` to confirm that the op takes the call before preparing them.
- Raise exceptions for errors; return a `FallbackReason` for unsupported cases, never an exception.
- Import `sglang` only inside functions: environments without SGLang import `api.py` too.
- A plugin package's name is its op's `op_type` and must be unique across `aklr/plugins`.

## Rules for monokernels

A monokernel runs a model's whole decode step as a few launches per decoder layer, through SGLang's `--enable-amd-monokernel` instead of routes. Each model has one package under `sglang/monokernels/`:

- `glm53/`: GLM-5.3 FP8, one AKLR layer op a decoder layer;
- `kimik3/`: Kimi-K3 MXFP4 at TP8 on SGLang 0.5.23 and 1.0.0, two AKLR layer ops: a KDA layer's attention up to o_proj, and every MoE layer from o_proj on;
- `qwen38_flash_next/`: Qwen3.8-Flash-Next (SGLang's Qwen4-Exp) on gfx950, TP 1: a NEXTN verify step of one or two requests as 13 launches of four AKLR layer-group ops, and the MTP draft's steps and its FP8 lm_head as two more ops;
- `deepseek_v41/`: DeepSeek-V4.1-Flash on gfx950, TP2 / TP4, a decode or DSpark verify step of up to 48 rows and the DSpark draft's stages. Its kernels are sgl-amd-mono's, vendored (below).
- `deepseek_v4_pro/`: DeepSeek-V4-Pro on gfx950, TP8, a DSpark verify step of up to 84 rows: SGLang's own forward with the small kernels around its GEMMs and attention fused (`glue/`, below). V4-Pro shares V4.1-Flash's HF architecture: SGLang routes the steps of the member whose `model_type` matches (`family.py`).

Kimi-K3 (`kimik3/`), on SGLang 0.5.23 (`lmsysorg/sglang:v0.5.23-rocm10-mi35x`) and 1.0.0 (`lmsysorg/sglang:v1.0.0-rocm10-mi35x`, whose KDA state it reads where 1.0.0 keeps it):

- Start: on only with `--enable-amd-monokernel` passed, as for every spec (Rules, below); the daily 8K/1K e2e recipe does not pass it. The image ships sgl-amd-mono, so the server needs `SGLANG_PLUGINS=aklr`: with both plugins loaded, start-up stops and asks for one. Where AKLR does not serve `kimik3_post_attn` for every layer variant at a routed width (a schema file not measured yet, `AKLR_DISABLE=kimik3_post_attn@1.0`), start-up stops after the load and says so.
- Runs: DSpark's verify steps of one request (8 rows: `--speculative-dspark-block-size 7`), TP8 (decode context parallelism accepted: the recipe's `--dcp-size 8`), the aiter backend, `SGLANG_AITER_K3_OPT=1`, SiTU experts of MXFP4 weights on MXFP8 activations (`AITER_SITUV2_A8W4=1`). Each layer with the latent MoE is one launch a rank from o_proj on (`kimik3_post_attn`); a KDA layer's attention up to o_proj is one launch (`kimik3_kda_front`) where the step is a chain verify in ReplaySSM ring mode (`--enable-linear-replayssm-spec`) and the stream entering the layer is written. The full-attention layers' attention, layer 0, the embedding, the final read, the head, the draft model, prefill and every other step (two requests and more) run SGLang's code, with AKLR's routes on it.
- Needs `kimik3_post_attn` served for every layer variant (the bank rows a layer reads, and whether it started a block: 15 schema files an op), else start-up stops and says so. A layer whose `kimik3_kda_front` is not served, or a step that is not a chain verify as that op runs one, keeps SGLang's attention inside the step; each rank logs which once (`Kimi-K3 monokernel: kimik3_kda_front ...`).
- The kernels have no measurement yet, so AKLR serves them only with `AKLR_MIN_SPEEDUP=0`, or with `AKLR_MEASURED_DIR` on the files a `validate` run measured.
- The kernels are sgl-amd-mono's Kimi-K3 launches at `219f40be9` (Apache-2.0) ported as AKLR ops, not vendored: their sources are in the schema files, each naming its origin and its changes (the routed experts' inputs in MXFP8, SGLang 0.5.23's two in-projection weights and state pools, the epoch moved on by the launch). On FlyDSL 0.5 (the stack's AITER) their launches go through the launch cache of AKLR's builder (`aklr/core/jit/flydsl_cache.py`), which traces a launch at its first call only.

Qwen3.8-Flash-Next (`qwen38_flash_next/`), on SGLang 1.0.0 (`lmsysorg/sglang:v1.0.0-rocm10-mi35x`):

- Start: on only with `--enable-amd-monokernel` and `SGLANG_PLUGINS=aklr`, as for every spec. Where AKLR does not serve one of the launches at a routed width (a schema file not measured yet, `AKLR_DISABLE=<contract>`), the steps of that width run SGLang's forward (the draft's: its draft forward; the draft head: the bf16 lm_head), and the start logs which and why: `AKLR_DISABLE` with the five contracts is the monokernel's off arm on the same command line.
- Runs: NEXTN target verify steps of one or two requests x 4 tokens (topk 1), TP 1, bf16 KV and index keys, the MXFP4 experts with the shared one fused (aiter), as 13 launches: `qwen38_verify_entry` (the token and PLE n-gram embeddings and layer 0), `qwen38_verify_ple_layers` (layer 1's PLE and layers 1-3), `qwen38_verify_layers` ten times (3 Gated DeltaNet layers and a QSA layer each) and `qwen38_verify_last_layers` (the same, then the model-level hyper-connection mixer). The MTP draft's extend and decode steps of one or two requests are one launch each (`qwen38_mtp_draft`), its lm_head an FP8 copy of the target's (`qwen38_draft_head`; `SGLANG_AMD_MONO_QWEN38_DRAFT_HEAD_FP8=0` keeps the bf16 one). Prefill and steps of three requests or more run SGLang's code, with AKLR's routes on it. A verify writes no recurrent state: each draft token's GDN, PLE and n-gram state goes to SGLang's verify scratch, row r for request r. `SGLANG_AMD_MONO_CHECK=1` compares each eager verify step with SGLang's own forward (`check.py`).
- The kernels have no measurement yet, so AKLR serves them only with `AKLR_MIN_SPEEDUP=0`, or with `AKLR_MEASURED_DIR` on the files a `validate` run measured.
- The kernels are sgl-amd-mono's Qwen3.8-Flash-Next launches at `968a59aa` with the PRs that AKLR's vendored copy carried (sgl-amd-mono#297, #163, #204, #298, #164-#170, #272; the draft head is #171), Apache-2.0, ported as AKLR ops, not vendored: their sources are in the schema files, each naming its origin and its changes (the pointers as the launch's arguments, the epoch moved on by the launch, the row strides as arguments, 2 requests x 4 rows, the 8-row MoE down in groups of 7 expert slots).

Rules:

- On only when all hold:
  - `--enable-amd-monokernel` is passed;
  - `AKLR_SGLANG_PLUGIN=1` (the routes' switch too), and not `AKLR_DISABLE=1`;
  - the SGLang release is one the spec lists in `SPECS` (`monokernels/__init__.py`);
  - SGLang does not load sgl-amd-mono too;
  - AKLR serves the layer's op: a validated kernel measured faster than SGLang (a vendored package: the spec's own start-up checks accept the setup).
- sgl-amd-mono: SGLang runs one monokernel plugin. With both loaded, `--enable-amd-monokernel` on a model AKLR covers stops start-up and asks for one: `SGLANG_PLUGINS=aklr` or `SGLANG_PLUGINS=sgl_amd_mono`. SGLang's ROCm images ship sgl-amd-mono, so AKLR's monokernels need `SGLANG_PLUGINS=aklr` there.
- Package: the files of any op package (`contract.py`, `reference.py`, `baseline.py`, `api.py`, `impls/`), plus `spec.py` (the `MonoSpec`) and, for a model with a draft, `draft.py`.
- A vendored package (`deepseek_v41/`, with `common/`, its device runtime) keeps `spec.py` and `draft.py` and has no op files: its kernels are stateful launches on SGLang's weights, caches and peer buffers, kept as sgl-amd-mono writes them. `monokernels/VENDORED.md` names the commit and lists AKLR's changes, each marked `aklr:` in the code. No contract, no `aklr validate`: they are checked by running the model. Each module lists what it reads of SGLang in `SGLANG_READS`, which is sgl-amd-mono's own record of the interface it follows.
- No route, no patch: where the spec interface does not reach (the LM head, the draft's steps), the spec wraps methods of the model object it builds. The vendored glue (`deepseek_v41/glue/`, sgl-amd-mono#95) wraps SGLang's functions itself, at build (and on SGLang's own forward through `speculative/dsv41_glue.py`): each piece compares itself with SGLang's at its first eager call on every rank and keeps SGLang's where they differ or its kernel does not build (`DSV4.1 glue <piece>: ...` in the log); `SGLANG_AMD_MONO_DSV41_GLUE=0` keeps all of SGLang's.
- `deepseek_v4_pro/` has no layer launches: its spec runs SGLang's forward with the glue (`deepseek_v4_pro/glue/`) routed into it. Each piece routes SGLang functions at build and acts only inside a step the spec serves (the metadata pieces: a step whose `shape_key` SGLang routes to it). As the V4.1-Flash glue does (sgl-amd-mono#95), each piece checks itself once at start-up: its first eager call runs SGLang's code on the same input too, and the piece stays on only if the two agree on every rank (bitwise for the integer and same-code pieces, within 1 bf16 ulp for those that sum in another order); else, or where its kernel does not build, SGLang's code runs (`V4-Pro glue <piece>: ...` in the log). Its kernels (`deepseek_v4_pro/gfx950/`) are HIP built by SGLang's `load_jit`, and one FlyDSL GEMM; those derived from SGLang's, aiter's or AKLR's are listed in `monokernels/VENDORED.md`.
- Fallback: a setup the spec cannot run stops start-up with the reason; prefill, and a layer at a batch size no kernel serves, run SGLang's code. Within a step, a layer launch that falls back raises (a captured CUDA graph cannot fall back); the head, the embedding and the draft entry fall back to SGLang's code.
- Imports: a monokernel package may import public names from `layers/` and `models/`, never the reverse.

## Rules for steps around SGLang's speculative decoding

A step here is an `around` route with no op behind it: it changes when SGLang's own kernels run, not what they compute, so it has no contract and no `aklr validate`; it is checked against SGLang's own function in its tests and by running the model.

- `speculative/dspark_verify_logits.py` (DSpark's verify logits on a vocabulary split over TP ranks, SGLang 1.0.0): SGLang's target verify all-gathers the whole `[rows, vocab]` logits and casts them to float32 at every step, and a static verify graph whose accept is the fused greedy tail only takes their row argmax. The graph keeps the rank's shard and takes the best of the ranks' bests (`shard_argmax`: `torch.argmax`'s order, NaN first and the lowest index among equals), leaving SGLang's logits buffer unwritten; after a replay whose step is not the graph's own greedy accept (a sampled row, logprobs, a watermark, an accept that is not folded), the shards are gathered into the buffer before anything reads it.
  - On for a DSpark static verify graph with the fused accept tail at every batch size (`SGLANG_DSPARK_FUSED_ACCEPT_TAIL`, which the DeepSeek-V4.1 glue turns on) and no `SGLANG_DSPARK_SIMULATE_FOLD`, a head of one bf16 weight (not gfx1250's aiter head), no logit scale, soft cap or bias, TP without DP attention, no worker that defers the gather or keeps the shards itself, and none of SGLang's observers of the verify logits.
  - A setup it does not take runs SGLang's code, decided at the first captured graph; a graph that cannot follow the ones before it stops the start rather than serve logits nobody gathered.
- `speculative/dsv41_glue.py` (DeepSeek-V4.1-Flash's DSpark step glue on SGLang's forward, SGLang 0.5.23 and 1.0.0): the DeepSeek-V4.1 monokernel's spec installs its glue (`monokernels/deepseek_v41/glue/`) only under `--enable-amd-monokernel`, though every piece wraps an SGLang function SGLang's own forward calls just the same. The step installs it, and its prewarm, once a process when SGLang builds DeepSeek-V4.1-Flash (`is_dsv41_flash`: the config keys the monokernel spec checks); with the fused accept tail the verify logits step above takes the server's verify graphs too. `SGLANG_AMD_MONO_DSV41_GLUE=0` and each piece's own switch still apply.
  - The same step turns on SGLang's own DSpark host-path folds for DeepSeek-V4.1 (`SGLANG_KNOBS`), which SGLang keeps off by default and reads at every call; a value the server sets stays.
  - It also keeps the dense layers' fp8 weights in aiter's (16, 16) shuffle for aiter's preshuffled MXFP8 GEMM (`SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE`, read when the weights are processed after loading).

## DeepSeek-V4.1's routes with no op behind them

Two routes of SGLang's standard forward (no monokernel, or a batch the monokernel does not serve) that call aiter's
and their own kernels directly: no contract and no `aklr validate` yet, so they are checked against SGLang's own
calls in their tests (`tests/plugins/sglang/test_dsv4_sort_quant.py`, `test_dsv4_sparse_decode_route.py`, gfx950)
and by running the model. Each has a switch.

- `layers/moe_topk/dsv4_sort_quant*.py`: aiter's `fused_moe` sorts the pairs and then quantizes the hidden states
  for stage 1, two launches (SGLang's small-sort patch fuses them only for hidden sizes that are multiples of 2048;
  DeepSeek-V4.1's is 5120). One launch here, around SGLang's patch of aiter (`apply_aiter_small_moe_sort_patch`):
  the sorted metadata up to `num_valid_ids`, the fp8 rows and the scale bytes of the rows holding a pair are
  bitwise aiter's, rows without weight included. Taken at 385 experts, top 7, hidden 5120, MXFP8 activations on
  MXFP4 weights, up to 288 rows.
- `layers/sparse_mla/dsv4_decode_route.py`: SGLang runs aiter's `pa_decode_sparse` with `skip_reduce` and reduces
  the splits itself, the inverse RoPE folded in or as a launch of its own. The route runs aiter's kernel as one
  launch, the inverse RoPE in aiter's epilogue, where that measured faster: calls of at most two key tiles at any
  row count (bitwise, or the rounding of a bf16 output), and the 512-key layers and the DSpark draft at the row
  counts and split counts of `_splits_topk` (TP2 and TP4 head counts, to 384 rows; bf16-rounding-level differences).

## vLLM's AITER flash-attention metadata, a route with no op behind it

`vllm/layers/aiter_fa_metadata.py` (vLLM 0.34.0 and 0.35.0, any model whose attention runs on vLLM's ROCm AITER
flash-attention backend, `AiterFlashAttentionMetadataBuilder`). For a batch with prompt rows vLLM's `build` copies
the batch's sequence lengths from the device (`seq_lens.cpu()`), which waits for everything the device has queued:
under async scheduling, for the step before. It reads the copy on the prompt rows alone, where the lengths are on
the host already (`seq_lens_cpu_upper_bound`, which vLLM documents as precise for prefill rows). The route runs
vLLM's `build` with that bound in the place of the device lengths and hands the device lengths on to the metadata:
it changes when the host waits, not what is computed, so it has no contract and no `aklr validate`.

- Taken: an eager batch in vLLM's order whose rows past the decodes are all longer than the builder's
  `reorder_batch_threshold` and reported by the runner as prefilling (`is_prefilling`), with decodes of more than
  one row or none. Left to vLLM: a batch with no prompt row (vLLM makes no copy there), decodes of one row beside
  prompt rows (their sliding-window table reads the device lengths), a graph capture, the batches vLLM makes up for
  warm-up and profiling, and a speculator's builder (it reports no row as prefilling).
- Each builder's first batch the route can take is compared with vLLM's copy, once; a difference turns the route
  off for that builder. Later batches rest on vLLM's statement about the bound.
- Where it pays: steps that mix decode rows with a chunk of a prompt under async scheduling and speculative
  decoding (Muse Spark at 48 requests, MI355X x8, TP8). A server that has no such step sees no change.
- `AKLR_DISABLE=vllm_aiter_fa_host_seq_lens@1.0` turns it off (the id names the route for that alone). Tests:
  `tests/plugins/vllm/test_aiter_fa_metadata.py`.

## Muse Spark's sharded pooler, unpooler and draft fc on vLLM, routes with no op behind them

`vllm/models/muse_spark/_tp_shard.py`, reached from the pooler's route (`_torch_linear`, vLLM 0.34.0 only: on 0.35.0 a token-sharded step hands the pooler each rank's own rows). Under TP8
vLLM gives every rank the whole 4096 x 8192 pooler and the same rows, so the eight ranks compute the same
projection. From 72 to 512 rows the route has rank r multiply rows `512 r` to `512 r + 511` of the weight (a view)
with vLLM's own projection, and the TP group's all-gather along the columns hands every rank the whole projection. It
changes which GEMMs and which of vLLM's collectives run, not what they compute, so it has no contract and no
`aklr validate`: it is checked against vLLM's own projection in its tests
(`tests/plugins/vllm/test_muse_spark_shard.py`), at each layer's first call (below) and by running the model.

- Measured on MI355X x8 across the eight ranks, in captured graphs of 62 distinct weights, the slowest rank, us
  per call, the whole projection as AKLR serves it today against the sharded one: 72 rows 19.5 against 16.4,
  128 rows 21.5 against 18.2, 384 rows 41.1 against 27.1. The all-gather alone
  is 5.4 us at 8 rows and 11.9 us at 384. Below 72 rows the collective costs more than the smaller multiply saves:
  at 64 rows AKLR's whole kernel takes 16.9 us against 17.8 sharded, at 8 rows 12.2 against 14.7. Those steps
  are unchanged, but for 16 to 32 rows (below).
- Above 512 rows (eager steps, which carry a chunk of a prompt) the pooler stays whole, which keeps the prompt's
  rounding vLLM's. With one request at a time (300 requests, every other route the same) the pooler's shard at
  the prompt's steps was the one route that changed which texts are generated: 2.801 tokens a step with it against
  2.707 without it, the same as with every route off, request block by request block; on two earlier builds the
  same shard moved it by -1.5% and -4.1%.
- At 16 to 32 rows (the decode steps of two to four requests) the pooler is sharded too, its shard through vLLM's
  own skinny GEMM (`wvSplitKrc`, where vLLM's dispatch would take the shard): 14.2 us whole against 12.1 sharded
  at 16 rows, 15.4 against 12.2 at 24, 15.7 against 12.4 at 32. AKLR's route on that dispatch hands a skinny GEMM
  to aiter, whose tuned kernel for the shard is its split-K one (8.9 us against 6.5 at 16 rows), so the shard
  calls the function that route replaced.
- The unpooler (8192 x 4096) is sharded the same way from 192 to 416 rows: under expert parallelism its input is
  the all-reduced output of the experts, the same on every rank. Rank r multiplies rows `1024 r` to `1024 r + 1023`
  of the weight with vLLM's own projection (aiter's tuned GEMM for that shard is its split-K kernel at most row
  counts) and the ranks gather: 25.5 us whole against 23.2 at 192 rows, 29.3 against 25.9 at 256, 37.7 against
  32.7 at 384, 39.2 against 36.7 at 416; at 128 and 160 rows and from 432 rows the gain is under 5% and the
  unpooler stays whole.
- A shard is not handed to aiter's tuned GEMM. Its table has kernels of its own for the pooler's 512 x 8192 shard
  at some row counts (FlyDSL ones from 2049 rows, 74 us against 87 for vLLM's projection at 8192 rows); with them
  at the prefill steps one long-prompt text in 64 was not the text served without the route, in a build that
  carried other changes too and on two machines, and with vLLM's projection for the shard it was. Why is not
  known; the times above are with vLLM's projection.
- The shards go through aiter's own all-gather where vLLM's TP communicator has it (it reads a captured graph's
  shard in place; vLLM's `tp.all_gather` stages it through a copy), and through vLLM's otherwise.
- Every rank must take the same path, so the route decides from what the ranks have alike (the rows, the weight's
  shape, vLLM's release and parallel configuration, whether a graph is being captured) and from a verdict they
  agree on over the TP group: a weight's first call of a row bucket (the rows' bit length) runs the whole
  projection (`F.linear`) beside the sharded one and compares them in float64, within 2^-7 of each value plus 2^-5
  of its row's rms, both finite everywhere (and again on rows of the check's own where the call's are all zero, as
  in a capture's warm-up on empty buffers). Where any rank's differs the bucket stays on the whole projection on
  every rank; so does a call first reached inside a graph capture. The verdicts are kept on the weight, so a model
  loaded again is checked again.
- Where vLLM runs the MoE sequence-parallel (`use_sequence_parallel_moe`: expert parallelism with data
  parallelism), each rank's pooler and unpooler get that rank's own rows, and the route leaves them whole without
  a check: it takes the MoE's projections only in a forward that carries no `dp_metadata`, which also leaves data
  parallelism alone (not run). The draft's fc reads the target's hidden states, the same on every rank.
- Run on vLLM 0.34.0; on another release (the pooler's GEMM route is hooked on 0.33 too) every rank multiplies the
  whole weight.
- The sharded projection is bitwise the same on every rank, and one bf16 rounding from F.linear's (0.03% of the
  outputs differ by one step).
- `AKLR_DISABLE=muse_spark_tp_shard@1.0` turns it off (the id names the route for that alone; it has no contract).

The DSpark draft's fc is sharded the same way, by the same code. On ROCm vLLM builds it as a replicated linear
(8192 x 40960, 640 MiB of weight; its column-parallel form belongs to the specialized decode, which ROCm does not
run), and every rank multiplies it whole once a step on the target's concatenated hidden states. The route on
`DFlashQwen3ForCausalLM.combine_hidden_states`, as Muse Spark's drafter calls it (`_combine_hidden_states`), has
rank r multiply rows `1024 r` to `1024 r + 1023` of the weight with vLLM's own unquantized GEMM and gathers. A fc that
is not vLLM's plain replicated linear with its unquantized method (a LoRA-wrapped one, a quantized one, one with a
bias) is vLLM's.

- Measured the same way (four distinct weights a graph): 8 rows 106 us whole against 25 sharded, 64 rows 123
  against 30, 384 rows 231 against 67, 8192 rows (eager) 3551 against 780. Sharded from 8 rows, the smallest step.
- Tests: `tests/plugins/vllm/test_muse_spark_draft_fc.py`. The same switch turns it off.

## Muse Spark's residual stream kept by rows on vLLM, a route with no op behind it

`vllm/models/muse_spark/_row_stream.py`, a route on `LlamaForCausalLM.forward -> MuseSparkModel.forward` (vLLM
0.34.0 and 0.35.0, where a step vLLM shards by token itself or runs as `decode_moe` stays vLLM's, TP8 with expert parallelism). A step that carries a chunk of a prompt (8192 rows with
`--max-num-batched-tokens 8192`) is eager and bound by the device, and under TP8 every rank holds the whole
residual stream: after each of a layer's two all-reduces every rank repeats the same work on all the rows (the
boundary norm, the router and the pooler after the attention's; the unpooler and the next boundary norm after the
MoE's), 31% of the forward. From 1024 rows the route keeps one eighth of the rows of the stream on each rank:

    vLLM                                          the route
    all-reduce [n, 8192] (attention)              reduce-scatter [n, 8192]         all-gather [n, 4096] (pooled rows)
    all-reduce [n, 4096] (MoE)                    reduce-scatter [n, 4096]         all-gather [n, 8192] (next input)

A reduce-scatter and an all-gather are the two halves of an all-reduce, so the same bytes cross the links; the
norms, the router, the pooler and the unpooler run on a rank's own rows, with vLLM's own kernels and projection.
The attention, QKV, O, the experts and their finalize run on all the rows as in vLLM's layer, so AKLR's ops and
aiter's provider serve them as before. It changes which rows each rank computes and which collectives carry them,
not what is computed, so it has no contract and no `aklr validate`.

- Measured on MI355X x8 in the server, the forward of an 8192-row step, vLLM's forward (this route and the
  section above's sharding off) and the route in rotation in one server (medians of 18 or more steps a side):
  222.5 against 182.5 ms with 47 requests decoding beside the prompt, 217.9 against 180.1 ms with 7. Per layer,
  eight ranks in step: the attention's reduce, O projection and boundary 889 us against 582;
  router and pooler 528 against 298 (with the all-gathers of the pooled rows and the logits); the MoE's reduce and
  unpooler 705 against 278; the next boundary 155 against 334 (it now carries the all-gather of the attention's
  input).
- The collectives are vLLM's TP communicator's. A partial is reduce-scattered by aiter (the float32 sum of the
  ranks' partials, rounded once, bitwise aiter's all-reduce), over the fewest equal blocks of its columns (1, 2, 4,
  ... 64, each a multiple of eight columns) that bring a block within aiter's 64 MiB cap: two for the attention's
  partial of an 8192-row step, which vLLM all-reduces through RCCL, four up to 16384 rows. RCCL's reduce-scatter
  is faster at 8192 rows (349 against 435 us) and is never called: RCCL rounds the sum to bf16 at every hop, and
  its reduce-scatter is 4.9e-3 (relative L2; up to 6% of a row's rms) from its own all-reduce. A row bucket with a
  partial aiter takes in no such split (its reduce-scatter turned off, or a cap under a 64th of the partial) stays
  on vLLM's forward: the ranks exchange that before the bucket's first collective of the check. The rows are
  gathered by aiter's all-gather, bit for bit: a rank's rows of an 8192-row step's stream are 16 MiB, past
  aiter's default all-gather cap (8 MiB), where vLLM's `tp.all_gather` runs RCCL; the route calls aiter's copy-in
  all-gather for them, which takes what its registered pool holds.
- Rows that do not divide by the ranks are zero-padded on the last rank; any row count from 1024 up to vLLM's
  `max_num_batched_tokens` is served, in the row buckets the start-up check passed.
- Checked at start-up, in vLLM's memory profile run (the forward vLLM runs without attention before the KV cache
  takes the memory), never in a serving step: for every row bucket (the rows' bit length), at a row count that
  divides and one that does not, each layer's stretches are computed as vLLM computes them on all the rows and by
  rows, on rows of the check's own, and compared within 2^-7 of each value plus 2^-5 of its row's rms; the gathers
  against all the rows. Where vLLM's all-reduce of a partial is RCCL's the comparison is with the float32 sum
  (all-reduced in float32). The ranks exchange their verdicts over the TP group and a bucket is served only where
  every rank's agreed; a bucket without a verdict, a graph capture, `--monokernel`, pipeline or sequence
  parallelism are vLLM's forward. Every decision reads only what the ranks have alike, or what they exchanged:
  before a bucket's first collective each rank says whether it can run the check at all (eight ranks, aiter's
  collectives, a split of the partials), and where one cannot, none enters a collective.
- A model with a LoRA adapter on QKV, `o_proj`, the pooler or the unpooler (`--enable-lora` with the module among
  the targets: vLLM wraps the layer, and the wrapper's forward adds the adapter) is vLLM's forward: the row-kept
  layer calls those projections' GEMMs on the base weight. Each must be vLLM's own class (`RowParallelLinear`,
  `MuseSparkQKVOGateParallelLinear`, `ReplicatedLinear`).
- The MoE runner's final all-reduce is left out through a route on `MoERunner._maybe_reduce_final_output`
  (`_reduce_final_output`), while a row-kept layer's experts run on that runner.
- With every rank's QKV and `o_proj` weights on each rank the attention's two collectives carry what a rank
  needs instead of [n, 8192] rows, in steps of 4096 rows or more (`ROW_WEIGHTS_ROWS`). The all-gather of the
  attention's input and the reduce-scatter of its partial exist only because a rank's QKV and `o_proj` weights
  are its own heads'. The start-up check all-gathers the other ranks' (416 MiB a layer, 25.2 GiB a rank over the
  62 layers; the KV cache gets that much less: 206 to 181 GiB a rank at the recipe's settings, 7.37M to 6.34M
  tokens); a rank then projects its own rows for every rank's heads, the ranks exchange each rank's 2304 QKV columns (33 MB into
  a rank instead of 117), the attention runs as in vLLM's layer, the ranks exchange each rank's rows of the
  1024-wide gated output (15 MB instead of 117) and the rank multiplies them by the whole `o_proj`, so the sum
  over the ranks is inside one GEMM. Both exchanges are vLLM's TP communicator's grouped send and receive. The
  forward of an 8192-row step, in rotation in one server: 183.0 ms kept by rows, 148.1 with the weights (47
  requests decoding beside the prompt; 180.0 and 146.6 with 7): the two exchanges take 173 and 88 us a layer where the all-gather and the reduce-scatter took 300 and 435, and the
  two GEMMs what they took (350 us a layer for both).
  By the rows of a step (one prompt alone in a server, the same rotation; ms kept by rows / with the weights):
  2048 rows 80.4 / 82.6, 2560 rows 74.9 / 84.5, 3072 rows 80.1 / 83.5, 3584 rows 88.2 / 83.8, 4096 rows 95.9 /
  86.5, 6008 rows 156.2 / 135.0. The exchanges and the wider GEMMs take less of the device and 8 to 10 ms more of
  the host, and up to 4096 rows a step with the weights is as long as its host work (80 to 83 ms). With the
  MoE and attention ops served beside the stream the steps without the weights are shorter, and the weights do
  not shorten a step below 4096 rows: 3600 rows 129.8 / 131.7, a 3969-row second chunk 130.5 / 141.1 (in the same
  rotation with the same code on both sides, steps of these sizes differ by up to 7%), 4096 rows 94.2 / 94.0,
  4608 rows 109.2 / 99.8, 6144 rows 133.6 / 114.7, 8192 rows 172.6 / 139.0; below 4096 rows the attention keeps
  its all-gather and reduce-scatter.
  The copies are taken only where they are at most a third of what vLLM's memory budget leaves for the KV cache
  on every rank as the profile run starts (`--gpu-memory-utilization` of the device's memory less what is in
  use on it; the free memory less `--kv-cache-memory-bytes` where that fixes the KV cache), and the check
  compares both stretches with vLLM's on every rank and row bucket; otherwise the attention keeps its all-gather
  and reduce-scatter. `AKLR_DISABLE=muse_spark_row_weights@1.0` turns the copies off (an id for that alone).
- The copies are of the weights at start-up, and are dropped, for good, when vLLM replaces the model's weights;
  the attention then keeps its all-gather and reduce-scatter on the model's own weights. vLLM 0.34.0 writes new
  weights into the parameters' memory in place (`reload_weights` copies through `param.data` or in inference
  mode, and so do the weight-transfer engines), which changes neither the tensor, its memory nor its version
  counter, so the copies are dropped where vLLM tells every worker, not by looking at the weights: a route on
  `GPUModelRunner.reload_weights` (the worker's reload, before its first write, in either weight format), one on
  the worker's `_start_weight_update` (a transfer writes chunk by chunk from there; one into the draft model is
  left alone), one on `GPUModelRunner.reset_lora_state` (vLLM's own hook for "the target's weights were
  replaced": a finished reload and the worker's `finish_weight_update` call it) and one on `zero_weights` in the
  worker's `reset_weights`. Each runs on every worker between the same two
  steps, so the ranks drop alike. Behind them a second guard: a step uses the copies only while every QKV and
  `o_proj` weight is still the tensor, the memory and the version it was gathered from. The copies are not
  taken again in a running server (the KV cache holds the memory by then), and sleep mode does not release
  them.
- With the weights a row bucket is checked at its first row count, at one that does not divide, and at the
  quarters of the bucket up to its last row count. The two wide GEMMs (a rank's rows by all the ranks' QKV or
  `o_proj` weight) are shapes vLLM does not call, and aiter's tuned table picks their kernel by the rows a rank
  multiplies: for the 8192 x 8192 `o_proj` its table (aiter a6c759b1) has rows at the powers of two, and one
  FlyDSL kernel served 448 to 512 rows a rank and another 576 to 1024 where that was logged; the 18432 x 8192
  QKV has no tuned row. A kernel aiter would pick only between the checked row counts is not seen by the check.
  The projections must be vLLM's own classes with its unquantized linear method, a bf16 weight and no bias: a
  LoRA wrapper (whose `weight` is the base layer's) or a quantized method is the attention's all-gather and
  reduce-scatter (a LoRA adapter on one of them is vLLM's forward altogether).
- What was measured of the wide `o_proj` GEMM's rounding (aiter a6c759b1, four of the checkpoint's `o_proj`
  weights, on one GPU): aiter's FlyDSL kernel and `F.linear` are both as close to the float64 product as its bf16
  rounding (relative L2 1.66e-3); the two differ on 2.6 to 4.2 in 10,000 elements at 448 to 768 rows a rank and
  on none at 896 and 1024 rows a rank. Nothing pins that kernel: it is aiter's choice, and the start-up check's
  tolerance is what stands between a retuned table and the route. The wide QKV GEMM was not measured that way.
  With the weights a step's text is not the text without them (the sum over the ranks is rounded once, in one
  GEMM): of 64 greedy long-prompt requests none gave the same text as without the weights, all 64 gave the
  right answer both ways, and a server with the weights gave the same 64 texts twice.
- Tests: `tests/plugins/vllm/test_muse_spark_row_stream.py`: a small model written as vLLM's on eight ranks at
  once, the route's forward against the model's own on every rank, bit for bit.
- `AKLR_DISABLE=muse_spark_row_stream@1.0` turns it off (the id names the route for that alone; it has no
  contract).
- How far a served step is from vLLM's forward of it, measured on 8192-row steps in the server: the same forward
  twice is bit for bit the same, and any two forwards that differ by a bf16 rounding in a layer end 1e-1 apart
  (relative L2 of the output; 0.07 to 0.22 on the hidden states for the drafter): vLLM's forward against the
  route, and against the route with vLLM's own all-reduce inside. On a step's own partials
  the MoE's reduce-scatter is bit for bit vLLM's all-reduce, and the attention's is 3.8e-3 from vLLM's, which
  goes through RCCL there.

## DeepSeek-V4.1-Flash's mono decode layer on vLLM

`vllm/models/deepseek_v41/mono_layer/`, an op (`deepseek_v41_mono_layer@1.0`) and its route on vLLM 0.35.0's mono
decode runner (`--monokernel`, `models/deepseek_v41/amd/mono`), TP4 on gfx950. vLLM runs each decoder layer of a
decode step as two launches a rank (`DSV41MonoLayer.forward`: K1 the attention front, K2 the attention, its sum and
the MoE); the op runs a layer that does not index as one, the kernel AKLR's SGLang DeepSeek-V4.1 port fused
(sgl-amd-mono's launches, Apache-2.0, their sources in the schema files), here on vLLM's inputs: its SWA indices,
and a compressed layer's top-k as vLLM's indices local to the request's compressed blocks, which the launch turns
into slots through vLLM's block table itself.

- Taken: the target's layers (384 experts, top 6, a 128-wide window; compress ratio 2, 1 or none) on verify steps of
  1 to 6 rows, and the DSpark draft's (128 experts, top 3, 192-wide SWA indices) of 1, 2, 5 or 10 rows, as the
  schema files list; with the post owed folded in or not (the first layer, after an Engram write). Measured 1.17x to
  1.34x vLLM's two launches there; at 12 rows and more vLLM's are as fast, and the op is not taken.
- Left to vLLM: an index source (its K1 hands the indexer its query), a merged or deferred launch, the timeline and
  generic runners, a TP group that is not torch.distributed's default group, and steps of more than 16 rows.
- vLLM's pools: every KV cache group's pages of a block are in one buffer, so a layer's SWA and compressed pages are
  views of it a block (210240 bytes) apart, the two of a compressed layer at the same or nearby addresses in other
  blocks. The contract states that (`StridedPages`, and `same_buffer_as` on the SWA pool, which the rows' records
  are written into).
- The ranks agree: the kernel waits on every rank of the group inside itself, so each decision reads what is the
  same on every rank, and the dispatcher's verdict is agreed over the TP group at a layer kind's first call.
- With `--monokernel` off vLLM's standard forward runs, and the route is never reached.
- `AKLR_DISABLE=deepseek_v41_mono_layer@1.0` turns it off.

## DeepSeek-V4.1-Flash's token-parallel step on vLLM

`vllm/models/deepseek_v41/tokpar/`, four ops and a route on the target's `DeepseekV4Model.forward` (vLLM 0.35.0,
`--monokernel`, TP4 on gfx950). At 24 and 48 rows (c4 and c8, DSpark k5) vLLM's mono decode has every rank repeat the
seams, norms and attention front of every row. On a step the ops serve, the residual stream stays token parallel from
the first layer to the last: rank r computes the seams of its own quarter of the rows, the sublayers' sums are
reduce-scattered to the rows' owners, and the rows every rank needs inside a layer (q's latent, the window records,
the FFN seam's output, which every rank norms for its MoE, an index source's normed input and qr for vLLM's selection)
go between the ranks inside its launches. What vLLM runs between two layers is row by row (the Engram gate, the DSpark
captures, the last post, collapse and norm), so each rank's other rows carry what no row reads. After the last norm,
one launch gathers the hidden state and the three captures through peer memory (`deepseek_v41_row_gather`), and the
step's output is vLLM's on every rank.

- `deepseek_v41_tokpar_layer`: a layer that does not index, deepseek_v41_mono_layer's computation on its own rows.
- `deepseek_v41_tokpar_front` / `_back`: an index source's K1 and K2 around vLLM's selection; the back's attention
  reads its keys from the top-k vLLM selected (no key table). The front stops at q_norm and the back runs wq_b on qr,
  which the front hands every rank for the selection anyway: q's latent no longer goes between the ranks inside K1,
  where its hop held wq_b (a front with wq_b measured 0.97x vLLM's K1 at 48 rows; the hop now lies under the
  selection).
- `deepseek_v41_row_gather`: the four tensors' own rows on every rank, one Triton launch.
- Whole step or none: the first layer's call decides for the step. It runs token parallel where every layer runs
  vLLM's mono decode on the step, both Engram projections were engram_kv's, the draft captures three layers'
  inputs, and the dispatcher serves every kind of layer of the step and the gather, agreed over the TP group at a
  kind's first call. Else every layer runs as before (the mono layer's route or vLLM's).
- Taken: the target's steps of 24 and 48 rows (c4 and c8 at DSpark k5), as the schema files list. Measured against
  vLLM's launches at 24 / 48 rows: a layer 1.10x to 1.22x / 1.23x to 1.33x, a front 1.10x (folded) and 1.13x / 1.51x
  and 1.62x, a back 1.10x (ratio 2) and 1.08x / 1.18x and 1.18x, the gather 2.11x / 1.60x one all_gather_into_tensor.
  e2e TP4 at AL 4.07, 8k/1k, on one node: c8 5868 -> 6194 tok/s/chip (+5.5%), P90 TPOT 2.86 -> 2.63 ms; c4, against
  the route at 48 rows alone, 4562 -> 4813 tok/s/chip (+5.5%), P90 TPOT 1.86 -> 1.76 ms; c1 and c16 at par. Not built
  for the draft's 40.
- `AKLR_DISABLE=deepseek_v41_tokpar_layer@1.0` (or `_front`, `_back`, `deepseek_v41_row_gather@1.0`) turns it off.

## DeepSeek-V4.1-Flash's step prep on vLLM (the target's and the DSpark draft's), routes with no op behind them

`vllm/models/deepseek_v41/step_prep/` (vLLM 0.35.0): what runs before the target's first layer and between the
target's sampling and the draft's first layer, in fewer launches, every byte written vLLM's. They change which of
vLLM's kernels run and how often, not what is written, so they have no contract and no `aklr validate`; they are
checked against vLLM's calls in their tests (`tests/plugins/vllm/test_deepseek_v41_step_prep.py`) and by running the
model.

- `uploads` (the target, eager): `prepare_inputs`' three `async_tensor_h2d` copies of the batch's arrays (request
  rows, logits' offsets, query offsets) are staged in vLLM's host buffers the GPU reads in place (`UvaBufferPool`)
  and written by one launch. A copy from pinned memory holds the stream for about 11 us on MI355X, the launch 4 us.
- `target_inputs` (the target, eager): `expand_idx_mapping`, `prepare_pos_seq_lens` and
  `combine_sampled_and_draft_tokens` as one kernel of a program a request (vLLM's three kernels as its parts).
- `swa_meta` (the target's four SWA groups and the draft's three, eager): the token-to-request map with the groups'
  sliding-window metadata, one launch of vLLM's `_decode_swa_meta_kernel` with a dimension of groups. A decode batch
  over vLLM's 32 rows (from c8 at k=5), which takes the rest of vLLM's build at eight launches a group, takes it
  too (up to 512 rows), compared with what that build writes but for the ragged entries past the rows' ends, which it
  copies from a tensor it never fills and which no kernel reads (as at up to 32 rows).
- `compressed_slots` (the target, eager): each `get_compressed_slot_mapping` (the compressed MLA groups' and the
  indexer's) as one launch, vLLM's kernel and the -1 fill of the rest of its buffer.
- `embedding` (inside the target's and the draft's graphs): the token embeddings in one launch from the whole table,
  which every rank keeps (1.3 GB for DeepSeek-V4.1-Flash, gathered from the ranks' shards once), where vLLM masks the
  ids to the rank's shard, gathers, zeroes the other ranks' rows and all-reduces: four launches, one a collective,
  which only adds zeros (a -0.0 comes out 0.0, as the launch writes it).
- `context_kv` (inside the draft's graph): the three draft layers take one MXFP8 quantization of the projected
  target rows; their K/V is one GEMM of the three layers' K/V rows (vLLM's AITER call at a layer's M, N and K, so the
  same kernel and sums) and one launch of the three layers' norms, rotations, fp8 quantizations and cache inserts,
  where vLLM launches a GEMM, a norm and an insert a layer and throws the GEMM's `wq_a` rows away; each byte is
  compared with vLLM's at the first call of each row bucket (the row count's bit length). Where they differ, each
  layer's context K/V goes in through vLLM's insert with the discarded query left unfilled. The projection's norm
  writes the speculator's hidden-state rows itself.
- `head_rows` (inside the target's FULL graph): the final norm and the mono layers' DSpark captures write vLLM's
  persistent rows of the capture's outputs (`ModelCudaGraphManager.hidden_states`, `aux_hidden_states`), so the
  capture's four copies into them at the end of the graph launch nothing. The mono layers' `_run_layers` route takes
  the capture's rows from `step_prep.head_rows.capture_rows`.
- `inputs` (the draft, eager): the three KV cache groups' `prepare_dflash_inputs`, one launch of vLLM's own Triton
  kernel with a dimension of groups (`kernels.py`).
- Each eager launch is compared with vLLM's calls byte by byte at its first call of a shape; vLLM's run where a byte
  differs. What a route holds back runs as vLLM runs it, in vLLM's order, as soon as anything else comes between.
- A prompt's step is vLLM's in `target_inputs` (a batch with prefills) and `compressed_slots` (more tokens than the
  requests' verifies have rows), the final norm is `head_rows`' only inside vLLM's `capture_model`, and the context
  layers are checked once a row bucket: a prompt's step has a shape no step had before nearly every time, and a check
  waits for the device, so the GPU then idles while the host finishes the step's prep, and the other ranks wait for
  the slowest at the first collective (up to 8 ms of an 8192-row step). e2e TP4 at AL 4.07, 8k/1k, on one node: c48
  12580 -> 12713 tok/s/chip (+1.1%), P90 interactivity 119.3 -> 121.9 (+2.2%); c16 8713 -> 8747 (+0.4%), P90 at par.
  The benchmark at fixed lengths runs a server either in waves (the requests start and finish together) or staggered
  (requests always waiting), 7% / 10% apart at c16 / c48, with and without the change: these are servers in waves
  (median TTFT at c48 665 ms, 819 ms staggered).
- No choice reaches a collective but the embedding's, which takes the all-reduce away: the ranks decide it together,
  once, at its first call outside a CUDA graph capture (vLLM's profile run, before the KV cache is sized), each step
  agreed over the TP group: that every rank allocated the table, then that every rank's launch leaves vLLM's bytes,
  all-reduce included, for every id of the vocabulary and ids outside it.
- `AKLR_DISABLE=<ROUTE_ID>` turns a module off: `deepseek_v41_target_uploads@1.0`, `deepseek_v41_target_inputs@1.0`,
  `deepseek_v41_target_swa_meta@1.0` (the target's groups), `deepseek_v41_swa_meta_rows@1.0` (batches over 32 rows),
  `deepseek_v41_compressed_slots@1.0`, `deepseek_v41_embedding@1.0`, `deepseek_v41_draft_context_kv@1.0`,
  `deepseek_v41_draft_context_layers@1.0` (the layers' one GEMM and one insert), `deepseek_v41_target_head_rows@1.0`,
  `deepseek_v41_draft_inputs@1.0`, `deepseek_v41_draft_swa_meta@1.0` (the draft's groups).

## DeepSeek-V4.1-Flash's Engram projections on vLLM

`vllm/models/deepseek_v41/engram_kv/`, an op (`deepseek_v41_engram_kv@1.0`) and two routes on vLLM 0.35.0's ROCm
Engram (`models/deepseek_v41/amd/engram.py`, `RocmEngram`), TP4 on gfx950 with `--monokernel`. vLLM runs about
sixteen launches at each of the two Engram layers (1 and 14): the all-gather of the staged rows, the rank's shard of
the MXFP8 wkv GEMM, the gate's partial sums, their all-gather and the gate's finish. The projection reads only the
step's hash ids, so the op runs both layers' at the model's prologue, once the second layer's rows are staged
(`Engram.prepare_embeddings`), in one Triton launch a rank: pushers quantize the rank's rows (vLLM's MXFP8 activation
quant) into every peer's uncached buffer, the GEMM programs sum the rank's own slice while those land, then the
peers', and put their bf16 columns to every peer; every rank keeps both layers' whole outputs. Each layer's
`Engram.forward` then runs vLLM's own unsharded gate (the base `Engram._post_wkv`, one launch, no exchange) on its
kept output.

- Taken: steps of 1 to 48 tokens. Measured 2.5x vLLM's two all-gathers and GEMMs at 6 tokens (28 us against
  70 us), 1.2x at 48; the gate's partial sums, their all-gather and its finish are saved on top. In a c1 step
  (DSpark k5) the two layers' 14 Engram kernels (about 95 us) become 3 (about 46 us); e2e TP4 at AL 4.07, 8k/1k,
  c1: 1102 -> 1114 tok/s/user, 2207 -> 2222 tok/s/chip (four runs each); c8 at par.
- Numerics: vLLM's quant and dot (`tl.dot_scaled` on the e4m3 values and their E8M0 codes, float32 sums), bit for
  bit vLLM's GEMM on the checkpoint's weights at 1 to 48 tokens; at 8 tokens and fewer vLLM's tiny-M kernel sums in
  another order, so on other weights a few outputs of thousands are a bf16 rounding apart. The unsharded gate sums
  each token's dim in one program where the sharded one adds four ranks' partial sums: about five outputs in a
  million are a bf16 rounding apart, each as far from a float64 gate as vLLM's.
- Left to vLLM: sequence parallelism, a DP-sharded or offloaded table, a model's own column gather, a projection
  other than the row-major 32 x 32 block-scaled MXFP8 GEMM, a TP group other than four, and steps of more tokens.
- The ranks agree: the kernel waits on every rank of the group inside itself, so each decision reads what is the
  same on every rank (the model's configuration and its two Engram layers', agreed at the first step that gets to
  them, the step's tokens, and the dispatcher's verdict, agreed at a key's first call).
- With `--monokernel` off vLLM's standard forward runs, and the routes are never reached.
- `AKLR_DISABLE=deepseek_v41_engram_kv@1.0` turns it off.

## DeepSeek-V4.1-Flash's DSpark draft base logits on vLLM

`vllm/models/deepseek_v41/draft_head/`, an op (`deepseek_v41_draft_head@1.0`) behind the draft Markov split's
route (`draft_markov_split/api.py`). vLLM gathers the draft steps' rows, runs the final RMSNorm and the bf16 LM head
GEMM over the rank's 32320 x 5120 vocabulary rows (331 MB read a step); the op does the three in one Triton launch on
a copy of the rank's head rows times the norm's weight in FP8 E4M3 at a float32 scale a row (165 MB), made at the
first eager call it serves and agreed by the TP ranks (out of memory on any rank: none uses it).

- Only the draft's proposals change: the target verifies with its bf16 head, and the Markov steps draw a sampled
  request's tokens from the very logits its draft logits cache keeps for the rejection sampler. The copy's logits are
  31.5 dB SQNR from the bf16 head's (SGLang's MXFP8 32 x 32 copy, on by default there: the same); real acceptance
  (block rejection, gsm8k) 3.963 -> 4.001.
- Taken: 5 to 25 rows (1 to 5 requests), where the Markov split's fused steps serve; 1.65x at 5 to 15 rows, 1.28x
  at 20 to 25. c1 e2e TP4: P90 interactivity 1237.8 -> 1252.3 tok/s/user.
- Left to vLLM: a request count before its Markov check agreed, graphs captured before the copy exists, a head or
  norm the op does not take, and the dispatcher's declines.
- `AKLR_DISABLE=deepseek_v41_draft_head@1.0` turns it off.

## DeepSeek-V4.1-Flash's prefill all-reduces beside the layer's work on vLLM, a route with no op behind it

`vllm/models/deepseek_v41/prefill_overlap.py` (vLLM 0.35.0, MI355X TP4). A decoder layer of a prefill step sums
two partials over the TP group, wo_b's and the MoE's, `[rows, 5120]` bf16 each; vLLM runs each in line, through
RCCL from 6554 rows (past aiter's 64 MiB cap): 1.6 ms each at 16384 rows, some 40% of a layer, with the compute
units idle. Under vLLM's SWA bounded replay the first 20 layers run on every row of a step. From 8192 rows
(`MIN_ROWS`) the route runs a layer's attention as vLLM does, then the rest by chunks of about 4096 rows
(`CHUNK_ROWS`): wo_a and wo_b of every chunk, then each chunk's FFN seam and MoE, every chunk's two sums through
vLLM's RCCL communicator on a side stream while the layer's stream runs the next chunk's work. It changes when
vLLM's kernels run and on how many rows, not which, so it has no contract and no `aklr validate`; it is checked
against vLLM's layer in its tests and by running the model.

- Measured in one server (MI355X x4, DSpark k5, `--monokernel`), the route turned off and on between runs: prefill
  bursts of 8192-token prompts, 16384-row steps 186 -> 167 ms (88k -> 98k prompt tokens/s), 8192-row steps 126 ->
  121 ms (TTFT). e2e on one node (8k/1k, warm JIT cache, a fresh server each, two of each), AKLR on without and
  with the route, tok/s/chip and P90 interactivity (tok/s/user): c48 12093 / 10740 -> 12738 / 12704 and 116.7 /
  113.5 -> 123.2 / 123.3 (the 10740 with three FlyDSL builds during the run; the warm-up c48 runs before them,
  11924 / 11942 -> 12492 / 12531); c16 8413 / 8404 -> 8762 / 8691 and 249.2 / 249.4 -> 262.2 / 259.0; c8 6044 /
  6132 -> 6265 / 6264; c4 and c1 alike (c1 TTFT 127 / 124 -> 122 / 122 ms). gsm8k with 50 shots (prompts of 33k
  to 43k characters), 16 at a time, strict-match 0.9757 -> 0.9735 (5 questions lost, 2 gained); 5 shots, 8 at a
  time, with the route 0.9742.
- Chunks: each costs the MoE another pass over its experts' weights (by chunks on one stream a 16384-row step is
  205 ms). Three or four chunks a 16384-row step served best, five gained 1% and six lost 12%; the MoE by fewer
  chunks than the projections gained nothing, nor 2048-row chunks. aiter's custom all-reduce on the side stream (the
  float32 sum, vLLM's under 64 MiB) gained nothing: it takes compute units from the layer's work.
- Not vLLM's bit for bit. The sums: RCCL's order of an element's four terms depends on the message's size and the
  element's place in it, so vLLM's own sum of a row differs between step sizes. On 16384-row steps of the server
  (every layer, rank and step of a burst), a chunk's RCCL sum against vLLM's whole one: 34% of the elements differ,
  relative L2 3.2e-3; vLLM's own sum of the same chunk (aiter's, a step under 6554 rows) 32% and 2.9e-3. The
  chunked wo_a and wo_b, and the residual the seam writes, are bitwise vLLM's; the seam's float32 mixes are 1e-7
  apart and 0.0014% of its bf16 layer inputs a step apart (its kernel sums by the call's rows); the MoE's outputs
  on the same input are 0.005% apart (a few router near-ties, up to 0.034%).
- Left to vLLM: steps of fewer rows, CUDA graph capture and piecewise graphs, the first layer, sequence
  parallelism and MegaMoE, a seam that is not aiter's fused one with the norm folded in (gfx942's), TP 1 and a TP
  group without vLLM's RCCL communicator. Every decision reads what the ranks have alike, so they call the same
  sums in the same order.
- Tests: `tests/plugins/vllm/test_deepseek_v41_prefill_overlap.py`, vLLM's layer written with stand-ins exact row by
  row and a side stream that runs only when waited for, against the route's, bit for bit.
- `AKLR_DISABLE=deepseek_v41_prefill_overlap@1.0` turns it off (it has no contract: the id names it for that
  alone).

## vLLM's MXFP4 experts told their padding (DeepSeek-V4.1-Flash at TP4)

`vllm/layers/fused_moe_experts.py` (vLLM 0.35.0). vLLM pads each rank's expert intermediate size to aiter's
alignment with zeros (DeepSeek-V4.1-Flash at TP4: 2304 / 4 = 576 columns an expert, stored as 640), but tells aiter
no padding on bias-less W4A16 experts: told, the FlyDSL stage 1 of the AITER it serves on (stack.json's 1bba3f6f)
leaves the padded columns unwritten (ROCm/aiter#6598, open). So aiter, and the schemas before this, read and compute
the padding, a tenth of the experts' weights. `fused_moe@1.0` takes it as the optional attr `intermediate_pad`
(aiter's argument: the last columns of each expert's gate rows, up rows and w2 columns, zero; the bench draws them
so, `ZeroTailsDistribution`), and DeepSeek-V4.1-Flash's TP4 schemas take 64: stage 1 bounds an expert's w1 buffer
before its padded rows and stage 2 reads w2's padded K lanes past its view, zeros with no memory traffic. The padding
cannot reach the op through aiter, since a call the provider declined would reach that stage 1; the route takes
`rocm_aiter_fused_experts` from `AiterExperts.apply` instead and hands the call to the op told the padding. A call
the op declines goes back to vLLM, which tells aiter no padding as before.

- Left to vLLM: unpadded experts (aiter's call, which the provider serves), a bias, an expert mask, MoRI's fields,
  activation scales, a shared expert fused in, DeepSeek-V4.1's opt-in a4w4 weights (gate and up separated), other
  activations, a padded hidden size, and every call the op declines (the DSpark draft's experts, rows no schema
  takes).
- Measured with `python -m aklr validate` on one MI355X, against aiter computing the padding: decode 1.148 to 1.186
  at 54 to 126 rows (the schema computing it, 1.069 to 1.095) and 1.106 to 1.134 at 132 to 288, rows aiter's before
  (1.031 to 1.055 computing it); prefill 1.123 to 1.189 (1.093 to 1.134). Prefill's outputs are bitwise those
  computing the padding; decode's differ from them as two runs of either do (bf16 atomics). e2e on one node (8k/1k,
  DSpark k5, `--monokernel`, warm JIT cache, a fresh server each, off on on off, runs with a FlyDSL build left out),
  the mean of each side, tok/s/chip and P90 interactivity (tok/s/user): c16 8707 -> 8890 and 259.8 -> 265.1, c48
  12700 -> 13021 and 123.0 -> 125.7. gsm8k (5 shots, 16 at a time) strict-match 0.9742 -> 0.9712 (7
  questions lost, 3 gained).
- Tests: `tests/plugins/vllm/test_fused_moe_experts.py` (the calls taken and left), the contract's in
  `tests/plugins/aiter/provider/fused_moe/test_contract.py`, the distribution's in
  `tests/core/contract/test_zero_tails.py`.

## Validation and tests

Validation (`python -m aklr validate`) checks each kernel with four validators, each run on its own:

- audit: checks the kernel code against the rules, for example that it keeps no state between calls and does not modify read-only inputs.
- bench: draws several sets of inputs from the contract, and compares the kernel's results with the reference for correctness and with the baseline for performance. After a PR merges, CI writes these results into its JSON files; at runtime, only kernels that passed and are faster than SGLang are used.
- sanitize: checks compiled kernels with dynamic and static sanitizers — [rocJITsu](https://github.com/ROCm/rocm-systems/tree/develop/emulation/rocjitsu) replays launches to catch LDS races (including value-aware write-after-write) and register hazards, and `rj_waitcheck` checks code objects statically for missing `s_waitcnt` hazards. Each check is `clean`, `rejected` (fails validation), or `unchecked` (fails nothing, e.g. when a tool is missing or cannot run a launch).
- verify: runs [Volta](https://github.com/francois141/ptx_verifier) symbolically on compiled ISA to check LDS read-write races, barrier epochs, pending register reads, and LDS/global bounds. Each rule is `proved`, `rejected` (fails validation), or `unchecked` (fails nothing; LDS write-after-write conflicts are left unchecked for `sanitize` to decide).

Install the pinned `sanitize` and `verify` tools with `bash .github/scripts/install_validation_deps.sh <prefix>` and put `<prefix>/bin` on `PATH`; without them both validators leave paths unchecked.

In CI, audit always runs, and bench, sanitize and verify need the PR to carry the `ci:gpu` label (a push to main always qualifies). Validation does not run the model, so it does not check routes: check a route by running the model with the plugin on (step 7 of the plugin tutorial).

Unit tests:

- The small inputs in `tests/plugins/sglang/cases.py` feed the shared tests in `tests/plugins/aiter`.
- `tests/plugins/sglang/test_hook.py` covers hooking, version checks, fallback, and exiting the process when start-up fails, and automatically checks every route: its target exists, has the same parameters, and is not replaced by another route.
- `tests/plugins/sglang/test_monokernels.py` covers when the monokernel specs register and which servers get the flag from AKLR, and checks them against the installed SGLang.
- `tests/plugins/sglang/speculative/` covers which draft tails and verify graphs keep their shards and when they are gathered, and checks their results against SGLang's own on a GPU.

## Enabling the plugin and upgrading SGLang

With AKLR installed, SGLang loads the plugin at start-up; `AKLR_SGLANG_PLUGIN=1` hooks the routes and registers the monokernel specs, which also need `--enable-amd-monokernel`: AKLR passes it for no model. `AKLR_DISABLE=<contract id,...>` disables the listed ops; `AKLR_DISABLE=1` disables AKLR entirely.

To see which routes and ops a run actually reaches, set `AKLR_TRACE=plugin` (the vLLM and sglang routes), `AKLR_TRACE=op` (every op dispatch, including the ops aiter calls) or `AKLR_TRACE=all` (both). Each process logs each distinct call once, served or fallen back:

```
[aklr plugin] pid=<pid> framework=<vllm|sglang> target=<hooked function> route=<route function> result=<served|fallback> reason=<FallbackReason|->
[aklr op] pid=<pid> contract=<contract id> scenario=<schema name|-> point=<axes|-> result=<served|fallback> kernel=<language:schema name:hash|-> reason=<FallbackReason|->
```

A vLLM route declared for several names of one function (aiter's compatibility module paths) shares one hook, so its `target` lists them all, comma-separated.

- The ops AKLR actually ran: `grep '\[aklr op\].*result=served'`.
- The calls AKLR did not serve, and why: `grep 'result=fallback'`, then read `reason`.

A CUDA graph replay runs no Python and logs nothing: the graph replays the kernels its capture logged.

Only official SGLang releases are supported, and the development build a model's image ships (Kimi-K3.1-Pro's `0.5.24.dev809`): a route declared only for such builds is tested on that image, not on CI's release. To upgrade:

1. Install the new release and run `test_hook.py` and `test_monokernels.py`: they list the routes and specs to adapt.
2. Adapt each, and check it by running the model (step 7 of the plugin tutorial; a spec with `--enable-amd-monokernel`).
3. Add the new release to each route's `versions`, and to each spec's releases in `monokernels.SPECS`.
