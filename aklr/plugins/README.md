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
│       └── dspark/           the ops of DSpark's decode step (dspark_*); api.py's verify logits, verify tail, target end and step boundary routes call them
├── vllm/                     the vLLM plugin (AKLR_VLLM_PLUGIN=1)
│   ├── __init__.py           entry: hooks the routes in each worker once its device is bound
│   ├── hook.py               @vllm_route wraps the function a vLLM function looks up at run time
│   ├── stack.py              runs each vLLM step from a CPython frame chunk of its own
│   ├── layers/               routes from vLLM's layers to aiter's functions, mirrors vLLM's model_executor/layers/
│   └── models/               routes from the model files vLLM runs uncompiled, mirrors vLLM's models/
│       └── muse_spark/       Muse Spark on ROCm (vLLM's models/muse_spark/amd)
└── aiter/                    AKLR on aiter's side (aiter/README.md)
    └── provider/             AKLR as a kernel plugin of aiter: its ops, one package per op family
        └── <op>/             contract.py, api.py, reference.py, baseline.py, impls/, and selector.py, which selects the calls of aiter's routed ops
```

## aiter's kernel plugin interface

aiter routes some of its public functions through its kernel plugin interface (`aiter.plugin`, RFC ROCm/aiter#7240): before running its own kernel, aiter asks each enabled provider whether it serves the call. `aklr/plugins/aiter/provider` is AKLR's provider, declared by the `aiter.plugins` entry point. It replaces no function: aiter keeps the call, and the provider answers from AKLR's dispatch table without running anything.

- sglang and vLLM call aiter's functions and nothing under `aklr/plugins/aiter`: aiter reaches AKLR through this provider, and runs its own kernel for a call the provider declines. A route replaces a framework segment that calls aiter only where its op fuses the framework's own work into the same launch (Muse Spark's pre-expert RMSNorm into its experts).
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
- `kimik3/`: Kimi-K3 MXFP4 at TP8 on SGLang 0.5.23 and 1.0.0, and Kimi-K3.1 on 1.0.0, two AKLR layer ops: a KDA layer's attention up to o_proj, and every MoE layer from o_proj on;
- `qwen38_flash_next/`: Qwen3.8-Flash-Next (SGLang's Qwen4-Exp) on gfx950, TP 1: a NEXTN verify step of one or two requests as 13 launches of four AKLR layer-group ops, and the MTP draft's steps as one more op;
- `deepseek_v41_flash/`: DeepSeek-V4.1-Flash on gfx950, TP4, a DSpark verify step of up to 48 rows and the DSpark draft's stages: a decoder layer as one launch or as two of AKLR's layer ops (K1, K2), the index sources' K2i ops between them (below).
- `deepseek_v4_pro/`: DeepSeek-V4-Pro on gfx950, TP8, a DSpark verify step of up to 84 rows: SGLang's own forward with the small kernels around its GEMMs and attention fused (`glue/`, below). V4-Pro shares V4.1-Flash's HF architecture: SGLang routes the steps of the member whose `model_type` matches (`family.py`).

DeepSeek-V4.1-Flash (`deepseek_v41_flash/`), on SGLang 1.0.0 (`lmsysorg/sglang:v1.0.0-rocm10-mi35x`):

- Start: on only with `--enable-amd-monokernel`, `SGLANG_PLUGINS=aklr` and DSpark; the daily 8K/1K e2e recipe (`serving.dsv41flash-fp4.json`) does not pass the flag. Every routed width must be served: where AKLR serves no K1 or K2 of some kind of layer at one (a schema file not measured yet, `AKLR_DISABLE=<contract>`), start-up stops after the load and names the op and the rows. Within a served width a step leaves to SGLang only what AKLR serves no kernel of, as the start logs: the owed mHC post (SGLang's `hc_post` before a K1 that does not fold it), token parallelism (a width whose launches AKLR serves only not token parallel), a KV source's compressor, and the indexer's top-k where K2i is not served.
- Runs: TP4 verify steps of 6 rows a request up to 48 rows and the draft's stages (5 rows a request up to 40), the MXFP4 experts with the shared one fused (aiter), the V4 paged SWA and compressed caches as SGLang 1.0.0 holds them. A layer of a step of at most 16 rows that is not token parallel is one launch (`deepseek_v41_flash_layer`; an index source on a step of one request `deepseek_v41_flash_index_layer` / `deepseek_v41_flash_compress_index_layer`, its top-512 selected in it); else K1 (`deepseek_v41_flash_attn_front` and its index-source forms) and K2 (`deepseek_v41_flash_attn_ffn`, `deepseek_v41_flash_index_attn_ffn`), with K2i (`deepseek_v41_flash_index_walk_plan`, `deepseek_v41_flash_index_logits` and SGLang's top-k) between them on an index source. The head's combine and an Engram layer's gate take the owed post (`deepseek_v41_flash_post_combine`, `deepseek_v41_flash_post_gate`). A one-request verify graph's head takes it with everything up to the accept (`deepseek_v41_flash_target_end` / `deepseek_v41_flash_target_tail`, the target's end below). A layer's MoE partials and a sharded FFN seam pass on into a layer of one launch only. The draft's base logits are SGLang's, and the draft's sampling where the Markov block op does not take it (next).
- The sampled draft's Markov block (`deepseek_v41_flash_markov_block`, wired in `draft.py`): offered through SGLang's draft sampler entry (`model.__dict__["_megakernel"]`'s `draft_sampler`), it takes a sampled DSpark draft's block of 1 to 4 requests with markov_w2 sharded with an unpadded vocabulary and the sharded accept (SGLang's defaults at TP4): each step's bias GEMV, step logits, Gumbel-max pick and the ranks' bests swapped through peer memory, every step in one launch of a HIP code object (two launches a step where its workgroups would not all be resident), the tokens SGLang's `draft_markov_block` draws. When SGLang binds the sampler (before its graphs), the ranks agree on the batch sizes AKLR serves and call the op once at each; a greedy draft, another head, a padded vocabulary, a batch size AKLR does not serve, or a GPU other than MI355X (the schema's only target) keep SGLang's block.
  - A captured 5-row draft graph's start is one launch (`deepseek_v41_draft_head`, wired in `models/deepseek_v41` and enabled by `draft.py` via `enable_draft_head` / `take_draft_head`): the attention metadata, 16 B-aligned row values and broadcast token embeddings in one HIP code object launch.
  - A captured draft graph's end is one launch where AKLR serves `deepseek_v41_flash_draft_tail` at its rows (one request of 5, four ranks): the last stage's owed post with the head's combine, the draft's norm, the base logits, the Markov block and the ids to verify. The forward leaves the first unwritten to the sampler (`DraftTail`), whose step launches the op; a greedy draft's token comes from a bound of every base logit by the op's own 6-bit copy of the LM head (129 MB a card) and the exact bf16 logits of the rows that can be the best, a sampled one from every row. The step logits of a request at temperature 0 are not written, as SGLang allows a draft sampler. The norm has to be SGLang's plain `RMSNorm` on aiter and the head's product `torch.matmul` in bf16; else, and at an eager step, the launches stay as they are.
- Engram (AKLR's own kernels, not sgl-amd-mono's): a verify step's head is one launch (`deepseek_v41_flash_verify_head`, Triton): the tokens' embeddings broadcast to the mHC streams and every Engram layer's rows of this rank's shards, hashed as SGLang's EngramHasher hashes a verify step, the tables read where SGLang placed them (host memory included); one all-reduce then reassembles the rows. A step of at most 16 rows projects them through every Engram layer's wkv in one launch a rank (`deepseek_v41_flash_engram_kv`, a HIP code object: each rank its slice of the output columns, exchanged through a peer buffer, in place of the sliced GEMMs, the all-gather and the copy into columns). A captured verify graph of one request starts with one launch in place of these and of its metadata's (`deepseek_v41_flash_verify_start`, a HIP code object, issued where SGLang makes the graph's metadata): the metadata, the embeddings and the projections, each rank looking up its own hash columns and sending the rows and the projected columns through a peer buffer, with no all-reduce between; its row values lie on 16 B rows, which the layers read without a copy. Where one is not served (a packed verify, more rows, an unplaced table or weight layout) SGLang's embedding, hash and gathers, and the sliced GEMMs and all-gather, run instead.
- The kernels have no measurement yet, so AKLR serves them only with `AKLR_MIN_SPEEDUP=0`, or with `AKLR_MEASURED_DIR` on the files a `validate` run measured.
- The kernels are sgl-amd-mono's DeepSeek-V4.1-Flash launches at `48b650ef` (Apache-2.0, with sgl-amd-mono#221's items 3, 5, 6, 9 and 10), formerly vendored here, ported as AKLR ops: their sources are in the schema files, each ported one naming its sgl-amd-mono file and keeping that file's notices (ROCm/ATOM's, vLLM's, sgl-project/sglang#43984's) and its package's.

Kimi-K3 (`kimik3/`), on SGLang 0.5.23 (`lmsysorg/sglang:v0.5.23-rocm10-mi35x`) and 1.0.0 (`lmsysorg/sglang:v1.0.0-rocm10-mi35x`, whose KDA state it reads where 1.0.0 keeps it):

- Start: on only with `--enable-amd-monokernel` passed, as for every spec (Rules, below); the daily 8K/1K e2e recipe does not pass it. The image ships sgl-amd-mono, so the server needs `SGLANG_PLUGINS=aklr`: with both plugins loaded, start-up stops and asks for one. Where AKLR does not serve `kimik3_post_attn` for every layer variant at a routed width (a schema file not measured yet, `AKLR_DISABLE=kimik3_post_attn@1.0`), start-up stops after the load and says so.
- Runs: DSpark's verify steps of one request (8 rows: `--speculative-dspark-block-size 7`), TP8 (decode context parallelism accepted: the recipe's `--dcp-size 8`), the aiter backend, `SGLANG_AITER_K3_OPT=1`, SiTU experts of MXFP4 weights on MXFP8 activations (`AITER_SITUV2_A8W4=1`). Each layer with the latent MoE is one launch a rank from o_proj on (`kimik3_post_attn`); a KDA layer's attention up to o_proj is one launch (`kimik3_kda_front`) where the step is a chain verify in ReplaySSM ring mode (`--enable-linear-replayssm-spec`) and the stream entering the layer is written. The full-attention layers' attention, layer 0, the embedding, the final read, the head, the draft model, prefill and every other step (two requests and more) run SGLang's code, with AKLR's routes on it.
- Needs `kimik3_post_attn` served for every layer variant (the bank rows a layer reads, and whether it started a block: 15 schema files an op), else start-up stops and says so. A layer whose `kimik3_kda_front` is not served, or a step that is not a chain verify as that op runs one, keeps SGLang's attention inside the step; each rank logs which once (`Kimi-K3 monokernel: kimik3_kda_front ...`).
- The kernels have no measurement yet, so AKLR serves them only with `AKLR_MIN_SPEEDUP=0`, or with `AKLR_MEASURED_DIR` on the files a `validate` run measured.
- Kimi-K3.1 (`KimiK31ForConditionalGeneration`, SGLang 1.0.0 only: `SPEC_K31`): `kimik3_post_attn` on its MoE layers, in DFLASH's 5- or 10-row verify steps (one or two requests at `--speculative-dflash-block-size 5`; SGLang routes a step by its rows), its daily recipe's KV offload (`--enable-hierarchical-cache`) accepted. `kimik3_post_attn` has a schema file a variant at 5 and 10 rows; `kimik3_kda_front` has none for it: SGLang 1.0.0 on gfx950 merges the KDA in-projections, which the op does not read, so it leaves every KDA layer to SGLang. Its full-attention layers are DSA ones (an indexer), whose attention stays SGLang's, `kimik3_mla_front` included. Its daily e2e recipe does not pass `--enable-amd-monokernel` either.
- The kernels are sgl-amd-mono's Kimi-K3 launches at `219f40be9` (Apache-2.0) ported as AKLR ops, not vendored: their sources are in the schema files, each naming its origin and its changes (the routed experts' inputs in MXFP8, SGLang 0.5.23's two in-projection weights and state pools, the epoch moved on by the launch). On FlyDSL 0.5 (the stack's AITER) their launches go through the launch cache of AKLR's builder (`aklr/core/jit/flydsl_cache.py`), which traces a launch at its first call only.

Qwen3.8-Flash-Next (`qwen38_flash_next/`), on SGLang 1.0.0 (`lmsysorg/sglang:v1.0.0-rocm10-mi35x`):

- Start: on only with `--enable-amd-monokernel` and `SGLANG_PLUGINS=aklr`, as for every spec. Where AKLR does not serve one of the launches at a routed width (a schema file not measured yet, `AKLR_DISABLE=<contract>`), the steps of that width run SGLang's forward (the draft's: its draft forward), and the start logs which and why: `AKLR_DISABLE` with the five contracts is the monokernel's off arm on the same command line.
- Runs: NEXTN target verify steps of one or two requests x 4 tokens (topk 1), TP 1, bf16 KV and index keys, the MXFP4 experts with the shared one fused (aiter), stored at aiter's padded 768 or at 640 (`SGLANG_AITER_K3_OPT=1`; each a schema file of its own), as 13 launches: `qwen38_verify_entry` (the token and PLE n-gram embeddings and layer 0), `qwen38_verify_ple_layers` (layer 1's PLE and layers 1-3), `qwen38_verify_layers` ten times (3 Gated DeltaNet layers and a QSA layer each) and `qwen38_verify_last_layers` (the same, then the model-level hyper-connection mixer). The MTP draft's extend and decode steps of one or two requests are one launch each (`qwen38_mtp_draft`), keeping SGLang's own bf16 lm_head. Prefill and steps of three requests or more run SGLang's code, with AKLR's routes on it. A verify writes no recurrent state: each draft token's GDN, PLE and n-gram state goes to SGLang's verify scratch, row r for request r. `SGLANG_AMD_MONO_CHECK=1` compares each eager verify step with SGLang's own forward (`check.py`).
- The kernels have no measurement yet, so AKLR serves them only with `AKLR_MIN_SPEEDUP=0`, or with `AKLR_MEASURED_DIR` on the files a `validate` run measured.
- The kernels are sgl-amd-mono's Qwen3.8-Flash-Next launches at `968a59aa` with the PRs that AKLR's vendored copy carried (sgl-amd-mono#297, #163, #204, #298, #164-#170, #272), Apache-2.0, ported as AKLR ops, not vendored: their sources are in the schema files, each naming its origin and its changes (the pointers as the launch's arguments, the epoch moved on by the launch, the row strides as arguments, 2 requests x 4 rows, the 8-row MoE down in groups of 7 expert slots, the experts' strides of either stored intermediate size).

Rules:

- On only when all hold:
  - `--enable-amd-monokernel` is passed;
  - `AKLR_SGLANG_PLUGIN=1` (the routes' switch too), and not `AKLR_DISABLE=1`;
  - the SGLang release is one the spec lists in `SPECS` (`monokernels/__init__.py`);
  - SGLang does not load sgl-amd-mono too;
  - AKLR serves the layer's op: a validated kernel measured faster than SGLang.
- sgl-amd-mono: SGLang runs one monokernel plugin. With both loaded, `--enable-amd-monokernel` on a model AKLR covers stops start-up and asks for one: `SGLANG_PLUGINS=aklr` or `SGLANG_PLUGINS=sgl_amd_mono`. SGLang's ROCm images ship sgl-amd-mono, so AKLR's monokernels need `SGLANG_PLUGINS=aklr` there.
- Package: the files of any op package (`contract.py`, `reference.py`, `baseline.py`, `api.py`, `impls/`), plus `spec.py` (the `MonoSpec`) and, for a model with a draft, `draft.py`.
- No route, no patch: where the spec interface does not reach (the LM head, the draft's steps), the spec wraps methods of the model object it builds. DeepSeek-V4.1-Flash's DSpark step attention metadata and the committed KV into its draft stages are ops of `models/deepseek_v41` (below), whose routes serve the spec's steps as they serve SGLang's own forward.
- `deepseek_v4_pro/` has no layer launches: its spec runs SGLang's forward with the glue (`deepseek_v4_pro/glue/`) routed into it. Each piece routes SGLang functions at build and acts only inside a step the spec serves (the metadata pieces: a step whose `shape_key` SGLang routes to it). As sgl-amd-mono's glue does (sgl-amd-mono#95), each piece checks itself once at start-up: its first eager call runs SGLang's code on the same input too, and the piece stays on only if the two agree on every rank (bitwise for the integer and same-code pieces, within 1 bf16 ulp for those that sum in another order); else, or where its kernel does not build, SGLang's code runs (`V4-Pro glue <piece>: ...` in the log). Its kernels (`deepseek_v4_pro/gfx950/`) are HIP built by SGLang's `load_jit`, and one FlyDSL GEMM.
- Fallback: a setup the spec cannot run stops start-up with the reason; prefill, and a layer at a batch size no kernel serves, run SGLang's code. Within a step, a layer launch that falls back raises (a captured CUDA graph cannot fall back); the head, the embedding and the draft entry fall back to SGLang's code.
- Imports: a monokernel package may import public names from `layers/`, `models/` and `speculative/`, never the reverse.

## Rules for steps around SGLang's speculative decoding

A step here is an `around` route: it changes when SGLang's own kernels run, not what they compute. A step with no op behind it has no contract and no `aklr validate`; it is checked against SGLang's own function in its tests and by running the model. DSpark's steps are the op package `speculative/dspark/`'s: its `api.py` holds the `@api` functions of its ops (contracts `dspark_*`, their baselines SGLang's own kernels, validated as any op), then the routes that call them in four sections, the verify logits, the verify tail, the target's end and the step boundary; where an op falls back, the step runs SGLang's code.

- The verify logits (`speculative/dspark/api.py`; DSpark's verify logits on a vocabulary split over TP ranks, SGLang 1.0.0): SGLang's target verify all-gathers the whole `[rows, vocab]` logits and casts them to float32 at every step, and a static verify graph whose accept is the fused greedy tail only takes their row argmax. The graph keeps the rank's shard and takes the best of the ranks' bests in `torch.argmax`'s order, NaN first and the lowest index among equals (`shard_argmax`), in one launch a rank where the TP group is torch.distributed's default group (`dspark_shard_argmax`, a FlyDSL kernel for gfx950: a workgroup a row puts its shard's best to every rank's exchange buffer, peer memory the kernel's sources allocate and map at its first call, tagged with the row's call count, and takes the best of the group's), leaving SGLang's logits buffer unwritten; after a replay whose step is not the graph's own greedy accept (a sampled row, logprobs, a watermark, an accept that is not folded), the shards are gathered into the buffer before anything reads it.
  - On for a DSpark static verify graph with the fused accept tail at every batch size (`SGLANG_DSPARK_FUSED_ACCEPT_TAIL`, which `models/deepseek_v41` turns on for DeepSeek-V4.1-Flash) and no `SGLANG_DSPARK_SIMULATE_FOLD`, a head of one bf16 weight (not gfx1250's aiter head nor a megakernel's verify head), no logit scale but 1, soft cap or bias, TP without DP attention, no worker that defers the gather or keeps the shards itself, and none of SGLang's observers of the verify logits.
  - The eager runs before each graph's capture call `dspark_shard_argmax` at its rows as the group, since an op first called inside a capture falls back there (every rank makes the eager runs at the same rows in the same order; its first call makes its peer buffer, a collective outside a capture); a graph whose rows it does not serve, or whose TP group is not the default group, gathers the shards into its buffer itself, in the graph, and takes SGLang's argmax of it.
  - A setup it does not take runs SGLang's code, decided at the first captured graph; a graph that cannot follow the ones before it stops the start rather than serve logits nobody gathered.
- The verify tail (`speculative/dspark/api.py`; the tail of DSpark's static verify graph, SGLang 1.0.0): after the target's argmax, SGLang's static greedy epilogue (`DsparkVerifyEpilogue.run_static`) launches five small kernels: the fused accept tail, the block accept lengths' copy, the engram history commit and the future relay's two scatters, each a graph node of a few bytes a request. The step launches one op instead (`dspark_verify_tail`), each output into SGLang's buffer, then SGLang's draft-KV commit runs as `run_static` runs it.
  - On where the step is the static greedy accept with the fused accept tail at its batch size, no `SGLANG_DSPARK_SIMULATE_FOLD`, the draft-KV commit folded into the graph, the block accept lengths kept (`SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH`), an engram history and the future relay built (`SGLANG_OPT_DSV41_DSPARK_POST_FOLD`; SGLang's first warm-up builds it); a simulated accept length (`SGLANG_SIMULATE_ACC_LEN`) is the op's too.
  - The step asks the op whether it falls back before it takes the target's argmax (with the verify logits step, a graph's argmax is handed out once), and runs `run_static` if it does.
- The target's end (`speculative/dspark/api.py`; the last launches of DeepSeek-V4.1-Flash's DSpark static verify graph with its monokernel, SGLang 1.0.0): the last layer's owed post and the head's combine, the final norm, the head's matmul, the argmax over the ranks and the verify tail are one launch a rank (`deepseek_v41_flash_target_tail`, a HIP code object for gfx950, one request of 6 rows on four ranks). It writes no logits: a 6-bit copy of the head that it makes at its first call (129 MB a card) bounds each, and only the rows that can be a token's best are computed from the bf16 head, with the bits `torch.matmul` gives them. Where the graph commits the draft's KV itself with what `deepseek_v41_draft_commit` takes, that launch joins too (`deepseek_v41_flash_target_end`): the records are made while the head is searched and stored once the accept is known.
  - The monokernel's forward hands over its last owed post (`hold_head`) where the step captures the draft's layers and is not token parallel; the logits processor is handed the normed rows unwritten, and `run_static` launches the op with the accept's buffers. Where the graph turns out another before that, the held launches run first, as they run without the op.
  - On where both the verify logits step and the verify tail are, the final norm is SGLang's plain `RMSNorm` on aiter with a bf16 weight, and the op serves the graph's rows, which the eager runs before each capture ask and call once on outputs nothing reads. Else those launches stay as they are.
  - A step that reads the logits after such a graph (logprobs, a watermark, an accept that is not folded) computes the shards from the graph's normed rows, then gathers them as above.
- The step boundary (`speculative/dspark/api.py`; the seams between SGLang 1.0.0's decode graph replays in DeepSeek-V4.1-Flash's DSpark step, ROCm): at one request a DSpark decode step is two graph replays (the draft, the target verify) and the eager work between them, where every packet the forward stream runs costs the step a few microseconds whatever it does. The step records no event for the write-after-read barrier where the scheduler never reads it (`is_war_barrier_enabled`), and records `FutureMap.publish`'s `publish_ready` when first waited on (`copy_done` stands in for it). Before the forward stream waits for the scheduler's stream (`Scheduler.run_batch`), the host waits up to 100 us for what that stream holds (not while a graph is captured): the forward stream's wait is asked for as before, and costs it nothing on a complete event. The copies and fills between the replays are ops, one launch each where SGLang makes several: `copy_to_cpu`'s ids and lengths into a ring of pinned host slots by their device address (`dspark_step_results`; the sources recorded on the forward stream, as SGLang's `async_d2h` does), a DSpark draft or target verify graph's replay inputs, held from `load_batch` until its raw attention metadata's cache slots are written with them (`dspark_replay_inputs`, DeepSeek-V4's HIP radix backend), `begin_simulated_step`'s two fills (`dspark_simulated_step`), and the next step's lengths and bonus tokens off the future relay (`dspark_relay_gather`).
  - A decode step of one request makes them one launch before the draft's replay (`dspark_step_inputs`): the finished step's results, held until then, the relay's gather, the verify window's cache slots (`assign_extend_cache_locs_uniform_func`), the draft graph's replay inputs, the target verify graph's (its positions, cache slots and request row are the same window's) and the simulated acceptance. The draft graph writes the ids to verify into the verify graph's input buffer itself (`_maybe_build_draft_sampler`), so the verify's replay follows the draft's with no launch between them. The results' `copy_done` is then no event: the launch writes the step's number after the results, and the host polls it there. What is held runs as the ops above, in SGLang's order, where a step is not that one, its draft is not replayed, the host asks for the results first, or the op falls back. `dspark_step_inputs` has no speedup recorded yet, so AKLR serves it with `AKLR_MIN_SPEEDUP=0` or `AKLR_MEASURED_DIR`.
  - On only for DeepSeek-V4.1-Flash's DSpark step: a process that built DeepSeek-V4.1-Flash (`models/deepseek_v41`'s public `serves_flash`) and a step whose speculative algorithm is DSpark (the forward batch's, the future map's, or for `copy_to_cpu` the server's, `get_spec()`). Every other model, algorithm and backend runs SGLang's code at every seam.
  - The two events and the host's wait are host logic with no op behind them; `AKLR_DISABLE` does not stop them.
  - A seam runs SGLang's code where its op falls back or the step is not the plain one it takes: results with logprobs, hidden states, cap lengths or auxiliary outputs, or past a slot (128 requests of 6 tokens); a runner with a metadata glue graph, two-batch overlap, LoRA, HiSparse or Mamba checkpoints, a capture, a ragged verify, captured metadata that is not the raw one, or padding the registry does not zero; host lengths, debug asserts, top-k or hidden-state relays, or a deferred relay the batch takes. A copy or gather it held then runs as SGLang issued it, on its stream, before anything that may read it.
- `speculative/dsa_replay_width.py` (the page-table copies before a speculative round's DSA graphs, SGLang 1.0.0): before the draft steps', the target verify's and the draft extend's graphs replay, SGLang's DSA backend gathers the batch's `req_to_token` rows, repeats them once a draft token, copies them into the graph's page table and derives the real-page table, all at the table's own width (the model's whole context: 1,048,843 columns for GLM-5.3-Flash, 1.2 GB a copy at 48 requests of 6 draft tokens) where the round keeps no host mirror of the sequence lengths. The steps hand SGLang's code the scheduler's host-side bound of the round's lengths (`ForwardBatch.max_seq_len_host`, which SGLang publishes and its DSA backend does not read) plus `SLACK` columns, up to a whole `PAGE`: the same gathers, copies and kernels on fewer columns.
  - Every column below that width holds what SGLang writes there; the columns past it keep what an earlier replay left, as `req_to_token` itself does past a request's allocation, and the graphs' kernels take each row's length from the sequence lengths.
  - A round without the bound, with a host mirror of the lengths (the scheduler then leaves an old bound), or whose bound reaches the table's width runs SGLang's code as it is; so does a capture.

## DeepSeek-V4.1-Flash's DSpark step (`models/deepseek_v41`)

Routes of SGLang 0.5.23 and 1.0.0 that serve SGLang's own forward and the monokernel's steps alike, each with an op
behind it; a call the op does not take runs SGLang's code, and `AKLR_DISABLE=<contract id>` turns an op off. They are
`api.py`'s, after its `@api` functions, in sections beside the package's mHC and wo_a routes:

- model init (around `DeepseekV4ForCausalLM.__init__`): marks the process as serving DeepSeek-V4.1-Flash
  (`is_dsv41_flash`: the config keys that tell it from DeepSeek-V4's other configs); the routes below, and
  `speculative/dspark`'s step boundary (`serves_flash`), serve only then. It also turns on SGLang's own knobs for
  it, which SGLang keeps off by default; a value the server sets stays:
  - the DSpark host-path folds (`SGLANG_KNOBS`), read at every call;
  - the static verify graph's greedy accept tail in one launch (`SGLANG_DSPARK_FUSED_ACCEPT_TAIL`), read when the
    DSpark worker builds its verify epilogue; SGLang leaves it out where its accept-graph TP sync site is on. With it
    the verify logits step above takes the server's verify graphs too;
  - the dense layers' fp8 weights in aiter's (16, 16) shuffle for aiter's preshuffled MXFP8 GEMM
    (`SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE`), read when the weights are processed after loading.
- DSpark step metadata: a verify step's attention metadata (`make_forward_metadata_from_raw_verify`,
  `deepseek_v41_verify_metadata`; or `deepseek_v41_flash_verify_start` when the monokernel registers `start_verify`) and
  a draft block's (`init_forward_metadata_dspark_draft_block`, `deepseek_v41_draft_block_metadata`; or
  `deepseek_v41_draft_head` on a 5-row draft graph when `enable_draft_head` is set, writing 16 B-aligned row values and
  broadcast token embeddings in the same launch) in one launch each. The launch also writes the step's SWA write slots
  (and a verify's request row of each token), which `init_forward_metadata_in_graph` then takes from the step's metadata
  (`translate_loc_from_full_to_swa`, `token_req_indices`).
- DSpark commit KV inject (`TargetHiddenKvInjector._inject_mla`, `deepseek_v41_draft_inject`): the committed rows'
  SWA slots and their KV stored into the three draft stages' SWA caches in one launch, on SGLang's one projection of
  all stages: each stage's KV, a column block of its output, and its kv_norm weight as SGLang holds them.
  A verify graph of 6 or 12 rows on four ranks makes the projection too (`deepseek_v41_draft_commit`): from the
  target's hidden states and the replicated `main_proj` and stacked `wkv` weights (each rank computing its slice of
  `main_proj`'s rows, exchanging them over the ranks and projecting through `wkv` into the caches in one launch), bit
  for bit what SGLang's six launches and two exchanges store. On a one-request step the target's end makes
  that commit itself (above). `deepseek_v41_draft_head` and `deepseek_v41_draft_commit` have no speedup recorded yet, so AKLR serves them with `AKLR_MIN_SPEEDUP=0` or `AKLR_MEASURED_DIR`.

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

`vllm/models/muse_spark/_tp_shard.py`, reached from the pooler's route: on vLLM 0.34.0 the one on its PyTorch
linear method (`_torch_linear`), on 0.35.0 the one on the MoE's pooling (`MuseSparkMoE._pool`; below). Under TP8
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
- Run on vLLM 0.34.0 and 0.35.0; on another release (the pooler's GEMM route is hooked on 0.33 too) every rank
  multiplies the whole weight.
- On vLLM 0.35.0 the pooler on MI355X goes through vLLM's default GEMM, which `_torch_linear` does not see, so the
  route is on `MuseSparkMoE._pool`: 72 to 512 rows, the shard through torch's `F.linear`. vLLM tells that call
  whether the step's residual stream is cut by token over the ranks (an eager step of
  `VLLM_ROCM_MUSE_SP_MIN_TOKENS` tokens or more, whose pooler gets each rank's own rows): such a step stays
  vLLM's. vLLM's decode MoE (steps of up to 2048 rows on the layers with MXFP4 experts) calls the pooler itself,
  not `_pool`, so the pooler's shard takes the layers and steps the decode MoE leaves; a step AKLR's fused MoE
  ops run pools through `_pool` and is sharded too. The skinny shard at 16 to 32 rows and the unpooler's shard are
  0.34.0's alone: `_pool` asks for no skinny shard, and the unpooler goes through vLLM's default GEMM too. The
  row counts and the times above were measured on 0.34.0, where the whole pooler was AKLR's kernel, and not again
  on 0.35.0.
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

## Muse Spark's token-sharded attention with every rank's weights on vLLM, a route with no op behind it

`vllm/models/muse_spark/_shard_attention.py`, a route on `MuseSparkAttention.forward` (vLLM 0.35.0, TP with expert
parallelism). From vLLM 0.35.0 an eager step that carries a chunk of a prompt keeps the residual stream by token
across the ranks (`TokenShard`), and a layer's attention all-gathers [n, 8192] before its QKV projection and
reduce-scatters [n, 8192] after `o_proj`. Where every rank holds every rank's QKV, O-gate and `o_proj` weights, a
rank projects its own rows for every rank's heads in one GEMM, and the ranks exchange [n, 1280] and [n, 1024]
through vLLM's own Ulysses all-to-alls (`ulysses_sp.a2a_tokens_to_heads`, `a2a_heads_to_tokens`). The weights
stay bf16 and each product is the projection's own GEMM, so it has no contract and no `aklr validate`.

- Steps: token-sharded steps from `SHARD_ATTENTION_ROWS`' rows (4096 at a hidden size of 8192) up to
  `max_num_batched_tokens`. vLLM's own Ulysses step, a step of fewer rows and a step that is not token-sharded
  are vLLM's.
- Memory: the size of the model's attention weights over all the ranks on each rank (Muse Spark under TP8: 436 MB
  a layer, 25 GiB a rank), all-gathered behind the model's post-load hook, before vLLM sizes the KV cache, and
  only where on every rank they are at most a third of what vLLM's memory budget leaves for the KV cache.
- The check: where the weights are gathered, and again after every weight update, each layer's routed QKV and
  `o_proj` are compared with vLLM's own functions on rows of the check's own, at six row counts up to the most
  rows of a step; the ranks exchange their verdicts and the weights are kept only where every rank's agreed. It
  does not cover the model's own rows, nor row counts between those six (aiter's tuned table picks the wide
  GEMM's kernel by the rows a rank multiplies), nor a defect the wide GEMM shares with vLLM's own (both sides are
  vLLM's linear method). A step's `o_proj` sums the ranks' partials inside one GEMM where vLLM's reduce-scatter
  rounds them at every hop, so its output is not bit-identical to vLLM's.
- Weights that change: from the start of a reload, a weight transfer or a reset until the post-load hook refills
  them the steps are vLLM's. A layer whose projection is another module than the one gathered from (vLLM's LoRA
  wrapper, installed after the load) or whose weight is another tensor keeps vLLM's steps for good.
- Tests: `tests/plugins/vllm/test_muse_spark_shard_attention.py`.
- `AKLR_DISABLE=muse_spark_shard_attention@1.0` turns it off (the id names the route for that alone; it has no
  contract): the weights are then not gathered.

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
- `tests/plugins/sglang/speculative/dspark/` covers which draft tails and verify graphs keep their shards and when they are gathered, which verify steps take `dspark_verify_tail` and with which of SGLang's buffers, which seams between the replays take the step boundary ops, on which of SGLang's buffers and in what order SGLang's code runs where they do not, and checks their results against SGLang's own on a GPU.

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
