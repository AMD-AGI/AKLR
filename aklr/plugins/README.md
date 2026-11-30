# `aklr/plugins/` — replace inference-framework code with AKLR implementations

A plugin replaces a function of an inference framework (for example, an MoE layer's forward) with an AKLR implementation. When AKLR has a faster op implementation, the AKLR implementation runs; otherwise the call falls back to the original path.

To add an optimization, follow the [SGLang plugin tutorial](../../docs/sglang_plugin_tutorial.md) or the [vLLM plugin tutorial](../../docs/vllm_plugin_tutorial.md). This page is the reference: the layout, the call flow, the rules for routes, validation, and enabling and upgrading.

## Architecture

A plugin has three parts:

- Entry and hooking: `__init__.py` and `hook.py` start AKLR and hook the routes onto the framework's functions.
- Ops: each made of a contract, a reference, a baseline and kernels, written as `aklr/plugins/aiter/README.md` says.
- Routes: code that replaces a framework function and hands the call to an op; when the op does not take the call, it falls back to the framework's original implementation.

The SGLang plugin also has monokernels, which run a model's whole decode step ([Rules for monokernels](#rules-for-monokernels)).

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
│   ├── monokernels/          specs for SGLang's --enable-amd-monokernel, one package per model: spec.py and the kernels it launches
│   └── speculative/          steps around SGLang's speculative decoding (srt/speculative/): its own kernels, launched less often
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
- Enabling: with `AKLR_AITER_PLUGIN=1` the sglang and vLLM plugins call `aklr.plugins.aiter.provider.enable()` at start-up, which puts AKLR first among the providers aiter asks and keeps the others; another host calls it itself. aiter's `AITER_PLUGINS=0` turns all routing off. An aiter without the interface leaves its ops to aiter.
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

A monokernel runs a model's decode or verify step as a few persistent launches per decoder layer, through SGLang's `--enable-amd-monokernel` (RFC sgl-project/sglang#43949) instead of routes. Each model has one package under `sglang/monokernels/` (`deepseek_v41/`: DeepSeek-V4.1-Flash on gfx950, TP2 / TP4; a target step of up to 48 rows, eight DSpark requests, and a draft step of up to 40).

- On only when all hold:
  - `AKLR_SGLANG_PLUGIN=1` (the routes' switch too), not `AKLR_DISABLE=1`, and not `AKLR_SGLANG_MONOKERNEL=0`;
  - the SGLang release is one the spec lists in `SPECS` (`monokernels/__init__.py`);
  - the spec's own start-up checks accept the setup (GPU, TP size, dtype, KV cache, MoE and GEMM backends, FlyDSL).
- The flag: a server of `SELECTED` (DeepSeek-V4.1) that passes those checks gets `--enable-amd-monokernel` from AKLR, without its command line passing it; a setup the checks refuse keeps SGLang's standard forward, and the reasons are logged once. A server that passes the flag itself is checked by SGLang, which stops the start on a refusal.
- sgl-amd-mono: SGLang takes one spec an architecture, and its ROCm images load sgl-amd-mono, which registers its own. AKLR's spec stands in for it once every plugin has run (`stand_in`): in the launcher's `handle_amd_monokernel` step and in each scheduler before it loads its model. `AKLR_SGLANG_MONOKERNEL=0` leaves sgl-amd-mono's in place.
- Kernels: `monokernels/common` and `monokernels/deepseek_v41` are vendored from sgl-amd-mono; `monokernels/VENDORED.md` names the commit and lists AKLR's changes, each marked `aklr:` in the code. They are stateful launches on SGLang's weights, caches and peer buffers, not schema ops: no contract, no `aklr validate`. They are checked by running the model.
- Glue: `deepseek_v41/glue/`, `fused.py` and `draft_sampler.py` (sgl-amd-mono#95) run the DSpark step's small launches around the layers in fewer: a verify step's and a draft block's attention metadata, the committed KV's store into the draft stages, the accept without its TP broadcast, the owed mHC post, the sampled draft's Markov block. Each piece wraps an SGLang function, compares itself with SGLang's at its first eager call on every rank, and keeps SGLang's where they differ or its kernel does not build (`DSV4.1 glue <piece>: ...` in the log). Two of its kernels are HIP C++ built at the first start (hipcc and torch's headers; cached under `SGLANG_AMD_MONO_CACHE_DIR`). `SGLANG_AMD_MONO_DSV41_GLUE=0` keeps all of SGLang's.
- What the vendored modules read of SGLang is listed in their `SGLANG_READS`; `tests/plugins/sglang/monokernels/test_contract.py` checks it against the installed SGLang without a GPU.
- Fallback: prefill, and a step wider than the spec's rows, run SGLang's code, with AKLR's routes. The target's rows are where its launches measured ahead of that path (`SERVED_ROWS`, the launches' 48; `AKLR_DSV41_MONO_ROWS` sets them, from 6).

## Rules for steps around SGLang's speculative decoding

A step here is an `around` route with no op behind it: it changes when SGLang's own kernels run, not what they compute, so it has no contract and no `aklr validate`; it is checked against SGLang's own function in its tests and by running the model.

- `speculative/dspark_step_logits.py` (DSpark's draft block on a vocabulary split over TP ranks, SGLang 0.5.23): SGLang's default draft keeps every Markov step's logits for the accept of sampled rows, and all-gathers each step's whole `[rows, vocab]` row to do it (five gathers a decode iteration, as long as the link takes for the bytes). The step keeps the rank's shard and picks the token across the ranks as SGLang's greedy draft does, with the rows sampled at their temperatures (the same tokens, bit for bit); after the draft, a step with a sampled row gathers the shards into SGLang's `step_logits` before the accept reads them, and an all-greedy step gathers nothing.
  - On for the draft graph's tail (`DsparkDraftSampler`) when the draft is not greedy, the head's vocabulary is split and DP attention is off; `AKLR_SGLANG_DSPARK_STEP_LOGITS=0` turns it off.
  - The eager draft block (no captured graph) allocates its logits per call and runs SGLang's code.
  - A megakernel draft sampler that steps on the shards (the monokernel draft's Markov kernels) is handed the same buffer (`megakernel_shards`), so the gather before a sampled accept is this one at every batch size.
- `speculative/dspark_verify_logits.py` (DSpark's verify logits on a vocabulary split over TP ranks, SGLang 0.5.23): SGLang's target verify all-gathers the whole `[rows, vocab]` logits and casts them to float32 at every step, and a static verify graph whose accept is the fused greedy tail only takes their row argmax. The graph keeps the rank's shard and takes the best of the ranks' bests (`shard_argmax`: `torch.argmax`'s order, NaN first and the lowest index among equals), leaving SGLang's logits buffer unwritten; after a replay whose step is not the graph's own greedy accept (a sampled row, logprobs, an accept that is not folded), the shards are gathered into the buffer before anything reads it.
  - On for a DSpark static verify graph with the fused accept tail at every batch size (`SGLANG_DSPARK_FUSED_ACCEPT_TAIL`, which the DeepSeek-V4.1 monokernel's glue turns on) and no `SGLANG_DSPARK_SIMULATE_FOLD`, a head of one bf16 weight, no logit scale, soft cap or bias, TP without DP attention, and none of SGLang's observers of the verify logits; `AKLR_SGLANG_DSPARK_VERIFY_LOGITS=0` turns it off.
  - A setup it does not take runs SGLang's code, decided at the first captured graph; a graph that cannot follow the ones before it stops the start rather than serve logits nobody gathered.

## Validation and tests

Validation (`python -m aklr validate`) checks each kernel in two stages:

- audit: checks the kernel code against the rules, for example that it keeps no state between calls and does not modify read-only inputs.
- bench: draws several sets of inputs from the contract, and compares the kernel's results with the reference for correctness and with the baseline for performance. After a PR merges, CI writes these results into its JSON files; at runtime, only kernels that passed and are faster than SGLang are used.

In CI, audit always runs, and bench needs the PR to carry the `ci:gpu` label (a push to main always qualifies). Validation does not run the model, so it does not check routes: check a route by running the model with the plugin on (step 7 of the plugin tutorial).

Unit tests:

- The small inputs in `tests/plugins/sglang/cases.py` feed the shared tests in `tests/plugins/aiter`.
- `tests/plugins/sglang/test_hook.py` covers hooking, version checks, fallback, and exiting the process when start-up fails, and automatically checks every route: its target exists, has the same parameters, and is not replaced by another route.
- `tests/plugins/sglang/test_monokernels.py` covers which servers get the monokernel and AKLR's specs standing in, and checks the stand-in against the installed SGLang.
- `tests/plugins/sglang/speculative/` covers which draft tails keep their shards and when they are gathered, and checks a step's tokens and gathered logits against SGLang's own step on a GPU.

## Enabling the plugin and upgrading SGLang

With AKLR installed, SGLang loads the plugin at start-up; routes are hooked, and the monokernel specs take part, only when `AKLR_SGLANG_PLUGIN=1`. `AKLR_DISABLE=<contract id,...>` disables the listed ops; `AKLR_DISABLE=1` disables AKLR entirely.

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

1. Install the new release and run `test_hook.py`. It lists the routes whose parameters changed or that do not declare the new release yet.
2. Adapt each route, and check it by running the model (step 7 of the plugin tutorial).
3. Add the new release to each route's `versions`.
