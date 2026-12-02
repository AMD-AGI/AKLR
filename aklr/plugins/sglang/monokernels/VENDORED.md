# Vendored kernels

`common/` (the HIP device runtime) and `deepseek_v41/` (the DeepSeek-V4.1-Flash spec, its SGLang glue,
and the gfx950 K1 / K2 / K2i launches with their host runner) are sgl-amd-mono's
(https://github.com/sgl-project/sgl-amd-mono) at `48b650ef3c794c4872a83048d5158932e9ac0356` (its main of
2026-11-29), Apache-2.0: `LICENSE`, `NOTICE`. Portions of it are adapted from ROCm/ATOM (MIT) and from AKLR
(the glue of sgl-amd-mono#95); each file names its origin in its header. Its tests, its other models and
the runtime modules DeepSeek-V4.1 does not import (`common/code_addr.py`, `common/rocm_codegen.py`) are not copied.

`muse_spark/` is sgl-amd-mono's Muse Spark whole-layer launch at the same commit, for one use: it is
`muse_spark_layer`'s baseline (`muse_spark_layer/baseline.py`) on an image whose own sgl-amd-mono is from before
its Muse Spark, as the `v0.5.23-rocm10-mi35x` image's is; an image whose copy has Muse Spark is timed against its
own. No spec serves it: AKLR's Muse Spark spec runs AKLR's layer op. Copied: the modules the launch imports
(`__init__.py`, `weights.py`, and of `gfx950/` `compat.py`, `config.py`, `device.py`, `layout.py`, `layer.py`,
`build_k2.py`, `build_k3.py` and `stages/`); not its spec, draft, host runner and quantizers. The one change is
the package path in the imports.

SGLang's `v0.5.23-rocm10-mi35x` image ships sgl-amd-mono at `05e0bb0` (2026-10-23). Since then its main gained,
for DeepSeek-V4.1: the token-parallel K1 / K2 and the MoE down pipeline, the index query and the DSpark
captures inside K1, Engram staging, preshuffled MXFP8 attention weights, and sgl-amd-mono#95's glue
(`deepseek_v41/glue/`, `fused.py`, `draft_sampler.py`, `gfx950/markov`, `gfx950/inject`): a verify step's and
a draft block's attention metadata in one launch each, the committed KV into every draft stage in one launch,
the accept without its TP broadcast, the owed mHC post fused into the next launch, the sampled draft's
Markov block in two launches a step, and prefill indexer kernels compiled once.

`gfx950/markov/markov.hip` and `gfx950/inject/inject.hip` are HIP C++ built at a server's first start into
a torch extension (`common/hip_ext.py`: hipcc and torch's headers, as the image has them), cached under
`SGLANG_AMD_MONO_CACHE_DIR` (default `~/.cache/aklr_monokernels`). A piece of the glue whose kernel does not
build, or whose first eager call disagrees with SGLang's, keeps SGLang's code and logs why
(`DSV4.1 glue <piece>: ...`); `SGLANG_AMD_MONO_DSV41_GLUE=0` keeps all of SGLang's, and each piece has a
switch of its own (the module's `ENV`).

The files are kept as upstream formats them (ruff skips the three directories, `pyproject.toml`), so
`diff -r <sgl-amd-mono>/sgl_amd_mono/{common,deepseek_v41,muse_spark} .` shows AKLR's changes, each marked `aklr:`:

| file | change |
|---|---|
| every file | the package path in the imports (`sgl_amd_mono.` -> `aklr.plugins.sglang.monokernels.`), and in `common/plan.py`'s `_TRACED`, which names the packages hashed into a kernel's JIT cache key; the HIP extensions' names (`aklr_dsv41_markov`, `aklr_dsv41_inject`) and `common/hip_ext.py`'s default cache directory, so that they do not meet sgl-amd-mono's own in one process or cache |
| `deepseek_v41/spec.py`, `draft.py` | the specs' names (`deepseek_v41_aklr`, `deepseek_v41_dspark_draft_aklr`) |
| `deepseek_v41/spec.py` `SPEC.requires`, `_index_plane`, `_build`, `SGLANG_READS`; `gfx950/indexer/{score_fp4,k2i,runner}.py`; `gfx950/runner.py` `precompile` | `SGLANG_HIP_DSV41_INDEX_K_PAGE8` is no longer required off. With it SGLang keeps the ratio-1 index-K pool as aiter's row-group 8-slot pages; K2i's key loads (`score_fp4._keys`) are built for the pool's layout, a compile-time choice (`build_k2i(tokens, page8)`), and both variants are compiled at build |
| `deepseek_v41/spec.py` `_config_disable_reasons` | a setup on FlyDSL 0.5 or later is refused: it traced a launch again at every call when measured, so each graph capture took minutes (0.4, the image's, keeps a compiled launch) |
| `deepseek_v41/spec.py` `_warm_normal_moe` | the warm-up runs inside AKLR's `dsv4_moe_experts_route.stand_aside()`: the route serves some of the row counts this warms, and a row it served would leave SGLang's own MoE kernel uncompiled for the extend steps that need it |
| `deepseek_v41/glue/accept.py` `_sample_len` | SGLang 0.5.23's `sample_simulated_acc_len` takes no generator (upstream follows a later SGLang, and fails on the call at the first simulated step): its two methods are drawn here on the seeded stream every rank shares |
| `deepseek_v41/draft_sampler.py` `disagrees` | the loop keeps its first disagreement instead of returning on it: `draft_markov_block` enters the shard group's collectives, so every rank runs the same batch sizes and `_factory`'s `agree()` settles the verdict for the group |
| `deepseek_v41/draft_sampler.py` `_shard_logits`, `disagrees`, `SGLANG_READS` | SGLang 0.5.23 keeps a draft step's logits whole and has no `sharded_accept`, so upstream's Markov kernels, which write the rank's shard, would stay off. The kernels write the shards of AKLR's step-logits routes (`speculative/dspark_step_logits.py` `megakernel_shards`), which gather them before a sampled accept; the start-up comparison with SGLang's block reads this rank's columns of SGLang's whole logits |
