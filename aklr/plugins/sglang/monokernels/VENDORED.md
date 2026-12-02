# Vendored kernels

`common/` (the HIP device runtime) and `deepseek_v41/` (the DeepSeek-V4.1-Flash spec, its SGLang glue,
and the gfx950 K1 / K2 / K2i launches with their host runner) are sgl-amd-mono's
(https://github.com/sgl-project/sgl-amd-mono) at `48b650ef3c794c4872a83048d5158932e9ac0356` (its main of
2026-11-29), Apache-2.0: `LICENSE`, `NOTICE`. Portions of it are adapted from ROCm/ATOM (MIT) and from AKLR
(the glue of sgl-amd-mono#95); each file names its origin in its header. Its tests, its other models and
the runtime modules DeepSeek-V4.1 does not import (`common/code_addr.py`, `common/rocm_codegen.py`) are not copied.

`kimi_k31/` (the Kimi-K3.1 spec and its wide layer launch, for verify steps of two requests and more) and
`kimi_k3/` (the gfx950 K1, MLA projection front and layer launch with their host runner, which a Kimi-K3.1 step of
one request runs) are sgl-amd-mono's at `aee3f3a1668285f66291498169cfea9baa53c127` (2026-11-10): the commit SGLang's
`dev-kimi-k31-pro-mi35x` image ships, written for that image's SGLang (0.5.24.dev809). Upstream's later commits to
the two packages follow a newer SGLang (the wide launch's exit reads `NextAttnRead.max_tokens`, which this one
lacks) and add FP8 attention weights for Kimi-K3. `common/` stays at `48b650ef`, which only adds to
`aee3f3a`'s. Kimi-K3's own spec (`kimi_k3/spec.py`) is not registered.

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

The files are kept as upstream formats them (ruff skips the vendored directories, `pyproject.toml`), so
`diff -r <sgl-amd-mono>/sgl_amd_mono/{common,deepseek_v41,kimi_k3,kimi_k31} .` (each at its commit) shows AKLR's
changes, each marked `aklr:`:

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
| `kimi_k31/spec.py` `SPEC` | the spec's name (`kimi_k31_aklr`), and `Feature.KV_OFFLOAD` among its features: upstream's spec refuses `--enable-hierarchical-cache`, which InferenceX's Kimi-K3.1 recipe serves with. The launches run verify steps, on the KV and KDA state SGLang holds on the device for the step |
| `kimi_k31/wide.py` `SUPPORTED_L`, `FRONT_ROWS`, `INP_ROWS`, `UP_ROWS` | 5 draft tokens a request beside upstream's 6 and 8 (the recipe: DFLASH at 5). A 5-token bucket takes the launch configurations of the 8-token bucket of the same requests, as a 6-token one does, except at 80, 160 and 240 rows (16, 32 and 48 requests), where `FRONT_ROWS`, `INP_ROWS` and `UP_ROWS` have entries raced with upstream's `test/kernels/kimi_k31/layer_bench.py` (a layer launch 137.5 -> 132.5, 220.9 -> 193.8 and 258.4 -> 246.5 us). `wide_widths` keeps a width only where every listed token count reads it as at most 48 requests, so with 5 listed a 6-token step of 45 requests (270 rows) and 8-token steps of 35 and 40 requests (280, 320 rows) are SGLang's own again |
| `common/kept.py` (AKLR's file) and each launch builder of `kimi_k3/gfx950/` and `kimi_k31/gfx950/` (`launch = kept(launch)`) | a launch is traced once. FlyDSL 0.5, which the Kimi-K3.1 image has, traces a `@flyc.jit` function at every call, where 0.4 kept each specialization: a verify graph's capture took about 8 minutes a batch size (the recipe captures 48). `kept` runs the first call through `flyc.compile` and gives the later ones to the specialization it returns; before 0.5 it returns the launch as it is |
| `kimi_k31/wide.py` `wide_widths` | no wide width unless `SGLANG_AMD_MONO_K31_WIDE=1`: a step of two requests and more is SGLang's forward with AKLR's routes on it, which measured ahead of the wide launch from two requests on (the function's comment has the figures), and the spec serves one request's steps |
| `kimi_k31/gfx950/stages/dcp_combine.py`, `kimi_k31/dcp_glue.py` (AKLR's files), `kimi_k31/spec.py` `_dcp_reduce`, `_build` | the DSA layers' DCP reduce as one launch in every step of the server: SGLang's ROCm path runs a pack, an NCCL all-to-all and the LSE combine (27 us a layer at 10 rows, 31 at 80), its one-kernel form being NVIDIA's (`dcp_push_combine`). The launch is `coll`'s tagged reduce-scatter with the LSE weight (6.5 us at 10 rows, 17 at 80); the glue takes `forward_mla_rocm.dcp_a2a_lse_reduce`'s calls on projected partials and compares its first reduce with SGLang's. `SGLANG_AMD_MONO_K31_DCP_COMBINE=0` keeps SGLang's. The layer's output gate, SGLang's next launch on the reduce's result (`kimi_k3_mla_output_gate`, 4.4 us), is in the same launch: the glue notes the layer at its `_dcp_project_partials`, has it compute the pending gate as its o_proj wrapper would and leaves the wrapper none (6.7 against 6.4 us a reduce at 10 rows, 17.8 against 17.4 at 80); `SGLANG_AMD_MONO_K31_DCP_GATE=0` leaves the gate to SGLang. From 36 rows on the launch also makes the partials it puts (`dcp_combine`'s `project`): SGLang's project-before-merge bmm of the latent partials with the value rows (`_dcp_project_partials`: 8.9 us at 80 rows, 14.0 at 240) is only ever put to the heads' owners, so the noted `_dcp_project_partials` hands the latents on and a CTA of the launch holds up to 96 rows of one head's latents in LDS while its eight waves multiply them by 16 value rows each (20.8 against 18.2 us a reduce at 80 rows, 48.7 against 38.5 at 240; below 36 rows the projection's own launch is no slower). The value rows are a copy with a value's 512 contiguous (12.6 MB a layer), made at the layer's first call outside a capture. `SGLANG_AMD_MONO_K31_DCP_PROJECT=0` leaves the projection to SGLang's launch |
| `kimi_k3/__init__.py` `K2_ROWS`; `kimi_k3/gfx950/layer.py` (`NARROW_ROWS`, `H0`, `flags_offset`, `tag_offset`, `RouteLds`), `gfx950/stages/moe.py` (`MAX_U`, `KOF`, `stage_lnorm`, `stage_reduce`), `gfx950/stages/oproj.py` (`stage_reduce`, `rearm_ar`), `gfx950/runner.py`; `kimi_k3/spec.py` `TWO_REQUESTS`, `_weights`, the widths; `kimi_k31/spec.py` `_narrow` | the layer launch takes 10 rows, a verify step of two requests at five draft tokens: such a step runs SGLang's attention up to o_proj and then the layer launch, as a DSA layer does at one request (the KDA front and the MLA front stay at 8 rows, one request). Upstream stops at 8 rows. Its four stages that give a thread one (token, column pair) run a second round past 8 rows, the experts' union and its `kof` table are sized for 10 rows, and the route table's flags are the 64 words `load_route2` reads (896 were `load_route`'s), which leaves the CTA's 160 KB of LDS room for ten x rows (143 KB). `SGLANG_AMD_MONO_K3_TWO_REQUESTS=0` leaves a two-request step to SGLang's forward; with a wide width on (`SGLANG_AMD_MONO_K31_WIDE=1`) the wide launch takes it |
