# Vendored kernels

sgl-amd-mono's (https://github.com/sgl-project/sgl-amd-mono) DeepSeek-V4.1 at
`48b650ef3c794c4872a83048d5158932e9ac0356` (its main of 2026-11-29), Apache-2.0 (`LICENSE`, `NOTICE`), is adapted
here as below (`speculative/` and `models/` are `aklr/plugins/sglang/`'s). Portions of it are adapted from
ROCm/ATOM (MIT) and from AKLR (the glue of sgl-amd-mono#95); each file names its origin in its header. Its tests,
its other models and the runtime modules DeepSeek-V4.1 does not import (`common/code_addr.py`,
`common/rocm_codegen.py`) are not copied. `common/` (the HIP device runtime) is kept as upstream's for
`qwen38_flash_next/`, which reads it; `deepseek_v41/` no longer imports it.

| upstream | here |
|---|---|
| `deepseek_v41/spec.py`, `draft.py` | `deepseek_v41/spec.py`, `draft.py` |
| `deepseek_v41/glue/` (metadata, accept, prefill, draft head, inject host) | `speculative/dsv41_glue/` |
| `deepseek_v41/draft_sampler.py`, `gfx950/markov/` | `speculative/dsv41_glue/draft_sampler.py`, `markov/` |
| `common/peer.py`, `common/hip_ext.py` (the Markov block's peer memory and extension build) | `speculative/dsv41_glue/peer.py`, `hip_ext.py` |
| `deepseek_v41/engram_rows.py` | `models/deepseek_v41/engram_rows.py` |
| `deepseek_v41/fused.py`, `gfx950/inject/`, the layer launches and their runtime | AKLR ops (below) |

The gfx950 K1 / K2 / K2i launches (upstream's `deepseek_v41/gfx950/{layer,runner,token_par,weights}.py`,
`attention/`, `stages/`, `indexer/`) and the copy of the device runtime they read (`common/{epoch,guard,mx,ops,plan,stamps,sync}.py`)
are not vendored: they are AKLR ops (`deepseek_v41/contract.py`, `api.py`), their sources in the schema files
(`deepseek_v41/impls/`), each source naming its origin and its changes in its header. So are the glue's kernels
that have a contract: the owed mHC post fused into its reader (upstream's `deepseek_v41/fused.py`:
`deepseek_v41_post_combine`, `deepseek_v41_post_gate`, Triton) and the committed KV into the draft stages
(upstream's `gfx950/inject/inject.hip`: `deepseek_v41_draft_inject`, HIP). `spec.py`, `draft.py` and
`speculative/dsv41_glue/inject.py` call them through `api.py` on the buffers upstream's runner and glue held,
and run SGLang's code where AKLR serves no kernel (`monokernel: AKLR serves no <op> ...` in the log).

SGLang's `v0.5.23-rocm10-mi35x` image ships sgl-amd-mono at `05e0bb0` (2026-10-23). Since then its main gained,
for DeepSeek-V4.1: the token-parallel K1 / K2 and the MoE down pipeline, the index query and the DSpark
captures inside K1, Engram staging, preshuffled MXFP8 attention weights, and sgl-amd-mono#95's glue
(upstream's `deepseek_v41/glue/`, `fused.py`, `draft_sampler.py`, `gfx950/markov`, `gfx950/inject`): a verify
step's and a draft block's attention metadata in one launch each, the committed KV into every draft stage in one
launch, the accept without its TP broadcast, the owed mHC post fused into the next launch, the sampled draft's
Markov block in two launches a step, and prefill indexer kernels compiled once. Here the glue's host pieces are
`speculative/dsv41_glue/` (`metadata.py` with its Triton kernels, `accept.py`, `prefill.py`, `draft_head.py`,
and `inject.py`, the host of `deepseek_v41_draft_inject`), the Markov block's `draft_sampler.py` and `markov/` with them.

`speculative/dsv41_glue/markov/markov.hip` is HIP C++ built at a server's first start into a torch extension
(`speculative/dsv41_glue/hip_ext.py`: hipcc and torch's headers, as the image has them), cached under
`SGLANG_AMD_MONO_CACHE_DIR` (default `~/.cache/aklr_monokernels`). A piece of the glue whose kernel does not
build, or whose first eager call disagrees with SGLang's, keeps SGLang's code and logs why
(`DSV4.1 glue <piece>: ...`); `SGLANG_AMD_MONO_DSV41_GLUE=0` keeps all of SGLang's, and each piece has a
switch of its own (the module's `ENV`).

On top of that commit, `deepseek_v41/` carries sgl-amd-mono#221's items 3, 5, 6, 9 and 10 (its commits
`3522b23`, `41b8726`, `fda56b7`, `96f9bd7`, `7c18544`; the PR was open at the time): every Engram layer's rows
in one gather (`models/deepseek_v41/engram_rows.py`, `_ENGRAM_ONE`), an index source's ratio-2 compressor in K1
(`deepseek_v41_compress_attn_front`, its source `compressor.py`; `_FUSED_COMPRESSOR`; the split head weights of
`_IW_SPLIT` are K1's wherever its width fits them, with no switch), Engram's wkv projection split over TP ranks
(`spec._engram_kv`, `_ENGRAM_SPLIT`) and the draft's base logits from an MXFP8 lm_head copy
(`draft_sampler._mxfp8_head`, `_DRAFT_HEAD_MXFP8`). Its fused draft tail (`_DRAFT_TAIL`: the draft's last
norm in the launch of its last stage's post) is not carried: on MI355X that launch takes 6.3 to 6.7 us at 5 to
48 rows, `deepseek_v41_post_combine` and SGLang's RMSNorm 4.8 to 5.0 us, so the draft sampler norms the
combine itself (table below). Its items 1, 2 and 4 (the verify head in the static graph, on vocab shards) need
SGLang hooks 0.5.23 does not have (sgl-project/sglang#53528) and are not carried, nor is the verify indexer's
rows split across TP ranks of the items carried (`gfx950/index_exchange`, `SGLANG_AMD_MONO_DSV41_INDEX_SPLIT`,
off upstream: at concurrency 1 a step has too few rows to split). Four of its switches are on by default here
(off upstream; table below).

`draft_sampler.py`, `markov/`, `peer.py`, `hip_ext.py` and `engram_rows.py` are kept as upstream formats them
(ruff skips them, `pyproject.toml`), so a diff of each against its upstream file (table above) shows AKLR's
changes; `spec.py`, `draft.py` and the rest of `speculative/dsv41_glue/` are formatted by ruff. AKLR's changes are
marked `aklr:` in each:

| file | change |
|---|---|
| every file | the package path in the imports (`sgl_amd_mono.` -> `aklr.plugins.sglang.monokernels.`; the glue's `aklr.plugins.sglang.speculative.dsv41_glue.`); the HIP extension's name (`aklr_dsv41_markov`) and the default cache directory (`speculative/dsv41_glue/hip_ext.py`, `prefill.py` `_cache_dir`), so that they do not meet sgl-amd-mono's own in one process or cache |
| `deepseek_v41/spec.py`, `draft.py` | the specs' names (`deepseek_v41_aklr`, `deepseek_v41_dspark_draft_aklr`) |
| `deepseek_v41/spec.py` `SPEC.requires`, `_index_plane`, `_build`, `SGLANG_READS`; the K2i ops' `page8` (`contract.py`) | `SGLANG_HIP_DSV41_INDEX_K_PAGE8` is no longer required off. With it SGLang keeps the ratio-1 index-K pool as aiter's row-group 8-slot pages; K2i's key loads (`score_fp4._keys` in the ops' sources) are built for the pool's layout, a compile-time choice (the ops' `page8`), and both variants are warmed at build |
| `deepseek_v41/spec.py` `_warm_normal_moe` | the warm-up runs inside AKLR's `dsv4_moe_experts_route.stand_aside()`: the route serves some of the row counts this warms, and a row it served would leave SGLang's own MoE kernel uncompiled for the extend steps that need it |
| `speculative/dsv41_glue/accept.py` `_sample_len` | SGLang 0.5.23's `sample_simulated_acc_len` takes no generator (upstream follows a later SGLang, and fails on the call at the first simulated step): its two methods are drawn here on the seeded stream every rank shares |
| `speculative/dsv41_glue/draft_sampler.py` `disagrees` | the loop keeps its first disagreement instead of returning on it: `draft_markov_block` enters the shard group's collectives, so every rank runs the same batch sizes and `_factory`'s `agree()` settles the verdict for the group |
| `speculative/dsv41_glue/draft_sampler.py` `disagrees`, `SGLANG_READS` | SGLang 0.5.23 keeps a draft step's logits whole and has no `sharded_accept`: there upstream's Markov kernels, which write the rank's shard, stay off (`_why_not`), and the start-up comparison with SGLang's block reads this rank's columns of SGLang's whole logits. SGLang 1.0.0's `sharded_accept` (on ROCm for a sampled draft on a split vocabulary) hands them the shard-wide step logits they write |
| `deepseek_v41/spec.py` `_build` (`comp_on`), `_engram_kv`, `_engram_rows`; `speculative/dsv41_glue/draft_sampler.py` `_MXFP8_HEAD` | sgl-amd-mono#221's `SGLANG_AMD_MONO_DSV41_{FUSED_COMPRESSOR,ENGRAM_SPLIT,ENGRAM_ONE,DRAFT_HEAD_MXFP8}` are on by default (=0 turns each off) |
| `speculative/dsv41_glue/draft_sampler.py` `_mxfp8_head`, `SGLANG_READS` | SGLang 0.5.23 has no `--speculative-dspark-lm-head-dtype`: the server argument is read with a default (bf16) and is not pinned |
| `models/deepseek_v41/engram_rows.py` `_dequant_rows` | SGLang 0.5.23's `engram_gather` has no `_dequant_rows` (nor MXFP4 tables): the gather uses SGLang's `_dequant_rows` where it is (1.0.0, MXFP4-aware), else keeps its kernel's arithmetic (fp8 e4m3 times the E8M0 scale) in a local helper |
| `deepseek_v41/spec.py` `_engram_rows` | SGLang 1.0.0's Engram tables may be MXFP4 and may read rows from a peer or a group shard: an MXFP4 table's gather passes `mxfp4=True`, and a table with a peer keeps SGLang's own lookup (the TP all-reduce assembles this rank's TP slice only) |
| `deepseek_v41/draft.py` `_Draft.forward` | SGLang 1.0.0's DSpark draft forward widens a 2-D `input_embeds` to `[T, hc, hidden]`: the spec's draft forward does the same |
| `deepseek_v41/spec.py` `_select`, `_topk_cols`, `_Launches.select` (upstream's `K2iRunner.select`) | a FULL index layer of a step whose every context fits the candidate span (`low_ratio_decode_rows_fit_candidate_span`, which also picks the captured variant) hands SGLang's top-k its scores cut to 16384 columns, the most such a row can have: SGLang picks the launch from the scores' width, and K2i's logits span the whole page table, so every step took ROCm's two-launch split path (`topk_split_hist` + `topk_split_select`) where its one-block kernel serves. The same 512 columns a row, in another order (SGLang's top-k leaves rows unordered; the sparse attention sums them in that order); 6.7 -> 4.9 us a call at 6 rows. Steps past the span keep the full width |
| `deepseek_v41/spec.py` `_select`, `_Launches.select`, `_k2i_calls`, `_warm_k2i`; `contract.py` | upstream's two-level selection on K2i (a step past the candidate span: the candidate source's blocks, the REINDEX table, its tiles' scores and the compact columns' map) is not carried: at such a step SGLang's decode indexer selects at the candidate source and every layer that reads its blocks (the daily e2e's contexts fit the span). K2i's `index_logits` is timed on the server's tables, as wide as its 1M context (SGLang's `rowgroup_table_columns`) |
| `speculative/dsv41_glue/draft_sampler.py` `_mxfp8_weight` | the exponent of a block's E8M0 scale is at least -126: upstream gives an all-zero 32 x 32 block -128, which wraps to code 255, E8M0's NaN |
| `deepseek_v41/draft.py` `_Draft.forward`; `speculative/dsv41_glue/draft_sampler.py` `_base_logits`, `SGLANG_READS` | the fused draft tail (`_DRAFT_TAIL`, `TAIL_KEY`) is not carried: the last stage's post settles with `deepseek_v41_post_combine`, and the base logits norm its combine with the draft's last norm (SGLang's `stages[-1].norm`) before the MXFP8 head. Upstream's head reads the tail's normed rows, and without the tail runs SGLang's `compute_base_logits` (its bf16 head) |
| `compressor.py` `finish_loads` (a source of `deepseek_v41_compress_attn_front`'s schema files) | the RoPE loads a row issues before it knows whether it completes take position max(pos - 1, 0): at position 0 upstream's index is negative, an unsigned buffer offset some 4 GiB past the table |

## Qwen3.8-Flash-Next (`qwen38_flash_next/`)

`qwen38_flash_next/` (the target verify in 13 launches and the MTP draft in one, gfx950, TP 1) is sgl-amd-mono's at
`968a59aa` (its main of 2026-12-09; the package last changed at `bd35b66`), on the `common/` above, whose modules it
reads are those of `48b650ef`. Its README and tests are not copied; its CPU tests are ported to
`tests/plugins/sglang/monokernels/qwen38_flash_next/` (with AKLR's own in `test_aklr.py`). As every AKLR spec, it
runs with `--enable-amd-monokernel` and `SGLANG_PLUGINS=aklr`. On top of that commit
it carries these sgl-amd-mono PRs that were open at the time (the `[2/9]`..`[9/9]` series in its order, each
a commit of its own here; `gfx950/kernel.py`, `layout.py`, `device.py` and `draft_head.py` are the series' files
but for the import paths, the #297 barrier and the down group size below):

| PR | change |
|---|---|
| sgl-amd-mono#297 (`a7e23f3`) | `stage_qsa_prep` ends with a barrier: `stage_qsa_scores` reuses the LDS `PREP_KEYS` the ring stores load from, and a request whose rows do not end a 4-token group had no barrier after its last ring store (about 1 in 1,100 launches wrote a wrong ring slot) |
| sgl-amd-mono#163 (`4c9f20e`, code only) | with SGLang's 4-slot index-key ring, only the step's last QSA layer stores the RoPE positions (`P_RP_STORE`), so every QSA layer compresses a group that straddles the verify rows at its start position (11 of the 12 QSA layers rotated it 4 positions too far) |
| sgl-amd-mono#204 (`a36c1b2`) | the draft's build keeps the draft runners' graph captures out of SGLang's `_CaptureCheck`: SGLang 0.5.23's draft graph runners run the model runner's capture hooks, and the check, built for the target's verify keys, refused the draft's decode capture |
| sgl-amd-mono#298 (`a0641ed`) | the launches are dispatched through aiter's `_run_compiled`, as `deepseek_v41/` does, not FlyDSL's JIT call (an eager launch, as in check mode, retraced on FlyDSL 0.5) |
| sgl-amd-mono#164 (`efc6f57`) | the hand-off waits go through `common.sync._spin`, and the launch scratch (the mailboxes) is uncached memory (a zeroed one-rank `common.peer.PeerBuffer`) |
| sgl-amd-mono#165 (`020e579`) | nontemporal loads for the MXFP4 expert and FP8 projection weight streams |
| sgl-amd-mono#166 (`3c39c3e`) | each stage's tasks start on the CTAs the previous stage leaves idle |
| sgl-amd-mono#167 (`bdcb650`) | a shorter QSA chain: merged poll rounds, early loads, the attention tail as its own stage after the selection |
| sgl-amd-mono#168 (`8ccfde2`) | the GDN gated RMSNorm is applied in out_proj (not bitwise: the norm's sum order changes) |
| sgl-amd-mono#169 (`6cec9a2`) | the QSA index chain first: index tiles in qsa_proj round 0, the index prep inside the scores. It rewrites `stage_qsa_prep`, so #297's barrier is added again at the end of the new one |
| sgl-amd-mono#170 (`8486eff`) | the HC mixer's K split is aligned to the branches, its norm applied after the GEMV |
| sgl-amd-mono#171 (`844b706`) | the MTP draft's lm_head is an FP8 copy (`gfx950/draft_head.py`, one scale a vocab row; `SGLANG_AMD_MONO_QWEN38_DRAFT_HEAD_FP8=0` keeps the bf16 one); the target verifies with the bf16 lm_head |
| sgl-amd-mono#272 (`e603709`) | the QSA radix top-k takes fewer passes and barriers |

sgl-amd-mono#273 (wave-major MoE task order) is not carried: a 4-row verify step measured 0.5% slower with it and
an 8-row one no faster.

AKLR's changes, each marked `aklr:` (`diff -r <sgl-amd-mono>/sgl_amd_mono/qwen38_flash_next qwen38_flash_next`
shows them and the PRs above):

| file | change |
|---|---|
| every file | the package path in the imports (`sgl_amd_mono.` -> `aklr.plugins.sglang.monokernels.`) |
| `spec.py`, `draft.py` | the specs' names (`qwen38_flash_next_aklr`, `qwen38_flash_next_mtp_aklr`) |
| `spec.py` `MAX_R`; `gfx950/config.py` `MAX_R`, `MAX_T` | 2 requests, 8 rows (upstream 8, 32): the launches serve concurrency 1 and 2 (verify and draft extend steps of 4 or 8 rows, draft decode steps of 1 or 2); a larger step runs SGLang's forward. A cold FlyDSL cache compiles two widths, and the scratch is sized for 8 rows |
| `__init__.py` `HF_CONFIG`; `spec.py` `MROPE_SECTION`, `_config_disable_reasons`, `SPEC.requires` | refused as well: `norm_topk_prob` other than true (the launches renormalize the top-10 weights), MRoPE sections other than interleaved [11, 11, 10] (built into the QSA layers' RoPE), `--qsa-indexer-dtype fp8_e4m3` (0.5.23 can keep the compressed index keys in fp8; the launches move bf16 keys) and `--speculative-adaptive` (draft steps of other widths) |
| `gfx950/runner.py` `qsa_cache_reasons` | the index-key ring and compressed keys must be bf16 |
| `spec.py` `shape_reasons`; `draft.py` `_model_disable_reasons` | the draft, which may be loaded from its own config, is held to the same shapes, numerics and indexer settings as the target; the MRoPE check reads `rope_parameters` before `rope_scaling`, as SGLang 0.5.23's `get_rope_config` does |
| `gfx950/weights.py` `proj_reasons` | a W8A8 projection with a static input scale is refused: the launches quantize activations per token |
| `gfx950/runner.py` `DraftRunner.prepare_step` | the QSA-only launch's dummy mamba-slot map covers every request slot (upstream: 4096 entries) |
| `draft.py` `_build`; `gfx950/runner.py` `DraftRunner.prepare_step` | the draft's token embedding is read when the tables are built, not at build: SGLang 0.5.23 replaces it with the target's afterwards (`init_lm_head`), and the old table is no longer kept |
| `check.py` `_committed_state` | check mode also restores every QSA layer's index-key ring and the RoPE-position ring after SGLang's reference forward, so the launches compress pending groups from the state an unchecked step sees |
| `gfx950/layout.py` `dn_sg` | the MoE down of 8 rows (a verify of 2 requests, a draft extend of 2) runs groups of 7 expert slots, not 4: its up to 81 slots make 12 groups of 21 CTAs, one of the 160 row-group tasks a wave (groups of 4: 21 groups of 12 CTAs, a second round on 64 waves); 4-row steps keep 4 |

## DeepSeek-V4-Pro (`deepseek_v4_pro/`)

The glue's kernels are in `deepseek_v4_pro/gfx950/`: HIP files built by SGLang's `load_jit` (their definitions in
`inline namespace aklr_v4pro`, apart from SGLang's builds of the same templates in one process) and one FlyDSL GEMM
(`c4_gemm_cat.py`, AKLR's split-K bf16 GEMM with its store routed by column range). Derived from other sources:

| file | from | change |
|---|---|---|
| `compress_c4.cuh`, `compress_c128.cuh` | SGLang v0.5.23 `kernels/jit/csrc/deepseek_v4/c4_v2.cuh`, `c128_v2.cuh` | cut to the prefill (verify) plan; the kv_score read as bf16 into the fp32 math (`SrcFloat`); compress + state write as roles of one launch, with the compressed rows' RMSNorm, RoPE and fp8 two-pool store, or the C4 indexer's fp4 index-K write |
| `smallm_fp8_bs.hip` | SGLang v0.5.23 `kernels/ops/gemm/smallm_fp8_blockscale_gfx950/smallm_fp8_blockscale_gemm.hip` | m-tiles over grid.y (`gemm_body`'s first lines); only V4-Pro wo_b's instantiations (N 7168, K 2048) |
| `gate_append.cuh` | aiter's `topk_gating_kernel_opt` (384 experts, sqrtsoftplus) and SGLang v0.5.23's `fused_append_shared_experts` | one launch: aiter's routed top-k op for op (bitwise its ids and weights), then the shared-expert columns and the padded rows the append writes; the warp max is a shuffle tree instead of a DPP chain |
| `mhc_decode_quant.cuh` | AKLR's HIP schema `mhc_fused_post_pre_has_norm_weight_hidden_size7168` (`aiter/provider/mhc`) | the RMSNorm kernel also writes the normed row as fp8 1x128 with a transposed fp32 scale; the host struct is a template over the K splits (112, 56) |

The others are new: `c4_post_gemm.cuh` and `c128_post_gemm.cuh` (a layer's post-GEMM kernels as one grid of
roles: `compress_c4.cuh` / `compress_c128.cuh`'s roles, aiter's `fuse_qk_norm_rope_finegrained_impl` and aiter's
`rope_hadamard_rotate_activation_fp4quant_kernel`, ported), `hc_head.cuh`, and the metadata
kernels (`compressed_metadata.cuh`, `fp4_kwrite_meta.cuh`, `decode_streams.cuh`, `prefill_meta.cuh`,
`swa_indices.cuh`), each doing what the SGLang function it replaces does (named in its header).
