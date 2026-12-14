# Vendored kernels

`common/` (the HIP device runtime) and `deepseek_v41/` (the DeepSeek-V4.1-Flash spec, its SGLang glue,
and the gfx950 K1 / K2 / K2i launches with their host runner) are sgl-amd-mono's
(https://github.com/sgl-project/sgl-amd-mono) at `48b650ef3c794c4872a83048d5158932e9ac0356` (its main of
2026-11-29), Apache-2.0: `LICENSE`, `NOTICE`. Portions of it are adapted from ROCm/ATOM (MIT) and from AKLR
(the glue of sgl-amd-mono#95); each file names its origin in its header. Its tests, its other models and
the runtime modules DeepSeek-V4.1 does not import (`common/code_addr.py`, `common/rocm_codegen.py`) are not copied.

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

On top of that commit, `deepseek_v41/` carries sgl-amd-mono#221's items 3, 5, 6, 9 and 10 (its commits
`3522b23`, `41b8726`, `fda56b7`, `96f9bd7`, `7c18544`; the PR was open at the time): the verify indexer's rows
split across TP ranks (`gfx950/index_exchange`, `SGLANG_AMD_MONO_DSV41_INDEX_SPLIT`), every Engram layer's rows
in one gather and a fused draft tail (`engram_rows.py`, `fused.py`; `_ENGRAM_ONE`, `_DRAFT_TAIL`), an index
source's ratio-2 compressor in K1 (`gfx950/attention/compressor.py`; `_FUSED_COMPRESSOR`, `_IW_SPLIT`), Engram's
wkv projection split over TP ranks (`spec._engram_kv`, `_ENGRAM_SPLIT`) and the draft's base logits from an
MXFP8 lm_head copy (`draft_sampler._mxfp8_head`, `_DRAFT_HEAD_MXFP8`). Its items 1, 2 and 4 (the verify head in
the static graph, on vocab shards) need SGLang hooks 0.5.23 does not have (sgl-project/sglang#53528) and are
not carried. Six of its switches are on by default here (off upstream; table below).

The DeepSeek-V4.1 specs are registered on SGLang 0.5.23 and on 1.0.0 (`lmsysorg/sglang:v1.0.0-rocm10-mi35x`, whose own sgl-amd-mono is newer than the commit above and whose FlyDSL is 0.5). On FlyDSL 0.5 a launch is traced again at every call, so each decode graph's capture takes some 5 s instead of 2; a captured graph replays the launch, so serving is unaffected.

The files are kept as upstream formats them (ruff skips both directories, `pyproject.toml`), so
`diff -r <sgl-amd-mono>/sgl_amd_mono/{common,deepseek_v41} .` shows AKLR's changes, each marked `aklr:`:

| file | change |
|---|---|
| every file | the package path in the imports (`sgl_amd_mono.` -> `aklr.plugins.sglang.monokernels.`), and in `common/plan.py`'s `_TRACED`, which names the packages hashed into a kernel's JIT cache key; the HIP extensions' names (`aklr_dsv41_markov`, `aklr_dsv41_inject`) and `common/hip_ext.py`'s default cache directory, so that they do not meet sgl-amd-mono's own in one process or cache |
| `deepseek_v41/spec.py`, `draft.py` | the specs' names (`deepseek_v41_aklr`, `deepseek_v41_dspark_draft_aklr`) |
| `deepseek_v41/spec.py` `SPEC.requires`, `_index_plane`, `_build`, `SGLANG_READS`; `gfx950/indexer/{score_fp4,k2i,runner}.py`; `gfx950/runner.py` `precompile` | `SGLANG_HIP_DSV41_INDEX_K_PAGE8` is no longer required off. With it SGLang keeps the ratio-1 index-K pool as aiter's row-group 8-slot pages; K2i's key loads (`score_fp4._keys`) are built for the pool's layout, a compile-time choice (`build_k2i(tokens, page8)`), and both variants are compiled at build |
| `deepseek_v41/glue/prefill.py` `_EDITS_0130`, `_edited` | SGLang 1.0's image ships aiter 0.1.30, whose FP4 prefill MQA logits key their compile cache on the block-table stride and width and bound the block index by the width, where `_EDITS` finds none of its sites: a second set of edits makes both the kernel's arguments there, so that one kernel serves every context length on 0.5.23's aiter and on 1.0's (bitwise aiter's; aiter's own compiles one a width) |
| `deepseek_v41/glue/metadata.py` `_fused`, `SGLANG_READS` | SGLang 1.0 renamed the backend's `MAX_SEQ_LEN_FOR_CAPTURE` to `max_kv_len` (upstream's name): the glue reads either, so that the verify metadata (and `verify_req_rows` behind it) is one launch on 0.5.23 and on 1.0 |
| `deepseek_v41/spec.py` `_warm_normal_moe` | the warm-up runs inside AKLR's `dsv4_moe_experts_route.stand_aside()`: the route serves some of the row counts this warms, and a row it served would leave SGLang's own MoE kernel uncompiled for the extend steps that need it |
| `deepseek_v41/glue/accept.py` `_sample_len` | SGLang 0.5.23's `sample_simulated_acc_len` takes no generator (upstream follows a later SGLang, and fails on the call at the first simulated step): its two methods are drawn here on the seeded stream every rank shares |
| `deepseek_v41/draft_sampler.py` `disagrees` | the loop keeps its first disagreement instead of returning on it: `draft_markov_block` enters the shard group's collectives, so every rank runs the same batch sizes and `_factory`'s `agree()` settles the verdict for the group |
| `deepseek_v41/draft_sampler.py` `disagrees`, `SGLANG_READS` | SGLang 0.5.23 keeps a draft step's logits whole and has no `sharded_accept`: there upstream's Markov kernels, which write the rank's shard, stay off (`_why_not`), and the start-up comparison with SGLang's block reads this rank's columns of SGLang's whole logits. SGLang 1.0.0's `sharded_accept` (on ROCm for a sampled draft on a split vocabulary) hands them the shard-wide step logits they write |
| `deepseek_v41/gfx950/runner.py` `comp_on`, `iw_split_on`; `spec.py` `_engram_kv`, `_engram_rows`; `draft.py` `_draft_tail`; `draft_sampler.py` `_MXFP8_HEAD` | sgl-amd-mono#221's `SGLANG_AMD_MONO_DSV41_{FUSED_COMPRESSOR,IW_SPLIT,ENGRAM_SPLIT,ENGRAM_ONE,DRAFT_TAIL,DRAFT_HEAD_MXFP8}` are on by default (=0 turns each off); `INDEX_SPLIT` stays off: at concurrency 1 a step has too few rows to split |
| `deepseek_v41/draft.py` `TAIL_KEY`; `gfx950/index_exchange/__init__.py` | the attribute the fused draft tail leaves on the draft model (`_aklr_draft_tail`) and the index exchange's HIP extension (`aklr_dsv41_index_exchange`) are AKLR's names, so that they do not meet sgl-amd-mono's own in one process or cache |
| `deepseek_v41/draft_sampler.py` `_mxfp8_head`, `SGLANG_READS` | SGLang 0.5.23 has no `--speculative-dspark-lm-head-dtype`: the server argument is read with a default (bf16) and is not pinned |
| `deepseek_v41/engram_rows.py` `_dequant_rows` | SGLang 0.5.23's `engram_gather` has no `_dequant_rows` (nor MXFP4 tables): the gather uses SGLang's `_dequant_rows` where it is (1.0.0, MXFP4-aware), else keeps its kernel's arithmetic (fp8 e4m3 times the E8M0 scale) in a local helper |
| `deepseek_v41/spec.py` `_engram_rows` | SGLang 1.0.0's Engram tables may be MXFP4 and may read rows from a peer or a group shard: an MXFP4 table's gather passes `mxfp4=True`, and a table with a peer keeps SGLang's own lookup (the TP all-reduce assembles this rank's TP slice only) |
| `deepseek_v41/draft.py` `_Draft.forward` | SGLang 1.0.0's DSpark draft forward widens a 2-D `input_embeds` to `[T, hc, hidden]`: the spec's draft forward does the same |
| `deepseek_v41/spec.py` `_select`, `_select_rows`, `_topk_cols`; `gfx950/indexer/runner.py` `K2iRunner.select` | a FULL index layer of a step whose every context fits the candidate span (`low_ratio_decode_rows_fit_candidate_span`, which also picks the captured variant) hands SGLang's top-k its scores cut to 16384 columns, the most such a row can have: SGLang picks the launch from the scores' width, and K2i's logits span the whole page table, so every step took ROCm's two-launch split path (`topk_split_hist` + `topk_split_select`) where its one-block kernel serves. The same 512 columns a row, in another order (SGLang's top-k leaves rows unordered; the sparse attention sums them in that order); 6.7 -> 4.9 us a call at 6 rows. Steps past the span keep the full width |
| `deepseek_v41/draft_sampler.py` `_mxfp8_weight` | the exponent of a block's E8M0 scale is at least -126: upstream gives an all-zero 32 x 32 block -128, which wraps to code 255, E8M0's NaN |
| `deepseek_v41/fused.py` `post_combine_norm`, `prewarm_tail`; `draft.py` `_build` | the fused draft tail's verdict compares its streams and combine with SGLang's `hc_post` and `mhc_combine`, as `post_combine`'s does (upstream compares them with `_post_combine`, the kernel `post_combine` checks), and is made on seeded random rows when the draft is built, as `fused.prewarm` makes the target's (upstream makes it at the first eager call, a capture's warm-up) |
| `deepseek_v41/gfx950/attention/compressor.py` `finish_loads` | the RoPE loads a row issues before it knows whether it completes take position max(pos - 1, 0): at position 0 upstream's index is negative, an unsigned buffer offset some 4 GiB past the table |

### DeepSeek-V4.1-Flash decode at TP 4, concurrency 1 (ROCm/ATOM parity)

On SGLang 1.0.0, `deepseek_v41/`, `common/` and `speculative/` also carry a decode path tuned for TP 4 at
concurrency 1 (8K in, 1K out, DSpark), much of it ported from ROCm/ATOM's DeepSeek-V4 mono kernels (MIT; each
file names what it takes). It is **not bitwise** SGLang's or upstream's: sum orders change in the attention
combine, the router norm, the MoE down and the sharded seams, and the index top-k returns the same set in another
order (gsm8k 0.966, as without it). Every piece is always on; none has a switch. Measured on MI355X (e2e_perf's
fixed 8K/1K, TP 4, concurrency 1): 2049.5 -> ~2640 tokens/s/GPU, P90 interactivity 1003.5 -> ~1336.

| piece | change |
|---|---|
| fused layer | a layer's K1 and K2 as one launch (`layer.py`), also a DSpark-captured layer and a layer with no post owed (ATOM's f0 layers) |
| fused index layer | an index source's layer as one launch with its compressor; its top-512 scored (FP4) and selected inside the launch (`common/select.py`, a radix select with LDS compaction), no K2i or SGLang top-k |
| sharded seams | ATOM's: a rank reduces, norms and quantizes its quarter of the hidden row and puts it to every rank (attention and FFN seams, fused index layers too) |
| sentinel words | the TP partials and hand-offs as sentinel words polled in place (no flag, no fence) |
| slice x8 | the slices hand `wqkv_a` and the MoE their MXFP8 input directly (no norm stage); the MoE's x8 rows quantized by the router CTAs |
| reduce fold | the MoE's TP partials summed in the next K1's slices; a ratio-1 source's compressor in K1 |
| attention | the combine two heads a unit; the fused layer's split attention CTAs placed from CTA 16; kernel arguments reloaded where used (fewer SGPR spills) |
| router | the gate rows in flight through x's wait (ATOM's route and top-k) |
| index query | the query as tagged words the scorers poll; the top-k entries as tagged pairs; the select's row bound and page row loaded ahead; `wq_b` after the scoring; only the scorers that reach the step's new keys wait for them |

`speculative/step_boundary.py`, `verify_tail.py` and `deepseek_v41/head.py` fuse a step's boundary copies and the
verify tail's argmax and metadata into single launches (`speculative/*.hip`).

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
