---
title: "MoE in FlyDSL: the FlyDSL side of the moe/ cards"
kind: topic
ops: [moe, fused_moe, grouped_gemm]
dtypes: [mxfp4, mxfp8, fp8, bf16]
regimes: [sorted-token-ids, "few tokens per expert", group-offsets, variable-k]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (grouped_sorted_tokens §2 and §4, grouped_measurement §4 and grouped_variable_k §2: paired CUDA-graph replay times with the cache flushed, or output checks, on FlyDSL 0.5.0, run again on a second GPU; the rest is read from FlyDSL, aiter and Primus-Turbo source, and the other numbers are field records, each with its N under Evidence)"
sources:
  - ROCm/FlyDSL@dd8373349:kernels/moe/
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/ast_rewriter.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/protocol.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/numeric.py:502-505
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/utils/gemm_helper.py
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/quantization/
  - ROCm/aiter@dbd8bf5:aiter/fused_moe.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/
  - cases/biased_topk_eager_host_time.md
  - cases/fused_moe_interleave_swiglu_hidden7168.md
  - cases/fused_moe_shuffled_16x16_few_tokens.md
---

# MoE in FlyDSL

How to write in FlyDSL what the cards of `../moe/` describe: which FlyDSL calls to use, what FlyDSL's compiler and
JIT do with them, and how FlyDSL's own MoE kernels, aiter's FlyDSL MoE kernels and Primus-Turbo's FlyDSL grouped
GEMMs behave when you call or tune them. Each section is named after the card section it serves
(`grouped_variable_k §2` is § 2 of the moe package's variable-K card, `../moe/grouped_variable_k.md`) and holds only
the FlyDSL part: read the card for the mechanism and the numbers.

Names used on this page:
- "FP8", "BF16", "MX8" and "MX4" are Primus-Turbo's
  `primus_turbo/flydsl/grouped_gemm/grouped_gemm_{fp8,bf16,mxfp8,mxfp4}_kernel.py` and "GH" its
  `primus_turbo/flydsl/utils/gemm_helper.py`, at main `ca1fdd67`; "Turbo" is Primus-Turbo.
- `moe_gemm_2stage`, `mxfp_moe` and `moe_2stage_a16wmix` (`a16wmix`) are the three MoE GEMM families for gfx950 in
  FlyDSL v0.3.2's `kernels/moe/` (§ grouped_sorted_tokens §1 below); a fourth file,
  `moe_a8w4_mxscale_gfx1250.py`, targets another architecture.
- Paths under `aiter/` are files of the baseline aiter, `dbd8bf5`.
- "BM" in FlyDSL's code is tile-M. CShuffle is the epilogue that stages C through LDS to reshuffle it into wide,
  coalesced stores.
- Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end.

## Route here when

- A card of `../moe/` ends a section with "In FlyDSL: `../flydsl/moe.md` § …".
- You need the map of FlyDSL's, aiter's and Primus-Turbo's MoE and grouped-GEMM kernels (§ INDEX Kernel map) or
  what FlyDSL v0.3.2 ships for a fused MoE (§ grouped_sorted_tokens §1).

## INDEX Expert GEMM (grouped GEMM)

- Turbo pins a newer FlyDSL, and every API named on this page and in the cards exists in v0.3.2.
- FlyDSL v0.3.2 ships no grouped GEMM with K varying per group, so no weight-gradient kernel.
- FlyDSL facts are stated for v0.3.2.

## INDEX Kernel map

#### Primus-Turbo main `ca1fdd67`, `primus_turbo/flydsl/grouped_gemm/`

| File | dtype / passes | Entry points |
|---|---|---|
| `grouped_gemm_bf16_kernel.py` | bf16/fp16: forward NT, dgrad NN, variable-K wgrad | `grouped_gemm_bf16_nt_flydsl_kernel` (:720), `grouped_gemm_bf16_nn_flydsl_kernel` (:888), `grouped_gemm_bf16_variable_k_flydsl_kernel` (:533) |
| `grouped_gemm_fp8_kernel.py` | fp8 E4M3/E5M2 per-tensor scale: forward NT, dgrad NN, variable-K wgrad | `grouped_gemm_fp8_tensorwise_flydsl_kernel` (:2628), `grouped_gemm_fp8_variable_k_tensorwise_flydsl_kernel` (:4980) |
| `grouped_gemm_mxfp8_kernel.py` | MXFP8 (E8M0 per 32): forward and dgrad as NT, variable-K wgrad | `grouped_gemm_mxfp8_flydsl_kernel` (:1239), `grouped_gemm_mxfp8_variable_k_flydsl_kernel` (:1835) |
| `grouped_gemm_mxfp4_kernel.py` | MXFP4: forward and dgrad as NT, variable-K wgrad | `grouped_gemm_mxfp4_flydsl_kernel` (:1589), `grouped_gemm_mxfp4_variable_k_flydsl_kernel` (:2154) |
| `grouped_gemm_{fp8,mxfp8,mxfp4}_glu_kernel.py` | GLU (forward) and dGLU (dgrad): fp8 and MXFP4 fuse them into the GEMM epilogue; MXFP8 runs the GEMM, then a separate GLU + dual-quantization kernel. The MX variants also quantize the output | e.g. `grouped_gemm_fp8_tensorwise_epi_glu_flydsl_kernel` (fp8 :138), `grouped_gemm_mxfp4_epi_dglu_quant_flydsl_kernel` (mxfp4 :314) |
| `../utils/gemm_helper.py` | shared | group scans and lookups, XCD remaps, super-tile decode, 64-bit descriptor bases |

The bf16 kernels reuse Turbo's dense bf16 tile bodies; the fp8 and MX kernels share their main-loop design with
Turbo's dense kernels (`gemm.md` § INDEX Kernel map).

#### FlyDSL v0.3.2, `kernels/moe/`

| Path | What it is | Entry points |
|---|---|---|
| `moe_gemm_2stage/` | fp8 / int8 / int4-weight MoE GEMM, stage 2 atomic or split + reduce | `compile_moe_gemm1` (`gemm1.py:541`), `compile_moe_gemm2` (`gemm2.py:595`), `compile_moe_reduction` (`moe_reduce.py:164`) |
| `mxfp_moe/` | MXFP4 / a8w4 MoE GEMM for gfx950; atomic and non-atomic stage-2 epilogues, the MXFP4-out one persistent | `compile_gemm1_a4w4_port` (`gemm1.py:680`), `compile_gemm2_a4w4_port` (`gemm2.py:78`), host `flydsl_mxfp4_gemm1/2` (`host.py:87`, `:168`) |
| `moe_2stage_a16wmix/` | bf16 activations × MXFP4 / int4 / bf16 weights | `compile_gemm1_a16w4_port` (`gemm1.py:708`), `compile_gemm2_a16w4_port` (`gemm2.py:508`) |
| `moe_sorting_kernel.py` | token sorting by expert, tile-M as the unit | `moe_sorting_flydsl` (:2070) |

FlyDSL's `kernels/mega_moe/` fuses dispatch, both GEMMs and combine across GPUs; the moe package does not cover it.
What aiter's `MegaMoEV2` dispatch costs against TP: `../communication/ep_dispatch_combine.md`.

The baseline aiter carries diverged copies of `mxfp_moe` and `moe_2stage_a16wmix`, none of `moe_gemm_2stage`,
and MoE kernels FlyDSL lacks; the mapping is in § grouped_sorted_tokens §1 below.

## few_tokens How to write it

Steps c and f of the head (`../moe/few_tokens.md` § How to write it), in stage 1 of the MXFP4 fused-MoE kernel that
page reads from (257 experts, top-9, model dim 6144, inter dim 256), are in
`../cases/fused_moe_shuffled_16x16_few_tokens.md` §8.

## grouped_sorted_tokens §1 What FlyDSL v0.3.2 ships

| Path | Operands | Stage 2 | Grid |
|---|---|---|---|
| `moe_gemm_2stage/` | fp8 E4M3, int8, int8smooth, int4 W (W4A8) | atomics, or partials + reduce | 2D: x = N, y = M-block |
| `mxfp_moe/` | a4w4, a8w4 (fp8 A × MXFP4 W), gfx950 | atomic, non-atomic, CShuffle, MXFP4-/fp8-out | 1D, N fastest |
| `moe_2stage_a16wmix/` | bf16 A × MXFP4, int4 or bf16 W | atomic scatter, optional persistent | 1D, N fastest |
| `moe_sorting_kernel.py` | token sort by expert | — | — |

`moe_gemm_2stage` has f16/bf16/f32 outputs. `mxfp_moe` stage 1 fuses gate+up, SiLU
and an fp4 re-quantization of the intermediate; its MXFP4-out stage 2 is persistent. `moe_2stage_a16wmix` issues
one K=32 MFMA (`mfma_f32_16x16x32_bf16`) per K step on gfx950 and two K=16 MFMAs on any other target
(`a16wmix_use_k16`, `moe_2stage_a16wmix/utils.py:26-38`).

`mxfp_moe` uses its own sorting contract (`cumsum` plus `m_indices`, `mxfp_moe/__init__.py:4-17`).

**In the baseline aiter** (`aiter/ops/flydsl/kernels/`): the FlyDSL code that aiter's `fused_moe` may dispatch to
by tuned row (other rows run CK or HIP kernels):

| FlyDSL v0.3.2 | baseline aiter | How they relate |
|---|---|---|
| `mxfp_moe/` | `mxfp4_gemm1.py` (`compile_gemm1_a4w4_port` :775), `mxfp4_gemm2.py` (`compile_gemm2_a4w4_port` :86); hosts `aiter/ops/flydsl/mxfp4_gemm{1,2}_kernels.py` | one pipeline, "ported back from aiter" into FlyDSL (`mxfp_moe/__init__.py:6`); the copies have diverged since |
| `moe_2stage_a16wmix/` | `moe_2stage_a16wmix/` (`compile_gemm1_a16w4_port` `gemm1.py:375`, `compile_gemm2_a16w4_port` `gemm2.py:304`) | the same design (persistent above `4 · NUM_CU`, opt-in; aiter's `fused_moe` never passes `persist` to it, `moe_kernels.py:552-553`, `:2048-2074`); the builder defaults `b_cache_mod=2`, but aiter's stage-2 host passes the row's `b_nt`, 0 when unset; line numbers differ |
| `moe_gemm_2stage/` | no copy; only `moe_reduce.py` corresponds (`compile_moe_reduction` :206) | aiter's `flydsl_moe1_*` and non-layout `flydsl_moe2_*` rows run the parametric `mixed_moe_gemm_2stage_common.py` instead, which v0.3.2 no longer ships (`mxfp_moe/__init__.py:16`); its `_abf16_wfp4` and `_abf16_wint4` rows run the `moe_2stage_a16wmix` copy (`aiter/ops/flydsl/moe_kernels.py:641`, `:664`, `:728`, `:747`) |
| `moe_sorting_kernel.py` | `moe_sorting_kernel.py` (`moe_sorting_flydsl` :1934), `UNIT_SIZE = 32` | the same algorithm; aiter sorts with Opus unless `AITER_USE_CK_MOE_SORTING=1` or `AITER_USE_FLYDSL_MOE_SORTING=1` (CK first; `aiter/fused_moe.py:63-66`), and its MXFP4 path with the HIP `aiter.mxfp4_moe_sort` (`aiter/fused_moe.py:161`) |
| — | v2 stage 2: `mxmoe_dispatcher.py` (`mxfp4_moe_gemm2` :616), `mxmoe_gemm_v2.py` (:221) | aiter only |

Most FlyDSL rows in aiter's tuned fused-MoE tables are `flydsl_moe1_*` and `flydsl_moe2_*` (the mixed builders of
`mixed_moe_gemm_2stage_common.py`; the `moe_2stage_a16wmix` copy for the `_abf16_` rows; the v2 stage 2 for
`flydsl_moe2_layout_*`); `flydsl_mxmoe_*` rows are a small minority. Where aiter's `mxfp4_gemm{1,2}` differ from
FlyDSL v0.3.2's `mxfp_moe`: stage 2 is persistent for the plain non-atomic and the MXFP4-out epilogues, not CShuffle
(`_persistent`, `mxfp4_gemm2.py:113`); the non-persistent atomic path keeps the hardware XCD order; the host takes
`use_nt` and `xcd_swizzle` from the tuned row's kernel name (`aiter/fused_moe.py:1646`, `:1833`) instead of
FlyDSL's automatic switch (`../moe/grouped_sorted_tokens.md` §4); and the hosts build a4w4 only, with no fp8-out
epilogue (`_SUPPORTED` in both host files).

## grouped_sorted_tokens §2 How the work is mapped

- Where the stage-1 and stage-2 remap conditions of `../moe/grouped_sorted_tokens.md` §2 sit in the source:
  `mxfp_moe/gemm1.py:752-774` (stage 1 remaps only under `xcd_swizzle > 0`), `mxfp_moe/host.py:110` (default 0),
  `mxfp_moe/gemm2.py:230-254`, `:273-289` (stage 2, both paths). aiter's copy keeps the hardware order on its
  non-persistent path (§ grouped_sorted_tokens §1 above).

- **A guard inside a helper needs `@flyc.jit`.** Only the body of a `@flyc.jit` or `@flyc.kernel` function is
  rewritten, so an `if` in a plain Python helper runs at trace time. On a `Numeric` value (`fx.Int32` arithmetic,
  as `a16wmix`'s `token_id` is) it raises `cannot evaluate dynamic Boolean as Python bool` (`Numeric.__bool__`,
  `python/flydsl/expr/numeric.py:502-505`); on a raw `ArithValue` (an `llvm.load` result, or a compare of raw
  values) it is always true, and the guard disappears with no error. `a16wmix`'s atomic epilogue helper is a
  `@flyc.jit` function so that `if token_id < M` becomes a device branch (`moe_2stage_a16wmix/gemm2.py:39-41`).
  With the guard gone the real rows stay correct, because the sort gives padded rows weight 0, so an accuracy test
  does not catch it; the atomic scatter fires on every padded row instead, all into row M, past the end of an M-row
  output. To test for the guard, give the padded rows weight 1 and check that row M of a one-row-larger output stays
  0: 1.18e5 with the guard dropped at 1024 tokens on 896 experts *(field, E7)*.
- What the dropped guard costs is the padded rows' atomics, all into one row, a time that grows with the padded-row
  count; so what decides is the padded-row share of the sorted rows (each expert's rows padded up to tile-M)
  against the guarded kernel's time. On aiter's copy of `a16wmix` stage 2 (FlyDSL 0.5.0, top-8, tile-M 32, model dim 2048, inter 512 unless
  noted), dropped against guarded *(field, E7)*: bf16 W at 896 experts 5.5× at 128 tokens (95% of rows padded),
  4.2× at 1024 (71%; 1384.0 against 324.9 µs), 3.5× at 4096 (34%), about 0.9-1.1 ms added; 2.6× at 1024 tokens on
  256 experts (31%), 1.24× at 4096 on 64 (2.7%), no difference at 16384 on 32 (0.4%); MXFP4 W at 896 experts 27×
  at 512 tokens with inter 256 (86%; 1486.8 against 55.0 µs) and 10.7× at 128 tokens with model dim 4096 (95%),
  1.13× at 16384 tokens on 64 (0.8%).

## grouped_sorted_tokens §3 Grid shape when the tokens fill only a few M-blocks

- **aiter's v2 stage 2: stage C in fp32.** With `g2_kstatic` the bf16 C default leaves 2 A slots and an extra
  barrier on each of the first KT − 2 K tiles only where `3 × KH_TILE_A > 2 × BN` (`KH_TILE_A` = BK for fp8 A,
  BK / 2 for fp4 A), e.g. fp8 A at BK 256, BN 128 or 256; `mxfp4_moe_gemm2`'s default (fp4 A, BN 256, BK 256) keeps
  3 slots (`mxmoe_dispatcher.py:187–204`, `mxmoe_gemm_v2.py:733–735`); *(field, E1)* in the a8w4 2-slot tiles
  `g2_bf16_lds=False` won every pair, +0.37%.

## grouped_sorted_tokens §4 Cache policy on the weights

- Like `mxfp_moe` stage 1 at small M (FlyDSL's switch, `../moe/grouped_sorted_tokens.md` §4), FlyDSL v0.3.2's
  `a16wmix` stage 2 loads B with the non-temporal cache modifier, here by default (`b_cache_mod=2`,
  `moe_2stage_a16wmix/gemm2.py:517`). aiter's copy has no automatic switch: its host takes the modifier from the
  tuned row's `b_nt` (`_bnt<N>` in the kernel name) and loads B cached when the row gives none
  (`aiter/ops/flydsl/kernels/moe_2stage_a16wmix/__init__.py:228-230`; `aiter/fused_moe.py:1555`).
- Which of the two `a16wmix` stage-2 defaults is faster depends on the M-blocks each expert gets and the w2 bytes
  per expert *(field, E9)* (aiter's copy, FlyDSL 0.5.0, bf16 A × MXFP4 W, atomic, top-16, model dim 3584, one
  32×256 tile per workgroup). Non-temporal B (`b_cache_mod=2`) took 5.7% less time at 112 tokens on 112 local
  experts, inter 3072 (95 valid M-blocks, under one per expert; 101.6 against 107.8 µs), and 2.4% and 3.0% less
  at inter 384 with 896 experts, at 16 tokens (223 valid M-blocks) and at 893 tokens (896, one per expert): gains
  this small can differ by GPU and are to be timed at your own shape. Cached B took 13% less (202.7 against
  235.5 µs) at 2732 tokens on 112 local experts, inter 3072: 2 M-blocks per expert, each reading the expert's
  3072 × 3584 MXFP4 w2 again. At 9397 tokens on 896 experts, inter 384 (5.7 M-blocks per expert) there was no
  difference. A tuned row without `_bnt<N>` runs cached in aiter.
- **aiter's mixed stage 2 drops `b_nt`.** aiter registers every stage-2 kernel with and without a `_bnt2` suffix
  (`aiter/ops/flydsl/moe_kernels.py:302`, `:316`) and, for fp4 and fp8 weights, passes the row's `b_nt` to
  `compile_mixed_moe_gemm2` as an argument "accepted as ignored" (:747, :768-773). `compile_mixed_moe_gemm2_common`
  takes it and discards it (`del b_nt`, `aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py:3448`, `:3459`):
  its w2 load passes no `cache_modifier` (:4256-4265), where stage 1's B load passes `cache_modifier=b_nt` (:992).
  Two fused-MoE kernels restore it. One rewrites the installed builder's source on its first stage-2 compile: it drops
  `del b_nt`, adds `cache_modifier=b_nt` to the w2 load, adds `_nt<b_nt>` to the kernel name so the variants do not
  share a cache entry, and fails if an anchor is not found exactly once
  (`../cases/fused_moe_interleave_swiglu_hidden7168.md` §1).

  The other carries its own copy of the builder with `cache_modifier=b_nt` on the w2 load. What it costs:
  `../moe/grouped_sorted_tokens.md` §4.

## grouped_sorted_tokens §6 Stage 2: atomics or split + reduce

- **`moe_gemm_2stage` stage 2** (`compile_moe_gemm2`, `moe_gemm_2stage/gemm2.py:595-619`): `out_dtype` "f16",
  "bf16" or "f32" picks the atomic form; `accumulate=True`, the default, adds into the output with atomics, and
  `accumulate=False` writes the per-(token, slot) partials, f16/bf16 only, for `compile_moe_reduction`
  (`moe_gemm_2stage/moe_reduce.py:164-203`).
- **`mxfp_moe` stage 2 variants** (`mxfp_moe/host.py:34-48`): atomic at BM 16/32/64 with or without non-temporal
  B, non-atomic, CShuffle, MXFP4-out and fp8-out at BM 128 (CShuffle also at 32/64). FlyDSL's host defaults
  `xcd_swizzle = 3` for the non-atomic and fp8-out epilogues and routes BM-128 non-atomic to CShuffle
  (`mxfp_moe/host.py:202-209`); aiter's takes these from the tuned row (§ grouped_sorted_tokens §1 above).
- The e2m1 pack and unpack of MXFP4 route rows are `rocdl.cvt_scalef32_pk_fp4_bf16` (the ROCDL dialect op that
  `python/flydsl/expr/rocdl/__init__.py:17` re-exports; used at `mxfp_moe/gemm1.py:381`) and
  `rocdl.cvt_scalef32_pk_f32_fp4` (`python/flydsl/expr/rocdl/__init__.py:718`).

## grouped_workflow §2 Step 0 — reference kernels and the body the benchmark reaches

- **FlyDSL v0.3.2's grouped kernels are all MoE GEMMs over sorted token ids** (FlyDSL's `kernels/moe/`,
  `../moe/grouped_sorted_tokens.md`): it ships no NN and no variable-K grouped GEMM. References for those, and the
  kernels most of the other cards measured, are Primus-Turbo's FlyDSL grouped kernels (§ INDEX Kernel map above).
  Turbo pins a newer FlyDSL: copy the technique,
  and check every API you use against v0.3.2.

## grouped_measurement §4 Timing hygiene

- **Compile once and call the compiled object; compile beta=1 builds on a scratch output.** The object
  `flyc.compile` returns skips the per-call work of a `@flyc.jit` launcher, and compiling runs the kernel once
  (§ grouped_host_autotune §2 below; `attention.md` § measurement §6).
- In an in-process A/B (`../moe/grouped_measurement.md` §4), load each version as its own module, and do not
  rebind a global or change a closure value of a launcher that has already been called. On FlyDSL 0.5.0 the
  compile cache is keyed on the traced IR (`_artifact_cache_key` in its `jit_function.py`), so versions that differ
  only in a plain helper read as a global from another directory, or only in a closure dict, each got their own
  binary on a reload, in a second module and in a second process sharing the cache directory, and FlyDSL's own
  launcher re-traced after a global was rebound or a closure dict was changed in place: 0 of 2048 elements stale in
  each of 9 loading forms *(field, E4)*. A host-side launch cache outside FlyDSL (another project's) that keys a launcher by its argument
  signature and does not re-trace keeps the first binary after such a rebinding or in-place change: 2048 of 2048 elements stale
  *(field, E4)*. Check `flydsl.__version__`: these are 0.5.0's rules.

## grouped_measurement Verify

- beta=1 builds were compiled against a scratch output (§ grouped_measurement §4 above).

## grouped_host_autotune §2 Two launch modes: eager and CUDA-graph capture

- **What a call costs (v0.3.2).** Calling a `@flyc.jit` launcher re-checks captured globals, binds the signature
  and rebuilds the cache key before it reaches the cached call state (`JitFunction.__call__`,
  `jit_function.py:1358-1400`). The object returned by `flyc.compile` goes straight to the call state
  (`CompiledFunction.__call__`, `jit_function.py:1613-1635`). Measured gaps: `gemm.md` § autotune §6,
  `attention.md` § measurement §6.
- **Mode split.** Eager calls the compiled object; under capture the raw `@flyc.jit` closure is launched. Turbo
  gives the reason only in a code comment, that the compiled object "regresses under capture" (FP8:2743-2754,
  5060-5074; `run_eager_or_capture`, MX8:79-86). FlyDSL v0.3.2 has no capture-specific path in `jit_function.py`;
  on a bf16 dense GEMM a compiled object built before the capture replayed as fast as the raw closure, but one built
  inside it also recorded its scratch fill and compile-time launch (next bullet): 90.2 against 46.1 µs per one-call
  graph *(field, E6)*. Build the compiled object eagerly, or launch the
  raw closure under capture. *(field, E2)* On a small shape the split took the eager call from 18.4 to 17.2 µs.
- **Compiling runs the kernel once** (`_compile_impl`, `jit_function.py:1662`): build a beta=1 launch against a
  scratch output (`compile_with_scratch_out`, GH:86-95; `../gemm/epilogue.md` §7,
  `gemm.md` § epilogue §7).
- **Pass the stream as an `fx.Stream` argument.** A launcher without one gets a NULL stream slot, i.e. the default
  stream, in its call state (`_build_call_state`, `jit_function.py:1123-1125`).

## grouped_host_autotune §6 beta in the race

- Compile the beta=1 candidates against the scratch output too, not only time them there: compiling runs the kernel
  once and adds one more product into the buffer (§ grouped_host_autotune §2 above).

## grouped_host_autotune §8 Do not let a race swallow build errors

- In FlyDSL a configuration over the LDS limit raises nothing at the call or at `torch.cuda.synchronize()`: the launch
  fails on stderr only, the output is not written, and the next PyTorch kernel launch raises the pending HIP error as
  `torch.AcceleratorError` *(field, E5)* (`gemm.md` § autotune §7).

## grouped_host_autotune Verify

- Under capture either the raw `@flyc.jit` closure or a `flyc.compile` object built before the capture is launched;
  nothing is compiled inside the capture (§ grouped_host_autotune §2 above).

## grouped_group_mapping §5 Tile → group lookup: four forms and their price

- FlyDSL v0.3.2 has every op the lane-resident table needs (DPP scan, ballot and popcount, readlane):
  `rocdl.update_dpp`, `rocdl.ballot`, `rocdl.readlane`, `rocdl.readfirstlane`, and `llvm.intr_ctpop` from
  `flydsl._mlir.dialects.llvm`.

## grouped_group_mapping §7 64-bit group bases, 32-bit in-tile offsets

- Pass large tensors at full rank: a flat view of more than 2^31 elements overflows the int32 shape pack
  (MX4:1616).
- The clamp of a record count at zero is `arith.maxsi(n, 0)` on index values (FP8:3442-3451).

## grouped_lowprec §2 The scale preshuffle is a per-call helper kernel

- In FlyDSL the GEMM's host launcher is its `@flyc.jit` stub: launch the scale repack from it, so the repack costs
  no extra Python dispatch (MX8:1101-1120).

## grouped_lowprec §5 Quantization: a large share of the time, a small lever

- Turbo's grouped MXFP4 quantizer launches its metadata kernel (`pre`) and the quantizer back to back from one
  `@flyc.jit` stub (`primus_turbo/flydsl/quantization/mxfp4_grouped_quant.py:575-597`). Its grouped MXFP8 quantizer,
  the one the card's E16 measured, has no prologue kernel at `ca1fdd67`: each workgroup scans the offsets itself
  (`mxfp8_quant_flydsl.py:884-886`, `:1176`).

## grouped_variable_k §2 A K loop with a run-time trip count

**The chunk loop in v0.3.2.** The outer loop over chunks is a runtime `range(n_chunks)`, which becomes an `scf.for`
with a run-time bound; the inner `range_constexpr(CHUNK)` unrolls at trace time. The cur/next buffer names of the
unrolled body are Python-level, so an even CHUNK is what puts them back in their starting roles at every chunk
boundary (MX8:1428). MX8's tail is a `range_constexpr(chunk)` loop whose steps sit under `if k_abs < k_iters`
(MX8:1574-1615).

**What a runtime loop body may contain (v0.3.2).** The rewriter turns a runtime `range` in a `@flyc.kernel`
body into a body function plus `scf.for` and infers the carried state: every pre-loop name the body assigns,
subscript-assigns (`acc[i] = …`) or calls a method on (`_collect_assigned_vars`,
`compiler/ast_rewriter.py:156-222`). Each carried name must flatten to IR values, i.e. be a DSL value or a
list/tuple/dict/SimpleNamespace of them (`compiler/protocol.py:97-108`); a helper object such as a loader raises
`TypeError: Cannot extract IR values`. On FlyDSL 0.5.0, with nine body forms traced and run over 5 run-time
steps, the carried names were the ones these rules give: a loader the body calls a method on was carried and raised,
the same loader only passed to a plain function was not carried, a name first bound inside the body was not
carried, and `acc[i] = …` on an `fx.make_rmem_tensor` carried the tensor and gave the right sum. A bare Python
`int` carried by the loop is promoted to a DSL value and runs *(field, E8)*.
- Keep the body to calls of plain functions plus rebinding of DSL values. MX8's chunk body is one module-level
  function that returns the eight swapped LDS buffer handles, and the loop carries only those (MX8:1571-1606);
  BF16 hoists its tile bodies into free functions "for the same ast-rewriter reason" (BF16:429).
- Accumulators in register memory (`fx.make_rmem_tensor`) are not carried when the body only passes them to
  functions that update them in place (MX8:1576-1608); writing `acc[i] = …` or calling a method on them in the body
  makes them carried.
- BF16 emits its chunk loop through a helper, `emit_for`, that calls the rewriter's `scf_for_dispatch`
  (`compiler/ast_rewriter.py:1006`) with no carried state (GH:2134-2143); the body is then a plain Python closure,
  and its Python-level buffer rotation is resolved at trace time.
- The three loop forms and what each carries: `debug-flydsl-kernel.md` § The three loop forms.

## grouped_variable_k §4 MX: the lever is when the scales are loaded

- *(field, E3)* In the MXFP8 wgrad change of the card's §4 (`../moe/grouped_variable_k.md` §4), keeping the accumulators
  as SSA values alone gained 0; the scale prefetch gave about all of it. The kept form is a chunk-local body with
  SSA accumulators and per-step scale prefetch, touching register memory (`fx.make_rmem_tensor`, § grouped_variable_k §2
  above) only at chunk boundaries (`_wgrad_ssa_chunk`, MX8:166).

## grouped_variable_k §9 Deep groups: deterministic split-K

- The host launcher of FP8's wgrad is its `@flyc.jit` stub: the reduce kernel is launched from it, on the same
  stream, right after the GEMM (FP8:4617).

## grouped_variable_k Verify

- The runtime loop body carries only DSL values (§ grouped_variable_k §2 above).

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=? pairs, per-kernel CUDA-graph timer, the kept version beside the one before it, remeasured; a8w4 SiTUv2 fused MoE, 112 of 896 experts local, top-16, model dim 3584, inter 3072, at 8 / 12 / 16 / 24 / 32 tokens; L2 flushed per replay, median] `g2_bf16_lds=False` at BM 32, BK 256, BN 128/256: +0.37% [+0.31, +0.44], 5 of 5 cases up; faster by 0.15–0.8 µs in every interleaved pair
- E2 [2026-06, gfx950, FlyDSL ?, N=?, eager per-call time] mode split (compiled object in eager, raw `@flyc.jit` under capture): a small shape's eager call 18.4 → 17.2 µs (~7%) (kernel and shape not named; recorded by 2026-06-17)
- E3 [2026-07, gfx950, FlyDSL ?, N=?, ?] MXFP8 variable-K wgrad with chunk-local SSA accumulators and per-step scale prefetch: 930/1047/530/307 → 851/936/478/274 µs (~9%); SSA accumulators alone 0, scale prefetch alone ≈ all of it (Turbo MXFP8 grouped wgrad, four shapes not named; recorded by 2026-07-05)
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, version 2's output compared element by element with version 1's, each loading form in new processes with a new cache directory, run again on a second GPU] two versions of a launcher differing only in a plain helper read as a global from another directory (x+1, x+2) or in a closure dict (d=1, d=2): elements of version 2's call returning version 1's result 0 of 2048 in 9 forms through FlyDSL's own launch path (two processes sharing the cache under the same or distinct kernel and helper module names, a reload in one process, two launchers in one process with a closure dict or int, one launcher whose module global was rebound or whose closure dict was changed in place after its first call); through a host launch cache keyed on the argument signature, 0 of 2048 in the other 7 forms and 2048 of 2048 after the global rebinding and after the in-place closure change (int32 element-wise kernel over 2048 elements) check: checks/flydsl__moe__10_grouped_measurement_4_timing_hygiene/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, torch 2.11.0+rocm10.0.0, N=1 per configuration, stderr and an output sentinel] static LDS of 167936–262144 B or `SharedAllocator(static=False)` of 196608 B (limit 163840), through the `@flyc.jit` launcher and the `flyc.compile` object: no Python exception at the call or at `torch.cuda.synchronize()`, a HIP error on stderr only, 0 of 16384 outputs written; the next PyTorch kernel raised `torch.AcceleratorError` in 8 of 8 over-limit runs
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, torch 2.11.0+rocm10.0.0, N=8 rounds, median of 20 replays per graph] FlyDSL preshuffle GEMM, bf16, N = K = 4096, captured at M 32 and 128: a `flyc.compile` object built before the capture recorded the same kernel node as the raw `@flyc.jit` closure and replayed at 40.40–40.49 against 40.42–40.46 µs per call; built inside the capture, one call recorded 3 kernel nodes (scratch fill and two GEMM launches) and its graph replayed in 90.21 against 46.05 µs
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] epilogue helper under `@flyc.jit` (guarded) against the same helper as plain Python comparing raw values (guard dropped), guarded / dropped pooled over the GPUs' runs, times on the first GPU: bf16 W, 896 experts, 128 / 1024 / 4096 tokens (95 / 71 / 34% padded rows) 0.183 / 0.236 (324.9 against 1384.0 µs) / 0.289; 256 experts, 1024 tokens (31%) 0.391; 64 experts, 4096 tokens (2.7%) 0.809; 32 experts, 16384 tokens (0.4%) 1.001, no difference; MXFP4 W, 896 experts, 512 tokens, inter 256 (86%) 0.037 (55.0 against 1486.8 µs), 128 tokens, model dim 4096 (95%) 0.094; 64 experts, 16384 tokens (0.8%) 0.881; sum of |row M| of a one-row-larger output with padded rows at weight 1: 0 guarded, 1.18e5 dropped (1024 tokens, 896 experts); with `@flyc.jit` removed and the compare on `Numeric` values the build raised at trace; bf16-W outputs at 47.9 dB SNR or more against an fp32 reference (aiter's copy of FlyDSL's bf16-activation MoE stage 2, atomic epilogue, top-8, tile-M 32, model dim 2048, inter 512 unless given) check: checks/flydsl__moe__05_grouped_sorted_tokens_2_how_the_work_is_/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the names the rewriter passes as loop-carried state recorded at trace, and the kernel's result, run again on a second GPU] nine runtime-`range` body forms over 5 steps: a rebound scalar, `acc[i] = …` on a list, a rebound SimpleNamespace and `acc[i] = …` on a register-memory tensor carried and gave 5.0; a loader object with a method called in the body carried and raised `TypeError: Cannot extract IR values`; the loader or a register-memory tensor only passed to a plain function, and a name first bound in the body, not carried; a bare Python `int` carried, promoted and gave 5 (a probe kernel per form) check: checks/flydsl__moe__20_grouped_variable_k_2_a_k_loop_with_a_run/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] w2 loaded non-temporal (`b_cache_mod=2`) against cached (0), non-temporal / cached pooled over the GPUs' runs, times on the first GPU: inter 384, 896 experts, 16 tokens (223 valid M-blocks) 0.976 (33.70 against 34.59 µs), 893 tokens (896) 0.970 (140.19 against 144.59 µs), 9397 tokens (5143) 1.002, no difference; inter 3072, 112 local experts of 896, 112 tokens (95) 0.943 (101.65 against 107.83 µs), 2732 tokens (225) 1.154 (235.47 against 202.72 µs); the same build twice 1.000-1.0003 (aiter's copy of FlyDSL's bf16-activation × MXFP4-weight MoE stage 2, atomic, top-16, model dim 3584, 32×256 tiles, one per workgroup) check: checks/flydsl__moe__04_grouped_sorted_tokens_1_what_flydsl_v0_3/check_1.py
