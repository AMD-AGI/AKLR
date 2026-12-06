---
title: "MoE in FlyDSL: the FlyDSL side of the moe/ cards"
kind: topic
ops: [moe, fused_moe, grouped_gemm]
dtypes: [mxfp4, mxfp8, fp8, bf16]
regimes: [sorted-token-ids, "few tokens per expert", group-offsets, variable-k]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 where E4, E7–E9 are cited (FlyDSL 0.5.0, rerun on a second GPU); the rest read from FlyDSL, aiter and Primus-Turbo source"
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
  - cases/fused_moe_situv2_a4w4_dim3584.md
---

# MoE in FlyDSL

How to write in FlyDSL what the cards of `../moe/` describe. Each section is named after the card section it serves
(`grouped_variable_k §2` is § 2 of `../moe/grouped_variable_k.md`) and holds only the FlyDSL part: read the card for
the mechanism and the numbers.

Names used on this page:
- "FP8", "BF16", "MX8" and "MX4" are Primus-Turbo's
  `primus_turbo/flydsl/grouped_gemm/grouped_gemm_{fp8,bf16,mxfp8,mxfp4}_kernel.py` and "GH" its
  `primus_turbo/flydsl/utils/gemm_helper.py`, at main `ca1fdd67`; "Turbo" is Primus-Turbo.
- `moe_gemm_2stage`, `mxfp_moe` and `moe_2stage_a16wmix` (`a16wmix`) are the three gfx950 MoE GEMM families in
  FlyDSL v0.3.2's `kernels/moe/`; `moe_a8w4_mxscale_gfx1250.py` targets another architecture.
- Paths under `aiter/` are files of the baseline aiter, `dbd8bf5`. "BM" is tile-M. CShuffle is the epilogue that
  stages C through LDS for wide, coalesced stores.

## Route here when

- A card of `../moe/` ends a section with "In FlyDSL: `../flydsl/moe.md` § …".
- You need the map of FlyDSL's, aiter's and Primus-Turbo's MoE and grouped-GEMM kernels (§ INDEX Kernel map) or
  what FlyDSL v0.3.2 ships for a fused MoE (§ grouped_sorted_tokens §1).

## INDEX Expert GEMM (grouped GEMM)

- Turbo pins a newer FlyDSL; every API named on this page and in the cards exists in v0.3.2.
- FlyDSL v0.3.2 ships no grouped GEMM with K varying per group, so no weight-gradient kernel.

## INDEX Kernel map

#### Primus-Turbo main `ca1fdd67`, `primus_turbo/flydsl/grouped_gemm/`

| File | dtype / passes | Entry points |
|---|---|---|
| `grouped_gemm_bf16_kernel.py` | bf16/fp16: forward NT, dgrad NN, variable-K wgrad | `grouped_gemm_bf16_nt_flydsl_kernel` (:720), `grouped_gemm_bf16_nn_flydsl_kernel` (:888), `grouped_gemm_bf16_variable_k_flydsl_kernel` (:533) |
| `grouped_gemm_fp8_kernel.py` | fp8 E4M3/E5M2 per-tensor scale: forward NT, dgrad NN, variable-K wgrad | `grouped_gemm_fp8_tensorwise_flydsl_kernel` (:2628), `grouped_gemm_fp8_variable_k_tensorwise_flydsl_kernel` (:4980) |
| `grouped_gemm_mxfp8_kernel.py` | MXFP8 (E8M0 per 32): forward and dgrad as NT, variable-K wgrad | `grouped_gemm_mxfp8_flydsl_kernel` (:1239), `grouped_gemm_mxfp8_variable_k_flydsl_kernel` (:1835) |
| `grouped_gemm_mxfp4_kernel.py` | MXFP4: forward and dgrad as NT, variable-K wgrad | `grouped_gemm_mxfp4_flydsl_kernel` (:1589), `grouped_gemm_mxfp4_variable_k_flydsl_kernel` (:2154) |
| `grouped_gemm_{fp8,mxfp8,mxfp4}_glu_kernel.py` | GLU (forward) and dGLU (dgrad): fp8 and MXFP4 fuse them into the GEMM epilogue; MXFP8 runs a separate GLU + dual-quantization kernel. The MX variants also quantize the output | e.g. `grouped_gemm_fp8_tensorwise_epi_glu_flydsl_kernel` (fp8 :138), `grouped_gemm_mxfp4_epi_dglu_quant_flydsl_kernel` (mxfp4 :314) |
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

`kernels/mega_moe/` (dispatch, both GEMMs and combine across GPUs) is not covered by the moe package; aiter's
`MegaMoEV2` dispatch against TP: `../communication/ep_dispatch_combine.md`. aiter's copies: § grouped_sorted_tokens §1.

## few_tokens How to write it

Steps c and f of the head (`../moe/few_tokens.md` § How to write it), in stage 1 of the MXFP4 fused-MoE kernel that
page reads from, are in `../cases/fused_moe_shuffled_16x16_few_tokens.md` §8.

## grouped_sorted_tokens §1 What FlyDSL v0.3.2 ships

| Path | Operands | Stage 2 | Grid |
|---|---|---|---|
| `moe_gemm_2stage/` | fp8 E4M3, int8, int8smooth, int4 W (W4A8) | atomics, or partials + reduce | 2D: x = N, y = M-block |
| `mxfp_moe/` | a4w4, a8w4 (fp8 A × MXFP4 W), gfx950 | atomic, non-atomic, CShuffle, MXFP4-/fp8-out | 1D, N fastest |
| `moe_2stage_a16wmix/` | bf16 A × MXFP4, int4 or bf16 W | atomic scatter, optional persistent | 1D, N fastest |
| `moe_sorting_kernel.py` | token sort by expert | — | — |

`moe_gemm_2stage` has f16/bf16/f32 outputs. `mxfp_moe` stage 1 fuses gate+up, SiLU and an fp4 re-quantization of
the intermediate, with its own sorting contract (`cumsum` plus `m_indices`, `mxfp_moe/__init__.py:4-17`).
`moe_2stage_a16wmix` issues one K=32 MFMA per K step on gfx950, two K=16 elsewhere
(`moe_2stage_a16wmix/utils.py:26-38`).

**In the baseline aiter** (`aiter/ops/flydsl/kernels/`), the FlyDSL code `fused_moe` may dispatch to by tuned row:

| FlyDSL v0.3.2 | baseline aiter | How they relate |
|---|---|---|
| `mxfp_moe/` | `mxfp4_gemm1.py` (`compile_gemm1_a4w4_port` :775), `mxfp4_gemm2.py` (`compile_gemm2_a4w4_port` :86); hosts `aiter/ops/flydsl/mxfp4_gemm{1,2}_kernels.py` | one pipeline, "ported back from aiter" into FlyDSL (`mxfp_moe/__init__.py:6`); the copies have diverged since |
| `moe_2stage_a16wmix/` | `moe_2stage_a16wmix/` (`compile_gemm1_a16w4_port` `gemm1.py:375`, `compile_gemm2_a16w4_port` `gemm2.py:304`) | the same design (persistent above `4 · NUM_CU`, opt-in; aiter's `fused_moe` never passes `persist`, `moe_kernels.py:552-553`, `:2048-2074`); the builder defaults `b_cache_mod=2`, but aiter's stage-2 host passes the row's `b_nt`, 0 when unset |
| `moe_gemm_2stage/` | no copy; only `moe_reduce.py` corresponds (`compile_moe_reduction` :206) | aiter's `flydsl_moe1_*` and non-layout `flydsl_moe2_*` rows run the parametric `mixed_moe_gemm_2stage_common.py`, which v0.3.2 no longer ships (`mxfp_moe/__init__.py:16`); its `_abf16_wfp4` and `_abf16_wint4` rows run the `moe_2stage_a16wmix` copy (`aiter/ops/flydsl/moe_kernels.py:641`, `:664`, `:728`, `:747`) |
| `moe_sorting_kernel.py` | `moe_sorting_kernel.py` (`moe_sorting_flydsl` :1934), `UNIT_SIZE = 32` | the same algorithm; aiter sorts with Opus unless `AITER_USE_CK_MOE_SORTING=1` or `AITER_USE_FLYDSL_MOE_SORTING=1` (`aiter/fused_moe.py:63-66`), and its MXFP4 path with the HIP `aiter.mxfp4_moe_sort` (`aiter/fused_moe.py:161`) |
| — | v2 stage 2: `mxmoe_dispatcher.py` (`mxfp4_moe_gemm2` :616), `mxmoe_gemm_v2.py` (:221) | aiter only |

Most FlyDSL rows in aiter's tuned tables are `flydsl_moe1_*` / `flydsl_moe2_*`; `flydsl_mxmoe_*` rows are a small
minority. aiter's `mxfp4_gemm{1,2}` differ from v0.3.2's `mxfp_moe`: stage 2 is persistent for the plain
non-atomic and MXFP4-out epilogues, not CShuffle (`mxfp4_gemm2.py:113`); the non-persistent atomic path keeps the
hardware XCD order; `use_nt` and `xcd_swizzle` come from the tuned row's kernel name (`aiter/fused_moe.py:1646`,
`:1833`), not FlyDSL's automatic switch (`../moe/grouped_sorted_tokens.md` §4); the hosts build a4w4 only.

## grouped_sorted_tokens §2 How the work is mapped

- The remap conditions of `../moe/grouped_sorted_tokens.md` §2 in the source: `mxfp_moe/gemm1.py:752-774` (stage
  1 remaps only under `xcd_swizzle > 0`, default 0 at `mxfp_moe/host.py:110`), `mxfp_moe/gemm2.py:230-254`,
  `:273-289` (stage 2).
- **A guard inside a helper needs `@flyc.jit`.** Only a `@flyc.jit` or `@flyc.kernel` body is rewritten, so an `if`
  in a plain helper runs at trace time: on a `Numeric` value it raises `cannot evaluate dynamic Boolean as Python
  bool` (`python/flydsl/expr/numeric.py:502-505`); on a raw `ArithValue` it is always true and the guard silently
  disappears. `a16wmix`'s atomic epilogue helper is `@flyc.jit` so that `if token_id < M` is a device branch
  (`moe_2stage_a16wmix/gemm2.py:39-41`). Without it the real rows stay correct (padded rows have weight 0), so
  accuracy tests miss it, but every padded row's atomics land in row M, past the output. To test: give padded rows
  weight 1 and check row M of a one-row-larger output stays 0 (1.18e5 with the guard dropped) *(field, E7)*.
- The cost of the dropped guard follows the padded-row share of the sorted rows against the guarded kernel's time:
  on aiter's copy of `a16wmix` stage 2, dropped against guarded 4.2× at 71% padded (1384.0 against 324.9 µs), 27× on MXFP4 W at 86%, no difference at 0.4% *(field, E7)*.

## grouped_sorted_tokens §3 Grid shape when the tokens fill only a few M-blocks

- **aiter's v2 stage 2: stage C in fp32.** With `g2_kstatic` the bf16 C default leaves 2 A slots and an extra
  barrier on the first KT − 2 K tiles where `3 × KH_TILE_A > 2 × BN` (`KH_TILE_A` = BK for fp8 A, BK / 2 for fp4 A),
  e.g. fp8 A at BK 256, BN 128 or 256 (`mxmoe_dispatcher.py:187–204`, `mxmoe_gemm_v2.py:733–735`); in the a8w4
  2-slot tiles `g2_bf16_lds=False` won every pair, +0.37% *(field, E1)*.

## grouped_sorted_tokens §4 Cache policy on the weights

- FlyDSL v0.3.2's `a16wmix` stage 2 loads B non-temporal by default (`b_cache_mod=2`,
  `moe_2stage_a16wmix/gemm2.py:517`). aiter's copy takes the modifier from the tuned row's `b_nt` (`_bnt<N>` in the
  kernel name) and loads B cached when the row gives none
  (`aiter/ops/flydsl/kernels/moe_2stage_a16wmix/__init__.py:228-230`; `aiter/fused_moe.py:1555`).
- Which default is faster depends on the M-blocks per expert and the w2 bytes per expert *(field, E9)* (aiter's
  copy, bf16 A × MXFP4 W, atomic, top-16, model dim 3584): non-temporal took 5.7% less time under one M-block per expert (112 tokens on 112 local experts, inter 3072);
  cached took 13% less at 2 M-blocks per expert (2732 tokens), each M-block reading the expert's w2 again; no
  difference at 5.7 M-blocks per expert.
- **aiter's mixed stage 2 drops `b_nt`.** For fp4 and fp8 weights aiter passes the row's `b_nt` to
  `compile_mixed_moe_gemm2` "accepted as ignored" (`aiter/ops/flydsl/moe_kernels.py:747`, :768-773);
  `compile_mixed_moe_gemm2_common` discards it (`del b_nt`,
  `aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py:3448`) and its w2 load passes no `cache_modifier`
  (:4256-4265). Two fused-MoE kernels restore it: one patches the installed builder's source on its first stage-2
  compile (drops `del b_nt`, adds `cache_modifier=b_nt` and `_nt<b_nt>` to the kernel name, fails if an anchor is
  not found exactly once: `../cases/fused_moe_interleave_swiglu_hidden7168.md` §1).

  The other carries its own copy of the builder. What it costs: `../moe/grouped_sorted_tokens.md` §4.

## grouped_sorted_tokens §6 Stage 2: atomics or split + reduce

- **`moe_gemm_2stage` stage 2** (`moe_gemm_2stage/gemm2.py:595-619`): `accumulate=True` (default) adds into the
  output with atomics; `accumulate=False` writes per-(token, slot) partials, f16/bf16 only, for
  `compile_moe_reduction` (`moe_gemm_2stage/moe_reduce.py:164-203`).
- **`mxfp_moe` stage 2 variants** (`mxfp_moe/host.py:34-48`): atomic at BM 16/32/64 with or without non-temporal
  B, non-atomic, CShuffle, MXFP4-out and fp8-out at BM 128 (CShuffle also at 32/64). FlyDSL's host defaults
  `xcd_swizzle = 3` for the non-atomic and fp8-out epilogues and routes BM-128 non-atomic to CShuffle
  (`mxfp_moe/host.py:202-209`).
- MXFP4 pack and unpack: `rocdl.cvt_scalef32_pk_fp4_bf16` (`mxfp_moe/gemm1.py:381`) and
  `rocdl.cvt_scalef32_pk_f32_fp4` (`python/flydsl/expr/rocdl/__init__.py:718`).

## grouped_workflow §2 Step 0 — reference kernels and the body the benchmark reaches

- **FlyDSL v0.3.2's grouped kernels are all MoE GEMMs over sorted token ids**: no NN and no variable-K grouped GEMM.
  References for those are Primus-Turbo's FlyDSL grouped kernels (§ INDEX Kernel map); Turbo pins a newer FlyDSL,
  so copy the technique and check every API against v0.3.2.

## grouped_measurement §4 Timing hygiene

- **Compile once and call the compiled object; compile beta=1 builds on a scratch output** (§ grouped_host_autotune
  §2 below; `attention.md` § measurement §6).
- In an in-process A/B (`../moe/grouped_measurement.md` §4), load each version as its own module, and do not rebind
  a global or change a closure value of a launcher already called. FlyDSL 0.5.0's own launcher keys its cache on the
  traced IR and re-traced correctly in all 9 loading forms tried; a host-side launch cache keyed on the argument
  signature kept the first binary after such a rebinding: 2048 of 2048 elements stale *(field, E4)*. Check
  `flydsl.__version__`: these are 0.5.0's rules.

## grouped_measurement Verify

- beta=1 builds were compiled against a scratch output (§ grouped_measurement §4 above).

## grouped_host_autotune §2 Two launch modes: eager and CUDA-graph capture

- **What a call costs (v0.3.2).** A `@flyc.jit` launcher call re-checks captured globals, binds the signature and
  rebuilds the cache key (`JitFunction.__call__`, `jit_function.py:1358-1400`); the `flyc.compile` object goes
  straight to the call state (`jit_function.py:1613-1635`). Measured gaps: `gemm.md` § autotune §6, `attention.md` §
  measurement §6.
- **Mode split.** Turbo calls the compiled object eagerly and launches the raw `@flyc.jit` closure under capture
  (FP8:2743-2754, 5060-5074; MX8:79-86); on a small shape the split took the eager call from 18.4 to 17.2 µs
  *(field, E2)*. A compiled object built before the capture replays as fast as the raw closure; one built inside it
  also records its scratch fill and compile-time launch: 90.2 against 46.1 µs per one-call graph *(field, E6)*.
- **Compiling runs the kernel once** (`jit_function.py:1662`): build a beta=1 launch against a scratch output
  (`compile_with_scratch_out`, GH:86-95; `../gemm/epilogue.md` §7, `gemm.md` § epilogue §7).
- **Pass the stream as an `fx.Stream` argument**; without one the launcher uses the default stream
  (`jit_function.py:1123-1125`).

## grouped_host_autotune §6 beta in the race

- Compile the beta=1 candidates against the scratch output too: compiling runs the kernel once and adds one more
  product into the buffer.

## grouped_host_autotune §8 Do not let a race swallow build errors

- A configuration over the LDS limit raises nothing at the call or at `torch.cuda.synchronize()`: the launch fails on
  stderr only, the output is not written, and the next PyTorch launch raises `torch.AcceleratorError` *(field, E5)*
  (`gemm.md` § autotune §7).

## grouped_host_autotune Verify

- Under capture either the raw `@flyc.jit` closure or a `flyc.compile` object built before the capture is launched;
  nothing is compiled inside the capture.

## grouped_group_mapping §5 Tile → group lookup: four forms and their price

- v0.3.2 has every op the lane-resident table needs: `rocdl.update_dpp`, `rocdl.ballot`, `rocdl.readlane`,
  `rocdl.readfirstlane`, and `llvm.intr_ctpop` from `flydsl._mlir.dialects.llvm`.

## grouped_group_mapping §7 64-bit group bases, 32-bit in-tile offsets

- Pass large tensors at full rank: a flat view of more than 2^31 elements overflows the int32 shape pack (MX4:1616).
- The clamp of a record count at zero is `arith.maxsi(n, 0)` on index values (FP8:3442-3451).

## grouped_lowprec §2 The scale preshuffle is a per-call helper kernel

- Launch the scale repack from the GEMM's `@flyc.jit` host stub, so it costs no extra Python dispatch
  (MX8:1101-1120).

## grouped_lowprec §5 Quantization: a large share of the time, a small lever

- Turbo's grouped MXFP4 quantizer launches its metadata kernel and the quantizer back to back from one `@flyc.jit`
  stub (`primus_turbo/flydsl/quantization/mxfp4_grouped_quant.py:575-597`). Its grouped MXFP8 quantizer, the one the
  card's E16 measured, has no prologue kernel: each workgroup scans the offsets itself
  (`mxfp8_quant_flydsl.py:884-886`, `:1176`).

## grouped_variable_k §2 A K loop with a run-time trip count

**The chunk loop in v0.3.2.** The outer loop is a runtime `range(n_chunks)` (`scf.for`); the inner
`range_constexpr(CHUNK)` unrolls at trace time. The cur/next buffer names are Python-level, so an even CHUNK puts
them back in their starting roles at every chunk boundary (MX8:1428). MX8's tail is a `range_constexpr(chunk)` loop
under `if k_abs < k_iters` (MX8:1574-1615).

**What a runtime loop body may contain (v0.3.2).** The rewriter carries every pre-loop name the body assigns,
subscript-assigns (`acc[i] = …`) or calls a method on (`compiler/ast_rewriter.py:156-222`). Each must flatten to IR
values (a DSL value, or a list/tuple/dict/SimpleNamespace of them, `compiler/protocol.py:97-108`); a helper object
such as a loader raises `TypeError: Cannot extract IR values`. Verified on nine body forms: a loader only passed to
a plain function, and a name first bound in the body, are not carried; a bare Python `int` is promoted and runs
*(field, E8)*.
- Keep the body to calls of plain functions plus rebinding of DSL values: MX8's chunk body is one module-level
  function returning the eight swapped LDS buffer handles (MX8:1571-1606); BF16 hoists its tile bodies into free
  functions (BF16:429).
- Register-memory accumulators (`fx.make_rmem_tensor`) are not carried when only passed to functions that update
  them in place (MX8:1576-1608).
- BF16 emits its chunk loop through `emit_for`, calling `scf_for_dispatch` (`compiler/ast_rewriter.py:1006`) with
  no carried state (GH:2134-2143); its buffer rotation resolves at trace time.
- The three loop forms and what each carries: `debug-flydsl-kernel.md` § The three loop forms.

## grouped_variable_k §4 MX: the lever is when the scales are loaded

- In the MXFP8 wgrad change of `../moe/grouped_variable_k.md` §4, SSA accumulators alone gained 0; the scale
  prefetch gave about all of it *(field, E3)*. The kept form: chunk-local body, SSA accumulators, per-step scale
  prefetch, register memory touched only at chunk boundaries (`_wgrad_ssa_chunk`, MX8:166).

## grouped_variable_k §9 Deep groups: deterministic split-K

- FP8's wgrad launches the reduce kernel from its `@flyc.jit` stub, on the same stream, right after the GEMM
  (FP8:4617).

## grouped_variable_k Verify

- The runtime loop body carries only DSL values (§ grouped_variable_k §2 above).

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=? pairs, per-kernel CUDA-graph timer, the kept version beside the one before it, remeasured; a8w4 SiTUv2 fused MoE, 112 of 896 experts local, top-16, model dim 3584, inter 3072, at 8 / 12 / 16 / 24 / 32 tokens; L2 flushed per replay, median] `g2_bf16_lds=False` at BM 32, BK 256, BN 128/256: +0.37% [+0.31, +0.44], 5 of 5 cases up; faster by 0.15–0.8 µs in every interleaved pair
- E2 [2026-06, gfx950, FlyDSL ?, N=?, eager per-call time] mode split (compiled object in eager, raw `@flyc.jit` under capture): a small shape's eager call 18.4 → 17.2 µs (~7%) (kernel and shape not named; recorded by 2026-06-17)
- E3 [2026-07, gfx950, FlyDSL ?, N=?, ?] MXFP8 variable-K wgrad with chunk-local SSA accumulators and per-step scale prefetch: 930/1047/530/307 → 851/936/478/274 µs (~9%); SSA accumulators alone 0, scale prefetch alone ≈ all of it (Turbo MXFP8 grouped wgrad, four shapes not named; recorded by 2026-07-05)
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, version 2's output compared element by element with version 1's, each loading form in new processes with a new cache directory, rerun on a second GPU] two versions of a launcher differing only in a plain helper read as a global from another directory (x+1, x+2) or in a closure dict (d=1, d=2): elements of version 2's call returning version 1's result 0 of 2048 in 9 forms through FlyDSL's own launch path (two processes sharing the cache under the same or distinct kernel and helper module names, a reload in one process, two launchers in one process with a closure dict or int, one launcher whose module global was rebound or whose closure dict was changed in place after its first call); through a host launch cache keyed on the argument signature, 0 of 2048 in the other 7 forms and 2048 of 2048 after the global rebinding and after the in-place closure change (int32 element-wise kernel over 2048 elements) check: checks/flydsl__moe__10_grouped_measurement_4_timing_hygiene/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, torch 2.11.0+rocm10.0.0, N=1 per configuration, stderr and an output sentinel] static LDS of 167936–262144 B or `SharedAllocator(static=False)` of 196608 B (limit 163840), through the `@flyc.jit` launcher and the `flyc.compile` object: no Python exception at the call or at `torch.cuda.synchronize()`, a HIP error on stderr only, 0 of 16384 outputs written; the next PyTorch kernel raised `torch.AcceleratorError` in 8 of 8 over-limit runs
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, torch 2.11.0+rocm10.0.0, N=8 rounds, median of 20 replays per graph] FlyDSL preshuffle GEMM, bf16, N = K = 4096, captured at M 32 and 128: a `flyc.compile` object built before the capture recorded the same kernel node as the raw `@flyc.jit` closure and replayed at 40.40–40.49 against 40.42–40.46 µs per call; built inside the capture, one call recorded 3 kernel nodes (scratch fill and two GEMM launches) and its graph replayed in 90.21 against 46.05 µs
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired flushed CUDA-graph replays, rerun on a second GPU] epilogue helper under `@flyc.jit` (guarded) against the same helper as plain Python comparing raw values (guard dropped), guarded / dropped pooled over GPUs, times on the first GPU: bf16 W, 896 experts, 128 / 1024 / 4096 tokens (95 / 71 / 34% padded rows) 0.183 / 0.236 (324.9 against 1384.0 µs) / 0.289; 256 experts, 1024 tokens (31%) 0.391; 64 experts, 4096 tokens (2.7%) 0.809; 32 experts, 16384 tokens (0.4%) 1.001, no difference; MXFP4 W, 896 experts, 512 tokens, inter 256 (86%) 0.037 (55.0 against 1486.8 µs), 128 tokens, model dim 4096 (95%) 0.094; 64 experts, 16384 tokens (0.8%) 0.881; sum of |row M| of a one-row-larger output with padded rows at weight 1: 0 guarded, 1.18e5 dropped (1024 tokens, 896 experts); with `@flyc.jit` removed and the compare on `Numeric` values the build raised at trace; bf16-W outputs at 47.9 dB SNR or more against an fp32 reference (aiter's copy of FlyDSL's bf16-activation MoE stage 2, atomic epilogue, top-8, tile-M 32, model dim 2048, inter 512 unless given) check: checks/flydsl__moe__05_grouped_sorted_tokens_2_how_the_work_is_/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the names the rewriter passes as loop-carried state recorded at trace, and the kernel's result, rerun on a second GPU] nine runtime-`range` body forms over 5 steps: a rebound scalar, `acc[i] = …` on a list, a rebound SimpleNamespace and `acc[i] = …` on a register-memory tensor carried and gave 5.0; a loader object with a method called in the body carried and raised `TypeError: Cannot extract IR values`; the loader or a register-memory tensor only passed to a plain function, and a name first bound in the body, not carried; a bare Python `int` carried, promoted and gave 5 (a probe kernel per form) check: checks/flydsl__moe__20_grouped_variable_k_2_a_k_loop_with_a_run/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired flushed CUDA-graph replays, rerun on a second GPU] w2 loaded non-temporal (`b_cache_mod=2`) against cached (0), non-temporal / cached pooled over GPUs, times on the first GPU: inter 384, 896 experts, 16 tokens (223 valid M-blocks) 0.976 (33.70 against 34.59 µs), 893 tokens (896) 0.970 (140.19 against 144.59 µs), 9397 tokens (5143) 1.002, no difference; inter 3072, 112 local experts of 896, 112 tokens (95) 0.943 (101.65 against 107.83 µs), 2732 tokens (225) 1.154 (235.47 against 202.72 µs); the same build twice 1.000-1.0003 (aiter's copy of FlyDSL's bf16-activation × MXFP4-weight MoE stage 2, atomic, top-16, model dim 3584, 32×256 tiles, one per workgroup) check: checks/flydsl__moe__04_grouped_sorted_tokens_1_what_flydsl_v0_3/check_1.py
