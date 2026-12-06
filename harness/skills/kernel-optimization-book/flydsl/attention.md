---
title: "Attention in FlyDSL: the FlyDSL side of the attention/ cards"
kind: topic
ops: [attention, mla]
dtypes: [bf16, fp16, fp8]
regimes: [many query rows, few query rows, paged KV, dQ dK dV]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (the sections with evidence marks, FlyDSL 0.5.0, run again on a second GPU); the rest is source-semantics, read from FlyDSL v0.3.2 and its LLVM"
sources:
  - ROCm/FlyDSL@dd8373349:kernels/attention/
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1633
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1651
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1662
  - ROCm/FlyDSL@dd8373349:python/flydsl/utils/env.py:249
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:888
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py:17
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/cdna4.py:31
  - ROCm/FlyDSL@dd8373349:lib/Dialect/FlyROCDL/CDNA4/CopyAtom.cpp:146
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:92
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:2725
  - ROCm/FlyDSL@dd8373349:kernels/attention/swa_gfx950.py:233
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/primitive.py:325
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:3500
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/cdna4.py:80
  - ROCm/FlyDSL@dd8373349:lib/Dialect/FlyROCDL/CDNA4/MmaAtom.cpp:245
  - ROCm/FlyDSL@dd8373349:lib/Dialect/FlyROCDL/CDNA4/MmaAtom.cpp:67
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_gfx950.py:73
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_gfx950.py:970
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:66
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/backends/rocm.py:52
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/ast_rewriter.py:670
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/gpu.py:73
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/primitive.py:329
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py:107
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:744
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/llvm_options.py:22
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/kernel_function.py:157
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_gfx950.py:1018
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/inline_asm.py:55
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py:96
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py:810
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/math.py:192
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/utils/arith.py:526
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/kernel_function.py:250
  - ROCm/FlyDSL@dd8373349:lib/Conversion/FlyToROCDL/FastMathOps.cpp:35
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:432
  - cases/biased_topk_eager_host_time.md
  - cases/fp8_moe_gluon_dim6144.md
  - cases/fp8_paged_mqa_logits.md
  - cases/mhc_fused_post_pre.md
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_sparse_fp8_kv_pool.md
  - cases/mla_varlen_many_query_rows.md
---

# Attention in FlyDSL

The FlyDSL part of the `../attention/` cards: each section is named after the card section it serves (`softmax §2`
is § 2 of the softmax card); read the card for the mechanism and the numbers. FlyDSL facts are for v0.3.2.

## Route here when

- A card of `../attention/` ends a section with "In FlyDSL: `../flydsl/attention.md` § …".
- You need the map of FlyDSL's own attention kernels, § INDEX FlyDSL's own attention code (v0.3.2,
  `kernels/attention/`), or the FlyDSL JIT rules for timing a kernel, § measurement §6.

## INDEX FlyDSL's own attention code (v0.3.2, `kernels/attention/`)

| File | What it is |
|---|---|
| `flash_attn_gfx950.py`, `flash_attn_utils.py`, `flash_attn_interface.py` | bf16/f16 flash forward for gfx950: 8 waves in two phase-staggered groups (load/compute ping-pong), 32x32x16 MFMA, QK computed as S^T, causal loop stopping at the diagonal, per-wave lazy rescale |
| `flash_attn_fp8_gfx950.py` | fp8 flash forward with the same dual-wave structure |
| `flash_attn_generic.py` | f16/bf16 flash-forward builder keeping Q, P and the O accumulators in 32x32 MFMA registers |
| `swa_gfx950.py` | GQA sliding-window forward |
| `mla_fwd_decode.py`, `mla_fwd_decode_m16x8_fp8_fp8.py` | MLA decode: launcher taking split-KV partial buffers, and a 128-head fp8-Q/fp8-KV kernel |
| `pa_decode_fp8.py`, `pa_decode_swa.py`, `pa_decode_tile.py`, `pa_common.py`, `pa_metadata*.py` | paged-KV decode: fp8 with persistent scheduling, sliding window, and a readable tile-programming reference |

There is no dQ/dK/dV kernel in v0.3.2.

## measurement §6 Small shapes, the host and the launcher

- **In hot loops and anything host-bound, call the object `flyc.compile(...)` returns, never the `@flyc.jit`
  launcher.** A direct call re-binds, re-checks globals, rebuilds the cache key and (0.5.0) traces again: 5784 µs
  of host time against 5.67 µs on a vector-add launcher, about 1000 times *(field, E1)*. The compiled object took 15% more than
  `torch.add(out=)` *(field, E1)*. Time both on your own launcher and host.
- The compiled object takes positional arguments only and bakes in `Constexpr` values (`jit_function.py:1651`):
  recompile when one changes.
- **`flyc.compile(fn, *args)` runs `fn` once** (`jit_function.py:1662`): a kernel that accumulates or atomically
  updates its outputs is applied one extra time. Compile on scratch buffers or re-initialise afterwards.

## measurement §7 Cache hygiene

- Where FlyDSL's cache lives and what its key sees: `debug-flydsl-kernel.md` § Before anything else: clear the
  cache, § What the cache key sees.
- Do not count a first call timed with `FLYDSL_DUMP_IR=1`: the dump skips the disk cache, so the first call compiles
  again (1.20 s against 0.62 s into an empty cache, on an MLA decode) *(field, E3)*. The dumped kernel is the
  same: kernel times after warmup match the normal build *(field, E3)*.

## lds §2 Issue transposed reads through the intrinsic, not inline asm

`flydsl.expr.rocdl` re-exports the ROCDL ops (`buffer_ops` is the repo's `kernels/common/buffer_ops.py`, not in the
wheel):
```python
ptr = buffer_ops.create_llvm_ptr(fx.Int64(byte_off), address_space=3)    # !llvm.ptr<3>
v4 = rocdl.ds_read_tr16_b64(v4f16_ty, ptr).result      # op class: take .result
v4 = rocdl.ds_read_tr16_b64_(v4f16_ty, ptr)            # function form
atom = fx.make_copy_atom(rocdl.cdna4.LDSReadTrans16_64b(), bf16)   # copy atom
```
- Other widths: `ds_read_tr8_b64`, `ds_read_tr4_b64`, `ds_read_tr6_b96`; atoms `LDSReadTrans8_64b`,
  `LDSReadTrans4_64b`, `LDSReadTrans6_96b`, or `rocdl.cdna4.LDSReadTrans(granularity, bits)` with only (16, 64),
  (8, 64), (4, 64), (6, 96).
- FlyDSL's dual-wave forward reads V with inline asm (`_ds_read_tr16_b64_imm`); `flash_attn_generic.py` and
  `swa_gfx950.py` use the op and the atom.

## lds §8 Addresses

- An offset with any runtime term (`fx.block_idx` always is) is a runtime value. On a memory-bound LDS-ring GEMM
  that cost nothing: a `block_idx.z` term in every read offset, folded into the base or XORed in, ran within 0.9% of
  Python-int offsets *(field, E4)*. In an LDS-bound loop (attention) it was not measured: read `offset:` on the
  `ds_read`s and the VGPR count in the final ISA, and time both forms when extra VGPRs would cross an occupancy step.
  A static d-tile index returned as a Python int under `if const_expr(<no D split>)` keeps offsets static;
  it is not a measured speedup.

## mfma_layout §5 Choosing the atom per GEMM

- FlyDSL's gfx950 forward builds its QK and P·V atom as `fx.make_mma_atom(fx.rocdl.MFMA(32, 32, 16, self.elem_dtype))`
  (`flash_attn_utils.py:3500`).

## mfma_layout §8 fp8 MFMAs

- The wide-K forms are the scale intrinsics: `rocdl.mfma_scale_f32_16x16x128_f8f6f4`,
  `rocdl.mfma_scale_f32_32x32x64_f8f6f4`, or `rocdl.cdna4.MFMA_Scale(16, 16, 128, …)`, scales starting at 0
  (`cdna4.py:80`, `CDNA4/MmaAtom.cpp:67`). There is no unscaled spelling (`../attention/mfma_layout.md` §8).
- e4m3 → bf16: `rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), word, scale, hi)`. `word` (i32 of four e4m3) and
  `scale` (f32) must be MLIR values (`fx.Int32(w).ir_value()`, `fx.Float32(1.0).ir_value()`); otherwise
  `ValueError: Operand k ... must be a Value` (`language/compile_errors.md`). `hi` False converts bytes 0–1, True
  bytes 2–3; each call is one `v_cvt_scalef32_pk_bf16_fp8`. The result is x·scale (a multiply, unlike the fp32 →
  fp4/fp8 converts, which divide). At scale 1.0 every non-NaN code is bit-equal to torch's e4m3fn → bf16; both NaN
  codes become 0xFFC0 (torch 0x7FC0), so exempt NaN in a bitwise comparison *(field, E5)*. Non-power-of-two scales
  were not tested: compare all 256 codes against torch first.

## registers_occupancy §1 Read the budget from the ISA

- The occupancy target is the `waves_per_eu` compile hint (`backends/rocm.py:58-59`) or `"rocdl.waves_per_eu"` in
  `value_attrs`; both reach LLVM as `amdgpu-waves-per-eu`. FlyDSL's gfx950 forward sets the attribute, default 2
  (`flash_attn_gfx950.py:73, 1001`); for D=128 causal bf16 with 32 q and 8 kv heads it compiles to 246 VGPRs, 0 AGPRs, no spills. Other
  attributes go under `"llvm.passthrough"` (`gemm.md` § INDEX FlyDSL version).
- The register fields are in the `NN_final_isa.s` that `FLYDSL_DUMP_IR=1` writes under `$FLYDSL_DUMP_DIR/<kernel>/`.

## registers_occupancy §6 Code shapes that spill

- A Python `if` on a runtime value becomes an `scf.if` (`compiler/ast_rewriter.py:670`): the names the body assigns
  are its results, yielded unchanged without an `else`. Write the card's remainder as `if j + 1 < end:` assigning
  the accumulators, and each specialization arm the same way. Give each such name a value before the `if`: `None`
  raises. Syntax: `debug-flydsl-kernel.md` § Runtime versus compile-time conditionals.

## registers_occupancy §8 MFMA–VALU co-execution

- The card's pin is `rocdl.sched_barrier(0)` after the `gpu.barrier()` that owns the LDS write, outside
  `range_constexpr` loops (they unroll while traced).

## schedule_sync §1 Scheduling primitives and masks

- `rocdl.sched_group_barrier(mask, size, group_id)` (mask an int or a keyword such as `"transcendental"`),
  `rocdl.sched_barrier(mask)`, `rocdl.iglp_opt(id)`, `rocdl.s_setprio(p)`.

## schedule_sync §2 `sched_group_barrier` recipes

- Diff the `NN_final_isa.s` that `FLYDSL_DUMP_IR=1` writes (§ registers_occupancy §1).

## schedule_sync §6 LLVM scheduler strategy and options

```python
jitfn.compile_hints["llvm_options"] = {"amdgpu-sched-strategy": "max-ilp"}   # changes the ISA
```
- `llvm_options` raises on an unknown name or a string for an int option, but accepts an int for a string option:
  pass each value with the option's type. The card's SLP threshold is `"slp-threshold": 100000` in the same dict.
- **Hint layers merge shallowly and the later wins:** a `CompilationContext.compile_hints(...)` context replaces
  your `llvm_options` whole, silently. On FlyDSL's fp8 dual-wave forward (which compiles inside such a context),
  max-ilp on `jitfn.compile_hints` gave the same ISA; added to the context's dict it changed it *(field, E6)*. Add
  options to the context's dict. A new disk-cache entry (count with dumping off) or the `llvm_options` the compiler
  receives shows whether a hint took effect; ISA hashes do not (register numbering differs between compiles).
- Time the dict, do not copy it: on that MLA prefill, dropping `disable-machine-sink` and turning post-misched off
  was 2.0–2.7% slower than the kernel's own dict at three shapes (no different at the fourth), and max-ilp alone 3.3%
  slower than that pair at one (no different at three) *(field, E7)*; gaps this small can differ by GPU.

## schedule_sync §7 Hazards

- `rocdl.cvt_pk_bf16_f32` is inline asm (v0.3.2, 0.5.0). `.to(fx.BFloat16)` on a 2-element vector or two packed
  scalars gives the same `v_cvt_pk_bf16_f32` as an instruction the scheduler and hazard recognizer see; prefer it.
  In one MLA epilogue the inline asm left 160 `s_nop` against 120 with no time difference *(field, E8)*; in a hot
  loop, diff the ISA and time it.

## schedule_sync §8 Waits and barriers

- `gpu.barrier()` lowers to release fence, `s_barrier`, acquire fence; the backend turns the release into the waits
  outstanding: `s_waitcnt lgkmcnt(0)` with a `ds_write` in flight, nothing for a `buffer_load` into VGPRs, and
  `s_waitcnt vmcnt(0)` for an LDS DMA from `rocdl.raw_ptr_buffer_load_lds` *(field, E2)*. `BufferCopyLDS128b`
  lowers to the same DMA (§ schedule_sync §10), not run here.
- **`gpu.barrier()` does not see an LDS DMA issued as inline asm:** no `vmcnt` wait, and every word read was pre-DMA
  in 20 of 20 launches *(field, E2)*. Such a ring writes its own `s_waitcnt vmcnt`.
- **`rocdl.s_barrier()` is the bare instruction** (FlyDSL's forward: `flash_attn_utils.py:66-76`). After an LDS DMA,
  `s_waitcnt lgkmcnt(0)` + `rocdl.s_barrier()` let waves read stale LDS in 20 of 20 launches, 13–36% of the words;
  `gpu.barrier()` or `rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)` + `rocdl.s_barrier()` read none *(field, E2)*. Wait `vmcnt`
  down to the DMAs you may leave in flight (0 for the slot about to be read) and read the final ISA.

## schedule_sync §10 Pipelining and DMA

- **Cache bits:** the LDS-DMA atoms (`BufferCopyLDS*`, `cdna4.BufferLoadAsyncLDS*`, `cdna4.GlobalLoadAsyncLDS*`)
  always emit `aux = 0`. For `nt`/`sc` call `rocdl.raw_ptr_buffer_load_lds(rsrc, lds_ptr, size, voffset, soffset,
  offset, aux=<python int>)`; an `ir.IntegerAttr` passes too, but `fx.Int32` or an `arith.constant` is silently
  dropped (`expr/rocdl/__init__.py:815-819`; `gemm.md` § epilogue §5). Encoding: sc0 = 1, nt = 2, sc1 = 16
  *(field, E9)*. Their effect on kernel time was not measured. Through the intrinsic the DMA also gets
  `gpu.barrier()`'s `vmcnt` wait (§ schedule_sync §8).

## softmax §2 exp2: one `v_exp_f32` is enough

| Spelling | Lowers to |
|---|---|
| `fx.math.exp2(x)`, `ArithValue.exp2()` / `fx.Float32(x).exp2()` without `afn` | `__ocml_exp2_f32` |
| the same with `fastmath="afn"` or `"fast"`, or under the `fast_fp_math` compile hint | `rocdl.exp2` (pass `convert-rocdl-fastmath-ops`) |
| `rocdl.exp2(T.f32, x)` | `llvm.amdgcn.exp2.f32` |

Cost of each lowering: `../attention/softmax.md` §2.
- The afn rewrite is FlyDSL's own MLIR pass (`FastMathOps.cpp:35`), for f32 scalars and 1-D f32 vectors; LLVM itself
  lowers an `afn` `llvm.exp2.f32` like a plain one.
- A denormal-mode attribute does not make the range-reduced lowering one `v_exp_f32` in v0.3.2: a bare
  `"passthrough"` key is dropped, and `"denormal-fp-math-f32"` under `"llvm.passthrough"` is not read (LLVM reads
  `denormal_fpenv`). FlyDSL's forward's DAZ entries (`flash_attn_gfx950.py:970-1003`) sit under a bare `"passthrough"` and are
  dropped; its single
  `v_exp_f32` comes from `rocdl.exp2` (`_exp2_score_slice`, `flash_attn_utils.py:432`), with `fast_fp_math` and
  `unsafe_fp_math` in its hints (`flash_attn_gfx950.py:1018`).

## softmax §3 Scale, shift, clamp and pack at zero instruction cost

- `Vec(...).to(fx.BFloat16)` on a 2-element f32 vector is one native `v_cvt_pk_bf16_f32`; `rocdl.cvt_pk_bf16_f32` is
  inline asm, invisible to the hazard recognizer, so an MFMA reading the packed P needs explicit padding
  (`../attention/schedule_sync.md` §7; § schedule_sync §7).

## softmax §6.3 Skipping rescales

- Each runtime `if` is one `scf.if` (§ registers_occupancy §6), one branch point in the card's cost; the O and l it
  rescales are its results.
- The empty side-effecting asm that keeps a short skip body a branch, first in the body:
  `llvm.inline_asm(None, [], "", "", has_side_effects=True)` (`flydsl._mlir.dialects.llvm`).

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, host time per call over back-to-back calls with one synchronise at the end (2000 calls of the compiled object and of `torch.add`, 40 direct calls), and with a synchronise before every call, 16 rounds per run with the arm order shuffled, run again on a second GPU] host µs per call, direct `@flyc.jit` call against the object `flyc.compile` returns: 8 arguments 5784 against 5.67 (ratio 1048, 1028–1067), 5 arguments 5759 against 5.64 (1039), 16 arguments 5997 against 6.06 (995); with a synchronise before each call 5801 against 5.39 (1064); `torch.add(out=)` 4.99, the compiled object 1.149 times that (1.131–1.167); control, the compiled object against itself, no difference (vector-add launcher, SIZE 4096 fp32, 3 Constexpr arguments and the stream, fresh runtime cache directory) check: checks/flydsl__attention__02_measurement_6_small_shapes_the_host_and_/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 20 launches per arm and place, every output word checked; waits read from the final ISA, run again on a second GPU] after a 16 B-per-lane LDS DMA (`rocdl.raw_ptr_buffer_load_lds`), waves reading LDS that another wave's DMA fills behind `rocdl.s_waitcnt(lgkmcnt=0)` + `rocdl.s_barrier()` (ISA: `s_waitcnt lgkmcnt(0)` only) read pre-DMA contents in 20 of 20 launches at every place, median wrong words per launch 80,050 of 262,144 (4 waves, 256 blocks, source cold), 41,940 (warm), 1.077M of 4.19M (4096 blocks, cold), 0.550M (warm), 188,100 of 524,288 (8 waves, 256 blocks, cold), 97,190 (warm), 2.449M of 8.39M (8 waves, 4096 blocks, cold), 2.522M (warm); behind `gpu.barrier()` (ISA: `s_waitcnt vmcnt(0)` then `s_barrier`) or `rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)` + `rocdl.s_barrier()`: 0 wrong words at every place; the same DMA as inline asm behind `gpu.barrier()` (ISA: no wait): 262,144 of 262,144 and 4.19M of 4.19M words wrong, 20 of 20 launches; `gpu.barrier()` with a `ds_write_b128` in flight: `s_waitcnt lgkmcnt(0)`; with an ordinary `buffer_load_dwordx4` into VGPRs in flight: no wait, 0 wrong words; control, the `lgkmcnt` arm run twice, 80,050 and 79,570 (test kernel, 4 and 8 waves, 256 and 4096 blocks) check: checks/flydsl__attention__15_schedule_sync_8_waits_and_barriers/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed for kernel time; host time of the first call (call and synchronise) for compile time, run again on a second GPU] first call with `FLYDSL_DUMP_IR=1` / with an empty disk cache / from a warm disk cache: MLA batch 8 1.202 / 0.618 / 0.326 s, batch 112 1.246 / 0.612 / 0.161 s; GEMM M 1 0.128 / 0.075 / 0.035 s, M 128 0.291 / 0.149 / 0.061 s; kernel time of the dump-built binary over the normal build: MLA batch 8 0.9999, batch 112 0.9996, GEMM M 1 0.9999, M 128 0.9997, all no difference; controls (normal build against itself) 0.9995 and 1.0000 (fp8 paged-KV MLA decode, 96 heads, page size 1, batch 8 and 112; GEMM N 1024 K 7168, M 1 and 128) check: checks/flydsl__attention__03_measurement_7_cache_hygiene/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of Python-int LDS read offsets over a runtime `block_idx.z` term (grid z 1, outputs equal): in every read offset M 8 1.0017, M 64 0.9962, M 128 0.9976, M 256 0.9914; folded once into the base pointer 1.0000, 1.0033, 0.9972, 0.9979; XORed after the constant 1.0008, 0.9986, 0.9972, 0.9952; all no difference; control 0.9995 (FlyDSL LDS-ring bf16 GEMM, MFMA 16x16x32, N 896, K 7168) check: checks/flydsl__attention__05_lds_8_addresses/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, output bits of a probe kernel over all 256 e4m3 codes and its final ISA, run again on a second GPU] `rocdl.cvt_scalef32_pk_bf16_fp8` builds with word and scale as `.ir_value()`; a Python float or `fx.Float32` scale, or an `fx.Int32` word, raises `ValueError`; scale 1.0: 0 of 254 non-NaN codes differ from torch e4m3fn → bf16, both NaN codes give 0xFFC0 (torch 0x7FC0); scale 2.0, 0.5, 4.0: 254 of 254 equal x·scale, 2 equal x/scale; ISA: 2 `v_cvt_scalef32_pk_bf16_fp8` for the hi=False and hi=True calls, 1 with `op_sel:[1,0,0]`, no other `v_cvt` (probe kernel) check: checks/flydsl__attention__07_mfma_layout_8_fp8_mfmas/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, `llvm_options` the compiler received, final ISA with register numbers masked, disk-cache entries counted with dumping off, run again on a second GPU] max-ilp on `jitfn.compile_hints` under the launcher's context: compiled `llvm_options` equal the context's dict, ISA equal to the kernel's own build, 0 new cache entries; max-ilp added to the context's dict: ISA differs, 1 new entry; control, two compiles of the kernel's own build: ISA equal after masking (FlyDSL fp8 dual-wave forward as an MLA prefill, 12 heads, qk 192, v 128, n_q 1024, n_kv 8192) check: checks/flydsl__attention__13_schedule_sync_6_llvm_scheduler_strategy_/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] context dict `{post-misched off, lsr-drop}` against the kernel's own `{post-misched on, lsr-drop, disable-machine-sink}`, time ratio own / pair: n_q 4632 n_kv 62932 0.9763 (1161.4 against 1189.4 µs), 7680×33792 0.9727 (943.7 against 970.0 µs), 8192×8192 0.9797 (262.3 against 267.7 µs), 1024×8192 0.9851 (no difference); max-ilp alone over the pair: 1024×8192 1.0333 (68.8 against 66.6 µs), 4632×62932 0.9848, 7680×33792 0.9822, 8192×8192 0.9998 (no difference); control, the kernel's own dict against itself, 1.0005 (FlyDSL fp8 dual-wave forward as an MLA prefill, 12 heads, qk 192, v 128) check: checks/flydsl__attention__13_schedule_sync_6_llvm_scheduler_strategy_/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed; counts from the final ISA, run again on a second GPU] `rocdl.cvt_pk_bf16_f32` (inline asm) against `.to(fx.BFloat16)` on a 2-vector and on two scalars: `v_cvt_pk_bf16_f32` 66 / 66 / 66, `s_nop` 160 / 120 / 120, inline-asm blocks 104 / 38 / 38, LLVM `fptrunc` 0 / 66 / 132; time inline asm over `.to`: n_q×n_kv 1024×1024 1.0042 (24.24 against 24.13 µs), 3072×66048 1.0009, 4096×4096 1.0000, 7680×33792 0.9995, 8192×2048 0.9994, all no difference; control 0.9994 (FlyDSL fp8 dual-wave forward as an MLA prefill, 12 heads, qk 192, v 128, conversions in the epilogue and split combine) check: checks/flydsl__attention__14_schedule_sync_7_hazards/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, cache modifiers read from the final ISA of a one-wave probe kernel per spelling, each compiled in a fresh process with the cache off, its data checked in LDS, run again on a second GPU] atoms `BufferCopyLDS128b`, `BufferCopyLDS32b`, `cdna4.BufferLoadAsyncLDS128b`, `cdna4.GlobalLoadAsyncLDS128b`: no `sc0`/`sc1`/`nt`; `raw_ptr_buffer_load_lds` aux as a Python int 1 / 2 / 17 / 19: `sc0` / `nt` / `sc0 sc1` / `sc0 nt sc1`; `ir.IntegerAttr` 2 / 19: `nt` / `sc0 nt sc1`; `fx.Int32(2)` and `arith.constant(2)`: no bits, no warning; control, aux 2 recompiled, the same (probe kernel) check: checks/flydsl__attention__16_schedule_sync_10_pipelining_and_dma/check_1.py
