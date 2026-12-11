---
title: "FlyDSL v0.3.2 limits that shape a fast gfx950 kernel"
kind: language-note
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 for the statements whose Evidence lines end with a check (FlyDSL 0.5.0 on gfx950, run again on a second GPU); the rest is source-semantics, read from FlyDSL v0.3.2; the Unverified records are single field records"
sources:
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/backends/rocm.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/kernel_function.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_argument.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/gpu.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/typing.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/utils/arith.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/runtime/device.py
  - ROCm/FlyDSL@dd8373349:lib/Conversion/FlyToROCDL/FastMathOps.cpp
  - ROCm/FlyDSL@dd8373349:docs/language/arithmetic_types.md
  - ROCm/FlyDSL@dd8373349:docs/architecture_guide.md
  - cases/bf16_glm52_narrow_n.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/mla_cprr_split_kv.md
  - cases/rmsnorm_triton_hidden6144.md
  - cases/topk_page_slots_radix_select.md
---

# FlyDSL v0.3.2 limits

What FlyDSL v0.3.2 cannot do, or does in a way a kernel author would not guess: the limit, its effect, the
workaround, the source. Probes are compile-only (`COMPILE_ONLY=1 ARCH=gfx950`, no timings) unless their evidence
line records a GPU run; statements whose evidence ends with a check were measured on FlyDSL 0.5.0. Error texts:
`compile_errors.md`.

## Open limits

- **An async-LDS kernel that spills writes wrong results.** With an empty `rocdl.asyncmark()` /
  `wait_asyncmark(0)` pair (as in the gfx950 async-LDS GEMMs) a kernel that spilled matched torch in one workgroup's
  worth of outputs only, at 1 to 171 spills; the same VALU-only kernel without the pair was bit-exact at 11 spills *(field, E32)*. Check
  `.vgpr_spill_count` = 0 in `NN_final_isa.s` for every kernel with the pair; cut live values or `waves_per_eu`.
- **`fx.assume` is a stub** ("WIP, unsupported for now", S1): no range or divisibility fact reaches the compiler.
  State facts on the argument: `flyc.from_dlpack(t, assumed_align=16)`, then
  `.mark_shape_dynamic(dims, divisibility=16)` / `.mark_stride_dynamic(...)` (S2).
- **Two converts are inline asm:** `fx.rocdl.cvt_pk_bf16_f32` and `fx.rocdl.cvt_off_f32_i4` (S3; still in 0.5.0).
  They are pure (S36), so duplicates merge, but LLVM cannot fold or fuse them: two half-used converts packed into one
  word cost 2 converts and 7 VALU against 1 and 3 *(field, E27)*. For f32 → bf16 use `Vector.to(fx.BFloat16)`: LLVM
  selects `v_cvt_pk_bf16_f32` itself, bitwise equal; with full pairs of runtime values both give the same ISA
  *(field, E27)*.
- **Block reduce: keep `WARP_REDUCTIONS`; the block width decides more.** `fx.coop`'s `WARP_REDUCTIONS` writes one
  slot per warp and every thread folds all slots linearly; `RAKING` walks contiguous LDS segments (S4); in 0.5.0
  only `RAKING_COMMUTATIVE_ONLY` and `WARP_REDUCTIONS_NONDETERMINISTIC` need a commutative op. On a one-row-per-
  workgroup RMSNorm (hidden 6144) a 1024-thread block was 2.17× as fast as 256 threads at 4 rows and took 1.14× as
  long at 8192: the crossover lies between 4 and 32 workgroups per CU *(field, E28)*. The linear fold was the fastest
  (its slot reads are LDS broadcasts); the alternatives took up to 1.03× (one-warp fold, per-warp slot reduce),
  1.04-1.06× (`RAKING`) and 1.08-1.22× (`RAKING_COMMUTATIVE_ONLY`) *(field, E28)*; gaps of 2-6% can differ by GPU, so time them at your shape. Do not hand-write a slot fold
  expecting a gain.

## By design

- **No fast-math unless asked** (S5). `a * b + c` on f32x4 is `v_pk_mul_f32` + `v_pk_add_f32`, under
  `with fx.fastmath("contract"):` `v_pk_fma_f32`; default `fx.exp2` wraps each `v_exp_f32` in `v_cndmask` and
  `v_ldexp`, `fastmath="fast"` does not *(field, E1)*. It pays only where VALU math sets the time: on an elementwise f32x4 kernel over 32 Mi floats, no difference at
  1 `exp2` per element (HBM-bound), 2.44× as fast at 64; `contract` 1.66× as fast at 64 mul+add *(field, E29)*. Use
  `with fx.fastmath(...)` around hot math or `flyc.compile[{"fastmath": ...}]` (S5).
- **Integer `/` returns a float; signed `//` floors** (`arith.floordivsi`, S5, S6). Use `//` or shifts for index
  math, `fx.ceildiv` for ceilings.
- **Raw `torch.Tensor` arguments are layout-dynamic:** every dim runtime with divisibility 1, every non-unit stride
  runtime, alignment one element, no unit-stride axis rejected (S7, *(field, E3)*). Index math on shapes and strides
  stays runtime (its cost was not timed). Use `flyc.from_dlpack(t)` (static, one compile per shape) plus
  `.mark_shape_dynamic(dim, divisibility=...)` (S2).
- **`make_buffer_tensor` does not bound the buffer by default:** `max_size=True` writes `num_records = 0xFFFFFFFF`
  (S8). Pass `max_size=False` or `num_records_bytes=` when the descriptor is the mask.
- **Static block dims, or the kernel is compiled for at most 256 lanes.** Static `block=` dims become
  `known_block_size` (S9); a runtime `fx.Int32` block gives `"amdgpu-flat-work-group-size"="1,256"` *(field, E4)*.
  Above 256 runtime lanes HIP rejects the launch and FlyDSL only prints `hipModuleLaunchKernel(…) failed with
  hipErrorLaunchFailure` on stderr: nothing written, `synchronize()` returns, the next torch op raises *(field, E23)*;
  under graph capture a runtime 512-lane launch is left out of the graph silently (grep the capture's stderr) *(field, E26)*. Use
  static block dims or `@flyc.kernel(known_block_size=[x, y, z])` (S9).
- **One `SharedAllocator` per kernel; one LDS symbol per struct leaf** (S9, S10). LLVM does not overlap separate
  allocations with disjoint lifetimes: 16 KiB + 32 KiB phase buffers took 49152 B as two allocations, 32768 B as one
  `@fx.union` *(field, E30)*. Declare barrier-separated phase buffers (A/B stages, then a C-shuffle buffer) as a union
  where LDS limits workgroups per CU (160 KiB per CU), and read `.group_segment_fixed_size`.
- **`waves_per_eu` can split the register file between arch VGPRs and AGPRs.** At W a lane gets 512 / W registers;
  where LLVM cannot rule out AGPR use (an empty asyncmark pair was enough) it splits that in half, live values beyond
  256 / W going to AGPRs, even when the arch half would hold them *(field, E31)*. The split cost 1.12-1.39× the time
  against `"llvm.passthrough": [["amdgpu-agpr-alloc", "0"]]`, and past the arch half it spilled (171 against 11
  spills at W 4) and so wrote wrong results (Open limits) *(field, E31)*. Put `amdgpu-agpr-alloc` 0 beside `waves_per_eu`
  when the accumulators need no AGPRs, and read `.amdhsa_accum_offset`, `.agpr_count` and `.vgpr_spill_count` after
  every change (an MFMA kernel with AGPR accumulators was not timed).
- **Compile hints stick to the jit object:** `flyc.compile[hints](f, ...)` merges into `f.compile_hints` (S11), and a
  later plain call that recompiles still carries them *(field, E5)*. Use one `@flyc.jit` object per hint set.

## Unclassified

- **A bare `passthrough` attribute is dropped silently**; `llvm.passthrough` reaches LLVM *(field, E6)*. FlyDSL's
  flash attention (DAZ, S12) and aiter's FlyDSL fp8 flash attention, fp8 MoE stage-2 GEMM and HSTU kernels lose
  theirs this way. Write `value_attrs={"llvm.passthrough": [[key, value], ...]}` and read it back in `NN_llvm_ir.ll`.
- **An attribute set on `ctx.gpu_module_body` before `.launch()` is lost**: the `gpu.func` is emitted inside
  `.launch()` (S30) *(field, E16)*, as in aiter's MoE and small-M `waves_per_eu` (S31). Use `value_attrs=` or
  `compile_hints`, or walk after `.launch()`.
- **To cap registers use `waves_per_eu`; `amdgpu-num-vgpr` N caps at 2N.** FlyDSL 0.5.0 rejects `maxnreg` with a
  `ValueError`; in 0.3.2 it only reaches `gpu-module-to-binary opts` (S13). `waves_per_eu` W caps arch VGPRs at
  512 / W; `llvm.passthrough` `["amdgpu-num-vgpr", "N"]` at 2N on gfx950, spilling below demand *(field, E33)*. Read
  `.amdhsa_next_free_vgpr` and `.vgpr_spill_count` after either.
- **`FLYDSL_COMPILE_OPT_LEVEL` does not change code:** it only enters the cache key (S11, S14, S15) while
  `rocdl-attach-target` gets `O=2` (S13); 0 and 3 gave byte-identical ISA *(field, E8)*.
- **`FLYDSL_DEBUG_DUMP_ASM=1` alone writes the final ISA on 0.5.0** (`<kernel>/22_final_isa.s` under
  `FLYDSL_DUMP_DIR`) *(field, E9)*; in 0.3.2 (S11, S14) use `FLYDSL_DUMP_IR=1` and read `NN_final_isa.s`.
- **`range(..., init=)` stays a runtime loop with Python-int bounds**, despite `docs/kernel_tuning_guide.md` (S23):
  it becomes `scf_range` and an `scf.for` (S24, S25). `range_constexpr` is the form that unrolls.
- **`fx.Index` is not deprecated** (S26–S28; only `fx.index_cast` is). It is unsigned 64-bit (S29): use `fx.Int64`
  for an offset that can be negative.
- **A 16-byte LDS load the compiler cannot prove aligned is split by its declared alignment:** at `tid·16` plus a
  runtime offset, alignment 4 gave two `ds_read2_b32`, 8 one `ds_read2_b64`, 16 one `ds_read_b128` *(field, E19)*.
  `Vector.load` passes no alignment (S35), so 4-byte elements carry 4. On an LDS-read-bound probe alignment 4 took
  4.60-6.12× as long as 16 with 8 workgroups per CU *(field, E20)*; where the address is provably aligned (aiter's FlyDSL
  fused-MoE stage 1) `alignment=16` changed nothing *(field, E21)*. Count `ds_read2_b32` next to `ds_read_b128` in
  `NN_final_isa.s`; where reads split, build `vector.LoadOp(..., alignment=16)` or `fx.ptr_load` through a 16-byte
  aligned pointer type.
- **LDS overflow does not fail the compile.** `SharedAllocator` has no capacity check (S16; the legacy
  `SmemAllocator` has, S17): 196608 B printed one `local memory … exceeds limit (163840)` line, exited 0 and cached
  the code object *(field, E10)*. Every launch of it only printed `hipModuleLaunchKernel(…) failed with
  hipErrorIllegalState`, wrote nothing, and the next torch launch raised `AcceleratorError`, far from the cause
  *(field, E25)*. Check `.group_segment_fixed_size` ≤ 163840.
- **Arch-dispatched helpers read the host, not `ARCH`.** `fx.rocdl.s_waitcnt`, `fx.rocdl.WMMA` and the
  buffer-descriptor flags call `get_rocm_arch()` (`FLYDSL_GPU_ARCH`, `HSA_OVERRIDE_GFX_VERSION`,
  `rocm_agent_enumerator`, else a non-gfx950 default; S8, S13, S18). Compiling for an RDNA4 target on an MI355X gave
  a CDNA `s_waitcnt` that does not wait for LDS *(field, E11)*. Set `FLYDSL_GPU_ARCH` equal to `ARCH` when compiling
  for another GPU.
- **Raw buffer wrappers drop a non-literal `aux`:** `raw_ptr_buffer_load`, `_load_lds`, `_atomic_fadd` / `_fmax`
  replace an `aux` that is neither a Python `int` nor an `ir.Attribute` with `None` (S19), silently.
- **Native fast math covers f32 `exp2`, `sqrt` and `rsqrt`** (S20, S21): with `fastmath="fast"` each became one
  instruction per lane; `exp` kept its `v_cndmask`s, `log2` and `sin` did not change *(field, E2)*. Use
  `fx.exp2(x * LOG2E, fastmath="fast")` where its precision suffices; for other functions count instructions.
- **`denormal-fp-math-f32` reaches the IR, not the mode register:** denormals stayed, on the GPU too *(field, E12)*.
  Flush in the kernel, and test with a denormal input on the GPU.
- **Two adjacent `fx.barrier()` become one** (S33, S34: the first `canonicalize`). With wave-role branches each wave
  must execute the same number of `s_barrier`: one arm `barrier; barrier`, the other `barrier; ds_write; barrier`
  lost a barrier and read stale LDS in 136-149 of 200 launches *(field, E18)*. Put an empty side-effecting
  `llvm.inline_asm` between the two, and count `s_barrier` per arm in the ISA.
- **Signed `%` truncates while `//` floors** (S6): keep index math non-negative, or use unsigned types.
- **Autotune's online cache ignores the kernel source:** `~/.flydsl/autotune/<function name>.json` is keyed on
  shapes, dtypes, strides, env, toolchain, device and hints (S22). Delete it or set `FLYDSL_AUTOTUNE_CACHE_DIR`
  after editing the kernel or its `Config` list.

## Unverified records

Recorded once, no test case; measure before acting.

- At `waves_per_eu` 4 a 128×128 bf16 4-wave GEMM got 64 arch + 64 AGPRs and spilled 96 VGPRs; `amdgpu-agpr-alloc` 0
  removed the spill *(field, E15)*. An MFMA kernel without an async-LDS pair got no AGPRs at W 4 *(field, E24)*.

## Evidence

- S1 ROCm/FlyDSL@dd8373349:python/flydsl/expr/primitive.py:1380 `fx.assume` docstring "WIP, unsupported for now"
- S2 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_argument.py:644 `from_dlpack` is `dynamic_layout=False`; `assumed_align` :641, `mark_shape_dynamic` :378, `mark_stride_dynamic` :402
- S3 ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/inline_asm.py:11 TODO: remove the v_cvt_off_f32_i4 / v_cvt_pk_bf16_f32 inline-asm wrappers
- S4 ROCm/FlyDSL@dd8373349:python/flydsl/extension/coop/block/reduce.py:79 TODO linear cross-warp fold; RAKING_COMMUTATIVE_ONLY planned, contiguous rake not conflict-free :39; commutative op :26
- S5 ROCm/FlyDSL@dd8373349:docs/language/arithmetic_types.md:307 no hint, no ambient fast-math; `contract` example :277; compile hint :289; integer `/` → Float32 :207
- S6 ROCm/FlyDSL@dd8373349:python/flydsl/expr/utils/arith.py:233 integer `/` → int_to_fp + divf; signed `//` floordivsi :246; signed `%` remsi :256
- S7 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_argument.py:205 layout-dynamic marks all shapes and non-unit strides; alignment = element size :189; no-unit-stride raise :284
- S8 ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py:237 num_records 0xFFFFFFFF by default (docstring :277); get_rocm_arch() in s_waitcnt :46, WMMA :192, descriptor flags :244
- S9 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/kernel_function.py:300 all-int block dims → known_block_size (docstring :338, decorator arg :652); one SharedAllocator :508; value_attrs set unchanged :117
- S10 ROCm/FlyDSL@dd8373349:docs/language/storage_and_allocator.md:166 static mode: one allocation per struct leaf; union: one allocation :169
- S11 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1714 `flyc.compile[hints]` writes into `func.compile_hints`; OPT_LEVEL in cache-key env list :130; dump_asm read only at :911
- S12 ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_gfx950.py:1003 DAZ attributes passed under a bare "passthrough" key
- S13 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/backends/rocm.py:61 maxnreg → `--amdgpu-num-vgpr`, into binary opts :108; `rocdl.waves_per_eu` :135; `O=2` :64; ARCH first :20
- S14 ROCm/FlyDSL@dd8373349:docs/architecture_guide.md:379 FLYDSL_COMPILE_OPT_LEVEL "Optimization level (0–3)"; FLYDSL_DEBUG_DUMP_ASM "Dump final AMD ISA assembly" :389
- S15 ROCm/FlyDSL@dd8373349:python/flydsl/utils/env.py:232 opt_level option; nothing else in python/flydsl reads it
- S16 ROCm/FlyDSL@dd8373349:python/flydsl/expr/gpu.py:257 static LDS allocation emits make_ptr with no size check
- S17 ROCm/FlyDSL@dd8373349:python/flydsl/utils/smem_allocator.py:265 legacy SmemAllocator raises "Shared Memory Overflow"
- S18 ROCm/FlyDSL@dd8373349:python/flydsl/runtime/device.py:46 get_rocm_arch reads FLYDSL_GPU_ARCH / HSA_OVERRIDE_GFX_VERSION; built-in fallback :36
- S19 ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py:799 non-int, non-Attribute aux → None (also :672, :686, :819)
- S20 ROCm/FlyDSL@dd8373349:lib/Conversion/FlyToROCDL/FastMathOps.cpp:36 mapping table holds only math.exp2 → rocdl.exp2
- S21 ROCm/FlyDSL@dd8373349:include/flydsl/Conversion/FlyToROCDL/Passes.td:9 other afn math is routed to device-library calls
- S22 ROCm/FlyDSL@dd8373349:python/flydsl/autotune.py:258 `_make_key`: shape/dtype/stride + arch + toolchain + env, hints :305; file `<fn>.json` :253
- S23 ROCm/FlyDSL@dd8373349:docs/kernel_tuning_guide.md:287 "Constant Python-int bounds make the rewriter unroll the loop and silently ignore `init=`"
- S24 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/ast_rewriter.py:1274 a `range` with an `init` keyword becomes `scf_range` (:1277-1278); only `range` without `init` takes the auto path
- S25 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/ast_rewriter.py:982 `scf_range`: bounds through `_to_index`, `scf.ForOp(start, stop, step, init)` (:987-993)
- S26 ROCm/FlyDSL@dd8373349:docs/kernel_authoring_guide.md:19 "`fx.Index` is deprecated"
- S27 ROCm/FlyDSL@dd8373349:docs/api_stability.md:162 `fx.index_cast` → `fx.Index(x)`, removal declared for v0.4
- S28 ROCm/FlyDSL@dd8373349:python/flydsl/expr/arith.py:46 `"index_cast",  # Deprecated`; `Index` carries no such mark
- S29 ROCm/FlyDSL@dd8373349:python/flydsl/expr/numeric.py:942 `class Index(Integer, ..., width=64, signed=False, ...)`
- S30 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/kernel_function.py:632 calling a `@flyc.kernel` returns a `KernelLauncher`; `launch` emits the gpu.func at :360 and attaches the call's `value_attrs` at :367
- S31 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py:3311 stage 1 sets `rocdl.waves_per_eu` on the module's gpu.funcs before `launcher.launch` (:3312); stage 2 :5628; the small-M HGEMM before its kernel call
- S33 ROCm/FlyDSL@dd8373349:python/flydsl/expr/gpu.py:73 `barrier()` returns `gpu.barrier(...)`
- S34 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/backends/rocm.py:83 `canonicalize` in the pre-binary pipeline, right after `fly-int-swizzle-simplify`
- S35 ROCm/FlyDSL@dd8373349:python/flydsl/expr/typing.py:2002 `Vector.load` builds `vector.LoadOp(result_type, memref, indices)` with no alignment; `Vector.store(..., alignment=None)` at :2016 passes one
- S36 ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/inline_asm.py:65 `cvt_pk_bf16_f32` emits `llvm.inline_asm` with `has_side_effects=False` (:70); so does `cvt_off_f32_i4` (:44, :51)
- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] f32x4 `a*b+c`: 2 `v_pk_mul_f32` + 2 `v_pk_add_f32` by default, 2 `v_pk_fma_f32` under `fx.fastmath("contract")`; `fx.exp2` on 4 lanes: 4 `v_exp_f32` + 8 `v_cndmask_b32` + 4 `v_ldexp_f32` by default, 4 `v_exp_f32` alone with `fastmath="fast"` (probe kernels, f32x4) check: checks/flydsl__language__limits__01_by_design/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] instructions in the kernel without / with `fastmath="fast"`, 4 f32 lanes, 12 for the bare load and store: `exp2` 35 / 12 (8 / 0 `v_cndmask_b32`), `sqrt` 78 / 12 (20 / 0), `rsqrt` 123 / 12 (20 / 0), `exp` 71 / 37 (8 / 8), `log2` 34 / 34, `sin` 551 / 551 (probe kernel, 4 lanes) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, `00_origin.mlir`, run again on a second GPU] argument type of a 100×1000 f32 tensor: raw `(?,?):(?{i64},1)`, `flyc.from_dlpack` `(100,1000):(1000,1)`, plus `mark_shape_dynamic(0, divisibility=4)` `(?{div=4},1000):(1000,1)`; a raw 100×500 view with strides (1000, 2) raised `tensor has no axis with stride == 1` (probe kernel) check: checks/flydsl__language__limits__01_by_design/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] LLVM IR `"amdgpu-flat-work-group-size"="128,128"` and `rocdl.reqd_work_group_size` for `block=(128,1,1)`; `"1,256"` and no `reqd_work_group_size` for a runtime `fx.Int32` block (probe kernel) check: checks/flydsl__language__limits__01_by_design/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] `flyc.compile[{'waves_per_eu': 2}]` on f32 tensors, then a plain call on f16 tensors that recompiled: `f.compile_hints` == `{'waves_per_eu': 2}` and the LLVM IR carries `"amdgpu-waves-per-eu"="2"`; a fresh jit object's plain compile carries none (probe kernel) check: checks/flydsl__language__limits__01_by_design/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] probe attribute under `value_attrs` `passthrough`: last in MLIR stage 10, in no LLVM IR function attribute; under `llvm.passthrough`: last in MLIR stage 19 and in the LLVM IR function attributes (probe kernel) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] `FLYDSL_COMPILE_OPT_LEVEL` 0 against 3: final ISA and LLVM IR byte-identical; control, the same variant in two processes: ISA identical (a 75-VGPR VALU kernel, a default `exp2` kernel) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, run again on a second GPU] `FLYDSL_DEBUG_DUMP_ASM=1` without `FLYDSL_DUMP_IR`: one file, `<kernel>/22_final_isa.s`, in `FLYDSL_DUMP_DIR` (probe kernel) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, run again on a second GPU] static `SharedAllocator` struct of 196608 B: one `local memory (196608) exceeds limit (163840)` line on stderr, exit code 0, 2 files in the JIT cache, `.group_segment_fixed_size` 196608; the next run hit the cache, exit code 0, no line (probe kernel) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] `get_rocm_arch()` against `ARCH`: `ARCH=gfx950` with no `rocm_agent_enumerator` gave the default, and `s_waitcnt(vmcnt=0, lgkmcnt=0)` → `vmcnt(0) lgkmcnt(0)`; `ARCH` an RDNA4 target on the MI355X host gave `gfx950` and `s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(7)`; with `FLYDSL_GPU_ARCH` equal to `ARCH`, both `vmcnt(0) lgkmcnt(0)` (probe kernel) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile and one launch on the GPU, run again on a second GPU] `llvm.passthrough` `denormal-fp-math-f32` `preserve-sign,preserve-sign`: in the LLVM IR, `.amdhsa_float_denorm_mode_32` 3 as without it; 2 × 1e-39 nonzero in 256 of 256 outputs with and without it (probe kernel, 256 lanes) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E15 [2026-10, gfx950, FlyDSL 0.3.2, N=1, compile-only] a 128x128 bf16 tile GEMM with 4 waves, with `rocdl.waves_per_eu` 4 alone: next_free_vgpr 128, accum_offset 64, agpr_count 64, vgpr_spill_count 96, scratch 164 B; with `amdgpu-agpr-alloc` 0 added: accum_offset 128, agpr_count 0, spills 0
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] `rocdl.waves_per_eu` 3 by walking `ctx.gpu_module_body` before `.launch()`: 0 `gpu.func` found, no `"amdgpu-waves-per-eu"` in the LLVM IR; the walk after `.launch()` (1 found), `value_attrs=` and `compile_hints["waves_per_eu"]` each gave `"amdgpu-waves-per-eu"="3"` (probe kernel) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, MLIR stages and final ISA, 200 launches per run on the GPU, run again on a second GPU] wave 0 `barrier; barrier`, wave 1 `barrier; ds_write; barrier`, then every thread reads wave 1's word: 4 `gpu.barrier` in stage 05, 3 after the first `canonicalize` (stage 06), 3 `s_barrier`, a stale word in 136-149 of 200 launches; with an empty side-effecting inline asm between wave 0's barriers 4 / 4 / 4 and 0 of 200 (probe kernel, 2 waves) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E19 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] 16-byte LDS load at `tid·16` plus a runtime byte argument, through `fx.ptr_load` with a pointer type of alignment 4 / 8 / 16 and through `llvm.load` `alignment` 4 / 8 / 16: two `ds_read2_b32` / one `ds_read2_b64` / one `ds_read_b128`; at `tid·16` alone one `ds_read_b128` at every alignment (probe kernel) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E20 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time ratio alignment 4 (2 × `ds_read2_b32`) / alignment 16 (`ds_read_b128`): 4.60 at a 16-byte lane stride and 6.12 at 32 bytes with 2048 workgroups (6.64 against 30.48 µs at 16 bytes), 1.39 and 2.37 with 256 workgroups (LDS-read probe, 64 16-byte reads per thread) check: checks/flydsl__language__limits__02_unclassified/check_3.py
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU, final ISA of each arm] `alignment=16` on the C-shuffle `vector.load_op` reads against none: stage-1 ISA byte-identical, 4 and 8 `ds_read2_b32` against 460 and 1280 `ds_read_b128` (896 experts, inter 384; 112 of 896 experts local, inter 3072); op time 924.8 against 924.7 µs, ratio 1.000, no difference (aiter FlyDSL fused MoE, fp8 activations × MXFP4 weights, top-16, model dim 3584, 9397 tokens) check: checks/flydsl__language__limits__02_unclassified/check_2.py
- E23 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, one process per case, outputs prefilled, run again on a second GPU] runtime `fx.Int32` block of 320, 512 and 1024 lanes, eager: 0 slots written, one `hipModuleLaunchKernel(…) failed with hipErrorLaunchFailure` line on stderr, `torch.cuda.synchronize()` returned, the next torch op raised `unspecified launch failure`; 256 lanes, a static 512 block and `known_block_size=[512, 1, 1]` wrote every slot (probe kernel) check: checks/flydsl__language__limits__01_by_design/check_1.py
- E24 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=9 rounds, median of 5 batches of 10 launches] at `rocdl.waves_per_eu` 4 an MFMA and a VALU-only kernel got no AGPRs (same ISA as `amdgpu-agpr-alloc` 0); an empty `rocdl.asyncmark()` + `wait_asyncmark(0)` at entry gave 64 arch VGPRs plus 36 and 54 AGPRs, and the VALU-only kernel took 551.4 µs against 377.8 with `amdgpu-agpr-alloc` 0 (1.46×)
- E25 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, one process per step, disk cache on, output prefilled, run again on a second GPU] static `SharedAllocator` LDS of 180224 B fresh and 196608 B fresh and cached: one `hipModuleLaunchKernel(…) failed with hipErrorIllegalState` line, nothing raised by the call or `torch.cuda.synchronize()`, 0 of 64 words written, the next torch kernel launch raised `AcceleratorError`; 163840 B wrote 64 of 64 (probe kernel) check: checks/flydsl__language__limits__02_unclassified/check_1.py
- E26 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, one process per case, outputs prefilled, run again on a second GPU] under `torch.cuda.graph`: a runtime 512-lane block gave 0 graph nodes, the stderr line at capture, replay returned, 0 slots written, no later torch op raised; a runtime 256 block and `known_block_size=[512, 1, 1]` gave 1 node and wrote every slot (probe kernel) check: checks/flydsl__language__limits__01_by_design/check_1.py
- E27 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU, outputs bitwise equal] `fx.rocdl.cvt_pk_bf16_f32` against `Vector.to(fx.BFloat16)`: constant operands 2 `v_mov_b32` + 1 convert (4 VALU) against 1 `v_mov_b32` (2 VALU); two half-used converts packed into one word 2 converts, 7 VALU against 1 convert, 3 VALU; a duplicated asm call 2 `llvm.inline_asm` in MLIR stage 02, 1 in stage 19, 1 convert; an unused one gone at stage 02; f32x4 `.to` 2 converts, f32x8 4 for both forms (6 VALU); `cvt_off_f32_i4` 1 `llvm.inline_asm`, 1 `v_cvt_off_f32_i4` (probe kernel, 64 threads) check: checks/flydsl__language__limits__00_open_limits/check_1.py
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] one-row-per-workgroup RMSNorm, hidden 6144, time ratio WARP_REDUCTIONS linear fold / other arm at 1024 threads for 4, 64, 1024, 8192 rows: one-warp fold 0.975, 0.975, 0.989, 0.997; slot warp reduce in every warp 0.969, 0.970, 0.967, 0.992; RAKING 0.942, 0.942, 0.960, 0.959; RAKING_COMMUTATIVE_ONLY 0.909, 0.915, 0.925, 0.821; at 256 threads one-warp fold 0.983, 0.985, 0.989, 1.002, slot warp reduce 0.958, 0.963, 0.980, 0.947; 1024-thread / 256-thread block 0.462, 0.461, 0.746, 1.137 (4.59 against 9.92 µs at 4 rows, 54.2 against 47.5 µs at 8192) (FlyDSL RMSNorm, `fx.coop` block reduce policies and two hand-written folds) check: checks/flydsl__language__limits__00_open_limits/check_2.py
- E29 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time ratio default / hint, elementwise f32x4 over 33554432 floats: fast `exp2` at 1, 8, 64 `exp2` per element 1.014, 1.484, 2.444; `contract` at 1, 8, 64 mul+add per element 1.000, 1.009, 1.660; max relative error against float64 3.1e-5 to 9.1e-5 in every arm (probe kernel) check: checks/flydsl__language__limits__01_by_design/check_3.py
- E30 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile and one launch on the GPU, run again on a second GPU] a 16 KiB phase-A and a 32 KiB phase-B buffer with a barrier between: `.group_segment_fixed_size` 49152 as two static allocations, 32768 as one `@fx.union`, output correct in both; a second `fx.SharedAllocator()` raised `Only one SharedAllocator is allowed per kernel` (probe kernel) check: checks/flydsl__language__limits__01_by_design/check_1.py
- E31 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; ISA metadata of each arm, outputs bit-equal to torch] empty `rocdl.asyncmark()` + `wait_asyncmark(0)` at entry, time ratio split / `amdgpu-agpr-alloc` 0: 18 live f32x4 at W 4 (116 arch VGPRs with agpr-alloc 0; split 64 arch + 48 AGPRs) 1.386 (375.8 against 270.7 µs), 12 at W 4 (81; 64 + 28) 1.363, 40 at W 2 (200; 128 + 92) 1.337, 6 at W 8 (32 + 24) 1.116; without the pair 0 AGPRs at every place; spills at W 4 with 24 live 171 split / 11 agpr-alloc 0, at W 2 with 48 live 61 / 0 (VALU-only probe kernel, 48 rounds of mul and add) check: checks/flydsl__language__limits__01_by_design/check_2.py
- E32 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU, outputs against torch on the GPU] share of outputs bit-equal to torch with the asyncmark pair: 20 live f32x4 at W 4 with `amdgpu-agpr-alloc` 0 (1 spill) 1/4096; 24 at W 4 split (171 spills) and agpr-alloc 0 (11) 1/4096; 48 at W 2 split (61) 1/2048; without the pair 24 at W 4 (11 spills) 1 (VALU-only probe kernel) check: checks/flydsl__language__limits__01_by_design/check_2.py
- E33 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, final ISA and IR dumps, run again on a second GPU] `.vgpr_count` / `.vgpr_spill_count`: `maxnreg=32` raised `ValueError`; 75-VGPR VALU kernel, `amdgpu-num-vgpr` 32 64 / 29, 36 72 / 0, 40 and 48 78 / 0, `waves_per_eu` 8 64 / 52; 164-VGPR VALU kernel, `amdgpu-num-vgpr` 48 96 / 89, 64 128 / 29, 96 164 / 0, `waves_per_eu` 4 128 / 65, 8 64 / 129 (probe kernels) check: checks/flydsl__language__limits__02_unclassified/check_1.py
