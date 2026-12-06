---
title: "FlyDSL 0.2.4 → 0.3.2 differences that change kernel code or its result"
kind: language-note
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 on FlyDSL 0.5.0; the statements about 0.2.4 – 0.3.1 are source-semantics; the line under Unverified records is a field run"
sources:
  - ROCm/FlyDSL@dd8373349:python/flydsl/utils/env.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/runtime/device.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/__init__.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/arith.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/ast_rewriter.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/backends/rocm.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/kernel_function.py
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py
  - ROCm/FlyDSL@dd8373349:thirdparty/llvm-build-info.json
  - cases/kda_conv_bf16_proj1536_width4.md
---

# FlyDSL version differences

What a kernel author writes differently, or what happens without an error, across ROCm/FlyDSL `v0.2.4` – `v0.3.2`
(`dd8373349`); `ROCm/FlyDSL#n` is the upstream PR. Check `flydsl.__version__` before reusing code written against
another version. Every 0.3.2 behaviour here also holds on FlyDSL 0.5.0, where it was measured.

## Environment variable names (same in 0.2.4 – 0.3.2)

| Purpose | Read from | Ignored |
|---|---|---|
| compile, do not launch | `COMPILE_ONLY` | `FLYDSL_COMPILE_ONLY` |
| compile target | `ARCH` | `FLYDSL_COMPILE_ARCH` |
| arch seen by `fx.rocdl.s_waitcnt`, `WMMA`, buffer-descriptor flags, `get_rocm_arch()` | `FLYDSL_GPU_ARCH`, then `HSA_OVERRIDE_GFX_VERSION`, then `rocm_agent_enumerator`, else a built-in default that is not gfx950 | `ARCH` |
| per-stage IR and ISA dump | `FLYDSL_DUMP_IR`, `FLYDSL_DUMP_DIR` | `FLYDSL_DEBUG_DUMP_IR` |

The table holds on FlyDSL 0.5.0 *(field, E1)*. The docstring says `FLYDSL_COMPILE_*`, but `compile_only`, `arch`,
`dump_ir` and `dump_dir` set `env_var=` explicitly (S1); the other options take `FLYDSL_<GROUP>_<NAME>` (S2).

- With no `rocm_agent_enumerator` on `PATH`, `ARCH=gfx950` alone sets the compile target but leaves
  `get_rocm_arch()` at a built-in default that is not gfx950; with no arch variable at all FlyDSL compiles for that
  default without a warning and the launch on a gfx950 fails with `hipErrorNoBinaryForGpu` *(field, E1)*.
- For a compile-only run away from an MI355X set `COMPILE_ONLY=1 ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950` (S3): target,
  `get_rocm_arch()` and every dumped IR and ISA file name gfx950, and nothing launches *(field, E1)*.
- Do not pick FlyDSL's arch with `HSA_OVERRIDE_GFX_VERSION` on a machine with a GPU: it retargets the HIP runtime
  too (torch's first GPU op failed) *(field, E1)*.
- `env.py` only gained `FLYDSL_AUTOTUNE_CONFIG_DIR` up to 0.3.2 (S4); on another version read each name from
  `flydsl.utils.env.<group>.options[<name>].env_var`.

## Spelling that differs by version

| Write in 0.3.2 | Older form, and what happens with it on 0.3.2 | From | Evidence |
|---|---|---|---|
| `fx.rocdl.make_buffer_tensor(t)` with `fx.rocdl.BufferCopy32b/64b/128b()` atoms, or raw `fx.rocdl.raw_ptr_buffer_load` / `raw_ptr_buffer_store` | `from flydsl.expr import buffer_ops` (0.2.4): `ImportError`; the module moved to the FlyDSL repository's `kernels/common/buffer_ops.py`, which the wheel does not ship | 0.3.0, ROCm/FlyDSL#880 | S5, S6 *(field, E2)* |
| `fx.Vector` methods, or `flydsl._mlir.dialects.vector` | `flydsl.expr.vector` / `fx.vector` (0.2.4): module gone | 0.3.0, ROCm/FlyDSL#880 | S5 *(field, E2)* |
| typed `fx.Int32` / `fx.Float32` (`fx.arith.ArithValue` still resolves) | `fx.ArithValue` (0.2.4, deprecated): `AttributeError` | 0.3.0, ROCm/FlyDSL#925 | S7 *(field, E2)* |
| `fx.rocdl.s_waitcnt(vmcnt=…, lgkmcnt=…, expcnt=…)`, arch-dispatched | raw `rocdl.s_waitcnt(bitfield)` only (0.2.4); the bitfield form still works | 0.3.0, ROCm/FlyDSL#915 | S8 |
| a list / dict / `SimpleNamespace` carried through a runtime `for` / `if` / `while` | 0.2.4 raises `for-loop variable '…' is list, not an MLIR Value`; carry typed values one by one there | 0.3.0, ROCm/FlyDSL#874 | S9, S10 |
| `fx.max`, `fx.min`, `fx.ceildiv` | `Numeric.maximumf` / `minimumf` (deprecated in 0.3.2); no `fx.ceildiv` before 0.3.2 | 0.3.2, ROCm/FlyDSL#995 | S11 |
| `fx.rocdl.BufferCopyLDS32b()`, or `BufferCopyLDS128b()` on gfx950 | `BufferCopyLDS64b()`: raises in 0.3.2; up to 0.3.1 it verified, then failed instruction selection, so no copy happened | 0.3.2, ROCm/FlyDSL#1023 | S12 *(field, E3)* |

- **Raw buffer ops** take the resource `fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(fx.get_iter(t)))` and
  their offsets as `.ir_value()`; the `!fly.ptr` that `make_buffer_ptr` alone returns fails verification *(field, E2)*.
- **A vector load** goes through a pointer with a scalar element type, `fx.PointerType.get(T.f32, Global, 16)` with
  `ptr_load(..., result_type=T.vec(4, T.f32))`; a vector element type aborts the process in an MLIR assertion
  (`AlignAttr::getTrivialAlignment`) *(field, E2)*.
- **LDS DMA width.** `BufferCopyLDS32b()` emits `buffer_load_dword ... offen lds` and `BufferCopyLDS128b()`
  `buffer_load_dwordx4 ... offen lds`, each given a wave-uniform LDS base (lane 0's address through
  `readfirstlane`) *(field, E3)*. `BufferCopyLDS64b()` raises `ValueError` on the host and while tracing, but the
  generic `fx.rocdl.BufferCopyLDS(64)` aborts the process in an MLIR assertion with no Python traceback
  *(field, E3)*: run each width of a DMA-width sweep in its own process. Up to 0.3.1 the 64b atom copied nothing
  (S12): on those versions check an LDS-DMA kernel's output before timing it.

## Behaviour that changes without an error

- **Kernel attributes in `value_attrs`.** From 0.3.2 a bare `passthrough` key is dropped without an error at
  `convert-gpu-to-rocdl` and only `llvm.passthrough` reaches the LLVM function: neither of two attributes reached
  the LLVM IR under `passthrough`, both did under `llvm.passthrough` *(field, E4)*. 0.2.4 did the reverse
  (§ Unverified records); the LLVM pin moved in ROCm/FlyDSL#945 (S13, S14); 0.3.0 and 0.3.1 were not probed. Code written for one spelling loses every
  attribute on the other version: read each back from `NN_llvm_ir.ll` after any FlyDSL change. For the denormal mode that is not enough: `denormal-fp-math-f32=preserve-sign` reached the
  IR and `.amdhsa_float_denorm_mode_32` in the ISA stayed 3, denormals kept *(field, E4)*; read the ISA field too
  (`limits.md`).
- **`waves_per_eu` compile hint.** 0.2.4 passes it only as `--amdgpu-waves-per-eu` in the binary options (S15);
  0.3.0 also writes a bare `passthrough` `"amdgpu-waves-per-eu"="N,N"` on each kernel (ROCm/FlyDSL#785, S28), an
  exact bound; 0.3.1 and later set `rocdl.waves_per_eu` in its place, a lower bound only (ROCm/FlyDSL#945, S16). On
  FlyDSL 0.5.0 an int 2 left vectorAdd at 16 VGPRs (`.amdhsa_next_free_vgpr`), as with no hint; the tuple `(2, 2)`,
  an exact bound, took it to 169 *(field, E6)* and took 12–18% longer than int 2 *(field, E13)*. Code tuned on 0.3.0
  with an int hint got the exact bound, on 0.3.1 and later a lower bound: read `.amdhsa_next_free_vgpr` and time
  both forms on the kernel. `maxnreg` is a binary option only in all four versions (S15, S16); `limits.md`
  has its 0.3.2 probe.
- **Block size.** Up to 0.3.0 a static block above 256 lanes without `known_block_size` raised (S17). From 0.3.1
  static block dims set `known_block_size` themselves (ROCm/FlyDSL#965, S18); a runtime `Int32` block gets
  `"amdgpu-flat-work-group-size"="1,256"` *(field, E7)*, and FlyDSL does not check the launch against it: launched
  with 512 lanes it raised nothing, C was not written, and the error surfaced at the next synchronizing torch call as
  "unspecified launch failure" *(field, E7)*. Give a kernel launched with a runtime
  block above 256 lanes a static block or an explicit `known_block_size` (`limits.md`).
- **Fast `exp2`.** 0.3.2 adds `convert-rocdl-fastmath-ops`, which lowers `afn` f32 `math.exp2` to `rocdl.exp2`
  (ROCm/FlyDSL#1037, S19): `fx.exp2(x, fastmath="fast")` compiles to bare `v_exp_f32`; the default `fx.exp2` adds
  3 `v_cndmask` / `v_ldexp` per element *(field, E8)* (instructions counted, not time). The 0.3.1 pipeline has no such pass (S20), so `afn` math there goes the device-library route (S21); call
  `rocdl.exp2(T.f32, x)` on 0.3.1 for the bare instruction (S22). Count `v_exp_f32` and `v_ldexp` in the dumped ISA
  to see which path a kernel got.
- **Containers in a runtime `if`.** 0.3.2 hands each branch containers rebuilt from the carried values (ROCm/FlyDSL#1003,
  S23); 0.3.1 passed both branches the same Python objects (S24), so an in-place update traced in one branch was
  visible to the other.
- **`flyc.compile` under `COMPILE_ONLY`.** From 0.3.1 it returns `None` without building an executor (ROCm/FlyDSL#961, S25)
  *(field, E9)*, so code that calls the result fails with a `NoneType` error. 0.3.0 went on to build the compiled function after `jf(*args)` (S26).

## Unverified records

Recorded once, no test case; measure before acting.

- On FlyDSL 0.2.4 a bare `passthrough` in `value_attrs` was kept, and `llvm.passthrough` was absent from the LLVM IR
  *(field, E5)*.

## Evidence

- S1 ROCm/FlyDSL@dd8373349:python/flydsl/utils/env.py:235 `compile_only` reads `COMPILE_ONLY`; `arch` reads `ARCH` :238; `dump_ir` / `dump_dir` :249-251; docstring :228
- S2 ROCm/FlyDSL@dd8373349:python/flydsl/utils/env.py:182 env name = `<prefix>_<ATTR>` when `env_var` is unset
- S3 ROCm/FlyDSL@dd8373349:python/flydsl/runtime/device.py:46 FLYDSL_GPU_ARCH, then HSA_OVERRIDE_GFX_VERSION; enumerator / built-in fallback :33-36
- S4 ROCm/FlyDSL@dd8373349:python/flydsl/utils/env.py:219 AutotuneEnvManager, the only addition since v0.2.4 (`git diff v0.2.4 dd8373349 -- python/flydsl/utils/env.py`)
- S5 ROCm/FlyDSL@v0.2.4:python/flydsl/expr/__init__.py:18 `fx.vector` import and lazy `buffer_ops` (:21); absent from dd8373349 `expr/__init__.py:22`
- S6 ROCm/FlyDSL@dd8373349:kernels/common/buffer_ops.py:1 the moved module, outside `python/flydsl`
- S7 ROCm/FlyDSL@v0.2.4:python/flydsl/expr/arith.py:19 `"ArithValue"` in `__all__`; not in dd8373349 `expr/arith.py:44` `__all__`
- S8 ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py:39 keyword s_waitcnt; v0.2.4 `expr/rocdl` has no s_waitcnt wrapper
- S9 ROCm/FlyDSL@v0.2.4:python/flydsl/compiler/ast_rewriter.py:1016 only MLIR-backed values can be loop-carried
- S10 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/ast_rewriter.py:73 `_promote` / `_flatten_like` (:93) carry containers and promote bare scalars
- S11 ROCm/FlyDSL@dd8373349:python/flydsl/expr/arith.py:267 `fx.ceildiv` (`max` :247, `min` :257); maximumf deprecated in docs/api_stability.md:165
- S12 ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py:121 deprecation note: verified, then silently failed instruction selection; raises at :131
- S13 ROCm/FlyDSL@v0.2.4:thirdparty/llvm-hash.txt:1 LLVM 7f77ca0d (same file at v0.3.0)
- S14 ROCm/FlyDSL@dd8373349:thirdparty/llvm-build-info.json:4 LLVM e2a39f50 (same at v0.3.1; bump in 494b2cbd, ROCm/FlyDSL#945)
- S15 ROCm/FlyDSL@v0.2.4:python/flydsl/compiler/backends/rocm.py:45 waves_per_eu and maxnreg (:47) only as binary CLI options
- S16 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/backends/rocm.py:135 `rocdl.waves_per_eu` set on kernels; maxnreg still a CLI option at :61
- S17 ROCm/FlyDSL@v0.3.0:python/flydsl/compiler/kernel_function.py:296 static block > 256 without known_block_size raises
- S18 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/kernel_function.py:300 all-int block dims become known_block_size
- S19 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/backends/rocm.py:89 convert-rocdl-fastmath-ops in the pipeline
- S20 ROCm/FlyDSL@v0.3.1:python/flydsl/compiler/backends/rocm.py:90 gpu.module pipeline without the fast-math pass
- S21 ROCm/FlyDSL@dd8373349:include/flydsl/Conversion/FlyToROCDL/Passes.td:9 without the pass, convert-gpu-to-rocdl routes afn math to device-library calls
- S22 ROCm/FlyDSL@v0.3.1:docs/kernel_authoring_guide.md:294 `rocdl.exp2(T.f32, x)` single-instruction exp2
- S23 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/ast_rewriter.py:741 each branch gets `_pack_states(state_raw, exemplar)`
- S24 ROCm/FlyDSL@v0.3.1:python/flydsl/compiler/ast_rewriter.py:741 both branches get the same `result_values`
- S25 ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1663 `_compile_impl` returns None under compile_only
- S26 ROCm/FlyDSL@v0.3.0:python/flydsl/compiler/jit_function.py:1671 `jf(*args)` then builds the CompiledFunction, no compile_only check
- S28 ROCm/FlyDSL@v0.3.0:python/flydsl/compiler/backends/rocm.py:133 `lower_compile_hints` deletes `rocdl.waves_per_eu` and sets the passthrough `"amdgpu-waves-per-eu"="N,N"` (:137); `rocdl.waves_per_eu` from 494b2cbd (ROCm/FlyDSL#945)
- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, each variable set alone in a fresh process, compile-only and launch probes of a one-store kernel with the IR dump read back, run again on a second GPU] all 34 readings as the table says: `COMPILE_ONLY=1` → compile_only True, dumps written, no launch; `FLYDSL_COMPILE_ONLY=1` with `FLYDSL_COMPILE_ARCH` set to another arch → compile_only False, arch '', target gfx950, kernel ran; `FLYDSL_DEBUG_DUMP_IR=1` → no dump; with no `rocm_agent_enumerator` on `PATH`: nothing set → target and `get_rocm_arch()` the built-in default, not gfx950, its launch on the gfx950 failed with hipErrorNoBinaryForGpu; `ARCH=gfx950` → target gfx950, `get_rocm_arch()` the built-in default; `FLYDSL_GPU_ARCH=gfx950` wins over a `HSA_OVERRIDE_GFX_VERSION` of another arch; `COMPILE_ONLY=1 ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950` → compile_only True, target and `get_rocm_arch()` gfx950, every dumped IR and ISA file names gfx950 only, no launch; `HSA_OVERRIDE_GFX_VERSION=9.4.2` on the gfx950 made torch's first GPU op fail (FlyDSL environment reader; one-store kernel) check: checks/flydsl__language__version_notes__00_environment_variable_names_same_in_0_2_4/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, imports in fresh processes and one-wave round trips checked bit-exactly, run again on a second GPU] `from flydsl.expr import buffer_ops` ImportError, `import kernels.common.buffer_ops` ModuleNotFoundError, no `kernels/common/buffer_ops.py` in the wheel, `import flydsl.expr.vector` ModuleNotFoundError, `fx.vector` and `fx.ArithValue` AttributeError; `fx.rocdl.make_buffer_tensor`, `raw_ptr_buffer_load` / `_store`, `fx.Vector`, `flydsl._mlir.dialects.vector`, `fx.arith.ArithValue`, `fx.Int32`, `fx.Float32` resolve; 64-lane f32 copies equal for `make_buffer_tensor` with BufferCopy32b, 64b and 128b, for raw buffer load/store on `get_buffer_rsrc(make_buffer_ptr(...))` with `.ir_value()` offsets, and for a `fx.Vector` vector<4xf32> load, v + v, maximumf, element store against torch (one-wave copy kernels) check: checks/flydsl__language__version_notes__01_spelling_that_differs_by_version/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, one-wave global → LDS → global round trips checked bit-exactly and ISA read back, each in its own process, run again on a second GPU] `BufferCopyLDS32b()` → `buffer_load_dword ... offen lds`, `BufferCopyLDS128b()` → `buffer_load_dwordx4 ... offen lds`, both copies equal, no error; `BufferCopyLDS64b()` raises ValueError on the host and in a kernel; `fx.rocdl.BufferCopyLDS(64)` in a kernel raises no Python error and aborts the process in an MLIR assertion, 3 of 3 runs (one-wave LDS DMA copy kernel, 64 f32 lanes) check: checks/flydsl__language__version_notes__01_spelling_that_differs_by_version/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only with `FLYDSL_DUMP_IR=1`, run again on a second GPU] `value_attrs` with `amdgpu-agpr-alloc` and `denormal-fp-math-f32=preserve-sign`: under `passthrough` 0 of 2 reach the LLVM IR, last held at stage 10; under `llvm.passthrough` 2 of 2; `.amdhsa_float_denorm_mode_32` 3 (vectorAdd, f32) check: checks/flydsl__language__version_notes__02_behaviour_that_changes_without_an_error/check_1.py
- E5 [2026-10, gfx950, FlyDSL 0.2.4, N=1, IR dump] bare passthrough kept, llvm.passthrough left on llvm.func and absent from the LLVM IR
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only with `FLYDSL_DUMP_IR=1`, run again on a second GPU] `.amdhsa_next_free_vgpr` 16 with no hint, int 2 and int 4, 169 with `(2, 2)`, 97 with `(4, 4)`; int 2 → `"amdgpu-waves-per-eu"="2"` in the LLVM IR (vectorAdd, f32) check: checks/flydsl__language__version_notes__02_behaviour_that_changes_without_an_error/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only with `FLYDSL_DUMP_IR=1`, and launches in their own process with the output checked, run again on a second GPU] `"amdgpu-flat-work-group-size"` 128,128 for static (128,1,1), 512,512 for static (512,1,1) without `known_block_size` and no error, 1,256 for a runtime Int32 block; runtime block launched with 256 lanes: C == A + B; with 512 lanes: FlyDSL returned without raising, C not written (vectorAdd, f32) check: checks/flydsl__language__version_notes__02_behaviour_that_changes_without_an_error/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile-only, ISA read back, run again on a second GPU] 4 f32 lanes per thread: `fx.exp2(x, fastmath="fast")` 4 v_exp_f32 and 0 v_cndmask + v_ldexp; default `fx.exp2` 4 v_exp_f32 and 12 v_cndmask + v_ldexp (exp2 elementwise kernel) check: checks/flydsl__language__version_notes__02_behaviour_that_changes_without_an_error/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, compile with and without `COMPILE_ONLY=1`, run again on a second GPU] `flyc.compile(launch, A, B, C)` returned None under `COMPILE_ONLY=1`, a CompiledFunction without it (vectorAdd, f32) check: checks/flydsl__language__version_notes__02_behaviour_that_changes_without_an_error/check_1.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, 16 rounds, every arm writing the same output tensor and checked equal to A + B, run again on a second GPU] time of `(2, 2)` / time of int 2: 1.124 at 1024×1024 (4 MiB per tensor), 1.184 at 4096×4096 (64 MiB), 1.141 at 8192×16384 (512 MiB), int 2 faster at each on both GPUs; int 2 / no hint 1.001, 1.000, 1.000, a tie; control (no hint against its copy) 1.001, 1.000, 1.000 (vectorAdd, f32 C = A + B; no hint, `waves_per_eu=2`, `waves_per_eu=(2, 2)`) check: checks/flydsl__language__version_notes__02_behaviour_that_changes_without_an_error/check_1.py
