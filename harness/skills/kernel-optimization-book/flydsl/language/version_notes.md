---
title: "FlyDSL 0.2.4 → 0.3.2 differences that change kernel code or its result"
kind: language-note
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (compile-only IR and ISA probes, raise-or-run probes and one paired CUDA-graph timing on FlyDSL 0.5.0, every check run again on a second GPU); the statements about 0.2.4 – 0.3.1 are source-semantics; the lines under Unverified records are field runs"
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
---

# FlyDSL version differences

What a kernel author writes differently, or what happens without an error, across the ROCm/FlyDSL tags `v0.2.4`,
`v0.3.0`, `v0.3.1` and `v0.3.2` (`dd8373349`). `ROCm/FlyDSL#n` is the upstream PR. Check `flydsl.__version__` before reusing
code written against another version. Each measured statement was checked on the FlyDSL 0.5.0 wheel on gfx950
(MI355X), and every 0.3.2 behaviour of this page holds there too; a statement about an older version rests on its
source, and the two probes of older wheels are under § Unverified records.

## Environment variable names (same in 0.2.4 – 0.3.2)

| Purpose | Read from | Ignored |
|---|---|---|
| compile, do not launch | `COMPILE_ONLY` | `FLYDSL_COMPILE_ONLY` |
| compile target | `ARCH` | `FLYDSL_COMPILE_ARCH` |
| arch seen by `fx.rocdl.s_waitcnt`, `WMMA`, buffer-descriptor flags, `get_rocm_arch()` | `FLYDSL_GPU_ARCH`, then `HSA_OVERRIDE_GFX_VERSION`, then `rocm_agent_enumerator`, else a built-in default that is not gfx950 | `ARCH` |
| per-stage IR and ISA dump | `FLYDSL_DUMP_IR`, `FLYDSL_DUMP_DIR` | `FLYDSL_DEBUG_DUMP_IR` |

The names are the same on FlyDSL 0.5.0: each set alone, all 34 readings were as the table says, in 3 runs; under
`COMPILE_ONLY=1` the kernel compiled and wrote its dumps but did not launch, under `FLYDSL_COMPILE_ONLY=1` it
launched *(field, E1)*.

The compile options' docstring says `FLYDSL_COMPILE_*`, but `compile_only`, `arch`, `dump_ir` and `dump_dir` set
`env_var=` explicitly, which skips the prefix (S1); the other options take `FLYDSL_<GROUP>_<NAME>` (S2).
`FLYDSL_COMPILE_ONLY=1` with `FLYDSL_COMPILE_ARCH` set to another arch left `compile_only=False arch=''`, and the kernel compiled for the
gfx950 and ran; with no `rocm_agent_enumerator` on `PATH`, `ARCH=gfx950` alone set the compile target but left
`get_rocm_arch()` at its built-in default, not gfx950 *(field, E1)*. With no arch variable set and no enumerator,
FlyDSL compiles for that default without a warning, and launching that on a gfx950 fails with `hipErrorNoBinaryForGpu` *(field, E1)*. For a
compile-only run away from an MI355X set `COMPILE_ONLY=1 ARCH=gfx950 FLYDSL_GPU_ARCH=gfx950` (S3): the target,
`get_rocm_arch()` and every dumped IR and ISA file then name gfx950, and nothing launches *(field, E1)*. Do not pick
FlyDSL's arch with `HSA_OVERRIDE_GFX_VERSION` on a machine with a GPU: it retargets the HIP runtime too
(`HSA_OVERRIDE_GFX_VERSION=9.4.2` on a gfx950 made torch's first GPU op fail with "device kernel image is invalid"),
and `FLYDSL_GPU_ARCH` wins over it in `get_rocm_arch()` *(field, E1)*. Between `v0.2.4` and 0.3.2 `env.py` only
gained `FLYDSL_AUTOTUNE_CONFIG_DIR` (S4); 0.5.0 has many more options, so on another version read each name from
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

Rows 1–3 and 7 hold on FlyDSL 0.5.0 as well: all 28 readings of the old and new forms were as the table says, in 3
runs, and each 0.3.2 form copied 64 f32 lanes bit-exactly on gfx950 in a one-wave round trip *(field, E2)*.

- **Raw buffer ops** take the resource `fx.rocdl.get_buffer_rsrc(fx.rocdl.make_buffer_ptr(fx.get_iter(t)))` and
  their offsets as `.ir_value()`; the `!fly.ptr` that `make_buffer_ptr` alone returns fails verification *(field, E2)*.
- **A vector load** goes through a pointer with a scalar element type, `fx.PointerType.get(T.f32, Global, 16)` with
  `ptr_load(..., result_type=T.vec(4, T.f32))`; a vector element type aborts the process in an MLIR assertion
  (`AlignAttr::getTrivialAlignment`) *(field, E2)*.
- **LDS DMA width.** `BufferCopyLDS32b()` emits `buffer_load_dword ... offen lds` and `BufferCopyLDS128b()`
  `buffer_load_dwordx4 ... offen lds`, each given a wave-uniform LDS base (lane 0's address through
  `readfirstlane`) *(field, E3)*. `BufferCopyLDS64b()` raises `ValueError` on the host and while tracing, but the
  generic `fx.rocdl.BufferCopyLDS(64)` prints "unsupported bitSize" and aborts the process in an MLIR assertion,
  with no Python traceback *(field, E3)*: run each width of a DMA-width sweep in its own process. Up to 0.3.1 the
  64b atom compiled and copied nothing (S12), so on those versions check the output of an LDS-DMA kernel before
  timing it.

## Behaviour that changes without an error

- **Kernel attributes in `value_attrs`.** From 0.3.2 a bare `passthrough` key is dropped without an error at
  `convert-gpu-to-rocdl` and only `llvm.passthrough` reaches the LLVM function: on FlyDSL 0.5.0, of two vectorAdd
  attributes (`amdgpu-agpr-alloc`, `denormal-fp-math-f32`) none reached the LLVM IR under `passthrough`, the last
  dumped stage holding them being stage 10, and both did under `llvm.passthrough` *(field, E4)*. 0.2.4 did the
  reverse (§ Unverified records). The LLVM pin moved from `7f77ca0d` (0.2.4, 0.3.0) to `e2a39f50` (0.3.1, 0.3.2) in
  ROCm/FlyDSL#945 (S13, S14); 0.3.0 and 0.3.1 were not probed. Code written for one spelling loses every attribute
  (`amdgpu-agpr-alloc`, waves, denormal mode) on the other version: read each attribute back from `NN_llvm_ir.ll`
  after any FlyDSL change. For the denormal mode that is not enough: `denormal-fp-math-f32=preserve-sign` reached the
  IR and `.amdhsa_float_denorm_mode_32` in the ISA stayed 3, denormals kept *(field, E4)*; read the ISA field too
  (`limits.md`).
- **`waves_per_eu` compile hint.** 0.2.4 passes it only as `--amdgpu-waves-per-eu` in the binary options (S15);
  0.3.0 also writes a bare `passthrough` `"amdgpu-waves-per-eu"="N,N"` on each kernel (ROCm/FlyDSL#785, S28), an
  exact bound; 0.3.1 and later set `rocdl.waves_per_eu` in its place, a lower bound only (ROCm/FlyDSL#945, S16). On
  FlyDSL 0.5.0 an int 2 put `"amdgpu-waves-per-eu"="2"` in the LLVM IR and left vectorAdd at 16 VGPRs
  (`.amdhsa_next_free_vgpr`), as with no hint and with int 4; the tuple `(2, 2)`, an exact bound as 0.3.0's
  passthrough is, took it to 169 and `(4, 4)` to 97 *(field, E6)*. On that elementwise kernel (f32 C = A + B) the
  tuple `(2, 2)` took 12% longer than int 2 at 1024×1024 (4 MiB per tensor), 18% at 4096×4096 (64 MiB) and 14% at
  8192×16384 (512 MiB); int 2 and no hint made no difference at all three *(field, E13)*. Code tuned on 0.3.0 with an
  int hint got the exact bound, and on 0.3.1 and later the same int is a lower bound: read `.amdhsa_next_free_vgpr`
  and time both forms on the kernel. `maxnreg` is a binary option only in all four versions (S15, S16); `limits.md`
  has its 0.3.2 probe.
- **Block size.** Up to 0.3.0 a static block above 256 lanes without `known_block_size` raised (S17). From 0.3.1
  static block dims set `known_block_size` themselves (ROCm/FlyDSL#965, S18): on FlyDSL 0.5.0 vectorAdd got
  `"amdgpu-flat-work-group-size"="128,128"` for a static (128,1,1) block, `"512,512"` for (512,1,1) with no error, and
  `"1,256"` for a runtime `Int32` block *(field, E7)*. FlyDSL does not check a runtime block against that bound:
  launched with 512 lanes, such a kernel returned from FlyDSL without an exception, HIP logged
  `hipErrorLaunchFailure`, C was not written, and the error surfaced at the next synchronizing torch call as
  "unspecified launch failure"; with 256 lanes it ran correctly *(field, E7)*. Give a kernel launched with a runtime
  block above 256 lanes a static block or an explicit `known_block_size` (`limits.md`).
- **Fast `exp2`.** 0.3.2 adds `convert-rocdl-fastmath-ops`, which lowers `afn` f32 `math.exp2` to `rocdl.exp2`
  (ROCm/FlyDSL#1037, S19). On FlyDSL 0.5.0, which keeps the pass, `fx.exp2(x, fastmath="fast")` on 4 f32 lanes per
  thread compiled to 4 bare `v_exp_f32` and no range scaling; the default `fx.exp2` went through `__ocml_exp2_f32`
  and added 12 `v_cndmask` / `v_ldexp`, 3 per element *(field, E8)*. Only the instructions were counted, not the
  time. The 0.3.1 pipeline has no such pass (S20), so `afn` math there goes the device-library route (S21); call
  `rocdl.exp2(T.f32, x)` on 0.3.1 for the bare instruction (S22). Count `v_exp_f32` and `v_ldexp` in the dumped ISA
  to see which path a kernel got.
- **Containers in a runtime `if`.** 0.3.2 hands each branch containers rebuilt from the carried values (ROCm/FlyDSL#1003,
  S23); 0.3.1 passed both branches the same Python objects (S24), so an in-place update traced in one branch was
  visible to the other.
- **`flyc.compile` under `COMPILE_ONLY`.** From 0.3.1 it returns `None` without building an executor (ROCm/FlyDSL#961, S25):
  on FlyDSL 0.5.0 `flyc.compile(launch, A, B, C)` under `COMPILE_ONLY=1` wrote its dumps and returned `None`, and
  without `COMPILE_ONLY` it returned a `CompiledFunction` *(field, E9)*, so code that calls the result fails with a
  `NoneType` error. 0.3.0 went on to build the compiled function after `jf(*args)` (S26).

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- § Behaviour, kernel attributes: on FlyDSL 0.2.4 a bare `passthrough` in `value_attrs` was kept, and
  `llvm.passthrough` stayed on `llvm.func` and was absent from the LLVM IR *(field, E5)*.
- § Behaviour, `waves_per_eu`: on FlyDSL 0.3.0 `flyc.compile[{'waves_per_eu': 2}]` put the passthrough
  `"amdgpu-waves-per-eu"="2,2"` on vectorAdd and `.amdhsa_next_free_vgpr` went from 16 to 169; 0.3.1 and 0.3.2 set
  `rocdl.waves_per_eu = 2` and it stayed 16 *(field, E12)*.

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
- E12 [2026-11, gfx950, FlyDSL 0.3.0, 0.3.1 and 0.3.2, N=1 per arm, compile-only, `FLYDSL_DUMP_IR=1`] `flyc.compile[{'waves_per_eu': N}]` on `examples/01-vectorAdd.py`: 0.3.0 put `passthrough = [["amdgpu-waves-per-eu", "2,2"]]` on the kernel, and `.amdhsa_next_free_vgpr` went from 16 to 169 at N=2; 0.3.1 and 0.3.2 set `rocdl.waves_per_eu = 2` and it stayed 16
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, 16 rounds, every arm writing the same output tensor and checked equal to A + B, run again on a second GPU] time of `(2, 2)` / time of int 2: 1.124 at 1024×1024 (4 MiB per tensor), 1.184 at 4096×4096 (64 MiB), 1.141 at 8192×16384 (512 MiB), int 2 faster at each on both GPUs; int 2 / no hint 1.001, 1.000, 1.000, a tie; control (no hint against its copy) 1.001, 1.000, 1.000 (vectorAdd, f32 C = A + B; no hint, `waves_per_eu=2`, `waves_per_eu=(2, 2)`) check: checks/flydsl__language__version_notes__02_behaviour_that_changes_without_an_error/check_1.py
