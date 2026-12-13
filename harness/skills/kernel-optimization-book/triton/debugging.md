---
title: "Debugging a Triton or Gluon kernel on gfx950: artifacts, resources, compile errors, wrong results, crashes, profiling"
kind: method
ops: [gemm, moe, attention, gdn]
gens: [gfx950]
triton: 3.8.0
sources:
  - cases/dsa_sparse_mla_gluon.md
  - cases/mxfp4_moe_gluon_dim3072.md
  - cases/mxfp4_moe_gluon_dim6144.md
---

# Debugging a Triton or Gluon kernel (Triton 3.8.0, gfx950)

How to see what Triton 3.8.0 made of a Gluon or plain-Triton kernel for gfx950 (IR, ISA, registers, LDS), check that
a construct took effect, and diagnose compile errors, wrong results, crashes, profiling problems and benchmarks that
disagree. Compile quotes were produced without a GPU; GPU numbers are marked.

## Route here when

- You need TTGIR, LLVM IR, ISA, registers, spills or LDS: §1, §2. A change that seems to do nothing: §3.
- A compile fails (`CompilationError`, `error encountered during parsing`, `PassManager::run failed`, an abort,
  `LLD failed to link`, `unhashable type`), or an error's line number does not match the file: §4.
- An output is out of bound, wrong on a later graph replay or after timed replays, differs between two runs, or holds
  NaN / 0xFF where the reference has values: §5.
- Exit code −11 or −6, a launch that never returns, a compile that fails after one constant changed, a memory access
  fault, `out of resource`: §6.
- rocprofv3 aborts or hangs; per-launch times; the cost of LDS conflicts or layout conversions: §7.
- Slow eager launches: §8. Numbers that disagree with another machine or a graph-replay benchmark: §9, §11. The
  kernel's time behind a ratio: §10.

## 1. Get the artifacts

**Compile without a GPU.** `triton.compile` of a `GluonASTSource` (`triton.experimental.gluon._runtime`; `ASTSource`
for `@triton.jit`) for `GPUTarget("hip", "gfx950", 64)` returns the `CompiledKernel` a launch would, on a cache miss
or with `TRITON_ALWAYS_COMPILE=1`. Attributes are keyed by `(argument index,)` (a dict keyed by name is silently
ignored) and parsed by `HIPBackend.parse_attr("DS")`; constexprs by `(index,)` or name ([authoring.md](authoring.md)
§10 has the helper). Compile each launch as `run` makes it ([authoring.md](authoring.md) §4):

- the signature from the dtypes (`*bf16`, `*fp32`, `*u8` for MXFP4 and e8m0 bytes, `*fp8e4nv` for
  `float8_e4m3fn`, `*fp8e4b8` for `float8_e4m3fnuz`), ints `i32`, `i64` from 2^31, `u64` from 2^63;
- what the launch derives from values (S53): an int equal to 1 becomes constexpr 1; `D` marks an int multiple of 16
  and a pointer at offset 0 or 256 of an allocation, `S` a 4 KiB storage, not a 2 GiB + 16 KiB one
  *(field, E1)*. Without them you read
  another binary: a unit stride passed as `i32` turned one `buffer_load_dwordx4` into 8 `buffer_load_ushort`
  *(field, E2)*;
- options spelled right: `triton.compile` silently drops a key that is no `HIPOptions` field (S43), a launch raises
  `KeyError` (§4);
- without torch, a stub let every library kernel's source import *(field, E2)*:
  `stub = types.ModuleType("torch"); stub.__getattr__ = functools.cache(lambda n: type(n, (), {}))`, then
  `sys.modules["torch"] = stub` (a bare module fails: host code reads `torch.Tensor`, dtypes, fp8 tables, S53).

**From a launch.** `kernel[grid](*args)` returns the `CompiledKernel` (S11). To read every kernel a run compiles,
give it a fresh cache:

```bash
TRITON_CACHE_DIR=$PWD/tc_run1 python <your benchmark or test of the kernel>
ls tc_run1/*/   # per compiled kernel: .source .ttgir .llir .amdgcn .hsaco .json (and .ttir for plain Triton)
```

Two versions of a kernel in one run share function names in the cache; the `.file` path in each `.amdgcn` tells them
apart *(field, E3)*. An MLIR diagnostic's `<file>:<line>:<col>` points at the file imported, a copy if the harness
imports one.

**What a `CompiledKernel` holds** (S1–S3). `asm['source']` is TTGIR for Gluon, TTIR for plain Triton (only plain
Triton has `asm['ttir']`) *(field, E4)*; also `ttgir`, `llir`, `amdgcn` (§2), `hsaco`. `metadata` holds the
options and `name`, `shared` (LDS bytes), `global_scratch_size`, `hash`. `n_regs` / `n_spills` exist only once
loaded on a GPU, and on HIP `n_spills` is scratch size / 4 (S4): read the amdgcn.

**Environment knobs** (S5, S6, S8, S9). A knob "in the key" recompiles:

| Variable | Does | In the key |
|---|---|---|
| `TRITON_CACHE_DIR` | where stage files are cached (default `~/.triton/cache/<hash>/`) | — |
| `TRITON_ALWAYS_COMPILE=1` | compile even on a cache hit | no |
| `TRITON_KERNEL_DUMP=1`, `TRITON_DUMP_DIR` | write each stage to `<dir>/<source key>/`; a cache hit dumps nothing | no |
| `MLIR_ENABLE_DUMP=1` or `=<kernel name>` | IR before each pass, after a pass only when it fails (S8) *(field, E2, E4)*; `MLIR_DUMP_PATH=<file>` to a file | yes |
| `MLIR_ENABLE_TIMING=1` | each pass's time | yes |
| `LLVM_IR_ENABLE_DUMP=1` | LLVM's `print-after-all` | yes |
| `AMDGCN_ENABLE_DUMP=1` | the ISA to stdout | yes |
| `TRITON_DUMP_MIR=<dir>` | machine IR to `<dir>`; also turns off kernel-argument preloading (S54) *(field, E2)*, so diff only builds that both set it | yes |
| `TRITON_DISABLE_LINE_INFO=1` | drop the `.loc … ; <file>:<line>:<col>` lines the amdgcn has before each source line (S54) | yes |
| `TRITON_KERNEL_OVERRIDE=1`, `TRITON_OVERRIDE_DIR` | replace a stage's output by the same-named file in `<dir>/<source key>/` | no |
| `TRITON_REPRODUCER_PATH=<file>` | an MLIR reproducer per pass-manager run, `<file>.<stage>.repro.mlir` | no |
| `TRITON_FRONT_END_DEBUGGING=1` | raise front-end errors unwrapped (the bare `NameError`, §4) | no |
| `TRITON_DEBUG=1` | compile device asserts in (§4) | a JIT compile's key changes |
| `TRITON_F32_DEFAULT` | `tf32` fails every Gluon `mfma`, bf16, fp8 and int8 operands included; `mfma_scaled` still compiles *(field, E7, E21)* | yes |
| `TRITON_INTERPRET=1` | CPU interpreter for `@triton.jit`; `@gluon.jit` ignores it (S55) | — |

**One cache per run.** A dump on a cache hit writes nothing (S7), and a stage override is stored under the normal key,
so it outlives unsetting it: give every run its own `TRITON_CACHE_DIR`. The dump and override directory is named by
the source key, not the options: builds differing only in `num_warps`, `waves_per_eu` or `llvm_fn_attrs` share one
dump directory holding the later build *(field, E2)*; compare option variants with one `TRITON_DUMP_DIR` each. To test
a hand-edited ISA, put only the `.amdgcn` in the override directory: a dumped `.hsaco` beside it replaced the rebuilt
binary by the old one *(field, E2)*.

## 2. Read registers, spills and LDS from the amdgcn

| Line in `asm["amdgcn"]` | Means |
|---|---|
| `.vgpr_count` (= `.amdhsa_next_free_vgpr`) | arch VGPRs and AGPRs together (`.amdhsa_accum_offset` + `.agpr_count`: 256 + 102 = 358), allocated rounded up to 8 *(field, E2)* |
| `.agpr_count` | the AGPR part |
| `.amdhsa_accum_offset` | the arch VGPRs rounded up to 4 *(field, E2)* |
| `.sgpr_count` | SGPRs used plus 6 *(field, E2)* |
| `.vgpr_spill_count` | VGPRs spilled to scratch or AGPRs; in 6 of 22 spilling builds it read 1–65 above the `scratch_store` dwords: count those for the scratch traffic *(field, E2, E19)* |
| `.private_segment_fixed_size` (`; ScratchSize`) | scratch bytes *(field, E2)* |
| `.group_segment_fixed_size` (`; LDSByteSize`) | 0 in a Triton kernel: LDS is sized at launch; read `metadata.shared` *(field, E2)* |
| `; Occupancy:` | LLVM's waves per SIMD from registers; sees no LDS in Triton, does not round to whole workgroups |

**Occupancy.** A gfx950 wave gets 512 / N registers at N waves, rounded down to 8, arch VGPRs first up to 256
*(field, E2)*; LDS is 160 KiB per CU and per workgroup, in 1280-byte blocks (S62;
[lookup.md](../hardware/gfx950/lookup.md), [memory_and_sync.md](../hardware/gfx950/memory_and_sync.md) §4). Waves
per SIMD = min(8, ⌊512 / roundup8(roundup4(arch VGPRs) + AGPRs)⌋) matched `; Occupancy:` in 14 builds *(field,
E2)*. Workgroups per CU = min(⌊4 × waves per SIMD / `num_warps`⌋, ⌊163840 / (⌈`metadata.shared` / 1280⌉ × 1280)⌋)
matched all 11 kernels in two of three runs (32 KiB of LDS takes 26 blocks, so 4 fit, not 5) *(field, E5)*
([mainloop.md](../gemm/mainloop.md) §7, [grid_pricing.md](../gemm/grid_pricing.md) §4,
[kernel_library.md](kernels/kernel_library.md)). **[budget.py](../analysis/budget.py)** computes both; pass `--lds`
as `metadata.shared` and `--waves <num_warps>` (`python analysis/budget.py --isa k.amdgcn --waves 4 --lds 32768`).

**[isa_diff.py](../analysis/isa_diff.py)** finds instructions by `<name>:`, which Triton writes as
`<name>:  ; @<name>`, so on a raw dump it prints 0 instructions. Strip the comment first:

```bash
for f in a b; do sed -E 's/^([A-Za-z_][A-Za-z0-9_]*):[[:space:]]+;.*$/\1:/' $f.amdgcn > $f.s; done
python analysis/isa_diff.py a.s b.s --stream
```

Its `lds_bytes` row reads the group segment, 0 in Triton: compare `metadata.shared` *(field, E2)*.

## 3. Confirm that a construct took effect

What each construct becomes in Triton 3.8.0 for gfx950 *(field, E2)*; a source line's code follows its `.loc` line (§1).

| You wrote | Find in the ISA (or `llir`) | If it is not there |
|---|---|---|
| `gl.amd.cdna4.buffer_load` / `buffer_store`, 16 bytes per lane | `buffer_load_dwordx4 … offen`, `buffer_store_dwordx4` | the proven per-lane run or alignment is under 16 bytes, or a mask narrowed it (next row) |
| a mask `offs < n` on the contiguous dimension | one `buffer_load_dwordx4` with `n` marked `D`; otherwise 8 `buffer_load_ushort` per 16 bf16 bytes | a length the JIT marks `D`, or a mask on rows only |
| `gl.load` / `gl.store` in Gluon | `global_load` / `global_store`, no buffer access (a compile sample, not every form); uniform loads can become `s_load`, atomics can add `buffer_inv` / `buffer_wbl2` *(field, E2, E6)* | explicit buffer API: [memory.md](gluon/memory.md) §4 |
| `tl.load` in plain Triton | `buffer_load_*` where `make_ttgir` proves the access in range (a scalar base marked `S` or a byte offset bounded under 2 GiB, S30); `global_load_*` otherwise | `x + pid * BLOCK + tl.arange(…)` converts only with `S` ([authoring.md](authoring.md) §2) |
| `async_copy.buffer_load_to_shared` | `buffer_load_dwordx4 … offen lds` | lowering fails unless each lane copies 128 or 32 bits (S45) |
| `commit_group()`, then `wait_group(n)` | `s_waitcnt vmcnt(k)` before the slot's first `ds_read`, then `s_barrier` at 4 waves | a copy without `commit_group()` gets no wait (§5) |
| `gl.barrier()` | 4 waves: `s_waitcnt lgkmcnt(0)` if an LDS write is outstanding, then `s_barrier`, no `vmcnt` wait; 1 wave: nothing | ([memory.md](gluon/memory.md) §11) |
| `gl.amd.cdna4.mfma` bf16 `[16, 16, 32]` / `[32, 32, 16]` | `v_mfma_f32_16x16x32_bf16` / `v_mfma_f32_32x32x16_bf16` | operand dtypes or `instr_shape` ([mfma.md](gluon/mfma.md)) |
| `mfma_scaled(…"e4m3"…)`, `[16, 16, 128]` / `[32, 32, 64]` | `v_mfma_scale_f32_16x16x128_f8f6f4` / `…32x32x64…` | as above |
| `smem.load(DotOperandLayout(0 / 1, mma, 8))`, row-major bf16 | `ds_read_b128` for operand 0, `ds_read_b64_tr_b16` for operand 1 | the shared layout ([layouts.md](gluon/layouts.md) §5) |
| batched `gl.dot_fma` on bf16 | `v_dot2c_f32_bf16` | — |
| `cache=".cg"` / `".cs"` on `buffer_load`, `cache_modifier=` on `gl.load` | `sc0 nt` / `… off nt`; `.cv`: `sc0 sc1`; `.ca`: none | stores: [memory.md](gluon/memory.md) §6 |
| `waves_per_eu=N` | `"amdgpu-waves-per-eu"="N,N"` in `llir`; a cap below the kernel's count spills | at 0 the PyPI wheel adds nothing, the MI355X image writes `"0,0"` ([tuning.md](tuning.md) §8) |
| `num_stages`, `schedule_hint`, `matrix_instr_nonkdim` on a Gluon launch; `kpack` | nothing changes; `kpack` reset to 1 on gfx950 (S54) | pipeline by hand ([memory.md](gluon/memory.md) §12; [tuning.md](tuning.md) §9) |
| `llvm_fn_attrs=[["amdgpu-sched-strategy", "iterative-ilp"]]`, `allow_flush_denorm=True` | the attribute, `"denormal-fp-math-f32"="preserve-sign"` in `llir` | — |
| `gl.inline_asm_elementwise("v_med3_f32 …")` | the literal instruction | — |
| `gl.convert_layout(x, L, assert_trivial=True)` | a compile error if data moves between lanes or warps (§4); a register permutation passes | — |

A change that does not show may sit where nothing compiles it: a constexpr branch this size does not take, or after
a `return` in the same block, which Triton does not trace (S56; three sign-OR lines are dead this way in
[cases/mxfp4_moe_gluon_dim6144](../cases/mxfp4_moe_gluon_dim6144.md) §7). Put `gl.static_print` in the branch (§4)
or diff the amdgcn of two builds.

## 4. Compile errors

**Where the message is.**

- Tracing errors: `CompilationError` with `at L:C:`, the source with a caret, then the `NameError`, `AssertionError`
  or `ValueError`. L counts from the `def` line (S55): file line = `def` line + L − 1. An error in a called
  `@gluon.jit` function is reported at the call site; the callee's message is in the exception's cause, which a
  harness reporting only the exception's text drops. `TRITON_FRONT_END_DEBUGGING=1` raises the bare error (S13).
- IR verification: `RuntimeError: error encountered during parsing` (S12), the MLIR diagnostic
  `<file>:<line>:<col>: error: …` on stderr above it.
- Lowering: `RuntimeError: PassManager::run failed`; the cause is on stderr above the reproducer: the first
  `error:` line, or a C++ assertion caught by MLIR's crash reproducer (S47), such as `MFMA.cpp:901`. The closing
  `<unknown>:0: error: Failures have been detected …` is not the cause.
- Assembler: `RuntimeError: LLD failed to link hsaco source …` (S54); stderr has the `error:` and line. LLVM can also
  print `error: …` and still return a binary ([wave_ops.md](gluon/wave_ops.md) §2.2): read stderr after every
  compile with inline asm.
- A native crash has no Python traceback: an abort (exit 134, −6 in a child) or a segfault in `make_amdgcn`
  (139 / −11). `python -X faulthandler` prints the frames (§6).
- Four errors appear only at a launch: an unhashable constexpr, a misspelled launch option, `out of resource`, and
  `Global variable <name> has changed since we compiled this kernel` (S55).

**A harness that runs the kernel in a child process may show one line**: the exit code of a dead child, or a failed
compile's exception text (just `PassManager::run failed` for a lowering error); no MLIR diagnostic, `static_print` or
`device_print` survives *(field, E3)*. Compile the launch alone (§1) or run it in your own process (§5).

Each message was reproduced for gfx950 (S14–S21, S28, S31, S44, S48–S51, S58, S60) *(field, E2)*; the launch-only
ones on MI355X *(field, E1)*:

| Message | Cause | Fix |
|---|---|---|
| `Loop-carried variable acc has initial type <…> but is re-assigned to <…> in loop!` | the body changes a carried tensor's dtype | convert it back before the body ends, or create it in the body's dtype |
| `Loop carried variable g changed type, was <…tensor> but is now <…constexpr>`, at the loop line | a name that is constexpr when the loop starts (a `static_range` variable left bound, a constexpr local or parameter) gets a tensor in the body; "was" is the body's type (S60) | give the static loop's variable its own name; start a carried value as `g = 0` |
| `Mismatched type for y between then block (<…>) and else block (<…>)` | a runtime `if` gives a name another dtype per branch | one type in both branches |
| runtime `n`: `Did you forget to add @triton.jit ?` at `gl.arange`; `… used as tl.static_range start value is not a constexpr`; `get_blocked_layout(): incompatible function arguments`; `Shape element 0 must have type constexpr[int]` | these uses need a compile-time value *(field, E7)* | `n: gl.constexpr` |
| `tensor shape and layout rank mismatch` | a 1-D `gl.arange` given a 2-D layout | `gl.SliceLayout(1, L)` for rows, `(0, L)` for columns |
| `'tt.make_range' op Failed to infer return type` (`'arith.constant'`), then `PassManager::run failed` | a creation op without a layout nothing fixes | give every `gl.arange`, `gl.zeros`, `gl.full` a layout |
| `unsupported AST node type: Break` (`Continue`); ``Cannot have `return` statements inside `while` or `for` `` | no early exit from a loop | put the exit in the `while` condition or mask the body |
| `CompilationError` at a helper's call site after `if R == 2: return …` | statements after a returning constexpr `if` are still traced (S56) *(field, E7)* | put them under `else:` |
| `Layout mismatch in broadcast` | two operands (elementwise, store value / pointer, mask / pointer) in different layouts, even two that map elements identically; an `AutoLayout` operand adopts the other's (S63) *(field, E7)* | `gl.convert_layout` one side, or slice both from one layout ([layouts.md](gluon/layouts.md)) |
| `Layout has N warps per CTA, but the context requires M` | `warps_per_cta` product ≠ launch `num_warps` *(field, E7)* | derive it from `gl.num_warps()` |
| plain `mfma`: `no matching matrix core intrinsic`, `Wrong opIdx`, `Incompatible parent encoding`, `mismatching kWidth` / `encoding between A and B operands`, `input_precision … Got tf32` | a shape no instruction has; wrong operand index; a `BlockedLayout` parent; unequal `k_width`; a `BlockedLayout` operand; `TRITON_F32_DEFAULT=tf32` *(field, E7, E21)* | [mfma.md](gluon/mfma.md) §10 |
| `mfma_scaled`: missing instruction shapes, `version == 4 && isF8F6F4`, `Expected lhs/rhs layout … parent matching MFMA layout` | swapped operand indices and unequal `k_width` **compiled** silently *(field, E7)* | a clean compile is no correctness check; [mfma.md](gluon/mfma.md) §10 |
| `mfma_scaled`: `scale factor must be 16 or 32`, `MFMA.cpp:901`, `LLVM ERROR: Dimensions must match` | a wrong scale block; scales in a `BlockedLayout`; a rank-3 layout with `None` scales (abort) *(field, E2, E7)* | [mfma.md](gluon/mfma.md) §10 |
| `'amdg.buffer_store' op failed to verify that value element type matches` | `buffer_store` does not cast | `.to(gl.bfloat16)` first |
| `Cannot access global variable BLOCK_GLOBAL from within @jit'ed function` | a plain module-level value | a constexpr parameter, or `BLOCK = gl.constexpr(64)` |
| `Shape element d must be a power of 2` | a non-power-of-2 extent *(field, E7)* | pad (96 → 128) and mask |
| `TODO: unsupported scan layout` | `gl.associative_scan` on a `SliceLayout` (S49) | convert to 1-D blocked first |
| `Fp4ToFpOp/SplitOp requires at least 2 elements per thread` | `gl.split` of a size-2 axis held by two lanes (S50) | `size_per_thread` 2 on that axis |
| `Lane and warp dim basis must match between source and destination layout.` | `gl.amd.slice` narrower than the layout's CTA tile | slice whole CTA tiles |
| `Scalar 2147483648 is out of range for type int32` | a Python int above int32 in an int32 op (S51) | write it signed or use uint32 |
| `add with int32 is not supported` | `buffer_atomic_add` on an int32 pointer | a uint32 counter, or `gl.atomic_add` |
| `rank must be equal to or one less than the shape size. Got 3 and 2` | a rank-3 layout for a 3-D allocation | a rank-2 layout, slot with `.index(i)` |
| `layout conversion from … to … is not trivial.` | `assert_trivial=True` on a moving conversion | fix the layouts or drop the assertion |
| `Cache modifier .nt not supported` | loads take `.ca .cg .cs .cv`, stores `.wb .cg .cs .wt` | — |
| `NameError('<name> is not defined')` after one constant changed | a constexpr branch that never defines a later-used name | change coupled constants together (§6) |
| `KeyError: 'Keyword argument waves_per_eus was specified but unrecognised'` | a misspelled launch option (S44) | a compile-only check ignores it (§1) |
| `TypeError: unhashable type: 'list'` (`'distributed_type'`, `'shared_memory_descriptor_type'`) at launch | every launch hashes its constexprs (S20); `triton.compile` does not, so a compile-only check passes *(field, E1)* | tuples for lists (layouts hash); pass dtype, shape and layout as constexprs and build the type in a `@gluon.constexpr_function` |
| abort in `LinearLayout.cpp:292` (swizzled) or `LinearLayoutConversions.cpp:1379` (padded) | `gl.bank_conflicts` on AMD (S21) | do not call it on AMD; time conflicts (§7) |
| `out of resource: shared memory, Required: …` at the first launch | `metadata.shared` above 160 KiB; the compile does not fail | smaller tiles or fewer slots; the `num_stages` hint does not apply to Gluon |

**Tools.** `gl.static_print("t:", t.type)` prints shape, dtype and layout while compiling (not on a cache hit);
`gl.static_assert(cond, msg)` stops the compile. `gl.device_print("acc", acc)` prints one line per element a lane
holds (S55): guard it with `if gl.program_id(0) == p:` *(field, E1)* and read the process's stdout. `assert` and
`tl.device_assert` compile only with `debug=True` or `TRITON_DEBUG=1`, which also adds int32 overflow checks
(`int32 overflow detected for operation mul`) *(field, E2)*: debug with it, time without it. On the host,
`layout.format_tensor_view(shape)` shows which thread and register hold each element, `format_hardware_view` the
inverse.

## 5. Wrong results

**Start from the check that fails.**

| Check that fails | First suspect |
|---|---|
| outputs against the reference on fresh inputs (eager or first replay) | NaN or 0xFF where the kernel wrote nothing (below); then indexing, masks, layouts, rounding points |
| a later replay of a captured graph on new inputs | device state written once instead of per call: counters, sentinels, job descriptors ([authoring.md](authoring.md) §8) |
| the capture itself | a host read of a device value, or a compile inside the capture because a constexpr or an int's `1` / `D` specialization depends on the input values (§1; [authoring.md](authoring.md) §5, §8); a hook on `JITFunction._do_compile` that raises during capture shows it |
| a same-input rerun compared bytewise (only where required) | atomics, arrival-order reductions, races (possible, not inferred from the difference) |
| outputs after the timed replays | state kept between calls ([pitfall](../pitfalls/state_kept_across_calls.md)) |

Fill each output with NaN (0xFF bytes for integer and sub-byte dtypes) before the call: non-finite mismatches then
point at elements never written, or non-finite values computed *(field, E3)*. Report the fraction outside the bound, the peak error as a multiple of
the bound, the non-finite count and the SQNR.

**Buffer ops are not bounded by the tensor.** A Triton buffer descriptor's `num_records` is 2^31 − 2 bytes from the
base whatever the shape, and a masked lane gets offset `0x80000000` (S22): masked lanes read 0 (or `other`) and masked
stores write nothing *(field, E8)*, but an unmasked `buffer_load` past a 64-element view read the allocation's next
elements *(field, E1)*. Mask every access that can leave the tensor ([memory.md](gluon/memory.md) §4).

**LDS ordering, races and waits** ([memory.md](gluon/memory.md) §8, §11).

- `wait_group(n)` waits for committed groups only: an uncommitted copy got no `vmcnt` wait before the next `ds_read`
  *(field, E2)*, though the docstring says otherwise (S24).
- After `load_shared_relaxed`, Triton puts no barrier before a later async copy into the same buffer (S23), and LLVM
  issued the refill before the reads. Put a `gl.barrier()` between a slot's last relaxed read and its refill (one
  wave: an inline `s_waitcnt lgkmcnt(0)` with a `~{memory}` clobber), or keep a spare slot (SLOTS = AHEAD + 2 for a
  refill at the top of the step).
- Membar orders LDS only: a 4-wave kernel that reads global data and then overwrites it got no `s_barrier`; write a
  `gl.barrier()` ([gdn.md](gdn.md) §3). An inline `s_waitcnt vmcnt(N)` is a fixed count the compiler neither adjusts
  nor checks: one more vector-memory instruction after the copy makes it wait for one more, one fewer leaves data in
  flight *(field, E2)*.

**Atomics and determinism.** Where two runs must give the same bytes, rerun one input set and compare bytes as well as
the bound. A float atomic or arrival-order split-K can fail it, and a rare race can pass 2 runs and sometimes 200:
repeat many calls at the timed shape (on a 4-split float-atomic row sum, 2 calls missed it in 17–20 of 20 batches,
200 calls in 0–3 at 4 rows, 6–9 at 1 row) *(field, E1, E22)* ([../gemm/correctness.md](../gemm/correctness.md) §2–§3). Of the library's
kernels, those that must be bitwise reproducible hold no atomic; the others' atomics are all on integers. Bitwise
equality holds between runs of one kernel, not between two kernels: no split and a six-way split of one bf16 GEMM
differ in 75 of 167,936 outputs, both within bound *(field, E1)* ([numerics.md](numerics.md) §8). A layout that holds
an element in several registers of a lane issues its atomic once per copy (8192 per element over 4096 programs)
*(field, E9)*, while ids held by several lanes counted once *(field, E1)*; replicas you build stay distinct and need
an owner mask (`replica == 0`) *(field, E9)* ([moe.md](moe.md) §6).

**Numerics switches** ([numerics.md](numerics.md) §6–§7). `gl.exp2` flushes denormals, `exp2(-127)` is 0 (S25)
*(field, E1)*; `enable_fp_fusion=True` contracts `a * b + c` into `v_fmac_f32` (the saved `llir` can be the same)
*(field, E4)*; `["amdgpu-ieee", "false"]` clears IEEE mode; `allow_flush_denorm=True` only sets an `llir` attribute
and flushes nothing. A timer does not separate them (at one size each they moved the speedup 0.6% and 0.06%, runs spreading 0.9%)
*(field, E10)*: decide them by
the rounding and NaN rules the op must meet.

**Small-K MFMA can rescale the incoming accumulator.** With K below the operand extent `k_width * 64 / nonK` (32 at
`k_width` 8 and 64 at 16 on `[16, 16, 32]`), plain `mfma` with `k_width` ≥ kBase returned `acc / 2 + a·b` at half the extent and
`acc / 4 + a·b` at a quarter (S58) *(field, E11)*; the bf16 case at K 16 shows four `fmul … 0.5` per lane in its
`llir` *(field, E1)*. Below-extent calls with `k_width` under kBase failed to compile, and 10 of 32 `mfma_scaled` variants
failed, aborted or gave relative errors near 1 *(field, E11)*. At K 16 in bf16, passing a zero accumulator and adding,
`acc += gl.amd.cdna4.mfma(a, b, gl.zeros(…))`, returned `acc + a·b` *(field, E1)*.

**Localize a mismatch.**

1. Reproduce the failing check in your own process with the harness's inputs (generator, seed, ranges), outputs from
   `torch.empty` in their storage shape and dtype, the same reference and bound: the measures then match the
   harness's *(field, E1)*.
2. Bisect a multi-launch op by stage against torch: the first stage off beyond rounding holds the bug.
3. Dump a tile: a store under `if gl.program_id(0) == p:` into a debug tensor, or a grid of 1, gave that program's
   tile *(field, E1)*; or `gl.device_print` it and locate elements with `format_tensor_view` (§4). In packed bit
   arithmetic, parenthesize: `&` binds looser than `+`, `-`, `*`.
4. Remove debug outputs before the final check: a debug store into a read-only input failed the inputs-unchanged
   check *(field, E1)*.

## 6. Crashes and hangs

**Exit −11 after one constant changed.** −11 is SIGSEGV, which the compiler can raise as well as the kernel. Setting
MM256-FP4's one-token gate-up `FOLD` from 4 to 1 crashed every run *(field, E10)*
([cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §7): compiled alone it segfaults in
`make_amdgcn` (S29) and compiles once the `amdgpu-sched-strategy` attribute is dropped *(field, E10)*
([moe.md](moe.md) §7). Compile the changed launch alone (§1) in a subprocess under `python -X faulthandler`, which
dumps the frames of a native crash; in `make_amdgcn`, try dropping `llvm_fn_attrs`. In your own process, a host
sync after each launch pins the crashing one *(field, E1)*.

**`NameError` after one constant changed.** A constexpr `if` chain defines a name on some branches only: in a 64-head
DSA sparse MLA kernel, 4 splits instead of 8 make `TILES` 2 and skip the branch that allocates `cache_shared`, which
the 64-head path still reads ([cases/dsa_sparse_mla_gluon](../cases/dsa_sparse_mla_gluon.md) §7) *(field, E10)*
([attention.md](attention.md) §4). Read the host rule and every constexpr branch a constant feeds before changing it,
and guard combinations with `gl.static_assert` (`gl.static_assert(TILES == 1 or PANEL_CACHE)`).

**A launch never returns** (a spin on a flag nobody sets): only the harness's timeout stops it *(field, E3)*. Run the
launches yourself under `timeout -k 5 <s>` with a host sync after each.

**A GPU memory access fault** comes from the kernel that faulted, not the one that wrote out of bounds: a store into
the next allocation synced cleanly, and a later kernel faulted using the overwritten value as an index *(field, E1)*
([fault_in_the_wrong_kernel.md](../pitfalls/fault_in_the_wrong_kernel.md)). Whether an access faults depends on what lies
there: 0x7ffffc00 bytes from a 4 MiB tensor's base faulted, 4 KiB past it, inside the next allocation, did not
*(field, E8)*; inside mapped 2.5–4.5 GiB tensors buffer accesses at byte offsets from `0x7ffffffe` read 0 or wrote
nothing, and i32 byte offsets reaching 2^32 wrapped to a wrong in-range address *(field, E1, E8)*: gate a buffer path
on the tensor's byte extent against `2**31 - 2` ([memory.md](gluon/memory.md) §3). `out of resource: shared memory`:
§4.

## 7. Profiling on the sglang image

- **rocprofv3 1.3.5 aborts on a process that imports torch** in `lmsysorg/sglang:v0.5.22-rocm10-mi35x`
  (`Option 'spirv-expand-step' registered more than once!`, then a hang SIGTERM does not end), with `--kernel-trace`
  and `--pmc` alike; `import triton` alone runs *(field, E12)*. Use `timeout -k 5 <s>` or `kill -9`. No kernel
  launched from torch can be traced or counted with rocprofv3 there.
- **`torch.profiler` works** (Kineto), as does a rocprofiler-sdk collector in the process *(field, E12)*. For each
  launch's share, profile a few eager calls and read `prof.key_averages().table(sort_by="device_time_total")`, shares
  only: hot eager times read low *(field, E12)* ([profiler_misses_kernels.md](../pitfalls/profiler_misses_kernels.md)).
- **LDS bank conflicts.** `gl.bank_conflicts` aborts (§4) and the counters
  ([lds_bank_conflicts.md](../patterns/lds_bank_conflicts.md)) are untested here. Time a micro-kernel: a plain 64 × 64
  bf16 tile read as a `[16, 16, 32]` MFMA operand was 1.70–1.77× slower than the XOR-swizzled one *(field, E13)*, and
  1.0–3.5× with other shapes *(field, E23)* ([layouts.md](gluon/layouts.md) §5). Time only the construct, in a loop,
  over enough programs to fill the GPU (one program times latency, not rate), as the median of several rounds, and
  read the ISA *(field, E13)*. Traces where rocprofv3 runs: [profile.md](../profile.md).
- **Layout conversions.** Per moved 32-bit value the added time was 0.08–0.10 ns through DPP and permlane and
  0.17–0.18 ns through `ds_bpermute` *(field, E24)*; through LDS or between warps far more *(field, E14, E15)*; a
  register rename added nothing *(field, E14)* ([layouts.md](gluon/layouts.md) §8). Read the path from the ISA:
  `ds_bpermute_b32`, `v_mov_b32_dpp`, `v_permlane16_swap` / `v_permlane32_swap`, `ds_write` + `ds_read` (plus
  `s_barrier` across waves), `v_perm_b32`, or none.

## 8. Host-side cost of a launch

The cost of one more launch, replayed and eager: [authoring.md](authoring.md) §7. Eager host time grew 1.0 µs per
tensor argument: on HIP Triton's Python specialization runs per tensor per launch (S26), with an `is_within_2gb`
check while `AMDGCN_USE_BUFFER_OPS` is on, the default (S27) *(field, E1)*; each launch also hashes its constexprs
(§4). Turning `AMDGCN_USE_BUFFER_OPS` off changes plain-Triton code and the cache key; its host effect is not
measured. A replayed graph pays none of this; eager calls pay it per launch. The ruler's timer ([tuning.md](tuning.md)
§1) sums the device durations of a call's kernels in graph replay from a profiler; under Kineto a one-wave kernel read
4.22–4.48 µs, a floor that varies by process, and 6–12 µs kernels read their own time + 0.93–1.15 µs *(field, E1,
E16)* ([profiled_timer_floor.md](../pitfalls/profiled_timer_floor.md)).

## 9. Measured a different build

- **Triton's cache key** holds Triton's version and file hashes, the function's text, first line, callees and the
  constexpr globals it reads, the signature, constexprs, attributes, target, options and cache-invalidating
  environment (S10). A stale binary comes from a stage override (§1) or a run that never imported your file
  ([measured_a_different_build.md](../pitfalls/measured_a_different_build.md)).
- **Which Triton ran.** Record Triton, torch, ROCm and FlyDSL versions with every result, and check after installing
  aiter that the image's Triton (3.8.0) is still installed. The setup these kernels ran under silently skips a kernel
  whose stated Triton requirement is not met, and kernels stating none ran on whatever was installed *(field, E2)*.
- **Same version, another build.** The image's Triton 3.8.0 is built from another tree than the PyPI wheel (§4's
  padded assertion sits at `:1364` in the image, `:1379` in the wheel) *(field, E12)*: confirm compile-only findings
  on the image.
- **The baseline's aiter** is part of the measurement. Pin it: the setup here installs one aiter commit (dbd8bf5, later
  v0.1.29) over the sglang image's (285579b6 in v0.5.23; e7d2453f2 in v0.5.22), while a kernel replacing a path inside
  sglang or vLLM is timed against its image's aiter. Check `direct_url.json` and print
  `importlib.metadata.version("amd-aiter")` with results. Install with
  `AITER_USE_SYSTEM_TRITON=1 pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@<commit>"`, or aiter's
  setup swaps in its own Triton.
- **An unchanged kernel's ratio moves between runs**: 2.8% for the Gluon fp8 GEMM at m = 16 over three runs, 0.1% for
  the Qwen2 MoE router *(field, E10)*. Timed in one run directly against the unchanged kernel, an identical copy read
  0.999–1.000 and §10's 1.2% slower change 0.988 *(field, E10)*: settle a 1–2% question that way.

## 10. Kernel time behind the ratio

A ratio does not say which side moved. Keep each side's per-round times over 16 or 32 rounds, the mean per-round log
ratio and its one-sided lower bound, and read both medians in µs. A bound on rounds clamped to ±ln 2 saturates (2.48×
reads 2.000) *(field, E3)*: state the bound on unclamped rounds. The microseconds say what a change did: 8 KV splits
instead of 16 in gated-attention decode at 32 rows moved the ratio 1.79 → 1.129 and the kernel 44.18 → 69.77 µs; a tile-order
change at m = 4096 read slower in all 4 alternated pairs (25.65 → 25.96 µs, 1.2%) and 0.988 against the unchanged
kernel *(field, E10)* ([tuning.md](tuning.md) §2).

## 11. A micro-benchmark that disagrees with a graph-replay benchmark

Check, in order, against the ruler ([tuning.md](tuning.md) §1):

1. **The timer.** The ruler captures as many calls as fit 20 ms into one graph, each behind a 1 GiB read flush,
   replays it 10 times and takes the median over calls of each call's kernel time averaged over replays, flush
   excluded. A rocprofiler-sdk collector has to be imported before the process's first kernel, with
   `ROCP_TOOL_ATTACH` set and `GPU_FORCE_QUEUE_PROFILING` unset. Kineto readings in separate processes came within
   2.2% of the full ruler above the floor, but −1.9% to +4.1% on a floor-bound GEMM *(field, E16)*: two processes need
   not agree. Drop the first reading *(field, E1)*.
2. **The flush.** Read a 1 GiB buffer, do not write one: in eager probes, after a write flush plain loads streamed at 0.49–0.79 of
   their rate after a read flush, while `.cg` loads were not slowed, inflating `.cg` over plain to 1.40–2.22× from
   1.04–1.12× *(field, E17)*. Unhinted, a read-flushed stream ran 9–19% below a hot one at 64–192 MB and within 1.4% at
   512 MB–1 GiB *(field, E18)*.
3. **Graph replay against eager.** An eager loop of a short kernel times Triton's host path (§8).
4. **The floor.** Under Kineto every kernel read about 4.1 µs or more (§8); under a rocprofiler-sdk collector see
   [profiled_timer_floor.md](../pitfalls/profiled_timer_floor.md) E9–E10.
5. **The statistic.** The ruler's speedup is a one-sided lower bound of the mean per-round log ratio, not a ratio of
   two times: compare both medians (§10, [speedup_from_another_ruler.md](../pitfalls/speedup_from_another_ruler.md)).
6. **The inputs.** The ruler's timed calls reuse one weight buffer (one `data_ptr` over all 1556 calls), so a cache
   keyed on the weight's address hits on all but the first *(field, E3)*.

## Evidence

Triton paths are `triton-lang/triton@c01b677` (tag v3.8.0). "The ruler" is that of [tuning.md](tuning.md) §1, "the ruler's timer" its per-call time alone (§11); in
E1–E18 it read the kernel durations from Kineto.

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (crash localization 3 runs; the 2 GiB range, determinism, denormal, MoE ticket and JIT key probes 2), probe kernels and planted copies run on one GPU] an unmasked `buffer_load` at offsets 64–79 of a 64-element view of a larger allocation read 64.0–79.0, masked lanes 0 or `other` (−7.0), a masked store left its lanes; inside a mapped 2.5–4.5 GiB tensor, u8 buffer loads at byte offsets 0x7ffffffe to 2^32 − 1 read 0 over non-zero data, int32 stores at 2^31 to 2^31 + 4000 left 7 in place, fp32 element offsets 2^30 + k returned x[k], no fault; `gl.device_print` of an 8 × 8 fp32 tile, one element per lane: 64 lines, each element once; 1024 programs of 64 lanes: 65536 lines, 64 under `if gl.program_id(0) == 3`; the standalone check of §5 on an N 6144 × K 2048 bf16 GEMM: the fraction of elements outside the bound 0.8646 on a 1.01-scaled copy at m = 16 where the harness printed 0.865; a tile dumped from program 5 of 8 equal to torch within allclose 1e-6 (2 of 3 runs; the first compared bitwise), the rest untouched, a grid of 1 identical; a debug store into input `a`: failed the check that compares the inputs before and after the call, exit 1; the sync after a store 2^40 elements away aborted (exit −6), the sync before it passed; a store past a 64-int32 tensor into the next allocation synced, a later gather indexed by the overwritten value faulted (exit −6); a spinning launch under `timeout -k 5 20`: exit 124 after 20.08 s; `gl.exp2` of −126 … −129: 1.18e-38, 0, 0, 0; bf16 K = 16 on [16, 16, 32] with `k_width` 8: 0.32 ulp from acc / 2 + a·b, four `fmul … 0.5` in llir, none at K = 32; K = 32 with `k_width` 16 and `mfma_scaled` K = 64 with `k_width` 32: acc / 2 + a·b; a fresh zero accumulator at K = 16: relative error 2.8e-8; a 4-row, 4-split float-atomic row sum: two calls missed the difference in 17 and 18 of 20 batches, 200 calls in none; a 24-split atomic GEMM: 100 distinct outputs in 100; no K split against a six-way split of the N 2624 × K 6144 bf16 GEMM at m = 64: 75 of 167,936 bf16 outputs differ, peak 0.785 of the bound; 65 kernels that must give the same bytes in two runs with no atomic, 42 global and 4 LDS atomics in the ones held only to a numeric bound, all on int32 or uint32; 8 ids in a 64-lane layout: counters 1, 4 built replicas: counters 4; at launch, ints 2 and 17 typed `i32`, 16 and 32 `i32` + `D`, 2^31 `i64`, 2^63 `u64`, 4 and 8 sharing the binary of 2; pointers at offsets 0 and 256 of an allocation `D`, at 4 and 8 not; a 4 KiB storage `S`, a 2 GiB + 16 KiB one not; a counting constexpr hashed 13 times in 12 launches of one binary; `is_within_2gb` called 300 times in 300 launches, 0 with `AMDGCN_USE_BUFFER_OPS=0`; a list constexpr (`INSTR=[16, 16, 32]`), a `gl.distributed_type` and a `gl.shared_memory_descriptor_type` constexpr, the option `waves_per_eus`, 167936 and 262144 B of LDS (limit 163840) and a reassigned global each compiled with `triton.compile` and failed at the launch; eager host time 7.32 µs with 1 tensor and 38.45 µs with 32 (1.004 µs per tensor), the specialization callback 0.58 µs per call; the ruler (Kineto): a 2 ms sleep in the timed callable 6.523 against 6.507 µs, per extra kernel 4.062 µs against 4.001 µs of back-to-back replay, trivial Gluon kernels 4.166 and 4.173 µs, torch `zero_` 4.185, `add_` 4.167, a split-K reduce 4.222; the ruler's timer alone in a separate process 4.229 µs against the full ruler's 4.309 µs at the fp8 GEMM N 3072 × K 1536, m = 16; first readings 4.341, 4.364, 4.213, 4.191, 4.188 µs against the next nine's ranges 4.304–4.337, 4.339–4.369, 4.222–4.254, 4.189–4.210, 4.177–4.210 (probe kernels, the N 6144 × K 2048 bf16 GEMM and the library's 154 kernels)
- E2 [2026-11, gfx950, Triton 3.8.0, N=1, `triton.compile` for gfx950 with the amdgcn and llir read, or a count over the library's 154 kernels; launched on the MI355X image where a GPU was needed] the knobs of §1 (`MLIR_ENABLE_DUMP=1`: 29 "IR Dump Before", none after, none under another kernel's name, and one "IR Dump After" for a compile failing in a pass, in 2 runs; `TRITON_DUMP_MIR`: `.amdhsa_user_sgpr_kernarg_preload_length` 10 → 0; `waves_per_eu` 0 or 2, `num_warps` 4 or 8, or `llvm_fn_attrs`: two cache entries, one dump directory holding the later build; an override with the dumped hsaco beside the edited amdgcn kept the original md5; `debug=True`: 3 `s_trap` and the int32 overflow asserts, none without); a torch stub with cached placeholder attributes: the sources of 154 of 154 kernels imported, 131 failed with a bare module; the §2 rows on 14 builds (`.vgpr_count` = `.amdhsa_accum_offset` + `.agpr_count`: 256 + 102 = 358, rounded to 360; accum offset 66 → 68, 94 → 96, 134 → 136; `.sgpr_count` = next free SGPR + 6, s73 → 80; a 4-warp 128 × 128 `tl.dot` at `waves_per_eu` 2: 135 spilled VGPRs, 66 scratch stores, 352 scratch bytes; the VGPR bound equal to `; Occupancy:` in all 14, at 20–512 registers) and the 4-warp bf16 MFMA probe (438 VGPRs with 182 AGPRs, 168 at `waves_per_eu` 3 and 72 at 7; `isa_diff.py --stream` of 0 against 2: agpr 182 → 0, 181 spills, 728 scratch bytes, scratch stores and loads +153 each, `v_accvgpr_write_b32` −165); the §3 rows (a unit stride as `i32`: 8 `buffer_load_ushort`, as the constexpr 1: one `buffer_load_dwordx4`; masked loads with `n` marked `D`: one `buffer_load_dwordx4`, without: 8 `buffer_load_ushort`; a row-only mask with a runtime `m`: 2 `buffer_load_dwordx4`; a Gluon [64, 64] bf16 copy: 2 `global_load_dwordx4`, no buffer op; `num_records` 0x7ffffffe in four Gluon kernels; `wait_group(1)`: `vmcnt(2)` + `s_barrier` at 4 warps, none at 1; an inline `vmcnt(1)` with 2 instructions behind the copy; a 4-wave global read-then-write: no `s_barrier`; 48 `v_dot2c_f32_bf16` in the router launch of DS256 at 2 tokens; `waves_per_eu` 2: 181 spilled VGPRs, 153 scratch stores; `"amdgpu-waves-per-eu"="0,0"` on the image); the messages of §4 and §5; 135 of the library's 154 kernels requiring `>=3.8`; 1709 Triton kernels compiled by benchmarking each of the 154 at its sizes on MI355X (one Triton cache per kernel, the cached `.amdgcn` and `.json` read), 897 of them the files' own: `.group_segment_fixed_size` non-zero in none, `metadata.shared` > 0 in 538 of the 897 (probe kernels and the library's 154 kernels)
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, a benchmark harness that checks and times each kernel in a child process, on one GPU, on planted copies of working kernels] a child that aborts or segfaults: its exit code −6 / −11 only, no log of its output left after the run; a callee `NameError`: the failed compile reported with the call site only; a lowering error: `RuntimeError: PassManager::run failed`; the scan diagnostic, `static_print` and `device_print` output absent from the console and the report (in one run; in the other the only match was the marker inside the reported source text); a GEMM rounding its output through fp16: outside its bound only on the large-magnitude input set, 5248 non-finite; a device counter wrong from the 2nd or 3rd replay: wrong at the 2nd or 3rd replay of the captured graph; a host read in the launch code or a per-call constexpr: the capture failed, for the constexpr with a compile inside the capture; a kernel that must give the same bytes in two runs got a bytewise rerun of one input set, one held only to a numeric bound none; a spinning kernel alone in its batch: stopped by the harness's timeout, the run 1204 s; fresh caches after a Gluon fp8 GEMM (N 3072 × K 1536) and a plain-Triton RMSNorm: the kernel's one launched function and the harness's L2-flush kernel only; a broken MFMA call on line 71: `<imported copy>/kernel.py:71:11: error:` (one run); a copy of the fp8 GEMM with 3 prefetched K groups timed against the unchanged kernel: two cache entries from two imported copies (one run); 42 timings of 16 or 32 rounds, a size at 2.48× by its mean log ratio with a clamped lower bound of 2.000; a copy of the fp8 GEMM leaving 8 rows unwritten: 24576 non-finite mismatches in the first check; 1556 timed calls of the fp8 GEMM in one measuring process on one weight `data_ptr` (copies of the fp8 GEMM and the RMSNorm)
- E4 [2026-11, gfx950, Triton 3.8.0, N=1, `triton.compile` for gfx950 without a GPU] Gluon's `asm['source']` held TTGIR with `#ttg` layouts and plain Triton's TTIR, and only plain Triton had `asm['ttir']`; a small Gluon build under `MLIR_ENABLE_DUMP=1` printed 29 "IR Dump Before" entries matching the 29 registered passes in order; `enable_fp_fusion` at its default or True gave one `v_fmac_f32`, False (or the environment knob off) one `v_mul_f32` and one `v_add_f32`, while the saved `llir` could be the same (probe kernels)
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, Gluon kernels whose every wave records its start and end ticks with HW_ID and XCC_ID; resident workgroups per CU = the largest overlap on one CU] 4 warps with 8 KiB of LDS at 17, 65, 129, 256 VGPRs: 8, 7, 3, 2 per CU in every run; 8 warps at 17 and 129 VGPRs: 4 and 1; 48, 64, 160 KiB of LDS: 3, 2, 1; 32 KiB of LDS: 4 per CU in 3 of 3 runs, at most 1024 = 4 × 256 live on the GPU; 8 warps at 65 VGPRs (7 waves per SIMD, so 3 by registers): 3, 3 and 4 per CU, at most 768 = 3 × 256 live on the GPU in each run (residency probe kernels)
- E6 [2026-11, gfx950, Triton 3.8.0, N=3, `triton.compile` for gfx950 without a GPU] 7 pointer forms of `gl.load` / `gl.store` with `DS` attributes and 284 kernels (432 launches) of 150 kernels of the library that call no explicit buffer or async-copy API: no buffer memory access and no failed compile; uniform loads compiled to `s_load`; atomics brought `buffer_inv` / `buffer_wbl2` cache maintenance (probe kernels and the library's kernels of E2)
- E7 [2026-11, gfx950, Triton 3.8.0, N=2, `triton.compile` for gfx950 without a GPU] layout mismatches between elementwise operands, a store's value and pointer, or a load's mask and pointer: 54 builds over `BlockedLayout`, `SliceLayout`, `AMDMFMALayout` and `DotOperandLayout` pairs and 9 with a `DistributedLinearLayout` equal to the `BlockedLayout` beside it raised `Layout mismatch in broadcast`, 72 matching controls compiled; 14 `warps_per_cta` mismatches (1-D and 2-D, `num_warps` 4, 8 and default) failed verification; 35 non-power-of-2 extents (3–384) rejected, 12 power-of-2 controls compiled; runtime values in `gl.arange`, `gl.static_range`, layout parameters and `gl.zeros` shapes, and code after a returning constexpr `if`, raised the messages of §4; the plain `mfma` messages as listed there, while `mfma_scaled` with swapped operand indices or unequal `k_width` compiled (32 builds whose message differs by API); a rank-3 `mfma_scaled` layout with `None` scales aborted in 36 builds, 12 rank-2 controls compiled (Gluon probe kernels)
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 (the byte-level probe N=1), Gluon and plain-Triton buffer probes compiled for gfx950 and run on one GPU] 26 descriptor configurations per run: `num_records` the literal 2147483646 in llir and ISA; 40 active and 24 masked lanes: masked offset `0x80000000`, masked loads 0 (Gluon without `other`) or −7 (`other`), masked stores left memory untouched; `buffer_load`, `buffer_store`, `gl.load` and `gl.store` 0x7ffffc00 bytes from a 4 MiB tensor's base faulted, 4 KiB past its end inside a checked adjacent allocation did not; in mapped 2.5–4.5 GiB tensors no fault; 93,511 bytes per operation at or beyond byte offset 2^31 − 2 read 0 or were not written, vectors crossing it read or wrote only their in-range part, i32 byte offsets reaching 2^32 wrapped (buffer probe kernels)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 4096 programs per configuration, counters read back] four layouts that hold an element in several registers × four adds (int32 and fp32 `gl.atomic_add`, fp32 and uint32 `buffer_atomic_add`) × three masks (none, all-true, even elements): 8192 per active element in all 48, where one add per element gives 4096; 135 plain-Triton cells counted once; built replicas, 8 elements, R = 2, 4, 8, one warp, int32 and fp32: R × 4096 without an owner mask, 4096 with `replica == 0` (Gluon and plain-Triton atomic probes)
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler on one GPU (kernel and baseline in CUDA-graph replays behind a 1 GiB read flush, Kineto kernel sum): a copy with one change alternated with the unchanged kernel, 4 runs each (2 per DSA kernel for `allow_flush_denorm`); an unchanged kernel 3 times against the baseline and 3 times against itself; a slower copy in 4 alternated pairs; offline compiles for gfx950 of the crashing launch] DSA sparse MLA decode, 64 heads, 24 tokens with KV splits 8 → 4: `CompilationError … NameError('cache_shared is not defined')`, in 4 of 4 runs; MM256-FP4 at 1 token with its gate-up fold 4 → 1: the child process exited with code −11, in 4 of 4; the unchanged kernels passed 4 of 4; that FOLD = 1 launch compiled alone without a GPU segfaulted in `make_amdgcn` (2 of 2) and compiled without `llvm_fn_attrs` (2 of 2), as did the kernel's 16-token launch; fp8 GEMM N 3072 × K 1536 at m = 16 with 5 → 3 prefetched K groups: speedup 1.475 → 1.285, kernel 4.232 → 4.851 µs, every pair 1.143–1.150× slower; gated attention decode at 32 tokens with KV splits 16 → 8: 1.79 → 1.129, 44.18 → 69.77 µs, every pair 1.574–1.586× slower; Qwen2-MoE router at 256 tokens without `["amdgpu-ieee", "false"]` on its routing launch: 1.910 → 1.921 (B/A 1.006), the unchanged kernel's four runs spread 0.94 %; DS512 at 8 tokens with `enable_fp_fusion` False → True on its 3 launches: 1.147 → 1.146 (B/A 0.9994); `allow_flush_denorm=True` removed from the 4 DSA 64-head decode kernels (12, 16, 24, 32 tokens): B/A 1.0007, 1.0033, 0.9986, 0.997, instructions and `.amdhsa_` fields identical in 8 of 8 kernels; accuracy passed in every run; the m = 16 fp8 GEMM's ratio to its baseline 1.4784, 1.4386, 1.4749 (max over min 1.028), the 256-token Qwen2 router's 1.9259, 1.9242, 1.9247 (1.001); an identical copy of each timed against the unchanged kernel: 0.999, 0.999, 1.000 for both; fp8 GEMM N 3072 × K 1536 at m = 4096 with 4 → 1 M tiles per group of its tile order: 25.648, 25.643, 25.661, 25.648 against 25.932, 25.974, 25.971, 25.951 µs, slower in 4 of 4 pairs (+1.20 %), timed against the unchanged kernel 0.988 (the kernels named)
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the same random seed in both runs, results checked on the host] 138 plain `mfma` variants per run, 54 with K below the operand extent and `k_width` ≥ kBase: the accumulator scaled by 1/2 or 1/4, errors 3.2e−8–7e−8 against that formula; 32 `mfma_scaled` variants: 7 compile errors or aborts and 3 wrong e2m1 results at `k_width` 32, relative error 1 and 0.95 for `[16, 16, 128]` at K 32 and 64, 0.93 for `[32, 32, 64]` at K 32 (MFMA probe kernels)
- E12 [2026-11, gfx950 (MI355X), lmsysorg/sglang:v0.5.22-rocm10-mi35x (ROCm 10.0.0, rocprofv3 1.3.5, torch 2.11.0+rocm10.0.0), Triton 3.8.0 (3.8.0+git4cff872c), N=1, each rocprofv3 run under `timeout -k 5 90`] `rocprofv3 --kernel-trace` and `--pmc` on processes importing torch, with or without triton: both messages, alive past SIGTERM, ended by SIGKILL (rc −9); `import triton` alone: rc 0; `timeout 10` without `-k`: alive 60 s past its deadline, ended by SIGKILL to its group; a Triton GEMM call under `--kernel-trace`: no trace file; the ruler: the sum of the GPU kernel durations Kineto recorded, one number per round; a 64-head, 16-token DSA decode under `torch.profiler`: its split and merge launches, hot sum 12.09 µs against the ruler's 14.25 µs; the padded `gl.bank_conflicts` assertion at `LinearLayoutConversions.cpp:1364` on the image and at `:1379` with the PyPI wheel, as in the v3.8.0 tag (the sglang image)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, LDS read micro-kernels on one GPU, median of 7 rounds of 3 launches, 2048 one-wave programs] `gl.bank_conflicts` on an XOR-swizzled and on a padded layout: the compiling child aborted (exit −6) in 4 of 4 runs; a 64 × 64 bf16 tile read LDS-bound, plain over XOR-swizzled 1.701–1.731 (operand 0) and 1.748–1.765 (operand 1); one program of the plain loop 305.0–305.9 µs, 2048 programs 906.8–915.6 µs; single rounds of the VALU-bound variant spread 95.7–111 µs (11–13 % of its medians), each of the 12 medians within 0.8–2.0 % across the 4 runs; reads `ds_read_b128` (operand 0) and `ds_read_b64_tr_b16` (operand 1) (LDS probe kernels)
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 8 consecutive balanced repeat clusters, each 13 blocks × 5 launches] a 16 KiB fp32 tile converted between lanes and back once per iteration (two conversions), 1024 programs, 1023 iterations, values correct: added time over the control loop about 2.4×, 2.2×, 2.2× through DPP, `v_permlane16_swap`, `v_permlane32_swap` (totals about 3.4×, 3.2×, 3.2×), 8.84×, 7.53×, 9.36× through `ds_bpermute` and two LDS variants; a register-only rename 0.99388 of the control in total (95 % interval 0.98304–1.00484) (Gluon conversion probes)
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, a 16 KB tile of 32-bit values converted and converted back once per iteration in 1024 programs, median of 7 rounds of 3 launches, time per conversion = time per iteration / 2] 73.14–74.12 ns per half iteration without a conversion, 661.4–662.8 ns through `ds_bpermute` (96 per kernel, no LDS), 573.9–580.8 and 1518–1522 ns through LDS, 1058–1060 ns between warps, 7.79–20.8× the loop without it (Gluon conversion probes)
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the ruler's timer alone (per-call kernel sums from Kineto over replays of one CUDA graph) in 2 child processes per run, and the full ruler] one-wave spin kernels: floors 4.228 and 4.409, 4.476 and 4.375 µs per child; own times 0.48–2.48 µs read within 0.6 % of each other, 6, 8 and 12 µs read their own time + 0.93–1.15 µs; at four sizes above the floor (fp8 GEMM m = 4096, a 64-head, 16-token DSA decode, gated attention 32 rows, MiniMax MoE 256 tokens) separate-process readings within 2.2 % of the full ruler; at the floor-bound fp8 GEMM N 3072 × K 1536 at m = 16 up to +4.1 %, and −1.9 % to +4.1 % over six process pairs counting two earlier ones (probe kernels and the kernels named)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, a 4-warp, 2048-program Gluon stream reading 64–1024 MB once per launch, timed eagerly with CUDA events, median of 15 launches per size and flush] plain loads 2.52–4.73 TB/s after a 1 GiB write flush (`zero_()`) and 4.43–6.02 after a 1 GiB Gluon read flush, write over read 0.49–0.79 at every size; `.cg` loads 4.70–6.64 and 4.65–6.67, write over read 0.985–1.022; `.cg` over plain 1.40–2.22 after the write flush, 1.04–1.12 after the read flush (Gluon stream probe)
- E18 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, the same Gluon stream without a cache hint, hot against after a 1 GiB read flush] hot over read-flushed at 64, 128, 192, 512, 1024 MB: 1.127, 1.165, 1.137, 0.994, 0.997; 1.123, 1.217, 1.179, 1.011, 0.991; 1.117, 1.176, 1.138, 1.002, 1.004; 1.102, 1.224, 1.198, 1.014, 0.995; a read-flushed stream 9.3–11.3 %, 14.2–18.3 % and 12.0–16.5 % below hot at 64, 128 and 192 MB, the largest gap at 128 MB in each run (Gluon stream probe)
- E19 [2026-11, gfx950, Triton 3.8.0, N=1, `triton.compile` for gfx950, `.vgpr_spill_count` against the dwords the `scratch_store_*` instructions write] the 4-warp 128 × 128 × 64 bf16 `tl.dot` at `waves_per_eu` 2: 135, the dwords of its 66 stores; of 22 other spilling builds 16 equal, 5 `tl.dot` builds 1–65 above, and an fp32 `tl.dot` read 2 with no scratch, its spills `v_accvgpr_write_b32` (probe kernels)
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 under `tf32`, JIT launches, one Triton cache per setting] `TRITON_F32_DEFAULT=tf32`: all 8 Gluon `mfma` variants (bf16, fp16, e4m3, int8, fp32, fp64) failed with `input_precision … Got tf32`, while an e4m3 `mfma_scaled` compiled, launched and equalled a float64 reference; unset and `ieee` all passed (probe kernels)
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 3 blocks of 20 batches per configuration, bytes compared between 2 calls and across a batch of 200] a plain-Triton fp32 `tl.atomic_add` row sum of 64 columns in 4 splits: at 4 rows 2 calls missed the difference in 17–20 of 20 batches and 200 calls in 2–3; at 1 row 200 calls missed it in 6–9 (probe kernels)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 11 rounds of 5 launches, median plain/XOR-swizzled time ratio] Gluon loops reading a bf16 tile from LDS into an MFMA operand layout, 2048 programs: 64 × 64 at `[16, 16, 32]`, one wave, 1.715 (operand 0) and 1.790 (operand 1); other MFMA shapes, tile sizes or wave counts 1.023–3.458 (probe kernels)
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 15 rounds of 5 launches, arms interleaved, an A/A copy within 0.005×] Gluon loops converting a tile of 32-bit values A → B → A per iteration (1024 programs, 1023 iterations), time added over a control loop: at 8 KiB 4.69–5.06× through DPP and permlane, 14.56–15.83× through `ds_bpermute` and LDS, that control's main loop all scalar; per moved value and conversion at 8–32 KiB 0.077–0.102 ns through DPP and permlane, 0.169–0.180 ns through `ds_bpermute` (probe kernels)
- S1 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:584 `add_stages`: plain Triton gets `ttir`, `ttgir`, Gluon `ttgir` from `gluon_to_ttgir` (:589); both then `llir`, `amdgcn`, `hsaco` (:590-592)
- S2 triton-lang/triton@c01b677:python/triton/compiler/compiler.py:316 the traced module is stored as `<name>.source`; `CompiledKernel.asm` holds every stage file of the cache group (:426-429)
- S3 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:522 `metadata["shared"] = src.get_int_attr("ttg.shared")`
- S4 triton-lang/triton@c01b677:python/triton/compiler/compiler.py:479 `n_regs`, `n_spills` come from `load_binary` when the kernel is first loaded; on HIP from `HIP_FUNC_ATTRIBUTE_NUM_REGS` and `HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES / 4` (third_party/amd/backend/driver.c:499-504)
- S5 triton-lang/triton@c01b677:python/triton/knobs.py:346 `TRITON_DUMP_DIR`, `TRITON_OVERRIDE_DIR` (:347), `TRITON_CACHE_DIR` (:348), `TRITON_KERNEL_OVERRIDE` (:358), `TRITON_KERNEL_DUMP` (:359), `TRITON_ALWAYS_COMPILE` (:362), `TRITON_DISABLE_LINE_INFO` (:366), `TRITON_FRONT_END_DEBUGGING` (:367), `TRITON_INTERPRET` (:471), `TRITON_DEBUG` (:474), `TRITON_F32_DEFAULT` (:496), `AMDGCN_ENABLE_DUMP` (:522), `TRITON_DUMP_MIR` (:535); default directories under `~/.triton/` (:353-354)
- S6 triton-lang/triton@c01b677:include/triton/Tools/Sys/GetEnv.h:15 the cache-invalidating variables, among them `AMDGCN_ENABLE_DUMP`, `AMDGCN_USE_BUFFER_OPS`, `LLVM_IR_ENABLE_DUMP`, `MLIR_ENABLE_DUMP`, `MLIR_DUMP_PATH`, `MLIR_ENABLE_TIMING`, `TRITON_DISABLE_LINE_INFO`, `TRITON_DUMP_MIR`, `TRITON_F32_DEFAULT`; `TRITON_REPRODUCER_PATH` is cache-neutral (:59-63)
- S7 triton-lang/triton@c01b677:python/triton/compiler/compiler.py:268 a cache hit returns before any stage runs; the dump manager writes stages only inside the compile loop (:341); the dump and override directories are named by `src.hash()` (:257-258), which for `ASTSource` hashes the function's key, the attributes, the signature and the constexprs, not the options or the target (:71-76)
- S8 triton-lang/triton@c01b677:python/src/ir.cc:1884 `MLIR_ENABLE_DUMP` as a bool or a function name enables IR printing before each pass, and after a pass only on failure (`printAfterOnlyOnFailure`, :1914); `TRITON_REPRODUCER_PATH` at :1937, suffixed `.<pipeline tag>.repro.mlir` (:1940-1942); `MLIR_ENABLE_TIMING` at :1974
- S9 triton-lang/triton@c01b677:python/src/llvm.cc:275 `LLVM_IR_ENABLE_DUMP` sets LLVM's `print-after-all` (also :341, :438)
- S10 triton-lang/triton@c01b677:python/triton/runtime/cache.py:319 `get_cache_key` = `triton_key()` (version, hashes of `compiler/`, `backends/`, `language/` and `libtriton`, :284-316), the source hash, the backend, the options hash and the sorted environment; the function's `cache_key` hashes its dependencies plus `str(self.starting_line_number)` and its constexpr globals (python/triton/runtime/jit.py:528-535)
- S11 triton-lang/triton@c01b677:python/triton/runtime/jit.py:781 `run` returns the `CompiledKernel` it launched
- S12 triton-lang/triton@c01b677:python/triton/compiler/code_generator.py:1703 `if not module.verify(): … raise RuntimeError("error encountered during parsing")`
- S13 triton-lang/triton@c01b677:python/triton/compiler/code_generator.py:1384 with `front_end_debugging` the callee's exception is re-raised; otherwise it is wrapped in a `CompilationError` at the call site with no message of its own (:1386)
- S14 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Dialect.cpp:3168 "Wrong opIdx"; "Incompatible parent encoding" at :3178; "mismatching encoding between A and B operands" at :3196 and "mismatching kWidth between A and B operands" at :3199
- S15 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Dialect.cpp:3879 "… warps per CTA, but the context requires …", emitted through "Result has an invalid layout" (lib/Dialect/TritonGPU/IR/Traits.cpp:94)
- S16 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:206 "Layout mismatch in broadcast"; the `assert_trivial` `TypeError` at :246
- S17 triton-lang/triton@c01b677:python/triton/_utils.py:69 "Shape element {i} must be a power of 2"
- S18 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Types.cpp:160 a shared-memory descriptor's layout rank must equal its shape's rank or be one less
- S19 triton-lang/triton@c01b677:python/triton/compiler/code_generator.py:413 "Cannot access global variable {name} from within @jit'ed function"
- S20 triton-lang/triton@c01b677:python/triton/runtime/jit.py:592 `compute_cache_key` builds `(tuple(specialization), str(options))` and looks it up in a dict; `run` calls it on every launch (:749)
- S21 triton-lang/triton@c01b677:python/src/gluon_ir.cc:792 `get_shared_bank_conflicts` converts the shared layout with `toLinearLayout`, which has no case for a padded layout and asserts "unknown layout" (lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp:1379); on an AMD target (:797) it then reads the layout's `vector` input dimension (:803-806)
- S22 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/BufferOpsEmitter.cpp:104 `numRecordsByte = INT_MAX - 1`; a masked lane's byte offset becomes `INT_MAX + 1` (:280-283)
- S23 triton-lang/triton@c01b677:third_party/amd/include/TritonAMDGPUToLLVM/MembarUtility.h:9 the barrier filter drops the barrier between a local load synced by an async wait and an async copy to the same buffer, and is wrong for a single-buffer refill; `load_shared_relaxed` sets that mark (python/triton/experimental/gluon/language/amd/cdna4/async_copy.py:164-168)
- S24 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/async_copy.py:140 `wait_group` docstring: "uncommited async operations will be waited upon even if `num_outstanding` is 0"
- S25 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:376 `__HIP_FTZ = True` (:383): `exp2` flushes denormal inputs and outputs
- S26 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:140 `supports_native_tensor_specialization = False`; `is_within_2gb` reads `untyped_storage().size()` (:211-226) and `get_tensor_specialization` adds `S` under `use_buffer_ops` (:236-240); the C++ specializer calls back into Python per tensor (python/src/specialize.cc:365-369)
- S27 triton-lang/triton@c01b677:python/triton/knobs.py:517 `AMDGCN_USE_BUFFER_OPS` defaults to True
- S28 triton-lang/triton@c01b677:python/triton/compiler/compiler.py:466 at load, `metadata.shared` above the device's `max_shared_mem` raises `OutOfResources` (message in python/triton/runtime/errors.py:21-22)
- S29 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:560 `make_amdgcn` calls `llvm.translate_to_asm`, the frame where the FOLD=1 compile died
- S30 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:303 `convert_to_buffer_ops` runs in `make_ttgir` only; `gluon_to_ttgir` (:327-348) has no such pass; it converts where `canUseBufferOps` (third_party/amd/lib/TritonAMDGPUTransforms/ConvertToBufferOps.cpp:135) finds a splatted base plus offsets (:142-146), safe if the base has `tt.pointer_range=32` (:165; the `S` attribute, third_party/amd/backend/compiler.py:231-232) or `isByteOffsetSmallerThan2GB` proves the offset (:58, :169)
- S31 triton-lang/triton@c01b677:python/triton/language/semantic.py:934 "Cache modifier {cache_modifier} not supported"
- S43 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:181 `parse_options` keeps only the keys that are `HIPOptions` fields
- S44 triton-lang/triton@c01b677:python/triton/runtime/jit.py:715 at the first compile of a launch, a keyword that is neither an option nor a parameter raises `KeyError("Keyword argument %s was specified but unrecognised")`
- S45 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/cdna4/async_copy.py:91 `buffer_load_to_shared`: "size per thread * bits per element must be 128 or 32" for the offsets layout, or lowering to LLVM fails
- S47 triton-lang/triton@c01b677:python/src/ir.cc:1982 a failed pass-manager run throws `PassManager::run failed`; every run enables MLIR's crash reproducer, printed to the console without `TRITON_REPRODUCER_PATH` (:1956) and written to that path with it (:1953), which turns a crash inside a pass into a failed run
- S48 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp:273 "no matching matrix core intrinsic" when no instruction has the requested shape and types
- S49 triton-lang/triton@c01b677:lib/Conversion/TritonGPUToLLVM/ScanOpToLLVM.cpp:474 "TODO: unsupported scan layout"
- S50 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/IR/Dialect.cpp:729 "Fp4ToFpOp/SplitOp requires at least 2 elements per thread in the axis/last dimension"
- S51 triton-lang/triton@c01b677:python/triton/language/semantic.py:201 "Scalar {lhs_scalar} is out of range for type {ret_sca_ty}" (also :204)
- S53 triton-lang/triton@c01b677:python/src/specialize.cc:274 an int equal to 1 is specialized as a constexpr; other ints get `i32` or `i64` (:281) and `D` when a multiple of 16 (:283); a pointer `D` when 16-byte aligned (:363); the dtype names `"float8_e4m3fn": "fp8e4nv"`, `"float8_e4m3fnuz": "fp8e4b8"` (python/triton/_utils.py:87, :89); two Qwen3.5 GDN kernels look an fp8 dtype up in a table at import (a module-level config built from `torch.float8_e4m3fn`, raising "unsupported FP8 dtype" otherwise)
- S54 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:489 `set_all_fn_arg_inreg` (kernel arguments preloaded into SGPRs) is skipped when `TRITON_SWAP_MIR` or `TRITON_DUMP_MIR` is set; the debug-info scope pass runs unless `TRITON_DISABLE_LINE_INFO` (:399); `kpack` is reset to 1 on gfx950 with a warning (:119-123), `matrix_instr_nonkdim` is read only by `make_ttgir`'s matmul pass (:273) and `schedule_hint` (:105) nowhere in the backend; `make_hsaco` assembles (:574) and links (:579), a failed link raising "LLD failed to link hsaco source" (third_party/amd/python/triton_amd.cc:546)
- S55 triton-lang/triton@c01b677:python/triton/runtime/jit.py:486 a function's source starts at its `def` line, from which `CompilationError` counts `at {lineno}:{col_offset}` (python/triton/compiler/errors.py:25); "Global variable {name} has changed since we compiled this kernel" (:766); `@triton.jit` returns an `InterpretedFunction` under `TRITON_INTERPRET` (:984), `gluon.jit` a `GluonJITFunction` regardless (python/triton/experimental/gluon/_runtime.py:106); `device_print`'s line format `pid (<x>, <y>, <z>) idx (<i1>, <i2>, ...)<prefix> (operand <n>) <elem>` (lib/Conversion/TritonGPUToLLVM/PrintOpToLLVM.cpp:98); `device_assert` emits nothing unless `options.debug` (python/triton/language/semantic.py:1811), and a Python `assert` in a jit body becomes `device_assert` (python/triton/compiler/code_generator.py:1353-1356)
- S56 triton-lang/triton@c01b677:python/triton/compiler/code_generator.py:516 a block stops at its own `return`; a constexpr `if` traces only its taken block (:995-996), and a `return` inside it moves tracing into a dead block, so the statements after the `if` are traced (:551-554); the byte-packing helper of DS256 at 2 tokens has `return packed` before its sign-OR lines (§3); a Qwen3-Next GDN kernel keeps its rank-2 and rank-3 delta rules apart because "the unified version traced both ranks and failed on the rank it was not given"
- S58 triton-lang/triton@c01b677:python/triton/language/semantic.py:1418 the dot asserts `input_precision` is in the backend's list, `('ieee', 'bf16x3', 'bf16x6')` (third_party/amd/backend/compiler.py:93), which `TRITON_F32_DEFAULT` sets for Gluon's `mfma` (python/triton/knobs.py:496); "scale factor must be 16 or 32. Got …" at lib/Dialect/Triton/IR/Ops.cpp:391; `report_fatal_error("Dimensions must match, ignoring order, but they don't…")` at lib/Tools/LinearLayout.cpp:91; the `extract_slice` verifier's "Lane and warp dim basis must match…" at third_party/amd/lib/Dialect/TritonAMDGPU/IR/Dialect.cpp:222; `adjustAccForSmallKDim` multiplies each accumulator element by 1 / duplication (third_party/amd/lib/TritonAMDGPUToLLVM/DotOpToLLVM/MFMA.cpp:191, :208-213), and the scaled-MFMA lowering asserts linear-layout scales (:898-901)
- S60 triton-lang/triton@c01b677:python/triton/compiler/code_generator.py:1119 a live-in name keeps its Python type through a loop body, else "Loop carried variable {name} changed type, was {type(loop_val)} but is now {type(live_val)}", `loop_val` the body's value and `live_val` the one before the loop; `_find_carries` checks every live-in that is a Triton value (:482-488), constexprs included (`class constexpr(base_value)`, python/triton/language/core.py:210), for `range` (:1284) and `while` (:1131); `static_range` binds its variable as a `constexpr` and leaves it bound (:1212); a plain assignment turns an int into a tensor (:733-737), a `gl.constexpr`-annotated one keeps a constexpr (:747-749)
- S62 hardware/gfx950/cdna4/ch03_kernel_state.md:195 CDNA4 ISA §3.6.5: "LDS space is allocated to a work-group or wavefront in contiguous blocks of 1280 bytes on 1280-byte alignment"
- S63 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:199 a broadcast operand in `AutoLayout` takes the other operand's layout (`set_auto_layout`, :201–204), only two different concrete layouts raising (:205–206); `gl.arange` and `gl.full`, and so `gl.zeros`, default to `AutoLayout` (:214–215, :233–234; python/triton/experimental/gluon/language/_standard.py:29)
