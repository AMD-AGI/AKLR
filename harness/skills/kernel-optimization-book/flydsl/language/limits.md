---
title: "FlyDSL v0.3.2 limits that shape a fast gfx950 kernel"
kind: language-note
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 for the statements whose Evidence lines end with a check (FlyDSL 0.5.0 on gfx950: final ISA and IR, outputs on the GPU, or kernel time in a CUDA graph with the cache flushed; every check run again on a second GPU); the rest is source-semantics, read from FlyDSL v0.3.2; the Unverified records are single field records"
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
---

# FlyDSL v0.3.2 limits

What FlyDSL v0.3.2 cannot do, or does in a way a kernel author would not guess. Each bullet: the limit, what it
does to the kernel, the workaround, the source. Probe results are compile-only (`COMPILE_ONLY=1 ARCH=gfx950`, CPU
tensors, no GPU: IR, ISA and code-object metadata, no timings) unless their evidence line records a GPU run. A
statement whose evidence line ends with a check was measured on FlyDSL 0.5.0; the others are read from v0.3.2's
source. Error texts are in `compile_errors.md`.

## Open limits

- **An async-LDS kernel that spills writes wrong results.** A kernel carrying an empty `rocdl.asyncmark()` /
  `wait_asyncmark(0)` pair (as the gfx950 async-LDS GEMMs do) that spilled VGPRs to scratch matched torch in one
  workgroup's worth of its outputs only (1 in 4096 at `waves_per_eu` 4, 1 in 2048 at 2), at 1, 11, 61 and 171
  spills; the same VALU-only kernel without the pair was bit-exact at 11 spills *(field, E32)*. On FlyDSL 0.5.0,
  check `.vgpr_spill_count` = 0 in `NN_final_isa.s` for every kernel with an async-LDS pair, and cut live values or
  `waves_per_eu` until it is.
- **`fx.assume` is a stub** ("WIP, unsupported for now", S1). No range or divisibility fact reaches the compiler
  through it. Workaround: state tensor facts on the argument: `flyc.from_dlpack(t, assumed_align=16)`, then
  `.mark_shape_dynamic(dims, divisibility=16)` / `.mark_stride_dynamic(...)` (S2).
- **Two converts are inline asm.** `fx.rocdl.cvt_pk_bf16_f32` (gfx950: f32 pair to packed bf16) and
  `fx.rocdl.cvt_off_f32_i4` emit `llvm.inline_asm` until MLIR grows ROCDL ops for them (TODO, S3; still so in
  FlyDSL 0.5.0). The wrappers are pure (`has_side_effects=False`, S36), so a duplicate call was merged and an
  unused one deleted, but LLVM cannot constant-fold the asm or fuse it with its neighbours: with constant operands
  the asm cost 2 `v_mov_b32` + 1 convert against 1 `v_mov_b32` and no convert for `Vector.to(fx.BFloat16)`, and two
  half-used converts packed into one word cost 2 converts and 7 VALU against 1 convert and 3 *(field, E27)*. For
  f32 → bf16 use `Vector.to(fx.BFloat16)`: LLVM selects `v_cvt_pk_bf16_f32` itself, one per pair of floats (2 for
  f32x4, 4 for f32x8), bitwise equal to the asm; where every call packs a full pair of runtime values, both forms
  give the same ISA (f32x8: 4 converts, 6 VALU) *(field, E27)*.
- **Block reduce: keep `WARP_REDUCTIONS`; the block width decides more.** `fx.coop` block reduce
  `WARP_REDUCTIONS` warp-reduces, writes one slot per warp and has every thread fold all `num_warps` slots
  linearly (15 combines at a 1024-thread block); `RAKING` walks contiguous LDS segments (S4). In FlyDSL 0.5.0 the
  strided rake is implemented as `RAKING_COMMUTATIVE_ONLY`, and only it and `WARP_REDUCTIONS_NONDETERMINISTIC` need a
  commutative op. On a FlyDSL RMSNorm with one row per workgroup (hidden 6144), a 1024-thread block was 2.17× as
  fast as a 256-thread one at 4 and 64 rows (4.59 against 9.92 µs at 4), 1.34× at 1024 rows, and took 1.14× as
  long at 8192 rows (54.2 against 47.5 µs): the crossover lies between 4 and 32 workgroups per CU of 256
  *(field, E28)*. At 1024 threads the linear fold was the fastest fold: folding the slots in one warp took 1.03× as
  long at 4 and 64 rows and was no different at 1024 and 8192; a warp reduce of the slots in every warp (no second
  barrier) took 1.03× as long at 4-1024 rows and was no different at 8192; `RAKING` took 1.04-1.06× as long at
  4-8192 rows, and `RAKING_COMMUTATIVE_ONLY` 1.08-1.10× at 4-1024 rows and 1.22× at 8192 *(field, E28)*. The slot
  reads are LDS broadcasts of one address to every lane, cheaper than the shuffle steps of a warp reduce. Gaps of
  2-6% like these can differ by GPU and are to be timed at the reader's own shape before they are relied on; do not
  hand-write a one-warp slot fold expecting a gain. At 256 threads the one-warp fold was no different at 4-8192 rows
  and the per-warp slot reduce took 1.02-1.06× as long *(field, E28)*.

## By design

- **No fast-math unless asked.** Without a `fastmath` hint there is no ambient setting (S5). `a * b + c` on f32x4
  compiled to 2 `v_pk_mul_f32` + 2 `v_pk_add_f32`; inside `with fx.fastmath("contract"):` it became 2
  `v_pk_fma_f32`. Default `fx.exp2` carried 8 `v_cndmask` + 4 `v_ldexp` around 4 `v_exp_f32`, and
  `fastmath="fast"` left the 4 `v_exp_f32` alone *(field, E1)*. The hint pays only where VALU math sets the time:
  on an elementwise f32x4 kernel over 32 Mi floats, fast `exp2` was no different at 1 `exp2` per element
  (HBM-bound), 1.48× as fast at 8 and 2.44× at 64; `contract` was no different at 1 and 8 mul+add per element and
  1.66× as fast at 64; every arm's output was within 9.1e-5 relative of float64 *(field, E29)*. Workaround:
  `with fx.fastmath("contract")` (or `"fast"`) around hot math, or `flyc.compile[{"fastmath": ...}]` (S5), where
  the math rounds per element loaded, not the bytes, set the kernel's time; a memory-bound kernel gains nothing.
- **Integer `/` returns a float; signed `//` floors.** `Int32 / Int32` converts both sides to f32 and divides;
  signed `//` emits `arith.floordivsi` (S5, S6). Use `//` or shifts for index math, `fx.ceildiv` for ceilings.
- **Raw `torch.Tensor` arguments are layout-dynamic.** Every dim is runtime with divisibility 1, every non-unit
  stride is runtime, the assumed alignment is one element, and a tensor without a unit-stride axis is rejected
  (S7). A 100 × 1000 f32 tensor passed raw was `!fly.memref<f32, global, (?,?):(?{i64},1)>`; through
  `flyc.from_dlpack` it was `(100,1000):(1000,1)`, and after `.mark_shape_dynamic(0, divisibility=4)`
  `(?{div=4},1000):(1000,1)`; a 100 × 500 view with strides (1000, 2) was rejected (`tensor has no axis with
  stride == 1`) *(field, E3)*. Index math on shapes and strides therefore stays runtime; what that costs a kernel
  was not timed. Workaround: `flyc.from_dlpack(t)` (static, one compile per shape), plus
  `.mark_shape_dynamic(dim, divisibility=...)` (S2).
- **`make_buffer_tensor` does not bound the buffer by default.** `max_size=True` writes
  `num_records = 0xFFFFFFFF` (S8), so hardware does not drop an access past the tensor end. Pass
  `max_size=False` (size from the layout) or `num_records_bytes=` when the descriptor is the mask.
- **Static block dims, or the kernel is compiled for at most 256 lanes.** Static `block=` dims at launch become
  `known_block_size` (S9). The probe kernel launched with `block=(128,1,1)` got
  `"amdgpu-flat-work-group-size"="128,128"` and `rocdl.reqd_work_group_size`; launched with a runtime `fx.Int32`
  block it got `"1,256"` and no `rocdl.reqd_work_group_size` *(field, E4)*. FlyDSL does not check a runtime block
  above 256 lanes: at 320, 512 and 1024 lanes HIP rejected the launch, FlyDSL only printed a
  `hipModuleLaunchKernel(…) failed with hipErrorLaunchFailure` line on stderr and returned, nothing was written,
  `torch.cuda.synchronize()` returned, and the next torch op raised `unspecified launch failure` (the op after it
  ran) *(field, E23)*. Under CUDA-graph capture a runtime 512-lane launch was left out of the graph (0 nodes, 1 at
  256 lanes), replay wrote nothing and nothing raised; the stderr line is still printed at capture, so grep the
  capture's stderr for it *(field, E26)*. A static 512 block and `known_block_size=[512, 1, 1]` wrote all 512
  slots, eager and in a graph *(field, E23, E26)*. Workaround: static block dims, or
  `@flyc.kernel(known_block_size=[x, y, z])` (S9).
- **One `SharedAllocator` per kernel; one LDS symbol per struct leaf.** A second allocator raises (`Only one
  SharedAllocator is allowed per kernel`, S9). In `static=True` mode fields do not overlap; a `@fx.union` is one
  allocation sized to its widest variant (S10). LLVM does not overlap separate allocations whose lifetimes are
  disjoint: a 16 KiB phase-A buffer and a 32 KiB phase-B buffer with a barrier between them took 49152 B of LDS as
  two allocations and 32768 B as two fields of one `@fx.union`, output correct in both *(field, E30)*. Declare
  buffers of phases separated by a barrier (A/B stages, then a C-shuffle buffer) as a union where LDS limits the
  workgroups per CU (160 KiB per CU on gfx950: estimated 3 workgroups at 48 KiB, 5 at 32 KiB), and read
  `.group_segment_fixed_size` from the ISA.
- **`waves_per_eu` can split the register file between arch VGPRs and AGPRs.** At `rocdl.waves_per_eu` W a lane
  gets 512 / W registers. Where LLVM cannot rule out AGPR use, that budget is split in half: an empty
  `rocdl.asyncmark()` / `wait_asyncmark(0)` pair at entry (as in the gfx950 async-LDS GEMMs) was enough, and a
  VALU-only kernel then got `.amdhsa_accum_offset` 256 / W (128 at W 2, 64 at 4, 32 at 8) with the live values
  beyond it in AGPRs; the same kernel without the pair got no AGPRs *(field, E31)*. The split happened even where
  the arch half held every value (81 registers needed at W 4: 64 arch + 28 AGPRs) and cost time at every place
  timed: the split kernel took 1.39× as long as with `"llvm.passthrough": [["amdgpu-agpr-alloc", "0"]]` at W 4 with
  116 registers needed, 1.36× at W 4 with 81, 1.34× at W 2 with 200 and 1.12× at W 8 *(field, E31)*. Where demand
  passed the arch half it spilled (171 spills against 11 with `amdgpu-agpr-alloc` 0 at W 4; 61 against 0 at W 2),
  and such a kernel writes wrong results (first bullet of Open limits). Put `amdgpu-agpr-alloc` 0 beside
  `waves_per_eu` whenever the accumulators need no AGPRs, and read `.amdhsa_accum_offset`, `.agpr_count` and
  `.vgpr_spill_count` from the ISA after every `waves_per_eu` change. An MFMA kernel whose accumulators live in
  AGPRs was not timed (Unverified records).
- **Compile hints stick to the jit object.** `flyc.compile[hints](f, ...)` merges `hints` into
  `f.compile_hints` (S11); a later plain `f(...)` that recompiled still carried `"amdgpu-waves-per-eu"="2"`, and a
  fresh jit object's plain compile carried none *(field, E5)*. Give each hint set its own `@flyc.jit` object when
  comparing hints.

## Unclassified

- **A bare `passthrough` attribute is dropped silently.** `value_attrs` go onto the `gpu.func` unchanged (S9); a
  `passthrough` key is last seen in the stage before the `gpu.module` pipeline that runs `convert-gpu-to-rocdl` and
  reaches no LLVM function attribute, while `llvm.passthrough` reaches them *(field, E6)*. FlyDSL's own
  flash-attention kernel passes its DAZ entries as `passthrough` (S12), and so do aiter's FlyDSL fp8
  flash-attention kernel (DAZ), its fp8 MoE stage-2 GEMM (the `-packed-fp32-ops` target feature) and its HSTU
  attention kernels: none of those attributes reaches LLVM. Write
  `value_attrs={"llvm.passthrough": [[key, value], ...]}` and read the line back from `NN_llvm_ir.ll`.
- **An attribute set on `ctx.gpu_module_body` before `.launch()` is lost**: the `gpu.func` is emitted inside `.launch()`
  (S30), so the walk finds no `gpu.func` and the LLVM IR has no `"amdgpu-waves-per-eu"` *(field, E16)*, as in
  aiter's MoE and small-M `waves_per_eu` (S31). Use `value_attrs=` or `compile_hints`, or walk after `.launch()`.
- **To cap registers use `waves_per_eu`; the `amdgpu-num-vgpr` attribute N caps at 2N.** FlyDSL 0.5.0 rejects the
  `maxnreg` hint with a `ValueError` that points to `waves_per_eu`; in 0.3.2 the hint only becomes
  `--amdgpu-num-vgpr=N` in `gpu-module-to-binary opts` (S13). `waves_per_eu` W, set as `rocdl.waves_per_eu` on the
  kernel (S13), capped arch VGPRs at exactly 512 / W: W 8 gave 64, W 4 gave 128, with spills above that.
  `llvm.passthrough` `["amdgpu-num-vgpr", "N"]` capped them at 2N on gfx950: on a 75-VGPR VALU kernel 32 gave 64
  VGPRs and 29 spills, 36 gave 72 and 0; on a 164-VGPR one 48 gave 96 and 89 spills, 64 gave 128 and 29, 96 left
  164 *(field, E33)*. Read `.vgpr_count` and `.vgpr_spill_count` in `NN_final_isa.s` after setting either.
- **`FLYDSL_COMPILE_OPT_LEVEL` does not change code.** Documented as "Optimization level (0–3)" (S14), it is
  read only into the cache key (S11, S15) while `rocdl-attach-target` gets `O=2` (S13). Levels 0 and 3 gave
  byte-identical LLVM IR and ISA on a VALU kernel and an `exp2` kernel *(field, E8)*.
- **`FLYDSL_DEBUG_DUMP_ASM=1` alone writes the final ISA on FlyDSL 0.5.0.** Documented as "Dump final AMD ISA
  assembly" (S14), it wrote one file, `<kernel>/22_final_isa.s`, under `FLYDSL_DUMP_DIR`, without
  `FLYDSL_DUMP_IR` *(field, E9)*. In 0.3.2 it is read only to raise under `FLYDSL_COMPILE_LLVM_DIR` (S11); there,
  use `FLYDSL_DUMP_IR=1` and read `NN_final_isa.s`.
- **`range(..., init=)` stays a runtime loop with Python-int bounds.** FlyDSL's `docs/kernel_tuning_guide.md` says
  constant Python-int bounds make the rewriter unroll the loop and drop `init=` (S23); any `range` with `init=` is
  rewritten to `scf_range` (S24), which converts the bounds to `index` constants and emits an `scf.for` carrying the
  `init` values (S25). `range_constexpr` is the form that unrolls.
- **`fx.Index` is not deprecated.** `docs/kernel_authoring_guide.md` calls it deprecated (S26);
  `docs/api_stability.md` names `fx.Index(x)` as the replacement for the deprecated `fx.index_cast` (S27), and only
  `index_cast` is marked deprecated in the source (S28). `fx.Index` is an unsigned 64-bit integer (S29): use
  `fx.Int64` for an offset that can be negative.
- **A 16-byte LDS load the compiler cannot prove aligned is split by its declared alignment.** At `tid·16` plus a
  runtime byte offset, a 16-byte load through `fx.ptr_load` (pointer type declared 4-, 8- or 16-byte aligned) or
  through `llvm.load` `alignment` (the lowering of `vector.LoadOp`'s) gave two `ds_read2_b32` at 4, one
  `ds_read2_b64` at 8 and one `ds_read_b128` at 16; at `tid·16` alone every alignment gave `ds_read_b128`
  *(field, E19)*. `Vector.load` passes no alignment to `vector.LoadOp` (`Vector.store` takes one, S35), so a load of
  4-byte elements carries 4. Where the split happens it is expensive: on an LDS-read-bound probe (64 16-byte reads
  per thread) alignment 4 took 4.60× as long as 16 at a 16-byte lane stride and 6.12× at 32 bytes with 2048
  workgroups (8 per CU of 256), and 1.39× and 2.37× with 256 workgroups (1 per CU) *(field, E20)*. Where the address
  is provably aligned nothing changes: aiter's FlyDSL fused-MoE stage-1 kernels (fp8 activations × MXFP4 weights,
  top-16, model dim 3584, 9397 tokens; 896 experts with inter 384, and 112 local experts with inter 3072) already
  compile their reads to `ds_read_b128` (460 and 1280 against 4 and 8 `ds_read2_b32`), and `alignment=16` on their
  C-shuffle loads gave byte-identical ISA and no difference in time (924.8 against 924.7 µs at 896 experts)
  *(field, E21)*. Count `ds_read2_b32` next to `ds_read_b128` in `NN_final_isa.s` first; where split reads appear,
  build `vector.LoadOp(..., alignment=16)` yourself, or `fx.ptr_load` through a pointer type declared 16-byte
  aligned.
- **LDS overflow does not fail the compile.** `SharedAllocator` has no capacity check (S16; the legacy
  `SmemAllocator` has one, S17). A static allocation of 196608 B on gfx950 printed `error: <unknown>:0:0: local
  memory (196608) exceeds limit (163840) …` once, exited 0, cached a code object with `group_segment_fixed_size`
  196608, and the next compile-only run hit that cache without a message *(field, E10)*. On the GPU every launch of
  such a code object (180224 and 196608 B, fresh or cached) only printed a `hipModuleLaunchKernel(…) failed with
  hipErrorIllegalState` line, raised nothing, even at `torch.cuda.synchronize()`, and left the output unwritten;
  the process's next torch kernel launch then raised `AcceleratorError` (`the operation cannot be performed in the
  present state`), far from the cause. 163840 B ran *(field, E25)*. Check `.group_segment_fixed_size` ≤ 163840 in
  the ISA dump.
- **Arch-dispatched helpers read the host, not `ARCH`.** The compile target takes `ARCH` first (S13), but
  `fx.rocdl.s_waitcnt`, `fx.rocdl.WMMA` and the buffer-descriptor flags call `get_rocm_arch()`:
  `FLYDSL_GPU_ARCH`, `HSA_OVERRIDE_GFX_VERSION`, `rocm_agent_enumerator`, else a built-in default that is not
  gfx950 (S8, S18). With `ARCH=gfx950` and no GPU visible it returned that default, which gave the same
  `s_waitcnt vmcnt(0) lgkmcnt(0)`; with `ARCH` set to an RDNA4 target on an MI355X it returned `gfx950`, and
  `fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)` compiled to `s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(7)`, a CDNA bitfield
  on an RDNA4 target that does not wait for LDS; `FLYDSL_GPU_ARCH` set to the same target fixed it *(field, E11)*. Set
  `FLYDSL_GPU_ARCH` equal to `ARCH` whenever compiling for a GPU other than the local one.
- **Raw buffer wrappers drop a non-literal `aux`.** `fx.rocdl.raw_ptr_buffer_load`, `raw_ptr_buffer_load_lds`
  and `raw_ptr_buffer_atomic_fadd` / `_fmax` replace an `aux` that is neither a Python `int` nor an
  `ir.Attribute` with `None` (S19): cache-policy bits passed as `fx.Int32` vanish without an error.
- **Native fast math covers f32 `exp2`, `sqrt` and `rsqrt`.** `convert-rocdl-fastmath-ops` maps `afn` `math.exp2`
  to `rocdl.exp2` and nothing else, and other `afn` math goes to device-library code (S20, S21) unless LLVM lowers
  it natively itself. On 4 f32 lanes (FlyDSL 0.5.0; a bare copy kernel is 12 instructions) `fastmath="fast"` gave a
  bare `v_exp_f32`, `v_sqrt_f32` or `v_rsq_f32` per lane (12 instructions, against 35, 78 and 123 without it);
  `exp` went from 71 to 37 instructions and kept 8 `v_cndmask`; `log2` (34) and `sin` (551) did not change
  *(field, E2)*. Workaround: `fx.exp2(x * LOG2E, fastmath="fast")` where its precision suffices; for any other
  function, count instructions in `NN_final_isa.s` with and without the hint.
- **`denormal-fp-math-f32` reaches the IR, not the mode register.** Under `llvm.passthrough` the attribute is in
  the LLVM IR, yet the code object kept `FLOAT_DENORM_MODE_32 = 3` (denormals kept), and on the GPU 2 × 1e-39
  stayed a nonzero denormal in 256 of 256 lanes, with the attribute as without it *(field, E12)*: kernel-wide FP32
  flush-to-zero is not set this way. Flush in the kernel, and test it with a denormal input on the GPU.
- **Two adjacent `fx.barrier()` become one.** `fx.barrier` emits `gpu.barrier` (S33), and the pipeline's first
  `canonicalize` (S34) erases a barrier that directly follows another. Barriers inside a branch that all lanes of a
  wave take the same way (wave roles) are right only while every wave executes the same number of `s_barrier`: one
  arm with `barrier; barrier` and the other with `barrier; ds_write; barrier` went from 4 `gpu.barrier` to 3 at the
  first `canonicalize` and 3 `s_barrier` in the ISA, and a wave read stale LDS in 136-149 of 200 launches per run,
  so a short correctness run can pass by chance; with an empty side-effecting `llvm.inline_asm` between the first
  arm's two barriers, 4 / 4 / 4 and 0 of 200 *(field, E18)*. Put such an asm between the two, and count `s_barrier`
  per arm in the ISA.
- **Signed `%` truncates while `//` floors** (S6): when `a` and `b` differ in sign and `b` does not divide `a`,
  `(a // b) * b + a % b != a`. Keep index math non-negative, or use unsigned types.
- **Autotune's online cache ignores the kernel source.** `~/.flydsl/autotune/<function name>.json` is keyed on
  key-argument shapes, dtypes, strides, env, toolchain, device and hints (S22), not on the kernel's source or its
  `Config` list. Delete the file or set `FLYDSL_AUTOTUNE_CACHE_DIR` after editing either.

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- At `rocdl.waves_per_eu` 4, a 128×128 bf16 tile GEMM with 4 waves that needed 128 arch VGPRs got 64 arch VGPRs
  and 64 AGPRs and spilled 96 VGPRs (164 B of scratch); with `amdgpu-agpr-alloc` 0 beside it, 128 arch VGPRs and no
  spill *(field, E15)*. An MFMA kernel without an async-LDS pair got no AGPRs at `waves_per_eu` 4 *(field, E24)*.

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
- S31 aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py:3311 stage 1 sets `rocdl.waves_per_eu` on the module's gpu.funcs before `launcher.launch` (:3312); stage 2 :5628; the small-M HGEMM before its kernel call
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
