---
title: "FlyDSL's own skills at v0.3.2: links, and what differs on gfx950 or what this book adds"
kind: language-note
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 on FlyDSL 0.5.0 and HIP LDS microbenchmarks, each check run again on a second GPU; unmarked bullets are source-semantics (FlyDSL v0.3.2 source, the ISA guide)"
sources:
  - ROCm/FlyDSL@dd8373349:.claude/skills/gemm-optimization/SKILL.md
  - ROCm/FlyDSL@dd8373349:.claude/skills/lds-optimization/SKILL.md
  - ROCm/FlyDSL@dd8373349:.claude/skills/prefetch-data-load/SKILL.md
  - ROCm/FlyDSL@dd8373349:.claude/skills/flydsl-kernel-authoring/SKILL.md
  - ROCm/FlyDSL@dd8373349:.claude/skills/kernel-code-cleanup/SKILL.md
  - ROCm/FlyDSL@dd8373349:python/flydsl
  - ROCm/FlyDSL@dd8373349:kernels/gemm/preshuffle_gemm.py
  - cases/a8w8_n4096_k_sweep.md
  - cases/fused_moe_shuffled_16x16.md
---

# FlyDSL's own skills

FlyDSL ships its own agent skills; this book links them at `v0.3.2` and does not copy them. Each section gives the
link, what to read it for, and where it is wrong or incomplete on gfx950, or what this book adds. A `§` names the
skill's own section. The three loop forms (`range_constexpr`, `range`, `range(..., init=)`) are in
`debug-flydsl-kernel.md` § The three loop forms; the cache key in
[debug-flydsl-kernel.md](debug-flydsl-kernel.md#what-the-cache-key-sees).

## gemm-optimization

FlyDSL's guide: <https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/gemm-optimization/SKILL.md>. Read it for how FlyDSL's production preshuffle GEMM is built: tiling, the LDS ping-pong, the XOR swizzle, prefetch, `hot_loop_scheduler`, epilogues, main-loop instruction counts and the register budget. On gfx950 with FlyDSL v0.3.2:

- **Whole guide**: other loop designs, split-K, store classes and rulers: `../gemm/INDEX.md`.
- **§2–§7 (the code excerpts)** show the structure, not the current source: helpers are in `kernels/common/mma/mfma_preshuffle_pipeline.py` and `mfma_epilogues.py`; the A0 prefetch (§4.3) is the `preload=(dsrd_preload, dvmem_preload)` argument; §5.5's spreading is inline in `hot_loop_scheduler` (`kernels/gemm/preshuffle_gemm.py:454-460`); the CShuffle epilogue (§7.2) is in `kernels/gemm/gemm_a16w16_gfx950.py`.
- **§4.1 / §11 Async Copy**: `use_async_copy=True` requires gfx950 (`ValueError` elsewhere, `kernels/gemm/preshuffle_gemm.py:154-157`).
- **§6.2 MFMA Instruction Selection**: on gfx950 BF16 and FP16 use K=32 (`mfma_f32_16x16x32_bf16`, `_f16`; `preshuffle_gemm.py:160, 732-733`); the K=16 rows are other archs.
- **§7.2 CShuffle Epilogue**: race it against the direct store on narrower tiles too (`../gemm/epilogue.md`).
- **§8.3 Memory-Bound vs Compute-Bound**: do not use "M ≤ 512 → memory-bound" or the datasheet ridge (`../gemm/mainloop.md` §9). On aiter's tuned bf16 GEMM, time is nearly flat in M only up to M = 128 at N = K = 8192 (t(256)/t(128) = 1.40), and grows from M = 64 at N = 1024, K = 7168 *(field, E5)*; flat in M is not HBM-saturated (2.0–4.3 TB/s there) *(field, E5)*. Decide at your shape by timing t(M) against t(M/2): near 1 the weight read sets the time, near 2 compute.
- **§10.2 Occupancy Impact**: each VGPR file holds at most 256 (ISA ch03 §3.6.4): arch_vgpr past 256 spills whatever the AGPRs.

## lds-optimization

FlyDSL's guide: <https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/lds-optimization/SKILL.md>. Read it for diagnosing LDS stalls from an ATT trace and its three fixes: XOR swizzle, padding, more write-to-read distance. On gfx950 with FlyDSL v0.3.2:

- **Whole guide** (added): price a bank conflict at the occupancy the kernel runs at, not from a one-wave chain of dependent reads: an N-way `ds_read_b32` conflict cost about 0.75–0.8 × N at 16 waves per CU (2-way 1.65x, 32-way 24.8x) against 1.03x and 1.70x in a chain *(field, E2)* (HIP LDS microbenchmark).
- **§LDS Architecture on CDNA4 › Impact on Bank Conflict Analysis** (and **§Method 1 › The Problem**): a 128-byte stride is a full 32-way conflict on gfx950, not "partial": a `ds_read_b32` runs as two phases of 32 lanes over 32 banks *(field, E2)* (`../gemm/datapath.md` §3).
- **§LDS Instruction Model**: one wave's LDS operations complete in issue order (ISA ch04 §4.4): a `ds_read` after the same wave's `ds_write` needs no wait. Reading another wave's write needs the writer's `s_waitcnt lgkmcnt(0)`, then an `s_barrier`.
- **§Diagnosing › Step 2** (Type A and B): a wait spike after `ds_write` can be a bank conflict, which more distance does not help: check the `ds_*` rows first (`kernels/flydsl_authoring_method.md` § Diagnose LDS from the trace, not from intuition). The two offsets of one `ds_read2_b32` / `ds_read2_b64` did not conflict with each other *(field, E4)*: look for the conflict across lanes.
- **§Method 2: Padding › Padding Amount**: compute each lane's bank, `floor((r · row_stride_bytes + col_bytes) / 4) mod 32`, for lanes 0–31 and 32–63 separately. A whole-dword stride s is gcd(s, 32)-way, so an odd dword stride is conflict-free *(field, E2)*. For 2-byte elements one row per lane, pad **+2 elements**: +1 puts lanes 2k and 2k+1 on one bank (1.65x at 16 waves per CU), so the guide's "pad 1 → 1-way" row for HEAD_SIZE = 128 does not hold *(field, E2)*. Wider reads follow the same rule in units of the read width (a row stride odd in 8- or 16-byte units is conflict-free; 256-B rows took 13.5–18.0x at 16 waves per CU *(field, E6)*), and the pad must keep the vector read aligned (+4 fp16 for `b64`, +8 for `b128`). `b128` moves 2.2x the bytes per unit time of `b32` *(field, E6)*. MFMA fragment reads (several lanes per row) are unmeasured: compute each lane's bank, time pad and swizzle.
- **§Swizzle vs Padding Trade-offs**: the XOR is per-lane VALU, not SALU (+1 VALU per address recomputed, `v_bitop3_b32` in a HIP build *(field, E6)*); a loop-invariant row moves it into the prologue. Against pad +8 on 256-B rows it was 3.0% slower at 16 waves per CU *(field, E6)*, a small gap to time in your kernel. Swizzle when LDS headroom is tight; pad when space exists and the pad gives an odd stride in read-width units (no instruction).

## prefetch-data-load

FlyDSL's guide: https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/prefetch-data-load/SKILL.md. Read it for
the shape of a software-prefetched loop, its PA decode example, and hoisting loads into barrier waits. On gfx950 with FlyDSL v0.3.2:

- **Whole guide** (added): read the loop's ISA before writing a register prefetch. FlyDSL 0.5.0 lets LLVM unroll a
  runtime-trip `range(..., init=)` loop 8x by default, which puts 8 loads in flight (`vmcnt(7)` … `vmcnt(0)`)
  *(field, E3)*; that unroll, not an `init=` register prefetch, is what made a load-only loop fast at low occupancy
  *(field, E10)*. `unroll=1` removes it.
- **§Three Critical Pitfalls, pitfall 1** (and §Do "Use `range(..., init=...)`"): `range(..., init=...)` is one
  `scf.for` carrying only yielded values, with Python-int, `fx.Index`, `fx.Int32` or `fx.Int64` bounds *(field, E7)*; a
  plain `range` also carries every reassigned name *(field, E7)*. Only `range_constexpr` unrolls at trace time; LLVM may
  still unroll an `scf.for` with constant bounds *(field, E14)*: pass a runtime bound or `unroll=1` to keep it rolled.
- **§Do, "Unwrap all init values to raw ir.Value"**: pass FlyDSL values to `init=` directly.
- **§Don't** (added): a prefetch whose `init` and yielded values are bare `fx.ptr_load` results compiled to a minimal FlyDSL 0.5.0
  loop whose load came after the add *(field, E8)*. If the loop's load sits before its use with a `vmcnt(0)` in between, the
  prefetch is gone.
- **§Register Budget**: occupancy is `512 / (arch_vgpr_alloc + accum_vgpr_alloc)`, not 256/max (ISA ch03 §3.6.4; tiers
  in `../gemm/mainloop.md` §7). On a latency-bound load loop the time stepped where 512/alloc puts the tiers: 127 → 165
  VGPRs 1.17x, 165 → 169 1.26x, 245 → 264 1.59x *(field, E11)*. So the 3-wave tier is a total ≤ 168, not ≤ 170, and a
  prefetch buffer that pushes the total past 168 or 256 costs a wave per SIMD.
- **§Register Budget, the WARNING**: do not cap registers to make room. `maxnreg` does not cap in v0.3.2
  (`language/limits.md`) and FlyDSL 0.5.0 rejects `Config(maxnreg=…)` *(field, E9)*; an `amdgpu-num-vgpr` of N limits
  a gfx950 kernel to 2N VGPRs, does nothing at or above half the kernel's count and spills below it *(field, E9)*.
  Shorten live ranges or set `waves_per_eu`, and read `.vgpr_spill_count`.
- **§What Prefetch Can and Cannot Do**: an `init=` register prefetch did not buy overlap on FlyDSL 0.5.0: issuing the
  next round's load before the add moved the `vmcnt(0)` to before the back edge *(field, E3)*, and timed it was never
  faster than the plain loop *(field, E10)*. If the ISA has a `vmcnt(0)` between the prefetch and the back edge, get
  loads in flight by leaving LLVM's unroll on, or place a wait with `fx.rocdl.s_waitcnt(vmcnt=n)` (`gemm.md` § mainloop
  §8).
- **§When NOT To Use, compute-bound kernels**: compute-bound means adding MFMA work moves the time
  (`../gemm/attribution.md` §1, §9), not MFMA utilization above 90%.
- **§Don't, "Don't prefetch if loop body is already memory-bound"**: decide by occupancy. On a streaming fp32 sum, LLVM's
  8x unroll made the loop 4.91x faster at 1 wave per CU, 2.59x at 4, 1.05x at 16 and no different at 64 *(field, E10)*.
  Issue several independent loads before the first wait, and check the ISA for `vmcnt(N)` with N > 0 before the compute.

## flydsl-kernel-authoring

FlyDSL's skill: https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/flydsl-kernel-authoring/SKILL.md. Read it for the FlyDSL API: layout algebra, copy and MMA atoms, `fx.*` forms, environment variables, troubleshooting. What this book adds for FlyDSL v0.3.2:

- **§3 Current Syntax Quick Reference**: `fx.Index` is not deprecated in v0.3.2 (only `fx.index_cast` is), but it is unsigned: use `fx.Int64` for offsets that can be negative ([limits](language/limits.md)).
- **§3 Runtime Loops with Loop-Carried Values** (pitfall 1 and the example's comment are wrong): `range(..., init=...)` always emits a runtime `scf.for`, whatever the bounds' type (`python/flydsl/compiler/ast_rewriter.py:982-1003`) *(field, E12)*; a plain `range` takes a Python int, `fx.Int32` or `fx.Index` bound, and `fx.Int64` raises `TypeError` *(field, E12, E14)*. Check on another version by counting `scf.for` in `00_origin.mlir` (`FLYDSL_DUMP_IR=1`).
- **§4 Buffer Load/Store**: `make_buffer_tensor` does not bound the tensor by default (`num_records = 0xFFFFFFFF`): a load past its end read the following memory and a store there landed *(field, E13)*. Pass `max_size=False` or `num_records_bytes=` when such an access must be dropped *(field, E13)* (static 1-D layout, single-dword accesses) ([limits](language/limits.md)).
- **§9 Key Environment Variables**: `FLYDSL_COMPILE_OPT_LEVEL` is read only into the cache key; v0.3.2 compiles at `O=2` whatever its value ([limits](language/limits.md)).
- **§9 Disk Cache Invalidation, §10 Common Issues item 3**: the cache key does not see a `dict`, `list` or object captured by closure, a helper in another directory read as a module global, or an environment variable your code reads ([full list](debug-flydsl-kernel.md#what-the-cache-key-sees)): after changing one, rerun in a new process with `FLYDSL_RUNTIME_ENABLE_CACHE=0` or a cleared `~/.flydsl/cache/`.
- **§9 Autotune Module**: `waves_per_eu` takes effect (v0.3.0 and later); `maxnreg` does not ([version notes](language/version_notes.md)).
- **§10 Common Issues item 4 (LDS overflow)**: `SharedAllocator` does not check the limit: an allocation past it prints `local memory (…) exceeds limit`, the compile still returns and caches the code object. Check `.group_segment_fixed_size` in the ISA dump ([limits](language/limits.md)).

## kernel-code-cleanup

FlyDSL's skill: https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/kernel-code-cleanup/SKILL.md. Read it when migrating a kernel off legacy constructs (`ArithValue`, `buffer_ops`, raw dialects, `SmemAllocator`) onto `fx.*`, and trimming dead code. What this book adds for FlyDSL v0.3.2:

- **§3 Raw upstream dialects → `fx.*`, `scf`** (replaces "Runtime bounds must be typed (`fx.Int64`) or the rewriter unrolls and drops `init=`"): `range(..., init=)` never drops `init=`, with Python-int, runtime `fx.Int32` or constant `fx.Int64` bounds *(field, E14)*; a plain `range` raises `TypeError: for-loop <start|stop|step> must be i32, got i64` on any `fx.Int64` bound *(field, E14)*. To keep a loop rolled in the ISA, pass a runtime `fx.Int32` bound or `unroll=1` and count `s_cbranch` *(field, E14)*.

## Unverified records

Recorded once on kernels not in this repository; measure before acting.

- gemm-optimization **§3.2 XOR Swizzle Formula** (and §9.2's "SALU (address, swizzle)" row): the XOR is per-lane VALU, about 2 VALU per LDS address recomputed on every access *(field, E1)*; a loop-invariant row is hoisted into the prologue (`../gemm/datapath.md` §2).
- gemm-optimization **§8.4 Bottleneck Identification from ATT Traces**: low MFMA utilization means memory-bound only once a bytes/time probe confirms it (`../gemm/attribution.md` §9).

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=1, VALU counted in the final ISA, the two builds of a pair differing only in the swizzle] XOR recomputed every iteration over 10 LDS accesses: +18 VALU written by hand, +22 composed into the layout, no extra SALU; row loop-invariant (the same kernel, and `preshuffle_gemm`'s own swizzle against mask 0 at four bf16 and fp8 tiles): 0 in the main loop, +6 to +29 VALU in the kernel, up to 18 more VGPRs (FlyDSL LDS probe kernel and `preshuffle_gemm`)
- E2 [2026-11, gfx950 (MI355X), HIP (hipcc -O3), N=3, kernel time in a CUDA graph of an LDS microbenchmark (inline-asm `ds_read_*` at per-lane offsets): one wave reading a chain of dependent reads, and 1024 workgroups of 256 threads (16 waves per CU) issuing 8 independent reads per wait, each arm against consecutive lanes of the same instruction, run again on a second GPU] `ds_read_b32` time over lane stride 1 dword, chain / 16 waves per CU: stride 2 dwords 1.034 / 1.65, 16 dwords 1.346 / 12.42, 32 dwords 1.702 / 24.80, 64 dwords 1.702 / 24.79, 33 dwords 1.000 / 1.002; lanes at dword 2·(l mod 32) + l/32 1.034 / 1.65; at dword (l mod 32) + 64·(l/32) 1.000 / 0.999; `ds_read_u16`, lane r reading row r of 2-byte rows, over one dword per lane: 64+1 and 128+1 elements 1.034 / 1.65, 64+2 and 128+2 elements 1.000 / 1.001; the same arm twice 1.000 / 1.001 (HIP LDS microbenchmark) check: checks/flydsl__guides__01_lds_optimization/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, wait counts read in the final ISA of each build, outputs checked against torch, run again on a second GPU] runtime-trip `range(..., init=)` loop, one load and one add per round: `buffer_load_dword` and `buffer_load_dwordx4`, unrolling off: plain loop `vmcnt(0)` before the add and no wait before the back edge, next round's load issued before the add no wait before the add and `vmcnt(0)` before the back edge; LLVM's default unroll: plain loop `vmcnt(7)` before the first add, prefetched `vmcnt(0)`; `global_load_dword` and `_dwordx4` through `fx.ptr_load`, unrolling off: plain and one round ahead `vmcnt(0)` before the add and no wait before the back edge, two rounds ahead no wait before the add and `vmcnt(0)` before the back edge (minimal FlyDSL loops, no MFMA or LDS) check: checks/flydsl__guides__02_prefetch_data_load/check_1.py
- E4 [2026-11, gfx950 (MI355X), HIP (hipcc -O3), N=3, kernel time in a CUDA graph of an LDS microbenchmark, one-wave chain and 16 waves per CU as in E2, run again on a second GPU] `ds_read2_b32` with lanes on consecutive dwords, `offset1` 64 and 128 over `offset1` 1: 1.000 / 1.000 and 1.000 / 1.000 (chain / 16 waves per CU); `ds_read2_b64` with an 8-B lane stride, `offset1` 32 (64 dwords) over 1: 1.000 / 1.000 (HIP LDS microbenchmark) check: checks/flydsl__guides__01_lds_optimization/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph with the cache flushed before each call, the M of one shape timed in paired rounds, run again on a second GPU] time of M over M/2, pooled over the GPUs' runs: N = K = 8192, M 64 → 128 1.056, → 256 1.404, → 512 1.661, → 1024 1.477, → 2048 1.223 (39.41, 41.61, 58.33, 96.82, 143.0, 174.0 µs on the first GPU); N = K = 16384, M 128 → 256 1.309, → 512 1.397, → 1024 1.470 (127.9, 168.3, 236.6, 343.6 µs); N = 1024, K = 7168, M 64 → 128 1.263, → 256 1.247, → 512 1.611, → 1024 1.422, → 2048 1.418 (7.748, 9.772, 12.18, 19.59, 27.82, 39.49 µs); achieved 3.46 and 3.33 TB/s at N = K = 8192, M 64 and 128, 4.26 TB/s at N = K = 16384, M 128, 2.03 TB/s at N = 1024, K = 7168, M 64; 1.58 PFLOP/s at N = K = 8192, M 2048 and 1.60 at N = K = 16384, M 1024; the same call twice 0.999–1.000 (aiter's tuned bf16 GEMM, the shapes above) check: checks/flydsl__guides__00_gemm_optimization/check_1.py
- E6 [2026-11, gfx950 (MI355X), HIP (hipcc -O3), N=3, kernel time in a CUDA graph of an LDS microbenchmark, one-wave chain and 16 waves per CU as in E2, VALU per address counted in the ISA, run again on a second GPU] time over contiguous lanes (8 B for `b64`, 16 B for `b128`), chain / 16 waves per CU: `ds_read_b64` lane stride 256 B 1.672 / 18.00, 264 B 1.000 / 1.001; `ds_read_b128` 256 B 1.604 / 13.52, 48 B 1.000 / 1.000, 272 B 1.000 / 1.000; conflict-free kernel time per wave-wide read at 16 waves per CU 17.4 ns (`b32`), 23.9 ns (`b64`), 31.9 ns (`b128`); `ds_read_b128` column read of 16-B chunks down the rows, over 272-B rows (pad +8 fp16): 256-B rows with the XOR swizzle `row·256 + ((c ^ (row & 15)) << 4)` recomputed per read 0.999 / 1.030, unswizzled 256-B rows 1.501 / 13.42; the swizzle +1 VALU per address over the pad (HIP LDS microbenchmark) check: checks/flydsl__guides__01_lds_optimization/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, `scf.for` counted in the first IR dump of each build, outputs checked against torch, run again on a second GPU] `range(..., init=)` with Python-int, `fx.Index`, runtime `fx.Int32` and `fx.Int64` bounds: one `scf.for` with `iter_args` each, sum 105 over 15 rounds; plain `range` with a runtime `fx.Int32` bound: one `scf.for` carrying the rebound accumulator, sum 105 (minimal FlyDSL loop) check: checks/flydsl__guides__02_prefetch_data_load/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the final ISA of each build, outputs checked against torch, run again on a second GPU] `fx.ptr_load` prefetch one round ahead with `init` and yield bare loads, and the same with the prologue load through `.select`, `global_load_dword` and `global_load_dwordx4`, unrolling off: in all four builds the loop's load is issued after the add and writes the carried register, `vmcnt(0)` before the add (minimal FlyDSL loop) check: checks/flydsl__guides__02_prefetch_data_load/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, `.vgpr_count` and `.vgpr_spill_count` in the ISA metadata, outputs checked against torch, run again on a second GPU] `autotune.Config(maxnreg=32)` raises `TypeError`; `amdgpu-num-vgpr` N on a kernel holding 24 dwordx4 live (124 VGPRs, 0 spills without it): N 96 and 64 124 VGPRs and 0 spills, N 48 96 and 17, N 32 64 and 56; on a kernel holding 48 dwordx4 live (204 VGPRs): N 128 204 and 0, N 96 192 and 17; outputs equal torch in every build (minimal FlyDSL kernels) check: checks/flydsl__guides__02_prefetch_data_load/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph with the cache flushed before each call, paired rounds, run again on a second GPU] streaming fp32 sum over 256 MiB, one dwordx4 per lane per round, ratios pooled over the GPUs' runs at 256 workgroups × 64 threads (1 wave per CU), 256 × 256 (4), 1024 × 256 (16), 4096 × 256 (64 over the grid): plain loop with `unroll=1` over LLVM-unrolled 4.911, 2.589, 1.051, 0.983; plain over the `buffer_load` prefetch one round ahead, unrolling off 0.979, 0.979, 0.992, 1.004, LLVM-unrolled 0.948, 0.996, 1.001, 1.004; plain over the `fx.ptr_load` prefetch one round ahead 1.008, 1.008, 1.003, 1.007, two rounds ahead 0.959, 0.959, 0.988, 1.006; the same arm twice 0.998–1.000 (404.2 µs with `unroll=1`, 82.30 µs LLVM-unrolled at 1 wave per CU on the first GPU) (FlyDSL streaming reduction) check: checks/flydsl__guides__02_prefetch_data_load/check_2.py
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph, paired rounds, VGPR counts from the ISA metadata, run again on a second GPU] latency-bound load loop (one `buffer_load_dwordx4` in flight per wave, unrolling off, 3072 workgroups of 256 threads, 64 rounds a lane), VGPRs raised by dwordx4 values live across it, 0 spills: 165 over 127 VGPRs 1.168, 169 over 165 1.258, 245 over 169 1.031, 245 over 127 1.514, 264 (8 of them AGPRs) over 245 1.586; the same build twice 1.002 (157.5, 185.9, 232.0, 238.4, 374.9 µs on the first GPU) (FlyDSL load loop) check: checks/flydsl__guides__02_prefetch_data_load/check_3.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, each form compiled in a fresh process with the disk cache off, `scf.for` counted in the first IR dump and the result read, run again on a second GPU] `range(0, 8, 1, init=[acc])` and `range(fx.Int32(0), n, fx.Int32(1), init=[acc])` with a runtime n: one `scf.for` with `iter_args`, sum 28; plain `range(8)` and `range(fx.Int32(8))`: one `scf.for` with `iter_args`, 28; `range_constexpr(8)`: no `scf.for`, 28; plain `range(fx.Int64(8))` raises `TypeError` (one-thread FlyDSL kernels) check: checks/flydsl__guides__03_flydsl_kernel_authoring/check_1.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, values read and written by raw buffer loads and stores, run again on a second GPU] a 16-element int32 view of a 64-element tensor holding 0..63: with the default `make_buffer_tensor`, a load of element 32 returns 32 and a store of 777 to element 40 lands, again 32 in a second process; with `max_size=False` and with `num_records_bytes=64`, the load returns 0 and element 40 stays 40; a load of element 8 returns 8 in all three (one-thread FlyDSL kernel) check: checks/flydsl__guides__03_flydsl_kernel_authoring/check_1.py
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, `scf.for`, `iter_args` and bound types read in the first IR dump, `s_cbranch` counted in the final ISA, outputs checked, run again on a second GPU] `range(0, T, 1, init=[acc])` with Python-int bounds at T = 15, 32, 64, 256: one `scf.for` with `iter_args` and `arith.constant : index` bounds, sums 105, 240, 480, 1920; `s_cbranch` 0 at T 15 and 32, 1 at 64 and 256; `init=` with a runtime `fx.Int32` bound 6 `s_cbranch`, 105; `init=` with constant `fx.Int64` bounds (15 trips) one `scf.for`, 0 `s_cbranch`, 105; plain `range` with Python-int, runtime `fx.Int32` and `fx.Index` bounds runs and gives 105; plain `range` with all-`fx.Int64` bounds and with an `fx.Int64` stop alone raises `TypeError` (one-add FlyDSL loop) check: checks/flydsl__guides__04_kernel_code_cleanup/check_1.py
