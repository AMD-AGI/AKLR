---
title: FlyDSL — authoring a kernel, structure before parameters
kind: method
lever: flydsl_authoring_method
ops: [any]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 on gfx950 with each check run again on a second GPU (E3 N=2); refactor guardrails, memory contracts and correctness rows with S lines are source-semantics"
sources:
  - cases/fp8_paged_mqa_logits.md
---

# Authoring method

> **Reference (how-to), not a verdict.** The winner is decided by on-box measurement against the kernel's own oracle.

**Path B: you are writing a new `@flyc.kernel`.** For *reading* aiter's shipped kernels see
`flydsl_kernel_library.md` and `flydsl_knob_space.md`.

## The one rule

**Settle structure before parameters, and judge a structure by its best member, not by the config you started
from.** On one FlyDSL bf16 GEMM n 1024 × k 7168, a split-K MFMA tile beat a dot2 GEMV 1.48× at m 4 and 1.97× at m 8, a gap no
GEMV knob closes; but the tile's own configs spread 1.43–1.90× over m 1–32, more than the gap between structures at m 1–2
*(field, E12)*. Before abandoning a structure, try the tile width and ring depth that fit the shape; abandon it when its
best member still loses by more than its own configs' spread.

## Route here when
Optimizing an authored FlyDSL kernel while the bottleneck is still broad; once it is a GEMM tile, MFMA loop or
epilogue question, go to `../../gemm/INDEX.md`.

## Step 1 — read before you optimize

The full kernel source; the `@flyc.jit` wrapper (**kernels sharing data are a fusion opportunity**); imported helpers
(`flydsl.utils`, `flydsl.expr`); the harness's shapes and modes. Before rewriting loops or memory paths: the loop forms
(`../debug-flydsl-kernel.md` § The three loop forms), buffer bounds (`fx.rocdl.make_buffer_tensor`), the LDS allocator.

## Step 2 — classify, and know when to stop

Check the arch via `flydsl.runtime.device.get_rocm_arch()` (S1; kernels import it as `get_hip_arch`). **gfx950: 160
KiB LDS per CU, 256 CUs, wave64** *(field, E13)*; 64 LDS banks, but only for wide reads (§ Diagnose LDS).

| Class | Lever |
|---|---|
| Memory-bound **with** cross-thread reuse (GEMM operands, attention K/V tiles) | LDS staging, prefetch, vectorization |
| Memory-bound **without** cross-thread reuse (elementwise, RoPE, cache writes) | **vectorization and coalescing**; prefetch when few waves are resident |
| Compute-bound | MFMA selection, software pipelining |
| Latency-bound (small shapes) | fewer launches: fusion |

**Two checks that save whole sessions:**

- **No cross-thread reuse → LDS staging pays only when it coalesces a layout change** (or deepens a load pipeline).
  In HIP test kernels (not FlyDSL), staging a same-layout copy through LDS
  made no difference; on a transpose a 64×64 XOR-swizzled LDS tile with 16-byte
  accesses beat 2-byte stores 1.34–1.79× from 2048×2048 up; at 1024×1024 and below the structure did not matter
  *(field, E9)*.
- **Already fused** (`fused_*`, `*_2stage`) **is no reason to skip Tier 1**: count the launches and HBM passes that
  remain (`../../moe/few_tokens.md` §2).

## Step 3 — the four tiers, in order

### Tier 1 — structural (highest impact, highest regression risk)

**Guard: list what the structure still costs before touching it**: launches, HBM passes, repeated loads.

- **Kernel fusion** of kernels sharing inputs; it can enlarge the grid or raise registers: time it per shape.
- **Fast-path relaxation**: a guard may be what keeps bounds correct: run the oracle on every newly admitted shape.
- **Loop restructuring**: a constexpr-unrolled K loop turned into `scf.for` was not faster anywhere it was measured (one
  bf16 GEMM: no difference at 4, 64, 128 K steps; 2.5–4.5% slower at 16–32, gaps that can differ by GPU)
  *(field, E2)*. **Trap:** LLVM may unroll a short `scf.for` back; count
  `s_cbranch` and MFMAs in the final ISA before assuming two forms compile alike.
- **Redundant work elimination**: repeated loads, recomputed indices, overlapping branches.
- **Algorithm replacement**: fewer passes (online softmax, fused attention). **A single-pass elementwise kernel is
  already optimal at the pass level: do not add stages.**

**FlyDSL refactor guardrails**
- `range_constexpr()` is the only loop form that unrolls. Both `range` forms lower to `scf.for`: without `init=` the
  carried state is inferred from names the body reassigns; with `init=` only yielded values are carried.
- Keep loop-carried state **positionally aligned** across `init`, `state`, `yield` and post-loop results: same slot,
  meaning and MLIR type.
- Legacy kernels: an `SmemPtr` view created in a loop and reused in the epilogue needs `_view_cache` cleared, or you get
  SSA dominance errors.

### Tier 2 — memory hierarchy

- **LDS staging**: for cross-thread reuse in a workgroup, a layout change, or a deeper load pipeline
  (`../../gemm/small_m.md` §5). For a layout change what decides is that every global access, load and store side, is a
  128-byte run of 8 lanes; LDS is one way, not the only one. A wave-tiled in-register transpose (each lane an 8×8 block,
  no LDS) matched the LDS tile at three of five shapes, was 4.5% slower at one and 1.14× faster at 16384×16384, where
  placement alone moved the LDS tile's time 220–235 µs (HIP test kernels, not FlyDSL) *(field, E10)* *(field, E11)*: when the
  block fits in registers, time it against the LDS tile. Allocate with
  `fx.SharedAllocator().allocate(<@fx.struct>).peek()`; `SmemAllocator` / `SmemPtr` are legacy.
- **Vectorize** (widest access for the dtype), **coalesce**, **issue loads early** (`sched_barrier` to interleave),
  pre-load across passes, and watch register pressure against occupancy.

**Prefetch: count the loads in flight first** (waves/SIMD × 16-byte loads per trip). In a streaming loop (HIP test kernel, not
FlyDSL) prefetch paid 1.56–1.71× at 1–2 in flight, was mixed at 4, slower (0.83–0.95×) at 8–16 and no different
at 32 *(field, E3)*; FMAs per value widen both
the gain and the loss. Add it when occupancy is held low and each wave issues one or two loads per trip; otherwise time
both. **Trap:** a carried copy `cur = nxt` at the end of a rolled loop makes the compiler wait `vmcnt(0)` every trip and
made no difference at 7 of 8 places *(field, E3)*: alternate two buffers with the loop unrolled by 2, and check the ISA for `vmcnt(0)`.

**The prefetch shape**: prologue loads iteration 0, `scf.for` carries the values, the body issues the next loads
**first**. **Carry everything** the next iteration needs (block-table entries, page IDs, scales, accumulators).

### Diagnose LDS from the trace, not from intuition

| Signal | Problem | Fix |
|---|---|---|
| Stall on the `ds_read_*` / `ds_write_*` rows themselves, often with a large `s_waitcnt lgkmcnt` after them | **bank conflicts** | swizzle or padding |
| `s_waitcnt lgkmcnt(0)` spikes after `ds_write` while the `ds_write` rows barely stall | **write-read latency exposed** | increase the distance |
| `s_barrier` dominates a reduce/broadcast region | **cross-wave serialization** | fewer barrier stages, cheaper cross-lane primitives |

When the `lgkmcnt` wait is the hotspot, check for bank conflicts first: on a HIP probe, under a conflict, moving independent work before
the wait made no difference; without one it made reads 1.13× faster and writes no faster *(field, E4)*. More distance
pays only for an unconflicted read-to-use wait. Use these metrics before the rewrite to classify and after to confirm
the targeted stall moved.

**gfx950 LDS: only `ds_read_b64` / `ds_read_b128` behave as 64 banks**; `ds_read_b32` and `ds_write_b32` / `b64` /
`b128` conflict as on 32 banks *(field, E5)*. **Trap:** a swizzle or padding that clears a wide read's conflicts does not clear
them for the `ds_write` filling the same buffer or a `b32` read of it: check masks and padding per instruction width
and direction; inherited ones are unverified. All 64 lanes on one bank cost 13.6× (`ds_read_b32`) and 9.7×
(`ds_write_b32`) the contiguous time at 4 waves/CU *(field, E5)*.

**Swizzle or padding** (padding when swizzle math hurts maintainability): **producer and consumer must match; a
swizzled store with a linear load is a correctness bug.**

**Increase write-read distance before adding structure**: move independent work (the next offsets, the next
`buffer_load`) between the LDS store and the barrier or read; insert no work that depends on the written value. Batching extra LDS reads under one wait helps after reads
(1.24×), not after writes *(field, E4)*.

### Tier 3 — compute
- **MFMA selection** (`flydsl.expr.rocdl`) and **software pipelining** (ping-pong buffers, scheduler barriers).
- **Scheduler tuning**: match `sched_mfma` group counts to the **actual** MFMAs per iteration. A hint table, copied or
  your own, is not reliably better than none: on aiter's fp8 preshuffle GEMM tables ranged from 1.21× faster to 1.09×
  slower than no hints, by tile and shape *(field, E6)*. Time it against no hints at every shape you serve.
- **Loop unrolling**: expose ILP; merge loops over one range.

### Tier 4 — parameters (lowest impact)
Block size, tile dimensions, unroll factors, `known_block_size` hints. **Tune only after structure stabilizes**; old
tuning conclusions are **stale** after any codegen-affecting refactor.

## Modification rules
- You may add, remove and fuse `@flyc.kernel` functions and change the `@flyc.jit` wrappers; the **entry point the
  harness calls** keeps its signature.
- **Do not modify** the shared build system, global flags, test harness or benchmark framework. Per-kernel compile hints
  in your source (`llvm_options` `amdgpu-kernarg-preload-count`, `waves_per_eu`) are part of the kernel; kernarg preload
  gained 2.2–3.8% at some m and nothing at others on one bf16 GEMM *(field, E14)*: time it at your shape.

## Correctness constraints — violations can fail silently

| Constraint | Why |
|---|---|
| **LDS limit** per `get_rocm_arch()` (gfx950: 163840 B runs, 163856 B does not) | no Python exception: the kernel writes nothing, so a buffer already holding a correct answer passes *(field, E8)*; only stderr and one later `torch.AcceleratorError` show it. Sum the LDS, preset outputs to a sentinel, fail on the first `AcceleratorError` |
| aiter's preshuffle GEMM (`dbd8bf5`): `tile_m · tile_k · elem_bytes` a multiple of 4096 | otherwise the A-tile copy truncates and computes on stale LDS with no error (S4, S5); FlyDSL 0.3.2's own copy raises `ValueError` (S5) |
| aiter's mixed MoE GEMM, both stages: `tile_k_bytes % 64 == 0` | raises `ValueError` (S6) |
| **fp8 `0x80` is NaN in FNUZ**: replace that byte (compare and select), not AND `0x7F`, which flips every negative | gfx950 is OCP: `0x80` is −0, `0x7F` / `0xFF` NaN (S7); applies to FNUZ-encoded data |
| f32→f16: **clamp to ±65504 first** | otherwise Inf |

**FlyDSL memory contracts**
- Legacy `buffer_ops.buffer_load` / `buffer_store` (`kernels/common/buffer_ops.py`, not in the wheel) take offsets in
  **elements, not bytes**: recompute when dtype, packing or vector width changes.
- Packed FP8/INT4 reinterpreted as `dtype=T.i32`: divide byte addresses by the new element width.
- New LDS goes into the kernel's `@fx.struct`; with `SharedAllocator(static=True)` field order is not a layout you
  control.
- Legacy `SmemAllocator`: `allocator.finalize()` must run in the GPU module body.

## Step 4 — validate

1. **Correctness first.**
2. Confirm the speedup across **all** tested shapes: a kernel 1.34–1.36× faster than aiter's at m 1 took 1.32× aiter's
   time at m 256 *(field, E15)*.
3. **Report ratio AND absolute time, and compare a variant with the incumbent in the same paired call.** With nothing
   changed, a 4 GiB filler allocated before the inputs moved the ratio against aiter from 1.36× to 1.34× at m 1
   while the kernel's own time moved under 1% *(field, E15)*: a change under 2% between sessions is
   no difference, and a better ratio with a worse absolute time is a baseline shift — **treat it as a failure.**
4. **Verify the effect you wanted** in `FLYDSL_DUMP_IR=1`'s `.mlir` and `final_isa.s`: `scf.for` survived, wide
   loads stayed vectorized, the MFMA variant matches. **If the generated form did not change, it did not land.**
5. If the gain is marginal or the absolute time regresses, move to the **next structural strategy** rather than
   re-tuning.

## Common mistakes
Tile sizes copied without checking work decomposition; multi-stage LDS buffering that destroys occupancy; assuming
another repository's trace or ISA pattern matches this kernel.

## Key APIs
`flydsl.expr.rocdl` (MFMA, `sched_barrier`, `sched_mfma`) · `flydsl.expr.typing` (`T.vec(...)`) ·
`fx.make_copy_atom` · `FLYDSL_DUMP_DIR=...` · `flydsl.autotune.autotune`, `Config`, `do_bench`

## Related
`../../gemm/INDEX.md` · `../guides.md` § flydsl-kernel-authoring · `../debug-flydsl-kernel.md`

## Evidence

- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; final ISA of each arm read] time of a constant-bound `scf.for` K loop (two K blocks per trip) over the same steps unrolled with `range_constexpr`, bf16 GEMM with a 3-stage LDS ring for A, N 3072: K 256 (4 steps) m 4096 1.01 (no difference); K 1024 (16 steps) m 4096 / 8192 / 16384 1.036 / 1.037 / 1.045; K 2048 (32 steps) m 4096 1.025; K 4096 (64 steps) m 4096 / 16384 0.99 / 0.99 (no difference); K 8192 (128 steps) m 4096 1.01 (no difference); final ISA: at K 256 both arms branch-free with 384 MFMAs, at K 1024 the `scf.for` stays one loop (FlyDSL bf16 GEMM not in this book, m 4096–16384 = 256–768 workgroups) check: checks/flydsl__kernels__flydsl_authoring_method__05_tier_1_structural_highest_impact_highest/check_1.py
- E3 [2026-11, gfx950 (MI355X), HIP test kernel built through torch 2.11.0+rocm10.0.0, N=2, graph timer with the cache flushed, run again on a second GPU] fp32 streaming sum, 512 MiB, 16-byte loads, prefetch with two register buffers (loop unrolled by 2) over none, speedup at waves/SIMD × loads per trip, 0 / 8 FMAs per value: 1×1 1.71 / 1.69; 2×1 1.56 / 1.64; 1×4 1.08 / 1.36; 4×1 1.01 (no difference) / 1.05; 2×4 0.95 / 0.88; 4×4 0.95 / 0.84; 8×1 0.83 / 0.88; 8×4 1.00 / 0.99 (no difference); carried-copy prefetch (`vmcnt(0)` each trip) over none at 0 FMAs: 0.98–1.01 (no difference) at 1×1, 1×4, 2×1, 2×4, 4×1, 4×4, 8×1, 1.05 at 8×4; bandwidth without prefetch 6525 GB/s at 2×4, 6429 at 4×1, 6569 at 8×1 check: checks/flydsl__kernels__flydsl_authoring_method__06_tier_2_memory_hierarchy/check_1.py
- E4 [2026-11, gfx950 (MI355X), HIP test kernel built through torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed, run again on a second GPU] 8 LDS ops at lane stride 1 (contiguous) or 64 dwords (one bank), then `s_waitcnt lgkmcnt(0)`, 256 trips: 32 independent `v_add_u32` before the wait against after it, speedup: `ds_write_b32` contiguous 0.99 (4 waves/CU), 1.01 (16), conflicting 1.00 / 1.00; `ds_read_b32` contiguous 1.13, conflicting 1.00 (4 waves/CU); 8 extra contiguous `ds_read_b32` under the same wait against with their own wait: after contiguous `ds_write_b32` 0.93 (4 waves/CU) and 0.98 (16), after conflicting `ds_write_b32` 0.99 / 1.00, after contiguous `ds_read_b32` 1.24, after conflicting `ds_read_b32` 0.99 check: checks/flydsl__kernels__flydsl_authoring_method__07_diagnose_lds_from_the_trace_not_from_int/check_2.py
- E5 [2026-11, gfx950 (MI355X), HIP test kernel built through torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed, run again on a second GPU] 8 LDS ops then `s_waitcnt lgkmcnt(0)`, lane l at dword l·s, 256 trips; extra time at s = 32 over extra time at s = 64 (over contiguous lanes), 4 waves/CU: `ds_read_b32` 1.00, `ds_read_b64` 0.46, `ds_read_b128` 0.45, `ds_write_b32` / `b64` / `b128` 1.00; 16 waves/CU: `ds_read_b32` 1.00, `ds_read_b128` 0.46, `ds_write_b32` 1.00; time at s = 32 over s = 16: 1.97–2.00 for every width; s = 32 over contiguous: `ds_read_b32` 13.6 (4 waves/CU) / 26.9 (16), `ds_write_b32` 9.7 / 14.1, `ds_read_b64` 6.8, `ds_read_b128` 4.8 / 7.2, `ds_write_b64` 7.3, `ds_write_b128` 4.1; contiguous at 4 waves/CU: `ds_read_b32` 16.3 µs, `ds_read_b128` 23.1 µs, `ds_write_b32` 22.8 µs, `ds_write_b128` 54.1 µs check: checks/flydsl__kernels__flydsl_authoring_method__07_diagnose_lds_from_the_trace_not_from_int/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] aiter's FlyDSL fp8 preshuffle GEMM, every arm at 55.6 dB SNR against a float64 reference; time without hints over time with them: M=N=16384 K=4096, 128×128×128 own 1.08, from 64×128×128 1.15, from 256×128×128 1.10; 64×256×128 own 0.92, from 32×256×128 0.92, from 128×256×128 0.92 (no hints 1161 µs); 128×256×128 own 1.03, from 64×256×128 1.20 (1069 µs), from 256×256×128 1.06; M=512 N=8192 K=8192, 128×128×128 own 1.20, from 64×128×128 0.99 (no difference), from 256×128×128 1.21; 64×256×128 own 1.02, from 32×256×128 0.97, from 128×256×128 0.99 (no difference); M=512 N=2048 K=2048, 128×128×128 own 1.11, from 64×128×128 0.93, from 256×128×128 1.12; 64×256×128 own 1.08, from 32×256×128 0.96, from 128×256×128 1.13 check: checks/flydsl__kernels__flydsl_authoring_method__08_tier_3_compute/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11.0+rocm10.0.0, N=3, outputs and stderr read after each launch in a fresh process, eager event timing over 20 calls and a graph timer with the cache flushed, run again on a second GPU] probe kernel with 163856, 196608 or 262144 B of LDS, static or dynamic: no Python exception, 16384 of 16384 outputs unwritten, a reused correct buffer passes a host-side check, a HIP launch error on stderr (static also LLVM's `local memory ... exceeds limit`), the first torch GPU op raises `torch.AcceleratorError` and the next one does not, a GPU `torch.equal` on the stale buffer returns True; eager event time 6.0–6.3 ms per call over and at the limit; the graph timer raised on its flush (262144 B static, 196608 B dynamic); at 163840 B all 16384 outputs written, nothing on stderr, no difference in time against 65536 B (4.60 against 4.62 µs) check: checks/flydsl__kernels__flydsl_authoring_method__11_correctness_constraints_violations_can_f/check_1.py
- E9 [2026-11, gfx950 (MI355X), HIP test kernels built through torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed, run again on a second GPU] bf16, outputs bit-exact against torch: copy through LDS against direct 16-byte loads and stores no difference at 256², 2048², 4096², 2048×65536, 16384² (the two GPUs disagreed at 1024²); 64×64 XOR-swizzled LDS tile transpose over 16-byte loads with per-element 2-byte stores, speedup 1.34 (2048²), 1.79 (4096²), 1.69 (2048×65536), 1.64 (16384²), no difference at 256² and 1024²; LDS tile over an in-register 8×8 transpose with 16-byte accesses 1.047 (4096²), 1.17 (2048×65536), no difference at 256², 1024², 2048², the two GPUs disagreed at 16384²; 4.5–4.7 µs per arm at 1024² and below; 16384²: LDS tile 4703 GB/s, direct copy 6707 GB/s (read + write) check: checks/flydsl__kernels__flydsl_authoring_method__03_step_2_classify_and_know_when_to_stop/check_1.py
- E10 [2026-11, gfx950 (MI355X), HIP test kernels built through torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed, run again on a second GPU] bf16, outputs bit-exact against torch; speedup of a 64×64 XOR-swizzled LDS tile transpose over per-element 2-byte stores rows apart: 14.4 (16384²), 6.27 (4096²), 2.47 (1024²), 6.42 (2048×32768), 20.1 (32768×2048); over a per-thread in-register 8×8 transpose with 16-byte stores rows apart: 2.21, 2.72, 1.10, 2.06, 3.50; copy through LDS over direct 16-byte copy: no difference at 4096², 2048×32768, 32768×2048, 1.034 at 1024², the two GPUs disagreed at 16384²; LDS tile at 16384² 220 µs check: checks/flydsl__kernels__flydsl_authoring_method__06_tier_2_memory_hierarchy/check_2.py
- E11 [2026-11, gfx950 (MI355X), HIP test kernels built through torch 2.11.0+rocm10.0.0, N=3, graph timer with the cache flushed, run again on a second GPU] bf16 transpose, outputs bit-exact against torch; 64×64 XOR-swizzled LDS tile over 2-byte stores coalesced across the wave: speedup 1.14 (16384²), 1.42 (4096²), 1.43 (32768×2048), 1.40 (2048×32768), no difference at 1024²; over a wave-tiled in-register 8×8 transpose (8 lanes per 128-byte run, loads and stores, no LDS): 0.876 (16384²), 1.045 (2048×32768), no difference at 1024², 4096², 32768×2048; LDS tile at 16384² 235 µs check: checks/flydsl__kernels__flydsl_authoring_method__06_tier_2_memory_hierarchy/check_3.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] bf16 GEMM n 1024 k 7168, every arm above 40 dB SNR against the baseline; split-K MFMA tile (best of 8 configs per m) over a dot2 GEMV, speedup: m 1 0.94, m 2 1.02 (no difference), m 4 1.48, m 8 1.97; best tile config over the 32×16 tile config: 1.43 (m 1), 1.45 (m 2), 1.51 (m 4), 1.50 (m 8), 1.90 (m 32); against aiter's GEMM: GEMV 1.36 (m 1), 1.19 (m 2), tile 1.18 (m 4), 1.09 (m 8), 0.93 (m 32) (FlyDSL bf16 GEMM not in this book) check: checks/flydsl__kernels__flydsl_authoring_method__00_the_one_rule/check_1.py
- E13 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, device properties read, run again on a second GPU] `get_rocm_arch()` returns `gfx950`; 160 KiB shared memory per CU, 256 compute units, wavefront 64 check: checks/flydsl__kernels__flydsl_authoring_method__03_step_2_classify_and_know_when_to_stop/check_1.py
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] bf16 GEMM n 1024 k 7168, kernarg preload 16 against no compile hints, same source otherwise, equal SNR: speedup 0.99 (m 1, no difference), 1.038 (m 8), 1.029 (m 16), 1.022 (m 64), 1.016 (m 128, no difference) (FlyDSL bf16 GEMM not in this book) check: checks/flydsl__kernels__flydsl_authoring_method__10_modification_rules/check_1.py
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] bf16 GEMM n 1024 k 7168 against aiter's GEMM, inputs allocated first or after a 4 GiB filler, speedup: m 1 1.36 / 1.34, m 16 1.06 / 1.04, m 64 0.91 / 0.91, m 256 0.76 / 0.76; kernel time m 1 4.548 / 4.576 µs; same-kernel control 0.9997–1.0006 at every place (FlyDSL bf16 GEMM not in this book) check: checks/flydsl__kernels__flydsl_authoring_method__12_step_4_validate/check_1.py
- S1 ROCm/FlyDSL@dd8373349:python/flydsl/runtime/device.py:39 `def get_rocm_arch() -> str`; `kernels/attention/flash_attn_generic.py:26` imports it `as get_hip_arch`; the `flydsl` package defines no `get_hip_arch`
- S4 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/preshuffle_gemm.py:211 `total_threads = 256`, `a_load_bytes = 16`, `bytes_per_thread_a` and `num_a_loads` by truncating division (:213-214), no check on the remainder
- S5 ROCm/FlyDSL@dd8373349:kernels/gemm/preshuffle_gemm.py:184 both divisions truncate, the tail of the A tile is left unfetched and the kernel computes on stale LDS; raises `ValueError` unless `tile_m * tile_k * elem_bytes` is a multiple of `total_threads * a_load_bytes` (:189-195)
- S6 ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py:202 stage 1 raises `ValueError` unless `tile_k_bytes % 64 == 0`; stage 2 the same (:3525)
- S7 hardware/gfx950/cdna4/ch07_matrix_arithmetic_instructions.md:708 FP8 E4M3: +0 `0x00`, −0 `0x80`, NaN `0x7F` / `0xFF`, max 448
