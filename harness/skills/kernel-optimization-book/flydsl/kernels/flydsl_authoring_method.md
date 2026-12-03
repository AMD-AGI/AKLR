---
title: FlyDSL — authoring a kernel, structure before parameters
kind: method
lever: flydsl_authoring_method
ops: [any]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (kernel time in a CUDA graph with the cache flushed, device properties, final ISA and probe outputs on gfx950, every check an evidence line names run again on a second GPU; the prefetch line E3 N=2); the FlyDSL refactor guardrails, memory contracts and correctness rows with S lines are source-semantics"
sources:
  - cases/fp8_paged_mqa_logits.md
---

# Authoring method

> **Reference (how-to), not a verdict.** The winner is decided by on-box measurement against the
> kernel's own oracle.

**Path B: you are writing a new `@flyc.kernel`.** For *reading* aiter's shipped kernels see
`flydsl_kernel_library.md` and `flydsl_knob_space.md`.

## The one rule

**Settle structure before parameters, and judge a structure by its best member, not by the config you started
from.** *(field, E12)* On one FlyDSL bf16 GEMM n 1024, k 7168 (not in this book) with two structures, a dot2 GEMV
(one column per wave, rows in registers) and a split-K MFMA tile (16-row tile, 4 waves splitting K over an LDS
ring), the tile was 1.48× faster at m 4 and 1.97× faster at m 8: the GEMV has no knob that closes that, so there
structure decides. At m 1 the GEMV was 1.07× faster and at m 2 there was no difference, while the tile's own configs
spread 1.43–1.90× over m 1–32 (a 32×16 tile against the best 16×4 or 16×8 one), more than the gap between the
structures. A structure judged by an untuned member can look wrong when it is not: before abandoning it, try the
tile width and ring depth that fit the shape, and abandon it when its best member still loses by more than the
spread its own configs showed. The best member of each beat aiter's GEMM at m 1–8 (1.09–1.36×), but at m 32 the
best tile config tried was 1.08× slower than aiter's.

## Route here when
Optimizing an authored FlyDSL kernel and the bottleneck is still broad. If the discussion has already
narrowed to `tile_m`/`tile_n`/`tile_k`, MFMA-loop ISA counts, or epilogue strategy on a clearly
GEMM-like kernel, go to `../../gemm/INDEX.md`.

## Step 1 — read before you optimize

1. The **full kernel source** — every `@flyc.kernel`, its algorithm, data flow, loop structure.
2. The **`@flyc.jit` host wrapper** — how many kernels launch per call and what data each receives.
   **Multiple kernels sharing data is a fusion opportunity.**
3. **Imported helpers** (`flydsl.utils`, `flydsl.expr`) — reusable building blocks.
4. The **test harness** — which shapes, dtypes and modes are actually benchmarked.
5. If you plan to rewrite loops or memory paths, review the three loop forms
   (`../debug-flydsl-kernel.md` § The three loop forms), buffer-tensor bounds
   (`fx.rocdl.make_buffer_tensor`) and the kernel's LDS allocator **before** editing.

## Step 2 — classify, and know when to stop

Check the arch via `flydsl.runtime.device.get_rocm_arch()` (S1; kernels import it as `get_hip_arch`) — LDS size,
MFMA variants and wavefront width are arch-dependent. **gfx950 (MI355X), read from the device: 160 KiB LDS per CU,
256 CUs, wave64** *(field, E13)*; 64 LDS banks per the ISA manual, which only `ds_read_b64` / `ds_read_b128`
behave as (§ Diagnose LDS from the trace).

| Class | Lever |
|---|---|
| Memory-bound **with** cross-thread reuse (tiled GEMM operands, attention K/V tiles) | LDS staging, prefetch, vectorization |
| Memory-bound **without** cross-thread reuse (elementwise, RoPE, cache-write-only) | **vectorization and coalescing**; prefetch when few waves are resident |
| Compute-bound | MFMA selection, software pipelining |
| Latency-bound (small shapes) | reduce launch count — fusion |

**Two checks that save whole sessions:**

- **No cross-thread reuse → LDS staging pays only when it coalesces a layout change** (or deepens a load pipeline,
  Tier 2). *(field, E9)* bf16 on gfx950, 128 KiB to 512 MiB (HIP test kernels, not FlyDSL): staging through LDS in
  the same layout made no difference against direct 16-byte loads and stores at any size (at 1024×1024 the two arms
  were within the run-to-run spread). On a transpose, a 64×64 XOR-swizzled LDS tile with 16-byte accesses beat
  16-byte loads with per-element 2-byte stores by 1.34× at 2048×2048, 1.79× at 4096×4096, 1.69× at 2048×65536 and
  1.64× at 16384×16384. An in-register 8×8 transpose with 16-byte accesses matched the tile at 2048×2048, was 4.7%
  slower at 4096×4096 (a gain this small can differ by GPU: time it at your shape), and took 1.17× the tile's time
  at 2048×65536; at 16384×16384 the two were within the run-to-run spread. At 1024×1024 (2 MiB) and below every arm
  took 4.5–4.7 µs and the structure did not matter. At 16384×16384 the LDS tile moved 4703 GB/s (read + write), 70%
  of a direct copy's 6707 GB/s.
- **Already fused** (name contains `fused_` / `*_2stage` / `*_multistage`, or the source already
  combines the ops) → **not a reason to skip Tier 1.** On a FlyDSL 2-stage MXFP4 MoE at 8–64 tokens, folding the
  routing sort into stage 1 removed a launch and shortened the call; on a MoE with a wide stage 1 a similar fold lost
  (`../../moe/few_tokens.md` §2 and Counter-signals). Count the launches and HBM passes that remain first.

## Step 3 — the four tiers, in order

### Tier 1 — structural (highest impact, highest regression risk)

**Guard: list what the structure still costs before touching it** — launches, passes over HBM, repeated loads.
A `fused_*` or `*_2stage` name is no proof of the optimum (Step 2), and a single-pass kernel's loops and data
layout can still be Tier 1 work.

- **Kernel fusion** — if the `@flyc.jit` wrapper launches 2+ kernels sharing input data, try merging them.
  It removes launch overhead and redundant HBM reads, but can enlarge the grid, repeat work in every workgroup or
  raise register use: time it against the separate kernels per shape (Step 2).
- **Fast-path relaxation** — look for over-restrictive guards on optimized paths (disabled branches,
  alignment checks stricter than necessary). Relaxing one lets more shapes take the fast path, but the guard may be
  what keeps bounds or alignment correct: run the oracle on every newly admitted shape before timing it.
- **Loop restructuring** — converting a constexpr-unrolled K loop to `scf.for` was not a speedup anywhere it was
  measured; time both. *(field, E2)* On one FlyDSL bf16 GEMM with a 3-stage LDS ring for A (not in this book; N 3072,
  m 4096–16384, 256 to 768 workgroups on 256 CUs), a constant-bound `scf.for` of two K blocks per trip against
  `range_constexpr` made no difference at 4, 64 and 128 K steps per tile (K / tile_k; the unrolled body is 11.5k
  instructions at 64 steps), and was 3.6–4.5% slower at 16 steps and 2.5% slower at 32. Gaps this small can differ
  by GPU: time them at your shape before relying on them. With Python-int bounds LLVM unrolls a `scf.for` of trip
  count 1 (4 K steps) back to the unrolled ISA, but one of trip count 7 (16 K steps) stays a loop: count `s_cbranch`
  and MFMAs in the final ISA before assuming the two forms compile alike.
- **Redundant work elimination** — repeated loads, recomputed indices, overlapping branches.
- **Algorithm replacement** — reduce pass count (online softmax vs two-pass; fused attention vs
  separate QKᵀ → softmax → ×V). **A single-pass elementwise kernel is already optimal at the pass
  level — do not add stages.**

**FlyDSL refactor guardrails**
- `range_constexpr()` is the only loop form that unrolls. Both `range` forms lower to `scf.for`: without
  `init=` the carried state is inferred from the names the body reassigns (bounds `int` or `fx.Int32`);
  with `init=` only yielded values are carried (Python-int bounds are fine).
- Keep loop-carried state **positionally aligned** across `init`, per-iteration `state`, `yield`, and
  post-loop results — same slot, same meaning, same MLIR type throughout.
- Legacy kernels only: if an `SmemPtr` view created inside a loop body is reused in the epilogue,
  **clear `_view_cache`** before reusing it outside the loop, or you get SSA dominance errors.

### Tier 2 — memory hierarchy

- **LDS staging** — when the same global data is read multiple times **across threads in the same
  workgroup**, to coalesce a layout change (Step 2), or to deepen a load pipeline (`../../gemm/small_m.md` §5). For
  a layout change, what decides is that every global access, load side and store side, is a 128-byte run of 8
  lanes; LDS is one way to get there, not the only one. *(field, E10)* *(field, E11)* bf16 transpose on gfx950,
  1024×1024 to 32768×2048 (HIP test kernels, not FlyDSL): a 64×64 XOR-swizzled LDS tile beat per-element 2-byte
  stores rows apart by 2.5–20× and a per-thread in-register 8×8 transpose with 16-byte stores rows apart by
  1.10–3.5×. Against 2-byte stores coalesced across the wave it won 1.40–1.43× at 4096×4096, 2048×32768 and
  32768×2048, 1.14× at 16384×16384 and made no difference at 1024×1024. A wave-tiled in-register transpose (each
  lane an 8×8 block, 8 lanes per 128-byte run on both sides, no LDS) matched the tile at 1024×1024, 4096×4096 and
  32768×2048, was 4.5% slower at 2048×32768 (small: time it at your shape) and 1.14× faster at 16384×16384. When
  the block fits in registers, build the wave-tiled form and time it against the LDS tile at your shape. In the same
  layout, staging through LDS made no difference at 4096×4096, 2048×32768 and 32768×2048, was 3.4% faster at
  1024×1024 (small: time it at your shape), and at 16384×16384 the two arms were within the run-to-run spread. At
  16384×16384 (a 32 KiB row pitch) the same LDS-tile kernel took 220 µs in one test case and 235 µs in the other,
  so ratios at that shape carry a few percent of placement. Allocate with
  `fx.SharedAllocator().allocate(<@fx.struct>).peek()`; `SmemAllocator` / `SmemPtr` are legacy.
- **Vectorized access** — widest loads/stores matching the element type (`vec(8, ...)`, `vec(4, ...)`).
- **Overlap loads with compute** — move global loads earlier; `sched_barrier` to control interleaving.
  Issuing loads early also pays in a loop with no compute, but only while few 16-byte loads are in flight per SIMD
  *(field, E3)*: 1.56–1.71× with 1–2 waves/SIMD and one load per trip, 1.08× with 1 wave and 4 loads per trip,
  0.95× (slower) with 2–4 waves and 4 loads per trip (prefetch, below).
- **Pre-load across passes** — load later-pass data during earlier passes.
- **Coalescing** — restructure loop ordering if the access pattern is not coalesced.
- **Register pressure** — balance registers against occupancy and scratch spills.

**Prefetch: count the loads in flight first.** In a loop dominated by global loads, issuing the next trip's loads
before consuming the current ones pays only while few 16-byte loads are in flight per SIMD (waves/SIMD × loads per
trip). *(field, E3)* fp32 streaming sum over 512 MiB on gfx950 (HIP test kernel, not FlyDSL), two register buffers
in turn against no prefetch, with 0 or 8 FMAs per value: 1.56–1.71× at 1–2 loads in flight; at 4, 1.08× (1 wave ×
4 loads, no FMAs) to 1.36× (with FMAs), and no difference (no FMAs) or 4.9% (with FMAs; a gain this small can
differ by GPU) at 4 waves × 1 load; at 8–16 in flight prefetch was slower, 0.83–0.95×; at 32, no difference. FMAs
per value raise the gain where few loads are in flight and deepen the loss where many are. Without prefetch the loop
already moved 6.4–6.6 TB/s at 2 waves × 4 loads and at 4–8 waves × 1 load. Add it when registers or LDS hold
occupancy low and each wave issues one or two loads per trip; with 4 or more loads per trip or 4 or more waves, time
both. A carried prefetch that copies the next buffer into the current one at the end of a rolled loop (`cur = nxt`)
makes the compiler wait `vmcnt(0)` before the copy every trip: it made no difference at 7 of 8 places (4.9% faster,
a small gain, at 8 waves × 4 loads). Alternate two buffers with the loop unrolled by 2 instead, and check the loop's
ISA for `vmcnt(0)`.

**The prefetch shape**: prologue preloads iteration 0 → `scf.for` carries the prefetched values → the
body unpacks current state and issues next-iteration loads **immediately** → epilogue consumes the
final carried values. **Carry everything** needed to materialize the next iteration: not just tensor
payloads but block-table entries, page IDs, scale values, running accumulators. Re-check the register
budget before adding buffers.

### Diagnose LDS from the trace, not from intuition

Three different problems that look alike and want different fixes:

| Signal | Problem | Fix |
|---|---|---|
| Stall on the `ds_read_*` / `ds_write_*` rows themselves, often with a large `s_waitcnt lgkmcnt` right after them | **bank conflicts** | swizzle or padding |
| `s_waitcnt lgkmcnt(0)` spikes right after `ds_write` while the `ds_write` rows themselves barely stall | **write-read latency exposed** | increase the distance |
| `s_barrier` dominates a reduce/broadcast region | **cross-wave serialization** | fewer barrier stages, cheaper cross-lane primitives |

When the `lgkmcnt` wait after LDS ops is the hotspot, check the `ds_*` rows for bank conflicts before treating the
wait as latency. *(field, E4)* On a gfx950 probe (HIP, 8 LDS ops then `s_waitcnt lgkmcnt(0)`, 4 and 16 waves/CU),
moving 32 independent `v_add_u32` before the wait made no difference under a bank conflict (64 lanes on one bank),
after `ds_write_b32` and after `ds_read_b32`. Without a conflict the same move made 8 `ds_read_b32` 1.13× faster but
made no difference after 8 `ds_write_b32`: a wait after writes alone has little latency to hide. More distance pays
for a read-to-use wait that is not conflicted; under a conflict, fix the layout.

**Do not treat all three as "a swizzle problem."** Use these metrics twice: before the rewrite to
classify, after the rewrite to confirm the targeted stall actually moved.

**gfx950 LDS: 160 KiB, 64 banks — but only `ds_read_b64` / `ds_read_b128` behave as 64 banks.** *(field, E5)* On a
HIP probe (8 LDS ops then `lgkmcnt(0)`, lane l at dword l·s, s = 16, 32, 64, 4 and 16 waves/CU), the extra time
over contiguous lanes at s = 32 was 0.46× that at s = 64 for `ds_read_b64` and 0.45–0.46× for `ds_read_b128`, but
1.00× for `ds_read_b32` and `ds_write_b32` / `b64` / `b128`, which conflict as on a 32-bank part; going from s = 32
to s = 16 halved the time at every width. A swizzle or padding that clears the conflicts of a wide read does not
clear them for the `ds_write` that fills the same buffer or for a `b32` read of it — **check swizzle masks and
padding per instruction width and direction; inherited ones are unverified.** With all 64 lanes on one bank, 8
`ds_read_b32` took 13.6× the contiguous time and 8 `ds_write_b32` 9.7× at 4 waves/CU (26.9× and 14.1× at 16).
Contiguous, 8 `ds_write_b128` took 2.4× as long as 8 `ds_write_b32` (54.1 against 22.8 µs), while `ds_read_b128`
took 1.4× `ds_read_b32` (23.1 against 16.3 µs). `ds_read2*`, `b96`, transpose reads and sub-dword ops were not
measured.

**Swizzle vs padding**: XOR swizzle when the access pattern is regular, read/write transforms can stay
consistent, and LDS headroom is tight. Padding when the swizzle math would hurt maintainability and a
small stride change breaks the pattern cleanly. **Either way, keep producer and consumer consistent —
a swizzled store with a linear load is a correctness bug, not a perf trade.**

**Increase write-read distance before adding structure.** If the stall is `lgkmcnt` right after
`ds_write`, first try moving independent work in between:

```python
# BEFORE: write immediately followed by barrier/read
lds_ptr.store(data, [offset])
fx.gpu.barrier()
value = lds_ptr.load([offset])

# AFTER: independent work before the synchronization point
lds_ptr.store(data, [offset])
next_offsets = compute_next_offsets()
next_data = buffer_ops.buffer_load(next_rsrc, next_offsets, vec_width=4, dtype=fx.T.f32)
fx.gpu.barrier()
value = lds_ptr.load([offset])
```

Do not insert work that depends on the just-written value. Extra LDS traffic before the wait helps only after
reads. *(field, E4)* On the same probe, 8 extra contiguous `ds_read_b32` under the same wait as 8 contiguous
`ds_write_b32` were 7.2% slower than giving them their own wait at 4 waves/CU and 2.1% slower at 16 (small: time it
at your shape); after bank-conflicting ops it made no difference; after 8 contiguous `ds_read_b32`, batching them
under one wait was 1.24× faster.

### Tier 3 — compute
- **MFMA selection** — the most efficient variant for the arch, via `flydsl.expr.rocdl`.
- **Software pipelining** — ping-pong buffers + scheduler barriers.
- **Scheduler tuning** — match `sched_mfma` group counts to the **actual** MFMA ops per iteration;
  verify `sched_dswr`/`sched_dsrd` timing. A hint table, copied or your own, is not reliably better or worse than
  none, and its counts do not predict its time: time it against no hints at every shape you serve before keeping
  it. *(field, E6)* On aiter's FlyDSL fp8 preshuffle GEMM (tiles 128×128×128, 64×256×128, 128×256×128 at M=N=16384
  K=4096, M=512 N=8192 K=8192 and M=512 N=2048 K=2048; 7 places), against no hints: the tile's own table was
  1.08–1.20× faster at 4 places, 2.2% and 3.5% faster at 2 (small gains that can differ by GPU), and took 1.08× the
  time on 64×256×128 at M=N=16384. A table copied from the next larger tile_m was 1.06–1.21× faster at 5 places,
  no different at 1 and took 1.09× the time at 1 (64×256×128, M=N=16384). One copied from the next smaller tile_m
  was 1.15–1.20× faster on 128×128×128 and 128×256×128 at M=N=16384, but at M=512 it made no difference or was
  2.6–7.3% slower (the 2.6% and 4.5% gaps are small ones that can differ by GPU). On 64×256×128 at M=N=16384 no hints was the fastest arm; the fastest arm at that shape was
  128×256×128 with the 64×256×128 table, 1069 µs against 1161 µs for the best arm without hints.
- **Loop unrolling** — expose ILP; merge loops over the same range.

### Tier 4 — parameters (lowest impact)
Block size, tile dimensions, unroll factors, `known_block_size` hints.

**Tune only after structure stabilizes.** Treat old tuning conclusions as **stale** after any
codegen-affecting refactor.

## Modification rules
- **Fusion**: you may create new `@flyc.kernel` functions, remove old ones, and modify the `@flyc.jit`
  wrapper to launch the fused kernel.
- **Everything else**: modify code inside `@flyc.kernel` functions and their kernel-internal helpers.
- The **entry point the harness calls** keeps its signature. The `@flyc.jit` launch wrappers behind it are
  internal: you may add, split or re-parameterize them, or pick one per shape inside the entry point.
- **Do not modify** the shared build system, global compilation flags, test harness, or benchmark framework.
  Per-kernel compile hints in your own kernel source (`flyc.compile` hints such as the `llvm_options`
  `amdgpu-kernarg-preload-count`, or `waves_per_eu`) are part of the kernel. *(field, E14)* On one FlyDSL bf16 GEMM
  n 1024, k 7168 (not in this book), kernarg preload 16 was 3.8% faster at m 8, 2.9% at m 16 and 2.2% at m 64, and
  made no difference at m 1 and m 128: gains this small can differ by GPU, so time it with and without at your shape.

## Correctness constraints — violations can fail silently

| Constraint | Why |
|---|---|
| **LDS limit** per `get_rocm_arch()` (gfx950: 163840 B; 163840 B runs, 163856 B does not) | exceeding it raises no Python exception at compile or launch *(field, E8)* (static or dynamic `SharedAllocator`, FlyDSL 0.5.0, 163856–262144 B): the kernel does not run and writes none of its outputs, so an output buffer that already holds a correct answer still passes a correctness check. Only stderr shows it (`hipErrorIllegalState` and LLVM's `local memory ... exceeds limit` for static LDS, `hipErrorInvalidValue` for dynamic). The next PyTorch GPU kernel raises `torch.AcceleratorError` once; after that the error is cleared and later torch ops, a GPU `torch.equal` on the stale buffer included, succeed. Eager event timing returns 6.0–6.3 ms per call whether the kernel runs or not (it times host dispatch); a graph timer whose cache flush is a torch kernel raises instead. Sum the LDS against the limit, preset outputs to a sentinel, and fail on the first `AcceleratorError` after the launch |
| aiter's preshuffle GEMM (`dbd8bf5`): `tile_m · tile_k · elem_bytes` a multiple of 4096 (256 threads × 16 B) | otherwise the A-tile copy truncates and computes on stale LDS with no error (S4, S5); FlyDSL 0.3.2's own copy raises `ValueError` (S5) |
| aiter's mixed MoE GEMM, both stages: `tile_k_bytes % 64 == 0` | raises `ValueError` (S6) |
| **fp8 `0x80` is NaN in the FNUZ encoding** — replace that one byte (compare and select), not a byte AND `0x7F`, which also turns every negative value positive | gfx950 is OCP, where `0x80` is −0 and `0x7F` / `0xFF` are NaN (S7); this applies when handling FNUZ-encoded data |
| f32→f16: **clamp to ±65504 first** | otherwise Inf |

**FlyDSL memory contracts**
- Legacy `buffer_ops.buffer_load` / `buffer_store` (now `kernels/common/buffer_ops.py`, not in the
  `flydsl` wheel) take offsets in **elements, not bytes.** Recompute address units whenever a rewrite
  changes dtype, packing or vector width.
- Packed FP8/INT4 reinterpreted through `dtype=T.i32` — divide byte addresses by the new element width.
- New or resized LDS goes into the kernel's `@fx.struct` storage; with `SharedAllocator(static=True)`
  the backend places the fields, so field order is not a layout you control.
- Legacy `SmemAllocator` kernels: `allocator.finalize()` must still run in the GPU module body, and
  `SmemPtr` views moved across loop/region boundaries need their cached view re-checked.

## Step 4 — validate

1. **Correctness first.** Never trade it for speed.
2. Confirm speedup across **all** tested shapes, not one. *(field, E15)* On one FlyDSL bf16 GEMM n 1024, k 7168 (not
   in this book), a kernel 1.34–1.36× faster than aiter's at m 1 and 1.04–1.06× at m 16 took 1.10× aiter's time
   at m 64 and 1.32× at m 256.
3. **Report speedup ratio AND absolute optimized time (ms), and compare a variant against the incumbent in the same
   paired timing call, not against a ratio from an earlier session.** *(field, E15)* With nothing changed,
   allocating the inputs after a 4 GiB filler moved the ratio against aiter's kernel from 1.36× to 1.34× at m 1 and
   from 1.06× to 1.04× at m 16 on the same GEMM, while the kernel's own time moved under 1% and a paired same-kernel
   control stayed within 0.1%. A change under 2% between sessions, in ratio or in absolute time, is no difference. A
   better ratio with an absolute time worse by more than that means the baseline shifted, not that the kernel
   improved — **treat such an absolute regression as a failure even when the ratio looks better.**
4. For structural rewrites, dump with `FLYDSL_DUMP_IR=1` and inspect the relevant `.mlir` stage plus
   `final_isa.s`.
5. **Verify the specific effect you wanted**: `scf.for` survived tracing, wide loads stayed vectorized,
   the MFMA variant matches dtype/arch, the loop shape reflects the intended schedule.
6. **If the generated form did not change, the optimization did not land** — no matter how right the
   Python looks.
7. If the speedup is marginal or the absolute time regresses, move to the **next structural strategy**
   rather than re-tuning the same approach.

## Common mistakes
- Starting from scheduler constants before proving the bottleneck.
- Copying tile sizes from another kernel without checking work decomposition.
- Multi-stage LDS buffering that destroys occupancy.
- Treating every LDS issue as a swizzle problem instead of checking wait distance.
- Overfitting to one benchmark shape.
- Assuming a trace/ISA pattern from another repository matches this kernel.

## Key APIs
- Device kernel `@flyc.kernel` · host launcher `@flyc.jit`
- Control flow: `range_constexpr()` · `range(...)` · `range(..., init=...)` · `const_expr()`
- Intrinsics: `flydsl.expr.rocdl` — MFMA, exp2, rcp, `sched_barrier`, `sched_mfma`
- Shared memory: `fx.SharedAllocator` over an `@fx.struct` (legacy: `SmemAllocator` / `SmemPtr`)
- Types: `T.f16`, `T.bf16`, `T.f32`, `T.i32`, `T.vec(...)` from `flydsl.expr.typing`
- Buffer ops: `fx.rocdl.make_buffer_tensor`, `fx.make_copy_atom`, `buffer_ops.buffer_load`/`buffer_store`
- IR/ISA: `FLYDSL_DUMP_IR=1`, `FLYDSL_DUMP_DIR=...`, `final_isa.s`
- Autotune: `flydsl.autotune.autotune`, `Config`, `do_bench`

## Related
`../../gemm/INDEX.md` (dense-GEMM package) ·
`../guides.md` § flydsl-kernel-authoring (first-time authoring) ·
`../debug-flydsl-kernel.md` (correctness bugs)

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
