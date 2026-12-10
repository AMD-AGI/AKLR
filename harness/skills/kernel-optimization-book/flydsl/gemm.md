---
title: "GEMM in FlyDSL: the FlyDSL side of the gemm/ cards"
kind: topic
ops: [gemm]
dtypes: [fp8, mxfp4, mxfp8, bf16, fp16]
regimes: [all]
gens: [gfx950, gfx942]
flydsl: 0.3.2
basis: "measured N=3 for the marked statements (CUDA-graph kernel time with the cache flushed, host time per call, IR or ISA, or values read back, on FlyDSL 0.5.0, run again on a second GPU); the rest read from FlyDSL v0.3.2, aiter and Primus-Turbo source; Unverified records are field records"
sources:
  - ROCm/FlyDSL@dd8373349:kernels/gemm/
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_2stage_a16wmix/
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/gpu.py:157
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py:99
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py:59
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/universal.py:266
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/cdna4.py:42
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/jit_function.py:1414
  - ROCm/FlyDSL@dd8373349:python/flydsl/compiler/kernel_function.py:367
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/splitk_hgemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/gemm_kernels.py
  - ROCm/aiter@dbd8bf5:aiter/tuned_gemm.py
  - ROCm/aiter@dbd8bf5:csrc/gemm_a16w16/gemm_a16w16_tune.py
  - cases/a8w8_n4096_k_sweep.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bf16_n3648_k7168_tile_classes.md
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_ring_refill_barrier.md
  - cases/bf16_small_m_column_strip.md
  - cases/biased_topk_eager_host_time.md
  - cases/bmm_bf16_one_launch.md
  - cases/fp8_paged_mqa_logits.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/mla_cprr_split_kv.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# GEMM in FlyDSL

The FlyDSL side of the `../gemm/` cards: which FlyDSL calls to use, what FlyDSL's compiler does with them, and how
FlyDSL's, aiter's and Primus-Turbo's FlyDSL GEMMs behave when you call or tune them. Each section is named after the
card section it serves (`mainloop §8` is § 8 of `../gemm/mainloop.md`); read the card for the mechanism.

"PS" is FlyDSL's `kernels/gemm/preshuffle_gemm.py` and "A16" its `kernels/gemm/gemm_a16w16_gfx950.py` (v0.3.2).
"GH", "FP8" and "FP4" are Primus-Turbo's `utils/gemm_helper.py`, `gemm/gemm_fp8_kernel.py` and
`gemm/gemm_mxfp4_kernel.py` under `primus_turbo/flydsl/` at main `7615a5a2`. In the small_m sections "aiter's generic
kernel" is the baseline aiter's `aiter/ops/flydsl/kernels/splitk_hgemm.py` and "the catalog" the configurations its
tuner enumerates (`get_flydsl_splitk_hgemm_kernels`, `aiter/ops/flydsl/gemm_kernels.py:589`); bare paths there are
files of the baseline aiter. Measured numbers are on FlyDSL 0.5.0 with aiter 0.1.30, whose
`aiter/ops/flydsl/kernels/` copies of PS and A16 ran (line numbers differ from v0.3.2's).

## Route here when

- A card of `../gemm/` ends a section with "In FlyDSL: `../flydsl/gemm.md` § …".
- You need the map of FlyDSL's and Primus-Turbo's GEMM kernels (§ INDEX Kernel map) or the FlyDSL API facts the
  GEMM package relies on (§ INDEX FlyDSL version).

## INDEX Kernel map

### FlyDSL v0.3.2, `kernels/gemm/`

| File | dtype / layout | Loop design | Entry point |
|---|---|---|---|
| `preshuffle_gemm.py` | fp8, int8, fp16, bf16; per-row × per-column scales; B preshuffled; optional bias + ReLU/SiLU/GELU | 4 waves along N; A through a 2-stage LDS ping-pong, B straight to VGPR; `hot_loop_scheduler` hints; optional A DMA into LDS (`use_async_copy`, gfx950) | `compile_preshuffle_gemm` (:108) |
| `gemm_a16w16_gfx950.py` | bf16, fp16; NN, NT, TN, TT | `m×n×k` waves, A and B by async DMA, `stages` deep, CShuffle store, split-K by atomics | `gemm_a16w16` (:1283) |
| `fp8_gemm_8wave.py` | fp8, row-wise scales; NT; B plain or preshuffled | 8 waves (512 threads), 8 LDS buffers (A/B × cur/next × two halves) | `compile_fp8_gemm_8w` (:148) |

The rows of `fp8_gemm_4wave.py`, `fp4_gemm_4wave.py` and `mxfp4_preshuffle.py` are under § Unverified records.
Shared helpers: `kernels/common/mma/` (`mfma_preshuffle_pipeline.py`, `mfma_epilogues.py`). None handles a K tail: K
must be a multiple of the K tile. aiter's own FlyDSL GEMMs: entry points and split-K reductions in
`kernels/flydsl_kernel_library.md`, arguments in `kernels/flydsl_knob_space.md`.

### Primus-Turbo main `7615a5a2`, `primus_turbo/flydsl/`

| File | dtype / layout | Loop design | Entry point |
|---|---|---|---|
| `gemm/gemm_fp8_kernel.py` | fp8 E4M3/E5M2, per-tensor scale; NT, NN, TN; bf16/fp16 out; K ≥ 129 | 8-wave pipeline; NT and NN race it against the 4-wave whole loop once ⌈K/128⌉ ≥ 16 (NN: K % 128 = 0), TN takes that loop where supported (FP8:3134, 3218, 3502) | `gemm_fp8_tensorwise_flydsl_kernel` (:3448) |
| `gemm/gemm_mxfp4_kernel.py` | MXFP4 (E8M0 per 32) NT; fused GLU/dGLU + MXFP4 quant variants | 4-wave whole loop, VGPR-direct scales, folded C store | `gemm_mxfp4_flydsl_kernel` (:4351); `preshuffle_mxfp4_scales` (:4877) |
| `gemm/gemm_mxfp8_kernel.py` | MXFP8 NT | 8-wave pipeline, packed scales, tail-round split-K | `gemm_mxfp8_flydsl_kernel` (:985) |
| `gemm/gemm_bf16_kernel.py` | bf16/fp16 NT/NN/TN tile bodies (no dense bf16 entry point; these tiles serve other Turbo kernels) | 8-wave, 16x16x32 MFMA, transpose reads | `gemm_bf16_tile` (:721) |
| `utils/gemm_helper.py` | shared | G2S/S2R loaders, MFMA wrappers, store classes, XCD remaps, timing | — |
| `utils/gemm_epilogue_helper.py` | shared | fused activation and quantization epilogues | — |
| `utils/prims.py` | shared | `readfirstlane`, unsigned index math, wave scans | — |

Turbo adds fp8 NN/TN, K tails without a padding copy (fp8 at any K ≥ 129, MXFP4 at K % 64 == 0, MXFP8 at
K % 128 == 0 and K ≥ 256), a whole-loop inline-asm design, a per-shape race inside the entry point, and fused
GLU/dGLU + MXFP4-quantization epilogues. FlyDSL ships a general `flydsl.autotune` decorator; its GEMM kernels take
the configuration from the caller.

Constants in both code bases (tile and preload tables, wait counts, adoption margins, L2 and burst thresholds)
were tuned on specific shapes. Reuse the mechanism and re-derive the number.

## INDEX FlyDSL version

All API statements here are for FlyDSL v0.3.2. Turbo main `7615a5a2` pins `flydsl==0.3.4.1` (§ Unverified records).
- The raw buffer helpers (`create_buffer_resource`, …) are not in the wheel (FlyDSL repo
  `kernels/common/buffer_ops.py`; Turbo vendors `utils/buffer_ops.py`). In the wheel,
  `rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ptr, num_records_bytes))` turns an `fx.Pointer` into the raw resource
  the `rocdl.raw_ptr_buffer_*` wrappers take.
- Kernel attributes in `value_attrs` (`amdgpu-agpr-alloc`, …) go under `"llvm.passthrough"`; a bare `"passthrough"`
  key is silently dropped (§ mainloop §4).
- `rocdl.s_waitcnt` takes a raw bitfield or `s_waitcnt(vmcnt=…, lgkmcnt=…)`. `rocdl.asyncmark()` and
  `wait_asyncmark(n)` pair with `cdna4.BufferLoadAsyncLDS*`.
- An `aux` that is neither an `int` nor an MLIR attribute (such as `fx.Int32`) is silently replaced by `None`
  (§ epilogue §5). A closure-captured Python dict is not in the JIT cache key (`debug-flydsl-kernel.md` § What the
  cache key sees).

## workflow Step 0 — reference kernels as a source of parts

- A reference kernel gives structure only for its regime: FlyDSL's 8-wave and fp8 4-wave GEMMs default to 256×256
  tiles and need K a multiple of the K tile; Turbo's target large M. For M ≤ 256 start from `../gemm/small_m.md`.
  Time a port's first correct build at your sizes against the baseline; if slower, change the structure before
  tuning (`../SKILL.md` § How to look things up).
- What each offers: § INDEX Kernel map above. Both run on FlyDSL v0.3.2 (Turbo's dense GEMM entries: § INDEX FlyDSL
  version).

## grid_pricing §10 Persistent tiles per workgroup

The start delay on half of each XCD's workgroups is `rocdl.s_sleep(n)` before the first fill.

## mainloop The baseline: FlyDSL's 2-stage ping-pong (`preshuffle_gemm`)

- PS's `hot_loop_scheduler` spreads the loads over the MFMAs with `rocdl.sched_vmem` / `sched_dsrd` / `sched_dswr`
  / `sched_mfma` groups whose counts come from the tile (§ schedule_and_locality §3). `use_async_copy` moves A
  global→LDS by DMA (gfx950 only).
- FlyDSL's 8-wave and fp8 4-wave kernels default to 256×256 tiles; `fp4_gemm_4wave.py` fixes 256×256.
- The default is not the tile to keep. Count ⌈M/256⌉·⌈N/256⌉ against the 256 CUs: on aiter's 8-wave fp8 kernel a
  128×256 tile took 1.25–1.28× the 256×256 time at 256 to 1024 tiles, and 0.77–0.82 of it at 32 to 128 tiles
  *(field, E27)*. Between 128 and 256 tiles race both.

## mainloop §1 Two large-tile loop designs — race them, do not pick by rule

FlyDSL's `fp8_gemm_8wave.py` is the 8-wave structure; `fp8_gemm_4wave.py` and `fp4_gemm_4wave.py` the 4-wave design
(2×2 waves, 8-buffer depth-2 LDS ping-pong, one inline-asm block per MFMA to keep the accumulator in AGPRs).
Buffering differs between 4-wave kernels (aiter's int8 `gemm_a8w8_int8_4wave.py` double-buffers A and B in four LDS
arrays *(field, E28)*): read the file you start from.

At 256×256 tiles that int8 4-wave GEMM took 0.885 of aiter's fp8 8-wave GEMM's time (a different kernel and
dtype, equal MFMA rate) at 8 K steps per tile and 0.948 at 32,
no difference at 128 tiles *(field, E28)*. The widest gap was at the fewest K steps per tile: race both designs at
your shape.

## mainloop §2 The 8-wave pipeline (FP8 `_compile_dense_nt`)

- **K loop.** `for k in range_constexpr(K_ITERS - 2)` (FP8:264) unrolls at trace time, so code size grows with K.
- **LDS.** One `@fx.struct` with eight `fx.Array` fields (FP8:134-142), allocated with
  `fx.SharedAllocator().allocate(...).peek()`.

## mainloop §3 The 4-wave whole loop: one inline-asm region for all of K

The asm string is generated in Python and passed to one `_llvm.inline_asm` call; results come back through
`llvm.extractvalue` on a struct return type. FlyDSL's `fp4_gemm_4wave.py` runs its K loop as a runtime
`range(2, K_ITERS - 2, UNROLL, init=...)` with a `range_constexpr(UNROLL)` body, 2 or 4 steps deep (:652, :913,
:937).

## mainloop §4 Register plan and inline-asm constraints

**Setting `amdgpu-agpr-alloc` and friends.** Turbo passes these through `value_attrs` (`make_value_attrs`, GH:1580).
Put them under `"llvm.passthrough": [[name, value], ...]` in the kernel call, `my_kernel(…, value_attrs=…)`, which
attaches them to the `gpu.func` (`python/flydsl/compiler/kernel_function.py:367`; :368 in 0.5.0). In
`.launch(value_attrs=…)` (`:445`) they are lost at `convert_fly_to_rocdl`, and a bare `"passthrough"` key is lost at
`convert_gpu_to_rocdl`, with no error: the build is the default one *(field, E11)*. To see whether an attribute
arrived, read the `attributes #` line of the dumped LLVM IR (`FLYDSL_DUMP_IR=1`, § mainloop §10), not the register
counts, which move only when the allocator has to *(field, E11)*.

- A forced split costs time: `amdgpu-agpr-alloc=192` on a 256×384 tile took 12.1× the default build's time
  *(field, E11)*. Time a register plan taken from a kernel tuned under another one before keeping it.
- `rocdl.flat_work_group_size` in `.launch(value_attrs=…)` adds nothing: `amdgpu-flat-work-group-size` is already set
  from `known_block_size` *(field, E11)*.

## mainloop §5 MFMA atom choice

- On gfx950, PS switches fp8 to the 16x16x128 form when `tile_k % 128 == 0` (`use_mfma_scale_128`, PS:159).

## mainloop §6 K tails inside the kernel

FlyDSL's shipped kernels require K to be a multiple of their K tile.

## mainloop §7 Occupancy and allocation knobs

The fp8 4-wave whole loop gets `waves_per_eu=1` and the full register file from `make_value_attrs(1, 0, "256,256")`
(FP8:1992); the MXFP4 one passes `amdgpu-agpr-alloc=256` under `llvm.passthrough` (FP4:3095).

A fully unrolled K loop is a `range_constexpr` loop; a `range()` stays a runtime `scf.for`
(`debug-flydsl-kernel.md` § The three loop forms).

The opaque copy of the thread id that kept a second loop body's lane values out of the first loop's live range
(`../gemm/mainloop.md` §7) is an inline-asm move with side effects, made after the first loop:
`fx.Int32(llvm.InlineAsmOp(T.i32, [fx.Int32(tid).ir_value()], "v_mov_b32 $0, $1", "=v,v", has_side_effects=True).result)`.

## mainloop §8 FlyDSL's own GEMM kernels (v0.3.2): what to know when calling or tuning them

Neither PS nor A16 handles a K tail: K/split_k must be a multiple of the K tile; PS refuses a tail with a
`ValueError`, A16 with an `assert` *(field, E20)*. With split-K, A16 hands out whole K tiles unevenly when
split_k·block_k does not divide K. A16's `gemm_a16w16()` falls back to 256×256×64, 2 stages, 2×4×1 waves and
half-tile interleave on (`make_gemm_a16w16_gfx950_param()` defaults interleave to off). PS and the MXFP4 kernels need
B pre-shuffled on the host; A16 takes B row- or column-major (preshuffled for bf16 NT without split-K); the fp8
4-/8-wave kernels take either (`b_preshuffled`).

| Kernel | dtypes | Loop | Notes |
|---|---|---|---|
| PS `compile_preshuffle_gemm` | fp8, int8, fp16, bf16 | 4 waves along N; A through LDS, pre-shuffled B straight to VGPR | per-row × per-col scales; `use_async_copy` is gfx950-only |
| A16 `gemm_a16w16` | bf16, fp16 | `m×n×k` waves (default 2×4×1), async DMA (`BufferLoadAsyncLDS128b`) for A and B, `stages` deep | split-K by atomics, not bitwise reproducible *(field, E20)*; `group_m` XCD swizzle; half-tile interleave |
| `fp8_gemm_8wave.py`, `fp8_gemm_4wave.py` | fp8 (row-wise scales) | the 8-wave pipeline of `../gemm/mainloop.md` §2 / a 4-wave per-MFMA-asm loop | NT only, `K % 128 == 0` |

The rows of `fp4_gemm_4wave.py` and `mxfp4_preshuffle.py` are under § Unverified records.

- **A16 split-K trades reproducibility for speed:** split_k 4 and 8 gave 10 different bit patterns in 10 calls;
  split_k 4 took 0.305 of the unsplit time *(field, E20)*. Use split_k 1 where the output must be reproducible.
- **PS tile algebra.** `tile_K_perm = 128 if mfma_scale else (64 if 8-bit else 32)` (PS:171; :214 in aiter's copy),
  `mfma_scale` being fp8 on gfx950 with `tile_k % 128 == 0`. Four waves split N, two at `tile_n = 32`. aiter's copy
  needs no 4096-B multiple: 16×64×128 (2048 B) ran correctly, 16×64×64 raised a layout "profile mismatch"
  `ValueError` *(field, E21)*. Check a new tile against a reference, not a byte rule.
- **PS waits.** `rocdl.s_waitcnt(num_b_loads)` passes a raw bitfield: `s_waitcnt(8)` emits
  `vmcnt(8) expcnt(0) lgkmcnt(0)`. In your own code write `rocdl.s_waitcnt(vmcnt=n)`.
- **PS scheduler hints.** `sched_group_barrier` groups spread VMEM reads (mask `0x020`), DS reads and DS writes over
  the MFMAs. Without `preload=`, 8-bit tiles on gfx950 look up `_TILE_PRELOAD_TABLE` (PS:19); every other dtype or
  tile gets `(0, 0)`.
- **PS epilogue.** Ragged M is bounded by the descriptor (`max_size=False, num_records_bytes=...`), not a predicate.
- **A16 waits** with `rocdl.asyncmark()` / `rocdl.wait_asyncmark(stages-2)` around `cdna4.BufferLoadAsyncLDS128b`,
  counting DMA groups instead of `vmcnt`: the in-DSL alternative to hand-written waits.
- **Configuration space:** the entry-point signatures in § INDEX Kernel map; aiter's tuned rows for its own bf16
  GEMM are in `../gemm/small_m.md` §7.

## mainloop §10 Reading the ISA

`FLYDSL_DUMP_IR=1` writes every pass to `<FLYDSL_DUMP_DIR or ~/.flydsl/debug>/<kernel>/` (on 0.5.0, `00_origin.mlir`
to `22_final_isa.s`). It skips the disk-cache lookup, so each process with it on compiles again and dumps. It is read
at compile time: set after the kernel's first launch in the process, it writes nothing *(field, E22)*. The binary runs
at the plain build's speed, but the first call costs host time (333 against 179 ms): keep it off for wall-clock or
first-call timing *(field, E22)*. `COMPILE_ONLY=1` compiles and writes the cache artifact without launching;
`FLYDSL_COMPILE_ONLY=1` is ignored *(field, E22)*.

## datapath §1 Allocating LDS

Declare the buffers as an `@fx.struct` of `fx.Array` fields and allocate them with
`fx.SharedAllocator().allocate(Storage).peek()` (PS:214, 283). With the default `static=True` each field becomes its
own LDS global placed by the backend (`expr/gpu.py:157`): field order is not a layout you control, and a field an
ablation arm stops using is pruned, which moves the others (§ correctness §5). An epilogue that reuses the operand
buffers declares them as an `@fx.union` (A16's `SharedStorage`). `SmemAllocator` / `SmemPtr` are legacy.

## datapath §2 Swizzle at 16-byte granularity, composed into the layout

- PS composes the swizzle into the LDS view:
  `fx.make_composed_layout(fx.static(fx.SwizzleType.get(bits, base, bits)), ordered_layout)`, with
  `bits = log2(k_blocks16)` and `base = log2(elements per 16 B)`, so writer and reader agree by construction; the DMA
  path applies the same `k ^ ((m % k_blocks16)·elems_per_16b)` by hand (PS:379).
- The bf16/fp16 sync path keeps the fixed `fx.SwizzleType.get(3, 3, 3)` (`Swizzle<3,3,3>`, PS:302), the card's E1.

## datapath §3 Bank conflicts: compute the floor, then measure

FlyDSL's `Vector.load` passes no alignment, so the read carries only its element's alignment
(`language/limits.md` § Unclassified has the lowering, the fix and its bank-conflict cost).

## datapath §4 Waits around LDS

- `fx.gpu.barrier()` lowers to a release fence, `s_barrier` and an acquire fence; in the ISA the release fence is an
  `s_waitcnt lgkmcnt(0)`: it waits for the wave's `ds_*` operations, not for global stores or inline-asm DMA fills (`vmcnt`).
- A bare `s_barrier` drops that `lgkmcnt(0)`: the LDS reads it no longer waits for must stay off the slots refilled
  after it (one spare ring slot per operand). Without the spare slot a bf16 GEMM was correct at K=1536 and wrong at
  K=7168 *(field, E9)*: test a barrier change at more than one K. With it the bare barrier bought nothing
  *(field, E9)*. Keep `gpu.barrier()` unless your ISA shows its fence waiting on something it need not.
- A ring barrier written as one `llvm.InlineAsmOp`, `f"s_waitcnt vmcnt({n})\n\ts_barrier"`, waits for the DMA only:
  where the next `issue` refills the slot just read, write `f"s_waitcnt vmcnt({n}) lgkmcnt(0)\n\ts_barrier"`
  (`../gemm/datapath.md` §4).
- `cdna4.BufferLoadAsyncLDS*` with `rocdl.asyncmark()` / `wait_asyncmark(n)` is the in-DSL alternative (A16).

## datapath §5 Global → LDS DMA

- `fx.rocdl.BufferCopyLDS128b` (PS's `dma_a_to_lds`) is compiler-tracked: the compiler inserts the `vmcnt` wait
  before the staged data is read (`../gemm/datapath.md` §4). For `fx.rocdl.cdna4.BufferLoadAsyncLDS128b` (A16) it
  does not: close groups with `rocdl.asyncmark()` and wait with `rocdl.wait_asyncmark(n)` (`expr/rocdl/cdna4.py:42-55`).

**How Turbo issues the DMA** (`G2SLoader`, GH:305-386):
- One `fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)` per 16 B per lane.
- The per-lane global offsets are a trace-time list of traced values from the lane and wave ids
  (`compute_global_swizzle`, GH:234-253).
- The wave-uniform K offset rides the SGPR `soffset`: `fx.copy(atom, src, dst, soffset=...)`. The ISA's raw range
  check leaves `soffset` out (gfx950's counts it, `../hardware/gfx950/memory_and_sync.md` §2.3): an offset that
  can run past the tensor goes into the slice, `fx.slice(src, (None, lane_off + pass_off))`.

## datapath §7 Prefetch inside the K loop

Carry the prefetched values through the loop: with `range(..., init=[...])` only yielded values persist; a plain
`range()` carries every name the body reassigns (`debug-flydsl-kernel.md` § The three loop forms).

## datapath §8 Buffer descriptors: per-tile i64 rebase, pinned to SGPRs

- Pass tensors at their full rank: a flat view of more than 2³¹ elements overflows the int32 shape pack.

## datapath §10 Operand layout: preshuffle or permute in the fill; keep rows on cache lines

FlyDSL's MXFP4 kernels take B as `shuffle_weight_w4(b, 16)` and the scales as `shuffle_scale_w4`.

## datapath §11 MX scales

Turbo's host call is one `@flyc.jit` stub that launches the preshuffle kernel and then the GEMM
(`build_preshuffle_ab_kernel`, GH:2115-2122, 2262). A caller that reuses weights can preshuffle their scales once
with `preshuffle_mxfp4_scales` (FP4:4877).

## datapath §12 Block scales: one fp32 per 128 of K, per row of A and per 128 columns of B

The scalar S_b load is `s_buffer_load_dword` in an inline-asm op with SGPR outputs (`=&s`), not the buffer-load helper
with `is_scalar=True`, through which, per aiter's block-scaled 8-wave kernel's comment, LLVM adds wait counts and the
kernel slows (S1). An inline-asm load gets no compiler wait: put `s_waitcnt lgkmcnt(0)` before the first use of the
SGPR (`../hardware/gfx950/memory_and_sync.md` §1).

## schedule_and_locality §2 Tile order across XCDs

**FlyDSL's kernels expose the order as an argument:** `xcd_swizzle` in PS (`xcd_remap_bx_by`), `use_xcd_remap` in
`fp8_gemm_4wave`, `group_m` (`BlockSwizzle`) in A16, which falls back to the plain order when `group_m` is 0 and for
grids under 256 workgroups or not a multiple of 8 (`kernels/gemm/gemm_a16w16_gfx950_utils.py:105, 123`).

- FlyDSL's own `_xcd_swizzle` (`kernels/gemm/fp8_gemm_4wave.py`) remaps only grids of ≥ 4·256 workgroups, a multiple
  of 8. Do not copy that gate: on a FlyDSL fp8 GEMM with B far over the L2 the remap beat linear order at every grid
  from 200 workgroups up (linear took 1.08–1.12× on the 8-wave path *(field, E29)*, up to 1.68× on the 4-wave path
  *(field, E30)*), and made no difference at a single M tile *(field, E30)*. Turn the remap on once the grid has more than one M tile
  per N column.

## schedule_and_locality §3 Scheduling hints and fences

FlyDSL's helpers are thin wrappers over `sched_group_barrier`:

| Helper | Mask | Classes |
|---|---|---|
| `rocdl.sched_mfma(n)` | `0x008` | MFMA/WMMA |
| `rocdl.sched_vmem(n)` | `0x020` | **VMEM reads only** |
| `rocdl.sched_dsrd(n)` | `0x100` | DS reads |
| `rocdl.sched_dswr(n)` | `0x200` | DS writes |

The fence is `rocdl.sched_barrier(mask)`, which takes the int mask (`expr/rocdl/__init__.py:142`).

**FlyDSL's `hot_loop_scheduler` is the reference use.** PS builds one hint table per tile: on gfx950 it spreads the
LDS reads evenly over all MFMAs; the VMEM loads left after the preload are spread evenly only when there are at least
as many as MFMAs, otherwise one after each of the first MFMAs (PS:454-460; `guides.md` § gemm-optimization (FlyDSL's
§5.5)). `preload=(dsrd, dvmem)` sets how many go ahead of the first MFMA (PS:439-494); on the sync path the LDS writes
all land after the last MFMA *(field, E31)*.

The table is not a default to keep: at M=N=K=4096 no hints (`enable_scheduler=False`) took 1.24× the table's time on
an fp8 tile and 0.92 of it on a bf16 tile *(field, E31)*. Time both on your tile.

**Race LLVM's scheduler per tile** (`../gemm/schedule_and_locality.md` §3):
`flyc.compile[{"llvm_options": {"amdgpu-sched-strategy": "iterative-ilp"}}]`.

## schedule_and_locality §7 Accumulators, descriptors and large operands

- **Accumulators.** `fx.gemm` (`expr/primitive.py:1114`) leaves their placement to the compiler; for a tile wider
  than the AGPR file place them yourself (`../gemm/mainloop.md` §4).
- **Ragged edges.** `fx.rocdl.make_buffer_tensor(t)` defaults to `max_size=True` (`num_records = 0xFFFFFFFF`, no
  masking). Pass `max_size=False` or `num_records_bytes`, derived from traced values (`debug-flydsl-kernel.md`
  § What the cache key sees).

## epilogue §3 Store classes, from free to expensive

PS stores directly and can fuse a per-N bias with ReLU/SiLU/GELU (`epilogue=`); A16 and
`kernels/common/mma/mfma_epilogues.py` carry the CShuffle store. The cross-lane swaps are
`rocdl.permlane16_swap` and `rocdl.permlane32_swap`.

FlyDSL's buffer stores (`BufferCopy16b`, `rocdl.raw_ptr_buffer_store`) emit no `buffer_store_short_d16_hi`: each high
bf16 half costs one `v_lshrrev_b32` *(field, E23)*. A plain global view (`UniversalCopy16b`) emits
`global_store_short_d16_hi` but pays 64-bit address arithmetic. Neither cost showed in time *(field, E23)*, and an
element-by-element epilogue may have no shift at all: read your own epilogue's ISA before counting either.

## epilogue §5 Cache policy on the store

- **Pass cache-policy bits (`aux`) as a Python int.** `rocdl.raw_ptr_buffer_load`, `raw_ptr_buffer_load_lds` and the
  buffer atomics replace any other `aux` with `None`, without an error (`python/flydsl/expr/rocdl/__init__.py:663-819`):
  a traced value there silently means "default policy".

## epilogue §6 Bounds without per-column masks

FlyDSL applies `mask=` after the element→byte multiply, as `select(mask, off, 0x7FFFFFFF)`.

## epilogue §7 beta = 1 (accumulate into C)

Compiling runs the kernel once, which would accumulate into the caller's C twice (`compile_with_scratch_out`,
GH:86-95).

## small_m §3 Grid size at small M

aiter 0.1.30's tuner (`gemm_a16w16_policy.get_flydsl_a16w16_configs`) has no `tile_m` cap at `max(M, 16)`: at every M
from 1 to 104 some candidate covers M in one block *(field, E24)*.

One M block pays only with the grid held equal: count tiles × split_k against the 256 CUs. On aiter's ft bf16 kernel
one M block at split_k 1 took 1.08–1.49× the time of `tile_m` 16; with split_k = ⌈M/16⌉, the same grid, it was
1.37–1.98× faster *(field, E25)*. At small M fill the grid with split-K, not M blocks (these configurations compare
structures; each was slower than aiter's tuned kernel).

## small_m §4 Split-K

- Split-K must divide K, each split must be whole `tile_k` steps and hold at least `stages` of them; the catalog
  offers 1–13 (`gemm_kernels.py:80-81, 216-226`; `splitk_hgemm.py:155`).
- `stages > 2` also needs `B_TO_LDS=True` (`splitk_hgemm.py:949`), and 1–13 is the tuner's cap, not the kernel's:
  split 14 built, was correct and beat split 7, while split 28 with tile_k 128 took 1.51× split 14's time
  *(field, E32)*: keep tile_k 256 and stop at the stages floor. Near one round of 256 CUs, split-K 2 with tile_k 128 took
  1.32× the unsplit tile_k-256 kernel's time *(field, E32)*.
- aiter 0.1.30's gfx950 FT kernel (`flydsl_hgemm`) lifts the first two rules (the floor is `stages − 1` tiles per
  split); its accuracy falls with depth, SNR 46.6 dB at split 3 to 37.5 dB at 112 *(field, E32)*.
- **A 256-tile cap refuses split-K on larger grids** at launch (`gemm_kernels.py:712-724`); the tuner drops split-K
  candidates above 128 tiles (`csrc/gemm_a16w16/gemm_a16w16_tune.py:753`).

## small_m §6 Memory-side knobs

- **B's cache policy cannot be raced in aiter's generic kernel**: its global→LDS copy is inline asm with `sc0`
  fixed (`splitk_hgemm.py:542-557`). It has no XCD band remap (`swizzle_for_cache_reuse`, `splitk_hgemm.py:353-357`)
  and does not skip A rows past M: it clamps them to row 0 and loads them (`splitk_hgemm.py:512-519`).
- **Preload the leading kernel arguments into SGPRs**: `flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": <n args>}}]`;
  the dumped ISA then shows `.amdhsa_user_sgpr_kernarg_preload_length` > 0.
  - The count is in kernel arguments from the first; the length is in SGPRs, two per 8 B pointer, and preloading
    stops at the first argument that is not a plain pointer *(field, E12)*. A count of 16 is safe; read the length.
  - Pass the operands as `fx.Pointer` (`from_c_void_p`): a raw `torch.Tensor` lowers to a pointer plus a layout
    struct, so only the first pointer is preloaded.
  - Or pass static-layout tensors, `flyc.from_torch_tensor(t, assumed_align=16)`: all operands preloaded, yet no time
    changed on a GEMV *(field, E12)*. Expect a gain only where the wait for the kernel arguments is on the critical
    path (`../patterns/launch_floor_small_m.md`), and time it.
  - **Not in aiter's bf16 GEMM kernels**; its FlyDSL MoE helpers set it, as do `../cases/bf16_small_m_column_strip.md`
    and `../cases/bf16_k4096_splitk_hgemm.md`.

## small_m §7 aiter's tuned table at small M

- **A row whose kernel name the catalog cannot parse falls through** to the next padded-M row or the default, with
  only logged warnings (`tuned_gemm.py:163-185`). aiter 0.1.30 parses only
  `flydsl_hgemm_a{dt}_w{dt}_{out}_t{bm}x{bn}x{bk}x{stages}_ks{s}_w{mw}x{nw}x{kw}_bias{0|1}_ktail0_gm{g}[_stg{n}][_bnt]_p{policy}_{gfx}`
  names (`_HGEMM_KERNEL_RE`, `aiter/ops/flydsl/gemm_kernels.py`); an older `flydsl_gemm{stages}_..._split_k{s}_...`
  name, or `ktail1`, falls through *(field, E26)*. The gfx tag is not compared with the GPU. With FlyDSL not
  importable the lookup raises `ModuleNotFoundError` *(field, E26)*. The default it lands on took 1.11–1.73× the tuned
  row's time *(field, E26)*: match a copied row against the pattern, or re-tune.
- **Tuner filters can delete the winner silently**: the `tile_m ≤ max(M, 16)` cut, `tile_n` having to divide N, the
  128-tile cap on split-K (`csrc/gemm_a16w16/gemm_a16w16_tune.py:740-755`). Read the candidate count the tuner logs
  before concluding "no candidate".

## wait_free_fold How to write it

The wait before a split counts in is `rocdl.s_waitcnt(vmcnt=0)` then a barrier; the arrival is
`llvm.atomicrmw(add, …, syncscope="agent")`, which returns the old count (`../gemm/wait_free_fold.md`). A launch tag
reads the dispatch id and queue pointer with `llvm.call_intrinsic` (the fold of `../cases/k3_bf16_splitk_narrow_n.md`
§1). Here `llvm` is `flydsl._mlir.dialects.llvm`, `ir` is `flydsl._mlir.ir` and `T` is `flydsl.expr.typing.T`.

*(field, E10)* The dispatch id is the same in every workgroup of a launch, but counts packets on an HSA queue, not
launches of your kernel (ids are not consecutive), and streams share queues, so two streams can read the same id:
put queue bits in the tag (`../gemm/wait_free_fold.md` § Cost and risk). The counter's swap is
`llvm.cmpxchg(ptr, expected, new, llvm.AtomicOrdering.monotonic, llvm.AtomicOrdering.monotonic, syncscope="agent", alignment=8)`
on an `!llvm.ptr<1>`; `llvm.ExtractValueOp(T.i64, res, [0])` is the word found and `[1]` an `i1`, 1 when it swapped
*(field, E10)*. A raw buffer store with `sc0 sc1` takes `aux=ir.IntegerAttr.get(T.i32, 17)`: the generated
`RawPtrBufferStoreOp` raises `TypeError` on a Python int (the load wrapper takes one, `expr/rocdl/__init__.py:791`)
*(field, E10)*.

## autotune Per-shape autotune and the launch path

> FlyDSL's own kernels take their configuration from the caller; aiter picks its copies' configuration from
> offline-tuned tables (`../gemm/small_m.md` §7). `flydsl.autotune` benchmarks a config list per key
> (`python/flydsl/autotune.py`).

## autotune §3 Staged searches

In Turbo's MXFP4 staged search (FP4:3170-3377; its epilogue-variant stage is under § Unverified records):
- **The real launch does not reuse the race's compiled winners.** The race stores them under a 15-field key
  (FP4:3215-3231), the launch looks them up under 14, without `k_real` (FP4:4519), so the first real launch of a shape
  compiles again, despite the docstring (FP4:3189-3190).

## autotune §5 Cache keys

- Pass truly dynamic values as `fx.Int32` arguments. Closure-captured Python dicts are *not* in FlyDSL's JIT cache
  key (`debug-flydsl-kernel.md` § What the cache key sees).

## autotune §6 The launch path

The per-kernel CUDA-graph timer (`../gemm/measurement.md` §1) leaves host launch cost out; these gaps matter to an
eager caller.

- **Call the `flyc.compile` object, not the `@flyc.jit` function, on any eager path.** On FlyDSL 0.5.0 a `@flyc.jit`
  call traces again every call: 12–52 ms against 14.8–16.5 µs for the compiled object; behind a launch
  cache that binds the signature and builds the key per call, as older FlyDSL's jit path does, 53–62 µs *(field, E3)*.
  Kernel time is the same on both paths *(field, E3)*. Do not wrap tensors with `flyc.from_torch_tensor` to save host
  time: it cost more *(field, E3)*.
- **Under CUDA-graph capture: no timing; launch the raw closure or a `flyc.compile` object built before the capture.**
  Turbo launches the raw `@flyc.jit` closure because "a flyc.compile'd object regresses under CUDA-graph capture"
  (`_run_dense`, FP8:3081-3091); on FlyDSL v0.3.2 that held only for an object first built inside the capture
  (`moe.md` § grouped_host_autotune §2).
- **A dispatch layer that calls the `@flyc.jit` closure pays its host cost on every call; an eager caller sees it
  while the kernel is shorter than that cost:** 3.4–3.6× with 4–8 µs kernels, no difference with a 145 µs kernel
  *(field, E4)*. Where host time per call exceeds kernel time, move the entry to the compiled object.

## autotune §7 Failures the race must not hide

**A configuration over the 163840 B LDS limit raises nothing in FlyDSL** (0.3.2 and 0.5.0) and writes none of its
output. LLVM prints `local memory (N) exceeds limit (163840)` for static LDS, nothing for dynamic; each eager launch
prints a HIP error on stderr only, and the error stays pending until the next torch kernel raises it as
`torch.AcceleratorError` *(field, E17)*. So:
- A race that checks each eager candidate's output with a torch op right after (Turbo's `_dense_race`,
  FP8:3040-3058) drops it *(field, E17)*.
- A race that only times eager launches with events raises nothing; the error surfaces after the race *(field, E17)*.
- A race on CUDA-graph replays sees no error, and with dynamic LDS the over-limit candidate read 0.21 of the valid
  one's time: the race picks a kernel that writes nothing *(field, E17)*.
- A timer that runs a torch kernel between eager launches (a cache flush) aborts the whole race *(field, E17)*.

Compute each configuration's LDS bytes against 163840 before it enters the race; otherwise launch each candidate
once, eagerly, into a sentinel-filled output, synchronize inside `try`/`except`, and check the output before timing.

## correctness §4 Waits, barriers and the scheduler

The monotonic, agent-scope atomic load that keeps a poll loop is
`llvm.LoadOp(…, ordering=llvm.AtomicOrdering.monotonic, syncscope="agent")`. The fence is `rocdl.sched_barrier(0)`,
the sleep in a poll loop `rocdl.s_sleep(n)`.

## correctness §5 LDS placement and DMA

- **Reordering `@fx.struct` fields moves only fields of equal size and alignment.** With
  `SharedAllocator(static=True)` every leaf is its own `@__shared_alloc_<n>` symbol placed by the backend
  (`expr/gpu.py:157`): larger alignment first, then larger size, then the symbol name as a string. Equal-size fields
  swap offsets when their declarations swap; with 11 or more leaves `_10` sorts before `_2` *(field, E18)*. Read the
  offsets back (`fx.ptrtoint` of each field's pointer) when they matter.
- **Buffers that must be contiguous go in one field, or use `static=False`**, which keeps declaration order; the
  static allocator puts equal-alignment fields largest first, and alignment outranks size *(field, E18)*.

## correctness §6 Bounds

- Bound ragged edges with `make_buffer_tensor(..., max_size=False, num_records_bytes=...)`, as PS does for A and C
  (PS:263); the default `max_size=True` does not mask.
- `mask=` of aiter's `buffer_ops.buffer_store` / `buffer_load` does not mask on such a descriptor: it selects the byte
  offset 0x7FFFFFFF, which is in range (`../gemm/correctness.md` §6).
- Derive every shape-dependent bound from traced arguments; a host integer can be baked into a cached kernel
  (`debug-flydsl-kernel.md` § A bound or address baked from a host integer).

## correctness §8 Reproducibility and tolerance

A16's split-K adds its partials into the bf16 output with `fx.rocdl.BufferAtomicPkAdd` (A16:362): not bitwise
reproducible.

## measurement §6 Apparatus traps

- **Discard the first readings of a process; `FLYDSL_DUMP_IR=1` does not change the kernel** (§ mainloop §10).
  *(field, E7)* Its builds timed the same as normal ones; it skips the disk-cache lookup (`jit_function.py:1414`;
  :1203 in 0.5.0), so the first call compiles again. The first graph reading of a process, before warm-up, read 0.85
  of the median. Keep the dump out of runs whose timer includes the first call (`../gemm/measurement.md` §6).

## attribution §9 Readings you cannot trust

- *(field, E19)* A single reading strayed at most 0.4% from its 16-round median, with or without `FLYDSL_DUMP_IR=1`:
  a single read 15% off is the probe's doing (a compile or a first launch in the timed region). Distrust a single
  first read whatever the flags (`../gemm/attribution.md` §9).

## gfx942 This book's notes

**`preshuffle_gemm` has no async copy on gfx942:** `use_async_copy=True` raises `ValueError` (PS:154-157).

**FlyDSL's `hot_loop_scheduler` is the reference use of the hint helpers on gfx942 too.** On gfx942 it uses the
sync-copy pattern of FlyDSL's guide: a prologue places the first LDS reads, then each step is one VMEM load, a group
of MFMAs, one LDS read and a second group of MFMAs, with the next tile's LDS writes at the tail, before the barrier
(gemm-optimization §5.3–5.4; PS:402-438).

**FlyDSL's bf16-activation MoE takes the K=16 path on gfx942.** `moe_2stage_a16wmix` picks it in `a16wmix_use_k16`
(`kernels/moe/moe_2stage_a16wmix/utils.py:26-38`): the two 16x16x16 MFMAs per K32 step at `gemm1.py:507-510`, the
per-value int4 dequant at `utils.py:132-138`, A's staging through VGPRs at `gemm1.py:282-291`.

## Unverified records

Recorded once on kernels or tools not in this repository; measure before acting.

- (INDEX Kernel map and mainloop §8, FlyDSL v0.3.2 `kernels/gemm/`; the 0.5.0 wheel does not ship these files)
  - `fp8_gemm_4wave.py`: fp8, row-wise scales; NT; B plain or preshuffled. 4 waves 2×2, each a 128×128 quadrant;
    accumulators pinned in AGPR by per-MFMA inline asm; XCD remap. Entry point `compile_fp8_gemm_4w` (:162).
  - `fp4_gemm_4wave.py`: MXFP4 (E8M0 per 32); NT. The fp8 4-wave structure with the scaled MFMA; scales through LDS;
    host-side scale and weight preshuffle. Entry point `compile_fp4_gemm_4w` (:634).
  - `mxfp4_preshuffle.py`: A MXFP4/MXFP6/MXFP8 × B MXFP4 or MXFP8. 4 waves along N; A by DMA into a 2-buffer LDS ring;
    preshuffled B and scales straight to registers; scaled 16x16x128 MFMA. Entry point `launch_gemm` (:58).
- (INDEX FlyDSL version) Turbo main `7615a5a2`'s dense GEMM entries (fp8 NT/NN/TN, MXFP8 NT, MXFP4 NT) ran unmodified
  on the v0.3.2 wheel *(field, E13, E14)*.
- (autotune §3) **The epilogue-variant stage of Turbo's MXFP4 staged search does not run at `7615a5a2`:** it looks
  the swizzle winner up under a 13-field key (FP4:3294-3296) where entries are stored under 15 (FP4:3215-3231), and
  the `KeyError` is swallowed (FP4:3374-3375), so every shape keeps `(taccw, coop) = (False, False)` (FP4:3289).
  *(field, E2)* With the key fixed, none of 18 shapes picked a variant.

## Evidence

"FlyDSL ?": the run did not print its version. "Turbo" is Primus-Turbo. The 2026-11 runs on FlyDSL
0.5.0 used aiter 0.1.30 and torch 2.11.0+rocm10.0.0; a ratio is the second arm's time over the first's.

- E2 [2026-09, gfx950, FlyDSL 0.2.4, N=1, code reading, then one scored read per arm] the TACCW/COOP epilogue-twin stage looks its base up in `_MXFP4_AT_CACHE` under a 13-field key while entries are stored under 15 fields; the `KeyError` goes to `except Exception: pass`, so the twin axis had not run in the whole tuning run; with the key fixed in a later tuning run, all 18 cells of the `gemm18` table still picked `(taccw, coop) = (False, False)` (Turbo MXFP4 dense GEMM for gpt-oss, `_autotune_mxfp4_config`)
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, host time per call (mean of 100 back-to-back launches, 16 shuffled rounds) and kernel time in a CUDA graph with the cache flushed, run again on a second GPU] flyc.compile object 14.8 / 15.3 / 15.5 / 16.5 / 16.5 µs per call; `@flyc.jit` through a launch cache that binds the signature and builds the key 53.1 / 54.2 / 54.5 / 62.2 / 62.0 µs (3.60 / 3.54 / 3.44 / 3.70 / 3.72× the object); FlyDSL 0.5.0's own `@flyc.jit` call, which traces again, 12.1 / 52.4 / 47.3 / 24.9 / 36.9 ms; object compiled on `flyc.from_torch_tensor` wrappers 17.9 / 18.2 / 18.6 / 20.5 / 20.5 µs wrapping per call, object / cached wrappers 0.967 / 0.960 / 0.947 / 0.955 / 0.956; graph-timer kernel time jit / object 0.9996 / 1.0002 / 0.9988 / 1.0000 / 1.0002, ties (fp8 blockwise-scaled GEMMs N=4096 at K=1024 m=16, K=1024 m=4096, K=8192 m=16, K=8192 m=1024, K=8192 m=4096; 7-argument launches, 9 at K=8192 m ≥ 1024) check: checks/flydsl__gemm__41_autotune_6_the_launch_path/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, eager: back-to-back calls up to a synchronize, time per call, run again on a second GPU] jit through the bind-and-key launch cache / compiled object: 3.58 (K=1024 m=16, 4.4 µs kernel), 1.84 (K=1024 m=4096, 32 µs), 3.42 (K=8192 m=16, 8.4 µs), 1.32 (K=8192 m=1024, 48 µs), tie (K=8192 m=4096, 145 µs; 149.3 against 149.7 µs per call); FlyDSL 0.5.0's own jit call 241–2931× (fp8 blockwise-scaled GEMMs N=4096) check: checks/flydsl__gemm__41_autotune_6_the_launch_path/check_1.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph with the cache flushed, warm-up then 16 paired rounds; host seconds of the build call; first graph reading over the 16-round median, run again on a second GPU] built normally / built under `FLYDSL_DUMP_IR=1`: 0.9987 (m=1, 4.58 µs), 1.0001 (m=32), 0.9999 (m=128), 0.9998 (MLA batch 1, 20.8 µs), 0.9907 (batch 64, 302.7 against 305.3 µs), ties; build call 0.24 / 0.22 / 0.29 s with the dump against 0.04 / 0.05 / 0.06 s (GEMM), 1.12 against 0.23 s (MLA); first reading / median 0.85 for the process's first build (GEMM m=1, the dump arm), 0.99–1.02 for every later build (bf16 GEMM N=1024 K=7168 m=1, 32, 128; FlyDSL sparse-MLA decode, 64 heads, page size 256, 128 indices, batch 1 and 64) check: checks/flydsl__gemm__47_measurement_6_apparatus_traps/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph with the cache flushed; SNR against the baseline, run again on a second GPU] `gpu.barrier()` / bare `s_barrier` with one spare ring slot per operand: 1.0009 (m=4), 0.9987 (16), 1.0001 (32), 1.0018 (64), 1.0061 (128; 8.08 against 8.02 µs) at K=1536, 0.9991 (m=16), 0.9968 (128) at K=7168, ties; `gpu.barrier()` / inline `s_waitcnt lgkmcnt(0)` + `s_barrier`: 0.9995, 0.9994, 0.9980, 1.0001, 0.9830 at K=1536, 0.9997, 0.9970 at K=7168, ties; bare `s_barrier` without the spare slot: SNR 50.7, 89.0, 86.8, 86.2, 88.6 dB at K=1536 m=4–128 (as `gpu.barrier()`), 42.3 dB median at K=7168 m=16 against 90.2 dB, 49.3 dB at K=7168 m=128 (`gpu.barrier()` also 49.3) (bf16 GEMM N=6144 with LDS DMA rings for A and B) check: checks/flydsl__gemm__20_datapath_4_waits_around_lds/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, probe kernel storing the intrinsics' results, eager launches and CUDA-graph replays, run again on a second GPU] `llvm.amdgcn.dispatch.id`: 1 distinct id among a launch's workgroups at grids 64, 512, 4096, eager and in graph replays; high word 0; step +1 between back-to-back eager launches, +5 with two fill kernels between, +3 per graph replay; first id on a new stream 0; 3 queue addresses among the main stream and 8 new streams; 0 repeated (queue, id) pairs in 24 launches; `cmpxchg` `[0]` the word found, `[1]` 1 on a match and 0 otherwise; `RawPtrBufferStoreOp(aux=17)` raises, `aux=ir.IntegerAttr.get(T.i32, 17)` builds and assembles to `sc0 sc1`; `rocdl.raw_ptr_buffer_load(aux=17)` builds (probe kernel) check: checks/flydsl__gemm__37_wait_free_fold_how_to_write_it/check_1.py
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, LLVM IR and final ISA of each build; kernel time in a CUDA graph with the cache flushed, run again on a second GPU] `amdgpu-agpr-alloc=192` under `llvm.passthrough` in the kernel call: in the LLVM function attributes, `accum_offset` 64, 192 AGPRs, 660 B scratch, 1430 `v_accvgpr`; in `.launch`: gone after pass 8 (`convert_fly_to_rocdl`), `accum_offset` 256, 0 AGPRs, 0 scratch; bare `passthrough` in the kernel call: gone after pass 10, same counts; time default / agpr-alloc 192 build 12.1 (66.4 against 799 µs), control 0.9995 (m=4096, 256×384 tile, 512 threads); at m=1024 (128×192 tile, 256 threads) `amdgpu-agpr-alloc=128` and `amdgpu-waves-per-eu=8,8` reached the LLVM IR, 118 VGPRs and `accum_offset` 120 as the default build; `amdgpu-flat-work-group-size=512,512` in the LLVM IR with and without `rocdl.flat_work_group_size` in `.launch` (bf16 GEMM N=6144 K=1536) check: checks/flydsl__gemm__11_mainloop_4_register_plan_and_inline_asm_/check_1.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, final ISA of each build; kernel time in a CUDA graph with the cache flushed, run again on a second GPU] `amdhsa_user_sgpr_kernarg_preload_length`: static-layout three-pointer arguments 0 / 2 / 4 / 6 / 6 at counts 0 / 1 / 2 / 3 / 16 (m=1 N=896 K=7168), 6 at count 16 (m=2 N=7168 K=512); raw torch tensors 2 at counts 3 and 16, kernarg segment 72 B against 24 B static; four `from_c_void_p` pointers 2 / 6 / 8 at counts 1 / 3 / 16 (split-K GEMM m=128 N=896 K=7168); time raw tensors without the option / static layouts at count 16: 1.0007 (m=1, 4.33 µs), 1.0082 (m=2, 4.91 µs), ties (dot2 GEMV N=896 K=7168) check: checks/flydsl__gemm__35_small_m_6_memory_side_knobs/check_1.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, torch 2.11.0+rocm10.0.0, N=2, two calls per entry in one process, each output against a reference computed from the same quantized inputs] Turbo `7615a5a2` unmodified on the 0.3.2 wheel: fp8 NT, NN and TN, MXFP8 NT and MXFP4 NT at M=256, N=512, K=512: 0 mismatches, no NaN or Inf (Turbo dense GEMM entries)
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, torch 2.11.0+rocm10.0.0, N=2, two calls per entry in one process, each output against a float64 reference from the same quantized inputs] at M=N=2048 the fp8 NT, NN and TN races ran whole-loop candidates; fp8 at K=200, MXFP8 at K=384 and MXFP4 at K=320 also passed: 0 mismatches, no NaN or Inf (Turbo dense GEMM entries)
- E17 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, one process per race with its own compile cache; stderr, outputs and exceptions; event timings of 20 calls after 3 warm-ups, run again on a second GPU] over-limit candidate (163856, 196608, 262144 B) against a valid one (65536 B): static LDS prints `local memory (196608) exceeds limit (163840)`, dynamic prints none; `hipErrorIllegalState` (static) / `hipErrorInvalidValue` (dynamic) on stderr for eager launches; 0 of 16384 outputs written; a race checking with `torch.equal` after each eager launch dropped the over-limit candidate through `AcceleratorError` and kept the valid one at 4 of 4 places, either order; eager event timing over / valid 0.9925 (static), 1.0014 (dynamic), ties, nothing raised, `AcceleratorError` at the first torch kernel after; CUDA-graph replay timing: dynamic 0.21 (1.2 against 6.4 µs), static 1.26, unstable (the two GPUs disagreed), no HIP error on stderr with static LDS; a timer with a cache-flush kernel between eager launches aborted on `AcceleratorError` (256-thread int32 probe kernel staging through LDS, 64 blocks) check: checks/flydsl__gemm__42_autotune_7_failures_the_race_must_not_hi/check_1.py
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, LDS offset of each field read back on the GPU (`fx.ptrtoint`), run again on a second GPU] `SharedAllocator(static=True)`: two 4096 B fields declared x, y: x 0, y 4096; declared y, x: y 0, x 4096; 4/16/8 KiB in either order: 16 KiB at 0, 8 KiB at 16384, 4 KiB at 24576; a4k, b16k, c8k, d256, e1k: 24576, 0, 16384, 29696, 28672; 12 × 1 KiB declared f00 … f11: f00, f01, f10, f11, f02 … f09; x 1 KiB, y 512 B aligned to 1 KiB, z 2 KiB: y 0, z 512, x 2560; `static=False`: a4k, b16k, c8k, d256, e1k at 0, 4096, 20480, 28672, 28928 (probe kernel) check: checks/flydsl__gemm__44_correctness_5_lds_placement_and_dma/check_1.py
- E19 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph with the cache flushed, 16 paired rounds after warm-up, run again on a second GPU] compiled normally / compiled under `FLYDSL_DUMP_IR=1`: 0.9997 (GEMV m=1, 4.39 µs), 1.0002 (m=8), 1.0000 (m=128), 1.0001 (N=1280 m=8192, 121.7 µs), 1.0029 (MLA batch 1, 25.0 µs), 0.9929 (batch 64, 330.7 against 328.2 µs), ties; largest deviation of one reading from its 16-round median 0.19–0.39%; outputs bitwise equal for MLA, the same SNR for the GEMMs (bf16 GEMMs N=1024 K=7168 m=1, 8, 128 and N=1280 K=7168 m=8192; FlyDSL sparse-MLA decode, 64 heads, batch 1 and 64) check: checks/flydsl__gemm__48_attribution_9_readings_you_cannot_trust/check_1.py
- E20 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, build or launch outcome; bit patterns of 10 calls on the same inputs; kernel time in a CUDA graph with the cache flushed, run again on a second GPU] aiter's PS (fp8, tile_k 128) at K=4160 and A16 (bf16, block_k 64) at K=4128 refuse the tail before launch (M=64, N=1024); A16 at m=64 N=1024 K=8192, 64×64×64 tile: 1 bit pattern in 10 calls at split_k 1, 10 at split_k 4 and 8; time split_k 4 / unsplit 0.305 (25.1 against 82.1 µs), control 1.0002 check: checks/flydsl__gemm__15_mainloop_8_flydsl_s_own_gemm_kernels_v0_/check_1.py
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, build and output against fp32, run again on a second GPU] aiter's PS, fp8, M=64 N=1024 K=4096: tile 16×64×128 (2048 B of A) runs, relative error 0.001665; 16×64×256 and 32×64×128 (4096 B) run; 16×64×64 (1024 B) raises at trace time check: checks/flydsl__gemm__15_mainloop_8_flydsl_s_own_gemm_kernels_v0_/check_1.py
- E22 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, child processes with their own caches: dump files, launches and wall time of the first call; kernel time in a CUDA graph with the cache flushed, run again on a second GPU] `FLYDSL_DUMP_IR=1`: 23 stage files under `FLYDSL_DUMP_DIR` or `~/.flydsl/debug`, 23 again after a plain run warmed the disk cache, 0 when set after the kernel's first launch in the process (m=16 and 128); first call with a warm disk cache 333 ms with the dump against 179 ms without; `COMPILE_ONLY=1` with or without `ARCH=gfx950`: no launch, 1 artifact in the disk cache; `FLYDSL_COMPILE_ONLY=1`: launched; time plain / dump-built 0.9996 (m=16, 5.95 µs), 1.0000 (m=128, 11.59 µs), ties (bf16 GEMM N=1024 K=7168) check: checks/flydsl__gemm__16_mainloop_10_reading_the_isa/check_1.py
- E23 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, final ISA of each build, one process and cache each; kernel time in a CUDA graph with the cache flushed, run again on a second GPU] bf16 pair-store probe: `BufferCopy16b` atom and `rocdl.raw_ptr_buffer_store` 1 `v_lshrrev_b32` 16 per high-half store and 0 `buffer_store_short_d16_hi`; `UniversalCopy16b` global view 0 shifts and 1 `global_store_short_d16_hi`; time buffer + shift / global + d16_hi 1.0079 (64K pairs), 0.9885 (16M pairs, 40.7 against 41.2 µs), ties; bf16 GEMM N=6144 K=2048 with a per-element `BufferCopy16b` epilogue: m=4096 128 `buffer_store_short`, 160 `v_cvt_pk_bf16_f32`, 0 shifts; m=256 48 stores, 1 shift check: checks/flydsl__gemm__29_epilogue_3_store_classes_from_free_to_ex/check_1.py
- E24 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the tuner's candidate list, run again on a second GPU] aiter 0.1.30 FlyDSL a16w16 candidates at N=6144 K=4096: fewest M blocks of any candidate 1 at M=1, 16, 24, 40, 72, 104; largest generic ft/ht `tile_m` 16 (M=1, 16), 32 (24), 64 (40), 128 (72, 104) check: checks/flydsl__gemm__33_small_m_3_grid_size_at_small_m/check_1.py
- E25 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=2, kernel time in a CUDA graph with the cache flushed, run again on a second GPU] `tile_m` 16 / one M block at split_k 1: 0.926 (M=24), 0.791 (40), 0.701 (72), 0.843 (104) at N=6144, 0.923 (24), 0.671 (72) at N=1024; `tile_m` 16 / one M block at split_k ⌈M/16⌉: 1.380, 1.535, 1.577, 1.367 at N=6144, 1.535, 1.980 at N=1024; aiter's tuned kernel / one M block at split_k 1: 0.20–0.49 (aiter ft bf16, block_n 128, block_k 64, 4 stages, K=4096) check: checks/flydsl__gemm__33_small_m_3_grid_size_at_small_m/check_2.py
- E26 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, lookups of a one-row tuned table per name format; kernel time in a CUDA graph with the cache flushed, run again on a second GPU] aiter 0.1.30 `get_GEMM_A16W16_tuned_config` at M=1 N=2112 K=7168: `flydsl_hgemm_…_ks7_…` used, 0 warnings; `flydsl_gemm{stages}_…_split_k{s}_…` and `…_ktail1_…` fall through, 3 warnings; a gfx942-tagged row used on gfx950, 0 warnings; FlyDSL blocked: `ModuleNotFoundError`; time default it falls to / tuned row 1.453 (M=1 N=2112 K=7168, torch, 7.94 µs tuned), 1.470 (M=4 N=256 K=7168, skinny), 1.315 (M=16 N=3072 K=1536, torch), 1.726 (M=64 N=256 K=7168, torch), 1.111 (M=1024 N=256 K=7168, torch) check: checks/flydsl__gemm__36_small_m_7_aiter_s_tuned_table_at_small_m/check_1.py
- E27 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph with the cache flushed, run again on a second GPU] 128×256 / 256×256 tile: 1.267 (M=N=8192 K=4096, 1024 tiles of 256×256), 1.278 (8192×4096×2048, 512), 1.271 (4096×4096×4096, 256), 1.248 (2048×8192×4096, 256), 0.799 (1024×8192×4096, 128), 0.817 (2048×4096×4096, 128), 0.807 (512×16384×4096, 128), 0.779 (512×8192×4096, 64), 0.771 (256×8192×4096, 32); control 0.9998 (aiter's FlyDSL fp8 8-wave GEMM, per-token and per-channel scales) check: checks/flydsl__gemm__07_mainloop_the_baseline_flydsl_s_2_stage_p/check_1.py
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph with the cache flushed; LDS arrays of each kernel read from its source, run again on a second GPU] int8 4-wave / fp8 8-wave at 256×256 tiles: 0.885 (M=8192 N=4096 K=1024, 512 tiles, 43.1 against 38.2 µs), 0.948 (4096×4096×4096, 256), 0.969 (8192×8192×4096, 1024), 0.972 (4096×4096×16384, 256), 0.979 (512×8192×4096, 64), tie 0.988 (2048×4096×4096, 128); control 1.0005; the int8 4-wave declares four LDS arrays (A0, B0, A1, B1) (aiter's FlyDSL `gemm_a8w8_int8_4wave` and `gemm_a8w8_8wave`) check: checks/flydsl__gemm__08_mainloop_1_two_large_tile_loop_designs_r/check_1.py
- E29 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph with the cache flushed, run again on a second GPU] linear order / contiguous-chunk XCD remap with `GROUP_M` 4: 1.100 (M=2048, 250 workgroups), 1.112 (4096, 500), 1.076 (8192, 750), 1.119 (12288, 1200), 1.115 (16384, 1600); with the kernel's own `GROUP_M` 5 or 8: 1.098–1.121; control 1.0006 (FlyDSL fp8 GEMM N=6288 K=7168, 256×256 8-wave path) check: checks/flydsl__gemm__26_schedule_and_locality_2_tile_order_acros/check_1.py
- E30 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, kernel time in a CUDA graph with the cache flushed, run again on a second GPU] linear order / XCD remap with `GROUP_M` 4–8: tie 0.993 (M=64, 50 workgroups of 64×128), 1.208 (M=256, 200 of 64×128), 1.677 (M=640, 250 of 128×128; 30.7 against 51.6 µs), 1.270 (M=1024, 400 of 128×128); control 1.0002 (the same fp8 GEMM's 4-wave path, N=6288 K=7168) check: checks/flydsl__gemm__26_schedule_and_locality_2_tile_order_acros/check_2.py
- E31 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, every `rocdl.sched_*` call recorded during compilation; kernel time in a CUDA graph with the cache flushed, run again on a second GPU] aiter's `preshuffle_gemm` hint tables on fp8 128×128×128, 256×128×128 (sync and async) and 16×128×256, bf16 128×128×64: one `sched_mfma(1)` per MFMA, the preloads ahead of the first MFMA, LDS reads evenly spread, VMEM spread evenly when at least as many as MFMAs and otherwise one after each of the first MFMAs, sync-path LDS writes after the last LDS read (after the last MFMA), none on the async path; time no hints / table 1.240 (fp8 256×128×128, preload (6, 6), 74.4 against 92.2 µs), 0.921 (bf16 128×128×64, 132.7 against 122.2 µs), control 0.9999 (M=N=K=4096) check: checks/flydsl__gemm__27_schedule_and_locality_3_scheduling_hints/check_1.py
- E32 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, build and output against the baseline; kernel time in a CUDA graph with the cache flushed, run again on a second GPU] aiter dbd8bf5 `splitk_hgemm` builder at N=1024 K=7168 m=16: split 7 / tile_k 256 / 2 stages, 14/256/2, 7/256/4 with `B_TO_LDS`, 28/128/2 build and pass; 3/256 (does not divide K), 8/256 (not whole steps), 14/256/3, 7/256/5, 28/256/2 (under the stages floor) and 7/256/4 without `B_TO_LDS` refused; time no split / split 7 3.966 (34.37 against 8.67 µs), split 7 / split 14 1.055 (8.23 µs), split 14 / split 28 at tile_k 128 0.661, control 1.0002; at N=3584 K=512 m=32 unsplit tile_k 256 / split 2 tile_k 128 0.759 (4.29 against 5.69 µs); aiter 0.1.30 `flydsl_hgemm` ft: split 3 (tile_k 64), 8 (tile_k 256), 112 at 2 stages and 56 at 3 stages build, 112 at 3 stages refused; SNR 46.6 dB at split 3, 40.0 at 56, 37.5 at 112 check: checks/flydsl__gemm__34_small_m_4_split_k/check_1.py
- S1 ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/gemm_a8w8_blockscale_8wave.py:346 `load_scale_b_inline` issues two `s_buffer_load_dword` in one inline-asm op with constraints `=&s,=&s,s,s,s,~{memory}` (:357); `load_scale_b_buffer` (:370) is the same load through `buffer_ops.buffer_load(…, is_scalar=True)`; the comment at :386-390 gives the reason the inline one is the default, and `begin_compute_phase` waits `lgkmcnt(0)` before each phase's barrier (:491)
