---
title: "GEMM in FlyDSL: the FlyDSL side of the gemm/ cards"
kind: topic
ops: [gemm]
dtypes: [fp8, mxfp4, mxfp8, bf16, fp16]
regimes: [all]
gens: [gfx950, gfx942]
flydsl: 0.3.2
basis: "measured N=3 (the marked statements: kernel time in a CUDA graph with the cache flushed, host time per call, the LLVM IR or final ISA of each build, or values read back on the GPU, on FlyDSL 0.5.0, every check an evidence line names run again on a second GPU; the unmarked statements read FlyDSL v0.3.2, aiter and Primus-Turbo source); the Unverified records are field records, each with its N under Evidence"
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
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_ring_refill_barrier.md
  - cases/bf16_small_m_column_strip.md
  - cases/biased_topk_eager_host_time.md
  - cases/bmm_bf16_one_launch.md
  - cases/fp8_paged_mqa_logits.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/mla_cprr_split_kv.md
---

# GEMM in FlyDSL

How to write in FlyDSL what the cards of `../gemm/` describe: which FlyDSL calls to use, what FlyDSL's compiler
does with them, and how FlyDSL's own GEMM kernels, aiter's FlyDSL GEMMs and Primus-Turbo's FlyDSL GEMMs behave when
you call or tune them. Each section is named after the card section it serves (`mainloop §8` is § 8 of the gemm
package's main-loop card) and holds only the FlyDSL part: read the card for the mechanism and the numbers.

"PS" is FlyDSL's `kernels/gemm/preshuffle_gemm.py` and "A16" its `kernels/gemm/gemm_a16w16_gfx950.py` (FlyDSL
v0.3.2). "GH", "FP8" and "FP4" are Primus-Turbo's `utils/gemm_helper.py`, `gemm/gemm_fp8_kernel.py` and
`gemm/gemm_mxfp4_kernel.py` under `primus_turbo/flydsl/` at main `7615a5a2`. In the small_m sections, "aiter's
generic kernel" is the baseline aiter's split-K bf16 GEMM `aiter/ops/flydsl/kernels/splitk_hgemm.py`, and "the
catalog" is the list of configurations its tuner enumerates (`get_flydsl_splitk_hgemm_kernels`,
`aiter/ops/flydsl/gemm_kernels.py:589`); the bare paths there (`gemm_kernels.py`, `tuned_gemm.py`,
`splitk_hgemm.py`, `csrc/gemm_a16w16/…`) are files of the baseline aiter. Numbers marked `*(field, E<n>)*` are
measured values; their conditions are listed under Evidence. They were measured on FlyDSL 0.5.0, whose wheel ships
none of the v0.3.2 `kernels/` files, and on the aiter installed with it (0.1.30), whose `aiter/ops/flydsl/kernels/`
holds the copies of `preshuffle_gemm.py` and `gemm_a16w16_gfx950.py` that ran; their line numbers differ from
v0.3.2's.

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

Shared helpers are in `kernels/common/mma/` (`mfma_preshuffle_pipeline.py`, `mfma_epilogues.py`). None of these
handles a K tail: K must be a multiple of the K tile. Their arguments are the entry-point signatures above. The
baseline aiter ships its own FlyDSL GEMMs (a bf16 split-K HGEMM, fp8/int8 preshuffle GEMMs and, in aiter 0.1.30,
an fp8 block-scaled 8-wave GEMM): their entry points and split-K reductions are in
`kernels/flydsl_kernel_library.md`, their arguments in `kernels/flydsl_knob_space.md`.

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

Next to FlyDSL's kernels, Primus-Turbo's add fp8 NN/TN layouts (FlyDSL's bf16/fp16 `gemm_a16w16` already takes
NN/NT/TN/TT), K tails without a padding copy (fp8 at any K ≥ 129, MXFP4 at K % 64 == 0), a whole-loop inline-asm
design, a per-shape race inside the entry point (FlyDSL ships a general `flydsl.autotune` decorator; its GEMM
kernels take the configuration from the caller), and fused GLU/dGLU + MXFP4-quantization epilogues (FlyDSL's
`preshuffle_gemm` fuses bias + ReLU/SiLU/GELU).

Constants in both code bases (tile and preload tables, wait counts, adoption margins, L2 and burst thresholds)
were tuned on specific shapes. Reuse the mechanism and re-derive the number.

## INDEX FlyDSL version

All API statements in the gemm package and on this page are for FlyDSL v0.3.2. Turbo main `7615a5a2` pins
`flydsl==0.3.4.1`; whether its dense GEMM entries run on v0.3.2 is under § Unverified records. The raw buffer helpers (`create_buffer_resource`, …)
are not in the wheel: they live in
`kernels/common/buffer_ops.py` in the FlyDSL repo, and Turbo vendors its own copy in `utils/buffer_ops.py`. In the wheel,
`rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ptr, num_records_bytes))` turns an `fx.Pointer` into the raw
resource the `rocdl.raw_ptr_buffer_*` wrappers take. Kernel attributes passed through
`value_attrs`, such as `amdgpu-agpr-alloc`, must go under `"llvm.passthrough"`; a bare `"passthrough"` key is
silently dropped. `rocdl.s_waitcnt` takes a raw bitfield or the keyword form `s_waitcnt(vmcnt=…, lgkmcnt=…)`.
`rocdl.asyncmark()` and `wait_asyncmark(n)` exist and pair with `cdna4.BufferLoadAsyncLDS*`. An `aux` (cache
policy) that is neither an `int` nor an MLIR attribute, such as `fx.Int32`, is silently replaced by `None` on the
`rocdl.raw_ptr_buffer_*` wrappers (§ epilogue §5 below). A closure-captured Python
dict is not in the JIT cache key. See § mainloop §4 below and `debug-flydsl-kernel.md`
§ What the cache key sees.

## workflow Step 0 — reference kernels as a source of parts

- reference kernel gives structure only for the regime it was built for. FlyDSL's 8-wave and fp8 4-wave GEMMs default
  to 256×256 tiles (§ mainloop), and its kernels need K a multiple of the K tile; Turbo's target large M. For
  M ≤ 256 start from `../gemm/small_m.md`. Time a port's first correct build at your sizes against the baseline; if
  it is slower, change the structure before tuning (`../SKILL.md` § How to look things up).

- **FlyDSL's `kernels/gemm/`**: fp8/int8/fp16/bf16 with a preshuffled B and an optional bias + ReLU/SiLU/GELU
  epilogue (`preshuffle_gemm`), bf16/fp16 in NN/NT/TN/TT with async DMA and split-K (`gemm_a16w16_gfx950`), and fp8/MXFP4 NT in 8-wave and 4-wave forms. K must be a multiple of the K tile.
- **Primus-Turbo's FlyDSL GEMMs**: fp8 NN and TN as well as NT, fp8 at any K ≥ 129 (MXFP4 needs
  K % 64 == 0, MXFP8 needs K % 128 == 0 and K ≥ 256), a whole-loop inline-asm design, a per-shape race
  between designs, and fused GLU/dGLU + MXFP4-quantization epilogues. They target large M; for
  M ≤ 256 use `../gemm/small_m.md`.

Both run on FlyDSL v0.3.2 (for Turbo, its dense GEMM entries: § INDEX FlyDSL version above).

## grid_pricing §10 Persistent tiles per workgroup

The start delay on half of each XCD's workgroups is `rocdl.s_sleep(n)` before the first fill.

## mainloop The baseline: FlyDSL's 2-stage ping-pong (`preshuffle_gemm`)

- PS's `hot_loop_scheduler` spreads the loads over the MFMAs with `rocdl.sched_vmem` / `sched_dsrd` / `sched_dswr`
  / `sched_mfma` groups whose counts come from the tile (§ schedule_and_locality §3 below).
- PS's `use_async_copy` flag moves A global→LDS by DMA (gfx950 only).
- FlyDSL's 8-wave and fp8 4-wave kernels default to 256×256 tiles (`BLOCK_M`, `BLOCK_N`); `fp4_gemm_4wave.py` fixes
  256×256.
- The default is not the tile to keep. Count the 256×256 tiles, ⌈M/256⌉·⌈N/256⌉, against the 256 CUs: on aiter's copy
  of the 8-wave fp8 kernel (per-token and per-channel scales), at 256 to 1024 tiles (M×N×K 4096×4096×4096,
  2048×8192×4096, 8192×4096×2048, 8192×8192×4096) a 128×256 tile took 1.25–1.28× the time of 256×256, even where it
  needed only two rounds; at 32 to 128 tiles (M 256–2048, N 4096–16384, K 4096) it took 0.77–0.82 of it
  *(field, E27)*. Between 128 and 256 tiles nothing was measured: race both.

## mainloop §1 Two large-tile loop designs — race them, do not pick by rule

FlyDSL's `fp8_gemm_8wave.py` has the 8-wave structure (512 threads, eight LDS buffers). Its `fp8_gemm_4wave.py` and
`fp4_gemm_4wave.py` are the 4-wave design with a compiled K loop: 2×2 waves, an 8-buffer, depth-2 LDS ping-pong, and
one inline-asm block per MFMA to keep the accumulator in AGPRs. Buffering differs between 4-wave kernels: aiter's
int8 4-wave GEMM (`gemm_a8w8_int8_4wave.py`, the only 4-wave FlyDSL GEMM installed with FlyDSL 0.5.0) double-buffers
A and B in four LDS arrays *(field, E28)*, so read the file you start from.

On gfx950 at 256×256 tiles, that int8 4-wave GEMM against aiter's copy of the fp8 8-wave GEMM (equal MFMA rate, a
different kernel and dtype) took 0.885 of the 8-wave's time at M=8192, N=4096, K=1024 (512 tiles, 8 K steps of 128
per tile) and 0.948 at 4096×4096×4096 (256 tiles, 32 steps). At 8192×8192×4096, 4096×4096×16384 and 512×8192×4096
the 4-wave was 2.1–3.1% faster, a gain this small can differ by GPU and is to be timed at your own shape; at
2048×4096×4096 (128 tiles) there was no difference *(field, E28)*. The widest gap was at the fewest K steps per tile:
race both designs at your shape.

## mainloop §2 The 8-wave pipeline (FP8 `_compile_dense_nt`)

- **K loop.** `for k in range_constexpr(K_ITERS - 2)` (FP8:264) unrolls at trace time, which is why the card's
  code size grows with K.
- **LDS.** One `@fx.struct` with eight `fx.Array` fields (FP8:134-142), allocated with
  `fx.SharedAllocator().allocate(...).peek()`.

## mainloop §3 The 4-wave whole loop: one inline-asm region for all of K

The asm string is generated in Python and passed to one `_llvm.inline_asm` call; results come back through
`llvm.extractvalue` on a struct return type.

FlyDSL's `fp4_gemm_4wave.py`, whose comment the card quotes, runs its K loop as a runtime
`range(2, K_ITERS - 2, UNROLL, init=...)` with a `range_constexpr(UNROLL)` body, 2 or 4 steps deep (:652, :913,
:937).

## mainloop §4 Register plan and inline-asm constraints

**Setting `amdgpu-agpr-alloc` and friends.** Turbo passes these through `value_attrs`
(`make_value_attrs`, GH:1580). Put them under `"llvm.passthrough": [[name, value], ...]` and pass them in the kernel
call, `my_kernel(…, value_attrs=…)`, which attaches them to the `gpu.func`
(`python/flydsl/compiler/kernel_function.py:367`; :368 in 0.5.0). In `.launch(value_attrs=…)`, which attaches them to
the launch op (`:445`), they are lost at `convert_fly_to_rocdl`, and a bare `"passthrough"` key is lost at
`convert_gpu_to_rocdl`; neither loss raises an error. On a bf16 GEMM (N=6144, K=1536, m=4096, 256×384 tile, 512
threads) `amdgpu-agpr-alloc=192` in the kernel call gave `accum_offset` 64, 192 AGPRs, 660 B of scratch and 1430
`v_accvgpr` moves; through `.launch` or under the bare key the build was the default one (`accum_offset` 256, 0 AGPRs)
*(field, E11)*. To see whether an attribute arrived, read the `attributes #` line of the dumped LLVM IR
(`FLYDSL_DUMP_IR=1`, § mainloop §10 below), not the ISA's register counts, which move only when the allocator has to:
at the 128×192 tile (m=1024, 256 threads, 118 VGPRs) `amdgpu-agpr-alloc=128` and `amdgpu-waves-per-eu=8,8` reached the
LLVM IR and left every count unchanged *(field, E11)*.

- A forced split costs time: `amdgpu-agpr-alloc=192` on that 256×384 tile took 12.1× the default build's time (799
  against 66.4 µs) *(field, E11)*. Time a register plan taken from a kernel tuned under another one before keeping it.
- `rocdl.flat_work_group_size` in `.launch(value_attrs=…)` adds nothing: `amdgpu-flat-work-group-size=512,512` is in
  the LLVM IR with it and without it, set from `known_block_size` *(field, E11)*.

## mainloop §5 MFMA atom choice

- On gfx950, PS switches
  fp8 to the 16x16x128 form when `tile_k % 128 == 0` (`use_mfma_scale_128`, PS:159).

## mainloop §6 K tails inside the kernel

FlyDSL's shipped kernels require K to be a multiple of
their K tile.

## mainloop §7 Occupancy and allocation knobs

The fp8 4-wave whole loop gets `waves_per_eu=1` and the full register file from
`make_value_attrs(1, 0, "256,256")` (FP8:1992); the MXFP4 one passes `amdgpu-agpr-alloc=256` under
`llvm.passthrough` (FP4:3095), as § mainloop §4 above requires.

A fully unrolled K loop is a `range_constexpr` loop; a `range()` stays a runtime `scf.for`
(`debug-flydsl-kernel.md` § The three loop forms).

The opaque copy of the thread id that kept a second loop body's lane values out of the first loop's live range
(`../gemm/mainloop.md` §7) is an inline-asm move with side effects, made after the first loop:
`fx.Int32(llvm.InlineAsmOp(T.i32, [fx.Int32(tid).ir_value()], "v_mov_b32 $0, $1", "=v,v", has_side_effects=True).result)`.

## mainloop §8 FlyDSL's own GEMM kernels (v0.3.2): what to know when calling or tuning them

"PS" is `kernels/gemm/preshuffle_gemm.py` and "A16" is `kernels/gemm/gemm_a16w16_gfx950.py`; what ran are aiter's
copies. Neither handles a K tail: K/split_k must be a multiple of the K tile, and both refuse a tail before launch, PS
with a `ValueError`, A16 with an `assert` (fp8 PS with tile_k 128 at K=4160, bf16 A16 with block_k 64 at K=4128;
M=64, N=1024) *(field, E20)*. With split-K, A16 hands out whole K tiles unevenly when split_k·block_k does not divide
K. The caller picks the configuration; A16's `gemm_a16w16()` entry falls back to 256×256×64, 2 stages, 2×4×1 waves and
half-tile interleave on (`make_gemm_a16w16_gfx950_param()` defaults interleave to off). PS and the MXFP4 kernels need
B pre-shuffled on the host; A16 takes B row- or column-major, and a preshuffled B for bf16 NT without split-K; the fp8
4-/8-wave kernels take either layout (`b_preshuffled`).

| Kernel | dtypes | Loop | Notes |
|---|---|---|---|
| PS `compile_preshuffle_gemm` | fp8, int8, fp16, bf16 | 4 waves along N; A through LDS, pre-shuffled B straight to VGPR | per-row × per-col scales; `use_async_copy` is gfx950-only |
| A16 `gemm_a16w16` | bf16, fp16 | `m×n×k` waves (default 2×4×1), async DMA (`BufferLoadAsyncLDS128b`) for A and B, `stages` deep | split-K by atomics, not bitwise reproducible *(field, E20)*; `group_m` XCD swizzle; half-tile interleave |
| `fp8_gemm_8wave.py`, `fp8_gemm_4wave.py` | fp8 (row-wise scales) | the 8-wave pipeline of `../gemm/mainloop.md` §2 / a 4-wave per-MFMA-asm loop | NT only, `K % 128 == 0` |

The rows of `fp4_gemm_4wave.py` and `mxfp4_preshuffle.py` are under § Unverified records.

Facts about PS and A16 that matter when tuning them:
- **A16 split-K trades reproducibility for speed.** At m=64, N=1024, K=8192 (64×64×64 tile) split_k 4 and 8 gave 10
  different bit patterns in 10 calls on the same inputs, split_k 1 gave one; split_k 4 took 0.305 of the unsplit time
  (25.1 against 82.1 µs) *(field, E20)*. Use split_k 1 where the output must be bitwise reproducible.
- **PS tile algebra.** `tile_K_perm = 128 if mfma_scale else (64 if 8-bit else 32)` (PS:171; :214 in aiter's copy),
  `mfma_scale` being fp8 on gfx950 with `tile_k % 128 == 0`. Four waves split N, two at `tile_n = 32`. In aiter's copy
  the A tile needs no multiple of 4096 B: on fp8 at M=64, N=1024, K=4096, 16×64×128 (2048 B of A) ran correctly
  (relative error 0.0017 against fp32), as 32×64×128 and 16×64×256 (4096 B) did, and 16×64×64 (1024 B) raised a
  layout "profile mismatch" `ValueError` at trace time *(field, E21)*. Check a new tile against a reference, not
  against a byte rule.
- **PS waits.** `rocdl.s_waitcnt(num_b_loads)` passes a raw bitfield, not a `vmcnt`. `s_waitcnt(8)`
  emits `vmcnt(8) expcnt(0) lgkmcnt(0)`. In your own code write `rocdl.s_waitcnt(vmcnt=n)`.
- **PS scheduler hints.** `sched_group_barrier` groups spread VMEM reads (mask `0x020`), DS reads and DS
  writes over the MFMAs. Without `preload=`, 8-bit tiles on gfx950 look up `_TILE_PRELOAD_TABLE`
  (PS:19), and every other dtype or tile gets `(0, 0)`.
- **PS epilogue.** Ragged M is bounded by the descriptor (`max_size=False, num_records_bytes=...`), not
  by a predicate.
- **A16 waits.** A16 waits with `rocdl.asyncmark()` / `rocdl.wait_asyncmark(stages-2)` around
  `cdna4.BufferLoadAsyncLDS128b`, which counts DMA groups instead of `vmcnt`. This is the in-DSL
  alternative to hand-written waits.
- **Configuration space.** The arguments are the entry-point signatures in § INDEX Kernel map above; aiter's
  tuned rows for its own bf16 GEMM are in `../gemm/small_m.md` §7.

## mainloop §10 Reading the ISA

`FLYDSL_DUMP_IR=1` writes every pass to `<FLYDSL_DUMP_DIR or ~/.flydsl/debug>/<kernel>/` (on FlyDSL 0.5.0 23 files,
`00_origin.mlir` to `22_final_isa.s`). It skips the disk-cache lookup, so each process with it on compiles again and
dumps, also after a plain run warmed the cache. It is read at compile time: set after the kernel has launched once in
the process, it writes nothing, so set it before the first call or in a fresh process *(field, E22)*. The binary it
builds runs at the plain build's speed: 5.95 against 5.95 µs at m=16 and 11.59 against 11.59 µs at m=128 (bf16 GEMM
N=1024, K=7168, CUDA-graph timer), no difference. It costs host time: the first call with a warm disk cache took 333
against 179 ms. Keep it off for wall-clock or first-call timing *(field, E22)*. `COMPILE_ONLY=1`, with or without
`ARCH=gfx950`, compiles and writes the disk-cache artifact without launching; `FLYDSL_COMPILE_ONLY=1` is ignored and
the kernel launches *(field, E22)*.

## datapath §1 Allocating LDS

Declare the buffers as an `@fx.struct` of `fx.Array` fields and allocate them in the kernel with
`fx.SharedAllocator().allocate(Storage).peek()` (PS:214, 283). With the default `static=True` each
field becomes its own LDS global and the backend places it (`expr/gpu.py:157`): field order is not
a layout you control, and a field an ablation arm stops using is pruned, which moves the others. An
epilogue that reuses the operand buffers declares them as an `@fx.union` (A16's `SharedStorage`
overlays `ab` and `c`). `SmemAllocator` / `SmemPtr` are legacy.

## datapath §2 Swizzle at 16-byte granularity, composed into the layout

- PS composes the swizzle into the LDS view instead of computing addresses:
  `fx.make_composed_layout(fx.static(fx.SwizzleType.get(bits, base, bits)), ordered_layout)`, with
  `bits = log2(k_blocks16)` and `base = log2(elements per 16 B)` for 8-bit or DMA-written tiles. The
  writer and the reader then agree by construction — and the DMA path, which computes addresses by
  hand, applies the same `k ^ ((m % k_blocks16)·elems_per_16b)` (PS:379).
- The bf16/fp16 sync path keeps the fixed `fx.SwizzleType.get(3, 3, 3)` (`Swizzle<3,3,3>`, PS:302), the fixed
  swizzle of the card's E1.

## datapath §3 Bank conflicts: compute the floor, then measure

FlyDSL's `Vector.load` passes no alignment, so the read carries only its element's alignment
(`language/limits.md` § Unclassified has the lowering, the fix and its bank-conflict cost).

## datapath §4 Waits around LDS

- `fx.gpu.barrier()` is MLIR's `gpu.barrier`, which FlyDSL lowers to a workgroup-scope release fence, `s_barrier`
  and an acquire fence. In the final ISA (FlyDSL 0.3.2 and 0.5.0) the release fence is an `s_waitcnt lgkmcnt(0)`
  before the `s_barrier`: it waits for the wave's `ds_*` operations, not for global stores and not for LDS fills by
  DMA, which `vmcnt` counts. Read your own loop's ISA for what its barrier waits on.
- A bare `s_barrier` drops that `lgkmcnt(0)`, and the LDS reads it no longer waits for must then stay off the slots
  refilled after it: one spare ring slot per operand at unchanged issue distance. Without the spare slot a bf16 GEMM
  with LDS DMA rings for A and B (N=6144) was correct at K=1536 (m 4–128) and wrong at K=7168, m=16 (SNR 42 dB
  against 90 dB with `gpu.barrier()`) *(field, E9)*: test a barrier change at more than one K. With the spare slot
  it bought nothing: at K=1536 (m 4–128) and K=7168 (m 16 and 128) the bare barrier and `gpu.barrier()` were within
  0.6% of each other, and the same wait written as one inline asm `s_waitcnt lgkmcnt(0)` + `s_barrier` within 1.7%,
  no difference *(field, E9)*. Keep `gpu.barrier()` unless your loop's ISA shows its fence waiting on something it
  need not.
- A ring barrier written as one `llvm.InlineAsmOp` string, `f"s_waitcnt vmcnt({n})\n\ts_barrier"`, waits for the DMA
  only: where the next `issue` after it refills the slot the waves just read, write
  `f"s_waitcnt vmcnt({n}) lgkmcnt(0)\n\ts_barrier"` (`../gemm/datapath.md` §4, where the race it fixes is measured).
- `cdna4.BufferLoadAsyncLDS*` with `rocdl.asyncmark()` / `wait_asyncmark(n)` is the in-DSL alternative (A16
  uses it).

## datapath §5 Global → LDS DMA

- FlyDSL atoms: `fx.rocdl.BufferCopyLDS128b` (PS's `dma_a_to_lds`, behind PS's `use_async_copy` flag) is
  compiler-tracked — the compiler inserts the `vmcnt` wait before the staged LDS data is read
  (`../gemm/datapath.md` §4); FlyDSL's
  docstring calls it the synchronous form. For `fx.rocdl.cdna4.BufferLoadAsyncLDS128b` (A16) the backend
  inserts no such wait: you close groups with `rocdl.asyncmark()` and wait with `rocdl.wait_asyncmark(n)`
  (`expr/rocdl/cdna4.py:42-55`).

**How Turbo issues the DMA** (`G2SLoader`, GH:305-386):
- One `fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)` per 16 B per lane.
- The per-lane global offsets are a trace-time Python list, one entry per load step, each a traced value computed
  from the lane and wave ids (`compute_global_swizzle`, GH:234-253), not a Python int.
- The wave-uniform K offset rides the SGPR `soffset`: `fx.copy(atom, src, dst, soffset=...)`. The ISA's raw range
  check leaves `soffset` out (gfx950 counts it, `../hardware/gfx950/memory_and_sync.md` §2.3): an offset that can
  run past the tensor, such as a pass over padded rows, goes into the slice, which the documented check covers,
  `fx.slice(src, (None, lane_off + pass_off))`.

## datapath §7 Prefetch inside the K loop

Carry the prefetched values through the loop: with `range(..., init=[...])` only yielded values
persist; a plain `range()` carries every name the body reassigns
(`debug-flydsl-kernel.md` § The three loop forms).

## datapath §8 Buffer descriptors: per-tile i64 rebase, pinned to SGPRs

- Pass tensors to the entry function at their full rank. A flat view of more than 2³¹ elements
  overflows the int32 shape pack.

## datapath §10 Operand layout: preshuffle or permute in the fill; keep rows on cache lines

FlyDSL's MXFP4 kernels (`fp4_gemm_4wave.py`, `mxfp4_preshuffle.py`) take B as `shuffle_weight_w4(b, 16)` and the
scales as `shuffle_scale_w4`.

## datapath §11 MX scales

Turbo's host call is one `@flyc.jit` stub that launches the preshuffle kernel and then the GEMM
(`build_preshuffle_ab_kernel`, GH:2115-2122, 2262). A caller that reuses weights can preshuffle their scales once
with `preshuffle_mxfp4_scales` (FP4:4877).

## datapath §12 Block scales: one fp32 per 128 of K, per row of A and per 128 columns of B

The scalar S_b load is `s_buffer_load_dword` in an inline-asm op whose outputs are SGPRs (constraint `=&s`), not
the buffer-load helper with `is_scalar=True`: aiter's block-scaled 8-wave kernel keeps both and runs the inline
one, its comment saying that through the helper LLVM adds wait counts and the kernel slows down (S1). A load issued
in inline asm gets no compiler wait: the kernel's own `s_waitcnt lgkmcnt(0)` comes before the first use of the
SGPR (that kernel opens every phase with one; `../hardware/gfx950/memory_and_sync.md` §1).

## schedule_and_locality §2 Tile order across XCDs

**FlyDSL's kernels expose the order as an argument:** `xcd_swizzle` in PS (`xcd_remap_bx_by`, in
`kernels/common/mma/mfma_preshuffle_pipeline.py`), `use_xcd_remap` in `fp8_gemm_4wave`, and `group_m`
(`BlockSwizzle`) in A16. A16's swizzle falls back to the plain order when `group_m` is 0 and for grids under
256 workgroups or not a multiple of 8 (`kernels/gemm/gemm_a16w16_gfx950_utils.py:105, 123`).

- FlyDSL's own `_xcd_swizzle` (`kernels/gemm/fp8_gemm_4wave.py`) is a contiguous-chunk remap plus
  `GROUP_M = 4`, used only when the grid has ≥ 4·256 workgroups and a multiple of 8; otherwise linear.
- Do not copy that gate as a rule. On a FlyDSL fp8 GEMM at N=6288, K=7168 (B 45 MB, far over the L2), the
  contiguous-chunk remap with `GROUP_M` 4–8 beat linear order at every grid measured from 200 workgroups up: on its
  256×256 8-wave path at 250–1600 workgroups (M 2048–16384) linear order took 1.08–1.12× the remap's time
  *(field, E29)*; on its 4-wave path (64×128 and 128×128 tiles) it took 1.21× at 200 workgroups, 1.68× at 250 and
  1.27× at 400. At 50 workgroups (M=64, one M tile, nothing to group) there was no difference *(field, E30)*. Turn the
  remap on once the grid has more than one M tile per N column; at a single row of M tiles, measure it.

## schedule_and_locality §3 Scheduling hints and fences

FlyDSL's helpers are thin wrappers over `sched_group_barrier`:

| Helper | Mask | Classes |
|---|---|---|
| `rocdl.sched_mfma(n)` | `0x008` | MFMA/WMMA |
| `rocdl.sched_vmem(n)` | `0x020` | **VMEM reads only** |
| `rocdl.sched_dsrd(n)` | `0x100` | DS reads |
| `rocdl.sched_dswr(n)` | `0x200` | DS writes |

The fence is `rocdl.sched_barrier(mask)`, which takes the int mask (`expr/rocdl/__init__.py:142`).

**FlyDSL's `hot_loop_scheduler` is the reference use.** `preshuffle_gemm` builds one hint table per tile.
On gfx950 it spreads the LDS reads evenly over all MFMAs; the VMEM loads left after the preload are spread evenly
only when there are at least as many as MFMAs, and otherwise go one after each of the first MFMAs (PS:454-460).
Both hold for sync and async copy (`guides.md` § gemm-optimization (FlyDSL's §5.5));
the sync path also places its LDS writes at the tail.
`preload=(dsrd, dvmem)` sets how many go ahead of the first MFMA
(PS:439-494). On the sync path the LDS writes, which must follow the last LDS read, all land after the last MFMA,
since the LDS reads are spread over every MFMA (four sync configurations of aiter's copy) *(field, E31)*.

The table is not a default to keep: at M=N=K=4096 on aiter's copy of `preshuffle_gemm`, no hints
(`enable_scheduler=False`) took 1.24× the table's time on the fp8 256×128×128 tile with preload (6, 6) (92.2
against 74.4 µs) and 0.92 of it on the bf16 128×128×64 tile with no preload (122.2 against 132.7 µs)
*(field, E31)*. Time `enable_scheduler=False` against the table on your tile.

**Race LLVM's scheduler per tile** (the strategies are in `../gemm/schedule_and_locality.md` §3):
`flyc.compile[{"llvm_options": {"amdgpu-sched-strategy": "iterative-ilp"}}]`.

## schedule_and_locality §7 Accumulators, descriptors and large operands

- **Accumulators.** `fx.gemm` (`expr/primitive.py:1114`) leaves where the accumulators live to the compiler; for
  a tile wider than the AGPR file, place them yourself (`../gemm/mainloop.md` §4).
- **Ragged edges.** `fx.rocdl.make_buffer_tensor(t)` defaults to `max_size=True`, which sets
  `num_records = 0xFFFFFFFF` — no out-of-range masking. To have out-of-range loads return zero and
  out-of-range stores dropped, pass `max_size=False` or `num_records_bytes`, and derive the bound from
  traced values (`debug-flydsl-kernel.md` § What the cache key sees).

## epilogue §3 Store classes, from free to expensive

In FlyDSL v0.3.2, PS stores directly and can fuse a per-N bias with ReLU/SiLU/GELU (`epilogue=`); A16 and
`kernels/common/mma/mfma_epilogues.py` carry the CShuffle store.

The cross-lane swaps are `rocdl.permlane16_swap` and `rocdl.permlane32_swap`, the ROCDL ops that
`flydsl.expr.rocdl` re-exports.

FlyDSL's buffer stores, the `BufferCopy16b` copy atom and `rocdl.raw_ptr_buffer_store`, emit no
`buffer_store_short_d16_hi`: on a probe that stores the two bf16 halves of one `v_cvt_pk_bf16_f32` apart, each high
half cost one `v_lshrrev_b32` by 16 (FlyDSL 0.5.0) *(field, E23)*. A store through a plain global view
(`UniversalCopy16b`, no buffer descriptor) emits `global_store_short_d16_hi` with no shift and pays 64-bit address
arithmetic per store instead. Neither cost showed in time: the two read the same at 64K and 16M pairs, within 1.2%
*(field, E23)*. An epilogue that stores element by element may have no shift at all: a bf16 GEMM (N=6144, K=2048,
m=4096) with a per-element `BufferCopy16b` epilogue had 128 `buffer_store_short`, 160 `v_cvt_pk_bf16_f32` and no
shift, because LLVM converts each element with its own `v_cvt_pk_bf16_f32 v, x, 0` *(field, E23)*. Read the ISA of
your own epilogue before counting either cost.

## epilogue §5 Cache policy on the store

- **Pass cache-policy bits (`aux`) as a Python int.** `rocdl.raw_ptr_buffer_load`,
  `raw_ptr_buffer_load_lds` and the buffer atomics replace any `aux` that is neither an `int` nor an
  MLIR attribute with `None`, without an error
  (`python/flydsl/expr/rocdl/__init__.py:663-819`). A traced value there silently means "default
  policy".

## epilogue §6 Bounds without per-column masks

FlyDSL applies `mask=` after the element→byte multiply, as `select(mask, off, 0x7FFFFFFF)`.

## epilogue §7 beta = 1 (accumulate into C)

Compiling runs the kernel once, which would accumulate into the caller's C twice (`compile_with_scratch_out`,
GH:86-95).

## small_m §3 Grid size at small M

aiter 0.1.30's tuner (`gemm_a16w16_policy.get_flydsl_a16w16_configs`) has no `tile_m` cap at `max(M, 16)`: at
N=6144, K=4096 its generic ft/ht family keeps `tile_m` up to 32 at M=24, 64 at M=40 and 128 at M=72 and M=104, its
skinny family adds `tile_m` = M rounded up to 8 for M ≤ 128, and at every M from 1 to 104 some candidate covers M in
one block *(field, E24)*.

One M block pays only with the grid held equal: count tiles × split_k against the 256 CUs. On aiter's ft bf16 kernel
(block_n 128, block_k 64, 4 stages; N=6144 and 1024, K=4096, M 24–104), one M block at
split_k 1 took 1.08–1.49× the time of `tile_m` 16, which launches ⌈M/16⌉ times as many tiles; one M block with
split_k = ⌈M/16⌉, the same grid, was 1.37–1.98× faster than `tile_m` 16 *(field, E25)*. At small M, fill the grid with
split-K, not with M blocks. Each of these configurations took 2.0–5.0× the time of aiter's tuned kernel at the same
shape *(field, E25)*: they compare structures, not candidates to serve.

## small_m §4 Split-K

- Split-K must divide K, each split must be whole `tile_k` steps and hold at least `stages` of them; the
  catalog offers 1–13 (`gemm_kernels.py:80-81, 216-226`; the `stages` floor is asserted in `splitk_hgemm.py:155`).
- In that builder `stages > 2` also needs `B_TO_LDS=True` (asserted at `splitk_hgemm.py:948`), and 1–13 is the
  tuner's cap, not the kernel's. At N=1024, K=7168, m=16 (32 output tiles) split-K 7 (tile_k 256) took 0.252 of the
  unsplit time (8.67 against 34.37 µs); split 14, two steps of 256 at 2 stages, built, was correct and took 0.948 of
  split 7's time (8.23 µs); split 28 with tile_k 128 took 1.51× split 14's *(field, E32)*: keep tile_k 256 and stop
  at the stages floor. At N=3584, K=512, m=32 (224 tiles, near one round of 256 CUs) split-K 2 with tile_k 128 took
  1.32× the unsplit tile_k-256 kernel's time *(field, E32)*.
- aiter 0.1.30's gfx950 FT kernel (`flydsl_hgemm`) lifts the first two rules: split 3 at K=7168 and split 8 at tile_k
  256 build, each split getting whole K tiles, and the floor is `stages − 1` tiles per split. Its accuracy falls with
  depth: SNR 46.6 dB at split 3, 40.0 dB at 56, 37.5 dB at 112 (N=1024, K=7168, m=16) *(field, E32)*.
- **A 256-tile cap refuses split-K on larger grids** at launch (`gemm_kernels.py:712-724`); the tuner already
  drops split-K candidates above 128 tiles (`csrc/gemm_a16w16/gemm_a16w16_tune.py:753`).

## small_m §6 Memory-side knobs

- **B's cache policy cannot be raced in aiter's generic kernel**: its global→LDS copy is inline asm with `sc0`
  fixed (`splitk_hgemm.py:542-557`).
- aiter's generic kernel has no XCD band remap: it always keeps the plain order (`swizzle_for_cache_reuse`,
  `splitk_hgemm.py:353-357`).
- **Preload the leading kernel arguments into SGPRs**: `flyc.compile[{"llvm_options": {"amdgpu-kernarg-preload-count": <n args>}}]`;
  the dumped ISA then shows `.amdhsa_user_sgpr_kernarg_preload_length` > 0.
  - The count is a number of kernel arguments, taken from the first one on; the length the ISA shows is a number of
    SGPRs, two per 8 B pointer, and preloading stops at the first argument that is not a plain pointer. LLVM
    describes the option as "How many kernel arguments to preload onto SGPRs". On FlyDSL 0.5.0 three pointer
    arguments gave length 2, 4, 6 and 6 at counts 1, 2, 3 and 16 (a GEMV, m=1, N=896, K=7168), and four pointers
    gave 2, 6 and 8 at counts 1, 3 and 16 (a split-K GEMM, m=128, N=896, K=7168) *(field, E12)*. A count of 16 is
    safe; read the length to see what was preloaded.
  - Pass the operands as `fx.Pointer` (`from_c_void_p`): a raw `torch.Tensor` lowers to a pointer plus a layout
    struct, so only the first pointer is preloaded (length 2 at count 16).
  - Or pass static-layout tensors, `flyc.from_torch_tensor(t, assumed_align=16)`: they lower to bare 8 B pointers,
    so at count 16 all three operands were preloaded (length 6, kernarg segment 24 B), where raw tensors gave length
    2 and 72 B, on the GEMV at m=1 (N=896, K=7168) and m=2 (N=7168, K=512) *(field, E12)*. It changed no time there:
    static layouts at count 16 against raw tensors with no preload option were within 0.8% at m=1 and 2 (N=896,
    K=7168), no difference *(field, E12)*. Expect a gain only where the wait for the kernel arguments is on the
    critical path, and time it.
  - **Not in aiter's bf16 GEMM kernels**; its FlyDSL MoE helpers set it. Several bf16 GEMM kernels of `../cases/`
    use it (`../cases/bf16_small_m_column_strip.md`, `../cases/bf16_k4096_splitk_hgemm.md`).
- aiter's generic kernel does not skip A rows past M: it clamps them to row 0 and loads them
  (`splitk_hgemm.py:512-519`).

## small_m §7 aiter's tuned table at small M

- **A row whose kernel name the catalog cannot parse falls through** to the next padded-M row or the default, with
  only logged warnings (`tuned_gemm.py:163-185` in aiter 0.1.30, three per lookup). That aiter parses only
  `flydsl_hgemm_a{dt}_w{dt}_{out}_t{bm}x{bn}x{bk}x{stages}_ks{s}_w{mw}x{nw}x{kw}_bias{0|1}_ktail0_gm{g}[_stg{n}][_bnt]_p{policy}_{gfx}`
  names (`_HGEMM_KERNEL_RE`, `aiter/ops/flydsl/gemm_kernels.py`), the format of every flydsl row of its own table;
  an older `flydsl_gemm{stages}_..._split_k{s}_...` name, or one with `ktail1`, falls through *(field, E26)*. The gfx
  tag in the name is not compared with the GPU: a row tagged gfx942 is used on gfx950 with no warning. With FlyDSL
  not importable, the lookup of a flydsl row raises `ModuleNotFoundError` instead of falling through
  *(field, E26)*. Falling through costs time: the default it lands on (the skinny kernel or torch) took 1.31–1.73×
  the tuned row's time at M 1–64 (N 256–3072, K 1536–7168) and 1.11× at M=1024, N=256, K=7168 *(field, E26)*. Match
  a copied row against the pattern before trusting it, or re-tune.
- **Tuner filters can delete the winner silently**: the `tile_m ≤ max(M, 16)` cut, `tile_n` having to divide N,
  the 128-tile cap on split-K (`csrc/gemm_a16w16/gemm_a16w16_tune.py:740-755`). Read the candidate count the
  tuner logs for a missing shape before concluding "no candidate".

## wait_free_fold How to write it

In FlyDSL the wait before a split counts in is `rocdl.s_waitcnt(vmcnt=0)` followed by a barrier, and the arrival is
`llvm.atomicrmw(add, …, syncscope="agent")`, which returns the old count (`../gemm/wait_free_fold.md`).

A launch tag reads the dispatch id and the queue pointer with `llvm.call_intrinsic` of `flydsl._mlir.dialects.llvm`,
as the launch-tagged kernels of `../gemm/wait_free_fold.md` do (the conditions the protocol rests on are under that
page's Cost and risk); the calls are in the fold of `../cases/k3_bf16_splitk_narrow_n.md` §1. There and in this
section, `llvm` is `flydsl._mlir.dialects.llvm`, `ir` is `flydsl._mlir.ir` and `T` is `flydsl.expr.typing.T`.

*(field, E10)* The id was the same in every workgroup of a launch, at grids of 64, 512 and 4096 workgroups, eager
and in graph replays, and its high word read 0. It counts packets on an HSA queue, not launches of your kernel: it
grew by 1 between back-to-back launches, by 5 with two fill kernels between them and by 3 per replay of a one-kernel
graph, so do not assume consecutive ids. Streams share queues: of 8 new streams the first got a fresh queue whose ids
started at 0 and the other 7 shared one queue (3 queue addresses among 9 streams), so two streams can read the same
id, while the pair (queue address, id) did not repeat in 24 launches *(field, E10)*. Put queue bits in the tag
(`../gemm/wait_free_fold.md` § Cost and risk). The launch-tagged counter's swap is `llvm.cmpxchg(ptr, expected,
new, llvm.AtomicOrdering.monotonic, llvm.AtomicOrdering.monotonic, syncscope="agent", alignment=8)` on an
`!llvm.ptr<1>`; `llvm.ExtractValueOp(T.i64, res, [0])` is the word it found and `[1]` an `i1`, 1 when it swapped and
0, with the word left alone, when it did not *(field, E10)*. A raw buffer store of a partial with `sc0 sc1` takes
`aux=ir.IntegerAttr.get(T.i32, 17)`, which assembles to `buffer_store_dword … sc0 sc1`. FlyDSL wraps the load
(`rocdl.raw_ptr_buffer_load` takes an int `aux`, `expr/rocdl/__init__.py:791`) but not the store: the generated
`RawPtrBufferStoreOp` raises `TypeError: Invalid attribute value for the key "aux"` (`std::bad_cast`) on a Python int
*(field, E10)*.

## autotune Per-shape autotune and the launch path

> FlyDSL's own kernels take their configuration from the caller; the
> baseline aiter ships its own copies and picks their configuration from offline-tuned tables
> (`../gemm/small_m.md` §7). FlyDSL also ships a general `flydsl.autotune`
> decorator that benchmarks a config list per key (`python/flydsl/autotune.py`).

## autotune §3 Staged searches

In Turbo's MXFP4 staged search (FP4:3170-3377); its epilogue-variant stage is under § Unverified records:
- **Nor does the real launch reuse the race's compiled winners.** The race stores them under the 15-field key
  (FP4:3215-3231), the launch looks them up under 14 fields, without `k_real` (FP4:4519), so the first real launch
  of a shape compiles again, although the docstring says it does not (FP4:3189-3190).

## autotune §5 Cache keys

- Pass truly dynamic values as
  `fx.Int32` arguments. Closure-captured Python dicts are *not* in FlyDSL's JIT cache key
  (`debug-flydsl-kernel.md` § What the cache key sees).

## autotune §6 The launch path

The per-kernel CUDA-graph timer (`../gemm/measurement.md` §1) leaves host launch cost out: the host-side gaps below buy
nothing on it; they matter to an eager caller.

- **Call the `flyc.compile` object, not the `@flyc.jit` function, on any eager path.** On FlyDSL 0.5.0 a
  `@flyc.jit` call traces and lowers the function again on every call: 12–52 ms per call on two fp8 blockwise-scaled
  GEMMs (N=4096, K=1024 and 8192, m 16–4096), against 14.8–16.5 µs for the compiled object. Behind a launch cache
  that binds the signature and builds the key on every call, as the jit path of older FlyDSL does, it took 53–62 µs,
  3.4–3.7× the object's (7-argument launches, and 62 µs at the 9-argument one) *(field, E3)*. Kernel time on the
  CUDA-graph timer is the same on both paths, within 0.2% *(field, E3)*. Do not wrap the tensors with
  `flyc.from_torch_tensor` to save host time: the object compiled on such wrappers took 17.9–20.5 µs per call when
  wrapping per call, and 3.5–5.6% more than with plain tensors when the wrappers were cached per set of buffers, a
  gap that can differ by GPU and is to be timed at your own shape *(field, E3)*.
- **Under CUDA-graph capture: no timing; launch the raw closure or a `flyc.compile` object built before the capture.**
  Turbo launches the raw `@flyc.jit` closure because "a flyc.compile'd object regresses under CUDA-graph capture"
  (`_run_dense`, FP8:3081-3091); on FlyDSL v0.3.2 that held only for an object first built inside the capture
  (`moe.md` § grouped_host_autotune §2).
- **A dispatch layer that calls the `@flyc.jit` closure pays its host cost on every call; an eager caller sees it
  while the kernel is shorter than that cost.** On the same two GEMMs, back-to-back eager calls through the
  bind-and-key jit path took 3.4–3.6× the compiled object's time with 4–8 µs kernels (m=16), 1.84× with a 32 µs kernel
  (K=1024, m=4096) and 1.32× with a 48 µs kernel (K=8192, m=1024), and no different with a 145 µs kernel (K=8192,
  m=4096), where the GPU queue hides the 62 µs of host time *(field, E4)*. Compare host time per call with kernel
  time at your shape; where the host time is the larger, move the entry to the compiled object.

## autotune §7 Failures the race must not hide

**A configuration over the 163840 B LDS limit raises nothing in FlyDSL** (0.3.2 and 0.5.0), at compile or at the
call, and writes none of its output. With static LDS, LLVM prints `local memory (N) exceeds limit (163840)`; with
dynamic LDS it prints nothing. Each eager launch prints `hipErrorIllegalState` (static) or `hipErrorInvalidValue`
(dynamic) on stderr only, and the error stays pending until the next torch kernel raises it as
`torch.AcceleratorError` *(field, E17)*. What a race sees depends on how it launches (a 256-thread probe kernel,
65536 B against 163856–262144 B of LDS):
- A race that launches each candidate eagerly and checks its output with a torch op right after (Turbo's
  `_dense_race`, FP8:3040-3058) drops the over-limit configuration through that `AcceleratorError` and keeps the
  valid one, in either order *(field, E17)*.
- A race that only times eager launches with events raises nothing and times both alike, no difference (the probe's
  eager call is host-bound); the error surfaces at the first torch kernel after the race *(field, E17)*.
- A race that times CUDA-graph replays sees no error. With dynamic LDS the over-limit candidate read 0.21 of the
  valid one's time, so the race picks a kernel that writes nothing; with static LDS no HIP error appeared even on
  stderr, and the two readings were within the run-to-run spread *(field, E17)*.
- A timer that runs a torch kernel between eager launches (a cache flush) raises the pending error and aborts the
  whole race, losing every candidate *(field, E17)*.

Compute each configuration's LDS bytes against 163840 before it enters the race. Where that is not possible, launch
each candidate once, eagerly, into an output preset to a sentinel, synchronize inside `try`/`except`, and compare the
output before timing it.

## correctness §4 Waits, barriers and the scheduler

The monotonic, agent-scope atomic load that keeps a poll loop is
`llvm.LoadOp(…, ordering=llvm.AtomicOrdering.monotonic, syncscope="agent")`. The fence is
`rocdl.sched_barrier(0)`, and the sleep in a poll loop `rocdl.s_sleep(n)`.

## correctness §5 LDS placement and DMA

- **Reordering `@fx.struct` fields moves only fields of equal size and alignment.** With
  `SharedAllocator(static=True)` every leaf is its own `@__shared_alloc_<n>` symbol, numbered in declaration order and
  placed by the backend (`expr/gpu.py:157`): larger alignment first, then larger size, then the symbol name compared
  as a string. With at most 10 leaves that name order is declaration order, so equal-size fields (A/B tiles, ping/pong
  slots) swap offsets when their declarations are swapped: two 4096 B fields x, y land at 0 and 4096, declared y, x
  the other way round. With 11 or more, `_10` sorts before `_2`: 12 fields of 1 KiB declared f00 … f11 land as f00,
  f01, f10, f11, f02 … f09 *(field, E18)*. Read the offsets back (`fx.ptrtoint` of each field's pointer in a probe
  kernel) when they matter.
- **Buffers that must be contiguous go in one field, or use `static=False`.** `SharedAllocator(static=False)` keeps
  declaration order: `a4k, b16k, c8k, d256, e1k` at 0, 4096, 20480, 28672, 28928. The static allocator places
  equal-alignment fields by size, largest first: the same declaration lands as `b16k, c8k, a4k, e1k, d256` at 0,
  16384, 24576, 28672, 29696. Alignment outranks size: a 512 B field aligned to 1 KiB went to 0, ahead of a 2 KiB
  field of 16 B alignment *(field, E18)*.

## correctness §6 Bounds

- Bound ragged edges with `make_buffer_tensor(..., max_size=False, num_records_bytes=...)`, as PS does for A and C
  (PS:263).
- The default `max_size=True` sets `num_records = 0xFFFFFFFF` — no masking.
- `mask=` of aiter's `buffer_ops.buffer_store` / `buffer_load` does not mask on such a descriptor: it selects the byte
  offset 0x7FFFFFFF, which is in range (`../gemm/correctness.md` §6 has what that did).
- Derive every shape-dependent bound from traced arguments; a host integer can be baked into a cached
  kernel and reused for the next shape (`debug-flydsl-kernel.md` § A bound or address
  baked from a host integer).

## correctness §8 Reproducibility and tolerance

A16's split-K adds its partials into the bf16 output with `fx.rocdl.BufferAtomicPkAdd` (A16:362), so it is not
bitwise reproducible.

## measurement §6 Apparatus traps

- **Discard the first readings of a process; `FLYDSL_DUMP_IR=1` does not change the kernel.** On FlyDSL 0.5.0 a
  kernel built under `FLYDSL_DUMP_IR=1` timed the same as the normal build on the CUDA-graph timer (warm-up, 16
  paired rounds): within 1% on a bf16 GEMM (N=1024, K=7168, m 1–128) and a sparse-MLA decode kernel (batch 1 and 64),
  no difference *(field, E7)*. The dump costs host time: it skips the disk-cache lookup (`jit_function.py:1414`;
  :1203 in 0.5.0), so the first call in a process compiles again and writes the dumps, 0.22–0.29 s against
  0.04–0.06 s for the GEMM and 1.12 against 0.23 s for the MLA kernel *(field, E7)*. The first graph reading of a
  process, before any warm-up, read 0.85 of the 16-round median (GEMM, m=1), where the first readings of later
  builds read within 2% of it *(field, E7)*. Keep the dump out of runs whose timer includes the first call
  (`../gemm/measurement.md` §6).

## attribution §9 Readings you cannot trust

- `FLYDSL_DUMP_IR=1` does not change the kernel you time. *(field, E19)* On FlyDSL 0.5.0 a build under it read the
  same as a normal build at six places, from a GEMV (N=1024, K=7168, m=1) through a GEMM at N=1280, K=7168, m=8192
  and a sparse-MLA decode kernel at batch 1 and 64: within 0.8%, no difference, and the same output. On that
  CUDA-graph timer a single reading strayed at most 0.4% from its 16-round median, so a single read 15% off is the
  probe's doing (a compile or a first launch inside the timed region), not the GPU's: distrust a single first read
  whatever the flags (`../gemm/attribution.md` §9).

## gfx942 This book's notes

**`preshuffle_gemm` has no async copy on gfx942.** `preshuffle_gemm` raises `ValueError` for `use_async_copy=True` on
gfx942 (PS:154-157).

**FlyDSL's `hot_loop_scheduler` is the reference use of the hint helpers on gfx942 too.** `preshuffle_gemm` builds
one hint table per tile. On gfx942 it uses the sync-copy pattern of FlyDSL's guide: a prologue places the first LDS reads, then each step is
one VMEM load, a group of MFMAs, one LDS read and a second group of MFMAs, with the next tile's LDS writes at the
tail so they land before the barrier (gemm-optimization §5.3–5.4; PS:402-438).

**FlyDSL's bf16-activation MoE takes the K=16 path on gfx942.** `moe_2stage_a16wmix` picks it in
`a16wmix_use_k16` (`kernels/moe/moe_2stage_a16wmix/utils.py:26-38`). The two 16x16x16 MFMAs per K32 step are at
`gemm1.py:507-510` of that folder, the per-value int4 dequant at `utils.py:132-138`, and A's staging through VGPRs
at `gemm1.py:282-291`.

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- (INDEX Kernel map, FlyDSL v0.3.2 `kernels/gemm/`; the FlyDSL 0.5.0 wheel does not ship these files)
  - `fp8_gemm_4wave.py`: fp8, row-wise scales; NT; B plain or preshuffled. 4 waves 2×2, each a 128×128 quadrant;
    accumulators pinned in AGPR by per-MFMA inline asm; XCD remap. Entry point `compile_fp8_gemm_4w` (:162).
  - `fp4_gemm_4wave.py`: MXFP4 (E8M0 per 32); NT. The fp8 4-wave structure (2×2 waves, 8-buffer LDS ping-pong) with
    the scaled MFMA; scales through LDS. Entry point `compile_fp4_gemm_4w` (:634).
  - `mxfp4_preshuffle.py`: A MXFP4/MXFP6/MXFP8 × B MXFP4 or MXFP8 (preshuffled weights and scales). 4 waves along N;
    A by DMA into a 2-buffer LDS ring; preshuffled B and the scales loaded straight to registers; scaled 16x16x128
    MFMA. Entry point `launch_gemm` (:58).
- (mainloop §8, the same v0.3.2 files) `fp4_gemm_4wave.py`: MXFP4, 2×2 waves, 8-buffer LDS ping-pong, scales through
  LDS, host-side scale and weight preshuffle. `mxfp4_preshuffle.py`: A MXFP4/MXFP6/MXFP8 × B MXFP4/MXFP8, 4 waves
  along N, A by DMA into a 2-buffer LDS ring, preshuffled B and the scales loaded straight to registers, host-side
  scale and weight preshuffle.
- (INDEX FlyDSL version) Turbo main `7615a5a2`'s dense GEMM entries (fp8 NT/NN/TN, MXFP8 NT, MXFP4 NT) ran unmodified
  on the v0.3.2 wheel *(field, E13, E14)*; its other kernels were not run on it.
- (autotune §3) **The epilogue-variant stage of Turbo's MXFP4 staged search does not run at `7615a5a2`.** It looks
  the swizzle winner up under a 13-field key (FP4:3294-3296), the swizzle stage stores its entries under 15 fields
  (FP4:3215-3231), and the `KeyError` is swallowed (`except Exception: pass`, FP4:3374-3375), so every shape keeps
  `(taccw, coop) = (False, False)` (FP4:3289). *(field, E2)* With the key fixed, none of the 18 shapes of a dense
  MXFP4 table picked a variant, in one scored read per arm.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The month is the run's where the record dates it. "Turbo" is Primus-Turbo. The 2026-11 runs on FlyDSL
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
