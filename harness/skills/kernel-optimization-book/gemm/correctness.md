---
title: "GEMM — correctness gates that actually exercise the change, races, and silent-wrong traps"
kind: method
lever: gemm_correctness
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, bf16, mxfp4, mxfp8]
regimes: [pipelined, split-k, inline-asm]
flydsl: 0.3.2
basis: "measured N=3 (every check an evidence line names: bitwise output, SNR against a reference, the final ISA, or kernel time in a CUDA graph with the cache flushed, run again on a second GPU); the §3 bullets marked E3, E4 and E31 and the Unverified records are single records, each with its N under Evidence"
sources:
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py
  - ROCm/FlyDSL@dd8373349:kernels/gemm/gemm_a16w16_gfx950.py:362
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py:142
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_ring_refill_barrier.md
  - cases/bf16_small_m_column_strip.md
  - cases/bmm_bf16_one_launch.md
  - cases/fused_moe_interleave_swiglu.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
  - cases/mhc_fused_post_pre.md
---

# Correctness for a GEMM

> A GEMM that is fast and wrong usually passed its gate. Each case below is a gate that reported clean on a wrong
> kernel, or a probe of the mechanism behind one. Use them to design the gate before trusting it. Numbers marked
> `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end. Use them for
> direction and order of magnitude, not as targets. Debugging a kernel that is already known wrong starts in
> `../flydsl/debug-flydsl-kernel.md`. "A16" is FlyDSL's `kernels/gemm/gemm_a16w16_gfx950.py`.

## Route here when
- You changed the pipeline, a wait, a barrier, the LDS layout, register classes or inline asm.
- A gate passes but you have not shown it runs the code you changed.
- Outputs differ between runs, or only on some shapes, or only after the first call.

**Static checks first.** LDS per workgroup on gfx950 is exactly 163840 B (160 KiB), at 64, 256 and 1024 threads a
workgroup and for static and dynamic LDS alike *(field, E34)*. A CU has the same 163840 B, so one workgroup can take
its whole LDS: LDS-limited occupancy is floor(163840 / LDS per workgroup), and a workgroup over 80 KiB leaves no room
for a second one on its CU. Static LDS over the limit fails at compile time. Dynamic LDS over it (163844 B) fails only
in the launch's return code: a later synchronize returns success and the output keeps what it held, so a wrapper
that ignores the launch status returns a stale output, not a crash *(field, E34)*. Check the launch status, or fill
the output with NaN before the call; on another architecture read `hipDeviceAttributeMaxSharedMemoryPerBlock`. Then
check that tile packing and vector widths match the operand layout; that the writer and the reader apply the same
swizzle or padding (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §3.4)); that accumulator and output
conversions cannot overflow; that edges hold for shapes that do not divide the tile.

## 1. A gate must execute the path you changed

- **Coverage first, repetition second.** A path the gate never runs gives a stable, clean number that looks exactly
  like a pass, and running the gate more times cannot change that; a race jitters between calls, this does not. On a
  FlyDSL bf16 GEMM (M 384, N 1024, K block 64, a two-tile prologue, then a steady loop of two K blocks a trip) with a
  bug in the steady loop's refill, K = 128 (2 K blocks, 0 steady trips) read bitwise equal to the reference on 9 of 9
  calls, as the clean kernel did; K = 256 (1 trip) read 3.0 dB, K = 1024 0.56 dB and K = 4096 0.14 dB *(field, E35)*.
  A gate at the minimum K can report "exact" for broken code.
- Before trusting a gate, compute for its shapes the trip counts the kernel derives (`k_iters`,
  phases per tile, groups that reach the steady loop). A 0 or 1 is an alarm. Keep a second probe
  that reuses the gate's reference and scales the shape up.
- Include the operands production feeds: padded or strided rows, unequal strides, ragged M/N/K. A probe that uses
  only contiguous tensors cannot tell a correct strided branch from a missing one: a FlyDSL bf16 GEMM (N 1024,
  K 1024) read 55.6 dB on contiguous A at M 100 and 384, and −3.0 dB, with no error raised, on A with a padded
  leading dimension (K + 64), because it assumes contiguous rows without asserting it *(field, E36)*. If production
  may pass a view, probe that view or assert contiguity at the call.
- A previously kept change is not a trusted baseline until a gate that covers it has passed.

**Shapes every GEMM gate needs.** Each one forces a path that only runs at an edge:
1. **The minimum trip count.** Take a K where the main loop runs zero times (e.g. `K = 2·BLOCK_K` for a
   loop of `K_ITERS-2` iterations after a two-tile prologue). A loose prologue wait that relies on "the loop
   will drain it later" then has nothing after it, and the epilogue reads LDS that is still being filled.
   `s_barrier` orders waves; it does not drain DMA. Turbo's dense fp8 8-wave kernel special-cases exactly this
   (`gemm_fp8_kernel.py:257-262`).
2. **More tiles than CUs.** Only the second tile on a CU can read what the first one left in LDS; the
   first tile finds an empty slot and computes the right answer. Turbo's MXFP4 kernel leaves the k=1 prologue
   fill in flight only for a caller whose loop wait was computed with that fill outstanding; a caller
   written against a drained prologue reads k=1 before it lands. Skipping the drain is an explicit opt-in
   flag (`k1_watermark`), and the flag is part of the cache key (`gemm_mxfp4_kernel.py:1510-1525`, 765).
3. **The deepest branch of every runtime choice** (the largest split factor, the widest tile, the persistent path).
   Read the kernel's dispatch table and pick, for each branch, a shape that selects it; that is not always a large
   shape. On a FlyDSL bf16 GEMM (N 1024) whose table picks split-K 4 for M ≤ 128 and split-K 1 for M > 256, a bug in
   the split-K fold read 49.05 dB at M 384, K 4096, the same as the clean kernel, and 6.0 dB at M 100 (K 1024 and
   4096) *(field, E37)*: the largest split factor was the one the smallest M selects. Only the split-factor branch
   was measured.
4. **Ragged M, N and K, and K that is not a multiple of the K tile**, for every layout the kernel
   accepts.
5. **The same gate for kernels you did not write.** A shipped kernel's default configuration is also an
   input to verify, not a reference.

Run each gate with at least two calls, fill C with NaN between calls, compare against an fp32
reference built from the dequantized operands, and compare repeated outputs bitwise (§3).

## 2. Call twice; compare from the second call

Every gate calls the kernel at least twice and checks the second and later results. A kernel keeping state that
only its first launch finds clean (a counter or workspace zeroed once and reused, a launch tag that does not change)
is right on its first call after build and wrong on every later one. A split-K 8 fold of a FlyDSL bf16 GEMM (N 64,
K 7168) with its launch tag removed and its counter workspace zeroed once read 47.6 dB (M 1024) and 49.0 dB
(M 2048) on call 0, as the tagged kernel does, and wrote nothing on calls 1–7, in 3 of 3 processes; three split-K
GEMMs whose counters are launch-tagged or whose semaphore is zeroed per call were bitwise identical on calls 0–7
*(field, E38)*. Fill the output with NaN before each call: those calls left the NaN in place, so with one reused
output buffer and no fill they would have shown call 0's correct values. A probe that loads a kernel fresh and calls
it once scores the first call. Work that depends on a first call (atomic counters, semaphores, lazily initialized
workspaces) must be warmed before a probe starts counting.

## 3. Races: bitwise repetition, at the timing shape

- Detect a race by repeating the same inputs and comparing outputs **bitwise**, not by SNR: on a grouped fp8
  GEMM, a race that flipped about 0.17% of repeated runs barely showed in SNR *(field, E3)*.
- Repeat enough: *(field, E4)* 200 runs looked clean where 500 exposed a 1.5e-5 race; for rates near 1e-4 run
  tens of thousands of times. Make a stale partial differ from a fresh one (on the same inputs they are equal): a
  race that read the previous call's partials showed in 0 of 2000 passes with a fixed seed, 57 with a new seed each
  pass and 114 with a fixed seed and the workspace filled with NaN before each call *(field, E31)*.
- Repeat **at the shapes you time**: a race can follow the grid, not the arithmetic. On an fp32 split-K probe
  (8 splits, workgroups numbered split-major, fixed K), partial stores without `sc0 sc1` were bit-exact at 16, 64, 128
  and 1024 tiles and wrong on 20 of 20 launches at 85 and 100 tiles, where every tile's splits land on different
  XCDs *(field, E39)*. The largest grid passed: what decides is whether the tile count is a multiple of 8, the XCD
  count. Include a tile count that is not, as well as the timed shapes.
- Scan the tile count as well as K: at fixed K the tile count alone switched that probe between 0 and 20 of 20
  failing launches *(field, E39)*.
- **Test anything one workgroup hands to another (a split-K fold) with two input sets alternating between calls, at
  a tile count that puts a tile's splits on different XCDs.** With one input set repeated, the stale partial a
  cross-XCD read returns equals the fresh one: on the probe above the missing `sc0 sc1` read clean in every cell at
  85 tiles with one input set, and failed 20 of 20 with two alternating *(field, E39)*. Streams of 16 and 64 CUs and a
  second launch beside the kernel added no detection there, every cell following the XCD rule *(field, E39)*; they
  test residency (§4). Count the tiles whose splits span XCDs for your grid's numbering (read `XCC_ID` back): if it
  is zero at every shape you test, the test proves nothing about cross-XCD visibility. Leaving out the `vmcnt(0)`
  before the counter or the fold loads' cache bits failed no test (0 of 600 launches each, at 64 and 85 tiles)
  *(field, E39)*, so keep what the ISA requires even when the test passes.

## 4. Waits, barriers and the scheduler

- **Read-write distance decides how much may stay in flight.** With two buffers the next phase reads
  what was just written (distance 1): drain fully. With three (distance 2) a partial drain is safe,
  and only then.
- **A partial `vmcnt(N)` must count every pool still in flight**, not the first one: N may be no larger than the
  vector-memory operations of all pools, scratch accesses and stores included, issued after the last one the next
  phase needs, counted in issue order. On an LDS-DMA probe (16 loads a wave in two pools of two stages, 2048
  workgroups of 4 waves) the exact count, `vmcnt(8)`, left no stale slot in 2.0e8 reads; counting one pool's 4-load
  group as slack (`vmcnt(12)`) left about 12–17% of the guarded reads stale, and one load too many (`vmcnt(9)`)
  0.7–2% *(field, E40)*. An off-by-one count is not a rare race. Recount after any change of pools, depth or waves.
- **A partial `vmcnt` retires in issue order; when a longer in-flight tail races, suspect the count or another
  channel, not the hardware.** Memory reads and writes return in issue order
  (`../hardware/gfx950/cdna4/ch04_program_flow_control.md`, `VM_CNT`). With the oldest of 16 LDS-DMA loads sent to a
  cold line and the 15 after it to hot ones, no slot counted as landed by `vmcnt(K)`, K = 0–15, still held its
  sentinel in 4.1e9 reads at 256 and 2048 workgroups, while slots the wait left in flight did *(field, E41)*. When a
  partial wait races, a pool or a scratch access was left out of the count (above), or the data arrives by another
  channel (`ds_read` results: `lgkmcnt`). Prove any partial wait by repetition at the shapes you time.
- **`spill ≠ 0` voids every hand-written partial `vmcnt`.** Scratch loads and stores share `vmcnt`
  with your DMA, so `vmcnt(1)` no longer means "one DMA left". Read `.private_segment_fixed_size`
  and the spill counts first. When spills are zero and it still races, show those numbers
  (`llvm-readelf --notes`) as the evidence that scratch is not the channel; the race is then in a wait that misses
  a pool (above), which a full `vmcnt(0)` fixes, or in another channel, which it does not.
- **Waits written as instruction counts break when the wave count changes.** Recompute them per tile,
  not per instruction, after changing the CTA's waves; the failure signature is "all outputs right,
  determinism passes, every shape passes" until it is not.
- **A side-effecting inline-asm `s_waitcnt vmcnt(0)` keeps earlier loads above it; MFMAs can move past it.** In
  hipcc (AMD clang 23) -O2 and -O3 builds, with or without a `"memory"` clobber, the 4 next-tile global→LDS
  prefetches of a probe stayed above the first of two `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier` drains and never
  landed on the staged tile after them (0 words in 200 launches of 256 workgroups), while 4 of its 16 MFMAs moved
  below the drains *(field, E42)*. Such a drain orders memory, not compute: if what follows must not overlap the
  MFMAs, fence it with `sched_barrier(0)`. FlyDSL builds were not probed; for each new toolchain read the order of
  the prefetch, the MFMAs and the drains in the final ISA.
- `s_barrier` does not drain `vmcnt`; `lgkmcnt` is 4 bits (max 15), `vmcnt` 6 bits (max 63).
- **A ring barrier that lets a DMA refill a slot the waves have read must also wait `lgkmcnt(0)`**: the waves' own
  `ds_read`s of that slot may not have returned. On a FlyDSL bf16 ring GEMM (N 8192, K 4096), `vmcnt(N)` alone before
  the barrier gave wrong output in 83–137 of 300 calls at M 1, 2 and 4 while a second process ran bf16 matmuls on the
  GPU, in none at M 16, and in none at M 2 and 4 run alone; with `vmcnt(N) lgkmcnt(0)` no call was wrong
  *(field, E43)*. A test run alone, or only at larger M, does not show it: test a ring beside a second GPU process
  (`datapath.md` §4).
- **No result may depend on a workgroup that may not have started.** A spin on another workgroup's flag or data
  assumes that workgroup is resident, which holds only while the grid fits what the stream holds at once (CUs
  available × workgroups a CU fits); past that a capped spin that then writes anyway returns garbage, and an
  uncapped one hangs. On an fp32 split-K probe (8 splits, 8 workgroups a CU) in which every split polled all the
  others, the capped poll wrote NaN in every launch exactly where the grid passed that limit: 512 workgroups on 16
  and 32 CUs (not on 64 or 128), 2048 on 16–128 CUs, 4096 on the full 256-CU GPU alone; 2048 workgroups on the full
  GPU beside a second launch failed in 4 of 5 *(field, E44)*. The full GPU is safe only for a grid that fits it. With
  only the split dispatched last polling the earlier ones, no launch of the probe had a NaN on any stream, grid or
  second launch, and neither a FlyDSL bf16 split-K GEMM N 6144 × K 7168 built that way (M 16–893) nor an
  arrival-fold bf16 split-K GEMM N 6144 × K 16384 (M 256 and 512) differed on 16- and 64-CU streams or beside a
  second launch *(field, E44)*. Fold split-K by arrival instead (`small_m.md` §4), or bound the wait and hand the
  share to the split that arrives last (`../attention/split_kv.md` §2, Bounded wait; on a GEMM fold,
  `wait_free_fold.md` § Counter-signals).
- **Read another workgroup's data with a load that misses the CU cache: `sc1` (aux=16), `nt` (aux=2) or `sc0 sc1`.**
  A default or `sc0` load hits the CU's stale copy (`../hardware/gfx950/memory_and_sync.md` §2.4), even when both workgroups
  are on one XCD; `buffer_inv sc0` is a no-op outside TG-split mode.
- **Reading a kernel that polls** (aiter's generic split-K kernel spins): when the body has no `s_sleep` or
  `s_waitcnt`, hipcc (AMD clang 23) -O3 moves the flag load out of the poll loop whatever its cache bits (aux 0,
  `sc0`, `nt`, `sc1`, `sc0 sc1`, `sc0 nt sc1`), so the loop spins on one value or is deleted: a probe never saw a flag
  raised 20 µs later in 2^20 polls *(field, E45)*. The volatile aux bit (bit 31) does not keep the load in the loop
  either; it only puts a `vmcnt(0)` after each load it marks (7 among 8 straight-line loads) *(field, E45)*. On the
  partial loads of the reducer of a FlyDSL bf16 split-K GEMM N 144 × K 7168 the bit cost +45–56% of the GEMM's time
  at M 8–64 and +14–16% at M 112–893 *(field, E45)*. An `s_sleep` (0 or 1) or `s_waitcnt` in the body keeps the load in
  the loop, and so does a monotonic, agent-scope atomic load, as one `global_load … sc1` per pass *(field, E45)*;
  confirm in the final ISA that a load sits inside the loop.

In FlyDSL: `../flydsl/gemm.md` § correctness §4.

## 5. LDS placement and DMA

- **An LDS-DMA `M0` base must never go negative**, even when `M0` plus the instruction's immediate is a valid LDS
  address. A `buffer_load … lds` with `M0` = −4 and `offset:4` (sum 0), −16 and `offset:1024`, or −1024 and
  `offset:2048` wrote nothing anywhere in the 160 KiB of LDS: the wave's whole 1 KiB was dropped, not wrapped, with no
  error *(field, E46)*. Past the top of LDS the drop is per lane: `M0` = 160 KiB − 512 wrote the 512 B that fit and
  dropped the rest, again without wrapping *(field, E46)*.
  - A ring that pre-decrements one slot's base by a K step (`M0` = slot − step with `offset:step`, so one immediate
    serves the global and the LDS address) breaks only on the slot at LDS offset 0, and there only for wave 0, whose
    `M0` is negative. On a 4-wave probe wave 0 lost its whole window (0 of 256 dwords right) at skews of 16 B and
    1 KiB, while waves 1–3, every wave of the next slot and every byte outside the windows were right
    *(field, E46)*. The corruption is deterministic and confined to wave 0's rows of the tile, so it looks unlike a
    race. If one wave's rows are wrong, bit for bit repeatably, print each wave's `M0` first.
  - Keep any skewed role off the slot at offset 0.
- **Separate LDS buffers are laid out by the backend, not in declaration order.** hipcc (AMD clang 23) placed static
  `__shared__` arrays largest first, in declaration order only among equal sizes: A 1 KiB, B 8 KiB, C 2 KiB went to
  B 0, C 8192, A 10240 *(field, E47)*. An array the kernel stops using is removed and the others move: with B unused,
  sizes (2, 2, 2) KiB moved C from 4096 to 2048, and sizes (16 B, 8 KiB, 16 B) moved A from 8192 to 0 and C from 8208
  to 16; `group_segment_fixed_size` equalled the sum of the used arrays every time *(field, E47)*. An arm that stops
  using one buffer thus changes the others' addresses, banks and alignment: read `group_segment_fixed_size` and the
  buffers' addresses before interpreting an LDS-placement result. A pool addressed as one base plus immediates must
  be one allocation. FlyDSL's own allocator was not probed.

In FlyDSL: `../flydsl/gemm.md` § correctness §5.

## 6. Bounds

- **A bf16, f16, int8 or fp8 MFMA ignores EXEC.** With EXEC set by inline asm to lane 0, lanes 0–31, lanes 32–63,
  alternating groups of 16, or none, `v_mfma_f32_16x16x32_bf16` wrote its full result to all 64 lanes while a
  `v_mov_b32` in the same asm block was masked; `v_mfma_f32_32x32x16_bf16`, f16 16x16x32, `v_mfma_i32_16x16x64_i8`
  and fp8 `v_mfma_f32_16x16x128_f8f6f4` and 32x32x64 did the same *(field, E48)*. A divergent `if tid < 32:` around
  an MFMA therefore overwrites the accumulators of the "inactive" lanes; when the operand loads were only used inside
  the branch, LLVM sank them into it and no lane held the right sum *(field, E48)*. The F32-input MFMAs (16x16x4,
  32x32x2) do look at EXEC but mask uncleanly: partial sums, and masked lanes of an active group written; only
  EXEC = 0 writes nothing *(field, E48)* (`../hardware/gfx950/matrix_core.md` §2). No mask is safe for any of them.
  Bound ragged tiles through the buffer descriptor (operands read as zero) or select whole tiles; never mask an MFMA
  with a branch.

- Bound ragged edges with the descriptor's `num_records` set to the real size: out-of-range loads return zero and
  out-of-range stores are dropped. The bound is free: on a FlyDSL probe gathering 8 dwords a thread, unguarded loads
  under the real size and under a maximal `num_records` were within 2% of each other at 1–2048 workgroups of 256
  threads, one scalar instruction apart in the ISA *(field, E49)*. An `if` around each of 8 stores a thread cost
  nothing measurable either: against the same stores dropped by the descriptor it was within 2% at 1–2048 workgroups
  with all or half the rows valid, although it adds 8 branches and 18 instructions *(field, E50)*. Around loads an
  `if` does cost (below): use the offset guard for loads; for stores choose by convenience.
- Bound indices derived from data with the buffer's real size in the descriptor, not a maximal `num_records`.
- **A load or store masked by swapping in a sentinel byte offset (0x7FFFFFFF, what aiter's `buffer_ops` does for
  `mask=`) is dropped only when `num_records` really bounds it.** Under a maximal `num_records` (`0xFFFFFFFF`, a
  descriptor made without a size) that offset is in range: a masked store wrote the byte 2 GiB past the base, and a
  masked load read that byte in all 64 lanes instead of 0; with `num_records` = 64, the view's size, nothing was
  written and every lane read 0 *(field, E51)*. An index merely past the data is in range under a maximal
  `num_records` too: 64 of 64 bytes stored, 64 of 64 lanes loaded nonzero *(field, E51)*. Depending on what is mapped
  2 GiB past the base, such a store silently corrupts another tensor or faults. Give every descriptor that serves a
  mask or a ragged edge the buffer's real size.
- **Guard a load by its offset, not by `if`.** On a FlyDSL probe gathering 8 rows a thread (rows a 256 B line apart,
  validity divergent within the wave), an `if` around each load with the value used inside gave 8 branches and a
  `vmcnt(0)` after each load, so the loads ran one at a time; an out-of-range offset under the real `num_records`
  gave no branch and one chain of waits (`vmcnt(6)` … `vmcnt(0)`) *(field, E52)*. What the `if` costs depends on the
  workgroup count and on how many rows are invalid. With all rows valid it was 10–11% slower than the offset guard at
  1 and 16 workgroups of 256 threads and within 2% at 256 and 2048; at 64 the two GPUs did not agree and the two arms
  were within the run-to-run spread. With half the rows invalid it was 36–39% slower at 1–64 workgroups, 13% at 256
  and 5.3% at 2048 *(field, E52)*. Values assigned inside the `if`s and used only after the last one leave one
  `vmcnt(0)`; that form was within 2% of the offset guard at every count with all rows valid and up to 64 workgroups
  with half invalid, and 4.3–4.4% slower at 256 and 2048 with half invalid, a gap small enough to differ by GPU and to
  be timed at your own shape before it is relied on *(field, E52)*. The offset guard never lost.
- Prove a grid or index decode is an in-bounds permutation offline before timing it: an
  out-of-bounds write can look like a speedup.

In FlyDSL: `../flydsl/gemm.md` § correctness §6.

## 7. Register classes and inline asm

- **asm that writes an MFMA accumulator into AGPRs hides the hazard from the compiler**: put the wait states in the
  asm string yourself, after the tail iteration's MFMAs only; chained MFMAs on the same accumulator needed none
  between them *(field, E53)*. LLVM's gfx950 hazard model (ROCm clang 23) puts 8 wait states between an MFMA writing
  AGPRs and a `v_accvgpr_read` of it for `v_mfma_f32_16x16x32_bf16` and fp4 `v_mfma_scale_f32_16x16x128_f8f6f4`, 12
  for its fp8 form and for fp4 `32x32x64`, and 20 for fp8 `32x32x64`; on MI355X these were exactly the fewest with no
  wrong output when the last-written accumulator is read first *(field, E53)*. Read in register order, 6 and 8
  sufficed for the fp4 and fp8 `32x32x64` forms; a read order that passes with fewer is no licence to cut them. Read
  the count for your instruction from an `llc` probe with the intrinsic. With no wait states 43–100% of the probe's
  accumulators were wrong, and the wrong values were the chain without its tail MFMA for 75–100% of them on the
  32x32 forms but for only 0.3–5% on the 16x16 forms *(field, E53)*: a lost tail contribution is not the only
  signature. Compare bitwise or per accumulator, not by SNR.
- **The reverse too:** asm that *reads* an MFMA destination gets no wait states from the compiler: 0 before an asm
  `v_max3_f32` over the results of five MFMA forms, against 8–20 before the same max written as plain ops, and with
  the asm 82–100% of the probe's lanes were wrong *(field, E53)*. Whether a kernel's outputs come out wrong then
  depends on what the scheduler puts in between. On a FlyDSL bf16 split-K GEMM N 6144 × K 16384, an asm `v_max3_f32`
  over the accumulators with 3 instructions after the MFMA left 1.4–1.5% of the outputs wrong at M 256 and 512 (SNR
  17.6–19.9 dB against 61.8–62.2 dB; 63–70% of the wrong ones off by a power of two), and the same source with a
  schedule that put 46 instructions in between was bitwise right *(field, E54)*. A passing correctness test does not
  clear such asm: write the op as plain ops (`math.absf` and `arith.maxnumf` compile to the same `v_max3_f32` with
  its wait states) or put the instruction's wait-state count at the top of the asm string. A drop in `s_nop` count
  after moving code into asm is a red flag, not a saving.
- **An untied asm pin into AGPRs (output `"=a"` and input `"v"` as two operands) silently deletes the operand.** It
  compiles and runs but emits no copy (0 `v_accvgpr_write`), so the output is an uninitialized AGPR: 100% of a
  probe's outputs were wrong, scalar and MFMA-accumulator forms alike; tied (`"=a"` with `"0"`) it emitted the copy
  and none were wrong *(field, E55)*. The moves and spills it saves are the value it lost.
- **An asm output in arch VGPRs that is written before the asm has read all its inputs needs `&` (early
  clobber).** Without it the register allocator may legally place an input (an LDS base, an offset, a second copy of
  a tied value) inside the output range. In four probe forms (one output; four outputs with a base and an offset
  input; an output tied with `"0"`; a `"+"` output) it did so every time without `&` and every lane was wrong; with
  `&` no input shared an output register and every lane was right *(field, E56)*. Whether a kernel collapses depends
  on the allocation around the asm, so some shapes pass and others fail while the ISA count checks stay green: add
  `&` to every output written before the last input is read. `&` combines with a tied operand (`"=&v"` with `"0"`, or
  `"+&v"`): the output keeps the tied input's register and every other input is kept out of it *(field, E56)*.
- In `$n` numbering, tied inputs count: in `"=v,0,v,v"`, `$1` is the tied input.
- The constraint rules for a whole-loop asm region (literal `src2=0` for a zero accumulator, `~{scc}`
  around an asm loop, every `=&s` output written) are in `mainloop.md` §4; how to set the
  `amdgpu-agpr-alloc` attribute in FlyDSL is in `../flydsl/gemm.md` § mainloop §4.

## 8. Reproducibility and tolerance

- **Split-K with atomics is not bitwise reproducible** once an output element receives three or more terms; two
  partials on a C that is not zeroed (a bias, an old value) are three. A split-K that adds its partials into the bf16
  output with packed atomics sums in arrival order and rounds each partial to bf16 as it lands (`grid_pricing.md`
  §2). On a FlyDSL bf16 split-K GEMM N 1536 adding its partials with packed bf16 atomic adds (K 6144–7168,
  M 1–256), 2 partials on a zeroed C gave one output in 200 launches at M 1, 64 and 256; 4 partials gave 200
  distinct outputs in 200 launches at M 1, 64 and 256, 14 partials 200 at M 1 and 64, 3 partials 200 at M 64 and
  134–156 at M 1; 2 partials on a C
  preloaded with a bias gave 73–90 distinct at M 1 and 198–200 at M 64 and 256 *(field, E57)*. Two partials on a
  zeroed C repeat only because 0 + a is exact and a + b commutes; do not rely on it if C is ever preloaded. Runs
  that repeated bit for bit do not show the order is fixed. Gate atomic split-K on a calibrated tolerance against an
  independent reference, not on bit equality with the previous build. Where the caller requires two runs to give
  the same bytes, reduce the splits in a fixed order: fp32 partial planes folded in split order by the
  last-arriving workgroup gave one output in 200 launches at M 1, 64 and 256 *(field, E57)*.
- A changed reduction order is a changed result: compare against a third reference rather than
  old-vs-new maximum difference.
- Timed autotuning that picks configurations per run can make outputs differ across runs when the configurations
  sum in different orders; pin the configuration for determinism checks.
- Compare only the region the kernel is specified to write, using the harness's own input tensors.

In FlyDSL: `../flydsl/gemm.md` § correctness §8.

## 9. Low precision: validate in order

1. conversion and packing; 2. scale handling; 3. the math against a dequantized reference; only then
4. performance. Block-scaled probes need random E8M0 exponents (e.g. `torch.randint(122, 132)`), not
scales quantized from `randn` data: 32-element N(0,1) blocks fall on two adjacent power-of-two exponents, about
three in four on one, so a kernel applying the wrong scale set can read almost the same as a correct one.
   - The share depends on the data's scale: N(0, 1) put 77.3% of 32-element blocks on one exponent and 99.8% on two,
     N(0, 1.25) 93.2% on one, N(0, 0.75) and N(0, 1.5) 78.1% *(field, E58)*. A `randn` probe at another scale can be
     less diverse still.
   - A tail phase that reuses the scales of two phases earlier multiplies the tail's products by 2^d wherever the
     stale exponent differs. On an exact model of an MXFP4 GEMM (M = N = 256, both operands' tail scales stale),
     `randn`-derived scales did not hide it, but read it about 6 dB more leniently than random E8M0 exponents: with a
     tail of 128 at K 1024, 2880, 7168 and 16384, 12.9 / 6.5, 17.4 / 10.8, 21.3 / 15.1 and 24.9 / 18.6 dB, against
     400 dB (the cap) for the right GEMM *(field, E58)*. The tail's share of K sets the reading: a tail of 256 at
     K 1024 read 9.9 / 3.4 dB, of 1024 at K 7168 12.2 / 5.9 dB *(field, E58)*, so a fixed dB gate tuned at short K
     passes a broken tail at long K. Spreading row and column magnitudes (2^U(−4, 4)) on the `randn` data did not make
     it more sensitive: 16.9 against 17.4 dB at K 2880 *(field, E58)*. Use random exponents, and gate on the right
     kernel's own SNR against the dequantized reference.

## Related
`../flydsl/debug-flydsl-kernel.md` · `mainloop.md` · `datapath.md` ·
`schedule_and_locality.md` · `measurement.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §1: *(field, E1)* A steady-state bug in a grouped MXFP4 GEMM passed repeatedly at 55.09 dB; with four times the K
  the same code read 19.40 dB on one of its two weight-gradient GEMMs (55.46 dB on the other).
- §2: *(field, E2)* A kernel was clean on its first call after compilation (55.54 dB) and 33 dB from the second call
  on, with different elements wrong on each call. The harness scored the first call, so the race stayed hidden.
- §3: *(field, E5)* Narrow shapes of a grouped MXFP8 GEMM passed a determinism check while the timing shapes had
  134–389 bad rows; *(field, E6)* on a dense MXFP4 GEMM N 5120 × K 2944, M = 32768 failed every time while M ≤ 8192
  was clean 8/8.
- §3, §4: A race that only appears on the deepest-K shape can sit at a pipeline-drain seam *(field, E8)*: in a
  grouped MXFP4 GEMM built with FlyDSL 0.2.4, two drains before an epilogue that reused the operand LDS still let
  staged data be overwritten, only on the deepest-K shape. `sched_barrier(0)` after the drains fixed it (0/10 bad
  reads vs 3/30) at about 0.7% of time; a mask that kept memory operations in place and let ALU/MFMA cross (`0x40F`)
  made it worse on one token distribution (6/11 bad, against 1/15 for the clean tree), so the cause of that race is
  not known.
- §4: *(field, E5)* On a grouped MXFP8 GEMM a wait counted as leaving a whole iteration in flight (`vmcnt(8)`) raced
  on the wide shapes while `vmcnt(6)` was bitwise clean.
- §5: The negative `M0` of a pre-decremented ring slot showed on an MXFP4 dense GEMM as exactly one tile index wrong
  (55.5 → 14.8 dB) *(field, E11)*, or, with a static rotation, rows 0–31 of every tile wrong *(field, E12)*.
- §6: *(field, E18)* On a fused MoE sort + quant kernel 8 `if`-guarded row loads took 14.3–18.3 µs at 40–112 tokens,
  9.2–10.5 µs with an offset past the bound. *(field, E19)* A scatter fused into a MoE sorting kernel, storing
  through a max-size descriptor with a masked store, faulted; an out-of-range index in its place ran correct.
- §7: *(field, E14)* With no wait states after inline-asm MFMAs writing AGPRs, two of 64 accumulators of an MXFP8
  GEMM lost the last K iteration's contribution while SNR stayed at 37–45 dB.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The month is the run's where the record dates it; where only a note records the number, the line says
so. "Turbo" is Primus-Turbo. A line that ends with `check:` names the test case that measures it; the others are
single records.

- E1 [2026-09, gfx950, FlyDSL 0.2.4, N=1, SNR probe built on the gate's own reference with only `m_per` (rows per group, the K of a weight-gradient GEMM) changed; one reading per token distribution] a quarter-M boundary body that reused the N body's half-width steady-state fill: at `m_per=256`, the gate's value (1–2 K blocks per group, so the dispatcher takes the `nval<4` branch and the steady-state loop never runs), fc1_wgrad 55.09 / fc2_wgrad 55.09 dB; at `m_per=1024` 55.46 / 19.40 dB (19.35 on the skewed distribution); the gate had kept reporting 55.09 dB (gpt-oss-20b MXFP4 grouped MoE MLP, the two variable-K weight-gradient GEMMs)
- E2 [2026-09, gfx950, FlyDSL 0.2.4, N=?, SNR of each call of one compiled closure, the harness's process state rebuilt from its own functions] the `_ROWSPLIT` path (fp4 row pitch ≡ 64 mod 128): first call after compilation 55.537 dB, every later call 33.136 dB (a second probe: call 0 55.54, calls 1 and later 33–34 dB); `compile_with_scratch_out` runs the kernel once while compiling and the harness's SNR read that call; 20 of 20 fixed-seed repeats differed bitwise (gpt-oss dense MXFP4 GEMM, K=2944, `g_QKV_fwd` and `g_op_fwd`)
- E3 [2026-07, gfx950, FlyDSL ?, N=?, bitwise repeat test] bit flips at about 0.17% of repeated runs barely show in SNR; only bitwise repeats of 30000 or more runs catch them (Turbo grouped fp8 tensorwise weight-gradient GEMM, 4 waves; unverified)
- E4 [2026-05, gfx950, FlyDSL ?, N=?, bitwise repeat gate (det) over 200, 500 and 1000 runs] the path-J `ds_read_b64_tr_b8` read hint `vmcnt_hint` ≥ 4 raced at det 1.5e-5, which surfaced only at ≥ 500 runs; 200 runs gave a false pass; `vmcnt_hint=3` det 0 over 1000 runs (Turbo dense fp8 tensorwise TN GEMM, 8192×8192×28672; Primus-Turbo 424fe26b)
- E5 [2026-07, gfx950, FlyDSL ?, N=?, repeated runs compared bitwise by a probe; the bench's own det gate on narrow shapes] the A1 pool moved to prefetch distance 2 with `vmcnt(8)`, a whole iteration in flight by issue order, raced; with the `b1` LDS reads also moved before the first barrier, at N=2944 389 and at N=5632 134 of 131072 rows differed, maxabs 16.0, while the bench's det gate on narrow shapes passed; `vmcnt(6)`, one iteration's issue count minus its first group, 4 shapes × 4 repeats bitwise identical (gpt-oss MXFP8 grouped GEMM, NT forward)
- E6 [2026-09, gfx950, FlyDSL 0.2.4, N=8, fixed-seed bitwise repeat probe, 8 repeats per M] N=5120, K=2944, scanning M: M=32768 (2560 tiles) 8 of 8 differed; M=8192 (640 tiles), 4096 (320) and 2048 (160) 0 of 8 (the kernel and round of E2)
- E8 [2026-09, gfx950, FlyDSL 0.2.4, N=10, corrupted gate readings counted across repeated bench runs (the gate data are identical every run), per arm and token distribution; price from same-session palindrome pairs B A A B B A A B, 4 reads per arm] DeepSeek-V3 geometry (K=7168; the gpt-oss and Qwen3 geometries, K 2880 and 4096, clean): clean tree 1/15 + 2/15 = 3/30 readings corrupted; `sched_barrier(0)` after the two drains, together with an SRD hoist shown bitwise-equivalent, 0/5 + 0/5; the mask `0x40F` on the clean tree 6/11 on the balanced distribution and 0/11 on the skewed one; hoist + `sched_barrier(0)` −0.72 gm (pairs +0.65 / +0.32 / +1.07 / +0.82 on scores of 107–110), the hoist alone +0.03 gm (gpt-oss-20b-shaped fused MoE FC2 dgrad, an MXFP4 grouped GEMM with a dGLU and dual-quantization epilogue)
- E11 [2026-09, gfx950, FlyDSL ?, N=?, correctness bisect probe; wrong outputs bitwise repeatable] a three-slot A ring whose rotation put the role with the base pre-decremented by a K block on the leaf at LDS offset 0: SNR 55.535 → 14.8 dB, exactly 512 of 2048 256×256 blocks wrong (one tile index per workgroup), `block_rel_max` 1.25; with the period-4 slot table ((0,1),(2,1),(0,2),(1,2)) 55.535 dB and `|C|sum` bitwise equal to the baseline (MXFP4 dense NT GEMM, whole-loop kernel)
- E12 [2026-10, gfx950, FlyDSL ?, N=?, correctness probe on the tuning run's shapes] a barrier-free three-slot rotation, static per tile: rel 8e-4, M rows 0..31 of every tile wrong in all N columns (wave 0's first M0 window, 4096 B); slot pairs (0,1), (0,2), (1,2) passed and (1,0), (2,1), (2,0) failed (MXFP4 dense dgrad/wgrad GEMM, training shapes)
- E14 [2026-09, gfx950, FlyDSL ?, N=1, first correctness test of six shapes, then a per-K-iteration probe (`--keep-ki`)] inline-asm MFMAs writing their accumulators to AGPRs with no wait states before `v_accvgpr_read`: all six shapes failed at SNR 37–45 dB; the errors sat in 2 accumulator quads per wave, and only the tail K iteration's contribution was lost; with 18 wait states after the tail iteration's MFMAs, five shapes were bitwise equal to the baseline and the sixth within the baseline's own split-K nondeterminism (MXFP8 dense NT GEMM, five production linears with activation quantization)
- E18 [2026-10, gfx950, FlyDSL 0.3.2, N=?, per-kernel Kineto median, 1 GiB read flush before each call] a fused MoE sort + quant kernel prefetching 8 rows per thread at 40 / 64 / 112 tokens: loads guarded by per-row `if` 14.26 / 15.96 / 18.32 µs, unguarded 9.52 / 10.34 / 10.64, out-of-range offset for missing rows 9.16 / 10.22 / 10.48 (896 experts, top-16, model dim 3584)
- E19 [2026-10, gfx950, FlyDSL 0.3.2, N=1, one run] a scatter fused into a MoE sorting kernel, storing through a max-size descriptor with `buffer_store(mask=)`: GPU memory fault, a write to a read-only page; the same kernel with an out-of-range element index instead ran and matched (max_diff 0) (fused MoE EP8 prefill, n_tokens 9397 and 16384)
- E31 [2026-11, gfx950 (MI355X), hipcc, N=2000 passes per arm, each output compared bitwise with a race-free reference] a split reduction whose readers, not waiting, pick up slots written by the previous call: one seed every pass exposed the race in 0 passes, a new seed every pass in 57, two seeds alternating in 45, one seed with the slots filled with NaN before each call in 114 (HIP probe kernel)
- E34 [2026-11, gfx950 (MI355X), hiprtc (AMD clang 23), N=3, device attributes read, then kernels launched with a given static or dynamic LDS size, every byte written and read back reversed and checksummed, run again on a second GPU] LDS per workgroup: `hipDeviceAttributeMaxSharedMemoryPerBlock` 163840 B, torch's `shared_memory_per_block` 163840 B, the per-CU attribute 163840 B; dynamic LDS of 163840 B launched and read back at 64, 256 and 1024 threads, 163844 B refused by the launch's return code while the next synchronize returned success and the output was left untouched; static LDS of 163840 B compiled and ran, 163844 B refused at compile time (HIP probe kernels) check: checks/gemm__correctness__00_route_here_when/check_1.py
- E35 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR of each of 3 calls against the baseline, 200 dB the cap for bitwise equal, run again on a second GPU] a bug in the steady loop's refill (the second stage refills tile k+1 instead of k+2) against the clean kernel, M 384, N 1024, K block 64: K 128 (0 steady trips) 200 / 200 dB on 9 of 9 calls; K 256 (1 trip) 3.0 / 200 dB; K 1024 (7) 0.56 / 89.0 dB; K 4096 (31) 0.14 / 49.0 dB (FlyDSL bf16 GEMM N 1024 × K 4096, register-pipelined main loop with a two-tile prologue) check: checks/gemm__correctness__01_1_a_gate_must_execute_the_path_you_chang/check_1.py
- E36 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR against an fp32 reference on the same inputs, 3 calls a process, run again on a second GPU] the unmodified kernel at N 1024, K 1024: contiguous A 55.6 dB at M 384 and M 100; A as a row-strided view with leading dimension K + 64, −3.0 dB at both, no error raised (FlyDSL bf16 GEMM N 1024 × K 4096, its split-K 4 and split-K 1 configurations) check: checks/gemm__correctness__01_1_a_gate_must_execute_the_path_you_chang/check_1.py
- E37 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR against the baseline, 3 calls a process, run again on a second GPU] a split-K fold that drops the last wave's partial against the clean kernel: M 100 (split-K 4) K 1024 6.0 / 98.2 dB, K 4096 6.0 / 49.1 dB; M 384 (split-K 1) K 4096 49.05 / 49.05 dB (FlyDSL bf16 GEMM N 1024, its dispatch table: split-K 4 for M ≤ 128, 1 for M > 256) check: checks/gemm__correctness__01_1_a_gate_must_execute_the_path_you_chang/check_1.py
- E38 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 fresh processes, SNR of call 0 after build and of calls 1–7 against the baseline, output filled with NaN before each call, calls compared bitwise, run again on a second GPU] split-K 8 fold with the launch tag removed and its counter workspace zeroed once: call 0 47.6 dB (M 1024) and 49.0 dB (M 2048), calls 1–7 left the NaN fill everywhere, in 3 of 3 processes; the same fold launch-tagged (N 64 × K 7168, M 1024 and 2048), a split-K GEMM with a launch-tagged tile counter (N 1536 × K 7168, M 80 and 336) and an a8w8 blockwise-scaled GEMM whose split-K semaphore is zeroed per call (N 4096 × K 8192, M 16 and 512): calls 0–7 bitwise identical, 47.6–92.7 dB (FlyDSL bf16 and a8w8 GEMMs) check: checks/gemm__correctness__02_2_call_twice_compare_from_the_second_cal/check_1.py
- E39 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, 20 launches a cell compared bitwise with a race-free reference, a warm launch before each cell, `XCC_ID` read back, streams: full GPU, 64 and 16 CUs, full and 16 CUs with a second launch beside, run again on a second GPU] fp32 split-K arrival fold, 8 splits, workgroup = split × tiles + tile, fixed K: partial stores without `sc0 sc1`, two input sets alternating, 20 of 20 launches differed in every cell at 85 and 100 tiles (every tile's splits on several XCDs), 0 of 20 at 16, 64, 128 and 1024 tiles (none); the same bug with one input set repeated, 0 of 20 in every cell at 85 tiles; without the `vmcnt(0)` before the counter, or with the fold loads' cache bits removed, 0 of 300 launches at 64 tiles and 0 of 300 at 85 each (HIP probe kernel) check: checks/gemm__correctness__03_3_races_bitwise_repetition_at_the_timing/check_1.py
- E40 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, LDS slots filled with a sentinel, then 16 `global_load_lds_dword` a wave in two pools of two stages, then the wait, then stage 0 of both pools read; loads, waits and reads in inline asm; 2048 workgroups of 4 waves; run again on a second GPU] sentinels found in 6.7e7 reads per run, at three placements of the cold lines: `vmcnt(8)` (both pools' stage 1 counted) 0; `vmcnt(9)` 5.0e5–1.4e6; `vmcnt(12)` (one pool's 4-load group counted as slack) 7.8e6–1.15e7 (HIP probe kernel) check: checks/gemm__correctness__04_4_waits_barriers_and_the_scheduler/check_1.py
- E41 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, LDS slots filled with a sentinel, 16 LDS-DMA loads a wave, `vmcnt(K)`, then the slots read; loads, waits and reads in inline asm; run again on a second GPU] the oldest load to a cold line of a 1 GiB buffer and the 15 after it hot, K = 0–15, 2048 workgroups of 4 waves, and at K 1, 8 and 15 also all 16 cold and 256 workgroups: 0 sentinels in 4.1e9 reads of slots counted as landed; slots the wait left in flight held sentinels (2.4e3–7.6e7 a cell) (HIP probe kernel) check: checks/gemm__correctness__04_4_waits_barriers_and_the_scheduler/check_1.py
- E42 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23) -O2 and -O3, with and without a `"memory"` clobber, N=3, final ISA of each build read and 200 launches of 256 workgroups each, run again on a second GPU] 4 next-tile `global_load_lds` prefetches into LDS the epilogue reuses, then two side-effecting inline-asm drains `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier`: in all four builds the prefetches stayed above the first drain and 4 of 16 MFMAs moved below the drains; 0 prefetched words in the staged tile (HIP probe kernel) check: checks/gemm__correctness__04_4_waits_barriers_and_the_scheduler/check_1.py
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 300 calls a cell compared with the baseline and two runs of each call compared bitwise, alone or beside a second process running bf16 8192³ matmuls, run again on a second GPU] ring with `vmcnt(N)` only before the barrier, beside the second process: wrong in 83–137 of 300 calls at M 1, 2 and 4, two runs differing in 146–221; at M 16 0 of 300; alone at M 2 and 4 0 of 300; with `vmcnt(N) lgkmcnt(0)` 0 wrong in every cell (FlyDSL bf16 ring GEMM N 8192 × K 4096) check: checks/gemm__correctness__04_4_waits_barriers_and_the_scheduler/check_4.py
- E44 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23) for the probe, FlyDSL 0.5.0 for the GEMMs, N=3, 5 launches a cell on the full GPU, streams of 16, 32, 64 and 128 CUs, and the full GPU and 16 CUs with a second launch beside, run again on a second GPU] fp32 split-K probe, 8 splits, every split polling all the others with a capped poll that then writes NaN: NaN in 5 of 5 launches at 512 workgroups on 16 and 32 CUs (0 on 64, 128 and the full GPU), at 2048 on 16–128 CUs (0 on the full GPU alone, 4 of 5 beside a second launch), at 4096 on every stream, the full GPU alone included; 128 workgroups 0 everywhere; only the split dispatched last polling, 0 in every cell; FlyDSL bf16 split-K GEMM N 6144 × K 7168 whose last split polls (M 16, 64, 112, 512, 893) and arrival-fold bf16 split-K GEMM N 6144 × K 16384 (M 256, 512): 0 launches differing bitwise from the full-GPU output (HIP probe kernel and two FlyDSL GEMMs) check: checks/gemm__correctness__04_4_waits_barriers_and_the_scheduler/check_2.py
- E45 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23) -O3 for the probes, FlyDSL 0.5.0 for the GEMM, N=3; probes: final ISA's poll loop read and 10 launches with the flag set 20 µs after the poller starts, at most 2^20 polls; GEMM: graph timer with the cache flushed, paired rounds; run again on a second GPU] a buffer-load poll with an empty body under aux 0, `sc0`, `nt`, `sc1`, `sc0 sc1`, `sc0 nt sc1`, bit 31 and bit 31 + `sc0 sc1`: no load inside the loop, flag seen in 0 of 10; with `s_sleep 1`, `s_sleep 0` or `s_waitcnt 0` in the body, or a monotonic agent-scope atomic load: loads inside the loop, flag seen in 10 of 10; 8 straight-line loads with bit 31: 7 `vmcnt(0)` between them, without it 0; the GEMM's reducer partial loads with bit 31 added, time over without: M 8 1.559, M 24 1.560, M 64 1.451, M 112 1.157, M 893 1.142, both outputs equal (HIP probe kernels, FlyDSL bf16 split-K GEMM N 144 × K 7168) check: checks/gemm__correctness__04_4_waits_barriers_and_the_scheduler/check_3.py
- E46 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, all 160 KiB of LDS filled with −1, one `buffer_load_dwordx4 … offen offset:imm lds` a wave, all of LDS read back, run again on a second GPU] one wave: `M0` 0 and 1024, 1024 B landed at `M0` + imm; `M0` −1024 (imm 0 and 2048), −16 (imm 1024), −4 (imm 4): 0 B written anywhere; `M0` 163328: 512 B written, the rest dropped, no wrap; 4-wave ring, wave w at slot × 4096 + w × 1024 with `M0` = window − skew and imm = skew, skews 16 B and 1 KiB: at slot 0 wave 0 (`M0` −16 or −1024) 0 of 256 dwords right, waves 1–3 256 of 256, 0 B outside the windows; at slot 1 every wave 256 of 256 (HIP probe kernels) check: checks/gemm__correctness__05_5_lds_placement_and_dma/check_1.py
- E47 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3, three static `__shared__` arrays A, B, C, the kernel writes their LDS addresses back, B used or unused, `group_segment_fixed_size` read, run again on a second GPU] sizes (1, 8, 2) KiB: B 0, C 8192, A 10240, 11264 B total; B unused: C 0, A 2048, 3072 B; (2, 2, 2) KiB: A 0, B 2048, C 4096; B unused: C 2048, 4096 B; (16 B, 8 KiB, 16 B): B 0, A 8192, C 8208; B unused: A 0, C 16, 32 B; (8, 1, 2) and (4 KiB, 16 B, 4 KiB) also largest first, totals the sum of the used arrays (HIP probe kernel) check: checks/gemm__correctness__05_5_lds_placement_and_dma/check_2.py
- E48 [2026-11, gfx950 (MI355X), hipcc (AMD clang 23), N=3 processes of 3 launches, EXEC set by inline asm right before the MFMA, results compared with full EXEC, run again on a second GPU] under EXEC = 0x1, lanes 0–31, lanes 32–63, 0xFFFF0000FFFF0000 and 0, `v_mfma_f32_16x16x32_bf16` wrote all 64 lanes with the full-K sum in every element, a `v_mov_b32` in the same block wrote exactly the active lanes; bf16 32x32x16, f16 16x16x32, i8 16x16x64, fp8 f8f6f4 16x16x128 and 32x32x64 the same; F32 16x16x4 and 32x32x2: partial sums and masked lanes of an active group written, nothing written only under EXEC = 0; the HIP builtin under a divergent `if`: masked-off lanes overwritten, 0 of 256 elements the full sum (HIP probe kernel) check: checks/gemm__correctness__06_6_bounds/check_1.py
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, paired rounds, every arm's output checked against torch first; final ISA counted; run again on a second GPU] 8 unguarded gathered dwords a thread, `num_records` the table's size over maximal, time ratio maximal / real: 1 workgroup of 256 threads 0.999, 16 0.997, 64 1.000, 256 1.012, 2048 0.990; 30 against 29 instructions (FlyDSL probe kernel) check: checks/gemm__correctness__06_6_bounds/check_2.py
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, paired rounds, outputs checked against torch first; final ISA counted; run again on a second GPU] 8 stores a thread under a per-row `if` over the same stores dropped by the descriptor (offset past the bound), time ratio: all rows valid 0.996 (1 workgroup), 1.002 (64), 1.008 (256), 0.999 (2048); half valid 1.002, 0.999, 1.003, 1.001; 8 `s_cbranch_execz` and 86 against 68 instructions (FlyDSL probe kernel) check: checks/gemm__correctness__06_6_bounds/check_4.py
- E51 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 processes of 3 launches, one 64-lane uint8 `buffer_store` or `buffer_load` into a 64-byte view of a 3 GiB tensor, bytes compared before and after, run again on a second GPU] masked through `mask=` (offset → 0x7FFFFFFF): `num_records` 0xFFFFFFFF, the store wrote 1 byte, the one at base + 0x7FFFFFFF, and the load read it in 64 of 64 lanes; `num_records` 64, 0 bytes written, 0 lanes nonzero; an index past the view: 0xFFFFFFFF 64 of 64 bytes written and 64 lanes nonzero, 64: 0 and 0 (FlyDSL probe kernel through aiter's `buffer_ops`) check: checks/gemm__correctness__06_6_bounds/check_3.py
- E52 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, paired rounds, outputs checked against torch first; final ISA counted; run again on a second GPU] 8 gathered rows a thread, rows 256 B apart, validity divergent: per-row `if` with the value used inside, 8 `s_cbranch_execz` and 8 `vmcnt(0)`; value assigned inside and summed after the last `if`, 8 branches and 1 `vmcnt(0)`; offset past the bound, no branch, `vmcnt(6)`/(4)/(2)/(0). Time of the per-row `if` (use inside) over the offset guard, workgroups of 256 threads 1 / 16 / 64 / 256 / 2048: all rows valid 1.110 / 1.099 / unstable (the two GPUs disagree) / 0.993 / 1.015; half valid 1.365 / 1.393 / 1.364 / 1.127 / 1.053. Time of the offset guard over the use-after form: all valid 1.012 / 1.018 / 1.012 / 1.008 / 1.003; half valid 1.010 / 1.011 / 1.016 / 0.958 / 0.958 (FlyDSL probe kernel) check: checks/gemm__correctness__06_6_bounds/check_2.py
- E53 [2026-11, gfx950 (MI355X), hipcc (ROCm clang 23), N=3 processes of 3 launches, outputs compared per accumulator with a reference; compiler-inserted wait states read from the final ISA; wait states swept over 0, 1, 2, 4, 6, 8, 10, 12, 16, 18, 20; run again on a second GPU] a chain of 4 inline-asm MFMAs into AGPRs, then `v_accvgpr_read`: LLVM's count bf16 16x16x32 8, fp4 16x16x128 8, fp8 16x16x128 12, fp4 32x32x64 12, fp8 32x32x64 20; fewest with no wrong output, last-written read first: 8, 8, 12, 12, 20; in register order 8, 8, 12, 6, 8; none between the chained MFMAs always right; with 0 after the tail 43–100% of accumulators wrong, of the wrong ones equal to the chain without its tail 75–100% for the 32x32 forms and 0.3–5% for the 16x16 forms; an asm `v_max3_f32` over the MFMA results: 0 wait states inserted before it against 8, 8, 12, 12, 20 before the same max as plain ops, 82–100% of lanes wrong, 0% with 20 wait states at the asm's top (HIP probe kernels) check: checks/gemm__correctness__07_7_register_classes_and_inline_asm/check_1.py
- E54 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, outputs compared bitwise with the plain-ops build and SNR against the baseline; final ISA read for the instructions between the MFMA and the max; run again on a second GPU] the pack step's max over the accumulators as inline asm `v_max3_f32` against `math.absf` + `arith.maxnumf`: with the schedule that leaves 3 instructions in between, 1.36% (M 256) and 1.48% (M 512) of outputs wrong, 63–70% of them off by a power of two, SNR 19.9 and 17.6 dB against 62.2 and 61.8 dB; with 46 instructions in between 0% wrong at both M (FlyDSL bf16 split-K GEMM N 6144 × K 16384) check: checks/gemm__correctness__07_7_register_classes_and_inline_asm/check_2.py
- E55 [2026-11, gfx950 (MI355X), hipcc (ROCm clang 23), N=3 processes of 3 launches, outputs compared with the input value; final ISA counted; run again on a second GPU] a value pinned into AGPRs by asm with output `"=a"` and a separate input `"v"`: 0 `v_accvgpr_write`, 100% of outputs wrong, as a scalar and as an MFMA accumulator; tied (`"=a"` with `"0"`): 1 copy, 0% wrong (HIP probe kernels) check: checks/gemm__correctness__07_7_register_classes_and_inline_asm/check_1.py
- E56 [2026-11, gfx950 (MI355X), hipcc (ROCm clang 23), N=3 processes of 3 launches, outputs compared with a reference, registers printed by the asm strings into the final ISA; run again on a second GPU] asm writing its output before reading an input, forms one output, four outputs with a base and an offset input, output tied with `"0"`, `"+"` output: without `&` the allocator put 1, 2, 1 and 1 inputs in output registers and 100% of lanes were wrong; with `&` 0 inputs and 0% wrong (HIP probe kernels) check: checks/gemm__correctness__07_7_register_classes_and_inline_asm/check_1.py
- E57 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, distinct outputs over 200 launches a place, run again on a second GPU] partials added with packed bf16 atomic adds into C, N 1536: K 7168, C zeroed, 2 partials 1 distinct at M 1, 64, 256; 4 partials 200 at M 1, 64, 256; 14 partials 200 at M 1 and 64; K 6144, 3 partials 134–156 at M 1 and 200 at M 64; K 7168, C preloaded with a bias, 2 partials 73–90 at M 1, 200 at M 64, 198 at M 256; 1 partial (control) 1; fp32 partial planes folded in split order by the last-arriving workgroup, 1 at M 1, 64, 256 (FlyDSL bf16 split-K GEMMs N 1536 × K 7168 and K 6144) check: checks/gemm__correctness__08_8_reproducibility_and_tolerance/check_1.py
- E58 [2026-11, gfx950 (MI355X), torch on the GPU, N=3, deterministic fp64 emulation of an MXFP4 GEMM, SNR of the GEMM with stale tail scales against the right one over 6 seeds a run, run again on a second GPU] share of 32-element blocks on the most common exponent: N(0, 1) 77.3% (99.8% on two), N(0, 1.25) 93.2%, N(0, 0.75) and N(0, 1.5) 78.1%; M = N = 256, both operands' tail scales those of two phases earlier, `randn`-derived / random E8M0 (`torch.randint(122, 132)`): tail 128, K 1024 12.9 / 6.5 dB, K 2880 17.4 / 10.8, K 7168 21.3 / 15.1, K 16384 24.9 / 18.6; tail 256 at K 1024 9.9 / 3.4; tail 1024 at K 7168 12.2 / 5.9; with row and column magnitudes spread by 2^U(−4, 4) 16.9 dB at K 2880; the right GEMM 400 dB (the cap) (MXFP4 GEMM model) check: checks/gemm__correctness__09_9_low_precision_validate_in_order/check_1.py
