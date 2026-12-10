---
title: "GEMM at small M (M ≤ 256, skinny) — what sets the time and what to tune"
kind: topic
lever: gemm_small_m
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16]
regimes: ["M 1-256", read-once B, small-M, skinny, split-k]
flydsl: 0.3.2
basis: "measured N=3 (§1–§8 and the floors: kernel time in a CUDA graph with the cache flushed, run again on a second GPU); E196–E199 are one GPU's record of a check whose runs on other GPUs did not all agree; the lines whose evidence names no check, and the Unverified records, are field records"
sources:
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/splitk_hgemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/small_m_hgemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/gemm_kernels.py
  - ROCm/aiter@dbd8bf5:aiter/tuned_gemm.py
  - ROCm/aiter@dbd8bf5:csrc/py_itfs_cu/gemm_common.cu
  - ROCm/aiter@dbd8bf5:csrc/gemm_a16w16/gemm_a16w16_tune.py
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_hip_weight_stream_wide_n.md
  - cases/bf16_k1536_n2304_n7168_m_bands.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bf16_n2560_k5120_whole_k_strip.md
  - cases/bf16_n3648_k7168_tile_classes.md
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_narrow_n_k7168_m_bands.md
  - cases/bf16_ring_refill_barrier.md
  - cases/bf16_small_m_column_strip.md
  - cases/biased_topk_eager_host_time.md
  - cases/bmm_bf16_one_launch.md
  - cases/fused_moe_interleave_swiglu.md
  - cases/fused_moe_interleave_swiglu_hidden7168.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# GEMM at small M

> Scope: dense GEMM with M ≈ 1–256 (decode, speculative verify), mostly bf16. MoE expert GEMMs start at
> `../moe/INDEX.md` (sorted-token rows: `../moe/grouped_sorted_tokens.md`); §1, §5 and §6 apply to them too.
> Primus-Turbo's FlyDSL GEMMs do not target small M. "The current kernels" are the baseline aiter's bf16 FlyDSL
> GEMMs behind `flydsl_hgemm`: the generic split-K kernel `aiter/ops/flydsl/kernels/splitk_hgemm.py` and the small-M
> kernel `kernels/small_m_hgemm.py`, which no shipped tuned row selects (arguments:
> `../flydsl/kernels/flydsl_knob_space.md`). Newer aiter (from `8f4fe9e50`) has a FlyDSL skinny kernel for m ≤ its
> block_m, `aiter/ops/flydsl/kernels/gemm_a16w16_skinny_gfx950.py` (full K per workgroup split over its waves, a
> wave-private LDS ring filled by DMA): if the container has it, port it and time it in the first round beside the
> delivered kernels (§ Unverified records, §3). Its LDS is k_waves × stages × (block_m + block_n) × block_k × 2 B
> (S1): with 4 K waves, 16-column slabs and `block_k` 128, 163,840 B hold 5 stages at block_m 16 and 2 at 64
> (estimated); from block_m 64 race it against a kernel whose waves share one ring (§5).
> At m ≤ 16 the first design to try, before the delivered split-K kernels, is a column strip per workgroup with
> whole K, the strip width giving one round of 256 workgroups; its per-m table is in
> `../cases/bf16_n2560_k5120_whole_k_strip.md` §1.
>
> Numbers marked `*(field, E<n>)*` are measured; the mechanisms carry over between kernels, the configurations do
> not. **Not in the current kernels** marks a candidate to re-measure in your own.

**Floors.** At N=896, K=7168 (bf16, B 12.25 MiB read cold) the fastest kernel took 4.30 µs at m=1 on the graph timer
with the cache flushed, against an estimated 1.98 µs to read B once at 6.5 TB/s; 7.03 µs at m=64 and 11.53 µs at
m=256 *(field, E174)*. Count headroom from your own m=1 kernel on the same timer, not from the byte count.

## Route here when
- Dense GEMMs with M ≤ 256 take visible time in a model step (decode or speculative verify).
- You are racing, or reading tuned rows for, aiter's FlyDSL bf16 GEMM at small M.
- A small-M result looks good in a micro-benchmark and does not show up in the step.

**Somewhere else if:** M is 256–4096: the round and split-K at a full round in `grid_pricing.md` §1–2, the narrow-N
loop in `mainloop.md` §11, the store in `epilogue.md` §5.

## 1. Measure it the way the model step runs it

- **Time B cold, as a step that touches each weight once reads it**; one replayed weight stays partly in the 256 MB
  MALL/L2. The same kernel read 2.7–22% faster replayed than flushed at m ≤ 8, and 22–39% at m=64 on a 12.25 MiB B;
  on a 192 MiB B the two read the same. A replayed weight can hide a ranking: a 17% cold win read no different
  replayed *(field, E148)*.
- **Rotate enough copies of B that the rotated bytes exceed the 256 MB MALL**; aiter's `run_perftest` automatic
  count did *(field, E149)*.
- **Time a replayed CUDA graph.** An eager aiter call cost 16.7 µs of host time against kernels of 4.6–8 µs
  *(field, E4)*; one graph node cost 1.75–1.95 µs even for a 1-element op *(field, E5, E6)*, 33–52% of the call for
  the fastest stock GEMM on 2–16 MiB weights *(field, E140)*. On the per-kernel CUDA-graph timer an empty kernel read
  ~4 µs and a second launch added ~4 µs before it signalled only the timed kernels (`measurement.md` §1, §6): a separate split-K fold took M=8 from ~8 to ~11 µs *(field, E7, E8, E9)*.
  Since then it reads a one-workgroup empty kernel at about 2.2 µs, more for a larger grid
  (`../pitfalls/profiled_timer_floor.md` E9, E10), so a second launch adds about that (estimated).
  Keep the fold in the GEMM launch, and price a per-call counter zeroing (one more kernel, `wait_free_fold.md` E32)
  against split-K 1, a fixed-order reduce and a launch tag (§4). The ~4 µs was what that timer recorded, not a hard
  floor (~1.77 µs of wall clock per trivial kernel; GEMMs read below an empty kernel) *(field, E110, E111, E112)*:
  time an empty kernel, the baseline and your candidate in pairs, and back to back without profiling, before deciding
  a size near the floor (4–5 µs before, from about 2.2 µs now) has no headroom.
- **Price aiter's rows through the deployed entry** (`aiter.tuned_gemm.gemm_a16w16`), where any extra kernel the
  entry runs shows; on the graph timer it read the same as a direct call (within 0.3%), which does not see host time
  *(field, E150)*.
- **Allocate several independent sets of A, B and C and read every set:** four allocations read up to 11.8% apart
  replayed and 2.5% cold, identically in fresh processes (the allocator reuses addresses) *(field, E151)*. A gap
  smaller than the spread across allocations is no difference.
- **Pair the arms within one process, shuffle their order every round, repeat in three processes:** an arm's median
  moved up to 5.8% between processes, the paired ratios far less *(field, E148, E150, E151)*. Adopt a per-shape change
  only when every process agrees and the gap exceeds the spread across allocations (`measurement.md` §2).
- **Measure the streaming ceiling with your best streaming kernel at your B size**, not the datasheet or a row sum: a
  torch row sum read 4.18–5.23 TB/s over 192–360 MiB while FlyDSL small-m GEMMs read those B at 5.90–6.11 TB/s
  *(field, E152)*, and on a 12.25 MiB B a row sum took 4.4× the m=1 GEMM *(field, E209)*.

## 2. Classify each call site first: streaming or latency-bound

| | Streaming row | Latency-bound row |
|---|---|---|
| Example | o_proj / q_b / qkv projections, B tens of MB, ~100+ N-blocks | a narrow-N projection, B ≈ 1.5–3 MB |
| Bound by | HBM read of B | launch, reduction and memory latency |
| Split-K, more blocks | lose once tiles × splits pass one 256-CU round (split-K 8 on 512 workgroups 5.1–19.7% slower than 4 on 256 at m=8, N=6144); below a round more blocks won *(field, E153)* | win: split-K 8 1.6–1.7× faster than 1–2 at m=8, N 128–1024 *(field, E153)* |
| `nt` on B | won by 5–7% against `sc0` at m=8, N=6144 *(field, E153)*; lost on another stream (§6) | no difference on 2 MiB rows *(field, E153)* |

What decides the column is tiles × splits against 256 CUs, not B's size against L2: a 16 MiB B (N=1024, K=8192)
behaved like the 2 MiB rows, and on the o_proj row (8, 6144, 16384) the optimum was exactly one round (128 / 256 /
512 workgroups: 42.3 / 35.9 / 37.8 µs) *(field, E153)*.

## 3. Grid size at small M

- **Count real workgroups against the 256-CU dispatch round before anything else:** 264 workgroups took 31–40% more
  time than 256 for 3% more work *(field, E154)*. Empty workgroups appended at the tail of a 1D grid cost nothing;
  interleaved in the rows of a 2D grid they cost 34% where two workgroups fit a CU (256 → 264, K=7168; no
  difference elsewhere) *(field, E154)*. Pad at the tail
  of a 1D grid, and time the grids around a full round on the binary you serve
  (`../pitfalls/measured_a_different_build.md`; arithmetic in `grid_pricing.md` §1).
- **"Fewer tiles than CUs" is necessary for starvation, not sufficient:** 208 workgroups of 16-column tiles beat 416
  and 832 narrower ones by 22% and 61% at N=3328; narrowing paid only far below a round (64 of 256) *(field, E154)*.
  Between ~200 and 256 race them.
- **On a wide N, cover M with one M-block: `tile_m = align_up(M, 16)`**: each M-block re-streams all of B (one beat
  two or three by 1.27–1.76× at N=38720) *(field, E155)*. This holds while N / tile_n fills several rounds; at or below
  one round, race M-splits that keep the grid at one round. Make the tuner's `tile_m` filter able to produce
  `align_up(M, 16)` for every M.
- **On a narrow N, at a one-round grid, more small M-blocks with wider N tiles beat fewer tall M-blocks with
  4–8-column tiles** (18–24% at N=1024, m=16 and 64; 34% at N=512, m=64; no difference at N=1024,
  K=2048), as much the wider tile's gain as the
  split's; it reverses once the split pushes the grid past one round (19.82 against 13.39 µs) *(field, E182)*. Count
  workgroups against 256 CUs first, then race the M splits that keep the grid at one round.
- **On short K, race two XCD-paired M-blocks against one: the sign flips with m and K** (won 4.7% at m=112, lost
  6.2% at m=64, K=768) *(field, E183)*. At K=768 keep one M-block at m=64; elsewhere time it at your m.
- **Odd tile widths can be the only way to reach a full round** (N=6144: `tile_n` 48 with split-K 2, 96 with 4 or 192
  with 8; aiter's catalog has none), but they lost on other rows in deployment. Race them.
- **Do not prune tile candidates with a traffic model at small M: count the grid first.** A tile moving 18.9 MB on 32
  workgroups was 1.95× slower than one moving 62.9 MB on 256; where the narrow tile's grid ran to several rounds the
  wider tile won *(field, E156)*. Bytes separate only candidates whose grids are both near or above a round.

In FlyDSL: `../flydsl/gemm.md` § small_m §3.

## 4. Split-K

**When it pays:** whenever the unsplit grid cannot keep HBM busy, not only at one N-block. On aiter's
`gemm_a16w16` 16×32 tile split-K won 1.51–1.83× at m=1 with 128–512 N-blocks and lost only at 2048 tiles (8 rounds)
*(field, E157)*; part of that is split-K rescuing a narrow tile that cannot stream a long K, so compare with your
best kernel. What decides is how many rounds the unsplit tiles fill and whether the unsplit kernel already streams B
near a measured rate (§1): whole K in each of 224 workgroups took 17–60% longer than split-K at N=896, K=7168
*(field, E173)*. **When it does not:** anything chosen on an idle-device tuner (§1).

**The reduction is a fixed cost of 0.6–1.4 µs a call, 4–23% of it** *(field, E158)*, priced against a copy with the
split-K protocol stubbed out; its share grows as the call gets shorter.
- In aiter's FlyDSL `gemm_a16w16` (`gemm_a16w16_gfx950_utils.py`) split 0 writes zero or the bias into C and publishes
  a launch-tagged signal, the other splits spin on it, and every split adds its bf16 partial with packed atomics; the
  spin is safe because split 0 is `block_idx.y` 0, dispatched first *(field, E158)*.
- **Test a split-K hand-off on CU-limited streams:** on 16–256 CUs aiter's split-K and two wait-free folds returned
  no wrong value, and the mask acted *(field, E164)*. Make the stream with `hipExtStreamCreateWithCUMask` from the
  `libamdhip64` torch loaded, wrap it in `torch.cuda.ExternalStream`, and run without a kernel tracer (a rocprofiler
  queue intercept drops the CU mask).
- **Race the spacing of the tiles' arrival counters; on a reset-then-add counter 64 B apart was enough:** 8 B apart
  cost up to 33%, 64–256 B read the same *(field, E159)*. Elsewhere 8 B cost 3% or nothing (`wait_free_fold.md`
  § Folding without a counter: launch-tagged slots, What it costs); race it on a plain-add counter.
- **Zero counters in per-call scratch before launching the GEMM.** The delivered bf16 GEMM for N=2048, K=4096
  allocates its split-K workspace and counters once per shape, and ports of it failed the stress check (§ Unverified
  records, §4, E211): run `driver.py --stress` on a port. Allocate counters with `torch.zeros` on every call; partial
  planes may use `torch.empty`. A launch tag in the counter word, or beside each partial, replaces the zeroing kernel
  (`wait_free_fold.md` § How to write it, § Folding without a counter: launch-tagged slots). Make the tag wide:
  `llvm.amdgcn.dispatch.id` xor `llvm.amdgcn.queue.ptr` cut to 32 bits repeats, and a stale word reading as this
  launch's leaves a tile unwritten; add the queue-pointer bits whole. No test covers a leftover word equal to this
  launch's tag (`wait_free_fold.md` § Cost and risk).
- **One-launch split-K against whole K per workgroup: count the whole-K kernel's workgroups against 256 CUs.** Whole K
  won where it alone had 256 workgroups (N=2048, m ≤ 8) and split-K won from m=16, and by 1.77–2.09× where whole K had
  16–32 workgroups *(field, E160)*. Race the two at each N and m.
- **Where the fold runs: on hand-written FlyDSL split-K kernels at N=896, K=7168, a tile's splits on one XCD paid up
  to m=64 and cost at m=256.** Launch-tagged bf16 partials folded in the XCD's L2 beat device scope with the splits
  spread and a tag-polling fold by 20–25% at m 16–64; at m=256 an arrival counter was 6.6% faster with the splits spread *(field, E172)*. The
  tuned tables do not carry over in N or K *(field, E175)*: retune the tile and split depth before comparing folds.
- A per-split marginal cost does not show the reduction: price the whole kernel.

**Constraints and correctness**
- **aiter's FlyDSL split-K is not bitwise reproducible at split-K ≥ 3, or at split-K 2 with a bias** (partials added
  in arrival order); split-K 1 and split-K 2 without a bias repeated bitwise *(field, E161)*. Where runs must match,
  use those or a fixed-order reduction (`../flydsl/kernels/flydsl_kernel_library.md` § Split-K).
- **Gate every split-K row on accuracy: bf16 partials failed aiter's tuner gate from split-K 4** (0.11–0.31 of outputs
  outside `isclose(rtol=atol=1e-2)` against a gate of 0.02; fp32 partials 0). The share grows with the outputs'
  magnitude, so a row can pass at one shape and fail at another *(field, E162)*.
- **Race the partial format: fp32, fp32 rounded to 24 bits (four packed in three dwords), or bf16 folded in fp32.**
  bf16 partials folded in fp32 in split order beat 24-bit ones by 2.1–6.6% at three of four m, with fp32's SNR;
  24-bit ones against fp32 won or lost a few % by m *(field, E176)*. bf16 partials added into a bf16 C with atomics fail the gate above.
  Below fp32 a partial errs by its own size: cancelling partials 65537 and −65536 fold to 0 or 2 at 24 bits (by its
  rounding), 0 in bf16, never 1 (computed), which random inputs never show.
- **Race the partials' scope together with where a tile's splits run: neither decides alone.** Splits on different
  XCDs need agent scope (`sc1`; `sc0 sc1` cost nothing against it *(field, E177)*); splits on one XCD can stay
  XCD-local (§ Where the fold runs). On gfx950 `sc0 sc1` does not bypass the MALL
  (`../hardware/gfx950/cdna4/ch09_vector_memory_operations.md` Table 49). XCD-local scope is correct only while every
  split of a tile runs on one XCD (ids `t + s·grid_x` with `grid_x % 8 == 0`), which rests on the dispatcher: pad the
  grid so it holds, and check the output on a stream limited to a few CUs.
- **Order the hand-off with the scoped stores and `s_waitcnt vmcnt(0)` before the counter atomic, not with fences:**
  a release fence (`buffer_wbl2 sc1`) cost 1.60–2.69×, with an acquire 2.13–4.34×, and bought nothing
  *(field, E163)*.
- Padding blocks must not write C or any counter or slot a real tile reads: exit first, or give them slots past the
  real ones.

In FlyDSL: `../flydsl/gemm.md` § small_m §4.

## 5. Tile, warps and pipeline

- **Above 2–3× the m=1 time the limit is the per-tile work, not B's bytes or the fold.** At N=896, K=7168 the fastest
  split-K table was locally optimal (every one-knob change cost 24–50%) *(field, E174)*, and no K split across
  workgroups cost 39–42% *(field, E173)*. MFMA issue against A traffic was not separated. Measure how time grows from
  m=1 to your m before tuning against the byte bound.
- **Race a narrow output tile whose workgroup reduces the whole K (split over its waves, split-K 1) against wider
  tiles and cross-block split-K**; it needs a predicated C-store tail.
  - Six such hand-written kernels beat `torch.matmul` everywhere timed: 1.56–1.95× at m=8, 1.17–1.56× at m 64–128
    *(field, E184)*. At m 256–4096: `mainloop.md` §11.
  - At long K it lost to cross-workgroup split-K (79.65 against 90.39 µs at N=7168, K=35840, m=8; that arm
    polls its peers' flags, a wait §4 rules out), and on aiter's
    HGEMM `tile_n` 32 and 16 at split-K 1 took 4.5–8.1% longer than 64 at split-K 2 *(field, E185)*. At K
    4096–35840 and m ≤ 24, time a split-K arm.
  - At N=6144, K=6144 the one-launch strip won at m=32 (3.7%) and lost from m=64 (24.87 against 37.92 µs at m=128):
    the crossover lies between m=32 and 64 *(field, E186)*.
- **On aiter's HGEMM, split N across a workgroup's waves rather than K:** the time was the same and K-waves (summed
  through LDS in bf16) dropped SNR from 95.3 to 50.9 dB at split-K 1 *(field, E178)*. Measured with two waves on that
  kernel only; it does not close a kernel whose waves split the whole K (raced above and below). Its builder allows
  at most `block_k / 32` K-waves.
- **Race the number of N-waves, odd counts included:** 3 N-waves beat 2 by 2.5–3.5% or tied, 2 never won *(field, E179)*.
- **At small m, race the number of waves that split K inside a workgroup, down to 2, holding the bytes in flight per
  CU:** 4 waves beat or tied 8 everywhere (up to 13%), 2 beat 8 by 14–26% at N=512, and below 4 it depends on loads in
  flight per wave (2 beat 4 by up to 5.8% and lost by up to 31%) *(field, E187)*; 2 waves without a K split tied 4 splitting it
  *(field, E188)*. When you cut waves, raise the slots per wave so bytes in flight stay the same, and judge each count
  at its best depth.
- **For a row-major (N, K) B, race `block_k` together with the stage count:** at 2 stages and m=8 256 beat 128 by 5–28%
  (128 won at m=64) and 512 by 13.7–71.7%, but with stages raced the gap closed (128 × 4 against 256 × 3: within 3.2%) *(field, E180)*. The
  winner moves with m and with the depth the LDS budget leaves.
- **Count LDS per workgroup (stages × (block_m + block_n) × block_k × 2 B for a shared ring) against the grid before
  adding a stage:** every step that left fewer workgroups resident than the grid cost 10–23% *(field, E181, E190)*.
  Where the grid stayed resident, 2 → 3 stages paid 9.4–25% on long K loops (and lost 2.5% at one place) and further
  stages nothing
  *(field, E190)*. Private rings per wave: 2 → 6 slots took 9.47 → 5.53 µs at m=8 and nothing at m 64–128
  *(field, E191)*. Sweep stages with the tile and judge a tile at its best depth.
- **For a B in its (N, K) layout, race the LDS path against loading straight to VGPRs.** At m ≤ 128 every bypass
  tried lost at N 2048–6144 with K ≥ 1536. Register paths won only narrowly, with every load issued up front:
  - a GEMV holding the whole K of A and B at N 896–1024, K=7168 beat a per-wave LDS ring at m=1 and lost from m=4
    *(field, E123, E208)*, and a 4-wave LDS ring with no K split tied it at m=1 and beat it by 13–15% at m=2
    *(field, E208)*;
  - B's whole K in VGPRs with A in LDS paid at N=28672, K=512, m=32, and at m=64 the reverse layout won
    *(field, E124)*;
  - the final kernels at N 64–512 load so, with no same-kernel LDS arm timed.
  - FlyDSL's fp8 and MXFP4 preshuffle GEMMs load a preshuffled B straight to VGPRs (`datapath.md` §7); aiter's bf16
    `gemm_a16w16` with `bpreshuffle=True` still DMAs into LDS. On one 8-wave MXFP4 GEMM at M = N = 4096, not small M,
    B straight to VGPRs reached 77.8% of B through LDS (`datapath.md` E22); no small-M measurement exists: race it.
- **A compute-deletion probe is a diagnostic, not a bound on compute's share** (it changes the schedule, and deletes
  memory work unless the loads stay live, §8): deleting LDS reads and MFMAs removed nothing at m=1 and 7.1% at m=128
  *(field, E189)*. Record what the probe kept live.

## 6. Memory-side knobs

- **Race a memory-side knob on the same tensors in both arms:** two allocations of the same inputs read up to 6.6%
  apart, the same tensors within 0.2% *(field, E207)*. Arms on different allocations cannot resolve a 3–7% effect,
  the size of most knobs below.
- **Race B's cache bits per kernel and per m, with B exactly as cold or as reused as deployment: the ruler flips the
  answer.** `nt` on B was best or tied flushed and cost 6.4–17% with the same B re-read back to back *(field, E192)*.
  - Long K per workgroup, B cold: dropping `nt` cost up to 9.3% at m=1, nothing at m=128 *(field, E193)*.
  - Short K: on a read-once 80 MB B at K=256 `nt` cost 16–17% *(field, E195)*. "Read once" does not decide the bit.
  - The K block moved the size, not the sign *(field, E196)*.
  - `nt` on A and B together cost 15% at m=16 to 70% at m=128, nothing at m=1 *(field, E194)*.
  - `nt` on A cost 4.2% at m=32 *(field, E197)*: A wants to stay cached.
  - C store: `nt` cost 3.8% at m=98 and nothing below *(field, E198)*. Default to no bits on C; race them with C as
    resident as in deployment.

  **Not in the current kernels.**
- **The order of A's and B's DMA within a stage made no difference** (under 0.5%) on the one kernel timed
  *(field, E200)*; race it on another ring, N, K or reused B.
- **Race three K-start forms, none, per block and grouped, per m bucket with B as cold as deployment, and the spacing
  of the starts.** With every block starting at k-tile 0, concurrent reads hit the same low address bits. Per block:
  `k_start = (block · R) mod k_iters`. Grouped: `k_start = ((index >> log2 G) · R) mod k_iters`. Each won somewhere:
  - grouped (`(bid >> 3) mod k_loops`) beat none by up to 15% and per block by up to 8.2% on one-strip-a-CU kernels
    at m 1–32 *(field, E201)*; evenly spaced starts (R=4 over 32 blocks) beat adjacent ones by 5.0% at m=1 *(field, E204)*;
  - per block beat none by 7.7–14% at m 16–64 on a per-wave K-line ring *(field, E202)* and by 18–42% on a split-K 8
    kernel at N=6144, K=16384 *(field, E203)*;
  - count the distinct starts a form produces: a grouped form with 4 starts was as slow as none *(field, E202)*. Keep R
    coprime with the loop count;
  - where several M-blocks share an N tile, starting odd M-blocks half-way gained 2.5% at m=64 *(field, E165)*;
  - **where every block of an XCD re-reads A, race a per-block K start against one start per XCD:** per block was 13%
    faster at m=128 *(field, E166)*;
  - it interacts with the XCD placement below; re-sweep both after any tile change.
  - **Not in the current kernels.**
- **When the grid leaves CUs idle, workgroups that load later K-tiles of B into L2 (cached, not `nt`) paid at larger m
  and cost heavily at small m:** they paid 8.8% at m=64 and cost 69% at m=14 for one start tile on one kernel *(field, E199)*. Race the
  first prefetched tile per m with B as cold as deployment.
- **XCD placement at small grids.**
  - Workgroups whose indices differ by a multiple of 8 share an XCD; which XCD gets workgroup 0 depends on the queue
    (`schedule_and_locality.md` §2): never key work to an absolute XCD number.
  - Runs of adjacent N tiles per XCD gained under 3% where they gained at all *(field, E205)*, and XCD-major strip
    numbering with the K-start groups 2.2% at m=1 *(field, E167)*: race the order with the K start, per m.
  - **Not in the generic kernel.**
- **Preload the leading kernel arguments into SGPRs** (`amdgpu-kernarg-preload-count`): it removes the `s_load` →
  `lgkmcnt(0)` round trip before the first B load and paid 2.2–6.1% at 8 of 11 places *(field, E206)*. Preload is
  sequential and stops at the first aggregate argument: put pointers and scalars first and read
  `.amdhsa_user_sgpr_kernarg_preload_length`. The `s_load`s + `s_branch` that still open the ISA are a compatibility
  block, not a failed preload.
  - **Not in aiter's bf16 GEMM kernels.**

In FlyDSL: `../flydsl/gemm.md` § small_m §6.

## 7. aiter's tuned table at small M

The lookup (`get_GEMM_A16W16_config`, `aiter/tuned_gemm.py:130`) matches `gfx`, `cu_num`, N, K, bias, dtypes,
`scaleAB` and `bpreshuffle` exactly and tries M three times: as is, then `getPaddedM` at granularity 0, then 1
(`csrc/py_itfs_cu/gemm_common.cu:13-40`):

| M | granularity 0 | granularity 1 |
|---|---|---|
| 1–15 | 16 (next power of two from aiter 0.1.30) | next power of two |
| 16–256 | multiple of 16 | next power of two |
| 257–1024 | multiple of 32 | next power of two |
| 1025–4096 | multiple of 64 | next power of two |
| > 4096 | multiple of 128 | next power of two; 8192 when M > 8192 and N > 4096 |

- **A row serves every M that pads to it:** on aiter 0.1.30 an M=16 row served M 9–16, not 1–16 (M=3 tries 3, 4, 4)
  *(field, E168)*. Read `getPaddedM` in your aiter: the rule below 16 changed between versions.
- **Judge a row against what its M gets without it:** the shipped M=96 row beat the no-row torch fallback at M=84 by
  16–47%, but against the exact M=84 row it lost 5.5% at one shape *(field, E168)*. Time a row at every M that reaches
  it against the next padded row or the default backend.
- **Merging model tables keeps the row with the lowest `us`** across files from different rulers, rewrites the source
  CSVs and raises. Edit the owning file in place.
- **Tuning is compile-bound:** compile candidates in parallel on the CPU, then time them.
- **A process does not see a table edit after its first lookup:** both `get_GEMM_A16W16_config_` and
  `get_GEMM_A16W16_config` are `lru_cache`d; clearing both, or a new process, shows the edit *(field, E169)*. Without
  `AITER_CONFIG_GEMM_BF16` the lookup reads a merged copy under `/tmp/aiter_configs/` (`AITER_CONFIGS.get_config_file`,
  `aiter/jit/core.py`): edit the source CSV and start a new process. Capture graphs after the table is final.

In FlyDSL: `../flydsl/gemm.md` § small_m §7.

## 8. Correctness traps specific to small M

- **N tail:** size the launch with `ceil(N / tile_n)` and predicate stores per element, or per vector with every
  vector wholly in or out of N. An `N // tile_n` grid left the tail unwritten; a ceil grid with a mask was exact and
  within 0.6%. 16 B bf16 vector stores need `n % 8 == 0`: a vector stored when its first column is inside N wrote into
  the next row and past the buffer, which an accuracy check at m=1 does not see *(field, E170)*.
- **Wave-predicated loads change the graded `vmcnt`:** recompute the wait from the minimum per-wave issue count.
- **An LDS-size estimator that misses a field** (a 4-byte split-K flag) lets an over-limit configuration compile and
  fail at launch with `hipErrorIllegalState`.
- **An empty error string is not a measurement:** record compile failures as failures, not as slow.
- **Subtractive probes must keep the accumulators live** (store them or fold them into a checksum): with a dead
  accumulator the compiler removes the MFMAs and their loads and the probe reads the empty-kernel floor, crediting A
  with 69% of a call where the live probe showed 2.1% *(field, E171)*. In hand-scheduled code also re-derive the
  waits after removing loads (`attribution.md` §2).
- **A variant knob the kernel body reads must still be set at the launcher's first call:** FlyDSL 0.5.0 traces a
  `flyc.compile`d launcher at its first call, so a global restored right after `compile()` builds the default kernel.
  Confirm a variant by its ISA (`FLYDSL_DEBUG_DUMP_ASM=1`, `FLYDSL_DUMP_DIR`, an empty `FLYDSL_RUNTIME_CACHE_DIR`).

## Related
`grid_pricing.md` · `epilogue.md` §5 (store cache policy) · `autotune.md` · `measurement.md` ·
`../flydsl/kernels/flydsl_kernel_library.md` · `../flydsl/kernels/flydsl_knob_space.md`

## Unverified records

Recorded once, no test case; measure before acting.

- §1: **A cold micro-benchmark shortlists; the step decides.** Kernel time converted to step time about 1:1, but
  1.2% of the step landed in other kernels, and a +10% uniform gain was −1% weighted by call counts
  *(field, E11, E12, E13)*.
- §1: **A single-shape tuner on an idle GPU overvalues split-K** when the step's concurrent work holds the CUs it
  borrows (`../patterns/low_cu_utilization.md` § Unverified records): fifty such rows made the step 18% slower
  *(field, E14)*.
- §3: **Start from aiter's skinny kernel, then retune its grid.** At N=2560, K=5120 runs without this book that ported it
  and cut its slab for 256 workgroups reached 5.58–5.81 µs at m 1–4; runs with the book that kept its delivered kernels
  6.29–7.31 µs
  *(field, E210)*.
- §4: **A split-K kernel whose counters live across calls fails beside a second call** on another stream; allocating
  scratch in the call passed *(field, E211)*.
- §3: **A width that is no multiple of the MFMA N still builds:** compute at a wider multiple, load and store only the
  real columns (dead B rows past `num_records` read zero): 72 of 96 gained +0.5 to +7.1% at M ≥ 24 and −1% at
  M ≤ 16, the readings at M ≤ 16, 24 and 40 inside the A/A spread *(field, E29)*.
- §4: **No result may depend on a split that is not running.** A split that polls until another has written assumes
  it runs; on a CU-limited stream it may not, and a capped poll has no correct value to write unless it hands its
  share to the last arriving split (`../attention/split_kv.md` §2, Bounded wait). A capped poll writing NaN returned
  millions of NaN on 64 and 128 CUs; the wait-free rewrite passed *(field, E106)*.
- §4: **Fold by arrival instead.** Each split stores its partial at `sc1` or wider, waits `s_waitcnt vmcnt(0)`, then
  adds one to its tile's counter with a device-scope atomic returning the old value; the split that sees `s − 1`
  arrivals sums every partial in split order (bitwise the same whoever folds). It took a 2048×2048, M=1, split-K 8
  kernel from 4.66 to 3.85 µs *(field, E33)*. Step by step: `wait_free_fold.md`.
- §4: **Price split-K with this fold:** the last split reads every partial through one CU; it was up to 24% slower than
  folds that spread the sum, and a pairwise counter tree no faster *(field, E107)*.
- §4: **A fully co-resident grid hides a broken split-K hand-off:** test on a grid larger than one round and on a
  CU-limited stream (`correctness.md` §3) *(field, E57)*.
- §4: XCD-local scope on split-K scratch traffic cost or tied on three kernels at N 128–8448 *(field, E115)*, and
  moving splits onto one XCD gained nothing or lost 2–6% *(field, E54, E55)*; at N=896 the test case went the other
  way (§4, Where the fold runs).
- §5: B straight to registers (`b_to_lds=False`) on aiter's HGEMM read 2.6× slower and builds only at 2 stages
  *(field, E68)*; every A or A-and-B bypass tried lost 1.02–1.70× *(field, E122)*, and A in a VGPR ring ~1.25× at
  M ≈ 100 *(field, E69)*.
- §6: **Fetch only the real A rows when M < 16**, and race it (−1.5% on one row, +11% on another) *(field, E103)*. A
  per-lane exec mask on an LDS DMA is safe; keep M0 wave-uniform and a skipped slot's old contents out of every kept
  output *(field, E144)*.

## Evidence

`aiter fork base <rev>` names the base of the tuning branch measured; `FlyDSL ?` where the run did not print its
version. In a line that ends with a check the times are the first GPU's medians; a percentage in the text is over
every GPU's runs.

- E4 [2026-08, gfx950, FlyDSL ?, aiter fork base f464f2bd1, N=?, eager host-side call vs graph-timed kernel] aiter's eager call cost 16.7 µs median while its kernels ran 4.6–8 µs (the tuning run's 63 small-M shapes, not individually named)
- E5 [2026-08, gfx950, FlyDSL ?, aiter fork base f464f2bd1, N=?, graph, one node] one graph node cost 1.753 µs for a 1-element add_, against 2.983 µs for a 1×2048×2048 GEMM (59% of it the node); an earlier reading in the same tuning run 1.766 µs (1-element add_; GEMM 1×2048×2048)
- E6 [2026-08, gfx950, FlyDSL 0.3.2, N=?, graph, empty-node arm in the same 24-node graph] the per-graph-node launch cost measured 1.945 µs (1-element add in the GLM-5.2 decode GEMM graph)
- E7 [2026-10, gfx950, FlyDSL 0.3.2, N=3–9, per-kernel CUDA-graph timer (L2 flushed) in an in-process harness, median of 3–9 rounds] a fully empty kernel read 4.21 µs at m=8 (bf16 GEMM N 2112 × K 7168, tuning run)
- E8 [2026-10, gfx950, FlyDSL 0.3.2, N=?, times of the run's bench harness, with a profiler split] a one-workgroup second kernel after the unchanged GEMM took 4.12 µs and took m=7 from 10.48 to 14.43 µs (bf16 GEMM N 3584 × K 7168, tuning run)
- E9 [2026-10, gfx950, FlyDSL 0.3.2, N=?, per-kernel CUDA-graph timer (L2 flushed) or the run's bench harness] a separate fold kernel: m=8 11.09 against 8.08 µs, m=32 11.56 against 8.77; the fold kernel alone about 4.5 µs (bf16 GEMM N 2112 × K 7168, tuning run)
- E11 [2026-09, gfx950, FlyDSL 0.3.2, N=?, decode step vs kernel trace, arm difference] Δ(all kernels) ×3 = +715 µs against Δ(step) = +742 µs, ratio 1.04 (GLM-5.2 decode step)
- E12 [2026-09, gfx950, FlyDSL 0.3.2, N=?, decode step vs kernel trace] of a +742 µs step regression, +280 µs/step (1.2% of score) landed in other kernels (GLM-5.2 decode step)
- E13 [2026-08, gfx950, FlyDSL ?, N=?, cold microbench, uniform vs call-count weighting] summed uniformly over 56 shapes the microbench read +10% for FlyDSL; weighted by the step's call counts −1% (56 decode shapes; GLM-5.2 decode weights 78/78/78/21)
- E14 [2026-09, gfx950, FlyDSL ?, aiter fork 84538c1ae, N=?, whole decode step] the arm carrying 50 rows whose split-K paid only on an idle device ran 5742 µs against 4853 µs, 18% slower (GLM-5.2 decode GEMMs; commit 84538c1ae)
- E29 [2026-10, gfx950, FlyDSL 0.3.2, N=3–6, per-kernel CUDA-graph timer (L2 flushed), alternating rounds in one process] base/variant time ratio of a 96-wide compute tile storing 72 columns: 0.9864–0.9942 at m ≤ 16, 1.0048–1.0706 at m ≥ 24; base against itself 0.9852–1.0099 (bf16 GEMM N 18432 × K 1536, tuning run)
- E33 [2026-08, gfx950, FlyDSL ?, aiter fork base f464f2bd1, N=?, graph, hot (one weight replayed)] a timing-only plain store in place of zero-C + spin + atomics: split-K 8 4.657 → 2.194 µs, split-K 4 4.180 → 2.664 (the reduction 1.5–2.5 µs); planes + last arriver with one counter per 128 B line: split-K 8 3.854 µs (2048x2048, M=1)
- E54 [2026-10, gfx950, FlyDSL 0.3.2, N=5, per-kernel CUDA-graph timer in process with the incumbent, median of 5] a tile's splits on one XCD with XCD-local scope: 18.34 vs 18.02, 18.73 vs 18.65, 21.25 vs 21.14 µs at m=48/64/96 (0.4–1.8% slower) (bf16 GEMM N 6016 × K 7168, tuning run)
- E55 [2026-10, gfx950, FlyDSL 0.3.2, N=2, the run's bench harness, single case, two pairs] XCD-local exchange flag off vs on: m=112 29.68 vs 31.53/31.52 µs, m=64 25.98 vs 26.48 (on lost 2–6%); m=32 23.21 vs 23.04, m=16 22.15 vs 21.83 (on gained 0.7%, 1.4%), but the flag-off build was itself slower than canonical (m=16 22.16 vs 21.87, m=32 23.23 vs 22.93) (bf16 GEMM N 8448 × K 7168, tuning run)
- E57 [2026-09, gfx950, FlyDSL 0.3.2, aiter fork base 5a11152e2, N=?, ?] racy split-K variants reported err 0.00000 on the fully co-resident grids (1,32 / 1,128 / 48,32)
- E68 [2026-08, gfx950, FlyDSL 0.3.2, N=?, graph, cold (B rotated over >= 512 MB)] b_to_lds=False: 76.528 vs 29.720 µs = 2.58×; the non-b_to_lds path asserts STAGES == 2, and STAGES=2 at the deployed t16x32x256 is +55% (o_proj (8,6144,16384))
- E69 [2026-10, gfx950, FlyDSL 0.3.2, N=?, the run's bench harness, single case; a second, local CUDA-event timer] A in a 3-set VGPR ring: 68.46 µs at m=112 and 64.12 at m=98 against 53.35 and 51.32 for A by LDS DMA (1.28×, 1.25×); a 2-set ring on the local timer 1.24–1.26× (bf16 GEMM N 20480 × K 7168, tuning run)
- E103 [2026-08, gfx950, FlyDSL 0.3.2, N=3, graph, cold (B rotated over >= 512 MB), ABAB×3] fetching only the real A rows (mr8): qkv 8.310/8.310/8.317 vs 8.567/8.435/8.432 µs (−1.5%); q_b 13.642/13.655/13.667 vs 12.585/12.302/12.307 (+11%) (qkv (8,2624,6144), q_b (8,16384,2048))
- E106 [2026-11, gfx950, FlyDSL 0.3.2, N=3 tries a case, the tuning run's stress test (CU-masked streams of 16/32/64/128 CUs, a second launch of the kernel beside it, eager and graph), outputs checked for NaN, summed over the tries, and against a reference] the tuning run's split-K kernel, whose splits polled flags and planes up to a cap and then wrote NaN: up to 4.7 M NaN at m=256 and m=512 and calls of up to 140 ms on 16 CUs; per mask, NaN at m=256 3151872 / 2340864 and at m=512 4276224 / 3158016 on 64 / 128 CUs (the stress test failed), and a spin build differed from the call alone at m=256 and m=512 on 16 and 64 CUs; the rewrite in which the last split to arrive at a launch-tagged counter folds: no NaN and no difference under every mask (0.71 ms on 16 CUs); the other K3 split-K GEMM's polled fold was right under the masks but once, in 2026-10, gave NaN at m=32 while another process shared the GPU (bf16 GEMM n6144 k16384, m=256 and 512)
- E107 [2026-11, gfx950, FlyDSL 0.3.2, N=2–6 interleaved rounds, the run's bench harness, the kernel before the wait-free commit against after] arrival fold against a fold in which every split waited and summed a share of the tile: m=1–16 within 0.1%, m=32 +0.6%, m=64 +1.8%, m=128 37.95 → 44.00 µs (+15.9%) on one GEMM; m=256 0.0551 → 0.0686 ms (+24.3%), m=512 0.0875 → 0.0947 (+8.3%) on the other; a pairwise tree of per-pair counters: m=128 43.79, m=256 0.0702, m=512 0.0959 (bf16 GEMM n6144 k16384, m=1–128 and m=256–512 lanes; another reading of the same two kernels, taken with the tree, is `wait_free_fold.md` E1 and E2)
- E110 [2026-11, gfx950, Triton 3.8.0 (no FlyDSL kernel), N=4 runs, per-kernel CUDA-graph timer (Kineto) against the graph's wall clock; an independent measurement] a CUDA graph of 1–16 chained trivial kernels (each a 64-float load and store): wall-clock slope ~1.77 µs per added kernel; the timer's slope 4.05–4.08 µs per added kernel, with and without GPU_FORCE_QUEUE_PROFILING
- E111 [2026-11, gfx950, FlyDSL 0.3.2, N=?, per-kernel CUDA-graph timer (L2 flushed before each call), the run's own probe] an empty FlyDSL kernel, grids 1×64 to 448×256: 4.32–4.36 µs; the kernel at m=1: 4.235–4.254 µs (bf16 GEMM n7168 k512, tuning run)
- E112 [2026-11, gfx950, FlyDSL 0.3.2, N=2 runs per build, the run's bench harness (warmup 3, 20 iterations)] an empty FlyDSL kernel (128 threads, no kernarg preload) 4.316–4.335 µs at every m; the kernel at m=1/2/4: 4.206–4.258 (iteration-4 build) and 4.067–4.104 µs (final build) (bf16 GEMM n512 k4096, tuning run)
- E115 [2026-11, gfx950, FlyDSL 0.3.2, N=5–9 interleaved rounds, per-kernel CUDA-graph timer, medians against canon in the same run] split-K 4, every split of a tile on one XCD: the arm called LOCAL, XCD-local aux 0 / 1 (correct; which accesses it changed is not written) 4.522 / 4.522 µs at m=64 and 5.181 / 5.180 at m=128 against aux 17 (sc0 sc1) 4.427 / 4.968; store at aux 17, loads at aux 0 / 1: m=64 4.424 / 4.418 against canon 4.420, m=128 4.951 / 4.960 against 4.973; aux 0 against 17 on the read-back loads only, m=128: 5.275–5.288 against 5.299–5.314 (bf16 GEMM n128 k6144, tuning run)
- E122 [2026-11, gfx950, FlyDSL 0.3.2, N=4–9 readings or rounds per arm, in-process probes on the per-kernel CUDA-graph timer (n6144 k6144: same-process Kineto, cold), each against the LDS kernel in the same run] A and B straight to VGPRs: n4096 k2048, kernel without LDS rings, canonical/arm 0.5866–0.8839 at m=1, 16, 32; n6144 k4096 register path at m=128 29.82 and 29.94 against 18.05 µs; A alone: n2048 k2048 +19.4% to +35.2% at m=64–128; n6144 k1536 at m=128 10.69–11.53 against DMA-path controls 8.07–8.27, at m=1 4.61 (lookahead 8) against 4.49/4.53 and at m=8 5.58 (lookahead 4) against 4.94; n6144 k6144 at m=32 18.58 against 16.08; K streamed through register stages in four of the five (n2048: A per line behind vmcnt waits; n6144 k1536: lookahead 2–8; n6144 k6144: a 3-deep ring; n6144 k4096: 5 or 8 stages), the n4096 record does not say
- E123 [2026-11, gfx950, FlyDSL 0.3.2, N=?, per-kernel CUDA-graph timer (L2 flushed before every call), sweeps] m=1: GEMV (A and B buffer-loaded to registers, one output column per wave) 4.48 against the per-wave LDS-ring kernel skw(4,4,8) 5.02; m=2: multi-row GEMV 4.89 against 5.13; m=4: 7.32 against 5.13 (bf16 GEMM n1024 k7168, tuning run)
- E124 [2026-11, gfx950, FlyDSL 0.3.2, N=1 ablation ladder; the run's own CUDA-graph script for the cross-kernel times] band kernel (each wave's B columns over the whole K in VGPRs, A staged once in LDS): m=32 +7.3% over the skinny split-K kernel, m=64 +10.8% over torch; row-owner kernel (A rows in VGPRs, B through LDS) against the band: m=64 7.287 / 7.418 against 7.830 / 7.937, m=32 7.068 / 7.084 against 6.447 / 6.414 µs (bf16 GEMM n28672 k512, tuning run)
- E140 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, torch 2.11.0+rocm10.0.0, N=9 rounds of 5 graph replays; graphs of 40 calls on one weight] the fastest correct GEMM per point 3.613–5.672 µs per call against 1.879–1.888 µs per 1-element `add_` node timed beside it: node share 0.333–0.521 (bf16 GEMM, M 1, 4, 8, 16, five (N, K) from (1024, 1024) to (2048, 4096), 2–16 MiB; `torch` linear, aiter `gemm_a16w16` and aiter FlyDSL split-K HGEMM)
- E144 [2026-11, gfx950 (MI355X), HIP 7.15, N=2048 wave instances per path, size and mask, LDS compared word by word] one LDS DMA per wave under a partial exec mask, wave-uniform M0: `buffer_load_dword`, `_dwordx3` and `_dwordx4` with `lds` and `global_load_lds_dword`, `_dwordx3` and `_dwordx4` put every active lane's data at the M0 base + its lane offset and left inactive lanes' slots unchanged; with M0 = `readfirstlane` of a per-lane LDS address, every mask without lane 0 shifted the whole wave's data (probe kernel)
- E148 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer, the cache flushed before each call (cold) or not (one weight replayed), both rulers paired in the same rounds, run again on a second GPU] cold over replayed, same kernel: (8, 6144, 16384) 1.036–1.086 for four configurations (FlyDSL B-strip kernel 31.33 against 28.76 µs; aiter `gemm_a16w16`, which runs torch there, 45.52 against 42.06); (8, 6144, 30720) 1.044–1.049; (1, 896, 7168) 1.050–1.063; (1, 512, 4096) 1.023 FlyDSL, 1.219 aiter; (64, 896, 7168) 1.229–1.392; (64, 6144, 16384) 0.994–1.004, no difference. Rankings: (1, 512, 4096) aiter over FlyDSL 1.178 cold, 0.989 replayed; (64, 896, 7168) 1.040 cold, 1.179 replayed; at (8, 6144, 16384) the four configurations in the same order under both. Medians per arm between the three processes: median drift 0.2%, largest 5.8% (aiter at (8, 6144, 30720) replayed: 65.2 / 65.3 / 61.7 µs) (bf16 GEMM, FlyDSL kernels and aiter `gemm_a16w16`) check: checks/gemm__small_m__01_1_measure_it_the_way_the_model_step_runs/check_1.py
- E149 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, aiter `run_perftest` as aiter runs it (eager, torch profiler, 201 iterations), 3 readings per setting a run, run again on a second GPU] automatic rotation count (201 copies) against explicit 8 / 32 / 128: (8, 3072, 8192), B 48 MiB, 16.16 against 16.20 / 16.18 / 16.08 µs; (8, 1024, 2048), B 4 MiB, 6.51 against 6.53 / 6.64 / 6.49 µs (aiter `gemm_a16w16`, the kernel its table picks) check: checks/gemm__small_m__01_1_measure_it_the_way_the_model_step_runs/check_4.py
- E150 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] `aiter.tuned_gemm.gemm_a16w16` against a direct call of the same tuned FlyDSL row: (96, 256, 6144) split-K 8 5.530 against 5.528 µs (1.0008, bounds 0.9963–1.0052); (8, 256, 6144) split-K 8 0.9970; (4, 32, 6144) split-K 8 0.9999; (2048, 160, 6144) split-K 1 0.9996; all no difference; that arm's median moved 3.1% between processes at (4, 32, 6144) (aiter 0.1.30 tuned FlyDSL rows) check: checks/gemm__small_m__01_1_measure_it_the_way_the_model_step_runs/check_4.py
- E151 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer, cold (cache flushed) and one weight replayed, each in three fresh processes, run again on a second GPU] (4, 6144, 2048): four independent allocations of A, B and C, slowest / fastest median 1.118 replayed (14.13–15.80 µs) and 1.025 cold (17.38–17.81 µs), two copies on one allocation 1.000 (15.456 µs each); each allocation the same median in all three processes (14.124 / 14.130 / 14.128 µs for one); three copies of one arm per round, cold: the first over the mean of the other two 1.000 (0.998–1.003) (FlyDSL bf16 GEMM) check: checks/gemm__small_m__01_1_measure_it_the_way_the_model_step_runs/check_3.py
- E152 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] GB/s = bytes of B / time: torch row sum 5731 GB/s over 476 MB, 5231 over 360 MiB, 4184 over 192 MiB; FlyDSL GEMM 5903 GB/s at (8, 6144, 30720) and 6112 at (8, 6144, 16384) (row sum over GEMM 1.129 and 1.457); aiter `gemm_a16w16` 5909 and 4739 GB/s (torch row sum; bf16 GEMM, B 192–476 MB) check: checks/gemm__small_m__01_1_measure_it_the_way_the_model_step_runs/check_4.py
- E153 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] one FlyDSL split-K MFMA-tile kernel with N, K, tile, split-K and B policy changed, m=8: N=6144 (32×96 tiles, 64 tiles) K=16384 split-K 2 / 4 / 8 on 128 / 256 / 512 workgroups 42.32 / 35.87 / 37.77 µs, K=4096 split-K 4 / 8 14.38 / 17.15 µs; B `nt` against `sc0`, split-K 4: K=16384 35.87 against 38.31, K=4096 14.38 against 15.14; 32×32 tiles, B `nt` both arms: N=128 K=8192 split-K 8 / 2 9.21 / 15.33, N=256 K=4096 split-K 8 / 1 8.71 / 15.03, N=1024 K=8192 split-K 8 / 2 9.70 / 15.58 µs; split-K 8 `nt` against `sc0`: N=128 1.0026, N=256 1.0021; B read rate at (8, 6144, 16384): split-K 4 5.61 TB/s, a 256-workgroup kernel without split 6.43 TB/s (bf16 GEMM) check: checks/gemm__small_m__02_2_classify_each_call_site_first_streamin/check_1.py
- E154 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] a 4-wave FlyDSL skinny kernel (waves split K inside the workgroup), K=7168 unless stated: m=8 N=1024 256 workgroups of 4-column tiles 6.01–6.07 µs, N=1056 264 workgroups 7.96–8.43 against 132 of 8-column tiles 6.53–6.57; 256 against 128 workgroups at N=1024 1.07 either occupancy; 72 against 96 KiB LDS at 256 workgroups 0.993; empty workgroups 256 → 264 at the tail 0.993, interleaved in rows 1.317 (two per CU fit) and 1.019 (one), 512 → 528 interleaved 1.000, 128 → 136 interleaved 1.012, K=2048 256 → 264 interleaved 1.009; m=16 N=3328 208 / 416 / 832 workgroups (16-, 8-, 4-column tiles) 13.35 / 16.22 / 20.98 µs; N=1024 64 against 256 workgroups 9.84 against 7.14 µs (bf16 GEMM) check: checks/gemm__small_m__03_3_grid_size_at_small_m/check_1.py
- E155 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] the kernel of E154, 16-column tiles: N=38720 K=6144 one M-block against several: m=24 115.44 against 170.92 µs (2 × 16 rows), m=48 156.37 against 275.24 (3 × 16), m=64 178.71 against 254.30 (2 × 32), m=96 223.37 against 283.65 (2 × 48); N=7168 K=4096 m=32 17.89 against 18.76; N=1024 K=7168 m=24, 256 workgroups both: one 32-row M-block of 4-column tiles 8.94 against two 16-row M-blocks of 8-column tiles 7.12 µs (bf16 GEMM) check: checks/gemm__small_m__03_3_grid_size_at_small_m/check_3.py
- E156 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] the kernel of E154, bytes = A once per N tile + B once per M-block: N=256 K=6144 m=64 16×4 on 256 workgroups (62.9 MB) 5.42 against 32×16 on 32 (18.9 MB) 10.56 µs, 16×8 on 128 5.48 against 64×16 on 16 18.13; m=16 16×4 on 64 6.16 against 16×16 on 16 8.82; N=1024 K=7168 m=64 16×4 on 1024 16.45 against 32×16 on 128 12.06; N=3328 K=7168 m=32 16×8 on 832 20.50 against 32×16 on 208 15.90; N=256 m=256 16×4 on 1024 13.81 against 64×16 on 64 14.19 µs (bf16 GEMM) check: checks/gemm__small_m__03_3_grid_size_at_small_m/check_5.py
- E157 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] aiter 0.1.30 FlyDSL `gemm_a16w16` at a 16×32×64 tile, split-K the only knob: (1, 32, 6144) split-K 12 / 8 / none 6.86 / 9.09 / 53.70 µs; (8, 3584, 512) split 2 / none 5.41 / 6.50; (64, 3584, 512) 5.89 / 6.50; (1, 4096, 7168) 35.29 / 64.74 (reference kernel 13.7); (1, 16384, 2048) 15.13 / 22.75; (64, 16384, 2048) 28.96 / 24.34; hand-written FlyDSL kernel, split-K 4 on launch-tagged slots against whole K: (64, 16384, 2048) 42.24 against 43.71 µs (bf16 GEMM) check: checks/gemm__small_m__04_4_split_k/check_1.py
- E158 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] aiter 0.1.30 FlyDSL `gemm_a16w16` against a copy with zero-C, signal, spin and packed atomics stubbed out (a plain store; wrong output by design, equal to aiter's at split-K 1): 2048×2048 m=1 split-K 8 5.880 against 4.544 µs (1.335 µs, 0.227 of the call), split-K 4 7.486 against 6.547 (0.929, 0.125); m=16 split-K 8 6.149 against 4.759 (1.388, 0.226); m=64 split-K 4 (64×32) 8.344 against 7.756 (0.661, 0.078); (1, 32, 6144) split-K 12 6.803 against 6.248 (0.560, 0.082); (1, 16384, 2048) split-K 2 14.978 against 13.758 (1.224, 0.082); (1, 2048, 7168) split-K 4 19.133 against 18.348 (0.786, 0.041) (bf16 GEMM, 16×32 tiles) check: checks/gemm__small_m__04_4_split_k/check_3.py
- E159 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] hand-written FlyDSL split-K kernel, one launch-tagged reset-then-add counter per tile and wave, counter spacing the only knob, outputs 46.9–50.5 dB SNR at every spacing: N=896 K=7168 m=16 split 8 8 / 64 / 128 / 256 B 6.812 / 5.125 / 5.108 / 5.150 µs; m=128 split 8 9.778 / 8.213 / 8.211 / 8.222; m=256 split 4 12.000 / 11.673 / 11.684 / 11.672 (bf16 GEMM) check: checks/gemm__small_m__04_4_split_k/check_5.py
- E160 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] hand-written FlyDSL builders, split-K 4 on launch-tagged slots against 4 waves splitting K inside the workgroup: N=2048 K=7168 m=1 7.79 against 6.90 µs, m=8 7.92 against 7.33, m=16 8.06 against 8.97; N=128 K=6144 m=32 5.83 against 10.30, m=64 7.89 against 16.52; N=16384 K=2048 m=16 16.09 against 21.05, m=64 42.24 against 43.71 (bf16 GEMM) check: checks/gemm__small_m__04_4_split_k/check_1.py
- E161 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 200 calls a cell, half of them beside a 4096³ matmul on another stream, each compared bitwise with the first, run again on a second GPU] aiter 0.1.30 FlyDSL `gemm_a16w16` (B through LDS) at m=32 N=1024 K=3072 (32×64), m=1 N=1024 K=3072 and m=8 N=2560 K=1536 (16×32): calls differing, split-K 1 0 / 0 / 0 with or without a bias, split-K 2 without a bias 0 / 0 / 0, with a bias 4 / 69 / 200, split-K 3, 4, 8 200 / 200 / 200; calls off by more than 4 bf16 ulps of max |out| (a lost partial) 0 in every cell (bf16 GEMM) check: checks/gemm__small_m__04_4_split_k/check_2.py
- E162 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, share of outputs not `isclose(rtol=atol=1e-2)` to an fp32 reference rounded to bf16, run again on a second GPU] bf16 partials into a bf16 C at split-K 1 / 4 / 8 / 16: (1, 32, 6144) 0 / 0.19 / 0.28 / 0.31 (split-K 12 0.28); (16, 2048, 7168) 0 / 0.110 / 0.163 / 0.229; (64, 1024, 7168) 0 / 0.108 / 0.161 / 0.227; fp32 partials 0 everywhere (aiter 0.1.30 FlyDSL `gemm_a16w16`, bf16) check: checks/gemm__small_m__04_4_split_k/check_2.py
- E163 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] hand-written FlyDSL arrival-counter fold, partials at `sc0 sc1`, then `s_waitcnt vmcnt(0)`, then the counter add; fences confirmed in the ISA: N=896 K=7168 no fence / agent release fence / release and acquire: m=16 split 8 5.112 / 8.208 / 10.912 µs; m=64 7.244 / 19.519 / 31.449; m=128 8.192 / 20.410 / 32.340; m=256 split 4 11.688 / 24.161 / 35.681; every output correct (bf16 GEMM) check: checks/gemm__small_m__04_4_split_k/check_7.py
- E164 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 20 calls a mask in a subprocess without a kernel tracer, CU-masked streams from `hipExtStreamCreateWithCUMask`, outputs checked against a reference, run again on a second GPU] masks of 16 / 64 / 128 / 256 CUs: aiter 0.1.30 FlyDSL `gemm_a16w16` split-K 4 at (512, 6144, 16384), split-K 8 at (16, 2048, 7168) and (256, 2048, 7168), two hand-written wait-free folds at N=896 K=7168 (m 16 and 128): 0 wrong and 0 NaN calls in every run; wall time at m=512 2.49 ms on 16 CUs against 0.30 ms on 256 (bf16 GEMM) check: checks/gemm__small_m__04_4_split_k/check_6.py
- E165 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] m-blocks of one N tile, odd ones starting half-way through their K windows against all at window 0: (64, 512, 4096) four M-blocks 4.916 against 5.036 µs (1.025); (16, 512, 4096) two M-blocks 4.320 against 4.316 (1.000) (FlyDSL bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_5.py
- E166 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] K start `(bid · R) mod loops`, B cold: (128, 6144, 16384), 128×192 tiles, split-K 8, A 4 MiB: R=3 47.96 against R=16 55.13 µs (1.150); (64, 6144, 16384) R=1 37.16 against R=16 38.69 (1.037) (FlyDSL bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_5.py
- E167 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] strip kernel, K-start groups on the strip index, strips XCD-major against dispatch order: (1, 6144, 4096) 8.772 against 8.905 µs (1.018); (8, 6144, 4096) 9.562 against 9.411 (0.983) (FlyDSL bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_5.py
- E168 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] aiter 0.1.30 lookup on a one-row table: an M=96 row returned at M 81–96 (16 values; not at 72, 80 or 97), an M=128 row at 65–128, an M=16 row at 9–16; M tried in turn: M=72 72, 80, 128; M=3 3, 4, 4. Shipped M=96 FlyDSL row against the no-row torch fallback at M=84: N × K 6144 × 4096 17.84 against 20.81 µs, 1024 × 7168 9.17 against 12.20, 4096 × 1024 5.45 against 7.78, 256 × 6144 5.46 against 7.96; at M=96 1.21 / 1.33 / 1.45 / 1.81; against the shipped exact M=84 row: 6144 × 4096 17.84 against 16.90, 4096 × 1024 5.449 against 5.409 (0.993), 256 × 6144 5.460 against 5.632 µs (bf16 GEMM) check: checks/gemm__small_m__07_7_aiter_s_tuned_table_at_small_m/check_1.py
- E169 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, lookups in a child process with `AITER_CONFIG_GEMM_BF16` naming a one-row CSV rewritten between lookups, run again on a second GPU] (96, 6144, 4096): the edit seen with no cache cleared 0, outer cache cleared 0, inner cleared after outer 0, both cleared 1, new process 1, in every run (aiter tuned-table lookup) check: checks/gemm__small_m__07_7_aiter_s_tuned_table_at_small_m/check_2.py
- E170 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, outputs against a reference (SNR, dB), times on the graph timer with the cache flushed, run again on a second GPU] a Triton GEMM with 32-column N tiles, K=2048: floor grid without a predicate N=6136 / 2056 24.9 / 24.6 dB at m=1, −666 / −675 dB at m=16; ceil grid with an element mask 90–999 dB everywhere; at N=6144 ceil + mask over floor 0.994 at m=1, 1.002 at m=16; N=6140 / 6142 (against an fp32 product): vector stored when wholly inside N 3.0–4.7 dB at m 1–16, stored when its first column is inside N 55.6 dB at m=1, 33.7 / 36.9 dB at m=4, 31.8 / 35.1 dB at m=16, 4 / 2 elements written past the buffer (Triton bf16 GEMM) check: checks/gemm__small_m__08_8_correctness_traps_specific_to_small_m/check_1.py
- E171 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] A loads replaced by a constant, accumulator stored (live) or not (dead), each probe shown compiled in by an output checksum: full / live / dead (1, 6144, 2048) 6.151 / 5.888 / 4.554 µs; (16, 6144, 2048) 6.282 / 5.763 / 4.478; (1, 6144, 7168) 14.718 / 14.416 / 4.554; (4, 2048, 2048) 4.972 / 4.648 / 4.548; (1, 1024, 1024) 4.300 / 4.303 / 4.414 (Triton bf16 GEMM) check: checks/gemm__small_m__08_8_correctness_traps_specific_to_small_m/check_2.py
- E172 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] two hand-written FlyDSL split-K kernels at N=896 K=7168: one-XCD kernel (a tile's splits on one XCD, launch-tagged bf16 partials in that XCD's L2, the split that sees every tag folds; at m ≥ 128 an arrival counter, splits over the XCDs) against a device-scope kernel (every split reads its partners): m=8 4.614 against 4.904 µs, m=16 4.792 against 5.164, m=32 5.421 against 6.002, m=64 7.014 against 7.308, m=128 8.224 against 9.117, m=256 11.574 against 11.836; the one-XCD kernel with its splits spread at device scope and a tag-polling fold: m=16 5.988, m=64 8.427; its arrival counter at m=256 with all splits on one XCD 12.341 µs (bf16 GEMM) check: checks/structure__gemm_small_m_n896_k7168/check_2.py
- E173 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] a FlyDSL fp32-output kernel at N=896 K=7168 given a bf16 store (whole K in each of 224 workgroups, 4 waves splitting K, 16×4 to 32×32 tiles) against the two kernels of E172: m=1 5.190 against 4.365 / 4.281 µs, m=4 5.330 against 4.536 / 4.368, m=8 5.835 against 4.640 / 4.908, m=16 6.485 against 4.806 / 5.202, m=64 9.825 against 7.050 / 7.324, m=128 13.030 against 8.156 / 9.080, m=256 16.384 against 11.542 / 11.844 (bf16 GEMM) check: checks/structure__gemm_small_m_n896_k7168/check_3.py
- E174 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] N=896 K=7168, B 12.25 MiB: a 4-wave LDS-ring kernel without K split at m=1 4.299 µs (byte bound at 6.5 TB/s, estimated, 1.98 µs); the one-XCD kernel of E172 on its table 7.032 µs at m=64 and 11.532 at m=256; one-knob changes: m=64 split 4 9.070, 64×64 tile 8.916; m=256 split 8 14.367, 64×32 tile 17.330, 128×64 tile 16.653 µs (bf16 GEMM) check: checks/structure__gemm_small_m_n896_k7168/check_5.py
- E175 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] the two kernels of E172 with their N=896 tables, at other N and K: N=1792 K=7168 m=16 7.196 against 7.360 µs, m=64 12.844 against 11.856, m=256 21.751 against 21.866; N=896 K=14336 m=16 6.904 against 7.398, m=64 10.335 against 11.465, m=256 19.559 against 19.284 (bf16 GEMM) check: checks/structure__gemm_small_m_n896_k7168/check_6.py
- E176 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] hand-written FlyDSL arrival-counter split-K kernel, a tile's splits on different XCDs, partial format the only knob, 24-bit packed / fp32 / bf16 folded in fp32: m=16 split-K 8 5.217 / 5.136 / 5.112 µs; m=64 split-K 8 7.345 / 7.363 / 7.260 (no difference); m=128 split-K 8 8.760 / 9.075 / 8.204; m=256 split-K 4 11.968 / 12.116 / 11.688; A/A control 0.9992; output SNR 47–50 dB in every arm (bf16 GEMM, N=896, K=7168) check: checks/gemm__small_m__04_4_split_k/check_4.py
- E177 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] the kernel of E176, 24-bit partials, plane stores and loads at `sc1` against `sc0 sc1` (20 → 2 `sc0 sc1` accesses in the ISA): m=16 5.216 against 5.217 µs, m=64 7.344 against 7.345, m=128 8.758 against 8.760, m=256 11.968 against 11.968 (ratios 0.9999–1.0003); outputs at `sc1` correct, 47–50 dB SNR (bf16 GEMM, N=896, K=7168, splits of a tile on different XCDs) check: checks/gemm__small_m__04_4_split_k/check_4.py
- E178 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, graph timer, B cold (the cache flushed before every call), run again on a second GPU] aiter's HGEMM, two waves along N (w1x2x1) against along K with an LDS reduction (w1x1x2), all else fixed: (8, 16384, 2048) 16×64×128 4 stages split-K 1 15.104 against 15.242 µs, SNR 95.31 against 50.86 dB; (8, 6144, 16384) 16×64×256 split-K 4 46.187 against 46.322, 49.03 against 47.97 dB; (1, 2048, 7168) 16×32×256 split-K 4 7.944 against 7.935, 45.93 against 45.72 dB; (64, 4096, 7168) 64×64×128 split-K 1 36.676 against 36.367, 84.22 against 50.86 dB; every time ratio within 0.9% (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_4.py
- E179 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, graph timer, B cold (the cache flushed before every call), run again on a second GPU] aiter's HGEMM, 4 stages, wave count the only knob. 48×96×64, 3 against 2 N-waves: (16, 6144, 7168) 35.751 against 36.870 µs; (80, 6144, 7168) 38.780 against 39.354; (96, 6144, 7168) 40.949 against 41.334 (no difference); (112, 6144, 7168) 37.041 against 38.382; (96, 2304, 1536) 10.645 against 10.908; (96, 1536, 7168) 38.219 against 38.774. 96×96×64, 6 (2 × 3) against 4 (2 × 2) waves: (96, 6144, 7168) 53.037 against 52.841; (96, 2304, 1536) 13.913 against 14.300; (96, 1536, 7168) 50.765 against 50.736 (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_4.py
- E180 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, graph timer, B cold (the cache flushed before every call), run again on a second GPU] aiter's split-K HGEMM, B row-major (N, K) through LDS, `block_k` × stages the only knob, block_k 256 / 128 / 64 / 512 at 2 stages: (8, 2048, 16384) 16×64 split-K 4, 128 workgroups 21.670 / 27.880 / 45.935 / 24.920 µs; (8, 4096, 7168) 16×64 split-K 4, 256 workgroups 14.295 / 15.480 / 22.049 / 16.620; (8, 6144, 16384) 16×32 split-K 4, 768 workgroups 39.593 / 49.685 / 50.679 / 45.922; (8, 16384, 2048) 16×64 split-K 1, 256 workgroups 15.682 / 16.436 / – / 17.748; (64, 4096, 7168) 16×64 split-K 4, 1024 workgroups 25.577 / 22.648 / – / 43.969. 128 × 4 against 256 × 3: 17.363 against 17.320 at (8, 2048, 16384), 12.548 against 12.944 at (8, 4096, 7168); 128 × 6 against 256 × 4 at (8, 16384, 2048) 15.054 against 14.876; SNR 48.9–49.1 dB in every arm (95.3 at K=2048) (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_1.py
- E181 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, graph timer, B cold (the cache flushed before every call), run again on a second GPU] aiter's split-K HGEMM, stages the only knob: (8, 6144, 16384) 16×32×256 split-K 4, 768 workgroups, 2 / 3 / 4 stages (LDS 49152 / 73728 / 98304 B, 3 / 2 / 1 workgroups a CU) 39.595 / 43.635 / 42.493 µs; (64, 4096, 7168) 16×64×128 split-K 4, 1024 workgroups, 2 / 3 stages (40960 / 61440 B, 4 / 2 a CU) 22.660 / 25.360 µs (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_1.py
- E182 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] a 4-wave FlyDSL skinny kernel (waves split K inside the workgroup, B cold), M-blocks × N-tile width at an equal grid: (16, 1024, 7168) two 8-row M-blocks of 8-column tiles 5.918 against one 16-row M-block of 4-column tiles 7.204 µs, 256 workgroups both (ratio 1.218); (32, 1024, 7168) four 8-row of 16-column 7.158 against two 16-row of 8-column 7.620 (1.067); (64, 1024, 7168) four 16-row of 16-column 8.730 against two 32-row of 8-column 10.146 (1.163); (16, 2048, 7168) 8.532 against 10.210 (1.194); (16, 1024, 2048) 3.588 against 3.636 (1.016); (64, 512, 4096) four M-blocks on 256 workgroups 4.990 against two on 128 6.722 (1.345); (32, 512, 4096) 4.048 against 4.966 (1.226); (16, 4096, 7168) two 8-row M-blocks on 512 workgroups 19.820 against one 16-row on 256 13.386 (0.676); (8, 1024, 7168) 4-column tiles on 256 workgroups 6.028 against 8-column tiles with a K-start rotation on 128 6.642 (1.100); A/A control 1.001 (bf16 GEMM) check: checks/gemm__small_m__03_3_grid_size_at_small_m/check_2.py
- E183 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] a FlyDSL band kernel at N=7168 (224 workgroups, B cold), two XCD-paired M-blocks at `tile_n` 64 against one M-block at `tile_n` 32: K=768 m=48 4.886 against 4.652 µs, m=64 5.084 against 4.740, m=80 5.728 against 5.718 (ratio 0.999), m=96 5.990 against 5.852 (0.978), m=112 6.252 against 6.486 (1.037), m=128 6.384 against 6.528 (1.025); K=1536 m=96 9.526 against 9.752 (1.023); A/A control 0.993 (bf16 GEMM) check: checks/gemm__small_m__03_3_grid_size_at_small_m/check_4.py
- E184 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] six hand-written FlyDSL small-m kernels (one launch, the workgroup reduces the whole K) against `torch.matmul`, B cold: (8, 512, 4096) 4.412 against 7.868 µs; (64, 512, 4096) 4.910 against 7.692; (8, 6144, 4096) 9.499 against 18.096; (128, 6144, 4096) 18.332 against 21.938; (8, 1024, 7168) 5.540 against 10.122; (128, 1024, 7168) 11.474 against 14.928; (8, 4096, 2048) 4.604 against 8.170; (128, 4096, 2048) 8.156 against 10.305; (8, 28672, 512) 6.308 against 10.448; (64, 28672, 512) 7.571 against 9.570; (8, 2048, 2048) 4.558 against 6.927; (128, 2048, 2048) 5.620 against 8.116 (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_5.py
- E185 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=7168, K=35840) split-K 8 on 32×256×64 tiles folding in the launch after polling its peers' flags / a 16×16 tile whose 4 waves split the whole K (448 workgroups) / aiter's 32×32×256 tile with the whole K a workgroup (224 workgroups): m=8 79.649 / 90.393 / 93.595 µs, m=24 81.311 / 189.898 / 101.475; aiter's HGEMM at m=8, N=6144, `tile_n` 64 split-K 2 / 32 split-K 1 / 16 split-K 1: K=4096 13.097 / 13.916 / 14.211, K=16384 52.237 / 56.197 / 55.535; SNR 48.9–49.1 dB in every arm (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_5.py
- E186 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=6144, K=6144, B cold) a one-launch strip with 8 waves splitting K / split-K 4 across workgroups (m=32: aiter's split-K 4 with atomics in the launch; m 64–128: a fold launch) / `torch.matmul`: m=32 16.542 / 17.039 / 17.349 µs, m=64 21.636 / 19.562 / 20.982, m=128 37.916 / 24.872 / 30.296; A/A control 1.001 (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_5.py
- E187 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] waves that split K inside the workgroup, only the wave count changed, hand-written FlyDSL kernels, B cold: (8, 4096, 2048) 2 / 4 / 8 waves 4.626 / 4.581 / 4.728 µs; (16, 4096, 2048) 4.864 / 4.760 / 4.892; (64, 4096, 2048) 8 waves splitting K 2 ways against 4 not splitting 6.412 against 6.432; (32, 512, 4096) 1 / 2 / 4 / 8 waves 5.372 / 4.579 / 4.544 / 5.184; (64, 512, 4096) 2 / 4 / 8 waves 5.740 / 6.072 / 7.236; a kernel with a private ring per wave, slots per wave fixed: (8, 1024, 7168) 2 / 4 / 8 waves 7.489 / 5.610 / 5.610; (128, 1024, 7168) 2 / 4 waves 12.388 / 11.413; (8, 2048, 2048) 2 / 4 / 8 waves 4.538 / 4.545 / 5.052; (8, 6144, 1536) 5.366 / 5.531 / 6.196; SNR ≥ 47 dB (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_2.py
- E188 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=6144, K=1536, B cold) a 32×128 tile, 2 waves without a K split, A issued first, against 4 waves splitting K 2 ways with A first / B first: m=1 4.570 against 4.596 / 4.600 µs, m=4 4.650 against 4.680 / 4.692, m=8 4.708 against 4.738 / 4.774, m=16 5.056 against 5.084 / 5.140; ratios 1.004–1.007 with A first, 1.006–1.015 with B first; A/A control 1.001 (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_6.py
- E189 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=6144, K=1536, B cold) a hand-written FlyDSL kernel against the same kernel with the loop's LDS reads and MFMAs deleted, every DMA kept: share of the time removed 1.32% at m=1 (4.560 against 4.484 µs), 2.06% at m=8, 2.35% at m=32, 3.55% at m=64, 7.07% at m=128 (8.148 against 7.576) (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_6.py
- E190 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, graph timer, B cold (the cache flushed before every call), run again on a second GPU] aiter's split-K HGEMM, stages the only knob (workgroups a CU by LDS): (8, 6144, 16384) 16×32×256 split-K 4, 768 workgroups, 3 / 4 stages 43.635 / 42.493 µs (2 / 1 a CU); 16×64×128 split-K 4, 384 workgroups, 2 / 3 / 4 / 5 stages 47.208 / 49.181 / 48.503 / 56.957 (4 / 2 / 2 / 1); (8, 2048, 16384) 16×64×256 split-K 4, 128 workgroups, 2 / 3 / 4 stages 21.568 / 17.208 / 17.384 (2 / 1 / 1); (64, 4096, 7168) 16×64×128 split-K 4, 1024 workgroups, 4 / 5 stages 24.889 / 30.676 (2 / 1); (8, 16384, 2048) 16×64×128 split-K 1, 256 workgroups, 2 / 3 / 4 / 6 stages 16.439 / 15.010 / 15.004 / 15.052 (4 / 2 / 2 / 1) (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_1.py
- E191 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] a FlyDSL kernel whose 4 waves split K with a private LDS ring each, slots per wave the only knob (N=1024, K=7168, B cold): m=8 (16×4 tiles, 256 workgroups) 2 / 4 / 6 / 10 slots 9.470 / 6.344 / 5.534 / 5.528 µs; m=64 (16×16 tiles) 8.478 / 8.406 / 8.448 / 8.700; m=128 2 / 4 / 6 slots 11.392 / 11.406 / 11.532 (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_2.py
- E192 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] LDS-DMA kernels, B's cache bits the only change, B flushed before every call (cold) or the same B re-read 20 times after one flush (reused): (56, 3584, 7168) `sc0 nt` / `sc0` cold 13.247 / 13.789 µs, reused 12.363 / 11.600; (64, 6144, 1536) `nt` / no bits cold 6.501 / 6.483 (ratio 1.002), reused 5.653 / 4.835; A/A controls 1.001–1.005 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_7.py
- E193 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] B cold, B's cache bits the only change: strip kernels with an LDS-DMA ring, `sc0 nt` / `sc0` (a ratio in brackets is the test case's over all its paired rounds, not that of the two times beside it): (1, 6144, 6144) 12.879 / 14.142 µs, (32, 6144, 6144) 16.734 / 17.348, (128, 6144, 6144) 24.320 / 24.929 (ratio 1.016), (1, 6144, 4096) 8.740 / 9.333, (128, 6144, 4096) 18.282 / 18.508 (1.008); band kernels, `nt` / no bits: (1, 4096, 2048) 4.500 / 4.552 (1.012), (64, 4096, 2048) 6.528 / 6.545 (1.005), (1, 6144, 1536) 4.572 / 4.692 (1.026), (128, 6144, 1536) 8.109 / 8.130 (1.008); column strips over the whole K, B into an LDS ring by `buffer_load_dwordx4 … offen nt lds` / `offen lds`: (1, 28672, 512) 6.208 / 6.514, (16, 28672, 512) 6.492 / 6.720 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_1.py
- E194 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=2048, K=2048, B 8 MB cold) an LDS-DMA ring, `sc0 nt` / `sc0` on every A and B fill: m=1 4.260 / 4.244 µs (ratio 0.994), m=16 5.072 / 4.395, m=64 7.462 / 4.798, m=128 9.347 / 5.678 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_1.py
- E195 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=163840, K=256, B 80 MB read once, cold) a kernel whose waves split K inside the workgroup: m=1 B `nt` 16.040 against no bits 13.745 µs, `sc0` 13.738 against 13.740; m=8 `nt` 17.324 against 14.859, `sc0` 14.861 against 14.860 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_1.py
- E196 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed] (N=6144, K=6144, B 72 MiB cold) a strip kernel, B `sc0 nt` / `sc0` at K blocks 256 / 512 / 1024 (2 stages at 1024): m=4 12.948 / 14.180, 13.230 / 14.460, 14.450 / 15.340 µs; m=8 13.092 / 14.309, 13.347 / 14.842, 14.806 / 15.600; ratios 1.092–1.110 at 256 and 512, 1.055–1.063 at 1024 (bf16 GEMM)
- E197 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed] (N=6144, K=4096, B cold) a strip kernel, A `sc0` / `sc0 nt`: m=1 8.714 / 8.846 µs (ratio 1.003 on one GPU, 1.018 on the other), m=32 11.398 / 11.787 (1.042), m=128 18.292 / 18.278 (per-round ratio 1.016); A/A control on the same tensors 1.001 (bf16 GEMM)
- E198 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed] (N=7168, K=1792) a band kernel, the cache flushed before every call, C store `nt` / no bits: m=8 5.704 / 5.708 µs, m=32 6.628 / 6.627, m=98 9.892 / 9.661 (ratio 0.963) (bf16 GEMM)
- E199 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed] (N=7168, K=1792, B cold) a band kernel with / without idle-CU workgroups that load later B tiles into L2: m=64 7.906 / 8.470 µs, m=98 9.496 / 10.250; m=14 without / with 32 such workgroups starting at tile 7 of 14 5.848 / 9.884 (bf16 GEMM)
- E200 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=3584, K=7168, B cold, `nt`) an LDS-DMA ring, each stage's A DMA then B / B then A: m=7 9.728 / 9.874 µs, m=14 11.164 / 10.998, m=56 13.230 / 13.420, m=98 16.229 / 16.025; per-round ratios 0.995–1.004; A/A controls 0.997–1.001 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_6.py
- E201 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] K-start forms, B cold: (N=6144, K=6144) `(bid >> 3) mod k_loops` / none: m=1 12.888 / 14.862 µs, m=4 12.985 / 14.974, m=32 16.494 / 18.246, m=128 24.394 / 24.598 (ratio 1.001); `(bid >> 3)` / per block `bid mod k_loops`: m=1 12.954 / 13.657, m=4 13.059 / 13.567, m=32 16.725 / 17.040; (N=6144, K=4096, strips XCD-major) grouped / none: m=1 8.738 / 9.172, m=8 9.508 / 9.361 (ratio 0.987 on one GPU, 1.000 on the other), m=128 18.368 / 18.574; grouped / per block: m=1 8.834 / 9.532, m=16 9.524 / 10.088 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_2.py
- E202 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=1024, K=7168, B cold) a ring of 28 K-lines per wave, start `pid mod 28` (per block) / none: m=4 5.108 / 5.012 µs, m=8 5.608 / 5.653 (ratio 1.008), m=16 5.936 / 6.360, m=32 7.264 / 8.004, m=64 8.502 / 9.716; m=16 per block / `((pid >> 3) · 7) mod 28` (4 starts) 5.924 / 6.500 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_2.py
- E203 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=6144, K=16384, split-K 8, B cold) per-block start `(bid · R) mod loops` / none: m=1 (R=1) 30.980 / 36.353 µs, m=16 31.188 / 37.437, m=64 37.345 / 50.174, m=128 (R=3) 48.107 / 71.739; the same kernel on two allocations of the same inputs at m=16 31.356 / 33.685 (ratio 1.074), on the same tensors 1.000 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_5.py
- E204 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=6144, K=4096, strips XCD-major, B cold) groups of 32 with R=4 (8 starts evenly spaced) / R=1 (adjacent): m=1 8.752 / 9.296 µs, m=4 9.044 / 9.376; m=8 groups of 64, R=7 / R=1 9.501 / 9.487 (ratio 0.993) (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_7.py
- E205 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=163840, K=256, B 80 MB cold) runs of 8 adjacent column tiles per XCD / plain order (tiles 8 apart per XCD): m=1 13.729 / 14.078 µs, m=8 14.848 / 15.040, m=14 15.825 / 16.051; runs of 8 / runs of 80: m=1 13.759 / 13.888 (ratio 1.010), m=8 14.865 / 15.236 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_3.py
- E206 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] kernarg preload / none, B cold, hand-written FlyDSL kernels: (N=7168, K=1792, 6 dwords) m=7 5.700 / 6.012 µs, m=35 7.042 / 7.260, m=98 9.643 / 9.753; (N=1024, K=7168, A's pointer) m=16 5.914 / 6.100, m=64 8.508 / 8.680; (N=6144, K=4096, 3 pointers) m=1 8.858 / 9.066, m=128 18.259 / 18.390; (N=2048, K=2048, 16 dwords) m=4 4.455 / 4.454, m=16 4.548 / 4.498 (ratio 1.010), m=64 4.728 / 5.012, m=128 5.616 / 5.904; the m=7 kernel on two allocations of the same inputs 1.014, on the same tensors 1.000 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_3.py
- E207 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=6144, K=6144, m=1, B cold) the same strip kernel and cache bits on two allocations of the same inputs in one process 13.740 / 12.877 µs (ratio 0.938, the same sign in every run), on the same tensors 13.740 / 13.730 (1.000) (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_1.py
- E208 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] a GEMV (A and B loaded to registers, one output column per wave, whole K) / a 4-wave kernel splitting K over a 16×4 tile with an LDS ring per wave / a 4-wave LDS-ring kernel without a K split (4×4×128): (1, 1024, 7168) 4.328 / 4.949 / 4.296 µs; (2, 1024, 7168) 5.031 / 4.967 / 4.236; (1, 896, 7168) 4.288 / 4.837 / 4.260; (2, 896, 7168) 4.906 / 4.888 / 4.228; GEMV over the per-wave ring 1.10–1.11 at m=1, 0.993–1.003 at m=2; no-split ring over the GEMV 1.004–1.007 at m=1, 1.125–1.153 at m=2 (FlyDSL bf16 GEMM) check: checks/structure__gemm_small_m_n896_k7168/check_4.py
- E209 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] (N=896, K=7168, B 12.25 MiB) a torch row sum of B with fp32 accumulation 19.12 and 19.13 µs in two readings, against 4.30 µs for the 4-wave LDS-ring kernel at m=1 (E174) (torch row sum; FlyDSL bf16 GEMM) check: checks/structure__gemm_small_m_n896_k7168/check_2.py
- E210 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=1 a run, four forge runs of 7–8 h on one node, each run's kept kernels timed beside the baseline in one process, graph timer with the cache flushed, 8 paired rounds; no test case] N=2560 K=5120 bf16, m 1–256: runs without the book, each final kernel 5.63 / 5.58 µs at m=1, 5.81 / 5.78 at m=4 (aiter `gemm_a16w16_skinny_gfx950.py` as ported in round 1, 160 workgroups: 1.53 / 1.54× hipBLASLt at m=1; final table m ≤ 8: block_m 8, 10-column slab, block_k 128, 6–8 stages, 2 K waves); runs with the book 6.29 / 6.70 µs at m=1, 6.40 / 7.31 at m=4; baseline (hipBLASLt) 9.56 at m=1; the book's floor then 6.46 µs at m=1 (2.47 + 0.152 µs/MB) (FlyDSL bf16 GEMM; aiter FlyDSL skinny)
- E211 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=1 a kernel, the forge driver's stress check (each listed Point on streams limited to 16 and 64 CUs and beside a second call on another stream, outputs compared bitwise with the call alone); no test case] N=2560 K=5120 bf16: kernels of rounds 1, 3 and 4 of one run, all with the once-per-shape workspace and counters of the delivered bf16 GEMM for N=2048, K=4096: stress FAIL at m=32/64/128 (round 4), m=32–256 (round 3), m=64–256 (round 1); the best kernel of another run on the same task: stress PASS (FlyDSL bf16 GEMM)
- S1 ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/gemm_a16w16_skinny_gfx950.py:127 `skinny_config_error`: LDS bytes are `k_waves * wave_elems * 2` with `wave_elems = min(stages, K chunks per wave) * (block_m + block_n) * block_k` (:117), rejected above the gfx950 LDS capacity (:128); each wave streams its K slice through a wave-private ring with no workgroup barrier in the K loop (the file's docstring, :14-19)
