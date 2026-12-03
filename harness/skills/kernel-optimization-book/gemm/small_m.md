---
title: "GEMM at small M (M ≤ 256, skinny) — what sets the time and what to tune"
kind: topic
lever: gemm_small_m
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16]
regimes: ["M 1-256", read-once B, small-M, skinny, split-k]
flydsl: 0.3.2
basis: "measured N=3 (§1–§8 and the floors; kernel time in a CUDA graph with the cache flushed; every check an evidence line names was run again on a second GPU); E196–E199 of §6 are one GPU’s record of a check whose runs on other GPUs did not all agree, and the lines of §1 and §5 whose evidence names no check, and the Unverified records, are field records, each with its N under Evidence"
sources:
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/splitk_hgemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/kernels/small_m_hgemm.py
  - ROCm/aiter@dbd8bf5:aiter/ops/flydsl/gemm_kernels.py
  - ROCm/aiter@dbd8bf5:aiter/tuned_gemm.py
  - ROCm/aiter@dbd8bf5:csrc/py_itfs_cu/gemm_common.cu
  - ROCm/aiter@dbd8bf5:csrc/gemm_a16w16/gemm_a16w16_tune.py
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_small_n_large_k.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_n2560_k5120_whole_k_strip.md
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_small_m_column_strip.md
  - cases/biased_topk_eager_host_time.md
  - cases/bmm_bf16_one_launch.md
  - cases/fused_moe_interleave_swiglu.md
  - cases/fused_moe_interleave_swiglu_hidden7168.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
---

# GEMM at small M

> Scope: dense GEMM with M ≈ 1–256 (as in decode and speculative verify), mostly bf16. MoE expert GEMMs at any
> token count start at `../moe/INDEX.md` (sorted-token rows: `../moe/grouped_sorted_tokens.md`); §1, §5 and §6
> apply to them too. Primus-Turbo's FlyDSL GEMMs (the exemplar elsewhere in this package) do not target small M.
> "The current kernels" are the baseline aiter's bf16 FlyDSL GEMMs behind `flydsl_hgemm`: the generic split-K
> kernel `aiter/ops/flydsl/kernels/splitk_hgemm.py` and the small-M kernel `kernels/small_m_hgemm.py`, which no
> shipped tuned row selects. Their arguments are in `../flydsl/kernels/flydsl_knob_space.md`. Newer aiter (from
> `8f4fe9e50`) also has a FlyDSL skinny kernel for m ≤ its block_m, `aiter/ops/flydsl/kernels/gemm_a16w16_skinny_gfx950.py`
> (full K per workgroup, K split over its waves, a wave-private LDS ring filled by DMA): if the container has it,
> port it and time it at your shape in the first round, beside the delivered kernels (§ Unverified records, §3).
> Its ring is private to a wave, so its LDS is k_waves × stages × (block_m + block_n) × block_k × 2 B (S1): with
> 4 K waves, 16-column slabs and `block_k` 128, 163,840 B hold 5 stages at block_m 16, 3 at 32, 2 at 64 and 1 at 128
> (10, 6, 4 and 2 with `block_k` 64; estimated). The ring gets shallower as block_m grows; what that costs was not
> timed: from block_m 64 race it against a kernel whose waves share one ring (§5).
> For m ≤ 16 the first kernel to port is a whole one with a column strip per workgroup and whole K, written for
> N 2560 × K 5120 (`../cases/bf16_n2560_k5120_whole_k_strip.md` §1): change its strip width to your N and time it,
> before the delivered split-K kernels.
>
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end. The
> mechanisms carry over between kernels; the configurations do not. Each technique marked **Not in the current
> kernels** is a candidate to re-measure in your own.

**Floors.** At N=896, K=7168 (bf16, B 12.25 MiB read cold), the fastest kernel measured took 4.30 µs at m=1 on the
graph timer with the cache flushed, against an estimated 1.98 µs to read B once at 6.5 TB/s. The fastest kernels
took 7.03 µs at m=64 and 11.53 µs at m=256: 2.7 and 7.2 µs above the m=1 floor *(field, E174)*. Count headroom
from your own m=1 kernel on the same timer, not from the byte count.

## Route here when
- Dense GEMMs with M ≤ 256 take visible time in a model step (as in decode or speculative verify).
- You are racing, or reading tuned rows for, aiter's FlyDSL bf16 GEMM at small M.
- A small-M result looks good in a micro-benchmark and does not show up in the step.

**Somewhere else if:** M is 256–4096 (measured on bf16): the round and split-K at a full round in `grid_pricing.md`
§1–2, the narrow-N loop in `mainloop.md` §11, the store in `epilogue.md` §5.

## 1. Measure it the way the model step runs it

- **Time B cold, as a step that touches each weight once reads it** (as decode does); a benchmark that replays one
  weight keeps part of it in the 256 MB MALL/L2. *(field, E148)* The same kernel read 2.7–22% faster with one weight
  replayed than with the cache flushed at m ≤ 8 (B 4–360 MiB: N 512–6144, K 4096–30720), and 22–39% faster at m=64 on
  a 12.25 MiB B (N=896, K=7168); at m=64 on a 192 MiB B (N=6144, K=16384) the two read the same. A replayed weight can
  hide a ranking: at N=512, K=4096, m=1 a FlyDSL kernel was 17% faster than aiter's `gemm_a16w16` cold and no
  different replayed; at N=896, K=7168, m=64 a 4.0% margin cold, a small one, read 17.9% replayed. At (8, 6144, 16384)
  four configurations kept their order under both. aiter's entry has no tuned row there and runs torch: 45.5 µs cold,
  against 31.3 µs for a FlyDSL kernel.
- **Rotate enough copies of B that the rotated bytes exceed the 256 MB MALL.** *(field, E149)* aiter's
  `run_perftest` with its automatic count (min(32 GiB / input bytes, iterations): 201 copies here) read the same
  as explicit counts of 8–128: 16.16 against 16.08–16.20 µs at (8, 3072, 8192), a 48 MiB B, and 6.51 against
  6.49–6.64 µs at (8, 1024, 2048), a 4 MiB B.
- **Time a replayed CUDA graph, and know the floor.** *(field, E4, E5, E6)* An eager aiter call cost 16.7 µs of host time
  against kernels of 4.6–8 µs. One graph node cost 1.75–1.95 µs even for a 1-element op, so at
  M ≤ 16 on a small weight the node is about a third to a half of the time per call, more on a GEMM tuned to ~3 µs: 33–52% for the fastest stock GEMM on 2–16 MiB bf16 weights *(field, E140)*, 59% for one at 2.983 µs (1×2048×2048). *(field, E7, E8, E9)* On the per-kernel
  CUDA-graph timer (`measurement.md` §1; here through Kineto, `GPU_FORCE_QUEUE_PROFILING` forced, L2 flushed before each call) an
  empty kernel read ~4 µs and a second launch added ~4 µs (a separate split-K fold took M=8 from ~8 to ~11 µs): keep
  the fold in the GEMM launch, and price a per-call counter zeroing, one more kernel (`wait_free_fold.md` E4),
  against split-K 1, a separate fixed-order reduce and a launch tag in place of the zeroing (§4).
- **That ~4 µs is what the per-kernel CUDA-graph timer records per kernel, not a hard
  floor.** *(field, E110)* In Triton, a graph of trivial kernels (each a 64-float load and store) cost ~1.77 µs of wall
  clock per added kernel, while the timer, through Kineto, recorded 4.05–4.08 µs per added kernel with or without
  `GPU_FORCE_QUEUE_PROFILING`. *(field, E111, E112)* Two bf16 GEMMs read below an empty FlyDSL kernel timed the same
  way: 4.235–4.254 µs at m=1 against 4.32–4.36 (N=7168, K=512), and 4.07–4.26 µs at m 1–4 against 4.32–4.34 (N=512,
  K=4096). Through a rocprofiler-sdk tracer, which does not
  force queue profiling, the timer has the floor too: spin kernels of 1.8–3.5 µs back to back read 4.40–4.56 µs
  (`../pitfalls/profiled_timer_floor.md` E4). Time an empty kernel, the baseline and your candidate in pairs on that
  timer and back to back without profiling before deciding a size at 4–5 µs has no headroom.
- **Price aiter's rows through the deployed entry** (`aiter.tuned_gemm.gemm_a16w16`), as serving calls it: if the
  entry runs another kernel for your row (a bias add, a cast, a split-K zeroing), it shows there. *(field, E150)*
  On the graph timer the entry and a direct call of the same tuned FlyDSL row read the same at all four rows tried
  (m 4–2048, N 32–256, K 6144, split-K 1 and 8: within 0.3%); that timer does not see the entry's host time.
- **Allocate several independent sets of A, B and C in one run and read every set.** *(field, E151)* At (4, 6144,
  2048) on a FlyDSL kernel, four allocations read up to 11.8% apart with one weight replayed (14.13–15.80 µs) and
  2.5% apart cold (17.38–17.81 µs), while two copies on one allocation read the same. Each allocation read the same
  in three fresh processes (14.12–14.13 µs for one of them): the allocator hands out the same addresses, so new
  processes do not average the effect out. A gap smaller than the spread across allocations is no difference.
- **Pair the arms within one process, shuffle their order every round, and repeat in three processes.**
  *(field, E148, E150, E151)* An arm's median moved between processes by 0.1–0.2% at the median place and up to 5.8%
  at the worst (aiter's `gemm_a16w16` at (8, 6144, 30720), one weight replayed: 65.2 / 65.3 / 61.7 µs), 3.1% on a
  4 µs kernel at (4, 32, 6144); the paired ratios moved far less. After one warm-up round the first arm of a round
  read no slower than the others (1.000, bounds 0.998–1.003, at (4, 6144, 2048) cold). Adopt a per-shape change only
  when every process agrees and the gap exceeds the spread across allocations (`measurement.md` §2).
- **Measure the streaming ceiling with the best streaming kernel you have, at your B size**, not the datasheet
  bandwidth and not a row sum. *(field, E152)* A torch row sum read 5.73 TB/s over 476 MB but 5.23 TB/s over 360 MiB
  and 4.18 TB/s over 192 MiB, while FlyDSL small-m GEMMs read those B at 5.90 TB/s ((8, 6144, 30720)) and 6.11 TB/s
  ((8, 6144, 16384)), in 12% and 32% less time than the row sum; aiter's `gemm_a16w16` 5.91 and 4.74 TB/s. On a
  12.25 MiB B (N=896, K=7168) a torch row sum took 19.1 µs, 4.4× the 4.30 µs of a FlyDSL m=1 kernel reading the same
  B *(field, E209)*.

## 2. Classify each call site first: streaming or latency-bound

The lessons below flip sign between two regimes. Decide which one a call site is in before reusing a
"what worked" list:

| | Streaming row | Latency-bound row |
|---|---|---|
| Example | o_proj / q_b / qkv projections, B tens of MB, ~100+ N-blocks | a narrow-N projection, B ≈ 1.5–3 MB |
| Bound by | HBM read of B | launch, reduction and memory latency |
| Split-K, more blocks | lose once tiles × splits pass one 256-CU round: at m=8 on N=6144 (64 tiles of 32×96), split-K 8 on 512 workgroups was 5.1% slower than split-K 4 on 256 at K=16384 (B 192 MiB) and 19.7% at K=4096 (B 48 MiB); below a round more blocks won even here, split-K 2 on 128 workgroups 1.18× slower than split-K 4 *(field, E153)* | win: split-K 8 was 1.6–1.7× faster than split-K 1–2 at m=8 on N 128, 256 and 1024 (B 2–16 MiB; 8–64 workgroups → 32–256), B's cache policy the same in both arms *(field, E153)* |
| `nt` on B | won by 5–7% against cached (`sc0`) at m=8 on N=6144 (B 48 and 192 MiB, split-K 4 on 32×96 tiles) *(field, E153)*; lost on another stream (§6) | no difference on 2 MiB rows (N 128 and 256, split-K 8: within 0.3%) *(field, E153)* |

What decides the column is tiles × splits against 256 CUs, not B's size against L2. *(field, E153)* At m=8 a 16 MiB
B (N=1024, K=8192) behaved like the 2 MiB rows: split-K 8 on 256 workgroups 9.70 µs against split-K 2 on 64,
15.58 µs. On the o_proj row (8, 6144, 16384) the optimum was exactly one round with the same 32×96 tile: 128 / 256 /
512 workgroups read 42.3 / 35.9 / 37.8 µs. That kernel read B at 5.61 TB/s; the fastest kernel at the shape (256
workgroups, no split) 6.43 TB/s.

## 3. Grid size at small M

- **Count real workgroups against the 256-CU dispatch round before anything else.** *(field, E154)* On a 4-wave skinny
  kernel at m=8, K=7168, 264 workgroups of 4-column tiles (N=1056) took 7.96–8.43 µs against 6.01–6.07 µs for 256
  (N=1024): 31–40% more time for 3% more work, whether one or two workgroups fit a CU; halving the grid to 132
  (8-column tiles) took 6.53–6.57 µs, 19–23% less than 264. At 256 workgroups, 72 against 96 KiB of LDS a workgroup
  (two or one per CU) made no difference. Empty workgroups that exit at once are not a round: 8 appended at the tail
  of a 1D grid (256 → 264) made no difference; interleaved in the rows of a 2D grid they cost 34% where two
  workgroups fit a CU (256 → 264, K=7168) and made no difference with one workgroup a CU, on 128 → 136, on 512 → 528
  or at K=2048. Pad at the tail of a 1D grid, and time the grids
  around a full round on the binary you serve (`../pitfalls/measured_a_different_build.md`). `grid_pricing.md` §1 has
  the arithmetic.
- **"Fewer tiles than CUs" is necessary for starvation, not sufficient.** *(field, E154)* On the same kernel at m=16,
  K=7168, a 47.7 MB cold B (N=3328) on 208 workgroups of 16-column tiles beat 416 workgroups of 8-column tiles by 22%
  and 832 of 4-column tiles by 61%, though it read B at only ~3.6 TB/s; at N=1024 (14.7 MB) 64 workgroups took 38%
  longer than 256. More workgroups made by narrowing the tile paid only far below a round (64 of 256 here); between
  ~200 and 256 race them.
- **On a wide N, cover M with one M-block: `tile_m = align_up(M, 16)`.** Each M-block re-streams all of B. *(field,
  E155)* On a 4-wave skinny kernel at N=38720, K=6144 (476 MB, cold), one M-block beat two or three by 1.48× at m=24
  (115.4 against 170.9 µs), 1.76× at m=48, 1.42× at m=64 and 1.27× at m=96; at N=7168, K=4096, m=32 by 5.0%. At
  N=1024, K=7168, m=24, where the N-tiles alone fill one round, two 16-row M-blocks with 8-column tiles beat one
  32-row M-block with 4-column tiles by 26%, 256 workgroups both. The rule holds while N / tile_n fills several rounds
  of 256; at or below one round, race M-splits that keep the grid at one round. Make sure the tuner's `tile_m` filter
  can produce `align_up(M, 16)` for every M it covers.
- **On a narrow N, at a one-round grid, more small M-blocks with wider N tiles beat fewer tall M-blocks with
  4–8-column tiles.** *(field, E182)* On a 4-wave FlyDSL skinny kernel (waves split K inside the workgroup, B cold),
  256 workgroups in both arms: at N=1024, K=7168, m=16 two 8-row M-blocks of 8-column tiles took 5.92 µs against 7.20
  for one 16-row M-block of 4-column tiles (24%); at m=32 four 8-row M-blocks of 16-column tiles 7.16 against 7.62 for
  two 16-row M-blocks of 8-column tiles (5.0%, a small gain that can differ by GPU); at m=64 four 16-row M-blocks of 16-column tiles 8.73 against 10.15 for
  two 32-row M-blocks of 8-column tiles (18%). The same split won 13% at N=2048, K=7168, m=16 and made no difference
  at N=1024, K=2048, m=16. At N=512, K=4096 four M-blocks on 256 workgroups beat two on 128 by 34% at m=64 (4.99
  against 6.72 µs) and 19% at m=32 (4.05 against 4.97). Each arm changes the tile width with the M split, and a
  4-column tile leaves three quarters of a 16-wide MFMA idle, so the gain is the wider tile's as much as the split's.
  It reverses once the split pushes the grid past one round: at N=4096, K=7168, m=16 two 8-row M-blocks on 512
  workgroups took 19.82 µs against 13.39 for one 16-row M-block on 256. At m=8, 4-column tiles on 256 workgroups beat
  8-column tiles with a K-start rotation on 128 by 12% (6.03 against 6.64 µs). Count workgroups against 256 CUs first,
  then race the M splits that keep the grid at one round.
- **On short K, race two XCD-paired M-blocks against one: the sign flips with m and K.** *(field, E183)* On a FlyDSL
  band kernel at N=7168 (224 workgroups, B cold), the two M-halves of an N band on one XCD at doubled `tile_n` (64
  against 32 columns, same grid) won 4.7% at m=112 (6.25 against 6.49 µs) and 3.4% at m=128 at K=768, made no
  difference at m 80–96 at K=768 or at m=96 at K=1536, and lost 6.2% at m=64 and 5.0% at m=48. At
  K=768 keep one M-block at m=64; at m=48 and above m=96 the gaps are 3–5%, small enough to differ by GPU: time the
  pairing on your kernel at your m.
- **Odd tile widths can be the only way to reach a full round** (for N=6144 at small M, 256 workgroups need
  `tile_n` 48 with split-K 2, 96 with 4 or 192 with 8; aiter's catalog offers none of these widths), but they
  lost on other rows in deployment. Race them; do not adopt them by arithmetic.
- **Do not prune tile candidates with a traffic model at small M: count the grid first.** *(field, E156)* On a 4-wave
  skinny kernel (cold B) at N=256, K=6144, m=64, a 32×16 tile moving 18.9 MB on 32 workgroups was 1.95× slower than a
  16×4 tile moving 62.9 MB on 256 (64×16 on 16 workgroups: 3.34× slower than 16×8 on 128; at m=16, 16×16 on 16
  workgroups 1.44× slower than 16×4 on 64). Where the narrow tile's grid ran to several rounds the wider tile won:
  N=1024, K=7168, m=64, 128 against 1024 workgroups, 37% faster; N=3328, m=32, 208 against 832, 27% faster. Rank
  candidates by workgroups against 256 CUs, then time them; bytes moved separate only candidates whose grids are both
  near or above a round.

In FlyDSL: `../flydsl/gemm.md` § small_m §3.

## 4. Split-K

**When it pays:** whenever the unsplit grid cannot keep HBM busy, not only at one N-block. *(field, E157)* On aiter's
FlyDSL `gemm_a16w16` kernel at a 16×32 tile, split-K 12 at 1×32×6144 read 6.86 against 53.70 µs unsplit; split-K 2 won
1.51–1.83× at m=1 with 128–512 N-blocks (N 4096–16384) and 10–21% at K=512 on a 0.44-wave grid (N=3584, m 8 and 64).
It lost, by 19%, only at 2048 tiles (m=64, N=16384, K=2048: 8 rounds of 256 CUs), where a hand-written FlyDSL split-K
4 on launch-tagged slots still won by 3.6%, a small gain that can differ by GPU. That 16×32 tile unsplit cannot stream
a long K (64.7 µs at 4096×7168, m=1, against 13.7 µs for the reference kernel), so part of these wins is split-K
rescuing a narrow tile: compare both arms with your best kernel. What decides is how many rounds of 256 CUs the
unsplit tiles fill, and whether the unsplit kernel already streams B near a measured streaming rate (§1). *(field,
E173)* At N=896, K=7168 a FlyDSL kernel that keeps the whole K in each of 224 workgroups (4 waves splitting K, 16×4 to
32×32 tiles) took 17–21% longer than two split-K kernels at m 1–4 and 19–60% longer at m 8–256. **When it does not:**
anything chosen on an idle-device tuner (§1).

**The reduction is a fixed cost of 0.6–1.4 µs a call, 4–23% of it** *(field, E158)*, timed against a copy of aiter's
FlyDSL `gemm_a16w16` with its split-K protocol stubbed out: 1.34 µs (23% of a 5.88 µs call) at 2048×2048, M=1, split-K
8; 0.93 µs (12%) at split-K 4; 1.39 µs (23%) at m=16; 0.56–1.22 µs, 4–10% of the call, at long K or many tiles
(1×32×6144 split 12, N=16384 K=2048 split 2, N=2048 K=7168 split 4, m=64 split 4). Its share grows as the call gets
shorter: price it at your shape the same way.
- In aiter's FlyDSL `gemm_a16w16` (the protocol is in `gemm_a16w16_gfx950_utils.py`), split 0 writes zero or the
  bias into C and publishes a launch-tagged signal, the other splits spin on it, and every split adds its bf16
  partial with packed atomics. *(field, E158)* The spin is safe because split 0 is `block_idx.y` 0, dispatched before
  every split that waits for it.
- **Test a split-K hand-off on CU-limited streams.** *(field, E164)* On streams of 16, 64, 128 and 256 CUs, aiter's
  split-K 4 at m=512, N=6144, K=16384 (3072 workgroups), its split-K 8 at m 16 and 256, N=2048, K=7168, and two
  wait-free folds returned 0 wrong and 0 NaN of 60 calls a mask; the mask acted (2.49 ms on 16 CUs against 0.30 ms on
  256 at m=512). A wait on a split that is always dispatched earlier did not break. Make the stream with
  `hipExtStreamCreateWithCUMask` from the `libamdhip64` torch loaded, wrap it in `torch.cuda.ExternalStream`, and run
  without a kernel tracer: a rocprofiler queue intercept drops the CU mask.
- **Race the spacing of the tiles' arrival counters; on a reset-then-add counter 64 B apart was enough.**
  *(field, E159)* On a hand-written FlyDSL split-K kernel
  with one launch-tagged reset-then-add counter per tile and wave (N=896, K=7168), counters 8 B apart cost 1.70 µs
  (33%) at m=16, 1.57 µs (19%) at m=128 and 0.32 µs (2.7%, a small cost that can differ by GPU) at m=256; 64, 128 and
  256 B read the same, so two counters may share a 128 B line. This is one counter form at one N and K: on another
  reset-then-add fold (N=64, K=4096, m 2048–4096) 8 B apart cost 3% or nothing (`wait_free_fold.md` § Folding
  without a counter: launch-tagged slots, What it costs). A plain-add counter was not timed: race the spacing on it.
- **Zero counters in per-call scratch before launching the GEMM.** A kernel that is handed only its operands and
  its output keeps no state between calls. Not every delivered kernel does: the delivered bf16 GEMM for N=2048, K=4096
  allocates its split-K workspace and counters once per shape, and kernels ported from it failed the stress check (§ Unverified records,
  §4, E211): run `driver.py --stress` on a port before keeping it. Allocate counters with `torch.zeros` on the input device on every
  call; the partial planes may use `torch.empty` because each is written before it is read. The zeroing adds
  one kernel to each split-K call. A launch tag in the counter word, or beside each partial, replaces the zeroing
  (`wait_free_fold.md` § How to write it, § Folding without a counter: launch-tagged slots); several bf16 kernels
  do so and pass a stress test on CU-limited streams and beside a second launch, eager and graph. Make the tag wide: `llvm.amdgcn.dispatch.id` xor `llvm.amdgcn.queue.ptr` cut to 32 bits
  repeats (dispatch ids 1 and 2^32 + 1 on one queue), and on an add-only counter a stale word that reads as this
  launch's, already complete, leaves its tile unwritten. A dispatch-derived tag is unique only on one queue; add the
  queue-pointer bits whole, not truncated or XORed in. No test covers a leftover scratch word equal to this launch's tag (`wait_free_fold.md` § Cost and risk).
- **One-launch split-K against whole K per workgroup: count the whole-K kernel's workgroups against 256 CUs.** On
  hand-written FlyDSL kernels (split-K 4 on launch-tagged slots against 4 waves splitting K inside the workgroup):
  *(field, E160)* at N=2048, K=7168 whole K won at m=1 (6.90 against 7.79 µs) and m=8 (7.33 against 7.92), where it
  alone has 256 workgroups, and split-K won at m=16 (8.06 against 8.97). Where the whole-K kernel has 16–32 workgroups
  (N=128, K=6144) split-K won 1.77× at m=32 and 2.09× at m=64; at N=16384, K=2048 it won 1.31× at m=16 and by 3.6% at
  m=64, a small gain to time at your shape. Race the two at each N and m.
- **Where the fold runs: on hand-written FlyDSL split-K kernels at N=896, K=7168, a tile's splits on one XCD paid up
  to m=64 and cost at m=256.** *(field, E172)* Splits that publish launch-tagged bf16 partials to their XCD's L2,
  folded by the split that sees every partner's tag, beat the same tiles at device scope with the splits spread over
  the XCDs by 25% at m=16 (4.79 against 5.99 µs) and 20% at m=64 (7.01 against 8.43); against a second kernel whose
  every split reads its partners at device scope they won 4–11% at m 8–128. At m=256 an arrival counter with one
  folding split was 6.6% faster with its splits spread over the XCDs than on one (11.57 against 12.34 µs). The tuned
  tables do not carry over in N or K: at N=1792 (448 tiles of 64×32 at m=64) the device-scope kernel's 32×32 split-4
  tile beat the one-XCD kernel's 64×32 split 8 by 8.1% (11.86 against 12.84 µs); at K=14336 the one-XCD kernel still
  won by 6.4% at m=16 and 9.5% at m=64, and at m=256 the two made no difference *(field, E175)*. At your N and K retune the tile and the split depth before comparing folds.
- A per-split marginal cost does not show the reduction: price the whole kernel.

**Constraints and correctness**
- **aiter's FlyDSL split-K is not bitwise reproducible at split-K ≥ 3, or at split-K 2 with a bias**: partials are
  added into C in arrival order. *(field, E161)* On `gemm_a16w16` (B through LDS) at m 1–32, N 1024–2560, K
  1536–3072, 200 of 200 calls differed from the first at split-K 3, 4 and 8 with or without a bias, and 4–200 of 200
  at split-K 2 with a bias; split-K 1, and split-K 2 without a bias, repeated bitwise (0 of 200, also beside a
  concurrent 4096³ matmul). No call lost a whole partial. Where runs must match bitwise, use split-K 1, split-K 2
  without a bias, or a fixed-order reduction (`../flydsl/kernels/flydsl_kernel_library.md` § Split-K).
- **Gate every split-K row on accuracy: bf16 partials failed aiter's tuner gate from split-K 4.** *(field, E162)*
  With bf16 partials added into a bf16 C, the share of outputs outside `isclose(rtol=atol=1e-2)` (the gate: 0.02)
  was 0.11–0.19 at split-K 4, 0.16–0.28 at 8 and 0.23–0.31 at 16 (m 1–64, N 32–2048, K 6144–7168); fp32 partials
  and split-K 1 read 0. The share grows with the outputs' magnitude against the gate's atol, so a row that passed at
  one shape or input scale can fail at another.
- **Race the partial format: fp32, fp32 rounded to its top 24 bits (four packed in three dwords, 25% fewer plane
  bytes), or bf16 folded in fp32.** *(field, E176)* On a hand-written FlyDSL arrival-counter split-K kernel at N=896,
  K=7168 (the splits of a tile on different XCDs), 24-bit partials beat fp32 ones by 3.6% at m=128 (8.76 against 9.08
  µs, split-K 8), made no difference at m=64 and at m=256 (split-K 4) and lost 2.1% at m=16 (5.22 against 5.14): gaps
  this small can differ by GPU. bf16 partials, folded in fp32 in split order, were faster than 24-bit ones by 6.6% at
  m=128 (8.20 µs) and by 2.1–2.3% at m=16 and 256 (5.11 and 11.69 µs; small gains), and no different at m=64, with the same output
  SNR as fp32 partials (47–50 dB). bf16 partials added into a bf16 C with atomics are not this: they fail the accuracy
  gate (previous bullet).
- **Race the partials' scope together with where a tile's splits run: neither decides alone.** With every split
  of a tile on a different XCD the stores and loads need agent scope (`sc1`), and `sc0 sc1` cost nothing against
  it; with a tile's splits on one XCD they can stay XCD-local, the arm the first bullet of § Where the fold runs
  measured ahead by up to 25% at m ≤ 64. Time the pair (placement, scope) at each m, not the scope on one
  placement. On gfx950 `sc0 sc1` is
  system scope, but it does not bypass the MALL: the ISA lists the last-level cache as Hit LRU for system and device
  scope alike (`../hardware/gfx950/cdna4/ch09_vector_memory_operations.md` Table 49). *(field, E177)* On the kernel
  of the previous bullet, every split of a tile on a different XCD, the plane stores and loads at `sc1` against
  `sc0 sc1` made no difference at m=16, 64, 128 and 256 (5.216 against 5.217 µs at m=16, 11.968 against 11.968 at
  m=256), and the outputs at `sc1` were correct (47–50 dB SNR). XCD-local scope is correct only while every split of
  a tile runs on one XCD (workgroup ids `t + s·grid_x` with `grid_x % 8 == 0`), which rests on the dispatcher's
  round-robin, not on the kernel: pad the grid so that it holds, and check the output on a stream limited to a few
  CUs. This bullet's test case times the scopes on the spread placement only.
- **Order the hand-off with the scoped stores and `s_waitcnt vmcnt(0)` before the counter atomic, not with fences.**
  *(field, E163)* On a hand-written FlyDSL arrival-counter fold (N=896, K=7168, partials stored at `sc0 sc1`), an
  agent-scope release fence before the counter add (`buffer_wbl2 sc1`) made the call 1.60× slower at m=16 (5.11 →
  8.21 µs) and 2.07–2.69× at m 64–256; with an acquire after it (`buffer_inv sc1`) 2.13–4.34×. The outputs were
  correct either way: the fences bought nothing.
- If you pad a grid (for XCD alignment or a full round), padding blocks must not write C or any counter or slot that
  a real tile reads: exit before them, or give them slots of their own past the real ones.

In FlyDSL: `../flydsl/gemm.md` § small_m §4.

## 5. Tile, warps and pipeline

- **Above 2–3× the m=1 time the limit is the per-tile work, not B's bytes or the fold.** *(field, E174)* At N=896,
  K=7168 (B cold) the fastest split-K kernel took 7.03 µs at m=64 and 11.53 µs at m=256 against 4.30 µs at m=1, and
  its table was locally optimal: every one-knob change cost 24–50% (m=64: split 4 instead of 8 +29%, a 64×64 tile
  +27%; m=256: split 8 instead of 4 +24%, a 64×32 tile +50%, 128×64 +44%). No K split across workgroups (4 waves
  splitting K over 224 workgroups) cost 39% at m=64 and 42% at m=256 *(field, E173)*. Whether the per-tile cost is
  MFMA issue or A traffic was not separated. Measure how the time grows from m=1 to your m before tuning against the
  byte bound.

- **Race a narrow output tile whose workgroup reduces the whole K (split over its waves, split-K 1) against wider
  tiles and cross-block split-K**; it needs a predicated C-store tail. Which side won depended on the comparator and
  on m:
  - Against `torch.matmul`: *(field, E184)* six hand-written FlyDSL kernels of this kind, each tuned for one shape (N
    512–28672, K 512–7168, B cold), beat it at every place timed: 1.56–1.95× at m=8 (4.41 against 7.87 µs at (8, 512,
    4096); 9.50 against 18.10 at (8, 6144, 4096)) and 1.17–1.56× at m 64–128 (18.33 against 21.94 µs at (128, 6144,
    4096); 7.57 against 9.57 at (64, 28672, 512)). Where it stops winning is in the next two items. The same loop at m
    256–4096: `mainloop.md` §11.
  - Against cross-workgroup split-K at long K it lost: *(field, E185)* at N=7168, K=35840, split-K 8 on 32×256×64
    tiles, each split folding in the same launch after polling its peers' flags (a wait §4 rules out), took 79.65 µs
    at m=8 and 81.31 at m=24, against 90.39 and 189.90 for a 16×16 tile whose 4 waves split the whole K (448
    workgroups) and 93.60 and 101.48 for aiter's 32×32×256 tile with the whole K in each of 224 workgroups. On aiter's
    HGEMM at N=6144, m=8 (192 workgroups at `tile_n` 64), `tile_n` 32 and 16 at split-K 1 took 4.5–8.1% longer than
    `tile_n` 64 at split-K 2: 13.92 and 14.21 against 13.10 µs at K=4096, 56.20 and 55.54 against 52.24 at K=16384. At
    K 4096–35840 and m ≤ 24, time a split-K arm before settling on a whole-K tile.
  - *(field, E186)* At N=6144, K=6144 (B cold) a one-launch strip (8 waves splitting K) won at m=32 by 3.7% over
    aiter's split-K 4 (16.54 against 17.04 µs) and 4.7% over `torch.matmul` (17.35), small gains that can differ by
    GPU. From m=64 split-K 4 across workgroups with a fold launch won: 19.56 against 21.64 µs for the strip at m=64
    and 24.87 against 37.92 at m=128, and the strip lost to `torch.matmul` too, by 2.8% at m=64 (20.98 µs, a small
    gap) and 29% at m=128 (30.30). At this shape the crossover from the whole-K strip to split-K lies between m=32 and
    m=64.
- **On aiter's HGEMM, split N across a workgroup's waves rather than K: the time was the same and its K-waves cost
  accuracy.** This was measured with two waves on that kernel only. It does not close a kernel whose waves split
  the whole K: that structure is raced in the bullet above and in the second bullet below, and won at some shapes.
  Splitting K
  needs an LDS reduction, splitting N does not; aiter's HGEMM sums its K-wave partials through LDS in the output
  dtype (bf16), and its builder allows at most `block_k / 32` K-waves (32 is the K of the bf16 MFMA atom).
  *(field, E178)* On aiter's HGEMM with only the layout of two waves changed, along N against along K, the time made
  no difference at any of four places (m=8 N=16384 K=2048; m=8 N=6144 K=16384 split-K 4; m=1 N=2048 K=7168 split-K
  4; m=64 N=4096 K=7168). At split-K 1 the K layout dropped output SNR from 95.3 to 50.9 dB (m=8, N=16384, K=2048,
  16×64×128 tile) and from 84.2 to 50.9 dB (m=64, N=4096, K=7168, 64×64×128); with split-K 4, which rounds partials
  anyway, the two layouts read 49.0 against 48.0 dB (m=8) and 45.9 against 45.7 dB (m=1).
- **Race the number of N-waves, odd counts included.** *(field, E179)* On aiter's HGEMM with 48×96×64 tiles and 4
  stages, 3 N-waves (192 threads) beat 2 by 3.1% (m=16) and 3.5% (m=112) at N=6144, K=7168 and by 2.5% at N=2304,
  K=1536, m=96, and made no difference at m 80–96 on N=6144 or at N=1536, K=7168, m=96. 2 waves never won. On 96×96×64
  tiles, 6 waves (2 × 3) against 4 (2 × 2) made no difference at K=7168 (m=96, N 1536 and 6144: 112 K steps of 64) and
  won by 2.7% at N=2304, K=1536 (24 K steps; 13.91 against 14.30 µs). Every gain here is 2.5–3.5%, small enough to
  differ by GPU: time the wave count at your own shape before relying on it.
- **At small m, race the number of waves that split K inside a workgroup, down to 2, holding the bytes in flight per
  CU.** *(field, E187)* On hand-written FlyDSL kernels with only the wave count changed, 4 waves beat 8 or tied it at
  every place where both were timed: by 3.5% at N=4096, K=2048, m=8 (4.58 against 4.73 µs) and at m=16 (small gains),
  by 11% at N=2048, K=2048, m=8 (4.55 against 5.05) and 13% at N=6144, K=1536, m=8, and tied it at N=1024, K=7168, m=8
  (5.61 µs both); 2 waves beat 8 by 14% at N=512, K=4096, m=32 (4.58 against 5.18) and 26% at m=64 (5.74 against
  7.24), and 8 waves splitting K 2 ways tied 4 not splitting at N=4096, K=2048, m=64. Below 4 it depends on how many
  loads each wave keeps in flight: with the ring slots per wave fixed, 2 waves beat 4 by 5.8% at N=512, K=4096, m=64
  and 3.9% at N=6144, K=1536, m=8 (a small gain), made no difference at N 2048–4096, K=2048, m 8–16 and at N=512,
  m=32, and lost 31% at N=1024, K=7168, m=8 (7.49 against 5.61 µs) and 8.6% at m=128; 1 wave lost 18% at N=512, m=32
  (5.37 against 4.58). *(field, E188)* At N=6144, K=1536, m 1–16 (32×128 tile), 2 waves with no K split against 4
  splitting K 2 ways made no difference, with A or B issued first in the 4-wave arm. When you cut waves, raise the
  slots per wave so the bytes in flight per CU stay the same, and time both. Sweep the depth at each wave count and
  judge a count at its best depth: one depth for every count compares different amounts in flight.
- **For a row-major (N, K) B at small m, race `block_k` together with the stage count; a longer K segment is not
  better by itself.** *(field, E180)* On aiter's split-K HGEMM (B through LDS, B cold) at m=8 with 2 stages, `block_k`
  128 took 8.2% longer than 256 at N=4096, K=7168 (16×64 tiles, split-K 4, 256 workgroups), 28.4% at N=2048, K=16384
  (128 workgroups), 26.2% at N=6144, K=16384 (16×32 tiles, 768 workgroups) and 5.0% at N=16384, K=2048 (split-K 1, 256
  workgroups); 64 took 28–112% longer. 512 lost to 256 at every place: by 13.7–16.2% where its grid of 128 or 256
  workgroups stayed resident at one a CU, by 16.1% at 768 workgroups and by 71.7% at m=64, N=4096, K=7168 (1024
  workgroups). At that m=64 place 256 took 12.8% longer than 128 (25.58 against 22.65 µs). With the stages raced the
  gap closes: 128 × 4 stages against 256 × 3 made no difference at N=2048, K=16384 and won by 3.2% at N=4096, K=7168
  (12.55 against 12.94 µs), a small gain; 256 × 4 and 128 × 6 made no difference at N=16384, K=2048. The winner moves
  with m (workgroups against 256 CUs) and with the stage depth the LDS budget leaves: measure at your m.
- **Count LDS per workgroup against the grid before adding a stage.** *(field, E181)* On aiter's split-K HGEMM at
  m=8, N=6144, K=16384 (16×32×256 tiles, split-K 4, 768 workgroups, B cold), 2 stages (48 KiB of LDS, three
  workgroups a CU: the whole grid resident) read 39.60 µs, 3 stages (72 KiB, two a CU) 43.64 µs and 4 stages 42.49
  µs. At m=64, N=4096, K=7168 (16×64×128, split-K 4, 1024 workgroups) the third stage took the grid from four
  workgroups a CU, all resident, to two, and cost 12% (25.36 against 22.66 µs).
- **Stages of a ring the waves share: count LDS per workgroup (stages × (block_m + block_n) × block_k × 2 B for bf16)
  against the grid first; then a third stage pays on long K loops.** Every step that left fewer workgroups resident
  than the grid cost 10–23% (previous bullet, and: *(field, E190)* 4 → 5 stages on aiter's split-K HGEMM, 2 → 1
  workgroup a CU, cost 17% at N=6144, K=16384, m=8 with 16×64×128 tiles on 384 workgroups (48.50 → 56.96 µs) and 23%
  at N=4096, K=7168, m=64 on 1024 (24.89 → 30.68)). Where every depth kept the grid resident, 2 → 3 stages paid 25% at
  N=2048, K=16384, m=8 (16×64×256, 128 workgroups, 16 K steps of 256 a split: 21.57 → 17.21 µs) and 9.4% at N=16384,
  K=2048, m=8 (256 workgroups, 16 K steps of 128: 16.44 → 15.01), and lost 2.5% at N=6144, K=16384, m=8 with 16×64×128
  tiles (384 workgroups, 4 → 2 a CU: 47.21 → 49.18), a small loss. Further stages made no difference where the grid
  stayed resident; where it already was not (768 workgroups of 16×32×256), a fourth stage gained 3.6% over the third,
  also small. *(field, E191)* Private rings per wave (4 K-splitting waves with a ring each, N=1024, K=7168, B cold):
  at m=8 (16×4 tiles, 256 workgroups) 2 → 4 → 6 slots took 9.47 → 6.34 → 5.53 µs and 10 slots no less (5.53); at m=64
  and m=128 (16×16 tiles) 2 to 6 slots made no difference and 10 slots cost 3.0% at m=64, a small loss. Sweep stages
  together with the tile, and judge a tile at its best depth, not at 2 stages.
- **For a B in its (N, K) layout, race the LDS path against loading straight to VGPRs.** At m ≤ 128 every bypass
  tried lost at N 2048–6144 with K ≥ 1536. Register paths won only in narrower cases: a GEMV at N=1024, K=7168 at
  m ≤ 2 (it lost from m=4), and B in VGPRs at N=28672, K=512, m=32 (at m=64 B through LDS with A in VGPRs won); the
  final register kernels at N 64–512 had no LDS arm timed.
  - VGPRs: the register winners issued their loads up front, before the first use: the GEMV at N=1024 held the whole
    K of A and B, the band kernel at N=28672 held B's whole K with A in LDS. The final kernels at N=64 and 128
    (K 4096–7168, m ≤ 128) and at N=512, m ≤ 32, load A and B so (N=512 at m=64 runs its loads 10 of its 16 K windows
    ahead of the MFMAs; N=128 at m=64–128 splits K over four workgroups), with no same-kernel LDS arm timed.
    *(field, E123)* At N=1024, K=7168 a GEMV with one output column per wave doing so beat a per-wave LDS ring at m=1
    (4.48 against 5.02 µs) and m=2 (4.89 against 5.13), and lost from m=4 (7.32 against 5.13).
    *(field, E208)* At N 896–1024, K=7168 the same GEMV beat the per-wave LDS ring by 10–11% at m=1 and made no
    difference at m=2; a 4-wave kernel with an LDS ring and no K split (4×4×128 tile) tied the GEMV at m=1 and beat it
    by 13–15% at m=2 (4.24 against 5.03 µs at N=1024).
    *(field, E124)* At K=512 (N=28672) a band kernel holding each wave's B columns over the whole K in VGPRs, with A
    in LDS, paid +7.3% at m=32 and +10.8% at m=64 over the kernels before it; at m=64 the reverse layout, A rows in
    VGPRs and B through LDS, then beat it (7.29–7.42 against 7.83–7.94 µs), and at m=32 lost to it (7.07–7.08 against 6.41–6.45).
  - FlyDSL's fp8 and MXFP4 preshuffle GEMMs load a preshuffled B straight to VGPRs (`datapath.md` §7); aiter's
    bf16 `gemm_a16w16` with `bpreshuffle=True` does not: it DMAs the shuffled tiles into LDS like its plain path. In
    one 8-wave MXFP4 GEMM (M = N = 4096, K = 8192, not small M) where several waves read the same B, B straight to
    VGPRs reached 77.8% of the throughput of B through LDS (`datapath.md` E22; whether its B was preshuffled is not
    recorded). No small-M measurement exists: race it.
- **A compute-deletion probe is a diagnostic, not a bound on compute's share:** it changes the schedule, and unless
  the loads stay live it deletes memory work too (§8). *(field, E189)* On a hand-written FlyDSL kernel at N=6144,
  K=1536 (B cold), deleting the loop's LDS reads and MFMAs while keeping every DMA made no difference at m=1 and
  removed 2.4% of the time at m=8, 2.1% at m=32, 3.5% at m=64 and 7.1% at m=128 (8.15 → 7.58 µs): at small m that
  kernel is bound by the B stream, and compute's visible share grows with m. Record what the probe kept live.

## 6. Memory-side knobs

- **Race a memory-side knob on the same tensors in both arms.** *(field, E207)* Two allocations of the same inputs in
  one process read up to 6.6% apart (a strip kernel at N=6144, K=6144, m 1 and 4: 13.74 against 12.88 µs at m=1, the
  same sign in every run) and 3.4–3.7% apart in other pairs at N=6144, K 6144–16384 (E203), while the same
  tensors read within 0.2%; at three places at N 3584–7168, K 1792–7168 two allocations read within 1.4% (E192,
  E200, E206). Arms timed on different allocations (separate processes or scripts) cannot resolve a 3–7%
  effect, the size of most knobs below.
- **Race B's cache bits per kernel and per m, with B exactly as cold or as reused as deployment serves it: the ruler
  flips the answer.** *(field, E192)* On two LDS-DMA kernels `nt` on B was best or tied with B flushed before every
  call (N=3584, K=7168, m=56: 13.25 against 13.79 µs for `sc0`, 2.8%, a small gain; N=6144, K=1536, m=64: no
  difference) and cost 6.4% and 17% with the same B re-read 20 times back to back (12.36 against 11.60 µs; 5.65
  against 4.84).
  - Long K per workgroup, B cold: *(field, E193)* on hand-written FlyDSL strip kernels with an LDS-DMA ring (one strip
    a CU), dropping `nt` from `sc0 nt` cost 9.3% at N=6144, K=6144, m=1 (14.14 against 12.88 µs) and 4.7% at m=32 and
    made no difference at m=128; it cost 6.4% at N=6144, K=4096, m=1 (no difference at m=128). On band kernels at K
    1536–2048 dropping every bit cost 2.3% at N=6144, K=1536, m=1 and made no difference at N=4096, K=2048, m=1 or at
    m 64–128. On a column-strip kernel at N=28672, K=512 (B streamed once into an LDS ring by `buffer_load_dwordx4 …
    offen nt lds`) it cost 4.9% at m=1 (6.51 against 6.21 µs) and 3.6% at m=16. Gaps of 2–5% here can differ by GPU:
    time the bit at your shape.
  - Short K: *(field, E195)* on a read-once 80 MB B at N=163840, K=256 (waves split K inside the workgroup), `nt` cost
    16% at m=1 (16.04 against 13.75 µs) and 17% at m=8 (17.32 against 14.86), and `sc0` made no difference against no
    bits. "Read once" does not decide the bit.
  - The K block moved the size, not the sign: *(field, E196)* on one GPU, on the N=6144, K=6144 strip kernel (B 72 MiB, cold) at
    m=4 and 8, `nt` was 9.2–9.6% faster at a K block of 256, 9.4–11.0% at 512 and 5.5–6.3% at 1024 (2 stages).
  - `nt` on A and B together: *(field, E194)* on every A and B fill of an 8 MB B (N=2048, K=2048, B cold) it cost 15%
    at m=16 (5.07 against 4.40 µs), 58% at m=64 (7.46 against 4.80) and 70% at m=128 (9.35 against 5.68), and made no
    difference at m=1: the cost grows with the rows that re-read the fills.
  - A wants to stay cached: *(field, E197)* on one GPU, on the strip kernel at N=6144, K=4096 (B cold), `nt` on A cost 4.2% at
    m=32 (11.79 against 11.40 µs), a small cost; at m=1, where A is 8 KB, and at m=128 the two arms were within the
    run-to-run spread.
  - C store: *(field, E198)* on one GPU, on a band kernel at N=7168, K=1792 with the cache flushed before every call (C not
    resident), `nt` on the C store made no difference at m=8 and 32 and cost 3.8% at m=98 (9.89 against 9.66 µs), a
    small cost. Default to no bits on C, and race them with C as resident as in deployment.

  **Not in the current kernels.**
- **The order of A's and B's DMA within a stage made no difference on the one kernel timed.** *(field, E200)* On an
  `nt`-B LDS-DMA kernel at
  N=3584, K=7168 (B cold), issuing each stage's B DMA before its A DMA moved the time by under 0.5% at m 7–98. On
  that kernel spend the race elsewhere. It was not timed on another ring, at another N or K, or with B reused:
  race the order there.
- **Race three K-start forms, none, per block and grouped, per m bucket with B as cold as deployment, and the spacing
  of the starts.** With all blocks starting at k-tile 0, concurrent reads hit the same low address bits. Per block:
  `k_start = (block · R) mod k_iters`. Grouped: one start per group of G blocks, `k_start = ((index >> log2 G) · R)
  mod k_iters`. Each form won somewhere on hand-written FlyDSL kernels: grouped on one-strip-a-CU kernels at N=6144, K
  4096–6144, m 1–32; per block on a per-wave K-line ring at N=1024, K=7168, m 16–64 and on a split-K 8 kernel at
  N=6144, K=16384; at m 4–8 on that ring no start did as well. Which wins is a property of the kernel and of m: race
  all three.
  - Grouped: *(field, E201)* at N=6144, K=6144 one start per run of 8 blocks (`(bid >> 3) mod k_loops`) beat none by
    15% at m=1 and 4 (12.89 against 14.86 µs at m=1) and 9.5% at m=32, made no difference at m=128, and beat per block
    by 5.6% at m=1, 4.3% at m=4 and 2.9% at m=32 (small gains). At N=6144, K=4096 (strips numbered XCD-major, groups
    of 32–64 strips) it beat none by 5.1% at m=1 and made no difference at m=128, and beat per block by 8.2% at m=1
    and 6.4% at m=16; at m=8 against none the two arms were within the run-to-run spread.
  - Spacing: *(field, E204)* at N=6144, K=4096 with groups of 32, R=4 (8 starts evenly spaced over 32 K blocks) beat
    R=1 (adjacent starts) by 5.0% at m=1 (8.75 against 9.30 µs) and 4.1% at m=4 (a small gain); at m=8, groups of 64
    with R=7 against R=1 made no difference.
  - Per block: *(field, E202)* on the N=1024, K=7168 ring (28 K-lines per wave, R=1) it beat none by 7.7% at m=16
    (5.94 against 6.36 µs), 9.8% at m=32 and 14% at m=64 (8.50 against 9.72), and made no difference at m 4–8.
    *(field, E203)* At N=6144, K=16384 (split-K 8) it beat none by 18% at m=1 (30.98 against 36.35 µs), 20% at m=16,
    31% at m=64 and 42% at m=128 (R=3: 48.11 against 71.74).
  - Count the distinct starts a form produces: *(field, E202)* on the N=1024 ring a grouped form with 4 starts (`((pid
    >> 3) · 7) mod 28`) was 9.7% slower than per block at m=16 (6.50 against 5.92 µs), as slow as no start. Keep R
    coprime with the loop count, and do not let the groups collapse the starts.
  - Other keys: *(field, E165)* where several M-blocks share an N tile (N=512, K=4096, B cold), starting the odd
    M-blocks half-way through their K windows took 4.92 against 5.04 µs at m=64 (four M-blocks, 2.5%, a small gain)
    and made no difference at m=16 (two M-blocks).
  - **Where every block of an XCD re-reads A, race a per-block K start against one start per XCD.** *(field, E166)* On
    a FlyDSL kernel at N=6144, K=16384 (B cold), at m=128 (A 4 MiB; 128×192 tiles, split-K 8) per-block starts `(bid ·
    3) mod loops` took 47.96 µs against 55.13 for `(bid · 16) mod loops`, one start per XCD: per block 13% faster. At
    m=64 per-block R=1 beat R=16 by 3.8% (37.16 against 38.69 µs), a small gain. Which wins depends on how the splits
    of a tile map to the XCDs.
  - It interacts with the XCD placement below; re-sweep both after any tile change.
  - **Not in the current kernels.**
- **When the grid leaves CUs idle, workgroups that load later K-tiles of B into L2 (cached, not `nt`) paid at larger m
  and cost heavily at small m.** *(field, E199)* On one GPU, on a band kernel at N=7168, K=1792 (B cold, the grid leaving 32 CUs
  idle), they paid 8.8% at m=64 (7.91 against 8.47 µs) and 6.3% at m=98, and 32 of them starting at K-tile 7 of 14
  cost 69% at m=14 (9.88 against 5.85 µs). Race the first prefetched tile per m with B as cold as deployment. The
  small-m loss is one start tile (7 of 14) on one kernel with B cold; other start tiles and a reused B were not
  timed: race them at small m before leaving the workgroups off.
- **XCD placement at small grids.**
  - Workgroups whose indices differ by a multiple of 8 run on the same XCD, so with plain N-fastest order each XCD gets N-tiles 8 apart; which XCD gets workgroup 0 depends on the hardware queue the launch lands on (`schedule_and_locality.md` §2): never key work to an absolute XCD number.
  - A remap that gives each XCD runs of adjacent N tiles gained under 3% where it gained at all: race it per kernel
    and m, together with the K start. *(field, E205)* On a read-once B with no reuse between tiles (N=163840, K=256,
    80 MB, cold), runs of 8 adjacent column tiles per XCD beat plain order (tiles 8 apart per XCD) by 2.7% at m=1
    (13.73 against 14.08 µs) and made no difference at m=8 and 14, and beat runs of 80 by 2.6% at m=8 (no difference
    at m=1); gains this small can differ by GPU.
  - *(field, E167)* On a strip kernel at N=6144, K=4096 (B cold), numbering the strips XCD-major with the K-start
    groups on that index beat dispatch order by 2.2% at m=1 (8.77 against 8.91 µs), a small gain, and made no
    difference at m=8: race the order together with the K start, per m.
  - **Not in the generic kernel.**
- **Preload the leading kernel arguments into SGPRs** (`amdgpu-kernarg-preload-count`); the dumped ISA then shows
  `.amdhsa_user_sgpr_kernarg_preload_length` > 0.
  - Preload is sequential and stops at the first aggregate (struct) argument: put the pointers and scalars first,
    and read `.amdhsa_user_sgpr_kernarg_preload_length` (in SGPRs) to see how far it got.
  - Preloading removes the `s_load` → `lgkmcnt(0)` round trip in front of the first B load.
  - `s_load`s + `s_branch` still open the ISA: a compatibility block; the body after its `.p2align 8` label reads
    the preloaded SGPRs. It does not mean the preload failed.
  - *(field, E206)* On four hand-written FlyDSL small-m kernels (B cold, 4.5–18 µs a call) it paid 2.2–6.1% at 8 of 11
    places: N=7168, K=1792 4.5% at m=7 (5.70 against 6.01 µs), 4.2% at m=35 and 2.6% at m=98; N=1024, K=7168 (A's
    pointer only) 3.1% at m=16 and 2.2% at m=64; N=6144, K=4096 (3 pointers) 3.0% at m=1; N=2048, K=2048 6.1% at m=64
    and 5.2% at m=128. It made no difference at N=6144, K=4096, m=128 and at N=2048, K=2048, m 4–16. Most of these
    gains are 2–5%, small enough to differ by GPU: time it per kernel and per m bucket.
  - **Not in aiter's bf16 GEMM kernels.**

In FlyDSL: `../flydsl/gemm.md` § small_m §6.

## 7. aiter's tuned table at small M

The lookup (`get_GEMM_A16W16_config`, `aiter/tuned_gemm.py:130`) matches `gfx`, `cu_num`, N, K, bias, dtypes,
`scaleAB` and `bpreshuffle` exactly and tries M three times: as is, then `getPaddedM` at granularity 0, then at
granularity 1 (`csrc/py_itfs_cu/gemm_common.cu:13-40`):

| M | granularity 0 | granularity 1 |
|---|---|---|
| 1–15 | next power of two | next power of two |
| 16–256 | multiple of 16 | next power of two |
| 257–1024 | multiple of 32 | next power of two |
| 1025–4096 | multiple of 64 | next power of two |
| > 4096 | multiple of 128 | next power of two; 8192 when M > 8192 and N > 4096 |

What it means at small M:
- **A row serves every M that pads to it.** *(field, E168)* On aiter 0.1.30 a table holding only an M=96 row served
  M 81–96, one holding only an M=128 row M 65–128, and one holding only an M=16 row M 9–16, not 1–16: M=3 tries 3, 4,
  4, and M=72 tries 72, 80, 128. Read `getPaddedM` in `csrc/py_itfs_cu/gemm_common.cu` of your aiter: the rule below
  16 changed between versions.
- **Judge a row against what its M gets without it.** *(field, E168)* aiter's shipped FlyDSL M=96 row, run at M=84,
  beat the no-row torch fallback by 16% at N × K 6144 × 4096, 33% at 1024 × 7168, 42% at 4096 × 1024 and 47% at 256 ×
  6144 (at M=96 itself by 22–80%). Against the shipped exact M=84 row it lost 5.5% at 6144 × 4096, won 4.2% at 256 ×
  6144 (that exact row is slower than the pad it shadows; a small gap) and made no difference at 4096 × 1024. Time a
  row at every M that reaches it against the next padded row or the default backend before adding it.
- **Merging model tables keeps the row with the lowest `us`** across files written by different rulers, rewrites
  the source CSVs and raises. Edit the owning file in place.
- **Tuning is compile-bound.** Compile candidates in parallel on the CPU, then time them.
- **A process does not see a table edit after its first lookup.** The bf16 lookup caches the parsed CSV
  (`get_GEMM_A16W16_config_`) and every answer (`get_GEMM_A16W16_config`), both `lru_cache`. *(field, E169)* With
  `AITER_CONFIG_GEMM_BF16` naming the edited file, clearing either cache alone did not show the edit; clearing both
  did, and so did a new process. Without that variable the lookup reads a merged copy under `/tmp/aiter_configs/`
  built from `configs/` and `configs/model_configs/` (`AITER_CONFIGS.get_config_file`, `aiter/jit/core.py`): edit
  the source CSV and start a new process. A captured graph replays the kernels it captured: capture after the table
  is final.

In FlyDSL: `../flydsl/gemm.md` § small_m §7.

## 8. Correctness traps specific to small M

- **N tail:** size the launch with `ceil(N / tile_n)` and predicate the stores per element, or per vector with
  every vector wholly in or out of N. *(field, E170)* On a Triton GEMM with 32-column tiles (K=2048, m 1–16), an
  `N // tile_n` grid left the last N % tile_n columns unwritten (N 6136 and 2056: SNR 24.6–24.9 dB at m=1, garbage
  at m=16), while a ceil grid with an element mask was exact everywhere and within 0.6% of the unmasked kernel at
  N=6144. 16 B bf16 vector stores need `n % 8 == 0`: at N 6140 and 6142 a vector stored only when wholly inside N
  dropped the tail (SNR 3.0–4.7 dB), and one stored when its first column is inside N wrote into the next row's first
  columns (SNR 31.8–36.9 dB at m 4–16) and past the end of the buffer at the last row, which the accuracy check at
  m=1 does not see (55.6 dB).
- **Wave-predicated loads change the graded `vmcnt`:** recompute the wait from the minimum per-wave issue count.
- **An LDS-size estimator that misses a field** (a 4-byte split-K flag) lets an over-limit configuration compile
  and fail at launch with `hipErrorIllegalState`.
- **An empty error string is not a measurement:** some configurations fail to compile with an empty exception;
  record them as failures, not as slow.
- **Subtractive probes must keep the accumulators live** (store them, or fold them into a checksum the host reads):
  with a dead accumulator the compiler removes the MFMAs and every load that feeds them, and the probe reads the
  empty-kernel floor. *(field, E171)* On a Triton small-M GEMM with its A loads dropped, the dead-accumulator probe
  read 4.41–4.55 µs at every shape, crediting A with 69% of a 14.72 µs call at (1, 6144, 7168) where the live probe
  showed 2.1%; at (1, 1024, 1024) the full call (4.30 µs) already sits at that floor and a probe prices nothing. In
  hand-scheduled code (explicit `s_waitcnt`) also re-derive the pipeline waits after removing loads (`attribution.md`
  §2); that half was not measured.
- **A variant knob that the kernel body reads must still be set at the launcher's first call**: FlyDSL 0.5.0 traces
  a `flyc.compile`d launcher at its first call, not at `compile()`, so a module global restored right after
  `compile()` silently builds the default kernel. Confirm a variant by dumping its ISA (`FLYDSL_DEBUG_DUMP_ASM=1`,
  `FLYDSL_DUMP_DIR`, an empty `FLYDSL_RUNTIME_CACHE_DIR`).

## Related
`grid_pricing.md` · `epilogue.md` §5 (store cache policy) · `autotune.md` ·
`measurement.md` · `../flydsl/kernels/flydsl_kernel_library.md` ·
`../flydsl/kernels/flydsl_knob_space.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §1: **A cold micro-benchmark shortlists; the step decides.** *(field, E11, E12, E13)* Kernel time converted to step
  time about 1:1 (ratio 1.04), but 1.2% of the step score landed in other kernels, and a +10% uniformly-weighted gain
  was −1% when weighted by call counts.
- §1: **A single-shape tuner on an idle GPU overvalues split-K when the step's concurrent work holds the CUs it
  borrows** (`../patterns/low_cu_utilization.md` § Rule out first). *(field, E14)* Fifty tuned rows whose split-K only
  paid on an idle device made the step 18% slower (5742 vs 4853 µs). Deeper split-K buys parallelism from CUs that
  are idle only in the micro-benchmark.
- §3: **Start from aiter's skinny kernel, then retune its grid.** *(field, E210)* At N=2560, K=5120, m 1–8, two
  forge runs without this book each ported `gemm_a16w16_skinny_gfx950.py` in their first round (1.46–1.54× the
  hipBLASLt baseline at m ≤ 4 as delivered, 160 workgroups), then cut its column slab to 10 for 256 workgroups:
  5.58–5.81 µs at m 1–4. Two runs with this book ported this book's delivered small-m kernels and kept them: 6.29 and
  6.70 µs at m=1, 6.40 and 7.31 at m=4; the run that kept 160 workgroups at m ≤ 4 was the slower. The book's floor
  for that shape then read 6.46 µs, and both runs with the book stopped working on m ≤ 8 as at the floor.
- §4: **A split-K kernel whose counters live across calls fails beside a second call.** *(field, E211)* Three kernels
  a forge run kept at N=2560, K=5120, each with the split-K of the delivered bf16 GEMM for N=2048, K=4096 (an FP32 workspace
  and per-tile arrival counters allocated once per shape, the counters reset by the reducing workgroup), gave a
  different output at m 32–256 when a second call of the same kernel ran on another stream; a run whose kernels
  allocated scratch in the call passed.
- §3: **A width that is no multiple of the MFMA N still builds:** compute at a wider multiple, load and store only
  the real columns (dead B rows offset past `num_records`, which reads zero). *(field, E29)* N/256 = 72 of 96: +0.5 to
  +7.1% at M ≥ 24, −1% at M ≤ 16; the readings at M ≤ 16, 24 and 40 sit inside that run's A/A spread.
- §4: **No result may depend on a split that is not running.** A split that polls a flag, a counter or a tagged
  partial until another split has written assumes that split is already running. On a stream limited to part of the
  CUs, or beside another process, it may not be, and a capped poll then has no correct value to write when it gives
  up, unless it hands its share to the split that arrives last, which has all the data (`../attention/split_kv.md`
  §2, Bounded wait). *(field, E106)* A split-K bf16 GEMM whose splits polled up to a cap and then wrote NaN returned
  NaN at m=256 and 512 on streams limited to part of the CUs (2.3–4.3 M NaN over the three tries of a case in the
  test on 64 and 128 CUs, up to 4.7 M in the run's summary) and took up to 140 ms per call on 16 CUs; its wait-free
  rewrite passed the same test. A designated last split, reducer workgroups appended after the producers, and every
  split summing a share of the tile all wait; each is correct without residency only with that hand-off, which has
  not been measured on a GEMM fold.
- §4: **Fold by arrival instead.** Each split stores its partial at agent scope or wider (`sc1` or `sc0 sc1`), waits
  `s_waitcnt vmcnt(0)`, then adds one to its tile's counter with a device-scope atomic that returns the old value.
  The split that sees `s − 1` earlier arrivals reads every partial, its own through the same packing, and adds them
  in split order, so the result is bitwise the same whichever split folds; the others exit. *(field, E33)* Against
  zero-C + spin + atomics, per-split planes, a last-arriving block summing them in f32 and one counter per 128 B line
  took a 2048×2048, M=1, split-K 8 kernel from 4.66 to 3.85 µs (replayed, warm weight). How to write it, step by
  step: `wait_free_fold.md`.
- §4: **Price split-K with this fold.** The last split to arrive reads every partial through one CU, and arrival skew
  leaves most tiles' fold to one split. *(field, E107)* Against folds that waited and spread the sum over all splits,
  it was 16% slower at M=128 and within 2% at M ≤ 64 on one GEMM, 24% and 8% slower at M 256 and 512 on another; a
  fixed-order pairwise tree of counters was no faster, because every level waits for its own stores to be
  acknowledged.
- §4: **A fully co-resident grid hides a broken split-K hand-off.** *(field, E57)* Racy variants reported error 0 on
  grids that fit the device at once. Test the reduction on a grid larger than one dispatch round and on a stream
  limited to part of the CUs (`correctness.md` §3).
- §4, XCD-local scope on the split-K partials: *(field, E115)* on a launch-tagged fold with every split of a tile on
  one XCD (N=128, K=6144), XCD-local scope (aux 0 or 1) on the scratch traffic (which accesses it changed is not
  written) read 4.52 against 4.43 µs at m=64 and 5.18 against 4.97 at m=128, while aux 0 or 1 on the read-back loads
  alone, stores kept at `sc0 sc1`, tied (m=64 4.42 against 4.42, m=128 4.95–4.96 against 4.97; aux 0 in another run
  5.28–5.29 against 5.30–5.31). *(field, E54, E55)* Moving a tile's splits onto one XCD to use it gained nothing on
  one kernel and on another lost 2–6% at M 64–112 (within 0.5% of the canonical kernel at M ≤ 32). These are three
  kernels at N 128–8448; they do not close the placement. A test case went the other way at N=896, K=7168: a tile's
  splits on one XCD with XCD-local partials were up to 25% ahead at m ≤ 64 (§4, Where the fold runs).
- §5, B through LDS against straight to VGPRs: *(field, E68)* on aiter's bf16 HGEMM (N=6144, K=16384, M=8), the
  B-to-registers path (`b_to_lds=False`) read 2.6× slower than the tuned LDS path; that path only builds at 2 stages,
  and 2 stages alone cost the LDS path +55% at the deployed tile. *(field, E122)* At N 2048–6144, K 1536–6144, m
  1–128, every bypass tried lost: A and B both straight to VGPRs 1.13–1.70× slower on two kernels; A alone on three,
  1.16–1.39× at m 32–128 but only 1.02–1.03× at m=1 and 1.13× at m=8 (N=6144, K=1536, deepest register lookahead
  tried); most of these arms streamed K through register stages. So was A at M ≈ 100: A in a 2–3-set VGPR ring was
  ~1.25× slower than A by LDS DMA *(field, E69)*.
- §6: **Fetch only the real A rows when M < 16**, and race it. *(field, E103)* −1.5% on one row, +11% on another
  where it made the A load wave-predicated and shortened the pipeline. *(field, E144)* A per-lane exec mask on a
  buffer or global LDS DMA is safe: active lanes land at the M0 base plus their lane offset and inactive slots keep
  their contents. Keep M0 wave-uniform (a per-lane M0 read with `readfirstlane` shifts the whole wave's data), and
  keep a skipped slot's old contents out of every kept output.

## Evidence

`aiter fork base <rev>` names the base commit of the tuning branch whose kernel was measured; the measured tree is
that branch at the time. A FlyDSL version is given only where the cited run, or another run in the same container and
venv, printed it (`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own
setup); otherwise `FlyDSL ?`. In a line that ends with a check, the times and ratios are the first GPU's medians; a
percentage in the text is the ratio over every GPU's runs of that check, so it can differ from the line's times by a
point or two.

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
- E193 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] B cold, B's cache bits the only change: strip kernels with an LDS-DMA ring, `sc0 nt` / `sc0`: (1, 6144, 6144) 12.879 / 14.142 µs, (32, 6144, 6144) 16.734 / 17.348, (128, 6144, 6144) 24.320 / 24.929 (ratio 1.016), (1, 6144, 4096) 8.740 / 9.333, (128, 6144, 4096) 18.282 / 18.508 (1.008); band kernels, `nt` / no bits: (1, 4096, 2048) 4.500 / 4.552 (1.012), (64, 4096, 2048) 6.528 / 6.545 (1.005), (1, 6144, 1536) 4.572 / 4.692 (1.026), (128, 6144, 1536) 8.109 / 8.130 (1.008); column strips over the whole K, B into an LDS ring by `buffer_load_dwordx4 … offen nt lds` / `offen lds`: (1, 28672, 512) 6.208 / 6.514, (16, 28672, 512) 6.492 / 6.720 (bf16 GEMM) check: checks/gemm__small_m__06_6_memory_side_knobs/check_1.py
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
