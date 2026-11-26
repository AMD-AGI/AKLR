---
title: "GEMM at small M (M ≤ 256, skinny) — what sets the time and what to tune"
kind: topic
lever: gemm_small_m
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16]
regimes: ["M 1-256", read-once B, small-M, skinny, split-k]
flydsl: 0.3.2
basis: "measured N=3 (§1–§4, §5 and §6 in part, §7, §8 and the floors; kernel time in a CUDA graph with the cache flushed, every check run again on a second GPU); the rest of §5 and §6 and the lines whose evidence names no check are field records, each with its N under Evidence"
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
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_small_m_column_strip.md
  - cases/biased_topk_eager_host_time.md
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
> shipped tuned row selects. Their arguments are in `../flydsl/kernels/flydsl_knob_space.md`.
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
  weight keeps part of it in the 256 MB MALL/L2. *(field, E148)* The same kernel read 2–22% faster with one weight
  replayed than with the cache flushed at m ≤ 8 (B 4–360 MiB: N 512–6144, K 4096–30720), and 23–39% faster at m=64
  on a 12.25 MiB B (N=896, K=7168); at m=64 on a 192 MiB B (N=6144, K=16384) the two read the same. A replayed
  weight can invert a ranking: at N=512, K=4096, m=1 a FlyDSL kernel was 17.8% faster than aiter's `gemm_a16w16`
  cold and 1.2% slower replayed; at N=896, K=7168, m=64 a 4.0% margin cold read 17.9% replayed. At (8, 6144, 16384)
  four configurations kept their order under both. aiter's entry has no tuned row there and runs torch: 45.5 µs
  cold, against 31.3 µs for a FlyDSL kernel.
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
  ((8, 6144, 16384)), 11–31% faster than the row sum; aiter's `gemm_a16w16` 5.91 and 4.74 TB/s.

## 2. Classify each call site first: streaming or latency-bound

The lessons below flip sign between two regimes. Decide which one a call site is in before reusing a
"what worked" list:

| | Streaming row | Latency-bound row |
|---|---|---|
| Example | o_proj / q_b / qkv projections, B tens of MB, ~100+ N-blocks | a narrow-N projection, B ≈ 1.5–3 MB |
| Bound by | HBM read of B | launch, reduction and memory latency |
| Split-K, more blocks | lose once tiles × splits pass one 256-CU round: at m=8 on N=6144 (64 tiles of 32×96), split-K 8 on 512 workgroups was 5.2% slower than split-K 4 on 256 at K=16384 (B 192 MiB) and 19.7% at K=4096 (B 48 MiB); below a round more blocks won even here, split-K 2 on 128 workgroups 1.18× slower than split-K 4 *(field, E153)* | win: split-K 8 was 1.6–1.7× faster than split-K 1–2 at m=8 on N 128, 256 and 1024 (B 2–16 MiB; 8–64 workgroups → 32–256), B's cache policy the same in both arms *(field, E153)* |
| `nt` on B | won by 5–6% against cached (`sc0`) at m=8 on N=6144 (B 48 and 192 MiB, split-K 4 on 32×96 tiles) *(field, E153)*; lost on another stream (§6) | no difference on 2 MiB rows (N 128 and 256, split-K 8: within 0.3%) *(field, E153)* |

What decides the column is tiles × splits against 256 CUs, not B's size against L2. *(field, E153)* At m=8 a 16 MiB
B (N=1024, K=8192) behaved like the 2 MiB rows: split-K 8 on 256 workgroups 9.70 µs against split-K 2 on 64,
15.58 µs. On the o_proj row (8, 6144, 16384) the optimum was exactly one round with the same 32×96 tile: 128 / 256 /
512 workgroups read 42.3 / 35.9 / 37.8 µs. That kernel read B at 5.61 TB/s; the fastest kernel at the shape (256
workgroups, no split) 6.43 TB/s.

## 3. Grid size at small M

- **Count real workgroups against the 256-CU dispatch round before anything else.** *(field, E154)* On a 4-wave
  skinny kernel at m=8, K=7168, 264 workgroups of 4-column tiles (N=1056) took 8.43 µs against 6.01 µs for 256
  (N=1024): 40% more time for 3% more work, whether one or two workgroups fit a CU; halving the grid to 132
  (8-column tiles) took 6.57 µs. At 256 workgroups, 72 against 96 KiB of LDS a workgroup (two or one per CU) made no
  difference. Empty workgroups that exit at once are not a round: 8 or 16 appended at the tail of a 1D grid made no
  difference (256 → 264, 512 → 528); interleaved in the rows of a 2D grid they cost 1.9% with one workgroup per CU and
  32% with two fitting a CU (K=7168), 1.2% on 128 → 136, and no difference at K=2048. Pad at the tail of a 1D grid,
  and time the grids around a full round on the binary you serve (`../pitfalls/measured_a_different_build.md`).
  `grid_pricing.md` §1 has the arithmetic.
- **"Fewer tiles than CUs" is necessary for starvation, not sufficient.** *(field, E154)* On the same kernel at
  m=16, K=7168, a 47.7 MB cold B (N=3328) on 208 workgroups of 16-column tiles beat 416 workgroups of 8-column tiles
  by 22% and 832 of 4-column tiles by 57%, though it read B at only ~3.6 TB/s; at N=1024 (14.7 MB) 64 workgroups lost
  by 27% to 256. More workgroups made by narrowing the tile paid only far below a round (64 of 256 here); between
  ~200 and 256 race them.
- **On a wide N, cover M with one M-block: `tile_m = align_up(M, 16)`.** Each M-block re-streams all of B.
  *(field, E155)* On a 4-wave skinny kernel at N=38720, K=6144 (476 MB, cold), one M-block beat two or three by
  1.48× at m=24 (115.4 against 170.9 µs), 1.76× at m=48, 1.42× at m=64 and 1.27× at m=96; at N=7168, K=4096, m=32
  by 4.8%. At N=1024, K=7168, m=24, where the N-tiles alone fill one round, two 16-row M-blocks with 8-column tiles
  beat one 32-row M-block with 4-column tiles by 20%, 256 workgroups both. The rule holds while N / tile_n fills
  several rounds of 256; at or below one round, race M-splits that keep the grid at one round. Make sure the tuner's
  `tile_m` filter can produce `align_up(M, 16)` for every M it covers.
- **On a narrow N, race several small M-blocks against fewer, larger ones**, keeping the grid at one dispatch round.
  *(field, E125)* At N=1024, K=7168, m=16, two 8-row M-blocks with 8-column tiles took 6.54 µs against 7.61 for one
  16-row M-block with 4-column tiles (256 workgroups both); at m=32, four 8-row M-blocks with 16-column tiles read
  8.21 against 8.17 for two 16-row M-blocks with 8-column tiles (256 workgroups both). At m=8, 8-column tiles with a
  K-start rotation (one M-block, 128 workgroups) lost to 4-column tiles on 256 workgroups (6.64 against 5.79).
  *(field, E126)* At N=512, K=4096 (warm L2, the run's own timer) four M-blocks on 256 workgroups beat two on
  128: m=64 5.43 against 7.97 µs, m=32 4.00 against 5.27.
- **On short K, race two XCD-paired M-blocks against one.** *(field, E27, E28)* At M 80–112, K=768, both M-blocks of an
  N strip on one XCD at doubled `tile_n` (same grid) won 6.7–6.9% at M 96–112 (1.7% at M=80) on one kernel and lost up to ~14% on another.
- **Odd tile widths can be the only way to reach a full round** (for N=6144 at small M, 256 workgroups need
  `tile_n` 48 with split-K 2, 96 with 4 or 192 with 8; aiter's catalog offers none of these widths), but they
  lost on other rows in deployment. Race them; do not adopt them by arithmetic.
- **Do not prune tile candidates with a traffic model at small M: count the grid first.** *(field, E156)* On a 4-wave
  skinny kernel (cold B) at N=256, K=6144, m=64, a 32×16 tile moving 18.9 MB on 32 workgroups was 1.96× slower than a
  16×4 tile moving 62.9 MB on 256 (64×16 on 16 workgroups: 3.34× slower than 16×8 on 128; at m=16, 16×16 on 16
  workgroups 1.44× slower than 16×4 on 64). Where the narrow tile's grid ran to several rounds the wider tile won:
  N=1024, K=7168, m=64, 128 against 1024 workgroups, 27% faster; N=3328, m=32, 208 against 832, 21% faster. Rank
  candidates by workgroups against 256 CUs, then time them; bytes moved separate only candidates whose grids are both
  near or above a round.

In FlyDSL: `../flydsl/gemm.md` § small_m §3.

## 4. Split-K

**When it pays:** whenever the unsplit grid cannot keep HBM busy, not only at one N-block. *(field, E157)* On aiter's
FlyDSL `gemm_a16w16` kernel at a 16×32 tile, split-K 12 at 1×32×6144 read 6.86 against 53.70 µs unsplit; split-K 2
won 1.51–1.83× at m=1 with 128–512 N-blocks (N 4096–16384) and 10–21% at K=512 on a 0.44-wave grid (N=3584, m 8
and 64). It lost, by 16%, only at 2048 tiles (m=64, N=16384, K=2048: 8 rounds of 256 CUs), where a hand-written
FlyDSL split-K 4 on launch-tagged slots still won 3.5%. That 16×32 tile unsplit cannot stream a long K (64.7 µs at
4096×7168, m=1, against 13.7 µs for the reference kernel), so part of these wins is split-K rescuing a narrow tile:
compare both arms with your best kernel. What decides is how many rounds of 256 CUs the unsplit tiles fill, and
whether the unsplit kernel already streams B near a measured streaming rate (§1). *(field, E173)* At N=896, K=7168 a
FlyDSL kernel that keeps the whole K in each of 224 workgroups (4 waves splitting K, 16×4 to 32×32 tiles) was 16–18%
slower than two split-K kernels at m 1–4 and 20–37% at m 8–256. **When it does not:** anything chosen on an
idle-device tuner (§1).

**The reduction is a fixed cost of 0.6–1.4 µs a call, 4–23% of it** *(field, E158)*, timed against a copy of
aiter's FlyDSL `gemm_a16w16` with its split-K protocol stubbed out: 1.34 µs (23% of a 5.88 µs call) at 2048×2048,
M=1, split-K 8; 0.93 µs (12%) at split-K 4; 1.39 µs (23%) at m=16; 0.56–1.22 µs, 4–8% of the call, at long K or
many tiles (1×32×6144 split 12, N=16384 K=2048 split 2, N=2048 K=7168 split 4, m=64 split 4). Its share grows as the
call gets shorter: price it at your shape the same way.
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
- **Space the tiles' arrival counters at least 64 B apart.** *(field, E159)* On a hand-written FlyDSL split-K kernel
  with one launch-tagged reset-then-add counter per tile and wave (N=896, K=7168), counters 8 B apart cost 1.70 µs
  (33%) at m=16, 1.57 µs (19%) at m=128 and 0.32 µs (2.7%) at m=256; 64, 128 and 256 B read the same, so two
  counters may share a 128 B line. A plain-add counter was not measured.
- **Zero counters in per-call scratch before launching the GEMM.** A kernel that is handed only its operands and
  its output keeps no state between calls. Allocate counters with `torch.zeros` on the input device on every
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
  alone has 256 workgroups, and split-K won at m=16 (8.06 against 8.97). Where the whole-K kernel has 16–32
  workgroups (N=128, K=6144) split-K won 1.77× at m=32 and 2.09× at m=64; at N=16384, K=2048 it won 1.31× at m=16 and
  3.5% at m=64. Race the two at each N and m.
- **Where the fold runs: on hand-written FlyDSL split-K kernels at N=896, K=7168, a tile's splits on one XCD paid up
  to m=64 and cost at m=256.** *(field, E172)* Splits that publish launch-tagged bf16 partials to their XCD's L2,
  folded by the split that sees every partner's tag, beat the same tiles at device scope with the splits spread over
  the XCDs by 25% at m=16 (4.79 against 5.99 µs) and 20% at m=64 (7.01 against 8.43); against a second kernel whose
  every split reads its partners at device scope they won 4–11% at m 8–128. At m=256 an arrival counter with one
  folding split was 6.6% faster with its splits spread over the XCDs than on one (11.57 against 12.34 µs). The tuned
  tables do not carry over in N or K: at N=1792 (448 tiles of 64×32 at m=64) the device-scope kernel's 32×32
  split-4 tile beat the one-XCD kernel's 64×32 split 8 by 7.7% (11.86 against 12.84 µs), and at K=14336, m=256 by
  1.4% *(field, E175)*. At your N and K retune the tile and the split depth before comparing folds.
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
  bytes), or bf16 folded in fp32.** *(field, E176)* On a hand-written FlyDSL arrival-counter split-K kernel at
  N=896, K=7168 (the splits of a tile on different XCDs), 24-bit partials beat fp32 ones by 3.5% at m=128 (8.76
  against 9.08 µs, split-K 8) and 1.2% at m=256 (11.97 against 12.12, split-K 4), made no difference at m=64 (7.35
  against 7.36) and lost 2.1% at m=16 (5.22 against 5.14): the packing paid from m=128 on. bf16
  partials, folded in fp32 in split order, were faster than 24-bit ones by 2.0% at m=16 (5.11 µs), 6.3% at m=128
  (8.20) and 2.4% at m=256 (11.69), and within the run-to-run spread of them at m=64, with the same output SNR as
  fp32 partials (47–50 dB). bf16 partials added into a bf16 C with atomics are not this: they fail the accuracy gate
  (previous bullet).
- **Store and load the partials at agent scope (`sc1`); `sc0 sc1` cost nothing against it.** On gfx950 `sc0 sc1` is
  system scope, but it does not bypass the MALL: the ISA lists the last-level cache as Hit LRU for system and device
  scope alike (`../hardware/gfx950/cdna4/ch09_vector_memory_operations.md` Table 49). *(field, E177)* On the kernel
  of the previous bullet, every split of a tile on a different XCD, the plane stores and loads at `sc1` against
  `sc0 sc1` made no difference at m=16, 64, 128 and 256 (5.216 against 5.217 µs at m=16, 11.968 against 11.968 at
  m=256), and the outputs at `sc1` were correct (47–50 dB SNR). XCD-local scope is correct only while every split of
  a tile runs on one XCD (workgroup ids `t + s·grid_x` with `grid_x % 8 == 0`), which rests on the dispatcher's
  round-robin, not on the kernel; no test case times it (§ Unverified records).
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
  - Against `torch.matmul` (the library kernel it dispatched was not recorded), one such launch, as the first kept
    change, gained on the mean over each run's cases on all
    14 bf16 shapes measured (N 64–28672, K 512–7168, m 1–128): +7.84% to +114.94%, every one-sided lower bound at
    least +5.25% *(field, E116)*. On 11 of them most m split the tile's K over the waves and folded the partials
    through LDS in wave order; the other three were aiter's HGEMM with split-K 1 (N=3584, K=512), a whole-K tile whose
    waves split M × N (N=7168, K=512), and a kernel whose waves split K only at m=1 and m=32 (N=28672, K=512). Three
    runs left m above 16 or 32 on `torch.matmul` with that change, and two lost to it at their largest m: N=512, K=4096, m=64
    by 7.7%; N=6144, K=4096, m=128 by 3.8% (a whole-K MFMA tile there, not the narrow one). The same loop at
    m 256–4096: `mainloop.md` §11.
  - Against cross-block split-K it lost on one kernel: *(field, E59)* at K=35840 (N=7168), cross-block split-K 8 on
    256-wide tiles beat it by 3–8% at M=8 and M=24 with each split folding its share in the launch after polling its
    peers' flags, a wait §4 rules out; with a separate fold launch instead, split-K 8 read 90.4 µs at
    M=24 against 87.8 for the narrow tile with a K stagger (the run's own timer). *(field, E58)* Separately, on an
    N=6144 decode GEMM, `tile_n` 16 and 32 added to aiter's own FlyDSL catalog read 42.39 and 38.45 µs against 30.10
    for its `tile_n` 64 with split-K 2; whether those narrow tiles split K over their waves is not recorded.
  - *(field, E117)* At N=6144, K=6144, with L2 cold, it beat a 4-way cross-workgroup split-K with a fold launch at
    m=32 (16.49 against 18.40 µs; with L2 warm the split had won, 14.42 against 15.63). At m=64 it lost to `torch.matmul`
    (21.78–22.15 against 20.81–20.85 µs) while the split-K beat `torch.matmul` by 7.3%; at m=128 the split-K beat
    `torch.matmul` by 27.4% and the narrow tile was not timed.
- **Split N across a workgroup's waves rather than K: the time is the same and K-waves cost accuracy.** Splitting K
  needs an LDS reduction, splitting N does not; aiter's HGEMM sums its K-wave partials through LDS in the output
  dtype (bf16), and its builder allows at most `block_k / 32` K-waves (32 is the K of the bf16 MFMA atom).
  *(field, E178)* On aiter's HGEMM with only the layout of two waves changed, along N against along K, the time made
  no difference at any of four places (m=8 N=16384 K=2048; m=8 N=6144 K=16384 split-K 4; m=1 N=2048 K=7168 split-K
  4; m=64 N=4096 K=7168). At split-K 1 the K layout dropped output SNR from 95.3 to 50.9 dB (m=8, N=16384, K=2048,
  16×64×128 tile) and from 84.2 to 50.9 dB (m=64, N=4096, K=7168, 64×64×128); with split-K 4, which rounds partials
  anyway, the two layouts read 49.0 against 48.0 dB (m=8) and 45.9 against 45.7 dB (m=1).
- **Race the number of N-waves, odd counts included.** *(field, E179)* On aiter's HGEMM with 48×96×64 tiles and 4
  stages, 3 N-waves (192 threads) beat 2 by 3.1% (m=16), 1.5% (m=80) and 3.6% (m=112) at N=6144, K=7168, by 2.5% at
  N=2304, K=1536, m=96 and by 1.5% at N=1536, K=7168, m=96; at N=6144, K=7168, m=96 the two were within the
  run-to-run spread. 2 waves never won. On 96×96×64 tiles, 6 waves (2 × 3) against 4 (2 × 2) made no difference at
  K=7168 (m=96, N 1536 and 6144: 112 K steps of 64) and won by 2.8% at N=2304, K=1536 (24 K steps; 13.91 against
  14.30 µs).
- **At small m, race fewer waves per workgroup** on kernels that split K over their waves. *(field, E118)* At N=4096,
  K=2048, 4 waves instead of 8 were 3.9–4.4% faster at m 8–16 (2 waves 2.6–3.6%); at N=6144, K=1536, 2 waves with no
  K split and A issued first, against 4 waves splitting K 2 ways, read 0.4–1.0% faster at m ≤ 8 in a probe (that
  run's bench harness moved m=8 between 4.74 and 5.00 µs from run to run), and the run's final kernel uses it; at N=2048,
  K=2048, 4 instead of 8 won at m=1 and 8 (1.0–1.2% on the run's bench harness), while 1 wave lost 2.2–4.2% and 2 waves lost
  1.9% at m=1 and tied at m=8 (its output not bitwise equal). *(field, E119)* At N=512, K=4096 (warm L2, the run's own timer)
  2 waves beat 4 and 8 at m=64 (4.45–4.53 against 5.06 and 6.08 µs) and m=32 (3.49 against 3.66 and 4.22), and
  1 wave lost (3.83 at m=32); at N=2048, K=7168 (split-K 4, one reading per configuration) the best 1- and 2-wave
  configurations beat every 4-wave one at m=16 (7.80 and 7.98 against 8.07 or more; 1 wave with a 4-slot ring read
  8.46) and m=32 (8.55 and 8.66 against 9.20 or more).
- **For a row-major (N, K) B at small m, race `block_k` together with the stage count; a longer K segment is not
  better by itself.** *(field, E180)* On aiter's split-K HGEMM (B through LDS, B cold) at m=8 with 2 stages, `block_k`
  128 took 8.1% longer than 256 at N=4096, K=7168 (16×64 tiles, split-K 4, 256 workgroups), 28.6% at N=2048,
  K=16384 (128 workgroups), 25.7% at N=6144, K=16384 (16×32 tiles, 768 workgroups) and 4.8% at N=16384, K=2048
  (split-K 1, 256 workgroups); 64 took 28–112% longer. 512 lost to 256 at every place: by 13.2–15.8% where its grid
  of 128 or 256 workgroups stayed resident at one a CU, by 16.1% at 768 workgroups and by 71.9% at m=64, N=4096,
  K=7168 (1024 workgroups). At that m=64 place 128 was 11.5% faster than 256 (22.65 against 25.58 µs). With the
  stages raced the gap closes: 128 × 4 stages against 256 × 3 made no difference at N=2048, K=16384 and won by 3.1%
  at N=4096, K=7168 (12.55 against 12.94 µs); 256 × 4 beat 128 × 6 by 1.2% at N=16384, K=2048. The winner moves
  with m (workgroups against 256 CUs) and with the stage depth the LDS budget leaves: measure at your m.
- **Count LDS per workgroup against the grid before adding a stage.** *(field, E181)* On aiter's split-K HGEMM at
  m=8, N=6144, K=16384 (16×32×256 tiles, split-K 4, 768 workgroups, B cold), 2 stages (48 KiB of LDS, three
  workgroups a CU: the whole grid resident) read 39.60 µs, 3 stages (72 KiB, two a CU) 43.64 µs and 4 stages 42.49
  µs. At m=64, N=4096, K=7168 (16×64×128, split-K 4, 1024 workgroups) the third stage took the grid from four
  workgroups a CU, all resident, to two, and cost 12% (25.36 against 22.66 µs).
- **Stages of a ring the waves share: a third stage usually paid, further ones rarely; time jumps where LDS per workgroup leaves the grid no longer co-resident**
  (private rings per wave held at 2–3 stages at M 256–4096, `mainloop.md` §11; the final small-m kernels with
  private rings at N 1024–2048 keep 6–10 slots per wave at m ≤ 32 and 2–6 at m 64–128: race the depth per m).
  *(field, E66, E67)* With 2 stages the loop barrier drained `vmcnt(0)` every iteration; 2 → 4 stages was 1.43× at the winning tile. At a fixed tile,
  time jumped where LDS per workgroup crossed 81920 B (2 → 1 workgroup per CU). *(field, E142)* Over 8 tiles at M=8, 2 → 3 stages paid 4–25% on 5 and lost on 2; later stages moved the time by under 1.3% until a step left fewer workgroups resident than the grid, which added 3–25%. Sweep stages together with the tile; judging a tile at fixed 2 stages misranks it.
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
    *(field, E124)* At K=512 (N=28672) a band kernel holding each wave's B columns over the whole K in VGPRs, with A
    in LDS, paid +7.3% at m=32 and +10.8% at m=64 over the kernels before it; at m=64 the reverse layout, A rows in
    VGPRs and B through LDS, then beat it (7.29–7.42 against 7.83–7.94 µs), and at m=32 lost to it (7.07–7.08 against 6.41–6.45).
  - FlyDSL's fp8 and MXFP4 preshuffle GEMMs load a preshuffled B straight to VGPRs (`datapath.md` §7); aiter's
    bf16 `gemm_a16w16` with `bpreshuffle=True` does not: it DMAs the shuffled tiles into LDS like its plain path. In
    one 8-wave MXFP4 GEMM (M = N = 4096, K = 8192, not small M) where several waves read the same B, B straight to
    VGPRs reached 77.8% of the throughput of B through LDS (`datapath.md` E22; whether its B was preshuffled is not
    recorded). No small-M measurement exists: race it.
- **Compute-deletion probes are diagnostics, not an upper bound on compute's share.** *(field, E70)*
  On an M=8 o_proj (K=16384), deleting the hot-loop `ds_read` + MFMA moved the time less than the spread of its
  baseline; the probe did not keep the loads live or the schedule fixed, so it does not show that the B stream alone
  sets the time. *(field, E120)* Removing the loop's compute from N=6144/K=1536
  reduced the recorded time by 7.7% at m=128 (8.01 → 7.39 µs) and 1.5% at m=1. *(field, E121)* On K=512 kernels (N=28672, the run's own 40-call graph timer) removing the
  MFMAs took a row-owner kernel at m=128 from 10.63 to 8.43 µs and a band kernel at m=64 from 8.76 to 2.87. These
  probes give wrong output by design, and their records do not say whether the loads stayed live (§8).

## 6. Memory-side knobs

- **B's cache policy must be raced per configuration, timed with B as cold or as reused as in deployment.** *(field, E146)* On two LDS-DMA skinny kernels (B 2–128 MiB), `nt` was within 0.2% of the best policy at every point with B read cold each call, and cost up to 23% with the same B re-read back to back.
  - `nt` on B was −4.4 to −9.5% on long read-once streams *(field, E71)*.
  - On the streamed B of six small-m kernels, `nt` helped at K 4096–6144 (N=6144), was neutral at K 1536–2048
    (N 4096–6144) and hurt on the two at K=512 (N 7168–28672); K, N and the kernel design changed together, and at
    K=512 another design reversed it (below). *(field, E133)*
    Dropping `nt` from `sc0 nt` cost 3.4–9.4% at m=1, 2, 8 and 32 at K=6144 (N=6144; m=1 9.4%, m=32 5.2%), with a
    K start keyed on `bid >> 3`; before that start all five policies read the same; 2.2% at m=128 at K=4096; at K 1536–2048
    the policies were within 0.7%.
    *(field, E134)* On those two K=512 kernels, `nt` or `sc1` on B cost 11–19% (N=28672, m 1–16, a tuning run's skinny kernel), and `nt` on the A and B DMA 17–20% (N=7168, m=128). *(field, E147)* On another kernel for the same N=28672, K=512 (column strips over the whole K, B streamed once into an LDS ring by `buffer_load_dwordx4 … offen nt lds`), the same kernel without that `nt` was 1.66–1.69× slower at m 1–16 with B cold each call (14.54–14.60 against 8.60–8.76 µs), outputs bitwise equal: with `nt` it ran at about 52% of an estimated 4.5 µs floor for reading B once, without it 31%. The shape does not decide the policy; race it on your kernel.
  - On small or shared B it cost 6–15% *(field, E72, E73, E74)*; `nt` on every A and B fill cost 28–34% at N=2048,
    K=2048, m 64–128 *(field, E135)*.
  - It also lost on a read-once stream: `nt` or `sc1` on an 80 MB B at K=256 cost ~10–20% *(field, E75)*; `sc0` was neutral.
  - It couples with `block_k`: the same switch took one row from 98 to 159 µs at one `block_k` and another from
    153 to 83 µs at a different `block_k` *(field, E76)*.
  - A wants to stay cached: `nt` on A cost 4.5% *(field, E77)*, 2.9% at m=32 (N=6144, K=4096) and 40% at m=64
    (N=512, K=4096) *(field, E136)*. At N=64 (A is larger than B only at m=128), `nt` on A alone read 4.19 against
    4.26 µs at m=128 and 0.4% faster on the mean over all m (a separately compiled copy of the same kernel read 0.16%
    apart in an earlier run); it was not kept *(field, E137)*.
  - For C it depends on whether C stays in cache: on two skinny kernels (N=7168), `nt` on the C store cost 0.5–4.3% at M 32–98 when every call rewrote the same C, saved 3.5–4.5% at M 96–112 with a fresh C each call, and tied at M 8–16 *(field, E78, E143)*; the same GEMM's M≈900 tile gained ~2% *(field, E78)*.

  **Not in the current kernels.**
- **Race issuing each stage's A DMA before its B DMA.** *(field, E79)* On one `nt`-B kernel (N=3584, K=7168, L2 flushed per call) it gained up to 3.4% at M=98 and lost about 0.1% at M 7 and 14; *(field, E143)* that kernel's final version moved by under 0.5% either way, and at N=2048, K=7168 B first was 0.4–0.5% faster at M 70 and 98.
  On a second kernel it was within 0.1%; on a third, with L2 flushed per call, neutral to 1% slower at M 12–96
  (1.5–2.5% faster in a warm replay loop) and ~1% faster only on split-K tiles of ≥ 128 rows *(field, E80, E81)*.
- **Race three K-start forms: none, per block, and grouped.** With all blocks starting at k-tile 0, concurrent reads
  hit the same low address bits. Per block: `k_start = (block · R) mod k_iters`. Grouped: one start per group of
  blocks, `k_start = ((index >> log2 G) · R) mod k_iters`; the groups timed were runs of 8 consecutive blocks
  (`bid >> 3`, one block per XCD) or multiples of 8, the blocks of one XCD, and on one kernel runs of 4, which were
  not kept. On one kernel (N=6144, K=4096) evenly spaced starts beat closer ones at m=1 and 4 but not at m=8
  *(field, E129)*: race the number and spacing of distinct starts too.
  - The tested stagger configurations won on: *(field, E82)* four GLM-5.2 decode shapes, recorded time
    −2.9 to −8.6% against none on cold read-once B; the o_proj −8.6% also changed the band configuration,
    so it is not K_ROT alone. *(field, E87, E108)* On one-M-block `nt` streams at K=7168 and K=16384,
    removing the configured stagger increased time by 10.5–12% at M ≈ 112 on one kernel and by 4–13% across
    M1–128 on another (split-K 1 up to M16), whose HBM read counter read 202–244 MB per call with and without it.
    At M128 the R16 form does not give every workgroup a distinct start, and R1 was slower: race R per M.
    *(field, E127)* At N=1024, K=7168, m 16–64 (28 K-lines per wave, R=1): m=16 6.54 → 6.12 µs, m=32 8.17 → 7.38,
    m=64 9.91 → 8.58, within 1.4% of starts grouped by 8 blocks (6.10, 7.48, 8.54).
  - Per block lost on: *(field, E83, E84, E85, E86)* three kernels where blocks share an operand in L2, or on one
    `nt` B stream: neutral to 1–6% slower (+12% at split-K 4); *(field, E128)* the narrow-tile kernels at N 4096–6144,
    K 2048–6144, where it was timed against a grouped start: it lost or tied. At N=6144, K=4096 (a copy of the
    final K=16384 kernel), in runs separate from the reference, it read 10.93 against 9.01 µs at m=1 and 11.21
    against 9.58 at m=16 for starts grouped by 32 blocks; an ablation-ladder row that turned it off at m ≤ 16 together with
    longer K blocks was 13–14% faster at m=1, 4 and 16 (2% slower at m=2 and 8). At N=6144, K=6144 it beat none
    (13.23 against 14.41 µs at m=1) and lost to `bid >> 3` by 0.9–2.7% at m=1, 4, 16 and 32 (12.99 at m=1; m=32
    16.52 against 16.09), tying at m=2 and 8; at N=4096, K=2048 a per-block term alone lost ~4% at m 8–16 to the same
    term plus `(band >> 3) · 1`.
  - Grouped starts kept: *(field, E129)* at N=6144, K=4096 grouped starts (G 8–32) paid +6.15% [+6.11, +6.18] on all
    8 cases (m=128 +12.4%); with the strips later numbered XCD-major, so that a group is one XCD, R=4 (sharing
    a factor with 32; its 8 starts evenly spaced) beat R=1 and 3 at m=1 (8.74 against 8.98 and 8.94 µs) and m=4
    (8.93 against 9.26 and 9.27), but not at m=8 (R=1 9.67, R=4 9.72; best G=64, R=7, 9.63). *(field, E130)* At
    N=6144, K=1536 `((band >> 3) · 7) mod 12` at m 17–95 (R=11 at m ≥ 96);
    at N=6144, K=6144 `(bid >> 3) mod k_loops` at m ≤ 32; at N=4096, K=2048 `(s · band + u · (band >> 3)) mod tiles`
    (+2.19% [+2.04, +2.34], all 8 cases); at N=2048, K=2048 a rotation of each wave's K-lines by
    `2 · m_tile + 3 · n_group`, both taken from `pid >> 3` (ablation ladder: +6.25% [+3.63, +8.88]; m=64 +10.9%, m=128
    +15.7%, but the same row read +2.9 to +4.7% at m ≤ 32, where the rotation is off); in that run's races a
    rotation keyed on the workgroups sharing a B tile read 2.6–3.9% slower than the run's canonical kernel and one
    keyed on `pid >> 3` 3.6–3.9% faster.
  - Other keys: *(field, E165)* where several M-blocks share an N tile (N=512, K=4096, B cold), starting the odd
    M-blocks half-way through their K windows took 4.92 against 5.04 µs at m=64 (four M-blocks, 2.4%) and made no
    difference at m=16 (two M-blocks).
  - Fewer distinct starts: *(field, E88)* with per-block starts, an R sharing a factor with `k_iters` (8 with 64
    iterations) collapsed 192 blocks onto 8 starts and lost 55% against a coprime R (44% against no stagger);
    *(field, E127)* at N=1024 a grouped R of 7 over 28 lines (4 starts) lost to per block (m=16 6.63 against 6.12 µs).
  - At m ≤ 8 it did not pay on two kernels: *(field, E127, E131)* at N=1024, K=7168 no rotation beat the best
    unrotated kernel at m=4 and 8 (m=4 5.27–5.34 against 5.25 µs; m=8 5.86–6.01 against 5.79), though it paid at
    m=16 (above); at N=6144, K=1536 a grouped stagger lost at m=8 (5.12 against 5.04 µs) and also at m=16 (5.18–5.19
    against 5.14).
  - **Where every block of an XCD re-reads A, race a per-block K start against one start per XCD.**
    *(field, E166)* On a FlyDSL kernel at N=6144, K=16384 (B cold), at m=128 (A 4 MiB; 128×192 tiles, split-K 8)
    per-block starts `(bid · 3) mod loops` took 47.96 µs against 55.13 for `(bid · 16) mod loops`, one start per XCD:
    per block 15% faster. At m=64 per-block R=1 beat R=16 by 3.7% (37.16 against 38.69 µs). Which wins depends on how
    the splits of a tile map to the XCDs.
  - It interacts with the XCD band below; re-sweep both after any tile change.
  - **Not in the current kernels.**
- **When the grid leaves CUs idle, give them workgroups that load later K-tiles of B into L2** (cached, not `nt`).
  *(field, E89, E90, E143)* On one kernel (N=7168, K=1792) with B cold, dropping them cost 8–13% at M 56–98, and at M 7–14 every start tried (50–93% through K) lost; with B resident in cache, starts 50–71% through K won 8–16% at M 7 and 21. Race the first prefetched tile per M.
  *(field, E91, E92, E93)* On one kernel (N=7168, K=4224, 33 K-tiles) the best start sat ~60–80% through K at M 24–112,
  a mid-K start was ~30% slower than none at M=64, and on a split-K grid no start paid reliably (the best read 1.1%
  faster at M=112 in one run). *(field, E139)* On another (N=6144, K=1536, 12 K-tiles) the best start moved earlier as
  m grew: 75% through K at m=16 (starts at 50%, 42% and 33% read 5.12, 5.47 and 5.95 against 5.08, each also with a K
  stagger that alone cost ~1% there *(field, E131)*), 50% at m=32, 42% at m=64 and 33% at m=128; there a start at
  58% beat none at m=64 (7.07 against 7.57 µs).
- **XCD placement at small grids.**
  - Workgroups whose indices differ by a multiple of 8 run on the same XCD, so with plain N-fastest order each XCD gets N-tiles 8 apart; which XCD gets workgroup 0 depends on the hardware queue the launch lands on (`schedule_and_locality.md` §2): never key work to an absolute XCD number.
  - A band-cyclic remap (runs of adjacent N-tiles per XCD) removed the bimodal timings in §1 and was −2 to −3% on
    some rows *(field, E94, E95, E96)*, neutral or harmful on others; race it.
  - *(field, E97, E98, E99)* On a read-once B with no reuse between tiles (N=163840, K=256), runs of 8 adjacent tiles
    per XCD beat plain order by 0.6–4.6%; one contiguous slice per XCD, or runs of 80+, lost 2–13% against runs of 8.
  - *(field, E167)* On a strip kernel at N=6144, K=4096 (B cold), numbering the strips XCD-major with the K-start
    groups on that index beat dispatch order by 1.7% at m=1 (8.77 against 8.91 µs) and lost by 1.6% at m=8 (9.56
    against 9.41): race the order together with the K start, per m.
  - **Not in the generic kernel.**
- **Preload the leading kernel arguments into SGPRs** (`amdgpu-kernarg-preload-count`); the dumped ISA then shows
  `.amdhsa_user_sgpr_kernarg_preload_length` > 0.
  - Preload is sequential and stops at the first aggregate (struct) argument: put the pointers and scalars first,
    and read `.amdhsa_user_sgpr_kernarg_preload_length` (in SGPRs) to see how far it got.
  - Preloading removes the `s_load` → `lgkmcnt(0)` round trip in front of the first B load.
  - `s_load`s + `s_branch` still open the ISA: a compatibility block; the body after its `.p2align 8` label reads
    the preloaded SGPRs. It does not mean the preload failed.
  - *(field, E100, E101, E102)* Kernel time −0.5 to −1.0% per shape, ~3% on every shape of a 6–10 µs kernel; the decode step got
    about 0.45% faster.
  - It was not faster on every kernel: time it per kernel and per M bucket. *(field, E138)* At N=1024, K=7168 it paid
    +2.68% [+2.46, +2.89] with only A's pointer preloaded; at N=2048, K=2048 it paid on the multi-row-tile kernels
    (m=64 5.44 → 5.18 µs, m=128 6.51 → 6.26), was slower at m=16 (4.37 → 4.40) and at m ≤ 8 the run's bench harness and an
    in-process run disagreed in sign, so that kernel preloads only the former; at N=7168, K=512 six preloaded
    pointers took m=128 from 4.87 to 4.66 µs and slowed m=16 and 32 (4.21 → 4.24, 4.19 → 4.25), and that run's
    final small-M kernel does not preload; at N=3584, K=512 the sign flipped between two runs (m=1 4.23 → 4.12, then
    4.22 → 4.34).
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
  beat the no-row torch fallback by 17% at N × K 6144 × 4096, 33% at 1024 × 7168, 43% at 4096 × 1024 and 46% at
  256 × 6144 (at M=96 itself by 21–81%). Against the shipped exact M=84 row it lost 5.3% at 6144 × 4096, won 4.0% at
  256 × 6144 (that exact row is slower than the pad it shadows) and made no difference at 4096 × 1024. Time a row at
  every M that reaches it against the next padded row or the default backend before adding it.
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
  showed 2.0%; at (1, 1024, 1024) the full call (4.30 µs) already sits at that floor and a probe prices nothing. In
  hand-scheduled code (explicit `s_waitcnt`) also re-derive the pipeline waits after removing loads
  (`attribution.md` §2); that half was not measured.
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
  one kernel and on another lost 2–6% at M 64–112 (within 0.5% of the canonical kernel at M ≤ 32).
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
setup); otherwise `FlyDSL ?`.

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
- E27 [2026-10, gfx950, FlyDSL 0.3.2, N=3, ablation ladder, 3 pairs, the run's bench harness] splitting m 65–128 rows into two XCD-paired M-blocks gained +6.65% at m=112, +6.86% at m=96 and +1.66% at m=80 (the same kept change also retiled m=2732) (bf16 GEMM N 7168 × K 768)
- E28 [2026-10, gfx950, FlyDSL 0.3.2, N=?, ad hoc harness, flush not stated] two XCD-paired M-blocks (4,4,8,2,2) on the tuning run's other (skinny) kernel read 7.409 / 7.603 / 8.105 µs against 6.509 / 7.126 / 7.531 at m=80/96/112 (+13.8%, +6.7%, +7.6%) (bf16 GEMM N 7168 × K 768, tuning run)
- E29 [2026-10, gfx950, FlyDSL 0.3.2, N=3–6, per-kernel CUDA-graph timer (L2 flushed), alternating rounds in one process] base/variant time ratio of a 96-wide compute tile storing 72 columns: 0.9864–0.9942 at m ≤ 16, 1.0048–1.0706 at m ≥ 24; base against itself 0.9852–1.0099 (bf16 GEMM N 18432 × K 1536, tuning run)
- E33 [2026-08, gfx950, FlyDSL ?, aiter fork base f464f2bd1, N=?, graph, hot (one weight replayed)] a timing-only plain store in place of zero-C + spin + atomics: split-K 8 4.657 → 2.194 µs, split-K 4 4.180 → 2.664 (the reduction 1.5–2.5 µs); planes + last arriver with one counter per 128 B line: split-K 8 3.854 µs (2048x2048, M=1)
- E54 [2026-10, gfx950, FlyDSL 0.3.2, N=5, per-kernel CUDA-graph timer in process with the incumbent, median of 5] a tile's splits on one XCD with XCD-local scope: 18.34 vs 18.02, 18.73 vs 18.65, 21.25 vs 21.14 µs at m=48/64/96 (0.4–1.8% slower) (bf16 GEMM N 6016 × K 7168, tuning run)
- E55 [2026-10, gfx950, FlyDSL 0.3.2, N=2, the run's bench harness, single case, two pairs] XCD-local exchange flag off vs on: m=112 29.68 vs 31.53/31.52 µs, m=64 25.98 vs 26.48 (on lost 2–6%); m=32 23.21 vs 23.04, m=16 22.15 vs 21.83 (on gained 0.7%, 1.4%), but the flag-off build was itself slower than canonical (m=16 22.16 vs 21.87, m=32 23.23 vs 22.93) (bf16 GEMM N 8448 × K 7168, tuning run)
- E57 [2026-09, gfx950, FlyDSL 0.3.2, aiter fork base 5a11152e2, N=?, ?] racy split-K variants reported err 0.00000 on the fully co-resident grids (1,32 / 1,128 / 48,32)
- E58 [2026-09, gfx950, FlyDSL ?, aiter rev ?, N=?, "clean card", timer not stated] tile_n 16 / 32 added to aiter's FlyDSL catalog read 42.39 / 38.45 µs against 30.10 µs for its existing 64, which at 96 tiles ran split_k=2 (an N=6144 decode GEMM, M and K not stated)
- E59 [2026-10, gfx950, FlyDSL 0.3.2, N=?, medians of the run's bench harness; the run's own CUDA-graph replay timer for the separate-fold-kernel arm] cross-block split-K 8 on 32×256×64 tiles against the narrow-tile kernel: m=24 81.7 vs 88.7 µs, m=8 80.6 vs 82.9 µs (m=16 not compared), its fold in the launch: each split publishes a launch tag and polls flags, and the split that owns each fragment sums it; in an earlier candidate, with a separate fixed-order fp32 fold kernel, split 8 at m=24 90.4 µs against 87.8 for the narrow-tile kernel with a stagger of 1 tile per band (bf16 GEMM N 7168 × K 35840, tuning run)
- E66 [2026-08, gfx950, FlyDSL 0.3.2, N=?, graph, cold (B rotated over >= 512 MB)] with 2 stages the loop barrier drained vmcnt(0) every iteration; 2 → 4 stages at the winning tile 1.43× (o_proj (8,6144,16384))
- E67 [2026-08, gfx950, FlyDSL ?, aiter fork rev ?, N=?, graph, cold] t16x64x128 split-K 4, stages 2–7: 42.65 / 45.79 / 52.57 / 52.32 / 52.97 / 52.81 µs, the cliff where LDS per workgroup crosses 81920 B ((8,6144,16384))
- E68 [2026-08, gfx950, FlyDSL 0.3.2, N=?, graph, cold (B rotated over >= 512 MB)] b_to_lds=False: 76.528 vs 29.720 µs = 2.58×; the non-b_to_lds path asserts STAGES == 2, and STAGES=2 at the deployed t16x32x256 is +55% (o_proj (8,6144,16384))
- E69 [2026-10, gfx950, FlyDSL 0.3.2, N=?, the run's bench harness, single case; a second, local CUDA-event timer] A in a 3-set VGPR ring: 68.46 µs at m=112 and 64.12 at m=98 against 53.35 and 51.32 for A by LDS DMA (1.28×, 1.25×); a 2-set ring on the local timer 1.24–1.26× (bf16 GEMM N 20480 × K 7168, tuning run)
- E70 [2026-09, gfx950, FlyDSL 0.3.2, N=3, graph, cold (B rotated over >= 512 MB)] dropping the whole hot-loop ds_read + MFMA: 30.850 µs against bases 31.044/30.927/30.745 (o_proj (8,6144,16384))
- E71 [2026-08, gfx950, FlyDSL 0.3.2, N=2, graph, cold (B rotated over >= 512 MB), ABAB] nt on B: o_proj −9.5%, q_b −6.9%, qkv −4.4%, DSA −5.4% (the four GLM-5.2 decode shapes)
- E72 [2026-09, gfx950, FlyDSL 0.3.2, N=?, graph, cold (B rotated over >= 512 MB), five-policy palindrome] nt on B: 4.49–4.56 µs with it, 3.955–3.967 without (MoE router (64,256,6144), B 3.1 MB)
- E73 [2026-09, gfx950, FlyDSL 0.3.2, N=?, graph, cold (B rotated over >= 512 MB)] the M=8 gate row, one m-block, paid 6.3% for nt (4.077 vs 3.822 µs) (gate (8,128,6144))
- E74 [2026-09, gfx950, FlyDSL ?, aiter fork base 99a91e173, N=2, cold R=16 through tuned_gemm.gemm_a16w16, palindrome min-of-2] nt sc0 sc1 on B (cp1): +15.5% / +12.1% slower (kv_b verify cells, GLM-5.2 TP4/EP4)
- E75 [2026-10, gfx950, FlyDSL 0.3.2, N=5–6, per-kernel CUDA-graph timer, arms interleaved in one process] B load cache bits, aux=0 / sc0 / nt / sc1: m=1 13.86 / 13.89 / 15.87 / 15.71 µs, m=8 14.41 / 14.41 / 17.17 / 17.31 µs (bf16 GEMM N 163840 × K 256, tuning run)
- E76 [2026-09, gfx950, FlyDSL 0.3.2, aiter fork base 5a11152e2, N=?, aiter tuner run_perftest, rotated (cold)] b_cpol=1 alone took 24,38720 at tile_k 64 from 98.04 to 158.68 µs and 10,38720 at tile_k 128 from 152.76 to 83.45 µs (24,38720; 10,38720)
- E77 [2026-08, gfx950, FlyDSL 0.3.2, N=2, graph, cold (B rotated over >= 512 MB), ABAB] nt on A: 34.874/34.644 vs 33.289 µs = +4.5% (o_proj (8,6144,16384))
- E78 [2026-10, gfx950, FlyDSL 0.3.2, N=3, the run's bench harness, single case, warmup 3, 20 iterations, 2–3 pairs per case] nt (aux=2) on the C store against aux=0: m=8 9.704 vs 9.703 (tie), m=32 11.075 vs 10.954, m=96 15.33 vs 15.12 µs; m=893 49.53–49.57 vs 50.48–50.52 µs (bf16 GEMM N 7168 × K 3584, tuning run)
- E79 [2026-10, gfx950, FlyDSL 0.3.2, N=3–4, per-kernel CUDA-graph timer (1 GiB read flush before each call), 8 input sets, median of 3–4 repeats] A DMA issued before B on top of the nt-B kernel: m=98 17.595 → 16.992 µs (−3.4%), m=21 −0.9%, m=56 −0.4%, m=7 9.943 → 9.957 (+0.14%); at other m −0.038 to −0.173 µs, except m=14 +0.010 (bf16 GEMM N 3584 × K 7168, tuning run)
- E80 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the run's bench harness, single case, 3 warmup, 20 iterations] A's DMA before B's: within 0.1% of canonical at m=16, 64 and 112 (bf16 GEMM N 8448 × K 7168, tuning run)
- E81 [2026-10, gfx950, FlyDSL 0.3.2, N=3–7, per-kernel CUDA-graph timer (L2 flushed per call); warm = own graph replayed back to back] A before B on split rows: 1.5–2.5% faster warm; flushed, within ±0.3% at m=12–96 except m=80 20.10 vs 19.87 µs; m=893 72.58/72.75 vs 73.45/73.52, m=112 22.93/22.92 vs 23.09/23.06 µs (bf16 GEMM N 6016 × K 7168, tuning run)
- E82 [2026-08, gfx950, FlyDSL 0.3.2, N=2, graph, cold (B rotated over >= 512 MB), ABAB] K-start stagger: −8.6 / −2.9 / −3.2 / −5.5% per shape (the four GLM-5.2 decode shapes)
- E83 [2026-10, gfx950, FlyDSL 0.3.2, N=?, per-kernel CUDA-graph timer; the run's bench harness] stagger on split-K rows, variant vs incumbent: m=32 8.88 vs 8.76 µs up to m=112 13.00 vs 12.34 (+1.4% to +5.3%); the bench harness read m=112 13.31 vs 12.53 (+6.2%) (bf16 GEMM N 2112 × K 7168, tuning run)
- E84 [2026-10, gfx950, FlyDSL 0.3.2, N=?, timer not stated in that section (the record's other m=893 sections are warm L2)] split-K 4 at m=893: no rotation 46.82 µs, bid%LOOPS 52.55 µs (+12%) (bf16 GEMM N 2112 × K 7168, tuning run)
- E85 [2026-10, gfx950, FlyDSL 0.3.2, N=3–4, per-kernel CUDA-graph timer (flushed), 8 input sets] with B loaded sc0 nt, stagger 0 against stagger 3 on every split-K case: −0.238 to −0.468 µs at m=28–84, +0.020 at m=98 (bf16 GEMM N 3584 × K 7168, tuning run)
- E86 [2026-10, gfx950, FlyDSL 0.3.2, N=5–11, in-process per-kernel CUDA-graph timer, arms interleaved, median of 5–11 readings] K-start stagger R=1 / R=5 against off at m=48–112: +0.8% to +1.3% (m=64 7.728 / 7.715 vs 7.640 µs) (bf16 GEMM N 7168 × K 1536, tuning run)
- E87 [2026-10, gfx950, FlyDSL 0.3.2, N=?, the run's bench harness, single case, warmup 3, 20 iterations] K_STAGGER 0 at m=112: 60.7 µs against 54.1–54.5 for 3, 7 and 9 (+12%); on a fresh cache 58.80 vs 53.22 µs (+10.5%) (bf16 GEMM N 20480 × K 7168, tuning run: 256 workgroups, one M-block, split-K 1, B sc0 nt)
- E88 [2026-08, gfx950, FlyDSL 0.3.2, N=?, graph, cold (B rotated over >= 512 MB)] stagger stride kr3 30.284 µs, kr8 47.150 µs (gcd(8, 64) ≠ 1 collapses 192 blocks onto 8 starts) (o_proj (8,6144,16384), 64 k-iterations)
- E89 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the run's bench harness, single case, warmup 3, 20 iterations, against canonical in the same session] canonical with prefetch off at m=98: 10.04 µs against 9.47/9.49; the run's own ablation of the change was within noise (+0.20% mean, m=98 −3.3%) (bf16 GEMM N 7168 × K 1792, tuning run)
- E90 [2026-10, gfx950, FlyDSL 0.3.2, N=?, the run's bench harness, single case, shared GPU] prefetch workgroups at m=21: 6.18–6.26 µs against 6.13 without (bf16 GEMM N 7168 × K 1792, tuning run)
- E91 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the run's bench harness, single case, warmup 3, 20 iterations] fastest prefetch start tile per M: 26 at m=24, 27 at m=32 down to 19 at m=112, of 33 K-tiles (33 = K/block_k, computed); off was best at m=8 and 16 (bf16 GEMM N 7168 × K 4224, tuning run)
- E92 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the run's bench harness, single case, warmup 3, 20 iterations] at m=64, prefetch start 0 (off) 0.016432 ms, start 16 0.021571 ms (+31%) (bf16 GEMM N 7168 × K 4224, tuning run)
- E93 [2026-10, gfx950, FlyDSL 0.3.2, N=1, the run's bench harness, single case; the bench harness also rejected the source of the hooked build] on the split-K grid, base against prefetch starts 13 / 17 / 21: m=64 13.949 vs 25.564 / 16.433 / 13.97, m=112 17.693 vs 25.499 / 21.059 / 17.5 µs (the best start within ~1% of base) (bf16 GEMM N 7168 × K 4224, tuning run)
- E94 [2026-08, gfx950, FlyDSL ?, aiter fork base f464f2bd1, N=?, graph, hot (one weight replayed)] band-cyclic remap: xb1 mean 4.90 µs (3.89..6.06) → every band 2..24 3.62–3.72 µs, deterministic ((4,6144,2048))
- E95 [2026-08, gfx950, FlyDSL 0.3.2, N=2, graph, cold (B rotated over >= 512 MB)] every banded configuration below both base reads, ~−2.6% ((8,2624,6144))
- E96 [2026-09, gfx950, FlyDSL ?, aiter fork 2c71811b3, N=?, run_perftest rotate_args, palindromic order, same-binary control] xcd_band 2 worth −2.83% against a 0.13% noise floor (o_proj 6144x16384, M=1; commit 2c71811b3)
- E97 [2026-10, gfx950, FlyDSL 0.3.2, N=4–6, per-kernel CUDA-graph timer, arms interleaved in one process] runs of 8 tiles per XCD (g8) against plain order (g1) at m=5–10: 14.55 vs 14.92 µs at m=5 … 14.51 vs 14.94 at m=10 (1.4–2.9%) (bf16 GEMM N 163840 × K 256, tuning run)
- E98 [2026-10, gfx950, FlyDSL 0.3.2, N=3–4, per-kernel CUDA-graph timer, arms interleaved in one process] one contiguous slice per XCD: 16.45 vs 16.06 µs at m=14 and 16.92 vs 15.40 µs at m=12; runs of 8 tiles per XCD against plain order at m=1–4 on a shared output 14.18/14.26/14.33/14.75 vs 14.32/14.34/14.43/15.13 µs, at m=4 on fresh outputs 14.43 vs 15.13 (bf16 GEMM N 163840 × K 256, tuning run)
- E99 [2026-10, gfx950, FlyDSL 0.3.2, N=?, per-kernel CUDA-graph timer; the g8 base is taken from other lines of the same record] runs of 80 and 640 tiles at m=1/5/7/8: g=80 14.46/15.04/14.50/14.63 and g=640 15.27/16.30/15.24/15.41 µs against g8 13.88 (the run's HEAD at m=1)/14.45/14.23/14.39, g=80 +1.7 to +4.2%, g=640 +7.1 to +12.8% (bf16 GEMM N 163840 × K 256, tuning run)
- E100 [2026-09, gfx950, FlyDSL 0.3.2, N=3, graph, cold (B rotated over >= 512 MB), ABAB×3] kernarg preload: (8,6144,16384) 29.640/29.429/29.464 vs 29.970/29.655/29.587 µs (−0.5%); (8,16384,2048) −1.0%, (8,2624,6144) −0.6%, (8,4096,2048) −0.7% (the four GLM-5.2 decode shapes)
- E101 [2026-10, gfx950, FlyDSL 0.3.2, N=?, ablation ladder row marked recorded (the tuning run's paired timing at the keep decision), the run's bench harness] kernarg preload: +3.41% mean (lower bound +2.89%), +2.0% at m=98 to +4.3% at m=7 and 35, all 11 cases positive; kernel 5.9–10.8 µs (bf16 GEMM N 7168 × K 1792)
- E102 [2026-09, gfx950, FlyDSL 0.3.2, N=3, decode step, min of 4 runs, three scored runs] with preload the step scored 47.0522 / 47.0345 / 47.0057 against 46.8209, about +0.45% (GLM-5.2 decode step)
- E103 [2026-08, gfx950, FlyDSL 0.3.2, N=3, graph, cold (B rotated over >= 512 MB), ABAB×3] fetching only the real A rows (mr8): qkv 8.310/8.310/8.317 vs 8.567/8.435/8.432 µs (−1.5%); q_b 13.642/13.655/13.667 vs 12.585/12.302/12.307 (+11%) (qkv (8,2624,6144), q_b (8,16384,2048))
- E106 [2026-11, gfx950, FlyDSL 0.3.2, N=3 tries a case, the tuning run's stress test (CU-masked streams of 16/32/64/128 CUs, a second launch of the kernel beside it, eager and graph), outputs checked for NaN, summed over the tries, and against a reference] the tuning run's split-K kernel, whose splits polled flags and planes up to a cap and then wrote NaN: up to 4.7 M NaN at m=256 and m=512 and calls of up to 140 ms on 16 CUs; per mask, NaN at m=256 3151872 / 2340864 and at m=512 4276224 / 3158016 on 64 / 128 CUs (the stress test failed), and a spin build differed from the call alone at m=256 and m=512 on 16 and 64 CUs; the rewrite in which the last split to arrive at a launch-tagged counter folds: no NaN and no difference under every mask (0.71 ms on 16 CUs); the other K3 split-K GEMM's polled fold was right under the masks but once, in 2026-10, gave NaN at m=32 while another process shared the GPU (bf16 GEMM n6144 k16384, m=256 and 512)
- E107 [2026-11, gfx950, FlyDSL 0.3.2, N=2–6 interleaved rounds, the run's bench harness, the kernel before the wait-free commit against after] arrival fold against a fold in which every split waited and summed a share of the tile: m=1–16 within 0.1%, m=32 +0.6%, m=64 +1.8%, m=128 37.95 → 44.00 µs (+15.9%) on one GEMM; m=256 0.0551 → 0.0686 ms (+24.3%), m=512 0.0875 → 0.0947 (+8.3%) on the other; a pairwise tree of per-pair counters: m=128 43.79, m=256 0.0702, m=512 0.0959 (bf16 GEMM n6144 k16384, m=1–128 and m=256–512 lanes; another reading of the same two kernels, taken with the tree, is `wait_free_fold.md` E1 and E2)
- E108 [2026-10, gfx950, FlyDSL 0.3.2, N=5 readings per arm, per-kernel CUDA-graph timer (1 GiB flush per call), one process per set with a fresh FlyDSL cache, two GPUs; placement alone moved a case about ±1 µs between processes] per-block K start `(bid·R) mod loops` against none (B `sc0 nt`): GPU 3 m=1/2/4/8/16/32/64/128 32.98/33.10/31.89/32.71/33.09/33.81/38.28/43.91 against 34.93/36.85/34.81/35.50/36.28/35.99/39.77/48.71 µs; GPU 6 the same sign on every case, 2.4–5.5 µs; HBM read 202–244 MB per call with and without it, request stalls lower with it (bf16 GEMM n6144 k16384)
- E110 [2026-11, gfx950, Triton 3.8.0 (no FlyDSL kernel), N=4 runs, per-kernel CUDA-graph timer (Kineto) against the graph's wall clock; an independent measurement] a CUDA graph of 1–16 chained trivial kernels (each a 64-float load and store): wall-clock slope ~1.77 µs per added kernel; the timer's slope 4.05–4.08 µs per added kernel, with and without GPU_FORCE_QUEUE_PROFILING
- E111 [2026-11, gfx950, FlyDSL 0.3.2, N=?, per-kernel CUDA-graph timer (L2 flushed before each call), the run's own probe] an empty FlyDSL kernel, grids 1×64 to 448×256: 4.32–4.36 µs; the kernel at m=1: 4.235–4.254 µs (bf16 GEMM n7168 k512, tuning run)
- E112 [2026-11, gfx950, FlyDSL 0.3.2, N=2 runs per build, the run's bench harness (warmup 3, 20 iterations)] an empty FlyDSL kernel (128 threads, no kernarg preload) 4.316–4.335 µs at every m; the kernel at m=1/2/4: 4.206–4.258 (iteration-4 build) and 4.067–4.104 µs (final build) (bf16 GEMM n512 k4096, tuning run)
- E115 [2026-11, gfx950, FlyDSL 0.3.2, N=5–9 interleaved rounds, per-kernel CUDA-graph timer, medians against canon in the same run] split-K 4, every split of a tile on one XCD: the arm called LOCAL, XCD-local aux 0 / 1 (correct; which accesses it changed is not written) 4.522 / 4.522 µs at m=64 and 5.181 / 5.180 at m=128 against aux 17 (sc0 sc1) 4.427 / 4.968; store at aux 17, loads at aux 0 / 1: m=64 4.424 / 4.418 against canon 4.420, m=128 4.951 / 4.960 against 4.973; aux 0 against 17 on the read-back loads only, m=128: 5.275–5.288 against 5.299–5.314 (bf16 GEMM n128 k6144, tuning run)
- E116 [2026-11, gfx950, FlyDSL 0.3.2, N=1 ablation per run, ablation ladder (paired, one-sided 95% bounds) on the per-kernel CUDA-graph timer; start = torch.matmul, dispatched library kernel not recorded] first kept change against the start, mean gain [lower bound]: n64 k4096 +84.86% [+80.56]; n2048 k2048 +49.72% [+47.32]; n28672 k512 +25.45% [+24.90] (m ≤ 32 only); n3584 k512 +7.84% [+5.25]; n4096 k2048 +52.60% [+52.48]; n6144 k1536 +48.46% [+48.25]; n6144 k4096 +40.44% [+40.41]; n6144 k6144 +9.01% [+8.99] (m ≤ 16 only); n1024 k7168 +61.63% [+61.56]; n128 k6144 +114.94% [+111.99]; n2048 k7168 +27.73% [+27.59] (m ≤ 32 only); n512 k4096 +29.91% [+29.46]; n64 k7168 +85.70% [+78.60]; n7168 k512 +17.19% [+15.78]; per m, the same first rows read n512 k4096 m=64 −7.68% and n6144 k4096 m=128 −3.78% (full-K MFMA tiles at m=128); the n28672 k512 first kept change ran (waves, ns, halves, a_direct, packed) (8,1,1,1,1) at m=1, (1,2,2,0,1) at m 2–16 and (2,2,4,0,1) at m=32, wave w owning K slice w % waves (kernel structure from each run's final kernel docstring)
- E117 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the run's own probe with L2 cold, same run; ablation ladder for m=64/128] m=32: split-K 4 with a fold launch 18.41 / 18.40 µs against the one-launch strip kernel 16.49 (torch 16.92); warm, the split had won (14.42 against 15.63); the strip at m=64 against torch 21.78–22.15 against 20.81–20.85; the ladder row adding split-K 4 + fold launch where torch had run: m=64 +7.3%, m=128 +27.4% (bf16 GEMM n6144 k6144, tuning run)
- E118 [2026-11, gfx950, FlyDSL 0.3.2, N=4–8 readings per arm, in-process probes on the per-kernel CUDA-graph timer; n2048 k2048 also its own 20-call graph harness without L2 flush and the bench harness] n4096 k2048 (canonical 8 waves; ratio canonical/arm): 4 waves m=8 1.0391, m=16 1.0437; 2 waves m=8 1.0361, m=16 1.0263; n6144 k1536, m ≤ 8 on two waves (no split, A first) against four waves splitting K 2 ways ((1,2,2)): m=1 4.51 against 4.529, m=4 4.648 against 4.68, m=8 4.727 against 4.775; that run's bench harness read m=8 between 4.74 and 5.00 from run to run; the run's final kernel's m ≤ 8 row is the two-wave one; n2048 k2048 skw8 4 against 8 waves: m=8 2.503 against 2.677 (no flush), the bench harness m=1 4.273 against 4.325, m=8 4.442 against 4.487; 2 waves m=1 +1.9%, m=8 −0.2% (output not bitwise equal), 1 wave m=1 +2.2%, m=8 +4.2%
- E119 [2026-11, gfx950, FlyDSL 0.3.2, N=? (n512: best of 5–7 replays; n2048: median of 5, one reading per configuration), n512: the run's standalone graph harness with L2 warm; n2048: per-kernel CUDA-graph timer, L2 flushed] n512 k4096 tiles (16,4,8), R=4, at m=64: 8 waves 6.08, 4 waves 5.06, 2 waves 4.45–4.53 µs; tiles (8,4,8), R=4, at m=32: 4.22 / 3.66 / 3.49, 1 wave 3.83; n2048 k7168 split 4: m=16 (1,16,32,4,6) 7.80, (2,16,32,4,4) 7.98, (1,16,32,4,4) 8.46 against (4,16,32,4,3) 8.07 and (4,16,32,4,4) 8.09, every 4-wave configuration 8.07–10.16; m=32 (1,32,32,4,6) 8.55, (2,32,32,4,6) 8.66 against (4,32,32,4,2/3/4) 9.20–9.40, every 4-wave configuration 9.20–11.16
- E120 [2026-11, gfx950, FlyDSL 0.3.2, N=4–6 alternating rounds, per-kernel CUDA-graph timer probe in one process against canonical] loop compute removed (anchor probe, wrong output; whether the loads stayed live is not recorded): m=128 8.010 → 7.392, m=64 6.409 → 6.173, m=32 5.403 → 5.292, m=1 4.514 → 4.445 µs (bf16 GEMM n6144 k1536, tuning run)
- E121 [2026-11, gfx950, FlyDSL 0.3.2, N=10 replays, the run's own CUDA-graph script (40 calls per replay over 8 B tensors, median of 10 replays; up to ~0.3 µs between reruns)] band (7,1), wrong output by design: unmodified m=64 8.759, m=128 11.864; no MFMA loop 2.865 / 4.390; row-owner kernel at m=128: full 10.626, no MFMA 8.425 µs (bf16 GEMM n28672 k512, tuning run)
- E122 [2026-11, gfx950, FlyDSL 0.3.2, N=4–9 readings or rounds per arm, in-process probes on the per-kernel CUDA-graph timer (n6144 k6144: same-process Kineto, cold), each against the LDS kernel in the same run] A and B straight to VGPRs: n4096 k2048, kernel without LDS rings, canonical/arm 0.5866–0.8839 at m=1, 16, 32; n6144 k4096 register path at m=128 29.82 and 29.94 against 18.05 µs; A alone: n2048 k2048 +19.4% to +35.2% at m=64–128; n6144 k1536 at m=128 10.69–11.53 against DMA-path controls 8.07–8.27, at m=1 4.61 (lookahead 8) against 4.49/4.53 and at m=8 5.58 (lookahead 4) against 4.94; n6144 k6144 at m=32 18.58 against 16.08; K streamed through register stages in four of the five (n2048: A per line behind vmcnt waits; n6144 k1536: lookahead 2–8; n6144 k6144: a 3-deep ring; n6144 k4096: 5 or 8 stages), the n4096 record does not say
- E123 [2026-11, gfx950, FlyDSL 0.3.2, N=?, per-kernel CUDA-graph timer (L2 flushed before every call), sweeps] m=1: GEMV (A and B buffer-loaded to registers, one output column per wave) 4.48 against the per-wave LDS-ring kernel skw(4,4,8) 5.02; m=2: multi-row GEMV 4.89 against 5.13; m=4: 7.32 against 5.13 (bf16 GEMM n1024 k7168, tuning run)
- E124 [2026-11, gfx950, FlyDSL 0.3.2, N=1 ablation ladder; the run's own CUDA-graph script for the cross-kernel times] band kernel (each wave's B columns over the whole K in VGPRs, A staged once in LDS): m=32 +7.3% over the skinny split-K kernel, m=64 +10.8% over torch; row-owner kernel (A rows in VGPRs, B through LDS) against the band: m=64 7.287 / 7.418 against 7.830 / 7.937, m=32 7.068 / 7.084 against 6.447 / 6.414 µs (bf16 GEMM n28672 k512, tuning run)
- E125 [2026-11, gfx950, FlyDSL 0.3.2, N=7 readings per configuration, per-kernel CUDA-graph timer (L2 flushed before each call), the run's own harness] m=16: two 8-row M-blocks, 8-column tiles (W=4, R=6) 6.540 against one 16-row M-block, 4-column tiles (4,4,8) 7.61; m=32: four 8-row M-blocks, 16-column tiles (R=6) 8.205 against two 16-row M-blocks, 8-column tiles (4,8,6) 8.167, 256 workgroups both; m=8: (4,8,6,16,8,(1,1)), one 8-row M-block, 8-column tiles, K-start rotation, 128 workgroups, 6.635 against (4,4,6) on 256 workgroups 5.793 µs; grid = ceil(m / rows per M-block) × N / tile columns (bf16 GEMM n1024 k7168, tuning run)
- E126 [2026-11, gfx950, FlyDSL 0.3.2, N=? (best of 5–7 replays), the run's standalone graph harness, L2 warm] 8 waves, R=8: m=64 tiles (16,4,8) 5.43 against (32,2,8) 7.97; m=32 (8,4,8) 4.00 against (16,2,8) 5.27 µs; (TM, M-blocks, TN), grid = 512/TN × M-blocks (bf16 GEMM n512 k4096, tuning run)
- E127 [2026-11, gfx950, FlyDSL 0.3.2, N=7 readings per configuration, per-kernel CUDA-graph timer (L2 flushed before each call), the run's own harness] K-line start of each workgroup through the DMA soffset, 28 lines per wave: per block (pid · 1) mod 28: m=16 6.115, m=32 7.376, m=64 8.579 against none 6.538 / 8.166 / 9.909; grouped ((pid // 8) · R) mod 28: m=16 6.099, m=32 7.479, m=64 8.542 (R=13); (7, 8): m=16 6.625, m=32 8.241; m=4: every rotation 5.27–5.34 against 5.246; m=8: rotations 5.86–6.01 against the best unrotated configuration 5.793 (incumbent 5.985); the run's final kernel uses R=1 at m 16–64 (bf16 GEMM n1024 k7168, tuning run)
- E128 [2026-11, gfx950, FlyDSL 0.3.2, N=1–2 runs, the run's bench harness (n6144 k4096; fresh FlyDSL cache), same-process paired graph timing (n6144 k6144), per-kernel CUDA-graph timer ratios canonical/arm (n4096 k2048); one ablation ladder] n6144 k4096 (strip kernel copied from the final K=16384 kernel): G=1/R=1 m=1 10.93, m=16 11.21 (each sweep in its own process) against the reference run's 9.01 / 9.58 for G=32; the ladder row turning the per-strip stagger off at m ≤ 16 (with longer K blocks for m ≤ 64 in the same row): m=1 +14.2%, m=4 +13.6%, m=16 +13.2%, m=2 −2.3%, m=8 −2.0%; n6144 k6144 m=1: none 14.41, bid mod K 13.23, bid >> 3 12.99; bid mod K against bid >> 3: m=2 13.68 / 13.69, m=4 13.24 / 13.08, m=8 13.07 / 13.06, m=16 13.56 / 13.44, m=32: 16.52 against 16.09 µs; n4096 k2048 per-block term alone, (3,0) against (3,1): 0.9621 at m=16, 0.9634 at m=8
- E129 [2026-11, gfx950, FlyDSL 0.3.2, N=1 ablation; probes: median of 15 readings, per-kernel CUDA-graph timer, FlyDSL cache cleared per arm] ladder row adding grouped starts ((index >> log2 G) · R) & (loops − 1): +6.15% [+6.11, +6.18], 8 up / 0 down, m=128 +12.4%; XCD-major strips with the K-start groups still on block index at m=8: 10.212 against 9.87; both XCD-major: m=8 (G=32) R=4 9.72, R=1 9.666, G=64 R=7 9.632, m=1 (G=32) R=4 8.737, R=1 8.975, R=3 8.936 against 8.936; m=4 R=4 8.926, R=1 9.264, R=3 9.266 against 9.045 µs (bf16 GEMM n6144 k4096, tuning run)
- E130 [2026-11, gfx950, FlyDSL 0.3.2, N=1 ablation per run, ablation ladder; final kernel source] n6144 k1536: start_tile ((band // 8) · stagger) % tiles, stagger 7 at m 17–95, 11 at m ≥ 96 (kept with an earlier L2 prefetch: +3.22% [+3.01, +3.44]); n6144 k6144: kstart = (bid >> 3) % K_LOOPS (kept with a retuned table: +6.89% [+6.84, +6.94]); n4096 k2048: (band · s0 + (band >> 3) · s1) & (tiles − 1): +2.19% [+2.04, +2.34], 8 up / 0 down; n2048 k2048: K-line rotation 2 · m_tile + 3 · n_group: +6.25% [+3.63, +8.88], m=64 +10.9%, m=128 +15.7% (the row also read +2.9 to +4.7% at m ≤ 32, where the rotation is off); there, keyed on the B-tile group +3.9% / +2.6% slower and on pid >> 3 3.9% / 3.6% faster than that run's canonical kernel at m=128 / 64 (the record does not say which canonical these races used)
- E131 [2026-11, gfx950, FlyDSL 0.3.2, N=7 readings per configuration, per-kernel CUDA-graph timer via the run's config probe, interleaved] m=16: canonical row with stagger 5 / 7 5.19 / 5.18 against 5.14; m=8: stagger 7 with no prefetch 5.12 against 5.04 µs (bf16 GEMM n6144 k1536, tuning run)
- E133 [2026-11, gfx950, FlyDSL 0.3.2, N=2–9 readings or rounds, in-process probes: same-process Kineto, cold (k6144), per-kernel CUDA-graph timer (k4096, k2048, k1536)] dropping nt from sc0 nt on B: n6144 k6144 m=1/2/8/32 13.98 / 14.1 / 14.4 / 17.34 against 12.78 / 13.6 / 13.92 / 16.48 (with K start bid >> 3); before that start, at (512,3,4), five policies 15.64–15.66 / 16.07–16.09; n6144 k4096 m=128: sc0 18.45, none 18.44, nt 18.05, against sc0 nt 18.05; n4096 k2048: "", sc1, sc0 sc1 against nt, ratios 0.993–1.005 at m=1, 16, 32, 64, 128; n6144 k1536 m=128: "" 8.005, sc1 8.015 against nt 7.961
- E134 [2026-11, gfx950, FlyDSL 0.3.2, N=?, the run's bench harness (n28672); per-kernel CUDA-graph timer, L2 flushed, 3–6 readings (n7168)] n28672 k512 skinny-kernel B-load aux 2, 3, 16, 17, 18 against 0: m=1 7.03–7.16 against 6.315, m=2 7.36–7.39 against 6.649, m=8 7.51–7.57 against 6.387, m=16 7.71–7.74 against 6.570; n7168 k512 m=128 A and B DMA bits nt 5.99–6.07, sc0 nt 6.00–6.09 against sc0 5.06–5.10 µs
- E135 [2026-11, gfx950, FlyDSL 0.3.2, N=5 rounds, in-process per-kernel CUDA-graph timer] nt on every fill load (A and B DMA): +33.6% at m=128, +28.2% at m=64 (bf16 GEMM n2048 k2048, tuning run)
- E136 [2026-11, gfx950, FlyDSL 0.3.2, N=2–4, per-kernel CUDA-graph timer (n6144, median of 9, twice); one process, 4 alternating rounds of 10 graph readings (n512)] n6144 k4096 m=32 A policy nt 11.27 against none 10.95; n512 k4096 m=64 a_aux 2 (nt) 6.87, b_aux 2 5.18, against 4.914–4.921 µs
- E137 [2026-11, gfx950, FlyDSL 0.3.2, N=6 rounds, per-kernel CUDA-graph timer, rounds shuffled in one process] nt on A only / B only / both, means over 8 m: 4.2117 / 4.2494 / 4.2589 against 4.2271; in an earlier run of the same iteration a separately compiled copy of c0 4.2277 against 4.2208; m=128 A only 4.189 against 4.258 µs; the change was not kept (bf16 GEMM n64 k4096, tuning run)
- E138 [2026-11, gfx950, FlyDSL 0.3.2, N=1 ablation (n1024); in-process A/B on the per-kernel CUDA-graph timer, 4–6 rounds (n2048, n7168, n3584)] n1024 k7168: +2.68% [+2.46, +2.89], 7 up / 1 down, kernarg_preload_length 2 (A's pointer only); n2048 k2048 no preload → preload: m=64 5.443 → 5.176, m=128 6.508 → 6.255, m=16 4.367 → 4.395; skw8 at m ≤ 8 the bench harness 4.45–4.47 against 4.29, in-process 4.226 against 4.246; n7168 k512 pointer arguments, preload 0 → 6: m=16 4.206 → 4.242, m=32 4.189 → 4.248, m=128 4.872 → 4.660; n3584 k512 m=1 4.228 → 4.123 in run 1, 4.216 → 4.337 in run 2 (n7168 k512 final kernel, no `amdgpu-kernarg-preload-count`)
- E139 [2026-11, gfx950, FlyDSL 0.3.2, N=7 readings per configuration, per-kernel CUDA-graph timer via the run's config probe, interleaved; 12 K-tiles of 128] first prefetched tile: m=64 (stagger 5) pf 6 / 5 / 4 / 3 / 8: 6.72 / 6.49 / 6.67 / 6.98 / 7.00; pf 7 (stagger 0) 7.07 against off 7.57; m=128 (stagger 11) pf 6 / 5 / 4 / 3 / 2: 8.81 / 8.62 / 8.37 / 8.47 / 8.67; m=32 (stagger 7) pf 10 / 8 / 7 / 6 / 5 / 4: 5.77 / 5.69 / 5.56 / 5.50 / 5.61 / 5.82; m=16: pf 9 row 5.08, pf 6 / 5 / 4 (stagger 7) 5.12 / 5.47 / 5.95; final kernel: off at m ≤ 8, pf 9 / 6 / 5 / 4 at m 9–16 / 17–32 / 33–95 / ≥ 96 (the pf 9 row is the m=32 row timed at m=16) (bf16 GEMM n6144 k1536, tuning run)
- E140 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, torch 2.11.0+rocm10.0.0, N=9 rounds of 5 graph replays; graphs of 40 calls on one weight] the fastest correct GEMM per point 3.613–5.672 µs per call against 1.879–1.888 µs per 1-element `add_` node timed beside it: node share 0.333–0.521 (bf16 GEMM, M 1, 4, 8, 16, five (N, K) from (1024, 1024) to (2048, 4096), 2–16 MiB; `torch` linear, aiter `gemm_a16w16` and aiter FlyDSL split-K HGEMM)
- E142 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=9 rounds of 7 graph replays; B cold (≥ 640 MiB of copies rotated)] aiter's split-K HGEMM at M=8, B row-major (N, K) through LDS, one knob per series, t16x64 and t16x32 tiles on four (N, K) with K 7168–16384. TILE_K at 2 stages: the better of 64 and 128 took 1.17–1.46× the time of 256; 512 against 256 1.9–7.5% faster on grids of 128–256 workgroups (one per CU), 18.6–34.1% slower on 384–768; best of 2–4 stages (t16x64), 128 × 4 16.64 and 14.88 µs against 256 × 3 16.75 and 15.40 at (N, K) (2048, 16384) and (4096, 7168). STAGES, 8 tiles: 2 → 3 −3.6% to −25.4% on 5, −1.2% on one, +2.9% and +10.1% on two; a later step that left fewer workgroups resident than the grid +3.0% to +24.8%, every other within ±1.3% (aiter split-K HGEMM, bf16)
- E143 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=10–11 paired rounds; CUDA graphs rotating copies of B (cold) or on one B (hot)] tuned bf16 FlyDSL kernels, one knob changed, outputs bitwise equal. `nt` on the C store, N=7168, K 3584 and 1792: a fresh C each call −3.50% to −4.45% at m 96–112, within 0.3% at m 8–16; the same C every call +0.52% to +4.28% at m 32–98. Prefetch workgroups, N=7168, K=1792: off, cold, +8.4% to +12.7% at m 56–98; first prefetched tile 7, 10 or 13 of 14 against none, cold, +1.2% to +76.1% at m 7 and 14; hot, tile 7 or 10 −8.3% to −15.7% at m 7 and 21. B's DMA first against A's first (per-kernel CUDA-graph timer, 1 GiB read before each call): the final N 3584 × K 7168 kernel at m 21–98 −0.17% to +0.43%; at (N, K) (2048, 7168) −0.42% and −0.47% at m 70 and 98
- E144 [2026-11, gfx950 (MI355X), HIP 7.15, N=2048 wave instances per path, size and mask, LDS compared word by word] one LDS DMA per wave under a partial exec mask, wave-uniform M0: `buffer_load_dword`, `_dwordx3` and `_dwordx4` with `lds` and `global_load_lds_dword`, `_dwordx3` and `_dwordx4` put every active lane's data at the M0 base + its lane offset and left inactive lanes' slots unchanged; with M0 = `readfirstlane` of a per-lane LDS address, every mask without lane 0 shifted the whole wave's data (probe kernel)
- E146 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=10 rounds, median of per-round ratios, A/A threshold ≥ 0.3%; cold: per-kernel CUDA-graph timer with 1 GiB read before each call; reused: a graph of 20 calls on the same B] two LDS-DMA skinny bf16 kernels, only the cache bits of B's DMA changed (six policies, outputs bitwise equal), 8 points with B 2–128 MiB: cold, `nt` within 0.18% of the best policy at all 8; reused, `nt` faster than none at no point, 23.38 → 28.68 µs at 128 MiB, m=56 (the N 3584 × K 7168 kernel at three N × K, the N 6144 × K 1536 kernel)
- E147 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=200 rounds, one process, the two builds alternating every round, a 1 GiB write before each call, CUDA-event time per call, median per build] the B load `buffer_load_dwordx4 … offen nt lds` of a column-strip kernel against the same kernel with ` nt` removed from that line: m=1/2/4/8/16 8.60 / 8.60 / 8.68 / 8.74 / 8.76 µs against 14.54 / 14.56 / 14.56 / 14.60 / 14.56; outputs bitwise equal at every m (bf16 GEMM n28672 k512)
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
- E176 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] hand-written FlyDSL arrival-counter split-K kernel, a tile's splits on different XCDs, partial format the only knob, 24-bit packed / fp32 / bf16 folded in fp32: m=16 split-K 8 5.217 / 5.136 / 5.112 µs; m=64 split-K 8 7.345 / 7.363 / 7.260 (24-bit against bf16: the two GPUs named different winners); m=128 split-K 8 8.760 / 9.075 / 8.204; m=256 split-K 4 11.968 / 12.116 / 11.688; A/A control 0.9992; output SNR 47–50 dB in every arm (bf16 GEMM, N=896, K=7168) check: checks/gemm__small_m__04_4_split_k/check_4.py
- E177 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] the kernel of E176, 24-bit partials, plane stores and loads at `sc1` against `sc0 sc1` (20 → 2 `sc0 sc1` accesses in the ISA): m=16 5.216 against 5.217 µs, m=64 7.344 against 7.345, m=128 8.758 against 8.760, m=256 11.968 against 11.968 (ratios 0.9999–1.0003); outputs at `sc1` correct, 47–50 dB SNR (bf16 GEMM, N=896, K=7168, splits of a tile on different XCDs) check: checks/gemm__small_m__04_4_split_k/check_4.py
- E178 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, graph timer, B cold (the cache flushed before every call), run again on a second GPU] aiter's HGEMM, two waves along N (w1x2x1) against along K with an LDS reduction (w1x1x2), all else fixed: (8, 16384, 2048) 16×64×128 4 stages split-K 1 15.104 against 15.242 µs, SNR 95.31 against 50.86 dB; (8, 6144, 16384) 16×64×256 split-K 4 46.187 against 46.322, 49.03 against 47.97 dB; (1, 2048, 7168) 16×32×256 split-K 4 7.944 against 7.935, 45.93 against 45.72 dB; (64, 4096, 7168) 64×64×128 split-K 1 36.676 against 36.367, 84.22 against 50.86 dB; every time ratio within 0.9% (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_4.py
- E179 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, graph timer, B cold (the cache flushed before every call), run again on a second GPU] aiter's HGEMM, 4 stages, wave count the only knob. 48×96×64, 3 against 2 N-waves: (16, 6144, 7168) 35.751 against 36.870 µs; (80, 6144, 7168) 38.780 against 39.354; (96, 6144, 7168) 40.949 against 41.334 (the two GPUs named different winners); (112, 6144, 7168) 37.041 against 38.382; (96, 2304, 1536) 10.645 against 10.908; (96, 1536, 7168) 38.219 against 38.774. 96×96×64, 6 (2 × 3) against 4 (2 × 2) waves: (96, 6144, 7168) 53.037 against 52.841; (96, 2304, 1536) 13.913 against 14.300; (96, 1536, 7168) 50.765 against 50.736 (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_4.py
- E180 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, graph timer, B cold (the cache flushed before every call), run again on a second GPU] aiter's split-K HGEMM, B row-major (N, K) through LDS, `block_k` × stages the only knob, block_k 256 / 128 / 64 / 512 at 2 stages: (8, 2048, 16384) 16×64 split-K 4, 128 workgroups 21.670 / 27.880 / 45.935 / 24.920 µs; (8, 4096, 7168) 16×64 split-K 4, 256 workgroups 14.295 / 15.480 / 22.049 / 16.620; (8, 6144, 16384) 16×32 split-K 4, 768 workgroups 39.593 / 49.685 / 50.679 / 45.922; (8, 16384, 2048) 16×64 split-K 1, 256 workgroups 15.682 / 16.436 / – / 17.748; (64, 4096, 7168) 16×64 split-K 4, 1024 workgroups 25.577 / 22.648 / – / 43.969. 128 × 4 against 256 × 3: 17.363 against 17.320 at (8, 2048, 16384), 12.548 against 12.944 at (8, 4096, 7168); 128 × 6 against 256 × 4 at (8, 16384, 2048) 15.054 against 14.876; SNR 48.9–49.1 dB in every arm (95.3 at K=2048) (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_1.py
- E181 [2026-11, gfx950 (MI355X), aiter 0.1.30, FlyDSL 0.5.0, N=3, graph timer, B cold (the cache flushed before every call), run again on a second GPU] aiter's split-K HGEMM, stages the only knob: (8, 6144, 16384) 16×32×256 split-K 4, 768 workgroups, 2 / 3 / 4 stages (LDS 49152 / 73728 / 98304 B, 3 / 2 / 1 workgroups a CU) 39.595 / 43.635 / 42.493 µs; (64, 4096, 7168) 16×64×128 split-K 4, 1024 workgroups, 2 / 3 stages (40960 / 61440 B, 4 / 2 a CU) 22.660 / 25.360 µs (bf16 GEMM) check: checks/gemm__small_m__05_5_tile_warps_and_pipeline/check_1.py
