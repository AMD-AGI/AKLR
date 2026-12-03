---
title: "GEMM — per-shape autotune that cannot regress, and a launch path that costs nothing"
kind: method
lever: gemm_autotune
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, mxfp4, mxfp8, bf16]
regimes: [large-M, cuda-graph]
flydsl: 0.3.2
basis: measured N=3 (graph timer with the cache flushed, every check run again on a second GPU); the §2 margin, list-order, stability and deployment-M bullets marked E2-E7, E15, E17, E18 and the Unverified records rest on field records, each with its N under Evidence
sources:
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_fp8_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp4_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/gemm/gemm_mxfp8_kernel.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/utils/gemm_helper.py
  - AMD-AGI/Primus-Turbo@7615a5a2:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py
  - cases/dsa_sparse_mla_8_heads.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fused_moe_interleave_swiglu_hidden7168.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/mhc_fused_post_pre.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_sparse_fp8_kv_pool.md
---

# Per-shape autotune and the launch path

> No single GEMM configuration is best across shapes. Two loop designs, tile shapes, L2 bands, store
> policy and split-K all change sign between shapes (`mainloop.md` §1,
> `epilogue.md` §5). Turbo's dense GEMMs therefore race a short candidate list on the first call
> for each shape and cache the winner.
> "FP8", "FP4", "MX8" and "GH" are the files under
> `primus_turbo/flydsl/{gemm,utils}` at Primus-Turbo main `7615a5a2`. Numbers marked `*(field, E<n>)*` are
> measured values; their conditions are listed under Evidence at the end. Use them for direction and order of
> magnitude, not as targets.

In FlyDSL: `../flydsl/gemm.md` § autotune Per-shape autotune and the launch path.

## Route here when
- You are adding a configuration axis, or a second kernel design, behind one entry point.
- A benchmark gives a bimodal result for one shape across runs.
- Host launch time shows up next to a short kernel, or a kernel behaves differently under CUDA-graph capture.

## 1. The first-call race (FP8 `_dense_race`, :3040)

For each candidate `(cfg, factory)`:
1. Build it. Run it once on scratch output. Drop it if it raises, or if the first 1024 outputs are not
   finite. A geometry that does not hold for the shape simply leaves the race.
2. Run 200 throwaway launches of the first candidate in the list (the one timed first), so the clock is up before anything is timed
   (`_PICK_RAMP_ITERS`, FP8:80).
3. Time every candidate over forward and reversed passes, three round trips, and keep each candidate's
   minimum (`_pick_dense_candidate`, FP8:3067). This fixed forward-plus-reversed order keeps the first
   candidate at both ends of every pass and the last candidate at the turn, twice in a row. With three or
   more candidates whose times sit within the slot effect, shuffle the order on each pass instead
   (`measurement.md` §2).
4. Cache the winner per static shape key. Call `torch.cuda.empty_cache()` to release the race buffers.

**Keep the race: a static plan tuned on the scored shapes can be right on all of them and wrong off them.**
*(field, E1)* On a FlyDSL per-token fp8 GEMM whose static plan (an m-threshold table of tiles) was tuned at
n 6288, k 7168, the plan was the fastest of its own builder's candidates (8-wave tiles of 256 and 208 rows, one
launch over the whole m) at its scored m 4096 and 8192, where the other tile took 1.09× and 1.08× its time, and
no slower at three shapes off the scored set (n 22016 k 4096 m 4096, n 4096 k 8192 m 11008, n 1024 k 8192
m 2048). At n 4096 k 11008 m 4096 it took 1.46× the time of the 256-row tile it could have chosen (170.4 against
117.0 µs). No tile height wins across N and K at m 2048–4096: the plan's 208-row tile is the faster one at
n 1024 k 8192 m 2048 (the 256-row tile takes 1.12× its time, 70.6 against 63.2 µs) and at n 6288 m 4096, and the
slower one at n 4096 k 11008. Count each candidate's workgroups against the 256 CUs (estimated, with 256-column tiles):
at n 4096 m 4096 the 256-row tile makes 16 × 16 = 256 workgroups, one full wave, and the 208-row tile
20 × 16 = 320, a second wave a quarter full; at n 6288 m 4096 they make 400 and 500. Where those counts
differ in how full the last wave is, a fixed plan is a guess. So race the short list per shape on the first
call, or, if a model replaces the race, time every candidate against the model's pick on shapes outside the
scoring set, varying N and K as well as m, before shipping it.

## 2. Never regress: the incumbent first, challengers win by a margin

- List the heuristic or incumbent configuration first, and adopt a challenger only when it wins by more than
  the race's own A-vs-A spread: race the incumbent against itself, after idle and after load, and take the
  largest gap. *(field, E20)* On hipBLASLt GEMMs (bf16 4096×4096×4096 and 8192×4096×4096, fp8
  32768×2880×5120), a race in fixed order that keeps each candidate's minimum over 8 reps of 20 launches adopted
  an identical challenger at a 0.5% margin in 25–50% of races with one challenger and 50–75% with three, though
  the head slot itself read no difference (under 2%) against slot 2; a palindrome race, `(base, cand, cand,
  base)` × 8 in one window, adopted none at 1.5%. Timing the base first in its own window right after idle is
  the worst ruler: the identical candidate read 0.878×, 0.929× and 0.953× the base's time at those three shapes
  and was adopted at 1.5% in every race; the same race after load read no difference and adopted none. How
  large that bias is differs by shape and GPU, so measure your own race's before choosing a margin. Turbo's
  margins:
  - whole-loop depth: 2% (`_WL_MARGIN = 1.02`, FP4:3274);
  - speculative swizzles: 0.5% (`_SWZ_MARGIN = 1.005`, FP4:3278). *(field, E15)* With the race's fixed
    candidate order and minimum over 8 reps (FP4:3261-3273), one replay on one MXFP4 shape gave the
    first-listed candidate a 2.3–2.4% discount; an A-vs-A replay of the same timing on hipBLASLt bf16 and fp8
    GEMMs found at most 0.4%, with single races from −2.4% to +2.1% *(field, E17)*, so measure your own race's
    head-slot bias and noise before trusting a margin;
  - split-K arms: 1% (`_race_mxfp4_ksplit(margin=0.99)`, FP4:3557);
  - MXFP8 C-store policy and split: 1% (MX8:973-976).
  These are the constants Turbo ships; its source records no measurement behind them. Derive your own
  margin from your race's spread.
- **Pure tile-order changes keep the result bit for bit when one workgroup reduces each output tile whole**, so
  such a swizzle candidate needs no correctness re-check (a bijection on tile ids, FP4:3186-3187).
  *(field, E21)* On a FlyDSL per-token fp8 GEMM (n 6288, k 7168, 8-wave 256×256 tile), xcd_swizzle 0, 1, 4 and
  16 gave output bitwise equal to xcd_swizzle 8 at m 2048, 4096 and 8192. Where partial sums of one tile meet
  through atomics or a fold in arrival order (split-K, stream-K), the tile order changes the order of the sum:
  re-check those; that case was not tested.
- **Every extra candidate is another draw from the race's noise.** Add the margin before widening the
  list. *(field, E2)* One candidate added without a margin cost 0.19% of a 12-shape score in one read, and
  one shape (FC2_wgrad) fell from 1.005 to 0.993 of the reference's throughput.
- **The first list entry is a decision.** With a margin above the race's A-vs-A spread, a challenger that wins
  by less than the margin does not land, so the head keeps every near-tie; with a margin inside the spread
  (0.5% in the fixed-order race above, *(field, E20)*), sub-margin challengers land at random. Which arm is best
  moves with the shape. *(field, E21)* On the FlyDSL fp8 GEMM at n 6288, k 7168, xcd_swizzle 4 took 0.980× the
  time of swizzle 8 at m 2048 (68.4 against 70.0 µs; a gain this small can differ by GPU, time it at your own
  shape before relying on it), and the two were no different (under 2%) at m 4096 and 8192. The grid at m 2048
  is 8 × 25 = 200 workgroups (estimated), fewer than the 256 CUs; at m 4096 and 8192 it is 400 and 800. The
  tile order still costs time even where it cannot change the result: launch order (swizzle 0) took 1.095×,
  1.058× and 1.076× the time of swizzle 8 at m 2048, 4096 and 8192, and swizzle 16 took 1.051× at m 4096. List
  first the arm measured best at the shapes the race will see most.
- **Race noise above the margin makes the winner flip between runs.** *(field, E4)* On a grouped MXFP8 GEMM, one
  shape alternated between two configurations that tied at the race's synthetic balanced point and were about
  3% apart on the skewed distribution the bench scored. Clearing the cache and re-running the same shape
  showed a 2:1 split, which the round put on the measurement order: base timed first in its own window on a clock
  still ramping up. That bias is systematic: in an A-vs-A race of one bf16 GEMM timed that way after idle, the
  candidate cleared a 1.5% margin in 5 of 12 races; a palindrome in one window, or 6 s of load right before the
  race, removed it *(field, E18)*.
  - Time base and candidate in one process, inside one window, as a palindrome `(base, cand, cand, base)` per
    rep, and take the median of `(c1+c2)/(b1+b2)` (`_robust_ab_ratio`, GH:2091). The DVFS ramp is odd in the
    slot index, so it cancels within a rep. This is the two-arm in-process case of
    `measurement.md` §2.
  - *(field, E5)* On a grouped fp8 GEMM, with the palindrome, 48 of 48 re-runs (eight cells × six) picked the
    same configuration, in each cell the arm measured fastest.
  - Check stability itself repeatedly. One stable check is not evidence; use at least 6 cleared-cache
    re-runs and report every adopted configuration.
- **Score at the deployment M.** *(field, E6)* On a grouped fp8 GEMM, an arm that was +2.5–3.0% at the deployed M
  scored −0.94% and +0.54% at the race's two canonical M points, so the race never picked it. When one shape
  family is known, give it a static lead: reorder its candidate list under a predicate that matches only that
  family. Keep the race running, so the lead can still be beaten. Verify the lead is non-negative on every M the
  predicate covers.

## 3. Staged searches

Search one axis family at a time, holding the earlier winners, instead of a full cross product. Turbo's MXFP8
and MXFP4 races are staged this way (Unverified records).

When a tile-grid search stalls, change the family of the dimension you search (split-K depth, LDS ring depth,
MFMA shape, cache modifier, `waves_per_eu`, scale prefetch), holding the tile winner. Do not re-sweep the same
tile grid. *(field, E22)* On a FlyDSL bf16 GEMM builder that splits K across the waves of a workgroup, at n 4096,
k 2048, m 128, where moves of the N and M tile tied or took 1.17× the time, a ring depth of 2 or 3 instead of 4
took 0.85× the time (12.49 against 14.71 µs) and a split-K depth of 2 instead of 4 took 0.93×. At m 16 of the same
shape, and at the builder's tuned shapes (n 1024, k 7168, m 16, 64 and 128), no move of any family gained 2%:
each tied or took 1.03–1.42× the time. A change of family pays where an earlier stage left a family at a
default not tuned for the shape; once every family is tuned there it finds nothing.
- At the tuned shapes the tile and split-K choices carry most of the configuration's value: tile moves took
  1.14–1.42× the time, split-K moves 1.06–1.22×, ring-depth moves 1.00–1.10×. The best ring depth is a property
  of the shape: ring depth 3 against 4 tied at n 1024 k 7168 m 128 and took 1.10× the time of depth 6 at m 16
  there, while at n 4096 k 2048 m 128 depth 3 took 0.85× the time of depth 4. *(field, E22)*
- Time the incumbent against a different structure too. At n 4096, k 2048 the same builder beat aiter's bf16
  baseline at m 16 (4.90 against 5.51 µs) but took 1.57× its time at m 128 (14.71 against 9.45 µs), and 1.32×
  after the ring-depth move. A stall that far short of another kernel is a limit of the structure (here the N
  tile caps at 16), which no knob family of this builder recovers. *(field, E22)*

In FlyDSL: `../flydsl/gemm.md` § autotune §3.

## 4. Representative probe data

- **Time on production-magnitude data.** Near the 1400 W power cap a GEMM's time depends on the operand bits
  through power and clock, so race on the caller's operands, as Turbo's dense race does (`_bench_dense_args`,
  FP8:3008-3013), or on random data of the same distribution. Zero operands are a false ruler. *(field, E8)* On
  the graph timer with the cache flushed, real data took 1.114× the time of zero A and B on a FlyDSL per-token fp8
  GEMM (n 6288, k 7168) at m 2048 and 1.169× at m 8192, and 1.055× on aiter's Triton MXFP4 GEMM at
  4096×4096×4096; at 4096×4096×32768 it took 1.049×, a gap this small can differ by GPU and is to be timed at
  your own shape. Under sustained back-to-back load the gap grows: 1.370× for the fp8 GEMM at m 8192 (real data
  1396 W at 1761 MHz, zeros 1087 W at 2386 MHz) and 1.153× for MXFP4 at 4096×4096×32768 (real data 1400 W at
  2010 MHz, zeros 882 W at 2390 MHz), so a race on single flushed calls understates the data sensitivity of a
  long compute-bound kernel. Where the kernel is memory-bound and below the cap there was no difference (under
  2%): fp8 m 16 and 320, MXFP4 m 32 k 32768. The same real values in buffers of another allocation moved time
  by under 1%, except at fp8 m 16, where the two GPUs disagreed and the arms were within the run-to-run spread.
  Time on tensors the deployment path produced.
- **Check numerics, not only finiteness, for candidates that change arithmetic order** (split-K, different
  atoms). Compare each against the base configuration's output.

## 5. Cache keys

- **Key a compiled launch on exactly what changes its code or its candidate list.** Never key on
  `id(tensor)` or `data_ptr()`: a freed tensor's id and address are reused, so the cache returns another
  tensor's result. *(field, E23)* A bf16 1024×7168 tensor allocated right after a same-size one was freed got
  the freed `id()` and `data_ptr()` in 50 of 50 trials, and a cache keyed on `id()` returned another tensor's
  result on 47 of 50 calls. How much of the layout a compile pins depends on the compiler, so key on what yours
  specializes: FlyDSL 0.5.0's per-tensor cache signature holds the dtype, the alignment and which axis has unit
  stride, and of five fp32 2-D views (contiguous, transposed, row pitch 256, another shape, offset one element)
  only the transposed one got a signature of its own. Turbo's compiled-launch key is the launch's identity, then
  `(shape, stride, dtype)` per tensor, integer arguments by value and any other argument by type name, leaving
  out the stream handle (FP8:2988-3005). A cache of data derived from a tensor (a prepacked or preshuffled
  weight) cannot be keyed on `(shape, stride, dtype)`: that key returned another weight's result on 49 of 50
  calls. Tie such data to the tensor's lifetime: store it on the owning module or parameter, or key a weakref
  with `tensor._version`.
- **A missing discriminator gives a wrong answer, not a slow one.** Turbo's MXFP4 artifact key carries
  `row_bytes` (one logical shape, two allocations, two kernels) and `scales_prepacked` (the two builds
  differ in whether the launch runs the scale preshuffle) beyond the shape (FP4:4518-4519, FP4:4650-4651).
  Leave either out and one call is handed the other's module.
- **A value used as a compile-time constant is part of the specialization**, so pass values that vary per call as
  runtime arguments, and put every compile-time value in the key.
- Build knobs that select a code path (tile order, store policy, split count) must be in the key of every cache
  layer that stores a compiled handle: your own `functools.cache` or dict over `flyc.compile`, and a launch cache
  that keys a `@flyc.jit` on its arguments' signatures and `Constexpr` values. Pass a knob as a builder argument
  in the key or as an `fx.Constexpr` parameter; never read it from a module global or an environment variable
  while tracing. *(field, E23)* On a FlyDSL copy kernel (n 4096) whose store policy was read from a global,
  switching the policy from 0 to 1 ran the old binary on 4096 of 4096 elements, silently, under both kinds of
  cache; with the knob in the key or a `Constexpr`, 0 of 4096 were wrong. FlyDSL 0.5.0's own uncached
  `@flyc.jit` path traces every call and keys on the traced IR, so it ran the new policy, at the cost of one
  trace per call.

In FlyDSL: `../flydsl/gemm.md` § autotune §5.

## 6. The launch path

- **Skip no-op tensor ops on the hot path.** A no-op `.to()` or `.reshape()` still costs a dispatch
  (`_scalar_scale`, FP8:3098-3105). Turbo reads the stream through `torch._C._cuda_getCurrentRawStream`
  (FP8:2970).
- **Under CUDA-graph capture: no timing.** Recording and synchronizing timing events inside capture invalidates
  the capture, so a race cannot run there: use the static heuristic configuration, or a race result cached
  before capture. Test `torch.cuda.is_current_stream_capturing()` before racing rather than catching the error:
  a failed capture leaves torch's CUDA random generator in capture state for the rest of the process. Call every
  launch path once, with the compile-time key the capture will use, before capture starts. *(field, E24)* A
  library path that initializes on its first call needs it: a hipBLASLt bf16 GEMM (torch linear, m 64, n 1024,
  k 7168) first called inside capture failed the capture, and the same call warmed once captured. FlyDSL kernels
  served through a launch cache that compiles on the first call (bf16 n 1024 k 7168 at m 1, 16 and 128; a8w8
  blockwise n 4096 k 4096 at m 256 and 4096), first traced and compiled inside capture, replayed correct output
  in the same time as warmed ones (no difference, under 0.1%); for them the warm-up only keeps compile time out
  of the capture. For any other launch path (a raw `flyc.compile` object, Triton, a backend that allocates
  workspace lazily), capture its first call once and check the replayed output before relying on it.
- Dispatch logic in front of a launch adds host time to every call: re-measure the host path after adding any.

In FlyDSL: `../flydsl/gemm.md` § autotune §6.

## 7. Failures the race must not hide

- **`except Exception: continue` turns a build bug into "no working config".** A `NameError`, a signature
  mismatch or a key-tuple mismatch looks exactly like an incompatible configuration.
  - Record `(candidate, repr(exception))` in a module-level list that a verbose path prints.
  - Add a smoke test that builds every launch mode once without timing.
  - Assert the derived knobs (tiles per workgroup, split factor, block_n) on one host-known shape.
- **Check a configuration's LDS bytes against the device limit before timing it** (gfx950: 163840 B = 160 KiB per
  workgroup, `torch.cuda.get_device_properties(0).shared_memory_per_block`; exactly 160 KiB is allowed).
  *(field, E25)* On FlyDSL 0.5.0, a bf16 GEMM that splits K across a ring of waves (n 1024, k 7168, m 64), built
  at 168 KiB or 192 KiB, compiled, printed LLVM's `local memory (N) exceeds limit` on stderr when compiled (a warm
  cache prints only the launch error), raised no exception from its call, left `hipGetLastError` at 401
  (`hipErrorIllegalState`) and its output unwritten. A race that times with events and checks no output reads
  such a candidate as fast. Compute the bytes on the host and drop the configuration; also read
  `hipGetLastError`, or the output, after every candidate's first call. Filling the LDS is no goal in itself: at
  160 KiB (8 waves, ring depth 5) the same kernel ran correctly, but the 96 KiB configuration (4 waves, ring
  depth 6) took 0.941× its time (8.53 against 9.05 µs).
- **A backend that raised once is disqualified for that shape.** Do not retry it on later calls.
  *(field, E26)* A build failure is deterministic (the 192 KiB configuration above failed 3 of 3 retries), but
  the call that raises is not always the one that failed: after a launch of that configuration the next torch
  elementwise op (`out.zero_()`) raised, while FlyDSL, hipBLASLt and aiter GEMM launches did not. Clear and read
  `hipGetLastError` after every candidate's first call, so the race drops the broken candidate and not the
  one launched after it.

In FlyDSL: `../flydsl/gemm.md` § autotune §7.

## Related
`mainloop.md` · `epilogue.md` · `measurement.md` (rulers, null controls) ·
`correctness.md` · `../flydsl/debug-flydsl-kernel.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §1, **keep the candidate list short.** Every candidate is compiled on the first call: "a race compiles every
  entry, so the list is what first-call latency costs" (FP8:3188-3191). Turbo's NT 8-wave tables are four
  wide, or two wide when whole-loop geometries join the race (`_NT_CANDIDATES`, FP8:3193-3198). Add a
  candidate only after it has been shown to win somewhere. *(field, E16)* On a grouped GEMM, a 4-wave
  persistent candidate that cleared the adoption margin on none of the deployment shapes only added compile
  time.
- §2, the first list entry: *(field, E3)* On a grouped fp8 dgrad, where no `num_xcd` was best everywhere, starting
  the list at one end of the axis instead of the middle (one candidate also swapped) read 0.08–0.35% better; the
  round's explanation, a margin chain that steps along the axis from an end but strands in the middle, was not
  observed. Start at the end on the side of the measured optimum; one arm that moved the dgrad and the forward
  starting points one step further together read lower, and it moved both lists, so it does not tell which move
  cost.
- §2, **hard-coding beats a race that scores the wrong point.** *(field, E7)* With a small candidate list and shape
  families that can be measured offline once, fixing the choice per family also drops the first-call race. On a
  grouped MXFP4 GEMM whose race scored candidates on synthetic balanced group offsets, the candidate it did not
  pick was 7.0% and 7.8% faster on the two cells with the lowest ratio; hard-coding it raised the lowest of the
  18 per-cell ratios (MXFP8 time over MXFP4 time) from 1.1843 to 1.2271. Do not let two dispatch paths share
  one default constant.
- §3, Turbo's MXFP8 race (`_autotune_mxfp8`, MX8:865-981): `(BLOCK_M, GROUP_M, num_xcd)` at the seed band width;
  then the 2D N-band width, adopted only above 1.5%; then the C-store cache policy; then the split plan.
- §3, Turbo's MXFP4 race (FP4:3170-3377 and the dispatch around it): swizzle × whole-loop depth; then the epilogue
  variants (at `7615a5a2` this stage never runs: its lookup key does not match the stored one, and
  `except Exception: pass` swallows the `KeyError`; details: `../flydsl/gemm.md` § autotune §3); then the
  launch mode (plain, uniform split, tail split over M or N). Launch modes are timed end to end, including the
  host reduce.
- §4, **choose the beta the race ranks at.** Turbo's dense races time the beta=0 build on a scratch output and
  rebuild the winner with the accumulate epilogue (`epilogue.md` §7), so beta=0 and beta=1 callers of a shape
  share one configuration. *(field, E9)* Ranking at the caller's beta costs one more build per surviving
  candidate. On a grouped per-tensor wgrad, the beta=1 ranking had another winner than the beta=0 ranking on two
  of four shapes; ranked at beta=0, the race reached the beta=1 best on one of them in 2 of 6 runs, ranked at
  beta=1 in 6 of 6.
- §7, a swallowed exception: *(field, E12, E13, E14)* This has removed a whole launch path or optimization axis
  three times while every benchmark stayed green: the dense fp8 GEMM's NT forward path, MXFP4's epilogue-variant
  stage and MXFP4's tail-split launch mode. In one case, a launch mode failed to build for a whole 16-round
  tuning run.
- §7, **a timing defect in the race can be load-bearing.** It may compensate for a cache-state difference
  between the race and the scored step. *(field, E15)* Fixing the race's warm-up and ordering lost 0.68% in one
  read of a six-shape score that ran the quantization kernels before each GEMM, per shape from −3.2% (QKV_fwd)
  to +2.0% (QKV_wgrad); on a GEMM-only score a related change to the race's timing read flat. Change race
  timing only when the race and the scorer measure the same way.

## Evidence

A FlyDSL version is given only where the cited run, or another round in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The month is the run's: each tuning run's round timestamps, the date the note gives (E12) or the date
the result was first recorded (E9, E16). "Turbo" is Primus-Turbo.
Each line names its kernel; "grouped" and "fused MoE" in a claim mark a number this page states for another kind of
kernel.

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] a static m-threshold plan against the fixed candidates of its own builder, each over the whole m in one launch, every arm matching the baseline: at the scored n 6288 k 7168, plan time over 256-row-tile time 0.918 (m 4096; 130.8 against 142.4 µs) and 0.926 (m 8192), 208-row tile no difference (0.990–1.000); n 4096 k 11008 m 4096: 256-row tile 117.0 µs, the plan's 208-row tile 170.4 µs (plan over 256-row 1.462); n 1024 k 8192 m 2048: plan over 256-row 0.893 (63.2 against 70.6 µs); n 4096 k 8192 m 11008 (plan = 256-row tile): plan over 208-row 0.895; n 22016 k 4096 m 4096: no difference (0.996, 0.999); control 1.000 (FlyDSL per-token fp8 GEMM tuned at n 6288 k 7168; 8-wave 256-row and 208-row tiles) check: checks/gemm__autotune__01_1_the_first_call_race_fp8_dense_race_304/check_1.py
- E2 [2026-09, gfx950, FlyDSL ?, N=1, tuning run score `mxfp4` (geomean over the 12 table rows of our TF/s over a frozen reference's TF/s), one read] one more swizzle candidate (`num_xcds` 16 next to 8 below K=28672) with no margin, in a race that keeps each candidate's min over `ITERS, REPS = 20, 8`: 0.9884 → 0.9872 (−0.19%), FC2_wgrad 1.005 → 0.993 (Turbo MXFP4 dense GEMM `gemm_mxfp4_flydsl_kernel`, NT)
- E3 [2026-07, gfx950, FlyDSL ?, N=1–3, tuning run score (geomean over 14 (op, projection, distribution) cells of the MXFP8 time over ours); the kept arm read three times, the baseline and the other arms once] the NN dgrad race's `(num_xcd, group_m)` list reordered from `[(4,8),(8,4),(8,2)]` (xcd 4 first) to `[(2,8),(4,8),(8,4)]` (xcd 2 first), in the same arm as a base for the forward `down` branch's empty slot: gm 0.98628 → 0.98770 / 0.98738 / 0.98700, dgrad group 0.9862 → 0.9897 / 0.9870 / 0.9880; pushing the bases one step further (dgrad xcd 1, forward xcd 2) 0.98564; adoption margin 1.5% (gpt-oss per-tensor fp8 grouped GEMM, NN dgrad)
- E4 [2026-07, gfx950, FlyDSL ?, N=3, config cache cleared and the shape re-run three times; tuning run score (geomean of tw/mx over 14 (op, projection, distribution) cells)] the NT race on `down` (N=2944) picked `xcd=4` or `xcd=8`, 2:1; the two tie at the race's synthetic balanced point and are ~3% apart on the heavy distribution, where `down heavy` read 1.010 or 0.976; adoption margin 1.5%. The next round timed base and candidate alternately in one window: three cleared-cache runs picked the same configuration for all three NT shapes, `down heavy` 1.001–1.007, gm range over four runs 0.62% → 0.12% (gpt-oss MXFP8 grouped GEMM, forward and dgrad NT)
- E5 [2026-09, gfx950, FlyDSL 0.2.2, N=6, cleared-cache re-runs of the race per cell] race paired against the incumbent as `(base, cand, cand, base)` per rep (`_robust_ab_ratio`), every canonical M below 0.985: B=24 eight cells × 6 = 48/48 stable, B=8/32 four cells × 4 = 32/32, each pick the arm measured fastest; with the unpaired race the same tree had picked (4,8)/(8,4)/(8,4) on Down fwd N=2944, where (8,4) is 2.2% faster at the deployment point; one stability probe read 4/4 at the start of the round and 2:1 two hours later (gpt-oss-20b grouped per-tensor fp8 GEMM `grouped_gemm_fp8_tensorwise_flydsl_kernel`, forward and dgrad)
- E6 [2026-08, gfx950, FlyDSL ?, N=4, isolated probe, palindrome, median of 4 probe rounds at M = 1024/2048/8192 and of 5 at the deployed M, bitwise-identical arms] `(num_xcd, group_m)` = (8, 4) against the race's pick (4, 8): at the deployed 4096 tokens per expert +2.48% and +2.95% (two balanced sweeps), heavy skew +2.49%; at the race's two canonical M points 1024 −0.94% and 8192 +0.54%, geomean about +0.2%, under the 1.5% adoption margin; M = 2048 +0.32% (gpt-oss-20b down-projection padN dgrad NN, grouped tensorwise fp8, G=32)
- E7 [2026-08, gfx950, FlyDSL ?, N=2, race disabled and each config timed twice (repeatability under 0.15%); tuning run score `gm_ratio` (geomean over 18 configs of the MXFP8 time over ours), one read per arm] the NT race scored candidates on synthetic balanced group offsets and did not pick `(2,8,0)`, which was in its list; timed per config, `(2,8,0)` was 7.0% and 7.8% faster on the two configs holding `min_ratio`; a hard-coded NT constant, the race code deleted with it: gm 1.3529 → 1.37619, min 1.1843 → 1.22707; the same constant on the wgrad path, which shared the default, collapsed wgrad to 0.38–0.55× (gpt-oss MXFP4 grouped GEMM)
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, graph timer with the cache flushed, and a sustained back-to-back graph loop without flush (8 s blocks real, zero, zero, real; 1 s bins after 3 s; clock and socket power from the driver), run again on a second GPU] real-data time over the time with A and B zero: FlyDSL fp8 m 16 0.984 and m 320 1.014 (no difference), m 2048 1.114, m 8192 1.169, sustained m 8192 1.370 (real data 1396 W at 1761 MHz, zeros 1087 W at 2386 MHz); Triton MXFP4 m 32 k 32768 1.007 (no difference), 4096×4096×4096 1.055, 4096×4096×32768 1.049, sustained 4096×4096×32768 1.153 (real data 1400 W at 2010 MHz, zeros 882 W at 2390 MHz); the same real values in buffers of another allocation 0.997–1.006, at fp8 m 16 1.020 with the two GPUs disagreeing (unstable); controls 0.999–1.000 (FlyDSL per-token fp8 GEMM n 6288 k 7168; aiter's Triton MXFP4 GEMM `gemm_afp4wfp4`, n 4096, random e2m1 codes with e8m0 scales 2^-2..2^2) check: checks/gemm__autotune__04_4_representative_probe_data/check_1.py
- E9 [2026-09, gfx950, FlyDSL ?, N=?, each candidate pinned and timed at both betas on balanced draws; the race's choice observed over 6 scored runs] winners at beta=0 and beta=1: down G=24 (1,4) 2623.1 and (4,2) 2215.9 TF/s, gate_up G=24 (1,4) 2677.3 and (1,3) 2272.6, the same rectangle at G=32; beta=1 16% slower outright; ranked at beta=0 the race reached the beta=1 best on down in 2 of 6 runs, ranked at the caller's beta in 6 of 6; each surviving candidate is compiled twice, about doubling a cold autotune (gpt-oss-20b grouped per-tensor fp8 wgrad, variable K, down and gate_up at G=24 and G=32)
- E12 [2026-08, gfx950, FlyDSL ?, N=?, tuning run bench that scored NN and TN only] `NameError: gn` in the NT candidate loop, swallowed by `except Exception: continue`; the whole NT forward path was broken while ten rounds of bench stayed green (Turbo dense fp8 GEMM, NT path, found after the NN dgrad tuning run; unverified)
- E13 [2026-09, gfx950, FlyDSL 0.2.4, N=1, code reading, then one scored read per arm] the TACCW/COOP epilogue-twin stage looks its base up in `_MXFP4_AT_CACHE` under a 13-field key while entries are stored under 15 fields; the `KeyError` goes to `except Exception: pass`, so the twin axis had not run in the whole tuning run; with the key fixed in a later tuning run, all 18 cells of that tuning run's table still picked `(taccw, coop) = (False, False)` (Turbo MXFP4 dense GEMM for gpt-oss, `_autotune_mxfp4_config`)
- E14 [2026-09, gfx950, FlyDSL 0.2.4, N=?, code reading and a probe of the race] the four kernel calls in `launch_mxfp4_tail` lacked the `ACT`/`PROBS` arguments, so launch modes 2 and 3 (tail split) raised `TypeError: missing a required argument: 'ACT'` and `except Exception: continue` dropped them: the tail-split leg had not been raced; mode 2/3 is also reported as unbuilt through the whole preceding 16-round tuning run; the two arguments came with `9f05cd85` (2026-09-17) (Turbo MXFP4 dense GEMM, a GEMM tuning run over 18 cells)
- E15 [2026-09, gfx950, FlyDSL 0.2.4, N=1, tuning run score `gptoss_q` (six gpt-oss training-step cells: dual quantization of A and B, scale handoff and the packed GEMM), one read against the same day's 1.2301] race timing fixed as the KB prescribed (0.30 s wall-clock warm-up, candidate order reversed each rep): 1.2217 (−0.68%) on a clean run (`pass_drift` 0.0102); per cell QKV_wgrad +2.0%, QKV_fwd −3.2%; replaying the old timing (fixed order, min over 8 reps) on the compiled candidates gave the first-listed candidate a 2.3–2.4% discount on QKV_dgrad 32768×2880×5120, which the round reads as an effective `_SWZ_MARGIN` of about 2.9%; on the GEMM-only `gemm18` score a later change to the race's timing estimator (min over 8 reps → median of per-rep ratios) read flat, 1.0087 / 1.0123 against 1.0103 (Turbo MXFP4 dense GEMM for gpt-oss, `_autotune_mxfp4_config`)
- E16 [2026-07, gfx950, FlyDSL ?, N=?, ruler not stated; adoption margin >4% for a 4-wave candidate over the real 8-wave dispatch best] a 4-wave persistent NT candidate came out only ~3% over the real 8-wave dispatch best, under the 4% margin, and lost to the 4-wave non-persistent kernel at short K, where persistence was to pay; adopted on no shape, withdrawn, net change zero (Turbo grouped per-tensor fp8 GEMM, tensorwise branch, NT; unverified)
- E17 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=8 races per cell, A-vs-A (every candidate the same compiled GEMM), Turbo's MXFP4 race timing replayed (FP4:3256-3273), race started after idle or after load] the first-listed candidate's discount on bf16 8192×4096×4096 and fp8 32768×2880×5120: at most +0.41%; single races −2.4% to +2.1% (hipBLASLt bf16 and fp8 GEMMs)
- E18 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=12 races per arm in one process, 6 s idle before each, A-vs-A of one compiled GEMM] base and candidate in separate windows, base first: bias −1.22%, adopted at a 1.5% margin in 5 of 12 races; palindrome `(base, cand, cand, base)` in one window −0.02%, 0 of 12; separate windows after 6 s of full load +0.04%, 0 of 12 (`torch.mm` bf16 4096×4096×4096 on hipBLASLt)
- E20 [2026-11, gfx950 (MI355X), torch 2.11.0+rocm10.0.0, N=3, races rebuilt from this page's description (CUDA events around 20 back-to-back launches, warm cache) started after idle or after load, a graph timer with the cache flushed for the control, run again on a second GPU] A-vs-A, every candidate the same compiled GEMM, at bf16 4096×4096×4096 / bf16 8192×4096×4096 / fp8 32768×2880×5120: fixed order, minimum over 8 reps, 0.5% margin, share of races that adopted a challenger with one challenger 25% / 38% / 50% and with three 63% / 50% / 75%, head slot against slot 2 1.000 / 0.997 / 0.997 (no difference); base first in its own window after idle, candidate time over base time 0.878 / 0.929 / 0.953, adopted at 1.5% in every race; the same after load 0.999 / 1.000 / 1.000, adopted in none; palindrome `(base, cand, cand, base)` × 8 in one window after idle 0.997 / 1.000 / 1.000, adopted in none; control 1.000 (hipBLASLt bf16 and fp8 GEMMs) check: checks/gemm__autotune__02_2_never_regress_the_incumbent_first_chal/check_1.py
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] xcd_swizzle 0 / 1 / 4 / 16 against 8: output elements not bitwise equal to swizzle 8's, 0 for every swizzle at m 2048, 4096 and 8192; time over swizzle 8's time at m 2048 1.095 / 1.049 / 0.980 / 1.001 (swizzle 8 70.0 µs, swizzle 4 68.4 µs), at m 4096 1.058 / 1.018 / 1.008 / 1.051, at m 8192 1.076 / 1.023 / 1.018 / 1.010; controls 1.000 (FlyDSL per-token fp8 GEMM, 8-wave 256×256 tile, n 6288 k 7168) check: checks/gemm__autotune__02_2_never_regress_the_incumbent_first_chal/check_3.py
- E22 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] one-knob moves from the incumbent (split-K depth W, N tile TN, ring depth R, M tile TM), move time over incumbent time: n 4096 k 2048 m 128 (tile-grid winner W 4, TN 16, R 4, TM 32, 14.71 µs): TN 8 1.174, TM 16 0.986 (no difference), W 2 0.935 (13.74 µs), W 8 with R 2 1.127, R 2 0.848 (12.49 µs), R 3 0.849 (12.50 µs), aiter's bf16 baseline 9.45 µs (incumbent over baseline 1.573); n 4096 k 2048 m 16 (W 4, TN 16, R 4, TM 16, 4.90 µs): TN 8 1.220, TM 32 no difference, W 2 1.098, W 8 with R 2 1.098, R 8 no difference, R 2 1.079, baseline 5.51 µs (baseline over incumbent 1.130); tuned n 1024 k 7168: m 16 (W 4, TN 8, R 6, TM 16) tile moves 1.265–1.374, split-K 1.088–1.221, R 3 1.095, R 10 1.032; m 64 (W 4, TN 16, R 6, TM 16) tile 1.272–1.424, split-K 1.062–1.085, R 3 no difference, R 10 1.030; m 128 (W 4, TN 16, R 4, TM 32) tile 1.141–1.392, split-K 1.067–1.084, R 3 and R 6 no difference; the rebuilt incumbents tie the served build; controls 0.997–1.000 (FlyDSL bf16 GEMM builder that splits K across the waves of a workgroup through an LDS ring) check: checks/gemm__autotune__03_3_staged_searches/check_1.py
- E23 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11.0+rocm10.0.0, N=3, host-side counts over 50 trials and a 4096-element copy kernel, graph timer with the cache flushed for the control, run again on a second GPU] a bf16 1024×7168 tensor freed then reallocated: freed `id()` reused 50 of 50, freed `data_ptr()` 50 of 50; a cache of a derived operand (B made K-major) returned another tensor's result keyed on `id()` 47 of 50, on `data_ptr()` 49 of 50, on `(shape, stride, dtype)` 49 of 50; FlyDSL's tensor cache signature of five fp32 2-D views (contiguous, transposed, row pitch 256, another shape, offset one element): 2 distinct; a store-policy knob switched from 0 to 1 on a FlyDSL copy kernel, wrong elements: 4096 of 4096 under a dict cache keyed on n and under a launch cache keyed on argument signatures and `Constexpr` values, both with the knob read from a global; 0 with the knob in the key or a `Constexpr`; 0 on FlyDSL's own `@flyc.jit` path; control on a bf16 GEMM n 1024 k 7168 m 16 1.000 check: checks/gemm__autotune__05_5_cache_keys/check_1.py
- E24 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11.0+rocm10.0.0, N=3, capture probes in child processes, graph timer with the cache flushed, run again on a second GPU] an event pair and synchronize inside capture raised; a hipBLASLt bf16 linear (m 64, n 1024, k 7168) first called inside capture failed the capture, warmed once it captured; FlyDSL kernels first traced and compiled inside capture against the same kernels warmed before it, replay time ratio 1.000 / 1.001 / 1.001 (bf16 n 1024 k 7168, m 1 / 16 / 128) and 1.000 / 1.000 (a8w8 blockwise n 4096 k 4096, m 256 / 4096), replayed output 47.5 / 47.5 / 49.0 dB and 97.4 dB / exact against the reference; a failed capture in-process left the CUDA random generator in capture state; control 1.000 (FlyDSL bf16 split-K GEMM and a8w8 blockwise GEMM, served through a launch cache that compiles on the first call) check: checks/gemm__autotune__06_6_the_launch_path/check_1.py
- E25 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] device limit 163840 B of LDS per workgroup; 4 waves ring depth 6 (96 KiB) and 8 waves ring depth 5 (160 KiB): no exception, no LLVM message, `hipGetLastError` 0, output written, 49.0 dB against the baseline; 7 waves depth 6 (168 KiB) and 8 waves depth 6 (192 KiB): no exception, `local memory (N) exceeds limit` on stderr, `hipGetLastError` 401, a NaN-prefilled output left entirely unwritten, the next torch op raised, the graph timer raised on the 192 KiB arm; 96 KiB time over 160 KiB time 0.941 (8.53 against 9.05 µs); control 1.000 (FlyDSL bf16 GEMM that splits K across a ring of waves, n 1024 k 7168 m 64) check: checks/gemm__autotune__07_7_failures_the_race_must_not_hide/check_1.py
- E26 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, torch 2.11.0+rocm10.0.0, N=3, flags per call, run again on a second GPU] after a launch of the 192 KiB configuration, the next call raised for a torch elementwise `out.zero_()` (and not without that launch) and not for the FlyDSL 96 KiB ring GEMM, `torch.matmul` on hipBLASLt or aiter's baseline; the 192 KiB configuration failed again in 3 of 3 retries (bf16 GEMM n 1024 k 7168 m 64) check: checks/gemm__autotune__07_7_failures_the_race_must_not_hide/check_2.py
