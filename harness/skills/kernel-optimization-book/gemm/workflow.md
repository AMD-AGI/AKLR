---
title: "GEMM — how to work on one: order of operations, evidence, and the round discipline"
kind: method
lever: gemm_workflow
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (Step 1 on LDS staging, Step 2 on the power cap, the round discipline's change, validation and acceptance bullets, Recurring mistakes on one-shape tuning, Verifying a change step 2: paired CUDA-graph replay times with the cache flushed, every check run again on a second GPU); the other statements are an order of operations and process rules read from the sources"
sources:
  - ROCm/FlyDSL@dd8373349:.claude/skills/gemm-optimization/SKILL.md
  - AMD-AGI/Primus-Turbo@7615a5a2:agent/skills/kernel-optimize/SKILL.md
  - AMD-AGI/Primus-Turbo@7615a5a2:agent/rules/iteration_rules.mdc
  - AMD-AGI/Primus-Turbo@7615a5a2:agent/skills/kernel-optimize/workflow/optimize-loop.md
  - AMD-AGI/Primus-Turbo@7615a5a2:agent/skills/kernel-optimize/knowledge/ops/gemm/overview.md
  - cases/a8w8_n3072_k5120_m1_16384.md
  - cases/a8w8_n4096_k_sweep.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bmm_bf16_one_launch.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/mla_causal_bf16_fixed_rows.md
---

# Working on a GEMM

> This card gives an order of operations and a discipline for each round. It does not say which
> configuration wins; only measurement on the box does that. The GEMM-specific continuation of
> `../flydsl/kernels/flydsl_authoring_method.md`.

## Route here when
The question has narrowed to a dense GEMM, and you need to know where to start, what to change first,
or how to run the next round. For a grouped GEMM, MoE expert GEMMs at any token count included, start at `../moe/INDEX.md` (working order: `../moe/grouped_workflow.md`).

| The open question | Card |
|---|---|
| Loop design (8-wave pipeline or 4-wave whole loop), waits, inline-asm register plan, MFMA atom, K tail | `mainloop.md` |
| LDS layout, swizzle, global→LDS DMA, descriptors, transpose reads, MX scales | `datapath.md` |
| Wave placement, XCD/L2 tile order, scheduling hints and fences | `schedule_and_locality.md` |
| Tile size, dispatch rounds, split-K, boundary bodies; what an idea can return at most | `grid_pricing.md` |
| C store width, cross-lane reorder, cache policy, beta=1, fused epilogues | `epilogue.md` |
| Per-shape race, cache keys, launch overhead, CUDA graphs | `autotune.md` |
| Correctness gates, races, silent-wrong traps | `correctness.md` |
| M ≤ 256: rulers with B cold, grid, split-K reduction, aiter tuned rows | `small_m.md` |
| Rulers, noise floors, A/B design, what to report | `measurement.md` |
| How a FlyDSL GEMM is put together (FlyDSL's walkthrough on `preshuffle_gemm`) | `../flydsl/guides.md` § gemm-optimization |
| The kernel is wrong, not slow | `../flydsl/debug-flydsl-kernel.md` |
| Writing your first FlyDSL kernel | the `flydsl-kernel-authoring` skill (`../flydsl/guides.md` § flydsl-kernel-authoring) |
| Not a GEMM, or the bottleneck is still unidentified | `../flydsl/kernels/flydsl_authoring_method.md` |

**Two questions to settle before writing anything.** Does a shipped kernel already cover the shape (the
kernel maps in `../flydsl/gemm.md` § INDEX Kernel map; aiter's FlyDSL wrappers in `../flydsl/kernels/flydsl_kernel_library.md`)?
Is FlyDSL even the backend that will be dispatched (in aiter, only a tuned row names a FlyDSL GEMM:
`../flydsl/kernels/flydsl_kernel_library.md`)? Both are cheaper to answer than a rewrite.

## Step 0 — start from a reference kernel, not from a blank file

Read FlyDSL's `../flydsl/guides.md` § gemm-optimization for how the pieces of a FlyDSL GEMM fit together. Then pick
the closest reference kernel for your dtype, layout and shape from the two maps in `../flydsl/gemm.md`
§ INDEX Kernel map.

Copy the structure and the reasoning; re-derive the constants (tile and preload
tables, wait counts, margins, L2 thresholds) for your shape and machine. Those constants were tuned on specific
shapes.

**After a port, print what each size runs before timing it:** workgroups against the 256 CUs, waves per workgroup,
K blocks per wave, and which shape-gated paths compiled in. A condition that held at the donor's N and K is not
checked at yours. A tile width that gave one workgroup per CU there gives another grid here: a row tuned to one
workgroup per CU at n 1024 launched 1024 workgroups at n 4096 and took 1.50x the other row's time (§ Recurring
mistakes) *(field, E4)*. A path compiled only under a condition on the shape (the K blocks a wave must own, the
grid's width in tiles) drops out without an error (`../attention/split_kv.md` §7 has one such gate). Keep the
donor's per-m table as the first candidate at each m, not one of its rows for every m (§ Recurring mistakes).

**A size slower than the baseline is a structure problem, not a tuning one:** something faster exists there.
Before the next round on any other size, time the kernels that cover that size beside the baseline, aiter's own
among them (`analysis/advise.py` part 3 lists both), and route the size to the first that ties it. Attainment
against the floor does not show this: a size can be nearer its floor than the others and still behind the baseline.

In FlyDSL: `../flydsl/gemm.md` § workflow Step 0 — start from a reference kernel, not from a blank file.

## Step 1 — establish that it really is a GEMM

For a skinny GEMM (m 1-32), build the LDS-staged MFMA loop first. On bf16 GEMMs at n 896-4096, k 1024-7168, an
LDS-DMA ring feeding MFMA 16x16 with K split over 4 waves was never slower than a direct-to-VGPR fdot2 GEMV with K
split over the waves of a workgroup, except at m=1 with k=7168, where the ring took 1.05x the GEMV's time
*(field, E1)*. The GEMV's time grows about linearly with m (4.9 µs at m=4 to 17.3 µs at m=32, n 896 k 7168) while
the ring's stays nearly flat (4.9 to 10.3 µs); at n 4096 k 1024 the ring, 256 workgroups on 256 CUs, held 4.5-4.7 µs
from m=1 to m=32 and the GEMV was faster at no m *(field, E1)*.

Read both the device kernel and the host launcher, and answer:
- What are the logical M, N and K, and which of them change at run time?
- How do workgroups and waves divide the output tile? Which waves share a SIMD?
- Which operands come from global memory every iteration, and how (LDS DMA, sync copy, direct to VGPR)?
- Which data is re-read often enough that staging it through LDS pays for itself? Count the rows that re-use
  each B element (m) and the K steps per wave. In the comparison above *(field, E1)*: at m=1 and m=4 the two
  tied, except m=1 at k=7168 (GEMV ahead, 1.05x); at m=8 the ring took 0.93x the GEMV's time at k=7168, and
  0.97x at k=1024, a small gain that can differ by GPU and is to be timed at your own shape before it is relied
  on; at m=16 0.87x and 0.69x, at m=32 0.60x and 0.39x. Re-use by 8 rows pays for staging at long K and by 16 at
  both; below that, build both and measure, because K length decides there. The comparison also swaps fdot2 for MFMA: LDS staging is what gives
  MFMA its operand layout, so much of what LDS buys at m ≥ 16 is the matrix core, not re-use as such.
- Does the epilogue store straight out, reorder first, or fuse other work?

A kernel with incidental MFMA is not a GEMM.

## Step 2 — let the evidence pick the problem

Time on random operands of a realistic distribution. On a compute-bound bf16 GEMM the operand values alone move
kernel time: random inputs took 1.15-1.16x the time of all-zero or all-1.0 ones at m 4096-16384 (n 3584,
k 7168), on the same code *(field, E2)*, so a benchmark on zeros, constants or other low-entropy inputs overstates a
dense GEMM's speed.

First do the arithmetic that needs no profile: tiles, dispatch rounds and last-round fill
(`grid_pricing.md` §1). Then gather the evidence in this order: wall time across shapes, an ATT trace
(`vmcnt`, `lgkmcnt`, `s_barrier`, `ds_*`, `buffer_load_*`, `v_mfma_*`), and the ISA hot loop.

| What the evidence shows | What it usually means |
|---|---|
| `s_waitcnt vmcnt(0)` in front of the MFMAs | global latency is exposed, or the compiler inserted a conservative drain (`datapath.md` §4) |
| `s_waitcnt lgkmcnt(0)` or `ds_*` stalls | LDS latency, bank conflicts, or a scalar load in the same window |
| Time in `s_barrier` | wave drift or too many rendezvous; check the wave → SIMD mapping first |
| Few MFMAs per memory instruction | the loop body or its schedule |
| Dense MFMAs but poor wall time | tile shape and rounds, occupancy, the store path, or the power cap |

FlyDSL's guide has the same symptom table with first actions (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §8.4)) and the
instruction-count method for the hot loop (§9); `../profile.md` § kernel-trace-analysis reads the trace.

**Two common misreadings.**
- TF/s rising with K is not proof that a kernel is memory-bound. A fixed per-tile cost (prologue,
  epilogue) produces the same curve (`grid_pricing.md` §6).
- A busy matrix core is necessary, not sufficient. A dense bf16 GEMM reaches the power cap, and there time
  follows energy per instruction as well as instruction count: the same FlyDSL kernel (n 3584, k 7168), same
  instruction stream and so the same counters, took 1.15-1.16x as long on random operands as on all-zero or
  all-1.0 ones at m 4096 and 16384 (1.47-1.54 PF/s on random data) *(field, E2)*. At m 2048 (1.22 PF/s) the gap
  is 4.8-5.0% and at m 512 (0.68 PF/s) 3.1% with zeros and none with all-1.0; gaps this small can differ by GPU
  and are to be timed at your own shape before they are relied on. At m 64 (0.22 PF/s) there is no difference.
  So a change that cuts register-file, LDS or datapath traffic can win as clock with no counter moving: judge it
  on wall time with random inputs, not on utilization counters. Which unit's traffic matters was not isolated;
  whether a given cut (the atom swap of `mainloop.md` §5) wins is raced on the kernel.

## Step 3 — fix in this order

1. Grid and tile (rounds, last-round fill, split-K)
2. Loop design and data path (wave count, staging depth, how operands reach LDS and registers)
3. Waits, fences and schedule
4. Epilogue and store
5. Per-shape configuration (the race)

Each level changes the pressure the next one works under; Primus-Turbo's GEMM notes
(`agent/skills/kernel-optimize/knowledge/ops/gemm/overview.md`) also work top-down, tile shape and MFMA atom first
and the epilogue late. Constants tuned against a bad tile may need re-tuning once the tile is fixed, so a per-shape
race run while steps 1–4 still have known problems may have to be repeated.

## The round discipline

These rules come from Primus-Turbo's optimization loop (`agent/skills/kernel-optimize/SKILL.md` and its
`workflow/optimize-loop.md`, `agent/rules/iteration_rules.mdc`).

- **One change per measured round.** Sweeping one configuration axis with the kernel code unchanged
  counts as one change. A new MFMA atom plus a new LDS stage is two, and their effects cannot be
  separated afterwards: they neither add nor multiply. On a bf16 FlyDSL split-K GEMM, 2 K-splitting waves
  instead of 4 (W2) and a 2-slot LDS ring instead of 4-6 (R2) took 1.23x and 1.31x the tuned kernel's time alone
  at n 1024 k 7168 m 16, and 2.29x together; at m 64 and m 128, 1.08-1.09x and no difference alone, 1.56x and
  1.40x together *(field, E3)*. At n 4096 k 2048 m 128 W2 alone took 0.94x the tuned time, and on top of R2 it
  cost 4.3%, a small gap that can differ by GPU *(field, E3)*. If two changes must land together, also measure
  each alone against the same incumbent (a 2×2), at the same shapes.
- **State the hypothesis before building:** the bottleneck, the change, the expected gain with its
  ceiling (`grid_pricing.md` §7), the risk, and the signal that will confirm it (which stall,
  which counter, which instruction count).
- **Two levels of validation.**
  - Quick: 3–5 representative shapes that pass correctness, spread over small, medium and large, with
    the high-variance ones included.
  - Full: every scored shape. Run it after every accepted change, not only when a quick gain is under about
    5%, as well as when a direction ends and after any control-flow or layout change. A gain above 5% at one
    shape says nothing about shapes across a regime boundary: on the split-K GEMM above, R2 took 0.85x the
    tuned time at n 4096 k 2048 m 128 (512 workgroups on 256 CUs, 32 K steps) and 1.31x at n 1024 k 7168 m 16
    (112 K steps); W2 took 0.94x at the first and 1.08-1.23x at the other four places *(field, E3)*. A quick
    set stands in for the full one only if it holds a shape on each side of every boundary the change can
    cross: workgroups below and above 256 CUs, short and long K per tile, small and large m.
  - Never drop a shape inside a level. One knob of one kernel wins at one shape and loses at another: R2 above
    took 0.85x the tuned time at n 4096 k 2048 m 128, 1.08x at n 4096 k 2048 m 16, 1.31x at n 1024 k 7168 m 16,
    and made no difference at n 1024 k 7168 m 64 and m 128 *(field, E3)*.
- **Accept mechanically.** The primary metric must improve beyond the noise floor
  (`measurement.md`), and no scored shape may regress beyond its own floor. Gate per shape, not on a mean or a
  primary shape: each change above that gained more than 5% at one shape lost more than 5% at another (R2: 0.85x
  at n 4096 k 2048 m 128, 1.08x and 1.31x at two m=16 shapes) *(field, E3)*, so a 5% core-shape rule (Turbo's,
  which records smaller regressions as a trade-off) and a per-shape floor both roll those rounds back.
- **Escalate on consecutive rollbacks.**
  1. One rollback: write down why it failed.
  2. Two: re-profile from scratch.
  3. Three: read the ISA of the hot loop.
  4. Four or more: compare against the best reference kernel for this dtype and layout, instruction by
     instruction.
- **After two rollbacks in a row, review the plan.** List at least three fundamentally different
  directions, drawn from different families: grid and tile, data movement, pipelining, occupancy,
  comparison with a reference kernel, fusion or reordering. Do not re-sweep the family that just failed.
- **No benchmark-only gains.**
  - A cache keyed on an input tensor's identity works only because the benchmark reuses tensor objects.
  - A shortcut that assumes uniform shapes or distributions will not survive real inputs
    (`../cases/mla_causal_bf16_fixed_rows.md` §1).
  - A packed or reshuffled copy of a weight kept across calls, where the kernel may keep nothing derived from
    its arguments (`../pitfalls/state_kept_across_calls.md`): repack on every
    call (`../cases/bf16_k4096_splitk_hgemm.md`), or have the caller pass the weight already shuffled where it can
    (`../cases/fused_moe_shuffled_16x16.md`).
  - If a gain is larger than the change could structurally produce, look for one of these before
    accepting it.

## Recurring mistakes
- Reaching for scheduler constants before the bottleneck is proven.
- Copying tile sizes, wait counts or XCD settings from another kernel without checking that the work
  decomposes the same way (`schedule_and_locality.md` §2).
- Adding LDS stages or prefetch until occupancy or registers collapse.
- Treating every LDS symptom as a swizzle problem without checking the write-to-read distance.
- Benchmarking one shape and tuning until it wins. A configuration tuned to win at one shape loses nearby: on
  the bf16 FlyDSL split-K GEMM at n 1024 k 7168, the per-m table's m=16 row (16×8 tile, M-block 8, 6-slot ring)
  took 1/1.72 and 1/1.62 of the m=128 row's (32×16 tile, 4-slot ring) time at m 16 and 32, but 1.08x at m 64 and
  1.93-2.03x at m 128-256 *(field, E4)*. At m=16 it took 1.50x the m=128 row's time at n 4096, where it launches
  1024 workgroups on 256 CUs against the other row's 256 (it was tuned to one workgroup per CU at n 1024), and
  made no difference at k 2048, 8 K lines per wave instead of 28 *(field, E4)*. Score every candidate on the
  served m range and on a shape across each boundary (workgroups against 256 CUs, K steps per wave), and keep a
  per-shape table where the winners differ.
- Replacing a measured choice with a model because the model agreed on the scored shapes
  (`autotune.md` §1).

## Verifying a change
1. Correctness first, with a gate that exercises the changed path (`correctness.md` §1).
2. Re-measure the same shapes as the baseline, in the same session, each arm at its own best
   configuration, retuned at every shape: neither the baseline's tile nor another shape's. On a bf16 FlyDSL GEMM
   with a tile tuned per m (n 3072, k 1024; 128-768 workgroups on 256 CUs), the kernel at its own tile beat
   aiter's (aiter took 1.50x its time at m 512, 1.34x at 2048, 1.19x at 4096, 1.07x at 16384) *(field, E5)*.
   At the tile tuned for another m it took 1.10-2.92x its own-tile time; against aiter it then lost at 5 of 8
   places (1.06-1.94x aiter's time), still won at one (m 512 at m 1024's tile) and was within the run-to-run
   spread at two (m 4096 at m 16384's tile, m 16384 at m 8192's) *(field, E5)*. An off-configuration arm names
   the wrong winner, not just a smaller margin, so a tile table is keyed per m: a nearest-m fallback costs more
   than the kernel's lead. One fresh process per arm read the 1.34x gap at m 2048 within 0.13 percentage points
   of the paired in-session read *(field, E5)*; for gaps that large the session does not decide, and this was
   not measured for small ones, so pair the rounds in one session.
3. If you had trace or ISA evidence, confirm that the specific stall moved. If wall time dropped and that
   stall did not, the hypothesis is not confirmed: find what did move, the clock for one (`attribution.md` §4),
   before basing the next change on it.
4. Check that no neighbouring shape regressed.

## Related
`INDEX.md` (this package's map) · `../flydsl/kernels/flydsl_authoring_method.md` ·
`../flydsl/kernels/flydsl_knob_space.md` · `../flydsl/kernels/flydsl_kernel_library.md`

## Evidence
- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] LDS-DMA ring + MFMA 16x16 time over direct-to-VGPR fdot2 GEMV time, pooled over both GPUs: n 896 k 7168 m 1 1.053, m 4 1.011 (tie), m 8 0.928, m 16 0.870, m 32 0.597; n 4096 k 1024 m 1 0.982 (tie), m 4 1.006 (tie), m 8 0.966, m 16 0.694, m 32 0.392; same-arm control 1.000; times on the first GPU, GEMV / ring: n 896 m 4 4.86 / 4.94 µs, m 8 5.92 / 5.46, m 16 8.25 / 7.18, m 32 17.27 / 10.30; n 4096 ring 4.52-4.67 µs at m 1-32, GEMV 11.79 µs at m 32; accuracy SNR ≥ 47 dB (two arms built from one FlyDSL kernel's builders, bf16, n 896-4096, k 1024-7168, m 1-32, HBM cold) check: checks/gemm__workflow__02_step_1_establish_that_it_really_is_a_gem/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] random-operand time over all-zero / all-1.0 operand time, same kernel and launch, pooled over both GPUs: m 64 1.000 / 0.998 (ties), m 512 1.031 / 1.019 (tie), m 2048 1.048 / 1.050, m 4096 1.164 / 1.154, m 16384 1.163 / 1.162; control 1.001; random-operand kernel time 14.8, 39.0, 86.6, 142.9, 546.4 µs (0.22, 0.68, 1.22, 1.47, 1.54 PF/s) (bf16 FlyDSL GEMM, n 3584, k 7168, m 64-16384) check: checks/gemm__workflow__03_step_2_let_the_evidence_pick_the_problem/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] arm time over the tuned configuration's time, pooled over both GPUs (W2: 2 K-splitting waves instead of 4; R2: 2-slot LDS ring instead of the tuned 4 or 6): n 1024 k 7168 m 16 W2 1.227, R2 1.311, both 2.291; m 64 W2 1.087, R2 1.005 (tie), both 1.563; m 128 W2 1.082, R2 0.998 (tie), both 1.402; n 4096 k 2048 m 16 W2 1.102, R2 1.078, both 1.460; m 128 W2 0.936, R2 0.850, both 0.886, W2 on R2 against W4 on R2 1.043, R2 on W2 against W2's 4-slot ring 0.947; same-arm control 1.000; accuracy ≥ 30 dB and within 3 dB of the tuned kernel (bf16 FlyDSL split-K GEMM, n 1024-4096, k 2048-7168, m 16-128) check: checks/gemm__workflow__05_the_round_discipline/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] m=128 row's time over m=16 row's time, one row pinned for every m, pooled over both GPUs: n 1024 k 7168 m 16 1.717, m 32 1.617, m 64 0.922, m 128 0.519, m 256 0.492; n 4096 k 7168 m 16 0.666, m 128 0.333; n 1024 k 2048 m 16 0.998 (tie), m 128 0.513; same-arm control 0.999; accuracy SNR ≥ 47 dB (bf16 FlyDSL split-K GEMM with a per-m configuration table: m=16 row 16x8 tile, M-block 8, 6-slot ring; m=128 row 32x16 tile, 4-slot ring) check: checks/gemm__workflow__06_recurring_mistakes/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] aiter's time over the kernel's at its own tile: m 512 1.500, m 2048 1.340, m 4096 1.187, m 16384 1.074; own tile against a borrowed tile (borrowed time over own): m 512 at m 1024's 1.180, at m 4096's 2.915; m 2048 at m 512's 1.585, at m 8192's 1.416; m 4096 at m 1024's 1.381, at m 16384's 1.167; m 16384 at m 2048's 1.262, at m 8192's 1.101; aiter's time over the borrowed tile's: m 512 / m 1024's 1.272, m 512 / m 4096's 0.515, m 2048 / m 512's 0.845, m 2048 / m 8192's 0.946, m 4096 / m 1024's 0.860, m 16384 / m 2048's 0.851, m 4096 / m 16384's and m 16384 / m 8192's unstable (the GPUs disagree); control 1.000; one fresh process per arm against paired rounds in one process at m 2048: +0.13 percentage points on the 1.344 gap; accuracy ≥ 85 dB at every tile (bf16 FlyDSL GEMM with a tile tuned per m against aiter's bf16 GEMM, n 3072, k 1024, m 512-16384) check: checks/gemm__workflow__07_verifying_a_change/check_1.py
