---
title: "GEMM — how to work on one: order of operations, evidence, and the round discipline"
kind: method
lever: gemm_workflow
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 on two GPUs for the Step 1, Step 2, round-discipline, Recurring mistakes and Verifying numbers; the rest is an order of operations read from the sources"
sources:
  - ROCm/FlyDSL@dd8373349:.claude/skills/gemm-optimization/SKILL.md
  - AMD-AGI/Primus-Turbo@7615a5a2:agent/skills/kernel-optimize/SKILL.md
  - AMD-AGI/Primus-Turbo@7615a5a2:agent/rules/iteration_rules.mdc
  - AMD-AGI/Primus-Turbo@7615a5a2:agent/skills/kernel-optimize/workflow/optimize-loop.md
  - AMD-AGI/Primus-Turbo@7615a5a2:agent/skills/kernel-optimize/knowledge/ops/gemm/overview.md
  - cases/a8w8_n3072_k5120_m1_16384.md
  - cases/a8w8_n4096_k_sweep.md
  - cases/bf16_glm52_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bmm_bf16_one_launch.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/k3_bf16_band_stream.md
  - cases/mla_causal_bf16_fixed_rows.md
---

# Working on a GEMM

> Order of operations and the discipline for each round; only measurement on the box picks the configuration. The
> GEMM continuation of `../flydsl/kernels/flydsl_authoring_method.md`.

## Route here when
The question has narrowed to a dense GEMM: where to start, what to change first, how to run the next round. Grouped
GEMM and MoE experts: `../moe/INDEX.md` (`../moe/grouped_workflow.md`).

| The open question | Card |
|---|---|
| Loop design, waits, register plan, MFMA atom, K tail | `mainloop.md` |
| LDS layout, swizzle, global→LDS DMA, descriptors, MX scales | `datapath.md` |
| Wave placement, XCD/L2 tile order, scheduling hints and fences | `schedule_and_locality.md` |
| Tile size, dispatch rounds, split-K; what an idea can return at most | `grid_pricing.md` |
| C store, cross-lane reorder, beta=1, fused epilogues | `epilogue.md` |
| Per-shape race, cache keys, launch overhead, CUDA graphs | `autotune.md` |
| Correctness gates, races, silent-wrong traps | `correctness.md` |
| M ≤ 256 | `small_m.md` |
| Rulers, noise floors, A/B design, what to report | `measurement.md` |
| How a FlyDSL GEMM is put together | `../flydsl/guides.md` § gemm-optimization |
| The kernel is wrong, not slow | `../flydsl/debug-flydsl-kernel.md` |
| First FlyDSL kernel | `../flydsl/guides.md` § flydsl-kernel-authoring |
| Not a GEMM, or the bottleneck is unidentified | `../flydsl/kernels/flydsl_authoring_method.md` |

**Before writing anything:** does a shipped kernel cover the shape (`../flydsl/gemm.md` § INDEX Kernel map,
`../flydsl/kernels/flydsl_kernel_library.md`)? Will FlyDSL be dispatched at all (in aiter only a tuned row names a
FlyDSL GEMM)?

## Step 0 — start from a reference kernel, not from a blank file

Pick the closest reference for dtype, layout and shape (`../flydsl/gemm.md` § INDEX Kernel map). Copy structure and
reasoning; re-derive the constants (tile and preload tables, wait counts, margins, L2 thresholds) for your shape.

**After a port, print what each size runs before timing it:** workgroups against 256 CUs, waves per workgroup, K
blocks per wave, which shape-gated paths compiled in. A row tuned to one workgroup per CU at n 1024 launched 1024
workgroups at n 4096 and took 1.50x the other row's time *(field, E4)*. A path gated on the shape drops out without an
error (`../attention/split_kv.md` §7). Keep the donor's per-m table, not one row for every m.

**A size slower than the baseline is a structure problem, not a tuning one.** Before the next round elsewhere, time
the kernels covering that size, aiter's among them (`analysis/advise.py` part 3), and route it to the first that ties.
Attainment against the floor does not show this.

In FlyDSL: `../flydsl/gemm.md` § workflow Step 0 — start from a reference kernel, not from a blank file.

## Step 1 — establish that it really is a GEMM

For a skinny GEMM (m 1-32), build the LDS-staged MFMA loop first. An LDS-DMA ring into MFMA 16x16 was not slower than
a direct-to-VGPR fdot2 GEMV at n 896-4096, k 1024-7168, except m=1 k=7168 (1.05x) *(field, E1)*. Staging pays from
re-use by 8 rows at long K (0.93x at m 8) and by 16 at both K (0.87x and 0.69x), up to 0.39x at m 32; below that,
build both and time. The comparison also swaps fdot2 for MFMA, so much of what LDS buys at m ≥ 16 is the matrix
core, not re-use as such.

Read kernel and launcher: logical M, N, K (which vary at run time), how waves divide the tile and share SIMDs, how
operands arrive, what is re-read enough to stage, what the epilogue does. A kernel with incidental
MFMA is not a GEMM.

## Step 2 — let the evidence pick the problem

Time on random operands of a realistic distribution: on a compute-bound bf16 GEMM (n 3584, k 7168), random inputs took
1.15-1.16x the time of all-zero or all-1.0 ones at m 4096-16384 *(field, E2)*; zeros or constants overstate speed.

First the arithmetic: tiles, dispatch rounds, last-round fill (`grid_pricing.md` §1). Then wall time across shapes,
an ATT trace (`vmcnt`, `lgkmcnt`, `s_barrier`, `ds_*`, `buffer_load_*`, `v_mfma_*`), and the ISA hot loop.

| What the evidence shows | What it usually means |
|---|---|
| `s_waitcnt vmcnt(0)` in front of the MFMAs | global latency is exposed, or the compiler inserted a conservative drain (`datapath.md` §4) |
| `s_waitcnt lgkmcnt(0)` or `ds_*` stalls | LDS latency, bank conflicts, or a scalar load in the same window |
| Time in `s_barrier` | wave drift or too many rendezvous; check the wave → SIMD mapping first |
| Few MFMAs per memory instruction | the loop body or its schedule |
| Dense MFMAs but poor wall time | tile shape and rounds, occupancy, the store path, or the power cap |

Symptom table with first actions and the hot-loop instruction count: `../flydsl/guides.md` § gemm-optimization
(FlyDSL's §8.4, §9); trace reading: `../profile.md` § kernel-trace-analysis.

**Two misreadings.**
- TF/s rising with K does not prove memory-bound: a fixed per-tile cost gives the same curve (`grid_pricing.md` §6).
- A busy matrix core is not enough. At the power cap time follows energy per instruction: the same kernel and
  instruction stream ran 1.15-1.16x longer on random than on constant operands at m 4096-16384, 4.8-5.0% at m 2048 (a gap
  that can differ by GPU), none at m 64 *(field, E2)*. A cut in register-file, LDS or datapath traffic can win as
  clock with no counter moving (which unit's traffic matters was not isolated): judge on wall time with random inputs.

## Step 3 — fix in this order

1. Grid and tile (rounds, last-round fill, split-K)
2. Loop design and data path (wave count, staging depth, how operands reach LDS and registers)
3. Waits, fences and schedule
4. Epilogue and store
5. Per-shape configuration (the race)

A race run while steps 1–4 still have known problems may need repeating.

## The round discipline

- **One change per measured round** (a configuration sweep on unchanged code counts as one). Two changes neither add
  nor multiply: on a bf16 FlyDSL split-K GEMM, 2 K-splitting waves (W2) and a 2-slot ring (R2) took 1.23x and 1.31x
  the tuned kernel's time alone at n 1024 k 7168 m 16 and 2.29x together *(field, E3)*. If two must land together, also measure each alone (a 2×2).
- **State the hypothesis before building:** bottleneck, change, expected gain and its ceiling (`grid_pricing.md` §7),
  risk, and the signal that will confirm it.
- **Two levels of validation.**
  - Quick: 3–5 shapes over small, medium and large, high-variance ones included, with a shape on each side of every
    boundary the change can cross (workgroups vs 256 CUs, short and long K per tile, small and large m).
  - Full: every scored shape after every accepted change and any control-flow or layout change. R2 took 0.85x at
    n 4096 k 2048 m 128 and 1.31x at n 1024 k 7168 m 16 *(field, E3)*.
  - Never drop a shape inside a level.
- **Accept mechanically, per shape:** the primary metric beyond the noise floor (`measurement.md`), no scored shape
  regressing beyond its own floor. Not on a mean or a primary shape: each change above that gained more than 5% at
  one shape lost more than 5% at another *(field, E3)*.
- **Escalate on consecutive rollbacks.**
  1. One: write down why it failed.
  2. Two: re-profile from scratch, and list at least three directions from different families (grid and tile, data
     movement, pipelining, occupancy, reference comparison, fusion); do not re-sweep the family that just failed.
  3. Three: read the ISA of the hot loop.
  4. Four or more: compare against the best reference kernel instruction by instruction.
- **No benchmark-only gains.**
  - A cache keyed on an input tensor's identity.
  - A shortcut that assumes uniform shapes or distributions (`../cases/mla_causal_bf16_fixed_rows.md` §1).
  - A packed or reshuffled weight kept across calls where the kernel may keep nothing derived from its arguments
    (`../pitfalls/state_kept_across_calls.md`): repack every call
    (`../cases/bf16_k4096_splitk_hgemm.md`) or have the caller pass it shuffled (`../cases/fused_moe_shuffled_16x16.md`).
  - A gain larger than the change could structurally produce: suspect one of these.

## Recurring mistakes
- Scheduler constants before the bottleneck is proven.
- Tile sizes, wait counts or XCD settings copied without checking the work decomposes the same way
  (`schedule_and_locality.md` §2).
- LDS stages or prefetch added until occupancy or registers collapse.
- Every LDS symptom treated as swizzle without checking the write-to-read distance.
- Tuning one shape until it wins. On a bf16 split-K GEMM at n 1024 k 7168, a per-m table's m=16 row took 1/1.72 of
  the m=128 row's time at m 16 but 1.93-2.03x at m 128-256, and 1.50x at m 16 with n 4096 *(field, E4)*. Score on the served m range plus a shape across each
  boundary, and keep a per-shape table.
- Replacing a measured choice with a model because it agreed on the scored shapes (`autotune.md` §1).

## Verifying a change
1. Correctness first, with a gate that exercises the changed path (`correctness.md` §1).
2. Re-measure the baseline's shapes in the same session, each arm at its own best configuration per shape. A bf16 FlyDSL
   GEMM (n 3072, k 1024) at its own per-m tile beat aiter at the 4 m timed, 512-16384 (aiter 1.07-1.50x); at another m's tile it took 1.10-2.92x and
   lost to aiter at 5 of 8 places *(field, E5)*. An off-configuration arm names the wrong winner: key tile tables per
   m, no nearest-m fallback. Pair the rounds in one session.
3. With trace or ISA evidence, confirm the specific stall moved; if wall time dropped and it did not, find what did
   (the clock, `attribution.md` §4) before building on it.
4. Check that no neighbouring shape regressed.

## Related
`INDEX.md` · `../flydsl/kernels/flydsl_authoring_method.md` · `../flydsl/kernels/flydsl_knob_space.md` ·
`../flydsl/kernels/flydsl_kernel_library.md`

## Evidence
- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] LDS-DMA ring + MFMA 16x16 time over direct-to-VGPR fdot2 GEMV time, pooled over both GPUs: n 896 k 7168 m 1 1.053, m 4 1.011 (tie), m 8 0.928, m 16 0.870, m 32 0.597; n 4096 k 1024 m 1 0.982 (tie), m 4 1.006 (tie), m 8 0.966, m 16 0.694, m 32 0.392; same-arm control 1.000; times on the first GPU, GEMV / ring: n 896 m 4 4.86 / 4.94 µs, m 8 5.92 / 5.46, m 16 8.25 / 7.18, m 32 17.27 / 10.30; n 4096 ring 4.52-4.67 µs at m 1-32, GEMV 11.79 µs at m 32; accuracy SNR ≥ 47 dB (two arms built from one FlyDSL kernel's builders, bf16, n 896-4096, k 1024-7168, m 1-32, HBM cold) check: checks/gemm__workflow__02_step_1_establish_that_it_really_is_a_gem/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, as E1] random-operand time over all-zero / all-1.0 operand time, same kernel and launch, pooled over both GPUs: m 64 1.000 / 0.998 (ties), m 512 1.031 / 1.019 (tie), m 2048 1.048 / 1.050, m 4096 1.164 / 1.154, m 16384 1.163 / 1.162; control 1.001; random-operand kernel time 14.8, 39.0, 86.6, 142.9, 546.4 µs (0.22, 0.68, 1.22, 1.47, 1.54 PF/s) (bf16 FlyDSL GEMM, n 3584, k 7168, m 64-16384) check: checks/gemm__workflow__03_step_2_let_the_evidence_pick_the_problem/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, as E1] arm time over the tuned configuration's time, pooled over both GPUs (W2: 2 K-splitting waves instead of 4; R2: 2-slot LDS ring instead of the tuned 4 or 6): n 1024 k 7168 m 16 W2 1.227, R2 1.311, both 2.291; m 64 W2 1.087, R2 1.005 (tie), both 1.563; m 128 W2 1.082, R2 0.998 (tie), both 1.402; n 4096 k 2048 m 16 W2 1.102, R2 1.078, both 1.460; m 128 W2 0.936, R2 0.850, both 0.886, W2 on R2 against W4 on R2 1.043, R2 on W2 against W2's 4-slot ring 0.947; same-arm control 1.000; accuracy ≥ 30 dB and within 3 dB of the tuned kernel (bf16 FlyDSL split-K GEMM, n 1024-4096, k 2048-7168, m 16-128) check: checks/gemm__workflow__05_the_round_discipline/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, as E1] m=128 row's time over m=16 row's time, one row pinned for every m, pooled over both GPUs: n 1024 k 7168 m 16 1.717, m 32 1.617, m 64 0.922, m 128 0.519, m 256 0.492; n 4096 k 7168 m 16 0.666, m 128 0.333; n 1024 k 2048 m 16 0.998 (tie), m 128 0.513; same-arm control 0.999; accuracy SNR ≥ 47 dB (bf16 FlyDSL split-K GEMM with a per-m configuration table: m=16 row 16x8 tile, M-block 8, 6-slot ring; m=128 row 32x16 tile, 4-slot ring) check: checks/gemm__workflow__06_recurring_mistakes/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, as E1] aiter's time over the kernel's at its own tile: m 512 1.500, m 2048 1.340, m 4096 1.187, m 16384 1.074; own tile against a borrowed tile (borrowed time over own): m 512 at m 1024's 1.180, at m 4096's 2.915; m 2048 at m 512's 1.585, at m 8192's 1.416; m 4096 at m 1024's 1.381, at m 16384's 1.167; m 16384 at m 2048's 1.262, at m 8192's 1.101; aiter's time over the borrowed tile's: m 512 / m 1024's 1.272, m 512 / m 4096's 0.515, m 2048 / m 512's 0.845, m 2048 / m 8192's 0.946, m 4096 / m 1024's 0.860, m 16384 / m 2048's 0.851, m 4096 / m 16384's and m 16384 / m 8192's unstable (the GPUs disagree); control 1.000; one fresh process per arm against paired rounds in one process at m 2048: +0.13 percentage points on the 1.344 gap; accuracy ≥ 85 dB at every tile (bf16 FlyDSL GEMM with a tile tuned per m against aiter's bf16 GEMM, n 3072, k 1024, m 512-16384) check: checks/gemm__workflow__07_verifying_a_change/check_1.py
