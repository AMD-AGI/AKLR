---
title: "Grouped GEMM — working order: layout and skew, mapping and order, fixed cost, then the body"
kind: method
lever: grouped_workflow
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", transposed-operand, variable-k, skew]
flydsl: 0.3.2
basis: measured N=3 (graph timer with the cache flushed, every check run again on a second GPU; E10 and E16 N=2); Unverified records rest on field records, each with its N under Evidence
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py:507-510
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:386-396
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:906-911
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/pytorch/ops/grouped_gemm_fp8.py:806-815
---

# Working on a grouped GEMM

> The order in which to look at a grouped GEMM — NT with M split per group (every MoE expert GEMM; a forward
> pass), NN or NT on a transposed weight (an input gradient, dgrad) and TN with K varying per group (a weight
> gradient, wgrad) — in bf16, fp8 with per-tensor scales, MXFP8 and MXFP4. It does not say which
> configuration wins. The round discipline (one change per round, hypothesis before build, escalation after
> rollbacks, no benchmark-only gains) is in `../gemm/workflow.md` and applies unchanged. Numbers
> marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end. Use them
> for direction and order of magnitude, not as targets. MoE expert GEMMs over sorted token ids have a card of
> their own, `grouped_sorted_tokens.md`; this order applies to them as NT.

## Route here when
You are starting on a grouped GEMM, or a run of rounds has stopped paying and you need to know which layer you
have not audited yet.

| The open question | Card |
|---|---|
| Upper-bound grid, tile → group lookup, empty groups, 64-bit offsets | `grouped_group_mapping.md` |
| XCD partition, band order, longest-first, persistent or one tile per workgroup | `grouped_scheduling.md` |
| Per-tile fixed cost, tile and occupancy per layout, boundary and tail bodies | `grouped_tile_pricing.md` |
| Contraction length per group, hot-group split-K, beta=1 accumulation | `grouped_variable_k.md` |
| fp8 and MX scales, preshuffle, quantization, store forms, GLU/dGLU | `grouped_lowprec.md` |
| Launch path, CUDA graphs, cache keys, the per-shape race | `grouped_host_autotune.md` |
| Shapes, distributions, deployment conditions, per-cell noise, trace FLOPs | `grouped_measurement.md` |
| Gates for skew, empty groups, large G, bodies that must be proven to run, runtime splits | `grouped_correctness.md` |
| A MoE expert GEMM over sorted token ids: the sort, expert blocks, weight cache policy, stage 2 | `grouped_sorted_tokens.md` |
| Main loop, LDS, DMA, MFMA atom, epilogue basics — the same as dense | `../gemm/INDEX.md` |

## 1. What the group dimension changes

- **The M-split grid is an upper bound; put the surplus exit before the K loop.** M is cut at group offsets that
  exist only on the device. Cutting at group boundaries costs at most one short tile per group, so
  `(ceil(M_total / BM) + G) · n_blocks` workgroups cover any distribution with no host read of the offsets
  (Turbo: `grouped_gemm_bf16_kernel.py:507-510`, `grouped_gemm_fp8_kernel.py:906-911`;
  `grouped_group_mapping.md` §2–§3). A surplus workgroup that exits before its K loop costs nothing measurable:
  on a FlyDSL a4w4 fused MoE (model_dim 6144, inter 2048, 33 experts, top-9, BM 16–128), the upper-bound grid
  with a device exit showed no difference against an exact host-counted grid (0.996–1.002) at 16–4096 tokens,
  balanced and one-hot routing, 10–33 surplus tiles, up to 33 of 42 tiles of the grid *(field, E13)*, so a
  tighter grid bound is not worth tuning on such a kernel. The fp8 grid exits the surplus on the device
  (`grouped_gemm_fp8_kernel.py:386-396`); the bf16 grouped NT runs it as zero-row tiles through the whole K loop
  (`grouped_group_mapping.md` §3; its cost is under § Unverified records). A variable-K wgrad's plain grid is
  exact (`G × tiles_per_group`) and the offsets set each tile's trip count; a deterministic split-K adds a fixed
  head of split ids that the offsets enable or retire (`grouped_gemm_fp8_kernel.py:3959-3965`,
  `grouped_variable_k.md` §9).
- **Skew.** Real routing is uneven, changes per batch and leaves some groups empty. A kernel that is fast on a
  balanced distribution is a hypothesis until the skewed cells agree.
- **Three layouts, three bottlenecks.** Settle which layout you are on before reusing a lesson.

| Layout (where it occurs) | Operands | Where token skew lands | What usually binds |
|---|---|---|---|
| M split, NT (MoE expert GEMMs; forward) | `A[M_total,K] × B[G,N,K]` | M tiles per group; tiles cost the same | per-tile fixed cost; L2 reuse of a group's slab |
| M split, transposed weight (dgrad) | NN, or NT on a transposed copy | as NT | as NT, plus transposed weight reads (NN) |
| K per group, TN (wgrad) | out `[G,N,K]`, contraction = the group's `M_g` tokens | each tile's contraction length | unequal tiles; short groups' full grids |

Turbo's MXFP8 dgrad is the NT form on a transposed weight copy (`grouped_gemm_fp8.py:806-815`).

On a sorted-token MoE forward, one-hot routing (every token on the same top-k experts) is the easy case, not the
worst, because it reads fewer experts' weights; a long-tail routing is the one that loses. *(field, E14)* On a
FlyDSL a4w4 fused MoE (model_dim 6144, inter 2048, 33 experts, top-9), one-hot took 0.546× the balanced time at
16 tokens and 0.799× at 256, where weight reads bind, no difference at 1024 tokens, and 0.968× at 4096, a 3%
gain that can differ by GPU and is to be timed at your own shape. *(field, E15)* On one with model_dim 6144,
inter 256, 257 experts, top-9, one-hot took 0.475× / 0.597× / 0.700× the balanced time at 512 / 1024 / 4096
tokens, while a Zipf routing over the 256 routed experts (the busiest holding 433–3404 routes against 18–144
balanced) took 1.168× / 1.202× / 1.057×. What the Zipf loss comes from was not profiled. Score a forward on a
long-tail routing as well as a one-hot one.

## 2. Step 0 — reference kernels and the body the benchmark reaches

- **Start from a reference kernel**: for group offsets over contiguous rows, Primus-Turbo's grouped GEMMs
  (`INDEX.md` § Expert GEMM (grouped GEMM)); for rows gathered by sorted token ids, FlyDSL's and aiter's MoE
  kernels (`grouped_sorted_tokens.md` §1).
- **Know which body each scored cell runs** before the first timing: persistent or one tile per workgroup,
  masked or whole-loop wgrad, split-K or not. A benchmark that passes one optional argument the deployment
  does not pass can optimize a different kernel (`grouped_measurement.md` §2).
- **Write down the deployment's operating point**: groups per call, per-call tokens per group, the histogram,
  K padding, beta, eager or graph (`grouped_measurement.md` §2).

In FlyDSL: `../flydsl/moe.md` § grouped_workflow §2.

## 3. Step 1 — name the layout and where its skew lives

1. **Is the skew in the tile count or in the cost per tile?** In the tile count (NT/NN), contiguous XCD slices
   are the map that skew hurts; the hardware round-robin and short bands are not hurt. *(field, E10)* On a bf16
   Triton grouped NT GEMM (256×256 tiles, one a workgroup, only the workgroup → tile map changed) under a 32:1
   skew of 256-aligned group sizes, at G=32, M=131072, N=3072, K=4096 (6144 tiles; a group's B is 24 MiB, over
   the 4 MiB L2 of an XCD), a contiguous eighth per XCD took 1.043× its balanced time and 1.119× the
   round-robin's under skew, while round-robin, 2-tile and 32-tile bands showed no difference (1.002–1.009). At
   M=16384 (768 tiles) contiguous took 1.033× its balanced time. Penalties of 3–4% like these can differ by GPU;
   time them at your own shape. With a group's B at 2 MiB (G=32, N=512, K=2048, 512 tiles) contiguous showed no
   difference, and with G=8 every map ran as fast or faster skewed (contiguous 0.925×, round-robin 0.966×,
   32-tile bands 0.968×; the 3% gains are small and can differ by GPU). So do not deal contiguous slices on a skewed NT/NN kernel, and do not expect a
   round-robin or banded one to lose to skew; the group-aligned band deal is in `grouped_scheduling.md` §3. In
   the cost per tile (variable-K wgrad), an XCD partition coarser than one tile adds imbalance in proportion to
   the skew (`grouped_scheduling.md` §1–§2): *(field, E18)* on a bf16 Triton variable-K wgrad (G=32, 2944×1536
   output, 32768 tokens, 60% of them in one group), 8 contiguous XCD slices took 5.75× the round-robin's time.
2. **Are the tiles equal in cost?** Equal (NT/NN): once every dispatch round is full, longest-first has nothing
   to balance. *(field, E16)* On the same GEMM and skew, the order of the groups (large-first against
   small-first) showed no difference with 768–6144 tiles (3–24 rounds of 256 CUs; G=8 and 32, N=3072, K=4096);
   with 512 tiles (2 rounds; G=32, M=65536, N=512, K=2048) large-first took 1.043×, a small gap that can differ
   by GPU. At 1–2 rounds, time both orders at your own shape. Tile order inside a group and L2 reuse:
   `grouped_scheduling.md` §4. Unequal (variable-K wgrad): longest-first and the choice of its direction on the
   device are in `grouped_scheduling.md` §5.
3. **Which distributions decide?** Balanced, moderate and heavy skew, a near one-hot case and empty groups
   (`grouped_measurement.md` §1). Take the worst of them as the score of an ordering change.

## 4. Step 2 — audit group mapping and tile order before the body

In the measured kernels, index and order changes outside the main loop were among the largest single gains.
Ask, in order:

1. **What does a tile pay to find its group?** Count the prologue instructions. A per-tile O(G) search costs in
   proportion to G against the tile's K steps; a lane-resident prefix table with a ballot count replaces it
   (`grouped_group_mapping.md` §5). *(field, E17)* On a bf16 Triton grouped GEMM (128×128×64 tiles, M=16384,
   N=2880, only the lookup changed; the search a serial loop, not hand-written scalar code), the search took,
   with one tile a program / 256 persistent programs: 1.29× / 1.38× the table's time at G=256, K=2880 (45 K steps
   a tile) and 3.29× / 3.11× at G=256, K=512 (8 K steps, skewed groups); no difference / 1.030× at G=32,
   K=2880 (a 3% gap that can differ by GPU; time it at your own shape) and no difference / 1.164× at G=32,
   K=512; no difference on either grid at G=8, K=2880; 0.936× / 1.066× at G=8, K=512, where a persistent program
   builds its table once for many tiles. Replace the search at G=256, and in a persistent grid at G=8–32 with 8 K steps a
   tile; at G ≤ 32 with one tile a program, race the two forms. **When MFMA counts match the reference's and the kernel is still
   slower,** check the clock at the power cap (`grouped_measurement.md` §7) and the tile length
   (`grouped_tile_pricing.md` §6) next to the lookup.
2. **On an over-launched grid, does the exit test the raw workgroup id before any XCD remap?** With the remap
   first, the dead ids all land on one XCD (`grouped_group_mapping.md` §4).
3. **Does the XCD partition match where the skew lives** (Step 1)? On a variable-K wgrad, group-major order with
   the hardware round-robin, in place of a group-interleaved order under a contiguous XCD remap, removed a skew
   collapse (`grouped_scheduling.md` §3).
4. **Do the layouts share a configuration they should not?** Give NT (M-split) and variable-K wgrad each its own
   default and its own race: which XCD order wins moves with tokens per group and skew inside each layout.
   *(field, E18)* With bid % 8 round-robin against 8 contiguous XCD slices: on an MXFP4 FlyDSL fused MoE NT
   (model_dim 4096, inter 4096, 32 experts, top-2, GROUP_M 4, 16 MiB of gate-up weight an expert), round-robin
   took 0.927× the slices' time at 16384 tokens (1024 rows an expert) and 1.170× at 65536 (4096 rows an
   expert); on a bf16 Triton variable-K wgrad (G=32), 0.174× under heavy skew and 1.037× on balanced groups, a
   small gap that can differ by GPU. Race each layout over the tokens per group and the skewed distributions it
   is served at, and score the worst.

**Judge this layer by balance counters, not by L2 hit rate.** A static partition shows as identical MFMA and L2
counters across distributions with `GRBM_GUI_ACTIVE` apart: idle CUs, not memory and not latency
(`grouped_group_mapping.md` §4).

## 5. Step 3 — price the per-tile fixed cost against the steady state

Fit `t_tile = F + n_kblocks · P` over a K sweep (`../gemm/grid_pricing.md` §6; its systematic errors
are in `../gemm/attribution.md` §7). Then compare `P` with the dense kernel of the same dtype.
- **State whether an MFMA utilization is wall or steady state.** The wall reading is the steady-state one times
  the share of time outside the fixed cost, 1 − F/t, with F from a fit `t = F + K · P` that keeps one kernel
  configuration. *(field, E19)* On aiter's dense bf16 GEMM at N=4096 that share was 0.49 / 0.65 / 0.79 / 0.88 /
  0.93 at K 512 / 1024 / 2048 / 4096 / 7168 for M=2048 (F 7.0 µs, P 12.8 ns per K element) and 0.24 / 0.59 /
  0.67 / 0.81 / 0.87 for M=256 (F 3.7 µs, P 3.9 ns): with few K steps a wall reading understates the loop by
  up to 4×, at K=7168 by 7–13%. A low wall reading on a kernel with few K steps per tile says "tiles too short"
  before it says "the loop is idle". Hold one K out of the fit: aiter's fp8 blockwise GEMM at M=2048, N=4096,
  fitted over K 512–4096 (F 10.2 µs, P 8.79 ns), predicts 73.2 µs at K=7168 and reads 110.1 µs; a baseline that
  dispatches per shape can change kernel with K.
- At the power cap, cycle savings convert to wall time at a shape-dependent rate
  (`../gemm/attribution.md` §4); on the grouped table where it was measured, the lower rate was the
  skewed worst cell (`grouped_measurement.md` §7).

Where `F` comes from and what removes it: `grouped_tile_pricing.md`.

## 6. Step 4 — levers per layout

- **M split per group (NT/NN: MoE expert GEMMs, forward, dgrad):** group lookup, exit and remap order,
  group-aligned XCD band, boundary and tail bodies,
  per-tile `F` (`grouped_group_mapping.md`, `grouped_scheduling.md`,
  `grouped_tile_pricing.md`).
- **K varying per group (TN, wgrad):** group-major order, longest-first direction, splitting the hot group's
  contraction, scale timing, the
  store cost of short groups, beta=1 (`grouped_variable_k.md`, `grouped_scheduling.md`).
- **fp8 and MX:** scale delivery and packing, preshuffle, quantization share, K padding, fused GLU/dGLU
  (`grouped_lowprec.md`).
- **Any layout:** host launch path, graph or eager, the race's scoring points (`grouped_host_autotune.md`).

## 7. Usually dead

Each entry held where it was measured. Reopen one only with a probe that shows its precondition changed.
- **One launch per group instead of one grouped launch.** With the same kernel, per-group launches were never
  faster; what decides is the tiles a group has (m-tiles × N/256) against 256 CUs. *(field, E12)* On aiter's
  bf16 persistent Triton grouped GEMM (256×256×64 tile, 8 waves, 256 programs, one binary for every arm; N=4096,
  K=7168), G launches showed no difference against one grouped launch at 2 and 4 whole rounds a group (8×8192
  and 4×16384 rows), took 1.022× its time at exactly one round (8×4096 rows; a 2% gap that can differ by GPU),
  1.128× at K=1024, 1.316× with 8 skewed groups (51 down to 2 blocks of 256 rows), 1.530× with a 16-tile tail a
  group (8×4352 rows), 3.51× at a quarter round (8×1024) and 11.65× at 32 groups of 256 rows. Per-group calls of
  a dense library kernel (`torch.mm` on hipBLASLt) beat the grouped launch only where groups fill whole rounds:
  the grouped launch took 1.181× their time at 8×4096 rows and 1.196× with the skewed groups, but 0.844× at
  8×1024 and 0.553× at 32×256. That gain is the library kernel's, not the launch split's: the grouped launch
  over 8 weights showed no difference against the same kernel run as one dense GEMM over one weight, and that
  dense call took 1.277× hipBLASLt's. Below one round a group, keep one grouped launch; at several whole rounds,
  race a library kernel per group.
- **A persistent wgrad that walks one tile position across all groups.** With unequal tiles and a grid divided
  by G it lost far more than it saved (`grouped_scheduling.md` §6).
- **Pairing remainder tiles into equal-cost work.** Equalize workgroup lifetime, not MFMA count
  (`grouped_scheduling.md` §7).
- **Interleaving groups tile by tile** (`group = tile % G`; band-level interleave is a different lever,
  `grouped_scheduling.md` §3). Locality inside a group outweighs spreading experts over neighbouring
  workgroups.
- **Wider group spans in the XCD or L2 order.** On variable-K wgrad, every hand-set super-block span and an
  in-group contiguous remap lost to the automatic span with the hardware round-robin
  (`grouped_scheduling.md` §2); one global `GROUP_M` across K lost where K changed (§4 there).
- **`BLOCK_N = 128` on an MXFP4 whole-loop NT body** to cut N padding timed slower, though only on a build
  whose output was not yet correct; halving the N tile halves the reuse of each A tile
  (`grouped_tile_pricing.md` §1).
- **Occupancy-2 rebuilds of an MXFP4 grouped NT body** (8 waves splitting the same 256×256 tile): splitting the
  tile halves each wave's MFMA stream. This does not make the opposite (1 wave per SIMD with AGPR
  accumulators) a rule; that move measured both ways (`grouped_tile_pricing.md` §2).
- **Moving the beta=1 read-back of C into the main loop** at one wave per SIMD spills
  (`grouped_variable_k.md` §10).

## 8. Rules that save rounds

- **A one-geometry benchmark overfits structure gates.** *(field, E7)* On an MXFP4 FlyDSL fused MoE for few
  tokens, a gate that unrolls the tensor-parallel stage-2 walk when M · (inter / 128) ≤ 8, tuned at model_dim
  4096, 256 experts, inter 512, was right there (the runtime loop took 1.108× the unrolled walk's time at 2
  tokens, no difference at 4). At other geometries it sent 6 places to the runtime loop and 4 of them lost: the
  loop took 1.146× at model_dim 4096, 32 experts, inter 2048, 1 token, and 1.030–1.035× at inter 2048 with 2
  tokens and inter 256 with 8 tokens (model_dim 4096 and 7168); 3% gaps like these can differ by GPU and are to
  be timed at your own shape. Over 1–8 tokens the loop never won by 2% or more. Race both arms of a gate on at
  least three model geometries (model_dim, inter_dim, expert count) and on both sides of its threshold
  (`grouped_measurement.md` §1); write the gate on the quantity that moves the crossover, or drop it where one
  arm never loses.
- **A gain larger than the structure allows** can mean the benchmark took a uniform-distribution shortcut or
  reused tensor identities; check both before accepting it (`../gemm/workflow.md` § The round discipline). A
  gain that vanishes under skew is benchmark overfit; revert it.
- **Carry the parent kernel's measured dead ends into the plan.** A direction that the kernel it was derived from
  measured negative is reopened only with a probe that shows a changed precondition (§7).
- **Re-measure on the current tree.** A probe tree copied before a refactor stops reaching the code it tests
  (`grouped_measurement.md` §4).

## Verify
- [ ] The layout and where its skew lands are written down for every scored cell.
- [ ] The body each cell runs (persistent or not, masked or whole-loop, split or not) is logged.
- [ ] `F` and `P` are fitted before any main-loop work.
- [ ] Every kept change was measured on balanced and heavy-skew inputs and on more than one model geometry.
- [ ] § Usually dead was read before the plan was written; a reopened entry names the precondition that changed.

## Related
`INDEX.md` · `../gemm/workflow.md` (round discipline) · `../gemm/grid_pricing.md` ·
`../gemm/attribution.md` · `../gemm/schedule_and_locality.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §1, on Primus-Turbo's bf16 grouped NT, whose surplus workgroups run the whole K loop with zero rows: each cost
  about half a live tile's time *(field, E9)*.
- §1 **Fixed costs per tile and per group.** Every tile finds its group; a variable-K wgrad restarts its prologue and
  pipeline at every group; a group with a handful of tokens still pays a whole tile. Dense GEMMs have none of
  this, and it is often the whole gap: where it was measured, the grouped main loop ran at dense speed and the
  loss was MFMA idle time around tiles and group boundaries (`grouped_variable_k.md` §1,
  `grouped_tile_pricing.md` §6).
- §1, on Primus-Turbo's tensorwise fp8 grouped GEMMs: *(field, E1)* forward and dgrad stayed close to their
  balanced throughput under skew; only wgrad lost a large share of it (`grouped_variable_k.md` §1).
  *(field, E2)* The long tails of forward and dgrad calls in a training trace came from overlap with
  collectives, not from skew (`grouped_measurement.md` §3).
- §5 In the two grouped kernels priced this way `P` matched the dense rate (MXFP4) or beat the reference's (MXFP8
  NT) and the loss sat in `F`; a kernel with the faster
  steady state still lost to a reference whose tiles ran several times as many K iterations
  (`grouped_tile_pricing.md` §6).
- §5, on Primus-Turbo's MXFP8 grouped NT: *(field, E3)* one kernel read 60% MFMA utilization over the wall
  (M=2048, 4096×7168), and on another build and shape an estimated 87% in the steady-state window (measured
  utilization ÷ the share of time outside the per-tile fixed cost).
- §7 **A hand-written whole-loop wgrad.** *(field, E4)* On an MXFP8 variable-K wgrad it lost to the production
  chunked body once scales were applied (`grouped_variable_k.md` §4); *(field, E5)* without scales it won only
  5–7% on three shapes (K 4096 and 2048) and lost 51–59% at K=7168 and 2880×2880 (on one, a 16×28 tile grid turned
  its per-phase barrier and drain into stalls).
- §7 **LLVM scheduler options on a hand-scheduled grouped body** (`max-memory-clause`, `post-misched`,
  `lsr-drop-solution` on a body pinned by `s_setprio`, `sched_barrier` and explicit waits). *(field, E6)* +0.06% over
  24 samples; the ISA differed by 1 instruction of 4975. Diff the ISA before benchmarking any "zero-risk" compiler
  option (`../gemm/schedule_and_locality.md` §3). On a dense tile that spilled, the scheduler strategy
  `iterative-ilp` removed the spills (same section): race it where the body is not pinned.
- §8 **When the goal is to beat a specific kernel, dump its ISA and dispatch metadata first.** Compare waves per
  SIMD, accumulator class, K iterations per tile and synchronization instructions per MFMA (waits, barriers,
  priority changes, `s_nop`) rather than MFMA utilization. *(field, E8)* In the measured case the candidate's
  derived steady state per K-iteration was already faster (against an upper bound for the reference's) and the
  whole gap was tile length (`grouped_tile_pricing.md` §2, §6).

## Evidence

A FlyDSL version is given only where the cited run, or another round in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. `Turbo fork <rev>` names the Primus-Turbo fork commit that ran, where the record gives one. A ratio is
the time of the arm named first over the time of the arm named second.

- E1 [2026-08, gfx950, FlyDSL ?, Turbo fork 527e62c7, N=3 baseline reads, the tuning run's in-process bench, ratio = skewed / balanced throughput] forward and dgrad held 0.91–1.01 of their balanced throughput under skew; the base wgrad fell to 0.654–0.670 (gate_up) and 0.327–0.330 (down) on a one-hot distribution (gpt-oss-20b tensorwise fp8, G=32, 131072 tokens)
- E2 [2026-08, gfx950, FlyDSL ?, Turbo fork 527e62c7, N=? (one rank-0 trace, steps 30–32), training trace, kernels paired with ops by External id] in every layout the long-tail calls (duration above 1.3× the median) overlapped NCCL kernels for 96–100% of their duration on average, the other calls 0–7% (gpt-oss-20b training trace, forward / dgrad / wgrad; Primus-Turbo@c932b278)
- E3 [2026-07, gfx950, FlyDSL ?, Turbo fork rev ?, N=?, rocprofv3 PMC averaged over the wall] the MXFP8 grouped NT kernel read MfmaUtil 60.2% (`kernel_grouped_mxfp8_nt`, M=2048, 4096×7168)
- E4 [2026-07, gfx950, FlyDSL ?, Turbo fork rev ?, N=?, caches cleared] with scales the whole-loop wgrad ran 811–813 µs against the production chunked body's 479 µs; without scales 445 µs (grouped MXFP8 variable-K wgrad, B=8, M=4096, N×K=4096×4096)
- E5 [2026-07, gfx950, FlyDSL ?, Turbo fork rev ?, N=?, ?] without scales the whole loop was 5–7% faster on three shapes (K 4096 and 2048) and 51–59% slower at K=7168 and 2880×2880; on 4096×7168, a 16×28 tile grid, MfmaUtil was 29.9 against 54.8 with no workgroup imbalance (grouped MXFP8 variable-K wgrad, a build deleted unmerged)
- E6 [2026-08, gfx950, FlyDSL ?, Turbo fork rev ?, N=24, palindrome-order A/B] the LLVM scheduling hints read +0.06%; the two binaries' opcode histograms differed by 1 instruction of 4975 (s_waitcnt +2, s_mov_b32 −1) (MXFP8 grouped NT, the tuning run's gpt-oss bench)
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] runtime-loop over unrolled stage-2 walk, the gate `M · (inter / 128) <= 8` choosing the unrolled one: 1.108 / 0.986 at 2 / 4 tokens (model_dim 4096, 256 experts, inter 512, the geometry it was tuned at); 1.018 / 1.033 at 4 / 8 tokens (model_dim 4096, 256 experts, inter 256); 0.995 / 1.007 at 2 / 4 tokens (model_dim 7168, 384 experts, inter 512); 1.146 / 1.030 at 1 / 2 tokens (model_dim 4096, 32 experts, inter 2048); 1.000 / 1.035 at 1 / 8 tokens (model_dim 7168, 384 experts, inter 256); control 1.000 (MXFP4 FlyDSL fused MoE for few tokens, top-6, tensor-parallel stage 2; the arms differ only in the gate) check: checks/moe__grouped_workflow__08_8_rules_that_save_rounds/check_1.py
- E8 [2026-08, gfx950, FlyDSL ?, Turbo fork rev ?, N=?, one trace, arms interleaved; per-K-iteration times derived from the tile time and a priced fixed cost, the reference's an upper bound] the MXFP8 NT candidate's steady state was 11–14% faster per K-iteration than the reference (1.164 against 1.31–1.35 µs), and its tiles ran 23 K-iterations against the reference's 134 (gpt-oss forward down balanced, 2.272 TFLOP; reference `kernel_grouped_tn_wgrad_4wave_0`)
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=9 rounds in one process, arms rotated, median of 20 calls each; ISA of the same binary] Turbo ca1fdd67 bf16 grouped NT (`kernel_grouped_nt`), 32 groups of 256 rows, N=4096, K=2048: the upper-bound grid (512 of 1024 workgroups zero-row) +52% against a grid of the 512 live tiles, about 0.149 µs per zero-row workgroup against 0.285 µs per live one; no branch around any MFMA, one `s_endpgm` at the end
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=2, graph timer with the cache flushed, run again on a second GPU] skewed over balanced time under a 32:1 log-uniform skew with 256-aligned group sizes, for a contiguous eighth per XCD / hardware round-robin / 2-tile bands / 32-tile bands, then contiguous over round-robin both skewed: G=32, M=131072, N=3072, K=4096 (6144 tiles) 1.043 / 1.009 / 1.002 / 1.008, 1.119; G=32, M=16384 (768 tiles) 1.033 / 0.975 / 0.986 / 1.003, 0.995; G=8, M=131072 (6144 tiles) 0.925 / 0.966 / 1.005 / 0.968, 1.023; G=32, M=65536, N=512, K=2048 (512 tiles) 1.007 / 0.993 / 0.976 / 0.973, 1.007; controls 1.000 (bf16 M-split grouped NT in Triton, 256×256×64 tiles, one tile a workgroup, only the workgroup → tile map changed) check: checks/moe__grouped_workflow__03_3_step_1_name_the_layout_and_where_its_s/check_1.py
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] G launches over one grouped launch of the same binary: 1.022 (8×4096 rows), 0.994 (8×8192), 0.985 (4×16384), 1.128 (8×4096 at K=1024), 1.316 (8 groups of 51, 32, 20, 13, 8, 5, 3, 2 blocks of 256 rows), 1.530 (8×4352), 3.515 (8×1024), 11.65 (32×256); grouped launch over per-group `torch.mm` 1.181 (8×4096), 1.196 (the skewed groups; the m=1280 group ran on rocBLAS after hipBLASLt raised an internal error), 0.844 (8×1024), 0.553 (32×256); grouped launch over 8 weights over the same kernel as one dense GEMM over one weight 1.017, and that dense call over one dense `torch.mm` 1.277 (8×4096); control 1.000 (bf16 M-split grouped NT, aiter's persistent Triton gmm, 256×256×64 tile, 8 waves, 256 programs, N=4096, K=7168 unless given) check: checks/moe__grouped_workflow__07_7_usually_dead/check_1.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] upper-bound grid with a device exit over an exact host-counted grid, balanced / one-hot routing: 0.996 / 1.001 at 16 tokens (BM 16; 10 / 33 surplus tiles), 0.998 / 1.002 at 256 (BM 96; 25 / 30), 0.998 / 1.000 at 1024 (BM 96; 33 / 30), 1.000 / 1.001 at 4096 (BM 128; 33 / 33); control 1.000 (the whole a4w4 FlyDSL fused MoE call, model_dim 6144, inter 2048, 33 experts, top-9) check: checks/moe__grouped_workflow__01_1_what_the_group_dimension_changes/check_2.py
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] one-hot routing (9 of the 32 routed experts) over balanced routing: 0.546 / 0.799 / 1.004 / 0.968 at 16 / 256 / 1024 / 4096 tokens; control 1.000 (a4w4 FlyDSL fused MoE, model_dim 6144, inter 2048, 33 experts, top-9, the same tensors with only the routing changed) check: checks/moe__grouped_workflow__01_1_what_the_group_dimension_changes/check_1.py
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] over balanced routing, Zipf 1.168 / 1.202 / 1.057 and one-hot 0.475 / 0.597 / 0.700 at 512 / 1024 / 4096 tokens; control 1.000 (a4w4 FlyDSL fused MoE, model_dim 6144, inter 256, 257 experts, top-9; Zipf p(r) ∝ 1/(r+1) over the routed experts, 9 distinct a token) check: checks/moe__grouped_workflow__01_1_what_the_group_dimension_changes/check_3.py
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=2, graph timer with the cache flushed, run again on a second GPU] groups large-first over small-first, 32:1 skew, hardware round-robin: 1.006 (G=32, M=131072, N=3072, K=4096, 6144 tiles), 1.000 (G=32, M=16384, 768 tiles), 0.999 (G=8, M=131072, 6144 tiles), 1.043 (G=32, M=65536, N=512, K=2048, 512 tiles) (the GEMM of E10) check: checks/moe__grouped_workflow__03_3_step_1_name_the_layout_and_where_its_s/check_1.py
- E17 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] per-tile O(G) search over a lane-resident prefix table, one tile a program / 256 persistent programs: 1.285 / 1.376 (G=256, K=2880), 3.287 / 3.106 (G=256, K=512, skewed), 1.002 / 1.030 (G=32, K=2880), 1.013 / 1.164 (G=32, K=512, skewed), 0.993 / 1.011 (G=8, K=2880), 0.936 / 1.066 (G=8, K=512); control 1.000 (bf16 M-split grouped GEMM in Triton, 128×128×64 tiles, M=16384, N=2880) check: checks/moe__grouped_workflow__04_4_step_2_audit_group_mapping_and_tile_or/check_1.py
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] bid % 8 round-robin over 8 contiguous XCD slices: 0.927 at 16384 tokens and 1.170 at 65536 (MXFP4 FlyDSL fused MoE NT, model_dim 4096, inter 4096, 32 experts, top-2, GROUP_M 4); 0.174 with 60.5% of the tokens in one group and 1.037 balanced (bf16 variable-K wgrad in Triton, G=32, 2944×1536 output, 32768 tokens, 128×128 tiles); control 1.000 check: checks/moe__grouped_workflow__04_4_step_2_audit_group_mapping_and_tile_or/check_2.py
- E19 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] aiter's dense GEMMs at N=4096, `t = F + K · P` fitted over K 512–4096: bf16 M=2048 13.93 / 20.14 / 32.86 / 59.81 / 96.71 µs at K 512 / 1024 / 2048 / 4096 / 7168, F 7.0 µs, P 12.8 ns per K element, share outside F 0.49 / 0.65 / 0.79 / 0.88 / 0.93; bf16 M=256 4.88 / 8.90 / 11.31 / 19.71 / 29.56 µs, F 3.7 µs, P 3.9 ns, 0.24 / 0.59 / 0.67 / 0.81 / 0.87; fp8 blockwise M=2048 14.59 / 19.24 / 28.27 / 46.14 µs at K 512–4096, F 10.2 µs, P 8.79 ns, and 110.1 µs at K=7168 against 73.2 µs from the fit; control 1.000 (bf16 M=2048, K=7168) check: checks/moe__grouped_workflow__05_5_step_3_price_the_per_tile_fixed_cost_a/check_1.py
