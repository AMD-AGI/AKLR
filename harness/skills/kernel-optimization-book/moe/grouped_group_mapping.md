---
title: "Grouped GEMM — mapping tiles to groups on the device"
kind: topic
lever: grouped_group_mapping
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", variable-k, skew, empty-groups, large-g]
flydsl: 0.3.2
basis: "measured N=3 (the statements whose evidence lines end with a check: kernel time in a CUDA graph with the cache flushed, compile-time register counts and per-group correctness counts, every check run again on a second GPU); the kernel descriptions are read from source; the Unverified records are a field record with its N under Evidence"
sources:
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/gemm1.py:122
  - ROCm/FlyDSL@dd8373349:kernels/moe/mxfp_moe/gemm1.py:748
  - ROCm/FlyDSL@dd8373349:kernels/moe/moe_2stage_a16wmix/gemm1.py:217
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_utils.py:28
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:97
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:122
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:357
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:386
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:427
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:2072
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:3442
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py:507
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py:654
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp8_kernel.py:474
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:584
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/utils/gemm_helper.py:712
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/utils/prims.py:404
  - cases/fused_moe_shuffled_16x16_few_tokens.md
---

# Mapping tiles to groups in a grouped GEMM

> Every workgroup of a grouped GEMM has to find out, on the device, which group its tile belongs to and which
> rows that group owns. This card covers where the group metadata lives, how the grid is sized without knowing
> the group lengths, how a tile finds its group and what each lookup costs, and how descriptors are built from
> the answer. Descriptor rebase, wave-uniform pinning and XCD basics are the same as for dense GEMM and are
> linked. "FP8", "BF16", "MX8" and "MX4" are Primus-Turbo's
> `primus_turbo/flydsl/grouped_gemm/grouped_gemm_{fp8,bf16,mxfp8,mxfp4}_kernel.py`, "GH" is
> `primus_turbo/flydsl/utils/gemm_helper.py` and "PR" is `utils/prims.py`, all at main `ca1fdd67`; "MOE1" is
> FlyDSL's `kernels/moe/mxfp_moe/gemm1.py`.
>
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end. Use
> them for direction and order of magnitude, not as targets.

## Route here when
- You are writing the prologue of a grouped kernel: reading the offsets, sizing the grid, deciding who exits.
- A grouped kernel issues the same MFMAs as a reference but runs slower, worst on narrow-N or high-G shapes.
- A grouped kernel faults or returns garbage only when a group is empty, or only at large G.
- You are choosing between a pre-built tile table, an SGPR table and a lane-resident table for the lookup.
- You are sizing the grid of a MoE stage 1 or stage 2, deciding which workgroups exit, or finding a tile's expert
  on the device (the sorted-token form: `grouped_sorted_tokens.md` §2).

**Somewhere else if:** the order and XCD placement of tiles across groups → `grouped_scheduling.md`;
tile size, occupancy and boundary bodies → `grouped_tile_pricing.md`; K varying per group →
`grouped_variable_k.md`; the sort, cache policy and stage 2 of MoE expert GEMMs over sorted token ids →
`grouped_sorted_tokens.md`.

## 1. Group metadata stays on the device
- The kernel takes `group_offs[G+1]` (exclusive prefix of the group lengths) as a device tensor and derives
  everything else inside: live tile count, per-group tile prefix, each tile's group and row range. Turbo
  computes the offsets from `group_lens` with a device op (`group_offs_from_lens`,
  `pytorch/kernels/grouped_gemm/grouped_gemm_utils.py:28-33`).
- The host reads no group length on the steady-state path (where Turbo's host syncs sit:
  `grouped_host_autotune.md` §1). It knows `M_total` and `G`, which is all the grid needs (§3). Any decision read
  from the offsets inside the kernel must be a pure function of them so every workgroup reaches the same answer.
  On a Triton grouped-GEMM prologue at G = 8, 32, 256 and 1024 (M_total 4096–262144, BLOCK_M = 128)
  *(field, E19)*: the grid sized from M_total and G alone was captured into a CUDA graph and mapped every tile
  right after a replay with new routing. A host read of the lengths (`.tolist()`) could not be captured at all
  (an unpinned device-to-host copy is refused during capture). Read into a pinned buffer it was captured with no
  error but froze the capture step's grid: replays after the routing changed mapped 1 of 36, 1 of 271, 5 of 367
  and 10 of 2506 tiles wrong, silently.
- Reading `int64` offsets as their low 32-bit word (pass `group_offs.view(int32)` and read element `2g`;
  `_load_go`, FP8:122-127; the table loads use `stride=2`, FP8:360, 370-371) is exact while every token offset is
  below 2^31: 2^31 − 1 read right, 2^31 read as −2^31 and 2^32 + 5 as 5 *(field, E19)*. Byte offsets overflow far
  sooner (§7). It buys no time: in the same Triton prologue the stride-2 int32 load and a contiguous int64 load
  with a truncate showed no difference at G = 8, 32 and 256, and at G = 1024 (M_total 262144) the stride-2 load
  was slower, 15.55 against 14.56 µs for the prologue alone, because Triton does not vectorize the strided
  4-byte loads. Where the language allows, load int64 contiguously and truncate; at large G, time the stride-2
  view against that.
- Nothing in the mapping may assume equal group lengths or lengths that are multiples of BLOCK_M. Real routing
  gives skewed histograms that change every step and contain empty groups. A per-group M baked in as a
  compile-time constant, or an `assert M_g % BLOCK_M == 0`, is wrong for MoE.

## 2. Tiles are cut per group
- A tile of an M-split grouped GEMM (NT or NN: MoE expert GEMMs, forward, dgrad) is a BLOCK_M slice of **one**
  group's rows and reads that group's weights. A row block that crosses a group boundary multiplies the second
  group's rows by the first group's weights: wrong
  results, no fault. A kernel that assigns one group per fixed BLOCK_M row block silently requires every
  group to start on that grid. Turbo's bf16 kernels build one `(group, first row, rows)` entry per M tile
  instead (BF16:513-526).
- Cutting at group boundaries adds at most one short tile per group, so for any lengths the M-tile count is
  at most `ceil(M_total/BLOCK_M) + G` (`m_tile_upper_bound`, BF16:507-510).
- Run any super-tile swizzle on the index **inside** the group, after the group is found, so no super-tile
  spans two weight slabs. Turbo's `_grouped_block_mn` decodes `local = tile - tile_start` and falls back to
  row-major for a group with fewer M blocks than `group_m` (FP8:1886-1935). Band widths:
  `grouped_scheduling.md` §4.
- K varying per group (wgrad) is cut the other way: every group owns the same output tiles, and the skew sits in
  each tile's contraction length (`grouped_variable_k.md`).

## 3. A static upper-bound grid, trimmed on the device

```
grid = (ceil(M_total / BLOCK_M) + G) * n_blocks        # host: M_total, G and N only
live = sum_g ceil(M_g / BLOCK_M) * n_blocks            # device: from group_offs
```

| Dead workgroups leave by | What each one costs |
|---|---|
| `s_endpgm` once `live` is known (FP8:386-396, MX8:486-494, MX4:614-620) | its dispatch and the scan before it |
| a structured `if bid < bound:` around the body (MOE1:770) | the same |
| zero-row tiles: `rows = 0`, descriptor bound 0 (BF16:519-526) | **the whole K loop**: MFMAs still issue |
| a persistent loop `for t in range(bid, live, grid_dim.x)` (FP8:888-890) | none (see scheduling §6) |

The asm exit is `s_cmp_lt_u32 bid, live; s_cbranch_scc1 1f; s_endpgm; 1:` with both operands in SGPRs. A
zero-row tile reads zeros and has its stores dropped, so it is correct, but it runs to the end of its K loop.

- Exit dead workgroups on `bid >= live`: it was never slower than running them as zero-row tiles
  *(field, E20)*. A zero-row tile issues its MFMAs over the whole K loop while its masked loads move no bytes, so
  what it costs is set by where the dead workgroups land on the 256 CUs, not by the dead share. On a Triton bf16
  grouped GEMM (BLOCK_M 256, BLOCK_N 128, N 2048, 16 N blocks):
  - live workgroups many times the CUs (8192 live, 32 a CU; 32 groups of 4096 or 4000 rows, K 2048): zero-row
    tiles cost +2.8% for 512 dead workgroups (5.9%) and +3.0% for 320 dead (3.8%), and no difference at K 512. A
    gain this small can differ by GPU; time it at your own shape before relying on it.
  - live and dead together within one pass of the CUs (128 live + 128 dead = 256; 8 groups of 256 rows, K 4096):
    no difference, though half the workgroups are dead.
  - dead workgroups that add a pass (256 live + 128 dead = 384, 8 groups of 512 rows; 512 live + 128 dead = 640,
    32 groups of 64 rows; K 4096): 87.2 → 138.7 µs (+59%) and 148.2 → 198.2 µs (+34%).

  Before keeping zero-row tiles, count `(live + dead)` workgroups against 256 CUs times the workgroups a CU holds:
  when the dead ones raise the number of passes, they cost a pass.
- The dead share is at most `G / (ceil(M_total/BLOCK_M) + G)` of the M tiles (dead =
  `ceil(M_total/BLOCK_M) + G − Σ_g ceil(M_g/BLOCK_M)` ≤ G), reached when every group is BLOCK_M-aligned: 32 of
  544 M blocks (5.9%) for 32 groups of 4096 rows at BLOCK_M = 256. Dead quadrants likewise still issue their
  MFMAs (`../gemm/grid_pricing.md` §9).
- With the lane-resident table, `live` comes from the wave scan of §5, which needs a full EXEC mask; the exit
  compares wave-uniform SGPR values, so the whole wave leaves together. Put the exit before the first operand
  load.

## 4. Exit on the raw block id; remap over the live count
The order is `if bid >= live: exit`, then `pid = remap(bid, live)`. FlyDSL's MXFP4 MoE stage 1 computes its
bound from `cumsum[0]`, tests the raw `bx`, then, when `xcd_swizzle > 0`, applies its XCD remap over that bound
(MOE1:748-774). Turbo exits on the raw id and then remaps over the live tile count
(`xcd_remap_pid_u(t, total_tiles, ...)`, FP8:386-412; `xcd_band_remap_pid`, MX4:614-629).
- aiter's FlyDSL MoE stage 1 with `xcd_swizzle > 0` has the order the next bullet warns about: it remaps over
  the grid bound (`grid_y` from `size_expert_ids_in`) and then tests the remapped block against `num_valid_ids`
  (S1). A kernel started from it inherits the cost measured below.
- **Remap over the grid bound and exit on the remapped id, and the dead ids all land on the last XCD, or on the
  last few once more than grid/8 ids are dead.** A contiguous remap gives each XCD a slice of `[0, grid)`; the dead
  range is the top of `[0, grid)`, so it fills the last slice first, and the hardware's static `bid % 8` split
  cannot rebalance it. Predict the cost as the makespan `max over XCDs of live tiles / (live / 8)`. On a Triton
  bf16 grouped NT GEMM (256 × 256 tiles, N = K = 2944, one tile a workgroup, MOE1's XCD remap) the slowdown
  tracked that prediction while each CU ran several tiles *(field, E21)*: 32 groups of 4096 rows (grid 6528,
  25 workgroups a CU, 384 dead ids) 6290.6 → 6755.8 µs (+7.5%, predicted 6.25%), +5.3% at K = 768; 32 groups of
  512 rows (grid 1152, 384 dead ids spread over the last 3 XCDs) 856.0 → 1228.2 µs (+43%, predicted 50%). The
  prediction overstates small and single-pass cases: skewed unaligned lengths at G = 32 (192 dead ids, predicted
  3.0%) and 8 groups of 16384 rows (96 dead ids, predicted 1.6%) showed no difference, and 8 groups of 1024 rows
  (grid 480, under 2 workgroups a CU, predicted 25%) read +2.2%, a gap small enough to differ by GPU. The dead
  share, and with it the cost, is largest at few rows per group and large G (§3).
- **Remap over `live` but exit on the remapped id, and ids at or above `live` map into the live range**: the
  ids below `live` already cover every tile once, so some tiles are computed twice and none is skipped. With
  MOE1's remap (`xc·(live//8) + min(xc, live%8) + pid//8`) 7/8 of the dead ids landed on live tiles at the six
  shapes above *(field, E21)*: 336 of 384, 168 of 192 and 84 of 96 tiles ran twice, none three times, none
  skipped. A plain store hides it; a beta = 1, accumulate or atomic epilogue adds those tiles twice. The
  duplicates also cost time against the right order: +7.7% (32 × 4096 rows), +6.1% (the same at K = 768), +56%
  (32 × 512 rows), +5.9% (8 × 1024 rows), and +3.0% and +3.3% on the skewed G = 32 and the 8 × 16384 shapes, two
  gaps small enough to differ by GPU. For any other remap, count per-tile executions with an atomic counter over
  every `live` you can launch.
- Check the remap is a bijection for every `live` you can launch (`../gemm/schedule_and_locality.md`
  §2). Which remap to use: `grouped_scheduling.md` §2–§3.

## 5. Tile → group lookup: four forms and their price

| Form | Per-tile cost | Limit |
|---|---|---|
| pre-built tile table (torch ops on the device before the launch), one `(group, first row, rows)` row per M tile (BF16:513-526) | three loads | extra device ops per call |
| SGPR table: `s_buffer_load`, SALU scan and pick (GH:712-738; FP8:357-366) | O(G) SALU on `lgkmcnt`, grows with G against the tile's K steps (below) | SGPR budget |
| lane-resident table, wave scan, ballot (GH:741-775; FP8:367-380; MX4:584-637) | O(1) | full EXEC to scan |
| per-tile O(G) compare/select over all groups (MX8:474-527) | O(G) VALU | grows with G |

The bf16 table is built on the device with `cumsum` + `searchsorted` and is as long as the grid bound. Turbo's
fp8 kernel uses the SGPR table only for G ≤ 8 (`_SGPR_GO_MAX_G`, FP8:97-100) and the lane-resident table above
that; the lane table takes `ceil((G+1)/64)` VGPRs.

**What to build first.** On a Triton bf16 grouped GEMM (M split per group, NT, 128 × 128 × 64 tiles, 8 warps,
M = 16384, N = 2880, G = 8–256, K 512 and 2880, balanced and skewed loads, 2944–6233 live tiles), with only the
lookup changed *(field, E22)*:
- The in-kernel lane-resident lookup beat a tile table pre-built with torch ops before the launch (cumsum,
  searchsorted and gathers, about ten small kernels) at every place: by 10–30% at K = 2880 and 49–118% at
  K = 512, 83–102 µs of extra work a call.
- A persistent grid of 256 programs was 13–34% slower than one tile a program at every place, whatever the
  lookup. A persistent path has to beat the plain grid at your shape before its lookup form matters.

**Lane-resident table** (the default for a new kernel):
- Entry i sits in lane `i % 64` of chunk `i // 64`. Each lane computes its group's tile count,
  `ceil(len_g / BLOCK_M) * n_blocks`; lanes past G hold 0.
- Inclusive wave scan in six DPP steps: `row_shr` 1, 2, 4, 8, then `row_bcast15` with row mask 0xA and
  `row_bcast31` with row mask 0xC, `bound_ctrl` set so shifted-in lanes add 0 (`_wave_prefix_add_i32`,
  PR:404-411). It needs a full EXEC mask, so run it at kernel entry, before any branch.
- The owner of tile t is the number of lanes whose inclusive prefix is ≤ t: one `ballot` plus a popcount
  (`_wave_count_le_i32`, PR:420-430). On a monotone table that count is the group index. An empty group ties
  with its successor and is skipped; lanes past G hold the total and never count.
- `v_readlane` with a wave-uniform lane brings the group's entries into SGPRs, so the address arithmetic
  after the lookup stays scalar.
- Against an O(G) scalar scan of the offsets, in the kernel above *(field, E22)*: with one tile a program (one
  scan each) no difference at G = 8 and 32 with K = 2880 and at G = 32 with K = 512, and the scan was faster at
  G = 8, K = 512 (81.3 against 86.9 µs). There Triton compiles the scan to `s_load_dwordx8` + `s_cmp` and the
  lane table's [G]-vector cumsum in an 8-warp program to DPP plus LDS and 14 `s_barrier`s; a single-wave ballot
  in FlyDSL or HIP is cheaper, so this crossover may move. At G = 256 the lane table won by 26–28% at K = 2880
  and 3.3× at K = 512 (171.6 against 564.6 µs). Rescanned per tile in a persistent loop, the scan cost +5.4% at
  G = 8, K = 512, +16% at G = 32, K = 512, +38–40% at G = 256, K = 2880 and 3.1× at G = 256, K = 512, no
  difference at G = 8, K = 2880, and +3.0% at G = 32, K = 2880, a gap small enough to differ by GPU. What decides
  is G against the work of one tile, its K steps (K / 64 here: 8 at K = 512, 45 at K = 2880). Use the
  lane-resident table above G = 8; at G ≤ 8 time a scalar scan against it at your shortest K. Turbo's fp8
  per-tensor NT/NN tile decode uses the same lane-resident lookup past G = 8 and keeps the whole table in SGPRs
  at or below it (`_SGPR_GO_MAX_G`, FP8:96-100).

**SGPR table.** Loads go through the scalar cache and a consumer waits on `lgkmcnt` (`_sload_i32`, PR:434-445).
Its limit is the SGPR budget: 102 addressable SGPRs per wave (CDNA4 ISA; hipcc reports 106 with VCC and the
reserved ones). Two `[G+1]` tables take 2(G+1) scalars. In a bare HIP tile loop compiled for gfx950
*(field, E23)* two tables fit up to G = 40 (82 table scalars, 106 SGPRs, no spill) and spilled 32 SGPRs at
G = 48; at G = 32 (66 table scalars) the loop used 90. So two G = 32 tables overflow once the kernel's own scalars
pass about 40. Read the SGPR count and spills in the ISA at your largest G, or keep one table, or use the
lane-resident table.

**Per-tile O(G) scan.** Its price is a fixed amount per tile, set by G against the tile's K steps (numbers
above, E22): nothing measurable at G ≤ 32 with one tile a program, 3–16% at G = 32 rescanned per tile in a
persistent loop, 26% to 3.3× at G = 256, the most at K = 512. To separate it from the per-K-step cost, fit a K
sweep (`grouped_tile_pricing.md` §6).

**Do not copy the whole table into every lane.** Holding all `[G+1]` entries in each thread's VGPRs across a
tile loop costs at least G+1 VGPRs per lane, against `ceil((G+1)/64)` for the lane-resident table. In the bare
HIP tile loop (gfx950) *(field, E23)* the per-lane copy took 16, 52 and 69 VGPRs at G = 8, 32 and 64, reached
the 128-VGPR cap of a 1024-thread launch bound at G = 128 and spilled 40 B a lane to scratch there and 552 B at
G = 256; the lane-resident table took 4–7 VGPRs at G = 8–256, with no scratch. Its time cost was not measured.

**Monotone group carry (persistent loops).** A workgroup that walks tiles in increasing order only moves
forward through the groups: carry the group index and its bounds, and read the table only when a tile crosses
into the next group. In the persistent kernel above (256 programs) *(field, E22)*, against a per-tile O(G)
rescan it was faster by 6.1% at G = 8, K = 512, 14% at G = 32, K = 512, 35–38% at G = 256, K = 2880 and 2.9× at
G = 256, K = 512, showed no difference at G = 8, K = 2880, and was 2.5–2.7% faster at G = 32, K = 2880, a gap
small enough to differ by GPU. Against the lane-resident lookup it showed no difference at K = 2880 for
G = 8–256 balanced and at G = 8, K = 512; the lane table was faster by 2.0% at G = 256, K = 2880 skewed and
2.3% at G = 32, K = 512, gaps small enough to differ by GPU, and by 7.1% at G = 256, K = 512 (216.1 against
232.5 µs). What decides is tiles per group, `ceil(M_g/BLOCK_M) × n_blocks`, against the grid stride, and the
tile's K steps: carry lost at K = 512 with G = 32 and 256, where a group holds about 92 and 23 tiles, under the
256-program stride, so nearly every tile crosses into a new group and pays a dependent table read that a short
tile does not hide. Prefer the lane-resident lookup unless a group holds many more tiles than the stride.

**Variable-K wgrad needs no search.** The tile count per group is a compile-time constant, so
`group = tile // TILES_PER_GROUP`, or a rank permutation of it (`grouped_scheduling.md` §5); the tile
then reads its group's two offsets (MX4:1878-1886).

In FlyDSL: `../flydsl/moe.md` § grouped_group_mapping §5.

## 6. Pin every lookup result with `readfirstlane`
- A value that feeds a buffer descriptor (base, record count) or a body-selecting branch must be provably
  wave-uniform. FlyDSL pins the expert id it reads per M block (`v_readfirstlane_b32`, MOE1:122); Turbo pins
  `total_tiles` (FP8:388-389), the row count its bf16 descriptors are sized by (BF16:654-657), and
  every rebased descriptor base and record count (GH:124-128).
- A descriptor field the compiler cannot prove wave-uniform lands in VGPRs, and every buffer access through it
  goes behind a waterfall loop (`s_cbranch_execnz` around each `buffer_load`; `../gemm/datapath.md` §8) that runs
  once per distinct value in the wave. On a FlyDSL 0.5.0 fused MoE (MXFP4, 513 experts, top-k 11, model dim 4096,
  inter dim 512, 88–320 tokens) with the down GEMM's weight descriptor moved to VGPRs (16 waterfall loops in its
  ISA, none when pinned) *(field, E24)*: a base and record count equal across lanes showed no difference; a record
  count that differed per lane made the whole op 4.7–4.8× slower (1085–1286 against 226–268 µs), and its output
  stayed correct and deterministic (45.3–45.8 dB SNR against aiter's fused MoE for every arm). What costs is
  distinct values per wave, not VGPR residency. Turbo's bf16 kernel comments a worse outcome on its own FlyDSL
  code path, a non-deterministic wrong answer from an unpinned row count (BF16:654-656); FlyDSL 0.5.0 did not
  show it. Pin the record count as well as the base, count the waterfall loops in the ISA (FlyDSL:
  `FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=<dir>`; a pinned kernel has no `s_cbranch_execnz` or `v_cmp_eq_u64`
  around its `buffer_load`s), and compare outputs across several runs.
- A body choice made per block (boundary block or interior, run or skip) is the same in every lane, so the wave
  runs one body with or without `readfirstlane`: with the condition in a VGPR the compiler skips the untaken body
  with `s_cbranch_execz`. On the fused MoE above, a scalar branch on `readfirstlane(rows)` and an exec-masked
  branch on the VGPR value showed no difference at 88–320 tokens *(field, E25)*. Pin the condition where the body
  needs SGPR-only values (descriptor fields derived from the choice, `s_endpgm`, LDS bases), not for speed. A
  condition that differs across the lanes of a wave runs both bodies; that case was not measured. Boundary
  bodies: `grouped_tile_pricing.md` §4.

## 7. 64-bit group bases, 32-bit in-tile offsets
The mechanism (fold the base into the descriptor's 64-bit base, bound `num_records` from it) is in
`../gemm/datapath.md` §8. What the group dimension adds:
- The group base is `m_start × row_stride`, a cumulative offset that outgrows 32 bits long before one group
  does. Through a whole-tensor descriptor a group reads wrong, with no error, exactly when its bytes reach past
  2^32 − 1, the largest `num_records`, that is once `m_total × row_stride × elem_bytes` reaches 2^32. In a HIP
  kernel over bf16 rows *(field, E26)*: at stride 8192 and 1536 rows per group, 0 of 128 and 0 of 170 groups read
  wrong, 1 of 171 and 86 of 256 (`m_total × stride` = 3.2e9 elements); 171 of 512 at stride 4096; 79 of 208 with
  mixed sizes and empty groups. A tensor of exactly 2^31 bf16 elements already loses its last group (8 groups of
  32768 rows, 4096 groups of 64 rows, stride 8192: 1 group wrong each), because the last 2-byte load ends at byte
  2^32. Worked out, not measured: the bound is 2^32 elements for fp8 and 2^30 for fp32, and a signed int32
  element index overflows at 2^31 elements whatever the size. If a served shape can reach it, fold the base:
  - Fold `m_start × stride × elem_bytes` into the 64-bit base and bound the descriptor by the group's own span
    `M_g × stride × elem_bytes`, never by the cumulative `m_end × stride` (FP8:427-428; `_wgrad_rebase`,
    FP8:2072-2085). At the 8 shapes above *(field, E26)* the own-span bound read no group wrong and returned 0
    past every group's end. A cumulative bound from the folded base read the rows inside each group right but
    left each descriptor open by `m_start` rows, so a tile's overhang past `M_g` returned the next group's rows
    in every group but the first and the last (254 of 256, 4094 of 4096, 204 of 208). Group 0's cumulative bound
    is its own span, so a test on one group or on group 0 does not catch it: gate with a read past `M_g` in a
    group with `m_start > 0`.
- Clamp a record count at zero whenever a tile offset is subtracted from it (a signed max, FP8:3442-3451).
  For an empty group, `M_g × stride − tile_offset` is negative; read as unsigned it is near 2^32 (a plain int32
  to uint32 conversion wraps, to 2^32 − 256 for a 256 B offset; Turbo's builder saturates at `0xFFFFFFFF`), and
  the loads are no longer bounded. One wave loading through such a descriptor in HIP *(field, E27)*: inside a
  64 MiB allocation every load 256 B, 64 KiB, 1 MiB, 16 MiB and 56 MiB past the group returned the rows mapped
  there, and loads into the next tensor carved from the same buffer returned its data; with the count clamped at
  0 every load returned 0, 1 GiB past included. A fault does not catch it reliably: past a 4 MiB torch tensor
  alone in its process, loads 256 B and 2 MiB past read silently (torch's caching allocator puts a request under
  10 MiB in a 20 MiB segment), and only 64 MiB and 1 GiB past faulted. Gate with an empty group that is not the
  last and compare the rows of the group after it.
- FlyDSL's bf16-weight MoE kernel folds the per-expert weight base the same way, because the whole `[E, N, K]`
  tensor overflows the 32-bit record count at large expert counts; its MXFP4 and int4 weights keep a
  whole-tensor descriptor (`kernels/moe/moe_2stage_a16wmix/gemm1.py:217-223`).

In FlyDSL: `../flydsl/moe.md` § grouped_group_mapping §7.

## 8. Empty groups
- M split per group (NT/NN: MoE expert GEMMs, forward, dgrad): an empty group contributes zero M tiles. The
  prefix scan and the ballot lookup skip it with no special case (§5), and the record-count clamp of §7 keeps its
  descriptors bounded.
- K varying per group (wgrad): an empty group still owns its whole output slice (zeros at beta=0, untouched at
  beta=1); how Turbo writes it and what the store costs: `grouped_variable_k.md` §11.
- Put empty groups at the start, middle and end, and one group holding almost all tokens, into every gate
  (`grouped_correctness.md`). FlyDSL sorted-token fused MoE kernels at 256, 513 and 896 experts passed such a gate
  *(field, E28)*: with up to 880 of 896 experts empty and every token on the first, the middle or the last
  experts they read 26.7–45.7 dB SNR against aiter's fused MoE, within 1 dB of their random-routing SNR at 513
  and 896 experts and at 256 experts with 4096 tokens; at 256 experts and 8 tokens they read 33.8, 26.7 and
  29.3 dB (first, middle, last) against 34.2 dB with random routing, the level the same kernel reads at 4096
  tokens (28.8–29.4 dB).

## Verify
- The steady-state call path reads no group length on the host (no `.item()`, `.cpu()`, `.tolist()`).
- The exit compares the raw block id with the live count, and the remap's total is the live count.
- The prologue ISA has no G-long chain of `v_cmp`/`v_cndmask` and no spill; with an SGPR table, the SGPR
  count is checked at the largest G.
- Every descriptor field comes from a pinned value: no `s_and_saveexec` loop around the hot loop's loads.
- Record counts are clamped at zero and bounded per group; G ≥ 256 and empty groups are in the gate.

## Related
`grouped_scheduling.md` · `grouped_tile_pricing.md` · `grouped_variable_k.md` ·
`grouped_correctness.md` · `grouped_host_autotune.md` · `grouped_sorted_tokens.md` ·
`../gemm/datapath.md` §8 · `../gemm/schedule_and_locality.md` §2, §7 ·
`../gemm/grid_pricing.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §4, signature of a static XCD imbalance, without reading code *(field, E2)*: `SQ_INSTS_MFMA` identical and L2
  requests within 0.007% (hit rate within 0.7 points) across token distributions, `GRBM_GUI_ACTIVE` 13% apart,
  `SQ_BUSY_CU_CYCLES` only 0.7% apart. CUs were idle, not slow.

## Evidence

A FlyDSL version is given only where the cited run, or another round in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The month is the run's where the record dates it; where it does not, the line says which date it is. "Turbo"
is Primus-Turbo.

- E2 [2026-08, gfx950, FlyDSL ?, N=?, rocprofv3 PMC, mean of the main kernel's last 8 dispatches] forward down, balanced against heavy tokens: SQ_INSTS_MFMA 36,175,872 on both, TCC_REQ +0.007%, L2 hit rate 79.49% against 78.78% (−0.7 points), HBM read latency +1.9%, SQ_BUSY_CU_CYCLES +0.67%, GRBM_GUI_ACTIVE +13.1% (Turbo MXFP4 grouped NT, gpt-oss G=32, M=131072, after its exit was moved onto the raw block id and its remap onto the live tile count)
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] grid sized on the host from M_total and G, live tiles and each tile's group derived in the kernel, against a host read of the lengths: device-only arm captured into the CUDA graph at all 4 places and mapped 0 tiles wrong after a replay with new routing; `.tolist()` arm not capturable; pinned-buffer host read captured, then mapped 1 / 1 / 5 / 10 tiles wrong of 36 / 271 / 367 / 2506 after a replay with new routing; int32 low-word read of int64 offsets: 0 of 4 misread at a largest offset of 2^31 − 1, 1 at 2^31, 2 at 2^32 + 5; prologue time, contiguous int64 load over stride-2 int32 load: 0.997 / 0.995 / 0.999 (no difference) at G 8 / 32 / 256, 0.935 at G 1024 (14.56 against 15.55 µs); control 0.999 (Triton grouped-GEMM prologue, cumsum and tile mapping only, G 8 / 32 / 256 / 1024, M_total 4096 / 32768 / 32768 / 262144, BLOCK_M 128) check: checks/moe__grouped_group_mapping__01_1_group_metadata_stays_on_the_device/check_1.py
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] dead workgroups run as zero-row tiles over the full K loop, over dead workgroups that exit on bid ≥ live, outputs checked against a per-group torch matmul: 32 × 4096 rows, K 2048 (8192 live, 512 dead) 1.028 (1461.1 → 1502.7 µs); same at K 512 1.009 (no difference); 32 × 4000 rows, K 2048 (8192 live, 320 dead) 1.030 (1372.4 → 1413.8 µs); 32 × 64 rows, K 4096 (512 live, 128 dead) 1.338 (148.2 → 198.2 µs); 8 × 256 rows, K 4096 (128 live, 128 dead) 0.998 (no difference); 8 × 512 rows, K 4096 (256 live, 128 dead) 1.590 (87.2 → 138.7 µs); control 1.000 (Triton bf16 grouped GEMM, M split per group, BLOCK_M 256, BLOCK_N 128, BLOCK_K 64, N 2048) check: checks/moe__grouped_group_mapping__03_3_a_static_upper_bound_grid_trimmed_on_t/check_1.py
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] three exit/remap orders, MOE1's XCD remap, SNR ≥ 60 dB against an fp32 reference for every arm: remap over the grid bound and exit on the remapped id, over exit on the raw id and remap over live (predicted makespan in brackets): 32 × 4096 rows (grid 6528, live 6144) 1.075 [1.0625], 6290.6 → 6755.8 µs; same at K 768 1.053 [1.0625]; 32 skewed unaligned groups (live 6336) 1.018 [1.03], no difference; 8 × 16384 rows (grid 6240) 1.013 [1.016], no difference; 32 × 512 rows (grid 1152, live 768) 1.434 [1.5], 856.0 → 1228.2 µs; 8 × 1024 rows (grid 480, live 384) 1.022 [1.25]; remap over live and exit on the remapped id: tiles run twice (from an atomic count per tile) 336 / 336 / 168 / 84 / 336 / 84, none three times, none skipped, time 1.077 / 1.061 / 1.030 / 1.033 / 1.560 / 1.059 over the right order at the same six shapes; control 1.000 (Triton bf16 grouped NT GEMM, 256 × 256 tiles, one tile a workgroup, a device-built tile table, M_total 131072 or as given, N = K = 2944) check: checks/moe__grouped_group_mapping__04_4_exit_on_the_raw_block_id_remap_over_th/check_1.py
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] tile → group lookup forms in one kernel, all arms 86–91 dB SNR against an fp32 reference: one tile a program, O(G) scalar scan over lane-resident lookup: G 8 / 32 / 256 at K 2880 0.987 / 1.001–1.012 / 1.26–1.28, at K 512 (G 8 / 32 / 256) 0.936 (81.3 against 86.9 µs) / 1.008 / 3.29 (564.6 against 171.6 µs); pre-built torch tile table over lane-resident lookup 1.10–1.30 at K 2880 and 1.49–2.18 at K 512; persistent 256 programs, scan rescanned per tile over lane-resident lookup: 1.010 / 1.030–1.031 / 1.38–1.40 at K 2880, 1.054 / 1.164 / 3.09 at K 512; monotone carry: per-tile scan over carry 1.012 / 1.025–1.027 / 1.35–1.38 at K 2880, 1.062 / 1.139 / 2.87 at K 512; lane-resident lookup over carry 1.003 / 0.994–0.996 / 0.981–0.980 at K 2880, 1.007 / 0.977 / 0.929 (216.1 against 232.5 µs) at K 512; persistent over one tile a program 1.13–1.34 at every place; control 1.000 (Triton bf16 grouped GEMM, M split per group, NT, 128 × 128 × 64 tiles, 8 warps, M 16384, N 2880, balanced and skewed loads, a quarter of the groups empty in the skewed ones, 2944–6233 live tiles) check: checks/moe__grouped_group_mapping__05_5_tile_group_lookup_four_forms_and_their/check_1.py
- E23 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15), N=3, kernel resource-usage remarks, compile only, run again on a second GPU] persistent tile loop comparing a tile index against two [G+1] tables pinned with readfirstlane: total SGPRs (with VCC and reserved) 35 / 74 / 90 / 106 / 106 and SGPRs spilled 0 / 0 / 0 / 0 / 32 at G 8 / 24 / 32 / 40 / 48 (18 / 50 / 66 / 82 / 98 table scalars); the [G+1] table copied into every lane: 16 / 52 / 69 / 128 / 128 VGPRs and 0 / 0 / 0 / 40 / 552 B scratch a lane at G 8 / 32 / 64 / 128 / 256; one entry a lane with a ballot and popcount: 4 / 4 / 4 / 5 / 7 VGPRs, no scratch (bare HIP kernel, default launch bound) check: checks/moe__grouped_group_mapping__05_5_tile_group_lookup_four_forms_and_their/check_2.py
- E24 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] down GEMM's weight descriptor in VGPRs (16 `s_cbranch_execnz` loops in its ISA) over pinned (none): record count in a VGPR, equal across lanes 1.002 / 1.008 / 0.991 / 0.999, base and record count in VGPRs 1.002 / 1.008 / 0.991 / 0.999 (all no difference), record count differing per lane 4.81 / 4.75 / 4.69 / 4.82 (1084.9 / 1237.6 / 1258.5 / 1286.1 against 225.7 / 260.3 / 268.2 / 266.9 µs) at 88 / 176 / 256 / 320 tokens; SNR against aiter's fused MoE 45.3–45.8 dB for every arm, the same over 3 runs; control 1.000 (FlyDSL fused MoE, MXFP4, 513 experts, top-k 11, model dim 4096, inter dim 512) check: checks/moe__grouped_group_mapping__06_6_pin_every_lookup_result_with_readfirst/check_1.py
- E25 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] run/skip branch on the VGPR row count (exec-masked) over a scalar branch on readfirstlane(rows): 1.001 / 1.000 / 0.999 / 1.001 at 88 / 176 / 256 / 320 tokens (all no difference); SNR 45.4–45.8 dB for both; control 1.000 (the kernel of E24) check: checks/moe__grouped_group_mapping__06_6_pin_every_lookup_result_with_readfirst/check_2.py
- E26 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15), N=3, per-group correctness counts of raw buffer loads, run again on a second GPU] int32 group base through a whole-tensor descriptor, groups with wrong in-group loads: 0 of 128, 0 of 170, 1 of 171, 86 of 256 (1536 rows, stride 8192), 171 of 512 (1536 rows, stride 4096), 1 of 8 (32768 rows) and 1 of 4096 (64 rows) at exactly 2^31 elements, 79 of 208 (mixed sizes with empty groups, m_total 382201); 64-bit base with the group's own span as bound: 0 wrong and 0 overhang loads returning data at all 8 shapes; 64-bit base with the cumulative m_end bound: 0 wrong in-group, overhang loads past M_g returning the next group's data in 126 / 168 / 169 / 254 / 510 / 6 / 4094 / 204 groups (bf16 rows, HIP kernel with buffer resource descriptors) check: checks/moe__grouped_group_mapping__07_7_64_bit_group_bases_32_bit_in_tile_offs/check_1.py
- E27 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15), N=3, loads through an empty group's descriptor, fault probes in child processes, run again on a second GPU] record count `0 × 8192 − 256` read as unsigned: loads 256 B, 64 KiB, 1 MiB, 16 MiB and 56 MiB past the group inside a 64 MiB allocation returned the data there (all loads), loads 4 KiB past into the next tensor of the same buffer returned its data; past a 4 MiB torch tensor alone in its process no fault at 256 B and 2 MiB, a fault at 64 MiB and 1 GiB; count clamped at 0: every load returned 0, no fault at 1 GiB (bf16 rows, one wave, HIP kernel with buffer resource descriptors) check: checks/moe__grouped_group_mapping__07_7_64_bit_group_bases_32_bit_in_tile_offs/check_2.py
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR against aiter's fused MoE on the same inputs, run again on a second GPU] routing rewritten so every token goes to the first, middle or last experts: 256 experts × 8 tokens 34.2 (random, 248 empty) / 33.8 / 26.7 / 29.3 dB; 256 × 4096 tokens 28.9 (random) / 29.0 / 29.4 / 28.8 dB (255 empty); 513 × 4 tokens 39.1 (random) / 39.2 / 38.2 dB (502 empty); 513 × 160 tokens 45.5 (random) / 45.6 / 45.7 dB; 896 × 9397 tokens 28.5 dB random and with 880 empty; control 1.001 (FlyDSL sorted-token fused MoE kernels for 256, 513 and 896 experts) check: checks/moe__grouped_group_mapping__00_route_here_when/check_1.py
- S1 ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py:516 with `xcd_swizzle > 0`, stage 1 sets `grid_y` from `size_expert_ids_in` and remaps `linear_id` over `grid_x * grid_y`; the persistent iteration then tests the remapped block, `bx_m < num_valid_ids` (:2636)
