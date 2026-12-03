---
title: "Grouped GEMM — mapping tiles to groups on the device"
kind: topic
lever: grouped_group_mapping
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", variable-k, skew, empty-groups, large-g]
flydsl: 0.3.2
basis: "measured N=3 on two GPUs where an evidence line ends with a check; kernel descriptions read from source"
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
  - cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md
  - cases/fused_moe_shuffled_16x16_few_tokens.md
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# Mapping tiles to groups in a grouped GEMM

> Each workgroup finds on the device which group its tile belongs to and which rows that group owns. "FP8", "BF16",
> "MX8", "MX4" are Primus-Turbo's `primus_turbo/flydsl/grouped_gemm/grouped_gemm_{fp8,bf16,mxfp8,mxfp4}_kernel.py`,
> "GH" `primus_turbo/flydsl/utils/gemm_helper.py`, "PR" `utils/prims.py` (main `ca1fdd67`); "MOE1" is FlyDSL's
> `kernels/moe/mxfp_moe/gemm1.py`.

## Route here when
- Writing a grouped kernel's prologue: reading offsets, sizing the grid, deciding who exits.
- A grouped kernel issues a reference's MFMAs but runs slower, worst on narrow-N or high-G shapes.
- It faults or returns garbage only with an empty group or at large G.
- Choosing a pre-built tile table, an SGPR table or a lane-resident table; finding a MoE tile's expert on the device
  (sorted-token form: `grouped_sorted_tokens.md` §2).

**Somewhere else if:** tile order and XCD placement → `grouped_scheduling.md`; tile size, occupancy, boundary bodies
→ `grouped_tile_pricing.md`; K varying per group → `grouped_variable_k.md`; MoE sort and stage 2 →
`grouped_sorted_tokens.md`.

## 1. Group metadata stays on the device
- The kernel takes `group_offs[G+1]` as a device tensor and derives live tile count, tile prefix and each tile's
  group inside (Turbo's device op: `group_offs_from_lens`, `pytorch/kernels/grouped_gemm/grouped_gemm_utils.py:28-33`).
  Any decision read from the offsets must be a pure function of them.
- **The host reads no group length on the steady-state path**; the grid needs only `M_total` and `G` (§3; Turbo's
  host syncs: `grouped_host_autotune.md` §1). *(field, E19)* A `.tolist()` read cannot be graph-captured; a
  pinned-buffer read captures but freezes the capture step's grid, and replays with new routing mapped up to 10 of
  2506 tiles wrong, silently.
- Reading `int64` offsets as their low 32-bit word (`group_offs.view(int32)`, element `2g`; `_load_go`, FP8:122-127)
  is exact below 2^31 *(field, E19)* and buys no time: in a Triton prologue the strided load showed no difference at G ≤ 256 and was
  slower at G = 1024 (15.55 against 14.56 µs). Where the language allows, load int64 contiguously and truncate. Byte offsets overflow far sooner (§7).
- Assume neither equal lengths nor multiples of BLOCK_M: no compile-time per-group M, no
  `assert M_g % BLOCK_M == 0`. Real routing is skewed, changes every step and has empty groups.

## 2. Tiles are cut per group
- An M-split tile (NT or NN: MoE experts, forward, dgrad) is a BLOCK_M slice of **one** group. A row block crossing a
  group boundary multiplies the second group's rows by the first group's weights: wrong, no fault. Turbo's bf16
  kernels build one `(group, first row, rows)` entry per M tile (BF16:513-526).
- M-tile count ≤ `ceil(M_total/BLOCK_M) + G` (`m_tile_upper_bound`, BF16:507-510).
- Run a super-tile swizzle on the index **inside** the group, after the lookup (`_grouped_block_mn`, FP8:1886-1935;
  band widths: `grouped_scheduling.md` §4).
- Variable-K wgrad is cut the other way: same output tiles per group, skew in the K length (`grouped_variable_k.md`).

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

The asm exit is `s_cmp_lt_u32 bid, live; s_cbranch_scc1 1f; s_endpgm; 1:` with both operands in SGPRs.

- **Exit dead workgroups on `bid >= live`**; it was not slower than zero-row tiles anywhere *(field, E20)*. On a Triton
  bf16 grouped GEMM a zero-row tile's cost was set by where the dead workgroups land on the 256 CUs: within one pass no
  difference; when they add one, 87.2 → 138.7 µs (+59%); with live workgroups many times the CUs, +2.8–3.0% at K 2048. Count `(live + dead)` against 256 CUs × workgroups per CU.
- Dead share ≤ `G / (ceil(M_total/BLOCK_M) + G)` of the M tiles, reached when every group is BLOCK_M-aligned. Dead
  quadrants also still issue MFMAs (`../gemm/grid_pricing.md` §9).
- With the lane-resident table `live` comes from the §5 wave scan (full EXEC); the exit compares SGPR values. Put it
  before the first operand load.

## 4. Exit on the raw block id; remap over the live count
Order: `if bid >= live: exit`, then `pid = remap(bid, live)` (MOE1:748-774; Turbo `xcd_remap_pid_u(t, total_tiles,
...)`, FP8:386-412; `xcd_band_remap_pid`, MX4:614-629). aiter's FlyDSL MoE stage 1 with `xcd_swizzle > 0` has the
wrong order (S1); a kernel started from it inherits the cost below.
- **Remap over the grid bound then exit on the remapped id: the dead ids all land on the last XCD(s)**, which the
  static `bid % 8` split cannot rebalance. Predict the makespan `max over XCDs of live tiles / (live / 8)`.
  *(field, E21)* On a Triton bf16 grouped NT GEMM, +7.5% at 32 groups × 4096 rows (predicted 6.25%), +43% at 32 × 512 rows (predicted 50%); the
  prediction overstates small and single-pass cases.
- **Remap over `live` but exit on the remapped id: ids ≥ `live` map onto live tiles**, so tiles run twice.
  *(field, E21)* With MOE1's remap 7/8 of dead ids hit live tiles, costing up to +56%. A plain store hides it; a
  beta = 1, accumulate or atomic epilogue adds them twice. For another remap, count per-tile executions with an
  atomic counter.
- Check the remap is a bijection for every `live` (`../gemm/schedule_and_locality.md` §2); which remap:
  `grouped_scheduling.md` §2–§3.

## 5. Tile → group lookup: four forms and their price

| Form | Per-tile cost | Limit |
|---|---|---|
| pre-built tile table (torch ops on the device before the launch), one `(group, first row, rows)` row per M tile (BF16:513-526) | three loads | extra device ops per call |
| SGPR table: `s_buffer_load`, SALU scan and pick (GH:712-738; FP8:357-366) | O(G) SALU on `lgkmcnt`, grows with G against the tile's K steps (below) | SGPR budget |
| lane-resident table, wave scan, ballot (GH:741-775; FP8:367-380; MX4:584-637) | O(1) | full EXEC to scan |
| per-tile O(G) compare/select over all groups (MX8:474-527) | O(G) VALU | grows with G |

Turbo's fp8 kernel uses the SGPR table for G ≤ 8 (`_SGPR_GO_MAX_G`, FP8:97-100), the lane table above.

**What to build first** (Triton bf16, M 16384, N 2880, G 8–256, K 512 and 2880) *(field, E22)*:
- The lane-resident lookup beat a torch-pre-built tile table everywhere: 10–30% at K = 2880, 49–118% at K = 512.
- A persistent grid of 256 programs was 13–34% slower than one tile a program everywhere; it must beat the plain grid
  before its lookup form matters.

**Lane-resident table** (default for a new kernel):
- Entry i in lane `i % 64` of chunk `i // 64`, holding `ceil(len_g / BLOCK_M) * n_blocks`; lanes past G hold 0.
- Inclusive wave scan in six DPP steps: `row_shr` 1, 2, 4, 8, `row_bcast15` (row mask 0xA), `row_bcast31` (row mask
  0xC), `bound_ctrl` set (`_wave_prefix_add_i32`, PR:404-411). Needs full EXEC: run it at entry, before any branch.
- Owner of tile t = number of lanes with inclusive prefix ≤ t: one `ballot` + popcount (`_wave_count_le_i32`,
  PR:420-430). Empty groups are skipped with no special case.
- `v_readlane` with a uniform lane brings the group's entries into SGPRs.
- Against an O(G) scalar scan *(field, E22)*: no difference or the scan faster at G ≤ 32 with one tile a program
  (81.3 against 86.9 µs at G = 8, K = 512, a Triton crossover that may move in FlyDSL or HIP); at G = 256 the lane
  table won 26–28% at K = 2880 and 3.3× at K = 512. What decides is G against the tile's K steps. Use it above G = 8;
  at G ≤ 8 time a scalar scan at your shortest K.

**SGPR table.** Scalar-cache loads, consumer waits on `lgkmcnt` (`_sload_i32`, PR:434-445). Budget 102 addressable
SGPRs (hipcc reports 106). *(field, E23)* Two `[G+1]` tables fit up to G = 40 and spilled 32 SGPRs at G = 48; two
G = 32 tables overflow once the kernel's own scalars pass about 40. Read SGPRs and spills at your largest G.

**Per-tile O(G) scan** in a persistent loop: 3–16% at G = 32, 26% to 3.3× at G = 256, worst at K = 512 (E22). Separate
it from per-K-step cost with a K sweep (`grouped_tile_pricing.md` §6).

**Do not copy the whole table into every lane:** ≥ G+1 VGPRs a lane. *(field, E23)* 69 VGPRs at G = 64, scratch spill
from G = 128; the lane-resident table took 4–7. Its time cost was not measured.

**Monotone group carry (persistent loops):** carry the group and its bounds, read the table only on crossing.
*(field, E22)* It beat a per-tile rescan at most places (up to 2.9×) but lost to the lane-resident lookup by 7.1% at G = 256,
K = 512, where a group holds fewer tiles than the 256-program stride. Prefer the lane-resident lookup unless a group
holds many more tiles than the stride.

**Variable-K wgrad needs no search:** `group = tile // TILES_PER_GROUP` or a rank permutation
(`grouped_scheduling.md` §5; MX4:1878-1886).

In FlyDSL: `../flydsl/moe.md` § grouped_group_mapping §5.

## 6. Pin every lookup result with `readfirstlane`
- A value feeding a buffer descriptor (base, record count) or a body-selecting branch must be provably wave-uniform
  (FlyDSL's expert id, MOE1:122; Turbo's `total_tiles`, FP8:388-389, bf16 row count, BF16:654-657, rebased bases and
  counts, GH:124-128).
- An unprovable descriptor field puts every buffer access behind a waterfall loop (`s_cbranch_execnz` around each
  `buffer_load`; `../gemm/datapath.md` §8) running once per distinct value in the wave. *(field, E24)* Equal across
  lanes: no difference; a record count differing per lane made a fused MoE 4.7–4.8× slower, output still correct.
  Turbo's bf16 comment reports a non-deterministic wrong answer (BF16:654-656), not seen on FlyDSL 0.5.0. Pin base and
  record count, count waterfall loops in the ISA (`FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=<dir>`; pinned: no
  `s_cbranch_execnz` or `v_cmp_eq_u64` around `buffer_load`s), compare outputs across runs.
- A per-block body choice is uniform anyway: scalar branch and exec-masked VGPR branch showed no difference
  *(field, E25)*. Pin it where the body needs SGPR-only values (descriptor fields, `s_endpgm`, LDS bases). Boundary
  bodies: `grouped_tile_pricing.md` §4.

## 7. 64-bit group bases, 32-bit in-tile offsets
Mechanism: `../gemm/datapath.md` §8. What the group dimension adds:
- The group base `m_start × row_stride` outgrows 32 bits before any group does: through a whole-tensor descriptor
  groups read wrong, silently, once `m_total × row_stride × elem_bytes` reaches 2^32 *(field, E26)*; exactly 2^31
  bf16 elements already loses the last group. Worked out, not measured: 2^32 elements for fp8, 2^30 for fp32; a
  signed int32 element index overflows at 2^31. If a served shape can reach it:
  - Fold `m_start × stride × elem_bytes` into the 64-bit base and bound by the group's own span
    `M_g × stride × elem_bytes`, not the cumulative `m_end × stride` (FP8:427-428; `_wgrad_rebase`, FP8:2072-2085).
    *(field, E26)* A cumulative bound returns the next group's rows on a tile's overhang in every group but the first
    and last; gate with a read past `M_g` in a group with `m_start > 0`.
- **Clamp a record count at zero whenever a tile offset is subtracted** (signed max, FP8:3442-3451). For an empty group
  it goes negative, reads as near 2^32, and loads are unbounded. *(field, E27)* Inside a 64 MiB allocation loads up to
  56 MiB past returned whatever was there, including the next tensor carved from it; past a 4 MiB torch tensor alone,
  loads 2 MiB past read silently and only 64 MiB and 1 GiB past faulted. Clamped at 0, every load returned 0. Gate with an empty group that is not
  the last and check the group after it.
- FlyDSL's bf16-weight MoE folds the per-expert weight base this way; its MXFP4 and int4 weights keep a whole-tensor
  descriptor (`kernels/moe/moe_2stage_a16wmix/gemm1.py:217-223`).

In FlyDSL: `../flydsl/moe.md` § grouped_group_mapping §7.

## 8. Empty groups
- M split per group: an empty group adds zero M tiles; scan and ballot skip it (§5), the §7 clamp bounds its
  descriptors.
- Variable-K wgrad: an empty group still owns its output slice (zeros at beta=0, untouched at beta=1):
  `grouped_variable_k.md` §11.
- Gate with empty groups at start, middle and end and one group holding almost all tokens (`grouped_correctness.md`).
  FlyDSL sorted-token fused MoE at 256, 513 and 896 experts passed *(field, E28)*.

## Verify
- No group length read on the host (`.item()`, `.cpu()`, `.tolist()`) in the steady state.
- Exit compares the raw block id with the live count; the remap's total is the live count.
- Prologue ISA: no G-long `v_cmp`/`v_cndmask` chain, no spill; SGPR count checked at the largest G.
- Descriptor fields pinned: no `s_and_saveexec` loop around hot-loop loads.
- Record counts clamped at zero and bounded per group; G ≥ 256 and empty groups in the gate.

## Related
`grouped_scheduling.md` · `grouped_tile_pricing.md` · `grouped_variable_k.md` · `grouped_correctness.md` ·
`grouped_host_autotune.md` · `grouped_sorted_tokens.md` · `../gemm/datapath.md` §8 ·
`../gemm/schedule_and_locality.md` §2, §7 · `../gemm/grid_pricing.md`

## Unverified records

Recorded once on kernels not in this repository, no test case; measure before acting.

- §4, signature of a static XCD imbalance *(field, E2)*: `SQ_INSTS_MFMA` identical, L2 requests within 0.007%, `GRBM_GUI_ACTIVE`
  13% apart, `SQ_BUSY_CU_CYCLES` 0.7%: CUs idle, not slow.

## Evidence

- E2 [2026-08, gfx950, FlyDSL ?, N=?, rocprofv3 PMC, mean of the main kernel's last 8 dispatches] forward down, balanced against heavy tokens: SQ_INSTS_MFMA 36,175,872 on both, TCC_REQ +0.007%, L2 hit rate 79.49% against 78.78% (−0.7 points), HBM read latency +1.9%, SQ_BUSY_CU_CYCLES +0.67%, GRBM_GUI_ACTIVE +13.1% (Turbo MXFP4 grouped NT, gpt-oss G=32, M=131072, after its exit was moved onto the raw block id and its remap onto the live tile count)
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] grid sized on the host from M_total and G, live tiles and each tile's group derived in the kernel, against a host read of the lengths: device-only arm captured into the CUDA graph at all 4 places and mapped 0 tiles wrong after a replay with new routing; `.tolist()` arm not capturable; pinned-buffer host read captured, then mapped 1 / 1 / 5 / 10 tiles wrong of 36 / 271 / 367 / 2506 after a replay with new routing; int32 low-word read of int64 offsets: 0 of 4 misread at a largest offset of 2^31 − 1, 1 at 2^31, 2 at 2^32 + 5; prologue time, contiguous int64 load over stride-2 int32 load: 0.997 / 0.995 / 0.999 (no difference) at G 8 / 32 / 256, 0.935 at G 1024 (14.56 against 15.55 µs); control 0.999 (Triton grouped-GEMM prologue, cumsum and tile mapping only, G 8 / 32 / 256 / 1024, M_total 4096 / 32768 / 32768 / 262144, BLOCK_M 128) check: checks/moe__grouped_group_mapping__01_1_group_metadata_stays_on_the_device/check_1.py
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, timed as E19] dead workgroups run as zero-row tiles over the full K loop, over dead workgroups that exit on bid ≥ live, outputs checked against a per-group torch matmul: 32 × 4096 rows, K 2048 (8192 live, 512 dead) 1.028 (1461.1 → 1502.7 µs); same at K 512 1.009 (no difference); 32 × 4000 rows, K 2048 (8192 live, 320 dead) 1.030 (1372.4 → 1413.8 µs); 32 × 64 rows, K 4096 (512 live, 128 dead) 1.338 (148.2 → 198.2 µs); 8 × 256 rows, K 4096 (128 live, 128 dead) 0.998 (no difference); 8 × 512 rows, K 4096 (256 live, 128 dead) 1.590 (87.2 → 138.7 µs); control 1.000 (Triton bf16 grouped GEMM, M split per group, BLOCK_M 256, BLOCK_N 128, BLOCK_K 64, N 2048) check: checks/moe__grouped_group_mapping__03_3_a_static_upper_bound_grid_trimmed_on_t/check_1.py
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, timed as E19] three exit/remap orders, MOE1's XCD remap, SNR ≥ 60 dB against an fp32 reference for every arm: remap over the grid bound and exit on the remapped id, over exit on the raw id and remap over live (predicted makespan in brackets): 32 × 4096 rows (grid 6528, live 6144) 1.075 [1.0625], 6290.6 → 6755.8 µs; same at K 768 1.053 [1.0625]; 32 skewed unaligned groups (live 6336) 1.018 [1.03], no difference; 8 × 16384 rows (grid 6240) 1.013 [1.016], no difference; 32 × 512 rows (grid 1152, live 768) 1.434 [1.5], 856.0 → 1228.2 µs; 8 × 1024 rows (grid 480, live 384) 1.022 [1.25]; remap over live and exit on the remapped id: tiles run twice (from an atomic count per tile) 336 / 336 / 168 / 84 / 336 / 84, none three times, none skipped, time 1.077 / 1.061 / 1.030 / 1.033 / 1.560 / 1.059 over the right order at the same six shapes; control 1.000 (Triton bf16 grouped NT GEMM, 256 × 256 tiles, one tile a workgroup, a device-built tile table, M_total 131072 or as given, N = K = 2944) check: checks/moe__grouped_group_mapping__04_4_exit_on_the_raw_block_id_remap_over_th/check_1.py
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, timed as E19] tile → group lookup forms in one kernel, all arms 86–91 dB SNR against an fp32 reference: one tile a program, O(G) scalar scan over lane-resident lookup: G 8 / 32 / 256 at K 2880 0.987 / 1.001–1.012 / 1.26–1.28, at K 512 (G 8 / 32 / 256) 0.936 (81.3 against 86.9 µs) / 1.008 / 3.29 (564.6 against 171.6 µs); pre-built torch tile table over lane-resident lookup 1.10–1.30 at K 2880 and 1.49–2.18 at K 512; persistent 256 programs, scan rescanned per tile over lane-resident lookup: 1.010 / 1.030–1.031 / 1.38–1.40 at K 2880, 1.054 / 1.164 / 3.09 at K 512; monotone carry: per-tile scan over carry 1.012 / 1.025–1.027 / 1.35–1.38 at K 2880, 1.062 / 1.139 / 2.87 at K 512; lane-resident lookup over carry 1.003 / 0.994–0.996 / 0.981–0.980 at K 2880, 1.007 / 0.977 / 0.929 (216.1 against 232.5 µs) at K 512; persistent over one tile a program 1.13–1.34 at every place; control 1.000 (Triton bf16 grouped GEMM, M split per group, NT, 128 × 128 × 64 tiles, 8 warps, M 16384, N 2880, balanced and skewed loads, a quarter of the groups empty in the skewed ones, 2944–6233 live tiles) check: checks/moe__grouped_group_mapping__05_5_tile_group_lookup_four_forms_and_their/check_1.py
- E23 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15), N=3, kernel resource-usage remarks, compile only, run again on a second GPU] persistent tile loop comparing a tile index against two [G+1] tables pinned with readfirstlane: total SGPRs (with VCC and reserved) 35 / 74 / 90 / 106 / 106 and SGPRs spilled 0 / 0 / 0 / 0 / 32 at G 8 / 24 / 32 / 40 / 48 (18 / 50 / 66 / 82 / 98 table scalars); the [G+1] table copied into every lane: 16 / 52 / 69 / 128 / 128 VGPRs and 0 / 0 / 0 / 40 / 552 B scratch a lane at G 8 / 32 / 64 / 128 / 256; one entry a lane with a ballot and popcount: 4 / 4 / 4 / 5 / 7 VGPRs, no scratch (bare HIP kernel, default launch bound) check: checks/moe__grouped_group_mapping__05_5_tile_group_lookup_four_forms_and_their/check_2.py
- E24 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, timed as E19] down GEMM's weight descriptor in VGPRs (16 `s_cbranch_execnz` loops in its ISA) over pinned (none): record count in a VGPR, equal across lanes 1.002 / 1.008 / 0.991 / 0.999, base and record count in VGPRs 1.002 / 1.008 / 0.991 / 0.999 (all no difference), record count differing per lane 4.81 / 4.75 / 4.69 / 4.82 (1084.9 / 1237.6 / 1258.5 / 1286.1 against 225.7 / 260.3 / 268.2 / 266.9 µs) at 88 / 176 / 256 / 320 tokens; SNR against aiter's fused MoE 45.3–45.8 dB for every arm, the same over 3 runs; control 1.000 (FlyDSL fused MoE, MXFP4, 513 experts, top-k 11, model dim 4096, inter dim 512) check: checks/moe__grouped_group_mapping__06_6_pin_every_lookup_result_with_readfirst/check_1.py
- E25 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, timed as E19] run/skip branch on the VGPR row count (exec-masked) over a scalar branch on readfirstlane(rows): 1.001 / 1.000 / 0.999 / 1.001 at 88 / 176 / 256 / 320 tokens (all no difference); SNR 45.4–45.8 dB for both; control 1.000 (the kernel of E24) check: checks/moe__grouped_group_mapping__06_6_pin_every_lookup_result_with_readfirst/check_2.py
- E26 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15), N=3, per-group correctness counts of raw buffer loads, run again on a second GPU] int32 group base through a whole-tensor descriptor, groups with wrong in-group loads: 0 of 128, 0 of 170, 1 of 171, 86 of 256 (1536 rows, stride 8192), 171 of 512 (1536 rows, stride 4096), 1 of 8 (32768 rows) and 1 of 4096 (64 rows) at exactly 2^31 elements, 79 of 208 (mixed sizes with empty groups, m_total 382201); 64-bit base with the group's own span as bound: 0 wrong and 0 overhang loads returning data at all 8 shapes; 64-bit base with the cumulative m_end bound: 0 wrong in-group, overhang loads past M_g returning the next group's data in 126 / 168 / 169 / 254 / 510 / 6 / 4094 / 204 groups (bf16 rows, HIP kernel with buffer resource descriptors) check: checks/moe__grouped_group_mapping__07_7_64_bit_group_bases_32_bit_in_tile_offs/check_1.py
- E27 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15), N=3, loads through an empty group's descriptor, fault probes in child processes, run again on a second GPU] record count `0 × 8192 − 256` read as unsigned: loads 256 B, 64 KiB, 1 MiB, 16 MiB and 56 MiB past the group inside a 64 MiB allocation returned the data there (all loads), loads 4 KiB past into the next tensor of the same buffer returned its data; past a 4 MiB torch tensor alone in its process no fault at 256 B and 2 MiB, a fault at 64 MiB and 1 GiB; count clamped at 0: every load returned 0, no fault at 1 GiB (bf16 rows, one wave, HIP kernel with buffer resource descriptors) check: checks/moe__grouped_group_mapping__07_7_64_bit_group_bases_32_bit_in_tile_offs/check_2.py
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR against aiter's fused MoE on the same inputs, run again on a second GPU] routing rewritten so every token goes to the first, middle or last experts: 256 experts × 8 tokens 34.2 (random, 248 empty) / 33.8 / 26.7 / 29.3 dB; 256 × 4096 tokens 28.9 (random) / 29.0 / 29.4 / 28.8 dB (255 empty); 513 × 4 tokens 39.1 (random) / 39.2 / 38.2 dB (502 empty); 513 × 160 tokens 45.5 (random) / 45.6 / 45.7 dB; 896 × 9397 tokens 28.5 dB random and with 880 empty; control 1.001 (FlyDSL sorted-token fused MoE kernels for 256, 513 and 896 experts) check: checks/moe__grouped_group_mapping__00_route_here_when/check_1.py
- S1 ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py:516 with `xcd_swizzle > 0`, stage 1 sets `grid_y` from `size_expert_ids_in` and remaps `linear_id` over `grid_x * grid_y`; the persistent iteration then tests the remapped block, `bx_m < num_valid_ids` (:2636)
