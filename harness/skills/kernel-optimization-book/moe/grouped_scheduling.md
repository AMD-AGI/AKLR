---
title: "Grouped GEMM — ordering and placing tiles across groups"
kind: topic
lever: grouped_scheduling
ops: [grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp8, mxfp4]
regimes: ["M split per group", transposed-operand, variable-k, skew, persistent]
flydsl: 0.3.2
basis: "measured N=3 (lines with a check); the §4 lines without a check and the Unverified records are field records"
sources:
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/utils/gemm_helper.py:688
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/utils/gemm_helper.py:1639
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/utils/gemm_helper.py:2694
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:102
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:2024
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:3898
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:4211
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py:4652
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py:263
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py:427
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_bf16_kernel.py:622
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:104
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:593
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:1086
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:1164
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:1725
  - AMD-AGI/Primus-Turbo@ca1fdd67:primus_turbo/flydsl/grouped_gemm/grouped_gemm_mxfp4_kernel.py:1866
  - cases/fused_moe_shuffled_16x16.md
  - cases/k3_bf16_short_k_large_m.md
---

# Ordering and placing tiles across groups in a grouped GEMM

> Which XCD runs a tile, in which order the groups' tiles are dispatched, and how many tiles a workgroup walks
> decide how a grouped GEMM behaves when the token counts per group are skewed. The levers here are pure
> permutations of the tile index or of the grid: they leave every MFMA and every output byte unchanged, so they are
> cheap to try and easy to get backwards. XCD basics, 2D bands and bijection proofs: `../gemm/schedule_and_locality.md`
> §2; dispatch order as a list schedule: §5 and `../attention/grid_dispatch.md` §4. "FP8", "BF16" and "MX4" are
> Primus-Turbo's `primus_turbo/flydsl/grouped_gemm/grouped_gemm_{fp8,bf16,mxfp4}_kernel.py` and "GH" is
> `primus_turbo/flydsl/utils/gemm_helper.py`, at main `ca1fdd67`. Gaps of 2–5 % below can differ by GPU: time them at
> your own shape.

## Route here when
- A grouped kernel is fast balanced and slow under skew (or the reverse), or trails a dense GEMM of the same size.
- You choose an XCD remap, band width, dispatch order, persistent grid or tiles per workgroup (sorted-token MoE:
  `grouped_sorted_tokens.md` §2–§4).

**Somewhere else if:** the device-side exit and lookup → `grouped_group_mapping.md` (§4 there: exit on the raw id,
remap over the live count); tile size and boundary bodies → `grouped_tile_pricing.md`; split-K for deep groups →
`grouped_variable_k.md`; ranking candidates on balanced and skewed data → `grouped_host_autotune.md`.

## 1. First ask where the skew lives

| Layout | Skew changes | Order lever | XCD lever |
|---|---|---|---|
| M split per group (MoE expert GEMMs; forward, dgrad) | tiles per group | none while rounds are full | group-aligned runs (§3) |
| variable-K wgrad | contraction per tile | longest-first (§5), 1 tile per WG (§6) | round-robin (§2) |

M-split tiles do the same MFMA work and move the same bytes except ragged boundary tiles
(`grouped_tile_pricing.md` §4); variable-K groups all have the same tile count.

- **Default to `bid % 8` on wgrad.** Copying the M-split path's XCD order (eight contiguous slices, whole groups per
  XCD) to a variable-K wgrad puts a hot group's tiles on one XCD's 32 CUs: on a bf16 wgrad of 32 groups × 276 tiles
  the slices took 5.7× the time of `bid % 8` with one group holding 60 % of the tokens and 1.11× at 4.4 %, and were
  3.2 % faster only when exactly balanced *(field, E1)*. Where a group has no more tiles than 32 the placement made no difference: the
  longest tile bounds the launch, and the lever is split-K (`grouped_variable_k.md`).
- **Runs of R tiles dealt to the XCDs** leave at most one run of the hot group as excess on one XCD. Runs of 8 tiles
  (under 3 % of a group) matched `bid % 8` everywhere; runs of half a group took 2.38× its time under the 60 % hot
  group *(field, E1)*. Keep R a small fraction of the tiles per group.
- Do not share one default configuration, or one race, between the M-split path and the variable-K path.

## 2. XCD placement: which way the remap should run
Race a group's workgroups clustered on one XCD against the hardware round-robin, and sweep the band width
(`../gemm/schedule_and_locality.md` §2).
- **M-split tiles read a private slab** `B[g]`; whether an XCD owns a fixed subset of its column blocks follows from
  the XCD order and GROUP_M together, so choose them as a pair. On a FlyDSL MXFP4 fused MoE (`B[g]` 16 / 8 MiB) at
  2–4 row tiles per expert, 8 contiguous XCD slices with GROUP_M 4 beat the identity order with GROUP_M 4 by
  8.8–15.7 %, while 8 slices with GROUP_M 1 took 17.9–22.5 % more than the identity order with GROUP_M 1; at about one
  row tile per expert the slices with GROUP_M 4 lost 7.6–7.9 %; with `B[g]` under the 4 MiB L2 the four pairs were within 2.9 %
  *(field, E49)*. Race the four (XCD order × GROUP_M) pairs at the deployed rows per expert and `B[g]` size.
- **Contiguous slices trade balance for locality**: a slice holds whole experts, so routing skew piles a heavy
  expert's tiles onto one XCD. The identity order with GROUP_M 4 lost 16.1 % to the slices balanced but only 3.0 %
  with one expert taking 32897 routes *(field, E57)*. Score an order on the worse of balanced and skewed routing, and
  screen a `B[g]` above and one below the 4 MiB L2.
- **Variable-K wgrad reads a shared slice**; which way the XCD order should run follows the depth in dispatch rounds
  (G × tiles per group / 256 CUs). On a bf16 wgrad at 2.25 rounds clustering won (identity 13.9 % slower than 8
  slices); at 18 rounds the slices made no difference, at 128 rounds both clusterings lost 3.4–3.5 %, and under a
  1.3^-i skew the slices took 4.6× the identity order's time *(field, E50)*. GROUP_M 2 beat 1 by 8.2 % at G = 4 and
  23.7 % at 512 tokens per group, and made no difference at 1024 tiles per group *(field, E50)*. Race the identity order against XCD clustering at the deployed G, tile count and skew.
- **Thin groups** (under `num_xcds × span` M blocks): Turbo's MXFP4 NT switches to a blocking with non-temporal C
  stores, because "the write-only C stream evicts re-read weights" (MX4:1100, 1164-1170).

## 3. Two schemes both called "band-cyclic"
They permute different things. Name them apart.

| | XCD band deal | group interleave |
|---|---|---|
| Permutes | which XCD runs a tile | when a tile is dispatched |
| Rule | XCD x gets runs x, x+8, … of `band` ids (GH:2694) | band 0 of all groups, then band 1, … (FP8:2024) |
| In Turbo | bf16 forward/dgrad/wgrad, MXFP4 NT (forward and dgrad) | fp8 masked wgrad fallback (`_WG_INTERLEAVE`, FP8:102) |

**XCD band deal.** Contiguous slices and per-tile round-robin are the two ends of one axis, the run length.
- On a bf16 M-split grouped GEMM, runs of 16 or 32 M blocks matched 8 contiguous slices balanced and skewed; the
  identity order (`bid % 8`) took 4.8–7.3 % more than the slices at G = 32 balanced, and a run of 2 M blocks 3.1–4.3 %
  more; at G = 8 neither differed *(field, E12)*. No place showed a skew gain of group-sized runs over the slices. Sweep the run length per
  kernel, balanced and skewed, with a GROUP_M band, one group and the 8 slices among the candidates. Turbo's MXFP4 NT
  uses the group-aligned run when it divides every group's M-block count, a narrow band otherwise (MX4:593-629).
- On variable-K wgrad a run of a whole group puts a hot group on one XCD: 2.20× the time of a one-tile-row run at 8:1
  skew and 4.26× at 32:1; the one-row run was within 2 % of the identity order everywhere *(field, E51)*. Keep runs
  well below a group's tile count on wgrad (Turbo's bf16 wgrad: "runs short enough to stay inside one expert, so skew
  spreads", BF16:431).

**Group interleave.** It keeps every group in flight at once, and loses to group-major dispatch under skew.
- On a bf16 variable-K wgrad, interleave took 26 % more time than group-major at 8:1 skew and 71–75 % at 32:1
  (256 tiles per group), 2.5–3.3 % more balanced at G = 32 *(field, E52, E53)*. It also dispatches a hot group's later bands
  late, and combined with contiguous XCD slices stacks the hottest groups on XCD 0 (22.5 % more at 32:1 with the hot
  group last, the one place of 13 where it differed) *(field, E52, E53)*. Group-major is longest-first whenever group sizes fall with group index; test the
  hot group both first and last.
- **Do not interleave per tile.** With G a multiple of 8, `group = tile % G` puts every tile of group g on XCD g % 8:
  no difference balanced, but 5.96× the time of group-major at 8:1 and 14.5× at 32:1 *(field, E52, E53)*.
- Turbo's 4-wave wgrad keeps group-major order under the hardware XCD split (FP8:4654-4656) and, from 8 dispatch
  rounds, races an XCD-affine rectangle inside one group (`_WGRAD_AFF_ROUNDS`, FP8:4657-4663).

## 4. Band width (GROUP_M) against K
- Two terms pull against each other: B traffic falls as 1/GROUP_M, and the band's A footprint
  `GROUP_M × BLOCK_M × K × bytes` must fit an XCD's 4 MiB L2. Only K moves the second term.
- *(field, E19)* MXFP8 NT: at K = 2944 (A band 2.88 MiB at GROUP_M 4) the peak was GROUP_M 4; at K = 5760 it was 8
  (GROUP_M 2/4/8/16: 1.010/1.036/1.045/1.031). "A band ≤ 4 MiB" alone would pick 2, the worst point.
- Key the choice on K, with K in the autotune key (`grouped_host_autotune.md`), and sweep GROUP_M past 8 again after
  any tile change: on dense GEMMs 9 won at some shapes and lost by 1.3–2.7 % at others *(field, E20, E45)*.
- It does not carry across layouts: the same K rule on fp8 NN dgrad cost 1.2 points *(field, E21)*, likely because
  NN reuses an N stripe of `B[K,N]`, not an A slab.
- A 2D band (a 6-wide `group_n` column band over a group's 16 M blocks) took 3.0–7.7 % less time than GROUP_M 2 but
  matched GROUP_M 8 at K 2944 and took 2.2 % more at K 11520 *(field, E54)*: race it against 1D bands of several widths, not only the row pair.
- *(field, E22)* bf16 forward/dgrad: GROUP_M 1/2/4/8 within 1 % once the XCD band deal was in.

## 5. Longest-first inside a wave
- M-split tiles do the same MFMA work, so order changes are estimated at 0 where every dispatch round was full.
  Variable-K wgrad tiles cost what their group's tokens cost (a list schedule).
- Put the deepest group first on the device, from the offsets: a stable descending rank in one wave (G `readlane`
  compares, slot → group by a one-hot ballot and a popcount; `wave_rank_desc_stable`, GH:688-709, used by bf16 wgrad
  at BF16:424-433; needs G ≤ 64; by token span in a split launch, FP8:4211-4230), or one of the two walk directions
  from two half-sums of the offsets (MX4:1866-1876).
- The half-sum direction pays only where group sizes rise with group index: group-major took 9.0 % and 29.5 % more
  time than it on ascending histograms; an unconditional reverse lost 9.1 % and 30.1 % on their mirrors, so never
  reverse unconditionally; on shuffled sizes neither direction helped, and a full rank was 2.6 % faster *(field, E23)*. At 2 dispatch rounds no order made
  a difference: count the rounds (G × tiles per group / 256) before reordering.

## 6. Persistent grid or one tile per workgroup
- With one workgroup per CU, one tile per workgroup is only partly dynamic: blockIdx fixes a workgroup's XCD
  (`bid % 8`), so long tiles that share `bid % 8` queue on one XCD. In a HIP spin probe, one tile per workgroup took
  1.10× the time of a persistent grid fed by a device-wide atomic counter at random 20–100 µs tiles and 3.01× with the
  long tiles on `bid % 8 == 0`; with equal tiles the atomic queue cost 2.0 %; a static grid-stride worker lost to
  both under random lengths *(field, E58)*. Where tile lengths vary and the kernel goes persistent, take tiles from an atomic counter, not a
  fixed stride; where they are equal, keep one tile per workgroup.
- **Default to one tile per workgroup over a grid-stride cap on wgrad.** On a bf16 variable-K wgrad with a 60.5 % hot group
  dispatched first, a grid-stride grid of 2× the CU count took 1.29× the time of one tile per workgroup (5.0 % less
  with the hot group last), one of the CU count 1.35× and was faster nowhere, with no spills *(field, E59)*: the static
  assignment loses. Order tiles longest-first (§5); race a cap
  only with the hot group both first and last.
- **Do not walk one tile position through all G groups** (grid = tiles per group): 1.26–1.85× the time of one tile per
  workgroup, 13.9× at 16 tiles per group *(field, E59)*.
- **Count the persistent loop's VGPRs and spills before racing it.** On a bf16 dense GEMM a nested tile loop pushed a
  256×256×32 body from 210 VGPRs to 256 and 15 spills and took 1.07–1.13× the time at K 512; a flattened tile × K loop
  1.34–1.93× *(field, E60)*. Size the grid to the CU count × the one-tile kernel's workgroups per CU.
- **When it can pay:** free registers, a short K walk, and a loop that loads the next tile's stages under this tile's
  last K blocks: at K 512 (8 K steps per 256×256 tile) one tile per workgroup took 2.5–4.6 % more time than such a
  persistent grid; at K 1024 and 4096 no difference *(field, E61, E62)* (`../gemm/mainloop.md` §3;
  `../gemm/grid_pricing.md` §10; `../cases/k3_bf16_short_k_large_m.md`). The gain is the overlap, not the launch saved.
  Gate on a compile-only spill check (`grouped_tile_pricing.md` §1).
- **Repeating a ping-pong tile body breaks barrier parity.** A body in which one wave group issues an extra
  `s_barrier` (`if wave_m == 1`) is consistent only once per workgroup; from the second tile the groups pair with the
  wrong barrier and the output is wrong. Balance the count (a matching `s_barrier` for the other group at the tile
  boundary, or one barrier every wave takes, as Turbo's bf16 wgrad does, BF16:263-268); an unconditional `s_barrier`
  added at the boundary does not fix it.
- Which variable-K loop body to run is keyed on the per-group contraction `m_total / G`, not on `m_total`
  (`grouped_variable_k.md`).

## 7. Two tiles per workgroup
- It shares the per-workgroup fixed cost over WGT tiles and gives up the dispatcher's dynamic balance. Turbo ships `wg_tiles = 1` in all its MXFP4 wgrad tuples (MX4:1112-1122) and on MXFP4
  NT (MX4:1086); no WGT above 1 is a default.
- If you pair, gate on `TOTAL / WGT ≥ N_CU` with TOTAL divisible by WGT (MX4:1725), and take the two tiles from
  opposite ends of the stream. Below the CU count it collapses: WGT 2, 3 and 4 took 1.97×, 2.94× and 3.89× the time of
  one tile per workgroup at 256 tiles *(field, E63)*.
- On a bf16 variable-K wgrad one tile per workgroup was not beaten by consecutive WGT 2, 3 or 4 anywhere (WGT 2 up to 8.9 % slower
  under skew); on a grouped forward two tiles took 6.0–21.6 % more time and four 26–36 %, as much with no M-tail tiles
  *(field, E63)*. Re-measure whenever the boundary bodies or the C store change.
- **Do not pair remainder tiles into "equal-cost" tiles.** Two half-height remainder tiles back to back took 3.3 % more
  time than one per workgroup, 15.6 % at 10:1 skew, 1.32× on a 320-tile grid *(field, E64)*: a half-height body is
  0.5× the MFMAs but 1.0× the K walk, so a pair lives about 1.5× as long as a full tile (estimated).

## 8. Launch skew
Turbo's MXFP4 NT makes workgroup `bid < 128` run `bid` iterations of `s_sleep 2` before starting (MX4:104-130). A
start delay is paid once per launch: race it against no delay. On a FlyDSL persistent bf16 GEMM that ramp took 1.29×
the time of no delay at 1 tile per workgroup and 1.13× at 1.5, and made no difference from 6.5 up; delaying the odd
half of each XCD's workgroups gained 3.5–4.8 % only at 3–12 tiles per workgroup *(field, E55, E56)*. Count tiles per
workgroup before keeping a delay; from about 20 there was nothing to gain (`../gemm/grid_pricing.md` §10;
`../cases/k3_bf16_short_k_large_m.md`).

## 9. Why a grouped GEMM trails one large GEMM
- **Keep one launch in group-major order.** Interleaving all groups by GROUP_M band in one launch keeps several weight
  slabs live at once and took 4.9–14.0 % more time (none at 16 tiles per group; that the cost is L2 is inferred,
  counters not read); per-group launches (one CUDA graph) took 40 % more at 256 tiles per
  group and 13.9× at 16, from underfill and ramp, not launch overhead *(field, E65)*.
- Against one dense GEMM of the same tokens, group-major took 1.57× the time at 16 tiles per group, 1.07× at 256, and
  made no difference from 512 *(field, E65)*: read the gap from tiles per group against the 256 CUs, not from the
  group count.

## Verify
- The pass is classified (skew in tile count, or in contraction per tile) before any order change.
- Every remap is a bijection over the live tile count and is scored on balanced and skewed data separately.
- Order changes are checked bit-identical where each output tile is written by one workgroup with a fixed K walk
  *(field, E66)*. Where the change also moves the reduction (split-K atomics, a reversed K walk), run the old kernel
  twice first and gate on an error bound against a high-precision reference. Bit-identity is a correctness gate only:
  a random bijection was bit-identical and took 1.53× the time.

## Related
`grouped_group_mapping.md` · `grouped_tile_pricing.md` · `grouped_variable_k.md` ·
`grouped_host_autotune.md` · `grouped_measurement.md` ·
`../gemm/schedule_and_locality.md` §2 · `../gemm/grid_pricing.md` §1, §10 ·
`../attention/grid_dispatch.md` §4

## Unverified records

Recorded on kernels not in this repository, no test case; measure before acting.

- §2: a contiguous remap also undoes a longest-first order on variable-K wgrad (`grouped_variable_k.md` §5).
- §2: rotate which XCD class serves a super-block's heavy group by an odd stride: fp8 wgrad +5.3 % on a strongly
  skewed config *(field, E10)* (Turbo: `_WG_TILE_ROT = 5`, FP8:2053, 4652).
- §2: do not hand-tune the super-block span: `gp` 4 / 8 / 1 against the automatic 2 were 0.5 %, 9.2 % and 5.8 %
  slower *(field, E11)*.

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. The Kimi-K3 dense bf16 GEMM runs (E20) installed `flydsl==0.3.2`. The month is the run's where the record
dates it; where it does not, the line says which date it is. "Turbo" is Primus-Turbo; "gm" is a tuning run's geomean
score; gpt-oss shapes are G=32 experts, 131072 routed tokens, hidden 2880 (padded to 2944). A line that ends with a check
gives time ratios of the arms it names, the median over its three processes; `r:1` skew there is one group with r
times the tokens of each other group, the total fixed.

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of `bid % 8` round-robin / time of 8 contiguous XCD slices (whole groups per XCD): 0.1745 at a 60.5% hot group (four largest 86%), 0.2321 with the four hot groups in different slices, 0.2483 at a 25.3% hot group, 0.8985 at 4.4%, 1.0323 balanced (32 groups × 276 tiles); 0.9887 and 0.9928 at 16 tiles per group (512 and 128 tiles); time of `bid % 8` / time of runs of R tiles per XCD at the 60.5% hot group: R 8 1.0065, R 46 0.8968, R 138 0.4195, R 8 at the other six places 0.9961–1.0177 (bf16 variable-K wgrad, one 128×128 tile per workgroup, 32768 tokens; 32 groups of 2944 × 1536 or 512 × 512 outputs, 8 groups of 512 × 512) check: checks/moe__grouped_scheduling__01_1_first_ask_where_the_skew_lives/check_1.py
- E10 [2026-08, gfx950, FlyDSL ?, N=3+5, interleaved A/B of the tuning run score (3 base, 5 candidate reads)] skew-gated per-XCD group-position advance: down.strong1.3 1.1655 / 1.1682 / 1.1685 → 1.2294–1.2319 (+5.3%, disjoint, 3 of 3 adjacent pairs same sign), offline per-XCD model predicted +5.0%, balanced down mean 0.9934 against 0.9902, +1 SGPR, VGPR unchanged, 0 spill (Turbo fp8 per-tensor grouped wgrad, gpt-oss, skews 1.07^i / 1.3^i / one-hot)
- E11 [2026-08, gfx950, FlyDSL ?, N=?, ?] super-block span `gp` on the down projection against the automatic 2: gp=4 −0.52%, gp=8 −9.23%, gp=1 −5.8% (gate_up: automatic 1, others −1.03 to −1.81%); the run is not named; one arm of the large-M tuning run read gp=1 at −5.68% (Turbo fp8 per-tensor grouped wgrad, 32 experts)
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of each arm / time of 8 contiguous XCD slices, arms run 2 M blocks / run 16 / run 32 / identity order: G 32, 16 M blocks per group, N = K = 2048 balanced 1.0432 / 1.0118 / 1.0074 / 1.0476, moderate 1.0116 / 0.9965 / 1.0010 / 0.9849, heavy 1.0122 / 1.0017 / 0.9997 / 1.0068; N = K = 1024 balanced 1.0308 / 1.0002 / 0.9997 / 1.0552, heavy 1.0188 / 1.0023 / 1.0105 / 1.0620; G 8, 64 M blocks per group, N = K = 2048 balanced 0.9977 / 0.9971 / 0.9958 / 0.9981, heavy 1.0189 / 1.0086 / 1.0056 / 1.0195; G 32, 4 M blocks per group balanced 1.0337 / 1.0002 / 1.0212 / 1.0734; time of run 16 / time of run 2 at the same eight places 0.9699, 0.9850, 0.9897, 0.9703, 0.9839, 0.9994, 0.9899, 0.9676 (bf16 M-split grouped GEMM, one 128×128 tile per workgroup, 512–8192 tokens per group) check: checks/moe__grouped_scheduling__03_3_two_schemes_both_called_band_cyclic/check_1.py
- E19 [2026-07, gfx950, FlyDSL ?, N=1–3, the tuning run score of E4 over all 14 configurations per point] GROUP_M on `dgrad gate_up heavy` (K=5760): 2/4/8/16 = 1.010 / 1.036–1.041 / 1.045–1.047 / 1.031; a forced global GROUP_M 8: gm 1.10404 (−0.21%), `dgrad gate_up heavy` 1.036 → 1.047, `fwd gate_up balanced` 1.122 → 1.086 (Turbo MXFP8 grouped NT, gpt-oss)
- E20 [2026-10, gfx950, FlyDSL 0.3.2, N=?, medians of the run's bench harness (warmup 3, 20 iterations), FlyDSL cache cleared before each sweep] on dense bf16 GEMMs, GROUP_M 9 against smaller values: m=2732 1.129–1.133 against 1.173–1.194 ms, m=9397 3.440–3.442 against 3.483–3.538 ms (bf16 dense GEMM N=7168, K=35840)
- E21 [2026-07, gfx950, FlyDSL ?, N=?, tuning run score] cand[0]'s GROUP_M narrowed 8 → 4 at K < 4096 on the NN dgrad: dgrad down (K=2944) 0.990 → 0.978 (Turbo fp8 per-tensor grouped NN dgrad, gpt-oss)
- E22 [2026-08, gfx950, FlyDSL ?, N=?, TF/s per projection; run-to-run band about 1%] with the band-cyclic XCD remap over M blocks in place, GROUP_M 1/2/4/8: GateUP 1217 / 1215 / 1230 / 1214, Down 1226 / 1227 / 1226 / 1226 (Turbo bf16 grouped GEMM forward/dgrad, gpt-oss; record dated 2026-08-24)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] 18 rounds (N = K = 1536, 144 tiles per group): time of group-major / time of the half-sum direction choice: balanced 0.9977, 10× linear ascending 1.0895, descending 0.9987, 1.3^i geometric descending 0.9990, ascending 1.2951, 10× shuffled 1.0021; time of the half-sum choice / time of a full descending rank at the same places 1.0011, 1.0009, 1.0008, 1.0001, 1.0003, 1.0259; time of group-major / time of an unconditional reverse 0.9973, 1.0916, 0.9170, 0.7689, 1.2961, 1.0028; 2 rounds (N = K = 512, 16 tiles per group), 10× ascending / descending: group-major / half-sum 1.0023 / 1.0030, half-sum / rank 0.9967 / 0.9938, group-major / reverse 1.0006 / 0.9950 (bf16 variable-K wgrad, one 128×128 tile per workgroup, G = 32, 4096 tokens per group on average) check: checks/moe__grouped_scheduling__05_5_longest_first_inside_a_wave/check_1.py
- E45 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=7 rounds, CUDA graphs without a cache flush, ratio per round against GROUP_M 9; A-vs-A ≤ 0.27% on the cells quoted] bf16 dense NT GEMM, 256 × 256 × 64 tiles, contiguous-slice XCD remap: m = 9397 (N 7168, K 35840) GROUP_M 1–8 0.53–3.83% slower than 9; m = 2732 (same N, K) 4–8 within 0.3% of 9; 8192³ 8 / 4 1.53% / 1.31% faster than 9; 16384 × 7168 × 2048 4 2.66% faster
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of each arm / time of 8 contiguous XCD slices with GROUP_M 4, arms identity order with GROUP_M 4 / 2 / 1, and time of 8 slices with GROUP_M 1 / time of the identity order with GROUP_M 1: model_dim 4096, inter_dim 4096 at 16384 tokens 0.9294 / 1.0439 / 0.9265 and 1.0749, at 32768 1.0876 / 1.0460 / 0.9308 and 1.1789, at 65536 1.1572 / 1.0360 / 0.9907 and 1.2252; model_dim 2048 at 65536 1.1163 / 1.0373 / 0.9982 and 1.0829; inter_dim 512 (`B[g]` 2 / 1 MiB) at 16384 0.9863 / 1.0208 / 0.9876 and 1.0087, at 65536 1.0285 / 1.0188 / 1.0128 and 0.9741 (MXFP4 fused MoE, top-2 of 257 experts with 32 local, 128-row tiles, time of the whole op, outputs identical across arms) check: checks/moe__grouped_scheduling__02_2_xcd_placement_which_way_the_remap_shou/check_1.py
- E50 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of each arm / time of the identity order with GROUP_M 2, arms 8 contiguous XCD slices of the launch / identity with GROUP_M 1 / contiguous remap inside each group: G 32, 4096 tokens per group, N = K = 1536 (144 tiles per group, 18 rounds) 0.9922 / 1.0461 / 1.0225; G 32, 512 tokens per group 0.9601 / 1.2372 / 1.0640; G 4, 4096 tokens per group (2.25 rounds) 0.8779 / 1.0818 / 0.9192; G 32, 1024 tokens per group, N = K = 4096 (1024 tiles per group, 128 rounds) 1.0335 / 0.9989 / 1.0351; G 32, 1.3^-i group sizes (largest 30208 tokens) 4.5936 / 1.0474 / 1.0316 (bf16 variable-K wgrad, one 128×128 tile per workgroup) check: checks/moe__grouped_scheduling__02_2_xcd_placement_which_way_the_remap_shou/check_3.py
- E51 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of each arm / time of a band deal with a run of one tile row (16 tiles), arms identity order / run of a whole group (256 tiles): G 32 balanced 1.0090 / 1.0043, 8:1 1.0159 / 2.1972, 32:1 1.0093 / 4.2602; G 8 balanced 1.0066 / 1.0077, 8:1 1.0037 / 4.2436 (bf16 variable-K wgrad, one 128×128 tile per workgroup, M = N = 2048, 65536 tokens, hot group first) check: checks/moe__grouped_scheduling__03_3_two_schemes_both_called_band_cyclic/check_3.py
- E52 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] G 32, M = N = 2048 (256 tiles per group), time of each arm / time of group-major with the identity XCD order, arms band-of-row interleave / per-tile interleave (`group = tile % G`) / interleave plus 8 contiguous XCD slices: balanced 1.0246 / 1.0125 / 0.9982, 2:1 1.0390 / 1.8606 / 0.9885, 4:1 1.1163 / 3.4114 / 0.9939, 8:1 1.2618 / 5.9645 / 0.9893, 32:1 hot first 1.7064 / 14.4530 / 0.9911, 32:1 hot last 1.7515 / 14.5700 / 1.2254; G 8 balanced 1.0128 / 1.0007 / 1.0036, 8:1 1.7249 / 4.2347 / 1.0044; group-major skewed / balanced time 1.0341 (2:1), 1.0248 (4:1), 1.0291 (8:1), 1.0324 (32:1 first), 1.0175 (32:1 last), G 8 1.0019 (8:1) (bf16 variable-K wgrad, one 128×128 tile per workgroup, 65536 tokens) check: checks/moe__grouped_scheduling__03_3_two_schemes_both_called_band_cyclic/check_2.py
- E53 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] G 32, M = N = 1024 (64 tiles per group), the arms of E52: balanced 1.0328 / 1.0028 / 0.9906, 8:1 hot first 1.8164 / 5.8265 / 0.9911, 32:1 hot first 1.6421 / 7.8739 / 0.9948, 8:1 hot last 1.3249 / 4.0429 / 0.9919, 32:1 hot last 1.3514 / 6.3079 / 0.9945; group-major skewed / balanced time 1.0542, 1.9117, 1.5160, 2.3681 (bf16 variable-K wgrad, one 128×128 tile per workgroup, 65536 tokens) check: checks/moe__grouped_scheduling__03_3_two_schemes_both_called_band_cyclic/check_4.py
- E54 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of a 2D band (6-wide `group_n` column band over a group's 16 M blocks) / time of a 1D band of GROUP_M 2 sweeping all N: 0.9228 (NT, N 5760, K 2944), 0.9405 (NT, N 2944, K 11520), 0.9702 (NN, N 5760, K 2944); / time of a 1D band of GROUP_M 8: 1.0039, 1.0219, 1.0018 (bf16 grouped M-split GEMM, 16 groups × 2048 tokens, 128×128×64 tiles, one tile per workgroup, contiguous XCD slices, outputs bit-identical) check: checks/moe__grouped_scheduling__04_4_band_width_group_m_against_k/check_3.py
- E55 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of no delay / time of the half-XCD delay (odd half of each XCD's workgroups run 3 × `s_sleep 32`) and / time of the 128-rank ramp (`pid < 128` runs `pid` × `s_sleep 2`): M 4096 (1 tile per workgroup) 1.0023 and 0.7769 (19.1 against 24.6 µs), M 16384 (3) 1.0480 and 1.0295, M 35107 (6.5) 1.0380 and 1.0131, M 104093 (19) 1.0116 and 0.9968, M 200000 (37) 0.9986 and 1.0010, M 342073 (63) 0.9974 and 0.9995 (bf16 dense persistent GEMM, N 3072, K 512, 256×256 tiles, outputs bit-identical across arms) check: checks/moe__grouped_scheduling__08_8_launch_skew/check_1.py
- E56 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] the ratios of E55 at the boundary places: M 8192 (1.5 tiles per workgroup) 1.0155 and 0.8885, M 12288 (2.25) 0.9882 and 0.9770, M 65536 (12) 1.0351 and 1.0105 (bf16 dense persistent GEMM, N 3072, K 512) check: checks/moe__grouped_scheduling__08_8_launch_skew/check_2.py
- E57 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 65536 tokens, time of each arm / time of 8 contiguous XCD slices with GROUP_M 4, arms identity order with GROUP_M 4 / identity with GROUP_M 1, and time of 8 slices with GROUP_M 1 / time of identity with GROUP_M 1: inter_dim 4096 (`B[g]` 16 / 8 MiB) balanced routing (at most 553 local routes per expert) 1.1611 / 0.9907 and 1.2309, heavy (32897 routes on one expert) 1.0301 / 0.9631 and 1.2705, 1.3^-i skew (15208) 1.0321 / 0.9716 and 1.2865; inter_dim 512 (`B[g]` 2 / 1 MiB) balanced 1.0301 / 1.0154 and 0.9740, heavy 1.0080 / 1.0086 and 0.9899, 1.3^-i 0.9767 / 0.9831 and 1.0259 (MXFP4 fused MoE, model_dim 4096, top-2 of 257 experts with 32 local, time of the whole op, skewed `topk_ids` built from the task's tensors, every arm checked against aiter's baseline) check: checks/moe__grouped_scheduling__02_2_xcd_placement_which_way_the_remap_shou/check_2.py
- E58 [2026-11, gfx950 (MI355X), HIP (ROCm 10.0), N=3, graph timer, run again on a second GPU] 2048 workgroups spinning a set wall time (`s_memrealtime`), one workgroup per CU (96 KiB LDS) unless noted; time of one tile per workgroup / time of a persistent grid taking tiles from a device-wide atomic counter, and / time of a static persistent grid-stride worker: random 20–100 µs 1.1042 and 0.9446, 160 µs on `bid % 8 == 0` and 20 µs elsewhere 3.0139 and 1.0004, 160 µs on a random eighth 1.3206 and 0.6532, equal 60 µs 0.9800 and 1.0011, random 20–100 µs at two workgroups per CU (64 KiB LDS) 1.0721 and 0.9068, random 2–10 µs 1.0261 and 0.9557 (dispatch probe, no memory traffic) check: checks/moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr/check_1.py
- E59 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of one tile per workgroup / time of each arm, arms grid-stride capped at 512 (2× the CUs) / persistent grid-stride of 256 / persistent across groups (grid = tiles per group): 276 tiles per group (8832 tiles), 32768 tokens, 60.5% hot group first 0.7766 / 0.7394 / 0.5796, 25.3% hot group first 0.9366 / 0.8940 / 0.5497, balanced 0.9716 / 0.9987 / 0.5407, 60.5% hot group last 1.0504 / 0.9981 / 0.7919; balanced at 4096 and 2048 tokens (1–2 K steps per tile) 0.9815 / 0.9826 / 0.5828 and 0.9982 / 1.0017 / 0.6013; 16 tiles per group (512 tiles), 32768 tokens, 60.5% hot 1.0019 / 0.9882 / 0.5775, balanced 0.9847 / 0.9909 / 0.0722; 152 VGPRs for one tile, 159 for the grid-stride loops, no spills; arms bit-identical (bf16 variable-K wgrad, one 128×128 tile per workgroup, 32 groups of 2944 × 1536 or 512 × 512 outputs, group-major order) check: checks/moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr/check_2.py
- E60 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of one tile per workgroup / time of a persistent nested tile loop and / time of a persistent flattened tile × K loop: K 512, 256×256×32 tiles (grid 256) at 6.6 / 19 / 63 tiles per workgroup 0.8961 / 0.9305 / 0.8877 and 0.5179 / 0.5349 / 0.5592; 128×128 tiles (grid 512) at 1.5 / 13 / 38 tiles per workgroup 1.0101 / 0.9344 / 0.9104 and 0.7285 / 0.6876 / 0.6893; K 4096 at 6.6 (256×256) and 13 (128×128) tiles per workgroup 0.9955 / 0.9536 and 0.6114 / 0.7445; (VGPRs, spills) one tile (210, 0) and (94, 0), nested loop (256, 15) and (102, 0), flattened loop (256, 161) and (136, 0) at 256×256 and 128×128 (bf16 dense GEMM, N 3072, M 4096–344064) check: checks/moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr/check_3.py
- E61 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] persistent grid of 256: time without the carry (next tile's first stage loaded after the epilogue) / time with it (loaded under the last K blocks), and time of one tile per workgroup / time without the carry: K 512 (8 K steps per tile) at 3 / 6 / 18 / 60 tiles per workgroup 1.0258 / 1.0213 / 1.0249 / 1.0161 and 1.0018 / 1.0017 / 1.0192 / 1.0174; K 1024 at 6 1.0095 and 1.0018; K 4096 at 6 1.0018 and 1.0028 (FlyDSL bf16 dense GEMM, 256×256 tiles, N 3072, one workgroup per CU) check: checks/moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr/check_5.py
- E62 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of one tile per workgroup / time of a persistent grid of 256 loading the next tile's stages under the last K blocks, and / time of the same with no wait on the previous tile's C-store acks: K 512 at 3 / 6 / 18 / 60 tiles per workgroup 1.0285 / 1.0250 / 1.0458 / 1.0321 and 1.0150 / 1.0137 / 1.0435 / 1.0293; K 1024 at 6 1.0129 and 1.0054; K 4096 at 6 1.0054 and 1.0051 (FlyDSL bf16 dense GEMM, 256×256 tiles, N 3072, M 16384–327680) check: checks/moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr/check_4.py
- E63 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] variable-K wgrad (G 32, M = N = 2880, 16928 tiles, 65536 tokens; r:1 skew), time of each arm / time of one tile per workgroup, arms WGT 2 consecutive / WGT 2 pairing tile b with T−1−b / WGT 3 / WGT 4: balanced 1.0167 / 1.0204 / 1.0377 / 1.0481, 3:1 hot first 1.0253 / 1.0213 / 1.0368 / 1.0502, 10:1 hot first 1.0262 / 1.0292 / 1.0460 / 1.0742, 10:1 hot last 1.0887 / 0.9619 / 1.0496 / 1.1599, 8192 tokens balanced 1.0019 / 0.9971 / 0.9909 / 1.0080; G 4, M = N = 1024 (256 tiles) 1.9674 / 1.9666 / 2.9373 / 3.8911; M-split NT forward (G 32, N = K = 2880), arms WGT 2 consecutive / WGT 2 paired b with T−1−b / WGT 4: 2048 tokens per expert 1.2161 / 1.0525 / 1.3466, 10:1 hot first 1.1794 / 1.0301 / 1.2639, 128 per expert 1.0604 / 1.0265 / 1.3561, ragged 40–1540 per expert 1.1475 / 0.9891 / 1.2896 (bf16, 128×128×64 tiles with half-height M-tail bodies, the only knob the table of tiles each workgroup runs, outputs bit-identical) check: checks/moe__grouped_scheduling__07_7_two_tiles_per_workgroup/check_1.py
- E64 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of two half-height remainder tiles per workgroup / time of one per workgroup, and / time of a full-height masked remainder, and time of the masked remainder / time of one half tile per workgroup: G 32, M = N = 2880, 65536 tokens 1.0332 / 1.0225 / 1.0105; N 5760 1.0285 / 1.0242 / 1.0041; 10:1 skew 1.1557 / 1.1445 / 1.0098; 8192 tokens 1.0152 / 1.0266 / 0.9889; M 320 (736 of 2208 tiles are remainders) 1.0938 / 1.0425 / 1.0492; G 8, M 576, N 1024, 320 tiles 1.3175 / 1.3083 / 1.0070 (bf16 variable-K wgrad, 128×128×64 tiles, outputs bit-identical) check: checks/moe__grouped_scheduling__07_7_two_tiles_per_workgroup/check_2.py
- E65 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] time of each arm / time of one group-major launch, arms groups interleaved by GROUP_M band in one launch / per-group launches in one CUDA graph, and time of the group-major launch / time of one dense GEMM of the same tokens: G 64, 128 tokens per group, N = K = 2048 (16 tiles per group, 8 MiB slab) 1.0002 / 13.9137 and 1.5701; G 32, 512 tokens (64 tiles) 1.0872 / 4.7603 and 1.1592; G 8, 2048 tokens (256 tiles) 1.0527 / 1.4046 and 1.0717; G 8, 8192 tokens, N = K = 1024 (512 tiles, 2 MiB) 1.0485 / 1.1031 and 1.0077; G 4, 16384 tokens, N = K = 4096 (4096 tiles, 32 MiB) 1.1396 / 1.0105 and 0.9962 (bf16 M-split grouped GEMM, one 128×128 tile per workgroup) check: checks/moe__grouped_scheduling__09_9_why_a_grouped_gemm_trails_one_large_ge/check_1.py
- E66 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, two calls of each order, run again on a second GPU] output elements differing from the identity order: 0 for 8 contiguous XCD slices, a band deal, a reversed order, group interleave and a random bijection on M-split (G 32, 2048 tokens per group, N = K = 2048, balanced and heavy; G 8, 512 tokens, N = K = 4096) and variable-K wgrad (G 8 and 32, M = N = 1024); split-K wgrad (G 8, M = N = 1024, 8.4M elements): 4 splits by fp32 atomics 174.5 between two calls of the same order, 222 under a slot remap, 3162 with the K walk reversed; 1 split 0, 0 and 3349; 2 splits (G 32, 33.5M elements) 0, 0 and 8147; time of a random bijection / time of the identity order 1.5282 (M-split, G 32 balanced) (bf16 grouped GEMMs, one tile per workgroup) check: checks/moe__grouped_scheduling__10_verify/check_1.py
