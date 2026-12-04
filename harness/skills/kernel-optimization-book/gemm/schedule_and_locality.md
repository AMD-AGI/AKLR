---
title: "GEMM — wave placement, XCD order, scheduling fences and epilogue cost that are easy to get backwards"
kind: topic
lever: gemm_schedule_and_locality
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [bf16, fp8, mxfp4]
regimes: [compute-bound, register-saturated]
flydsl: 0.3.2
basis: "measured N=3 (§2–§5: graph timer with the cache flushed, in-kernel s_memtime cycles, or the scheduled ISA, run again on a second GPU); §1, §6, §7 and the Unverified records are field records, each with its N under Evidence"
sources:
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py:142
  - ROCm/FlyDSL@dd8373349:python/flydsl/expr/rocdl/__init__.py:877
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/a8w8_n4096_k_sweep.md
  - cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md
  - cases/a8w8_row_major_a_scale.md
  - cases/a8w8_shuffled_b_n6144_n2048.md
  - cases/a8w8_small_n_large_k.md
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/bf16_glm52_narrow_n.md
  - cases/bf16_hip_weight_stream_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_large_m_whole_k_tiles.md
  - cases/bf16_n3648_k7168_tile_classes.md
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_narrow_n_k7168_m_bands.md
  - cases/bf16_small_m_column_strip.md
  - cases/bmm_bf16_one_launch.md
  - cases/dsa_sparse_mla_speculative_steps.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fused_moe_expert_mask_shuffled_16x16_dim4096_top2.md
  - cases/fused_moe_interleave_swiglu.md
  - cases/fused_moe_shuffled_16x16.md
  - cases/fused_moe_shuffled_16x16_dim4096_experts513_top11.md
  - cases/fused_moe_situv2_a4w4_dim3584.md
  - cases/fused_moe_top1_shuffled_16x16_dim4096.md
  - cases/k3_bf16_band_stream.md
  - cases/k3_bf16_short_k_large_m.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
  - cases/kda_chain_verify_hip.md
  - cases/kda_chunked_flydsl.md
  - cases/mhc_fused_post_pre.md
  - cases/mxfp4_moe_norm_per_route_dim4096.md
---

# Wave placement, XCD order, scheduling and epilogue in a GEMM

> Each section is a place where the obvious move measured in the wrong direction: check whether your kernel is in
> the regime it was measured in. "GH" is Primus-Turbo's `primus_turbo/flydsl/utils/gemm_helper.py` at main
> `7615a5a2`. Use the marked numbers for direction and order of magnitude, not as targets.

## Route here when
- A change that should be neutral (bit-identical output, same instructions and bytes: re-labelling waves, a new tile
  swizzle, a relaxed fence) moved kernel time. A tile permutation alone does: a random bid → tile order took 1.37×
  at 2048 tiles and 1.51× at 8192; at 128 tiles, fewer than the 256 CUs, no order moved it *(field, E46)*. Time every
  such change against a copy of the unchanged arm.
- You are choosing a tile order across XCDs, or porting one kernel's order to another.
- You are writing scheduling-group hints (`sched_group_barrier`) or `sched_barrier` fences.
- You want to fuse work into the epilogue of a register-heavy GEMM.
- Accumulators no longer fit, or buffer loads sit inside a `v_readfirstlane` loop.

**Somewhere else if:** grid, tile size, split-K or a boundary variant → `grid_pricing.md`; the general order of
operations → `workflow.md`.

## 1. Check which waves share a SIMD before reshaping the wave grid

A workgroup's waves stripe across the CU's 4 SIMDs; with 8 waves, `w` and `w + 4` share a SIMD. On one grouped fp8
GEMM (2(M)×4(N) wave grid), writing the same `(wave_m, wave_n)` bijection so the co-resident pair shared the A
fragment (8 of 12 `ds_read`s) cost ~25%, with only `SQ_WAIT_ANY / SQ_WAVE_CYCLES` moving; transposing the grid cost
~16% *(field, E1)*. On a bf16 HIP kernel with the same split it cost < 0.1% *(field, E37)*. Any rewrite of the wave
grid (new MFMA atom, `n_tiles` split, boundary granularity) must state the `wave_id → (wave_m, wave_n)` mapping and
recheck which waves co-reside; the cause is not established.

## 2. Tile order across XCDs

gfx950 has 8 XCDs of 32 CUs, L2 per XCD. Workgroup ids equal mod 8 share an XCD, but which physical XCD
`block_id % 8` names changes between launches *(field, E38)*: remap by `block_id % 8`, never assume it equals
`XCC_ID`. The basic swizzle remaps `block_id → (xcd, local_id)` so a contiguous run of tiles lands on one XCD.

**Decide by what co-resident workgroups reuse.**
- **A shared slice per group** (grouped `C[g] = A[g]ᵀ · B[g]`, token-major): it depends on the rounds of 256 CUs. At
  2.25 rounds 8 contiguous XCD slices took 0.82–0.87× the round-robin at every GROUP_M; at 8 rounds the two orders
  at their best GROUP_M showed no difference *(field, E39)*. Compare each order's best GROUP_M, sweeping 1–8.
- **A slab of its own** larger than one XCD's L2: XCD count and GROUP_M trade evenly (8 XCDs with GROUP_M 4 against 4 with
  GROUP_M 8: no difference) *(field, E40)*; not worth a sweep.
- **Split-K: give each XCD a contiguous run of one split's tiles** when the fold makes splits wait for each other:
  the round-robin (tile, split) deal took 1.21× and 1.19× split-major at 220 workgroups, and nothing at 44–88; the gain grows
  with workgroups against 256 CUs *(field, E48)*. Below half a grid the order is not where the time is. Race the order
  with the fold you ship (`small_m.md` §4).

Sweep `GROUP_M` densely (1, 2, 3, 4, 6, 8 and past 8) per shape class and after every tile change: neighbouring
values differed by up to 15.5%, the best ranged from 2 to 6 by shape, and past 8 was never best *(field, E47)*;
2 against 4 changed sign with K *(field, E40)*. The best group size belongs to the kernel and tile, not the shape.

**How Turbo orders tiles** (GH):
- `xcd_remap_pid` (GH:1639) gives each XCD a contiguous slice of logical tiles, for any total; a bijection.
- `block_mn` (GH:1967) is a `GROUP_M` (1D) or `group_n` (2D) super-tile decode, also a bijection.
- `xcd_band_remap_pid` (GH:2694) gives each XCD every `num_xcd`-th run of `band` tiles: reuse inside a run while
  every XCD samples the whole range, which balances tiles of unequal cost.
- **Race the XCD order; the band's L2 footprint alone does not decide it.** Turbo's fp8 NT table adds round-robin
  candidates once `GROUP_M · BLOCK_M · K` passes one XCD's 4 MiB L2 slice (`gemm/gemm_fp8_kernel.py:3188-3198`); the
  MXFP4 kernel picks the widest power-of-two N band whose B slice fits (`gemm/gemm_mxfp4_kernel.py:3131-3139`). In a
  Triton NT GEMM clustering took 0.85–0.93× the round-robin at 8–64 MiB slices (M = N = 8192), but 1.04× on a tall,
  narrow grid (16 tile columns), and with GROUP_M 2 the winner changed sign twice with K *(field, E40)*. With few
  tile columns, or outside M = N = 4096–8192, time both orders at every GROUP_M.
- **Make each XCD's resident set a rectangle:** the fp8 TN whole loop snaps the group height to a divisor of 8
  (`_tn4_band_group`, `_tn_wave4_band`, `gemm_fp8_kernel.py:3280-3297`).
- **A persistent loop strides by the grid, not by 1**, so one round's tiles stay in one band: a consecutive chunk per
  workgroup took up to 1.16× the strided loop's time, with no difference at 1 tile per workgroup *(field, E9)*.
- **Keep the tile decode cheap:** it sits before the first load at occupancy 1. Unsigned division and modulo, N a
  compile-time constant, and a fixed-point reciprocal proven exact over the reachable range for a runtime divisor.

**2D bands:** compare `GM · GN` with the per-XCD concurrent window (32 resident workgroups at one per CU). No 2D band
beat the best 1D band by more than 2.1–2.5%; 4 × 8 and 2 × 16 never beat one; moving the window start moved a band
up to 3.0% *(field, E41)*. Race 1D (with GROUP_M 8) against 2D, and check a gap under 3% at several window starts.

**Mechanics:**
- One locality remap at a time: stacking two can defeat both.
- Persistent kernels remap the work id, not `block_idx`.
- Prove the remap a bijection over every grid launched. `x*(G//8) + min(x, G%8) + block_id//8` with
  `x = block_id % 8` is a permutation for any G.

In FlyDSL: `../flydsl/gemm.md` § schedule_and_locality §2.

## 3. Scheduling hints and fences

`sched_barrier(mask)` (`llvm.amdgcn.sched.barrier`) takes the `sched_group_barrier` bits — `0x001`
non-memory/non-side-effect (this **includes VALU**), `0x002` VALU, `0x004` SALU, `0x008` MFMA, `0x010` all VMEM,
`0x020`/`0x040` VMEM read/write, `0x080` all DS, `0x100`/`0x200` DS read/write, `0x400` transcendental, `0x800`
LDS DMA. A set bit means that class **may cross** the fence; `0` pins everything.

Fences in a fully unrolled epilogue can exist to stop hoisting that lengthens live ranges; in one epilogue the
arithmetic had to stay pinned (§ Unverified records). On a bf16 epilogue that only casts, stages C and stores,
relaxing `sched_barrier(0)` to `0x001` or `0x004 | 0x008 | 0x080` changed neither registers, spills nor time
*(field, E49)*: safe there, not faster. Keep `sched_barrier(0)` unless a race shows a gain.

**LLVM moves work across waits you place by hand; pin it with `sched_barrier(0)`.** Up-front loads sink behind the
MFMAs, and MFMAs sink past an inline-asm `s_waitcnt` + `s_barrier`; a fence was 2.1–4.1% faster where it mattered
and slower nowhere *(field, E50)*. Time it at your shape.

Gate any mask change on the ISA's `vgpr_spill_count` before timing. Hint counts must come from the loop in front of
you: on aiter's FlyDSL preshuffle fp8 GEMM a neighbouring tile's table was faster or slower than none depending on
the place, and the tile's own table won at 4 of 6 *(field, E42)*. Race the own table, no hints and a neighbour's.

**Race LLVM's scheduler per tile:** `amdgpu-sched-strategy=iterative-ilp` (or `max-ilp`, `max-memory-clause`,
`iterative-minreg`, `iterative-maxocc`); a misspelled name silently compiles the default. It paid only where the
default spilled (9 spills removed, default 1.036–1.044× slower; `iterative-minreg` 2.09×) *(field, E20)*. Read
`vgpr_spill_count` per strategy, then time it.

**A count mismatch is never reported.** A table asking for more instructions of a class than the region holds
compiles silently, and groups fill in program order but not always as the literal interleave: `(mfma 1, vmem 1) × 4`
over 4 MFMAs and 4 loads gave `M L M L L M L M` *(field, E51)*. Read the scheduled ISA after changing a table.

**A hint table for a 2-stage loop interleaves each class with the MFMAs:** LDS reads spread over all of them; global
loads one per MFMA from the first; with a synchronous copy, the next stage's LDS writes at the tail after the last
LDS read; and a tile-specific number of LDS reads and loads ahead of the first MFMA.

**Kernels with hand-placed waits use none of this.** Turbo's dense kernels have no `sched_group_barrier`:
`sched_barrier(0)` around hand-written waits, `s_setprio` at two waves per SIMD, `s_nop` pads in whole-loop asm
(`mainloop.md` §2–§3).

**Reading step kk+1's fragments before step kk's MFMAs** (fenced by `sched_barrier(0)`, aiter's `splitk_hgemm`)
made no difference (within 1.4%) *(field, E52)*, costs 12–14 VGPRs, and on tiles at 256 VGPRs spilled (1.9–3.8×)
*(field, E20)*. Do not add it for speed.

**In a 2-stage loop, put the stage barrier before the last K step's final MFMA groups and refill the freed stage
under them:** against a barrier after the last group with every refill behind it, 0.91–0.95× the time at M 35107
and 104093 and 2.9–3.6% faster at M 2048, 8192 and 342073; prefetching the next block's first fragments across it added nothing
*(field, E24)*. The gain is where the refills go.

In FlyDSL: `../flydsl/gemm.md` § schedule_and_locality §3.

## 4. gfx950 has one memory counter for loads and stores

`s_waitcnt vmcnt(N)` takes N ≤ 63 and `lgkmcnt(N)` N ≤ 15 (encoding limits); `s_waitcnt_vscnt`, `s_wait_loadcnt`,
`s_wait_storecnt` and `s_wait_dscnt` belong to later ISAs and do not assemble *(field, E53)*. **Stores in flight
count in `vmcnt`, in order:** a load issued after S stores and waited with `vmcnt(0)` waits for the stores to drain
(1.55× to 2.53× the load-first wait at 1 wave per CU) *(field, E53)*. Issue the operand load before the stores, or
count the stores in the wait.
- What dripping C stores into the main loop costs depends on what else is in flight: in a probe 1 store per step
  cost 1.12–1.36×, 4 per step 1.27–1.29× at 1 and 8 waves per CU but 0.89× at 4; on a persistent-walk GEMM
  keeping the previous tile's stores out of the next entry wait made no difference *(field, E53, E54)*. Time it on
  your kernel.
- MFMA, VALU and SALU occupy neither counter: the MFMAs are the medium to hide a wait under.

**Write a wait as "what may still be in flight", not as a formula of the block shape.** At a phase barrier leave
outstanding only the fills nothing reads before a later phase, and only the `ds_read`s whose consumers come after
the barrier; then race the pair. Depths measured on other whole loops: § Unverified records.

## 5. Hiding an LDS write when registers are nearly full

Putting independent work between a `ds_write` and the `lgkmcnt` wait that guards its read: in an occupancy-1 HIP
probe, inserting the next step's 8 global loads won (0.70–0.90×) at every register count up to 512 while the build
had no scratch, and lost (1.21×) only at the build that spilled 116 B *(field, E55)*. Low headroom alone did not make
it lose; a spill can. Most of the win is the loads issuing earlier.

Near a full register file a placement edit's effect is what the allocator does with it (a spill, where AGPR copies
go): from 477 to 512 registers the early write went from 0.94× to 1.07×, and which arm spilled changed from arm to
arm *(field, E55)*. Compare each candidate's register count, scratch bytes (`private_segment_fixed_size`) and
instruction count with the base before timing: an instruction count moving by more than ~1% means the edit changed
allocation, and the timing measures that. In a HIP probe hold registers live with struct members: hipcc -O3 put a
private array of ≥ 320 u32 in scratch.

## 6. Epilogue fusion competes with the tile that made the GEMM fast

The winning tile can leave one wave per SIMD. Then nothing hides the epilogue's VALU work: every added `v_*` showed
in the tile time unless it sat ahead of a wait on an in-flight read *(field, E43)*. An exact GELU in the epilogue
cost +70%; as independent vector chains about 1.1× the same math in a separate high-occupancy kernel
*(field, E29, E30)*. The price moves with the added `v_*` per element and their kind, an extra operand's read width,
a new input stream and whether it is prefetched, and peak live registers once the file is full *(field, E44)*.

Read the occupancy before planning a fusion. At one wave per SIMD write element-wise math as independent vector
chains, count the added `v_*` per element, and compare against a separate kernel; the count alone does not set the
price (an FP6 row pack cost 1.87–2.17× the GELU's time per added instruction) *(field, E33)*.

## 7. Accumulators, descriptors and large operands

- **Accumulators beyond the AGPR file.** A wide tile can need more than 256 accumulator dwords per lane: place them
  yourself, part AGPR, part VGPR (a 256×384 tile ran at 500/512 registers, no spill). A path gate keyed on the tile
  shape rather than the accumulator footprint can miss AGPRs (613 `v_accvgpr_*`, 18 spills) *(field, E31)*. Count
  `v_accvgpr_read/write` and `scratch_` in the hot loop.
- **Descriptor fields must be wave-uniform, and operands past 4 GiB need an i64 rebase** (`datapath.md` §8).
  Signature of a non-uniform descriptor: `v_readfirstlane_b32` plus an `s_and_saveexec_b64` loop around the hot
  loop's `buffer_load`s.

In FlyDSL: `../flydsl/gemm.md` § schedule_and_locality §7.

## Verify
- The `wave_id → (wave_m, wave_n)` mapping and its co-resident pairs are written down.
- A remap is checked as a bijection over every launched grid width, with the exit on the raw id.
- A fence change shows `vgpr_spill_count` unchanged before any timing.
- An XCD/order change is judged on wall time and stall counters across all shape classes.

## Related
`grid_pricing.md` · `workflow.md` · `../flydsl/debug-flydsl-kernel.md`

## Unverified records

Recorded once, no test case; measure before acting.

- §2. Porting one kernel's winning band/XCD setting to another grouped fp8 GEMM made it 0.8–2.3% slower *(field, E5)*.
- §2. With the fold removed, XCDs each running half of K made a split-K main loop 3.5% faster; with an in-L2 fold,
  one split per XCD lost (`small_m.md` §4) *(field, E34)*.
- §2. **Judge by wall time; explain with stall counters, not L2 hit rate.** A 3% faster XCD order left `TCC_HIT`,
  `TCC_REQ` and `TCP_TCC_READ_REQ` unchanged and showed in `MemUnitStalled` (S1) *(field, E10)*; 1–2% differences
  flipped sign between sweeps *(field, E11)*; `MemUnitStalled` improved in winning and losing cells alike,
  and only on a grouped NT forward did it agree with wall time *(field, E2, E12, E13)*.
- §3. Relaxing an MXFP4 epilogue fence from `0` to `0x001` took VGPRs 476 → 512 and spills 0 → 30 *(field, E14)*;
  `0x004 | 0x008 | 0x080` did not spill; it added 0.16–0.6 points of a tuning run score beside a barrier removal, was
  net negative with a vector-sum rewrite, and on a dense MXFP4 GEMM's epilogue any relaxation was 2.3% slower
  *(field, E15, E16, E17)*.
- §3. On other split-K partial GEMMs the fence after up-front loads ranged from −1.5% to +12% *(field, E45)*.
- §3. On a fused-MoE expert GEMM with hand-placed waits no scheduler strategy paid (1–19% slower) *(field, E36)*.
- §3. In `splitk_hgemm`, all of the next stage's DMAs in K step 0 lost up to 5% to half in each of steps 0–1
  *(field, E23)*.
- §4. Turbo's MXFP4 whole loop races `(vmcnt, lgkmcnt)` `(10, 9)` and `(16, 15)` (the deeper only for K ≥ 8192, at a
  2% margin; `gemm_mxfp4_kernel.py:3208, 3274`); at K = 4096 they read within 0.02% *(field, E32)*.
- §4. The depth at which a wait stops being bitwise repeatable is per kernel: a grouped fp8 whole loop stayed
  repeatable at `lgkmcnt` 15 over 4500 launches *(field, E25, E26)*. Prove a deeper setting by repetition
  (`correctness.md` §3).
- §4. The lgkm-side partial drain carried over between kernels (+0.3%; +0.6–0.7% with two further
  drain edits); a one-`s_nop` pad after the barrier did
  not *(field, E27)*.
- §5. At occupancy 1 near a full file, the early `ds_write` gained 0.6%, the inserted loads lost 2.0% and the
  write moved into the MFMA stream lost 2.6% *(field, E28)*.

## Evidence

`FlyDSL ?` where the run did not print its version; the Kimi-K3 bf16 GEMM tuning runs installed `flydsl==0.3.2`.
"Turbo" is Primus-Turbo.

- E1 [2026-09, gfx950, FlyDSL 0.2.2, N=?, in-process paired A/B, 16 launches per window in both orders, against an inert control arm that read ±0.06–0.31%; output cross-check 0] the same `(wave_m, wave_n)` bijection written three ways on the shipped kernel (16-wide MFMA atom, 2(M)×4(N) waves): the co-resident pair sharing `wave_m` −26.5% (`shipm1`), sharing neither +0.19% against the inert arm (within its floor); the 4(M)×2(N) grid sharing `wave_n` −15.9% (`w4`); for `shipm1` the TCP/TCC request, L2 hit/miss and EA counters agreed within 0.3%, `SQ_INSTS_MFMA` and MFMA busy cycles were identical, and `SQ_WAIT_ANY/SQ_WAVE_CYCLES` went 31.7% → 50.0%; 8 of each wave's 12 `ds_read`s read A; also reported as −25.1 to −26.5% over the balanced and unbalanced cells (gpt-oss-20b grouped per-tensor fp8 GEMM forward (NT), Turbo `grouped_gemm_fp8_tensorwise_flydsl_kernel`, Down cells at B=24)
- E2 [2026-09, gfx950, FlyDSL 0.2.2, N=12, in-process paired probe: 3 process pairs × both orders × 3 draws per cell] 8 XCDs with GROUP_M = 4 against the 4-XCD, GROUP_M = 8 lead on the dgrad: Down (K=2944, B[g] 8.67 MB) +0.79%, GateUP (K=5760, B[g] 16.96 MB) −1.91%, 11 of 12 reads negative; the tuning run bench read Down's gain as +1.4 to 2.1%; the KernelForge grouped card carries the same two numbers (gpt-oss-20b grouped per-tensor fp8 GEMM dgrad (NN), B=24; Hyperloom 8df49821c:src/kernelforge/knowledge/local_wiki/resources/languages/flydsl/skills/grouped_gemm/flydsl_grouped_scheduling.md:79)
- E5 [2026-08, gfx950, FlyDSL ?, N=?, isolated kernel A/B at the deployment M of 4096 rows per expert, bitwise-identical outputs] band settings moved between the three kernels of one tuning run: the wgrad winner (identity XCD order, GROUP_M = 2) on the NT forward −2.26%; on the wgrad the winner beat the previous order by 0.78–0.98%, and the NT/NN winner (8 XCDs, GROUP_M = 4) "falls back to REF"; on the NN dgrad, identity order with GROUP_M = 4, the order a KB card then recommended for grouped kernels, −5.72% (gpt-oss-20b down-projection padN, grouped tensorwise fp8, G=32, M=131072, K=N=2944: forward NT, dgrad NN, wgrad TN)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] persistent loop of 256 workgroups, time over the loop that strides work ids by the grid, at 1 / 2 / 4 / 8 / 8 / 16 tiles per workgroup (4096×2048×4096, 4096×4096×4096, 8192×4096×4096, 8192×8192×4096, 8192×8192×1024, 16384×8192×2048): a consecutive chunk of work ids per workgroup 1.000 / 1.006 / 1.162 / 1.089 / 1.010 / 1.077; a consecutive chunk of post-remap tiles 1.000 / 1.059 / 1.172 / 1.139 / 0.989 / 1.012; the strided loop over one tile per workgroup 1.016 / 1.007 / 0.998 / 0.997 / 1.001 / 0.968 (all but 16 tiles per workgroup no difference); control 1.000 (bf16 persistent GEMM in Triton, 8-XCD remap, GROUP_M 4, 256×128×64 tiles) check: checks/gemm__schedule_and_locality__02_2_tile_order_across_xcds/check_3.py
- E10 [2026-08, gfx950, FlyDSL ?, N=5, isolated kernel, 5-round palindrome, bitwise-identical outputs; PMC pass count not stated] 8 XCDs with GROUP_M = 4 on the NN dgrad at the deployment M: balanced +2.95%, heavy skew +2.49%, canonical distribution +0.03%; PMC: `MemUnitStalled` 12.4% → 10.7% (−13.7%) while `TCC_REQ`, `TCP_TCC_READ_REQ` and `TCC_HIT` (76%) did not move (gpt-oss-20b down-projection padN dgrad NN, grouped tensorwise fp8, G=32, M=131072, K=N=2944, B[g] 8.67 MB)
- E11 [2026-09, gfx950, FlyDSL 0.2.4, N=2, two interleaved in-process sweeps of `num_xcds` over 18 cells] differences of 1–2% changed sign between the sweeps: QKV_dgrad xcd=1 1.76% faster, then 2.3% slower; FC2_fwd xcd=2 0.96% faster, then 2.9% slower; the record calls the 10%-scale effects confirmed: FC1_dgrad and FC1_wgrad xcd=16 14–16% faster than xcd=1, one 32768×4096×3072 cell with `(4,0,16)` 23–25% slower (Turbo MXFP4 dense GEMM, 6 gpt-oss and 12 Llama training shapes)
- E12 [2026-09, gfx950, FlyDSL 0.2.2, N=?, rocprofv3 PMC of the two band arms, per tile] the arms of E2 (8 XCDs, GROUP_M = 4 against 4 XCDs, GROUP_M = 8): `MemUnitStalled` −1.58% on Down (wall +0.79%) and −2.98% on GateUP (wall −1.91%); `TCC_EA0_RDREQ` per tile +9.23% and −5.02%; `SQ_INSTS_MFMA`, `SQ_LDS_IDX_ACTIVE` and TCP→TCC requests per tile unchanged (gpt-oss-20b grouped per-tensor fp8 GEMM dgrad (NN), B=24)
- E13 [2026-09, gfx950, FlyDSL 0.2.2, N=4, in-process paired A/B in four processes; one PMC comparison] on the forward, 8 XCDs with GROUP_M = 4 against the 4-XCD, GROUP_M = 8 lead: balanced +2.23/+2.27/+2.61/+1.88%, unbalanced +1.74%; `MemUnitStalled` −6.4% with identical L2 hit rates (gpt-oss-20b grouped per-tensor fp8 GEMM forward (NT), Down at B=24)
- E14 [2026-09, gfx950, FlyDSL 0.2.4, N=1, ISA of one build, no timing] the epilogue's two `sched_barrier(0)` fences relaxed to `0x1`: fc2 `vgpr_count` 476 → 512, `vgpr_spill_count` 0 → 30, `private_segment_fixed_size` 0 → 124, 187 extra `v_accvgpr_write_b32` (gpt-oss-20b MoE FC2 dgrad, grouped MXFP4 GEMM with a fused dGLU and dual MXFP4 quantization epilogue, `grouped_gemm_fp4_dglu_impl`)
- E15 [2026-09, gfx950, FlyDSL 0.2.4, N=4, tuning run bench (geomean over 8 cells), four reads, against a baseline that drifted +0.69 points the same day] mask `0x4|0x8|0x80` on the same two fences: spill 0/0, `vgpr_count` 476 unchanged, LDS unchanged, `s_nop` 79 → 53, `v_pk_mul_f32` 1152 → 1113; bench 108.47 / 108.19 / 108.70 / 106.49, "+0.16 to 0.6" over that step's first change (a barrier removal) alone; with both changes the six fc2 cells were all faster, +1.22 to +2.76 (+1.06–1.09% after detrending against the fc1 control) (same kernel)
- E16 [2026-09, gfx950, FlyDSL 0.2.4, N=5, tuning run bench, five reads per arm] four rounds later, on a tree that also had a vector-sum rewrite, the same mask added 55/56/56 instructions to the three fc2 shapes; the arm with it overlapped the baseline, the arm without it did not, and the fences went back to `sched_barrier(0)` (same kernel)
- E17 [2026-10, gfx950, FlyDSL ?, N=?, same-session probe, four arms, fc2 minimum] on a dense MXFP4 GEMM's fused dGELU and dual MXFP4 quantization epilogue (ISA gate passed: vgpr 440, spill 0), mask 0 238.67 µs against `0x8c` 244.15, `0x80` 244.71, `0x48c` 244.13: any relaxation +2.3% (Turbo MXFP4 dense GEMM dgrad with fused gelu_backward)
- E20 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed; spill counts from the ISA of each build, run again on a second GPU] `amdgpu-sched-strategy` on a 448×192 2-stage tile at 256 VGPRs (spills: default 9, iterative-ilp 0, max-ilp 8, iterative-minreg 47), time over iterative-ilp's: default 1.036 / 1.044 at M 6144 / 9397, max-ilp 1.042 and iterative-minreg 2.088 at M 9397; misspelled `iterative_ilp` over default 1.000; iterative-ilp over default 1.005 on 64×128 at M 893 and 1.022 on 144×192 at M 2732; persistent 256×288 at M 16384, default and iterative-ilp over iterative-minreg 1.008 / 1.008 (no difference); step kk+1's fragments read before step kk's MFMAs, time without it over with it: 1.003 at M 893, 1.014 at M 2732, 1.001 with the stage refills held fixed (no difference), VGPRs 90 → 102–104; on the 256-VGPR tiles it spilled 60–128 VGPRs: 3.82× the iterative-ilp build at M 9397 and 1.88× the iterative-minreg build at M 16384; controls 1.000 (bf16 GEMM N 2304 × K 1536 in FlyDSL) check: checks/gemm__schedule_and_locality__03_3_scheduling_hints_and_fences/check_2.py
- E23 [2026-10, gfx950, FlyDSL 0.3.2, N=4, per-kernel CUDA-graph timer with L2 flushed, alternating-order rounds; ratio = base ÷ variant, above 1 = faster; untouched buckets read 0.9837–1.0011] the next stage's DMA slots, against half in each of K-steps 0 and 1, over m=8…112: all in K-step 0 0.9486–0.9998; thirds over K-steps 0–2 0.9760–1.0172 (bf16 GEMM N 18432 × K 1536, tuning run)
- E24 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 2-stage loop, 8 K steps per tile, time over a barrier after the last MFMA group with every refill behind it, at M 2048 / 8192 / 35107 / 104093 / 342073 (96 / 384 / 1656 / 4884 / 16044 tiles): barrier before the last K step's final MFMA groups with the freed stage refilled under them 0.969 / 0.966 / 0.913 / 0.950 / 0.972; the same with the next block's first fragments prefetched across the barrier 0.986 / 0.963 / 0.914 / 0.950 / 0.970; prefetch over no prefetch 1.018 / 0.997 / 1.001 / 1.001 / 0.998 (no difference); control 1.000 (bf16 GEMM N 3072 × K 512 in FlyDSL, 256×256 tile, 8 waves, BK 64) check: checks/gemm__schedule_and_locality__03_3_scheduling_hints_and_fences/check_4.py
- E25 [2026-07, gfx950, FlyDSL ?, N=1, tuning run ruler (geomean of t_mx / t_tw over 14 configurations: forward, dgrad and wgrad of two projections under balanced, moderate or heavy routing), one reading per arm in the session] per-phase lgkm drain of the whole loop: `lgkmcnt(0)` 0.97432, (8) 0.97691, (12) 0.97748, (15) 0.97667 ("no better than 12"), (16) does not assemble; 15 "still bit-exact over 1500 reps" in that step's stress test (gpt-oss tensorwise fp8 grouped GEMM, weight-gradient pass (TN, variable K), `_wholeloop_asm_3buf`)
- E26 [2026-08, gfx950, FlyDSL ?, N=8, tuning run bench, reads per arm as stated] the same kernel family under capacity-collapsed routing: `_WL_ELGK` 15 903.1 µs (8 reads) against 909.3 at 12 (11 reads), kept, and 14 910.2; the kept build bitwise repeatable over 4500 launches (1500 reps × 3 distributions) (gpt-oss-20b down-projection fp8 grouped wgrad, TN, tensorwise)
- E27 [2026-07, gfx950, FlyDSL ?, N=1, the tuning run ruler of E25, one reading per arm in the session; the harness's gain for the step over three re-reads] Turbo's MXFP4 4-wave emit knobs moved to the tensorwise fp8 wgrad whole loop: the lgkm-side partial drain alone 0.97432 → 0.97748 (+0.32%), with the tail-phase and prologue drains → 0.98027 (+0.61%), and the harness logged +0.72% for the step; also reported as "+0.8% gm @12"; one `s_nop` after the barrier 0.98016 against 0.98027, "0.00%", where the MXFP4 kernel lists it at +21T (same kernel as E25)
- E28 [2026-10, gfx950, FlyDSL ?, N=5, tuning run score of the whole chain (GEMM + quantization), five reads against a same-session baseline, null control ±0.12%] `stage_col`'s four `ds_write_b128` moved after `pack_pair`, ahead of the row write-back: score 3291.29 → 3310.01 (+0.57%; reads 3306.1 / 3306.9 / 3310.0 / 3311.7 / 3313.0), fc2_dgrad 230.5 → 228.6 µs, ISA 5315 → 5307 instructions; the next stage's `buffer_load`s in the gap −2.0% (fc2 +10.7 µs), the `ds_write` in the previous MFMA stream −2.6% (fc2 +13.4 µs); the kernel at occupancy 1, vgpr 440 of 472, agpr 256 (Turbo MXFP4 dense GEMM dgrad with a fused gelu_backward and dual MXFP4 quantization epilogue)
- E29 [2026-10, gfx950, FlyDSL ?, N=?, decomposition probe under the scoring ruler's timing discipline] GELU in the epilogue: +70.2% (+105.2 µs on fc1_double over 149.72 µs for the plain GEMM; +201.8 µs on fc1_single); a standalone GELU 88.84 µs (Turbo A6W4 dense forward GEMM with bias and GELU epilogue)
- E30 [2026-10, gfx950, FlyDSL ?, N=?, kernel-trace steady-state minimum, three-arm subtraction; PMC wave-cycle budget] fc1_double: plain GEMM 148.0 µs, + bias 150.0, + GELU 221.5; GELU 73.5 µs in the epilogue (the `Vec[4]` form) against 66.7 µs for the same GELU in the high-occupancy quantization kernel, 1.10×; 96.9% of the added wave-cycles in `SQ_ACTIVE_INST_ANY` (Turbo A6W4 dense forward GEMM)
- E31 [2026-10, gfx950, FlyDSL ?, N=1, ISA of one build per arm] tile (128, 512): its first build missed the AGPR accumulator path (the MFMA-form gate was tied to BM 256) and had 613 `v_accvgpr_*` and 18 scratch spills, also reported as `scratch_load`s in the hot loop; gated on the accumulator footprint it had no spills and still ran 13.9% slower; tile (256, 384), 256 accumulator dwords per lane placed in AGPRs and 128 in arch VGPRs by inline asm: 500/512 registers, no spill (Turbo A6W4 dense forward GEMM, six training shapes)
- E32 [2026-09, gfx950, FlyDSL ?, N=4, in-process palindrome A/B after a 90 s warm-up, minimum of 4 reads, swizzle triple held fixed (ruler as reported)] `(wlv, elgk)` = (10, 9) / (13, 12) / (16, 15) at K = 4096, where the autotune offered (16, 15) only for K ≥ 8192: FC1_fwd +0.00 / +0.02 / −0.01%, QKV_fwd +0.00 / −0.01 / −0.00% (Turbo MXFP4 dense GEMM `gemm_mxfp4_flydsl_kernel`, Llama training shapes)
- E33 [2026-10, gfx950, FlyDSL ?, N=1, tuning run chain bench (GEMM + quantizer), one run per arm, null control −0.92%, quantizer row phase priced by a three-arm subtraction; added instructions counted in the ISA against a same-structure build; outputs byte-identical to the standalone quantizer] FP6 (E2M3) row pack moved into the GEMM epilogue, amax as a depth-5 tree: +5.237 `v_*` per element, `s_waitcnt` +4, vgpr 508, no spill; fc1_double chain 251.9 → 266.4 µs with the quantizer's row phase −32.1 µs, so +46.6 µs in the epilogue (+106.8 µs on fc1_single), against 24.9 µs at the GELU-calibrated price of 4.75 µs per added instruction per element: 1.87× (2.17× on fc1_single) (Turbo A6W4 dense forward GEMM with bias and GELU epilogue)
- E34 [2026-10, gfx950, FlyDSL 0.3.2, N=8–10 readings per arm, per-kernel CUDA-graph timer, arms interleaved in one process against the canonical kernel, median; outputs bitwise equal] with the fold removed (wrong output on purpose), two K groups (XCD x runs the splits of group x % 2) 50.26 µs against 52.08 for one group at m=256 (256×192 tiles, split 8, A 256 × 16384 bf16 = 8 MiB); with the fold on, every split summing a share of the tile after the others arrived and its flags in the XCD-local L2 only when a tile's splits shared an XCD (device scope otherwise): 8 groups (one split per XCD) 72.18 against 57.64 µs at m=256, 66.64 / 66.71 against 57.60 / 57.72 in the previous iteration (bf16 GEMM n6144 k16384)
- E36 [2026-10, gfx950, FlyDSL 0.3.2, N=2–4 alternating rounds per arm, each arm in its own process on one GPU, torch.profiler kernel times with a 512 MB flush; the stage-1 strategy runs shared the node with jobs on other GPUs] stage 2 (64×256×128, atomic) default → strategy: `max-memory-clause` 421.6 / 415.6 / 414.8 → 449.7 / 444.9 / 440.1 µs at n_tokens 16384 and 281.3 / 282.5 / 283.9 → 292.4 / 286.5 / 308.6 at 9397; `max-ilp` 429.6 / 420.5 / 426.0 → 433.6 / 429.5 / 424.9 and 281.4 / 274.0 → 286.6 / 276.1 / 279.9 / 281.0; `iterative-minreg` 275.6 / 278.3 / 267.8 → 279.6 / 282.3 / 274.7 at 9397; stage 1 (64×256×256, 108 VGPR + 132 AGPR by default): `max-ilp` 128 + 152 registers, 532–549 / 824 µs, `iterative-ilp` 128 + 152, 535–557 / 831–832, against 464 / 693 for the default in the same rounds (fused MoE SiTUv2, fp8 activations × MXFP4 weights, 112 of 896 experts local, top-16, model dim 3584, inter 3072)
- E37 [2026-11, gfx950 (MI355X), HIP 7.15, rocprofv3, N=9 rounds, arms rotated in one process, median; A-vs-A ≤ 0.24%] 8 waves in a 2(M)×4(N) grid, waves `w` and `w + 4` on one SIMD, 8 of each wave's 12 `ds_read_b128` of A: the pair sharing `wave_m` against the pair sharing `wave_n` −0.02%, sharing neither −0.06% (a synthetic bf16 LDS→MFMA kernel in HIP)
- E38 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, `HW_REG_XCC_ID` read by every workgroup, no timing, run again on a second GPU] distinct values of `(XCC_ID − workgroup id) mod 8` within one launch: 1 in every launch (50 launches over the null stream and 9 created streams, grids of 4096 and 4099 workgroups); distinct offsets over all launches: 2 at grid 4096 (0 and 6), 1 at grid 4099 (a Triton probe kernel) check: checks/gemm__schedule_and_locality__02_2_tile_order_across_xcds/check_4.py
- E39 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] `C[g] = A[g]ᵀ · B[g]` with A[g] and B[g] token-major, 8 contiguous XCD slices of the launch over the round-robin at equal GROUP_M 1 / 2 / 4 / 8: 8 groups × 1024 tokens, N = K = 2048 (2048 tiles, 8 rounds of 256 CUs) 0.922 / 0.938 / 0.983 (no difference) / 0.986 (the two GPUs disagreed); 8 groups × 4096 tokens 0.984 / 0.949 / 0.995 / 0.984 (no difference but GROUP_M 2); 4 groups × 4096 tokens, N = K = 1536 (576 tiles, 2.25 rounds) 0.846 / 0.867 / 0.870 / 0.824; GROUP_M 4 over 2 in the round-robin 0.926 / 0.935 / 1.001 and clustered 0.971 / 0.980 / 1.005 at the three shapes; best of each order 84.7 against 85.6 µs, 287.7 against 287.7 µs, 106.2 against 120.8 µs (clustered first); control 1.000 (bf16 grouped GEMM in Triton, 128×128 tiles) check: checks/gemm__schedule_and_locality__02_2_tile_order_across_xcds/check_7.py
- E40 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] 8-XCD clustering (`xcd_remap_pid`, then 1D `block_mn`) with GROUP_M 4, time of the round-robin over it at M = N = 8192, K 1024 / 4096 / 16384 / 32768 (band slices 2 / 8 / 32 / 64 MiB): 1.018 (no difference) / 1.076 / 1.177 / 1.113; M = N = 4096, K 8192 (16 MiB, 512 tiles) 1.022; M 16384 × N 2048 × K 4096 (8 MiB, 1024 tiles) 0.962; with GROUP_M 2 at the same six shapes 0.978 / 1.009 / 1.157 / 0.929 / 1.018 / 0.953; 4 XCDs with GROUP_M 8 over 8 XCDs with GROUP_M 4 1.000 / 1.000 / 0.996 / 0.997 / 1.002 / 0.984 (all no difference); clustered GROUP_M 2 over GROUP_M 4 1.010 / 1.031 / 0.941 / 1.136 / 1.003 / 1.010; control 1.001 (bf16 NT GEMM in Triton, 256×128×64 tile) check: checks/gemm__schedule_and_locality__02_2_tile_order_across_xcds/check_1.py
- E41 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] 8-XCD clustering, 2D bands against 1D bands, time of the 1D band over the 2D band at window starts +0 / +16 tiles: 4096×16384×2048 (2048 tiles): 4 × 6 against GROUP_M 4 1.046 / 1.018, against GROUP_M 8 1.011 / 1.009; 4 × 8 0.997 / 0.985 and 0.963 / 0.977; 2 × 16 0.988 / 0.969 and 0.954 / 0.961; 2048×20480×4096 (1280 tiles): 4 × 6 1.005 / 1.004 and 1.025 / 1.024; 4 × 8 0.997 / 0.992 and 1.018 / 1.011; 2 × 16 0.982 / 0.961 and 1.002 / 0.979; 8192×8192×4096 (2048 tiles): 4 × 6 1.021 / 1.017 and 1.021 / 1.010; 4 × 8 0.998 / 0.981 and 0.998 / 0.974; 2 × 16 0.973 / 0.977 and 0.973 / 0.970; time at window start +8 / +16 / +24 over +0: 1D GROUP_M 4 0.983 / 0.970 / 0.983, 1.002 / 1.001 / 1.001, 1.001 / 1.002 / 1.001 and 2D 4 × 8 1.006 / 0.981 / 0.988, 1.024 / 1.007 / 1.013, 1.017 / 1.019 / 1.014 at the three shapes; control 1.000 (bf16 NT GEMM in Triton, 256×128×64 tile, window of 32 workgroups per XCD) check: checks/gemm__schedule_and_locality__02_2_tile_order_across_xcds/check_2.py
- E42 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, outputs against a float64 reference, run again on a second GPU] hint tables of the gfx950 hot loop, time over no hints at M 512 N = K 8192 / M 4096 N = K 8192 / M 512 N = K 2048: on the 128×128×128 tile, the 64×128×128 tile's table 1.022 / 0.932 / 1.070, the 256×128×128 tile's 0.823 / 0.918 / 0.894, its own 0.832 / 0.942 / 0.901; on the 64×256×128 tile, the 32×256×128 tile's 1.036 / 1.038 / 1.042, the 128×256×128 tile's 1.023 / 1.014 (no difference) / 0.880, its own 0.989 (no difference) / 1.037 / 0.926; the larger tile's table over the own 0.990 / 0.974 / 0.992 (128×128×128) and 1.034 / 0.978 / 0.951 (64×256×128); no arm spilled; control 1.000 (aiter's FlyDSL preshuffle fp8 GEMM) check: checks/gemm__schedule_and_locality__03_3_scheduling_hints_and_fences/check_5.py
- E43 [2026-11, gfx950 (MI355X), HIP 7.15, N=10 rounds, cycles per tile from in-kernel `s_memtime`, one wave per SIMD; A-vs-A 0 cycles] 0–1024 `v_fma_f32` per wave added to the epilogue of a `v_mfma_f32_32x32x16_bf16` tile, as a share of their issue cycles: no read in the epilogue 1.01, an extra read prefetched 1.02; ahead of the wait on a read issued before them 0.16 over the first 256 per wave, 1.00 from 512 to 1024 (synthetic HIP epilogue probe)
- E44 [2026-11, gfx950 (MI355X), HIP 7.15, N=10 rounds, cycles per tile from in-kernel `s_memtime`, one wave per SIMD; A-vs-A 0 cycles] the probe of E43, U = price of 8 `v_fma_f32` per element = 2396 cycles: 8 `v_exp_f32` per element 1.76 U; an extra bf16 operand read as 64 two-byte against 8 sixteen-byte loads per lane +0.32–0.47 U; the new stream itself +197 cycles prefetched, +1294 waited on; 64 instead of 8 extra live VGPRs +1.95 U on a full register file, where it spilled, no added cost below it (synthetic HIP epilogue probe)
- E45 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=10 rounds, per-kernel CUDA-graph timer (L2 flushed before each call), arms shuffled per round; outputs bitwise equal] a split-K bf16 partial GEMM (4 waves per workgroup, each loading its own K slice up front, N=256, K=4096), only `rocdl.sched_barrier(0)` after the loads changed: without it 10–11 of the 12–32 loads came before the first MFMA; no-fence / fence time at M=64 and 96 from 0.9850 (24 loads, M=96) to 1.1215 (32 loads)
- E46 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, outputs bit-identical, run again on a second GPU] one tile per workgroup, bid → tile by a table, time over the GROUP_M 2 band order with the hardware round-robin: 8 contiguous XCD slices 1.039 / 1.007 (no difference) / 1.050 / 1.004 (no difference) / 0.955 and a random bijection 1.375 / 1.038 / 1.080 / 1.018 (no difference) / 1.507 at 2048 / 512 / 256 / 128 / 8192 tiles (8192×4096×4096, 8192×1024×4096, 4096×1024×1024, 1024×2048×4096, 32 groups of 2048×2048×2048); control 1.000 (bf16 GEMM in Triton, 128×128×64 tile) check: checks/gemm__schedule_and_locality__00_route_here_when/check_1.py
- E47 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] 8-XCD clustering, 1D band, time of each GROUP_M over GROUP_M 4: M 2732 × N 7168 × K 35840 (616 tiles) 1 / 2 / 3 / 6 / 8 / 9 / 12: 1.045 / 1.012 / 1.001 / 0.998 / 1.015 / 1.020 / 1.026; M 16384 × N 7168 × K 768 (3584 tiles) 0.956 / 0.991 / 0.915 / 0.909 / 1.049 / 0.934 / 0.935; M 16384 × N 8448 × K 7168 (4224 tiles) 1.041 / 1.004 / 0.995 / 1.031 / 1.046 / 1.137 / 1.067, and with a 128×256 tile 1.226 / 0.992 / 0.973 / 0.974 / 1.011 / 1.010 / 1.022; neighbours (2 over 1, 3 over 2, 8 over 6, 9 over 8, 12 over 9) 0.968 / 0.989 / 1.018 / 1.005 / 1.006, 1.036 / 0.923 / 1.155 / 0.890 / 1.001, 0.965 / 0.991 / 1.015 / 1.087 / 0.938 and 0.809 / 0.981 / 1.037 / 1.000 / 1.012 at the four; control 1.000 (bf16 NT GEMM in Triton, 256×128×64 tile unless stated) check: checks/gemm__schedule_and_locality__02_2_tile_order_across_xcds/check_5.py
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, outputs ≥ 40 dB SNR against the baseline, run again on a second GPU] split 4, distributed fold, time over split-major XCD runs at M 128 / 256 / 500 / 893 / 960 (44 / 88 / 132 / 220 / 220 workgroups): tile-major XCD runs 1.003 / 1.000 / 1.017 / 1.051 / 1.044; no remap (round-robin) 1.002 / 1.002 / 1.030 / 1.211 / 1.195; aiter's kernel 0.427 / 0.708 / 1.055 / 1.192 / 1.233; control 1.001 (bf16 GEMM N 2112 × K 7168 in FlyDSL, 192×192 tiles) check: checks/gemm__schedule_and_locality__02_2_tile_order_across_xcds/check_6.py
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed; VGPR, spill and instruction counts from the ISA of each build, run again on a second GPU] epilogue C-pass fence `sched_barrier(0)` against `0x001` and `0x08C`: instruction streams differ, `vgpr_count` 232–252 and `vgpr_spill_count` 0 for all three masks; time of the relaxed mask over `0`: 0x001 1.001 / 1.000 / 0.999 / 1.001 and 0x08C 1.000 / 1.000 / 1.000 / 1.000 at M 2048 / 8192 / 35107 / 104093 (all no difference); control 1.000 (bf16 GEMM N 3072 × K 512 in FlyDSL, 256×256 tile, 8 waves, epilogue bf16 cast, LDS staging and stores) check: checks/gemm__schedule_and_locality__03_3_scheduling_hints_and_fences/check_6.py
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] `sched_barrier(0)`, time without it over with it: after the up-front loads 0.998 / 1.003 / 1.013 / 1.022 / 1.022 at M 16 / 48 / 64 / 96 / 112 (8 / 12 / 12 / 16 / 24 loads per wave; split-K bf16 GEMM N 144 × K 7168); in front of the inline-asm `s_waitcnt` + `s_barrier` 0.995 / 1.018 / 1.024 / 1.030 / 1.021 / 1.041 at M 56 / 64 / 112 / 893 / 2732 / 9397 (bf16 GEMM N 1536 × K 7168); control 1.000 (both FlyDSL) check: checks/gemm__schedule_and_locality__03_3_scheduling_hints_and_fences/check_1.py
- E51 [2026-11, gfx950 (MI355X), HIP 7.15, N=3, the scheduled ISA, no timing, run again on a second GPU] 4 independent `v_mfma_f32_16x16x4_f32` and 4 independent `global_load_dwordx4`, order of loads (L) and MFMAs (M) per `sched_group_barrier` table: none `L L L L M M M M`, `(mfma 1, vmem 1) × 4` `M L M L L M L M`, `(mfma 1, vmem 3) × 4` `M L L L M L M M`, `(mfma 1, vmem 2) × 2` `M L L M L L M M`; no warning for any table (hipcc, AMD clang 23, gfx950) check: checks/gemm__schedule_and_locality__03_3_scheduling_hints_and_fences/check_3.py
- E52 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, outputs byte-identical, run again on a second GPU] step kk+1's LDS fragments read before step kk's MFMAs, time of each step reading its own over it: 1.010 / 1.007 / 1.002 / 0.986 / 1.006 at M 48 / 96 / 112 / 893 / 2732 (tiles 48×32 / 48×64 / 64×64 / 128×128 / 160×128; all no difference); control 1.000 (bf16 GEMM N 7168 × K 768 in FlyDSL) check: checks/gemm__schedule_and_locality__03_3_scheduling_hints_and_fences/check_7.py
- E53 [2026-11, gfx950 (MI355X), HIP 7.15, N=3, in-kernel `s_memtime` cycles of the timed region, median over the launch's waves, arms shuffled every round; `llvm-mc -mcpu=gfx950` for the encodings, run again on a second GPU] `vmcnt(63)` and `lgkmcnt(15)` assemble, `vmcnt(64)` and `lgkmcnt(16)` are rejected ("too large value"), `lgkmcnt(15)` prints as `vmcnt(63) expcnt(7) lgkmcnt(15)`; `s_waitcnt_vscnt`, `s_wait_loadcnt`, `s_wait_storecnt`, `s_wait_dscnt` rejected; S stores then 1 load waited with `vmcnt(0)`, over 1 load then S stores waited with `vmcnt(S)`, at S = 1 / 4 / 16 / 32 / 48: 1.552 / 2.024 / 2.526 / 2.329 / 2.054 at 1 wave per CU, 1.101 (no difference) / 2.165 / 1.818 / 1.444 / 1.203 at 4, 1.025 (no difference) / 1.488 / 1.543 / 1.173 / 1.090 at 8; the same over the S stores' drain alone 1.020 / 1.016 / 1.007 / 1.003 / 1.003 at 1 wave per CU; 16-step load/wait loop with the stores dripped in, over the stores after the loop: 1 store per step 1.361 / 1.125 / 1.118 and 4 per step 1.288 / 0.890 / 1.269 at 1 / 4 / 8 waves per CU; controls 0.992–1.002 (a HIP probe, one wave per workgroup, memory operations in inline asm) check: checks/gemm__schedule_and_locality__04_4_gfx950_has_one_memory_counter_for_load/check_1.py
- E54 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, outputs ≥ 40 dB SNR against the baseline, run again on a second GPU] persistent walk, the previous tile's C stores issued between the next tile's two ring stages: the next tile's entry wait draining them, over the same wait counting them in flight, 0.985 / 0.990 / 0.988 / 0.994 / 0.997 at K 256 (M 16384, 3 tiles per workgroup) / K 256 (M 65536, 12) / K 512 (M 32768, 6) / K 1024 (M 32768, 6) / K 4096 (M 16384, 3) (all no difference); control 1.000 (bf16 GEMM N 3072 in FlyDSL, 256×256 tiles) check: checks/gemm__schedule_and_locality__04_4_gfx950_has_one_memory_counter_for_load/check_2.py
- E55 [2026-11, gfx950 (MI355X), HIP 7.15, N=3, graph timer with the cache flushed, outputs bitwise equal; register, scratch and instruction counts from the ISA of each build, run again on a second GPU] occupancy 1, 256 steps of 8 MFMAs → pack → 8 independent MFMAs → 4 `ds_write_b128` → barrier → 4 `ds_read_b128` → 4 MFMAs, 8 global 16-B loads of a later step; time over the `ds_write` issued right before the wait with the loads after the LDS reads, at 100 / 296 / 477 / 512 + 68 B scratch registers (loads used 1 step later) and 128 / 344 / 512 / 512 + 116 B scratch (2 steps later): `ds_write` as soon as its data is ready 0.987 / 1.014 / 0.938 / 1.390 and 0.982 / 0.992 / 1.067 / 0.961; the 8 loads inserted in the gap 0.699 / 0.737 / 0.860 / 0.728 and 0.874 / 0.871 / 0.904 / 1.213; the `ds_write` in the previous MFMA stream 1.010 / 0.991 / 0.951 / 0.618 and 0.978 / 0.973 / 0.922 / 1.591; instructions within 8 of each other at ≤ 136 registers, 2122–2248 and 2506–2638 at ≥ 466; control 1.000 (a HIP probe loop) check: checks/gemm__schedule_and_locality__05_5_hiding_an_lds_write_when_registers_are/check_1.py
- S1 rocm-sdk-core@7.14.0a20260608:_rocm_sdk_core/share/rocprofiler-sdk/config.yaml:1968 `MemUnitStalled` on gfx950 = 100 · `TCP_TCP_TA_DATA_STALL_CYCLES_max` / `GRBM_GUI_ACTIVE` / `SE_NUM` (:1983); `TCP_TCP_TA_DATA_STALL_CYCLES`: "TCP stalls TA data interface" (:9932–9933)
