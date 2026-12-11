---
title: "Attention — register budget, occupancy steps and MFMA–VALU overlap"
kind: topic
lever: attn_registers_occupancy
ops: [attention, mla]
gens: [gfx950]
dtypes: [bf16]
regimes: [many query rows, few query rows, dQ dK dV, occupancy-1, occupancy-2, causal, gqa]
flydsl: 0.3.2
sources:
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_gfx950.py:427
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:1036
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:1614
  - cases/fp8_paged_mqa_logits.md
  - cases/mla_varlen_many_query_rows.md
---

# Registers, occupancy and MFMA–VALU overlap in an attention kernel

> The O accumulator, Q packs, score tile and softmax state live at once, so the register file sets the occupancy, and
> the occupancy decides which overlap tricks can pay. The register model is in `../gemm/mainloop.md` §7, workgroup-
> quantized occupancy in `../gemm/grid_pricing.md` §4; this card adds the attention rules.

## Route here when
- You want one more wave per SIMD, or a change moved `.amdhsa_next_free_vgpr`, spills or the scratch size.
- You plan dual-wave, ping-pong, warp specialization or "hide exp under the MFMAs".
- Freed registers or AGPR pinning did not pay.

## 1. Read the budget from the ISA
- Waves per SIMD = `min(8, floor(512 / roundup8(align4(arch) + agpr)))`, rounded down to whole workgroups
  (`../gemm/grid_pricing.md` §4). *Occupancy N* here means N co-resident workgroups per CU. A wave addresses at most
  256 arch VGPRs; AGPRs come out of the same pool.
- Read `.amdhsa_next_free_vgpr`, `.amdhsa_accum_offset`, `.vgpr_spill_count` and `.private_segment_fixed_size` from the ISA;
  rocprof's register columns are wrong above 128 arch VGPRs (`../gemm/attribution.md` §9). *(field, E1)* A kernel
  reported as 172 VGPR was 256 + 81 = 337: one wave per SIMD.
- An 8-wave workgroup reaches only 2/4/6/8 waves per SIMD. *(field, E2)* At 3 waves/SIMD the second workgroup does not
  fit, so the third wave slot buys nothing.

In FlyDSL: `../flydsl/attention.md` § registers_occupancy §1.

## 2. Force occupancy with `waves_per_eu` only when the code already nearly fits
- `waves_per_eu` (LLVM `amdgpu-waves-per-eu`) sets the target the register allocator must meet.
- *(field, E3)* 130 → 128 registers with 2 spills: +8.5%. Beyond that the allocator spills: *(field, E4)* 3 → 4
  waves/SIMD, spills 46 → 213, 5.47× slower.
- To climb a step, delete live values. The reverse trade is often cheap: *(field, E6, E4)* 3 → 2 waves/SIMD to clear
  all spills cost 3.2–3.9%.

## 3. Price occupancy in steps
- Price a step before building for it: pad LDS with a dead buffer to force one workgroup per CU. *(field, E2)* −9.9%
  on one forward; *(field, E7)* 0.1–0.2% on a sparse-MLA decode producer, which closed a register-squeeze family
  without writing it.
- At the power cap part of an occupancy gain returns as clock: *(field, E8)* 3 → 4 waves/SIMD, sclk −3.3%, wall only
  0.5% faster. Report sclk with every occupancy arm (`measurement.md`).
- A change that drops a step loses even when it removes traffic (GQA merging: `grid_dispatch.md` §9).
- **Registers saved without crossing a step are worth 0 or less.** *(field, E9)* 14 registers freed: −0.80% at batch 4
  (noise at batch 1); *(field, E10)* 20 → 4 VGPRs of splat constants: −0.9% at 3 waves/SIMD. Example: `../gemm/mainloop.md` §4.
- Exception: while spills or a private segment exist, moving a value out of the loop carry pays without a step.
  *(field, E11)* A 16-dword softmax seed rebuilt by scalar broadcast: private segment 188 → 16 B, +0.40%.

## 4. Before squeezing, find where the peak is
- Print the highest VGPR index referenced per basic block. *(field, E12)* Nine blocks at 142–149 against
  `.vgpr_count` 150: no liveness cut helped. Only a block clearly above the others is worth local work; otherwise
  change the resident set.
- Liveness follows the scheduled order, not the text (*(field, E13)* ending two score tiles' coexistence freed 4).
- The budget is the shape of the live intervals, not a dword count: *(field, E14)* freeing 16 loop-carried dwords did
  not make room for a knob that needed 8.
- MFMAs that consume a value anchor its allocation. *(field, E15)* Deleting 8 row-sum MFMAs: spill 118;
  *(field, E14)* moving 2 of them: spill 4 → 8.

## 5. Spill scale
- Where the spills sit sets the cost, not their count: *(field, E16)* 5 or 10 spills −0.2–0.3%, 35 spills −19% (that
  arm also unrolled 2× with a four-deep K/V ring, §6);
  *(field, E38)* 8 dwords reloaded in the hot loop 8.5%, 36 parked across prologue and epilogue 2.0%.
- Spill 0 is not a goal: *(field, E14)* reaching it by dropping a K prefetch: −1.1%.
- Gate every arm on the ISA spill count before timing.

## 6. Code shapes that spill
- **A loop remainder is a third body instance.** *(field, E17)* 2× unroll of a four-deep K/V ring plus a tail loop:
  spill 2 → 35, −19%;
  removing the tail: 35 → 7. Write the remainder as a predicated second body under a workgroup-uniform condition
  (`j + 1 < end`), both branches producing the accumulators. A branch that passes the accumulators through unchanged
  is harmless; one holding its own body copy is not; *(field, E18)* a conditional barrier inside a branch, with K
  held fully resident, spilled 97.
- **Specialize with sequential branches, not nested ones,** each passing its accumulators through when not taken.
  *(field, E19)* Nested: 476 registers; sequential: 460, spill 0.
- **A runtime branch around a large region keeps loop invariants live across it.** *(field, E20)* A per-wave
  phase-reversal vehicle was 10.6% slower; duplicating the main loop per branch, 27%.

In FlyDSL: `../flydsl/attention.md` § registers_occupancy §6.

## 7. AGPRs are not free space
- *(field, E21)* Forcing `amdgpu-agpr-alloc` to 32/64 to absorb 31 spilled dwords raised spills to 52/77.
- Pinning in AGPRs (tied asm `"=a,0"`) is zero-sum when the budget is spent: another AGPR resident is evicted.
  *(field, E22)* `.agpr_count` 223 → 219, −0.49%. Check that `.agpr_count` rose before trusting a pin.
- Pin only values an MFMA reads directly and that stay fixed for a kv block: *(field, E23)* +0.79% and +0.53%;
  per-head-step groups −3.4% and −2.6%.
- Every VALU use of an AGPR costs a `v_accvgpr_read`: judge pins by the `v_accvgpr_*` count and wall time; untied pins
  delete the operand (`../gemm/correctness.md` §7).

## 8. MFMA–VALU co-execution
*(field, E24)* A `16x16x32` bf16 MFMA leaves an 8-cycle VALU shadow and a `32x32x16` 24, shared by every wave on the
SIMD; an exp uses it twice as fast as a multiply. Read coexec and the stall pool as in `attribution.md` §2–§3.

**Two co-resident workgroups per CU: the overlap is already free.** They fill each other's barrier and drain bubbles;
in-workgroup overlap trades that for a barrier tax. *(field, E25)* 8-wave single workgroup −11%; *(field, E26)*
2-producer/2-consumer split 254 TF at occupancy 2 (spill 80), 291 TF at occupancy 1, against ~1100; *(field, E27)* DMA double-buffer prefetch 31–42% slower. Check
whether the baseline already co-hosts two workgroups per CU first.

**Hiding exp under MFMAs with two co-resident workgroups is worth ~0:** *(field, E28)* forced interleave 0.00%;
*(field, E29)* `sched_group_barrier` MFMA:TRANS ratios +0.26% at most, all inside noise. Only removing instructions moves wall there
(`../gemm/attribution.md` §8).

**At two workgroups per CU every in-workgroup dual-wave form measured lost; at one it can pay, though not in every
kernel.** FlyDSL v0.3.2's gfx950 forward
is the reference: 8 waves in two groups by `wave_id // 4`; group B issues one extra `s_barrier` at entry and group A
one at exit, so the groups run one cluster apart. Each iteration is 8 clusters separated by
`sched_barrier(0); s_barrier; sched_barrier(0)`, alternating memory and compute, the P·V clusters wrapped in
`s_setprio(1)`/`s_setprio(0)`. *(field, E40)* At D = 64, causal, one workgroup per CU, the stagger cut its time 10–11%; *(field, E31)* on
another 8-wave forward at two workgroups per CU it was 6.3% slower; *(field, E37)* a 12-wave MLA decode alone on its CU
(3 waves per SIMD) lost 2.5–15% in all nine spill-free forms.

**At one workgroup per CU a role split can beat the stagger.** *(field, E35)* On a dense fp8 MLA decode, staggered
groups ran at 0.70–0.99×; three QK + softmax waves with five P·V waves a step behind were 9% faster, together with each K read shared by
two head tiles, and moving the
fp8 conversion onto the P·V waves added 4–6.5% *(field, E36)*.

**Count what the shadow already hides before moving VALU into it.** *(field, E32)* 16 more exps in a P·V cluster
whose MFMAs already covered 16 `ds_read_b128` and 2 DMAs cost 2.3%.

**Independent MFMAs placed in a VALU window get hoisted out** (*(field, E33)* −3.0%). Pin the region with
`sched_barrier(0)` after the `s_barrier` that owns the LDS write, outside compile-time-unrolled loops
(`schedule_sync.md`).

**Static shadow accounting is a prefilter only:** discard candidates with it, rank survivors by measurement
(*(field, E34)* every static model misranked arms on some body).

In FlyDSL: `../flydsl/attention.md` § registers_occupancy §8.

## Verify
- Descriptor registers, spills and private segment read from the ISA for every arm.
- The occupancy target is a reachable workgroup multiple, priced with a dead-LDS or `waves_per_eu` probe.
- Co-resident waves and no bare VALU between MFMAs → remove instructions; otherwise → schedule.

## Related
`schedule_sync.md` · `lds.md` · `attribution.md` · `softmax.md` · `gradients.md` · `../gemm/mainloop.md` ·
`../gemm/grid_pricing.md`

## Evidence

"FlyDSL ?": the run did not print its version.

- E1 [2026-07, gfx950, FlyDSL ?, N=1, ISA dump (`num_vgpr`/`num_agpr`) of the isolated kernel against the rocprofv3 kernel CSV] the rocprofv3 kernel CSV reported VGPR_Count 172 for the dQ kernel; the ISA gave `num_vgpr=256` (arch cap) + `num_agpr=81` = 337, one workgroup per CU, no spill (DeepSeek-V4 sparse-MLA backward dQ, topk 128/192)
- E2 [2026-08, gfx950, FlyDSL ?, N=2, tuning run bench (ms of the scored cell), two readings per arm in one session] pure-occupancy probe, LDS padded 34048 → 90112 B to force one workgroup per CU (vgpr 134 / spill 0 / 237 instructions, MFMA and exp counts unchanged): 2.0223 / 2.0401 against 1.8423 / 1.8466 ms, −9.9%; deleting the `rocdl.waves_per_eu` request: vgpr 132 / spill 0, the same one-workgroup-per-CU cliff, rejected at the ISA gate; the deployed kernel runs 8-wave CTAs at vgpr 128, two workgroups per CU (gpt-oss D=64 attention forward, B=4 Hq=64 Hkv=8 S=8192 causal)
- E3 [2026-07, gfx950, FlyDSL 0.2.2, N=?, tuning run score: conv TF/s] the deployed code with only `waves_per_eu` changed: 4 (alloc 128, spill 2) 1213.7 against 3 (alloc 130, spill 0) 1118.6, +8.50% per occupancy step (Primus-Turbo hd64 flash-attention forward, Sq=Skv=16384, B=1, full causal)
- E4 [2026-09, gfx950, FlyDSL ?, N=?, ISA dump and the tuning run's wall-clock timer] `waves_per_eu` 3 → 4: 128 VGPRs, spill 46 → 213, hot loop 244 → 343 instructions, 5.47× slower (an earlier step read 10.198 against 1.885 ms); 3 → 2: 204 VGPRs, spill 0, −3.9% (gpt-oss D=64 attention forward, dualwave, B=4 Hq=64 Hkv=8 S=8192 causal)
- E6 [2026-09, gfx950, FlyDSL ?, N=?, ISA gate and the tuning run's wall-clock timer] `waves_per_eu` 3 → 2: vgpr 196, spill 31 → 0, −3.2% (gpt-oss attention forward, dualwave, d64 cell)
- E7 [2026-09, gfx950, FlyDSL 0.3.2, N=?, same-process probe, cold and warm, both ABBA orders] a dead LDS block raising `group_segment_fixed_size` 44800 → 82048 B (resident CTAs halved, checked in the ISA), instruction stream unchanged: 0.1–0.2% at seq96 (GLM-5.2 sparse-MLA decode producer)
- E8 [2026-07, gfx950, FlyDSL 0.2.2, N=?, tuning run score (conv TF/s) with PMC occupancy, power and sclk] occupancy 2.985 → 3.978 waves/SIMD at 1352 → 1353 W (96.6% of TBP): sclk 1710 → 1654 MHz (−3.3%), wall +0.50% (Primus-Turbo hd64 flash-attention forward, Sq=Skv=16384, B=1)
- E9 [2026-09, gfx950, FlyDSL 0.2.4, N=2, tuning run score against a same-session zero point] `mfma_tie=1` (vgpr 495 → 481, spill 0): b4 1.0010 / 0.9937 against the zero point 1.0054, −0.80%; b1 +0.48%, inside the 0.67–1.41% residual (gpt-oss D=64 attention backward, one workgroup per CU)
- E10 [2026-09, gfx950, FlyDSL ?, N=2, single-process timer (40 s warm-up, 15 s sampling), ABAB, mean, output signature checked] the two splat constants of 16 `v_pk_fma_f32` shared, 20 → 4 VGPRs, bit-identical output: d64 2.10848 / 2.12349 → 2.13452 / 2.13499 ms (−0.9%), d128 0.46203 / 0.46230 → 0.46489 / 0.46513 ms (−0.61%); `vgpr_count` 168 unchanged, spill 22 → 23; the d128 cell runs at 256 VGPRs (gpt-oss attention forward, dualwave)
- E11 [2026-09, gfx950, FlyDSL ?, N=2, same-session ABBA after a 90 s warm-up; A/A control −0.07%; a 25 s warm-up read +1.43%] the 16-dword `-reference` seed taken out of the loop carry and broadcast from a scalar at each use: private segment 188 → 16 B, spill 46 → ~0, hot loop 244 → 242, MFMA and VALU pipe cycles unchanged, `vgpr_count` 168; d64 +0.40% (A 1.897 / 1.890 against B 1.885 / 1.883 ms) (gpt-oss D=64 attention forward, dualwave)
- E12 [2026-07, gfx950, FlyDSL 0.2.2, N=1, ISA dump: highest VGPR index referenced per basic block] nine blocks at 142–149 (entry 142 … LBB0_12 149) against `.vgpr_count` 150; a K split (peak 142 → 132, allocation unchanged), a V split, and an `l_row` carry reduction that freed 3 carried registers and raised the allocation to 154 (Primus-Turbo hd64 flash-attention forward)
- E13 [2026-07, gfx950, FlyDSL 0.2.2, N=?, ISA dump and tuning run score (conv TF/s)] QK MFMAs scheduled after `cast_p`, so the new score tile's 32 registers no longer live beside the carried P's 32 f32: `.vgpr_count` 166 → 162, spill 0, bit-identical output, wall 1116.1 against 1116.3; a hard fence on top: still 162, −0.90% (Primus-Turbo hd64 flash-attention forward)
- E14 [2026-08, gfx950, FlyDSL ?, N=2, tuning run bench (ms), every arm ISA-gated first] `K_HEAD=0`: spill 0, 1.8590 / 1.8553 against 1.8362 ms, −1.1%; `V_HEAD=2`: spill 11; both (16 dwords freed, 8 needed): spill 12, −2.1%; two of the 8 row-sum MFMAs deferred past the QK run: spill 4 → 8, −0.3% (gpt-oss D=64 attention forward, B=4 Hq=64 Hkv=8 S=8192 causal)
- E15 [2026-08, gfx950, FlyDSL ?, N=1, ISA gate] row-sum MFMAs: 4 instead of 8 (one pack's row sum folded on the VALU) spill 93; removed with no replacement spill 118 (dot2 94, f32 VALU 198–217) (same kernel)
- E16 [2026-07, gfx950, FlyDSL ?, N=?, tuning run score (conv TF/s)] `.vgpr_spill_count` against score at vgpr 128 / 4 waves per SIMD: 0 → 1217.9; 5 → 1214.1 (−0.3%); 10 → 1215.3 (−0.2%); 35 → 981 (−19%) (Primus-Turbo hd64 flash-attention forward; unverified)
- E17 [2026-07, gfx950, FlyDSL ?, N=?, tuning run score (conv TF/s) and ISA] K/V ring four deep + 2× unroll with a tail loop: spill 2 → 35, 981 TF (−19%); 2-deep with the same unroll: spill 30; tail loop removed: spill 35 → 7 (`K_HEAD=2`), 10 → 0 (`K_HEAD=1`); remainder as a predicated second body: spill 0, vgpr 128 (same kernel; unverified)
- E18 [2026-07, gfx950, FlyDSL 0.2.2, N=1, ISA gate] K held fully resident plus a conditional `scf.if` barrier: spill 97 dwords (Primus-Turbo hd64 flash-attention forward, 8-wave merged path)
- E19 [2026-08, gfx950, FlyDSL ?, N=1, ISA dump] three-way specialisation of the masked loop: nested ifs 219 AGPR, vgpr 476, above the 464 line that keeps the co-resident dQ reduce kernel resident; three sequential wave-uniform ifs with identity `else`: vgpr 460, spill 0, 468 fewer instructions in the masked loop (gpt-oss D=64 attention backward, B=4 Sq=Skv=8192 Hq=64 Hkv=8, one workgroup per CU)
- E20 [2026-08, gfx950, FlyDSL ?, N=2, tuning run bench (ms), two readings per arm] per-wave phase split: the vehicle with both branches issuing the same code 2.0361 / 2.0414 ms, −10.6% (phase inversion itself −1.5%); `scf.if` inside a cluster spill 4 → 103; only the main loop duplicated per branch: spill 63, 8 `scratch_load_dwordx4` in the hot loop, −27% (gpt-oss D=64 attention forward)
- E21 [2026-09, gfx950, FlyDSL ?, N=1, ISA gate] `amdgpu-agpr-alloc` forced to `32,32` / `64,64`: spill 31 → 52 / 77, the second with 26 more `v_accvgpr` instructions (VALU pipe 1400) (gpt-oss D=64 attention forward, dualwave)
- E22 [2026-09, gfx950, FlyDSL 0.2.4, N=?, tuning run score with the guard used as zero control] the 32-dword V pack pinned with a tied asm: `agpr` 223 → 219, GEMM3's B operand pushed out of AGPRs (B=a MFMAs 112 → 256), shuttle up, −0.49% after the zero-point correction (gpt-oss D=64 attention backward)
- E23 [2026-08, gfx950, FlyDSL ?, N=?, ?] tied `"=a,0"` pins: the two kv-block-invariant MFMA operands +0.79% and +0.53%; the two per-head-step ones (P's pack, dO's ring) −3.4% and −2.6%, each 12 dwords fatter (gpt-oss D=64 attention backward with fp8 operands in HBM)
- E24 [2026-10, gfx950, hipcc inline asm (no FlyDSL kernel), N=7, s_memtime slope method, median of 7 launches] with k VALU after each MFMA, cycles = max(pipe, X + 8·k_exp + 4·k_mul), leaving an 8-cycle shadow per `v_mfma_f32_16x16x32_bf16` (one exp or two mul) and 24 per `v_mfma_f32_32x32x16_bf16`; a wave streaming exps on the SIMD of an MFMA wave lost ~7.5 cycles per MFMA (microbenchmark)
- E25 [2026-07, gfx950, FlyDSL ?, N=?, tuning run score (conv TF/s), same session] 8-wave single workgroup (BLOCK_KV=256): 994.8 (MfmaUtil 53 → 40, −11%, reproducing an earlier step); with a phase stagger 1029.8, with NaN output (a WAR race on the shared Q/dO tile); 4-wave baseline 1116.7 (dK/dV backward kernel, hw exp)
- E26 [2026-07, gfx950, FlyDSL ?, N=?, ?] 2-producer/2-consumer role split: barrier-serial ~396 TF; software-pipelined at occupancy 2 spill 80, 254 TF; at occupancy 1 vgpr 291, spill 0, 291 TF, against a baseline of ~1100 (dK/dV backward kernel, hw exp; unverified)
- E27 [2026-07, gfx950, FlyDSL ?, N=?, ?] DMA double-buffer prefetch: +31–42% time (dK/dV backward kernel, hw exp; unverified)
- E28 [2026-07, gfx950, FlyDSL ?, N=?, tuning run score (conv TF/s)] pack/dS VALU forced between the MFMAs with `sched_barrier(0)`, interleave checked in the ISA (56 runs of exactly 4): wall 0.00% (Primus-Turbo hd64 flash-attention backward, dK/dV, Hq=64 Hkv=8 D=64 Sq=Skv=8192 B=2 causal)
- E29 [2026-07, gfx950, FlyDSL ?, N=?, tuning run score (conv TF/s)] `sched_group_barrier` MFMA:TRANS 1:2 / 2:4 / 4:8, policy confirmed in the ISA (`s_nop` cycles 222 → 85): 816.6 / 814.8 / 814.9 against the 814.5 base, +0.26 / +0.04 / +0.05%, all neutral (that step's summary gives +0.26 / −0.04 / −0.07%) (same kernel)
- E31 [2026-08, gfx950, FlyDSL ?, N=2, tuning run bench (ms), palindromic, one process per arm] `stagger=True` 1.9565 / 1.9657 ms, −6.3% (gpt-oss D=64 attention forward, vgpr 128, 8-wave CTA)
- E32 [2026-07, gfx950, FlyDSL 0.2.2, N=?, tuning run score (conv TF/s)] exps moved into the P·V cluster (registers unchanged) 1187.4, −2.3%; the P·V cluster's exps moved to the QK cluster head 1211.5, −0.27%; the P·V cluster's 8 MFMAs already cover 16 `ds_read_b128` and 2 DMA issues; a variant that moved the whole softmax into that cluster wove perfectly in the ISA and read −0.33% (Primus-Turbo hd64 flash-attention forward)
- E33 [2026-08, gfx950, FlyDSL ?, N=?, rocprofv3 PMC and wall, MFMA count unchanged] GEMM3 split into one pass per q-half: aimed at the softmax window coexec 19.24% → 15.93%, wall −3.0%; aimed away 16.08%, −2.2% (gpt-oss D=64 attention backward with fp8 operands in HBM, dK/dV)
- E34 [2026-09, gfx950, FlyDSL ?, N=?, tuning run score] coverage distance 17.8 → 23.4 with VGPR and spill unchanged read d128 −0.65% (gpt-oss attention forward, dualwave); on a D=64 attention backward, a schedule that lengthened MFMA runs 1.56 → 1.83 and cut `s_nop` 499 → 415 cycles per trip and 54 instructions read +0.80% slower (unverified)
- E35 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per build, CUDA-graph probe on random inputs, ratio to the kept kernel, outputs bit-identical] six-wave kernel split into two phase-staggered groups of three waves, three LDS tiles, two barriers per step: five timed builds (two groupings, tile-offset arithmetic, read look-ahead 2 and 3) at 0.700–0.989× on batch 8 / 32 / 112, worst 0.700× at batch 112, best 0.961 / 0.989 / 0.968× (dense fp8 MLA decode, 96 heads, query length 1, page size 1, one workgroup per CU)
- E36 [2026-10, gfx950, FlyDSL 0.3.2, N=?, per-kernel CUDA-graph timer, paired timing the step was kept on (one-sided 95% bounds); the conversion move also by CUDA-graph probe] 8-wave role split (3 QK + softmax waves of two head tiles each sharing every K read, 5 P·V waves a step behind, 227 VGPRs, 0 spills) against the 6-wave kernel: +9.05% kept, +8.99% re-read (+8.96 … +9.03%), 11 of 11 workloads faster; fp8 conversion and gather moved from the QK waves to the P·V waves: probe 1.043 / 1.065 / 1.054× at batch 8 / 40 / 112, kept together with softmax VALU trims at +13.2% (same decode)
- E37 [2026-10, gfx950, FlyDSL 0.3.2, N=? (CUDA-event, then CUDA-graph replay of 20 calls per round, median of interleaved per-round ratios; a self-against-self null read 1.000 / 0.994 / 1.003), outputs bitwise identical] two 6-wave halves of a 12-wave workgroup half a step apart on a double- or triple-buffered KV tile, against the single-phase kernel: five forms in one step 1.032–1.147 (b8 / b112: 1.073 / 1.114, 1.092 / 1.086, without `s_setprio` 1.086 / 1.084, halves interleaved per SIMD 1.147 / 1.130, triple buffer 1.032 / 1.051), four in a later step 1.025–1.070 (with and without `s_setprio`, with a carried gather); a spilling first form 3.2–3.7×; an `s_getreg HW_ID` probe placed the 12 waves 3 per SIMD (dense MLA decode, 96 heads, one query, fp8 KV, one workgroup per CU, 256 CTAs; MI355X)
- E38 [2026-11, gfx950 (MI355X), HIP 7.15 (no FlyDSL kernel), N=11 rounds, median ratio to the spill-free control; A/A −0.11%] spills simulated with `scratch_store_dword`/`scratch_load_dword` around a pure `v_mfma_f32_16x16x32_bf16` loop at ≤ 128 VGPRs and 4 waves/SIMD: 8 dwords reloaded in the hot loop +8.5%; 36 dwords across prologue and epilogue +2.0% (microbenchmark)
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=9 rounds, A/A within 0.08%] FlyDSL v0.3.2's gfx950 dual-wave forward in its default build (168 VGPRs, no spills, one workgroup per CU), stagger on over off, time 0.900 at B=4, S=4096, 0.890 at B=1, S=16384, 9 of 9 rounds below 1 (bf16 attention forward, D=64, Hq=64, Hkv=8, causal)
