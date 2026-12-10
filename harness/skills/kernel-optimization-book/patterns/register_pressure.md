---
title: "Register pressure: VGPR / AGPR spills, or occupancy below the plan"
kind: pattern
signals: ["vgpr_spill_count > 0", "scratch_ loads and stores in the hot loop", "v_accvgpr_read / v_accvgpr_write in the hot loop",
  ".vgpr_count (the arch + AGPR total) above a reachable occupancy tier", ".private_segment_fixed_size > 0", "one wave per SIMD"]
ops: [gemm, grouped_gemm, fused_moe, attention]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (register-count reading and register cap, run again on a second GPU); the rest read from source and the linked pages"
sources:
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
---

# Register pressure: spills, or occupancy below the plan

## Symptom

- The dumped ISA shows `vgpr_spill_count` above 0, or `scratch_` and `v_accvgpr_read/write` in the hot loop (S1, S2).
  Read `.agpr_count`, `.vgpr_count`, `.amdhsa_next_free_vgpr` and the scratch size after every register change (S3).
- The total lands above the tier the plan needs. Arch VGPRs and AGPRs share one 512-entry file per SIMD, granule 8;
  arch registers round up to 4 before the AGPRs are added (S4, S5).
- Hand-written partial `vmcnt` waits stop meaning what they count: scratch traffic shares `vmcnt` with the DMA (S6).

## Likely causes

1. **Accumulators past the AGPR file:** a wide tile can need more than 256 accumulator dwords per lane (S7).
2. **A fully unrolled short K loop** without VGPR headroom (S8; `gemm/mainloop.md` §7).
3. **A prefetch** that pushes the kernel over a register tier (S9).
4. **The scheduler lengthening live ranges:** a relaxed fence lets VALU hoist across it (S10); reading the next K
   step's fragments early spilled on tiles already at 256 VGPRs (S11).
5. **Work interleaved into MFMA shadows:** the register allocator is the constraint (S12).
6. **A dropped attribute:** a bare `"passthrough"` key is dropped silently, so an inline-asm AGPR accumulator gets the
   default allocation (S13, S30).

## Rule out first

- **The wrong reading.** rocprofv3 1.3.5's trace split is wrong above 128 arch VGPRs: 128 move from `VGPR_Count` to
  `Accum_VGPR_Count` (200 arch + 0 AGPRs reads 72 + 128); the sum was right at every allocation tested
  (64 to 264 registers) *(field, E2)*. Take the split from
  the ISA (`.num_vgpr` / `.num_agpr`, or `.amdhsa_accum_offset` and `.amdhsa_next_free_vgpr`), not the metadata's
  `.vgpr_count` (`../gemm/attribution.md` §9). On another rocprofv3 version, check once against a probe of known
  allocation. Identical counts across variants may be one cached binary, or two kernels with the same allocation:
  diff the ISA (S15).
- **An unreachable tier.** `; Occupancy:` ignores workgroup quantization (S16): an 8-wave workgroup reaches only
  2/4/6/8 waves per SIMD (S17). At unchanged occupancy, freed registers buy nothing on their own (S18).
  `analysis/budget.py --isa <NN_final_isa.s> --waves W` lists each reachable tier's ceiling; `analysis/isa_diff.py`
  shows which spills and instructions two builds differ by.
- **Static code size** is nearly free; a spill slot is not, and removing code can create one (S19).

## Candidate techniques

- Place accumulators yourself, part AGPR and part VGPR — `gemm/schedule_and_locality.md` §7 — for cause 1; check the
  `v_accvgpr_*` and `scratch_` counts in the hot loop (S1).
- AGPR or VGPR accumulators — `gemm/mainloop.md` §4 — judged by shuttle traffic and wall time, not register totals (S20).
- `amdgpu-agpr-alloc` under `"llvm.passthrough"`, `waves_per_eu` raced with AGPR budgets — `gemm/mainloop.md` §4, §7,
  `flydsl/gemm.md` § mainloop §4 — then read the counts back from the ISA (S21, S22, S3).
- Aim a register cut at a reachable tier — `gemm/grid_pricing.md` §4 — before chasing it (S23).
- Keep fences pinning the arithmetic (S10) and race LLVM's scheduling strategy per tile (S24) —
  `gemm/schedule_and_locality.md` §3 — gate any mask change on `vgpr_spill_count` before timing (S25).
- With small VGPR headroom, move a `ds_write` earlier rather than insert work in front of its wait —
  `gemm/schedule_and_locality.md` §5; on the one kernel measured the move gained and both insertions lost (S26).
- Async copy for A — `../flydsl/guides.md` § gemm-optimization (FlyDSL's §11): A goes global → LDS by DMA and saves
  arch VGPRs (S28).
- Not a register cap to make room — `../flydsl/language/limits.md`. `maxnreg` does not cap (S29). `amdgpu-num-vgpr`
  under `"llvm.passthrough"` caps arch + AGPR at twice its value on gfx950 (95 → 189 registers) on a plain-MFMA
  kernel, and is ignored on a kernel that issues its DMA by inline asm. On a bf16 128×128-tile GEMM at 192 registers
  every cap spilled and none was faster: 4-5 spills cost 1.14-1.15× at M 3072 (192 workgroups on 256 CUs) and nothing
  at M 8192; 124 spills cost 2.07× and 1.61× (M 3072, 8192) *(field, E3)*. If you try one, read `.amdhsa_next_free_vgpr` and
  `vgpr_spill_count` from the final ISA first, then time it at your M.
- Other kernel families: attention's occupancy steps, spill scale and AGPRs — `attention/registers_occupancy.md` §3,
  §5–7; grouped GEMM's register wall and waves per SIMD — `moe/grouped_tile_pricing.md` §1–2.

## Unverified records

Recorded once, no test case; measure before acting.

- Shared base VGPRs for a fragment's transpose reads (`gemm/datapath.md` §9) are said in that code's comment to avoid
  an address-register spill; near the register limit, compare `vgpr_spill_count` with and without them (S27).

## Evidence

- E2 [2026-11, gfx950 (MI355X), HIP (hipcc), rocprofv3 1.3.5, N=3, register counts of the kernel trace against the final ISA, identical in every run, run again on a second GPU] `VGPR_Count` + `Accum_VGPR_Count` for arch + AGPR allocations pinned by inline-asm register clobbers: 64 + 0 → 64 + 0, 128 + 0 → 128 + 0, 64 + 64 → 64 + 64, 128 + 128 → 128 + 128 (exact); 200 + 0 → 72 + 128, 256 + 0 → 128 + 128, 200 + 64 → 72 + 192 (sum exact, split off by 128); two kernels of different code (x + 1, x × 2) with the same 200 + 0 allocation: different ISA, identical trace counts; metadata `.vgpr_count` 128 for 64 + 64 and 264 for 200 + 64, read from the same ISA (single-wave HIP probe kernels, 8 probes, 7 allocations) check: checks/patterns__register_pressure__02_rule_out_first/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; registers and spills from the final ISA] `amdgpu-num-vgpr` under `llvm.passthrough`, uncapped over capped time: N 1024, K 4096, 192 registers uncapped: M 3072 cap 95 (189 registers, 4 spills) 0.876, 94 (188, 5) 0.872, 84 (168, 24) 0.859, 64 (128, 124) 0.484; M 8192 cap 95 0.990 and 94 0.985 (no difference), 84 0.966, 64 0.622; times at M 3072 122.8 µs uncapped, 140.1 µs cap 95; at M 8192 237.1 µs uncapped, 245.5 µs cap 84; control (uncapped twice) 1.000 at both M (bf16 GEMM, 128×128 tile, 4 waves, plain MFMA); 4096³ cap 32: 169 registers (100 arch) before and after, 0 spills, 1.000, control 1.000; that kernel's ISA: accum offset 100, next free VGPR 169, no `v_accvgpr` instruction (bf16 GEMM, 8 waves, DMA by inline asm); every arm's output bit-identical to the uncapped one check: checks/patterns__register_pressure__03_candidate_techniques/check_1.py
- S1 gemm/schedule_and_locality.md:222 count v_accvgpr_* and scratch_ in the hot loop
- S2 gemm/schedule_and_locality.md:151 vgpr_spill_count
- S3 gemm/mainloop.md:319 read the counts back after changes
- S4 gemm/mainloop.md:287 shared 512-entry file, granule 8
- S5 gemm/mainloop.md:288 arch rounded up to 4
- S6 gemm/correctness.md:114 spills void partial vmcnt waits
- S7 gemm/schedule_and_locality.md:219 >256 accumulator dwords per lane
- S8 gemm/mainloop.md:280 unrolling a short K loop needs headroom
- S9 gemm/datapath.md:187 prefetch over a tier
- S10 gemm/schedule_and_locality.md:135 relaxed fence hoisted VALU
- S11 gemm/schedule_and_locality.md:165 early fragment reads spilled at 256 VGPRs
- S12 gemm/attribution.md:221 allocator limits interleaving
- S13 flydsl/gemm.md:102 bare "passthrough" dropped silently
- S15 ../flydsl/debug-flydsl-kernel.md:50 identical counts: cached binary or same allocation
- S16 gemm/grid_pricing.md:234 ; Occupancy: ignores quantization
- S17 gemm/grid_pricing.md:225 8-wave workgroup tiers
- S18 gemm/mainloop.md:235 freed registers alone gain nothing
- S19 gemm/attribution.md:228 code size free, spill slot not
- S20 gemm/mainloop.md:231 judge accumulators by shuttles and time
- S21 flydsl/gemm.md:160 attributes under llvm.passthrough
- S22 gemm/mainloop.md:276 waves_per_eu=2 with AGPR budgets
- S23 gemm/grid_pricing.md:226 cut to a reachable tier
- S24 gemm/schedule_and_locality.md:148 amdgpu-sched-strategy per tile
- S25 gemm/schedule_and_locality.md:144 gate masks on vgpr_spill_count
- S26 gemm/schedule_and_locality.md:261 insertions lengthen live ranges
- S27 gemm/datapath.md:289 shared transpose-read bases
- S28 ROCm/FlyDSL@dd8373349:.claude/skills/gemm-optimization/SKILL.md:623 async copy saves arch VGPRs
- S29 ../flydsl/language/limits.md:102 maxnreg does nothing; num-vgpr spills
- S30 gemm/mainloop.md:240 too few AGPRs for an inline-asm accumulator
