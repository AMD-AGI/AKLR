---
title: "Register pressure: VGPR / AGPR spills, or occupancy below the plan"
kind: pattern
signals: ["vgpr_spill_count > 0", "scratch_ loads and stores in the hot loop", "v_accvgpr_read / v_accvgpr_write in the hot loop",
  ".vgpr_count (the arch + AGPR total) above a reachable occupancy tier", ".private_segment_fixed_size > 0", "one wave per SIMD"]
ops: [gemm, grouped_gemm, fused_moe, attention]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (the register-count reading and the register cap: rocprofv3 1.3.5 trace counts against the ISA, and kernel time in a CUDA graph with the cache flushed, every check an evidence line names run again on a second GPU); the rest is read from source and the linked pages, and the Unverified records are field records"
---

# Register pressure: spills, or occupancy below the plan

## Symptom

- The dumped ISA shows `vgpr_spill_count` above 0, or `scratch_` and `v_accvgpr_read/write` in the hot loop (S1, S2).
  Read `.agpr_count`, `.vgpr_count`, `.amdhsa_next_free_vgpr` and the scratch size after every register change (S3).
- The total lands above the tier the plan needs. Arch VGPRs and AGPRs share one 512-entry file per SIMD, allocated
  in granules of 8; arch registers round up to 4 before the AGPRs are added (S4, S5).
- Hand-written partial `vmcnt` waits stop meaning what they count: scratch traffic shares `vmcnt` with the DMA (S6).

## Likely causes

1. **Accumulators past the AGPR file.** A wide tile can need more than 256 accumulator dwords per lane (S7).
2. **A fully unrolled short K loop** without VGPR headroom (S8; `gemm/mainloop.md` §7).
3. **A prefetch** that pushes the kernel over a register tier (S9).
4. **The scheduler lengthening live ranges.** A relaxed fence lets VALU intermediates hoist across it (S10); reading
   the next K step's fragments early spilled on tiles already at 256 VGPRs (S11).
5. **Work interleaved into MFMA shadows:** the register allocator is the constraint (S12).
6. **A dropped attribute.** A bare `"passthrough"` key is dropped silently, so an inline-asm AGPR accumulator gets the
   default allocation (S13, S30).

## Rule out first

- **The wrong reading.** On rocprofv3 1.3.5 the kernel trace's register split is wrong once a kernel uses more than
  128 arch VGPRs: 128 of them move from `VGPR_Count` into `Accum_VGPR_Count` (200 arch + 0 AGPRs reads 72 + 128,
  256 + 0 reads 128 + 128, 200 + 64 reads 72 + 192). At 64 and 128 arch VGPRs, with 0, 64 or 128 AGPRs, both columns
  were exact, and at every allocation tested (64 to 264 registers) the two columns added up to the ISA's arch + AGPR
  total: trust the sum, not the split *(field, E2)*. Take the split from the ISA (`.num_vgpr` / `.num_agpr`, or
  `.amdhsa_accum_offset` and `.amdhsa_next_free_vgpr`); the code-object metadata's `.vgpr_count` is the arch + AGPR
  total too (64 + 64 reads 128, 200 + 64 reads 264). On another rocprofv3 version, check the split once against a
  probe kernel of known allocation. Identical counts across variants can mean one cached binary, but two kernels
  with different code and the same allocation read identically as well: diff the dumped ISA before blaming the
  cache *(field, E2)* (S15).
- **An unreachable tier.** `; Occupancy:` ignores workgroup quantization (S16): an 8-wave workgroup reaches only
  2/4/6/8 waves per SIMD (S17). At unchanged occupancy, freed registers buy nothing on their own (S18).
  `analysis/budget.py --isa <NN_final_isa.s> --waves W` reads the registers and LDS from the dump and lists the ceiling
  of each reachable tier; `analysis/isa_diff.py` shows which spills and instructions two builds differ by.
- **Static code size** is nearly free; a spill slot is not, and removing code can create one (S19).

## Candidate techniques

- Place accumulators yourself, part AGPR and part VGPR — `gemm/schedule_and_locality.md` §7 — for cause
  1; check the `v_accvgpr_*` and `scratch_` counts in the hot loop (S1).
- AGPR or VGPR accumulators — `gemm/mainloop.md` §4 — judged by shuttle traffic and wall time, not
  register totals (S20).
- `amdgpu-agpr-alloc` under `"llvm.passthrough"`, `waves_per_eu` raced with AGPR budgets — `gemm/mainloop.md`
  §4, §7, `flydsl/gemm.md` § mainloop §4 — then read the counts back from the ISA (S21, S22, S3).
- Aim a register cut at a reachable tier — `gemm/grid_pricing.md` §4 — before chasing it (S23).
- Keep fences pinning the arithmetic (S10) and race LLVM's scheduling strategy per tile (S24) —
  `gemm/schedule_and_locality.md` §3 — gate any mask change on `vgpr_spill_count` before timing (S25).
- Move a `ds_write` earlier rather than insert work in front of its wait — `gemm/schedule_and_locality.md` §5 — when
  VGPR headroom is small: on the one kernel measured (occupancy 1) the move gained and both insertions lost; race
  both elsewhere (S26).
- Async copy for A — `../flydsl/guides.md` § gemm-optimization (FlyDSL's §11) — A goes global → LDS by DMA and saves arch VGPRs (S28).
- Not a register cap to make room — `../flydsl/language/limits.md`. `maxnreg` does not cap registers (S29). The
  `amdgpu-num-vgpr` attribute under `"llvm.passthrough"` caps the arch + AGPR total at twice its value on gfx950
  (64 → 128, 84 → 168, 94 → 188, 95 → 189 registers) on a plain-MFMA kernel, and is ignored on a kernel that issues
  its DMA by inline asm (32 left 169 registers and the time unchanged, ratio 1.000, bf16 4096³ GEMM, 8 waves). On the
  bf16 128×128-tile 4-wave GEMM at 192 registers every cap spilled, from a 3-register cut on, and none was faster.
  At N 1024, K 4096 the cost of the same spills depends on M: with 192 workgroups on 256 CUs (M 3072) a cut to 189
  or 188 registers (4-5 spills) made the kernel 1.14-1.15× slower (140.1 against 122.8 µs) and a cut to 168
  (24 spills) 1.16×; with 512 workgroups (M 8192) the 4-5 spills made no difference, and the 24 made a small one:
  uncapped is 3.4% faster (245.5 against 237.1 µs), a gain this small can differ by GPU and is to be timed at the
  reader's own shape. A cut to 128 registers (124 spills) was 2.07× slower at M 3072 and 1.61× at M 8192
  *(field, E3)*. If you try a cap anyway, read `.amdhsa_next_free_vgpr` and `vgpr_spill_count` from the final ISA
  first (the attribute may do nothing), then time it at your M. That inline-asm kernel's ISA also reserves 69 AGPRs
  (accum offset 100, next free VGPR 169), though it has no `v_accvgpr` instruction and its MFMAs accumulate in arch
  VGPRs *(field, E3)*.
- Other kernel families: attention's occupancy steps, spill scale, code shapes that spill and AGPRs —
  `attention/registers_occupancy.md` §3, §5–7; grouped GEMM's register wall and waves per SIMD per layout —
  `moe/grouped_tile_pricing.md` §1–2.

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- An earlier rocprofv3 than 1.3.5 read `Accum_VGPR_Count` 0 for a 256-VGPR GEMM (S14).
- On two 4096³ GEMMs not in this book, a bf16 occupancy example kernel at 130 VGPRs and FlyDSL's f16 preshuffle GEMM
  example at 144, an `amdgpu-num-vgpr` cap spilled in 7 of 9 bound cases, 1.54–10.89× slower (144 → 140: 26 spills,
  1.61×), and the cuts from 130 to 128 that did not spill ran no faster (1.00× and 0.99×) *(field, E1)*.
- Shared base VGPRs for a fragment's transpose reads (Primus-Turbo's four reads of one fragment use two bases,
  `gemm/datapath.md` §9) save address registers; that this avoids an address-register spill is that code's comment,
  not a measurement: on a kernel near its register limit, compare `vgpr_spill_count` in the final ISA with and
  without the shared bases (S27).

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=9 rounds, hipEvent median, ratio to the family's base; registers and spills from the final ISA] `amdgpu-num-vgpr` on two 4096³ GEMMs, a bf16 occupancy example kernel (130 VGPRs) and FlyDSL's f16 preshuffle GEMM example (144): bound in 9 cases; 7 spilled, 1.54–10.89× slower, from 144 → 140 (26 spills, 1.61×); 130 → 128 (cap 128, and 64 with `amdgpu-agpr-alloc` 0) no spill, 1.00× and 0.99×
- E2 [2026-11, gfx950 (MI355X), HIP (hipcc), rocprofv3 1.3.5, N=3, register counts of the kernel trace against the final ISA, identical in every run, run again on a second GPU] `VGPR_Count` + `Accum_VGPR_Count` for arch + AGPR allocations pinned by inline-asm register clobbers: 64 + 0 → 64 + 0, 128 + 0 → 128 + 0, 64 + 64 → 64 + 64, 128 + 128 → 128 + 128 (exact); 200 + 0 → 72 + 128, 256 + 0 → 128 + 128, 200 + 64 → 72 + 192 (sum exact, split off by 128); two kernels of different code (x + 1, x × 2) with the same 200 + 0 allocation: different ISA, identical trace counts; metadata `.vgpr_count` 128 for 64 + 64 and 264 for 200 + 64, read from the same ISA (single-wave HIP probe kernels, 8 probes, 7 allocations) check: checks/patterns__register_pressure__02_rule_out_first/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; registers and spills from the final ISA] `amdgpu-num-vgpr` under `llvm.passthrough`, uncapped over capped time: N 1024, K 4096, 192 registers uncapped: M 3072 cap 95 (189 registers, 4 spills) 0.876, 94 (188, 5) 0.872, 84 (168, 24) 0.859, 64 (128, 124) 0.484; M 8192 cap 95 0.990 and 94 0.985 (no difference), 84 0.966, 64 0.622; times at M 3072 122.8 µs uncapped, 140.1 µs cap 95; at M 8192 237.1 µs uncapped, 245.5 µs cap 84; control (uncapped twice) 1.000 at both M (bf16 GEMM, 128×128 tile, 4 waves, plain MFMA); 4096³ cap 32: 169 registers (100 arch) before and after, 0 spills, 1.000, control 1.000; that kernel's ISA: accum offset 100, next free VGPR 169, no `v_accvgpr` instruction (bf16 GEMM, 8 waves, DMA by inline asm); every arm's output bit-identical to the uncapped one check: checks/patterns__register_pressure__03_candidate_techniques/check_1.py
- S1 gemm/schedule_and_locality.md:274 count `v_accvgpr_read/write` and `scratch_` in the hot loop
- S2 gemm/schedule_and_locality.md:166 the ISA's `vgpr_spill_count`
- S3 gemm/mainloop.md:355 check .agpr_count, .vgpr_count, .amdhsa_next_free_vgpr, scratch after changes
- S4 gemm/mainloop.md:317 one 512-entry file per SIMD shared by arch VGPRs and AGPRs, granule 8
- S5 gemm/mainloop.md:319 arch registers rounded up to 4 before the AGPRs are added
- S6 gemm/correctness.md:113 spill ≠ 0 voids every hand-written partial vmcnt; scratch shares vmcnt
- S7 gemm/schedule_and_locality.md:270 a wide tile can need more than 256 accumulator dwords per lane
- S8 gemm/mainloop.md:305 fully unrolling a short K loop needs VGPR headroom; headroom alone does not make it pay
- S9 gemm/datapath.md:258 a prefetch that pushes the kernel over a register tier
- S10 gemm/schedule_and_locality.md:150 in one epilogue the arithmetic had to stay pinned; a relaxed fence hoisted VALU
- S11 gemm/schedule_and_locality.md:198 early fragment reads lost on tiles already at 256 VGPRs (spilled)
- S12 gemm/attribution.md:180 the register allocator is the constraint on interleaving
- S13 flydsl/gemm.md:158 a bare "passthrough" key is silently dropped, with no error
- S14 gemm/attribution.md:198 rocprof VGPR_Count wrong above 128 arch VGPRs; Accum_VGPR_Count differs by version; read registers from the ISA
- S15 ../flydsl/debug-flydsl-kernel.md:84 identical register counts across variants may be one cached binary; real variants can share them too
- S16 gemm/grid_pricing.md:262 the `; Occupancy:` comment does not apply workgroup quantization
- S17 gemm/grid_pricing.md:251 8-wave workgroup: only 2/4/6/8 waves per SIMD reachable
- S18 gemm/mainloop.md:247 at unchanged occupancy freed registers are not a gain by themselves; one attention kernel
- S19 gemm/attribution.md:212 static ISA size nearly free; a spill slot is not; removing code can spill
- S20 gemm/mainloop.md:240 judge AGPR vs VGPR accumulators by shuttle traffic and wall time
- S21 flydsl/gemm.md:158 put kernel attributes under "llvm.passthrough"
- S22 gemm/mainloop.md:297 8-wave candidates race waves_per_eu=2 with different AGPR budgets
- S23 gemm/grid_pricing.md:252 align a register-reduction target to a reachable tier
- S24 gemm/schedule_and_locality.md:171 race LLVM's scheduler per tile (amdgpu-sched-strategy)
- S25 gemm/schedule_and_locality.md:166 gate any mask change on vgpr_spill_count before benchmarking
- S26 gemm/schedule_and_locality.md:236 with small VGPR headroom an insertion lengthens a live range; on one kernel both insertions lost
- S27 gemm/datapath.md:294 shared base VGPRs for a fragment's transpose reads avoid an address-register spill; Turbo's four use two
- S28 ROCm/FlyDSL@dd8373349:.claude/skills/gemm-optimization/SKILL.md:623 async copy saves arch_vgpr: A bypasses VGPRs
- S29 ../flydsl/language/limits.md:92 maxnreg leaves the binary unchanged; the amdgpu-num-vgpr attribute spills
- S30 gemm/mainloop.md:250 without the attribute the compiler may give an inline-asm AGPR accumulator fewer AGPRs than it holds; copied through arch VGPRs, it can come out wrong
