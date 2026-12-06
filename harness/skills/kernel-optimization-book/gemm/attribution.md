---
title: "GEMM — attribution: price where the time goes before changing anything"
kind: method
lever: gemm_attribution
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, mxfp4, mxfp8, bf16]
regimes: [compute-bound, feed-bound, power-capped]
flydsl: 0.3.2
basis: "measured N=3 for the verified sections (flushed CUDA-graph replays, a sustained-load clock and power ruler, s_memtime microbenchmarks, rocprofv3 1.3.5 counters, rerun on a second GPU); §3 launch bullet, §7 and Unverified records rest on field records"
---

# Attributing a GEMM's time

> Counters propose; probes decide. Trace capture and ATT tooling: `../profile.md`; this card turns readings into a
> price.

## Route here when
- You need to know which part of a kernel a change could save before building it.
- A counter says "LDS-bound" or "latency-bound" and you are about to act on it.
- A change moved wall time but not the counter you expected, or the other way round.

Start from the trace (`../profile.md` § capture-kernel-trace, § kernel-trace-analysis) and FlyDSL's GEMM guide,
which maps common GEMM stalls to first actions (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §8.4, §9)).
This card is for when those readings are ambiguous.

## 1. Two probes that classify the regime without a profiler

**Compute additivity.** Add compute with no extra memory traffic (e.g. run the MFMA loop twice over the same
operands; timing only) and check in the ISA that the instructions were really added.
- Wall time does not move → compute is hidden at this MFMA count and shape: drop "fewer instructions / less VALU /
  fewer LDS issues" candidates for this kernel at this shape only. What hides the compute is the memory regime, and
  it moves with the shape: in a pointer-chase microbenchmark, 8 → 16 MFMAs per step was free with 64 gathers per
  wave from HBM, cost 9.7% with the table in L2 and 28% with one dependent miss per wave *(field, E42)*. Run the
  probe again after any change that shortens memory latency or cuts the loads in flight.
- It says nothing about occupancy, whose sign follows the loads each wave has in flight: with one miss per wave, 8
  waves per SIMD instead of 2 took 0.42× the time; with 64 gathers, 4–8 waves took 3–5% more *(field, E42)*. Time
  occupancy candidates separately, in both directions.
- Wall time grows in proportion → compute is on the critical path, and removing instructions is a real lever.
- Do it per kernel; two kernels of one operator can sit in different regimes.
- The same for synchronization: add two `gpu.barrier()` per tile; if free, barrier count is probably not the
  problem (untested; an added copy does not price a removal, §3).

**Apparent byte rate.** Divide the kernel's bytes by its wall time and compare with a stream rate measured on the
same box at the kernel's own read/write ratio and byte count (`../patterns/memory_bound.md` § Symptom, § Rule out
first): `copy_` read 3.19 TB/s at 8 MiB and 5.57–5.70 at 64–512 MiB; `sum`/`amax` are bandwidth rulers only for
buffers of hundreds of MiB (0.44–0.46 at 8 MiB) *(field, E2)*. A rate above that stream rate means caches serve
part of the traffic, not that the kernel is at the HBM limit: an `add` over overlapping operands (`x[1:] + x[:-1]`)
read 8.90–9.64 TB/s *(field, E2)*.

## 2. Subtractive probes: remove a part, read the time

Build each arm as a compile-time switch on the real kernel, prove it compiled in (an output checksum that changes),
and keep probe switches out of the delivered code.

| Arm | What it does | What it prices |
|---|---|---|
| **drop** | do not issue the fills (or reads, stores) of the main body | the whole cost of that stream |
| **alias** | issue the same instructions, but point every address at one block that stays in L2 | instruction issue + LDS write, without the data movement |
| **identity** | replace a new cross-lane helper with an identity that keeps the same return shape | the request-path gain of a change, without its VALU cost |
| **illegal** | remove a wait or a step entirely (wrong results) | the ceiling of any change that shortens it (`grid_pricing.md` §7) |

- Touch only the main loop body; keep prologue and K-tail so LDS always holds legal data and the kernel cannot hang.
- **Pair every drop arm with an alias arm.** Drop minus alias is the issue, address and LDS-write cost no prefetch
  can reach, and the split moves with loop structure and shape: on a bf16 GEMM N=3072, K=1024 alias was 0.34–0.67
  of the drop saving with a ring loop and about none with an unrolled three-stage loop *(field, E48)*; on a
  split-K GEMM 0.62–0.77 *(field, E49)*. Measure both arms at your shape; do not carry a ratio over.
- **A probe gives a bound, not an achievable gain.** Alias priced exposed data movement at 4.0–16.7% of wall on both
  GEMMs, and the deeper ring built for it delivered none (no difference or up to 7.2% lost) *(field, E48, E49)*.
  Build the real change and time it.

## 3. Additive probes: do it twice, read the margin

When a part cannot be removed safely, run it one extra time and fold the result back exactly.
- Fold back with an exact operation (`× 1/N`, N a power of two) so the correctness gate passes; write the extra copy
  to its own scratch, after the original.
- Make the probe a compile-time parameter in the kernel name and time it against the base in the same process,
  paired by round. Read your kernel's own cross-process spread (base alone, three processes, two placements) before
  trusting an unpaired comparison: within 0.9% on a bf16 GEMM N=1024, K=7168 *(field, E9)*.
- **The margin prices a second copy, not the saving from removing the first.** On that GEMM a second fold added
  0.08–0.12 µs (no difference) while removing the fold (wrong output, a timing bound) saved
  0.13–0.15 µs *(field, E9)*. Use margins to rank parts;
  to decide a removal, build it and time it.
- The same trick prices a whole launch: `rocprofv3 --kernel-trace` start→end overstated a small grouped-GEMM kernel
  2–3.2× against its marginal cost in the stream *(field, E11)*.

## 4. At the power cap, price in watts, not instructions

A dense GEMM at the power cap trades cycles for clock: two changes with the same cycle saving can be worth very
different wall time.
- **Build an all-removed arm and sample the clock under sustained load.** On a bf16 GEMM N=3072, K=1024 near the
  1400 W cap, removing the A/B DMA cut wall 19.8% but cycles only 9.5% at M 16384, the clock rising 1856 → 2081
  MHz *(field, E50)*: the kernel is energy-bound. Read the regime from clock and socket power under load (amdsmi's
  per-XCD `current_gfxclks` and `current_socket_power`): near 1400 W with the clock well below 2400 MHz, price
  changes in energy. A DMA-skipping arm computes on stale LDS, whose switching energy is not that of real data.
- **Separate savings add up only as far as the clock lets them, and cycles convert to wall at a rate above or below
  1.** Removing the K-loop `s_waitcnt` + `s_barrier` cut cycles 2.5–4.1% and wall not at all, its clock falling; at
  M 16384 removing both it and the DMA saved 17.0% against 19.8% for the DMA alone *(field, E50)*. Time the
  combination, with its clock; discount a cycle-only gain near the cap.
- **Read the clock to classify a win.** Wall and clock improving at about constant cycles is an energy saving: zero
  inputs instead of random ran 24.4% faster at M 16384, clock 1856 → 2388 MHz *(field, E50)*. Cycles and clock
  falling together means the kernel is at the cap and gave part back. Below the cap the clock still moves with
  energy. A clock rise alone is not an energy saving: a slower arm can clock higher
  (`../attention/attribution.md` §8).
- **Time arms on the same input data**: the same GEMM ran 5.8–15.7% faster on zero inputs than random ones in a
  flushed graph *(field, E51)*.
- **Sample the clock correctly**: one shape under sustained load for at least 45 s, averaging only samples under
  load (the mode of a whole benchmark run is the idle clock); or `GRBM_GUI_ACTIVE / 8 / dispatch time` on long
  dispatches (the counter is summed over the 8 XCDs).

## 5. The wave-cycle budget

`SQ_ACTIVE_INST_ANY + SQ_WAIT_INST_ANY + SQ_WAIT_ANY = SQ_WAVE_CYCLES` (quad-cycles): issuing, blocked by a busy
pipe, waiting on `s_waitcnt` or `s_barrier`.
- **A wave → tile remap that keeps bytes and instructions identical moved no time** on bf16 GEMMs N=3072, K=1024
  (three remaps, every gap 0.24% or less) *(field, E52)*: try one only after a counter or trace points at it. A
  change of the wave grid's shape changes the LDS fragments each wave reads: 4×1 instead of 2×2 cost 4.9% at
  M 2048 *(field, E52)*.

## 6. LDS: latency, bandwidth, or neither

`SQ_WAIT_INST_LDS` (rocprofv3 1.3.5) counts waves waiting to issue to the LDS port, not waits for LDS data
*(field, E43)*: it read 0.495 of wave cycles with the port saturated, but 0.0008–0.003 at 1 wave per SIMD while
exposed LDS latency made halving the reads 17–26% faster (those waits show in `SQ_WAIT_ANY`). A low value does not
rule out exposed LDS latency, and at 8 waves per SIMD with 2 reads per 8 or 16 MFMAs halving the
reads made no difference. Decide with a
halve-the-reads probe and ISA counts.

`SQ_LDS_IDX_ACTIVE / SQ_VALU_MFMA_BUSY_CYCLES` is the instruction mix (4 per `ds_read_b128` over 16 per 16x16x32
MFMA) and nothing else; never read it as LDS utilisation. Divided by CU-cycles (rocprof's `LdsUtil`) it tracked the
port load (rank correlation 0.99), a saturated port reading 0.86 *(field, E43)*. Only conflict-free `ds_read_b128`
was measured; with conflicts or LDS writes, compare against a halve-the-reads probe.

## 7. Per-tile fixed cost

- **Same FLOPs, different tile counts.** Swap N and K (8192×12288×3072 against 8192×3072×12288): MFMA counters are
  bit-identical, so the time difference is the extra tiles' fixed cost, about 16k cycles per tile, an
  epilogue-dominated serial VALU stream *(field, E23)*.
- **Trip-count additive probe.** Add 2 and 4 iterations in the same process, the rest of the ISA unchanged: three
  points give the per-phase cost P and the fixed cost F.
- **A K-sweep fit (`grid_pricing.md` §6) has five systematic errors:**
  1. Using the nominal clock instead of the measured one.
  2. Counting a neighbour kernel whose time also grows with K into P: take the target's row from a kernel trace.
  3. Cells at different clocks at the cap: F is latency, constant in time, not cycles.
  4. Tile count or tiles per workgroup changing with K.
  5. F is a residual, an order of magnitude more fragile than P.

## 8. Upper bounds for "hide it under the MFMAs"

- **Price the shadow per SIMD, from the MFMA and operand format the kernel issues** (inline-asm microbenchmark,
  dependent chain or independent accumulators) *(field, E40)*:

  | MFMA | cycles | VALU issue block | shadow per MFMA |
  |---|---|---|---|
  | `v_mfma_f32_16x16x32_bf16` | 16 | 8 | 8: two `v_mul_f32` or one `v_exp_f32` |
  | `v_mfma_f32_32x32x16_bf16` | 32 | 8 | 24 |
  | `v_mfma_f32_16x16x16_bf16` (half the FLOP rate of 16x16x32) | 16 | 4 | 12 |
  | `v_mfma_f32_16x16x128_f8f6f4`, fp8 A and B | 32 | 12 | 20: five `v_mul_f32` or two `v_exp_f32` |
  | `v_mfma_f32_16x16x128_f8f6f4`, fp6 × fp4 or fp4 × fp4 | 16 | 8 | 8 |

  Time per MFMA with VALU after it is max(cycles, block + 8 per transcendental + 4 per plain VALU). The block covers
  the whole SIMD: VALU from other waves on it gets the same budget, so the ceiling is the shadow × the MFMAs per
  SIMD in the phase. `SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` reads the cycles column, the opcode's fixed count,
  not a stall measure (`grid_pricing.md` §5). For another opcode or format, measure its issue rate (fp4 forms:
  `correctness.md` §7). In such a microbenchmark put the whole unrolled sequence in one `asm` statement: one per
  instruction makes hipcc insert an `s_nop 0` between them *(field, E40)*.
- `v_exp_f32`, `v_log_f32`, `v_rcp_f32`, `v_sqrt_f32`: 8 cycles per wave64 instruction per SIMD at 1, 2 and 4 waves
  per SIMD; `v_mul_f32` 4 from one wave and 2.06 per SIMD at 2 and 4 *(field, E32)* (`../attention/softmax.md` §1). Under an MFMA the budget is
  the shadow above. Check a per-class model against `SQ_ACTIVE_INST_VALU`.

## 9. Readings you cannot trust

- **Read counters on a quiet GPU, from a process without torch.** SQ counters are device-wide: with another
  process's MFMAs on the GPU, busy cycles per MFMA read 130775 instead of 16 *(field, E40)*. With rocprofiler-sdk
  1.3.5 and torch 2.11, counter collection and kernel trace hung on any process importing torch (its preload of
  amd_comgr aborts under the profiler): count on a plain HIP executable, or launch without that preload.
- rocprofv3 1.3.5's kernel-trace `VGPR_Count` is wrong above 128 architectural VGPRs (256 read 128, the accum offset
  modulo 128), and `Accum_VGPR_Count` is not an AGPR count *(field, E44)*. Read registers from the kernel
  descriptor (`mainloop.md` §10): `.amdhsa_accum_offset` for architectural VGPRs, `.amdhsa_next_free_vgpr` for the
  allocation that sets occupancy; not from the metadata `.vgpr_count` (32 against 257) *(field, E44)*. On another
  rocprofv3, check one kernel above 128 VGPRs against its descriptor first.
- `MfmaUtil` differs between kernels only through time and MFMA kind: busy cycles per MFMA are fixed by the
  instruction (16 for 16x16x32 bf16 and fp8, 32 for 32x32x16 bf16 and 16x16x128 f8f6f4), and at a fixed mix its
  ratio between wave counts matched the inverse time ratio within 0.2–1.9% *(field, E46)*. Before comparing it,
  divide busy cycles by `SQ_INSTS_MFMA` in each kernel; if the quotients differ, compare time per K iteration.
  Its absolute value follows the issue pattern (one dependent 16x16x32 chain 29% at 1 wave, four accumulators 72%)
  *(field, E46)*.
- `SQ_LEVEL_WAVES` and `SQ_ACCUM_PREV_HIRES` requested directly read 0 in every dispatch (rocprofv3 1.3.5)
  *(field, E47)*; the derived counters do read. `VmemLatency` matched a dependent load chase within 3%;
  `LdsLatency` is issue-to-data latency, below a dependent LDS chain's step; `MeanOccupancyPerCU` read 10–26% below
  the resident waves: compare kernels with it, take the occupancy limit from the descriptor. To separate `vmcnt`
  from barrier waits, use probes or an ATT trace.
- In a rocprofv3 1.3.5 ATT trace a load's data wait is charged to the `s_waitcnt` that guards it, never to the
  consuming MFMA, and a wait on an MFMA's own result to the hazard `s_nop` before its reader *(field, E45)*. Stall
  on the MFMAs themselves appeared only with the matrix pipe busy (none at MfmaUtil 29%): a large MFMA share next
  to a small `s_waitcnt` share means a busy matrix pipe, not hidden memory latency. Count the `s_nop` share with
  it.
- **Do not trust an arm's first read at a single repetition**: on an attention kernel one read +15% while three
  normal runs read ±0.2% (that run also dumped its IR) *(field, E39)*.

In FlyDSL: `../flydsl/gemm.md` § attribution §9.

## Related
`measurement.md` (rulers, null controls, A/B design) · `grid_pricing.md` (rounds, fixed cost, illegal arm) ·
`mainloop.md` · `../profile.md` § kernel-trace-analysis

## Unverified records

Recorded once, on kernels or tools not in this repository; measure before acting on them.

- §2, grouped GEMM: MFMA counts predicted `SQ_INSTS_MFMA` to five digits, while the time saved was 50–60% of the
  proportional estimate *(field, E5, E6)*.
- §2, attention backward: a reduce kernel's best workgroup shape in isolation lost 0.4% in the full pass
  *(field, E7)*: pick winners in the full pipeline.
- §4, A6W4 GEMM: rank candidates by what an instruction moves, not how many you delete: deleting 7.4% of the hot
  loop (SALU, `s_nop`) gained 0%; a tile cutting bytes per MAC 20% gained 5.4% overall but lost 9.6% and 14.7% on
  two shapes *(field, E14, E15)*.
- §5, grouped FP8 GEMM: in an MFMA-bound loop a high `SQ_WAIT_INST_ANY` is healthy; idle time is `SQ_WAIT_ANY`. A
  wave-grid change lost 26% with every memory, LDS and MFMA counter bit-identical while `SQ_WAIT_ANY` rose
  31.7% → 50.0% *(field, E18)*: a direction hint only.
- §5: `SQ_ACTIVE_INST_ANY / SQ_WAVE_CYCLES` gates "remove instructions" candidates per kernel: 19% left 5× headroom
  (worth nothing), 57–60% made it the top lever *(field, E19, E20, E21)*.
- §8, A6W4 GEMM with fused epilogue: the register allocator is the constraint; interleaving the epilogue into the
  last MFMAs took spills 0 → 16 and lost 3.6% *(field, E28)*. Check spills before timing.
- §8, attention: at two or more waves per SIMD moving VALU work between clusters rarely pays (−3.1% and −0.1%;
  deleting it +6.4%) *(field, E29)*; count what each cluster's MFMAs cover first
  (`../attention/registers_occupancy.md` §8).
- §8, attention: price a bare VALU chain with a deletion probe before covering it: covering lost 1.5%, deleting
  the scaling step's 32 packed FMAs saved 11.25% *(field, E30, E31)*.
- §9, grouped GEMM: static ISA size is nearly free, a spill slot is not: halving static instructions gained 0.2%,
  one more spill slot lost 0.30–0.41% *(field, E38)*.

## Evidence

- E2 [2026-11, gfx950 (MI355X), torch 2.11 (no FlyDSL kernel), N=3, paired flushed CUDA-graph replays, rerun on a second GPU] apparent TB/s of torch ops on fp32 buffers (`copy_` billed read + write, `add(out=)` two reads + one write, `sum` and `amax` one read) at 8 MiB / 64 MiB / 512 MiB / 2 GiB, first GPU: `copy_` 3.19 / 5.57 / 5.70 / 5.19; `add(out=)` 4.36 / 6.49 / 6.20 / 5.98; `sum` 0.46 / 2.42 / 5.47 / 5.66; `amax` 0.44 / 2.30 / 5.51 / 5.59; `add(x[1:], x[:-1])` billed as three buffers 4.73 / 8.90 / 9.64 / 9.11, its time over `add(x, z)` 0.915 / 0.733 / 0.649 / 0.657 pooled over GPUs; control `copy_` against `copy_` 1.000 (torch stream ops, 8 MiB–2 GiB) check: checks/gemm__attribution__01_1_two_probes_that_classify_the_regime_wi/check_1.py
- E5 [2026-07, gfx950, FlyDSL ?, N=?, rocprofv3 PMC] `SQ_INSTS_MFMA` mx/tw = 36,175,872 / 34,668,544 = 1.04348, the paper count 12/11.5 (gpt-oss MXFP8 grouped GEMM NT against the tensorwise fp8 grouped GEMM)
- E6 [2026-07, gfx950, FlyDSL ?, N=?, tuning run score across rounds] the boundary-quadrant skip realized ~50–60% of its proportional time saving in three earlier rounds (same grouped GEMMs)
- E7 [2026-08, gfx950, FlyDSL ?, N=2, isolated sweep against the full-backward harness] the dQ reduce kernel's workgroup (1024,8) won the isolated sweep at 557.2 µs and read 874.94 / 876.02 TF/s in the full backward, −0.4% against (512,2) (gpt-oss fused flash-attention backward)
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired flushed CUDA-graph replays, probe as a compile-time parameter in the kernel name, rerun on a second GPU] cross-wave fold rendezvous of a bf16 GEMM N=1024, K=7168 at M 4 / 16 / 64 / 128: fold twice with exact fold-back (s1 + s2) × 0.5 over fold once 1.020 / 1.017 / 1.015 / 1.012 pooled over GPUs, with a 4 GiB allocation before the inputs 1.017 / 1.016 / 1.013 / 1.011 (all ties); µs added by the second fold, first GPU, 0.084 / 0.096 / 0.116 / 0.122; fold removed (no store, barrier or partner reads; wrong output), base over removed 1.030 / 1.023 / 1.016 (tie) / 1.012 (tie), µs saved 0.150 / 0.135 / 0.136 / 0.141; base 5.00 / 5.93 / 8.51 / 11.42 µs, its median across 3 processes and 2 placements within 0.9%; the twice-folded arm's output SNR equal to the base's (47.5–49.0 dB); control 1.000–1.001 (bf16 GEMM N=1024, K=7168, M 4–128) check: checks/gemm__attribution__03_3_additive_probes_do_it_twice_read_the_m/check_2.py
- E11 [2026-09, gfx950, FlyDSL 0.2.4, N=9, same-process additive probe (0/1/2/4 extra launches, 9 alternations, median slope) against rocprofv3 --kernel-trace Start→End] an early-returning output-tail kernel: 1.579 / 2.006 µs in the stream against 5.10 / 5.08 µs Start→End (3.2×); the scale-preshuffle kernel `kern_0`: ≈10.2 µs against 20.32 µs (≈2×) (gpt-oss MXFP4 grouped MoE MLP, fc2_fwd and fc1_dgrad)
- E14 [2026-10, gfx950, FlyDSL ?, N=3, tuning run score (training-time-weighted TF/s over six shapes), three reads per arm] soffset/imm_offset addressing: hot loop 949 → 879 instructions (SALU 98 → 52, `s_nop` 42 → 18; ds_read, vmem and s_waitcnt unchanged); score 3964.08 / 3954.31 / 3951.09 against 3950.12 / 3952.65 / 3956.84, 0% (A6W4 forward GEMM, six training shapes)
- E15 [2026-10, gfx950, FlyDSL ?, N=?, tuning run score] tile (256,384) on four shapes: global bytes per MAC 0.625 → 0.500 (−20%), score 4167.19 (+5.43%); the same change cut `ds_read` per MFMA 0.518 → 0.345 and qkv's dispatch from 4.5 to 3 waves on 256 CUs; on fc2 and out_proj (tile_m=128, 0.875 → 0.75 bytes per MAC) it ran 9.6% and 14.7% slower and was not kept (same A6W4 forward GEMM)
- E18 [2026-09, gfx950, FlyDSL 0.2.2, N=?, rocprofv3 PMC and wall] a `wave_id → (wave_m, wave_n)` remap: wall −25.9% (−26.5% on the shipped 16-wide kernel); `SQ_WAIT_ANY/SQ_WAVE_CYCLES` 31.7% → 50.0%; TCP/TCC request, hit, miss and DRAM counters, `SQ_INSTS_MFMA` and MFMA busy bit-identical (≤0.3%), and reportedly the LDS counters too (gpt-oss-20b grouped per-tensor FP8 GEMM, B=24, 2 waves/SIMD)
- E19 [2026-09, gfx950, FlyDSL 0.2.2, N=?, rocprofv3 PMC] `SQ_ACTIVE_INST_ANY/SQ_WAVE_CYCLES` = 19.2% at 2 waves/SIMD (same grouped FP8 GEMM)
- E20 [2026-09, gfx950, FlyDSL ?, N=?, rocprofv3 PMC] at occupancy 1: 56.70% (FC1_fwd) and 59.48% (out_proj_wgrad) (MXFP4 dense GEMM, Llama training shapes)
- E21 [2026-09, gfx950, FlyDSL 0.2.4, N=?, rocprofv3 PMC] at occupancy 1: ACTIVE 35.58% (fc2_fwd) and 41.22% (fc1_dgrad); `SQ_WAIT_INST_LDS` 0.99% and 0.78% (gpt-oss MXFP4 grouped MoE MLP, NT `kern_1`)
- E23 [2026-10, gfx950, FlyDSL ?, N=?, rocprofv3 PMC, one dispatch each] fc1 8192×12288×3072 against fc2 8192×3072×12288: MFMA busy cycles and `SQ_INSTS_MFMA` bit-identical, 148.2 against 123.6 µs, ≈16.3k cycles per extra tile, split ACTIVE +27.5% / WAIT_INST +60.2% / WAIT_ANY +12.3% (A6W4 forward GEMM)
- E28 [2026-10, gfx950, FlyDSL ?, N=1, tuning run score of the fused GEMM + GELU + quantization chain] peeling the last chunk: 2607.84 (−2.2%), spills 0 → 5; adding the 1:1 accumulator-quad MFMA interleave: 2568.97 (−3.6%), spills 16; the last 200 MFMAs sat 29.1 instructions apart (A6W4 forward GEMM with fused epilogue)
- E29 [2026-07, gfx950, FlyDSL ?, N=?, ?] at 3 waves/SIMD, moving the row sum out of the QK cluster: into the PV cluster −3.08%, into the memory cluster −0.10%; deleting it +6.4% (hd64 flash-attention forward; unverified)
- E30 [2026-09, gfx950, FlyDSL ?, N=2, probe mean] splitting the bare 16-PKFMA chain around an MFMA32 with `sched_barrier(0)`: d64 2.10848 / 2.10980 → 2.14013 / 2.14087 ms (−1.5%) (gpt-oss D64 attention forward, 3 waves/SIMD)
- E31 [2026-09, gfx950, FlyDSL ?, N=?, probe mean, identity replacement] `noscale` (the score-scaling chain, 32 `v_pk_fma_f32`, replaced by an identity): d64 2.10726 → 1.87011 ms (−11.25%), spills 22 → 13 (same kernel)
- E32 [2026-11, gfx950 (MI355X), hipcc inline asm (no FlyDSL kernel), N=3, `s_memtime` slope over one workgroup on one CU (32 against 64 unrolled bodies, 7 launches per process), rerun on a second GPU] cycles per wave64 instruction per SIMD, independent registers, at 1 / 2 / 4 waves per SIMD: `v_exp_f32` 8.01 / 8.00 / 8.01, `v_log_f32` 8.00 / 8.00 / 8.00, `v_rcp_f32` 8.00 / 8.00 / 8.01, `v_sqrt_f32` 7.99 / 8.01 / 8.00, `v_mul_f32` 3.97 (launches 3.28–4.72) / 2.06 / 2.06 (microbenchmark) check: checks/gemm__attribution__08_8_upper_bounds_for_hide_it_under_the_mfm/check_1.py
- E38 [2026-09, gfx950, FlyDSL 0.2.2, N=7, palindrome, two arms] removing the duplicate tile bodies that never run (ISA −49%): gate_up +0.23% / +0.15% (7/7 draws), down −0.41% / −0.30% (0/7) with `vgpr_spill_count` 0 → 1; the round derives "+0.2% per halving, ≈ −0.45% per spill slot" (gpt-oss fp8 per-tensor grouped wgrad, occupancy 1, 4 waves)
- E39 [2026-09, gfx950, FlyDSL 0.3.2, N=3, same-process probe] an arm's first read under `FLYDSL_DUMP_IR=1` and `REPS=1`: +15.44%; three normal re-runs ±0.2%; the read had both the IR dump on and a single repetition, so it does not tell which of the two caused the gap (sparse-MLA decode producer)
- E40 [2026-11, gfx950 (MI355X), hipcc inline asm (no FlyDSL kernel), N=3, `s_memtime` slope over one workgroup on one CU (32 against 64 unrolled bodies, 7 launches per process) and rocprofv3 1.3.5 PMC on a plain executable, rerun on a second GPU] cycles per MFMA, srcC-dependent or 4 independent accumulators: 16x16x32 bf16 16.0, 32x32x16 bf16 32.0, 16x16x16 bf16 16.0, 16x16x128 f8f6f4 fp8 × fp8 32.0, fp6 × fp4 16.0, fp4 × fp4 16.0; with k VALU after each MFMA: 16x16x32 2 mul 16.0, 3 mul 20.0, 4 mul 24.0, 1 exp 16.0, 2 exp 24.0 (shadow 8.0); 32x32x16 6 mul 32.0, 7 mul 36.0, 3 exp 32.0, 4 exp 40.0 (shadow 24.0); 16x16x16 3 mul 16.0, 4 mul 20.0, 2 exp 20.0 (shadow 12.0); f8f6f4 fp8 5 mul 32.0, 6 mul 36.0, 2 exp 32.0, 3 exp 36.0 (shadow 20.0); fp6 × fp4 and fp4 × fp4 2 mul 16.0, 3 mul 20.0, 2 exp 24.0 (shadow 8.0); with a second VALU wave on the SIMD, 4 mul in total per 16x16x32 MFMA 24.4; `SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` 16 / 32 / 16 / 32 / 16 / 16, and 130775 for 16x16x32 bf16 with another process's MFMAs on the GPU; one `asm` statement per instruction inserted `s_nop 0` (`v_mul_f32` 4.25, 16x16x32 + 2 mul 17); control 1.000 (microbenchmark) check: checks/gemm__attribution__08_8_upper_bounds_for_hide_it_under_the_mfm/check_1.py
- E42 [2026-11, gfx950 (MI355X), Triton 3.8.0 (no FlyDSL kernel), N=3, paired flushed CUDA-graph replays, rerun on a second GPU] dependent pointer chase over a random int32 table, bf16 MFMAs (`tl.dot` 16×32×16) on one accumulator between a load and the next, one-wave workgroups, grid 1024 × waves per SIMD, total steps fixed; 72 / 80 / 192 / 256 `v_mfma` in the ISA for 8 / 16 / 64 / 256 MFMAs per step; time ratios pooled over GPUs: 1 GiB table, 64 gathers per wave, 2 waves/SIMD, 16 / 64 / 256 over 8 MFMAs per step 1.004 (tie) / 1.020 / 2.761; 8 waves/SIMD, 16 and 64 over 8 1.000 and 1.004 (ties); 2 MiB table, 2 waves/SIMD, 16 and 64 over 8 1.097 and 3.136; one miss per wave, 16 over 8 1.280; time at 1 / 4 / 8 waves/SIMD over 2: 64 gathers per wave 0.939 / 1.032 / 1.045, one miss per wave 1.740 / 0.629 / 0.424; control 1.000, 2341 µs at 1 GiB, 2 waves/SIMD, 8 MFMAs per step on the first GPU (microbenchmark) check: checks/gemm__attribution__01_1_two_probes_that_classify_the_regime_wi/check_2.py
- E43 [2026-11, gfx950 (MI355X), hipcc inline asm (no FlyDSL kernel), rocprofv3 1.3.5, N=3, paired flushed CUDA-graph replays, counters by rocprofv3 PMC on the same source built as a plain executable, rerun on a second GPU] loop of R conflict-free `ds_read_b128`, `s_waitcnt lgkmcnt(0)`, M dependent `v_mfma_f32_16x16x32_bf16`, 1 or 8 waves/SIMD, optional `s_sleep 32`; full over halved reads pooled over GPUs, with `SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES`: 8 waves/SIMD R 8 → 4 at M 2 1.920 (0.495), R 2 → 1 at M 16 1.014 (tie, 0.0037), at M 8 0.987 (tie, 0.0084); 1 wave/SIMD 1.038 (0.0029, `SQ_WAIT_ANY` 0.326), 1.168 (0.0008, 0.331), 1.257 (0.0012, 0.378); `SQ_LDS_IDX_ACTIVE` 4 per `ds_read_b128`, busy 16 per MFMA; `SQ_LDS_IDX_ACTIVE / SQ_VALU_MFMA_BUSY_CYCLES` 1.002 at port loads 0.999, 0.461 and 0.483, 0.5025 at 0.957 and 0.251; `LdsUtil` (`SQ_LDS_IDX_ACTIVE / (GRBM_GUI_ACTIVE / 8 × 256)`) 0.864 at 0.999, 0.403 at 0.461, 0.381 at 0.483, rank correlation with port load 0.991 over 14 loops (0.815 for the mix ratio); control 1.000 (microbenchmark, no bank conflicts) check: checks/gemm__attribution__06_6_lds_latency_bandwidth_or_neither/check_1.py
- E44 [2026-11, gfx950 (MI355X), rocprofv3 1.3.5, hipcc and FlyDSL 0.5.0, N=3, kernel-trace CSV against the kernel descriptor, rerun on a second GPU] `VGPR_Count` / `Accum_VGPR_Count` on hipcc test kernels without AGPRs: correct at 24–128 VGPRs (Accum 0–4), 129 → 4 / 132, 160 → 32 / 128, 200 → 72 / 128, 256 → 128 / 128; with AGPRs 64 + 64 → 64 / 64, 128 + 128 → 128 / 128, 256 + 256 → 128 / 384; FlyDSL GEMMs: N=1536, K=7168 108 / 260 (256 AGPRs), 112 / 64 and 44 / 132 (no AGPRs, 176 allocated); N=1024, K=7168 32 / 232 (no AGPRs, 264 allocated); the sum equal to `.amdhsa_next_free_vgpr` rounded up to 8 in all 16 kernels; metadata `.vgpr_count` 32 against `.amdhsa_next_free_vgpr` 257 (N=1024, K=7168) and 44 and 112 against 169 (N=1536, K=7168) (test kernels and FlyDSL GEMMs) check: checks/gemm__attribution__09_9_readings_you_cannot_trust/check_1.py
- E45 [2026-11, gfx950 (MI355X), rocprofv3 1.3.5 ATT on one CU, hipcc (no FlyDSL kernel), N=3 (6 traced dispatches per kernel), rerun on a second GPU] share of the loop's stall cycles: global load then its MFMA, `s_waitcnt vmcnt(0)` 99.99%, MFMA 0.0%; `ds_read_b128` then its MFMA, `s_waitcnt lgkmcnt(0)` 61.3%, hazard `s_nop` 38.6%, MFMA 0.01%; independent 16x16x32 bf16 MFMAs, MFMA 50.0% / `s_nop` 50.0% at 1 wave/SIMD (MfmaUtil 72%), 83.2% / 16.8% at 4 (84%); one dependent chain, `s_nop` 100% at 1 wave/SIMD (MfmaUtil 29%), MFMA 25% / `s_nop` 75% at 4 (87%) (microbenchmarks) check: checks/gemm__attribution__09_9_readings_you_cannot_trust/check_4.py
- E46 [2026-11, gfx950 (MI355X), hipcc (no FlyDSL kernel), rocprofv3 1.3.5, N=3 (9 profiled dispatches per arm), rerun on a second GPU] MFMA loops of 16384 MFMAs per SIMD, 256 blocks of 4 × w waves, at w = 1 / 2 / 4 waves/SIMD: `SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` 16 for 16x16x32 bf16 (4 accumulators and one dependent chain) and 16x16x32 fp8, 32 for 32x32x16 bf16, 16x16x128 f8f6f4 and its MX-scaled form, at every w; MfmaUtil 71.5 / 81.7 / 83.8% (16x16x32 bf16, 4 accumulators), 29.4 / 52.8 / 87.0% (one dependent chain), 72.4 / 81.8 / 84.6% (fp8), 90.4 / 90.2 / 90.2% (32x32x16), 91.8 / 91.8 / 92.0% (f8f6f4), 88.9 / 90.7 / 90.7% (MX-scaled); MfmaUtil ratio over the inverse `GRBM_GUI_ACTIVE` ratio 0.981–1.005 in all 12 comparisons (microbenchmark) check: checks/gemm__attribution__09_9_readings_you_cannot_trust/check_2.py
- E47 [2026-11, gfx950 (MI355X), rocprofv3 1.3.5, hipcc (no FlyDSL kernel), N=3 (9 dispatches per kernel and counter set), rerun on a second GPU] `SQ_LEVEL_WAVES` alone, `SQ_ACCUM_PREV_HIRES` alone and both in one pass read 0 in every dispatch of five kernels while `SQ_WAVES` matched the launch; `MeanOccupancyPerCU` 3.61 at 4 resident waves, 11.9 at 16, 0.91 and 0.88 at 1, equal to `OccupancyPercent` × 32 / 100; `VmemLatency` 1397 cycles on a dependent global chase whose step is 1430 cycles by `s_memtime`; `LdsLatency` 39.6 cycles on a dependent LDS chase whose step is 61 cycles (microbenchmarks) check: checks/gemm__attribution__09_9_readings_you_cannot_trust/check_3.py
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired flushed CUDA-graph replays, rerun on a second GPU] bf16 GEMM N=3072, K=1024, LDS-DMA ring, one tile per workgroup, one round of workgroups on 256 CUs at every M, 16 K steps per tile (ring loop of 4 / 3 / 3 stages at M 512 / 1024 / 2048, unrolled three-stage loop at M 4096 and up), probes on the main-loop fills only; base time over arm pooled over GPUs at M 512 / 1024 / 2048 / 4096 / 8192 / 16384: drop 1.145 / 1.182 / 1.126 / 1.111 / 1.119 / 1.099; alias (every fill reading the tile's first K block) 1.048 / 1.119 / 1.042 / 1.019 (tie) / 1.020 / 0.987 (tie); alias saving over drop saving, first GPU, 0.34 / 0.67 / 0.45 / 0.19 / 0.19 / −0.16; one more ring stage (M 512–2048) 0.984 (tie) / 0.962 / 0.933; base 6.83 / 9.10 / 13.71 / 21.85 / 41.61 / 77.70 µs on the first GPU; probe outputs below 20 dB SNR against the base's ~90 dB (the arms compiled in); control 1.000 (bf16 GEMM N=3072, K=1024, M 512–16384) check: checks/gemm__attribution__02_2_subtractive_probes_remove_a_part_read_/check_1.py
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired flushed CUDA-graph replays, rerun on a second GPU] split-K bf16 GEMM N=896, K=7168 (B 12.8 MB, above the 4 MiB L2), K split 4 or 8, shared LDS ring, probes on the main-loop fills only; base time over arm pooled over GPUs at M 8 / 32 / 64 / 128 / 256: drop 1.027 / 1.171 / 1.079 / 1.167 / 1.299; alias (fills reading the split's first line) 1.027 / 1.115 / 1.047 / 1.121 / 1.200; drop against alias at M 8 1.000 (tie); alias saving over drop saving, first GPU, 0.77 / 0.62 / 0.76 / 0.73 at M 32–256; ring two lines deeper (M 32–256) 0.998 (tie) / 0.956 / 0.987 (tie) / 0.992 (tie); base 4.63 / 5.37 / 7.08 / 8.21 / 11.80 µs on the first GPU; control 1.000 (split-K bf16 GEMM N=896, K=7168, M 8–256) check: checks/gemm__attribution__02_2_subtractive_probes_remove_a_part_read_/check_2.py
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, a CUDA graph of back-to-back calls replayed in 11 s blocks with no cache flush, time per replay from events, GFX clock (mean of the 8 XCDs) and socket power sampled every 20 ms, the first 4 s of each block dropped, rerun on a second GPU] bf16 GEMM N=3072, K=1024 (LDS-DMA ring) on random inputs unless noted; full kernel over arm pooled over GPUs, wall and cycles (wall × clock), at M 2048 / 16384: no A/B DMA wall 1.198 / 1.247, cycles 1.113 / 1.105; no K-loop `s_waitcnt` + `s_barrier` wall 1.018 / 1.006 (ties), cycles 1.043 / 1.025; both removed wall 1.231 / 1.205, cycles 1.167 / 1.125; zero inputs at M 512 / 2048 / 16384 wall 1.036 / 1.207 / 1.323, cycles 1.007 (tie) / 1.022 / 1.005 (tie); clock and power under load, first GPU: full kernel 2354 / 2060 / 1856 MHz at 1181 / 1358 / 1388 W; zero inputs 2392 / 2389 / 2388 MHz at 767 / 950 / 1027 W; no DMA 2200 and 2081 MHz (M 2048, 16384), no barriers 2013 and 1831, both 1973 at M 16384 and 2163 at M 2048; the no-DMA arms read stale LDS (output 1e26 / NaN at M 16384) (bf16 GEMM N=3072, K=1024, M 512–16384) check: checks/gemm__attribution__04_4_at_the_power_cap_price_in_watts_not_in/check_1.py
- E51 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired flushed CUDA-graph replays, rerun on a second GPU] same kernel, one call per replay: random over zero inputs 1.061 / 1.113 / 1.186 at M 512 / 2048 / 16384; full kernel over no A/B DMA 1.342 / 1.209 at M 2048 / 16384, over no K-loop barriers 1.012 / 1.002 (ties), over both removed 1.405 / 1.226; control 1.000 (bf16 GEMM N=3072, K=1024) check: checks/gemm__attribution__04_4_at_the_power_cap_price_in_watts_not_in/check_1.py
- E52 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired flushed CUDA-graph replays, rerun on a second GPU] bf16 GEMMs N=3072, K=1024, every arm's output SNR equal to the base's; ratios pooled over GPUs: four-wave kernel (2×2 waves, 1 wave/SIMD), column-major over row-major wave order at M 512 / 1024 / 2048 / 4096 / 8192 0.9995 / 1.0005 / 1.0023 / 0.9986 / 0.9994; full-tile kernel, column-major tiled-MMA wave layout at M 512 / 1024 1.0010 / 1.0003; eight-wave half-tile ping-pong kernel (2 waves/SIMD), SIMD partners on different N columns at M 2048 / 4096 / 8192 / 16384 0.9999 / 1.0019 / 1.0011 / 1.0003 (all ties); 4×1 over 2×2 wave grid (other fragments, other LDS reads) 1.0495 at M 2048, 1.0195 (tie) at M 4096; control 0.9999 (bf16 GEMMs N=3072, K=1024, M 512–16384) check: checks/gemm__attribution__05_5_the_wave_cycle_budget/check_1.py
