---
title: "GEMM — attribution: price where the time goes before changing anything"
kind: method
lever: gemm_attribution
ops: [gemm, grouped_gemm, fused_moe]
gens: [gfx950]
dtypes: [fp8, mxfp4, mxfp8, bf16]
regimes: [compute-bound, feed-bound, power-capped]
flydsl: 0.3.2
basis: "measured N=3 (§1, §2, §3 probe bullets, §4, §5, §6, §8, §9: paired CUDA-graph replay times with the cache flushed, a sustained-load clock and power ruler, s_memtime microbenchmarks, rocprofv3 1.3.5 counters, traces and register counts, every check an evidence line names run again on a second GPU); §3's launch bullet, §7, the last bullet of §9 and the Unverified records rest on field records, each with its N under Evidence"
---

# Attributing a GEMM's time

> Counters propose; probes decide. Numbers marked `*(field, E<n>)*` are measured values; their conditions are
> listed under Evidence at the end. Use them for direction and order of magnitude, not as targets.
> Trace capture and ATT tooling are in `../profile.md`; this card is about turning readings into a price.

## Route here when
- You need to know which part of a kernel a change could save before building it.
- A counter says "LDS-bound" or "latency-bound" and you are about to act on it.
- A change moved wall time but not the counter you expected, or the other way round.

Start from the trace: `../profile.md` § capture-kernel-trace and `../profile.md` § kernel-trace-analysis
capture and read an ATT trace, and FlyDSL's GEMM guide maps the common GEMM stalls to first actions and counts
the hot loop (`../flydsl/guides.md` § gemm-optimization (FlyDSL's §8.4, §9)). This card is for when those readings are
ambiguous: probes that remove or repeat a part and read the time.

## 1. Two probes that classify the regime without a profiler

**Compute additivity.** Add compute with no extra memory traffic and see whether wall time moves. For
example, run the MFMA loop twice over the same operands (the result is wrong; this probe is for timing
only). Check in the ISA that the instructions really were added and not removed as dead code.
- Wall time does not move → compute is hidden at this MFMA count and this shape. Drop the "fewer instructions /
  less VALU / fewer LDS issues" candidates for this kernel at this shape only: what hides the compute is the
  memory regime, and it moves with the shape. In a Triton pointer-chase microbenchmark (each lane follows a
  dependent chain through a random int32 table, with bf16 MFMAs on one accumulator between a load and the next)
  *(field, E42)*:
  - over a 1 GiB table with 64 independent gathers per wave, 8 → 16 MFMAs per step made no difference at 2 and 8
    waves per SIMD, and 8 → 64 none at 8 waves per SIMD. At 2 waves per SIMD, 8 → 64 cost 2.0%, a gap small
    enough to differ by GPU, and 8 → 256 took 2.76× the time;
  - with the table in L2 (2 MiB), 8 → 16 MFMAs per step cost 9.7% and 8 → 64 took 3.14× the time;
  - with one dependent miss per wave (every lane on one address), 8 → 16 cost 28%.

  Run the probe again after any change that shortens memory latency (data moved into L2 or LDS) or cuts the
  loads each wave has in flight.
- The probe says nothing about occupancy, and the sign of an occupancy change follows the loads each wave has in
  flight *(field, E42)*. With one miss per wave, 1, 4 and 8 waves per SIMD instead of 2 took 1.74×, 0.63× and
  0.42× the time. With 64 gathers per wave, 1 wave per SIMD took 0.94× the time of 2; 4 and 8 waves took 1.032×
  and 1.045×, gaps of 3–5% small enough to differ by GPU and to be timed at your own shape. Time occupancy
  candidates separately, in both directions.
- Wall time grows in proportion → compute is on the critical path, and removing instructions is a real
  lever.
- Do it per kernel; two kernels of one operator can sit in different regimes.
- The same idea for synchronization: add two `gpu.barrier()` per tile. If that is free, barrier count is
  probably not the problem (untested; an added copy does not price a removal, §3); look at what the barrier
  protects.

**Apparent byte rate.** Divide the kernel's bytes by its wall time and compare with the stream rate you measured
on the same box with the kernel's own read/write ratio and its own byte count
(`../patterns/memory_bound.md` § Symptom, § Rule out first): the rate moves with both. On MI355X (torch 2.11,
fp32 buffers, CUDA graph, cache flushed before each call) *(field, E2)*: `copy_` read 5.19 TB/s at 2 GiB,
5.57–5.70 at 64–512 MiB and 3.19 at 8 MiB; `add(out=)` 5.98, 6.20–6.49 and 4.36; `sum` and `amax` 5.66 and
5.59 at 2 GiB and 5.47–5.51 at 512 MiB, but 2.30–2.42 at 64 MiB and 0.44–0.46 at 8 MiB. A reduction is a
bandwidth ruler only for buffers of hundreds of MiB, and a 2 GiB copy reads about 10% below what 64–512 MiB
reach: measure the ruler at the kernel's own size. A rate above that stream rate means caches serve part of the
traffic; the kernel is not at the HBM limit. An `add` whose second operand overlaps the first
(`x[1:] + x[:-1]`, billed as three distinct buffers) read 8.90–9.64 TB/s at 64 MiB–2 GiB, in 0.65–0.73× the
time of an add over three distinct buffers (0.92× at 8 MiB) *(field, E2)*.

## 2. Subtractive probes: remove a part, read the time

Build each arm as a compile-time switch on the real kernel. Prove each arm compiled in (an output checksum
that changes). Keep probe switches out of the delivered code.

| Arm | What it does | What it prices |
|---|---|---|
| **drop** | do not issue the fills (or reads, stores) of the main body | the whole cost of that stream |
| **alias** | issue the same instructions, but point every address at one block that stays in L2 | instruction issue + LDS write, without the data movement |
| **identity** | replace a new cross-lane helper with an identity that keeps the same return shape | the request-path gain of a change, without its VALU cost |
| **illegal** | remove a wait or a step entirely (wrong results) | the ceiling of any change that shortens it (`grid_pricing.md` §7) |

- Touch only the main loop body. Keep the prologue and K-tail as they are, so LDS always holds legal data
  and the kernel cannot hang.
- **Pair every drop arm with an alias arm.** Drop minus alias is the issue, address and LDS-write cost that no
  prefetch can reach, and the split between the two moves with the loop structure and the shape. On a bf16 GEMM
  N=3072, K=1024 with an LDS-DMA ring (one round of workgroups on the 256 CUs at every M, 16 K steps per tile)
  *(field, E48)*: dropping the main-loop fills saved 9.0–15.4% of wall at M 512–16384. With its ring loop
  (M 512–2048) aliasing them saved 4.0–10.6%, 0.34–0.67 of the drop saving. With its unrolled three-stage loop
  (M 4096–16384) aliasing saved 2.0% at M 8192 and made no difference at M 4096 and 16384: there the data
  movement is hidden and the fills' issue and LDS writes are what drop removes. On a split-K bf16 GEMM N=896,
  K=7168 (B 12.8 MB, above the 4 MiB L2; K split 4 or 8) *(field, E49)*, drop saved 7.3–23.0% at M 32–256 and
  alias 0.62–0.77 of that. At M 8, where half of each split's lines are prologue fills, drop and alias each saved
  2.6%, a gap small enough to differ by GPU, and did not differ from each other. Measure both arms at your
  shape; do not carry a ratio over.
- **A probe gives a bound, not an achievable gain.** On the same two GEMMs the alias arm priced the exposed data
  movement at 4.0–16.7% of wall where a deeper ring was built, and the deeper ring delivered none of it
  *(field, E48, E49)*: one more ring stage on the N=3072 GEMM made no difference at M 512 and lost 3.9% and 7.2%
  at M 1024 and 2048; two more ring lines on the split-K GEMM made no difference at M 32, 128 and 256 and lost
  4.6% at M 64 (3.9% and 4.6% are small gaps that can differ by GPU). Build the real change and time it before
  committing to it.

## 3. Additive probes: do it twice, read the margin

When a part cannot be removed safely, run it one extra time and fold the result back exactly.
- Fold back with an exact operation (e.g. `× 1/N` with N a power of two after a cross-wave sum) so the
  correctness gate still passes.
- Write the extra copy to its own scratch so it adds no write-after-read hazard, and place it after the
  original so the original's waits are already satisfied.
- Make the probe a compile-time parameter that appears in the kernel name, and time it against the base in the
  same process, paired by round. How much an unpaired comparison would hide depends on the kernel: on a bf16
  GEMM N=1024, K=7168 (M 4–128, 5–11 µs) the base's own time moved at most 0.9% across three processes and with
  or without a 4 GiB allocation placed before its inputs *(field, E9)*. The margin there, a second cross-wave
  fold with exact fold-back, read 1.1–2.0% at every M: under the 2% line, so no difference, and not a price on
  its own. Read your kernel's own cross-process spread (the base alone, three processes, two placements) before
  trusting an unpaired comparison.
- **The margin prices a second copy, not the saving from removing the first.** On the same GEMM the second fold
  added 0.08–0.12 µs, no difference at any M, while removing the fold (no store, barrier or partner reads; wrong
  output, a timing bound only) saved 0.13–0.15 µs: 2.9% at M 4 and 2.3% at M 16, small gaps that can differ by
  GPU, and no difference at M 64 and 128 *(field, E9)*. Use the margin to rank parts by cost; to decide a
  removal, build the removal and time it.
- The same trick prices a whole launch. *(field, E11)* `rocprofv3 --kernel-trace` start→end overstated a small
  kernel of a grouped GEMM 2–3.2× against its marginal cost in the stream.

## 4. At the power cap, price in watts, not instructions

A dense GEMM at the power cap trades cycles for clock. Two changes with the same cycle saving can be
worth very different wall time.
- **Build an all-removed arm and sample the clock under sustained load.** On a bf16 GEMM N=3072, K=1024 held
  near the 1400 W cap (about 1388 W at M 16384 and 1358 W at M 2048), removing the A/B global → LDS DMA cut wall
  19.8% but cycles only 9.5% at M 16384, the clock rising from 1856 to 2081 MHz, and wall 16.5% against cycles
  10.2% at M 2048, 2060 → 2200 MHz *(field, E50)*. There a removal saves 1.6–2.1× as much wall as cycles: the
  kernel is energy-bound, not issue-bound. Read the regime from the clock and socket power under load (amdsmi's
  per-XCD `current_gfxclks` and `current_socket_power` sample in under 1 ms): near 1400 W with the clock well
  below 2400 MHz, price changes in energy. An arm that skips the DMA computes on stale LDS (its output was 1e26
  or NaN at M 16384), whose switching energy is not that of real data.
- **Separate savings add up only as far as the clock lets them.** On that GEMM under sustained load, removing the
  K-loop `s_waitcnt` + `s_barrier` alone made no difference to wall at M 2048 and 16384 while it cut cycles 4.1%
  and 2.5% (small gaps), its clock falling 2060 → 2013 and 1856 → 1831 MHz. With the DMA removed as well, M 2048
  saved 18.8% against 16.5% for the DMA alone, but M 16384 saved 17.0% against 19.8%: the combined arm had
  fewer cycles (−11.1% against −9.5%) and a lower clock (1973 against 2081 MHz) *(field, E50)*. A combination's
  wall is set by its energy, not by the sum of its parts' cycles: time the combination, with its clock.
- **Cycles convert to wall at a rate set by the change's energy and the distance from the cap**, and the rate
  can be above or below 1. On that GEMM under sustained load, removing the DMA (cycles −10.2% and −9.5%) took
  16.5% and 19.8% off wall; removing the barriers (cycles −4.1% and −2.5%) made no wall difference at M 2048 and
  16384 *(field, E50)*. Discount a cycle-only gain on a kernel near the cap; read wall and clock under sustained
  load before believing a cycle count.
- **Read the clock to classify a win.** If wall time and clock improved together at about constant cycles, the
  change saved energy: the same kernel on zero inputs instead of random ones ran 17.2% (M 2048) and 24.4%
  (M 16384) faster under sustained load with cycles within 2.1%, its clock rising 2060 → 2389 and
  1856 → 2388 MHz and its power falling to 950 and 1027 W *(field, E50)*. If cycles fell and the clock fell
  too, the kernel is at the cap and gave part of the saving back (the barrier removal above). Below the cap the
  clock sits near, not at, 2400 MHz and still moves with energy: at M 512 (1181 W) zero inputs raised it from
  2354 to 2392 MHz and ran 3.5% faster at equal cycles, a small gap. A clock rise alone is not an energy
  saving: a slower arm can clock higher (`../attention/attribution.md` §8).
- **Time arms on the same input data.** The inputs' bit pattern is energy: in a CUDA graph with the cache
  flushed before each call, the same GEMM ran 5.8% (M 512), 10.2% (M 2048) and 15.7% (M 16384) faster on zero
  inputs than on random ones *(field, E51)*. An arm or a rival timed on other data is not compared.
- **Sample the clock correctly.** Use one shape under sustained load for at least 45 s and average only
  the samples taken under load. The mode of a whole benchmark run is the idle clock. Alternatively use
  `GRBM_GUI_ACTIVE / 8 / dispatch time`: the counter is summed over the 8 XCDs, and only long dispatches
  give sane values.

## 5. The wave-cycle budget

`SQ_ACTIVE_INST_ANY + SQ_WAIT_INST_ANY + SQ_WAIT_ANY = SQ_WAVE_CYCLES` (all in quad-cycles): issuing,
wanting to issue but blocked by a busy pipe, and waiting on `s_waitcnt` or `s_barrier`.
- **A wave → tile remap that keeps bytes and instructions identical moved no time** on bf16 GEMMs N=3072,
  K=1024: column-major instead of row-major wave order in a four-wave kernel (1 wave per SIMD, M 512–8192), a
  column-major tiled-MMA wave layout (M 512 and 1024), and SIMD partners on different N columns in an
  eight-wave ping-pong kernel (2 waves per SIMD, M 2048–16384) each made no difference, every gap 0.24% or less
  *(field, E52)*. Try a remap only after a counter or a trace points at it. A change of the wave grid's shape is
  not of this kind: it changes the fragments each wave reads from LDS, and 4×1 instead of 2×2 cost 4.9% at
  M 2048 (a 128×192 tile) and made no difference at M 4096 *(field, E52)*.

The readings of this budget on other kernels are under Unverified records.

## 6. LDS: latency, bandwidth, or neither

`SQ_WAIT_INST_LDS` (rocprofv3 1.3.5, gfx950) counts waves waiting to issue to the LDS port, not waits for LDS
data *(field, E43)*. In an inline-asm loop of conflict-free `ds_read_b128` and dependent
`v_mfma_f32_16x16x32_bf16`, it read 0.495 of `SQ_WAVE_CYCLES` with the port saturated (8 reads and 2 MFMAs per
loop, 8 waves per SIMD), where halving the reads made the loop 1.92× faster. At 1 wave per SIMD it read
0.0008–0.003 while exposed LDS latency made halving the reads 17% and 26% faster (2 reads per 16 or 8 MFMAs;
3.8% at 8 reads per 2 MFMAs, a small gap); those waits showed in `SQ_WAIT_ANY` (0.33–0.38 of wave cycles). So a
low value does not rule out exposed LDS latency. At 8 waves per SIMD with 2 reads per 8 or 16 MFMAs, halving the
reads made no difference: occupancy, not the read count, decided whether the reads cost time. Decide with a
halve-the-reads probe and ISA counts.

`SQ_LDS_IDX_ACTIVE` over `SQ_VALU_MFMA_BUSY_CYCLES` is the instruction mix (4 per `ds_read_b128` over 16 per
16x16x32 MFMA) and nothing else: it read 1.002 at port loads 0.999, 0.48 and 0.46, and 0.5025 at 0.96 and 0.25
*(field, E43)*. Read it as the mix, never as LDS utilisation. Divided by CU-cycles instead
(`GRBM_GUI_ACTIVE` / 8 XCDs × 256 CUs, as rocprof's `LdsUtil`), `SQ_LDS_IDX_ACTIVE` tracked the port load (rank
correlation 0.99 over 14 loops), and a saturated port read 0.86, not 1.0 *(field, E43)*. Only conflict-free
`ds_read_b128` was measured; on a kernel with bank conflicts or LDS writes, compare it against a
halve-the-reads probe.

## 7. Per-tile fixed cost

- **Same FLOPs, different tile counts.** Swap N and K (e.g. 8192×12288×3072 and 8192×3072×12288). MFMA
  counters come out bit-identical, so the whole time difference is the extra tiles' fixed cost, read from
  one dispatch each. *(field, E23)* That gave about 16k cycles per tile, an epilogue-dominated serial VALU
  stream.
- **Trip-count additive probe.** Add 2 and 4 iterations to the loop count in the same process, with the
  rest of the ISA unchanged. Three points give the per-phase cost P and the fixed cost F directly.
- **A K-sweep fit (`grid_pricing.md` §6) has five systematic errors:**
  1. Using the nominal clock instead of the measured one.
  2. Counting a neighbour kernel whose time also grows with K into P. Take the target kernel's row from a
     kernel trace.
  3. Different cells running at different clocks at the cap. F is latency, so it is constant in time,
     not in cycles.
  4. Tile count or tiles per workgroup changing with K.
  5. F is a residual and an order of magnitude more fragile than P.

## 8. Upper bounds for "hide it under the MFMAs"

- **Price the shadow per SIMD, from the MFMA and operand format the kernel issues.** In an inline-asm
  microbenchmark on gfx950, the same for a srcC-dependent chain and for independent accumulators
  *(field, E40)*:

  | MFMA | cycles | VALU issue block | shadow per MFMA |
  |---|---|---|---|
  | `v_mfma_f32_16x16x32_bf16` | 16 | 8 | 8: two `v_mul_f32` or one `v_exp_f32` |
  | `v_mfma_f32_32x32x16_bf16` | 32 | 8 | 24 |
  | `v_mfma_f32_16x16x16_bf16` (half the FLOP rate of 16x16x32) | 16 | 4 | 12 |
  | `v_mfma_f32_16x16x128_f8f6f4`, fp8 A and B | 32 | 12 | 20: five `v_mul_f32` or two `v_exp_f32` |
  | `v_mfma_f32_16x16x128_f8f6f4`, fp6 × fp4 or fp4 × fp4 | 16 | 8 | 8 |

  Time per MFMA with VALU after it is max(cycles, block + 8 per transcendental + 4 per plain VALU). The block
  covers the whole SIMD: VALU from a second or third wave on that SIMD gets the same budget, so the ceiling for
  interleaving work is the shadow × the MFMAs per SIMD in the phase, however many waves issue it.
  `SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` reads the cycles column (16, 32, 16, 32, 16): it is the opcode's
  fixed cycle count, not a stall measure (`grid_pricing.md` §5). The fp4 forms' shorter count is the one LLVM's
  gfx950 hazard model gives (`correctness.md` §7); for another opcode or format, measure its issue rate rather
  than assume it. In such a microbenchmark put the whole unrolled sequence in one `asm` statement: with one
  statement per instruction hipcc inserts an `s_nop 0` between them (4 cycles each), which read `v_mul_f32` as
  4.25 cycles and 16x16x32 plus two muls as 17 *(field, E40)*.
- `v_exp_f32`, `v_log_f32`, `v_rcp_f32` and `v_sqrt_f32` take 8 cycles per wave64 instruction per SIMD on gfx950
  at 1, 2 and 4 waves per SIMD; `v_mul_f32` takes 4 from one wave and 2.06 per SIMD at 2 and 4 waves, in an
  inline-asm microbenchmark with independent registers *(field, E32)* (`../attention/softmax.md` §1). Under an
  MFMA the budget is the shadow above, whatever the wave count. Check a per-class model against
  `SQ_ACTIVE_INST_VALU`.

## 9. Readings you cannot trust

- **Read counters on a quiet GPU, from a process without torch.** The SQ counters are device-wide: with another
  process issuing MFMAs on the GPU, `SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` of a 16x16x32 bf16 loop read
  130775 instead of 16 *(field, E40)*. With rocprofiler-sdk 1.3.5 and torch 2.11, rocprofv3 counter collection
  and kernel trace hung on any process that imports torch (torch's preload of amd_comgr aborts under the
  profiler): count on a plain HIP executable, or launch without that preload.
- rocprofv3 1.3.5's kernel-trace `VGPR_Count` is right up to 128 architectural VGPRs and wrong above: 129 read
  4, 160 read 32, 200 read 72 and 256 read 128, the kernel's accum offset modulo 128 *(field, E44)*.
  `VGPR_Count + Accum_VGPR_Count` equalled the allocation (`.amdhsa_next_free_vgpr` rounded up to 8) in all 16
  kernels read, and `Accum_VGPR_Count` is not an AGPR count: it read 64–232 on FlyDSL GEMMs that use no AGPRs.
  Read registers from the kernel descriptor (`mainloop.md` §10): `.amdhsa_accum_offset` for the architectural
  VGPRs, `.amdhsa_next_free_vgpr` for the allocation that sets occupancy. Not from the metadata `.vgpr_count`:
  on a FlyDSL bf16 GEMM N=1024, K=7168 it read 32 against `.amdhsa_next_free_vgpr` 257 (264 allocated, one wave
  per SIMD), on a FlyDSL GEMM N=1536, K=7168 44 and 112 against 169 *(field, E44)*. On another rocprofv3, check
  one kernel above 128 VGPRs against its descriptor first.
- `MfmaUtil` (`SQ_VALU_MFMA_BUSY_CYCLES` over `GRBM_GUI_ACTIVE`·SIMDs) differs between kernels only through time
  and MFMA kind. Busy cycles per MFMA are fixed by the instruction on gfx950 (rocprofv3 1.3.5): 16 for 16x16x32
  bf16 and fp8, 32 for 32x32x16 bf16 and for 16x16x128 f8f6f4, plain or MX-scaled, at 1, 2 and 4 waves per SIMD
  and on a dependent chain *(field, E46)*. At a fixed instruction mix, MfmaUtil's ratio between wave counts was
  within 0.2–1.9% of the inverse `GRBM_GUI_ACTIVE` ratio in all 12 comparisons: it is the time ratio and adds
  nothing. Between kernels with different MFMA kinds, an equal `SQ_INSTS_MFMA` can mean 2× different busy
  cycles. Before comparing MfmaUtil, divide busy cycles by `SQ_INSTS_MFMA` in each kernel; if the quotients
  differ, compare time per K iteration instead. Its absolute value also follows the issue pattern: four
  independent 16x16x32 bf16 accumulators reached 72% at 1 wave per SIMD and 82–84% at 2–4 waves, one dependent
  chain 29% at 1 wave, while 32x32x16 and 16x16x128 reached 90–92% at 1 wave *(field, E46)*.
- `SQ_LEVEL_WAVES` and `SQ_ACCUM_PREV_HIRES` requested directly read 0 in every dispatch with rocprofv3 1.3.5 on
  gfx950 (five microbenchmarks, each counter alone or both in one pass, while `SQ_WAVES` matched the launch)
  *(field, E47)*. The derived counters built on them do read. `VmemLatency` matched a dependent global-load
  chase within 3% (1397 against 1430 cycles per step). `LdsLatency` (39.6 cycles) is the issue-to-data latency,
  below the 61 cycles of a dependent LDS chain's step. `MeanOccupancyPerCU` is `OccupancyPercent` × 32 / 100 and
  read 10–26% below the waves resident by construction (3.61 for 4, 11.9 for 16): use it to compare kernels, and
  take the occupancy limit from the kernel descriptor (VGPRs, LDS). To separate `vmcnt` waits from barrier
  waits, use probes or an ATT trace.
- In a rocprofv3 1.3.5 ATT trace, the wait for a load's data is charged to the `s_waitcnt` that guards it, never
  to the MFMA that consumes it: a global load before its MFMA put 99.99% of the loop's stall on
  `s_waitcnt vmcnt(0)` and 0.0% on the MFMA, a `ds_read_b128` 61.3% on `s_waitcnt lgkmcnt(0)` and 0.01% on the
  MFMA *(field, E45)*. A wait on an MFMA's own result is charged to the hazard `s_nop` before the instruction
  that reads it (38.6% of that LDS loop's stall; 100% of a dependent MFMA chain's at 1 wave per SIMD). Stall on
  the MFMAs themselves appeared only with the matrix pipe busy: 50% of stall at MfmaUtil 72%, 83% at 84%, none at
  29% *(field, E45)*. So a large MFMA share next to a small `s_waitcnt` share points to a busy matrix pipe, not
  to hidden memory latency. Count the `s_nop` share with it: a dependent chain at 4 waves per SIMD kept the pipe
  87% busy and showed 25% of its stall on MFMAs, 75% on `s_nop`. Measured on hipcc microbenchmarks.
- **Do not trust an arm's first read at a single repetition.** *(field, E39)* On an attention kernel such a read was
  +15% while three normal runs read ±0.2%; that run also dumped its IR, so the two causes are not separated.

In FlyDSL: `../flydsl/gemm.md` § attribution §9.

## Related
`measurement.md` (rulers, null controls, A/B design) · `grid_pricing.md` (rounds,
fixed cost, illegal arm) · `mainloop.md` · `../profile.md` § kernel-trace-analysis

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §2, on a grouped GEMM: **MFMA counts predict exactly; time does not.** *(field, E5, E6)* A paper count of
  1.043478× MFMAs matched `SQ_INSTS_MFMA` to five digits, while the time saved was 50–60% of the proportional
  estimate.
- §2, in an attention backward pass: **an isolated micro-benchmark can flip the sign.** *(field, E7)* A reduce
  kernel's best workgroup shape in isolation lost 0.4% in the full pass. Use micro-benchmarks to discard bad
  options, and pick the winner in the full pipeline.
- §4, on an A6W4 forward GEMM: **rank candidates by what an instruction moves, not by how many you delete.**
  *(field, E14, E15)* Deleting 7.4% of the hot loop's instructions, all SALU and `s_nop`, gained 0%. A (256,384)
  tile that cut global bytes per MAC by 20% raised a six-shape score 5.4%, but it also cut LDS reads per MFMA and,
  on one shape, dispatch rounds; on two tile_m=128 shapes, whose bytes per MAC it also cut, it ran 9.6% and 14.7%
  slower.
- §5, on a grouped FP8 GEMM: in an MFMA-bound loop a high `SQ_WAIT_INST_ANY` is healthy. Idle time is
  `SQ_WAIT_ANY`; read it next to MFMA busy. If `SQ_WAIT_ANY` rises while MFMA busy is unchanged, at the same waves
  per SIMD, expect the change to be slower. *(field, E18)* 31.7% → 50.0% came with −26%. That is one reading: take
  the direction as a hint, and the slope not at all.
- §5, on the same grouped GEMM: **this budget locates changes that keep bytes and instructions identical**, such
  as a different wave → tile assignment, where the memory, LDS and MFMA counters cannot. *(field, E18)* A
  wave-grid change lost 26% with every memory, LDS and MFMA counter bit-identical (§5: four such remaps on bf16
  GEMMs here moved no time).
- §5: **`SQ_ACTIVE_INST_ANY / SQ_WAVE_CYCLES` gates "remove instructions" candidates, per kernel.**
  *(field, E19, E20, E21)* 19% on a two-waves-per-SIMD grouped GEMM left 5× headroom, so removing instructions
  was worth nothing there; 57–60% on one occupancy-1 kernel made it the top lever; another occupancy-1 kernel,
  a grouped GEMM, read 36–41%. Measure it on your kernel. Region markers (`s_setprio`, `sched_barrier`) do not
  count as instructions saved.
- §5: `SQ_WAIT_INST_LDS` near 1% of wave cycles rules out the whole "tune `ds_read` waits / LDS phase" family. It
  says nothing about LDS energy (§4). (§6: that counter counts LDS issue contention, and a low value did not rule
  out exposed LDS latency in a microbenchmark.)
- §8, on an A6W4 GEMM with a fused epilogue: **the register allocator is the constraint.** *(field, E28)* An
  epilogue interleaved into the last chunk's MFMAs did interleave (one MFMA per 29 instructions), but spills went
  0 → 16 and wall time lost 3.6% (peeling the last chunk alone: spills 0 → 5, −2.2%). Dump the ISA and check
  spills before timing.
- §8, on an attention kernel: **at two or more waves per SIMD, moving VALU work between clusters rarely pays.**
  Other waves fill most gaps. *(field, E29)* Moving a row sum into the P·V cluster cost 3.1% and into a memory
  cluster 0.1%; deleting it gained 6.4%. The clusters are not interchangeable, though: count what each cluster's
  MFMAs already cover before moving work into it (`../attention/registers_occupancy.md` §8).
- §8, on an attention kernel: **price a bare VALU chain with a deletion probe before covering it.**
  *(field, E30, E31)* A chain that looked like a bubble was on the critical path: covering it with MFMAs lost
  1.5%, while deleting the scaling step's 32 packed FMAs saved 11.25%. Count `v_exp_f32` at 8 cycles in any
  per-pipe census, as an inline-asm microbenchmark measured it *(field, E32)*.
- §9, on a grouped GEMM: **static ISA size is nearly free; a spill slot is not.** *(field, E38)* Halving a
  whole-loop kernel's static instructions gained 0.2%, and the kernel that gained one spill slot lost 0.30–0.41%
  instead of gaining (about 0.45% per slot, estimated). Removing code can also create a spill, because the
  allocator's input changed.

## Evidence

A FlyDSL version is given only where the cited run, or another round in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. Kernels are the FlyDSL GEMM, grouped GEMM and attention kernels of the tuning runs named on each line;
"attention" and "grouped GEMM" in a claim mark the numbers the card states for another kind of kernel.

- E2 [2026-11, gfx950 (MI355X), torch 2.11 (no FlyDSL kernel), N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] apparent TB/s of torch ops on fp32 buffers (`copy_` billed read + write, `add(out=)` two reads + one write, `sum` and `amax` one read) at 8 MiB / 64 MiB / 512 MiB / 2 GiB, first GPU: `copy_` 3.19 / 5.57 / 5.70 / 5.19; `add(out=)` 4.36 / 6.49 / 6.20 / 5.98; `sum` 0.46 / 2.42 / 5.47 / 5.66; `amax` 0.44 / 2.30 / 5.51 / 5.59; `add(x[1:], x[:-1])` billed as three buffers 4.73 / 8.90 / 9.64 / 9.11, its time over `add(x, z)` 0.915 / 0.733 / 0.649 / 0.657 pooled over the GPUs' runs; control `copy_` against `copy_` 1.000 (torch stream ops, 8 MiB–2 GiB) check: checks/gemm__attribution__01_1_two_probes_that_classify_the_regime_wi/check_1.py
- E5 [2026-07, gfx950, FlyDSL ?, N=?, rocprofv3 PMC] `SQ_INSTS_MFMA` mx/tw = 36,175,872 / 34,668,544 = 1.04348, the paper count 12/11.5 (gpt-oss MXFP8 grouped GEMM NT against the tensorwise fp8 grouped GEMM)
- E6 [2026-07, gfx950, FlyDSL ?, N=?, tuning run score across rounds] the boundary-quadrant skip realized ~50–60% of its proportional time saving in three earlier rounds (same grouped GEMMs)
- E7 [2026-08, gfx950, FlyDSL ?, N=2, isolated sweep against the full-backward harness] the dQ reduce kernel's workgroup (1024,8) won the isolated sweep at 557.2 µs and read 874.94 / 876.02 TF/s in the full backward, −0.4% against (512,2) (gpt-oss fused flash-attention backward)
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, probe as a compile-time parameter in the kernel name, run again on a second GPU] cross-wave fold rendezvous of a bf16 GEMM N=1024, K=7168 at M 4 / 16 / 64 / 128: fold twice with exact fold-back (s1 + s2) × 0.5 over fold once 1.020 / 1.017 / 1.015 / 1.012 pooled over the GPUs' runs, with a 4 GiB allocation before the inputs 1.017 / 1.016 / 1.013 / 1.011 (all ties); µs added by the second fold, first GPU, 0.084 / 0.096 / 0.116 / 0.122; fold removed (no store, barrier or partner reads; wrong output), base over removed 1.030 / 1.023 / 1.016 (tie) / 1.012 (tie), µs saved 0.150 / 0.135 / 0.136 / 0.141; base 5.00 / 5.93 / 8.51 / 11.42 µs, its median across 3 processes and 2 placements within 0.9%; the twice-folded arm's output SNR equal to the base's (47.5–49.0 dB); control 1.000–1.001 (bf16 GEMM N=1024, K=7168, M 4–128) check: checks/gemm__attribution__03_3_additive_probes_do_it_twice_read_the_m/check_2.py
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
- E32 [2026-11, gfx950 (MI355X), hipcc inline asm (no FlyDSL kernel), N=3, `s_memtime` slope over one workgroup on one CU (32 against 64 unrolled bodies, 7 launches per process), run again on a second GPU] cycles per wave64 instruction per SIMD, independent registers, at 1 / 2 / 4 waves per SIMD: `v_exp_f32` 8.01 / 8.00 / 8.01, `v_log_f32` 8.00 / 8.00 / 8.00, `v_rcp_f32` 8.00 / 8.00 / 8.01, `v_sqrt_f32` 7.99 / 8.01 / 8.00, `v_mul_f32` 3.97 (launches 3.28–4.72) / 2.06 / 2.06 (microbenchmark) check: checks/gemm__attribution__08_8_upper_bounds_for_hide_it_under_the_mfm/check_1.py
- E38 [2026-09, gfx950, FlyDSL 0.2.2, N=7, palindrome, two arms] removing the duplicate tile bodies that never run (ISA −49%): gate_up +0.23% / +0.15% (7/7 draws), down −0.41% / −0.30% (0/7) with `vgpr_spill_count` 0 → 1; the round derives "+0.2% per halving, ≈ −0.45% per spill slot" (gpt-oss fp8 per-tensor grouped wgrad, occupancy 1, 4 waves)
- E39 [2026-09, gfx950, FlyDSL 0.3.2, N=3, same-process probe] an arm's first read under `FLYDSL_DUMP_IR=1` and `REPS=1`: +15.44%; three normal re-runs ±0.2%; the read had both the IR dump on and a single repetition, so it does not tell which of the two caused the gap (sparse-MLA decode producer)
- E40 [2026-11, gfx950 (MI355X), hipcc inline asm (no FlyDSL kernel), N=3, `s_memtime` slope over one workgroup on one CU (32 against 64 unrolled bodies, 7 launches per process) and rocprofv3 1.3.5 PMC on a plain executable, run again on a second GPU] cycles per MFMA, srcC-dependent or 4 independent accumulators: 16x16x32 bf16 16.0, 32x32x16 bf16 32.0, 16x16x16 bf16 16.0, 16x16x128 f8f6f4 fp8 × fp8 32.0, fp6 × fp4 16.0, fp4 × fp4 16.0; with k VALU after each MFMA: 16x16x32 2 mul 16.0, 3 mul 20.0, 4 mul 24.0, 1 exp 16.0, 2 exp 24.0 (shadow 8.0); 32x32x16 6 mul 32.0, 7 mul 36.0, 3 exp 32.0, 4 exp 40.0 (shadow 24.0); 16x16x16 3 mul 16.0, 4 mul 20.0, 2 exp 20.0 (shadow 12.0); f8f6f4 fp8 5 mul 32.0, 6 mul 36.0, 2 exp 32.0, 3 exp 36.0 (shadow 20.0); fp6 × fp4 and fp4 × fp4 2 mul 16.0, 3 mul 20.0, 2 exp 24.0 (shadow 8.0); with a second VALU wave on the SIMD, 4 mul in total per 16x16x32 MFMA 24.4; `SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` 16 / 32 / 16 / 32 / 16 / 16, and 130775 for 16x16x32 bf16 with another process's MFMAs on the GPU; one `asm` statement per instruction inserted `s_nop 0` (`v_mul_f32` 4.25, 16x16x32 + 2 mul 17); control 1.000 (microbenchmark) check: checks/gemm__attribution__08_8_upper_bounds_for_hide_it_under_the_mfm/check_1.py
- E42 [2026-11, gfx950 (MI355X), Triton 3.8.0 (no FlyDSL kernel), N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] dependent pointer chase over a random int32 table, bf16 MFMAs (`tl.dot` 16×32×16) on one accumulator between a load and the next, one-wave workgroups, grid 1024 × waves per SIMD, total steps fixed; 72 / 80 / 192 / 256 `v_mfma` in the ISA for 8 / 16 / 64 / 256 MFMAs per step; time ratios pooled over the GPUs' runs: 1 GiB table, 64 gathers per wave, 2 waves/SIMD, 16 / 64 / 256 over 8 MFMAs per step 1.004 (tie) / 1.020 / 2.761; 8 waves/SIMD, 16 and 64 over 8 1.000 and 1.004 (ties); 2 MiB table, 2 waves/SIMD, 16 and 64 over 8 1.097 and 3.136; one miss per wave, 16 over 8 1.280; time at 1 / 4 / 8 waves/SIMD over 2: 64 gathers per wave 0.939 / 1.032 / 1.045, one miss per wave 1.740 / 0.629 / 0.424; control 1.000, 2341 µs at 1 GiB, 2 waves/SIMD, 8 MFMAs per step on the first GPU (microbenchmark) check: checks/gemm__attribution__01_1_two_probes_that_classify_the_regime_wi/check_2.py
- E43 [2026-11, gfx950 (MI355X), hipcc inline asm (no FlyDSL kernel), rocprofv3 1.3.5, N=3, paired CUDA-graph replay times with the cache flushed before each call, counters by rocprofv3 PMC on the same source built as a plain executable, run again on a second GPU] loop of R conflict-free `ds_read_b128`, `s_waitcnt lgkmcnt(0)`, M dependent `v_mfma_f32_16x16x32_bf16`, 1 or 8 waves/SIMD, optional `s_sleep 32`; full over halved reads pooled over the GPUs' runs, with `SQ_WAIT_INST_LDS / SQ_WAVE_CYCLES`: 8 waves/SIMD R 8 → 4 at M 2 1.920 (0.495), R 2 → 1 at M 16 1.014 (tie, 0.0037), at M 8 0.987 (tie, 0.0084); 1 wave/SIMD 1.038 (0.0029, `SQ_WAIT_ANY` 0.326), 1.168 (0.0008, 0.331), 1.257 (0.0012, 0.378); `SQ_LDS_IDX_ACTIVE` 4 per `ds_read_b128`, busy 16 per MFMA; `SQ_LDS_IDX_ACTIVE / SQ_VALU_MFMA_BUSY_CYCLES` 1.002 at port loads 0.999, 0.461 and 0.483, 0.5025 at 0.957 and 0.251; `LdsUtil` (`SQ_LDS_IDX_ACTIVE / (GRBM_GUI_ACTIVE / 8 × 256)`) 0.864 at 0.999, 0.403 at 0.461, 0.381 at 0.483, rank correlation with port load 0.991 over 14 loops (0.815 for the mix ratio); control 1.000 (microbenchmark, no bank conflicts) check: checks/gemm__attribution__06_6_lds_latency_bandwidth_or_neither/check_1.py
- E44 [2026-11, gfx950 (MI355X), rocprofv3 1.3.5, hipcc and FlyDSL 0.5.0, N=3, kernel-trace CSV against the kernel descriptor, run again on a second GPU] `VGPR_Count` / `Accum_VGPR_Count` on hipcc test kernels without AGPRs: correct at 24–128 VGPRs (Accum 0–4), 129 → 4 / 132, 160 → 32 / 128, 200 → 72 / 128, 256 → 128 / 128; with AGPRs 64 + 64 → 64 / 64, 128 + 128 → 128 / 128, 256 + 256 → 128 / 384; FlyDSL GEMMs: N=1536, K=7168 108 / 260 (256 AGPRs), 112 / 64 and 44 / 132 (no AGPRs, 176 allocated); N=1024, K=7168 32 / 232 (no AGPRs, 264 allocated); the sum equal to `.amdhsa_next_free_vgpr` rounded up to 8 in all 16 kernels; metadata `.vgpr_count` 32 against `.amdhsa_next_free_vgpr` 257 (N=1024, K=7168) and 44 and 112 against 169 (N=1536, K=7168) (test kernels and FlyDSL GEMMs) check: checks/gemm__attribution__09_9_readings_you_cannot_trust/check_1.py
- E45 [2026-11, gfx950 (MI355X), rocprofv3 1.3.5 ATT on one CU, hipcc (no FlyDSL kernel), N=3 (6 traced dispatches per kernel), run again on a second GPU] share of the loop's stall cycles: global load then its MFMA, `s_waitcnt vmcnt(0)` 99.99%, MFMA 0.0%; `ds_read_b128` then its MFMA, `s_waitcnt lgkmcnt(0)` 61.3%, hazard `s_nop` 38.6%, MFMA 0.01%; independent 16x16x32 bf16 MFMAs, MFMA 50.0% / `s_nop` 50.0% at 1 wave/SIMD (MfmaUtil 72%), 83.2% / 16.8% at 4 (84%); one dependent chain, `s_nop` 100% at 1 wave/SIMD (MfmaUtil 29%), MFMA 25% / `s_nop` 75% at 4 (87%) (microbenchmarks) check: checks/gemm__attribution__09_9_readings_you_cannot_trust/check_4.py
- E46 [2026-11, gfx950 (MI355X), hipcc (no FlyDSL kernel), rocprofv3 1.3.5, N=3 (9 profiled dispatches per arm), run again on a second GPU] MFMA loops of 16384 MFMAs per SIMD, 256 blocks of 4 × w waves, at w = 1 / 2 / 4 waves/SIMD: `SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` 16 for 16x16x32 bf16 (4 accumulators and one dependent chain) and 16x16x32 fp8, 32 for 32x32x16 bf16, 16x16x128 f8f6f4 and its MX-scaled form, at every w; MfmaUtil 71.5 / 81.7 / 83.8% (16x16x32 bf16, 4 accumulators), 29.4 / 52.8 / 87.0% (one dependent chain), 72.4 / 81.8 / 84.6% (fp8), 90.4 / 90.2 / 90.2% (32x32x16), 91.8 / 91.8 / 92.0% (f8f6f4), 88.9 / 90.7 / 90.7% (MX-scaled); MfmaUtil ratio over the inverse `GRBM_GUI_ACTIVE` ratio 0.981–1.005 in all 12 comparisons (microbenchmark) check: checks/gemm__attribution__09_9_readings_you_cannot_trust/check_2.py
- E47 [2026-11, gfx950 (MI355X), rocprofv3 1.3.5, hipcc (no FlyDSL kernel), N=3 (9 dispatches per kernel and counter set), run again on a second GPU] `SQ_LEVEL_WAVES` alone, `SQ_ACCUM_PREV_HIRES` alone and both in one pass read 0 in every dispatch of five kernels while `SQ_WAVES` matched the launch; `MeanOccupancyPerCU` 3.61 at 4 resident waves, 11.9 at 16, 0.91 and 0.88 at 1, equal to `OccupancyPercent` × 32 / 100; `VmemLatency` 1397 cycles on a dependent global chase whose step is 1430 cycles by `s_memtime`; `LdsLatency` 39.6 cycles on a dependent LDS chase whose step is 61 cycles (microbenchmarks) check: checks/gemm__attribution__09_9_readings_you_cannot_trust/check_3.py
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] bf16 GEMM N=3072, K=1024, LDS-DMA ring, one tile per workgroup, one round of workgroups on 256 CUs at every M, 16 K steps per tile (ring loop of 4 / 3 / 3 stages at M 512 / 1024 / 2048, unrolled three-stage loop at M 4096 and up), probes on the main-loop fills only; base time over arm pooled over the GPUs' runs at M 512 / 1024 / 2048 / 4096 / 8192 / 16384: drop 1.145 / 1.182 / 1.126 / 1.111 / 1.119 / 1.099; alias (every fill reading the tile's first K block) 1.048 / 1.119 / 1.042 / 1.019 (tie) / 1.020 / 0.987 (tie); alias saving over drop saving, first GPU, 0.34 / 0.67 / 0.45 / 0.19 / 0.19 / −0.16; one more ring stage (M 512–2048) 0.984 (tie) / 0.962 / 0.933; base 6.83 / 9.10 / 13.71 / 21.85 / 41.61 / 77.70 µs on the first GPU; probe outputs below 20 dB SNR against the base's ~90 dB (the arms compiled in); control 1.000 (bf16 GEMM N=3072, K=1024, M 512–16384) check: checks/gemm__attribution__02_2_subtractive_probes_remove_a_part_read_/check_1.py
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] split-K bf16 GEMM N=896, K=7168 (B 12.8 MB, above the 4 MiB L2), K split 4 or 8, shared LDS ring, probes on the main-loop fills only; base time over arm pooled over the GPUs' runs at M 8 / 32 / 64 / 128 / 256: drop 1.027 / 1.171 / 1.079 / 1.167 / 1.299; alias (fills reading the split's first line) 1.027 / 1.115 / 1.047 / 1.121 / 1.200; drop against alias at M 8 1.000 (tie); alias saving over drop saving, first GPU, 0.77 / 0.62 / 0.76 / 0.73 at M 32–256; ring two lines deeper (M 32–256) 0.998 (tie) / 0.956 / 0.987 (tie) / 0.992 (tie); base 4.63 / 5.37 / 7.08 / 8.21 / 11.80 µs on the first GPU; control 1.000 (split-K bf16 GEMM N=896, K=7168, M 8–256) check: checks/gemm__attribution__02_2_subtractive_probes_remove_a_part_read_/check_2.py
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, a CUDA graph of back-to-back calls replayed in 11 s blocks with no cache flush, time per replay from events, GFX clock (mean of the 8 XCDs) and socket power sampled every 20 ms, the first 4 s of each block dropped, run again on a second GPU] bf16 GEMM N=3072, K=1024 (LDS-DMA ring) on random inputs unless noted; full kernel over arm pooled over the GPUs' runs, wall and cycles (wall × clock), at M 2048 / 16384: no A/B DMA wall 1.198 / 1.247, cycles 1.113 / 1.105; no K-loop `s_waitcnt` + `s_barrier` wall 1.018 / 1.006 (ties), cycles 1.043 / 1.025; both removed wall 1.231 / 1.205, cycles 1.167 / 1.125; zero inputs at M 512 / 2048 / 16384 wall 1.036 / 1.207 / 1.323, cycles 1.007 (tie) / 1.022 / 1.005 (tie); clock and power under load, first GPU: full kernel 2354 / 2060 / 1856 MHz at 1181 / 1358 / 1388 W; zero inputs 2392 / 2389 / 2388 MHz at 767 / 950 / 1027 W; no DMA 2200 and 2081 MHz (M 2048, 16384), no barriers 2013 and 1831, both 1973 at M 16384 and 2163 at M 2048; the no-DMA arms read stale LDS (output 1e26 / NaN at M 16384) (bf16 GEMM N=3072, K=1024, M 512–16384) check: checks/gemm__attribution__04_4_at_the_power_cap_price_in_watts_not_in/check_1.py
- E51 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] same kernel, one call per replay: random over zero inputs 1.061 / 1.113 / 1.186 at M 512 / 2048 / 16384; full kernel over no A/B DMA 1.342 / 1.209 at M 2048 / 16384, over no K-loop barriers 1.012 / 1.002 (ties), over both removed 1.405 / 1.226; control 1.000 (bf16 GEMM N=3072, K=1024) check: checks/gemm__attribution__04_4_at_the_power_cap_price_in_watts_not_in/check_1.py
- E52 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] bf16 GEMMs N=3072, K=1024, every arm's output SNR equal to the base's; ratios pooled over the GPUs' runs: four-wave kernel (2×2 waves, 1 wave/SIMD), column-major over row-major wave order at M 512 / 1024 / 2048 / 4096 / 8192 0.9995 / 1.0005 / 1.0023 / 0.9986 / 0.9994; full-tile kernel, column-major tiled-MMA wave layout at M 512 / 1024 1.0010 / 1.0003; eight-wave half-tile ping-pong kernel (2 waves/SIMD), SIMD partners on different N columns at M 2048 / 4096 / 8192 / 16384 0.9999 / 1.0019 / 1.0011 / 1.0003 (all ties); 4×1 over 2×2 wave grid (other fragments, other LDS reads) 1.0495 at M 2048, 1.0195 (tie) at M 4096; control 0.9999 (bf16 GEMMs N=3072, K=1024, M 512–16384) check: checks/gemm__attribution__05_5_the_wave_cycle_budget/check_1.py
