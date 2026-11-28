---
title: "Memory-bound: the kernel is limited by global memory traffic"
kind: pattern
signals: ["bytes moved / wall time near the stream bandwidth measured on the same box",
  "wall time unchanged when MFMA work is added (compute-additivity probe)",
  "s_waitcnt vmcnt(0) in front of the MFMAs", "VMEM-load stalls (hotspot_analyzer.py)", "MemUnitStalled"]
ops: [gemm, moe, fused_moe, grouped_gemm, attention]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (graph timer with the cache flushed, every check run again on a second GPU; E3 N=2); the first bullet of § Symptom and the warm-ruler bullet of § Rule out first rest on field records E2 and E4, each with its N under Evidence
---

# Memory-bound: limited by global memory traffic

## Symptom

- Bytes moved / wall time is near the stream bandwidth measured on the same box with the kernel's own read/write ratio
  (S1, S15); a rate above that ceiling means caches serve part of the traffic and the kernel is not at the HBM limit
  (S2). A copy ceiling does not judge a read-only kernel: on MI355X a cold read-only HIP stream with no L2 hits ran
  1.13–1.23× a 1:1 copy in steady state *(field, E2)*.
- MFMA work added with no extra traffic leaves wall time unchanged: compute is hidden (S3).
- The trace shows `s_waitcnt vmcnt(0)` in front of the MFMAs (S4), or `VMEM-load` stalls dominating at a high
  per-load rate (S5). A probe that deletes the hot loop's `ds_read`s and MFMAs (wrong output by design) is a
  diagnostic: it moved an M=8 o_proj (K=16384) less than its baseline spread, and short-K kernels at m 64–128 by much
  more; unless it keeps the loads live and the schedule fixed it bounds neither the memory nor the compute share (S6).
- How near is near: on an fp8 × MXFP4 fused MoE (model dim 3584, top-16 of 896 experts), FlyDSL kernels at 32–112
  tokens read the weights of the experts their routes touch at 6.23–6.44 TB/s, 1.05–1.13× faster than aiter, which
  read them at 5.53–6.08 TB/s *(field, E1)*: with all 896 experts local 6.27–6.42 TB/s (390–780 touched, 1.05–1.08×),
  with 112 of 896 local 6.23–6.44 TB/s (53–90 touched, 1.10–1.13×). The all-local kernels' output differed from
  aiter's in that test (SNR −3 dB; the 112-local kernel agreed at 46 dB), so their rates are not yet a target. Count
  the bytes of the touched experts only, from the routes themselves (§ Rule out first).
- A roof is only as high as the reader that measures it. On MI355X a HIP read-only kernel over the touched experts'
  bytes (random top-16 routes, pools laid out as above, 32–112 tokens) read 6.42–6.68 TB/s with non-temporal loads
  and 5.84–5.96 TB/s with ordinary ones, 1.10–1.12× apart, when each workgroup read one expert with 4 × 16 B loads in
  flight a thread; a flat expert × chunk grid with one load per iteration read 5.80–5.89 and 5.59–5.70 TB/s, 1.03–1.04×
  apart, a gap small enough to differ by GPU and to be timed at the reader's own shape *(field, E3)*. With all 896
  experts touched (384 tokens) the first reader reached 6.83 and 6.08 TB/s. Against the fastest roof the fused MoE
  kernels above had an estimated 4–5% left at 32 and 112 tokens with all experts local, and none with 112 local at
  112 tokens (kernel 6.44, reader 6.42 TB/s: no difference); every ordinary-load reader, and the flat non-temporal
  one, sits below those kernels and would put them above the HBM limit *(field, E1, E3)*. Build the roof with the
  kernel's own access granularity, loads in flight and load flavor, take the fastest variant, and read a kernel at or
  above it as a roof that is too low.

## Likely causes

1. **Few MACs per operand byte.** Per K element a workgroup moves `tile_m · A_row_bytes + tile_n · B_col_bytes` for
   `tile_m · tile_n` MACs (S7); when the last dispatch round is full, intensity is the limit (S8).
2. **Many lines per instruction.** For data in L2 an instruction costs by the 128 B lines or 64-byte chunks it
   touches and by how its lanes share them, not by its bytes; streaming from HBM, loads cost their total traffic in
   whole 128 B lines, while stores still paid for scattered lines (S9). Operand rows off a 128 B line add lines (S10).
3. **Refetch across XCDs.** L2 is per XCD and workgroup ids go round-robin over the 8 XCDs, so a linear tile order
   spreads tiles that share a panel over all 8 L2s (S11).
4. **Latency or a compiler drain, not bandwidth.** `vmcnt(0)` in front of the MFMAs means either exposed global
   latency or a conservative drain the compiler inserted (S4).
5. **The C store,** when deleting the whole store is the only epilogue ablation that moves the time (S12).

## Rule out first

- **A warm ruler.** A replayed weight stays in the MALL/L2, while a step that touches each weight once finds it cold (S13): rotate an explicit
  number of B copies past the MALL (S14). Price headroom against a ceiling measured with the kernel's own read/write
  ratio (S15), not the datasheet; below about 1 GiB moved, also at the kernel's own byte count: on MI355X HIP streams
  that write peaked at 64–256 MiB, 18–26% above their rate at 1–4 GiB *(field, E4)*.
- **Bytes from a guess.** For a MoE, count the experts the timed inputs' routes touch, not the uniform estimate
  `E_local · (1 − (1 − k/E)^tokens)`: that is the mean over random routings, and one input set scatters around it by
  about `sqrt(E_local · p · (1 − p))` experts (p the touched fraction), so the error is largest with few local experts
  and few tokens. On one seeded input set of a top-16 MoE over 896 experts the count was 2–5% off the estimate at
  32–112 tokens with 112 experts local (93 against 97 at 112 tokens), 0.4–2.2% off with all 896 local, 47% off at 8
  tokens with 112 local (8 against 15) and 5% with 896 local (126 against 120), and exact from 384 tokens, where every
  expert is touched; the floor moves by the same fraction *(field, E8)*.
- **A fixed per-tile cost:** TF/s rising with K is the same curve (S16); fit it (`gemm/grid_pricing.md` §6).
- **An idle grid:** with fewer tiles than CUs, each workgroup walks all of K (S17); see `low_cu_utilization.md`.
- **ATT charging:** an exposed global-load wait is charged to the `s_waitcnt vmcnt` in front of the consumer, not to
  the MFMA that reads the data (S18), so a high MFMA stall next to a small `VMEM-wait` share does not by itself show
  hidden memory latency.

## Candidate techniques

- Widen the tile, with `tile_m : tile_n` set by the operand widths — `gemm/grid_pricing.md` §1, §3 — on
  full rounds of a compute- or feed-bound tile at large M, to a tile that still fills whole rounds (S8, S19). A
  narrower tile where the last round is partial (S20) paid on the backward shapes of an MXFP4 training GEMM and lost
  in every case tried on two bf16 GEMMs at M 256–4096 (`gemm/grid_pricing.md` §1): race it. On a small-M row that
  streams B from HBM, a larger grid lost where split 1 already read B near a plain read of the same bytes and won
  where split 1 read well below that: compare the row with that read first (`gemm/grid_pricing.md` §1,
  `gemm/small_m.md` §2–3, `low_cu_utilization.md`).
- Operand rows on whole 128 B lines — `gemm/datapath.md` §6, §10 — for cause 2 (S10); on a grouped GEMM's LDS DMA
  reads, merging requests paid only where it also cut the lines touched (S21).
- XCD / L2 tile order — `gemm/schedule_and_locality.md` §2 — when co-resident workgroups reuse a slab; once one
  band's operand slice outgrows an XCD's L2, race it against the round-robin: clustering still paid there on one bf16
  GEMM in Triton (S22); judge by wall time and explain with stall counters such as `MemUnitStalled`, not L2 hit rate
  (S23).
- Prefetch, deeper stages — `gemm/datapath.md` §7, `../flydsl/guides.md` § prefetch-data-load — when independent
  work can fill the latency (S24); on one grouped GEMM whose working set thrashed L2 deeper prefetch bought nothing
  (S25). A prefetch that pushes the kernel over a VGPR tier (floor(512 / VGPRs rounded up to 8) waves per SIMD) lowers
  occupancy; whether it then loses is decided by the grid. On a Triton bf16 GEMM (128×128×32 tiles, 4 waves and one
  tile a workgroup; the prefetch a second LDS pipeline stage, `num_stages` 2 against 1, not a register prefetch; the
  VGPR count set by an empty inline asm on the accumulator that clobbers `v<N−1>`, which adds no work to the loop and
  no spills) *(field, E7)*:
  - with no tier crossed (100 → 114 VGPRs, 4 waves) the prefetch won 6.5% and 7.4% at 3072 tiles (12 per CU, K 1024
    and 256), a small 4.6% at K 4096, 1.14× at 768 tiles (3 per CU) and 1.47× at 256 tiles (1 per CU, K 4096);
  - the tier alone (prefetch in both arms, 168 → 184 VGPRs, 3 → 2 waves) took 1.10× and 1.09× the time at 12 tiles per
    CU (K 1024, 256), a small 1.04× at K 4096, 1.25× at 3 tiles per CU, and made no difference at 1 tile per CU;
  - prefetch at 2 waves against none at 3 won 1.05× (8192×6144×1024) and 1.10× (K 4096) at 12 tiles per CU, made no
    difference at K 256 (8 K steps a tile), won 1.47× at 1 tile per CU (2048×2048×4096) and lost 9.5% at 3 tiles per CU
    (4096×3072×1024), where 2 workgroups per CU take two rounds for 3 tiles and 3 take one;
  - prefetch at 3 waves against none at 4 won 1.08–1.47× at K 4096 with 12 tiles per CU and at 3 and 1 tiles per CU,
    and a small 3.1% and 4.5% at 12 tiles per CU with K 256 and 1024.

  Count tiles per CU against the workgroups per CU the new wave count leaves, re-read the VGPR count and spills, and
  time both arms (S26).
- Cache policy on B and on C — `gemm/small_m.md` §6, `gemm/epilogue.md` §5 — a raced
  per-configuration axis whose sign depends on the shape (S27, S28).
- Dense small-M streaming rows — `gemm/small_m.md` §2–3. Workgroups against 256 CUs, and how near split 1 already
  reads B to a plain read of the same bytes (`low_cu_utilization.md`), decide whether split-K pays. On a FlyDSL GEMM at
  m 8, N 6144, K 16384 (B 192 MiB) a no-split strip kernel with 256 workgroups, reading B at 6.40 TB/s, beat the
  32×96-tile split-K path at split 2, 4 and 8 (128, 256, 512 workgroups) by 1.35×, 1.15× and 1.21× *(field, E9)*. On
  that split path more workgroups lost only past one round of 256 CUs (512 against 256 took 1.05× the time at K 16384
  and 1.19× at K 4096, B 48 MiB) and won below it (256 against 128 workgroups 1.18× at K 16384; split-K 8 with 256
  workgroups against split-K 2 with 64, 1.59× at N 1024, K 8192, B 16 MiB, 32 tiles of 32×32) *(field, E9)*.
- The C store — `gemm/epilogue.md` §2 — run its three ablations before changing it (S12).
- Other kernel families: attention gathers, unique lines and the index distribution —
  `attention/split_kv.md` §7; bytes per score and GQA sharer merging —
  `attention/grid_dispatch.md` §9; cache policy on MoE weights when few tiles share an expert's weights —
  `moe/grouped_sorted_tokens.md` §4.

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] touched-expert weight bytes (2,193,408 B an expert at inter 384 with all 896 experts local, 17,547,264 B at inter 3072 with 112 of 896 local) over the kernel's time: all local 6.27 / 6.42 / 6.40 TB/s at 32 / 64 / 112 tokens (390 / 606 / 780 touched), aiter 5.82 / 5.96 / 6.08 TB/s, aiter over the kernel 1.078 / 1.077 / 1.053; 112 local 6.23 / 6.44 TB/s at 40 / 112 tokens (53 / 90 touched), aiter 5.53 / 5.85 TB/s, 1.127 / 1.102; control 1.0004; output SNR against aiter's −3 dB for the all-local kernels, 46 dB for the 112-local kernel (FlyDSL fused MoE against aiter's fused_moe, fp8 activations × MXFP4 weights with E8M0 scales, model dim 3584, top-16 of 896 experts) check: checks/patterns__memory_bound__00_symptom/check_3.py
- E2 [2026-11, gfx950 (MI355X), HIP 7.15, N=7 rounds × 5 calls per cell, rocprofv3 kernel-trace time and hipEvent, a 2 GiB read flush before every call, bandwidth as the slope of time over 2, 4 and 8 GiB] 16 B grid-stride streams: read-only 5.98 TB/s (kernel trace) and 5.95 (hipEvent) at 0.011% L2 hits, the fastest 1:1 copy 4.85 and 5.25: read-only over copy 1.23× and 1.13× (HIP microbenchmark)
- E3 [2026-11, gfx950 (MI355X), HIP (torch 2.11 inline extension), N=2, graph timer with the cache flushed, run again on a second GPU] read-only kernel with 16 B loads over the whole bytes of the experts random top-16 routes touch, pools as E1's; one expert a workgroup row, 4 loads in flight a thread: non-temporal 6.21 / 6.56 / 6.68 / 6.83 TB/s at 8 / 32 / 112 / 384 tokens with all 896 local (116 / 390 / 777 / 896 touched) and 6.42 TB/s at 112 tokens with 112 local (105 touched), ordinary 5.64 / 5.90 / 5.96 / 6.08 and 5.84 TB/s, ordinary over non-temporal time 1.101 / 1.113 / 1.122 / 1.123 and 1.099; flat expert × chunk grid, one load per iteration: ordinary 5.42 / 5.59 / 5.67 / 5.69 and 5.70 TB/s, non-temporal 5.58 / 5.80 / 5.87 / 5.88 and 5.89 TB/s, 1.028 / 1.037 / 1.035 / 1.033 and 1.033; control 1.0001 (HIP read-only microbenchmark written for the test) check: checks/patterns__memory_bound__00_symptom/check_2.py
- E4 [2026-11, gfx950 (MI355X), HIP 7.15, N=7 rounds × 10 calls per cell, rocprofv3 kernel-trace time, a 2 GiB read flush before every call, best of three grid sizes] 16 B grid-stride streams from 32 MiB to 4 GiB: 1:1 copy, 2-read-1-write and write-only peaked at 5.90, 6.13 and 6.14 TB/s at 64–256 MiB and ran 4.81–5.22 TB/s at 1–4 GiB; read-only 5.33–5.71 at every size, 1.10–1.18× the copy at 1–4 GiB (HIP microbenchmark)
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] bf16 GEMM, 128×128×32 tiles, 4 waves a workgroup, `num_stages` 2 (prefetch) against 1, VGPRs set by a placeholder clobber, no spills, outputs > 40 dB against the reference; no prefetch / prefetch time: no tier (100 → 114 VGPRs, 4 waves) 1.065 / 1.046 / 1.074 at 8192×6144 with K 1024 / 4096 / 256 (3072 tiles), 1.140 at 4096×3072×1024 (768 tiles), 1.467 at 2048×2048×4096 (256 tiles); 168 VGPRs no prefetch over 184 VGPRs prefetch (3 → 2 waves) 1.051 / 1.103 / 1.006 (no difference) / 0.913 / 1.467 at the same five shapes; 128 VGPRs no prefetch over 144 VGPRs prefetch (4 → 3 waves) 1.045 / 1.081 / 1.031 / 1.140 / 1.467; prefetch at 168 VGPRs over prefetch at 184 VGPRs 0.910 / 0.961 / 0.919 / 0.802 / 1.000 (no difference); control 0.9996 (Triton bf16 GEMM written for the test, one tile a workgroup, row-major tile order) check: checks/patterns__memory_bound__03_candidate_techniques/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, local experts counted from the seeded timing inputs' routes, uniform estimate checked by 2000 random routings, run again on a second GPU] touched against `E_local · (1 − (1 − k/E)^tokens)`: 112 of 896 local 8 / 51 / 55 / 75 / 93 / 112 against 15.03 / 49.08 / 57.52 / 76.65 / 97.11 / 111.9 at 8 / 32 / 40 / 64 / 112 / 384 tokens; all 896 local 126 / 391 / 450 / 603 / 769 / 894 against 120.3 / 392.6 / 460.2 / 613.2 / 776.9 / 895.1; counts identical in every run (fused MoE timing inputs, top-16 of 896 experts) check: checks/patterns__memory_bound__02_rule_out_first/check_2.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] m 8, N 6144, K 16384 (B 192 MiB): no-split strip kernel, 256 workgroups, 31.4 µs, B at 6.40 TB/s; split-K 2 / 4 / 8 (128 / 256 / 512 workgroups, 32×96 tiles) over it 1.355 / 1.149 / 1.209; split-K 8 over split-K 4 1.052; split-K 2 over split-K 4 1.179; at K 4096 (B 48 MiB) split-K 8 over split-K 4 1.194; at N 1024, K 8192 (B 16 MiB, 32×32 tiles) split-K 2 (64 workgroups) over split-K 8 (256) 1.592; control 1.0000; outputs > 40 dB against the reference (FlyDSL small-M bf16 GEMM, its MFMA-tile split-K path rebuilt per shape) check: checks/patterns__memory_bound__03_candidate_techniques/check_2.py
- S1 gemm/attribution.md:45 apparent byte rate: kernel bytes / wall time vs stream bandwidth on the same box
- S2 gemm/attribution.md:48 a rate above stream bandwidth: caches serve part; not at the HBM limit
- S3 gemm/attribution.md:33 compute additivity: wall time does not move, compute is fully hidden
- S4 gemm/workflow.md:78 `vmcnt(0)` in front of the MFMAs: exposed global latency or a conservative drain
- S5 ROCm/FlyDSL@dd8373349:.claude/skills/kernel-trace-analysis/SKILL.md:336 hotspots dominated by VMEM-load at a high stall rate: memory-bound
- S6 gemm/small_m.md:293 compute-deletion probes are diagnostics, not an upper bound on compute's share
- S7 gemm/grid_pricing.md:212 bytes a workgroup moves per K element against the MACs it produces
- S8 gemm/grid_pricing.md:72 last round full: no idle slot, intensity is the limit, widen
- S9 gemm/datapath.md:203 in L2 an instruction costs by the 128 B lines it touches, or by 64-byte chunks where adjacent instructions read the rest; from HBM, loads cost total traffic only
- S10 gemm/datapath.md:324 keep every operand row on a 128 B line
- S11 gemm/schedule_and_locality.md:60 round-robin ids spread tiles sharing a panel over all 8 L2s
- S12 gemm/epilogue.md:62 only "delete the whole store" moving means the store is byte-bound
- S13 gemm/small_m.md:42 B is cold in decode; a benchmark replaying one weight keeps it in the MALL/L2
- S14 gemm/small_m.md:46 rotate enough distinct copies of B to exceed the MALL, explicit count
- S15 gemm/measurement.md:189 measured ceilings with the kernel's read/write ratio, not the datasheet
- S16 gemm/workflow.md:88 TF/s rising with K is not proof of memory-bound; fixed per-tile cost
- S17 gemm/grid_pricing.md:71 tiles < NCU: every workgroup walks all of K serially
- S18 gemm/attribution.md:209 ATT charges an exposed load wait to the `s_waitcnt`, not to the MFMA that consumes the data
- S19 gemm/grid_pricing.md:222 traffic per MAC is minimized at tile_m : tile_n = B_col_bytes : A_row_bytes
- S20 gemm/grid_pricing.md:73 partial last round: narrow the tile (or split)
- S21 gemm/datapath.md:214 on LDS DMA reads, merging requests paid only where it also cut the lines touched
- S22 gemm/schedule_and_locality.md:98 race the XCD order; the band's L2 footprint alone does not decide it
- S23 gemm/schedule_and_locality.md:129 judge by wall time; explain with stall counters (`MemUnitStalled`), not hit rate
- S24 gemm/datapath.md:244 prefetch pays only when independent work can fill the latency
- S25 gemm/datapath.md:247 prefetch hides latency, not capacity: deeper prefetch bought nothing on one grouped GEMM that thrashed L2
- S26 gemm/datapath.md:258 a prefetch over a register tier lowers occupancy; re-read the counts and time it
- S27 gemm/small_m.md:303 B's cache policy is a raced, per-configuration axis
- S28 gemm/epilogue.md:267 the store cache-policy sign is shape-dependent, race it
