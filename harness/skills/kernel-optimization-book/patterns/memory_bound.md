---
title: "Memory-bound: the kernel is limited by global memory traffic"
kind: pattern
signals: ["bytes moved / wall time near the stream bandwidth measured on the same box",
  "wall time unchanged when MFMA work is added (compute-additivity probe)",
  "s_waitcnt vmcnt(0) in front of the MFMAs", "VMEM-load stalls (hotspot_analyzer.py)", "MemUnitStalled"]
ops: [gemm, moe, fused_moe, grouped_gemm, attention]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (graph timer, cache flushed, second GPU; E3 N=2); E2 and E4 are field records with their N under Evidence
sources:
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/fused_moe_top1_shuffled_16x16_dim4096.md
---

# Memory-bound: limited by global memory traffic

## Symptom

- Bytes moved / wall time is near the stream bandwidth measured on the same box with the kernel's own read/write
  ratio (S1, S15); a rate above it means caches serve part of the traffic (S2). A copy ceiling does not judge a
  read-only kernel: a cold read-only HIP stream ran 1.13–1.23× a 1:1 copy *(field, E2)*.
- MFMA work added with no extra traffic leaves wall time unchanged (S3).
- `s_waitcnt vmcnt(0)` in front of the MFMAs (S4), or `VMEM-load` stalls dominating at a high per-load rate (S5).
  A probe that deletes the hot loop's `ds_read`s and MFMAs is a diagnostic, not a bound on the memory or compute
  share unless it keeps the loads live and the schedule fixed (S6).
- How near is near: on an fp8 × MXFP4 fused MoE (dim 3584, top-16 of 896 experts, 32–112 tokens), FlyDSL kernels
  read the touched experts' weights at 6.23–6.44 TB/s, 1.05–1.13× faster than aiter at 5.53–6.08 TB/s *(field,
  E1)*; the all-local kernels' output differed from aiter's (SNR −3 dB), so their rates are not yet a target.
- A roof is only as high as the reader that measures it. A HIP read-only kernel over the same bytes read 6.42–6.68
  TB/s with non-temporal loads and 4 × 16 B loads in flight a thread, 1.10–1.12× its ordinary-load variant; a flat
  grid with one load per iteration read 5.80–5.89 (non-temporal) and 5.59–5.70 TB/s (ordinary) *(field, E3)*. Against
  the fastest roof the fused MoE kernels had an estimated 4–5% left at 32 and 112 tokens with all experts local, and
  none with 112 local at 112 tokens (6.44 against 6.42 TB/s); every slower reader would put them above the HBM
  limit *(field, E1, E3)*. Build the roof with the kernel's own access granularity, loads in flight and load flavor,
  take the fastest variant, and read a kernel at or above it as a roof too low.

## Likely causes

1. **Few MACs per operand byte.** Per K element a workgroup moves `tile_m · A_row_bytes + tile_n · B_col_bytes` for
   `tile_m · tile_n` MACs (S7); with the last dispatch round full, intensity is the limit (S8).
2. **Many lines per instruction.** In L2 an instruction costs by the 128 B lines or 64-byte chunks it touches; from
   HBM loads cost total traffic in whole lines, scattered stores still pay per line (S9). Rows off a 128 B line add
   lines (S10).
3. **Refetch across XCDs.** Round-robin workgroup ids spread tiles sharing a panel over all 8 per-XCD L2s (S11).
4. **Latency or a compiler drain**: `vmcnt(0)` in front of the MFMAs (S4).
5. **The C store,** when deleting the whole store is the only epilogue ablation that moves the time (S12).

## Rule out first

- **A warm ruler.** A replayed weight stays in the MALL/L2; a step touching it once finds it cold (S13): rotate an
  explicit number of B copies past the MALL (S14). Price headroom against a ceiling with the kernel's read/write
  ratio (S15); below about 1 GiB moved, also at its own byte count: HIP streams that write peaked at 64–256 MiB,
  18–26% above their 1–4 GiB rate *(field, E4)*.
- **Bytes from a guess.** For a MoE, count the experts the timed inputs' routes touch, not the uniform estimate
  `E_local · (1 − (1 − k/E)^tokens)`, which is a mean over routings; one input set scatters by about
  `sqrt(E_local · p · (1 − p))` experts, most with few local experts and few tokens: 47% off at 8 tokens with 112 of
  896 local, 2–5% at 32–112 tokens, exact from 384 *(field, E8)*.
- **A fixed per-tile cost:** TF/s rising with K is the same curve (S16); fit it (`gemm/grid_pricing.md` §6).
- **An idle grid:** fewer tiles than CUs (S17); see `low_cu_utilization.md`.
- **ATT charging:** an exposed load wait is charged to the `s_waitcnt vmcnt`, not the MFMA (S18): a high MFMA stall
  beside a small `VMEM-wait` share does not show hidden memory latency.

## Candidate techniques

- Widen the tile, `tile_m : tile_n` set by the operand widths (`gemm/grid_pricing.md` §1, §3), on full rounds at
  large M, to a tile that still fills whole rounds (S8, S19). A narrower tile for a partial last round (S20) won on
  the backward shapes of an MXFP4 GEMM and lost on two bf16 GEMMs at M 256–4096 (`gemm/grid_pricing.md` §1): race it. On a small-M row streaming B, a
  larger grid lost where split 1 already read B near a plain read of the same bytes and won where it read well below
  it (`gemm/grid_pricing.md` §1,
  `gemm/small_m.md` §2–3, `low_cu_utilization.md`).
- Operand rows on whole 128 B lines (`gemm/datapath.md` §6, §10) for cause 2 (S10); merging LDS DMA requests paid
  only where it also cut lines (S21).
- XCD / L2 tile order (`gemm/schedule_and_locality.md` §2) when co-resident workgroups reuse a slab; race it even
  past one XCD's L2 (S22); judge by wall time, explain with `MemUnitStalled`, not L2 hit rate (S23).
- Prefetch, deeper stages (`gemm/datapath.md` §7, `../flydsl/guides.md` § prefetch-data-load) when independent work
  can fill the latency (S24). Over a VGPR tier (floor(512 / VGPRs rounded
  up to 8) waves per SIMD) the grid decides. On a Triton bf16 GEMM (128×128×32 tiles, a second LDS stage, VGPRs set by a placeholder
  clobber) *(field, E7)*: with no tier crossed prefetch won 6.5–7.4% at 12 tiles per CU (K 1024 and 256) and 1.47× at
  1; the tier alone (3 → 2 waves) cost 1.09–1.10× at 12 tiles per CU (K 1024 and 256) and 1.25× at 3; prefetch at 2 waves against none at 3 won 1.47× at 1
  tile per CU but lost 9.5% at 3, where 2 workgroups per CU take two rounds for 3 tiles. Count tiles per CU against
  the workgroups per CU the new wave count leaves, re-read VGPRs and spills, time both arms (S26).
- Cache policy on B and on C (`gemm/small_m.md` §6, `gemm/epilogue.md` §5): a raced axis whose sign depends on
  the shape (S27, S28).
- Dense small-M streaming rows (`gemm/small_m.md` §2–3): workgroups against 256 CUs, and how near split 1 reads B
  to a plain read, decide split-K. At m 8, N 6144, K 16384 a no-split strip kernel (256 workgroups, B at 6.40 TB/s)
  beat the 32×96-tile split-K path at split 2, 4 and 8 by 1.35×, 1.15× and 1.21×; on the split path more workgroups lost past one round of 256
  CUs and won below it (1.59× at N 1024, K 8192) *(field, E9)*.
- The C store (`gemm/epilogue.md` §2): run its three ablations first (S12).
- Other families: attention gathers, `attention/split_kv.md` §7; bytes per score and GQA sharers,
  `attention/grid_dispatch.md` §9; MoE weight cache policy, `moe/grouped_sorted_tokens.md` §4.

## Evidence

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] touched-expert weight bytes (2,193,408 B an expert at inter 384 with all 896 experts local, 17,547,264 B at inter 3072 with 112 of 896 local) over the kernel's time: all local 6.27 / 6.42 / 6.40 TB/s at 32 / 64 / 112 tokens (390 / 606 / 780 touched), aiter 5.82 / 5.96 / 6.08 TB/s, aiter over the kernel 1.078 / 1.077 / 1.053; 112 local 6.23 / 6.44 TB/s at 40 / 112 tokens (53 / 90 touched), aiter 5.53 / 5.85 TB/s, 1.127 / 1.102; control 1.0004; output SNR against aiter's −3 dB for the all-local kernels, 46 dB for the 112-local kernel (FlyDSL fused MoE against aiter's fused_moe, fp8 activations × MXFP4 weights with E8M0 scales, model dim 3584, top-16 of 896 experts) check: checks/patterns__memory_bound__00_symptom/check_3.py
- E2 [2026-11, gfx950 (MI355X), HIP 7.15, N=7 rounds × 5 calls per cell, rocprofv3 kernel-trace time and hipEvent, a 2 GiB read flush before every call, bandwidth as the slope of time over 2, 4 and 8 GiB] 16 B grid-stride streams: read-only 5.98 TB/s (kernel trace) and 5.95 (hipEvent) at 0.011% L2 hits, the fastest 1:1 copy 4.85 and 5.25: read-only over copy 1.23× and 1.13× (HIP microbenchmark)
- E3 [2026-11, gfx950 (MI355X), HIP (torch 2.11 inline extension), N=2, graph timer with the cache flushed, run again on a second GPU] read-only kernel with 16 B loads over the whole bytes of the experts random top-16 routes touch, pools as E1's; one expert a workgroup row, 4 loads in flight a thread: non-temporal 6.21 / 6.56 / 6.68 / 6.83 TB/s at 8 / 32 / 112 / 384 tokens with all 896 local (116 / 390 / 777 / 896 touched) and 6.42 TB/s at 112 tokens with 112 local (105 touched), ordinary 5.64 / 5.90 / 5.96 / 6.08 and 5.84 TB/s, ordinary over non-temporal time 1.101 / 1.113 / 1.122 / 1.123 and 1.099; flat expert × chunk grid, one load per iteration: ordinary 5.42 / 5.59 / 5.67 / 5.69 and 5.70 TB/s, non-temporal 5.58 / 5.80 / 5.87 / 5.88 and 5.89 TB/s, 1.028 / 1.037 / 1.035 / 1.033 and 1.033; control 1.0001 (HIP read-only microbenchmark written for the test) check: checks/patterns__memory_bound__00_symptom/check_2.py
- E4 [2026-11, gfx950 (MI355X), HIP 7.15, N=7 rounds × 10 calls per cell, rocprofv3 kernel-trace time, a 2 GiB read flush before every call, best of three grid sizes] 16 B grid-stride streams from 32 MiB to 4 GiB: 1:1 copy, 2-read-1-write and write-only peaked at 5.90, 6.13 and 6.14 TB/s at 64–256 MiB and ran 4.81–5.22 TB/s at 1–4 GiB; read-only 5.33–5.71 at every size, 1.10–1.18× the copy at 1–4 GiB (HIP microbenchmark)
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] bf16 GEMM, 128×128×32 tiles, 4 waves a workgroup, `num_stages` 2 (prefetch) against 1, VGPRs set by a placeholder clobber, no spills, outputs > 40 dB against the reference; no prefetch / prefetch time: no tier (100 → 114 VGPRs, 4 waves) 1.065 / 1.046 / 1.074 at 8192×6144 with K 1024 / 4096 / 256 (3072 tiles), 1.140 at 4096×3072×1024 (768 tiles), 1.467 at 2048×2048×4096 (256 tiles); 168 VGPRs no prefetch over 184 VGPRs prefetch (3 → 2 waves) 1.051 / 1.103 / 1.006 (no difference) / 0.913 / 1.467 at the same five shapes; 128 VGPRs no prefetch over 144 VGPRs prefetch (4 → 3 waves) 1.045 / 1.081 / 1.031 / 1.140 / 1.467; prefetch at 168 VGPRs over prefetch at 184 VGPRs 0.910 / 0.961 / 0.919 / 0.802 / 1.000 (no difference); control 0.9996 (Triton bf16 GEMM written for the test, one tile a workgroup, row-major tile order) check: checks/patterns__memory_bound__03_candidate_techniques/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, local experts counted from the seeded timing inputs' routes, uniform estimate checked by 2000 random routings, run again on a second GPU] touched against `E_local · (1 − (1 − k/E)^tokens)`: 112 of 896 local 8 / 51 / 55 / 75 / 93 / 112 against 15.03 / 49.08 / 57.52 / 76.65 / 97.11 / 111.9 at 8 / 32 / 40 / 64 / 112 / 384 tokens; all 896 local 126 / 391 / 450 / 603 / 769 / 894 against 120.3 / 392.6 / 460.2 / 613.2 / 776.9 / 895.1; counts identical in every run (fused MoE timing inputs, top-16 of 896 experts) check: checks/patterns__memory_bound__02_rule_out_first/check_2.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] m 8, N 6144, K 16384 (B 192 MiB): no-split strip kernel, 256 workgroups, 31.4 µs, B at 6.40 TB/s; split-K 2 / 4 / 8 (128 / 256 / 512 workgroups, 32×96 tiles) over it 1.355 / 1.149 / 1.209; split-K 8 over split-K 4 1.052; split-K 2 over split-K 4 1.179; at K 4096 (B 48 MiB) split-K 8 over split-K 4 1.194; at N 1024, K 8192 (B 16 MiB, 32×32 tiles) split-K 2 (64 workgroups) over split-K 8 (256) 1.592; control 1.0000; outputs > 40 dB against the reference (FlyDSL small-M bf16 GEMM, its MFMA-tile split-K path rebuilt per shape) check: checks/patterns__memory_bound__03_candidate_techniques/check_2.py
- S1 gemm/attribution.md:44 apparent byte rate: kernel bytes / wall time vs stream bandwidth on the same box
- S2 gemm/attribution.md:47 a rate above stream bandwidth: caches serve part; not at the HBM limit
- S3 gemm/attribution.md:31 compute additivity: wall time does not move, compute is fully hidden
- S4 gemm/workflow.md:92 `vmcnt(0)` in front of the MFMAs: exposed global latency or a conservative drain
- S5 ROCm/FlyDSL@dd8373349:.claude/skills/kernel-trace-analysis/SKILL.md:336 hotspots dominated by VMEM-load at a high stall rate: memory-bound
- S6 gemm/small_m.md:258 compute-deletion probes are diagnostics, not an upper bound on compute's share
- S7 gemm/grid_pricing.md:185 bytes a workgroup moves per K element against the MACs it produces
- S8 gemm/grid_pricing.md:93 last round full: no idle slot, intensity is the limit, widen
- S9 gemm/datapath.md:164 in L2 an instruction costs by the 128 B lines it touches, or by 64-byte chunks where adjacent instructions read the rest; from HBM, loads cost total traffic only
- S10 gemm/datapath.md:230 keep every operand row on a 128 B line
- S11 gemm/schedule_and_locality.md:79 round-robin ids spread tiles sharing a panel over all 8 L2s
- S12 gemm/epilogue.md:218 only "delete the whole store" moving means the store is byte-bound
- S13 gemm/small_m.md:83 B is cold in decode; a benchmark replaying one weight keeps it in the MALL/L2
- S14 gemm/small_m.md:87 rotate enough distinct copies of B to exceed the MALL, explicit count
- S15 gemm/measurement.md:162 measured ceilings with the kernel's read/write ratio, not the datasheet
- S16 gemm/workflow.md:102 TF/s rising with K is not proof of memory-bound; fixed per-tile cost
- S17 gemm/grid_pricing.md:92 tiles < NCU: every workgroup walks all of K serially
- S18 gemm/attribution.md:191 ATT charges an exposed load wait to the `s_waitcnt`, not to the MFMA that consumes the data
- S19 gemm/grid_pricing.md:194 traffic per MAC is minimized at tile_m : tile_n = B_col_bytes : A_row_bytes
- S20 gemm/grid_pricing.md:94 partial last round: narrow the tile (or split)
- S21 gemm/datapath.md:167 on LDS DMA reads, merging requests paid only where it also cut the lines touched
- S22 gemm/schedule_and_locality.md:103 race the XCD order; the band's L2 footprint alone does not decide it
- S23 gemm/schedule_and_locality.md:245 judge by wall time; explain with stall counters (`MemUnitStalled`), not hit rate
- S24 gemm/datapath.md:180 prefetch pays only when independent work can fill the latency
- S26 gemm/datapath.md:187 a prefetch over a register tier lowers occupancy; re-read the counts and time it
- S27 gemm/small_m.md:267 B's cache policy is a raced, per-configuration axis
- S28 gemm/epilogue.md:145 the store cache-policy sign is shape-dependent, race it
