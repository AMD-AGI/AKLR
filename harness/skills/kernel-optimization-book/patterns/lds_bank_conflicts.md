---
title: "LDS bank conflicts and LDS-side stalls"
kind: pattern
signals: ["SQ_LDS_BANK_CONFLICT above the hand-computed floor", "stall on the ds_read / ds_write instructions themselves",
  "s_waitcnt lgkmcnt(0) stall right after a ds_write", "SQ_WAIT_INST_LDS", "SQ_LDS_IDX_ACTIVE",
  "ds_read2_b32 where a ds_read_b128 was meant"]
ops: [gemm]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 on two GPUs for cause 4, the swizzle and the wave split; the rest is read from source and the linked pages"
sources:
  - cases/kda_chunked_flydsl.md
---

# LDS bank conflicts and LDS-side stalls

## Symptom

- `SQ_LDS_BANK_CONFLICT` above the floor computed by hand for the access pattern, not zero (`gemm/datapath.md` §3).
- In the ATT trace, stall on the `ds_read_*` / `ds_write_*` instructions themselves (S2), or on `s_waitcnt lgkmcnt(0)`
  right after a `ds_write` (S3). `ds_read2` offsets that are multiples of 64 are not a conflict on gfx950, although
  FlyDSL's lds-optimization skill lists them as one (S4; `../flydsl/guides.md` § lds-optimization).
- A high `SQ_WAIT_INST_LDS` share of the wave-cycle budget (`gemm/attribution.md` §6).

## Likely causes

1. **Timing, not layout.** A bank conflict inflates the `lgkmcnt` wait after a `ds_write` just as a short write-to-read
   distance does: check the `ds_*` rows and `SQ_LDS_BANK_CONFLICT` before changing the distance (`gemm/datapath.md`
   §3, §4).
2. **Layout.** On gfx950 `b64`/`b128` reads see 64 banks, bank = `(byte_addr / 4) mod 64`, but `ds_read_b32` and all
   LDS writes conflict as on 32 banks: on `b32` accesses a lane stride of `s` dwords is a `gcd(s, 32)`-way conflict,
   so a 128-byte row stride and its multiples cost 32-way in a HIP microbenchmark; `ds_write_b64` serves 16 lanes a
   pass, so there it is `gcd(s, 32)/2`-way (a 4-dword stride 2-way, 32 and 64 dwords alike) (`gemm/datapath.md` §3; `../hardware/gfx950/memory_and_sync.md` §4.2;
   `../flydsl/kernels/flydsl_authoring_method.md`). An XOR inside a vector scrambles its lanes.
3. **Not LDS:** `lgkmcnt` also counts scalar loads; keep `s_load`s out of that window (`gemm/datapath.md` §4).
4. **Co-resident wave mapping.** With 8 waves, waves w and w + 4 share a SIMD, so the `wave_id → (wave_m, wave_n)`
   bijection decides whether they read the same A or B fragment. On memory- or mixed-bound bf16 GEMMs it was a free
   choice (≤ 0.30% at 7 places) *(field, E2)* *(field, E3)*; on one grouped fp8 kernel no test case covers, the
   pairing on the same fragment of the heavier operand ran ~25% slower with only `SQ_WAIT_ANY / SQ_WAVE_CYCLES` moving
   (`gemm/schedule_and_locality.md` §1); the cause is not established. Near the MFMA bound or on an fp8 grouped
   kernel, write both bijections, state the mapping explicitly, and time them.
5. **Capacity:** LDS per workgroup caps occupancy.
6. **Split reads:** `ds_read2_b32`/`ds_read2_b64` where a `ds_read_b128` was meant: the 16-byte load was declared only 4-
   or 8-byte aligned; declare 16 (`../flydsl/language/limits.md`).

## Rule out first

- **A wait count is not a bound.** Co-resident waves can hide `SQ_WAIT_INST_LDS`; decide with a halve-the-reads probe.
  `SQ_LDS_IDX_ACTIVE` over `SQ_VALU_MFMA_BUSY_CYCLES` is only the instruction mix; over CU-cycles it tracked the port load in a HIP
  microbenchmark (`gemm/attribution.md` §6). Zero conflicts is not a speedup.
- **The floor's lane phases** for `b64` / `b128` are `gemm/datapath.md`'s, not the ISA's.
- **LDS placement.** Reordering `@fx.struct` fields moves only fields of equal size: read `group_segment_fixed_size`
  first (`../flydsl/gemm.md`; `gemm/correctness.md`).

## Candidate techniques

- **XOR swizzle on 16-byte slots**, one key function for writer and reader (`gemm/datapath.md` §2). Build it first: on
  a four-wave bf16 LDS-ring GEMM (key `row % 8`; N 3072, K 1024 and 4096, M 512–4096) turning it off cost 1.11–1.33× *(field, E4)*. A different swizzle is
  not automatically better: race it.
- **More write-to-read distance** for cause 1 (`../flydsl/guides.md` § lds-optimization, Method 3; S20); with little
  VGPR headroom moving the write paid where inserting work lost on one register-full kernel (`gemm/schedule_and_locality.md` §5): race both.
- **Padding** when a small stride bump removes the conflict (`gemm/datapath.md` §3; Method 2), by whole 16-byte slots
  to keep `b64`/`b128` alignment; for column-wise MFMA fragment reads the swizzle is easier.
- **A wave term in the transpose-read key** when a per-wave chunk stride puts every wave on the same banks
  (`gemm/datapath.md` §2); change a transpose read and its LDS layout together (`gemm/datapath.md` §9).
- **2×2 against 4×1 waves**: 2×2 issues fewer LDS reads per MAC (`gemm/mainloop.md` §1), but that does not decide
  the race: on the same GEMM 4×1 won at M 1024 (2×2 took 1.22× at K 1024) and 2×2 at M 2048, K 1024, other knobs tuned for the shipped split *(field, E5)*.
  Race the splits at your tile and K, retuning other knobs with each.
- Attention's transposed reads and why their conflict counters mislead: `attention/lds.md` §4–6, §9.

## Evidence

- E2 [2026-11, gfx950 (MI355X), HIP (hipcc), N=3, graph timer with the cache flushed, run again on a second GPU] 8 waves, SIMD pair w, w + 4 sharing the B fragment over sharing the A fragment (shipped): time ratio 1.0011 at M 128, 1.0016 at M 192, 1.0025 at M 256 (N 25256, K 8192, 4×2 waves, 2-4 A against 7 B fragments per wave); 0.9998 at M 40, 1.0000 at M 64 (N 62080, K 4096, 2×4 waves, 2 against 2): no difference at any place; control (same arm twice) 0.9995; outputs bit-identical (weight-streaming bf16 GEMM, A and B DMA'd into LDS rings) check: checks/patterns__lds_bank_conflicts__01_likely_causes/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 8 waves 4×2, SIMD pair sharing the B fragment (shipped) over sharing the A fragment: time ratio 0.9970 at M 256 (split-K 8), 1.0000 at M 512 (split-K 4): no difference; control 0.9997 (bf16 split-K GEMM, 256×192 tile, 4 A against 6 B fragments per wave, N 6144, K 16384) check: checks/patterns__lds_bank_conflicts__01_likely_causes/check_2.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] no swizzle over XOR swizzle on 16-byte slots (key `row % 8`, same on the DMA writer and the fragment reader), time ratio: K 1024 M 512 1.305 (9.012 against 6.888 µs), M 1024 1.327 (12.127 against 9.142 µs), M 2048 1.215, M 4096 1.112; K 4096 M 512 1.241, M 1024 1.290, M 2048 1.188, M 4096 1.114; controls within 0.07% (four-wave bf16 GEMM, A and B through an LDS ring by `buffer_load … lds`, N 3072, 2×2 waves, 4×1 at M 1024) check: checks/patterns__lds_bank_conflicts__03_candidate_techniques/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 4×1 over 2×2 wave split, time ratio: K 1024 M 512 1.046, M 1024 0.819 (9.142 against 11.168 µs; 128×96 tile), M 2048 1.052, M 4096 1.019 (tie); K 4096 M 512 1.010 (tie), M 1024 0.944, M 2048 1.036, M 4096 1.019 (tie); other knobs those tuned for the shipped split at each M (four-wave bf16 GEMM, A and B through an LDS ring, N 3072) check: checks/patterns__lds_bank_conflicts__03_candidate_techniques/check_1.py
- S2 ROCm/FlyDSL@dd8373349:.claude/skills/lds-optimization/SKILL.md:143 Type A bank conflicts: high stall on ds_read/ds_write themselves
- S3 ROCm/FlyDSL@dd8373349:.claude/skills/lds-optimization/SKILL.md:157 Type B write-read latency exposed: lgkmcnt(0) stall after ds_write
- S4 ROCm/FlyDSL@dd8373349:.claude/skills/lds-optimization/SKILL.md:155 gfx950: ds_read2 offsets that are multiples of 64 hit the same bank
- S20 ROCm/FlyDSL@dd8373349:.claude/skills/lds-optimization/SKILL.md:384 Method 3: increase write-read distance
