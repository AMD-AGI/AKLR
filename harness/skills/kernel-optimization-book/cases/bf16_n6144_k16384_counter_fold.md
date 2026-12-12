---
title: "bf16 GEMM, N 6144 × K 16384 at m 1–512 — a column strip of B per workgroup at m ≤ 16; from m 32, K split 4 or 8 ways across workgroups and folded inside the launch by the last split to count in on a counter zeroed in the call"
kind: case
ops: [gemm]
dtypes: [bf16]
regimes: ["M 1-16", "M 32-128", "M 256-512"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=4–6
measured:
  - {metric: "kernel time per size, the fold of this page against an owner-per-slice fold that waits, per-kernel CUDA-graph timer, arms interleaved", value: "43.90 against 37.95 µs at m 128, 33.19 against 32.54 at m 64, within 0.5% at m ≤ 32; 68.6 against 56.2 at m 256, 94.3 against 87.1 at m 512", gpu: MI355X, workload: "N 6144 × K 16384, m 1–128 on one kernel, m 256 and 512 on the other", date: "2026-11"}
  - {metric: "kernel time per size with the counters zeroed in the call against counters kept in state that outlives the call, per-kernel CUDA-graph timer, the two versions interleaved", value: "36.41 against 32.23 µs at m 32, 48.73 against 44.06 at m 128, 98.59 against 94.49 at m 512", gpu: MI355X, workload: "N 6144 × K 16384, m 32, 64, 128, 256, 512", date: "2026-11"}
  - {metric: "NaN in the output of eager calls on streams limited to 64 and 128 CUs, summed over the 3 tries of a case, output against the call alone", value: "this fold none, bit for bit equal; a fold that waits 2,340,864 to 4,276,224", gpu: MI355X, workload: "N 6144 × K 16384, m 256 and 512", date: "2026-11"}
---

# bf16 GEMM at N 6144 × K 16384: K split across workgroups, folded by the last split to count in

Two FlyDSL kernels for `out = a @ b.T` on a 192 MiB weight ("m" is M): one for m 1, 2, 4, …, 128, the other, withdrawn, for m 256
to 4096, FlyDSL code at 256 and 512. At m ≤ 16 each workgroup streams a strip of B over the whole K; from
m 32, K is split 4 or 8 ways and folded inside the launch: each split publishes its packed partial and counts in on
an atomic counter, and the split that finds all others counted adds the planes in split order; no workgroup waits.
[gemm/wait_free_fold](../gemm/wait_free_fold.md) explains the fold step by step on this code; `../gemm/small_m.md` §4
has the split-K rules, §6 the K-start stagger.

| File under `sources/bf16_n6144_k16384_counter_fold/` | Kernel |
|---|---|
| `kernel_1.py` | FlyDSL, N 6144 × K 16384, m 1–128 (8 sizes): column strips at m ≤ 16, split-K with the counter fold from m 32 |

## Applies when

- `a` (m, k) and `b` (n, k) bf16, row-major, not preshuffled, no bias, bf16 `out`; N = 6144, K = 16384.
- The first kernel's tables cover every m up to 128 (an m between sizes takes the next size's row) and send a larger
  m to `torch.matmul`. The second (withdrawn) has a FlyDSL kernel at m 256 and 512 only; m 1024 and 2048 run a fixed hipBLASLt
  solution where installed (else `torch.matmul`), m 4096 `torch.matmul`. Its code is not shown here.
- `bitwise`: every sum of partials adds in a fixed order (wave order in a strip, split order in the fold); atomics act
  on counters only (`../gemm/correctness.md` §8).
- At N 6144 and small M, 256 workgroups need `tile_n` 48 with split 2, 96 with 4 or 192 with 8 (`../gemm/small_m.md`
  §3): these take 96 / 4 at m 32, 64, 192 / 8 at m 128, 256, and two M-blocks of 192 / 4 at m 512.

## Counter-signals

- **m 64–512: the fold costs more than one that waits** (m 256: 68.6 against 56.2 µs, the widest gap *(field, E1)*;
  others in § Result). Its whole read goes through one workgroup (7 planes at m 128), growing with the split count.
  But that waiting fold wrote NaN on CU-limited streams (§ Code 2); a fold that waits is safe only when each wait is
  bounded and a split that runs out hands its share on (`../gemm/wait_free_fold.md` § Counter-signals).
- **m 128: try split 4 on 128×96 tiles** (still 256 workgroups): 43.20–43.32 µs against 47.47–47.61 for the kernel's
  split 8 on 128×192; split 4 on 64×192 read 1.450× and on 128 workgroups 1.242×; unscaled fp16 partials 0.973×
  (only while sums fit fp16); bf16-rounded partials left 9 elements past the bound *(field, E3)*.
- **m 32–512: zeroing the counters is one more kernel per call**, 3.1–4.7 µs (most at m 128, 48.73 against 44.06
  *(field, E2)*). A launch tag in the counter word replaces the zeroing, with the risks of state kept across calls
  (`../gemm/wait_free_fold.md` § How to write it, step 5, and § Cost and risk).
- **Split vs no split is untimed at m 32–512**: time split-K 1 and a fixed-order reduce at each M
  (`../gemm/wait_free_fold.md` § When it applies; M 8 lines: `../gemm/small_m.md` §2, `../patterns/low_cu_utilization.md`).
- **The ordering test does not see every part of the hand-off.** Without the partial stores' `sc0 sc1` every launch
  differed, but without the `vmcnt(0)` before the counter or the fold loads' cache bits none did *(field, E4)*: keep
  what the ISA requires (`../gemm/correctness.md` §3); after a FlyDSL or LLVM upgrade read the ISA and rerun the
  stress test (`../gemm/wait_free_fold.md` § Cost and risk).
- **m 512: the address of B moved the time** from about 93.0 to 102.41 µs in one session (101.85 with the harness's B
  and its own A, 91.17 the other way, single readings), and reversed two K-chunk settings within 2% *(field, E5)*:
  rank such settings over several allocation offsets (`../gemm/measurement.md` §6).

## Mechanism

**m 1–128.** One launch of 256 workgroups. A and B go into LDS by inline-asm `buffer_load_dwordx4 … lds` in
XOR-swizzled 16 B chunks (B `sc0 nt`, A `sc0`) through one ring all waves read, with `s_waitcnt vmcnt(N)` + `s_barrier`
per stage, the DMAs then refilling the slot read one stage earlier (`../gemm/datapath.md` §2, §4, §5). MFMA
`mfma_f32_16x16x32_bf16`, A first; a rolled `scf.for` K loop with `sched_vmem` / `sched_dsrd` / `sched_mfma` hints
(`../gemm/schedule_and_locality.md` §3). `amdgpu-kernarg-preload-count` 8 counts arguments, so it asks for all of
them, where the source's comment reads it as eight dwords (`../flydsl/gemm.md` § small_m §6); how far a preload got
was not read from the ISA (`../gemm/small_m.md` §6).
- **m ≤ 16, column strips** (the builder [bf16_small_m_column_strip.md](bf16_small_m_column_strip.md) extends): four
  waves own 24 output columns over all of K, K in blocks of 128 through a 12-slot ring, each wave a quarter of every
  block; the MFMA runs over 32 columns, B rows 24–31 reading zero past the descriptor; the waves' partials are added
  over the four waves in order through padded LDS. Strip t starts at block t mod 128. No workspace, no counter.
- **m 32–128, MFMA tiles with K split across workgroups**, 64 K per stage:

  | m | Tile | Waves | Fragments a wave | K split (K per split) | Ring slots | Tiles × splits | K-start step |
  |---|---|---|---|---|---|---|---|
  | 17–32 | 32 × 96 | 2 × 2 | 3 | 4 (4096) | 8 | 64 × 4 | 1 |
  | 33–64 | 64 × 96 | 4 × 2 | 3 | 4 (4096) | 6 | 64 × 4 | 1 |
  | 65–128 | 128 × 192 | 4 × 2 | 12 | 8 (2048) | 4 | 32 × 8 | 3 |

  - **Placement.** Each K split owns two XCDs at split 4, one at split 8, "so each XCD's L2 holds one K slice of A";
    tile t starts at stage (t · step) mod the split's stages, "so concurrent tiles spread their B reads over the HBM
    channels" (the comments; rule in `../gemm/small_m.md` §6).
  - **Partials.** Four fp32 rounded half away from zero to their top 24 bits, packed in three dwords with
    `v_perm_b32` (`../gemm/small_m.md` §4).
  - **Fold**: steps 1–4 of `../gemm/wait_free_fold.md` § How to write it (§ Code). Planes in a `torch.empty`
    workspace; counters one 64-bit word per tile on its own 128 B line in an 8192 B `torch.zeros` buffer the call
    allocates (step 5's first way), so overlapping calls share no synchronization memory. The folding split also
    swaps the counter back to 0; no later call relies on that.

**m 256 and 512** (read from its source).
- 256×192 tiles, eight waves (4 × 2), 256 workgroups (32 × 8 splits at m 256, 64 × 4 at m 512); A through a 2-slot
  ring, B a 4-slot one with `sc0 nt`. At m 512, A in the MFMA lane layout or permuted in registers read 106.0–127.5 µs
  against 96.6–97.8 through LDS, single readings *(field, E6)*.
- Split s takes K chunks s, s + splits, …; XCD x runs the splits of K group x mod 2, "so its L2 fetches only that share
  of A": with the fold removed, two K groups read 50.26 against 52.08 µs for one at m 256 *(field, E7)*. At m 512 half
  the waves run half a step behind, their wait `vmcnt(N) lgkmcnt(0)` so "the wave's carried LDS reads land before any
  wave refills their slot" (`../gemm/datapath.md` §4).
- **Partials**: four 14-bit integers on one shared power-of-two scale in two dwords; on an earlier fold, 91.44 against
  92.97 µs at m 512 and 59.15 against 59.43 at m 256 beside 24-bit, peak error 0.659 and 0.679 of the bound *(field,
  E8)*. The max is taken with plain ops: an inline-asm `v_max3_f32` right after the main loop got no wait states and
  about 1.5% of the outputs came out wrong, seen once *(field, E9)*.
- **Fold.** A counter per (tile, wave) on its own 128 B line in a 64 KiB `torch.zeros` buffer; after `vmcnt(0)` lane 0
  runs a compare-and-swap loop (retries bounded by the split count); the wave that finds all others counted resets the
  counter, loads every plane with `sc0 sc1`, adds in split order and rounds once. No barrier in the hand-off.

## Code

### 1. Store the partial, wait, count in (m 32–128)

`kernel_1.py`, from line 421 (`_pack24` line 150): each split stores its packed partial into its own plane with
`sc0 sc1` (`_SC01`, aux 17) so it meets across XCDs, waits `vmcnt(0)` and a barrier, then thread 0 adds 1 to the
tile's counter (agent scope) and passes the old count through LDS: steps 1–3 of
[gemm/wait_free_fold](../gemm/wait_free_fold.md) § How to write it. Without the cache bits every launch of the
ordering test differed, against 0 of 340 with them *(field, E4)*.

```python
        for f in range_constexpr(NF):
            _bstore(packed[f], w_rsrc, own_off(s_idx, f), _SC01)
        # the partials bypass the non-coherent caches: once stored they are visible on every XCD
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
```

### 2. The last split to count in folds, in split order (m 32–128)

`kernel_1.py`, from line 440: the split that read `SPLIT - 1` resets the counter, loads every other plane with
`sc0 sc1` (its own load sent to `_OOB`), 3 fragments at a time, and adds in split order with its own partial from
registers after the same packing, so the bits do not depend on who folds (step 4). Not an owner that polls its
partners: on CU-limited streams they may not be running, and such a fold wrote 2,340,864 to 4,276,224 NaN at m 256
and 512 on 64 and 128 CUs, where this one gave the call-alone output bit for bit *(field, E10)*.

```python
                    for sp in range_constexpr(SPLIT):
                        mine = as_ir_value(s_idx == fx.Int32(sp))
                        part = std_arith.SelectOp(mine, packed[f], raw[f, sp]).result
                        v = Vector(_unpack24(part))
                        tot = v if tot is None else tot + v
```

## Result

Kernel times on gfx950, FlyDSL 0.3.2, per-kernel CUDA-graph timer (`../gemm/measurement.md` §1), µs per call. E1 and
E11 are one run (medians of 6 interleaved rounds at m ≤ 128, 4 at m 256, 512), whose flat fold kept launch-tagged
counters *(field, E1, E11)*; E2 is another, N=2, its first column the version that zeroes in the call, as the kernels
do *(field, E2)*.

| m | Counters zeroed in the call, as the kernels do *(field, E2)* | Counters kept in state that outlives the call *(field, E2)* | The fold of this page *(field, E1)* | An owner-per-slice fold that waits *(field, E1)* | A fixed-order pairwise tree *(field, E11)* |
|---|---|---|---|---|---|
| 32 | 36.41 | 32.23 | 32.10 *(field, E11)*, within 0.5% of the fold that waits | no time given | 33.04 |
| 64 | 37.30 | 33.12 | 33.19 | 32.54 | 33.94 |
| 128 | 48.73 | 44.06 | 43.90 | 37.95 | 43.79 |
| 256 | 70.62 | 67.48 | 68.6 | 56.2 | 70.2 |
| 512 | 98.59 | 94.49 | 94.3 | 87.1 | 95.9 |

- **Zeroing**: m ≤ 16 and m ≥ 1024, which run no fold, were within 0.4 µs *(field, E2)*. **The pairwise tree** was
  no faster at m 128 and 1.7–2.9% slower elsewhere: each level waits for its own stores *(field, E11)*.
- **The K-start stagger** (a 2026-10 build): 32.98, 33.10, 31.89, 32.71, 33.09, 33.81, 38.28, 43.91 µs at m 1–128
  against 34.93, 36.85, 34.81, 35.50, 36.28, 35.99, 39.77, 48.71 with every walk at stage 0; a second GPU the same sign
  by 2.4–5.5 µs; HBM reads 202–244 MB either way *(field, E12)*. At m 128 with every split of a tile on one XCD, a
  start per tile read 61.72 against 43.91 for one start per XCD; at m 64 38.93 against 42.01 *(field, E13)*: read
  these for the direction of the stagger, not the times of the current rows.
- **Checks.** On 64- and 128-CU streams the fold gave the call-alone output bit for bit *(field, E10)*; on the first
  build that folded this way (launch-tagged counters) a stress test on 16–128 CU streams with a second launch passed
  every mask *(field, E14)*, and the ordering test found 0 of 340 launches differing *(field, E4)*. Kineto on a shared
  node lost whole measurements to a tracer fault: `../pitfalls/profiler_misses_kernels.md`.
- Stored with `kernel_1.py`, one later run, ruler not stored: 1.117–1.505 at its 8 sizes *(field, E15)*.

## Evidence

- E1 [2026-11, gfx950, FlyDSL 0.3.2, N=4–6, per-kernel CUDA-graph timer through the run's bench harness, arms interleaved, medians of 6 rounds at m ≤ 128 and of 4 at m 256 and 512] owner-per-slice spin fold → wait-free flat fold, its counters launch-tagged: N 6144 × K 16384 m=128 37.95 → 43.90 µs, m=64 32.54 → 33.19 µs, m≤32 within 0.5%; m=256 56.2 → 68.6 µs, m=512 87.1 → 94.3 µs (another reading of the same two kernels: `../gemm/small_m.md` E107)
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=2, per-kernel CUDA-graph timer through the run's bench harness, the two versions interleaved] counters zeroed in the call vs counters kept in state that outlives the call: N 6144 × K 16384 m=32 36.41 vs 32.23 µs, m=64 37.30 vs 33.12, m=128 48.73 vs 44.06, m=256 70.62 vs 67.48, m=512 98.59 vs 94.49; m ≤ 16 and m ≥ 1024 within 0.4 µs
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=6 rounds, per-kernel CUDA-graph timer, arms rotated] m=128 on the final N 6144 × K 16384 kernel (bf16), only the split, tile or partial format changed: its split 8 (128×192) 47.47–47.61 µs; split 4, 128×96, 256 workgroups 43.20–43.32; split 4 on 64×192 1.450×, on 128 workgroups 1.242×; unscaled fp16 partials 0.973×; bf16-rounded partials 9 elements past the accuracy bound
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=340 launches, ordering test: two input sets alternating, full, 64-CU and 16-CU streams, a second launch of the kernel alongside] the arrival fold: 0 differing launches of 340; with the partial stores' `sc0 sc1` removed, every launch differed; without the `vmcnt(0)` before the counter, or without the fold loads' cache bits, no launch differed (bf16 split-K GEMM n6144 k16384)
- E5 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, per-kernel CUDA-graph timer through the bench harness, and an in-process probe on copies of the inputs at chosen offsets] bf16 GEMM, N 6144, K 16384, m=512, split-K 4: partway through a session the unchanged kernel moved from about 93.0 to 102.41 µs; swapping tensors one at a time, the K-chunk-16 build read 101.85 µs with the bench harness's B and its own A, 91.17 with its own B and the bench harness's A; in that state chunk 8 92.67 against chunk 16 101.88, over 9 copied offsets 90.24–90.85 against 90.74–91.22; a later sweep with 0 / 37 / 211 MB allocated before the inputs: chunk 32 91.44 / 91.50 / 89.96 against chunk 16 90.06 / 90.05 / 90.12 (bf16 GEMM n6144 k16384)
- E6 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, in-process probe, L2 flushed before each call, randn inputs, every arm against a same-process control; arms equal to the A-through-LDS build except the diagnostics] bf16, m=512, 256×192 tile, 8×1 waves (32 A rows per wave): A through LDS 96.6–97.8 µs; A in the MFMA lane layout 113–118 (2 A stages), 106.0 (3 stages); quad-contiguous loads + `ds_bpermute` 107.7–110.0; permlane/DPP register transpose 124.8 (7 spills) and 127.5 (248 VGPRs, none); contiguous-load diagnostics, wrong output, 92.7–96.1 against controls of 95.3–96.7 (bf16 GEMM n6144 k16384)
- E7 [2026-10, gfx950, FlyDSL 0.3.2, N=8–10 readings per arm, per-kernel CUDA-graph timer, arms interleaved in one process against the canonical kernel, median; outputs bitwise equal] with the fold removed (wrong output on purpose), two K groups (XCD x runs the splits of group x % 2) 50.26 µs against 52.08 for one group at m=256 (256×192 tiles, split 8, A 256 × 16384 bf16 = 8 MiB); with the fold on, every split summing a share of the tile after the others arrived and its flags in the XCD-local L2 only when a tile's splits shared an XCD (device scope otherwise): 8 groups (one split per XCD) 72.18 against 57.64 µs at m=256, 66.64 / 66.71 against 57.60 / 57.72 in the previous iteration (bf16 GEMM n6144 k16384)
- E8 [2026-10, gfx950, FlyDSL 0.3.2, N=1 per arm, the run's bench harness on the per-kernel CUDA-graph timer and its standard inputs, and an in-process probe on randn inputs with an L2 flush before each call] split-K partials as four 14-bit integers on one shared power-of-two scale (2 dwords per 4 values) against 4 values per 3 dwords, on a fold in which every split summed a share of the tile: bench harness m=512 92.97 → 91.44 µs, m=256 59.43 → 59.15; probe 99.98 → 98.19 and 65.07 → 63.76; peak error 0.656 → 0.659 (m=512) and 0.646 → 0.679 (m=256) of the accuracy bound; on the harness's standard inputs the kept kernel read 0.649 / 0.680 against torch's 0.649 / 0.666 (bf16 GEMM n6144 k16384, 256×192 and 256×96 tiles, split 4 and 8)
- E9 [2026-10, gfx950, FlyDSL 0.3.2, N=1, single observation, the fix session's correctness check] a packing step reading MFMA results through inline-asm `v_max3_f32` / `v_max_f32_e64`, once the pack ran straight after the main loop: about 1.5% of elements wrong, off by exact powers of two; the same max written as `math_d.absf` + `arith.MaxNumFOp` compiled to `v_max3_f32` with the wait states and passed (bf16 split-K GEMM n6144 k16384)
- E10 [2026-11, gfx950, FlyDSL 0.3.2, N=3 tries a case in one run of the stress test, eager on a CU-masked stream, output against the call alone, NaN summed over the tries] spin fold at m=256: 3,151,872 NaN on 64 CUs, 2,340,864 on 128 CUs, 35.5 and 12.4 ms per call; m=512: 4,276,224 and 3,158,016 NaN; the wait-free fold: none, bit for bit equal
- E11 [2026-11, gfx950, FlyDSL 0.3.2, N=4–6, the run of E1, its third arm] fixed-order pairwise tree vs flat fold: m=128 43.79 vs 43.90 µs, m=64 33.94 vs 33.19, m=32 33.04 vs 32.10, m=256 70.2 vs 68.6, m=512 95.9 vs 94.3
- E12 [2026-10, gfx950, FlyDSL 0.3.2, N=5 readings per arm, per-kernel CUDA-graph timer (1 GiB flush per call), one process per set with a fresh FlyDSL cache, two GPUs; placement alone moved a case about ±1 µs between processes] per-block K start `(bid·R) mod loops` against none (B `sc0 nt`): GPU 3 m=1/2/4/8/16/32/64/128 32.98/33.10/31.89/32.71/33.09/33.81/38.28/43.91 against 34.93/36.85/34.81/35.50/36.28/35.99/39.77/48.71 µs; GPU 6 the same sign on every case, 2.4–5.5 µs; HBM read 202–244 MB per call with and without it, request stalls lower with it (bf16 GEMM n6144 k16384)
- E13 [2026-10, gfx950, FlyDSL 0.3.2, N=5 readings per arm, as E12] m=128 (A 128 × 16384 bf16 = 4 MiB, every split of a tile on XCD `bid mod 8`): per-block starts R=1 61.72 µs (R=3 and 5 61.8–63.4 on GPU 6) against R=16, one start per XCD, 43.91; with the A loads removed R=1 34.59 against 37.08; m=64 (A 2 MiB) R=1 38.93 < R=3 39.54 < R=16 42.01 (GPU 6); with each XCD on one K split, R=1 41.96–42.00 against R=16 42.46 (bf16 GEMM n6144 k16384)
- E14 [2026-11, gfx950, FlyDSL 0.3.2, N=3 tries a case, the tuning run's stress test: CU-masked streams of 16/32/64/128 CUs and a second launch beside the kernel, NaN summed over the tries] splits that polled flags and planes up to a cap, then wrote NaN: up to 4.7 M NaN at m=256 and m=512, calls of up to 140 ms on 16 CUs; the arrival-fold rewrite passed every mask (bf16 split-K GEMM n6144 k16384)
- E15 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with the carried kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_1.py`, m: speedup (µs): 1: 1.227 (31.3); 2: 1.228 (31.3); 4: 1.232 (31.3); 8: 1.391 (31.0); 16: 1.394 (31.7); 32: 1.117 (36.3); 64: 1.505 (38.0); 128: 1.23 (48.1); the accuracy check stored with every size reads passed
