---
title: "Attention — working order: pin the bound, audit the grid, price the MFMA, then hide latency"
kind: method
lever: attn_workflow
ops: [attention]
gens: [gfx950]
dtypes: [bf16]
regimes: [many query rows, dQ dK dV, causal, sliding-window, gqa]
flydsl: 0.3.2
---

# Working on an attention kernel

> The order in which to look at a flash-attention kernel (fwd, dq, dkdv, helpers). Few query rows: `split_kv.md`.
> Round discipline: `../gemm/workflow.md`.

## Route here when
Starting on an attention kernel, or rounds stopped paying and you need the layer not yet audited.

| The open question | Card |
|---|---|
| Where the time goes; which counter or probe answers which question | `attribution.md` |
| Grid shape, XCD placement, dispatch order, padding, GQA sharer merging | `grid_dispatch.md` |
| MFMA atom per GEMM, operand and accumulator layouts, P/dS as the next B operand | `mfma_layout.md` |
| exp2, LSE format, online-softmax rescale, row sums | `softmax.md` |
| Transposed LDS reads, row stride, bank conflicts | `lds.md` (with `../flydsl/guides.md` § lds-optimization) |
| VGPR budget, occupancy steps, spills, AGPR | `registers_occupancy.md` |
| `sched_group_barrier`, fences, `s_setprio`, waits, barriers | `schedule_sync.md` |
| dQ/dK/dV accumulation, determinism, workspaces, fusion, masked q-loops | `gradients.md` |
| Few query rows against a long KV: split KV, combine, sparse or paged gathers | `split_kv.md` |
| Rulers, noise floors, FLOP accounting, host-bound shapes | `measurement.md` |
| Gates, spike inputs, mask conventions | `correctness.md` |
| The kernel is wrong, not slow | `../flydsl/debug-flydsl-kernel.md` |

## Step 0 — measure the kernel that ships
- **Audit the dispatch per cell**: which backend and code path each scored shape runs (`measurement.md` §8); a window
  covering the whole sequence may be normalised to full causal.
- **Gate the changed path** (`correctness.md`) before the first timing.
- **Dump the facts per path**: MFMA atom per GEMM, VGPR/AGPR, spill, waves per SIMD, LDS bytes, per-trip opcodes.

## Step 1 — pin the bound, per kernel and per head_dim
- **Do not assume throughput-bound**: backward bodies ran the MFMA pipe at 44–50% duty at the deployed clock
  *(field, E1, E2)*. Re-derive the per-pipe census per head_dim
  with `v_exp_f32` at 8 cycles (`mfma_layout.md` §1): a reorder that paid at D=128 was noise at D=64 *(field, E3)*.
- **Do not accept "issue-bound" from a paper count**: all waves of a SIMD share one MFMA pipe, and a budget comparing
  per-SIMD slots with per-wave cycles was off by 4× *(field, E4)*. Confirm with the PMC split and a deletion probe.

| What the evidence shows | What it usually means | Next |
|---|---|---|
| MFMA duty low, neither pipe busy much of the time | latency, rendezvous, serial chains | price the stall pool (Step 4) |
| MFMA + VALU busy, low co-execution, occupancy 1 | pipes run serially | overlap in the workgroup (`schedule_sync.md`) |
| One pipe saturated in a per-class census (`softmax.md` §1) | throughput on that pipe | delete its work; reordering pays nothing |
| `SQ_VALU_MFMA_BUSY_CYCLES` under ~4× `SQ_LDS_IDX_ACTIVE`, with `SQ_LDS_IDX_ACTIVE` a large share of CU cycles | LDS read bound (fwd: usually PV transposed reads); the ratio alone cannot tell a saturated port from an idle one *(field, E28)* | `lds.md` |
| sclk far under peak with power at the cap | energy-bound | price in wall and clock (`attribution.md` §8) |

## Step 2 — audit the grid and dispatch mapping before the kernel body
Four index/order changes outside the body were worth about +7% on one backward, together with an LDS hand-over and
an LSE fold kept in the same rounds *(field, E5)*, where many rounds inside
the body had been worth ~1% *(field, E6)*. Ask, in order:
1. **Which data do co-resident workgroups share, and does it stay in one XCD's L2?** First compute what `flat_id % 8`
   already equals: many grids make the XCD remap a no-op, settled by index algebra without a benchmark.
2. **Is the dispatch order the list-schedule order?** The per-workgroup trip-count profile (monotone, tent, flat) picks
   it.
3. **Where does the padding land**: on the most expensive tile or the cheapest?

Judge this layer with `SQ_WAIT_ANY` and co-execution, not L2 hit rate (misses −62% moved the wall within noise, +0.54% once
kept together with an LDS hand-over *(field, E7)*). Sweep the batch axis before building a persistent scheduler for the tail (≤0.2% on one forward
*(field, E8)*). Mechanics: `grid_dispatch.md` §1–§8.

## Step 3 — compute the redundant-MFMA ratio before "reduce MFMA"
```
issued MFMA FLOPs   = Σ over kernels of (MFMA instructions per trip × trips × FLOP per instruction)
causal-exact FLOPs  = the scored convention (5 GEMMs for bwd, attended fraction only)
redundancy          = issued / causal-exact − 1
```
- A causally trimmed D=64 backward issued only 3.1% more than causal-exact: that caps every "fewer MFMA" idea there;
  go to Step 4.
- With redundancy to remove, audit droppable GEMMs and global correction terms first (`gradients.md` §7).
- Redundancy that buys a constraint is not free: a deterministic two-kernel backward recomputes S and dP (7
  GEMM-equivalents against 5); removing it needs float atomics or a per-trip dQ partial store (`gradients.md` §1–§4).

## Step 4 — price the stall pool, then hide latency
- Price the stall pool by source (barrier, wait counters, LDS return, prologue/epilogue) before touching the schedule
  (`attribution.md` §3, §6): eight unpriced rounds of scheduling returned 0.4–4.0% in total *(field, E10)*.
- **When co-resident waves already fill the MFMA shadow** (no bare VALU between MFMAs, MFMA busy near 100%), reordering
  inside a wave is worth about zero *(field, E11, E16)*. Two workgroups per CU do not fill it by themselves: in a microbenchmark
  interleaving exps gained 7–12% where the clustered order left the pipe 62–92% busy *(field, E29)*. Count `naked_work` first
  (`schedule_sync.md` §4); with one workgroup per CU, interleaving inside the workgroup is the only cover.

## Step 5 — numerics, occupancy, determinism
Then exp mode and LSE format (`softmax.md`), a spill-free occupancy step (`registers_occupancy.md`), and
bit-reproducibility (`gradients.md` §1) — decide that before Step 3: it closes every "relax determinism" option.

## Usually dead
Re-open one only with a probe showing its precondition changed.
- **LDS bank-conflict work** when MFMA busy is ≥4× `SQ_LDS_IDX_ACTIVE` *(field, E12)* and that counter is a small share
  of CU cycles (`lds.md` §5).
- **Forcing occupancy** (`waves_per_eu`, AGPR allocation) when the code does not nearly fit: it spills
  (`registers_occupancy.md` §2).
- **Dual-wave, 8-wave, warp specialisation or stagger at two workgroups per CU**: co-resident workgroups already overlap
  barrier-free; the rebuild adds a barrier tax (`registers_occupancy.md`).
- **Pushing exp into MFMA shadows at two workgroups per CU** where the pipe is already full *(field, E16)*.
- **Pure reordering on a power-capped kernel at high co-execution**: on one forward five reorders of identical
  instructions all read slower *(field, E17)* (`attribution.md` §8).
- **K/V LDS double buffering at two workgroups per CU**: occupancy already hides the DMA and the prefetch writes compete
  with compute reads (`attribution.md` §5; one workgroup per CU: `schedule_sync.md` §10).
- **A fixed reference max for the softmax shift** (silently wrong outside a window) and **lazy O-rescale in a P-store
  pipeline** (`softmax.md` §6.3).
- **Q-outer or narrow-band fused dq+dkdv** (use KV-outer, wide band) and **fp32 atomic dQ** (`gradients.md` §2, §3,
  §7); **tiles past the register wall** (`registers_occupancy.md`).
- **Tuning hand-written `vmcnt` drain levels**: removing them all priced at +0.3% on one forward; the barriers held the time
  *(field, E23)*.

## Rules that save rounds
- **Before declaring a lever dead, align the other levers** (softmax, mask, tile path).
- **A gate condition whose reason nobody can state can be scope residue**: a `window_left < 0` gate kept sliding windows
  off a tuned path; window-gated configuration took one shape from 216 to 298 effective TF/s *(field, E24)*.
- **"The levers are exhausted" can mean only one layer is** (Step 2): list grid and dispatch, body, waits and barriers,
  helper kernels, host path, and name the last probe that priced each.
- **Re-derive per head_dim** (`measurement.md` §8).
- **Static proxies do not rank candidates**: −351 instructions was worth 0.0% and a zero-instruction scheduling change
  +0.85% on one body *(field, E25, E26)*. Rank with the counter that matches the change (`attribution.md` §2).

## Related
`INDEX.md` · `../gemm/attribution.md` · `../flydsl/kernels/flydsl_authoring_method.md`

## Evidence

Every workload below is an attention kernel; `FlyDSL ?` where the run printed no version. A sign on a wall-time change
is the record's own.

- E1 [2026-08, gfx950, FlyDSL ?, N=?, issued MFMA FLOPs ÷ wall over the clock band measured under load (2078–2377 MHz), checked against PMC] issued MFMA 5.669e12 / 5.2924 ms = 1071 TF/s ⇒ MFMA-pipe busy ≈ 44–49%, against the PMC's 44.0% (gpt-oss D=64 attention backward, b4)
- E2 [2026-09, gfx950, FlyDSL 0.2.4, N=?, rocprofv3 PMC, clock from `GRBM_GUI_ACTIVE` (~1823 MHz under profiling)] `MFMA_BUSY` per trip 20,626 cycles of a ≈36,350-cycle trip ⇒ duty ≈52–57% at that clock; the same tuning run's replan, at the sustained unprofiled 2070 MHz, put the duty at ≈50% (b4 1073–1086 / b2 1095 / b1 1102–1110 TF against a 2171 TF on-clock peak) and called 52–57% slightly high (gpt-oss D=64 attention backward, b4)
- E3 [2026-09, gfx950, FlyDSL ?, N=2, the tuning run's bench, two runs] three `sched_barrier(0)` fences relaxed to 0x008: speedup 0.946331 / 0.945965 (+3.1%), the D=128 cell 0.930 → 0.9855 (2 waves/SIMD), while the D=64 cell (3 waves/SIMD) moved only inside the noise (0.9099 → 0.9061) (FlyDSL dualwave attention forward, D=128 and D=64 cells)
- E4 [2026-09, gfx950, FlyDSL ?, N=?, PMC instruction count] an issue budget of "285×4 = 1140 slots against 1152 MFMA cycles = 99% issue-bound" (81% in the plan) compared per-SIMD issue slots with per-wave pipe cycles; with 4 waves sharing one pipe the issue occupancy is 960 / 4608 = 20.8%; unverified (hd64 attention forward)
- E5 [2026-07, gfx950, FlyDSL ?, N=3, tuning run bench, three reads per round] four kept rounds outside the kernel body: dq XCD-major decode, kept together with a register-neutral LDS hand-over, +0.54%; dkdv XCD-major decode +2.81%; descending-q_tile dispatch, kept together with a dq LSE fold into the MFMA C-init that changed dQ's bits (SNR 52.16 → 50.26 dB), +2.50%; padding moved to the cheapest tile +0.96% (compounded ≈ +7%, computed from the four) (Meta hd64 attention backward, Sq=Skv=16384, B=1, hw-exp path)
- E6 [2026-07, gfx950, FlyDSL ?, N=?, ?] weeks of tile size, double buffering and traversal changes inside the kernel had been worth about 1%; a summary, unverified, dated 2026-07-27 (Meta hd64 attention backward)
- E7 [2026-07, gfx950, FlyDSL ?, N=3, tuning run bench, three reads] dq XCD-major decode: L2 hit 86.53 → 94.84%, misses −62%, wall within noise in the first build; kept at +0.54% (same tuning run as E5)
- E8 [2026-08, gfx950, FlyDSL ?, N=3, palindromic arms, one process per arm] stall census: grid and tail ≤0.2% (gpt-oss D=64 attention forward)
- E10 [2026-08, gfx950, FlyDSL ?, N=?, tuning run ruler] eight rounds of scheduling, iglp, sched_group, region-mutation and chain-splitting arms measured +0.4% to +4.0%, while the stall pool had never been priced (gpt-oss D=64 attention backward)
- E11 [2026-07, gfx950, FlyDSL ?, N=?, tuning run bench, ISA-verified interleave] the full-rate pack/dS VALU emitted inside the next q-half's GEMM1a MFMAs, forced with `sched_barrier(0)` (MVVVV…, 56 runs of exactly 4): wall moved 0.00%; the exp (TRANS) group was not forced this way in that round (gpt-oss hd64 attention backward, dkdv, Hq=64, Hkv=8, Sq=Skv=8192, B=2, SBHD, two workgroups per CU)
- E12 [2026-07, gfx950, FlyDSL ?, N=?, rocprofv3 PMC] LDS / MFMA busy ratio dq 0.25, dkdv 0.125: 4× and 8× LDS-port headroom (Meta hd64 deterministic attention backward)
- E16 [2026-07, gfx950, FlyDSL ?, N=?, tuning run bench, ISA-verified] `sched_group_barrier` MFMA:TRANS at 1:2 / 2:4 / 4:8 (applied, `nop_cyc` 222 → 85): +0.26 / −0.04 / −0.07%; dkdv GEMM1 `s_setprio(1)`: 799.7, −3.3% (same tuning run as E11)
- E17 [2026-09, gfx950, FlyDSL ?, N=3, instruction-identical pair, three batches reproduced to 0.01%] five pure reorders all read slower than the deployed order, by 1.46–3.39%, on a forward whose coexec covered 43.64% of SIMD cycles (52% of MFMA busy, computed from the two counters) (gpt-oss D=64 attention forward)
- E23 [2026-09, gfx950, FlyDSL ?, N=?, illegal subtractive probes] removing the hand-written vmcnt drain +0.3%, all `s_waitcnt` +0.4%, the barrier family +3.2% (FlyDSL dualwave attention forward)
- E24 [2026-08, gfx950, FlyDSL ?, N=3, tuning run bench, three reads] SWA(128) effective TF 216.5 → 294.6 (round 3) → 298.1 (round 4); the window trim was already present on the split path SWA takes, and the gains came from window-gated configuration (q_split, BLOCK_M, BLOCK_KV, register prefetch, dead-tile skip, prologue batching) (gpt-oss attention backward, SWA(128), B=3, S=8192, Hq64/Hkv8, D64)
- E25 [2026-08, gfx950, FlyDSL ?, N=?, tuning run bench, single-variable arms] −351 instructions / −234 shuttle / −8 dwords / spill 1→0 = 0.0% (d64 attention backward with fp8 operands, dkdv)
- E26 [2026-08, gfx950, FlyDSL ?, N=?, tuning run bench] `iglp_opt` id 3, never tried before, is worth +0.85% (same kernel)
- E28 [2026-11, gfx950 (MI355X), hipcc inline asm (HIP 7.15; no FlyDSL kernel), N=7 rounds of 5 launches per variant, rocprofv3 PMC against LDS bytes per CU-cycle from `s_memtime`, as a fraction of pure-read peak] both counters add a fixed count per instruction, so their ratio is the instruction mix: a loop with and without an `s_sleep` read the same two counters bit for bit while its port ran at 0.895 and 0.064 of peak; at two workgroups per CU, conflict-free transposed reads next to 16×16×32 MFMAs ran the port at 0.89–0.95 of peak at ratio 1–2 and 0.23–0.68 at ratio 3–16; `SQ_LDS_IDX_ACTIVE` per CU-cycle read 0.70–0.99 where the port ran at ≥ 0.82 of peak and ≤ 0.50 where it ran at ≤ 0.53 (microbenchmark, reads and MFMAs with no data dependence)
- E29 [2026-11, gfx950 (MI355X), hipcc inline asm (HIP 7.15; no FlyDSL kernel), N=8 rounds of 5 launches per arm, per-SIMD iterations per `s_memtime` cycle, A-vs-A floor ≤ 0.04%] a loop of 8 bf16 MFMAs and 4, 8 or 16 independent `v_exp_f32`, the exps spread over the gaps after each MFMA against all after the 8th; two workgroups per CU, two waves per SIMD: interleaving gained 6.85–11.54% where the clustered order kept the MFMA pipe 62–92% busy, +0.05% at ~100% (microbenchmark, no data dependence between MFMA and exp)
