---
title: "Attention — scheduling hints, fences, priorities, waits, barriers and DMA pipelining"
kind: topic
lever: attn_schedule_sync
ops: [attention, mla]
gens: [gfx950]
dtypes: [bf16, fp8]
regimes: [many query rows, dQ dK dV, few query rows, causal]
flydsl: 0.3.2
basis: "measured N=3 (§2–§10: kernel time in a CUDA graph with the cache flushed, the final ISA, or bitwise output, every check an evidence line names run again on a second GPU); the §6 SLP bullet, the first bullet of §10 and the Unverified records are field records, each with its N under Evidence; the last bullet of §10 is read from aiter source, its register counts estimated, and not timed"
sources:
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:74
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:1754
  - cases/fp8_paged_mqa_logits.md
  - cases/fp8_paged_mqa_logits_32_heads.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_varlen_many_query_rows.md
---

# Scheduling, synchronisation and pipelining in an attention kernel

> An attention body interleaves MFMAs with a transcendental-heavy softmax, LDS reads and DMA, all between
> barriers. The hint vocabulary (mask bits, greedy group filling, mask rules for unrolled epilogues), the
> single `vmcnt` and LDS-DMA waits are in `../gemm/schedule_and_locality.md` §3–§4 and
> `../gemm/datapath.md` §4; how to rank scheduling arms is in `attribution.md` §2
> and §5. This card adds what attention adds. Regime first: when co-resident waves already fill the
> MFMA shadow (no bare VALU between MFMAs), reordering rarely pays; where bare VALU remains it still can, and in
> the one loop timed for it the gain shrank as waves per SIMD grew (§9). At one workgroup per CU, interleaving
> inside the workgroup is the only cover (`registers_occupancy.md` §8).
>
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end.
> Use them for direction and order of magnitude, not as targets.

## Route here when
- You are writing or changing `sched_group_barrier` recipes, `sched_barrier` fences, `iglp_opt`, `s_setprio`.
- You want to move work across a barrier, delete a wait or change a wait depth.
- You are adding a prefetch, a second LDS buffer, or cache hints to K/V/Q/dO loads.
- A scheduling change came back numerically wrong on some shapes.

## 1. Scheduling primitives and masks
- **exp is TRANS, not VALU.** `0x400` selects transcendentals including `v_exp_f32`; `0x002` (VALU) does
  not; `0x008` matches both 16x16 and 32x32 MFMAs. A `{1 MFMA, 2 VALU} × 4` recipe left every `v_exp`
  after the last MFMA; only `{1 MFMA, 2 TRANS}` placed exps between MFMAs.
- FlyDSL's gfx950 forward uses `0x008 / 0x002 / 0x400` groups of `{1 MFMA, n VALU}` and
  `{1 MFMA, 3 EXP}`, halved at D=64, and wraps its main-loop rendezvous as
  `sched_barrier(0); s_barrier; sched_barrier(0)` (`_dualwave_sync_barrier`).

In FlyDSL: `../flydsl/attention.md` § schedule_sync §1.

## 2. `sched_group_barrier` recipes
- **A recipe places only the classes it names; the others go where the scheduler and their dependences put them.**
  A partial recipe is not slower than none by itself. On aiter's FlyDSL fp8 dual-wave forward, whose QK region holds
  K and V LDS reads, QK MFMAs, LDS DMA and a little VALU (its exps sit in other regions), the deployed recipe naming
  only reads and MFMAs (`r(n/2) m1 r(n/2) m(rest)`) was 4.4% faster than no recipe at B1 S1024 H8 D128 causal
  (32 workgroups on 256 CUs), a gain small enough to differ by GPU and to be timed at your own shape, and within 2%
  of no recipe at the five other shapes (B4 S8192 H64 Hkv8 D64 and D128 causal, B8 S2048 H64 D128 causal, B2 S4096
  H64 D128, B1 S2048 H16 D64); it kept 218 VGPRs where no recipe took 226 *(field, E1)*. A VMEM-read group
  (`0x020`) did not bind that kernel's `buffer_load … lds` DMA: the instruction stream was identical to the recipe
  without it *(field, E1)*, so not every class can be named. List the region's classes from the final ISA; where a
  long dependent chain (exp, VALU) is left unnamed, time the recipe against no recipe.
- **Naming a class pins it.** A group of one or two reads per MFMA issues each LDS read beside its consumer. On the
  fp8 dual-wave forward at D=128, two reads pinned to each MFMA (`(r2 m1)×n`) were 2.4% slower than the deployed
  split around the first MFMA at B4 S8192 H64 causal, a gap that can differ by GPU and is to be timed at your shape,
  and within 2% at B1 S1024, B8 S2048 and B2 S4096 *(field, E2)*. A leading read group larger than the region's read
  count does not fix it: it hoists every read, raised VGPRs 218 → 234, and was slower than the pinned recipe at four
  of six shapes (B4 S8192 H64 D64 causal 4.3%, B8 S2048 H64 D128 causal 2.8%, B2 S4096 H64 D128 2.1%, B1 S2048 H16
  D64 2.1%; gaps this small can differ by GPU, time them at your shape) and within 2% at the other two; it was faster
  nowhere *(field, E2)*. Start from half the reads before the first MFMA and half after, and time it against both.
- **Count every MFMA in the region, row-sum MFMAs included,** before sizing the MFMA groups: anchors that cover fewer
  MFMAs than the region holds leave the rest to the scheduler. On the fp8 dual-wave forward, anchors covering half
  the QK MFMAs were slower at B4 S8192 H64 D128 causal (2.2%), B8 S2048 H64 D128 causal (2.3%) and B1 S2048 H16 D64
  (3.3%), gaps that can differ by GPU and are to be timed at your shape, and within 2% at the three other shapes, B4
  S8192 H64 D64 causal among them *(field, E3)*. Two anchors more than the region holds compiled to the identical
  instruction stream *(field, E3)*. Diff the ISA, then sweep the count per head_dim on the current register budget.
- **A recipe governs only its own region.** `sched_barrier(0)` and `s_setprio` (§5) cut regions: on the fp8
  dual-wave forward a recipe left behind a `sched_barrier(0)` compiled to the identical instruction stream as the
  fence alone *(field, E4)*. Diff the ISA after any restructuring (e.g. loop unswitching). Whether register-only work
  crosses an unfenced `s_barrier` depends on the kernel: on that forward, with both fences around each loop
  `s_barrier` dropped or relaxed to `0x008`, no MFMA, VALU, exp, DS or VMEM op changed barrier segment (only the
  order inside segments changed), and dropping them was 2.1% slower at B4 S8192 H64 D64 causal, a gap that can
  differ by GPU, and within 2% at five other shapes *(field, E4)*. Keep the fences unless an ISA diff shows useful
  work crossing and a timing at your shape shows it pays.
- **Diff the final ISA before benchmarking an arm** (`analysis/isa_diff.py … --stream`, registers and labels
  normalised): an opcode-only hash misses arms that differ only in `s_waitcnt` counts, `s_nop` lengths, offsets or
  cache bits (`attribution.md` §6).

In FlyDSL: `../flydsl/attention.md` § schedule_sync §2.

## 3. `iglp_opt`
- One strategy per scheduling region: a basic block between scheduling boundaries, so a data-dependent branch
  inside a loop step splits the step into several regions. On a bf16 FlyDSL MLA prefill kernel for one sequence of at
  most 1024 rows (D_qk 192, D_v 128), moving the call inside its region or repeating it compiled byte-identically at
  n_q 128 and 893 *(field, E5)*; the only choices are which regions get a call and which id. Check in the ISA which
  block the call landed in and that the strategy fired: on that kernel the lazy-rescale branch split each step in
  two, `iglp_opt(1)` at the step's head reached only the S-MFMA block (12 MFMAs, 12 `ds_read_b128`), ids 2 and 3
  there compiled to the same ISA as each other and not as no call, and `iglp_opt(3)` in the exp + P·V block changed
  the ISA but left its 8 exps one bare run *(field, E5)* and made no difference in time at any of 5 shapes
  *(field, E55)*. `iglp_opt(1)` against no call was 2.6% faster at 12 heads n_q 512, 3.7% at n_q 893 and 4.2% at
  n_q 1024 (96–192 workgroups on 256 CUs), gains that can differ by GPU and are to be timed at your shape, and within
  2% at n_q 128 (24 workgroups) and at 64 heads n_q 893 (896) *(field, E55)*. A change that merges or splits regions
  (software pipelining, a new branch, a `sched_barrier(0)`) re-decides the schedule: diff the ISA after it.
- `iglp_opt` and `sched_group_barrier` are both applied by LLVM's IGroupLP mutation, but a hand recipe is no
  substitute for a strategy id. On that MLA prefill kernel a recipe copying strategy 1's own group list
  (36×{DS 2, MFMA 1}) compiled not to `iglp_opt(1)`'s ISA but byte-identical to ids 2 and 3, with 10 `lgkmcnt(0)` in
  the S block against 1, and a recipe naming every class (12×{MFMA 1, DS 2, TRANS 1, VALU 2}) left the same 10
  *(field, E5)*: naming DS pinned each read beside its MFMA. Both recipes were 5.3–11.3% slower than `iglp_opt(1)` at
  12 heads n_q 512–1024, 3.4–3.9% at 64 heads n_q 893 (a gap that can differ by GPU), within 2% at n_q 128
  *(field, E6)*. When a region holds both, the strategy overrides the groups: adding `iglp_opt(1)` over the hand
  recipe restored its single wait and its time, 5.6–10.8% faster than the recipe alone at 12 heads n_q 512–1024 and
  3.8% at 64 heads (a gap that can differ by GPU) *(field, E6)*. Before replacing or stacking either, diff the final ISA and time no call,
  `iglp_opt(id)` and the recipe.

## 4. `sched_barrier` fences: price each site
- **Keep the fences around a real `s_barrier` until the ISA shows something to win.** With mask 0 nothing crosses;
  `0x008` lets MFMAs cross and merges the two scheduling regions. On a FlyDSL fp8 dual-wave MLA prefill (12 heads,
  D_qk 192, D_v 128, n_q 1024–16384, n_kv 16384–66048), relaxing both fences to `0x008`, at the loop barriers or at
  every barrier, moved no MFMA, DS or buffer op across a barrier (6 VALU/SALU instructions reordered inside one
  region, 250 VGPRs both) and was within 0.3% at all 5 shapes; deleting both let VALU and SALU drift across the
  rendezvous and was 2.5–3.0% slower at n_q 3072–16384, a gap that can differ by GPU and is to be timed at your
  shape, and within 2% at n_q 1024 *(field, E7)*. Prove safety by counting `ds_*`/`buffer_load` per
  barrier-delimited region: equal counts mean no memory op crossed. If no MFMA moves into the barrier wait, there is
  nothing to win.
- **A register fence inside a compute cluster: price each site, do not relax it by default.** On a FlyDSL fp8 dense
  MLA decode (96 heads, one query row, page size 1), relaxing the `sched_barrier(0)` after each logits MFMA to
  `0x008` let LLVM sink the LDS reads it kept in flight (the wait before the logits MFMAs went from `lgkmcnt(2)` to
  mostly `lgkmcnt(1)`) and was 2.3% / 3.2% slower at batch 8 / 32, gaps that can differ by GPU and are to be timed
  at your shape, and no different (within 2%) at batch 2 and 112; relaxing the fence after each P·V MFMA was within
  2% at every batch *(field, E12)*. A fence beside a source-level read prefetch stays mask 0 (below); elsewhere count
  `naked_work` (VALU and TRANS between adjacent MFMAs) and the `lgkmcnt` depth in the ISA before timing it.
- On the same decode the fences at the compute/memory cluster boundaries were scheduling no-ops: relaxed to `0x008`
  the ISA was byte-identical, deleted 2 instructions moved, and neither was more than 0.1% from the deployed kernel
  at batch 2–32 or more than 2% at batch 112 *(field, E65)*. One kernel's fences differ by an order of magnitude
  in value: diff the ISA per site first, and time only the sites where something moves.
- An MFMA-only fence makes MFMAs close ranks on both sides, leaving the fenced block with no cover.
- **A source-level LDS read prefetch can collapse; count the reads in flight in the ISA.** LLVM sinks each read
  beside its MFMA. On the fp8 dense MLA decode, a `sched_barrier(0)` after each logits MFMA keeps the 3-deep source
  prefetch at 2 reads in flight (`lgkmcnt(2)` against 0 or 1 without), same VGPRs, and was worth 4.0% / 6.3% / 6.1% /
  5.3% at batch 8 / 32 / 64 / 112 (the 4.0% can differ by GPU) and within 2% at batch 2 *(field, E44)*
  (`../gemm/schedule_and_locality.md` §3). Relaxing that fence to `0x008` already loses 2.3–3.2% at batch 8–32 (above).

## 5. `s_setprio`
- Only bits [1:0] count: priorities 0–3. When every wave of a workgroup runs the same stream, the level does not
  matter, only in-window against out-of-window: on a FlyDSL fp8 MLA prefill (12 heads, D_qk 192, D_v 128), levels
  1, 2 and 3 over QK and P·V compiled to the same ISA apart from the immediate and timed within 0.1% at n_q × n_kv
  1024², 4096² and 256 × 8192 *(field, E13)*.
- Priority alone arbitrates little between the waves of one workgroup. On that prefill, keeping the `s_setprio`
  instructions with immediate 0 (the schedule held) was within 0.6% of the deployed level-1 windows at all three
  shapes (48, 96 and 192 workgroups), and releasing the P·V window before its phase barrier instead of after was
  within 0.1% *(field, E14, E15)*. Price a window per kernel and launch shape, and a removal together with the
  reschedule it causes (below).
  - Drop back to 0 at the end of each window: a level never dropped is a priority on everything, the same as none
    between the workgroup's own waves. On that prefill a level 1 raised once and never dropped was within 1.1% of
    the deployed windows at all three shapes *(field, E56)*.
- **It is a scheduling anchor**: LLVM does not move instructions across `s_setprio`, so deleting one reschedules the
  code even where the priority is inert. On that prefill, deleting the instructions against keeping them with
  immediate 0 was within 0.8% at all three shapes *(field, E16)*. Diff the final ISA and rerun accuracy after a
  removal; to separate the two effects, set the immediate to 0 instead of deleting.
- On that prefill the level-1 QK and P·V windows against none were within 2% in both launch paths: within 1.4% at
  48–192 workgroups in the plain launch (96 with split-K 8), within 1.6% in the persistent launch at 3072 × 66048
  (256 workgroups) and 16384² *(field, E17)*. Price a window per launch path and shape.
- Where producer waves feed MFMA waves, price priority on both roles. On the fp8 dense MLA decode (96 heads; 3
  QK/softmax waves, 5 waves that convert keys and run P·V), priority 2 on the MFMA waves, over the softmax or over QK,
  was within 0.4% at batch 8–112; priority 2 on the converting waves was 2.9% and 3.1% slower at batch 48 and 112
  over a 112431-entry page table, gaps that can differ by GPU and are to be timed at your shape, and within 2% at
  batch 8 with that table or a 4096-entry one *(field, E45)*. Time both roles at your smallest and largest batch.

## 6. LLVM scheduler strategy and options
- The strategy is the LLVM option `amdgpu-sched-strategy` (values such as `max-ilp`, `max-memory-clause`,
  `iterative-ilp`). Options are LLVM `cl::opt`s; an unknown strategy value (e.g. `max-occupancy`) is accepted and
  silently ignored.
- Confirm the final ISA changed (a full diff, §2), then rerun SNR and determinism.
- A strategy moves a hand-scheduled forward by a few percent either way, and the sign follows the shape. On aiter's
  FlyDSL fp8 dual-wave forward (hand recipes and fences in place), `max-memory-clause` with post-RA scheduling was
  4.1% faster at B1 S16384 Hq128 Hkv16 D64 causal and within 2% at the four other shapes (B4 S8192 Hq64 Hkv8 D64 and
  D128 causal, B2 S4096 D128, B1 S1024 H8 D128 causal); `max-ilp` was 2.5% slower at B4 S8192 Hq64 Hkv8 D64 causal
  and within 2% elsewhere; `iterative-ilp` was 4.8% slower at B4 S8192 D128 causal and 11.0% at B1 S1024 H8 D128
  causal, within 2% elsewhere, its output correct and deterministic on that body *(field, E20)*. The gains and losses
  of 2–5% here can differ by GPU and are to be timed at your shape. Price a strategy at every served shape (at least
  one D=64 and one D=128, short and long S), with SNR and determinism per arm, and confirm the ISA changed:
  `max-occupancy` compiled byte-identical to the default *(field, E57)*.
- No strategy paid on a FlyDSL fp8 dense MLA decode: `max-memory-clause` with post-RA scheduling and `max-ilp` were
  within 2% at batch 8–112 *(field, E22)*. On the fp8 dual-wave forward, `max-memory-clause` without post-RA
  scheduling was 4.4% faster at B1 S16384 Hq128 D64 causal (a gain that can differ by GPU) and 7.4% slower at B1
  S1024 H8 D128 causal, within 2% at the three other shapes *(field, E21)*: the price changes sign across the shapes
  of one body. Keep a strategy only where it wins at every served shape, and set it in that kernel's compile
  options, not globally.
- LLVM's SLP vectorizer packs independent scalar f32 FMAs and multiplies into `v_pk_fma_f32` and `v_pk_mul_f32`; the
  LLVM option `slp-threshold=100000` keeps them scalar. That is no general win: on a HIP decode loop of about 100
  VGPRs without spills the threshold alone was 6–11% slower in three of four cells *(field, E51)*. *(field, E46)* With
  the softmax exponent rewritten as one scalar fma per score, together with the threshold: 0 packed ops on the main
  path, +6.85% on an fp8 MLA decode at 256 VGPRs with 29 spills (the threshold's own share unpriced).

In FlyDSL: `../flydsl/attention.md` § schedule_sync §6.

## 7. Hazards
- Inline-asm results are invisible to the hazard recognizer (`../gemm/correctness.md` §7).
- LLVM does not see the write of an inline-asm `v_cvt_pk_bf16_f32` (the f32 → bf16 pack of P): in a HIP probe an
  MFMA reading it inside a 4-step dependent loop got 1 wait state (`s_nop 0`), where the ISA requires 2 (Table 38 in
  `../hardware/gfx950/cdna4/ch07_matrix_arithmetic_instructions.md`); in straight-line code it got 2 *(field, E23)*.
  On the hardware, 0 wait states read stale SrcB in every launch at 1, 4 and 8 waves per SIMD, XDL idle or busy
  (with the XDL busy only 0.2–13% of the values, so one launch can miss it); 1 and 2 wait states read none
  *(field, E23)*. Prefer a compiler-emitted pack (an f32 → bf16 `fptrunc`, which gets the 2). If the pack must be
  inline asm, write `sched_barrier(0); s_nop 1; sched_barrier(0)` before the MFMA: written as
  `sched_barrier(0); s_nop 1; MFMA`, the scheduler moved the `s_nop` after the MFMA, which kept 1 wait state; with
  the second fence it got 3–4 *(field, E23)*. Confirm in the ISA that 2 or more wait states sit between the last cvt
  and the MFMA, then gate on bitwise determinism.
- **A clamp can be the hazard carrier.** LLVM inserts no wait states before an inline-asm instruction that reads an
  MFMA result: in a HIP probe the asm read a `16x16x32` MFMA's result 0 wait states after it and read stale values in
  every launch at 1, 4 and 8 waves per SIMD. A compiler-visible VALU op on the value (`v_min(x, cap)` with a runtime
  cap that never fires) made LLVM insert `s_nop 7` (8 wait states) before it, and no launch read a stale value
  *(field, E58)*. Keep the cap a runtime value: a constant LLVM can prove harmless may be folded away with its wait.
  - One anchor per 4-element MFMA result vector protects the whole vector, because one MFMA writes all four: the same
    8 wait states and no stale reads as one per element *(field, E58)*. In a HIP loop where the anchors are a large
    share of each step, one per element was 24.7–27.7% slower than one per vector at 1 wave per SIMD and 53.2–55.8%
    at 8 *(field, E25)*. The saving is the anchors' share of the step: measure it in your kernel.
- **An anchor must read the exact value it protects.** LLVM waits for the MFMA whose result the anchor reads, not
  for another one of the group: with one anchor on the first of two MFMAs, the second's result was read 4 wait states
  after it, stale in every launch at 1, 4 and 8 waves per SIMD; one anchor per vector got 9 or more and no stale
  reads *(field, E26)*. In a HIP loop the group anchor was 6.7–9.3% faster than per-vector anchors because it is
  wrong: every output differed *(field, E59)*. Whether the hole shows depends on how far the schedule puts the read
  from the unanchored MFMA, so check in the ISA that every inline-asm read of an MFMA result has its wait, and gate
  hazard edits on a shape grid with bitwise determinism (`correctness.md`).

In FlyDSL: `../flydsl/attention.md` § schedule_sync §7.

## 8. Waits and barriers
- **Before moving an instruction across a barrier, ask which write-after-read its `s_waitcnt` protects.**
  `s_barrier` waits on no counter (`../hardware/gfx950/memory_and_sync.md` §5). On a bf16 FlyDSL MLA prefill kernel
  (one sequence of at most 1024 rows, D_qk 192, D_v 128, 8 waves, double-buffered LDS), replacing its fenced barrier
  with a bare `s_barrier` let the scheduler move MFMAs and their graded `lgkmcnt` waits past it, two
  `ds_read_b64_tr_b16` still outstanding at the barrier; an `s_waitcnt lgkmcnt(0)` before the barrier restores the
  drain and was within 0.35% of the bare barrier at all 6 shapes (12–64 heads, n_q 128–1024, 2–16 steps, 24–768
  workgroups on 256 CUs) *(field, E27)*. A clean test does not prove a removed drain safe: that kernel stayed bitwise
  identical without it, though its buffer is overwritten one barrier later *(field, E27)*.
- **At a bare barrier, keep a hand-written `lgkmcnt(0)` unless your own A/B shows a gain from removing it.** A
  barrier that carries workgroup-scope fences (`fence syncscope("workgroup") release` before `s_barrier` in the LLVM
  IR, as FlyDSL's `fx.barrier()` emits) gets its own `s_waitcnt lgkmcnt(0)` from the backend; a bare
  `llvm.amdgcn.s.barrier` gets none on gfx950 (LLVM adds a full wait before `s_barrier` only on targets without
  barrier back-off, `SIInsertWaitcnts.cpp`; check the ISA). That drain also retires the wave's outstanding LDS reads,
  so it covers write-after-read too. On the MLA prefill kernel the fenced barrier and a bare barrier with a
  hand-written `lgkmcnt(0)` compiled to the same instructions and timed within 0.1%; removing the hand-written drain
  was within 0.35%, and within 0.9% with `sched_barrier(0)` keeping every consumer before the barrier, at all 6
  shapes *(field, E28)*. Before deleting it at a bare barrier, check, per buffer, that the LDS each read targets is
  overwritten no earlier than two barriers later.
- **Count depth, not waits.** `lgkmcnt` ≤ 15, `vmcnt` ≤ 63, `expcnt` ≤ 7 on gfx950: a count beyond them cannot be
  waited for gradually. What a full drain in place of graded waits costs is the work it exposes: on the MLA prefill
  kernel, one `lgkmcnt(0)` after the V reads instead of graded waits was within 0.5% at all 6 shapes *(field, E60)*.
  Read the wait depths in the ISA after a change, then time it.
- A barrier is also a scheduling boundary for memory operations (register-only work crosses it unless fenced, §2,
  §4) and, in a dual-wave body, the phase lock. Price a
  barrier family at N, N/2 and 0 and re-price after nearby edits (`attribution.md` §5); the
  rendezvous pool tracks co-resident workgroups and barrier-domain width
  (`grid_dispatch.md` §9).

In FlyDSL: `../flydsl/attention.md` § schedule_sync §8.

## 9. Moving work into exposed segments
- Cover the first wait of an exposed LDS-read segment with MFMAs whose operands are already in registers, taken from
  the tail of the preceding GEMM; the gain shrinks as waves per SIMD grow. In a HIP loop shaped like an attention
  backward step (GEMM2: 8 `16x16x32` bf16 MFMAs on register operands, then a burst of `ds_read_b128`, then GEMM3: 8
  MFMAs fed by a read ring), handing GEMM2's last 8 MFMAs to right after the burst was 6.8% (ring depth 2) and 7.2%
  (depth 4) faster at 1 wave per SIMD, 2.8% at 2 waves with depth 4 and within 2% with depth 2, within 2% at 4 waves;
  one MFMA handed was 3.1% faster at 1 wave and 3.5% at 2, within 2% at 4; on top of all 8 reads grouped, 3.4% at 1
  wave and 2.1% at 2 *(field, E31)*. The gains of 2–5% can differ by GPU and are to be timed at your occupancy. Check
  first what those MFMAs covered where they were (below).
- **Dose: start at the target body's ring depth and time one step below and above it.** In the same loop, MFMAs past
  the ring depth bought no further cover, and what an over-dose cost depended on occupancy: at 2 waves per SIMD with
  ring depth 2, dose 8 was 4.5% slower than dose 2; at 1 wave with depth 2, dose 4 was 2.3% faster than dose 2; every
  other dose pair at 1, 2 and 4 waves was within 2% *(field, E32)*. Gaps this small can differ by GPU and are to be
  timed at your occupancy.
- **Place the hand-off right after the reads it covers.** Placed after the next GEMM, the same 8 MFMAs cover nothing
  in that loop: 7.8–8.7% slower than right after the burst at 1 wave per SIMD, 3.4–4.8% at 2 (a gap that can differ
  by GPU), within 2% at 4 *(field, E61)*.
- Ask who covers the wait left behind. If the moved MFMAs hid a drain before a barrier (`lgkmcnt(0)` and `s_barrier`
  after LDS writes), moving them exposes it: in the same loop with such a drain, the 8-MFMA hand-off was 4.4% slower
  at 1 wave per SIMD (a gap that can differ by GPU), 9.7% at 2 and 6.0% at 4 *(field, E62)*, where without the drain
  it gained (first bullet).
- Deepen the read ring first, then hand MFMAs into what is still exposed. In the same loop, grouping all 8 reads in
  the burst was 20.5% faster than a 2-deep ring with the hand-off at 1 wave per SIMD, 8.3% at 2 and 5.3% at 4, and
  within 2% of a 4-deep ring with the hand-off at every occupancy; a 4-deep ring with 4 MFMAs handed was 6.4% faster
  than grouped reads without hand-off at 1 wave, 3.6% at 2 (a gap that can differ by GPU), within 2% at 4
  *(field, E63)*.

## 10. Pipelining and DMA
- **One in-order `vmcnt` for loads and stores:** issue a prefetch before heavy partial stores, never after.
  *(field, E30)* Same prefetch, before the stores +3.4%, a few instructions after them −2.4%.
- **An LDS DMA whose destination the compiler can see forces `vmcnt(0)` before each `ds_read` it cannot prove
  disjoint from it** (mechanism in `../gemm/datapath.md` §4), so the DMA overlaps only register-resident work. On a
  FlyDSL sparse-MLA decode producer with a 2-slot DMA ring (16 heads, top-k 2048), taking the DMA's LDS pointer as
  an offset of the ring allocation made LLVM put `vmcnt(0)` before the chunk's reads (in the ISA 1 → 5 of them at 256
  tokens) and was slower at all 6 grids: 18.6% at 128 workgroups (0.5 per CU, 8 chunks per wave), 6.1% at 136 (16
  chunks per wave), 4.6% at 256 (1 per CU, 8 chunks), 2.4–3.1% at 256 with 16 chunks and at 512 (2 per CU, 4–8
  chunks), the last gaps small enough to differ by GPU *(field, E64)*. Built from an integer address (`inttoptr` of
  the ring address plus the slot offset), the pointer gets no compiler wait, and compiler-visible `ds_read`s overlap
  the next chunk's DMA without asm; the waits are then yours to place (`s_waitcnt vmcnt(N)`, N the DMAs still
  allowed in flight). Placed as `vmcnt(0)` before each chunk's reads, that hand wait cost 2.6–16.4% at five grids (most at
  128 workgroups; the gaps under 5% can differ by GPU) and was within 2% at 256 tokens with 16 chunks per wave
  *(field, E64)*. Read the loop's final ISA for `vmcnt(0)` just
  before a `ds_read` to know which case you are in. Asm reads that carry their own waits also avoid the drain
  (`../gemm/datapath.md` §4) at the price of hand-placed `lgkmcnt` (`lds.md` §2).
- With one barrier per step, the number of LDS buffers is set by the largest distance, in steps, between a buffer's
  refill and its last read: 2 when every wave reads a buffer in the step after its refill (FlyDSL's
  `kernels/gemm/preshuffle_gemm.py:509-524`, `pipeline_2stage`), 3 when some waves read it a step later. On a FlyDSL
  fp8 dense MLA decode whose P·V waves run a step behind its QK waves, two rotating key tiles took the output from
  57 dB to −0.2 dB SNR at batch 8 and 112 (lse unchanged at 147 dB: only the late readers see it); three fixed it
  *(field, E43)*. A missing buffer shows as wrong output, not as time.
- A deeper ring relaxes write-after-read only, never read-after-write.
- Register prefetch of cold per-head loads (LSE, delta): `grid_dispatch.md` §10.
- **Non-temporal hints on the operand streams of the one decode producer timed did not pay; other streams are
  open.** On the fp8 dense MLA decode producer (256–1024
  CTAs), key gathers marked `nt` were 7.3% / 11.3% / 10.8% / 9.9% slower at batch 8 / 32 / 64 / 112, although each
  key is read by one workgroup only: the lanes and successive loads of that workgroup share each 576-byte key row's
  lines. Q loads `nt` were 2.2% slower and partial-output stores `nt` 4.0% slower at batch 8 (a second kernel reads
  them back at once), gaps that can differ by GPU, and both within 2% at batch 32–112 *(field, E39)*. Mark a stream
  `nt` only if no lane, wave, workgroup or later kernel touches its lines again, and measure it. Workspace partials
  are in `gradients.md` §5.
- **Gather prefetch depth in a split-KV producer (few query rows per head):** start with one step in flight in the
  steady state, and race a second where the registers allow it. On the fp8 dense MLA decode producer, holding two
  steps of gathered keys in registers was 2.3–2.9% slower at
  all 8 grids (256–2048 CTAs, 1–8 per CU), gaps that can differ by GPU, and took the producer to 256 VGPRs with 4
  spilled against 242 *(field, E40)*. That is one producer, and its two-step build spilled: a second step that fits
  without spills was not timed. A prologue depth of 2 against 1 was within 0.9% at all 14 grids of two
  producers: that decode producer (1–8 CTAs per CU, 1–4 rounds) and a sparse-MLA LDS-DMA ring (0.5–2 workgroups
  per CU, 4–16 chunks per wave) *(field, E40, E41)*. On that sparse-MLA producer, forcing 4 splits at 128 tokens
  (512 workgroups, 2 per CU, one resident) took 55.8 µs against 29.0 µs at its own 2 splits (256 workgroups)
  *(field, E41)*: count the workgroups a split table makes against the 256 CUs and the residency. Account the extra
  prologue tile so the first iteration consumes it, or it becomes the steady-state depth (`split_kv.md`).
- **The unit a wave takes per step sets how deep its register pipeline can go.** On fp8 paged MQA logits a wave
  that takes a whole 64-token page carries 33 VGPRs per page in flight, eight 16-byte key loads and a scale
  (`../cases/fp8_paged_mqa_logits.md` § Mechanism). A wave that takes one 16-token tile of each page, four waves
  sharing the page, carries 9, two key loads and a scale (estimated), so several pages in flight fit in the
  registers two whole pages take. aiter's FlyDSL 32-head paged logits kernel gives each of its four compute waves
  one 16-token tile of the page; four more waves stream the next page into a two-bank LDS ring, and the query rows
  and weights stay in LDS (S1). A tile per wave was not timed against a page per wave on one kernel: race them.

In FlyDSL: `../flydsl/attention.md` § schedule_sync §10.

## Verify
- Every recipe arm's final ISA differs from its base in a full diff (§2), and every region's MFMAs and TRANS ops
  are named.
- Fence relaxations keep per-region memory-op counts; hazard edits pass a shape grid with bitwise determinism.
- Wait changes are judged by `vmcnt(0)` count and depth distribution, then by `SQ_WAVE_CYCLES` /
  `SQ_WAIT_INST_LDS`, then by wall time.

## Related
`registers_occupancy.md` · `lds.md` · `attribution.md` ·
`correctness.md` · `grid_dispatch.md` · `split_kv.md` ·
`../gemm/schedule_and_locality.md` · `../gemm/correctness.md` ·
`../flydsl/guides.md` § prefetch-data-load · `../flydsl/debug-flydsl-kernel.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §4: **Cluster-boundary fences do work.** *(field, E9)* Removing the fence at the head of a memory cluster: −1.5%
  (spills 31 → 35); a DS-read-only mask (`0x100`) was flat. *(field, E10)* Deleting (not relaxing) the fence before
  the row-sum MFMAs inside a compute cluster cost 2.5% on another forward. Relaxing such a fence to `0x008` paid
  where bare VALU remained between MFMAs; *(field, E11)* on the other forward partial masks read
  −0.15 to −0.50%: price each site.
- §8: **A full drain can sink to the cluster that consumes it** when the buffer it guards is overwritten two
  barriers later. *(field, E29)* +1.4%; without a stagger gate an 8-wave configuration degraded (rel_l2
  0.0027 → 0.0294) while the scored SNR did not move.
- §10: **A second LDS buffer hides latency; where it lost, the cost was throughput.** *(field, E34)* dq K/V
  `BLOCK_KV` 96/64/32 double-buffered: −2.9/−3.2/−2.3%; *(field, E33)* a 256-VGPR dK/dV body with a second Q/dO buffer
  duplicated hoisted LDS addresses into 424 B of scratch: −16.5%. On that dQ kernel a single buffer with a hand-off
  won: issue the next DMA where the transposed-read registers die (`SQ_WAIT_ANY` −41%, measured together with an
  XCD-major grid map *(field, E35)*). A second slot that removes a
  write-after-read barrier can pay (+3.1–3.8% together with a prefetch retune on one sparse-MLA dQ kernel)
  *(field, E36)*, but it is not a rule: *(field, E37)* on a backward at one workgroup per CU it lost 6.0% because
  the second slot moved the next head's `ds_write` burst into a transposed-read burst (`lds.md` §9);
  *(field, E38)* on a dual-wave forward, deepening the ring to drop one barrier lost 2.2% (LDS doubled, spills 4 →
  9; the deeper ring alone cost 1.65%).
- §10: `buffer_load … lds` hits the vL1D like a load to VGPRs *(field, E53)*: workgroups of one CU re-reading a 4 or
  16 KiB footprint sent the `TCP_TCC_READ_REQ` of only the first reader, on both paths; when that reuse disappears is
  in `grid_dispatch.md` §2. Judge request pressure by `TCP_TCC_READ_REQ`, not by DMA instruction count
  (`grid_dispatch.md` §2, §9).

## Evidence

`FlyDSL <version>` is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); `FlyDSL ?`
otherwise. The month is that of the step's timestamps, or, where the number is unverified, of the date it was
reported.
Wall and throughput percentages are signed
(negative = slower) unless the line says faster or slower; time, cycle and counter percentages follow the quantity.

- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; final ISA of each arm compared] QK region with the deployed recipe naming only LDS reads and MFMAs (`r(n/2) m1 r(n/2) m(rest)`) against no recipe, time ratio recipe / none: B1 S1024 H8 D128 causal 0.956 (18.79 against 19.65 µs, 32 workgroups); within 2% at B4 S8192 H64 Hkv8 D64 causal 1.008, D128 causal 0.987, B8 S2048 H64 D128 causal 0.986, B2 S4096 H64 D128 1.004, B1 S2048 H16 D64 0.982; VGPRs 218 with the recipe, 226 without; two VMEM-read (`0x020`) groups added per QK call: instruction stream identical (aiter FlyDSL fp8 dual-wave forward, gfx950) check: checks/attention__schedule_sync__02_2_sched_group_barrier_recipes/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; final ISA of each arm compared] 2 reads pinned beside each MFMA (`(r2 m1)×n`) over the deployed split recipe at D128: B4 S8192 H64 causal 1.024, B1 S1024 H8 causal 1.019, B8 S2048 H64 causal 1.015, B2 S4096 H64 1.014; a leading read group larger than the read count over pinned (time ratio pinned / leading): B4 S8192 H64 D64 causal 0.957, B8 S2048 H64 D128 causal 0.972, B2 S4096 H64 D128 0.979, B1 S2048 H16 D64 0.979, B4 S8192 H64 D128 causal 0.987, B1 S1024 H8 D128 causal 1.014; VGPRs deployed 218, pinned 218, leading group 234 (aiter FlyDSL fp8 dual-wave forward, QK region) check: checks/attention__schedule_sync__02_2_sched_group_barrier_recipes/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; final ISA of each arm compared] MFMA anchors covering half the QK region's MFMAs over the deployed count: B4 S8192 H64 D128 causal 1.022, B8 S2048 H64 D128 causal 1.023, B1 S2048 H16 D64 1.033; B4 S8192 H64 D64 causal 0.990, B1 S1024 H8 D128 causal 0.992, B2 S4096 H64 D128 1.004; anchors n+2 against n: instruction stream identical (aiter FlyDSL fp8 dual-wave forward) check: checks/attention__schedule_sync__02_2_sched_group_barrier_recipes/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; final ISA of each arm compared] a recipe placed after a `sched_barrier(0)` against the fence alone: register-normalised instruction stream identical; both `sched_barrier(0)` around each loop `s_barrier` dropped, or relaxed to `0x008` (the two byte-identical in opcodes): per-segment counts of MFMA, VALU, exp, DS and VMEM ops unchanged in every barrier segment, opcode order changed; time ratio fenced / dropped: B4 S8192 H64 D64 causal 0.979; B4 S8192 H64 D128 causal 1.001, B1 S1024 H8 D128 causal 1.008, B2 S4096 H64 D128 1.003, B1 S2048 H16 D64 0.996, B8 S2048 H64 D128 causal 0.997 (aiter FlyDSL fp8 dual-wave forward) check: checks/attention__schedule_sync__02_2_sched_group_barrier_recipes/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=1, final ISA of each arm compiled and compared, no timing, run again on a second GPU] `iglp_opt(1)` moved from the step's head to mid-region, or called twice: ISA byte-identical to the deployed one; removed, ids 0, 2, 3, a second call (`iglp_opt(3)`) in the exp + P·V block, or the region cut by `sched_barrier(0)`: ISA changed; ids 2 and 3 identical to each other; longest run of `v_exp` with no MFMA between in the exp + P·V block 8 in every arm; `lgkmcnt(0)` in the S-MFMA block: none 2, `iglp_opt(1)` 1, `iglp_opt(2)` 10, hand recipe copying strategy 1 (36×{DS 2, MFMA 1}) 10 and byte-identical to `iglp_opt(2)`, hand recipe naming every class (12×{MFMA 1, DS 2, TRANS 1, VALU 2}) 10, either recipe with `iglp_opt(1)` added 1 (bf16 FlyDSL MLA prefill, one sequence of at most 1024 rows, 12 heads, D_qk 192, D_v 128, n_q 128 and 893) check: checks/attention__schedule_sync__03_3_iglp_opt/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] time ratio hand recipe / `iglp_opt(1)`, copy of strategy 1 and every-class recipe: 12 heads n_q 893 1.080 / 1.078 (12.84 / 12.80 against 11.88 µs), n_q 512 1.054 / 1.053, n_q 1024 1.113 / 1.113, 64 heads n_q 893 1.034 / 1.039, n_q 128 1.004 / 1.000; every-class recipe with `iglp_opt(1)` added over the recipe alone: 0.926, 0.944, 0.892, 0.962, 0.996 (same order) (bf16 FlyDSL MLA prefill, one sequence of at most 1024 rows, D_qk 192, D_v 128, causal) check: checks/attention__schedule_sync__03_3_iglp_opt/check_2.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; per-region ISA counts at n_q 3072] both `sched_barrier(0)` around the main-loop `s_barrier` relaxed to `0x008`, or around every `s_barrier`: time ratio deployed / relaxed 0.998–1.000 at all 5 shapes; MFMA, `ds_read` and `buffer_load` counts per barrier-delimited region identical in all builds, 6 VALU/SALU instructions reordered in one region, 250 VGPRs; both deleted, ratio deployed / deleted: n_q 1024 n_kv 66048 0.984, n_q 3072 n_kv 66048 0.975, n_q 7680 n_kv 33792 0.970, n_q 7680 n_kv 66048 0.973, n_q 16384 n_kv 16384 0.970 (FlyDSL fp8 dual-wave MLA prefill with LSE, 12 heads, D_qk 192, D_v 128, not causal, 2 sequences) check: checks/attention__schedule_sync__04_4_sched_barrier_fences_price_each_site/check_1.py
- E9 [2026-09, gfx950, FlyDSL ?, N=?, lab A/B with a same-binary null control] deleting the `_sched_barrier(0)` at the head of the memory cluster: −1.5%, spill 31 → 35 and two scratch ops in the fast loop; a half-open mask `0x100` (DS reads only): flat (FlyDSL dualwave_swp attention forward, d64 B4 Hq64 Hkv8 S8192 causal)
- E10 [2026-08, gfx950, FlyDSL ?, N=2, two readings against the batch's controls, palindromic] `SBSM=0`, dropping only the `_sched_barrier(0)` inside `softmax_half` (before its row-sum MFMAs): spill 4, 246 instructions, 1.8961/1.8718 ms, −2.5% (gpt-oss D=64 attention forward, dual-wave, B=4)
- E11 [2026-09, gfx950, FlyDSL ?, N=5, 5–6 palindromic passes per arm] partial `sched_barrier` masks, the fences they were applied to not named in the record: `0x008` −0.15%, `0x002` −0.20%, an added fence after the row-sum MFMAs −0.12% (step 17); `0x8`/`0xA` on the 6 folded cluster syncs −0.21%, `0x40A` −0.50%, the same masks on the 4 cluster-head fences −0.29% (step 18) (gpt-oss D=64 attention forward, dual-wave, B=4)
- E12 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; ISA read per arm] the `sched_barrier(0)` after each logits MFMA relaxed to `0x008`, time ratio deployed / relaxed: batch 2 0.997, 8 0.977, 32 0.968, 112 0.981 (0.957–1.007 across the runs, no difference); the wait before the logits MFMAs `lgkmcnt(2)` (36 MFMAs) → mostly `lgkmcnt(1)` (30); the fence after each P·V MFMA relaxed: 1.000, 1.005, 1.006, 1.020 (0.990–1.051 across the runs) (FlyDSL fp8 dense MLA decode over paged fp8 KV, 96 heads, query length 1, page size 1, 112431-entry page table) check: checks/attention__schedule_sync__04_4_sched_barrier_fences_price_each_site/check_3.py
- E13 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; final ISA of each arm read] `s_setprio` level 2 and 3 over QK and P·V against the deployed level 1: time ratio 0.9998–1.0000 at n_q × n_kv 1024², 4096², 256 × 8192; the ISA differs only in the immediates (FlyDSL fp8 MLA prefill, 12 heads, D_qk 192, D_v 128, not causal, plain launch) check: checks/attention__schedule_sync__05_5_s_setprio/check_1.py
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] `s_setprio` kept with immediate 0 against the deployed level-1 windows over QK and P·V, ratio 1.000 / 1.006 / 1.006 at n_q × n_kv 1024² (48 workgroups) / 4096² (192) / 256 × 8192 (split-K 8, 96) (FlyDSL fp8 MLA prefill, 12 heads, D_qk 192, D_v 128, not causal) check: checks/attention__schedule_sync__05_5_s_setprio/check_1.py
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] P·V window released before its phase barrier against after it (deployed): ratio 0.9996 / 0.9993 / 0.9998 at 1024² / 4096² / 256 × 8192 (FlyDSL fp8 MLA prefill, 12 heads, D_qk 192, D_v 128, not causal) check: checks/attention__schedule_sync__05_5_s_setprio/check_3.py
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] no `s_setprio` against `s_setprio` kept with immediate 0: ratio 1.003 / 0.997 / 1.007 at 1024² / 4096² / 256 × 8192 (FlyDSL fp8 MLA prefill, 12 heads, D_qk 192, D_v 128, not causal) check: checks/attention__schedule_sync__05_5_s_setprio/check_1.py
- E17 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] plain launch, no `s_setprio` against the deployed level-1 windows: 1.003 / 1.003 / 1.013 at 1024² (48 workgroups) / 4096² (192) / 256 × 8192 (96); persistent launch, level-1 windows against none (deployed): 1.016 at 3072 × 66048 (256 workgroups), 1.010 at 16384² (FlyDSL fp8 MLA prefill, 12 heads, D_qk 192, D_v 128, not causal) check: checks/attention__schedule_sync__05_5_s_setprio/check_1.py
- E20 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] LLVM options against the deployed build (default strategy, post-RA scheduling off), time ratio arm / deployed: `max-memory-clause` + post-RA scheduling 0.960 (B1 S16384 Hq128 Hkv16 D64 causal), 1.016 (B4 S8192 Hq64 Hkv8 D64 causal), 1.008 (B4 S8192 D128 causal), 0.984 (B2 S4096 D128), 0.988 (B1 S1024 H8 D128 causal); `max-ilp` 0.982, 1.025, 0.998, 0.985, 1.005; `iterative-ilp` 0.990, 1.020, 1.048, 0.992, 1.110, outputs correct and deterministic (aiter FlyDSL fp8 dual-wave forward) check: checks/attention__schedule_sync__06_6_llvm_scheduler_strategy_and_options/check_1.py
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] `max-memory-clause` with post-RA scheduling off, ratio arm / deployed: 0.956 (B1 S16384 Hq128 Hkv16 D64 causal), 0.993 (B4 S8192 Hq64 Hkv8 D64 causal), 1.013 (B4 S8192 D128 causal), 0.997 (B2 S4096 D128), 1.074 (B1 S1024 H8 D128 causal) (aiter FlyDSL fp8 dual-wave forward) check: checks/attention__schedule_sync__06_6_llvm_scheduler_strategy_and_options/check_1.py
- E22 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] ratio arm / deployed: `max-memory-clause` + post-RA scheduling 0.998 / 0.999 / 1.000 / 0.996, `max-ilp` 1.012 / 1.005 / 1.005 / 1.010 at batch 8, 48, 112 (112431-entry page table) and batch 8 (4096-entry) (FlyDSL fp8 dense MLA decode, 96 heads, query length 1, page size 1) check: checks/attention__schedule_sync__06_6_llvm_scheduler_strategy_and_options/check_2.py
- E23 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, wait states read from the compiled ISA; stale outputs compared bit for bit, 60 launches per arm and occupancy, run again on a second GPU] fewest wait states between an inline-asm `v_cvt_pk_bf16_f32` and the `16x16x32` bf16 MFMA reading it as SrcB: straight line 2, 4-step dependent loop 1, the loop with `sched_barrier(0); s_nop 1` 1 (the `s_nop` scheduled after the MFMA), with `sched_barrier(0); s_nop 1; sched_barrier(0)` 3–4; cvt and MFMA in one asm block at 0 wait states: stale output in every launch at 1, 4 and 8 waves per SIMD, XDL idle or busy; at 1, 2 or 8 wait states: no stale launch; the compiler-emitted `fptrunc` pack got 2 (HIP probe) check: checks/attention__schedule_sync__07_7_hazards/check_1.py
- E25 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, run again on a second GPU] one `v_min` anchor per element (8 a step) over one per 4-element vector (2 a step): time ratio 1.247 / 1.277 at 1 wave per SIMD (256 / 2048 steps; 26.82 against 21.50 µs at 256), 1.532 / 1.558 at 8 waves per SIMD; outputs bitwise identical (HIP loop of MFMAs whose results an inline-asm cvt reads) check: checks/attention__schedule_sync__07_7_hazards/check_2.py
- E26 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, wait states read from the compiled ISA; stale outputs compared bit for bit, 60 launches per arm and occupancy, run again on a second GPU] two MFMAs whose results an inline-asm cvt reads: one clamp anchor on the first vector only, the second MFMA's result read 4 wait states after it, stale in every launch at 1, 4 and 8 waves per SIMD; one anchor per vector 9 or more wait states, one per element 8, no stale launch (HIP probe) check: checks/attention__schedule_sync__07_7_hazards/check_1.py
- E27 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; ISA read; outputs compared bit for bit] bare `s_barrier` with a hand-written `s_waitcnt lgkmcnt(0)` against a bare `s_barrier` without it (MFMAs and graded waits scheduled past it, two `ds_read_b64_tr_b16` outstanding at it): ratio 0.997 / 0.999 / 0.997 / 0.998 / 0.997 / 0.998 at 12 heads n_q 893, 128, 384, 1024, 48 heads n_q 1024, 64 heads n_q 256 (2–16 steps a walk, 24–768 workgroups); the bare and the scheduling-fenced bare barrier bitwise equal to the deployed fenced barrier in every launch (bf16 FlyDSL MLA prefill, one sequence of at most 1024 rows, D_qk 192, D_v 128, causal) check: checks/attention__schedule_sync__08_8_waits_and_barriers/check_1.py
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] bare `s_barrier` + hand-written `lgkmcnt(0)` against the deployed fenced barrier: 0.9992–1.0001 at all 6 shapes, the same instructions apart from register names; against a bare barrier without it 0.997–0.999; against a bare barrier after `sched_barrier(0)` without it 0.991–0.995 (12–64 heads, n_q 128–1024) (bf16 FlyDSL MLA prefill, one sequence of at most 1024 rows, D_qk 192, D_v 128, causal) check: checks/attention__schedule_sync__08_8_waits_and_barriers/check_1.py
- E29 [2026-07, gfx950, FlyDSL 0.2.2, N=3, same-session interleaved A/B, 3 candidate readings against 4 base readings, intervals disjoint] memory-cluster drain sunk to the consuming compute cluster, gated off under stagger: 1132.0/1132.8/1131.2 against 1116.3/1115.8/1117.0/1116.9 TF/s, recorded as +1.39% (also recorded as +1.42%, 1116.5 → 1132.4); ungated, the 8-wave stagger configuration failed 1 of 22 checks, full-causal rel_l2 0.0294 > 0.020, SWA 0.0027 → 0.0112, while the scored SNR stayed 51.26; gated, rel_l2 back to 0.0027/0.0028 (hd64 attention forward, Sq=Skv=16384, B=1)
- E30 [2026-08, gfx950, FlyDSL ?, N=3, scored bench, three runs; the two probe arms single readings] next head's Q/dO prefetch moved ahead of GEMM3's 4 dQ partial stores: ratio 0.87539 → 0.90939/0.90877/0.91268, D128 804.8 → 836.4/832.7/833.9 TF/s, whole-kernel `vmcnt(0)` 16 → 1; probe 831.2 against 804.0 (+3.4%), the same prefetch a few instructions after the stores 785.0 (−2.4%); `dma_grp=2`: `s_waitcnt vmcnt` 89 → 18, 0.8291 (−5.3%); also reported: wait depths (7..0) → (11..4), unverified (gpt-oss D=128 fused attention backward, B=2 Hq64/Hkv8 Sq=Skv=8192 full causal, BLOCK_KV 128, 4 waves, occupancy 1)
- E31 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, run again on a second GPU] time ratio no hand-off / hand-off right after the read burst: 8 MFMAs handed, ring depth 2 / 4: 1.068 / 1.072 at 1 wave per SIMD, 1.014 / 1.028 at 2, 1.011 / 1.012 at 4; 1 MFMA handed, depth 2: 1.031, 1.035, 1.004; all 8 reads grouped, 8 handed: 1.034, 1.021, 1.012; outputs bitwise equal (HIP loop: GEMM2 of 8 `16x16x32` bf16 MFMAs, a `ds_read_b128` burst, GEMM3 of 8 MFMAs fed by a read ring, 256 steps, segments pinned by `sched_barrier(0)`) check: checks/attention__schedule_sync__09_9_moving_work_into_exposed_segments/check_1.py
- E32 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, run again on a second GPU] dose pairs, time ratio second / first: ring depth 2, dose 2 against 4: 0.977 / 1.013 / 0.998 at 1 / 2 / 4 waves per SIMD; dose 2 against 8: 0.996 / 1.045 / 1.002; ring depth 4, dose 4 against 8: 1.010 / 1.011 / 0.998; dose 2 against 4: 0.998 / 0.996 / 1.000 (the HIP hand-off loop of E31) check: checks/attention__schedule_sync__09_9_moving_work_into_exposed_segments/check_1.py
- E33 [2026-07, gfx950, FlyDSL ?, N=1, scored bench, one reading per arm; ISA dump] dK/dV Q/dO DMA marked `nt`: 731.5 against 791.3 TF/s, −7.6%; dK/dV Q/dO LDS double buffer with next-head DMA prefetch: 663.0, −16.5%, from 424 B of scratch for duplicated LDS address sets; with the DMA in flight, `vmcnt(0)` drains 16 → 85, and 16 → 109 with the hand-over moved past the last `ds_read` (hd64 attention backward, Sq=Skv=16384, B=1, Hq=128 Hkv=16)
- E34 [2026-07, gfx950, FlyDSL ?, N=?, ?] dQ K/V double buffering at BLOCK_KV 96/64/32: −2.9%/−3.2%/−2.3%, SNR 52.29; at BLOCK_KV 32 its LDS was 2/3 of the deployed single buffer and it still lost (hd64 attention backward, dQ kernel, Sq=Skv=16384, B=1; listed among the closed options)
- E35 [2026-07, gfx950, FlyDSL ?, N=2 for the kept tree, scored bench; PMC counters] register-neutral hand-over, next DMA issued where half the `k_tr` registers die, kept together with an XCD-major dQ grid map: 793.5 and 792.7 against 787.6 TF/s, the map alone 789.1; `SQ_WAIT_ANY` −41%, coexec +13% for the two together, not split (hd64 attention backward, dQ kernel, Sq=Skv=16384, B=1)
- E36 [2026-07, gfx950, FlyDSL ?, N=?, ?] cross-pair LDS double buffer (KVBUF 2 → 4; pair p writes set p%2, so the post-P·V WAR barrier goes, 2 → 1 barrier per pair) together with QK KV-read prefetch depth 4: +3.8% pro cr4, +3.1% flash cr4, det=0, SNR bit-exact; the barrier and the prefetch depth are not priced apart (DeepSeek-V4 sparse-MLA attention backward, dQ kernel `pvk32`; Primus-Turbo 51b4bebf9, its message and `primus_turbo/flydsl/attention/kernels/sparse_mla_v2/dsa_bwd.py`)
- E37 [2026-08, gfx950, FlyDSL ?, N=?, scored bench] `QDO_PP` (second Q/dO LDS slot, head-step WAR barrier dropped): `s_barrier` 35 → 19, VGPR 455 → 481, 0.8201, −6.0%; the cause was later re-measured on the D=64 body with registers held flat and attributed to the next head's `ds_write` burst landing inside GEMM3's transposed-read burst (gpt-oss D=128 fused attention backward, B=2 Sq=Skv=8192)
- E38 [2026-08, gfx950, FlyDSL ?, N=?, scored bench per arm; the decomposition from in-process readings] 4-deep K/V ring with one barrier at the iteration boundary: fwd64 0.98704 (−2.2%); the 4-deep ring with both barriers kept 1.9030 against 1.8721 ms (deepening alone −1.65%), so the barrier gave back 1.30%; the build also paid LDS ×2 and spill 4 → 9 (gpt-oss D=64 attention forward, dual-wave, B=4)
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] streams marked non-temporal, time ratio `nt` / deployed: key gathers 1.073 / 1.113 / 1.108 / 1.099 at batch 8 / 32 / 64 / 112 (256 / 512 / 512 / 1024 CTAs); Q loads 1.022 / 1.012 / 1.003 / 1.009; partial-output stores 1.040 / 1.008 / 1.001 / 1.003 (FlyDSL fp8 dense MLA decode producer, 96 heads, query length 1, page size 1) check: checks/attention__schedule_sync__10_10_pipelining_and_dma/check_2.py
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] steady-state gather depth 2 over the deployed depth 1: 1.023–1.029 at all 8 grids (batch 8, 32, 40, 80, 112 at their own 256–1024 CTAs, and forced 256, 1024, 2048 CTAs, 1–8 per CU, one resident), 256 VGPRs with 4 spilled against 242; the deployed prologue depth 2 over depth 1: 0.997–1.008 at the same 8 grids (FlyDSL fp8 dense MLA decode producer, 96 heads, query length 1, page size 1) check: checks/attention__schedule_sync__10_10_pipelining_and_dma/check_1.py
- E41 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] the deployed DMA prologue of 2 chunks over 1 chunk: 0.996–1.003 at 6 grids (64–256 tokens, 128–512 workgroups, 0.5–2 per CU, 4–16 chunks per wave); 128 tokens: 28.99 µs at the producer's own 2 splits (256 workgroups), 55.84 µs with 4 splits forced (512 workgroups, one resident per CU) (FlyDSL sparse-MLA decode producer with a 2-slot LDS-DMA ring, 16 heads, top-k 2048) check: checks/attention__schedule_sync__10_10_pipelining_and_dma/check_3.py
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, output SNR against the reference, run again on a second GPU] two rotating LDS key tiles with one barrier a step, the P·V waves a step behind the QK waves: output SNR −0.22 / −0.21 dB at batch 8 / 112 against 57.13 / 57.23 dB with the deployed three; lse SNR 146.9 / 147.3 dB in both (FlyDSL fp8 dense MLA decode, 96 heads, query length 1, page size 1) check: checks/attention__schedule_sync__10_10_pipelining_and_dma/check_1.py
- E44 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; ISA read] no fence after the logits MFMAs over the deployed `sched_barrier(0)` after each, 3-deep source prefetch: 1.010 / 1.040 / 1.063 / 1.061 / 1.053 at batch 2 / 8 / 32 / 64 / 112; with the fence `lgkmcnt(2)` before the logits MFMAs, without it 0 or 1, VGPRs equal (FlyDSL fp8 dense MLA decode over paged fp8 KV, 96 heads, query length 1, page size 1) check: checks/attention__schedule_sync__04_4_sched_barrier_fences_price_each_site/check_2.py
- E45 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] `s_setprio(2)` against none (deployed), ratio arm / deployed: on the MFMA waves over the softmax 1.001 / 1.000 / 0.998 / 0.999 and over QK 0.999 / 1.002 / 1.003 / 0.999; on the converting waves 1.017 / 1.029 / 1.031 / 0.998, at batch 8, 48, 112 (112431-entry page table) and batch 8 (4096-entry) (FlyDSL fp8 dense MLA decode, 96 heads: 3 QK/softmax waves, 5 convert + P·V waves) check: checks/attention__schedule_sync__05_5_s_setprio/check_2.py
- E46 [2026-10, gfx950, FlyDSL 0.3.2, N=2 for the candidate and 1 for the incumbent on the run's bench harness (11-case total, cache cleared per run); the gain from the ablation ladder, 3 pairs] softmax exponent rewritten as `exp2(fma(s, scale2, -m))` per score plus `slp-threshold=100000`: main-path packed ops 4 `v_pk_fma_f32` (the rewrite under default SLP; 12 packed mul/add before it) → 0, 256 VGPRs and 29 spills unchanged; total 7.768 → 7.288 / 7.300 ms; ablation +6.85% when kept, +6.88% measured by the ablation (one-sided 95% bounds +6.82…+6.94%), 11/11 cases faster; the rewrite under default SLP was not timed, so SLP's own share is unpriced (96-head MLA decode, fp8 KV, batch 8–112)
- E51 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=20 rounds in random order, A-vs-A within 0.15%; op micro-benchmark N=10, `s_memtime`] a bf16 MFMA decode loop built with and without `-mllvm -slp-threshold=100000`: 8 `v_pk_fma_f32` + 16 `v_pk_mul_f32` against 0 packed, 98–109 VGPRs, no spill; the threshold 6.30–10.98% slower in three of four cells; independent packed ops 0.55–0.76× the cycles per f32 result of `v_fma_f32` / `v_mul_f32` at 1–2 waves per SIMD (HIP micro-benchmark)
- E53 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), rocprofv3 PMC, N=5 dispatches per configuration, readings identical] 8 workgroups per CU each reading F bytes once by `buffer_load_dwordx4 … lds` or into VGPRs: `TCP_TCC_READ_REQ` with a CU's workgroups reading the same bytes 20 µs apart against each its own, 8192 against 65536 at F = 4 KiB, 32768 against 262144 at 16 KiB, equal on both paths (HIP probe)
- E55 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] no `iglp_opt` over `iglp_opt(1)` in the S region (deployed): 1.037 (12 heads n_q 893, 11.88 against 12.32 µs), 1.026 (n_q 512), 1.042 (n_q 1024), 1.005 (n_q 128), 1.015 (64 heads n_q 893); `iglp_opt(3)` added in the exp + P·V region: 0.999–1.002 at the same 5 (bf16 FlyDSL MLA prefill, one sequence of at most 1024 rows, D_qk 192, D_v 128, causal) check: checks/attention__schedule_sync__03_3_iglp_opt/check_2.py
- E56 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] level 1 raised once and never dropped against the deployed windows: 0.996 / 1.010 / 1.011 at 1024² / 4096² / 256 × 8192 (FlyDSL fp8 MLA prefill, 12 heads, D_qk 192, D_v 128, not causal) check: checks/attention__schedule_sync__05_5_s_setprio/check_1.py
- E57 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, final ISA compiled and compared, no timing, run again on a second GPU] `amdgpu-sched-strategy=max-occupancy`: opcode sequence identical to the default build; the `max-memory-clause` + post-RA scheduling, `max-ilp`, `iterative-ilp` and `slp-threshold` arms changed it (aiter FlyDSL fp8 dual-wave forward) check: checks/attention__schedule_sync__06_6_llvm_scheduler_strategy_and_options/check_2.py
- E58 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, wait states read from the compiled ISA; stale outputs compared bit for bit, 60 launches per arm and occupancy, run again on a second GPU] an inline-asm cvt reading a `16x16x32` bf16 MFMA's result: no clamp 0 wait states, stale in every launch at 1, 4 and 8 waves per SIMD; `v_min(x, cap)` per element (runtime cap): 8 wait states (`s_nop 7`), no stale launch; one `v_min` per 4-element vector: 8 wait states, no stale launch (HIP probe) check: checks/attention__schedule_sync__07_7_hazards/check_1.py
- E59 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, run again on a second GPU] one anchor per vector over one per pair of vectors (unsafe): 1.067 / 1.075 at 1 wave per SIMD (256 / 2048 steps), 1.093 / 1.085 at 8; every output of the per-pair arm differed from the per-element arm (HIP loop of MFMAs whose results an inline-asm cvt reads) check: checks/attention__schedule_sync__07_7_hazards/check_2.py
- E60 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] a full `lgkmcnt(0)` after the V-fragment reads instead of graded waits, ratio arm / deployed: 1.001 / 1.000 / 0.998 / 0.995 / 1.004 / 1.005 at 12 heads n_q 893, 128, 384, 1024, 48 heads n_q 1024, 64 heads n_q 256 (bf16 FlyDSL MLA prefill, one sequence of at most 1024 rows, D_qk 192, D_v 128, causal) check: checks/attention__schedule_sync__08_8_waits_and_barriers/check_1.py
- E61 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, run again on a second GPU] 8 MFMAs handed after the whole GEMM3 over right after the read burst, ring depth 2 / 4: 1.078 / 1.087 at 1 wave per SIMD, 1.034 / 1.048 at 2, 1.015 / 1.019 at 4 (the HIP hand-off loop of E31) check: checks/attention__schedule_sync__09_9_moving_work_into_exposed_segments/check_1.py
- E62 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, run again on a second GPU] loop with LDS writes drained (`lgkmcnt(0)` + `s_barrier`) before the burst, ring depth 2: 8 MFMAs handed over no hand-off 1.044 / 1.097 / 1.060 at 1 / 2 / 4 waves per SIMD (the HIP hand-off loop of E31) check: checks/attention__schedule_sync__09_9_moving_work_into_exposed_segments/check_1.py
- E63 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, run again on a second GPU] all 8 reads grouped in the burst with 8 MFMAs handed over ring 2 with 8 handed: 0.795 / 0.917 / 0.947 at 1 / 2 / 4 waves per SIMD; over ring 4 with 8 handed: 1.019 / 1.003 / 0.998; grouped without hand-off over ring 4 with 4 handed: 1.064 / 1.036 / 1.007 (the HIP hand-off loop of E31) check: checks/attention__schedule_sync__09_9_moving_work_into_exposed_segments/check_1.py
- E64 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; `vmcnt(0)` counted in the final ISA] DMA to an LDS pointer taken off the ring allocation over the deployed pointer built by `inttoptr`: 1.186 (64 tokens, 128 workgroups, 8 chunks per wave), 1.046 (128 tokens, 256, 8), 1.061 (136 tokens, 136, 16), 1.024 (256 tokens, 256, 16), 1.031 (128 tokens, 512 forced, 4), 1.027 (256 tokens, 512 forced, 8); `vmcnt(0)` in the ISA 1 → 5 at 256 tokens, 10 → 14 at 64; the deployed hand wait `vmcnt(N)` replaced by `vmcnt(0)`: 1.164, 1.054, 1.034, 1.009, 1.033, 1.026 (same order); outputs equal to the deployed kernel's (FlyDSL sparse-MLA decode producer with a 2-slot LDS-DMA ring, 16 heads, top-k 2048) check: checks/attention__schedule_sync__10_10_pipelining_and_dma/check_3.py
- E65 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU; ISA read per arm] the compute/memory cluster-boundary fences deleted, or relaxed to `0x008`: ISA with `0x008` byte-identical, deletion moved 2 instructions; ratio arm / deployed 0.999–1.000 at batch 2, 8, 32; at batch 112 0.986 deleted and 1.014 relaxed (0.954–1.034 across the runs, no difference) (FlyDSL fp8 dense MLA decode over paged fp8 KV, 96 heads, query length 1, page size 1) check: checks/attention__schedule_sync__04_4_sched_barrier_fences_price_each_site/check_3.py
- S1 ROCm/aiter@a6c759b1f:aiter/ops/flydsl/kernels/mqa_logits/fp8_paged_mqa_logits_gfx950.py:6 one 8-wave workgroup per (sequence, split-KV slice): waves 0-3 each compute one 16-token tile of the page (:409-412), waves 4-7 stream the next page into the idle LDS bank (:8); the live query rows and their weights are copied into LDS in the prologue (:269-301); 32 heads, head dim 128 and 64-token pages only (:29-32, :534-539); the launcher aims at three resident workgroups per CU (:586-601)
