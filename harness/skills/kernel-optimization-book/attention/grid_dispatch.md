---
title: "Attention — grid, dispatch order and XCD placement, audited before the kernel body"
kind: topic
lever: attn_grid_dispatch
ops: [attention, mla]
gens: [gfx950]
dtypes: [bf16]
regimes: [many query rows, dQ dK dV, split-kv combine, causal, sliding-window, rectangular, gqa]
flydsl: 0.3.2
basis: measured N=3 (paired CUDA-graph replay times with the cache flushed, run again on a second GPU); the opening paragraph and the unverified records rest on field records
sources:
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:1000
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:4418
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_interface.py:1075
  - cases/dsa_sparse_mla_8_heads.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fp8_paged_mqa_logits_32_heads.md
  - cases/gated_attention_many_tokens_gluon.md
  - cases/mla_causal_output_gate_gluon.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_varlen_many_query_rows.md
  - cases/paged_gqa_attention_triton_16_heads.md
---

# Grid and dispatch for an attention kernel

> Which workgroup gets which `(batch, head, tile)`, in what order, and where the padding falls is index arithmetic
> outside the kernel body. On one attention backward it paid more than the body: index-only changes (XCD-major decode,
> LPT order, padding origin) with an LDS hand-over and an LSE fold gave +7% where body tuning had returned ~1%
> *(field, E1, E2)*.

## Route here when
- You start an attention kernel, or the body stopped paying.
- A causal, windowed or rectangular shape is slower than its FLOP fraction suggests. Compute (masked time) /
  (unmasked time × the fraction of (q, k) pairs the mask keeps) at your shape: on aiter's Triton flash-attention
  forward causal ran at 0.49× of FLOP-proportional speed with 256 q-tiles × heads (one wave on 256 CUs) and
  0.83-0.86× at 4096; a paged attention with a 2047-key window 0.27× at batch 8 *(field, E39)*. The shortfall is
  largest when the grid is about one wave of workgroups or less; the measurement does not separate dispatch imbalance
  from per-tile masking cost.
- You merge GQA heads into one workgroup, or change the waves per workgroup.
- A consumer kernel (combine, reduce) reads a producer's output.

**Somewhere else if:** few query rows per head, split KV and the combine → `split_kv.md`; dQ/dK/dV
workspace and fusion → `gradients.md`; generic round counting and tile pricing →
`../gemm/grid_pricing.md`.

## 1. The audit, in order
1. What do co-resident workgroups reuse? Make that axis adjacent inside an XCD (§2).
2. Is the work per workgroup uniform? If not, the dispatch order is a list schedule (§4).
3. Where does the tile padding fall — on the most or the least expensive tile (§5)?
4. Which axis does the grid spread over? Key the tile heuristic on it (§6).
5. How many `(batch, kv-head)` slices are live per XCD at once (§7)?

Judge changes here by wall time, `SQ_WAIT_ANY` and `SQ_VALU_MFMA_COEXEC_CYCLES`, not by the L2 hit rate.

## 2. XCD-major mapping
- Workgroups whose flat ids are equal mod 8 run on the same XCD (`XCC_ID == id % 8` in every launch probed
  *(field, E40)*; FlyDSL's launcher states the same, `flash_attn_interface.py:1075`). Key co-located work to `i % 8` as
  a group, not to an absolute XCD number. Each XCD has its own 4 MB L2 (`../gemm/schedule_and_locality.md` §2).
- **Give each XCD a whole block of the workgroups that read the same K/V only once the keys read per call approach
  the 256 MiB MALL.** On a FlyDSL MLA decode (5 sharer workgroups per chunk) the per-XCD remap made no difference at
  33-132 MiB of keys per call; plain order took 3.5% longer at 198 MiB and 5.7% at 396 MiB with 1 split (no
  difference at 396 MiB with 4 splits) *(field, E41)*. Gains this small can differ by GPU: compute the footprint, and
  time both orders above it. Not timed on grids many rounds deep or on backward bodies: race it there.
- **Use the remainder-spreading permutation** `x*(G//8) + min(x, G%8) + bid//8` with `x = bid % 8`
  (`../gemm/schedule_and_locality.md` §2): a bijection for every grid size 1 to 32,767, while the plain
  `x*(G//8) + bid//8` fails whenever `G % 8 != 0` *(field, E40)*, so the `num_kv_heads % 8 == 0` gate goes away.
- **Check bijectivity over every grid you launch**: a remap validated on `(B, Hkv)` faulted on a one-batch chunk grid.
- **Compute what `flat_id % 8` already is before changing anything.** A head-fast grid with `Hq % 8 == 0` gives
  `flat_id % 8 == h % 8`: with kv head `h % Hkv` every XCD already holds one kv head (Hq 32-64 with Hkv 8, Hq 64 with
  Hkv 4) and a remap changes nothing; with `h // (Hq / Hkv)` every XCD holds all 8 at Hq 64, Hkv 8 *(field, E40)*.
  FlyDSL's forward applies its head-slow remap to non-causal grids only (`flash_attn_utils.py:1000-1013`).
- **Rows that share nothing want balance, not locality.** A row-fastest `(rows, splits)` grid with `rows % 8 == 0`
  runs every split of row r on one XCD, so rows of unequal length load the XCDs unequally. Rotate the row by the
  split index (`row = (x + y) % rows`, bit-identical): on a Triton paged GQA decode with lengths uniform in 1-32,768
  the unrotated grid took 5.7-7.8% longer at batch 32, 64 and 80 (2.5-4.3% at batch 8 and 44), no difference at batch
  16, 30 or with equal lengths *(field, E42)*. The computed per-XCD imbalance did not predict the gain: time the
  rotation on your length distribution.
- **vL1D is a reuse level for sharers only while the data is still there when the next sharer reads it.** 8 sharers
  on one CU sent 1/8 of the L2 read requests read together, but 0.91-0.94 at 64-128 KiB read 3 µs apart
  *(field, E43)*. Count `TCP_TCC_READ_REQ` before and after a co-placement. Under a profiler's queue interception a
  stream's CU mask is not kept, so a placement probe decides placement from `XCC_ID` and `HW_ID` *(field, E43)*.

## 3. A consumer's numbering must match the producer's ownership
Give a consumer's reads of one row to the XCD that wrote it, while the partials are still in its L2: for a split-KV
producer with grid `(rows, splits)`, a consumer grid with the row in `block_idx.x`. On a FlyDSL sparse-MLA decode
(whole call) with 256 KiB of partial slots per row the head-fast combine took 2.1-4.1% longer at 32, 64, 128 and 256
rows (no difference at 8, 14 and 60); at 1.25 MiB or more per row the sign turned (row-fast 3.0-3.9% longer at 1.25
MiB × 64 rows and 8.5 MiB × 8 rows), made no difference (1.25 MiB × 8 rows) or the GPUs disagreed *(field, E44)*.
Match the producer's low 3 bits when partials per row are small; time both orders when they run to a megabyte or
more. Before splitting any grid finer, check that the low 3 bits of the flat id did not change. The grid-size cliff
of a split-KV grid is in `split_kv.md` §4.

## 4. Dispatch order is a list schedule
- **Count rounds before reordering.** With the whole grid resident at once (168 and 192 workgroups on 256 CUs) the
  order made no difference; from 288 workgroups on it moved time by 3.5-46% *(field, E45, E46, E47)*.
- The dispatcher issues workgroups in block-id order, so the grid order is the schedule. Under a causal mask the work
  of a q-tile grows with its index: when the grid is more than one round deep, dispatch in descending q-tile order
  (longest first). Ascending took 5.2-26.7% longer on aiter's assembly causal forward at 288-1536 workgroups
  *(field, E45)*; removing the q-block reversal of aiter's FlyDSL fp8 forward took 9.3-25.6% longer *(field, E47)*
  (`init_causal_lpt_order`, `flash_attn_utils.py:4418-4429`).
- **Read each kernel's decode before reordering**: aiter's fmha_v3 causal grid pairs q tile i with tile n-1-i, and a
  group-mode launch dispatches groups in the order of `cu_seqlens` (an index-only knob). Head+tail pairing took 7.9%
  less time than descending at 1536 workgroups but 5.1-20.3% more at 168-768 *(field, E45)*: time both when the grid
  is several rounds deep.
- **Choose the order from the profile shape, then time its mirror image.** Monotone (causal) → descending (middle-out
  took 15-46% longer *(field, E45)*). Unimodal (a tent of trip counts) → middle-out (`i → mid ± i/2`) beat descending
  by 3.5-10.6%, but ascending beat middle-out by 4.5-7.5% with tents 16-32 tiles high (no difference at 64)
  *(field, E46)*: the direction the order walks through memory matters too, so time ascending, descending and
  middle-out. Constant → nothing to win.
- **Do not make q-blocks the fastest axis of a causal grid more than one round deep**: it clusters unequal work (on
  aiter's FlyDSL fp8 causal forward 27-69% longer than heads fastest, no difference where the grid is resident at
  once *(field, E47)*; FlyDSL's bf16 forward records 7%, `flash_attn_utils.py:1005-1006`).
- **Trust a greedy "N slots per XCD" simulator for the sign and ranking of orders only**, with N from the kernel's
  real occupancy: it ranked the orders correctly at every place measured but overstated gains by up to 16 points, and
  at the wrong slot count predicted no gain where 1.18-1.46 was measured *(field, E48)*. Time the top two candidates.

## 5. Padding and empty work
- `num_q_tiles * BLOCK_M - Sq` rows of overshoot anchored at row 0 all land in the last, longest causal tile. Move
  the origin down by `shift = floor(pad / BLOCK_KV) * BLOCK_KV` so they land on tile 0 (needs
  `BLOCK_M % BLOCK_KV == 0`, the first tile clamped to row 0, each tile storing only its own rows; bit-identical). It
  cuts total work, not the critical path. On a Triton causal forward the unshifted origin took 3.8% longer at 7.9%
  more visits (Sq 1025 × 256 batch·heads) and 2.9% at 4.9%, and made no difference at Sq 1025 × 64, at 2.8% or fewer
  more visits or at one batch·head *(field, E49)*: compute the visit saving `(num_q_tiles - 1) * shift / BLOCK_KV` at
  your Sq before timing it.
- **Skip empty segments on the host.** A varlen grid sized by segments × ceil(max_seqlen / BLOCK_M) × heads launches
  workgroups that only exit for every empty segment. Compacting `cu_seqlens` to the non-empty segments cost time at
  none of 13 places; on aiter's CK varlen forward launching all 64 segments took up to 1.64× as long, in the backward
  1.03-1.09× (no difference with 32 or more of 64 non-empty) *(field, E50)*. Compact whenever a segment is empty,
  unless the host rewrite sits on the critical path (in a captured graph, compact before capture or on the device).

## 6. Key the tile heuristic on the axis the grid spreads over
A KV-outer kernel's grid grows with Skv, a Q-outer kernel's with Sq, and a fused backward that launches
`ceil(max(Sq, Skv) / tile)` workgroups per (batch, head) with the longer axis. Read the launch code, then key the tile
and split heuristic on the axis the grid spreads over: on aiter's Triton one-kernel attention backward a fill rule keyed
on the wrong axis took 13-68% longer at rectangular shapes *(field, E51)*. When B · Hkv · Sq is small, time both tiles
(tile 32 took 6.7% less than 128 at B 1, Hkv 4, Sq 1024, Skv 16384 *(field, E51)*). Square shapes never expose this; put
rectangular shapes in the acceptance set.

## 7. The first-order term is live `(batch, kv-head)` slices per XCD
Splitting the batch into chunks on separate streams paid only where one chunk leaves CUs idle: on aiter's CK varlen
backward, at 256 or fewer q-tiles per chunk the concurrent chunks finished in 0.57-0.59 of the serial wall, and where
each chunk fills the GPU it made no difference *(field, E52)*. A ruler that sums kernel durations reads the
concurrent arm 1.94-1.96× slower where each chunk fills the GPU, because each kernel's duration spans the other's
*(field, E52)*: judge stream overlap only by the wall time of the whole step.

## 8. Scan the batch axis before chasing tails
Before writing a persistent or work-stealing scheduler, sweep only the batch at fixed work per workgroup: the gap in
time per sequence against the large-batch asymptote is the most such a scheduler can recover. On aiter's assembly
causal forward the gap followed the workgroup count against 256 CUs: none at 4096-32768 workgroups with S 8192, Hq 64
(2.4% at 4096 with Hq 8, S 1024), 4.6-5.7% at 1024-2048 (11.7% at 1024 workgroups of 1024 rows), 1.36× and 1.65× at
512, 3.2× and 12× at 256 and 64 *(field, E53)*. Read a pool from two or more points of a curve, never from an end
point.

## 9. Bytes per score and GQA sharer merging
- For a kernel that streams K/V once per workgroup, K/V bytes per score are `4D / (NUM_WAVES × ROWS_PER_WAVE)`: only
  the q rows one workgroup covers set them. Equal bytes are not equal time under a causal mask: on a Triton GQA
  forward the split of a workgroup's 128 or 256 rows into heads × q-tile height moved time by up to 18-30%, while
  without the mask (B 4, S 4096) every split made no difference *(field, E54, E55)*. With a causal mask, time the
  q-tile height per head separately from the sharer count.
- Extra K/V bytes cost time when the grid fills the GPU: reading every K/V tile twice took 7.4-16.6% longer
  *(field, E54, E55)* (an upper bound: the arm also adds VALU work).
- **Two sharers per workgroup did not pay on the one Triton forward timed**: merging two q-heads of one kv-head
  halves the K/V requests but took 3.0-45% longer at every place it lost, each of which dropped a workgroup per CU or
  halved a grid under 256, and made no difference without the mask *(field, E54, E55)*. Not timed on a FlyDSL or
  assembly forward or with the occupancy kept; one unverified record has a merge ahead by 1.8% on a full-causal D 64
  forward and behind by 12% with a window (`measurement.md` E20). Race the merge at your shape and mask.
- **Precondition: the merge or widening must leave more than one workgroup per CU, and no fewer workgroups than CUs**
  (`../gemm/grid_pricing.md` §4); it is required, not sufficient (widening at two per CU still took 33% longer
  *(field, E54, E55)*). Count workgroups per CU (VGPRs, LDS) and against CUs before building it.
- **16-wave workgroups lost everywhere measured, but those builds spilled** (2.7–3.5× at D 128 with 103 spilled
  VGPRs *(field, E54, E55)*); a spill-free 16-wave build was not timed.
- **20-second gate:** `TCP_TCC_READ_REQ` on your kernel over the reference near 1 means a merge has little to save.

## 10. Pipeline along the GQA head axis
A body that loops over the q-heads sharing one kv-head has a second loop axis to pipeline (records: Unverified
records). This hides latency only: if the load stalls on a full VMEM issue queue, moving it earlier does nothing.

## Verify
- The `flat_id → (batch, head, tile)` decode is written down, with `flat_id % 8` evaluated for each shape class.
- Every remap is checked as a bijection over every launched grid width.
- The dispatch order was chosen from the measured trip-count profile.
- Rectangular, windowed and small-batch shapes are in the acceptance set.

## Related
`gradients.md` · `split_kv.md` · `attribution.md` ·
`../gemm/schedule_and_locality.md` §2 · `../gemm/grid_pricing.md`

## Unverified records

Recorded once on kernels not in this repository; measure before acting.

- §2: the fastest axis inside an XCD block depends on what co-resident workgroups reuse: the same dK/dV remap with the
  inner order swapped gave −2.5% instead of +2.4% *(field, E5)*. Do not copy the order from another kernel.
- §2: a per-XCD slice cut a reduce launched alone by 5.4% but made it 12% slower beside the body *(field, E8)*: beside
  a co-resident body, do not give the stream a slice of its own.
- §7: on an occupancy-1 FlyDSL dK/dV body at 4 workgroups per CU, 8 bought nothing and 2 lost about 7% *(field, E19)*.
- §9: before cutting barriers to rescue a 16-wave layout, delete them all once (diagnostic) and see how much of the
  loss goes: 0% on a FlyDSL forward *(field, E28)*, 30–80% on a HIP toy loop *(field, E38)*. Changing waves per
  workgroup also changes how many DMA instructions each wave issues: recompute every `vmcnt` written as a count.
- §10: issuing head `h+1`'s exp2/pack inside head `h`'s GEMM2 MFMA run +1.4% (two P tiles live: check spills)
  *(field, E29)*; the next head's LSE/delta loads at the last d-tile of GEMM2 +1.81%, bit-identical *(field, E30)*.

## Evidence

`FlyDSL ?`: the run printed no version. "Score" is the tuning run's scored bench.

- E1 [2026-07, gfx950, FlyDSL ?, N=3, tuning run score: full-backward conv TF/s, best of 3 reads per step] four kept changes took the score from 789.6 to 844.6 conv TF/s (+7.0%): XCD-major dq decode together with an LDS hand-over 793.9 (+0.54%), XCD-major dK/dV decode 816.2 (+2.81%), descending q-tile dispatch together with a dq LSE fold into the MFMA C-init 836.6 (+2.50%), causal-aligned q-tile origin 844.6 (+0.96%); the LSE fold changed dQ's bits (dQ SNR 52.16 → 50.26 dB), so the four changes together were not bit-identical (Primus-Turbo hd64 attention backward, odo + dq + dK/dV, B=1, Hq=128, Hkv=16, Sq=Skv=16384, causal, hardware exp)
- E2 [2026-07, gfx950, FlyDSL ?, N=?, ?] weeks of tuning inside the kernel body (tile size, double buffering, traversal direction) returned about 1%; unverified (Meta and Primus-Turbo hd64 attention backward)
- E5 [2026-07, gfx950, FlyDSL ?, N=1 (kv-tile fastest) and 3 (q-split fastest), tuning run score as E1; the +2.4% from an interleaved A/B, n=3] the dK/dV XCD-major decode with the kv-tile index fastest 767.1 (−2.5%); with the q-split index fastest 808.8 against 789.9 (+2.4%) (as E1)
- E8 [2026-08, gfx950, FlyDSL ?, N=2, per-kernel ledger, two reads per arm] the same contiguous per-XCD cut on the dQ reduce grid: reduce launched alone 217.6 / 214.0 → 204.4 / 203.7 µs (−5.4%, cell 3) and 100.6 / 101.5 → 99.3 / 99.3 µs (−1.8%, cell 0); reduce co-resident with the body 641 → 714 / 718 µs (+12%, cell 1); two steps later the cell-0 gain did not reproduce (0.0999 → 0.1002 ms) (gpt-oss fused attention backward, windowed cells)
- E19 [2026-09, gfx950, FlyDSL 0.2.4, N=1, cell score from the tuning run's same-process ABBA bench, two reads per arm] depth arms against the B=4 base of 1.0100 / 1.0044: `q_split` 2 → 4 (8 workgroups per CU) 0.9954 / 0.9945 (−1.2%), `q_split` 2 → 1 (2 per CU) 0.9263 / 0.9353 (recorded as −7.3%) (gpt-oss D=64 attention backward, occupancy-1 dK/dV body, B=4, Hq=64, Hkv=8, S=8192, causal)
- E28 [2026-07, gfx950, FlyDSL 0.2.2, N=?, the tuning run's bench; diagnostic arms with wrong results] deleting every barrier: 0% with 4-wave workgroups, +2.4% (1229.9 TF/s) with the merged 8-wave workgroup (+1.25% when re-measured on a later build), 0% with 16-wave workgroups (1202.1 against 1205.5); the record gives 2 and 1 workgroups per CU for the 8- and 16-wave builds, and 3 is also reported for the 4-wave one (Primus-Turbo hd64 attention forward, B=1, Sq=Skv=16384, full causal)
- E29 [2026-07, gfx950, FlyDSL ?, N=?, ?] issuing head h+1's exp2 inside head h's GEMM2 MFMA run is recorded at +1.4%, and the same along the d-tile axis as negative; unverified, and on 2026-07-16 the change was absent from the kernel a tuning run was working on (Meta hd64 attention backward)
- E30 [2026-07, gfx950, FlyDSL ?, N=3, tuning run score: hardware-exp conv TF/s, three reads] the next head's LSE/delta loads issued at the last d-tile of the current head's GEMM2: 1134.4 against 1114.2 (+1.81%), spill 8 unchanged, MFMA count unchanged, SNR 52.6 dB, deterministic (Meta hd64 attention backward, dK/dV kernel, B=4, Hq=128, Hkv=16, D=64, Skv=16384, bottom-right causal, hardware exp)
- E38 [2026-11, gfx950 (MI355X), HIP 7.15, N=15 rounds of 20 launches per arm, same-round ratio; A/A −0.18%] one 16-wave workgroup per CU against two 8-wave ones, the same code object, 16 waves per CU either way, equal total work: the 16-wave arm slower by 18.6–26.1% with barriers and by 3.8–17.8% with every `s_barrier` replaced by `s_nop 0`; the barrier's share of the loss 30–32% at 4 iterations per unit, 64–80% at 64 (toy MFMA/LDS kernel in HIP)
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] masked time against the unmasked kernel's time × the fraction of (q, k) pairs the mask keeps, (unmasked × kept) / masked pooled over the GPUs' runs, times on the first GPU: causal B1 H16 S2048 (256 q-tiles × heads) 0.488 (54.5 µs masked, 53.2 µs unmasked), B16 H16 S1024 (2048) 0.586, B1 H64 S8192 (4096) 0.863, B1 H32 S16384 (4096) 0.825; rectangular causal B1 H32 Sq1024 Skv8192 0.930; sliding window of 1024 keys at S8192 0.516, of 4096 at S16384 0.704; paged attention with a 2047-key window, contexts of ~18k keys, batch 8 0.270 (13.25 µs), batch 64 0.705 (aiter's Triton flash-attention forward, bf16, D 128, bottom-right causal; a Triton paged attention with up to 8 query rows per request, 16 q heads, 2 kv heads, D 64, window 2047 against no window) check: checks/attention__grid_dispatch__00_route_here_when/check_1.py
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, a probe storing each workgroup's hardware XCC_ID by flat id, and exhaustive enumeration, run again on a second GPU] XCC_ID == flat id % 8 for every workgroup of 84 launches (grids of 3, 8, 13, 1000, 1001 and 4096 workgroups interleaved; the default stream and 3 new streams), offset 0 in every launch; `x*(G//8) + min(x, G%8) + bid//8` a bijection at every G in 1-32,767, the plain `x*(G//8) + bid//8` not a bijection at 28,671 sizes, those with G % 8 ≠ 0; head-fast grid (Hq, n_q, B): XCDs holding exactly one kv head 8 of 8 with h_kv = h % Hkv at Hq 32, 48 and 64 with Hkv 8 and at Hq 64 with Hkv 4, 0 of 8 with h_kv = h // (Hq/Hkv) at Hq 64, Hkv 8 (Triton XCC_ID probe; index arithmetic) check: checks/attention__grid_dispatch__02_2_xcd_major_mapping/check_3.py
- E41 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] remainder-spreading contiguous per-XCD remap (each chunk's 5 sharer workgroups on one XCD) against plain block order, plain / remap pooled over the GPUs' runs, times on the first GPU: batch 8, split 6, 240 workgroups, keys read per call 33 / 66 / 132 / 264 MiB (7,500 / 15,000 / 30,000 / 60,000 keys per request): 0.988, 0.989, 1.006, 1.031 (389.0 against 377.1 µs); 7,500 keys per request at batch 12, 16, 24 (49, 66, 99 MiB, 240 workgroups): 0.988, 1.008, 1.006; batch 48, split 1 (198 MiB): 1.035 (296.0 against 285.9 µs); batch 96 (480 workgroups, 396 MiB): 1.057 (608.2 against 575.0 µs); batch 12 × 60,000 keys, split 4 (396 MiB): 1.009; batch 10, split 5 (250 workgroups, 41 MiB): 1.009; outputs equal in SNR to the unmodified kernel (FlyDSL MLA decode, head dims 576/512, 5 query rows × 128 heads per request, one workgroup per row) check: checks/attention__grid_dispatch__02_2_xcd_major_mapping/check_2.py
- E42 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] row-fastest (batch, segments) split-KV grid, `row = x` over `row = (x + y) % batch` pooled over the GPUs' runs, times on the first GPU, context lengths uniform in 1-32,768: batch 8 1.043 (23.67 against 22.67 µs), 16 1.002, 32 1.057, 64 1.078 (97.42 against 90.11 µs), 80 1.058, 44 (% 8 = 4) 1.025, 30 (% 8 = 6) 0.990; equal lengths of 16,384 at batch 64 0.999; outputs bit-identical (Triton paged GQA decode, 16 q heads, 2 kv heads, D 64, 2048-5120 workgroups) check: checks/attention__grid_dispatch__02_2_xcd_major_mapping/check_1.py
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, HIP, N=3, rocprofv3 `TCP_TCC_READ_REQ` per dispatch net of a no-read arm, 5 dispatches per process, run again on a second GPU] 8 one-wave workgroups reading the same block, all on one CU over one on each of 8 CUs of one XCD: 0.125 at 4, 16, 32, 64 and 128 KiB per sharer read together; with reader k starting k × 3 µs late 0.125 at 4, 16 and 24 KiB, 0.488 at 32 KiB, 0.908 at 64 KiB, 0.937 at 128 KiB; 32 KiB 1 µs apart 0.167; 16 KiB 10 µs apart and 8 KiB 30 µs apart 0.125; a stream's CU mask was not kept under the profiler's queue interception (8 workgroups on a one-CU stream ran on 8 XCDs), so placement was decided inside the launch from XCC_ID and HW_ID (read-only probe kernel in HIP) check: checks/attention__grid_dispatch__02_2_xcd_major_mapping/check_4.py
- E44 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] whole call (partial kernel and combine), combine grid (heads, rows) over (rows, heads) pooled over the GPUs' runs, times on the first GPU, outputs bit-identical: 256 KiB of partial slots per row at 8 rows 1.000, 14 rows 1.002, 32 rows 1.034 (17.62 against 17.01 µs), 60 rows 1.019, 64 rows 1.029, 128 rows 1.041 (34.84 against 33.36 µs), 256 rows 1.021; 1.25 MiB per row at 8 rows 0.996, 64 rows 0.971 (46.30 against 47.71 µs); 8.5 MiB per row at 8 rows 0.963 (43.50 against 45.04 µs), at 64 rows 0.972 pooled, the two GPUs naming different winners (FlyDSL sparse-MLA decode, 64 heads, fp8 KV, 512-wide partials, 128 indices per row plus 0, 512 or 8,256 extra; producer grid (rows, groups)) check: checks/attention__grid_dispatch__03_3_a_consumer_s_numbering_must_match_the_/check_1.py
- E45 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] causal forward in group mode, one 128-row q tile per group, groups dispatched in the order listed, ratios pooled over the GPUs' runs, times on the first GPU; ascending over descending at 12 heads × 1696 rows (168 workgroups) 1.001, × 3072 (288) 1.179 (67.93 against 57.56 µs), × 4096 (384) 1.267, × 8192 (768) 1.132, × 16384 (1536) 1.143, 48 heads × 2048 (768) 1.052; middle-out over descending at the same places 1.004, 1.244, 1.461, 1.246, 1.155, 1.177; aiter's own plain causal grid (q tile i paired with n-1-i in one workgroup) over descending 1.203, 1.129, 1.051, 1.102, 0.921 (983.4 against 1071.8 µs), 1.137; outputs bit-identical across orders (aiter's assembly attention forward fmha_v3, bf16) check: checks/attention__grid_dispatch__04_4_dispatch_order_is_a_list_schedule/check_1.py
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] the forward of E45 with group key ranges forming a tent (group j reads the last 128 · min(j + 1, n − j) keys), ascending / descending over middle-out pooled over the GPUs' runs: 12 heads × 2048 rows (192 workgroups, 8-tile tent) 0.995 / 0.997; × 4096 (384, 16) 0.955 / 1.043; × 8192 (768, 32) 0.954 / 1.066; × 16384 (1536, 64) 1.009 / 1.106; 48 heads × 4096 (1536, 16) 0.926 / 1.035 (183.8 µs middle-out, 170.1 ascending, 190.3 descending on the first GPU); outputs ≥ 30 dB against a float32 reference and bit-identical across orders (aiter's assembly attention forward fmha_v3, a tent probe) check: checks/attention__grid_dispatch__04_4_dispatch_order_is_a_list_schedule/check_2.py
- E47 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] heads fastest with the shipped q-block reversal against the reversal removed (ascending over descending) and against q-blocks fastest (q-fast over heads-fast), pooled over the GPUs' runs: 12 heads × 1696 rows 1.000 / 0.997; × 4096 1.000 / 0.988; × 8192 1.256 / 1.693 (190.8, 239.9 and 323.1 µs on the first GPU); × 16384 1.131 / 1.274; 48 heads × 2048 1.186 / 1.443; × 8192 1.093 / 1.492; outputs bit-identical (aiter's FlyDSL fp8 causal flash-attention forward, no KV split) check: checks/attention__grid_dispatch__04_4_dispatch_order_is_a_list_schedule/check_3.py
- E48 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU; a greedy list-schedule model computed beside them] the time ratios of E45 against a model with workgroup i on XCD i % 8, first free slot, work = causal key tiles + 1 tile, measured / predicted at 32 / at 64 slots per XCD; ascending over descending: 168 workgroups 1.001 / 1.00 / 1.00, 288 1.179 / 1.16 / 1.00, 384 1.269 / 1.364 / 1.00, 768 1.130 / 1.189 / 1.354, 1536 1.133 / 1.154 / 1.193, 48 heads 768 1.057 / 1.161 / 1.412; middle-out over descending: 168 1.005 / 1.00 / 1.00, 288 1.248 / 1.24 / 1.00, 384 1.461 / 1.545 / 1.00, 768 1.244 / 1.369 / 1.538, 1536 1.152 / 1.311 / 1.372, 48 heads 1.176 / 1.194 / 1.471 (aiter's assembly attention forward fmha_v3, group mode) check: checks/attention__grid_dispatch__04_4_dispatch_order_is_a_list_schedule/check_4.py
- E49 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] origin at row 0 over origin shifted by floor(pad / 64) · 64, pooled over the GPUs' runs, Sq / batch·heads / kv-block visits saved: 1025 / 64 / 7.9% 1.020; 1025 / 256 / 7.9% 1.038 (469.7 against 452.6 µs on the first GPU); 1025 / 1 (9 workgroups) 0.998; 2049 / 32 / 4.9% 1.029; 4097 / 16 / 2.8% 1.013; 8193 / 8 / 1.5% 1.007; 16385 / 4 / 0.8% 1.003; outputs bit-identical, 60 dB against SDPA (a minimal Triton causal forward written for the test, q-tile outer, BLOCK_M 128, BLOCK_KV 64, D 128, bf16, longest tile first) check: checks/attention__grid_dispatch__05_5_padding_and_empty_work/check_2.py
- E50 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] all segments launched, empty ones zero-length in `cu_seqlens`, over only the non-empty ones, pooled over the GPUs' runs, times on the first GPU: backward, 64 segments, 1 non-empty of 256 / 1024 / 8192 rows 1.072 / 1.089 (119.2 against 109.4 µs) / 1.067, 8 non-empty 1.032, 32 non-empty 1.005, 63 non-empty 0.996; 8 segments, 1 non-empty 1.003; forward, 64 segments of 1024 rows, 1 non-empty 1.072, 8 1.642 (98.3 against 59.9 µs), 32 1.457, 63 1.011; 1 non-empty of 8192 rows 1.453 (351.2 against 241.7 µs); o, dK and dV bit-identical (aiter's CK varlen flash attention, bf16, 16 heads, D 128, causal) check: checks/attention__grid_dispatch__05_5_padding_and_empty_work/check_1.py
- E51 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] KV tile chosen by the fill rule keyed on the wrong axis over keyed on the axis the grid spreads over, pooled over the GPUs' runs, times on the first GPU: B4 Hkv4 Sq2048 Skv16384 1.130 (tile 64 against 128: 1622.6 against 1438.8 µs); B1 Hkv4 Sq2048 Skv16384 1.149 (32 against 128); B4 Hkv4 Sq1024 Skv16384 1.680 (32 / 128); B2 Hkv8 Sq512 Skv8192 1.239 (32 / 128); B4 Hkv4 Sq16384 Skv2048, grid over Sq: tile 64 over 128 1.139; B1 Hkv4 Sq1024 Skv16384: tile 32 over 128 0.933 (547.7 against 586.4 µs); square B4 Hkv4 Sq = Skv = 4096: tile 64 over 128 1.551 (521.4 against 337.4 µs) (aiter's Triton one-kernel attention backward, KV-outer dK/dV, D 64, causal, ceil(max(Sq, Skv) / BLOCK_N1) workgroups per (batch, head)) check: checks/attention__grid_dispatch__06_6_key_the_tile_heuristic_on_the_axis_the/check_1.py
- E52 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, wall time of a CUDA graph of repeated calls with the cache flushed before each, read between two events, minus the same graph without the call, 16 shuffled rounds; beside it the sum of the kernels' durations per call; run again on a second GPU] two batch-disjoint chunks of B/2 on two streams over the same chunks serial on one stream, wall / summed durations pooled over the GPUs' runs: B4 Hq64 Hkv8 S8192 (8192 q tiles per chunk) 0.986 / 1.965 (14362 against 14546 µs wall on the first GPU); S2048 (2048) 0.996 / 1.939; B2 Hq16 Hkv2 S2048 (256) 0.595 / 1.113; Hq8 Hkv8 S1024 (64) 0.573 / 1.017 (122.0 against 212.0 µs wall); Hq4 Hkv1 S512 (16) 0.577 / 1.012; gradients of the two arms ≥ 99 dB apart (aiter's CK varlen attention backward, bf16, D 128, causal) check: checks/attention__grid_dispatch__07_7_the_first_order_term_is_live_batch_kv_/check_1.py
- E53 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] time per sequence over the large-batch asymptote at fixed work per workgroup, pooled over the GPUs' runs: Hq64 Hkv8 S8192 against B16: B1 1.013 (the two GPUs naming different winners), B2 0.987, B4 0.991, B8 0.996; Hq64 Hkv8 S1024 against B64: B1 1.652, B4 1.047, B16 0.991; Hq8 Hkv1 S8192 against B32: B1 1.363, B2 1.057, B4 1.046, B8 1.029 (the two GPUs naming different winners), B16 0.997; Hq8 Hkv1 S1024 against B256: B1 11.96 (36.1 against 3.05 µs per sequence on the first GPU), B4 3.159, B16 1.117, B64 1.024; time per causal FLOP at S8192 over S16384, Hq64 Hkv8 B4: 1.028 (aiter's assembly attention forward fmha_v3, bf16, D 128, causal, 128-row q tiles) check: checks/attention__grid_dispatch__08_8_scan_the_batch_axis_before_chasing_tai/check_1.py
- E54 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] arms named heads × rows per head in waves, ratios pooled over the GPUs' runs, in this order: 4 × 64 in 8 over 2 × 128 in 8; 1 × 256 in 8 over 2 × 128 in 8; 2 × 64 in 4 over 1 × 128 in 4; K/V read twice over once (1 × 128 in 4); 2 × 128 in 8 (merge) over 1 × 128 in 4; 1 × 256 in 8 (widening) over 1 × 128 in 4; 4 × 128 in 16 over 2 × 128 in 8; 8 × 64 in 16 over 4 × 64 in 8; 4 × 64 in 8 over 2 × 64 in 4. B4 Hq64 Hkv8 S8192 D64 causal (5961.8 µs for 2 × 128 in 8, 5790.3 µs for 1 × 128 in 4, 4896.3 µs for 2 × 64 in 4 on the first GPU): 0.845, 1.291, 0.845, 1.107, 1.030, 1.329, 1.347, 1.336, 1.030; B4 S4096 D64 not causal: 1.001, 1.001, 1.001, 1.074, 1.018, 1.019, 1.087, 1.086, 1.018; B4 S4096 D128 causal: 0.785, 1.008, 0.768, 1.166, 1.124, 1.133, 3.359, 3.549, 1.149; every arm ≥ 35 dB against SDPA; from the compiler: D64 one head in 4 waves 139 VGPRs, 3 workgroups per CU, 8-wave arms 2 per CU, 16-wave arms 1 per CU with 4 spills; D128 one head in 4 waves 252 VGPRs, 2 per CU, 8-wave arms 248 VGPRs, 1 per CU, 16-wave arms 103 spills (a Triton GQA flash-attention forward written for the test, bshd, the G q-heads of one kv-head stacked along M, one K/V tile per workgroup, BKV 64) check: checks/attention__grid_dispatch__09_9_bytes_per_score_and_gqa_sharer_merging/check_1.py
- E55 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] the arms and ratio order of E54 at three more places: B1 Hq64 Hkv8 S2048 D64 causal (1024 one-head workgroups): 0.973, 1.001, 0.987, 1.074, 1.015, 1.016, 1.183, 1.213, 1.001; B1 Hq8 Hkv1 S1024 D64 causal (64 one-head workgroups): 1.001, 0.993, 1.011, 0.975, 1.451, 1.441, 1.671, 1.672, 1.436; B4 Hq64 Hkv8 S4096 D128 not causal: 1.011, 0.995, 1.016, 1.154, 0.999, 0.993, 2.728, 2.999, 0.994 (the Triton GQA forward of E54) check: checks/attention__grid_dispatch__09_9_bytes_per_score_and_gqa_sharer_merging/check_2.py
