---
title: "Attention — grid, dispatch order and XCD placement, audited before the kernel body"
kind: topic
lever: attn_grid_dispatch
ops: [attention, mla]
gens: [gfx950]
dtypes: [bf16]
regimes: [many query rows, dQ dK dV, split-kv combine, causal, sliding-window, rectangular, gqa]
flydsl: 0.3.2
basis: measured N=3 (Route here and §2-§9, paired CUDA-graph replay times with the cache flushed, run again on a second GPU; the opening paragraph and the unverified records rest on field records, each with its N under Evidence)
sources:
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:1000
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:4418
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_interface.py:1075
  - cases/dsa_sparse_mla_8_heads.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fp8_paged_mqa_logits_32_heads.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_varlen_many_query_rows.md
---

# Grid and dispatch for an attention kernel

> Which workgroup gets which `(batch, head, tile)`, in what order, and where the padding falls is index
> arithmetic outside the kernel body. On one attention backward it paid more than the body: *(field, E1, E2)* three
> index-only, bit-identical changes (XCD-major decode, LPT order, padding origin), kept together with an LDS
> hand-over and an LSE fold, gave +7% on a set of dQ/dK/dV kernels whose body tuning had returned ~1%.
>
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end.
> Use them for direction and order of magnitude, not as targets.

## Route here when
- You start on an attention kernel, or the body has stopped paying.
- A causal, windowed or rectangular shape is slower than its FLOP fraction suggests. Compute (masked time) /
  (unmasked time × the fraction of (q, k) pairs the mask keeps) at your shape. On aiter's Triton flash-attention
  forward (bf16, D 128) causal ran at 0.49× of FLOP-proportional speed with 256 q-tiles × heads, one wave on 256
  CUs (B 1, H 16, S 2048: 54.5 µs masked against 53.2 µs unmasked), 0.59× at 2048 tiles of 1024 rows and
  0.83-0.86× at 4096 tiles of 8192-16384 rows; sliding windows 0.52× (1024 of 8192 keys) and 0.70× (4096 of
  16384), rectangular causal Sq 1024, Skv 8192 0.93×; a Triton paged attention with a 2047-key window 0.27× at
  batch 8 and 0.70× at batch 64 *(field, E39)*. The shortfall is largest when the grid is about one wave of
  workgroups or less; the measurement does not separate dispatch imbalance from per-tile masking cost.
- You are merging GQA heads into one workgroup, or changing the number of waves per workgroup.
- A consumer kernel (combine, reduce) reads what a producer kernel wrote.

**Somewhere else if:** few query rows per head, split KV and the combine → `split_kv.md`; dQ/dK/dV
workspace and fusion → `gradients.md`; generic round counting and tile pricing →
`../gemm/grid_pricing.md`.

## 1. The audit, in order
1. What do co-resident workgroups reuse? Make that axis adjacent inside an XCD (§2).
2. Is the work per workgroup uniform? If not, the dispatch order is a list schedule (§4).
3. Where does the tile padding fall — on the most or the least expensive tile (§5)?
4. Which axis does the grid spread over? Key the tile heuristic on it (§6).
5. How many `(batch, kv-head)` slices are live per XCD at once (§7)?

Judge changes at this layer by wall time, `SQ_WAIT_ANY` and `SQ_VALU_MFMA_COEXEC_CYCLES`. An L2 hit
rate can rise sharply and buy nothing.

## 2. XCD-major mapping
- Workgroups whose flat ids are equal mod 8 run on the same XCD: a probe reading each workgroup's `XCC_ID` found
  `XCC_ID == id % 8` for every workgroup of 84 launches on 4 streams, including launches right after grids that
  are not a multiple of 8 *(field, E40)*. Id 0 was on XCC 0 in every launch, but nothing guarantees that, so key
  co-located work to `i % 8` as a group, not to an absolute XCD number, and read `XCC_ID` in a probe on a new stack
  or launcher. Each XCD has its own 4 MB L2 (`../gemm/schedule_and_locality.md` §2).
  FlyDSL's launcher states the same mapping for its forward grid (`flash_attn_interface.py:1075`).
- **Give each XCD a whole block of the workgroups that read the same K/V only once the keys read per call approach
  the 256 MiB MALL.** Compute that footprint first: below it, the remap bought nothing on the one kernel timed. On a
  FlyDSL MLA decode whose 5 workgroups per chunk read the same keys (5 query rows × 128 heads per request, 240
  workgroups), the remainder-spreading contiguous per-XCD remap against plain block order made no difference at
  33-132 MiB of keys per call (batch 8 with 7,500-30,000 keys per request; batch 12-24 with 7,500) and at 396 MiB
  with 4 splits per request (batch 12 × 60,000 keys); plain order took 3.5% longer at 198 MiB (batch 48, 1 split),
  3.1% at 264 MiB (batch 8, 6 splits) and 5.7% at 396 MiB (batch 96, 1 split, 480 workgroups) *(field, E41)*. The
  boundary lies between 132 and 198 MiB on this kernel. The 3.1-3.5% gains are small: they can differ by GPU, so
  time both orders at your footprint before relying on the remap. This is one kernel, a decode whose grid is one or
  two rounds of 256 CUs. On a grid many rounds deep, or a backward body whose co-resident workgroups reuse Q, dO or
  K/V, the remap was not timed: race it there.
- **Use the remainder-spreading permutation.** `x*(G//8) + min(x, G%8) + bid//8` with `x = bid % 8`
  (`../gemm/schedule_and_locality.md` §2) is a bijection for every grid size `G` from 1 to 32,767, while the plain
  `x*(G//8) + bid//8` fails at exactly the 28,671 sizes with `G % 8 != 0` *(field, E40)*, so the
  `num_kv_heads % 8 == 0` gate goes away. What the remap buys is a separate question (the bullet above): at a
  250-workgroup grid (`G % 8 == 2`) with 41 MiB of keys it made no difference *(field, E41)*.
- **Check bijectivity over every grid you launch.** The same binary is often launched on a narrower chunk
  grid than the deployment shape; a remap validated on `(B, Hkv)` faulted on a one-batch chunk.
- **Compute what `flat_id % 8` already is before changing anything.** A head-fast grid `(Hq, n_q, B)` with
  `Hq % 8 == 0` gives `flat_id % 8 == h % 8`. If the kernel maps q-head `h` to kv head `h % Hkv` (interleaved),
  every XCD holds exactly one kv head at Hq 32, 48 and 64 with Hkv 8, and at Hq 64 with Hkv 4 (two XCDs per kv
  head), and an XCD remap changes nothing; with the usual contiguous groups `h // (Hq / Hkv)` every XCD holds all 8
  kv heads at Hq 64, Hkv 8, and the remap is not the identity *(field, E40)*. Where plain order already put each
  chunk's sharers on one XCD (the MLA decode above at batch 2 and 6), the remap made no difference *(field, E41)*.
  FlyDSL's forward applies its head-slow remap to non-causal grids only (`flash_attn_utils.py:1000-1013`).
- **The same arithmetic sets the work per XCD; rows that share nothing want balance, not locality.** A row-fastest
  `(rows, splits)` grid with `rows % 8 == 0` runs every split of row r on block r's XCD; rows of unequal length then
  load the XCDs unequally. Rotate the row by the split index (`row = (x + y) % rows`, a bijection, output
  bit-identical). On a Triton paged GQA decode (16 q heads, 2 kv heads, D 64, a `(batch, segments)` grid of
  2048-5120 workgroups, context lengths uniform in 1-32,768) the unrotated grid took 5.7%, 7.8% and 5.8% longer at
  batch 32, 64 and 80, 4.3% at batch 8 and 2.5% at batch 44 (`% 8 == 4`); it made no difference at batch 16, at
  batch 30 (`% 8 == 6`) and with equal lengths (batch 64, 16,384 keys each) *(field, E42)*. The computed per-XCD
  imbalance of key tiles did not predict the size (an estimated 1.78× at batch 8, 1.58× at 16, 1.33× at 64), and
  the 2.5-4.3% gains can differ by GPU: time the rotation on your length distribution and batch sizes.
- **vL1D is a reuse level for sharers only while the data is still there when the next sharer reads it.** On a
  read probe of 8 one-wave workgroups reading the same block, all on one CU against one on each of 8 CUs of one
  XCD, the one-CU placement sent 1/8 of the L2 read requests (`TCP_TCC_READ_REQ`) at every size from 4 to 128 KiB
  per sharer read at the same moment, and at up to 24 KiB read 3 µs apart (16 KiB 10 µs apart, 8 KiB 30 µs apart);
  read 3 µs apart, 32 KiB sent 0.49 of the requests (0.17 read 1 µs apart) and 64-128 KiB 0.91-0.94 *(field, E43)*.
  Count `TCP_TCC_READ_REQ` before and after a co-placement rather than assuming reuse. Under a profiler's queue
  interception a stream's CU mask is not kept (8 workgroups on a one-CU stream ran on 8 XCDs), so a placement probe
  decides placement inside the launch from `XCC_ID` and `HW_ID` *(field, E43)*.

## 3. A consumer's numbering must match the producer's ownership
A kernel that reads another kernel's output can give the reads of one row to the XCD that wrote it, while the
partials are still in that XCD's L2. For a split-KV producer with grid `(rows, splits)`, that is a consumer grid
with the row in `block_idx.x`. On a FlyDSL sparse-MLA decode (64 heads, 512-wide partials, 128 indices per row)
the combine grid `(rows, heads)` against `(heads, rows)`, a pure permutation with bit-identical output, was
measured on the whole call (producer and combine). With 256 KiB of partial slots per row the head-fast order took
3.4%, 2.9%, 4.1% and 2.1% longer at 32, 64, 128 and 256 rows, and made no difference at 8, 14 and 60 rows
*(field, E44)*. These gains are all under 5%: they can differ by GPU, so time the order at your shape before
relying on it. With more partial bytes per row the sign turns: at 1.25 MiB of partial slots per row and 64 rows the
row-fast order took 3.0% longer, at 8.5 MiB per row and 8 rows 3.9% longer (gaps as small, and as GPU-dependent),
at 1.25 MiB and 8 rows the two made no difference, and at 8.5 MiB and 64 rows the two GPUs disagreed, the two orders
within the run-to-run spread *(field, E44)*. What decides is the partial bytes per
row: match the producer's low 3 bits when they are small, and time both orders when each row's partials run to a
megabyte or more, where the head-fast order reads them contiguously across concurrent blocks. Before splitting any
grid finer, check that the low 3 bits of the flat id did not change with it. The grid-size cliff of a split-KV grid
is in `split_kv.md` §4.

## 4. Dispatch order is a list schedule
- **Count rounds before reordering.** With the whole grid resident at once (168 and 192 workgroups on 256 CUs, one
  workgroup per CU for these kernels) descending, ascending and middle-out order made no difference on both causal
  forwards measured; from 288 workgroups on, the order moved time by 3.5-46% *(field, E45, E46, E47)*. Count
  heads × q-tiles × batch against CUs × workgroups per CU first: within one round the order buys nothing.
- The dispatcher issues workgroups in block-id order, so the grid order is the schedule. Under a causal
  mask the work of a q-tile grows as `(q_tile + 1) * BLOCK_M / BLOCK_KV`: when the grid is more than one round deep,
  dispatch in descending q-tile order (longest processing time first). On aiter's assembly causal forward (fmha_v3
  in group mode, one 128-row q tile per group) ascending took 5.2-26.7% longer than descending at 288-1536
  workgroups (12 heads × 3072-16384 rows, 48 heads × 2048 rows) *(field, E45)*; on aiter's FlyDSL fp8 causal
  forward, removing its q-block reversal took 9.3-25.6% longer at 12 heads × 8192-16384 rows and 48 heads ×
  2048-8192 rows *(field, E47)*.
- FlyDSL's fp8 forward does this by reversing the q-block index under causal (`init_causal_lpt_order`,
  `flash_attn_utils.py:4418-4429`).
- **Do not assume in-order is already right, or already wrong.** Read each kernel's decode: aiter's fmha_v3 plain
  causal grid is in-order but pairs q tile i with tile n-1-i in one workgroup (a constant profile), aiter's FlyDSL
  fp8 forward reverses the q-block index, and a group-mode launch dispatches the groups in the order the caller
  lists them in `cu_seqlens` (an index-only knob, output bit-identical). In group mode in-order took 5.2-26.7%
  longer than descending past one round and made no difference within it *(field, E45)*. Head+tail pairing is the
  other balanced schedule: it took 7.9% less time than unpaired descending at 1536 workgroups (12 heads × 16384
  rows) but 5.1-20.3% more at 168-768 workgroups *(field, E45)*; time both when the grid is several rounds deep.
- **Choose the order from the profile shape, then time its mirror image.** Monotone (causal) → descending:
  middle-out took 15-46% longer than descending at 288-1536 workgroups *(field, E45)*. Unimodal (a tent of trip
  counts) → middle-out (`i → mid ± i/2`, O(1) index math, bit-identical) is the list-schedule order, and descending
  took 3.5-10.6% longer than it at 384-1536 workgroups; but ascending, the mirror image of descending on the same
  tent, took 4.5-7.5% less time than middle-out at 384-1536 workgroups with tents 16-32 tiles high, and made no
  difference at a 64-tile tent *(field, E46)*. The gaps under 5% among these (descending 3.5% and 4.3%, ascending
  4.5% and 4.6%) can differ by GPU; time them at your own shape. The direction the order walks through memory moves time as well as
  the profile: time ascending, descending and middle-out. Constant → nothing to win (every order is the same
  schedule).
- **Do not make q-blocks the fastest axis of a causal grid more than one round deep**; it clusters unequal work. On
  aiter's FlyDSL fp8 causal forward, q-blocks fastest against heads fastest (both with descending q-blocks) took
  27-69% longer at 12 heads × 8192-16384 rows and 48 heads × 2048-8192 rows, and made no difference at 12 heads ×
  1696 and 4096 rows, where the grid is resident at once *(field, E47)*. FlyDSL's bf16 forward records 7% for this
  (`flash_attn_utils.py:1005-1006`).
- **Trust a greedy "N slots per XCD" simulator for the sign and ranking of orders only, with N set from the
  kernel's real occupancy.** A model with workgroup i on XCD i % 8, each taking the first free slot, and work =
  causal key tiles + one tile of fixed cost, at 32 slots per XCD (one workgroup per CU), ranked descending,
  ascending and middle-out correctly at every place on aiter's assembly causal forward (12-48 heads, 168-1536
  workgroups) and predicted no difference at 168 workgroups. Its predicted ratio was within 3% of the measured one
  at only 4 of 10 multi-round comparisons, and it overstated gains by up to 16 points (48 heads × 2048 rows: 1.161
  predicted, 1.057 measured; middle-out at 12 heads × 16384 rows: 1.311 against 1.152). At 64 slots per XCD it
  predicted no gain at 288 and 384 workgroups, where 1.18-1.46 was measured *(field, E48)*. It has no memory
  traffic, L2 reuse or zero-work workgroups: time the top two candidates rather than pricing the gap.

## 5. Padding and empty work
- `num_q_tiles * BLOCK_M - Sq` rows of overshoot anchored at row 0 all land in the last tile, the one with
  the longest causal range. Move the origin down by `shift = floor(pad / BLOCK_KV) * BLOCK_KV` so they land on
  tile 0; every tile after the first then makes `shift / BLOCK_KV` fewer kv-block visits. The longest tile still
  reads to Sq, so this cuts total work, not the critical path, and it is zero when `pad < BLOCK_KV`. It needs
  `BLOCK_M % BLOCK_KV == 0`, the first tile clamped to row 0, and each tile storing only the rows it owns; the output
  is then bit-identical. On a Triton causal forward (BLOCK_M 128, BLOCK_KV 64, D 128, longest tile first) the
  unshifted origin took 3.8% longer at Sq 1025 × 256 batch·heads (7.9% more visits) and 2.9% longer at Sq 2049 × 32
  (4.9% more), and made no difference at Sq 1025 × 64, at Sq 4097, 8193 and 16385 (2.8% to 0.8% more visits) and at
  one batch·head (9 workgroups) *(field, E49)*. Gains this small can differ by GPU: compute the visit saving
  `(num_q_tiles - 1) * shift / BLOCK_KV` over the total visits at your Sq, and time the shift before relying on it.
- **Skip empty segments on the host.** A block-diagonal varlen pattern (context parallel) whose grid is sized by
  segments × ceil(max_seqlen / BLOCK_M) × heads launches, for every empty segment, workgroups that only exit.
  Compacting `cu_seqlens` to the non-empty segments did not cost time at any of 13 places. On aiter's CK varlen
  flash attention (bf16, 16 heads, D 128, causal) launching all 64 segments took, in the forward, 1.45× as long
  with one non-empty 8192-row segment, 1.64× and 1.46× with 8 and 32 of 64 non-empty 1024-row segments and 1.07×
  with one; in the backward 1.07-1.09× with one non-empty segment of 256-8192 rows and 1.03× with 8 of 64 (a gain
  this small can differ by GPU), and no difference with 32 or 63 of 64 non-empty or with 8 segments of which one
  is non-empty *(field, E50)*. The saving follows the kernel's cost per empty workgroup and grows with
  max_seqlen, not with a fixed fraction of empty segments: compact whenever a segment is empty, unless the host
  rewrite sits on the critical path (in a captured graph, compact before capture or on the device).

## 6. Key the tile heuristic on the axis the grid spreads over
A KV-outer kernel's grid is `B · Hkv · ceil(Skv / BLOCK_KV) · q_split` (fills the CUs with Skv); a Q-outer
kernel's grid scales with Sq, and a fused backward that launches `ceil(max(Sq, Skv) / tile)` workgroups per
(batch, head) scales with the longer axis. Read the launch code, then key the tile and split heuristic on the axis
the grid spreads over. On aiter's Triton one-kernel attention backward (KV-outer dK/dV, D 64, causal), a fill rule
(the largest KV tile of 128, 64 and 32 that leaves 2 or more workgroups per CU) keyed on Sq instead of Skv took 13%
longer at B 4, Hkv 4, Sq 2048, Skv 16384 (1622.6 against 1438.8 µs) and 15-68% longer at three other Sq < Skv
shapes; keyed on Skv where this kernel's grid spreads over Sq (Sq 16384, Skv 2048) it took 14% longer
*(field, E51)*. At the least work per (batch, head), B 1, Hkv 4, Sq 1024, Skv 16384 (512 workgroups at tile 128),
the smaller tile 32 took 6.7% less time than 128; doubling Sq or raising B to 4 there turned it back
*(field, E51)*. When B · Hkv · Sq is that small, time both tiles. The tile itself matters as much as the key: at
B 4, Hkv 4, Sq = Skv = 4096 tile 64 took 55% longer than tile 128 (521.4 against 337.4 µs) *(field, E51)*.

Square shapes never expose this; put rectangular shapes in the acceptance set.

## 7. The first-order term is live `(batch, kv-head)` slices per XCD
Splitting the batch into chunks and running them on separate streams did not lose wall time on aiter's CK varlen
backward (D 128, causal, two batch-disjoint chunks of B/2, cache flushed). At B 4, Hq 64, Hkv 8, S 8192 and at
S 2048 the two arms made no difference; with 256 or fewer q-tiles per chunk (B 2 with Hq 16 at S 2048, Hq 8 at
S 1024, Hq 4 at S 512: one chunk fills at most one wave of 256 CUs) the concurrent chunks finished in 0.57-0.59 of
the serial wall (122.0 against 212.0 µs at Hq 8, S 1024) *(field, E52)*. A ruler that sums the kernels' durations
reads the concurrent arm 1.94-1.96× slower where each chunk fills the GPU and 1.11× at 256 tiles per chunk,
because each kernel's duration spans the other's *(field, E52)*: judge stream overlap only by the wall time of the
whole step. Overlap pays when one chunk leaves CUs idle; where one chunk already fills the GPU many times over it
bought nothing.

## 8. Scan the batch axis before chasing tails
Before writing a persistent or work-stealing scheduler to collect the tail, fix the work per workgroup (heads, S,
tile) and sweep only the batch, reading time per sequence against the large-batch asymptote: the gap at your batch
is the most such a scheduler can recover. On aiter's assembly causal forward (fmha_v3, D 128, 128-row q tiles) the
gap followed the workgroup count B · Hq · ceil(S / 128) against 256 CUs. It made no difference at 4096-32768
workgroups with S 8192 and Hq 64 (B 1-8; at B 1 the two GPUs disagreed, within the run-to-run spread), and at 8192
workgroups with Hq 8, S 8192 or Hq 64, S 1024 (B 16). It was 4.6-5.7% at 1024-2048 workgroups (Hq 8, S 8192, B 2
and 4; Hq 64, S 1024, B 4), 11.7% at 1024 workgroups of 1024 rows (Hq 8, B 16), 1.36× and 1.65× at 512 (B 1), and
3.2× and 12× at 256 and 64 (Hq 8, S 1024, B 4 and 1); at 4096 workgroups with Hq 8 it was 2.4% (S 1024, B 64)
or the two GPUs disagreed (S 8192, B 8) *(field, E53)*. Gaps of 2.4-4.7% can differ by GPU: sweep at your own
heads and S. A sequence-length sweep moves the grid and the per-workgroup work together: doubling S from 8192 to
16384 at Hq 64, B 4 cut time per causal FLOP by 2.8% *(field, E53)*, an upper bound on amortizable per-workgroup
fixed cost, not tail, and small enough to differ by GPU.

Read a pool from two or more points of a curve, never from an end point.

## 9. Bytes per score and GQA sharer merging
- For a kernel that streams K/V once per workgroup, K/V bytes per score are `4D / (NUM_WAVES × ROWS_PER_WAVE)`:
  only the q rows one workgroup covers set them, not `BLOCK_N` or how those rows split into heads × q-tile height.
  Equal bytes are not equal time under a causal mask. On a Triton GQA forward (the G q-heads of one kv-head stacked
  along M, one K/V tile per workgroup) at 256 rows in 8 waves, 2 heads × 128 rows took 18% longer than 4 heads × 64
  rows at B 4, Hq 64, Hkv 8, S 8192, D 64 causal and 27% longer at S 4096, D 128 causal, and 1
  head × 256 rows took 29% longer than 2 × 128 at S 8192, D 64 (no difference at S 4096, D 128); at 128 rows in 4
  waves, 1 head × 128 rows took 18% and 30% longer than 2 heads × 64 at the same two shapes *(field, E54)*. Without
  the mask every split made no difference (B 4, S 4096, D 64 and D 128), and so did every split at a 64-workgroup
  grid (B 1, S 1024, Hq 8, Hkv 1); at B 1, S 2048, Hq 64 the 4 × 64 split took 2.7% less time than 2 × 128, a gain
  small enough to differ by GPU *(field, E55)*. With a causal mask, time the q-tile height per head separately
  from the sharer count. The fastest arm at B 4, S 8192, D 64 causal was the 4-wave workgroup of 2 heads × 64 rows
  (4896 µs, against 5790 µs for 1 head × 128 rows in 4 waves and 5962 µs for 2 sharers × 128 rows in 8 waves)
  *(field, E54)*.
- Extra K/V bytes cost time when the grid fills the GPU. On the same Triton forward, reading every K/V tile a
  second time (one head per 4-wave workgroup, occupancy unchanged) took 10.7% longer at B 4, S 8192, D 64 causal,
  7.4% at S 4096, D 64 without the mask, 16.6% and 15.4% at S 4096, D 128 with and without it, and 7.4% at B 1,
  S 2048, Hq 64 (1024 workgroups) *(field, E54, E55)*. At a 64-workgroup grid (B 1, S 1024, Hq 8, Hkv 1) the
  doubled read took 2.5% less time, a gap small enough to differ by GPU *(field, E55)*. The doubled-read arm also
  adds one VALU operation per extra element, so these are upper bounds of the byte cost.
- **Two sharers per workgroup did not pay on the one Triton forward timed; that does not close the merge.** Running
  the same q-tile of two q-heads of one kv-head in an 8-wave
  workgroup, sharing one K/V tile, halves the K/V requests; against one head per 4-wave workgroup on the Triton
  forward it took 3.0% longer at B 4, Hq 64, Hkv 8, S 8192, D 64 causal (2 against 3 workgroups per CU), a loss
  small enough to differ by GPU, 12.4% longer at S 4096, D 128 causal (1 against 2 workgroups per CU) and 45%
  longer at a 64-workgroup grid, and made no difference without the mask (S 4096, D 64 and D 128) or at B 1,
  S 2048 *(field, E54, E55)*. Every losing place dropped a workgroup per CU or halved a grid under 256 (next
  bullet). The merge was not timed on a FlyDSL or assembly forward, with the occupancy kept, or at the power cap;
  one unverified record has a sharer-merge round ahead by 1.8% on a full-causal D 64 forward and behind by 12%
  with a window (`measurement.md` E20). Race the merge against the unmerged kernel at your shape and mask.
- **Precondition: the merge or widening must leave more than one workgroup per CU, and no fewer workgroups than
  CUs** (`../gemm/grid_pricing.md` §4). On the Triton forward at D 128, S 4096 causal, where the merge left one
  workgroup per CU (248 VGPRs) it took 12.4% longer, and widening one head to an 8-wave, 256-row workgroup (no
  merge, also one per CU) 13.3% longer; without the mask both made no difference at that shape. Halving a
  64-workgroup grid took 45% (merge) and 44% (widening) longer. At D 64, with two workgroups per CU left, widening
  to 256 rows still took 33% longer at S 8192 causal *(field, E54, E55)*: more than one workgroup per CU is required
  but did not by itself make the change win. Count workgroups per CU (VGPRs, LDS) and workgroups against CUs before
  building it.
- **A 16-wave workgroup lost at every place measured, on one Triton forward whose 16-wave builds spilled and ran one
  workgroup per CU.** The ratios price those builds (the 2.7–3.5× at D 128 is a build with 103 spilled VGPRs),
  not 16 waves as such; a 16-wave build without spills was not timed. On the Triton forward (one
  workgroup per CU; 4 spills at
  D 64, 103 at D 128), 4 sharers × 128 rows in 16 waves against 2 sharers in 8 waves took 34.7% longer at B 4,
  S 8192, D 64 causal, 8.7% without the mask at S 4096, 18% at B 1, S 2048, 67% at a 64-workgroup grid, and 2.7×
  and 3.4× at D 128; 8 sharers × 64 rows in 16 waves against 4 in 8 took 8.6-67% longer at D 64 and 3.0× and 3.5×
  at D 128 *(field, E54, E55)*. More sharers in an 8-wave workgroup did not pay either: 4 sharers × 64 rows in 8
  waves against 2 in 4 waves (2 against 3 workgroups per CU) took 3.0% longer at S 8192, D 64 causal (small enough
  to differ by GPU), 14.9% at S 4096, D 128 causal and 44% at a 64-workgroup grid, and made no difference at the
  other three places *(field, E54, E55)*: time the sharer count at your shape.
- **20-second gate:** read `TCP_TCC_READ_REQ` on your kernel and on the reference. A ratio near 1 means
  the request path is already level and a merge has little to save.

## 10. Pipeline along the GQA head axis
A body that loops over the q-heads sharing one kv-head (measured on dK/dV bodies) has a second loop axis to
pipeline. The two records of what that bought (issuing head `h+1`'s exp2/pack and LSE/delta loads inside head
`h`'s GEMM2) are under Unverified records.
- This hides latency only. If the load's stall is a full VMEM issue queue, moving it earlier does nothing.

## Verify
- The `flat_id → (batch, head, tile)` decode is written down, with `flat_id % 8` evaluated for each shape class.
- Every remap is checked as a bijection over every launched grid width.
- The dispatch order was chosen from the measured trip-count profile.
- Rectangular, windowed and small-batch shapes are in the acceptance set.

## Related
`gradients.md` · `split_kv.md` · `attribution.md` ·
`../gemm/schedule_and_locality.md` §2 · `../gemm/grid_pricing.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §2: **The fastest axis inside the block depends on the kernel.** Ask what co-resident workgroups reuse:
  the Q-outer dq kernel wanted the GQA sharers of one kv head adjacent, the KV-outer dK/dV kernel wanted
  adjacent q positions (q-split index fastest). *(field, E5)* The same remap with the inner order swapped:
  −2.5% instead of +2.4%. Do not copy the order from another kernel.
- §2, in a synthetic split-KV kernel in HIP: *(field, E36)* rotating the row by the split index paid reliably only
  past one resident wave of workgroups (median 1.17× ALU-bound, 1.05× memory-bound); with the whole grid resident
  it went either way (0.88–1.37×).
- §2: **A co-resident stream reverses the sign.** *(field, E8)* A contiguous per-XCD slice for a reduce launched
  alone cut its time 5.4% (a 1.8% on a second shape did not reproduce). The same slice for the same reduce
  running beside the body made it 12% slower, because it pinned
  the reduce's reads onto the L2 sets the body was writing through. Beside a co-resident body, do not give the
  stream a slice of its own.
- §2, on a FlyDSL hd64 attention forward: *(field, E9)* placing the 8 GQA sharers of a forward tile on one CU moved
  wall time by 0.57%, with `TCP_TCC_READ_REQ` and `TCC_HIT` unchanged: one workgroup's own 32 KB K/V double buffer
  fills the vL1D.
- §7, on an occupancy-1 FlyDSL dK/dV body launched at 4 workgroups per CU: *(field, E19)* deepening to 8 bought no
  wall time (−1.2%) and cutting to 2 lost about 7%. FlyDSL's forward launcher comment reports that the penalty for
  leaving its remap off tracks the number of K/V streams per XCD, ~6% at 8 streams, ~3% at 4, nil at ≤ 2
  (`flash_attn_interface.py:1075-1085`).
- §9, on a FlyDSL D=64 attention forward: *(field, E22)* doubling the K/V bytes cost 3.69% wall with MFMA-busy
  bit-identical and the clock flat; the cost sat in `SQ_WAVE_CYCLES` (+4.04%) and `SQ_WAIT_ANY` (+6.54%). Read
  sclk and `SQ_WAVE_CYCLES` for every byte change.
- §9: *(field, E28)* on a FlyDSL hd64 forward a 16-wave workgroup lost 2.1% at S = 8192 and deleting every barrier
  gained 0%: the loss was the uncovered prologue and epilogue of one workgroup per CU. *(field, E38)* On a toy
  MFMA/LDS loop in HIP, deleting every barrier removed 30–80% of the 16-wave loss. Before cutting barriers to rescue
  a 16-wave layout, delete them all once and see how much of the loss goes.
- §9: Changing waves per workgroup changes the rendezvous pool. *(field, E28)* Removing every barrier (diagnostic,
  wrong results) gained 0% with three 4-wave workgroups per CU, +2.4% (+1.25% on another build) with two 8-wave
  ones, and 0% with one
  16-wave one. It also changes how many DMA instructions each wave issues: recompute every `vmcnt` that
  was written as an instruction count.
- §10: Issue head `h+1`'s exp2/pack work inside head `h`'s GEMM2 MFMA run. *(field, E29)* +1.4% along the head
  axis; the same pipelining along the d-tile axis was negative. It keeps two P tiles live at once: check the spill
  count before timing it.
- §10: Issue the next head's LSE/delta loads at the last d-tile of the current head's GEMM2. *(field, E30)* +1.81%,
  register-neutral and bit-identical. On an occupancy-1 fused backward, carrying it across the q-block
  boundary (the last head prefetches the next q-block's head 0 through the loop's iter_args) added +0.29% /
  +0.55% *(field, E31)*; on the occupancy-2 body it was neutral (the next q-block's own DMA drain already covered
  head 0).

## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. A version named only in a prompt or in prose is not taken. The month is the run's, or, where the number
is unverified, of the date it was reported. "Score" is the tuning run's scored
bench; "best of 3" is its rule of keeping the best of three reads.

- E1 [2026-07, gfx950, FlyDSL ?, N=3, tuning run score: full-backward conv TF/s, best of 3 reads per step] four kept changes took the score from 789.6 to 844.6 conv TF/s (+7.0%): XCD-major dq decode together with an LDS hand-over 793.9 (+0.54%), XCD-major dK/dV decode 816.2 (+2.81%), descending q-tile dispatch together with a dq LSE fold into the MFMA C-init 836.6 (+2.50%), causal-aligned q-tile origin 844.6 (+0.96%); the LSE fold changed dQ's bits (dQ SNR 52.16 → 50.26 dB), so the four changes together were not bit-identical (Primus-Turbo hd64 attention backward, odo + dq + dK/dV, B=1, Hq=128, Hkv=16, Sq=Skv=16384, causal, hardware exp)
- E2 [2026-07, gfx950, FlyDSL ?, N=?, ?] weeks of tuning inside the kernel body (tile size, double buffering, traversal direction) returned about 1%; unverified (Meta and Primus-Turbo hd64 attention backward)
- E5 [2026-07, gfx950, FlyDSL ?, N=1 (kv-tile fastest) and 3 (q-split fastest), tuning run score as E1; the +2.4% from an interleaved A/B, n=3] the dK/dV XCD-major decode with the kv-tile index fastest 767.1 (−2.5%); with the q-split index fastest 808.8 against 789.9 (+2.4%) (as E1)
- E8 [2026-08, gfx950, FlyDSL ?, N=2, per-kernel ledger, two reads per arm] the same contiguous per-XCD cut on the dQ reduce grid: reduce launched alone 217.6 / 214.0 → 204.4 / 203.7 µs (−5.4%, cell 3) and 100.6 / 101.5 → 99.3 / 99.3 µs (−1.8%, cell 0); reduce co-resident with the body 641 → 714 / 718 µs (+12%, cell 1); two steps later the cell-0 gain did not reproduce (0.0999 → 0.1002 ms) (gpt-oss fused attention backward, windowed cells)
- E9 [2026-07, gfx950, FlyDSL 0.2.2, N=?, the tuning run's bench and a PMC pair] the 8 GQA sharers of a `(kv_head, q_block)` placed on one CU: wall −0.57%, TCP_TCC_READ_REQ, TCP_PENDING_STALL_CYCLES and TCC_HIT bit-identical; one workgroup's double-buffered K/V is 32 KB (Primus-Turbo hd64 attention forward, B=1, Sq=Skv=16384, full causal)
- E19 [2026-09, gfx950, FlyDSL 0.2.4, N=1, cell score from the tuning run's same-process ABBA bench, two reads per arm] depth arms against the B=4 base of 1.0100 / 1.0044: `q_split` 2 → 4 (8 workgroups per CU) 0.9954 / 0.9945 (−1.2%), `q_split` 2 → 1 (2 per CU) 0.9263 / 0.9353 (recorded as −7.3%) (gpt-oss D=64 attention backward, occupancy-1 dK/dV body, B=4, Hq=64, Hkv=8, S=8192, causal; version printed in the same tuning run)
- E22 [2026-08, gfx950, FlyDSL ?, N=3, the tuning run's bench, three reads per arm; a rocprofv3 PMC pair of 14 dispatches each] a second K/V DMA per tile (buffer_load 4 → 8, the ISA otherwise identical): 1.9030 against 1.8353 ms (−3.69%), sclk 1620 against 1625 MHz at 1399–1401 W; SQ_VALU_MFMA_BUSY_CYCLES 2.45485e9 on both, SQ_WAVE_CYCLES +4.04%, SQ_WAIT_ANY +6.54% (gpt-oss D=64 attention forward, B=4, Hq=64, Hkv=8, S=8192, causal)
- E28 [2026-07, gfx950, FlyDSL 0.2.2, N=?, the tuning run's bench; diagnostic arms with wrong results] deleting every barrier: 0% with 4-wave workgroups, +2.4% (1229.9 TF/s) with the merged 8-wave workgroup (+1.25% when re-measured on a later build), 0% with 16-wave workgroups (1202.1 against 1205.5); the record gives 2 and 1 workgroups per CU for the 8- and 16-wave builds, and 3 is also reported for the 4-wave one; the 16-wave build itself (correct output) 1198.2–1205.5 against 1212.0–1217.2 for the 8-wave build in the same session, and 1159 against 1184 at S=8192 (−2.1%) (Primus-Turbo hd64 attention forward, B=1, Sq=Skv=16384, full causal)
- E29 [2026-07, gfx950, FlyDSL ?, N=?, ?] issuing head h+1's exp2 inside head h's GEMM2 MFMA run is recorded at +1.4%, and the same along the d-tile axis as negative; unverified, and on 2026-07-16 the change was absent from the kernel a tuning run was working on (Meta hd64 attention backward)
- E30 [2026-07, gfx950, FlyDSL ?, N=3, tuning run score: hardware-exp conv TF/s, three reads] the next head's LSE/delta loads issued at the last d-tile of the current head's GEMM2: 1134.4 against 1114.2 (+1.81%), spill 8 unchanged, MFMA count unchanged, SNR 52.6 dB, deterministic; issued before GEMM2 instead −0.6% (spill 8 → 13) (Meta hd64 attention backward, dK/dV kernel, B=4, Hq=128, Hkv=16, D=64, Skv=16384, bottom-right causal, hardware exp)
- E31 [2026-08, gfx950, FlyDSL ?, N=2, same-process interleaved A/B, two sessions] carrying that prefetch across the q-block boundary through the loop's iter_args: +0.29% and +0.55% in two sessions; together with GEMM1 ks-outer issue 15/15 +0.57% (gpt-oss fused attention backward, dQ folded into the KV-outer dK/dV kernel, B=3, S=8192, Hq=64, Hkv=8, D=64, full causal)
- E36 [2026-11, gfx950 (MI355X), HIP 7.15, N=7 rounds, ratio of per-round medians, a same-kernel A/A arm in every round] `row = (bx + by) % rows` against `row = bx` on a row-fastest `(rows, splits)` grid, 8 workgroups per CU, rows 8–112 of lengths uniform in [1, 112431]: above 2048 workgroups (more than one resident wave) median 1.174× ALU-bound (14 of 14 ≥ 1.02×), 1.047× memory-bound (11 of 14); 2048 or fewer 0.881–1.368× (synthetic split-KV kernel in HIP)
- E38 [2026-11, gfx950 (MI355X), HIP 7.15, N=15 rounds of 20 launches per arm, same-round ratio; A/A −0.18%] one 16-wave workgroup per CU against two 8-wave ones, the same code object, 16 waves per CU either way, equal total work: the 16-wave arm slower by 18.6–26.1% with barriers and by 3.8–17.8% with every `s_barrier` replaced by `s_nop 0`; the barrier's share of the loss 30–32% at 4 iterations per unit, 64–80% at 64 (toy MFMA/LDS kernel in HIP)
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] masked time against the unmasked kernel's time × the fraction of (q, k) pairs the mask keeps, (unmasked × kept) / masked pooled over the GPUs' runs, times on the first GPU: causal B1 H16 S2048 (256 q-tiles × heads) 0.488 (54.5 µs masked, 53.2 µs unmasked), B16 H16 S1024 (2048) 0.586, B1 H64 S8192 (4096) 0.863, B1 H32 S16384 (4096) 0.825; rectangular causal B1 H32 Sq1024 Skv8192 0.930; sliding window of 1024 keys at S8192 0.516, of 4096 at S16384 0.704; paged attention with a 2047-key window, contexts of ~18k keys, batch 8 0.270 (13.25 µs), batch 64 0.705 (aiter's Triton flash-attention forward, bf16, D 128, bottom-right causal; a Triton paged attention with up to 8 query rows per request, 16 q heads, 2 kv heads, D 64, window 2047 against no window) check: checks/attention__grid_dispatch__00_route_here_when/check_1.py
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, a probe storing each workgroup's hardware XCC_ID by flat id, and exhaustive enumeration, run again on a second GPU] XCC_ID == flat id % 8 for every workgroup of 84 launches (grids of 3, 8, 13, 1000, 1001 and 4096 workgroups interleaved; the default stream and 3 new streams), offset 0 in every launch; `x*(G//8) + min(x, G%8) + bid//8` a bijection at every G in 1-32,767, the plain `x*(G//8) + bid//8` not a bijection at 28,671 sizes, those with G % 8 ≠ 0; head-fast grid (Hq, n_q, B): XCDs holding exactly one kv head 8 of 8 with h_kv = h % Hkv at Hq 32, 48 and 64 with Hkv 8 and at Hq 64 with Hkv 4, 0 of 8 with h_kv = h // (Hq/Hkv) at Hq 64, Hkv 8 (Triton XCC_ID probe; index arithmetic) check: checks/attention__grid_dispatch__02_2_xcd_major_mapping/check_3.py
- E41 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] remainder-spreading contiguous per-XCD remap (each chunk's 5 sharer workgroups on one XCD) against plain block order, plain / remap pooled over the GPUs' runs, times on the first GPU: batch 8, split 6, 240 workgroups, keys read per call 33 / 66 / 132 / 264 MiB (7,500 / 15,000 / 30,000 / 60,000 keys per request): 0.988, 0.989, 1.006, 1.031 (389.0 against 377.1 µs); 7,500 keys per request at batch 12, 16, 24 (49, 66, 99 MiB, 240 workgroups): 0.988, 1.008, 1.006; batch 48, split 1 (198 MiB): 1.035 (296.0 against 285.9 µs); batch 96 (480 workgroups, 396 MiB): 1.057 (608.2 against 575.0 µs); batch 12 × 60,000 keys, split 4 (396 MiB): 1.009; batch 10, split 5 (250 workgroups, 41 MiB): 1.009; batch 2 and 6, where plain order already puts a chunk's sharers on one XCD: 1.002, 1.009; the inner order of the runs swapped (chunk fastest, sharers split over 2 XCDs) at batch 2, 6, 10, 12 and 12 × 60,000 keys: 1.002-1.005; outputs equal in SNR to the unmodified kernel (FlyDSL MLA decode, head dims 576/512, 5 query rows × 128 heads per request, one workgroup per row) check: checks/attention__grid_dispatch__02_2_xcd_major_mapping/check_2.py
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
