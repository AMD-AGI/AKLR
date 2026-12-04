---
title: "Attention with few query rows per head — split-KV grids, the combine, merging them, and pricing gathers"
kind: topic
lever: attn_split_kv
ops: [attention, mla, indexer_logits]
gens: [gfx950]
dtypes: [bf16, fp8]
regimes: [few query rows, long KV, split-kv, mla, sparse, paged]
flydsl: 0.3.2
basis: measured N=3 (graph timer, cache flushed, second GPU; E61 N=2); §2 column length, §6 gather bound, §7, §8 and Unverified records rest on field records
sources:
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_gfx950.py:1010
  - ROCm/FlyDSL@dd8373349:kernels/attention/mla_fwd_decode.py:63
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/decoder_layer_one_call_flydsl_dim6144_tp8.md
  - cases/dsa_sparse_mla_16_heads.md
  - cases/dsa_sparse_mla_8_heads.md
  - cases/dsa_sparse_mla_gluon.md
  - cases/dsa_sparse_mla_many_tokens_gluon.md
  - cases/dsa_sparse_mla_speculative_steps.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fp8_paged_mqa_logits_32_heads.md
  - cases/gated_attention_gluon.md
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_one_query_fp8_pool_96_heads.md
  - cases/mla_sparse_fp8_kv_pool.md
  - cases/mla_varlen_many_query_rows.md
  - cases/mxfp4_moe_expert_parallel_flydsl_dim7168_ep8.md
  - cases/paged_gqa_attention_triton_16_heads.md
  - cases/topk_page_slots_radix_select.md
---

# Split KV for few query rows per head

> With few query rows per head against a long KV (decode), the grid comes from splitting the KV range: a producer
> writes one partial output and LSE per split, and a combine merges them. FlyDSL's forward does this with a second
> launch (`flash_attn_gfx950.py:1010-1016`); its MLA decode takes the partial buffers as arguments
> (`mla_fwd_decode.py:63-64`). Kernel deltas are time (negative = faster); decode-step benchmark deltas are score
> (positive = better).

## Route here when
- An attention call with few query rows per head is a producer plus a combine, and the pair is a visible share of
  the step.
- You choose the number of splits, tiles per workgroup, or the combine's grid.
- You want to merge the combine into the producer.
- A kernel that gathers KV rows (sparse/top-k indices or a paged pool) does not respond to compute-side changes.

**Somewhere else if:** timing kernels of a few µs → `measurement.md`; XCD order of the combine →
`grid_dispatch.md` §3; GEMM-side split-K → `../gemm/small_m.md` §4.

## 1. The combine is a fixed cost
- A graph node costs about 1–2 µs of wall. Whether the combine is more depends on what it merges: on a FlyDSL dense
  MLA decode (96 heads, 4–32 partials per (row, head)) its body was 5.4 µs at batch 8 and 12.3 µs at 60, one more
  launch of it added the same, and its share of the call fell from 13.1% to 5.1% *(field, E60)*. Merging it into
  the producer saves at most that body.
- Price a merge by launching the combine one extra time and reading the increase of the total, not by an empty
  kernel's duration (`../gemm/attribution.md` §3).
- Merge two-pass (reduce the LSE column first), size the combine's workgroup by the CUs its grid leaves idle, and
  number its workgroups like the producer's ownership (`grid_dispatch.md` §3). In a standalone Triton combine (D 512)
  an online merge on 512 lanes took 1.47–2.6× the time of two-pass on one wave, no difference at 4
  partials; with 16–128 (row, head)
  workgroups 512 lanes took 28–41% less time than one wave, at 1536 (6 per CU) one wave won *(field, E61)*. Use one wave per
  workgroup (`../gemm/grid_pricing.md` §2) once the pairs alone fill the CUs. Two-pass against online was not raced
  in a FlyDSL combine: start two-pass and time both.
- On the MLA decode (online merge), one wave per (row, head) made the call 17% slower than 256 lanes at 32 partials
  and was 5.7% faster than 512 at 4 partials *(field, E60)*.
- Too few combine workgroups: split the value dimension into disjoint column slices, each its own workgroup
  (bit-identical; each recomputes the weights from the LSE column). 2–8 slices took 12–39% off at 96–1536
  unsliced workgroups (2 slices 3.4% at 224 with 32 partials; none at 4 partials), cost 4–47% at 6144, and lost at every 12288 total *(field, E61)*: keep unsliced × slices at or under 6144 workgroups (24 per
  CU), the largest total that gained. Re-measure behind your producer.

## 2. Merging producer and combine: a persistent, cooperative rendezvous
Every producer workgroup of a row publishes, waits at a rendezvous and merges its own share. On a FlyDSL MLA decode
(5 query rows × 128 heads, top-k indices, D 512, one CTA per CU) this was 3.1–5.9% faster than producer plus combine
at 240 CTAs *(field, E62)*, and 22% and 42% slower at 270 and 300 CTAs *(field, E63)*. An unbounded wait is right
only while every awaited workgroup is resident, which a kernel cannot promise (a stream limited to part of the CUs,
another kernel beside it): bound every wait, and let a workgroup that times out hand its share to the last to arrive
(Bounded wait); one that merges anyway merges with partials missing. Two forms need no wait: the separate combine
(§1), and the last arrival on an atomic counter merging (§3).
1. Write partials and LSE as write-through stores visible across XCDs: `SC1` (aux 16, device scope) suffices; 17 is
   bitwise clean at the same cost. DLC and SC0 give no cross-XCD visibility: value 5 failed at 8 and 4 splits and
   passed at 6, 3 and 2 *(field, E64)*, so one passing split count does not validate a cache policy. The write-through
   is the release; add no writer fence, but read with `SC1` loads too (or after an acquire, at §3's price): a plain
   load of a line read earlier can return the previous launch's value.
2. Every wave waits `vmcnt(0)`, then a workgroup barrier (`s_waitcnt` covers only its own wave).
3. One thread per workgroup arrives on a per-row sense-reversing counter: the master adds `SENSE − (n − 1)` with
   `SENSE = −(1 << 31)`, the others 1, so each launch adds exactly `SENSE` and replays need no reset. One 128 B line
   per counter.
4. After the rendezvous, all `waves × n_groups` waves of the row share the reduce round-robin.

**Opening window, both required.**
- Residency: `rows × n_groups ≤ num_cu`, and only while the kernel has every CU to itself *(field, E62, E63)*. A
  counter cannot record a share given up: use Bounded wait's arrival word, so a broken assumption costs time, not a
  hang or a wrong answer.
- Column length: `2 ≤ n_groups ≤ 16` on one shared counter, a cap resting on one shape, its cause not isolated: *(field, E6)* 32 on one
  counter +3.25%. *(field, E43)* With one launch-tagged flag per workgroup polled by one wave, 32 per row: −3.6% against producer +
  combine; 16: −2.0%; 21–22: +0.7%. That kernel's `dispatch.id` xor `queue.ptr` tag can repeat; use §3's.

Outputs equalled the two-launch path bit for bit at 2–6 splits and differed by 1 bf16 ulp in 70 elements at 8
*(field, E64)*: compare bitwise only where both merge in the same order, otherwise hold the merge to the combine's SNR.

The poll: make the polled load atomic or volatile; a plain load in a store-free loop is hoisted by LLVM. A sleep in
an atomic poll loop made no difference *(field, E65)*.

**Bounded wait.** Each split publishes, waits `vmcnt(0)`, and sets its bit in an arrival word tagged with the launch
(§3). The split completing the mask merges its share; the others wait by wall clock (`s_memrealtime`, 100 MHz) until
the mask is complete or their own bit is gone (the completer has stored zero, §3), then merge theirs. A split whose
wait runs out sets an abandon bit by compare-swap and leaves; the completer merges every abandoned share. A waiter
that took a zero word for an empty mask would abandon a share nobody merges. Each share is merged once, in split
order, so the output bits do not depend on who merged *(field, E64)*.
- Each split merging its own 1/S of the columns, against the last arrival merging all: 10.3% faster at 8 splits, no
  difference at 2–6 (240 CTAs) *(field, E62)*; at 8 splits that kernel also has every thread publish the whole
  partial, so split count and publish scheme change together; past the CUs the last-arrival merge won by 3.4–14% *(field, E63)*. Merge
  per-split slices at 8 splits with the row resident; at 2–6 the last-arrival merge costs nothing. The 16-head DSA
  decode does the same: [dsa_sparse_mla_16_heads.md](../cases/dsa_sparse_mla_16_heads.md).
- A 64-head DSA decode merges in the producer the same way, wave 0 polling per-split flags by ballot; its tag is
  weaker than §3's. On the MLA decode the two-launch form took 3.1–5.9% more time than the in-launch merge
  *(field, E62)*.
- **A waiter reads its partners' maxima, sums and partials after its wait, never before**: a merge that read them
  without waiting returned up to 1.56 million wrong elements at every split count *(field, E64)*. A load the compiler
  hoists above the poll's atomic is the same bug.

## 3. When a "last workgroup reduces" ticket loses
- **Parallelism collapses with the splits per row**: the last arrival reduces the row alone, and a loop of dependent
  loads over the splits adds about one memory round trip per split. On sglang's Triton split-K DSA decode the fold's
  tail was 36.2 µs at 64 splits (about 0.56 µs per split) against 4.3–4.8 µs for a separate reduce, 3.71× the time of
  split + reduce, and no difference at 2 *(field, E66)*. On the FlyDSL MLA decode of §2 the last-arrival merge lost
  10.5% at 15 splits and 5.0% at 8 and won 5.2% at 2 *(field, E68)*. At 15–64 splits keep a separate reduce or let
  every split merge a slice (§2); at 8 the fold lost on both kernels; at 4 time both; at 2 it tied or won.
- **The producer pays for the reduce**: its registers sit on the whole producer and its tail is exposed. The fold made
  the Triton producer 5.87× slower at 64 splits, with VGPRs up to 512 and spills *(field, E66)*. Compare with
  producer plus separate reduce.
- **No agent-scope fence in the epilogue; its price grows with the workgroups fencing at once**: a release cost 0.4 µs
  at 64 CTAs and 3.5–8.5 µs at 512 *(field, E66)*; release + acquire 6% at 8 workgroups and 45–76% at 256 on a FlyDSL
  8-head DSA decode *(field, E67)*, and 1.7 / 2.1 µs (acquire / release) with 256 workgroups in
  Triton *(field, E69)*. Get cross-CU
  visibility from per-instruction scope bits (§2 step 1) and a relaxed atomic.
- Where thousands of output tiles reduce in parallel (dQ partials) it also lost to a separate reduce
  (`gradients.md` §6).
- **The losses are conditional** on the reduce being a loop of dependent round trips or its registers on the producer
  *(field, E66)*. An 8-head FlyDSL DSA decode that merges in the last split with every load in one batch and no fence
  beat sglang's two-launch Triton decode 1.39–1.69× (different producers, merge not measured apart;
  `../cases/dsa_sparse_mla_8_heads.md`) *(field, E67)*.
- **Arrival words, so the host zeroes nothing.** One 64-bit word per (row, wave) on its own 128 B line: a low-bit mask
  of the splits that published, a launch tag above. A split reads the word before its stores; with this launch's tag
  and every other bit it merges without publishing. Otherwise it waits `vmcnt(0)` and ORs (tag | its bit) with an
  atomic returning the old word; the OR that completes the mask merges. A word with another launch's tag is claimed
  by compare-swap; if that fails, a partner claimed it and the split ORs. The completer should store zero after
  merging, so the next launch ORs into a zero word without an extra round trip, and a waiter takes its own bit's
  absence as completion (§2). Zeroing took 3.4% off at 1 token on a 16-head FlyDSL DSA decode, nothing at 8–256
  tokens, nothing on the 8-head kernel that claims zero words by compare-swap *(field, E67)*; inside a model's graph
  another kernel may write the word.
- **The tag: the low bits of `dispatch.id` · H1 + queue address · H2, with H1 and H2 odd.** A change in either input's
  kept bits changes it, one queue repeats a tag only after 2^(tag bits) dispatches, and two queues collide only at
  one pseudo-random dispatch distance. An XOR tag collides whenever d1 ⊕ d2 = a ⊕ b, a short distance for nearby
  queues; a 32-bit tag repeats on one queue whatever it hashes. This replaces the `dispatch.id` xor `queue.ptr` tag
  that `../gemm/wait_free_fold.md` and `../gemm/small_m.md` §4 reject. A cross-queue collision or a leftover word
  equal to the tag still makes a split merge early, silently. Tests: `../cases/dsa_sparse_mla_8_heads.md`.

## 4. Grid size: fill the CUs once, with fat workgroups
- **Ragged groups.** Allow any `n_groups` with `ceil(n_tiles / n_groups)` tiles per workgroup; point the short groups'
  last index rows at −1 so the padding mask makes them −inf (P = 0, rescale 1: bit-identical). Cost: one compare and
  two selects.
- **Rows of unequal length known only on the device: one chunk size from the batch's summed steps**, not per row; its
  limit is the exact even split over `num_cu` persistent CTAs, each summing the block counts and taking
  `[i·B/NCTA, (i+1)·B/NCTA)`. On a FlyDSL dense fp8 MLA decode one chunk size took 9–25% off per-row chunks on the same
  grid and 10–52% off a 2048-CTA grid *(field, E70)*. Two rounds took 21% more time than one at batch 8 and 2.8% less at
  112 *(field, E70)*: from 64 rows up, race one round against two.
- **One workgroup per CU is a cliff**: 279 and 320 CTAs took 1.46–1.83× the time of 256 *(field, E71)*. Choose whole
  rounds (`num_cu` × resident CTAs per CU), the largest `≤ num_cu` first, raced against two rounds.
- **Each further whole round is a cliff too**: 512 → 527 CTAs took 18–34% more, unless the CTAs past the chunk count
  exit at once *(field, E71)*. Count the CTAs that carry work, and read the residency (LDS, VGPRs) first.
- **Attribute grid shape only at fixed total work, judged on producer plus combine.** More CTAs mean more partials, and
  the combine grows 1.43–1.96× per doubling of them; two rounds cost the producer 17% at batch 8 and gained 2.7% at
  112 *(field, E76)*. Measure both parts at your batch.

## 5. Split rules
- **The fastest split size depends on the batch, not monotonically**: on a Triton paged GQA decode the best tiles per
  split went 2, 4, 8, 16, 8 at batch 1, 8, 32, 64, 96, and the wrong one cost 8–185% *(field, E59)*. Sweep at each
  batch you serve, tile and warps pinned.
- **The CTA count against the 256 CUs decides, not tiles per split**: on aiter's Gluon split-K sparse-MLA decode, below
  one CTA per CU doubling the splits down to one 64-key tile took 20–24% off; past it, halving the splits was 14%
  faster *(field, E72)*. Race split counts on both sides of one CTA per CU.
- **Tiles per split jump at divisibility boundaries**: 2048 → 2053 keys (1 → 2 tiles per split) took 25–29% more;
  within a tile count a key more or less made no difference *(field, E73)*. Pick splits so the served key count lands
  just under a multiple of splits × BLOCK_K, and check the index load width in the ISA for odd counts.
- **An output that is not a reduction splits with zero merge.** Index-score logits split along KV write disjoint
  columns, bit-identical. On aiter's Gluon fp8 MQA logits (32 heads) 33 rows × 156001 keys ran 16.1× faster at 48
  splits (6.2 workgroups per CU), 1 row 132× at 1024 splits, and every step up to 6 per CU gained 9–11%; one split per
  16384 keys left 13.5× on the table at 1 row *(field, E74)*. Sweep until keys per split or a launcher switch stops it, and
  again at another head count (a split's fixed cost grows with the heads, estimated;
  `../cases/fp8_paged_mqa_logits.md` § Mechanism).
- bf16 partials add merge error; gate every split count on accuracy (`../gemm/small_m.md` §4).
- Changing the reduction order changes bits: compare against a reference whose order neither arm shares
  (`correctness.md`).

## 6. Price the producer
- Fit `t ≈ fixed + bytes / bandwidth` over the shapes you serve, beside a plain gather of the same rows. On a FlyDSL
  16-head DSA sparse-MLA decode: 6.07 µs + bytes / 7.17 TB/s against 1.92 µs + bytes / 7.00 TB/s for the gather
  *(field, E75)*: equal slopes, so what is left is the 4 µs intercept gap, not bandwidth. Refit after any split-count
  change (the line held only between them).
- A grid-fixed sweep of real tiles prices a tile only where padding tiles are cheap: with every chunk's data removed
  the call still took 72–84% of its time *(field, E75)*. Read the intercept first; where it is a large share, a bytes
  fit misleads.
- A plain gather shows what the pattern allows (in Triton, random 512 B rows ran 33% faster than 576 B rows, and
  aligning those did not help *(field, E27)*), but is no ceiling: a tuned producer beat it by 5.9–9.5% *(field, E28)*.
  Do not use HBM peak (`measurement.md` §5): bytes / peak under-predicted the call by 13–80%, and repeating gathers read
  above a contiguous stream *(field, E75)*.
- **Price the partial write by skipping it** before reworking its layout: on the 16-head DSA decode skipping it (outputs
  wrong) made no difference except 2.1% at one size *(field, E77)*, and two 8 B stores for one 16 B made none
  *(field, E78)*.
- Before compute-side work, run the compute-additivity probe (`attribution.md` §9) at each split count: four times the
  P·V MFMAs cost the DSA decode 11–15% at 18–78 tokens (8–2 splits)
  *(field, E77)*, so compute was not hidden and compute-side work can
  pay.

## 7. Gathers: unique lines and the index distribution
- **Under uniform random indices the currency is unique 128 B lines per row (L2 misses).** *(field, E32)* On a sparse
  gather prefill: all rows L2-resident −52.9%, MALL-resident only −10.7%, unique lines per row 5 → 3 −27.3%; TCP
  requests 7 → 5 with lines unchanged +0.9%.
- **Make each gather instruction contiguous across lanes** (lane j at byte 16j): fewer lines per instruction. It paid
  only while latency-bound with few loads in flight per CU *(field, E57)*. *(field, E41)* Two waves issuing: 6–7% less
  time; six: flat.
- **A row whose width is not a multiple of 128 B touches an extra line** (⌈(phase + width) / 128⌉: a 4.5-line row
  at phase 0 or 64 touches 5); only a measured layout change reduces it. *(field, E33)* On a Triton sparse-MLA prefill whose
  production indices overlapped heavily, padding rows or line-aligned pools were 2–5% slower.
- **Benchmark with production index structure.** *(field, E34)* Adjacent tokens of one request overlapped 0.69–0.92;
  the same footprint read 12.35 µs unstructured and 15.44 µs production-structured. *(field, E35)* A remap putting a
  request on one XCD was up to 9% slower on uniform indices and 3–9% faster on production ones. *(field, E33)* Locality
  headroom of 26–29% under uniform sampling did not exist at production overlap. Re-measure ownership levers after any
  layout or grouping change.
- **Check a carried-over patch's enabling condition on today's grid.** *(field, E36)* A remap gated on
  `(rows × n_groups) % 8 == 0` returned early on three of four shapes once groups became ragged; the remainder-spreading
  form (`../gemm/schedule_and_locality.md` §2) needs no gate.
- **Rows that name the same pool pages: compute the per-reference read and the distinct-page read** as read-only builds
  on the kernel's own grid (loads kept, MFMAs and stores dropped): the first took 1.38× the second at 1.69 references
  per page and 3.77× at 4.67 (`../cases/fp8_paged_mqa_logits.md` E10). Near its per-reference read, a kernel has
  little left in its body: order visits for L2 reuse (`grid_dispatch.md` §2) or read each page once; well above it,
  its time is in the body, the grid or the work before the first page. Where the MFMAs take longer than the
  distinct-page read, a read-once kernel is compute-bound. The probe is no bound: L2 re-reads go under it.

## 8. Measuring
Time short producer and combine kernels as graph replays with events, arms interleaved in one process.
*(field, E37)* A synchronize-bracketed wall carried ~27 µs of host time and turned a 16.8% gap into 38%. Protocol:
`measurement.md`.

## Verify
- Combine numbering matches producer ownership; the combine merges two-pass, its width and slices chosen from its
  workgroups against the CUs (§1).
- No wait on another workgroup is unbounded or merges with partials missing (§1–§3); a stress test on streams limited
  to part of the CUs and beside a second concurrent call passes at every size.
- The grid is whole rounds of resident CTAs, one round raced against two; the split count raced on both sides of one
  CTA per CU, the tile pinned; with 1–2 waves per workgroup, the grid swept past 4 workgroups per CU (§4, §5).
- The benchmark's indices reproduce production adjacency.

## Related
`grid_dispatch.md` · `gradients.md` §6 · `measurement.md` · `../gemm/small_m.md` · `../gemm/epilogue.md` §5 ·
`../hardware/gfx950/memory_and_sync.md`

## Unverified records

Recorded once on kernels not in the book; measure before acting on them.

- §4: on a gather-bound sparse-MLA producer, cap tiles per workgroup: 16 per CTA lost 2–20% where 11 won 8–11%
  *(field, E14)*. The wall is the busiest workgroup's real tiles plus its footprint: an extra real tile cost 0.49 µs on
  the first workgroup, 0.18 µs per further one *(field, E16)*; cheaper dead tiles lost 1–7% *(field, E17, E18)*.
- §5: pin every other launch parameter when sweeping splits: a heuristic that dropped `num_warps` read +21.8%, pinned
  −0.4% *(field, E23)*.
- §4: with two resident CTAs per CU, half-filled last rounds read up to 11.6% above the whole-round line
  *(field, E19)*; 1.5 → 3.0 CTA/CU bought the producer 0.4% and cost the combine 32% *(field, E20)*.
- §6: on a dense fp8 MLA decode skipping the partial write took 4.5% off and staging bf16 partials in LDS for 16 B
  contiguous stores 0.8–3.4% *(field, E44)*.
- §6: a gather-bound producer's waves spent ~54% of cycles in `SQ_WAIT_ANY`; deeper gather prefetch lost 4.6–18%
  *(field, E30, E31)*.


## Evidence

A FlyDSL version is given only where the cited run, or another run in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. `Triton`, `Gluon` or `HIP` in place of FlyDSL: the line measured a kernel of the same kind written in that
language, or bare graph nodes. "Decode-step score" is that tuning run's ruler: the geomean over c8/c10/c14 of `BASE_US` /
(one decode step of absorb BMM + sparse-MLA producer and combine). The FlyDSL decode producer and combine are aiter's
`sparse_mla_decode` / `mla_decode_combine` (GLM-5.2 TP4/EP4, H=16, topk 2048, fp8 KV in 576 B rows; MI355X, 256 CUs).


- E6 [2026-09, gfx950, FlyDSL 0.3.2, N=?, same-block ABBA] cooperative merge at seq8 with `n_groups=32` (32 workgroups per counter): +3.25% against two kernels
- E14 [2026-09, gfx950, FlyDSL 0.3.2, N=5, same-block ABBA, min of 5–6, a ship copy at the tail measuring position bias 0.03–1.6%] ragged `n_groups` sweep at ng=32, 256 CUs, against ship: ≤1.0 CTA/CU −1.1% (seq24 n=10) to −16.2% (seq11), except 16 tiles per CTA (seq84 n=2 +20.2%, seq96 n=2 +1.9%); 1.09–1.31 CTA/CU +2.5% to +21.6%; 11 tiles per CTA at seq72/84 −11.1%/−8.1%; "largest n_groups with seq × n ≤ num_cu, fewer on a tie" picked the measured best on 9 seqs (11/20/24/32/40/48/60/72/84)
- E16 [2026-09, gfx950, FlyDSL 0.3.2, N=?, same-block ABBA with a lazy control arm (+0.615%)] seq48 at fixed `n_groups=5` (240 CTAs, 7 slots), real tiles 30/31/32/33: 14.58/15.07/15.28/15.43 µs; the critical CTA's first extra real tile 0.49 µs, each further CTA 0.18 µs
- E17 [2026-09, gfx950, FlyDSL 0.3.2, N=?, same-block ABBA, control arm +0.01…+0.17%, outputs bitwise identical] padding-tile rows redirected to a 1/32/256/4096-row window: seq48 +3.23/+3.96/+3.78/+4.61%, seq42 +4.04/+4.27/+3.77/+5.20%, seq84 +1.06/+1.14/+1.39/+1.92%
- E18 [2026-09, gfx950, FlyDSL 0.3.2, N=?, same-block ABBA, control ±0.46%, outputs `torch.equal`] padding-tile gathers sent out of bounds (no traffic), producer: per-lane `v_cndmask` +6.69% (seq48), +2.44% (seq84), +1.50% (seq60, no padding); scalar `soffset` +3.84%, +1.31%, +0.11%
- E19 [2026-09, gfx950, FlyDSL 0.3.2, N=?, ii=4, seq swept 16–96 (128–768 CTAs), line through the 1.0/2.0/3.0 CTA/CU points] half-filled last rounds above the `2.83 µs + 6.81 ns × tile` line: seq48 +11.6%, seq60 +5.3%, seq84 +4.5%
- E20 [2026-09, gfx950, FlyDSL 0.3.2, N=4, same-process ABBA, min of a 4-step palindrome, 60 s ramp, producer spread 0.11–0.92%] seq48 with the tile total fixed, ii 8/4/2 = 0.75/1.50/3.00 CTA/CU: producer 15.780/15.137/15.078 µs (1.5 → 3.0: −0.4%), combine 2.096/2.480/3.283 µs (+32%)
- E23 [2026-09, gfx950, Triton (split-K decode in sglang), N=?, isolated graph race] seq=12, `kv_splits` 16 → 32: 11.7527 → 14.3177 µs (+21.8%); the −0.41% with `num_warps` forced to 4 and the attribution to the launcher dropping `num_warps` are unverified
- E27 [2026-09, gfx950, Triton (a plain gather), N=?, ?] random rows from a 576 MB pool: 512 B rows 33% faster than 576 B rows; aligning the 576 B rows to a 640 B stride +0.9%, reading 5 whole lines +0.4% (GLM-5.2 sparse-MLA decode pattern, seq 48 × topk 2048 by the probe's defaults; a pre-tuning run finding, unverified)
- E28 [2026-09, gfx950, FlyDSL ?, N=?, ?] the FlyDSL decode producer 5.9–9.5% faster than a plain Triton gather on the same pool with the same instrument (GLM-5.2 sparse-MLA decode; a pre-tuning run finding, unverified)
- E30 [2026-09, gfx950, FlyDSL 0.3.2, N=?, rocprofv3 --pmc SQ_* counters, ~13 s per profile] wave cycles: `SQ_WAIT_ANY` 54.5% (seq48/60), 53.6% (seq84), 70.0% (seq8); ACTIVE_INST 15.6–20.2%
- E31 [2026-09, gfx950, FlyDSL 0.3.2, N=?, ?] steady-state gather prefetch depth 1 → 2: seq48/60/84 +4.56/+6.01/+6.55%; depth 3 +11.98/+12.58/+18.05%; outputs bitwise identical
- E32 [2026-09, gfx950, FlyDSL 0.3.2, N=?, same-session probe, 0.39% spread; alias arms with an identical instruction stream] FlyDSL sparse-MLA prefill (T=4096, topk 2048, uniform random rows of a 576 MB pool), against 739.7 µs: all rows L2-resident (1.15 MB) 348.1 µs (−52.9%), MALL-resident (37 MB) 660.8 (−10.7%), unique lines per row 5 → 3 537.4 (−27.3%); row-aligned gather with TCP requests 7 → 5 per row 748.6 against 741.9 (+0.9%)
- E33 [2026-09, gfx950, Triton (`_sparse_mla_fused_kernel` prefill in sglang), N=?, same-process ABBA, min of N, bitwise-equivalence check, A-vs-A 0.9988] production shape seq 32768, ctx 104000, topk 2048, H=16, ratio > 1 slower: rows padded to 640 B 1.0491, 512 + 64 B pools 1.0233, 512 + 128 B pools 1.0458; keeping 1/4 or 1/2 of the KV bytes 0.74/0.88; all rows L2-resident at production overlap 0.815 1.005–1.019; the −25.7%/−29% locality gains recorded earlier held only under uniform sampling (overlap 0.024) (GLM-5.2 TP4/EP4 prefill)
- E34 [2026-09, gfx950, FlyDSL 0.3.2, N=?, live-server index capture (read-only overlay, CUDA graph off) and a same-process ABBA producer probe, min, spread ≤3.5%] production top-2048 sets: adjacent-token overlap 0.69–0.71 entering decode, 0.80–0.92 at steady state, cross-request overlap 0.000; producer seq48 at the same 9.4 MB footprint 12.35 µs (unstructured) against 15.44 µs (production structure) (GLM-5.2-MXFP4 TP4/EP4, EAGLE 6 draft tokens, 8 requests)
- E35 [2026-09, gfx950, FlyDSL 0.3.2, N=?, same-block ABBA with a lazy control arm (−0.46…+0.58%), outputs `torch.equal`] request-to-XCD ownership remap on the ragged layout, full call / producer: uniform random +8.46/+9.65% (seq48), +5.13/+5.46% (seq84), +9.18/+10.65% (seq42), +1.76/−0.97% (seq18); production structure −5.60/−12.17%, −8.93/−13.71%, −6.97/−15.05%, −2.81/−6.96%
- E36 [2026-09, gfx950, FlyDSL 0.3.2, N=?, host-gate check on the directive shapes' grids] the remap's gate `(seq * n_groups) % 8` returned early on 3 of the 4 directive shapes (grids 240/240/252/198 CTAs)
- E37 [2026-09, gfx950, FlyDSL ? (aiter FlyDSL decode) against Triton, N=?, kernel time against a `synchronize()`-bracketed perf_counter wall] decode: a 16.8% kernel gap read 38% on the wall, through ~27 µs of constant host time per call (GLM-5.2 sparse-MLA decode; a pre-tuning run finding, unverified)
- E41 [2026-10, gfx950, FlyDSL 0.3.2, N=2–3 per arm, CUDA-graph replay of 10 calls, median of 15 replays, arms alternated; outputs bitwise identical] 576 B fp8 KV rows gathered by 12 lanes as 3 × 16 B loads: per-lane 48 B chunks (each instruction spans the whole row) → load c reading bytes 192c + 16j (each instruction 192 contiguous bytes): kernel with two dedicated gather waves b64 0.819 → 0.762, b80 1.000 → 0.938, b96 1.114 → 1.042, b112 1.488–1.500 → 1.392–1.401 ms; kernel whose six waves all gather, b8–b56: flat (96-head MLA decode, fp8 KV, page size 1)
- E43 [2026-10, gfx950, FlyDSL 0.3.2, N=3 pairs, ablation ladder on the per-kernel CUDA-graph timer, noise floor 0.06%] producer with the merge fused (sc1 partial stores, one flag per workgroup holding `dispatch.id` xor `queue.ptr`, one wave polling the row's flags by ballot with `s_sleep`, an unbounded loop, no fences; one CTA per CU over 256 CUs) against producer + combine: +1.49% (time without over time with; one-sided 95% bounds +1.46…+1.53%), 8 of 9 cases faster; b8 (32 per row) +3.70%, b16 (16) +2.03%, b12 (21–22) −0.67% (same kernel family as E42)
- E44 [2026-10, gfx950, FlyDSL 0.3.2, N=1 for the skip (the run's bench harness, warmup 3, 20 iterations), 3 pairs for the staging (ablation ladder on the per-kernel CUDA-graph timer, noise floor 0.06%)] partial stores skipped (outputs wrong): 1.2841 against 1.3442 ms summed over 9 batches; bf16 partials staged in LDS (16 B chunks XOR-swizzled by head) and copied out 16 B per lane contiguous across lanes, in place of 8 B per lane into head rows 1 KB apart: +1.84% (+1.78…+1.91%), per case +0.80% (b60) to +3.54% (b8), 9 of 9 faster (same kernel family as E42)
- E57 [2026-11, gfx950 (MI355X), HIP 7.15, N=8, shuffled arms, in-kernel time, paired ratios, A-vs-A 1.46%] random 576 B rows gathered as 3 × 16 B loads by 12 lanes, lane j at byte 192c + 16j against per-lane 48 B chunks: 2 waves per CU, 2 groups of rows in flight 0.968 (about 4.0 TB/s), 4 groups 0.996; 6 waves 0.997 and 1.005 (about 6.0 TB/s) (HIP microbenchmark)
- E59 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] tiles of 32 tokens per split pinned to 2 / 4 / 8 / 16, tile and warps as the kernel's table gives them, every arm within 6 dB of the reference SNR: batch 1 best 2 tiles (12.740 µs; 4 / 8 / 16 tiles 1.190 / 1.703 / 2.854×), batch 8 best 4 (23.450 µs; 2 / 8 / 16 1.123 / 1.210 / 1.757×), batch 32 best 8 (55.703 µs; 2 / 4 / 16 1.288 / 1.123 / 1.251×), batch 64 best 16 (95.973 µs; 2 / 4 / 8 1.273 / 1.116 / 1.082×), batch 96 best 8 (157.710 µs; 16 tiles 171.409 µs, 1.087×; 4 tiles 167.841 µs; 2 tiles 1.123× of 16); control 1.0015 (Triton paged GQA decode, 16 query / 2 KV heads, head_dim 64, block 16, up to 2048 blocks a sequence) check: checks/attention__split_kv__00_route_here_when/check_1.py
- E60 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] combine body (two combines − one, summed kernel time) 5.36 / 6.46 / 7.24 / 12.33 µs and combine share of the call's kernel time 13.1 / 9.3 / 7.1 / 5.1% at batch 8 / 16 / 24 / 60 (32 / 16 / 11 / 4 partials per (row, head)); graph wall per extra combine launch 5.31 µs (batch 8, call 58.9 µs) and 12.94 µs (batch 60, call 258.4 µs); a 1-element `torch.add` graph node 1.0–2.2 µs of wall, varying between runs; combine width, whole call, 1 wave over 4 waves (256 lanes): 1.171 / 1.033 / 1.023 / 0.982 (no difference); 1 wave over 8 waves: 1.154 / 1.010 (no difference) / 0.990 (no difference) / 0.943; 8 waves over 4 waves: 1.015 (no difference) / 1.022 / 1.034 / 1.042; control 1.0004 (FlyDSL dense MLA decode, 96 heads, one query, fp8 KV, page size 1, 23678 keys a row, online merge with waves splitting the partials) check: checks/attention__split_kv__01_1_the_combine_is_a_fixed_cost/check_1.py
- E61 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, graph timer with the cache flushed, run again on a second GPU] standalone split-KV combine, D 512, bf16 partials, outputs ≥ 40 dB against an fp32 reference; width (512-lane arms split the columns): two-pass 8 waves over 1 wave 0.589 / 0.639 / 0.720 / 1.232 at 16 / 96 / 128 / 1536 (row, head) pairs (32 / 32 / 16 / 32 partials), online 0.818 / 0.801 / 0.842 / 1.553; online 8 waves over two-pass 1 wave 1.587 / 1.515 / 1.466 / 2.598; at 96 pairs × 4 partials all within 0.4% (no difference); column slices over unsliced (one 64-lane wave per workgroup, two-pass), 16 partials, 2 / 4 / 8 slices: 96 workgroups 0.755 / 0.754 / 0.752, 224 0.741 / 0.743 / 0.741, 512 0.713 / 0.721 / 0.811, 1536 0.801 / 0.882 / 1.186, 6144 1.042 / 1.113 / 1.466; 32 partials: 224 0.966 / 0.611 / 0.632, 1536 1.022 / 0.887 / 1.274; 4 partials at 224: 0.999–1.000 (no difference); control 1.0000 (Triton combine written for the test) check: checks/attention__split_kv__01_1_the_combine_is_a_fixed_cost/check_2.py
- E62 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 240 CTAs on 256 CUs, rows × splits 30 × 8 / 40 × 6 / 60 × 4 / 80 × 3 / 120 × 2: producer + combine launch over the bounded-wait in-launch merge (each split its slice, 2000-tick bound) 1.059 / 1.031 / 1.039 / 1.044 / 1.054; last arrival merging all slices over each split merging its slice 1.103 / 1.000 / 1.007 / 1.004 / 1.002 (the last four no difference); control 1.0004 (FlyDSL MLA decode, 5 query rows × 128 heads a sequence, D 512, top-k indices, batch 6–24, one CTA per CU) check: checks/attention__split_kv__02_2_merging_producer_and_combine_a_persist/check_1.py
- E63 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 30 rows × 9 and × 10 splits (270 and 300 CTAs on 256 CUs, one resident per CU): producer + combine launch over the bounded-wait merge 0.819 / 0.704; last arrival merging all over each split its slice 0.966 / 0.859; control 0.9999 (the kernel of E62) check: checks/attention__split_kv__02_2_merging_producer_and_combine_a_persist/check_5.py
- E64 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, bitwise comparison over 4 calls, each after a call on other inputs, run again on a second GPU] partial and LSE stores and loads with aux 16 / 17 / 5 / 0, elements of output + LSE differing from aux 16: 30 × 8 0 / 0 / 322,900 / 334,100; 60 × 4 0 / 0 / 478,500 / 593,500; 40 × 6, 80 × 3, 120 × 2 all 0; 16 against 17 time 0.9985 (no difference); each split merging its slice against the completer merging all: 0 elements at all five; in-launch merge against producer + combine launch: 70 elements (1 bf16 ulp, max 0.0078) at 30 × 8, 0 at the other four; a merge reading partners' max, sum and partials without waiting: 437,800 / 1,093,000 / 198,200 / 1,561,000 / 915,700 elements at 30 × 8 / 40 × 6 / 60 × 4 / 80 × 3 / 120 × 2 (the kernel of E62) check: checks/attention__split_kv__02_2_merging_producer_and_combine_a_persist/check_4.py
- E65 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] bounded wait polling the arrival word with an atomic: no sleep over `s_sleep(8)` 0.995 / 1.001 and over `s_sleep(2)` 0.997 / 1.000 at 30 rows × 8 splits / 120 rows × 2 (all no difference); control 1.0008 (the kernel of E62) check: checks/attention__split_kv__02_2_merging_producer_and_combine_a_persist/check_3.py
- E66 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] split-K + reduce launches against a last-CTA ticket fold (relaxed gpu-scope ticket, no fence) at 1 / 8 / 32 / 128 / 256 tokens (64 / 16 / 8 / 4 / 2 splits a token, 64 / 128 / 256 / 512 / 512 CTAs): pair 11.797 / 15.561 / 20.761 / 35.343 / 55.526 µs, fold 43.641 / 20.188 / 21.460 / 36.626 / 55.532 µs (3.71 / 1.30 / 1.034 / 1.036 / 1.000×); split launch alone 7.456 / 11.184 / 16.276 / 30.792 / 50.712 µs, so the fold's tail 36.18 / 9.00 / 5.18 / 5.84 / 4.82 µs against a reduce launch of 4.34 / 4.38 / 4.48 / 4.55 / 4.81 µs; agent-scope release on the ticket +0.40 / 0.82 / 1.12 / 3.50 / 8.52 µs, release + acquire over relaxed 1.010 (no difference) / 1.052 / 1.094 / 1.173 / 1.198; fold VGPRs 324 / 438 / 440 / 512 (6–8 spills) against the split kernel's 291 / 369 / 369 / 458; control 1.0000 (sglang's Triton split-K sparse-MLA decode and reduce, 16 heads, top-k 2048) check: checks/attention__split_kv__03_3_when_a_last_workgroup_reduces_ticket_l/check_1.py
- E67 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] 8-head DSA decode whose last split merges (batched loads, no fence) at 1 / 8 / 32 / 128 tokens (8 / 8 / 8 / 2 splits, 8 / 64 / 256 / 256 CTAs): 9.112 / 9.624 / 11.945 / 24.156 µs against sglang's Triton split-K + reduce 12.621 / 14.507 / 19.976 / 40.978 µs (1.386 / 1.506 / 1.670 / 1.694×), and with agent-scope release + acquire fences 9.700 / 11.696 / 21.035 / 34.945 µs; its word stored back to zero: 1.020 / 1.013 / 1.002 / 1.000 (no difference); 16-head DSA decode (bounded wait), word not zeroed over zeroed: 1 token (16 splits, 16 CTAs) 8.934 against 8.636 µs, 1.035; 8 / 32 / 128 / 256 tokens 0.999–1.003 (no difference); control 0.9997 (FlyDSL DSA sparse-MLA decodes, top-k 2048) check: checks/attention__split_kv__03_3_when_a_last_workgroup_reduces_ticket_l/check_2.py
- E68 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] same producer, last split to arrive merging the whole row (128 heads × 512) in the launch against a combine launch: 10 rows × 15 splits 45.737 against 41.494 µs (1.106), 30 × 8 66.559 against 63.788 (1.050), 60 × 4 93.130 against 96.326 (0.968), 120 × 2 156.654 against 165.244 (0.948); control 1.0001 (the kernel of E62) check: checks/attention__split_kv__03_3_when_a_last_workgroup_reduces_ticket_l/check_4.py
- E69 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, graph timer with the cache flushed, run again on a second GPU] 256 workgroups (1024 waves) read 64 KiB of `hipMalloc` memory, one atomic at agent scope, then re-read it once / 4 times: relaxed 6.264 / 6.637 µs, with an agent-scope acquire 7.956 / 8.396 µs (+1.69 / 1.76), with an agent-scope release 8.408 / 8.772 µs (+2.14 / 2.13), re-reads bypassing L2 with no fence +0.12 µs; control 1.0004 (Triton probe written for the test) check: checks/attention__split_kv__03_3_when_a_last_workgroup_reduces_ticket_l/check_5.py
- E70 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] per-row chunk sizes over one chunk size for all rows, same grid, at batch 8 / 32 / 64 / 80 / 96 / 112 (256 / 512 / 512 / 768 / 1024 / 1024 CTAs): 1.330 / 1.096 / 1.258 / 1.252 / 1.177 / 1.123; per-row chunks on 2048 CTAs over one chunk size: 2.084 / 1.335 / 1.182 / 1.193 / 1.120 / 1.108; one chunk size, 512 CTAs over 256: 1.208 / 1.065 / 1.003 / 0.988 / 0.984 (the three no difference) / 0.972; every arm within 3 dB of the reference output SNR; control 1.0008 (FlyDSL dense MLA decode, 96 heads, one query, fp8 KV, page size 1, `cache_seqlens` uniform in 1–112431, one resident CTA per CU, 256 CUs) check: checks/attention__split_kv__04_4_grid_size_fill_the_cus_once_with_fat_w/check_1.py
- E71 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] one chunk size, total work fixed, at batch 8 / 32 / 112: 279 CTAs over 256 1.634 / 1.645 / 1.826, 320 over 256 1.481 / 1.464 / 1.499, 279 over 241 1.612 / 1.601 / 1.752; 527 over 512 1.004 (no difference) / 1.338 / 1.184; control 0.9997 (the kernel of E70) check: checks/attention__split_kv__04_4_grid_size_fill_the_cus_once_with_fat_w/check_2.py
- E72 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, graph timer with the cache flushed, run again on a second GPU] `BLOCK_K` and `kv_splits` pinned, every arm 51–53 dB SNR against an fp32 reference: 64 × 16 splits (2 tiles a split) over 64 × 32 splits (1 tile) 0.800 / 0.761 / 0.759 / 0.762 at 6 queries top-k 2048 (96 → 192 CTAs; 17.1 against 13.7 µs) / 1 query top-k 2048 / 6 queries top-k 512 / 1 query top-k 512, and 1.166 at 32 queries top-k 2048 (512 → 1024 CTAs); 32 × 32 (2 tiles) over 64 × 32 (1 tile) at the same CTAs 0.878 / 0.870 / 0.865 / 0.860, and 0.939 at 32 queries; 32 × 32 over 64 × 16 1.098 / 1.142 / 1.139 / 1.129, and 0.805 at 32 queries; num_warps 4 over 8 at 16 and 32 splits 0.998 / 1.006 (no difference); control 1.0012 (aiter's Gluon split-K sparse-MLA decode, bf16, 8 heads) check: checks/attention__split_kv__05_5_split_rules/check_1.py
- E73 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, graph timer with the cache flushed, run again on a second GPU] 32 splits × `BLOCK_K` 64: 2048 keys over 2053 / 2112 keys (1 → 2 tiles a split) 1.246 / 1.261 at 1 query, 1.260 / 1.263 at 2, 1.276 / 1.287 at 32; 8 splits, 4 → 5 tiles: 1.142 / 1.142; 2047 against 2048 and 2049 / 2111 against 2112: 0.994–1.007 (no difference); control 1.0054 (the kernel of E72) check: checks/attention__split_kv__05_5_split_rules/check_2.py
- E74 [2026-11, gfx950 (MI355X), Triton 3.8.0 (Gluon), N=3, graph timer with the cache flushed, run again on a second GPU] KV split with disjoint columns over no split, outputs bit-identical: 33 rows × 156001 keys at 8 / 16 / 32 / 48 splits (1.03 / 2.06 / 4.12 / 6.19 workgroups a CU) 7.56 / 13.23 / 14.67 / 16.05× (882 → 60 / 55 µs at 32 / 48); 1 row at 32 / 256 / 1024 splits 28.8 / 119.0 / 132.2× (7.4 µs at 1024); 4 rows at 32 / 256 27.4 / 57.9×; 33 rows × 16384 keys at 8 / 32 6.2 / 8.8×; 256 rows × 65536 keys at 4 2.8×; one split per 16384 keys: 1 row × 156001 keys 10 splits 100.6 µs, 4 rows 92.1 µs against 15.3 at 256, 33 rows 99.0 against 55.0 at 48, 33 rows × 16384 keys 1 split 96.4 against 11.0 at 32, 256 rows × 65536 keys 4 splits 143.7 µs (its best); control 0.9998 (aiter's Gluon fp8 MQA logits, 32 heads × 128, 2 waves a workgroup) check: checks/attention__split_kv__05_5_split_rules/check_3.py
- E75 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] call time against bytes billed at 5 × 128 B per 576 B row, over 18 / 30 / 48 / 64 / 78 tokens (8 / 8 / 4 / 4 / 2 splits): 6.067 µs + bytes / 7.173 TB/s; a plain Triton gather of the same rows 1.917 µs + bytes / 6.997 TB/s; a contiguous read of 576 B rows with the same code 5.716 TB/s; calls 9.32 / 10.77 / 12.28 / 15.36 / 18.71 / 22.06 / 28.89 / 49.46 µs at 8 / 18 / 30 / 48 / 64 / 78 / 128 / 256 tokens; real-chunk sweeps with the grid fixed (the rest out of range): no-real-chunk intercepts 8.92 / 9.10 / 12.77 / 13.14 µs and slopes 1.47 / 1.63 / 0.86 / 1.28 ns per tile at 18 / 30 / 48 / 64 tokens, 18 tokens 9.509 / 9.494 µs and 30 tokens 10.17 / 10.20 µs at 1/4 and 2/4 real chunks; bytes / 8 TB/s (data-sheet HBM peak) under the call by 13% (256 tokens) to 80% (8 tokens); control 1.0002 (FlyDSL 16-head DSA sparse-MLA decode, top-k 2048, fp8 KV, merge in the launch) check: checks/attention__split_kv__06_6_price_the_producer/check_1.py
- E76 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] one chunk size, total work fixed, 256 / 512 / 768 / 1024 CTAs (1 / 2 / 3 / 4 a CU, one resident): combine (call − producer) 7.29 / 12.94 / 19.07 / 24.19 µs at batch 8 and 7.66 / 10.73 / 14.90 / 20.45 µs at batch 32; combine of 512 over 256 partials 1.765 / 1.433 and of 1024 over 512 1.887 / 1.959 at batch 8 / 32; producer 512 over 256 CTAs 1.167 / 1.056 / 0.973 and 1024 over 512 1.292 / 1.099 / 1.015 (no difference) at batch 8 / 32 / 112; producer + combine 512 over 256 1.207 / 1.064 / 0.973 and 1024 over 512 1.351 / 1.125 / 1.016 (no difference); producer 101.3 / 118.3 / 152.8 µs at batch 8 for 256 / 512 / 1024 CTAs; control 1.0005 (the kernel of E70) check: checks/attention__split_kv__04_4_grid_size_fill_the_cus_once_with_fat_w/check_3.py
- E77 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] call with its bf16 partial stores over the same call with them skipped (outputs wrong): 1.008 / 1.011 / 1.021 / 1.007 / 1.008 at 8 / 18 / 48 / 78 / 128 tokens (16 / 8 / 4 / 2 / 2 splits; all but 48 tokens no difference); every P·V MFMA issued four times into the same accumulator (16 → 64 per wave per chunk, no extra traffic, output 4× the delivered one) over once: 1.059 / 1.114 / 1.136 / 1.149 / 1.054 / 1.038 at 8 / 18 / 48 / 78 / 128 / 256 tokens (256 tokens: 1 split); calls 9.37 / 10.78 / 15.35 / 21.78 / 28.91 / 49.43 µs; control 0.9995 (the kernel of E75) check: checks/attention__split_kv__06_6_price_the_producer/check_3.py
- E78 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, run again on a second GPU] bf16 partials stored as two 8 B stores per lane over one 16 B store per lane, contiguous across the 16 lanes of a head, same addresses: 0.994 / 0.997 / 0.998 / 0.997 / 0.999 at 8 / 18 / 48 / 78 / 128 tokens (all no difference); control 1.0005 (the kernel of E75) check: checks/attention__split_kv__06_6_price_the_producer/check_4.py
