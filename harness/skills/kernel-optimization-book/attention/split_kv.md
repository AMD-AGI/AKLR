---
title: "Attention with few query rows per head — split-KV grids, the combine, merging them, and pricing gathers"
kind: topic
lever: attn_split_kv
ops: [attention, mla, indexer_logits]
gens: [gfx950]
dtypes: [bf16, fp8]
regimes: [few query rows, long KV, split-kv, mla, sparse, paged]
flydsl: 0.3.2
basis: measured N=3 (graph timer with the cache flushed, every check run again on a second GPU; E61 N=2); §2 column length, §6 gather bound, §7, §8 and Unverified records rest on field records, each with its N under Evidence
sources:
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_gfx950.py:1010
  - ROCm/FlyDSL@dd8373349:kernels/attention/mla_fwd_decode.py:63
  - cases/dsa_sparse_mla_16_heads.md
  - cases/dsa_sparse_mla_8_heads.md
  - cases/dsa_sparse_mla_gluon.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fp8_paged_mqa_logits_32_heads.md
  - cases/gated_attention_gluon.md
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_sparse_fp8_kv_pool.md
  - cases/mla_varlen_many_query_rows.md
---

# Split KV for few query rows per head

> With few query rows per head against a long KV (one query token per sequence, or a few, as in decode), the
> grid comes from splitting the KV range: a producer writes one
> partial output and LSE per split, and a combine merges them. FlyDSL's forward does this with a second
> launch (`flash_attn_gfx950.py:1010-1016`); its MLA decode takes the partial buffers as arguments
> (`mla_fwd_decode.py:63-64`). The rules below are general; constants from one model's shapes are left out.
>
> Numbers marked `*(field, E<n>)*` are measured values; their conditions are listed under Evidence at the end.
> Use them for direction and order of magnitude, not as targets.
> Kernel deltas are time (negative = faster); decode-step benchmark deltas are score (positive = better).

## Route here when
- An attention call with few query rows per head is a producer plus a combine, and the pair is a visible share of
  the step.
- You choose the number of splits, tiles per workgroup, or the combine's grid.
- You want to merge the combine into the producer.
- A kernel that gathers KV rows (sparse/top-k indices or a paged pool) does not respond to compute-side changes.

**Somewhere else if:** timing kernels of a few µs → `measurement.md`; XCD order of the
combine → `grid_dispatch.md` §3; GEMM-side split-K → `../gemm/small_m.md` §4.

## 1. The combine is a fixed cost
- A graph node costs about 1–2 µs of wall (a 1-element `torch.add`: 1.0–2.2 µs per node, varying between runs).
  Whether the combine is that fixed cost or real work depends on how much it merges. On a FlyDSL dense MLA decode
  (96 heads, one query, fp8 KV, page size 1, 23678 keys a row, 4–32 partials per (row, head)) the combine's body was
  5.4 µs at batch 8 and 12.3 µs at batch 60, and one more launch of it in the graph added the same 5.3 / 12.9 µs of
  wall: no dispatch showed on top of the body. Its share of the call's kernel time fell with the batch: 13.1% at
  batch 8, 9.3% at 16, 7.1% at 24, 5.1% at 60 *(field, E60)*. Merging it into the producer saves at most that body.
- An empty kernel's duration is not what removing a launch saves: the producer's tail was overlapped by the next
  launch. Price a merge by launching the combine one extra time in the stream and reading the increase of the total
  (`../gemm/attribution.md` §3).
- Merge two-pass, and size the combine's workgroup by how many CUs its grid leaves idle; number its workgroups like
  the producer's ownership (`grid_dispatch.md` §3). In a standalone Triton combine (D 512, bf16 partials), reducing
  the LSE column first (two-pass weights) beat a running-max (online) merge at every width: the online merge on
  512 lanes took 1.47–1.59× the time of the two-pass merge on one wave at 16–128 (row, head) pairs × 16–32
  partials, 2.6× at 1536 pairs; at 4 partials there was no difference *(field, E61)*. What decides the width is
  workgroups against the 256 CUs: with 16–128 (row, head) workgroups, 512 lanes splitting the columns took 28–41%
  less time than one wave (two-pass); at 1536 (6 per CU) one wave took 19% less (two-pass) and 36% less (online)
  *(field, E61)*. One wave per workgroup (`../gemm/grid_pricing.md` §2) pays once the (row, head) pairs alone fill
  the CUs. Two-pass against online was timed in that standalone Triton combine only. In a FlyDSL combine behind its
  producer (next bullet, an online merge) the two were not raced: start two-pass and time both there.
- On the MLA decode above (online merge, waves splitting the partials), one 64-lane wave per (row, head) made the
  whole call 17% slower than 256 lanes at 32 partials (batch 8, 768 pairs); at 16 and 11 partials the gap was 3.3%
  and 2.3%, a gain this small can differ by GPU and is to be timed at the reader's own shape; at 4 partials (batch
  60) one wave made no difference against 256 lanes and was 5.7% faster than 512. 256 lanes beat 512 by 2.2–4.2% at
  batch 16–60 and made no difference at 8 *(field, E60)*: small gains, which can differ by GPU and are to be timed at
  the reader's own shape before they are relied on.
- Too few combine workgroups: split the value dimension into disjoint column slices, each its own workgroup
  (bit-identical). Each slice recomputes the split weights from the LSE column. In a standalone Triton combine
  (D 512, two-pass, one wave per workgroup) with 16 partials, 2–8 slices took 19–29% off at 96–512 unsliced
  workgroups and 2–4 slices 12–20% at 1536; with 32 partials at 224, 4 and 8 slices took 37–39% off and 2 slices
  3.4% (small: time it at your shape). The gain reverses as the total grid grows: 8 slices of 1536 (12288
  workgroups, 48 per CU) cost 19–27% more, and at 6144 unsliced workgroups 2 / 4 / 8 slices cost 4% / 11% / 47%
  more (the 4% is small enough to differ by GPU). With 4 partials slicing made no difference (224 workgroups)
  *(field, E61)*. Keep unsliced × slices at or under 6144 workgroups (24 per CU on 256 CUs), the largest total
  that gained; every arm at 12288 lost. Re-measure behind your producer.

## 2. Merging producer and combine: a persistent, cooperative rendezvous
The merged form that paid has every producer workgroup of a row publish, wait at a rendezvous and then merge its
own share. On a FlyDSL MLA decode (5 query rows × 128 heads per sequence, top-k indices, D 512, one CTA per CU on
256 CUs) the bounded-wait merge in the producer launch was 3.1–5.9% faster than the same producer plus a combine
launch at 240 CTAs (30–120 rows × 2–8 splits) *(field, E62)*: a small gain, which can differ by GPU and is to be
timed at the reader's own shape. Past the CU count it lost: at 270 and 300 CTAs the merged call took 22% and 42%
more time than producer plus combine *(field, E63)*. A wait with no way out is right only while every workgroup it
waits for is resident (Opening window below), which a kernel cannot promise: a deployment may run it on a stream
limited to part of the CUs or beside another kernel. So every wait on another workgroup is bounded, and a workgroup
that times out hands its share to the last workgroup to arrive (Bounded wait, below); one that gives up and merges
anyway merges with partials missing. Two forms need no wait at all: the separate combine (§1), and the last
workgroup to arrive on an atomic counter doing the merge (§3 prices that here). The steps below describe the
rendezvous as existing kernels write it.
1. Write the partials and LSE as write-through stores that are visible across XCDs (`SC1` = aux value 16,
   device scope, is enough across XCDs; values 16 and 17 were both bitwise clean, at the same cost. `0x11` adds
   `SC0`, i.e. system scope. DLC (value 4) and SC0 give no cross-XCD visibility: value 5 (SC0|DLC) failed exactly
   where no bits did, 0.32–0.59 million wrong elements over 4 calls at 8 and 4 splits a row, and nothing at 6, 3
   and 2 *(field, E64)*, so one passing split count does not validate a cache policy). The write-through is the
   release; add no fence on the writing side, but read the partials and LSE with `SC1` loads too (or after an
   agent-scope acquire, at §3's price): a plain load of a line the CU had read earlier in the launch can return the
   previous launch's value.
2. Every wave waits `vmcnt(0)`, then a workgroup barrier (`s_waitcnt` covers only its own wave).
3. One thread per workgroup arrives on a per-row sense-reversing counter: the master adds
   `SENSE − (n − 1)` with `SENSE = −(1 << 31)`, the others add 1, so each launch adds exactly `SENSE` and
   graph replays need no reset. Give each counter its own 128 B line.
4. After the rendezvous, all `waves × n_groups` waves of the row share the reduce in round-robin.

**Opening window, both required.**
- Residency: `rows × n_groups ≤ num_cu`. The rendezvous ends only if all splits of a row are resident
  at once; at most one workgroup per CU guarantees it only while the kernel has every CU to itself. A stream
  limited to part of the CUs, or another kernel holding CUs, breaks it as a grid larger than the CUs does: on the
  MLA decode above, the bounded-wait merge was 5.9% faster than a combine launch at 240 CTAs (30 rows × 8 splits)
  and 22% and 42% slower at 270 and 300 CTAs (30 rows × 9 and 10 splits) *(field, E62, E63)*. A counter cannot
  record a share given up: use Bounded wait's arrival word (below), so that a broken assumption costs time, not a
  hung device or a wrong answer.
- Column length: the merged kernel opened for `2 ≤ n_groups ≤ 16` on one shared counter; the cap rests on one
  shape, its cause not isolated: *(field, E6)* 32 workgroups on one counter: +3.25%.
  *(field, E43)* With one launch-tagged flag per workgroup polled by one
  wave, 32 per row: −3.6% against producer + combine; 16: −2.0%; 21–22: +0.7%. The residency rule is unchanged.
  That kernel's tag, `dispatch.id` xor `queue.ptr`, can repeat; do not copy it (§3 gives one whose kept bits depend
  on every low bit of both inputs).

Against two kernels the merge saved 3.1–5.9% at 30–120 rows × 2–8 splits *(field, E62)*, small enough to differ by
GPU and to be timed at the reader's own shape. Its outputs equalled the
two-launch path bit for bit at 2–6 splits, and 70 elements (1 bf16 ulp) apart at 8 splits *(field, E64)*: the
merge's reduction order can differ from the combine's, so compare bitwise only where both merge in the same order,
and otherwise hold the merged form to the combine's SNR.

The poll: make the polled load atomic or volatile; a plain load in a store-free loop is loop-invariant to LLVM
and gets hoisted. In a bounded wait that polls with an atomic, a sleep in the loop made no difference: neither
`s_sleep(8)` nor `s_sleep(2)` changed the time against no sleep on the MLA decode at 30 rows × 8 splits and
120 rows × 2 *(field, E65)*.

**Bounded wait.** Each split publishes its partial, waits `vmcnt(0)`, and sets its bit in an arrival word tagged
with the launch (§3's word and tag). The split whose bit completes the mask merges its own share of the output;
every other split waits by wall clock (`s_memrealtime`, 100 MHz) until the mask is complete or its own bit is gone,
which means the completing split has already stored zero (§3), then merges its own share. A split whose wait runs
out sets an abandon bit with a compare-swap, unless the word changed meanwhile, and leaves; the split that completes
the mask also merges every abandoned share. A waiter that took a zero word for an empty mask would wait out its
bound and abandon a share nobody merges. No split depends on one that is not running, and
each share is merged by exactly one split, in split order, so the output bits do not depend on who merged: on the
MLA decode the outputs were the same bits whether each split or the completer merged the shares, at 30–120 rows ×
2–8 splits *(field, E64)*.
- Each split merging its own 1/S slice of the 512 output columns, against the last split to arrive merging all of
  them: on the MLA decode, 10.3% faster at 30 rows × 8 splits and no difference at 2–6 splits (40–120 rows), all
  at 240 CTAs *(field, E62)*; past the CUs the last-arrival merge was faster, by 14% at 300 CTAs and by 3.4% at 270,
  a gap small enough to differ by GPU *(field, E63)*. At 8 splits that kernel also switches to every thread
  publishing the whole partial, so the split count and the publish scheme change together there. Merge per-split
  slices at 8 splits a row with the row resident, the one such place measured; at 2–6 splits the simpler
  last-arrival merge costs nothing. The 16-head DSA decode does the same; its case
  is [dsa_sparse_mla_16_heads.md](../cases/dsa_sparse_mla_16_heads.md).
- A 64-head DSA decode merges each split's share in the producer launch the same way, wave 0 polling per-split
  flags by ballot with the same bound; its tag is weaker than §3's. On the MLA decode the two-launch form took
  3.1–5.9% more time than the in-launch merge at 30–120 rows × 2–8 splits (240 CTAs on 256 CUs) *(field, E62)*:
  a gain this small can differ by GPU, so time it at your shape before relying on it.
- **A waiter reads its partners' maxima, sums and partials after its wait, never before.** A load issued ahead of
  the wait returns the partner's stale words: on the MLA decode a merge that read them without waiting returned
  0.20–1.56 million wrong elements over 4 calls at every split count tested (2–8 splits, 30–120 rows)
  *(field, E64)*. A load the compiler hoists above the poll's atomic is the same bug.

## 3. When a "last workgroup reduces" ticket loses
- **Parallelism collapses with the splits per row.** Only the last arrival knows all splits are in, so the reduce
  of a row runs in one workgroup; where that reduce is a loop of dependent loads over the splits, its tail grows by
  about one memory round trip per split. On sglang's Triton split-K DSA decode (16 heads, top-k 2048), the last-CTA
  ticket fold's tail over the split launch alone was 36.2 µs at 64 splits a row (about 0.56 µs per split), 9.0 at
  16, 5.2 at 8, 5.8 at 4 and 4.8 at 2, against 4.3–4.8 µs for the separate reduce launch it replaced. The fold took
  3.71× the time of split + reduce at 64 splits (1 token, 64 CTAs) and 1.30× at 16 (8 tokens), 3.4% and 3.6% more
  at 8 and 4 splits (32 and 128 tokens; small, can differ by GPU), and made no difference at 2 (256 tokens)
  *(field, E66)*. On the FlyDSL MLA decode of §2 (5 query rows × 128 heads, D 512) the last arrival merging the
  whole row took 10.5% more time than a combine launch at 15 splits and 5.0% at 8, 3.2% less at 4 (small, can differ
  by GPU) and 5.2% less at 2, all at 10–120 rows on 256 CUs *(field, E68)*. What decides is the splits per row
  times the round trip, not rows against CUs: at 15–64 splits a row keep a separate reduce or let every split
  merge a slice (§2); at 8 the fold lost 3.4–5.0% on both kernels; at 4 the two kernels moved in opposite
  directions by small gaps, so time both on yours; at 2 the fold tied or won.
- **The producer pays for the reduce.** The reduce's live registers sit on the whole producer, and the
  tail that the next launch used to overlap is now exposed. On the Triton split-K DSA decode, the fold made the
  producer kernel 9.5% slower at 2 splits a row and 5.87× slower at 64 (7.46 → 43.6 µs), and its VGPRs grew
  291 → 324, 369 → 438–440 and 458 → 512 with 6–8 spills *(field, E66)*. Compare the fold with the producer plus
  the separate reduce, not with the producer alone: at 2 splits those made no difference.
- **No agent-scope fence in the epilogue; its price grows with the workgroups that fence at once.** On the Triton
  ticket fold an agent-scope release cost 0.4 µs at 64 CTAs (no difference), 0.8 µs at 128, 1.1 µs at 256 and
  3.5–8.5 µs at 512; with the acquire as well the fold took 5–20% more time at 128–512 CTAs *(field, E66)*. In a
  FlyDSL 8-head DSA decode whose last split merges, release + acquire fences cost 0.6 µs at 8 workgroups (6%),
  2.1 µs at 64 (22%) and 9.1–10.8 µs at 256 (45–76%) *(field, E67)*. With 256 workgroups (1024 waves) fencing at
  once before re-reading 64 KiB of `hipMalloc` memory, an acquire cost 1.7 µs and a release 2.1 µs, in Triton
  *(field, E69)*. Get cross-CU visibility from per-instruction scope bits (§2 step 1) and a relaxed atomic.
- Where thousands of output tiles reduce in parallel (the dQ partials of the gradient kernels), the same pattern also
  lost to a separate reduce kernel (`gradients.md` §6).
- **The losses above are conditional.** They came from a row's reduce running as a loop of dependent memory round
  trips in one workgroup, or from the reduce's registers on the producer *(field, E66)*. An 8-head FlyDSL DSA
  decode at 8 splits per token up to 32 tokens and 2 at 128, one workgroup per CU, merges each (token, wave) in the
  last split to arrive with every load of the merge in one batch and no fence; sglang's two-launch Triton split-K
  decode took 1.39–1.69× its time at 1–128 tokens (8 heads, top-k 2048), though the producers differ, so its merge
  is not measured apart (`../cases/dsa_sparse_mla_8_heads.md`) *(field, E67)*. With one producer and two epilogues
  the last-arrival merge won at 2–4 splits a row and lost at 8–15 (above, *(field, E68)*).
- **Arrival words, so the host zeroes nothing.** One 64-bit word per (row, wave) on its own 128 B line: a
  low-bit mask of the splits that published, a launch tag above it. A split reads the word before its
  partial stores; if it carries this launch's tag and every other bit, the split merges without publishing.
  Otherwise it waits `vmcnt(0)` and ORs (tag | its bit) with an atomic that returns the old word, and the OR that
  completes the mask merges. A word with another launch's tag is claimed by a compare-swap from the value read; if
  the swap fails, a partner claimed it first and the split ORs as above (with 2 splits it merges at once when the
  returned word already holds the partner's bit). A word left with the previous launch's full mask sends every
  split down the compare-swap path, one more round trip each time: the split that completes the mask should store
  zero once it has merged, so that the next launch ORs into a zero word, and a waiter must then take its own bit's
  absence as completion (§2, Bounded wait). On a 16-head FlyDSL DSA decode, storing the word back to zero took 3.4%
  off at 1 token (16 splits, 16 CTAs, 8.6 µs), a gain small enough to differ by GPU, and made no difference at
  8–256 tokens *(field, E67)*; timed on the op alone, where nothing else writes the word between calls. Inside a
  model's graph another kernel may, and the compare-swap path returns. Zeroing pays only where a split that reads
  a zero word ORs into it: the 8-head kernel claims every untagged word, zero included, by compare-swap, and
  zeroing there made no difference at 1–128 tokens *(field, E67)*.
- **The tag: the low bits of `dispatch.id` · H1 + queue address · H2, with H1 and H2 odd.** A change in the kept
  low bits of either input alone changes it, one queue repeats a tag only after 2^(tag bits) dispatches, and queues
  at addresses a and b collide only when their dispatch ids differ by (b − a) · H2 · H1⁻¹: one pseudo-random
  distance per pair, 0 only when the addresses are equal. An XOR tag collides whenever d1 ⊕ d2 = a ⊕ b, even at
  full width, which for queues at nearby addresses is a short, reachable distance; cutting a rotated XOR to fewer
  bits drops address bits outright; and a 32-bit tag repeats on one queue whatever it hashes. This replaces the
  32-bit `dispatch.id` xor `queue.ptr` tag that `../gemm/wait_free_fold.md` and `../gemm/small_m.md` §4 reject.
  What remains: a cross-queue collision, or a leftover word equal to the tag, makes a split merge early, and the
  output is wrong without any error. Tests and open questions: `../cases/dsa_sparse_mla_8_heads.md`.

## 4. Grid size: fill the CUs once, with fat workgroups
- **Ragged groups.** Allow any `n_groups` with `ceil(n_tiles / n_groups)` tiles per workgroup; in the last
  round, point the short groups' index rows at −1 so the existing padding mask makes them −inf. P = 0 and
  the rescale factor is 1, so accumulators, running max and LSE are bit-identical. Cost: one compare and
  two selects.
- **Rows of unequal length, known only on the device: size the chunks from the batch's summed steps, one chunk
  size for all rows**, not per row. Its limit is the exact even split of the summed steps over `num_cu` persistent
  CTAs: one partial per row segment, merged in CTA order; each CTA sums the rows' block counts itself and takes the
  equal share `[i·B/NCTA, (i+1)·B/NCTA)`. On a FlyDSL dense fp8 MLA decode (96 heads, one query, page size 1,
  lengths uniform in 1–112431, one resident CTA per CU on 256 CUs), one chunk size took 9–25% off per-row chunk
  sizes on the same grid at batch 8–112, and 10–52% off a 2048-CTA grid of per-row chunks *(field, E70)*. The CTA
  count is a separate choice: two rounds (512 CTAs) took 21% more time than one (256) at batch 8 and 6.5% more at
  batch 32, made no difference at batch 64–96, and took 2.8% less at batch 112, a gap small enough to differ by GPU
  *(field, E70)*. From 64 rows up, race one round against two on your kernel.
- **One workgroup per CU is a cliff.** A grid just above a whole round (`num_cu` × resident CTAs per CU) puts a
  second, nearly empty round on the wall. On that MLA decode (one resident CTA per CU), 279 and 320 CTAs (1.09 and
  1.25 per CU) took 1.46–1.83× the time of 256 at batch 8, 32 and 112, and 1.60–1.75× the time of 241 (0.94 per CU)
  *(field, E71)*. Choose grids of whole rounds, and measure both sides of each, unless a second resident workgroup
  raises the CU's throughput. Take the largest whole-round grid `≤ num_cu` as the first candidate, and race it
  against two rounds (above).
- **Each further whole round is a cliff too.** One CTA past `num_cu` × resident × rounds adds a nearly empty
  round: on that MLA decode 512 → 527 CTAs took 34% more time at batch 32 and 18% more at batch 112. At batch 8,
  where the common chunk size left fewer than 512 chunks and the CTAs past the chunk count exit at once, it made no
  difference *(field, E71)*. Count the CTAs that carry work, and read the kernel's residency (LDS, VGPRs) before
  choosing the grid.
- **Attribute grid shape only at fixed total work, and judge it on producer plus combine.** A sweep over sequence
  length mixes partly filled rounds into the comparison; hold the batch and inputs fixed and change only the CTAs.
  More CTAs mean more partials, and the combine grows about linearly with them: on the dense fp8 MLA decode above
  (one resident CTA per CU, 256 CUs) it took 7.3 / 12.9 / 19.1 / 24.2 µs for 256 / 512 / 768 / 1024 partials at
  batch 8, 1.43–1.96× per doubling of the partials at batch 8 and 32 *(field, E76)*. The producer is not free
  either: two rounds cost it 17% at batch 8 and 5.5% at batch 32, four rounds another 29% and 10%, and the call
  (producer plus combine) 21% / 35% and 6.4% / 13%. At batch 112 two rounds took 2.7% less time than one, for the
  producer and for the call, a gap small enough to differ by GPU, and four rounds made no difference against two
  *(field, E76)*. Measure both parts at your batch.

## 5. Split rules
- **The fastest split size depends on the batch, and not monotonically.** On a Triton paged GQA decode (16 query /
  2 KV heads, head_dim 64, block 16, contexts up to 32k tokens; 32-token tiles and warps pinned), the fastest
  number of tiles per split was 2 at batch 1, 4 at 8, 8 at 32, 16 at 64 and 8 again at 96; the wrong one cost
  8–185% (batch 1: 16 tiles 36.4 µs against 2 tiles 12.7 µs), and at batch 96 the 16 tiles that won at 64 took
  8.7% more time than 8 (171.4 against 157.7 µs) *(field, E59)*. Sweep tiles per split at each batch you serve,
  with tile and warps pinned.
- **Tiles per split is not a rule by itself; the CTA count against the 256 CUs decides.** On aiter's Gluon split-K
  sparse-MLA decode (8 heads, top-k 512 and 2048, 1–32 queries), while queries × splits stayed under one CTA per CU
  (4–192 CTAs), doubling the splits down to one 64-key tile per split took 20–24% off (6 queries, top-k 2048:
  16 splits of 2 tiles 17.1 µs, 32 splits of 1 tile 13.7 µs), and at a fixed CTA count one 64-key tile per split
  took 12–14% less time than two 32-key tiles *(field, E72)*. Past one CTA per CU it reversed: at 32 queries,
  16 splits of 2 tiles (512 CTAs) were 14% faster than 32 splits of 1 tile (1024 CTAs), and halving the tile to
  double the splits took 24% more time *(field, E72)*. Race split counts on both sides of one CTA per CU, the tile
  pinned.
- **Tiles per split jump at divisibility boundaries.** `ceil(keys / (splits × BLOCK_K))`, the tiles of the busiest
  split, steps by a whole tile round. On that Gluon decode (32 splits × 64 keys), 2048 → 2053 or 2112 keys (1 → 2
  tiles per split) took 25–29% more time at 1, 2 and 32 queries, and 4 → 5 tiles per split at 8 splits 14% more;
  within a tile count, adding or removing a key made no difference, odd counts included *(field, E73)*. Pick
  splits so the served key count lands just under a multiple of splits × BLOCK_K. An odd key count can still cost
  where the compiler splits the index loads into single dwords: read the load width in your kernel's ISA.
- **An output that is not a reduction splits with zero merge.** Index-score logits `[rows, Skv]` split
  along KV write disjoint column ranges, bit-identical. On aiter's Gluon fp8 MQA logits (32 heads × 128, 2 waves
  per workgroup), 33 rows × 156001 keys ran 7.6× faster than unsplit at 8 splits (1.0 workgroups per CU), 14.7× at
  32 (4.1 per CU) and 16.1× at 48 (6.2 per CU), from 882 to 55 µs; 1 row × 156001 keys ran 119× faster at 256 splits
  (1 per CU) and 132× at 1024 (4 per CU), 7.4 µs *(field, E74)*. Every step up to 6 workgroups per CU still gained
  9–11%: sweep the split count until the keys per split or a launcher switch stops it. That was at 32 heads; where a
  wave keeps the query in registers it loads heads × 128 B before its first key, so the fixed cost of a split grows
  with the heads (estimated): sweep the count again at another head count (`../cases/fp8_paged_mqa_logits.md` §
  Mechanism). One split per 16384 keys is
  far from that: it picks 10 splits for 1 row × 156001 keys (100.6 µs, 13.5× the time at 1024 splits), and 1 split
  for 33 rows × 16384 keys (96.4 against 11.0 µs at 32) *(field, E74)*.
- bf16 partials add merge error; gate every split count on accuracy (`../gemm/small_m.md` §4).
- Changing the reduction order changes bits: compare against a reference whose order is shared by neither
  arm (`correctness.md`).

## 6. Price the producer
- Fit `t ≈ fixed + bytes / bandwidth` per kernel over the shapes you serve, and fit a plain gather of the same rows
  and indices beside it. On a FlyDSL 16-head DSA sparse-MLA decode (top-k 2048, fp8 KV in 576 B rows, merge in the
  launch) the fit over 18–78 tokens was 6.07 µs + bytes / 7.17 TB/s, against 1.92 µs + bytes / 7.00 TB/s for a
  plain Triton gather of the same rows *(field, E75)*. Equal slopes mean the body streams like the gather; what is
  left to buy is the intercept gap, about 4 µs a call (27% of the 15.4 µs call at 48 tokens), not bandwidth. The
  line holds only between split-count changes: at 8 tokens (16 splits) the call read 14% above it, at 128–256
  tokens (2 and 1 split) 7–8% under it. Refit after any change of the split count.
- A grid-fixed sweep of real tiles (padding tiles moving no data) prices a tile's bytes only where padding tiles
  are cheap. On that DSA decode they were not: with every chunk's data removed (out-of-range indices, grid fixed)
  the call still took 8.9–13.1 µs, 72–84% of its full time at 18–64 tokens, the slopes of four sweeps differed
  1.9× (0.86–1.63 ns per tile), and at 18 and 30 tokens the time was flat from 1/4 to 2/4 real chunks
  *(field, E75)*. Read the sweep's intercept first: where it is a large share of the call, the kernel is not
  bytes-bound at that shape and a bytes fit misleads.
- A plain gather with the same row width and index pattern shows what the pattern allows (in Triton, random 512 B
  rows ran 33% faster than rows 4.5 lines wide (576 B), and aligning those did not help *(field, E27)*), but it is
  not a ceiling: a tuned FlyDSL decode producer ran 5.9–9.5% faster than the plain Triton gather built to bound it
  *(field, E28)*.
  - Use the marginal-bandwidth fit above and never HBM peak (`measurement.md` §5): on the DSA decode, bytes / peak
    under-predicted the call by 13% (256 tokens) to 80% (8 tokens). A contiguous stream is not the slope either:
    billed at 5 lines per 576 B row, random gathers whose rows repeat across tokens read 7.0–7.2 TB/s, above the
    5.72 TB/s of a contiguous read with the same code *(field, E75)*, so a "bandwidth" from such a fit is not HBM
    bandwidth.
- **Price the partial write by skipping it** before reworking its layout: a layout change cannot buy more than the
  skip shows. On the 16-head DSA decode above, whose bf16 partials are already stored 16 B per lane, contiguous
  across the lanes of a head, skipping the partial stores (outputs wrong) made no difference at 8, 18, 78 and
  128 tokens (16 / 8 / 2 / 2 splits) and took 2.1% off at 48 tokens (4 splits), a gap small enough to differ by
  GPU *(field, E77)*. Splitting each 16 B store into two 8 B stores made no difference at 8–128 tokens
  *(field, E78)*.
- Before compute-side work, run the compute-additivity probe on the producer (`attribution.md` §9) at each split
  count you serve. On that DSA decode, issuing every P·V MFMA four times into the same accumulator (16 → 64 per
  wave per chunk, no extra traffic) cost 11–15% at 18–78 tokens (8–2 splits), 5.9% at 8 tokens (16 splits),
  5.4% at 128 (2 splits) and 3.8% at 256 (1 split; small, can differ by GPU) *(field, E77)*: where the probe
  costs this much, compute is not hidden under the gathers and compute-side work can pay.

## 7. Gathers: unique lines and the index distribution
- **Under uniform random indices the currency is unique 128 B lines per row (L2 misses).** *(field, E32)* On a
  sparse gather prefill under uniform indices: all rows L2-resident −52.9%, all
  rows MALL-resident only −10.7%, unique lines per row 5 → 3 −27.3%; cutting TCP requests per row 7 → 5
  with unique lines unchanged: +0.9%.
- **Make each gather instruction contiguous across lanes** (lane j at byte 16j of the span), not one contiguous chunk per
  lane: same bytes and lines, fewer lines per instruction. It paid only while the gather was latency-bound, with few
  loads in flight per CU, and was flat at full bandwidth *(field, E57)*. *(field, E41)* With two waves issuing every
  gather: 6–7% less time; with six: flat.
- **A row whose width is not a multiple of 128 B touches an extra line**: lines per row =
  ⌈(phase + width) / 128⌉, so a 4.5-line row starting at phase 0 or 64 always touches 5. Only a layout change
  reduces that, and it must be measured.
  - *(field, E33)* In a gather-latency-bound Triton sparse-MLA prefill kernel whose production indices
    already overlapped heavily, padding rows to whole lines and splitting them into two line-aligned pools were
    all 2–5% slower.
- **Benchmark with production index structure.** *(field, E34)* Adjacent tokens of one request overlapped
  0.69–0.92, different requests 0. With the same 9.4 MB footprint: 12.35 µs for an unstructured
  distribution, 15.44 µs for the production structure. *(field, E35)* An ownership remap that put a
  request's tokens on one XCD measured up to 9% slower (producer alone up to 11%) on uniform random indices
  and 3–9% faster (producer alone 7–15%) on production indices. *(field, E33)* On a Triton sparse-MLA prefill,
  locality headroom of 26–29% seen on uniform sampling did not exist at production overlap. Re-measure ownership
  levers after any layout or grouping change.
- **Check a carried-over patch's enabling condition on today's grid.** *(field, E36)* A remap gated on
  `(rows × n_groups) % 8 == 0` returned early on three of four shapes once groups became ragged. The
  remainder-spreading form (`../gemm/schedule_and_locality.md` §2) needs no gate.
- **Rows that name the same pool pages give a kernel two reads to compare with: compute both before tuning.** A
  kernel that loads a page for every reference to it moves references × page bytes; one that loads each distinct
  page once moves distinct pages × page bytes. Time both as read-only builds on the kernel's own grid, its loads
  kept and its MFMAs and stores dropped. On 32-head fp8 paged-logits probes the per-reference read took 1.38× the
  time of the distinct-page read at 1.69 references per distinct page and 3.77× at 4.67
  (`../cases/fp8_paged_mqa_logits.md` E10). A kernel near its own per-reference read has little left in its body:
  what is left is which bytes it reads, so order the visits for L2 reuse (`grid_dispatch.md` §2) or read each page
  once. A kernel well above it has its time in the body, the grid or what a wave does before its first page.
  Compare the distinct-page read with the call's MFMA time too: where the MFMAs take longer, a kernel that reads
  each page once is bound by compute. The read-only build is a probe, not a bound: re-reads that hit L2 take a
  kernel under its per-reference read.

## 8. Measuring
Time these short producer and combine kernels as graph replays with events, arms interleaved in one process.
*(field, E37)* Between a FlyDSL
decode and a Triton one, a synchronize-bracketed wall carried ~27 µs of constant host time and turned a 16.8% kernel
gap into 38%. Protocol:
`measurement.md`.

## Verify
- Combine numbering matches producer ownership; the combine merges two-pass, and its width and column slices were
  chosen from its workgroups against the CUs (§1).
- No wait on another workgroup is unbounded or merges with partials missing: the merge is a separate combine
  launch, the last workgroup to arrive on an atomic counter (§1, §3), or a bounded wait that hands its share off on
  timeout (§2, Bounded wait); a stress test on streams limited to part of the CUs and beside a second concurrent
  call passes at every size the kernel covers.
- With fat workgroups (§4), the grid is whole rounds of resident CTAs on every scored shape, one round raced
  against two; the split count was raced on both sides of one CTA per CU, the tile pinned (§5); with 1–2 waves per
  workgroup, sweep the grid past 4 workgroups per CU (§5).
- The benchmark's indices reproduce production adjacency.

## Related
`grid_dispatch.md` · `gradients.md` §6 · `measurement.md` ·
`../gemm/small_m.md` · `../gemm/epilogue.md` §5 · `../hardware/gfx950/memory_and_sync.md`

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- §4, on a gather-bound sparse-MLA decode producer: cap tiles per workgroup and fall back to more groups beyond it.
  *(field, E14)* 16 tiles per CTA lost 2–20% where 11 won 8–11%.
- §4, on the same producer: **the wall is the busiest workgroup's real tiles plus its footprint**, not slots per
  workgroup. Padding tiles move no data (the descriptor bound zeroes out-of-range rows) and run on non-critical
  workgroups. *(field, E16)* The first workgroup to carry an extra real tile cost 0.49 µs, each further workgroup
  carrying one 0.18 µs; *(field, E17, E18)* making dead tiles cheaper (smaller redirect window, zero-traffic
  out-of-range rows) lost 1–7%.
- §5, on a Triton split-K decode: **pin every other launch parameter when sweeping splits.** *(field, E23)* A
  launcher heuristic dropped `num_warps` when the split count rose: +21.8%; with `num_warps` pinned the same split
  read −0.4%.
- §4, on a decode producer with two resident CTAs per CU: *(field, E19)* a sequence-length sweep put half-filled
  last rounds up to 11.6% above the line through whole rounds; *(field, E20)* at fixed total work, 1.5 → 3.0 CTA/CU
  bought the producer 0.4% while the combine got 32% slower.
- §6, on a dense fp8 MLA decode: *(field, E44)* skipping the partial write took 4.5% off the call, and staging the
  bf16 partials in LDS to store them 16 B per lane, contiguous across lanes, in place of 8 B per lane into head rows
  1 KB apart, took 0.8–3.4% off.
- §6, on a gather-bound sparse-MLA decode producer: *(field, E30)* waves spent ~54% of their cycles in
  `SQ_WAIT_ANY` and ~20% issuing; *(field, E31)* deeper steady-state gather prefetch lost 4.6–18%: more random
  128 B requests in flight only queued.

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
