---
title: "A split-K fold in which no workgroup waits for another: the last split to arrive folds"
kind: technique
lever: wait_free_split_k_fold
ops: [gemm, grouped_gemm]
dtypes: [bf16]
regimes: ["M 1-512", "M 512-4096 (bf16, N 64-256)", split-k]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (the statements whose Evidence lines end with a check; the others rest on field records, each with its N under Evidence)
sources:
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_small_m_column_strip.md
  - cases/bf16_triton_small_m.md
  - cases/k3_bf16_splitk_narrow_n.md
---

# Wait-free split-K fold

## What it does

A one-launch split-K GEMM has to add the splits' partial tiles. A fold in which an owner split polls flags, or
launch-tagged data, until its partners have published is right only while every workgroup of the launch is
resident at once: when fewer CUs are free (a stream limited to part of the GPU, another kernel holding CUs), the
waiting workgroups hold the slots their partners need, and the fold gives up or hangs. Here no workgroup ever waits.
Each split publishes its partial, counts itself in on an atomic counter for its tile, and the split that finds all
the others already counted does the whole fold; the others exit. A second form has no counter: each split tags what
it publishes with the launch and reads its partners' tags back, and whichever split finds them all folds
(§ Folding without a counter: launch-tagged slots).

## How to write it

Every arrival atomic (add, swap, compare-and-swap, the reset) takes monotonic ordering, and the partial stores and
loads carry the scope bits themselves (`sc0 sc1`, or `sc1`): step 2's `vmcnt(0)` and barrier already order the data
before the arrival. With `acq_rel` on the atomics the compiler puts `buffer_wbl2 sc1` and `buffer_inv sc1` around each
one, and agent-scope fences around the arrival, in place of the scoped stores and loads, cost as much or more. *(field, E25)*
`acq_rel` took 1.77–3.86× the monotonic kernel's time at every place measured, adding 6.3–31.4 µs to 7.9–16.9 µs
kernels: bf16 GEMM N=2048, K=7168, m 21–196 (split 4 and 2); N=256, K=6144, m=512 (7.888 against 30.482 µs) and
m=1024; N=64, K=4096, m=4096. The fences read 24.778 against 7.888 µs at N=256, m=512 and 33.099 against 10.838 at
m=1024. No shape measured was immune.

After its main loop, each split of a one-launch split-K kernel (the code is a bf16 GEMM's, linked under the steps):

1. Each split stores its packed partial into its own plane with `sc0 sc1` (aux 17), which bypasses
   the non-coherent caches so the data meets across XCDs.
2. `s_waitcnt vmcnt(0)` and a barrier: the stores are acknowledged before the split counts in.
3. Thread 0 adds 1 to the tile's counter with an agent-scope atomic add that returns the old count, and passes the
   old count to its workgroup through LDS.
4. The split that read `SPLIT - 1` folds: it loads every other split's plane with `sc0 sc1`, its own load pointed
   out of bounds and dropped, and adds the partials in split order. Its own partial
   comes from its registers after the same packing as the published ones, so the sum is
   bitwise the same whichever split folds.
5. Make the counters valid for this call, in one of four ways (the last three tag the counter word with the launch):
   - Zero them in the call with `torch.zeros` before launching the GEMM. The split that folds also resets its tile's
     counter with an `xchg`, but no later call relies on that reset. This costs a launch per call (Cost and risk).
   - Or tag the counter word with the launch, and allocate it with `torch.empty` beside the partials. On a build of
     the bf16 GEMM with N = K = 6144, thread 0 of each split runs a compare-and-swap loop (`llvm.cmpxchg`, agent
     scope) on a 64-bit word holding `tag << 2 | count`: a word with another tag counts as 0, and the split whose swap
     saw count `SPLIT - 1` under its own tag folds. The tag is a 62-bit hash of the dispatch id and the queue address
     (`dispatch.id · H1 + queue.ptr · H2` with H1 odd, shifted left past the count bits); it must not repeat within a
     queue the way a 32-bit tag does (Cost and risk). The swap is monotonic (above).
   - Or reset a stale word, then add (bf16 GEMM N=64, K=4096, m=4096, split 4). Thread 0 reads its tile's 64-bit
     word before the first DMA. After the main loop, if the word's high 56 bits are not this launch's tag (the
     dispatch id plus the queue pointer times an odd constant), it compare-and-swaps the value it read to
     `tag << 8`; a split that already counted in has changed the word, so that swap fails. Once its partial stores
     are acknowledged it adds 1, and the split that gets back `tag << 8 | S − 1` folds. The reset is what makes
     `torch.empty` scratch safe: *(field, E26)* with the scratch filled with random bytes before each of 40 calls
     alternating two inputs, every output was bitwise equal to the clean one, here and on three other launch-tagged
     forms (N=2048, K=7168, m=56 per-(tile, wave) counter; N=256, K=6144 split-2 exchange at m=512 and split-4
     compare-and-swap chain at m=1024); with the reset removed, every call left all 262,144 outputs unwritten, from
     the first call on.
   - Or, with two splits, exchange instead of count. Once a wave's partial stores are acknowledged, its lane 0 swaps
     the launch tag into that wave's 8-byte word of the tile's 128 B slot; the wave that gets this launch's tag back
     arrives second, swaps a sentinel back for the next launch, and adds its partner's partial to its own, kept in
     registers. *(field, E27)* Against the same kernel with one tagged compare-and-swap word per tile, swapped by
     thread 0 behind a barrier (bf16 GEMM N=256, K=6144, split 2), the exchange was faster at every m measured:
     m=256 7.330 against 8.066 µs, m=512 7.930 against 8.396, m=1024 15.496 against 16.366, m=2048 (64×64 tiles)
     16.252 against 16.816, m=4096 71.283 against 74.193 (128 to 2048 workgroups). The gap is 0.47–0.87 µs a call
     at m ≤ 2048 (2.91 at m=4096), so it weighs most on the shortest kernels: 10.3% at m=256, 3.3% at m=2048. It was
     measured at N=256, K=6144 only, and the exchange needs exactly two splits. Tag with the dispatch id and queue
     bits (Cost and risk).

   The planes sit in the call's own `torch.empty` workspace, written before they are read.

The kernels these forms were measured on are written up as cases: N 6144 × K 16384 (counters zeroed in the call) in
`../cases/bf16_n6144_k16384_counter_fold.md`; N = K = 6144 (a build before its fold moved to a second launch) in
`../cases/bf16_small_m_column_strip.md`; N 64 × K 4096, N 128 × K 6144 and N 256 × K 6144 at m 256–4096 in
`../cases/bf16_k4096_splitk_hgemm.md` (§ N 64–256 at m 256–4096); N 384 and N 2048 × K 7168 in
`../cases/k3_bf16_splitk_narrow_n.md`.

The first four steps on a bf16 GEMM with counters zeroed in the call: the store, the wait and the count are in
`../cases/bf16_n6144_k16384_counter_fold.md` §1, and the fold, in the same kernel, in
`../cases/bf16_n6144_k16384_counter_fold.md` §2.

Not this: an owner split that polls a flag or its partners' planes until they are published. It is right only while
every partner is dispatched before the waiting owners fill the free CUs, which no launch guarantees; a bounded poll
then gives up wrong, an unbounded one hangs. *(field, E28)* A polling split-2 fold (bf16 GEMM N=256, K=6144, m=512,
256 workgroups) whose partners were half the grid (128 workgroups) apart in dispatch order wrote wrong outputs in
every call on streams limited to part of the CUs: about 65,500 of 131,072 on 4 CUs, 115,100–124,100 on 64 and
93,610–113,100 on 128. With each partner 4 workgroups away the same fold stayed bitwise right on all three, so a
masked-stream test of a polling fold shows nothing unless the partners are placed far apart. The wait-free forms
(exchange, compare-and-swap chain, both reset-then-add counters) were bitwise right on the same masks.

In FlyDSL: `../flydsl/gemm.md` § wait_free_fold How to write it.

## Folding without a counter: launch-tagged slots

Each split publishes its partial together with a tag of this launch, waits until its own stores are acknowledged,
then reads every split's tag. A split that finds all of them adds the partials in split order and writes the output.
No counter, atomic or zeroing launch is needed; the scratch is a `torch.empty` per call. Time it against a counter
before choosing it: on the bf16 GEMM N=2048, K=7168 a tagged counter reset once and then counted by one atomic add
was 1.1–4.2% faster than these slots at m 32–128 (What it costs, *(field, E45)*); the slots are for a kernel that
must have no atomics. The fold is right under three conditions, each a risk to keep in view:
- The split whose stores are acknowledged last must see every other split's tag, which rests on each split reading
  only after its own `vmcnt(0)`. *(field, E42)* With that one wait removed, the per-element fold (bf16 GEMM N=384,
  K=7168, split 4) wrote wrong outputs in 165–191 of 600 calls at m=64 (96 workgroups), 0 at m=256 (192) and 0–2
  at m=512 (384); *(field, E43)* the per-wave fold (N=2048, K=7168, split 4, 256 workgroups) in 0 of 600 at m 16, 64
  and 128. A passing stress test does not show the wait is there: read the final ISA for the `s_waitcnt vmcnt(0)`
  between the last publishing store and the first partner load. No test forced the worst interleaving.
- A matching tag is taken as this call's partial. *(field, E44)* On the per-wave fold (N=2048, K=7168, split 4,
  m=16 and 64), scratch words equal to this launch's tag (a fixed tag over 0xFF bytes) made all 4 splits pass the
  check in every (tile, wave) group of every call, 4.00 a group against 1.20–1.47 with the launch tag. The outputs
  were still bitwise right in 200 of 200 calls only because the last split to publish also folded and its write
  landed last, which nothing orders: a correctness test does not catch a tag collision. Keep the tag wide enough
  that no leftover word can equal it (Cost and risk).
- With the tag beside each element, a 16 B store seen half written (new tag, old partial) would fold a stale
  partial. *(field, E42)* With the scratch filled with 0xFF bytes (NaN partials) before every call, the N=384
  per-element fold wrote no wrong output in 1,800 calls at each of m 64, 256 and 512; the ISA does not promise that
  a 16 B store is seen whole. The per-wave layout stores its tag only after its planes are acknowledged, so it does
  not rely on this.

The two layouts:

- **The tag beside every element** (bf16 GEMM N=128, K=6144, m=64 and 128, split 4). Each thread stores one 16 B
  slot per element, the fp32 partial and a 96-bit tag (the dispatch id's two words and the queue pointer's low word),
  with `sc0 sc1`; waits `vmcnt(0)`; loads that element's slot from every split; and writes C if all the tags match.
  One store and one load round per element, with no LDS or barrier in the decision. The N=384 kernel at
  m=256 packs two fp32 partials and a 64-bit tag, `dispatch.id` · H1 + `queue.ptr` · H2, into each 16 B slot, after
  its waves have added their partials through LDS.
- **One tag per (tile, wave) slot** (bf16 GEMM N=2048, K=7168, m 16–128, split 4). Each wave stores its planes with
  `sc0 sc1`, waits `vmcnt(0)`, stores the 64-bit tag `dispatch.id ^ rotl(queue.ptr, 32)` into its own slot, waits
  again, loads the slots of its wave index in every split, makes the result uniform with `readfirstlane`, and folds
  if all match. A wave reads its partners' planes only when it folds, and more than one wave often does:
  *(field, E44)* with the launch tag a (tile, wave) group was folded 1.20 times a call on average at m=16 and 1.47
  at m=64 (up to 3.2 in a call), each fold reading the partner planes again.

The per-wave layout in that kernel, from the store of a wave's summed partials on, is in
`../cases/k3_bf16_splitk_narrow_n.md` §1.

What it costs:

- **Keep the `vmcnt(0)` between the publication and the reads:** removing it wins no time. *(field, E42)* On the
  per-element fold (N=384, K=7168) the build without it read 8.660 against 7.660 µs at m=64, 10.015 against 8.541
  at m=256 and 18.752 against 16.516 at m=512 (13–17% slower); *(field, E43)* on the per-wave fold (N=2048, K=7168)
  7.952 against 7.913 at m=16 and 14.182 against 14.062 at m=128 (no difference), 11.173 against 11.037 at m=64
  (1.5% slower).
- **What the fold costs depends on its layout.** With the tag beside each element every split reads every
  partner's slot, and the peer reads are most of the fold. *(field, E42)* On N=384, K=7168, partials alone /
  published and waited on without peer reads / full fold: 6.240 / 6.524 / 7.660 µs at m=64 (16×64 tiles,
  96 workgroups), 7.256 / 7.708 / 8.541 at m=256 (32×64, 192) and 12.525 / 13.388 / 16.516 at m=512 (384): the peer
  reads 1.14 of a 1.42 µs fold, 0.84 of 1.29 and 3.13 of 3.99 (65–80%). With one tag per (tile, wave) slot only the
  folding wave reads its partners, and publishing costs most. *(field, E43)* On N=2048, K=7168 (256 workgroups):
  6.348 / 7.616 / 7.913 at m=16, 9.164 / 10.610 / 11.037 at m=64 and 11.616 / 13.368 / 14.062 at m=128: the peer
  reads 0.30 of 1.56 µs, 0.44 of 1.87 and 0.70 of 2.44 (19–29%); the `sc0 sc1` plane stores, the two waits and the
  tag store and loads are the rest. Time this ladder on your kernel before working on the reads.
- *(field, E45)* On N=2048, K=7168 (split 4, 256 workgroups) the per-wave slots beat a tagged counter that arrives
  by a compare-and-swap chain at every m measured: 7.908 against 8.888 µs at m=16, 8.845 against 9.583 at m=32,
  10.628 against 11.133 at m=56, 11.015 against 11.486 at m=64, 14.026 against 14.367 at m=126 and 14.071 against
  14.648 at m=128. A tagged counter reset once by compare-and-swap when its tag is stale, then counted by one atomic
  add (a 64-bit word per (tile, wave), the tag in its high 56 bits), beat the slots: 8.762 µs at m=32, 10.394 at
  m=56, 10.784 at m=64, 13.428 at m=126 and 13.716 at m=128; at m=16 (7.959) there was no difference.
- **The peer reads cost more than the arrival on a counter fold.** *(field, E46)* On the reset-then-add counter
  fold (bf16 GEMM N=64, K=4096, split 4, counters 256 B apart), partials alone / planes stored with `sc0 sc1`,
  `vmcnt(0)` and barrier / with the counter round trip, the folder writing only its own partial / full fold:
  6.694 / 7.332 / 7.765 / 8.744 µs at m=2048 (128 workgroups) and 7.895 / 8.777 / 9.408 / 10.418 at m=4096 (256).
  Publication 0.64 and 0.88 µs, arrival 0.43 and 0.63, peer reads 0.98 and 1.01, of a 2.05 and 2.52 µs fold. Time
  the same ladder on your fold before deciding which part to remove.
- **Spacing tiles' counters apart is worth a few percent at most.** *(field, E46)* On the same N=64 fold, counters
  8 B apart (16 tiles to a 128 B line) against 256 B apart: 9.016 against 8.744 µs at m=2048 (3.1% slower) and
  10.500 against 10.418 at m=4096 (no difference); 64 B apart was no different from 256 B at either m (8.680 and
  10.391).

One launch with this fold against the same kernel's path without a split, where it paid and where it did not:

- *(field, E37)* N=2048, K=7168, both arms 256 workgroups: split 4 with per-wave tag slots (16×32 tiles) against the
  whole-K kernel (16×8 tiles, its 4 waves splitting K) lost at m=1 (7.490 against 6.648 µs) and m=8 (7.716 against
  7.172) and won from m=12 (7.816 against 8.075) and at m=16 (7.918 against 8.908). At m=32 and 64 it read 8.862 and
  11.028 µs against 12.096 and 18.540 for the whole-K kernel on 32- and 64-row tiles, a build that kernel does not
  run at those m. The crossover lies between m=8 and m=12 at this N and K; at another shape, time both around m 8–16.
- *(field, E38)* N=384, K=7168, split 4 with per-element tagged slots on 32×64 tiles (192 workgroups at m 140–256,
  384 at m=512) against the whole-K kernel on 16×16 tiles: the split lost while the whole-K grid fits one round of
  256 CUs, at m=140 (216 workgroups: 8.312 against 7.420 µs) and at m=64 (whole K on 8×16 tiles, 192 workgroups:
  5.924 against 7.787 for the split on 16×64 tiles, 96 workgroups). It won once the whole-K grid needs a second
  round: m=196 (312 workgroups) 8.401 against 12.615, m=256 8.539 against 12.948, m=512 16.486 against 19.116.
  Decide by the whole-K
  grid's workgroups against 256 CUs. The grouping of tiles and their splits per XCD sets the size of the gain, and
  the best grouping changes with m: at m=256, 2 × 3 tiles per XCD 8.539 µs against 11.108 for 1 × 6; at m=512,
  2 × 6 15.328 against 16.486 for 4 × 3. Time the groupings at each m.
- *(field, E47)* N=256, K=6144, split across workgroups with a tagged per-wave counter against the same builder
  unsplit, its 4 waves splitting K in the workgroup, on tiles that kernel does not ship at these m: m=256, split 2 on
  32×32 tiles (128 workgroups) 7.408 µs against 6.341 on 16×16 tiles (256); m=512, split 2 on 32×32 8.044 against
  9.156 on 32×16 (256 each); m=1024, split 4 on 64×64 11.052 against 12.212 on 32×32 (256 each); m=2048 20.694 against
  23.416 (512 each). *(field, E46)* N=64, K=4096, split 4 with the reset-then-add counter against the unsplit whole-K
  kernel: m=1024 (split grid 64 workgroups) 8.236 against 5.332 µs, m=2048 (128) 8.744 against 7.074, m=4096 (256)
  10.418 against 14.268, m=8192 (512) 19.064 against 37.820. At these places the split lost while its own grid was
  under 256 workgroups and won once it filled a round of 256 CUs; at N=384 (above) the whole-K grid's rounds decided.
  Time split and unsplit at each m you serve.

What was checked, and what was not, is under Cost and risk.

## When it applies

- Any kernel whose workgroups combine results through global memory: split-K GEMM folds, split-KV attention
  merges, cross-workgroup reductions. This is what correctness requires there; whether a one-launch split pays is a
  separate question, and the fold's split count decides it as much as M: the one split that folds reads the other
  `SPLIT - 1` planes, against the fixed cost of the launches a separate reduce adds. *(field, E39)* On the bf16 GEMM
  N=6144 with counters zeroed in the call (the zero kernel timed with it, 256 workgroups), against a separate
  fixed-order reduce (a sum over the planes and a copy to bf16, two launches) with the same tiles and splits: with
  4 splits the one-launch fold won at K=16384, m=32 36.693 against 39.417 µs, m=64 37.402 against 40.726, m=256
  74.713 against 79.417, and at K=4096, m=64 16.513 against 19.330; with 8 splits on 128×192 tiles at m=128 there was
  no difference at K=16384 (48.043 against 48.311), and at K=4096 (27.174 against 26.792) the two arms were within
  the run-to-run spread. Split-K 1 with the same tile, 32–64 workgroups, read 1.89–3.76× the fold's time (K=16384,
  m=128: 180.471 µs); *(field, E40)* with tiles that fill all 256 CUs it still read 119.921 against 48.533 µs at
  K=16384, m=128, 121.769 against 74.678 at m=256, and 38.822 against 27.268 at K=4096, m=128. For the
  launch-tagged slots on N 384–2048, see § Folding without a counter: launch-tagged slots. Outside N=6144,
  K 4096–16384, m 32–256, or above 4 splits, time the one-launch fold against split-K 1 with a tile that fills the
  CUs and against a separate fixed-order reduce at each M you are scored on.
- The result is bitwise reproducible when the fold adds in a fixed order (split index), not in arrival order.
  *(field, E29)* On the bf16 GEMM N 6144 × K 16384 (4 splits at m 32 and 64, 8 at m=128), the last-arrival fold and a
  separate fixed-order reduce gave 0 differing outputs over 19 repeat calls at m 32, 64 and 128; each split adding its
  partial with fp32 atomics, in arrival order, changed a median of 4, 8 and 36 of the m × 6144 bf16 outputs (1–48) on
  every call. That is few enough to pass an allclose check: only a bitwise repeat test catches it.

## Counter-signals

- *(field, E41)* A fold that spreads the sum over the splits can beat one in which a single split reads the other
  planes. On the bf16 GEMM N=3648, K=7168 (split 4, 228 workgroups, one per CU), the bounded-wait fold of the next
  bullet, in which each split sums a quarter of the tile, against a wait-free exchange-arrival tree (the second of
  each pair to arrive goes on, and the root reads the other planes): 12.264 against 13.856 µs at m=40, 12.742
  against 14.528 at m=48, 14.720 against 15.172 at m=56, 15.064 against 17.790 at m=80, 17.608 against 19.198 at
  m=120, 21.132 against 22.566 at m=160 and 26.300 against 28.966 at m=240. The tree won at m=32 (12.300 against
  12.520) and m=64 (15.286 against 15.606); at m=24 the two were within the run-to-run spread. Time both at each m
  before settling on the form in which one split folds.
- A fold that waits is faster where its work spreads over all splits: the owner-per-slice spin fold beat this one
  by 15.6% at m=128 (8 splits, one workgroup now reads 7 planes) and by 22% at m=256 on a larger tile
  *(field, E1)*. A spin fold returned millions of NaN on streams limited to 64 and 128 CUs (E3). A fold that
  waits is safe when each wait is bounded and a split that runs out hands its share on instead of writing
  (`../attention/split_kv.md` §2, Bounded wait), with launch-tagged arrival words in a per-call workspace: a bf16 GEMM with
  N 3648 × K 7168 (two fold variants, one at m 40 and 48, the other at m 80–240) sums each split's share once the
  arrival mask is full, waits at most 2000 `s_memrealtime` ticks (20 µs), then hands its share by compare-and-swap
  to the split that completes the mask, which merges its own and the abandoned shares and zeroes the word; a word an
  earlier launch left is claimed by compare-and-swap, and the words, one 64-bit word per (tile, wave), are
  allocated with `torch.empty` per call. *(field, E21)* It
  gave no wrong, non-finite or nondeterministic output beside a matmul process on the same GPU, on two streams,
  with graph replays beside eager calls and with two graphs replayed at once; the records do not say whether any
  wait ran out. The kernel reads 1.146–1.870 over aiter's tuned bf16 GEMM at those sizes *(field, E22)*; no ablation
  separates the fold's share of that. Without a wait, fewer splits win back part of the speed, a cheaper partial
  format less.
  *(field, E18)* At m=128, split 4 on 128×96 tiles (still 256 workgroups) read 43.3 µs against 47.6 for the final kernel's
  split 8, but 24–45% slower on 64×192 tiles or half the workgroups; fp16 partials (only while the sums fit fp16)
  read 2.7% less, and bf16-rounded ones broke the accuracy bound.
- A separate fold launch can still win: on a bf16 GEMM with N = K = 6144 at m=128 (split 4, 96 columns per
  workgroup), the launch-tagged counter fold read 24.66 µs against 23.87 for the fold launch, and 24.05 against
  23.82 with its loads batched; in the first version, removing the fold's loads brought it to 21.03 µs and removing
  the swap as well to 20.05 *(field, E7)*.

## How to confirm it took effect

- Read the final ISA for a branch back to an earlier label whose body holds a flag or plane load, and for
  `s_sleep`. *(field, E30)* None of the wait-free folds read has either: the per-element slots (bf16 GEMM N=384,
  K=7168, m=256), the per-wave slots (N=2048, K=7168, m=64), two counter builds (N 6144 × K 16384, m=128 and 256), the
  exchange (N=256, K=6144, m=512), the reset-then-add counter (N=64, K=4096, m=4096) and two kernels at N=896,
  K=7168, m 64 and 128. A compare-and-swap loop that retries only because the value it expected was out of date (a
  stale word on the first try, or another split's swap in between) is not a wait: the N 6144 counter's one such loop
  holds only the atomic. The per-element tagged slots compile to 4 `buffer_store_dwordx4 sc0 sc1`, then
  `s_waitcnt vmcnt(0)`, then 16 `buffer_load_dwordx4 sc0 sc1`, one per split for each stored slot (split 4).
- A loop or `s_sleep` is a reason to look closer, not proof of a wait: decide by what the loop depends on. A folder
  that re-reads its partners' slots in a loop with `s_sleep` only after its arrival counter shows every split
  counted in waits on stores from splits that have already run: *(field, E30)* 1 `s_sleep` and 2 loops around
  scoped loads (bf16 GEMM N=896, K=7168, m=128), and it passed the stress test *(field, E31)*. The scope bits vary
  too: the N=256 exchange publishes with `sc1` alone, and the N=896 kernel at m=64, whose splits of a tile run on
  one XCD and share its L2, with none; both passed *(field, E31)*.
- The stress test: run each split-K workload on streams limited to 16 and 64 CUs (`hipExtStreamCreateWithCUMask`),
  alone and beside a second call of its own on other inputs on a full-GPU stream, and compare every output bit for
  bit with the same call alone. Create the stream through the HIP runtime library torch has loaded (a second copy's
  streams are rejected with `hipErrorInvalidValue`), and not under a tool that intercepts the HIP queues: the
  intercept drops the CU mask and the test runs on the whole GPU. Check that the mask holds: an 8192 × 8192 × 8192
  bf16 matmul took 0.77–0.79 ms on the full GPU, 2.6–3.1 on 64 CUs and 7.7 on 16. *(field, E31)* Every wait-free
  fold measured gave 0 differing and 0 non-finite outputs in every condition, three tries in each of three
  processes: the kernels of all the fold forms on this page (bf16 GEMM N 64–6144, m 64–4096) and three at N=896,
  K=7168, the sleeping re-read above among them. A polling fold whose partners are dispatched far from it fails
  (§ How to write it, *(field, E28)*). Run it again after every toolchain upgrade; passing shows no wait on an
  unscheduled split under these masks, not that the worst interleaving is safe.

## Cost and risk

- The counter fold's whole read goes through one workgroup: the cost grows with the split count (E1).
- Each call owns its counters and partials, so overlapping calls do not share synchronization memory.
- **A workspace cached per (device, stream) is shared by every CUDA graph captured on that stream.** Under capture
  the cache key is the capture stream, and torch's default capture stream is one per process, so graphs replayed at
  once, or a replay beside an eager call on the capture stream, race on one set of partials and counters. In Triton,
  the bf16 GEMM with N 32 × K 6144 caches its partials and counters this way, in a `functools.cache` keyed on the
  device and the current stream (`../cases/bf16_triton_small_m.md` §7). *(field, E33)* The FlyDSL bf16 GEMM
  N 6144 × K 16384 at m=64, its workspace cached per (device, stream), gave 139–197 wrong outputs of 400 with a
  replay beside eager calls on the capture stream and 200–269 with two graphs replayed on two streams, and 0 with
  eager calls on one or two streams. An earlier set of three processes read 48–92 and 22–59: one short run can
  under-report, though none read 0. Two fixes gave 0 wrong of 400 in all four arms: allocating the counters
  (`torch.zeros`) and partials (`torch.empty`) in every call, which captures the zero kernel into every replay
  (3.4–4.1 µs, next bullet); and giving each capture its own slice of a region zeroed once before capture, the
  folding split returning its counter to 0, which costs no kernel per replay. Run these four arms on any kernel
  with a cached workspace before shipping it.

- Zeroing per-call counters adds one kernel to every split-K call, a nearly fixed 3.4–4.1 µs in a CUDA graph with
  the cache flushed, whatever the GEMM, so what decides is the kernel's own time. *(field, E32)* One
  `torch.zeros(64, int32)` before a bf16 GEMM: N=4096, K=2048, m=8 4.624 → 8.668 µs (+87%) and m=128 8.148 → 11.984
  (+47%); N=128, K=6144, m=256 5.410 → 9.216 (+70%); N=6144, K=16384, m=512 101.453 → 104.824 (+3.3%). On the
  N 6144 × K 16384 split-K kernel, counters zeroed in the call against counters kept across calls: m=32 36.080
  against 32.305 µs, m=64 37.473 against 33.926, m=128 54.473 against 50.372. Where the kernel is short, keep the
  counters across calls or use a launch tag, with the risks below.
- Counters kept across calls, zeroed once and returned to 0 by the split that folds, save that kernel and add a
  risk: a launch that aborts after some splits have counted in leaves the word non-zero. *(field, E34)* On a
  reset-then-add counter kept across calls (bf16 GEMM N 6144 × K 16384, m=64, split 4, tile 0's word preset to
  stand for the abort, 200 calls alternating two inputs), a word at `SPLIT` is never seen as `SPLIT - 1`: that tile
  was never written again, 200 of 200 calls, the word growing by 4 a call. A word left part-way (1 or 3) lets a
  split fold before its partners publish: a run of wrong calls (1–34 of 200 in three processes, up to 163 in
  another set), until a race happens to bring the word back to 0. Per-call counters cannot carry it over, and a
  56-bit launch tag of the dispatch id and queue pointer did not *(field, E35)*: 0 wrong of 40 calls on a reused
  workspace and with random words written before every call (N=64, K=4096, m=4096). A tag that repeats does (next
  bullet).
- The fold is right only as compiled: the scoped stores, the `vmcnt(0)` before the count and the atomic's
  ordering. After a FlyDSL or LLVM upgrade, read the ISA again and re-run the stress test (§ How to confirm it took
  effect) before trusting the kernel.
- **A launch tag can replace the zeroing only if no leftover word can equal this launch's tag.** *(field, E35)* On the
  reset-then-add counter, whose count only adds (bf16 GEMM N=64, K=4096, m=4096, split 4, 64 tiles, the tag made a
  constant so a word could be preset), a word holding this launch's tag at `SPLIT` means no split sees `SPLIT - 1`:
  all 64 tiles were left unwritten in 40 of 40 calls. A tag that repeats does this on a reused workspace from the
  second call on (39 of 40), since each completed call leaves `tag | SPLIT`. A word left part-way (`tag | 1`,
  `tag | 2`) let a split fold before its partners had published in 0–1 and 2–4 of 40 calls; words under another
  tag, none. `dispatch.id` XOR `queue.ptr` is 64 bits; cut to 32 bits (as in half of a 64-bit counter word) it
  repeats (dispatch ids 1 and 2^32 + 1 on one queue), so keep 56 bits or more.
- A dispatch-derived tag (the id itself or an odd-multiplier hash) is one to one only within its 62–64-bit domain
  on one queue, so combine it with queue-pointer bits; truncating the queue bits or an XOR does not make it unique
  across queues. Every launch-tagged fold on this page passed the stress test *(field, E31)*. *(field, E36)* The
  per-(tile, wave) slot fold (bf16 GEMM N=2048, K=7168, m=16 and 128) gave 0 wrong of 400 on one and on two
  streams, with a replay beside eager calls on the capture stream and with two graphs replayed on two streams, and
  0 of 200 with its workspace filled with 0xFF before every call or reused with alternating inputs. Not covered by
  any test: dispatch-id wraparound.
- Where the tags may live: a tag read before this call writes it can only live in scratch allocated in the call,
  and its correctness rests on no leftover word equalling this launch's tag. A workspace from `torch.empty` holds
  undefined bytes, and this protocol reads a word before the call has written it: where the caller requires scratch
  to be written before it is read, zero the counters instead.

## Unverified records

These were recorded once on kernels or tools that are not in this repository and no test case covers them; do not
act on them without measuring.

- § Folding without a counter: launch-tagged slots, where one launch paid against the same kernel's path without a
  split: *(field, E8)* N=128, K=6144: m=64 4.732 µs against 4.940; m=128 5.299–5.314 against 5.556–5.585, but only
  with a compact block of tiles and all their splits on each XCD: split-major and one-run-per-XCD placements read
  5.776 and 5.923 there.
- § Folding without a counter: launch-tagged slots, at N=384, K=7168: at m=1 and 8 the per-wave form beat the
  N=2048 kernel's whole-K builder, which has 48 workgroups at N=384 (`../cases/k3_bf16_splitk_narrow_n.md` § N 384,
  its E23).
- § Folding without a counter: launch-tagged slots, the cost of the per-element fold in the tuning run's final
  kernel (bf16 GEMM N=128, K=6144, compact tile block per XCD, 384 threads): the store, wait and peer reads together
  about 0.04 µs at m=64 and 0.62 µs at m=128 *(field, E9)*.
- § Folding without a counter: launch-tagged slots, timing-only ladders of two counter folds *(field, E14)*: at
  N=128, K=6144, m=2048 (split 4, compare-and-swap arrival) 10.58 µs with planes stored and no counter, 12.76 with
  the arrival, 15.44 with the fold, against 13.06–13.08 unsplit; at N=256, K=6144, m=1024 a fixed folder with no
  arrival read 11.27 against 12.55–12.92 for the full fold.
- § Folding without a counter: launch-tagged slots, one tile's per-wave words may share a line: at N=256 per-wave
  words 8 B apart in one 128 B slot per tile read 7.94 / 10.89 µs (m=512 / 1024) against 8.00 / 10.93 with a line
  per wave *(field, E13)*; in a minimal HIP fold whose splits each add 1 to a 64-bit counter, counters 8 B apart
  were within 1% of 256 B apart *(field, E20)*.
- § Folding without a counter: launch-tagged slots, a one-launch split lost at N=128, K=6144, m=2048, and a separate
  reduce launch lost at N=64, K=4096, m=2048: GEMM 7.64 µs, reduce kernel 4.32 and a memset 4.04 (11.42 in the
  run's bench harness, against 8.69 for the unsplit kernel) *(field, E15)*.
- § Counter-signals: a pairwise tree in fixed order does not help: each level waits for its own stores to be
  acknowledged, and the splits of a tile finish close together, so the last split pays every level. It was no
  faster than the flat fold at m=128 and 1.7-2.9% slower at m=32, 64, 256 and 512 *(field, E2)*.

## Evidence

- E1 [2026-11, gfx950, FlyDSL 0.3.2, N=4–6, per-kernel CUDA-graph timer through the run's bench harness, arms interleaved, medians of 6 rounds at m ≤ 128 and of 4 at m 256 and 512] owner-per-slice spin fold → wait-free flat fold, its counters launch-tagged: N 6144 × K 16384 m=128 37.95 → 43.90 µs, m=64 32.54 → 33.19 µs, m≤32 within 0.5%; m=256 56.2 → 68.6 µs, m=512 87.1 → 94.3 µs (another reading of the same two kernels: `small_m.md` E107)
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=4–6, the run of E1, its third arm] fixed-order pairwise tree vs flat fold: m=128 43.79 vs 43.90 µs, m=64 33.94 vs 33.19, m=32 33.04 vs 32.10, m=256 70.2 vs 68.6, m=512 95.9 vs 94.3
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=3 tries a case in one run of the stress test, eager on a CU-masked stream, output against the call alone, NaN summed over the tries] spin fold at m=256: 3,151,872 NaN on 64 CUs, 2,340,864 on 128 CUs, 35.5 and 12.4 ms per call; m=512: 4,276,224 and 3,158,016 NaN; the wait-free fold: none, bit for bit equal
- E7 [2026-11, gfx950, FlyDSL 0.3.2, N=2, an interleaved A/B (timer not stated in the record), then the bench harness twice] same kernel, tagged-counter fold against the fold launch: m=64 18.30 vs 19.38 µs; m=128 24.66 / 24.65 vs 23.87 / 23.93, loads batched 24.05 vs 23.82; removal probes at m=128 (timing only): swap and sum removed 20.05, swap kept and sum loads removed 21.03; output bitwise equal to the fold-launch kernel across graph replays; the run kept the m=64 path only, `allclose: True`, the stress test passed; dispatch-id probe: two eager calls 4 and 5, a second stream 0 with a different queue address, graph replays 12, 16, 20
- E8 [2026-11, gfx950, FlyDSL 0.3.2, N=5–11, an interleaved A/B on the per-kernel CUDA-graph timer, medians of 5–11 rounds, canonical in the same run] per-element tagged slots, split 4: m=64 8×16 tiles 4.732 µs against the unsplit dot kernel's 4.940; m=128 16×16 tiles, compact block per XCD 5.299–5.314, split-major 5.776, one run per XCD 5.923, against the unsplit MFMA kernel's 5.556–5.585; ISA: `buffer_store_dwordx4 sc0 sc1`, `s_waitcnt vmcnt(0)`, four `buffer_load_dwordx4 sc0 sc1`; the stress test passed (m=64, then m=64 and m=128), a 200-round interleaved-m NaN/determinism check 0 bad outputs; a probe: dispatch id equal in every workgroup of a launch, eager 2, 5, 8, graph replays 53, 66, 79, high word 0, queue pointer low word different on two streams (bf16 GEMM N=128, K=6144)
- E9 [2026-11, gfx950, FlyDSL 0.3.2, N=5–9, an interleaved A/B on the per-kernel CUDA-graph timer, medians of 5–9 rounds, canonical in the same run; FOLD2/FOLD3 give wrong output by design] per-element tagged slots, split 4: full fold / no `vmcnt(0)` between store and reads / store and wait without peer reads / no scratch store: m=64 (8×16, 512 threads, one run per XCD; unsplit 4.958) 4.740 / 6.044 / 4.397 / 4.419 µs; m=128 (16×16, 512 threads, split-major; unsplit 5.585 / 5.580) 5.708 / — / 4.708 / 4.487; final kernel (compact block per XCD, 384 threads) full / FOLD2 / FOLD3: m=64 4.427 / 4.382 / 4.385, m=128 4.968 / 4.524 / 4.348; reads issued with no wait and a second pass behind `vmcnt(0)` on a miss: 6.073 vs 4.423 (m=64), 6.969 vs 4.954 (m=128) (bf16 GEMM N=128, K=6144)
- E13 [2026-11, gfx950, FlyDSL 0.3.2, N=5–10, interleaved in-process A/B on the per-kernel CUDA-graph timer, medians of 5–10 rounds (N=256); single bench-harness runs (N=64)] two-split exchange arrival (one `atomicrmw xchg`, the second arrival keeps its own partial in registers) against the compare-and-swap chain: incumbent 8.363 / 8.385 / 8.379 / 8.377 / 8.378, exchange 7.945 / 7.966 / 7.968 / 7.955 / 7.957 µs at m=512, `torch.equal`; next step, sentinel written back with the partner loads issued first 7.963 → 7.986 and per-wave words 7.970 → 7.925 at m=512, final bench 7.957, the stress test passed; per-wave 8 B words in one 128 B slot against one 128 B line per wave: 7.941 / 10.885 against 8.000 / 10.934 at m=512 / 1024 (bf16 GEMM N=256, K=6144); counter spacing between tiles at m=4096, HEAD 10.421 at 8 B: 64 B 10.082, 128 B 10.096 / 10.099, 256 B 10.045, later 512 / 1024 B 9.788 / 9.800; ablation of the 256 B change +1.46% [+1.31, +1.61], m=4096 +4.34% (bf16 GEMM N=64, K=4096)
- E14 [2026-11, gfx950, FlyDSL 0.3.2, N=1–3, single bench-harness runs (N=64), per-kernel CUDA-graph timer medians over 3 rounds alternated with canonical (N=128), probes on the per-kernel CUDA-graph timer (N=256); arms past the first are timing-only] N=64 m=4096 split 4: partials only 8.051, + `sc0 sc1` stores, `vmcnt(0)`, barrier 8.176, + counter round trip with the folder storing only its own partial 9.383, full fold 10.285 µs; N=128 K=6144 m=2048 split 4: planes stored, no counter 10.555, + store-acknowledge wait and barrier 10.577, + compare-and-swap arrival 12.761, + full fold 15.444, against canonical 13.060–13.071; correct with garbage and with reused scratch, and with inputs changing between graph replays; N=256 K=6144 m=1024 split 4: counter and fold removed 9.47, fixed last arriver without compare-and-swap 11.27, full-fold arms 12.55–12.92 against the unsplit incumbent's 11.55
- E15 [2026-11, gfx950, FlyDSL 0.3.2, N=3, ablation ladders, 3 pairs, the run's bench harness; the separate-launch arm by the run's bench harness and Kineto] N=64 K=4096 m=4096: whole fold-introducing step +0.22% [−0.77, +1.21] overall, +1.89% at m=4096, m=256 −0.66%; fold-deletion arm reported as not separable, no cost given; next step against a different parent, counter spacing m=4096 +4.34%, m=256 +2.72%; N=256 K=6144 (whole steps also changing rotation/PRO, exchange and own-partial retention; not isolated split effects): split m=512 with compare-and-swap arrival +1.59% [+1.31, +1.87] (m=512 +4.75%), exchange and split m=1024 +2.82% [+2.52, +3.12] (m=512 +5.62%, m=1024 +2.81%), per-wave arrival +1.16%, split 4 at m=1024 +0.86% (m=1024 +2.19%); N=64 m=2048 with fp32 partials and a reduce launch: the bench harness 11.416 µs against the run's head 8.689, Kineto GEMM 7.64, `reduce_kernel` 4.32, memset 4.04
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=6 rounds, per-kernel CUDA-graph timer, arms rotated] m=128 on the final N 6144 × K 16384 kernel (bf16), only the split, tile or partial format changed: its split 8 (128×192) 47.47–47.61 µs; split 4, 128×96, 256 workgroups 43.20–43.32; split 4 on 64×192 1.450×, on 128 workgroups 1.242×; unscaled fp16 partials 0.973×; bf16-rounded partials 9 elements past the accuracy bound
- E20 [2026-11, gfx950 (MI355X), HIP 7.15 (no FlyDSL kernel), N=21 rounds, graphs of 20 calls, arms rotated, median of per-round ratios] minimal split-K fold, 4 splits per tile each adding 1 to a 64-bit counter with `global_atomic_add_x2`, 256 and 1024 workgroups: counters 8 B against 256 B apart 0.9935 and 0.9982; a tile's per-wave words in one 128 B slot against a line per wave 0.9906 and 0.9919 (probe kernel)
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=2000 calls per m beside the matmul process (1000 fresh inputs, each run twice); 400 outputs per m in each stream and graph arm (200 rounds of one call on each of two streams); each output against fp32 `a @ bᵀ` (wrong: non-finite or relative max error > 2e-2) and bit for bit against a serial call or its twin] the bounded-wait fold at m 40 and 48 (its first variant) and 80, 160 and 240 (its second): beside a second process running back-to-back bf16 8192 × 8192 matmuls on the same GPU; calls on one stream and on two streams; eager calls on the capture stream alternating with replays of a graph on another stream; two graphs, both captured on one stream, replayed on two streams: 0 wrong, 0 non-finite, 0 differing, in every arm (bf16 GEMM n3648 k7168)
- E22 [2026-11, gfx950, FlyDSL 0.3.2 (the pin of baseline aiter dbd8bf5), N=1, lower-bound speedup over aiter's tuned bf16 GEMM per size, one run on one MI355X] the bounded-wait fold at m 40, 48 (its first variant) 1.870, 1.819; at m 80, 96, 112, 120, 160, 200, 240 (its second) 1.619, 1.469, 1.269, 1.248, 1.169, 1.146, 1.158 (bf16 GEMM n3648 k7168)
- E25 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] arrival atomics monotonic against acq_rel (compare-and-swap failure ordering acquire), the same source otherwise: N=2048 K=7168 per-(tile, wave) reset-then-add counter, split 4 m=21 8.292 / 14.634 µs (1.765), m=56 10.536 / 25.280 (2.399), m=70 11.576 / 40.121 (3.468), m=126 13.372 / 40.961 (3.064), split 2 m=196 16.891 / 48.249 (2.836); N=256 K=6144 split-2 exchange per wave m=512 7.888 / 30.482 (3.861); split-4 compare-and-swap chain per tile m=1024 10.838 / 22.257 (2.054); N=64 K=4096 m=4096 split 4 reset-then-add 10.794 / 19.114 (1.776); `sc1` partial stores and loads against plain ones with agent release and acquire fences: N=256 m=512 7.888 / 24.778 (3.139), m=1024 10.838 / 33.099 (3.052); copy of the same kernel 1.000; ISA at N=256 m=512: acq_rel 2 `buffer_wbl2` and 2 `buffer_inv` around its 2 swaps, monotonic none, fences 1 and 1; every arm 49 dB SNR against the unchanged kernel (87.6 at N=64) (bf16 GEMMs) check: checks/gemm__wait_free_fold__01_how_to_write_it/check_1.py
- E26 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, eager calls compared bit for bit with a clean call, output prefilled with NaN, run again on a second GPU] scratch filled with random bytes before each of 40 calls alternating two inputs, 120 calls a case: reset-then-add counter N=64 K=4096 m=4096 split 4, 0 elements differing in every call; the same with the reset never taken, all 262,144 outputs unwritten in every call from the first; 0 in every call also on the N=2048 K=7168 m=56 per-(tile, wave) reset-then-add counter, the N=256 K=6144 m=512 split-2 exchange with sentinel and the N=256 K=6144 m=1024 split-4 tagged compare-and-swap chain (bf16 GEMMs) check: checks/gemm__wait_free_fold__01_how_to_write_it/check_3.py
- E27 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] split-2 exchange per wave against one tagged compare-and-swap word per tile (thread 0, barrier, flag through LDS), N=256 K=6144: m=256 (32×32 tiles, 128 workgroups) 7.330 / 8.066 µs (1.103), m=512 (256 workgroups) 7.930 / 8.396 (1.058), m=1024 (512) 15.496 / 16.366 (1.055), m=2048 (64×64 tiles, 256) 16.252 / 16.816 (1.033), m=4096 (2048) 71.283 / 74.193 (1.041); copy of the exchange kernel 0.998 (bf16 GEMM) check: checks/gemm__wait_free_fold__01_how_to_write_it/check_2.py
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, eager calls on streams masked to 4, 64 and 128 of 256 CUs, compared bit for bit with the full-GPU call, scratch filled with random bytes, 120 calls a case, run again on a second GPU] a polling split-2 fold (the owner polls its partner's tag word, then folds), N=256 K=6144 m=512, 131,072 outputs: partners half the grid apart in dispatch order 65,460–65,490 wrong per call on 4 CUs, 115,100–124,100 on 64, 93,610–113,100 on 128; a poll of a word never written, the same counts on 4 CUs and 130,900–131,000 and 111,000–121,500 on 64 and 128; partners 4 workgroups apart 0 on all three; the exchange (N=256 m=512), the compare-and-swap chain (N=256 m=1024) and the reset-then-add counters (N=64 K=4096 m=4096, N=2048 K=7168 m=56) 0 on all three (bf16 GEMMs) check: checks/gemm__wait_free_fold__01_how_to_write_it/check_3.py
- E29 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, outputs of 19 repeat calls on the same inputs compared bit for bit with call 1, run again on a second GPU] N 6144 × K 16384: the last-arrival fold in split order and a separate fixed-order reduce 0 differing elements at m 32, 64 and 128; each split adding its partial into one zeroed fp32 plane with fp32 atomics, then a copy to bf16: median 4 (1–6) at m=32, 8 (2–15) at m=64, 36 (21–48) at m=128 (bf16 GEMM) check: checks/gemm__wait_free_fold__03_when_it_applies/check_2.py
- E30 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the final ISA dumped with the compile cache off, instructions counted, run again on a second GPU] `s_sleep` and loops around `sc0 sc1` loads: 0 and 0 in the per-element slot fold (N=384 K=7168 m=256), the per-wave slot fold (N=2048 K=7168 m=64), two counter folds (N=6144 K=16384 m=128, and m=256 with 1 compare-and-swap loop holding no load), the exchange (N=256 K=6144 m=512), the reset-then-add counter (N=64 K=4096 m=4096) and two N=896 K=7168 kernels (m=64 slots, m=128 counter; a third reading every partner's 32-bit tag at m=64); the per-element fold: 4 `buffer_store_dwordx4 sc0 sc1`, `s_waitcnt vmcnt(0)`, 16 `buffer_load_dwordx4 sc0 sc1`, no `buffer_wbl2` or `buffer_inv`; the N=896 m=128 build that re-reads its partners' slots with `s_sleep` after its counter is full: 1 `s_sleep`, 2 loops around scoped loads; no `sc0 sc1` stores in the N=256 exchange (`sc1` alone) or the N=896 m=64 slots (no scope bits) (bf16 GEMMs) check: checks/gemm__wait_free_fold__05_how_to_confirm_it_took_effect/check_2.py
- E31 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 processes of 3 tries each, eager calls on streams masked to 16 and 64 CUs, alone and beside a second call on other inputs on a full-GPU stream, compared bit for bit with the call alone, run again on a second GPU] 0 differing and 0 non-finite elements at every place: N=6144 K=16384 compare-and-swap counter m=256 and 512, zeroed counter m=128; N=2048 K=7168 per-wave slots m=64; N=384 K=7168 per-element slots m=256; N=256 K=6144 exchange m=512; N=64 K=4096 reset-then-add m=4096; N=896 K=7168 slots m=64, counter m=128, the sleeping re-read m=128, every split reading 32-bit tags m=64; masks checked with an 8192 × 8192 × 8192 bf16 matmul, 0.77–0.79 ms full GPU, 2.6–3.1 ms on 64 CUs, 7.7 ms on 16 (bf16 GEMMs) check: checks/gemm__wait_free_fold__05_how_to_confirm_it_took_effect/check_1.py
- E32 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] one `torch.zeros(64, int32)` before the GEMM against the GEMM alone: N=4096 K=2048 m=8 8.668 / 4.624 µs (1.873), m=128 11.984 / 8.148 (1.471), N=128 K=6144 m=256 9.216 / 5.410 (1.703), N=6144 K=16384 m=512 104.824 / 101.453 (1.033); N 6144 × K 16384 split 4, counters `torch.zeros` per call against kept across calls (zeroed once, reset by the folder): m=32 36.080 / 32.305 (1.117), m=64 37.473 / 33.926 (1.104), m=128 54.473 / 50.372 (1.080); GEMM against itself 1.000 (bf16 GEMMs) check: checks/gemm__wait_free_fold__06_cost_and_risk/check_1.py
- E33 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 400 outputs per arm (200 rounds of one call on each of two streams), each against the same call made alone, outputs prefilled with NaN, run again on a second GPU] N 6144 × K 16384 m=64, wrong outputs of 400 in four arms (eager on one stream / eager on two streams / a replay on another stream beside eager calls on the capture stream / two graphs captured on one stream replayed on two): workspace cached per (device, stream) 0 / 0 / 139–197 / 200–269 (an earlier set of three processes 48–92 and 22–59 in the two graph arms); partials `torch.empty` and counters `torch.zeros` in every call 0 / 0 / 0 / 0; each capture its own slice of a region zeroed once before capture 0 / 0 / 0 / 0 (bf16 GEMM) check: checks/gemm__wait_free_fold__06_cost_and_risk/check_2.py
- E34 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 200 calls alternating two inputs, each against the same call made alone, run again on a second GPU] reset-then-add counter kept across calls, N 6144 × K 16384 m=64 split 4, tile 0's word preset to 0 / 1 / 3 / 4: wrong calls of 200 0 / median 3 (1–4) / median 7 (7–34) / 200 (200–200), the word at 804 after 200 calls in the last case (an earlier set: 1–163 of 200 with a part-way word) (bf16 GEMM) check: checks/gemm__wait_free_fold__06_cost_and_risk/check_2.py
- E35 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 40 calls alternating two inputs on one workspace, each against a clean call, run again on a second GPU] reset-then-add counter with a 56-bit tag, N=64 K=4096 m=4096 split 4, 64 tiles, wrong calls of 40: dispatch-derived tag, workspace reused 0, random words before every call 0; the tag made a constant: workspace reused 39, words preset to another tag 0, to this tag with count `SPLIT` 40 (all 64 tiles unwritten), with count 1 0–1, with count 2 2–4 (bf16 GEMM) check: checks/gemm__wait_free_fold__06_cost_and_risk/check_3.py
- E36 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, each output against the same call made alone, run again on a second GPU] per-(tile, wave) tag slots (64-bit tag `dispatch.id ^ rotl(queue.ptr, 32)`), N=2048 K=7168 split 4, m=16 and m=128: 0 wrong of 400 eager on one stream, eager on two streams, a replay beside eager calls on the capture stream, two graphs replayed on two streams; 0 wrong of 200 with the workspace filled with 0xFF before every call, and with one workspace reused and inputs alternating (bf16 GEMM) check: checks/gemm__wait_free_fold__06_cost_and_risk/check_2.py
- E37 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] split 4 across workgroups with per-(tile, wave) tag slots (16×32 tiles, 256 workgroups) against the whole-K kernel (16×8 tiles, 4 waves splitting K, 256 workgroups), N=2048 K=7168: m=1 7.490 / 6.648 µs (0.885), m=8 7.716 / 7.172 (0.930), m=12 7.816 / 8.075 (1.033), m=16 7.918 / 8.908 (1.126); m=32 8.862 against 12.096 on 32×8 whole-K tiles (1.367), m=64 11.028 against 18.540 on 64×8 (1.680); copy of the split kernel 0.999 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_1.py
- E38 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] split 4 with per-element tagged slots against the whole-K kernel, N=384 K=7168: m=64 split on 16×64 tiles (96 workgroups) 7.787 µs, whole K on 8×16 tiles 5.924 (0.763); m=140 split on 32×64 tiles, 2 × 3 tiles per XCD (192 workgroups) 8.312, whole K on 16×16 tiles 7.420 (0.893); m=196 8.401 / 12.615 (1.502); m=256 8.539 / 12.948 (1.517); m=512 (384 workgroups, 4 × 3 tiles per XCD) 16.486 / 19.116 (1.160); XCD grouping at m=256: 2 × 3 8.539, 1 × 6 11.108 (1.301); at m=512: 4 × 3 16.486, 2 × 6 15.328 (0.930); copy of the split kernel 1.000 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_4.py
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] one-launch split-K with the last-arrival fold, counters zeroed in the call (256 workgroups), against a separate fixed-order reduce (sum over the planes and copy to bf16) with the same tiles and splits, and against split-K 1 with the same tile, N=6144: K=16384 m=32 (4 splits) 36.693 / 39.417 µs (1.077), split-K 1 81.478 (2.225); m=64 37.402 / 40.726 (1.089), 101.554 (2.715); m=128 (8 splits, 128×192 tiles) 48.043 / 48.311 (1.008), 180.471 (3.759); m=256 (4 splits) 74.713 / 79.417 (1.062), 186.164 (2.491); K=4096 m=64 16.513 / 19.330 (1.172), 31.237 (1.891); m=128 (8 splits) 27.174 / 26.792 (0.985, the second GPU did not agree), 52.365 (1.920); copy of the fold kernel 1.000 (bf16 GEMM) check: checks/gemm__wait_free_fold__03_when_it_applies/check_1.py
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] the same one-launch fold against split-K 1 on smaller tiles that fill all 256 CUs, N=6144: K=16384 m=128 48.533 / 119.921 µs (2.475), m=256 74.678 / 121.769 (1.630); K=4096 m=128 27.268 / 38.822 (1.422); copy of the fold kernel 0.999 (bf16 GEMM) check: checks/gemm__wait_free_fold__03_when_it_applies/check_3.py
- E41 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=2, graph timer with the cache flushed, arms interleaved, 32 readings each, run again on a second GPU] split 4, 228 workgroups: bounded-wait fold in which each split sums a quarter of the tile against a wait-free exchange-arrival tree whose root reads the other planes, N=3648 K=7168: m=24 12.092 / 11.982 µs (0.991, the second GPU did not agree), m=32 12.520 / 12.300 (0.983), m=40 12.264 / 13.856 (1.129), m=48 12.742 / 14.528 (1.131), m=56 14.720 / 15.172 (1.034), m=64 15.606 / 15.286 (0.983), m=80 15.064 / 17.790 (1.148), m=120 17.608 / 19.198 (1.090), m=160 21.132 / 22.566 (1.067), m=240 26.300 / 28.966 (1.098); the bounded-wait fold against itself 1.001 (bf16 GEMM) check: checks/gemm__wait_free_fold__04_counter_signals/check_2.py
- E42 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU; wrong calls of 600 with the output prefilled with NaN and the scratch with 0xFF bytes before each call, half alternating with a call on a second stream, bitwise against the full fold] per-element tagged slots, split 4, N=384 K=7168: m=64 (16×64 tiles, 96 workgroups) / m=256 (32×64, 192) / m=512 (384): full fold 7.660 / 8.541 / 16.516 µs, 0 / 0 / 0 wrong; the one `s_waitcnt vmcnt(0)` between slot stores and partner loads removed 8.660 / 10.015 / 18.752 (1.126 / 1.173 / 1.135), wrong 165–191 / 0 / 0–2; store and wait without partner reads 6.524 / 7.708 / 13.388; no scratch store (partials only) 6.240 / 7.256 / 12.525; fold cost 1.424 / 1.291 / 3.992 µs, partner reads 1.138 / 0.836 / 3.128; copy of the full fold 1.000–1.004 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_5.py
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU; wrong calls of 600 as in E42] per-(tile, wave) tag slots, split 4, N=2048 K=7168, 256 workgroups: m=16 (16×32) / m=64 (64×32) / m=128 (64×64): full fold 7.913 / 11.037 / 14.062 µs; `vmcnt(0)` between tag store and tag reads removed 7.952 / 11.173 / 14.182 (1.004 / 1.015 / 1.010), 0 wrong in every arm; store, wait and tag check without peer plane reads 7.616 / 10.610 / 13.368; no scratch store, no tag 6.348 / 9.164 / 11.616; fold cost 1.562 / 1.874 / 2.441 µs, peer reads 0.295 / 0.443 / 0.700; copy of the full fold 0.998–1.001 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_3.py
- E44 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 200 calls a case compared bit for bit, a counter of waves passing the tag check over 600 calls, run again on a second GPU] per-(tile, wave) tag slots, split 4, N=2048 K=7168, m=16 / m=64: waves passing the check per (tile, wave) group, launch tag over 0xFF scratch 1.203 (1–3.234) / 1.469 (1.086–2.266), fixed tag 0xFF..FF over zeroed scratch 1.227 / 1.469, fixed tag over 0xFF scratch (every leftover word equal to the tag) 4 / 4; wrong calls of 200: 0 in every arm (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_7.py
- E45 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] split 4, N=2048 K=7168, 256 workgroups, per-(tile, wave) tag slots / tagged counter reset by compare-and-swap then one atomic add / tagged counter by compare-and-swap chain: m=16 7.908 / 7.959 / 8.888 µs, m=32 8.845 / 8.762 / 9.583, m=56 10.628 / 10.394 / 11.133, m=64 11.015 / 10.784 / 11.486, m=126 14.026 / 13.428 / 14.367, m=128 14.071 / 13.716 / 14.648; copy of the slot kernel 1.000 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_2.py
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] N=64 K=4096 split 4, reset-then-add counter, counters 256 B apart: m=2048 (128 workgroups) / m=4096 (256): partials only 6.694 / 7.895 µs, planes stored with `vmcnt(0)` and barrier 7.332 / 8.777, with the counter round trip 7.765 / 9.408, full fold 8.744 / 10.418 (arrival 0.430 / 0.629, peer reads 0.979 / 1.012); counters 8 B apart 9.016 / 10.500 (1.031 / 1.008), 64 B apart 8.680 / 10.391 (0.993 / 0.997); against the unsplit whole-K kernel: m=1024 (64 workgroups) 8.236 / 5.332, m=2048 8.744 / 7.074, m=4096 10.418 / 14.268, m=8192 (512) 19.064 / 37.820; copy of the fold kernel 0.999 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_6.py
- E47 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] N=256 K=6144, split across workgroups with a tagged per-wave counter against the same builder unsplit (4 waves splitting K): m=256 split 2 32×32 (128 workgroups) 7.408 / 16×16 (256) 6.341 µs; m=512 split 2 32×32 8.044 / 32×16 9.156 (256 each); m=1024 split 4 64×64 11.052 / 32×32 12.212 (256 each); m=2048 20.694 / 23.416 (512 each); copy of the split kernel 1.001 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_8.py
