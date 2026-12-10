---
title: "A split-K fold in which no workgroup waits for another: the last split to arrive folds"
kind: technique
lever: wait_free_split_k_fold
ops: [gemm, grouped_gemm]
dtypes: [bf16]
regimes: ["M 1-512", "M 512-4096 (bf16, N 64-256)", split-k]
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=3 (the bounded-wait comparison N=2), graph timer with the cache flushed, rerun on a second GPU, where an Evidence line ends with a check; the rest on field records"
sources:
  - cases/a8w8_per_row_scales_n6288_k7168_m8_8192.md
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/attn_residual_prefix_out_hidden7168.md
  - cases/bf16_hip_weight_stream_wide_n.md
  - cases/bf16_k4096_splitk_hgemm.md
  - cases/bf16_n1536_k7168_m_bands.md
  - cases/bf16_n3648_k7168_tile_classes.md
  - cases/bf16_n6144_k16384_counter_fold.md
  - cases/bf16_n6144_n6288_k7168_n7168_short_k_m_bands.md
  - cases/bf16_narrow_n_k7168_m_bands.md
  - cases/bf16_small_m_column_strip.md
  - cases/bf16_triton_small_m.md
  - cases/decoder_layer_one_call_flydsl_dim6144_tp8.md
  - cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md
  - cases/k3_bf16_splitk_narrow_n.md
  - cases/k3_bf16_splitk_wide_n.md
  - cases/mhc_fused_post_pre.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
---

# Wait-free split-K fold

## What it does

A one-launch split-K GEMM has to add the splits' partial tiles. A fold in which an owner polls until its partners
publish is right only while every workgroup is resident: with fewer free CUs, waiters hold the slots their partners
need, and the fold gives up wrong or hangs. Here no workgroup waits. Each split publishes its partial and counts
itself in on an atomic counter for its tile; the split that finds all the others counted folds, the others exit. A
second form has no counter: each split tags what it publishes with the launch, and whichever split finds all
partners' tags folds (§ Folding without a counter: launch-tagged slots).

Alternatives, none closed here (time them at each m): a bounded-wait fold (§ Counter-signals), a separate reduce
launch (§ When it applies), XCD-local partials (`small_m.md` §4), no split across workgroups.

## How to write it

Every arrival atomic (add, swap, compare-and-swap, the reset) takes monotonic ordering, and the partial stores and
loads carry the scope bits themselves (`sc0 sc1`, or `sc1`): step 2 already orders the data before the arrival.
`acq_rel` (the compiler wraps each atomic in `buffer_wbl2 sc1` / `buffer_inv sc1`) took 1.75–3.84× the monotonic
kernel's time at every place measured, and agent-scope fences in place of scoped stores cost as much *(field, E25)*.

After its main loop, each split of a one-launch split-K kernel:

1. Stores its packed partial into its own plane with `sc0 sc1` (aux 17), so the data meets across XCDs. With every
   split of a tile on one XCD the planes can stay XCD-local, up to 25% ahead of a polling fold at m ≤ 64 on one kernel
   (`small_m.md` §4, Where the fold runs): race placement together with scope.
2. `s_waitcnt vmcnt(0)` and a barrier: the stores are acknowledged before the split counts in.
3. Thread 0 adds 1 to the tile's counter with an agent-scope atomic add returning the old count, and passes it to
   its workgroup through LDS.
4. The split that read `SPLIT - 1` folds: it loads every other plane with `sc0 sc1` (its own load pointed out of
   bounds and dropped) and adds the partials in split order, its own from registers after the same packing, so
   the sum is bitwise the same whichever split folds.
5. Make the counters valid for this call, in one of four ways (the last three tag the counter word with the launch):
   - Zero them with `torch.zeros` before the GEMM: a launch per call (Cost and risk).
   - Or a tagged compare-and-swap loop by thread 0 on a `torch.empty` 64-bit word `tag << 2 | count` (another tag
     counts as 0), the tag a 62-bit hash `dispatch.id · H1 + queue.ptr · H2` (H1 odd).
   - Or reset a stale word, then add: thread 0 reads its tile's word before the first DMA; after the main loop, if
     its high 56 bits are not this launch's tag, it compare-and-swaps the value read to `tag << 8` (fails if a split
     already counted in), then adds 1; the split that gets `tag << 8 | S − 1` folds. The reset is what makes
     `torch.empty` scratch safe: with random scratch bytes before every call every output was bitwise right on
     four launch-tagged forms; with the reset removed, every output was unwritten from the first call *(field, E26)*.
   - Or, with exactly two splits, exchange: once a wave's partial is acknowledged, its lane 0 swaps the launch tag
     into its 8-byte word of the tile's 128 B slot; the wave that gets this launch's tag back arrives second, swaps
     a sentinel back, and adds its partner's partial to its own. Against one tagged compare-and-swap word per tile
     it was 5.4–10.2% faster at m 256–1024 (N=256, K=6144), 0.47–0.87 µs a call, so it weighs most on short kernels
     *(field, E27)*.

   The planes sit in the call's own `torch.empty` workspace, written before they are read.

Cases: counters zeroed in the call, N 6144 × K 16384, `../cases/bf16_n6144_k16384_counter_fold.md` (§1 steps 1–3,
§2 the fold); N = K = 6144, `../cases/bf16_small_m_column_strip.md`; N 64–256 at m 256–4096,
`../cases/bf16_k4096_splitk_hgemm.md` (§ N 64–256 at m 256–4096); N 384 and 2048 × K 7168,
`../cases/k3_bf16_splitk_narrow_n.md`.

Not this: an owner split that polls its partners. With partners half the grid apart a polling fold was wrong in
every call on CU-limited streams; 4 workgroups apart it stayed right there *(field, E28)*, which proves nothing: a
partner that another stream keeps off the CUs never arrives, near or far.

In FlyDSL: `../flydsl/gemm.md` § wait_free_fold How to write it.

## Folding without a counter: launch-tagged slots

Each split publishes its partial with a tag of this launch, waits for its own stores (`vmcnt(0)`), then reads every
split's tag; a split that finds all of them adds the partials in split order and writes the output. No counter,
atomic or zeroing launch; the scratch is a `torch.empty` per call. It is right under three conditions:
- The split acknowledged last must see every other tag, which rests on each split reading only after its own
  `vmcnt(0)`. Without it the per-element fold wrote wrong outputs in 165–191 of 600 calls at m=64 *(field, E42)*,
  the per-wave fold in none *(field, E43)*: a passing stress test does not show the wait is there. Read the final
  ISA for the `s_waitcnt vmcnt(0)` between the last publishing store and the first partner load.
- A matching tag is taken as this call's partial. With every leftover word equal to the tag all 4 splits passed the
  check in every group, and outputs stayed right only because the last publisher's write landed last, which nothing
  orders *(field, E44)*: a correctness test does not catch a tag collision. Keep the tag wide (Cost and risk).
- With the tag beside each element, a 16 B store seen half written would fold a stale partial: none seen
  *(field, E42)*, but the ISA does not promise it; the per-wave layout does not rely on it.

The two layouts:

- **The tag beside every element** (N=128, K=6144, split 4): each thread stores one 16 B slot per element (fp32
  partial and a 96-bit tag) with `sc0 sc1`, waits `vmcnt(0)`, loads that slot from every split, and writes C if all
  tags match. The N=384 kernel packs two fp32 partials and a 64-bit tag per slot.
- **One tag per (tile, wave) slot** (N=2048, K=7168, split 4): each wave stores its planes, waits, stores the
  64-bit tag `dispatch.id ^ rotl(queue.ptr, 32)`, waits again, loads its slots in every split (`readfirstlane`),
  and folds if all match. More than one wave often folds
  (1.20–1.47 a group a call) *(field, E44)*. Code: `../cases/k3_bf16_splitk_narrow_n.md` §1.

What it costs:

- **Keep the `vmcnt(0)`:** removing it was 13–17% slower on the per-element fold *(field, E42)* and no faster on
  the per-wave one *(field, E43)*.
- **What the fold costs depends on its layout**; time the ladder partials / published / full fold on yours. Per
  element, the peer reads were 65–80% of the fold *(field, E42)*; per (tile, wave), only the folding wave reads and
  publication costs most (peer reads 19–29%) *(field, E43)*; on the reset-then-add counter fold the peer reads were
  0.98 and 1.01 of a 2.05 and 2.52 µs fold, the arrival 0.43–0.63 µs *(field, E46)*.
- **Counter or slots.** The per-wave slots beat a tagged compare-and-swap chain by 5.0–12.6% at m 16–56; a tagged
  counter reset once then counted by one atomic add was no different from the slots or 2.1–4.7% faster
  *(field, E45)*. Time both at your shape.
- **Spacing tiles' counters apart** was worth 3% or nothing on one fold at m 2048–4096 *(field, E46)*, 19–33% on
  another at small m (`small_m.md` §4). Time it on yours.

One launch with this fold against the same kernel without a split:

- N=2048, K=7168, 256 workgroups each: split 4 lost at m=1 and 8 and won clearly from m=16 (7.918 against 8.908 µs;
  at m 32 and 64 against whole-K builds that kernel does not run); the crossover lies between m=8 and m=12
  *(field, E37)*.
- N=384, K=7168: the split lost while the whole-K grid fits one round of 256 CUs (m=140, 216 workgroups) and won
  once it needs a second (m=196: 8.401 against 12.615 µs) *(field, E38)*. The XCD grouping of tiles and splits sets
  the size of the gain and its best changes with m: time the groupings at each m.
- N=64, K=4096 and N=256, K=6144: at the places timed the split lost while its own grid was under 256 workgroups and
  won once it filled a round *(field, E46, E47)*. Time split and unsplit at each m you serve.

## When it applies

- Any kernel whose workgroups combine results through global memory: split-K GEMM folds, split-KV attention merges,
  cross-workgroup reductions. Whether a one-launch split pays is a separate question, and the split count decides it
  as much as M: the folder reads `SPLIT - 1` planes, against the launches a separate reduce adds. With 4 splits the
  one-launch fold (counters zeroed in the call, the zero kernel timed with it) beat a separate fixed-order reduce at
  N=6144 (36.693 against 39.417 µs at K=16384, m=32); with 8 splits there was no difference *(field, E39)*. Split-K 1
  read 1.83–3.53× the fold's time with the same tile *(field, E39)*, and still 119.921 against 48.533 µs with tiles
  that fill all 256 CUs (K=16384, m=128) *(field, E40)*. Outside N=6144, K 4096–16384, m 32–256, or above 4 splits,
  time the fold against split-K 1 on a filling tile and against a separate reduce at each M you are scored on.
- The result is bitwise reproducible when the fold adds in split order: fp32 atomics in arrival order changed a
  median of 4–36 outputs every call, which only a bitwise repeat test catches *(field, E29)*.

## Counter-signals

- *(field, E41)* A fold that spreads the sum over the splits can beat one in which a single split reads the other
  planes: on N=3648, K=7168 (split 4, 228 workgroups) the bounded-wait fold below, each split summing a quarter of
  the tile, beat a wait-free exchange-arrival tree by 6.7–10.4% at m 40–48 and 80–240, with no difference at m 24,
  32 and 64. Time both at each m.
- A fold that waits is faster where its work spreads over all splits: the owner-per-slice spin fold beat this one by
  15.6% at m=128 (8 splits) and 22% at m=256 on a larger tile *(field, E1)*, but returned millions of NaN on streams
  limited to 64 and 128 CUs (E3). A waiting fold is safe when each wait is bounded and a split that runs out hands
  its share on instead of writing (`../attention/split_kv.md` §2, Bounded wait): on N 3648 × K 7168 a split waits at
  most 2000 `s_memrealtime` ticks (20 µs) for the launch-tagged arrival mask, then hands its share by
  compare-and-swap to the split that completes it. No wrong or nondeterministic output in any concurrency arm, though
  the records do not say whether any wait ran out *(field, E21)*; the kernel reads 1.146–1.870 over aiter's tuned
  bf16 GEMM *(field, E22)*, the fold's share not separated. Without a wait, at m=128 fewer splits win back part of
  the speed, fp16 partials 2.7% (wrong where sums overflow fp16 or partials cancel); bf16-rounded partials broke the accuracy bound
  *(field, E18)*.
- A separate fold launch can still win: on N = K = 6144 at m=128 the launch-tagged counter fold read 24.66 µs
  against 23.87 for the fold launch *(field, E7)*.

## How to confirm it took effect

- Read the final ISA for a branch back to an earlier label whose body holds a flag or plane load, and for
  `s_sleep`; none of the wait-free folds read has either *(field, E30)*. A compare-and-swap loop that retries only
  on an out-of-date expected value is not a wait. The per-element slots compile to 4 `buffer_store_dwordx4 sc0 sc1`,
  `s_waitcnt vmcnt(0)`, 16 `buffer_load_dwordx4 sc0 sc1` (split 4).
- A loop or `s_sleep` is a reason to look closer, not proof of a wait: a folder that re-reads partner slots with
  `s_sleep` only after its counter is full waits on splits that already ran, and passed *(field, E30, E31)*.
- The stress test: run each split-K workload on streams limited to 16 and 64 CUs (`hipExtStreamCreateWithCUMask`),
  alone and beside a second call on other inputs on a full-GPU stream, and compare every output bitwise with the call
  alone. Create the stream through the HIP runtime torch has loaded, not under a tool that intercepts HIP queues (it
  drops the CU mask). Check the mask holds: an 8192³ bf16 matmul took 0.77–0.79 ms full, 2.6–3.1 on 64 CUs, 7.7 on 16
  *(field, E31)*. Every wait-free fold on this page gave 0 differing and 0 non-finite outputs *(field, E31)*; a
  polling fold with far partners fails *(field, E28)*. Re-run after every toolchain upgrade; passing does not prove
  the worst interleaving safe.

## Cost and risk

- The counter fold's whole read goes through one workgroup: the cost grows with the split count (E1).
- **A workspace cached per (device, stream) is shared by every CUDA graph captured on that stream** (torch's
  default capture stream is one per process): graphs replayed at once, or a replay beside eager calls on the
  capture stream, race on one set of partials and counters (Triton example: `../cases/bf16_triton_small_m.md` §7).
  *(field, E33)* That gave 139–269 wrong outputs of 400 in the two graph arms, varying several-fold between
  processes. Both fixes gave 0: counters (`torch.zeros`) and partials (`torch.empty`) per call, or one slice per
  capture of a region zeroed once, the folder returning its counter to 0. Run these four arms on any kernel with a
  cached workspace.
- Zeroing per-call counters adds one kernel, a nearly fixed 3.4–4.1 µs in a CUDA graph, so the kernel's own time
  decides: +87% at N=4096, K=2048, m=8, +3.3% at N=6144, K=16384, m=512 *(field, E32)*. Where the kernel is short,
  keep counters across calls or use a launch tag.
- **Zeroed in the call against launch-tagged: no paired timing on one kernel**; unpaired, the tagged N 6144 ×
  K 16384 fold read 2.0–4.8 µs under counters zeroed in the call (`../cases/bf16_n6144_k16384_counter_fold.md`
  § Result).
- Counters kept across calls, zeroed once and returned to 0 by the folder, save that kernel but a launch that
  aborts after some splits counted in leaves the word non-zero *(field, E34)*: a word at `SPLIT` never reads
  `SPLIT - 1` and the tile is never written again; a word left part-way lets a split fold early, giving wrong calls
  until a race brings it back to 0 (at 1 of 4, in some runs only, so a short test may miss it). A 56-bit launch tag
  of dispatch id and queue pointer on a reset-then-add counter did not carry it over *(field, E26)*.
- The fold is right only as compiled: after a FlyDSL or LLVM upgrade, re-read the ISA and re-run the stress test.
- **A launch tag can replace the zeroing; a 32-bit tag is unsafe, and a wider one is only as safe as no leftover
  word equalling this launch's tag.** `dispatch.id` XOR `queue.ptr` cut to 32 bits repeats (dispatch ids 1 and
  2^32 + 1 on one queue). A stale word with this launch's tag *(field, E19)*: on an add-only counter, a word at
  `SPLIT` or more leaves the tile unwritten; on a counter wrapping modulo `SPLIT`, a completed word reads as no
  arrivals and stays right; on both, a part-way word lets a split fold early and the tile is wrong.
- A dispatch-derived tag is unique only on one queue: combine it with queue-pointer bits. The per-(tile, wave)
  slots gave 0 wrong in every graph, stream and dirty-scratch arm *(field, E36)*; dispatch-id wraparound untested.
- Where the caller requires scratch written before read, zero the counters instead of tagging.

## Unverified records

Recorded once; no test case covers it.

- § Counter-signals: a pairwise tree in fixed order does not help: each level waits for its own stores, and the
  last split pays every level (no faster at m=128, 1.7-2.9% slower elsewhere) *(field, E2)*.

## Evidence

- E1 [2026-11, gfx950, FlyDSL 0.3.2, N=4–6, per-kernel CUDA-graph timer through the run's bench harness, arms interleaved, medians of 6 rounds at m ≤ 128 and of 4 at m 256 and 512] owner-per-slice spin fold → wait-free flat fold, its counters launch-tagged: N 6144 × K 16384 m=128 37.95 → 43.90 µs, m=64 32.54 → 33.19 µs, m≤32 within 0.5%; m=256 56.2 → 68.6 µs, m=512 87.1 → 94.3 µs (another reading of the same two kernels: `small_m.md` E107)
- E2 [2026-11, gfx950, FlyDSL 0.3.2, N=4–6, the run of E1, its third arm] fixed-order pairwise tree vs flat fold: m=128 43.79 vs 43.90 µs, m=64 33.94 vs 33.19, m=32 33.04 vs 32.10, m=256 70.2 vs 68.6, m=512 95.9 vs 94.3
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=3 tries a case in one run of the stress test, eager on a CU-masked stream, output against the call alone, NaN summed over the tries] spin fold at m=256: 3,151,872 NaN on 64 CUs, 2,340,864 on 128 CUs, 35.5 and 12.4 ms per call; m=512: 4,276,224 and 3,158,016 NaN; the wait-free fold: none, bit for bit equal
- E7 [2026-11, gfx950, FlyDSL 0.3.2, N=2, an interleaved A/B (timer not stated in the record), then the bench harness twice] same kernel, tagged-counter fold against the fold launch: m=64 18.30 vs 19.38 µs; m=128 24.66 / 24.65 vs 23.87 / 23.93, loads batched 24.05 vs 23.82; removal probes at m=128 (timing only): swap and sum removed 20.05, swap kept and sum loads removed 21.03; output bitwise equal to the fold-launch kernel across graph replays; the run kept the m=64 path only, `allclose: True`, the stress test passed; dispatch-id probe: two eager calls 4 and 5, a second stream 0 with a different queue address, graph replays 12, 16, 20
- E18 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=6 rounds, per-kernel CUDA-graph timer, arms rotated] m=128 on the final N 6144 × K 16384 kernel (bf16), only the split, tile or partial format changed: its split 8 (128×192) 47.47–47.61 µs; split 4, 128×96, 256 workgroups 43.20–43.32; split 4 on 64×192 1.450×, on 128 workgroups 1.242×; unscaled fp16 partials 0.973×; bf16-rounded partials 9 elements past the accuracy bound
- E19 [2026-11, gfx950 (MI355X), HIP 7.15, N=10 trials × 64 tiles per cell, one split held back 300 µs or none] HIP replicas of the compare-and-swap counter (the count wraps modulo `SPLIT`) and the reset-then-add counter (the count only adds), split 4, the counter word preset under this launch's tag: compare-and-swap, completed word 640/640 tiles right; reset-then-add, word at or past `SPLIT` 640/640 tiles unwritten; a word left part-way on either 640/640 wrong with a split held back, 0–64 of 640 without; other tags, zero or random words 640/640 right
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=2000 calls per m beside the matmul process (1000 fresh inputs, each run twice); 400 outputs per m in each stream and graph arm (200 rounds of one call on each of two streams); each output against fp32 `a @ bᵀ` (wrong: non-finite or relative max error > 2e-2) and bit for bit against a serial call or its twin] the bounded-wait fold at m 40 and 48 (its first variant) and 80, 160 and 240 (its second): beside a second process running back-to-back bf16 8192 × 8192 matmuls on the same GPU; calls on one stream and on two streams; eager calls on the capture stream alternating with replays of a graph on another stream; two graphs, both captured on one stream, replayed on two streams: 0 wrong, 0 non-finite, 0 differing, in every arm (bf16 GEMM n3648 k7168)
- E22 [2026-11, gfx950, FlyDSL 0.3.2 (the pin of baseline aiter dbd8bf5), N=1, lower-bound speedup over aiter's tuned bf16 GEMM per size, one run on one MI355X] the bounded-wait fold at m 40, 48 (its first variant) 1.870, 1.819; at m 80, 96, 112, 120, 160, 200, 240 (its second) 1.619, 1.469, 1.269, 1.248, 1.169, 1.146, 1.158 (bf16 GEMM n3648 k7168)
- E25 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] arrival atomics monotonic against acq_rel (compare-and-swap failure ordering acquire), the same source otherwise: N=2048 K=7168 per-(tile, wave) reset-then-add counter, split 4 m=21 8.292 / 14.634 µs (1.765), m=56 10.536 / 25.280 (2.399), m=70 11.576 / 40.121 (3.468), m=126 13.372 / 40.961 (3.064), split 2 m=196 16.891 / 48.249 (2.836); N=256 K=6144 split-2 exchange per wave m=512 7.888 / 30.482 (3.861); split-4 compare-and-swap chain per tile m=1024 10.838 / 22.257 (2.054); N=64 K=4096 m=4096 split 4 reset-then-add 10.794 / 19.114 (1.776); over every GPU's runs acq_rel / monotonic 1.764 / 2.384 / 3.453 / 3.058 / 2.838 / 3.839 / 2.041 / 1.747 in the order above, fences / `sc1` 3.121 / 3.042; `sc1` partial stores and loads against plain ones with agent release and acquire fences: N=256 m=512 7.888 / 24.778 (3.139), m=1024 10.838 / 33.099 (3.052); copy of the same kernel 1.000; ISA at N=256 m=512: acq_rel 2 `buffer_wbl2` and 2 `buffer_inv` around its 2 swaps, monotonic none, fences 1 and 1; every arm 49 dB SNR against the unchanged kernel (87.6 at N=64) (bf16 GEMMs) check: checks/gemm__wait_free_fold__01_how_to_write_it/check_1.py
- E26 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, eager calls compared bit for bit with a clean call, output prefilled with NaN, run again on a second GPU] scratch filled with random bytes before each of 40 calls alternating two inputs, 120 calls a case: reset-then-add counter N=64 K=4096 m=4096 split 4, 0 elements differing in every call; the same with the reset never taken, all 262,144 outputs unwritten in every call from the first; 0 in every call also on the N=2048 K=7168 m=56 per-(tile, wave) reset-then-add counter, the N=256 K=6144 m=512 split-2 exchange with sentinel and the N=256 K=6144 m=1024 split-4 tagged compare-and-swap chain (bf16 GEMMs) check: checks/gemm__wait_free_fold__01_how_to_write_it/check_3.py
- E27 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] split-2 exchange per wave against one tagged compare-and-swap word per tile (thread 0, barrier, flag through LDS), N=256 K=6144: m=256 (32×32 tiles, 128 workgroups) 7.330 / 8.066 µs (1.103), m=512 (256 workgroups) 7.930 / 8.396 (1.058), m=1024 (512) 15.496 / 16.366 (1.055), m=2048 (64×64 tiles, 256) 16.252 / 16.816 (1.033), m=4096 (2048) 71.283 / 74.193 (1.041); copy of the exchange kernel 0.998; over every GPU's runs 1.102 / 1.057 / 1.054 / 1.033 / 1.040 (bf16 GEMM) check: checks/gemm__wait_free_fold__01_how_to_write_it/check_2.py
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, eager calls on streams masked to 4, 64 and 128 of 256 CUs, compared bit for bit with the full-GPU call, scratch filled with random bytes, 120 calls a case, run again on a second GPU] a polling split-2 fold (the owner polls its partner's tag word, then folds), N=256 K=6144 m=512, 131,072 outputs: partners half the grid apart in dispatch order 65,460–65,490 wrong per call on 4 CUs, 115,100–124,100 on 64, 93,610–113,100 on 128; a poll of a word never written, the same counts on 4 CUs and 130,900–131,000 and 111,000–121,500 on 64 and 128; partners 4 workgroups apart 0 on all three; the exchange (N=256 m=512), the compare-and-swap chain (N=256 m=1024) and the reset-then-add counters (N=64 K=4096 m=4096, N=2048 K=7168 m=56) 0 on all three (bf16 GEMMs) check: checks/gemm__wait_free_fold__01_how_to_write_it/check_3.py
- E29 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, outputs of 19 repeat calls on the same inputs compared bit for bit with call 1, run again on a second GPU] N 6144 × K 16384: the last-arrival fold in split order and a separate fixed-order reduce 0 differing elements at m 32, 64 and 128; each split adding its partial into one zeroed fp32 plane with fp32 atomics, then a copy to bf16: median 4 (1–6) at m=32, 8 (2–15) at m=64, 36 (21–48) at m=128 (bf16 GEMM) check: checks/gemm__wait_free_fold__03_when_it_applies/check_2.py
- E30 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, the final ISA dumped with the compile cache off, instructions counted, run again on a second GPU] `s_sleep` and loops around `sc0 sc1` loads: 0 and 0 in the per-element slot fold (N=384 K=7168 m=256), the per-wave slot fold (N=2048 K=7168 m=64), two counter folds (N=6144 K=16384 m=128, and m=256 with 1 compare-and-swap loop holding no load), the exchange (N=256 K=6144 m=512), the reset-then-add counter (N=64 K=4096 m=4096) and two N=896 K=7168 kernels (m=64 slots, m=128 counter; a third reading every partner's 32-bit tag at m=64); the per-element fold: 4 `buffer_store_dwordx4 sc0 sc1`, `s_waitcnt vmcnt(0)`, 16 `buffer_load_dwordx4 sc0 sc1`, no `buffer_wbl2` or `buffer_inv`; the N=896 m=128 build that re-reads its partners' slots with `s_sleep` after its counter is full: 1 `s_sleep`, 2 loops around scoped loads; no `sc0 sc1` stores in the N=256 exchange (`sc1` alone) or the N=896 m=64 slots (no scope bits) (bf16 GEMMs) check: checks/gemm__wait_free_fold__05_how_to_confirm_it_took_effect/check_2.py
- E31 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 processes of 3 tries each, eager calls on streams masked to 16 and 64 CUs, alone and beside a second call on other inputs on a full-GPU stream, compared bit for bit with the call alone, run again on a second GPU] 0 differing and 0 non-finite elements at every place: N=6144 K=16384 compare-and-swap counter m=256 and 512, zeroed counter m=128; N=2048 K=7168 per-wave slots m=64; N=384 K=7168 per-element slots m=256; N=256 K=6144 exchange m=512; N=64 K=4096 reset-then-add m=4096; N=896 K=7168 slots m=64, counter m=128, the sleeping re-read m=128, every split reading 32-bit tags m=64; masks checked with an 8192 × 8192 × 8192 bf16 matmul, 0.77–0.79 ms full GPU, 2.6–3.1 ms on 64 CUs, 7.7 ms on 16 (bf16 GEMMs) check: checks/gemm__wait_free_fold__05_how_to_confirm_it_took_effect/check_1.py
- E32 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] one `torch.zeros(64, int32)` before the GEMM against the GEMM alone: N=4096 K=2048 m=8 8.668 / 4.624 µs (1.873), m=128 11.984 / 8.148 (1.471), N=128 K=6144 m=256 9.216 / 5.410 (1.703), N=6144 K=16384 m=512 104.824 / 101.453 (1.033); N 6144 × K 16384 split 4, counters `torch.zeros` per call against kept across calls (zeroed once, reset by the folder): m=32 36.080 / 32.305 (1.117), m=64 37.473 / 33.926 (1.104), m=128 54.473 / 50.372 (1.080); GEMM against itself 1.000 (bf16 GEMMs) check: checks/gemm__wait_free_fold__06_cost_and_risk/check_1.py
- E33 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 400 outputs per arm (200 rounds of one call on each of two streams), each against the same call made alone, outputs prefilled with NaN, run again on a second GPU] N 6144 × K 16384 m=64, wrong outputs of 400 in four arms (eager on one stream / eager on two streams / a replay on another stream beside eager calls on the capture stream / two graphs captured on one stream replayed on two): workspace cached per (device, stream) 0 / 0 / 139–197 / 200–269 (an earlier set of three processes 48–92 and 22–59 in the two graph arms; over the ten runs of the frozen check medians 34 and 21); partials `torch.empty` and counters `torch.zeros` in every call 0 / 0 / 0 / 0; each capture its own slice of a region zeroed once before capture 0 / 0 / 0 / 0 (bf16 GEMM) check: checks/gemm__wait_free_fold__06_cost_and_risk/check_2.py
- E34 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 200 calls alternating two inputs, each against the same call made alone, run again on a second GPU] reset-then-add counter kept across calls, N 6144 × K 16384 m=64 split 4, tile 0's word preset to 0 / 1 / 3 / 4: wrong calls of 200 0 / median 3 (1–4) / median 7 (7–34) / 200 (200–200), the word at 804 after 200 calls in the last case (an earlier set: 1–163 of 200 with a part-way word); over the ten runs of the frozen check medians 0 / 0.5 (unstable: 0 in some runs) / 5 / 200 (bf16 GEMM) check: checks/gemm__wait_free_fold__06_cost_and_risk/check_2.py
- E36 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, each output against the same call made alone, run again on a second GPU] per-(tile, wave) tag slots (64-bit tag `dispatch.id ^ rotl(queue.ptr, 32)`), N=2048 K=7168 split 4, m=16 and m=128: 0 wrong of 400 eager on one stream, eager on two streams, a replay beside eager calls on the capture stream, two graphs replayed on two streams; 0 wrong of 200 with the workspace filled with 0xFF before every call, and with one workspace reused and inputs alternating (bf16 GEMM) check: checks/gemm__wait_free_fold__06_cost_and_risk/check_2.py
- E37 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] split 4 across workgroups with per-(tile, wave) tag slots (16×32 tiles, 256 workgroups) against the whole-K kernel (16×8 tiles, 4 waves splitting K, 256 workgroups), N=2048 K=7168: m=1 7.490 / 6.648 µs (0.885), m=8 7.716 / 7.172 (0.930), m=12 7.816 / 8.075 (1.033), m=16 7.918 / 8.908 (1.126); m=32 8.862 against 12.096 on 32×8 whole-K tiles (1.367), m=64 11.028 against 18.540 on 64×8 (1.680); copy of the split kernel 0.999; over every GPU's runs 0.889 / 0.929 / 1.037 / 1.126 / 1.371 / 1.685 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_1.py
- E38 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] split 4 with per-element tagged slots against the whole-K kernel, N=384 K=7168: m=64 split on 16×64 tiles (96 workgroups) 7.787 µs, whole K on 8×16 tiles 5.924 (0.763); m=140 split on 32×64 tiles, 2 × 3 tiles per XCD (192 workgroups) 8.312, whole K on 16×16 tiles 7.420 (0.893); m=196 8.401 / 12.615 (1.502); m=256 8.539 / 12.948 (1.517); m=512 (384 workgroups, 4 × 3 tiles per XCD) 16.486 / 19.116 (1.160); XCD grouping at m=256: 2 × 3 8.539, 1 × 6 11.108 (1.301); at m=512: 4 × 3 16.486, 2 × 6 15.328 (0.930); copy of the split kernel 1.000 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_4.py
- E39 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] one-launch split-K with the last-arrival fold, counters zeroed in the call (256 workgroups), against a separate fixed-order reduce (sum over the planes and copy to bf16) with the same tiles and splits, and against split-K 1 with the same tile, N=6144: K=16384 m=32 (4 splits) 36.693 / 39.417 µs (1.077), split-K 1 81.478 (2.225); m=64 37.402 / 40.726 (1.089), 101.554 (2.715); m=128 (8 splits, 128×192 tiles) 48.043 / 48.311 (1.008), 180.471 (3.759); m=256 (4 splits) 74.713 / 79.417 (1.062), 186.164 (2.491); K=4096 m=64 16.513 / 19.330 (1.172), 31.237 (1.891); m=128 (8 splits) 27.174 / 26.792 (0.985), 52.365 (1.920); over every GPU's runs, reduce / fold 1.077 / 1.087 / 1.006 / 1.067 / 1.178 / 1.014 (unstable: the GPUs did not agree), split-K 1 / fold 2.227 / 2.711 / 3.527 / 2.407 / 1.892 / 1.826, in the order above; copy of the fold kernel 1.000 (bf16 GEMM) check: checks/gemm__wait_free_fold__03_when_it_applies/check_1.py
- E40 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] the same one-launch fold against split-K 1 on smaller tiles that fill all 256 CUs, N=6144: K=16384 m=128 48.533 / 119.921 µs (2.475), m=256 74.678 / 121.769 (1.630); K=4096 m=128 27.268 / 38.822 (1.422); copy of the fold kernel 0.999 (bf16 GEMM) check: checks/gemm__wait_free_fold__03_when_it_applies/check_3.py
- E41 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=2, graph timer with the cache flushed, arms interleaved, 32 readings each, run again on a second GPU] split 4, 228 workgroups: bounded-wait fold in which each split sums a quarter of the tile against a wait-free exchange-arrival tree whose root reads the other planes, N=3648 K=7168: m=24 12.092 / 11.982 µs (0.991), m=32 12.520 / 12.300 (0.983), m=40 12.264 / 13.856 (1.129), m=48 12.742 / 14.528 (1.131), m=56 14.720 / 15.172 (1.034), m=64 15.606 / 15.286 (0.983), m=80 15.064 / 17.790 (1.148), m=120 17.608 / 19.198 (1.090), m=160 21.132 / 22.566 (1.067), m=240 26.300 / 28.966 (1.098); the bounded-wait fold against itself 1.001; over every GPU's runs tree / bounded-wait fold m=24 0.988, m=32 0.983, m=40 1.096, m=48 1.097, m=56 1.035, m=64 0.985, m=80 1.104, m=120 1.087, m=160 1.067, m=240 1.102 (bf16 GEMM) check: checks/gemm__wait_free_fold__04_counter_signals/check_2.py
- E42 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU; wrong calls of 600 with the output prefilled with NaN and the scratch with 0xFF bytes before each call, half alternating with a call on a second stream, bitwise against the full fold] per-element tagged slots, split 4, N=384 K=7168: m=64 (16×64 tiles, 96 workgroups) / m=256 (32×64, 192) / m=512 (384): full fold 7.660 / 8.541 / 16.516 µs, 0 / 0 / 0 wrong; the one `s_waitcnt vmcnt(0)` between slot stores and partner loads removed 8.660 / 10.015 / 18.752 (1.126 / 1.173 / 1.135), wrong 165–191 / 0 / 0–2; store and wait without partner reads 6.524 / 7.708 / 13.388; no scratch store (partials only) 6.240 / 7.256 / 12.525; fold cost 1.424 / 1.291 / 3.992 µs, partner reads 1.138 / 0.836 / 3.128; copy of the full fold 1.000–1.004 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_5.py
- E43 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU; wrong calls of 600 as in E42] per-(tile, wave) tag slots, split 4, N=2048 K=7168, 256 workgroups: m=16 (16×32) / m=64 (64×32) / m=128 (64×64): full fold 7.913 / 11.037 / 14.062 µs; `vmcnt(0)` between tag store and tag reads removed 7.952 / 11.173 / 14.182 (1.004 / 1.015 / 1.010), 0 wrong in every arm; store, wait and tag check without peer plane reads 7.616 / 10.610 / 13.368; no scratch store, no tag 6.348 / 9.164 / 11.616; fold cost 1.562 / 1.874 / 2.441 µs, peer reads 0.295 / 0.443 / 0.700; copy of the full fold 0.998–1.001; over every GPU's runs, `vmcnt(0)` removed against full fold 1.004 / 1.017 / 1.011 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_3.py
- E44 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 200 calls a case compared bit for bit, a counter of waves passing the tag check over 600 calls, run again on a second GPU] per-(tile, wave) tag slots, split 4, N=2048 K=7168, m=16 / m=64: waves passing the check per (tile, wave) group, launch tag over 0xFF scratch 1.203 (1–3.234) / 1.469 (1.086–2.266), fixed tag 0xFF..FF over zeroed scratch 1.227 / 1.469, fixed tag over 0xFF scratch (every leftover word equal to the tag) 4 / 4; wrong calls of 200: 0 in every arm (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_7.py
- E45 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] split 4, N=2048 K=7168, 256 workgroups, per-(tile, wave) tag slots / tagged counter reset by compare-and-swap then one atomic add / tagged counter by compare-and-swap chain: m=16 7.908 / 7.959 / 8.888 µs, m=32 8.845 / 8.762 / 9.583, m=56 10.628 / 10.394 / 11.133, m=64 11.015 / 10.784 / 11.486, m=126 14.026 / 13.428 / 14.367, m=128 14.071 / 13.716 / 14.648; copy of the slot kernel 1.000; over every GPU's runs, time ratio reset-then-add counter / slots m=16 1.007, m=32 0.989, m=56 0.979, m=64 0.982, m=126 0.953, m=128 0.976, compare-and-swap chain / slots 1.126, 1.087, 1.050, 1.046, 1.018, 1.040 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_2.py
- E46 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] N=64 K=4096 split 4, reset-then-add counter, counters 256 B apart: m=2048 (128 workgroups) / m=4096 (256): partials only 6.694 / 7.895 µs, planes stored with `vmcnt(0)` and barrier 7.332 / 8.777, with the counter round trip 7.765 / 9.408, full fold 8.744 / 10.418 (arrival 0.430 / 0.629, peer reads 0.979 / 1.012); counters 8 B apart 9.016 / 10.500 (1.031 / 1.008; over every GPU's runs 1.034 / 1.016), 64 B apart 8.680 / 10.391 (0.993 / 0.997); against the unsplit whole-K kernel: m=1024 (64 workgroups) 8.236 / 5.332, m=2048 8.744 / 7.074, m=4096 10.418 / 14.268, m=8192 (512) 19.064 / 37.820; copy of the fold kernel 0.999 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_6.py
- E47 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, graph timer with the cache flushed, arms interleaved, 48 readings each, run again on a second GPU] N=256 K=6144, split across workgroups with a tagged per-wave counter against the same builder unsplit (4 waves splitting K): m=256 split 2 32×32 (128 workgroups) 7.408 / 16×16 (256) 6.341 µs; m=512 split 2 32×32 8.044 / 32×16 9.156 (256 each); m=1024 split 4 64×64 11.052 / 32×32 12.212 (256 each); m=2048 20.694 / 23.416 (512 each); copy of the split kernel 1.001 (bf16 GEMM) check: checks/gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_/check_8.py
