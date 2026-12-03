---
title: "Causal MLA of 5, 6 or 8 query tokens per request (a token and its drafts) over one rank's round-robin shard of an fp8 KV pool, 128 heads, 576-value rows — a chunk of one row's keys per workgroup on one round of the CUs; a per-batch table of even chunks or a split planned inside the launch; a row's chunks merged in the launch after a bounded wait (2-8 a row) or by a combine launch"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["5, 6 or 8 query tokens per request", "128 heads", "7,500-12,500 KV rows per request on the rank", "batch 1-2", "batch 3-48", "batch 96", "split-kv"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.5.0
basis: "measured N=1 for § Result at query length 5 and 6; everything else is read from the kernels' source"
measured:
  - {metric: "aiter's causal round-robin MLA (the yardstick of § Applies when) time / kernel time, per size, 8 paired rounds on the graph timer with the cache flushed", value: "1.69 at batch 1, 1.40 at 2, 1.26–1.29 at 6–24, 1.13 at 32, 1.29 at 48", gpu: MI355X, workload: "kernel_1.py without its clamp, behind its even-split table, query length 5, 128 heads, 7,500 KV rows a request on the rank, batch 1, 2, 6, 8, 12, 16, 24, 32, 48", date: "2026-12"}
  - {metric: "the same ratio, per size, same ruler", value: "1.60 at batch 1, 1.38 at batch 2", gpu: MI355X, workload: "kernel_3.py, query length 6, 128 heads, 12,500 KV rows a request on the rank, batch 1 and 2", date: "2026-12"}
  - {metric: "the same ratio, per size, same ruler", value: "1.16–1.25 at batch 6–96", gpu: MI355X, workload: "kernel_4.py, query length 5, 128 heads, batch 6, 10, 16, 24 at 12,500 KV rows a request on the rank and batch 48, 96 at 7,500", date: "2026-12"}
---

# Causal MLA of a token and its drafts on a round-robin KV shard: one chunk of a row per CU

Four FlyDSL sources serve aiter's causal MLA on one rank of a decode context-parallel group, at 128 heads and 5, 6
or 8 query tokens per request (§ Code says which file was built for which sizes). They share one structure: a
request's (query, head) pairs are cut into rows, a row's keys into chunks, one workgroup takes one chunk and has a
CU to itself, and a row's chunks are merged in chunk order. They differ in what a row is, how the chunk size is
found and where the merge runs. "batch" is the requests of a call, a "step" is 32 keys, a "local row" is a KV row
of a request that this rank holds. § Result was timed for this page at query length 5 and 6 and not at query length 8; a number quoted
from an op card was measured on the kernel its sentence names, and a number worked out from the source says
"estimated".

## Applies when

- **The op**: aiter's `mla_decode_fwd` called with `g_kv_indptr`, `cp_world_size`, `cp_rank` and `causal=True`, as
  vLLM verifies draft tokens under decode context parallelism. q is fp8 e4m3 (batch, query_length, 128, 576), the
  rope part last; the KV pool fp8 (n_slots, 1, 1, 576), one 576-value row a slot; `kv_indptr` and `g_kv_indptr`
  int32 (batch + 1); `kv_indices` int32; `q_scale` and `kv_scale` fp32 tensors of one element, read on the device;
  `sm_scale` and `cp_rank` host scalars; o bf16 (batch, query_length, 128, 512), lse fp32 (batch, query_length,
  128). Request b's shard on this rank is the pool rows `kv_indices[kv_indptr[b]:kv_indptr[b + 1]]`, local row j
  at global position j · cp_world_size + cp_rank. Of G = `g_kv_indptr[b + 1] - g_kv_indptr[b]` global tokens, query
  i sits at position G − query_length + i and reads the local rows at or before it. Logits are q · row · q_scale ·
  kv_scale · sm_scale over the 576 values, values row[:512] · kv_scale; a query reading no row gets o 0, lse −inf.
- **Few query rows per head against a long KV** (`../attention/split_kv.md`): 5–8 queries × 128 heads against 7,500
  or 12,500 local rows a request, each gathered through its own table entry from a pool of 16,777,216 rows. The
  sizes built for are in the table of § Code; every one has cp_world_size 8, cp_rank 7 and requests of equal
  length (`kv_indices` entries / batch local rows each).
- **Where the structure fits**: rows × chunks on one round of the CUs, one workgroup a CU: up to about 250 rows of
  128 heads at one chunk a row, and at fewer rows enough keys for 8 steps or more on every CU, 65,536 keys read a
  call on 256 CUs (estimated from the planner's floor).
- **Accuracy**: bounded. o within an SQNR of 20 dB of an fp32 reference, lse within 1e-3 absolute and relative.
- **Yardstick**: aiter's `mla_decode_fwd` with those arguments, behind the persistent schedule
  `get_mla_metadata_v1` plans once per `kv_indptr` (fast mode, `is_cp_round_robin`, page size 1, `kv_granularity`
  16, as many splits a request as the GPU has CUs), as vLLM's aiter MLA backend calls it.

## Counter-signals

- **A grid past the CUs turns the in-launch merge into a loss.** One workgroup is resident per CU (§ Mechanism),
  so all chunks of a row run at once only while rows × chunks ≤ CUs. The table of § Code 1 keeps its merged
  batches at 240 or 250 workgroups, but nothing checks it: a batch added with one chunk too many still builds. On
  a FlyDSL MLA decode of this shape (5 query rows × 128 heads a request, a 2000-tick bound) producer plus combine
  took 3.1–5.9% more time than the in-launch merge at 240 workgroups, a gain small enough to differ by GPU, and
  the merged launch 22% and 42% more than producer plus combine at 270 and 300 (`../attention/split_kv.md` §2, E62
  and E63). A stream limited to part of the CUs breaks residency the same way; the wait is bounded, so it costs time.
- **Requests of unequal length were not built for.** The even split cuts each row's own steps into k chunks, so
  the longest request's chunks set the wall; only the planner sizes every chunk from the batch's summed steps. On
  a 96-head fp8 MLA decode with one query and lengths uniform in 1–112431, one chunk size for all rows took 9–25%
  off per-row chunk sizes on the same grid (`../attention/split_kv.md` §4, E70): time `split=0` on mixed lengths.
- **Short KV, and two rounds.** The planner gives no chunk fewer than 8 steps: at batch 1 with 7,500 local rows it
  fills 150 of 256 workgroups (estimated, § Mechanism). The table's even chunks have no floor: 24 a row at batch 2
  are 10 steps each there (estimated). From 256 rows the planner's grid is 512 workgroups and the table's batch 96
  is 480, two rounds with one resident workgroup per CU (estimated); on the 96-head decode above two rounds took
  21% more time than one at batch 8, 6.5% more at 32 and no more at 64–96 (`../attention/split_kv.md` §4, E70).
- **`kernel_1.py` and `kernel_4.py` do not compare their query length and head count with q.** `QLEN` and `QHEADS`
  are module constants and `run` reads only `q.shape[0]`: a q of another query length indexes other rows with no
  error. `kernel_2_entry.py` asserts cp_world_size, query length and heads; `kernel_3.py` takes the query length
  from q. And `merge_slice`, their in-launch merge, stores every head of its slice: where query_length × heads is
  not a multiple of `NHEAD` the last row of a request has padding heads, which the whole-row store (`nvalid`) and
  both combine kernels (`hv < FLAT`) skip and it does not. The built shapes have none (640 and 1024 pairs).
- **A new key compiles on its first call.** `_build` is a `functools.cache` on (sm_scale, rows, the table length
  rounded up to a power of two, device, cp_rank, cp_world_size, split). sm_scale and cp_rank are compile-time
  constants, so every rank compiles its own kernels, and a new batch or a longer table compiles when it arrives,
  which may be inside a CUDA-graph capture (`../gemm/autotune.md` §5, §6). `kernel_2.py` adds the exact number of
  table entries to the key (its guessed plan uses it), so there each `kv_indices` length compiles.
- **Per call: scratch, a launcher, and a merge that can be wrong in silence.** Each call allocates its partials
  with `torch.empty` (§ Code 8) and goes through a `@flyc.jit` launcher, whose host time an eager caller pays
  (`../flydsl/attention.md` § measurement §6). The arrival words are not cleared: a leftover word equal to the
  launch's tag, or two queues whose tags collide, lets a chunk merge before its partners published. The partials
  need device-scope stores and loads (aux 16); one passing split count does not validate a cache policy
  (`../attention/split_kv.md` §2 and §3, E64).
- **Negative table entries.** Only `kernel_1.py` clamps them to row 0 (`kv_row`; its comment: a request with no
  row reads entry 0, which vLLM leaves at −1 under full CUDA graphs). The three other files form the row address
  from the entry as it is, 576 bytes before the pool for −1.
- **Paths no built size reaches.** `kernel_2.py` past 32 rows (batch 3 on) takes its combine launch, and at 256
  rows (16 requests) its host code divides by grid − rows, the grid being the CU count. `kernel_3_entry.py` past 3
  requests builds a per-row table with tensor ops on every call and runs a 96-head kernel of the one-query op,
  not reproduced here, in launches of at most 64 rows (its comment: that kernel's combine faults past 64). Past
  448 rows the planned split of `kernel_1.py` declares more than 160 KiB of LDS (estimated: 1 KiB per 64 rows).

## Mechanism

**Rows.** `kernel_1.py` cuts a request's query_length × 128 (query, head) pairs, in q's own query-major order, into
rows of `NHEAD` = 128: `RPR` rows a request, here one query a row (§ Code 2). A row reads the local rows its last
query sees: with L local rows and G global tokens, query i sees min(L, ⌊(G − QLEN + i − cp_rank) / cp_world_size⌋
+ 1) of them, none below position 0 (§ Code 4). While the queries span fewer positions than there are ranks, the
rows of a request read prefixes at most one key apart (estimated), so they share keys. A logit wave masks to its
own query's count in a wave-uniform branch.

**One workgroup, one chunk, two roles a step apart** (`kernel_1.py`; 12 waves, 3 a SIMD):

- Keys. Waves 5–10 DMA the step's 32 raw fp8 rows into an LDS tile, three 1 KiB async DMAs each, three steps ahead
  of their use (`DMAD`). The tile is piece-major, 16-byte piece c of key k at byte (32 c + k) · 16, so one DMA
  fills two pieces of all 32 keys. The table entries those DMAs need come the same way, 4 bytes a lane into a
  slot ring per gathering wave. A pool row's address is formed in 64 bits from a raw pointer (the pool can pass
  2^31 words). The gathering waves wait with an explicit `vmcnt` that leaves one unit, three key DMAs and a slot
  DMA, in flight, not with async marks, which make LLVM split the register file with AGPRs
  (`../flydsl/language/limits.md`).
- Logits. Waves 0–3 hold 32 heads of q each in registers for the whole chunk and issue nine
  `mfma_scale_f32_32x32x64_f8f6f4` a step at unit scale, A the keys read from the tile, three reads in flight, the
  next tile's first three issued ahead of the next step's barrier (`../attention/mfma_layout.md` §8).
- Softmax. A lane takes the max of its 16 logits; only when a ballot finds a head more than `TAU` (log2) above the
  carried reference are the cross-lane max, the new reference and alpha = 2^(old − new) computed
  (`../attention/softmax.md` §6.3; the four files use 8, 12 and 15). The weights go to LDS as fp16 and alpha as
  fp32, each in two parities, and the row sum adds the fp16-rounded weights (`../attention/softmax.md` §5).
- Values. Waves 4–11 work a step behind: each reads the previous tile transposed (`ds_read_b64_tr_b8`,
  `../attention/lds.md` §1–3), converts fp8 to fp16 exactly and issues `mfma_f32_16x16x32_f16`, A the values, B
  the weights, for its 4 value tiles × 8 head tiles; a head tile's accumulators are scaled by alpha only where a
  ballot finds an alpha other than 1. At the chunk's end they stage the normalized fp16 partial over the dead key
  ring, and the logit waves store the partial lse, −1e30 for a chunk that read no key.
- One workgroup barrier a step. The ring holds `DMAD` + 2 tiles: the one the logits read, the one the values read
  a step later, and the ones in flight. With one barrier a step the buffer count is the distance between a
  buffer's refill and its last read; on a 96-head fp8 MLA decode with one query, one tile too few took the output
  from 57 dB to −0.2 dB SNR (`../attention/schedule_sync.md` §10, E43).

**LDS and residency.** The declarations of § Code 3 come to 153 KiB (estimated; 128 KiB of it is the staged
partial, 128 heads × 512 × 2 B, which sizes the array the 90 KiB ring lives in), `kernel_2.py`'s to 91 KiB and
`kernel_3.py`'s to 82 KiB (estimated). A CU has 160 KiB, so one workgroup is resident per CU in all four files and
the grid is counted in rounds of the CU count (`../attention/split_kv.md` §4).

**Three splits, picked by the entry** (§ Code 1, § Code 3). `split` 1: one workgroup a row over the whole prefix,
its staged partial scaled by kv_scale and written as the output. `split` k > 1: k even chunks a row of
⌈steps / k⌉ steps each. `split` 0: the planner. The query-length-5 entry looks the batch up in a table and falls
to the planner for a batch the table does not name; the query-length-8 entry passes 0 at every batch. Under an
even split each XCD takes a contiguous run of workgroups in (request, chunk, row) order, so the rows of a request
that read the same keys sit on one XCD (§ Code 6); the planner applies no remap. On a FlyDSL MLA decode of this
shape that order made no difference to plain block order at 33–132 MiB of keys a call; plain order took 3.5%
longer at 198 MiB (batch 48), 3.1% at 264 MiB (batch 8, 60,000 keys a request) and 5.7% at 396 MiB (batch 96), the
first two small enough to differ by GPU, and no longer at 396 MiB with 4 chunks a row
(`../attention/grid_dispatch.md` §2, E41).

**The planned split** (§ Code 4, § Code 5). The grid is the smallest multiple of the CU count above the row
count. Every wave of every workgroup reads `kv_indptr` and `g_kv_indptr` and computes the same plan, a row a lane:
the smallest chunk length S, in steps and at least `MINSTEPS`, for which the rows' chunk counts Σ max(1,
⌈steps / S⌉) fit the grid, by bisection between ⌈total / grid⌉ and ⌈total / (grid − rows)⌉. Chunk b belongs to
the row whose range of the prefix-summed counts holds b, and a workgroup past the last chunk exits
(`../attention/split_kv.md` §4: one chunk size for the batch). Row-aligned chunks leave CUs idle when a row
cannot be cut again: 160 rows give 160 chunks. From `SPANROWS` rows the build adds row-spanning chunks: the rows
lie back to back in a virtual step space, each behind `SEGC` phantom steps that charge a chunk for starting a
row, and chunk b takes virtual steps [b·A, (b + 1)·A), A = max(`MINSTEPS`, ⌈virtual total / grid⌉). A chunk then
runs up to `MAXSEG` row segments, each a full pass of the body with its own partial slot. Worked from those
expressions for requests of equal length (estimated; 235 steps a row at 7,500 local rows, 391 at 12,500):

| Query length, batch | Rows | Grid | Row-aligned S, chunks | Row-spanning A | Plan used |
|---|---|---|---|---|---|
| 5, batch 1 | 5 | 256 | 8, 150 | not built under 28 rows | row-aligned, `MINSTEPS` binds |
| 5, batch 9 | 45 | 256 | 47, 225 | 43 | row-spanning |
| 5, batch 32 | 160 | 256 | 235, 160 | 152 | row-spanning |
| 8, batch 4 | 32 | 256 | 49, 256 | 50 | row-aligned: A + `SPANMIN` > S |
| 8, batch 40 | 320 | 512 | 391, 320 | 250 | row-spanning, two rounds |
| 8, batch 48 | 384 | 512 | 391, 384 | 300 | row-spanning, two rounds |

**Merging a row's chunks** (§ Code 3 fixes the path at build time):

| Chunks a row | Path |
|---|---|
| 1: `split` 1, or a planned row with one chunk | the workgroup writes o and lse; the combine skips the row |
| 2 to `MERGEKS` (8; 5 in `kernel_4.py`), even split | in the launch, each chunk merging its own slice of the heads |
| more, even split; any planned split | a combine launch |

In the launch (§ Code 7; `../attention/split_kv.md` §2 Bounded wait and §3 Arrival words give the protocol): a
chunk publishes its partial and lse with write-through stores, waits `vmcnt(0)`, and lane 0 of wave 0 ORs the
launch's tag and the chunk's bit into the row's 64-bit word, on a 128-byte line of its own (k arrival bits, k
abandon bits, the tag above). The chunk whose bit completes the mask stores zero and merges; the others poll
with an atomic OR of zero until the mask is full or their bit is gone, then merge. A chunk merges heads
[c·128 / k, (c + 1)·128 / k) of the row over all k partials in chunk order, weights 2^((lse − max) · log2 e), its
own partial from LDS and the partners' from memory. A waiter past `WAIT_TICKS` (2000 ticks of `s_memrealtime`,
100 MHz by its comment) publishes its own slice, sets its abandon bit by compare-swap and leaves, and the
completing chunk merges that slice too. Up to 7 chunks a row a value wave publishes its own columns of the
partial, the chunk's own slice excepted; at 8 every thread publishes the whole partial. On the FlyDSL MLA decode
of this shape, each chunk merging its slice was 10.3% faster than the last arrival merging the whole row at 30
rows × 8 and no different at 2–6 chunks a row (`../attention/split_kv.md` §2, E62); its output equalled the
two-launch path bit for bit at 2–6 chunks a row and differed in 70 elements by 1 bf16 ulp at 8 (E64 there).
The combine launch has two forms (`../attention/split_kv.md` §1 on its width). Under `WIDEROWS` rows: a workgroup
per (row, head), 4 waves of 128 columns each, a wave's 16-lane groups each merging every fourth chunk online and
meeting in a fixed tree. From `WIDEROWS` rows: 4 heads a workgroup, one wave each, the loads of 8 chunks in flight.

**The 8-wave kernels built for batch 1 and 2.**

- `kernel_2.py` (query length 8; § Code 9). Rows of 64 pairs, so a query is two rows and a request 16. Two logit
  waves and six value waves; the two value waves that share SIMDs with the logit waves take 2 value tiles each
  and issue all the key DMAs, 9 a step each. A 4-tile ring; the partial is stored straight from the accumulators,
  not staged. The grid is the CU count and the split the row-aligned plan. Its block order is XCD-contiguous and
  key-range-major (`_keymajor`), the logit waves load q for the row a host-side guess of the plan gives the
  workgroup while the real plan waits on `kv_indptr` (`_spec_plan`), and the kernel arguments are bare pointers
  preloaded into SGPRs (`../flydsl/gemm.md` § small_m §6). Up to 32 rows the merge runs in the launch: the row's
  word counts arrivals and hand-offs in 12 bits each under a 40-bit tag, a chunk that times out writes its tag
  into a hand-off word of its own and bumps the hand-off count, and the completing chunk scans those words only
  when the count is not zero. A row of at most `CB` chunks (16 and 8 at batch 1 and 2, estimated) is merged
  two-pass, the (head, chunk) weights computed once in the wave's LDS block; a longer row online.
- `kernel_3.py` (query length 6; § Code 10). A row is one query, and each chunk is run by two workgroups, one per
  half of the heads, so the planner fills half the CU count. No DMA: four value waves load 16-byte pieces of the
  keys two steps ahead into registers and store them into tiles of 32 rows pitched 592 bytes, three tiles
  rotating. Logits are `mfma_scale_f32_16x16x128_f8f6f4` over the 512 latent values and
  `mfma_f32_16x16x32_fp8_fp8` over the 64 rope values. From 12 rows (batch 2) the merge runs in the launch on one
  word per (row, half), a mask of at most 32 chunks (the plan's S is raised until no row has more), polled by
  volatile coherent loads; below (batch 1, 21 chunks a row, estimated) a combine launch of 2-wave workgroups.

**Porting to another query length, head count or batch.** Start from `kernel_1.py`.

| What | Depends on | For another shape |
|---|---|---|
| `QLEN`, `QHEADS` (§ Code 2) | query length, heads | set them; `QHEADS` a multiple of 32, so a logit wave's heads are one query's (a comment, not asserted) |
| `NHEAD` → `RPR`, `NQT`, `NQW` | heads a workgroup serves | rows a request = ⌈QLEN · QHEADS / NHEAD⌉; logit waves = NHEAD / 32; (`NWT` − `NQW`) · `PDV` · 16 must stay 512 and `NWT` · 16 ≥ NHEAD (neither asserted); `NGW` · `PPW` · 32 = 576 (asserted); the staged partial is NHEAD KiB of LDS |
| the entry's table (§ Code 1) | rows = batch · `RPR` against the CUs | its values are max(1, ⌊256 / rows⌋), but 24 where 25 fits at batch 2; 2–`MERGEKS` merge in the launch, more take a combine launch, whose wide form (under 32 rows) loads a row in one round when the value is a multiple of 4 up to 32; leave a batch out for the planner |
| `MINSTEPS`, `SEGC`, `SPANROWS`, `SPANMIN`, `MERGEKS`, `WIDEROWS`, `WAIT_TICKS`, `TAU`, `NR` | the built sizes; the source gives no measurement for them | race them at the new shape: `../attention/split_kv.md` §1–§4, `../attention/softmax.md` §6.3, `../attention/schedule_sync.md` §10 |
| the build key | batch, table length, rank, sm_scale | call every key once before a capture |

**What falls back or goes wrong with no error.** A batch the table does not name runs the planner. The
row-spanning plan is dropped for the row-aligned one when it saves fewer than `SPANMIN` steps or some chunk would
hold a fourth row segment (§ Code 5). A workgroup past the last chunk does nothing; a waiter that times out hands
its slice off. `WUNR` falls to `CUNR` for a chunk count that is not a multiple of 4 or is past 32. In
`kernel_2.py` a guess that does not give every row one chunk count turns the speculative q load off, a workgroup
placed on another row than the guess reloads q, and the key-range-major order is skipped when a request's rows
differ in chunk count. Not caught: another query length or head count in q, padding heads under the in-launch
merge, rows × chunks past the CUs (§ Counter-signals).

## Code

The whole kernels are in this book as delivered; an entry file imports its kernel under its delivered module
name (`decode_large` for `kernel_1.py` and `kernel_4.py`, `decode_small` for `kernel_2.py` and `kernel_3.py`).
One edit: `kernel_3_entry.py` imports the 96-head kernel this book lacks (also `decode_large`) past 3 requests only.

| File under `sources/mla_cprr_split_kv/` | Structure | Query length | Built for (local rows a request) |
|---|---|---|---|
| `kernel_1.py` (1,516 lines), `kernel_1_entry_q5.py` | 12 waves, a row of 128 heads; table or planner | 5 | batch 3–47 but 6, 8, 12, 16, 24, 32 (7,500). Batch 1, 2, 6, 8, 12, 16, 24, 32, 48 (7,500) run the same source without its clamp of negative table entries |
| `kernel_1.py` with `QLEN = 8`, `kernel_1_entry_q8.py` | the same, planner at every batch | 8 | batch 3–8, 10–30 in steps of 2, 40, 44, 48 (12,500) |
| `kernel_2.py` (1,485 lines), `kernel_2_entry.py` | 8 waves, a row of 64 pairs | 8 | batch 1, 2 (12,500) |
| `kernel_3.py` (1,199 lines), `kernel_3_entry.py` | 8 waves, two workgroups a chunk | 6 | batch 1, 2 (12,500) |
| `kernel_4.py` (1,416 lines), `kernel_4_entry.py` | `kernel_1.py` with a 4-tile ring (`DMAD` 2), `TAU` 8 and `MERGEKS` 5; a merging chunk publishes its whole partial from every thread and reads all k partials from memory; no key reads carried across the step barrier; no clamp of negative table entries | 5 | batch 6, 10, 16, 24 (12,500); batch 48, 96 (7,500) |

### 1. The entry's table of even chunks, and the argument that picks the split

`kernel_1_entry_q5.py`. `SPLIT` maps a batch to the chunks of a row; 1 is one workgroup a row, and a batch it does
not name gets 0, the planner. `kernel_1_entry_q8.py` is the same call with `split=0`.

```python
SPLIT = {2: 24, 6: 8, 8: 6, 10: 5, 12: 4, 16: 3, 24: 2, 48: 1, 96: 1}


def run(*, q, kv_buffer, kv_indptr, kv_indices, g_kv_indptr, q_scale, kv_scale, cp_world_size, sm_scale, cp_rank, o,
        lse):  # fmt: skip
    """Write the round-robin MLA verify of this request batch into o and lse."""
    _decode_large(q=q, kv_buffer=kv_buffer, kv_indptr=kv_indptr, kv_indices=kv_indices, g_kv_indptr=g_kv_indptr,
                  q_scale=q_scale, kv_scale=kv_scale, sm_scale=sm_scale, cp_rank=cp_rank, cp_world_size=cp_world_size,
                  o=o, lse=lse, split=SPLIT.get(q.shape[0], 0))  # fmt: skip
```

Rows are 5 · batch: 240 workgroups, 250 at batch 10, 480 at batch 96. Re-deriving it: § Mechanism, Porting.

### 2. The shape constants: rows, waves, ring, and the split and merge thresholds

`kernel_1.py`. `BI` is the keys of a step; `TPW`/`NQW` the 16-head tiles of a logit wave and the logit waves;
`PDV` the 16-value tiles of a value wave; `NGW`/`PPW` the gathering waves and their DMAs a step; `NSR` their
ring of table entries. Only `QLEN` and `QHEADS` follow the op's shape; the batch enters in `_build`.

```python
NHEAD = 128
QLEN = 5  # causal queries a request
QHEADS = 128  # heads a query
FLAT = QLEN * QHEADS  # (query, head) pairs a request, query-major: q, o and lse's own order
RPR = (FLAT + NHEAD - 1) // NHEAD  # rows of NHEAD flat heads a request; the last is part padding
DQK = 576
DV = 512
BI = 32
# Bytes of a raw fp8 tile, piece-major: (key k, 16-byte piece c) at (c BI + k) 16.
TILE8 = DQK * BI
NQK = DQK // 64  # 32x32x64 logit MFMAs a step (32 keys by 32 heads)
NR = 5  # key tiles in the LDS ring
DMAD = NR - 2  # steps a tile's async DMA is issued ahead of its use
VTW = max(NR * TILE8, NHEAD * DV * 2) // 4  # LDS words of the key ring, which the staged partial aliases
NQT = NHEAD // 16
# Waves 0 .. NQW - 1 run the logits and softmax of TPW head tiles of 16 each, as one 32-head MFMA a K read; the
# others run the value GEMM of PDV value tiles of 16 dims for all heads, one step behind, wave w on SIMD w % 4.
TPW = 2
NQW = NQT // TPW
NWT = 12
THREADS = NWT * 64
PDV = 4  # value tiles of 16 dims a value wave
...
# The value waves NQW + 1 .. NWT - 2 DMA every key tile into LDS; waves NQW and NWT - 1 gather none.
NGW = NWT - NQW - 2  # gathering waves
PPW = DQK // 32 // NGW  # 1 KiB DMAs (two pieces of 32 keys) a gathering wave a step
NSR = 4  # slot-index ring entries of a gathering wave (one step's 32 table entries, twice)
assert NSR > NR - 2
assert PPW * NGW * 32 == DQK
MINSTEPS = 8  # fewest steps a chunk is planned with
...
TAU = 12.0  # rescale threshold (log2 units): P may reach 2^TAU between rescales
QLA = 3  # logit-GEMM tile reads in flight ahead of their MFMA
MAXSEG = 3  # row segments of a chunk compiled straight-line
SEGC = 8  # phantom steps a row segment is charged in the chunk split: its fixed start and flush cost
SPANROWS = 28  # fewest rows compiled with row-spanning chunks
SPANMIN = 2  # steps the row-spanning split must save to be used
...
MERGEKS = 8  # most chunks a row merged in the partial launch
NXCD = 8  # XCDs of the device: block ids equal mod NXCD share one, and its L2
```

### 3. What a build fixes: split mode, grid, merge path, LDS

`kernel_1.py`. `split` is the entry's value. `MERGE` builds merge in the launch and launch no combine; `FULLPUB`
is its 8-chunk form (its comment's "~1.5-2%" states no ruler); `WUNR` is the wide combine's loads in flight a
lane. In `Shared`, `vt` is the key ring and later the staged partial, `pb`/`ab` two steps' weights and rescale
factors, `ib` 1 / sum per head, `ri`/`sg` the row-spanning plan's row table and segments, `sl` the entry rings.

```python
@functools.cache
def _build(sm_scale, rows, width, dev, cp_rank, cpw, split):
    """Compile the partial and combine kernels for one row count, table width (a power of two at least kv_indices'
    entries) and split: 1 runs one CTA a row, k > 1 k even chunks a row, 0 the planner's split."""
    ncu = torch.cuda.get_device_properties(dev).multi_processor_count
    WHOLE = split == 1
    KS = split if split > 1 else 0
    PLAN = not split
    if PLAN:
        nblk = ncu
        while nblk <= rows:
            nblk += ncu
    else:
        nblk = rows * split
    NGRP = (rows + 63) // 64 if PLAN else 1
    MERGE = 0 < KS <= MERGEKS
    # KS >= 8: all threads publish the whole staged partial after the CTA staging barrier (per-wave publish there
    # lost ~1.5-2% to it).
    FULLPUB = MERGE and KS >= 8
    # Wide combine: an even split's whole row in one round of loads when it fits, else CUNR chunks a lane a round.
    WUNR = KS // CSL if KS % CSL == 0 and 0 < KS // CSL <= 2 * CUNR else CUNR
...
@fx.struct
class Shared:
    """LDS: NR key tiles rotating by step; P and the rescale factors (two parities each), 1 / sum per head,
    and the row-spanning split's per-row (virtual start, steps, live length, first entry) and segment table.
    """

    vt: fx.Array[Int32, VTW, 16]
    pb: fx.Array[Int32, 2 * NQT * PWORDS, 16]
    ab: fx.Array[Float32, 2 * NWT * 16, 16]
    ib: fx.Array[Float32, NHEAD, 16]
    ri: fx.Array[Int32, 4 * 64 * NGRP, 16]
    sg: fx.Array[Int32, SEGQ * 4 * MAXSEG, 16]
    sl: fx.Array[Int32, NGW * NSR * 64, 16]
```

### 4. How many keys a row reads, and the planner's chunk length

`kernel_1.py`. `cpw` is cp_world_size, `G` and `L` a request's global tokens and local rows, `j` the row within
its request; lane l plans row l + 64 g. `lc` is the row's keys, cut to the compiled table `width`, `st` its
steps. The kernel bisects [lo, hi] for the smallest S whose `chunks(S)` sum fits `nblk`.

```python
def _seen(G, L, qi):
    """Local rows query qi of a request (G global tokens, L local rows) reads."""
    pos = G - fx.Int32(QLEN) + qi - fx.Int32(cp_rank)
    sn = (pos < fx.Int32(0)).select(fx.Int32(0), pos // cpw + fx.Int32(1))
    return (sn > L).select(L, sn)
...
ql = (j * NHEAD + fx.Int32(NHEAD - 1)) // QHEADS
ql = (ql > fx.Int32(QLEN - 1)).select(fx.Int32(QLEN - 1), ql)
ln = _seen(G, L, ql)
lc = (ln > fx.Int32(width)).select(fx.Int32(width), ln)
lc = (lc < fx.Int32(0)).select(fx.Int32(0), lc)
lc = ok.select(lc, fx.Int32(0))
st = (lc + fx.Int32(BI - 1)) // BI
...
def chunks(s):
    cs = []
    for g in range_constexpr(NGRP):
        c = (sts[g] + s - fx.Int32(1)) // s
        c = (c < fx.Int32(1)).select(fx.Int32(1), c)
        cs.append(oks[g].select(c, fx.Int32(0)))
    return cs

lo = (tot + fx.Int32(nblk - 1)) // nblk
lo = (lo < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), lo)
hi = (tot + fx.Int32(nblk - rows - 1)) // (nblk - rows)
hi = (hi < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), hi)
```

### 5. Row-spanning chunks, and the two tests that send the launch back to row-aligned ones

`kernel_1.py`. `vbase` is the rows' summed steps, each row charged `SEGC` more; `S` is entry 4's chunk length,
`ocnum` its chunk count; `rsr`/`stp` are a row's virtual start and steps, `rip` their table in LDS.

```python
A = (vbase + fx.Int32(nblk - 1)) // nblk
A = (A < fx.Int32(MINSTEPS)).select(fx.Int32(MINSTEPS), A)
spans = A + fx.Int32(SPANMIN) <= S
...
# At most MAXSEG segments a chunk, else the row-aligned split: rows r .. r + MAXSEG share a chunk iff row r
# ends in or past the chunk where row r + MAXSEG starts.
nbad = fx.Int32(0)
for g in range_constexpr(NGRP):
    ok, rt, lc, stp, rsr = grp[g]
    rn = lane + fx.Int32(64 * g + MAXSEG)
    okn = ok & (rn < fx.Int32(rows))
    nx = fx.Int32(fx.ptr_load(fx.add_offset(rip, okn.select(rn, fx.Int32(0)) * 4)))
    over = okn & ((rsr + stp - fx.Int32(1)) // A >= nx // A)
    nbad = nbad + _wsum(over.select(fx.Int32(1), fx.Int32(0)))
spans = spans & (nbad == fx.Int32(0))
nseg = spans.select(nseg, (b < ocnum).select(fx.Int32(1), fx.Int32(0)))
```

### 6. The block order of the table's splits, and an even chunk's key range

`kernel_1.py`. `b` is the block id, `nblk` the grid. The first lines run under any split but the planner: XCD
`b % 8` takes a contiguous run of the (request, chunk, row) order. Then, for chunk `sc` of row `sr` with `slc`
keys: the segment (row, first slot, slots, place in the row, slot, first key, end, steps, first table entry).

```python
if const_expr(not PLAN):
    # Each XCD runs a contiguous run of the CTAs in request-chunk-major order, so the RPR CTAs reading the
    # same keys share its L2.
    xx = b % NXCD
    xl = (
        xx * (nblk // NXCD)
        + (xx < fx.Int32(nblk % NXCD)).select(xx, fx.Int32(nblk % NXCD))
        + b // NXCD
    )
    xu = xl // RPR
    xj = xl - xu * RPR
    xq = xu // split
    b = (xq * RPR + xj) * split + (xu - xq * split)
...
sst = (slc + fx.Int32(BI - 1)) // BI
sS = (sst + fx.Int32(KS - 1)) // KS
sp0 = sc * sS * BI
sen = sp0 + sS * BI
sen = (sen > slc).select(slc, sen)
ssn = sen - sp0
ssn = (ssn < fx.Int32(0)).select(fx.Int32(0), ssn)
ssteps = (ssn + fx.Int32(BI - 1)) // BI
seg = (sr, sr * KS, fx.Int32(KS), sc, b, sp0, sen, ssteps, srt)
```

### 7. The in-launch merge: publish, arrive, complete or wait

`kernel_1.py`, `merge_row`. `fl_rs` is the buffer of arrival words, `FLP` words apart; `flush_out` publishes the
partial; `otag` says the word returned by the arriving OR carries this launch's tag; `full` is the mask of all k
arrivals; `waiter` polls up to `WAIT_TICKS` and may abandon. `mres`, shared through LDS as `mask`, names the
slices the workgroup merges.

```python
fline = row * (FLP * 4)
# Lane 0 of wave 0 alone performs the atomics: every other lane's offset is out of range, so dropped.
aoff = (lane == fx.Int32(0)).select(fline, fx.Int32(fl_bytes))
fv0 = Vec(rocdl.raw_ptr_buffer_load(T.i32x2, fl_rs, fline.ir_value(), zi, aux=SC1))
w_lo0 = fx.Int32(fv0[0])
w_hi0 = fx.Int32(fv0[1])
flush_out(sc)
# Every partial and LSE store of the CTA has landed before its bit says so.
rocdl.s_waitcnt(vmcnt=0)
fx.barrier()
...
arrived = otag.select(o_lo & fx.Int32(AMASK), fx.Int32(0)) | mybit
aband = otag.select((o_lo >> KS) & fx.Int32(AMASK), fx.Int32(0))

def completer():
    # The word goes back to zero for the next launch; waiters take their bit's absence as complete.
    _bstore(Vec.from_elements([fx.Int32(0), fx.Int32(0)], Int32).ir_value(), fl_rs, aoff)
    return [(mybit | aband).ir_value()]
...
mres = fx.Int32(_if_else(arrived == full, completer, waiter, [T.i32])[0])
...
mask = _uni(fx.Int32(fx.ptr_load(fx.add_offset(mkp, 0))))
obase = rqb * FLAT + rqj * NHEAD
for s_ in range_constexpr(KS):
    if ((mask >> s_) & fx.Int32(1)) != fx.Int32(0):
        merge_slice(s_, cbase, sc, obase, ofp, po_rs, pl_rs)
```

Not this: a load of a partner's partial or lse issued before the wait. On the FlyDSL MLA decode of this shape a
merge that read them without waiting returned 0.20–1.56 million wrong elements over 4 calls at every split count
tested (`../attention/split_kv.md` §2, E64).

### 8. What a call launches and allocates

`kernel_1.py`. One launch of `nblk` workgroups of 768 threads, then no combine, or one of the two. `po` is a
128 KiB partial per slot, `pl` its lse, `mt` the arrival words (`MERGE`) or the combine's (first slot, slots)
per row; all three are allocated by every call and not cleared.

```python
@flyc.jit
def launch_all(q_t, kv_t, bt_t, ln_t, g_t, mt_t, po_t, pl_t, out_t, lse_t, qs_t, ks_t, stream: fx.Stream):
    part_kernel(q_t, kv_t, bt_t, ln_t, g_t, mt_t, po_t, pl_t, out_t, lse_t, qs_t, ks_t).launch(
        grid=(nblk, 1, 1), block=(THREADS, 1, 1), stream=stream
    )
    if const_expr(WHOLE or MERGE):
        pass
    elif const_expr(rows >= WIDEROWS):
        comb_kernel(po_t, pl_t, mt_t, out_t, lse_t, ks_t).launch(
            grid=(rows * (NHEAD // HG), 1, 1), block=(64 * HG, 1, 1), stream=stream
        )
    else:
        comb_wide(po_t, pl_t, mt_t, out_t, lse_t, ks_t).launch(
            grid=(rows * NHEAD, 1, 1), block=(64 * CSL, 1, 1), stream=stream
        )
...
po = torch.empty((NSLOT * NHEAD * DV,), dtype=torch.float16, device=q.device)
pl = torch.empty((NSLOT * NHEAD,), dtype=torch.float32, device=q.device)
# In-launch merge: uncleared arrival words, counted only under this launch's tag; else (first chunk, count).
mt = torch.empty((rows * (FLP if MERGE else 2),), dtype=torch.int32, device=q.device)
```

### 9. The 64-pair-row kernel: its wave table and what its build decides

`kernel_2.py`. A request is 8 · 128 / `NHEAD` = 16 rows. `VTILES` is the 16-value tiles of the six value waves,
in wave order (`VTILES_LASTPOLL` where the last wave polls): it sums to 32, each entry even because tiles are
stored in pairs, and its length is the value waves, `NWT` − `NHEAD` / 32. `FOLD` is the in-launch merge
(`SC1ROWS` is 32); `CB` the chunks a lane weighs per batch of loads (`MCH` is 32, `NU` 4096); `POLLW` polls.

```python
NHEAD = 64  # (query, head) pairs a row: two logit waves, a query's heads in two rows, no padding heads
...
NWT = 8
THREADS = NWT * 64
# 16-dim value tiles of value waves NQW .. (on SIMDs 2, 3, 0, 1, 2, 3), even for the paired store: the waves beside
# the logit waves take few to keep those SIMDs short, and a polling last wave takes fewer than its SIMD partner.
VTILES = (6, 6, 2, 2, 8, 8)
VTILES_LASTPOLL = (8, 8, 2, 2, 6, 6)
assert sum(VTILES) == DV // 16 and sum(VTILES_LASTPOLL) == DV // 16
assert all(v % 2 == 0 for v in VTILES + VTILES_LASTPOLL)
...
FOLD = rows <= SC1ROWS  # the chunks of a row merge it themselves after a bounded rendezvous
PSTORE = SC1 if FOLD else 0
ABOFF = rows * FLP  # int32 word of the per-slot hand-off words
CB = min(MCH, -(-nblk // rows))  # merge: chunks a lane weighs per load batch
# The wave that polls a row's arrival word: the last where a chunk's merge slice spans every wave, else wave 0.
POLLW = NWT - 1 if NU // CB > THREADS // 2 else 0
vtiles = VTILES_LASTPOLL if POLLW == NWT - 1 else VTILES
```

### 10. The two-workgroups-a-chunk kernel: its wave tables and where its merge runs

`kernel_3.py`. `HS` workgroups run a chunk, `HC` heads each, so the planner fills `nblk // HS` chunks. `VTILES` as
above; `VPAIRS` is the pairs of 16-byte pieces of every key a value wave gathers a step, 18 in all. `MAXCH` caps a
row's chunks under `FOLD`, the in-launch merge.

```python
NHEAD = 128
HS = 2  # CTAs a chunk, each half of the heads
HC = NHEAD // HS
...
# Value waves NQW.. take VTILES tiles and gather VPAIRS piece pairs of every key: the two on the logit waves' SIMDs
# gather none (fp8 QK leaves them MFMA slack), and the two gathering SIMDs hold the same tile count.
VTILES = (6, 6, 5, 5, 5, 5)
VPAIRS = (5, 4, 0, 0, 5, 4)
assert sum(VTILES) == DV // 16 and 2 * sum(VPAIRS) == DQK // 16
...
MAXCH = 32  # most chunks a row: a group's arrival mask is one 32-bit word
...
FOLDROWS = 12  # from this many rows the merge runs in the partial kernel; fewer rows run a separate combine
...
FOLD = rows >= FOLDROWS
```

## Result

The yardstick at every size is aiter's function, called as in § Applies
when; the ratio is aiter's time over the kernel's, per size, and the kernel time is in µs on the same clock. "Launched" is the partial kernel's grid.

Query length 5, 7,500 local rows a request, `kernel_1.py` behind the table of § Code 1 (batch 10 on the file as
copied, the other batches on the same source without the clamp of negative table entries) *(field, E1)*:

| Batch | 1 | 2 | 6 | 8 | 10 | 12 | 16 | 24 | 32 | 48 |
|---|---|---|---|---|---|---|---|---|---|---|
| Split | planner | 24 | 8 | 6 | 5 | 4 | 3 | 2 | planner | 1 |
| Launched | 256 | 240 | 240 | 240 | 250 | 240 | 240 | 240 | 256 | 240 |
| Merge | combine | combine | launch | launch | launch | launch | launch | launch | combine | none |
| aiter / kernel | 1.69 | 1.40 | 1.29 | 1.26 | not timed | 1.26 | 1.26 | 1.27 | 1.13 | 1.29 |
| Kernel time | 31.1 | 38.1 | 60.4 | 71.1 | not timed | 92.8 | 114.8 | 156.0 | 226.1 | 282.0 |

Query length 8, 12,500 local rows a request: `kernel_2.py` at batch 1 and 2, `kernel_1.py` with `QLEN = 8` and
the planner from batch 3; not timed for this page:

| Batch | 1 | 2 | 3 | 4 | 5 | 8 | 16 | 24 | 40 | 48 |
|---|---|---|---|---|---|---|---|---|---|---|
| Launched | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 256 | 512 | 512 |
| Merge | launch | launch | combine | combine | combine | combine | combine | combine | combine | combine |
| aiter / kernel | not timed | not timed | not timed | not timed | not timed | not timed | not timed | not timed | not timed | not timed |
| Kernel time | not timed | not timed | not timed | not timed | not timed | not timed | not timed | not timed | not timed | not timed |

`kernel_3.py` at query length 6 (12,500 local rows a request) and `kernel_4.py` at query length 5 (12,500 at
batch 6–24, 7,500 at batch 48 and 96) *(field, E2)*:

| File | `kernel_3.py` | `kernel_3.py` | `kernel_4.py` | `kernel_4.py` | `kernel_4.py` | `kernel_4.py` | `kernel_4.py` | `kernel_4.py` |
|---|---|---|---|---|---|---|---|---|
| Batch | 1 | 2 | 6 | 10 | 16 | 24 | 48 | 96 |
| Split | planner | planner | 8 | 5 | 3 | 2 | 1 | 1 |
| Launched | 256 | 256 | 240 | 250 | 240 | 240 | 240 | 480 |
| Merge | combine | launch | combine | launch | launch | launch | none | none |
| aiter / kernel | 1.60 | 1.38 | 1.16 | 1.18 | 1.19 | 1.18 | 1.25 | 1.20 |
| Kernel time | 30.9 | 46.0 | 88.4 | 121.5 | 177.4 | 252.1 | 293.4 | 580.6 |

At every timed size o agrees with aiter's to an SNR of 48 dB or more and lse to 116 dB or more *(field, E1, E2)*.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, paired readings of the library's graph timer (the call replayed in a CUDA graph, the cache flushed before each call), 8 rounds after one discarded, kernel and aiter in one process on one GPU] `kernel_1.py` without its clamp of negative table entries, behind `kernel_1_entry_q5.py`, against aiter's `mla_decode_fwd` (causal, round-robin shard, schedule planned once per `kv_indptr`), batch 1 / 2 / 6 / 8 / 12 / 16 / 24 / 32 / 48: aiter / kernel 1.69 / 1.40 / 1.29 / 1.26 / 1.26 / 1.26 / 1.27 / 1.13 / 1.29; kernel µs 31.1 / 38.1 / 60.4 / 71.1 / 92.8 / 114.8 / 156.0 / 226.1 / 282.0; aiter µs 52.7 / 53.2 / 77.9 / 89.7 / 117.0 / 144.3 / 197.5 / 256.0 / 364.3; o SNR 52 dB or more, lse 120 dB or more (query length 5, 128 heads, 7,500 KV rows a request on the rank, cp_world_size 8, cp_rank 7, pool of 16,777,216 rows)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, the ruler of E1] `kernel_3.py` at batch 1 / 2 (query length 6, 12,500 KV rows a request on the rank): aiter / kernel 1.60 / 1.38, kernel µs 30.9 / 46.0, aiter µs 49.2 / 63.4; `kernel_4.py` at batch 6 / 10 / 16 / 24 (query length 5, 12,500) and 48 / 96 (query length 5, 7,500): aiter / kernel 1.16 / 1.18 / 1.19 / 1.18 / 1.25 / 1.20, kernel µs 88.4 / 121.5 / 177.4 / 252.1 / 293.4 / 580.6, aiter µs 102.2 / 144.0 / 211.4 / 296.9 / 366.8 / 693.6; o SNR 48 dB or more, lse 116 dB or more (128 heads, cp_world_size 8, cp_rank 7, pool of 16,777,216 rows)
