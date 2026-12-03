---
title: "MLA attention over one packed variable-length sequence, 257–16384 query rows against up to 262144 keys, 12 heads, QK head dim 192, V head dim 128, with and without a log-sum-exp output — fp8 operands: aiter's persistent assembly kernel on a per-shape work plan between a FlyDSL cast and a FlyDSL merge, an all-FlyDSL dual-wave kernel for an unmasked prefix chunk, and two fused FlyDSL kernels for short sequences"
kind: case
ops: [mla, attention]
dtypes: [bf16, fp8]
regimes: ["one sequence per call", "257-16384 query rows", "causal, keys = queries", "causal over a cached prefix, 33025-262144 keys", "no mask over a prefix chunk, 1664-131072 keys"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.5.0
basis: "measured N=1 for three rows of § Result; everything else is read from the kernels' source"
measured:
  - {metric: "baseline time / kernel time per size; the baseline is sglang's fp8 path for the same pass on aiter (three casts, heads tiled from 12 to 16, `mla_prefill_ps_asm_fwd` on the plan of aiter's planner, `mla_reduce_v1`); 8 paired rounds on the graph timer with the cache flushed before each call", value: "kernel_2/, causal with keys = queries: 8.85 at 257 rows, 3.77–4.05 at 893–3392, 2.22–2.77 at 8480–16384; kernel_1/, causal over a prefix: 1.75–3.06; kernel_1/, unmasked: 1.76–5.05", gpu: MI355X, workload: "kernel_2/ at its eight sizes and kernel_1/ at its six prefix and eight unmasked sizes (§ Result); one sequence, 12 heads, QK head dim 192, V head dim 128, sm_scale 192^-0.5", date: "2026-12"}
---

# Variable-length MLA with many query rows per head, 12 heads, QK 192 / V 128: a work plan around aiter's assembly kernel, and three FlyDSL attention bodies

Six delivered kernels for one op: per-head attention of a packed sequence's queries over that sequence's keys
(QK head dim 192, V head dim 128), causal and aligned at the end or unmasked, with or without each query's
log-sum-exp (LSE), q, k and v rounded to fp8 (e4m3) as the op allows. In three of them, and in the longer-sequence
paths of two more, the QK and P·V loops are not FlyDSL: they are aiter's persistent assembly kernel
(`mla_prefill_ps_asm_fwd`) at the native 12 heads, on a work plan built per shape, between a FlyDSL cast launch and
a FlyDSL merge launch. Three bodies are FlyDSL attention: an fp8 dual-wave kernel with a persistent launch
(unmasked prefix chunks), a bf16 kernel for a causal sequence of up to 1024 rows and an fp8 one for up to 257.
Three rows of § Result are measured on the book's clock; the rest is not timed yet. Other pages' measurements are
linked.

| Folder under `sources/mla_varlen_many_query_rows/` | Output | Mask and keys | Sizes it was built for (n_q, or n_q × n_kv) | What runs |
|---|---|---|---|---|
| `kernel_1/` (`kernel.py`, `ps_plan.py`) | output, LSE | all three: the one source was delivered once per form | causal, keys = queries: 257, 893, 1696, 2732, 3392, 8480, 9397, 16384. Causal over a prefix: 1696 × 132768, 2732 × 104093, 8480 × 139552, 16384 × 116352, 16384 × 131072, 16384 × 262144. Unmasked: 257 × 49152, 2732 × 35107, 3392 × 49152, 8480 × 131072, 16384 × 1664, 16384 × 65536, 16384 × 116352, 16384 × 131072 | cast; assembly kernel on aiter's plan, ported to Python; merge |
| `kernel_2/` (and `host_plan.py`) | output, LSE | causal, keys = queries | the same eight | up to 257 rows one fused FlyDSL launch; above, cast, assembly kernel on a cost-model plan, merge |
| `kernel_3/` (and `host_plan.py`) | output, LSE | unmasked | the eight unmasked sizes of `kernel_1/` | as `kernel_1/`, with per-shape plan tables |
| `kernel_4/` (12 files, entry `kernel.py`) | output, LSE | unmasked | 3072, 4096, 6144 and 7680 × 66048; 4632 × 62932; 4712 × 63012; 7680 × 33792 | cast with q prescaled; FlyDSL dual-wave fp8 attention, persistent launch; combine |
| `kernel_5/` (`kernel.py`, `short_attn.py`, `qkv_fp8.py`, `split_merge.py`) | output | causal, keys = queries | 893, 1696, 2732, 9397, 16384 | up to 1024 rows one FlyDSL bf16 launch; 1025–2047 rows aiter's assembly forward in group mode; from 2048 rows cast, assembly kernel on a dealt plan, merge of the split tiles |
| `kernel_6/` (`kernel.py`) | output | causal over a prefix | 257 × 33025, 893 × 35107, 1696 × 34464, 2732 × 35107, 2732 × 104093, 3392 × 36160, 8480 × 57344, 9397 × 104093, 16384 × 65536, 16384 × 131072 | cast; assembly kernel on a key-aligned plan; merge of the split tiles |

The files are the delivered sources, unchanged; a folder is one kernel, and its files import each other by name.
`host_plan.py`'s `piece_plan_host`, and `plan_host` given no `piece`, raise: no `ps_plan.py` has their `walk_plan`.

## Applies when

- **Op.** Sequence s's queries are rows `cu_seqlens_q[s]:cu_seqlens_q[s + 1]` of q, its keys and values rows
  `cu_seqlens_k[s]:cu_seqlens_k[s + 1]` of k and v (with no prefix, the queries' own rows). Causal, aligned at the
  end: query i of Lq queries over Lk keys reads keys 0 to Lk − Lq + i. Unmasked: every key (a prefix chunk whose
  keys all precede every query). Per head, logit = q · k × `sm_scale` over 192 values; the output is the
  softmax-weighted sum of v; the LSE is the natural log of the sum of exp(logit) over the keys read.
- **Operands.** q bf16 (n_q, 12, 192), k bf16 (n_kv, 12, 192), v bf16 (n_kv, 12, 128), int32 offsets, `sm_scale`
  fp32 (192^−0.5 at every size above); output bf16 (n_q, 12, 128), LSE fp32 (n_q, 12). One sequence per call.
- **fp8 allowed.** A kernel may round q, k and v to `float8_e4m3fn` at scale 1 first, as aiter's fp8 path does;
  the reference then attends over the rounded operands. `kernel_5/` below 2048 rows computes in bf16, unrounded.
- **Entry replaced.** aiter's `flash_attn_varlen_func`, with `return_lse` for the LSE form, as an MLA backend calls
  it over a step's new tokens (causal) and over each chunk of the cached context (unmasked; the caller merges the
  passes by their LSE). **Baseline:** sglang's fp8 path for the same pass on aiter: three `.to(float8_e4m3fn)`
  casts, the heads tiled from 12 up to 16 (the next head count aiter's `mla_reduce_v1` is built for),
  `mla_prefill_ps_asm_fwd` on the plan of aiter's planner (`get_ps_metadata_v1`; every tile reduced for the LSE
  form), then `mla_reduce_v1`. The assembly paths here run the same kernel at 12 heads, 12/16 of the baseline's QK
  and P·V work whatever the plan (read from both call sites, not measured).
- **Accuracy.** Bounded: output and LSE within the op's error bounds; every merge below runs in a fixed order.

## Counter-signals

- **More than one sequence.** No kernel of the family walks the offsets: each reads n_q and n_kv from the row
  counts and plans one sequence. `kernel_4/` asserts two offsets and `kernel_5/` raises for more; the other four
  plan the rows as one sequence whatever the offsets say. `kernel_4/`'s builder has a packed mode nothing launches.
- **Another head count or other head dims.** 12 heads is written into the plans as four clusters of three heads,
  each on two of the eight XCDs, and into the short kernel's grid as eight heads owned by one XCD each and four
  shared by two; most of those places fall back or misplace work without an error (§ Mechanism, What does not
  assert). The assembly kernel is aiter's, for QK 192 / V 128 in fp8; other head dims are not in these sources.
  For another shape start from a FlyDSL body: `kernel_4/` takes a QK head dim that is a multiple of 64 and a V
  head dim of 64 to 192 in steps of 32 and raises when its LDS does not fit; the short kernel of `kernel_5/` takes
  multiples of 64 but swizzles V for 8 or 16 blocks of 16 values a row only.
- **Per-size tables are the delivered sizes, not rules.** `kernel_2/` picks its causal plan from three sets of
  exact row counts and `kernel_3/` its unmasked plan from four tables of exact (n_q, n_kv); any other length takes
  the default plan without a message. None of `kernel_3/`'s eight delivered sizes is in its tables: there it runs
  `kernel_1/`'s plan. Re-race the families at the lengths served (`../attention/measurement.md` §8).
- **Short sequences leave the assembly path idle.** With keys = queries, aiter's plan leaves CU lists empty at
  257, 893 and 1696 rows (computed from the ported planner) and the call is still three launches; `kernel_2/` and
  `kernel_5/` use one fused launch there. Time small shapes with the host (`../attention/measurement.md` §6).
- **Merge depth grows with keys over queries.** A tile's partials are merged in one unrolled pass, compiled per
  depth: `kernel_1/` merges 34 partials a row at 1696 × 132768 causal and 32 at 257 × 49152 unmasked (computed),
  and a depth first met in serving compiles there. `kernel_2/` and `kernel_3/` round the depth up to a menu that
  a warm-up builds; deep merges are recorded as failing to launch with little free memory (S2).
- **Three or more launches a call.** Cast and merge are launches of their own, and in `kernel_1/` to `kernel_3/`
  a key range over 65536 keys is one assembly call per segment: a fixed cost (`../attention/split_kv.md` §1).
- **`kernel_4/`'s exp is a bit pattern**, a saturating float-to-int conversion with a linear mantissa, about 35 dB
  by `../attention/softmax.md` §4, and its fp8 q is rounded after a scale of `sm_scale` · log2 e · 8, so it is not
  the cast of q. That fits an op bounded on fp8-rounded attention only; rerun accuracy after touching the scales.
- **bf16 partials.** `kernel_4/`'s cut pairs and the short kernel's cut walks store bf16 partials (the assembly
  path's are fp32): merge error grows with the pieces (`../attention/split_kv.md` §5).
- **`kernel_4/`'s combine reads past its piece counts.** It loads a row's count, bounded at 1 GiB, before testing the
  row: if the rows it covers (from the first split q-block on) are an odd count under 256, its 4 padding rows read
  past the table (entries 12–15 of 12 at 5377 × 66048, computed). They store nothing; the delivered sizes are even.

## Mechanism

**One cast launch.** `kernel_1/`, `kernel_2/`, `kernel_3/` and `kernel_6/` allocate one fp8 buffer for q, k and v
and convert all three in one launch: each tensor is a flat run of 8-value rows, a 256-lane block owns 2 × 256
consecutive rows of one tensor (q's blocks first, then k's, then v's), a lane loads 16 bytes of bf16 non-temporal,
converts through fp32 (`cvt_pk_fp8_f32`) and stores 8 bytes; buffer sizes bound the tails, and a launch covers at
most 2^26 rows so offsets stay in int32. The inputs are read once, hence non-temporal; the stores keep the default
policy so the fp8 rows are cached for the next kernel (S1). `kernel_4/` stores with device scope (aux 16) and
writes its four unit descales in block 0; `kernel_5/` converts from bf16 pairs (`cvt_scalef32_pk_fp8_bf16`). A
tensor that is not contiguous sends the first four to three torch casts instead.

**The assembly kernel walks a work list.** There is one list per CU (256): workgroup w runs rows
`work_indptr[w]:work_indptr[w + 1]` of `work_info`, each a work `[batch, partial row or −1, first query row, end
query row, first key, end key, key offset, head range]`: a query tile of up to 256 rows of one head against one key
range. A work with partial row −1 writes the output; any other writes 256 fp32 partial rows and their LSE at that
row of two scratch buffers, for a merge launch. The key offset is 0 on a tile's last piece, else the keys from the
piece's end to the end of the keys (to the tile's causal end in `kernel_5/`). The kernels differ in the list:

- **aiter's plan, ported** (`kernel_1/`, the default of `kernel_3/`, non-causal pieces of `kernel_2/`; §1). The
  heads form gcd(heads, CUs) = 4 clusters of 3 heads on 64 CUs each; the tiles, ordered first, last, second,
  second to last, are walked once per cluster, a CU taking the same share of 128-key blocks for each of its 3 heads
  and a tile being cut where a share ends. Every tile is reduced: the LSE exists only in the partial path, and
  aiter's own planner offers that only from 0.1.23. The plan depends on (n_q, n_kv, mask) alone: built on the host,
  cached, copied in stream order (aiter's planner, by the source, writes device buffers on the null stream).
- **Each cluster on two XCDs.** Workgroup w runs on XCD w mod 8 (`../attention/grid_dispatch.md` §2). The ported
  plan's lists are permuted so cluster c takes the workgroups with w mod 8 in {2c, 2c + 1}; an XCD's L2 then holds
  the keys and values of 3 heads, not 12 (§2). Every other plan is built in that placement.
- **Key segments** (`kernel_1/` to `kernel_3/`; §3). A key range over 65536 keys is cut into segments, one
  assembly call each. Unmasked: every query reads each segment. Causal over a prefix of n_kv − n_q keys: the prefix
  is read unmasked in segments, then the queries' own keys in one causal call with as many keys as queries. All
  partials land in one scratch and a tile's descriptor lists them all. `kernel_6/` plans the prefix in one call.
- **Where a causal tile may be cut.** A tile of rows [256 t, 256 t + 256) reads keys [0, prefix + its last row +
  1). The cost-model, dealt and key-aligned plans cut it only at 128-key boundaries at or before `prefix + 256 t`
  (`c <= tile_q * t` in `kernel_2/`, `cut_max` in `kernel_6/`), so each piece but the last is read whole and the
  mask, which the assembly applies, falls in the last alone. The ported plan cuts where a CU's share ends.
- **Cost-model plans, causal, keys = queries** (`kernel_2/`; §5). The default cuts each tile's keys evenly into
  pieces of at most θ keys and places them longest first on the least loaded CU of the head's cluster, a CU's load
  being its keys plus `c0` keys per work; θ minimises the predicted busiest CU. Up to 16 tiles finer cuts are tried
  and taken when they save 128 modeled keys. At listed row counts three families replace it: a capacity plan (each
  tile over the smallest capacity that packs is cut once, pieces packed best fit), an exact partition (64 full
  tiles, none cut, three whole tiles a CU, 97 or 98 × 256 keys each; 16384 rows is its only shape on 256 CUs) and
  a pair-and-chain plan (short tiles paired, long ones laid end to end, at most two works a CU). From 893 rows
  the delivered sizes merge 1 to 5 partials a row on these plans, 2 to 14 on the ported one (computed).
- **Per-shape plans, unmasked** (`kernel_3/`; §5): one assembly call over all the keys, with the ported planner at
  a coarser key granularity, or with the CUs of an XCD pair walking the same key blocks together (`lockstep_plan`:
  tiles chained over r + 1 CUs at a block offset d; `segment_plan`: a CU per (tile, key segment), helper CUs for
  the tails; `packed_plan`: hand-built for 30 tiles over 60 blocks), each asserting coverage and placement.
- **Causal over a prefix, no LSE** (`kernel_6/`; §6). A tile that is not cut writes the output directly. Up to 20
  tiles every tile is cut at the same R ranges of X key blocks, one list per (range, tile, head), so a range's
  lists read the same keys together, and the other lists take the tails; it is used when its longest list is no
  longer than the unaligned packing's. Up to 63 tiles the same alignment with each list walking its cluster's 3
  heads is used when within 6 blocks of aiter's plan; otherwise aiter's planner, permuted.
- **Dealt plan, no LSE, keys = queries** (`kernel_5/`, from 2048 rows). One item per (head, tile), dealt longest
  first to the least loaded CU at a cost of keys / 128 + 1, then rebalanced by moves and swaps; tiles are cut into
  near-equal pieces only when the busiest CU exceeds 1.5 × the mean: none at 9397 and 16384 rows (no merge
  launch), seven tiles in two or three at 2732 (computed). From 1025 to 2047 rows the call goes to aiter's assembly
  forward in group mode, a group per 128-row block, longest first (`../attention/grid_dispatch.md` §4).

**The merge, and the LSE** (§4). One FlyDSL launch over a grid (blocks, tiles): a block is 256 lanes, 32 lanes × 4
fp32 per (query row, head) row, 8 rows a block. A tile's descriptor is `[first output row, rows, partial count,
first row of each partial]`, padded with the first partial. A lane loads each partial's LSE and 16 bytes of it,
takes m = the largest LSE, weighs partial j by `exp2((lse_j − m) · log2 e)` and a padded copy by 0, sums in
descriptor order, multiplies by the reciprocal of the weight sum and stores bf16; the row's first lane stores LSE
= m + ln(weight sum), −∞ for a row that read no key. The max is reduced first, the two-pass merge of
`../attention/split_kv.md` §1. The pass is unrolled to the deepest tile, with a shorter unroll behind a runtime
branch when it saves 15% of the loads. `kernel_2/` and `kernel_3/` round the depth up to a menu of 36 depths about
1.25× apart (a warm-up builds those up to 128), the padding leaving the result bit for bit that of the exact depth;
`kernel_2/` merges two row groups a block up to depth 16. `kernel_5/` and `kernel_6/` run the same merge without
the LSE store, over split tiles only.

**All-FlyDSL, unmasked, with LSE** (`kernel_4/`): FlyDSL's fp8 dual-wave attention with a persistent launch, the
exp folded into the QK MFMA and a token-major LSE.

- **Grid.** A workgroup is 8 waves, one per CU (`waves_per_eu` 1), on 256 query rows of one head: 32 rows a wave,
  a row on two lanes. Waves 4 to 7 take one extra barrier at entry, so the halves run one phase apart, one half's
  MFMAs over the other's softmax (`../attention/registers_occupancy.md` §8). A pair is a (256-row q-block, head).
  The plain launch's grid is (heads, q-blocks, splits), heads fastest. The persistent launch is one workgroup per
  CU; workgroup i runs the segments of row i of an int32 table, `count, (pair, first key tile, end key tile,
  partial slot or −1)…`, in a runtime loop, the prologue again per segment. All seven delivered sizes take it: 144
  to 360 pairs on 256 workgroups (computed). At QK head dim 192 q is not staged in LDS (that path stops at 128):
  a lane loads its row's 3 × 32 fp8 bytes from global memory once per segment.
- **Schedule** (§8). With more pairs than CUs, workgroup i first runs pair i whole and the other pairs' key tiles
  are cut evenly into one run per workgroup; with fewer, every pair is cut. A gang variant orders the rest
  head-major and gives the same key tiles of 8 or 4 pairs to workgroups on one XCD, to share its L2. Cuts fall on
  even tile indices and move onto a pair's first tile when close; the plan minimises the busiest workgroup's
  tiles plus 5 per segment. It is dropped, for whole rounds of unsplit q-blocks plus one split launch over the
  rest, when the split work is under 16 tiles a workgroup, when one unsplit round is about as short, or when a
  workgroup would need more than three segments (three, with no gang, over more than 160 MiB of keys and values).
- **K and V ring.** A key tile is 64 keys. Each wave copies its 8 rows of K (every eighth key) and its share of V
  to LDS with 16-byte global-to-LDS loads (`../attention/schedule_sync.md` §10): K as a 128-byte and a 64-byte
  band per row, 12544 bytes a tile, V 8192 bytes a tile, six tiles of each, 124672 of 163840 LDS bytes
  (computed). A trip consumes two tiles and issues the loads of the two tiles four ahead; each of its four phases
  ends with `s_waitcnt vmcnt(6)`, one trip's loads left in flight, and a fenced `s_barrier`.
- **QK and P·V on `mfma_scale_f32_32x32x64_f8f6f4`**, Sᵀ orientation: A = 32 keys × 64 dims from two 16-byte LDS
  reads, B = q, six MFMAs a tile; a lane holds 16 of a strip's 32 keys for its query row, so P stays in the lane
  as P·V's B (`../attention/mfma_layout.md` §4, §8). V is read by 16 transposed byte reads a tile, inline asm
  the wait pass does not track: hence the `s_waitcnt lgkmcnt(0)` before the second P·V (`../attention/lds.md` §2).
- **Softmax folded into the MFMA** (§7). q is cast at `sm_scale` · log2 e · 8, so the log2-domain logit is
  q · k / 8. The QK MFMA's E8M0 scale multiplies every product by 2^20 (the exponent field's 2^23 × 2^−3) and its
  accumulators start at the addend for the running max, so C is the argument of the bit-pattern exp2 with no VALU
  between (`../attention/softmax.md` §3, §4). While no lane of the wave exceeds the running max by more than a
  threshold (4 past 4096 keys, 6 up to it) nothing is rescaled (`../attention/softmax.md` §6.3); a rebase moves
  the scores, O, the sum and the next accumulators' start. P is scaled by 2^(log2 448 − threshold) to use e4m3's
  range, summed in fp32, then cast to fp8.
- **Epilogue and build.** A pair run whole stores bf16 output and LSE = m · ln 2 + ln(sum) − headroom · ln 2, one
  writer lane a row; a piece stores a bf16 partial and (m, sum). The combine (256 lanes, 32 a row) reads each
  pair's piece count, skips pairs stored whole and weighs piece i by `exp2(m_i − m_max)` · sum_i. Builds are keyed
  by a short menu (threshold, tile height, most pieces, table row width, first split row), not by token counts.
- **Measured elsewhere in the book on this body.** Deleting the `sched_barrier(0)` pair around the loop barriers
  was 2.5–3.0% slower at 3072 to 16384 query rows (`../attention/schedule_sync.md` §4); `s_setprio` windows were
  within 2% in both launches (§5 there); its LLVM option dict was 2.0–2.7% faster than another at three shapes
  (`../flydsl/attention.md` § schedule_sync §6). Causal it reverses the q-block axis
  (`../attention/grid_dispatch.md` §4).

**Fused bf16 kernel, causal, up to 1024 rows** (`kernel_5/short_attn.py`; §9). A workgroup is 8 waves on 64 query
rows of one head: wave w owns rows 16 (w mod 4) to + 15 and half w div 4 of each 64-key step, so two waves walk a
row group's keys and merge (max, sum, output) through LDS at the end. Q is staged once in LDS. A step's K and V
are copied by buffer-to-LDS loads into the buffer the step is not reading (two of each, one barrier a step,
`s_waitcnt vmcnt(0)` before it). K and V rows are unpadded in LDS and swizzled: K's chunk c of row r sits at c xor
((r >> 1) & 7) in its group of 8, V's 16-value block b at b xor (r & 7) (`../attention/lds.md` §4). Sᵀ = K Qᵀ on 12
`mfma_f32_16x16x32_bf16` a wave and step; P stays in the lane as B of Oᵀ = Vᵀ Pᵀ, Vᵀ from two transposed reads per
8 keys. Keys are walked from the diagonal down: only a walk's first step is masked, and later steps rescale behind
a branch when the step's max is over 2^8 above the reference. Walks longer than a cut length are split over two
workgroups on one XCD: each wave of a half publishes its rows (bf16 output, max, sum) with device-scope stores and
swaps a word tagged with the dispatch into the rows' arrival word; the half that finds its partner's word merges
both in half order, and no workgroup waits (`../attention/split_kv.md` §2, §3). One build per 64-row block count.
Measured elsewhere in the book on this body: `iglp_opt(1)` in the unmasked steps was 2.6–4.2% faster than no call
at 512 to 1024 rows and hand recipes 5.3–11.3% slower than it (`../attention/schedule_sync.md` §3).

**Fused fp8 kernel with LSE, causal, up to 257 rows** (`kernel_2/kernel.py`, `compile_small_attn`). One launch
of ⌈n / 16⌉ × 12 four-wave workgroups, one per (16-query block, head), longest block first, heads fastest, built
per block count. No operand goes through LDS: a lane loads its query row as six 16-byte chunks and converts them
to e4m3 once; wave w takes key blocks w, w + 4 and on, K loaded the same way, V as four 16-byte loads, one block
ahead. Sᵀ on six `mfma_f32_16x16x32_fp8_fp8`, P·V on eight `mfma_f32_16x16x16bf16_1k` with V rounded to e4m3 and
back in registers; the mask is a compare per key, a branch skips blocks past the query block, and every step
rescales through the P·V MFMA's C operand. The waves write (max, sum, Oᵀ) to LDS and after one barrier each
merges and stores a quarter of the columns; LSE = (max + log2 sum) · ln 2.

**How the forms differ in code.**

| | Causal, keys = queries | Causal over a prefix | Unmasked |
|---|---|---|---|
| LSE, `kernel_1/` | one causal assembly call | unmasked calls over the prefix segments, then the causal call | unmasked calls over the key segments |
| LSE, others | `kernel_2/`: fused launch or cost-model plan | none beyond `kernel_1/` | `kernel_3/`: a table plan in one call, else `kernel_1/`'s; `kernel_4/`: FlyDSL |
| No LSE | `kernel_5/`: three paths by row count | `kernel_6/`: one causal call, the prefix in the plan | not part of the op |

Without the LSE a tile that is not cut skips the merge (partial row −1), the descriptor lists split tiles only,
the merge launch is dropped when none is split and the merge has no LSE store; with it every tile is a partial.

**Tables and constants.**

| Constant | Where | Means | Depends on; to re-derive |
|---|---|---|---|
| `TILE_Q` 256, key granularity 128, `N_CU` 256 | plans | the assembly kernel's query tile, the planner's key block, CUs | the assembly kernel, the device (`kernel_4/` and `kernel_5/` read the CU count) |
| 4 clusters × 3 heads, 64 lists each | `_d1a`, cost-model and table plans, `_place` | heads per XCD pair | heads and XCDs: pick clusters that divide both and rewrite the placement |
| `KV_SEGMENT` 65536 | `kernel_1/` to `kernel_3/` | most keys per assembly call | not stated; `kernel_3/`'s tables and `kernel_6/` pass more in one call |
| `FILL_PLAN_N`, `PARTITION_PLAN_N`, `PAIR_CHAIN_N`; `c0` 448 and 640, `GUARD`, `SMALL_T` | `kernel_2/` | row counts per plan family; a work's fixed cost in keys | the lengths served; the cost of a work against a key (head dims, the assembly kernel): race the families per length |
| `PLAN_TABLE`, `LOCKSTEP_TABLE`, `SEGMENT_TABLE`, `PACKED_TABLE` | `kernel_3/` | per (n_q, n_kv): key granularity, key parts, segment shape | exact shapes; the lockstep and segment plans raise when a shape does not divide |
| `REDUCE_SPLITS`, `WARM_MAX_DEPTH` 128, two row groups to depth 16 | `host_plan.py`, `kernel_2/` | merge depths built, warm-up bound | free device memory (S2) |
| `OWN_PLAN_CHUNKS` 21, item costs 6, `ALIGNED3_MAX_TILES` 64, slack 6 | `kernel_6/` | lists per head (21 × 3 + 1 spare = 64), an item's cost in blocks | CUs per cluster over heads per cluster; costs by race |
| `SMALL_N_MAX` 257; `_SHORT_MAX_ROWS` 1024, `_FP8_MIN_ROWS` 2048, `_SPLIT_IMBALANCE` 1.5 | `kernel_2/`; `kernel_5/` | path bounds (257 rows: 17 blocks × 12 heads = 204 workgroups, one round); when to cut | heads × blocks against the CUs; race at the boundary lengths |
| `MIN_SPLIT_KV`, `SEG_COST` 5, `MIN_SEG_TILES` 16, `THREE_SEG_*`, `GANGS`, `PERSIST_MARGIN` 0.93 | `kernel_4/` | persistent plan gates, in 64-key tiles | a segment's fixed cost against a tile (head dims), cache size, CUs |
| threshold 6 or 4 at 4096 keys, `FOLD_LOGIT_LOG2` −3 | `kernel_4/` | rescale threshold and P headroom; logit factor 2^−3 | key count; the logits' range in e4m3 after the prescale |

**What does not assert.**

- `_d1a` returns the plan unpermuted when a CU list is empty or mixes clusters, or when there are not 4 clusters
  of 64 lists (§2): `kernel_1/` runs unpermuted at 257, 893 and 1696 rows with keys = queries.
- A size missing from a table takes the default plan. `kernel_3/` tries its tables in the order segment, packed,
  lockstep, granularity, so the granularity entries of the five shapes also in another table are dead.
- The partition, pair-and-chain and capacity plans return nothing for a shape they do not fit (the first two fit
  3 heads a cluster only) and the next family is tried.
- `kernel_2/`'s fused path needs contiguous bf16 tensors and `sm_scale` as a Python float, else the call takes the
  assembly path. Its bf16 QK branch is unreachable: fp8 is chosen up to 17 blocks, every size under the gate.
- `short_attn.py` cuts walks and maps heads to XCDs only when `heads == 12`; another head count gets a head-major
  grid with no cut. Its V swizzle is a permutation only for 8 or 16 blocks a row.
- `kernel_6/`'s `_place` builds lists for `N_HEADS // 3` clusters of 3 heads: other heads get no work.
- The merge gives a block 256 // (V head dim / 4) rows: rows stay unmerged unless that quarter divides 256.
- `kernel_4/` leaves the persistent launch by the gates above, split for unsplit when the workspace would pass
  1 GiB, and the 256-row tile for short key ranges, all silently; its shape limits (head dims, LDS, scale) raise.

## Code

### 1. The work list of the ported planner: clusters of heads, one walk per cluster

`kernel_1/ps_plan.py`. `clusters` is `math.gcd(num_heads_k, num_cus)`, `tgs` the CUs and `heads` the heads of a
cluster; `tiles` holds `(sequence, first query row, end query row, key blocks, keys)` per query tile; `capacity`
is a CU's share in key blocks. The inner loop is repeated for each head of the cluster from the same saved
position, so a CU reads the same key ranges for its 3 heads, and `partial` numbers the pieces alike in every
cluster.

```python
work_indptr, works = [0] * (num_cus + 1), []
for cluster in range(clusters):
    # each CU of the cluster takes its share of key blocks, the same for every head of the cluster
    tile = block = partial = 0
    for tg in range(tgs):
        for h in range(heads):
            head = cluster * heads + h
            head_range = ((head + 1) << 16) | (head & 0xFFFF)
            saved = (tile, block, partial)
            capacity = (average + 1 if tg < remainder else average) * per_unit
            while tile < len(tiles) and capacity > 0:
                b, qo_start, qo_end, n_blocks, kv = tiles[tile]
                kv_start = block + kv_indptr[b]
                if kv - block * block_size <= capacity * block_size:
                    # the rest of the tile; reduced even when whole (need_lse), unless it reads nothing
                    consumed = n_blocks - block
                    loc = -1 if consumed == 0 else qlen_granularity * partial
                    partial += consumed != 0
                    kv_end = min(kv_start + consumed, kv_indptr[b + 1])
                    works.append([b, loc, qo_start, qo_end, kv_start, kv_end, 0, head_range])
                    tile, block = tile + 1, 0
                else:
                    consumed = capacity
                    kv_end = min(kv_start + consumed, kv_indptr[b + 1])
                    kv_offset = kv_lens[b] - (kv_end - kv_indptr[b]) * block_size
                    works.append([b, qlen_granularity * partial, qo_start, qo_end, kv_start, kv_end, kv_offset, head_range])  # fmt: skip
                    partial += 1
                    block += consumed
                capacity -= consumed
            if h != heads - 1:
                tile, block, partial = saved
        work_indptr[cluster * tgs + tg + 1] = len(works)
```

At another head count the cluster count is gcd(heads, CUs): the walk carries over, the placement of §2 does not.

### 2. Each 3-head cluster on two XCDs, or the plan as it came

`kernel_1/kernel.py` (also in `kernel_2/`, `kernel_3/` and `kernel_6/`). `info[w][7] & 0xFFFF` is a work's head;
list i of cluster c moves to workgroup (i // 2) · 8 + 2c + i % 2.

```python
def _d1a(work_indptr, work_info):
    """Permute aiter's whole CU lists so each 3-head cluster sits on two XCDs (WG w runs on XCD w % 8)."""
    wi = work_indptr.tolist()
    info = work_info.view(-1, 8).tolist()
    n = len(wi) - 1
    clusters = {}
    for l in range(n):
        cs = {(info[w][7] & 0xFFFF) // 3 for w in range(wi[l], wi[l + 1])}
        if len(cs) != 1:
            return work_indptr, work_info
        clusters.setdefault(cs.pop(), []).append(l)
    if n != N_CU or len(clusters) != 4 or any(len(v) != 64 for v in clusters.values()):
        return work_indptr, work_info
    new = [None] * n
    for c, ls in clusters.items():
        for i, l in enumerate(ls):
            new[(i // 2) * 8 + 2 * c + (i % 2)] = info[wi[l] : wi[l + 1]]
```

Not this at another shape: `// 3`, `!= 4` and `!= 64` are 12 heads on 256 CUs, and both early returns, which an
empty CU list also takes, hand back the unpermuted plan silently. Derive the clusters from the head count.

### 3. Key segments, one assembly call each, and the merge descriptor

`kernel_1/kernel.py`, `_plan`. A piece is `(first query, end query, first key, end key, causal)`; `groups` maps a
query tile to its partial rows over all pieces. Each piece is planned as a one-sequence problem and called on
slices of q, k and v; an assert checks that the tiles of all pieces cover every query row once.

```python
pieces = []
if causal:
    prefix = n_kv - n_q
    pieces = [(0, n_q, i, min(i + KV_SEGMENT, prefix), False) for i in range(0, prefix, KV_SEGMENT)]
    for j in range(0, n_q, KV_SEGMENT):
        q_end = min(j + KV_SEGMENT, n_q)
        pieces += [(j, q_end, prefix + i, prefix + i + KV_SEGMENT, False) for i in range(0, j, KV_SEGMENT)]
        pieces.append((j, q_end, prefix + j, prefix + q_end, True))
else:
    pieces = [(0, n_q, i, min(i + KV_SEGMENT, n_kv), False) for i in range(0, n_kv, KV_SEGMENT)]
# ...
max_splits = max(len(rows) for rows in groups.values())
desc = []
for q_start, q_end in spans:
    ps = [r * N_HEADS for r in groups[(q_start, q_end)]]
    ps += [ps[0]] * (max_splits - len(ps))
    desc += [q_start * N_HEADS, (q_end - q_start) * N_HEADS, len(groups[(q_start, q_end)])] + ps
```

### 4. The merge: weights from the partial LSEs, the output and the LSE

`kernel_1/kernel.py`, `reduce_kernel`. `x` is the (query row, head) row within the tile, `g_lse` the partials'
LSE, `parts[j]` the lane's 4 values of partial j, `n_splits` the tile's partial count, `ms` the unroll depth. The
partials are normalized outputs, so the weights are the partials' own sums.

```python
for j in fx.range_constexpr(ms):
    prow = g_desc[base + fx.Int32(DESC_HEAD + j)] + x
    l = g_lse[prow]
    if j >= 1:  # an unsplit tile pads its one partial: weigh the copies 0
        l = (fx.Int32(j) < n_splits).select(l, neg_inf)
    lses.append(l)
    # ...
m = lses[0]
for j in fx.range_constexpr(1, ms):
    m = m.maximumf(lses[j])
zero = fx.Float32(0.0)
finite = m > neg_inf
m = finite.select(m, zero)
acc = [zero for _ in fx.range_constexpr(VEC)]
den = zero
for j in fx.range_constexpr(ms):
    w = fx.Float32(fx.rocdl.exp2(T.f32, ((lses[j] - m) * _LOG2E).ir_value()))
    den = den + w
    v = parts[j]
    acc = [acc[i] + w * v[i] for i in fx.range_constexpr(VEC)]
inv = fx.Float32((den > zero).select(fx.rocdl.rcp(T.f32, den.ir_value()), zero))
# ...
# log2(0) = -inf leaves a row that read no key at -inf
row_lse = m + fx.Float32(fx.rocdl.log(T.f32, den.ir_value())) * _LN2
```

`kernel_6/` masks from `j >= 2`, every tile it merges having two partials, and has no `row_lse`.

### 5. The per-size tables

`kernel_2/kernel.py` (causal, keys = queries: the first family that returns a plan is used, then `lpt_plan`) and
`kernel_3/kernel.py` (unmasked).

```python
FILL_PLAN_N = frozenset((6144, 7680, 15360))
PARTITION_PLAN_N = frozenset((16384,))
PAIR_CHAIN_N = frozenset((8480, 9397))
# ...
# Non-causal shapes with their own plan: one ASM call over all their keys, the key-block granularity of the work
# split (a multiple of 128) chosen per shape on measured ASM time.
PLAN_TABLE = {
    (1536, 66048): 512,
    (3072, 66048): 2560,
    (3906, 66048): 128,
    (6144, 66048): 640,
    (7680, 66048): 3712,
    (7680, 33792): 1920,
    (7680, 7680): 1280,
}
LOCKSTEP_TABLE = {
    (7680, 66048): 2,
    (7680, 33792): 2,
    (3072, 66048): 4,
}
SEGMENT_TABLE = {
    (1536, 66048): (5, 13, 1, 3),
}
PACKED_TABLE = {(7680, 7680)}
```

Of `kernel_2/`'s eight sizes, 257 takes the fused path, 893 to 3392 `lpt_plan`, 8480 and 9397 pair-and-chain and
16384 the partition; no capacity-plan size is among them. A lockstep value is the number of equal key parts: n_kv
must divide by 128 × parts, and tiles × parts must chain evenly over a cluster's 64 CUs.

### 6. Causal over a prefix without LSE: which plan, and the hard-coded clusters

`kernel_6/kernel.py`. `_aligned_items` returns `(longest list, items, heads per list)`; `_place`, whose first two
lines end the excerpt, turns items into CU lists. The six delivered sizes of up to 14 tiles take the first branch
(computed); 16384 rows is 64 tiles and takes aiter's planner.

```python
OWN_PLAN_CHUNKS = 21  # one list per head and chunk nearly fills the CUs, each cluster's lists on one XCD pair
# ...
def _plan(n_q: int, n_kv: int, device):
    n_tiles = (n_q + TILE_Q - 1) // TILE_Q
    if n_tiles <= OWN_PLAN_CHUNKS - 1:
        al = _aligned_items(n_q, n_kv, OWN_PLAN_CHUNKS, ALIGNED1_C_ITEM, spare=True)
        own = _own_items(n_q, n_kv, OWN_PLAN_CHUNKS, ALIGNED1_C_ITEM)
        if al is not None and al[0] <= _items_cost(own, ALIGNED1_C_ITEM):
            return _place(n_q, n_kv, al[1], al[2], device)
    if n_tiles < ALIGNED3_MAX_TILES:
        al = _aligned_items(n_q, n_kv, N_CU // 4, ALIGNED3_C_ITEM)
        if al is not None:
            # ...
            if _items_cost(al[1], 0) <= aiter_cost + ALIGNED3_SLACK:
                return _place(n_q, n_kv, al[1], [3] * len(al[1]), device)
    return _fp8_plan(n_q, n_kv, device)
# ...
    n_clusters = N_HEADS // 3
    xcd_per_cluster = 8 // n_clusters
```

### 7. The dual-wave kernel: q prescaled so that the QK MFMA's result is the exp's argument

`kernel.py`, `fmha_pipeline.py`, `fmha_op_gemm.py` and `fmha_op_softmax.py` of `kernel_4/`. `c_logit_scale` is
softmax scale × log2 e × the descales, 2^−3 here; `log2_scale` arrives as `FOLD_LOG2_SCALE`. The launch raises
unless softmax scale × log2 e × 2^3 is 1 within 1e-6. For other logits re-derive `FOLD_LOGIT_LOG2` so that the
prescaled q stays inside e4m3's range, and rerun accuracy.

```python
Q_PRESCALE = LOG2E * 2.0**-FOLD_LOGIT_LOG2  # q is rounded at sm_scale * this
ATTN_SCALE = 1.0 / Q_PRESCALE  # the softmax scale on the prescaled q: the fold's log2-domain logit factor
# ...
_EXP2_MANT_BITS = 23
_EXP2_BITS_SCALE = float(1 << _EXP2_MANT_BITS)
_EXP2_BITS_BIAS = float(127 * (1 << _EXP2_MANT_BITS) - 486411)
FOLD_LOGIT_LOG2 = -3  # log2 of the folded launch's log2-domain logit factor
FOLD_LOG2_SCALE = _EXP2_MANT_BITS + FOLD_LOGIT_LOG2
# ...
def _bits_exp2_addend(x):
    # ...
    return x * fx.Float32(_EXP2_BITS_SCALE) + fx.Float32(_EXP2_BITS_BIAS)
# ...
    bits = llvm.call_intrinsic(v16i32, "llvm.fptoui.sat.v16i32.v16f32", [as_mlir_value(x)], [], [])
    return Vec(bits).bitcast(fx.Float32)
# ...
        scale_a = (0x7F + log2_scale) * 0x01010101  # E8M0 2**log2_scale in each of the four bytes
# ...
        headroom = _p_headroom_log2(self.traits)
        nsm = self.c_zero_f - self.c_logit_scale * m_row
        if headroom > 0.0:
            nsm = nsm + fx.Float32(headroom)
        return _bits_exp2_addend(nsm)
```

### 8. The dual-wave kernel: when the persistent schedule is used

`kernel_4/kernel.py`, `_persist_plan`. `pairs` = q-blocks × heads, `tiles` the 64-key tiles (even, at least 4),
`sched` a workgroup's `[(pair, first tile, end tile)]`. At 6144 × 66048 the plan runs 256 pairs whole and cuts
the other 32 into 8 pieces each; at 7680 rows 104 pairs are cut in 3 or 4 (computed). The combine's depth is the
most pieces of a pair. Not this: the function's unbounded cache, two device tensors a plan (`kernel_5/` keeps 64 plans).

```python
if causal or n_kv < MIN_SPLIT_KV:
    return None
tiles = max((-(-n_kv // _FP8_BLOCK_N) + 1) // 2 * 2, 4)
gate = None
if pairs <= num_cu and _fp8_auto_kv_splits(1, N_HEADS, n_q, n_kv, False, num_cu, ROW_BLOCK) < 2:
    if tiles < THREE_SEG_MIN_TILES:
        return None  # a short shape the split-K launch would not split keeps its single unsplit round
    # a long one runs persistent only if its busiest workgroup beats the unsplit round by the margin
    gate = PERSIST_MARGIN * (-(-n_kv // _FP8_BLOCK_N) + _FP8_AUTOSPLIT_FIXED_TILES)
if (pairs - (num_cu if pairs > num_cu else 0)) * tiles < num_cu * MIN_SEG_TILES:
    return None  # too little split work per workgroup to pay for a segment
# ...
        span = max(sum(t1 - t0 + SEG_COST for _, t0, t1 in segs) for segs in sched)
# ...
if gate is not None and best[0] > gate:
    return None
# ...
kv_bytes = n_kv * N_HEADS * (QK_DIM + V_DIM)
three_ok = tiles >= THREE_SEG_MIN_TILES and (kv_bytes <= THREE_SEG_MAX_KV or gang)
if pairs > num_cu and (max_segs > 3 or (max_segs == 3 and not three_ok)):
    return None
```

### 9. The short kernel: cut walks sized to one round, and a grid decode for 12 heads

`kernel_5/short_attn.py`. `n_slots(t)` is the workgroups per head when walks longer than t 64-key steps are cut
in two; `f` is the workgroup id. At 893 rows: 14 blocks, 7 walks cut, 21 slots a head, a grid of 256 (computed).

```python
xcd_cap = n_cu // 8

def xcd_load(n_sl):
    # an XCD runs its own head whole and, of a shared head, slots 4q and 4q + 1 (or 4q + 2 and 4q + 3)
    return n_sl + sum(b % 4 < 2 for b in range(n_sl))

fits = [t for t in range(-(-max_steps // 2), max_steps + 1) if xcd_load(n_slots(t)) <= xcd_cap]
t_cut = fits[0] if heads == 12 and fits else max_steps
slots = n_slots(t_cut)
n_split = slots - n_blocks
xcd_heads = heads == 12 and xcd_load(slots) <= xcd_cap
grid = 8 * xcd_cap if xcd_heads else slots * heads
# ...
    if const_expr(xcd_heads):
        # ...
        x = f % 8
        i = f // 8
        own = i < fx.Int32(slots)
        h = own.select(x, fx.Int32(8) + x // 2)
        k = i - fx.Int32(slots)
        b = own.select(i, fx.Int32(4) * (k // 2) + fx.Int32(2) * (x % 2) + k % 2)
        b = (b < fx.Int32(slots)).select(b, fx.Int32(-1))
    else:
        h = f // slots
        b = f % slots
```

Not this at another head count: both `heads == 12` tests turn the cut and the XCD decode off without a message.
Derive the decode from heads against 8 XCDs, and the cut from slots × heads against the CUs.

## Result

The baseline is sglang's fp8 path on aiter (§ Applies when); the ratio is its time over the kernel's, per size.
Three rows are timed; "not timed" is not a result.

| Kernel | Form | Sizes | Baseline / kernel | Kernel time |
|---|---|---|---|---|
| `kernel_1/` | LSE, causal, keys = queries | its eight | not timed | not timed |
| `kernel_1/` *(field, E1)* | LSE, causal over a prefix | its six | 1.75–3.06 | 1,244–14,579 µs |
| `kernel_1/` *(field, E1)* | LSE, unmasked | its eight | 1.76–5.05 | 162–7,190 µs |
| `kernel_2/` *(field, E2)* | LSE, causal, keys = queries | its eight | 2.22–8.85 | 9–545 µs |
| `kernel_3/` | LSE, unmasked | its eight | not timed | not timed |
| `kernel_4/` | LSE, unmasked | its seven | not timed | not timed |
| `kernel_5/` | no LSE, causal, keys = queries | its five | not timed | not timed |
| `kernel_6/` | no LSE, causal over a prefix | its ten | not timed | not timed |

Two forms have more than one kernel, and which to start from is open until they are timed on the same tensors:
`kernel_2/` against `kernel_1/` at the eight causal sizes, and `kernel_3/` on its table plans against `kernel_4/`
at 3072 × 66048, 6144 × 66048, 7680 × 33792 and 7680 × 66048. Neither pair is timed yet.

## Unverified records

Recorded in comments of the kernels' sources, with the ruler each comment gives; no test case covers them.

- The cast's non-temporal loads at two rows a lane against default loads at one or two, timed on cast + assembly +
  merge in CUDA graphs: 0.4% to 1.8% less time at six causal-prefix shapes, all under the book's 2% line.
  Non-temporal stores made the cast alone 19% faster at 893 × 35107 and the assembly kernel slower by more (S1).
- Two row groups a merge block took the merge 0.5 µs under one at 3072 queries and 2.5 µs at 15360; a depth-448
  merge with two groups failed to launch with 8 GiB free, and at warm-up depth 768 failed with 8 GiB free and
  depth 384 with 4 (S2). No ruler is stated.
- In `kernel_4/`: P headroom past 4096 keys is said to outweigh the about 0.3% it costs, and a split in two of a
  causal shape to pay from about 50 key tiles per workgroup-per-CU, on causal self-attention at head dim 128 (S3).

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, baseline time / kernel time over paired readings of the library's graph timer (the call replayed in a CUDA graph, the cache flushed before each call), 8 rounds after one discarded, both arms in one process on one GPU] `kernel_1/` against sglang's fp8 path on aiter, n_q × n_kv: causal over a prefix 1696 × 132768: 3.06 (1,244.3 against 3,813.5 µs); 2732 × 104093: 2.56 (1,400.2 against 3,586.9 µs); 8480 × 139552: 2.05 (4,520.0 against 9,277.9 µs); 16384 × 116352: 1.78 (6,234.0 against 11,122.3 µs); 16384 × 131072: 1.78 (7,078.6 against 12,575.2 µs); 16384 × 262144: 1.75 (14,578.9 against 25,518.8 µs); unmasked 257 × 49152: 5.05 (198.6 against 1,002.8 µs); 2732 × 35107: 2.56 (450.8 against 1,155.0 µs); 3392 × 49152: 2.48 (704.5 against 1,745.0 µs); 8480 × 131072: 2.00 (4,165.5 against 8,334.2 µs); 16384 × 1664: 2.85 (161.9 against 461.2 µs); 16384 × 65536: 1.81 (3,607.5 against 6,538.2 µs); 16384 × 116352: 1.77 (6,384.1 against 11,257.5 µs); 16384 × 131072: 1.76 (7,189.8 against 12,684.4 µs); output SNR 30 dB or more and lse 131 dB or more against the baseline's (LSE; 12 heads, QK 192, V 128, one sequence)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, the ruler of E1] `kernel_2/` against the baseline, causal, keys = queries, rows: 257: 8.85 (8.6 against 76.4 µs); 893: 4.02 (26.1 against 104.6 µs); 1696: 4.05 (34.5 against 139.9 µs); 2732: 3.90 (47.7 against 186.0 µs); 3392: 3.77 (58.4 against 219.8 µs); 8480: 2.77 (186.9 against 517.8 µs); 9397: 2.70 (213.7 against 576.3 µs); 16384: 2.22 (545.4 against 1,207.7 µs); output SNR 35 dB or more, lse 144 dB or more (LSE; 12 heads, QK 192, V 128, one sequence)
- S1 a comment above the cast of `kernel_1/kernel.py` (also in `kernel_2/` and `kernel_3/`): non-temporal loads at unroll 2 against default loads at unroll 1–2, measured on cast + ASM + reduce in CUDA graphs, −1.2% at 893 × 35107, −0.6% at 2732 × 35107, −1.8% at 2732 × 104093, −0.5% at 9397 × 104093, −0.5% at 16384 × 65536, −0.4% at 16384 × 131072; unroll 2 beats 1, 3 and 4; non-temporal stores make the cast alone 19% faster at 893 × 35107 but the ASM slower by more; repeat count and flush not stated
- S2 comments in `kernel_2/kernel.py`: two row groups take the reduce 0.5 us under one at 3072 queries and 2.5 us at 15360; depth 448 failed to launch with 8 GiB free; at warm-up the deepest launches fail with an out-of-resources error, depth 768 with 8 GiB free and 384 with 4; ruler not stated
- S3 comments in `kernel_4/fa_fp8.py`: past 4096 keys the extra P headroom outweighs the about 0.3% it costs; the split-in-two crossover, measured on gfx950 with 256 CUs, causal self-attention, D = 128, min of 8 × 120, tracks key tiles over workgroups per CU at a ratio of roughly 50
