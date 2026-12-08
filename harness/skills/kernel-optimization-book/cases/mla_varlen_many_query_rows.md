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
  - {metric: "baseline time / kernel time per size; the baseline is sglang's fp8 path for the same pass on aiter; 8 paired rounds on the graph timer with the cache flushed before each call", value: "kernel_2/, causal with keys = queries: 2.22–8.85; kernel_1/, causal over a prefix: 1.75–3.06; kernel_1/, unmasked: 1.76–5.05", gpu: MI355X, workload: "one sequence, 12 heads, QK head dim 192, V head dim 128, sm_scale 192^-0.5 (§ Result)", date: "2026-12"}
---

# Variable-length MLA with many query rows per head, 12 heads, QK 192 / V 128: a work plan around aiter's assembly kernel, and three FlyDSL attention bodies

Six kernels for one op: per-head attention of a packed sequence's queries over its keys (QK 192, V 128), causal
aligned at the end or unmasked, with or without the log-sum-exp (LSE), q, k, v rounded to fp8 e4m3. Most paths run
aiter's persistent assembly kernel (`mla_prefill_ps_asm_fwd`) at 12 heads on a per-shape work plan, between a
FlyDSL cast launch and a FlyDSL merge launch. Three bodies are FlyDSL attention: fp8 dual-wave with a persistent
launch (unmasked prefix chunks), bf16 causal up to 1024 rows, fp8 causal up to 257.

| Folder under `sources/mla_varlen_many_query_rows/` | Output | Mask and keys | Sizes (n_q, or n_q × n_kv) | What runs |
|---|---|---|---|---|
| `kernel_1/` (`kernel.py`, `ps_plan.py`) | output, LSE | all three forms | causal, keys = queries: 257, 893, 1696, 2732, 3392, 8480, 9397, 16384. Causal over a prefix: 1696 × 132768, 2732 × 104093, 8480 × 139552, 16384 × 116352, 16384 × 131072, 16384 × 262144. Unmasked: 257 × 49152, 2732 × 35107, 3392 × 49152, 8480 × 131072, 16384 × 1664, 16384 × 65536, 16384 × 116352, 16384 × 131072 | cast; assembly kernel on aiter's plan, ported to Python; merge |
| `kernel_2/` (and `host_plan.py`) | output, LSE | causal, keys = queries | the same eight | up to 257 rows one fused FlyDSL launch; above, cast, assembly on a cost-model plan, merge |
| `kernel_3/` (and `host_plan.py`) | output, LSE | unmasked | the eight unmasked sizes of `kernel_1/` | as `kernel_1/`, with per-shape plan tables |
| `kernel_4/` (12 files, entry `kernel.py`) | output, LSE | unmasked | 3072, 4096, 6144 and 7680 × 66048; 4632 × 62932; 4712 × 63012; 7680 × 33792 | cast with q prescaled; FlyDSL dual-wave fp8 attention, persistent launch; combine |
| `kernel_5/` (`kernel.py`, `short_attn.py`, `qkv_fp8.py`, `split_merge.py`) | output | causal, keys = queries | 893, 1696, 2732, 9397, 16384 | up to 1024 rows one FlyDSL bf16 launch; 1025–2047 aiter's assembly forward in group mode; from 2048 cast, assembly on a dealt plan, merge |
| `kernel_6/` (`kernel.py`) | output | causal over a prefix | 257 × 33025, 893 × 35107, 1696 × 34464, 2732 × 35107, 2732 × 104093, 3392 × 36160, 8480 × 57344, 9397 × 104093, 16384 × 65536, 16384 × 131072 | cast; assembly on a key-aligned plan; merge of split tiles |

`host_plan.py`'s `piece_plan_host`, and `plan_host` given no `piece`, raise: no `ps_plan.py` has their `walk_plan`.

## Applies when

- **Op.** Sequence s's queries are rows `cu_seqlens_q[s]:cu_seqlens_q[s + 1]` of q, keys and values rows
  `cu_seqlens_k[s]:cu_seqlens_k[s + 1]`. Causal, aligned at the end: query i of Lq over Lk keys reads keys 0 to
  Lk − Lq + i. Unmasked: every key (a prefix chunk). logit = q · k × `sm_scale`; LSE = ln Σ exp(logit).
- **Operands.** q bf16 (n_q, 12, 192), k bf16 (n_kv, 12, 192), v bf16 (n_kv, 12, 128), int32 offsets, `sm_scale`
  fp32 (192^−0.5); output bf16 (n_q, 12, 128), LSE fp32 (n_q, 12). One sequence per call.
- **fp8 allowed**: q, k, v rounded to `float8_e4m3fn` at scale 1, as aiter's fp8 path does; `kernel_5/` below 2048
  rows computes in bf16, unrounded.
- **Entry replaced**: aiter's `flash_attn_varlen_func` (with `return_lse` for the LSE form), as an MLA backend calls
  it over new tokens (causal) and over each cached-context chunk (unmasked, merged by LSE). **Baseline**: sglang's
  fp8 path on aiter: three casts, heads tiled from 12 to 16 (for `mla_reduce_v1`), `mla_prefill_ps_asm_fwd` on
  `get_ps_metadata_v1`'s plan, then `mla_reduce_v1`. The assembly paths here run 12 heads, 12/16 of the baseline's
  QK and P·V work (read, not measured).
- **Accuracy.** Bounded; every merge runs in a fixed order.

## Counter-signals

- **More than one sequence: not supported.** Every kernel plans one sequence from the row counts. `kernel_4/`
  asserts two offsets, `kernel_5/` raises; the other four silently plan the rows as one sequence.
- **Another head count or head dims: start from a FlyDSL body.** 12 heads is written into the plans (4 clusters of
  3 heads, each on two of eight XCDs) and into the short kernel's grid, and most places fall back or misplace work
  silently (§ Mechanism, Porting). The assembly kernel is aiter's, QK 192 / V 128 fp8 only. `kernel_4/` takes QK a
  multiple of 64 and V 64–192 in steps of 32 (raises when LDS does not fit); `kernel_5/`'s short kernel takes
  multiples of 64 but swizzles V for 8 or 16 blocks of 16 values a row only.
- **Any length other than the delivered sizes: re-race the plan families.** `kernel_2/` picks by exact row counts,
  `kernel_3/` by exact (n_q, n_kv); other lengths take the default plan silently. None of `kernel_3/`'s eight
  delivered sizes is in its tables: there it runs `kernel_1/`'s plan (`../attention/measurement.md` §8).
- **257, 893, 1696 rows with keys = queries: use a fused launch.** aiter's plan leaves CU lists empty there
  (computed) and the call is still three launches; `kernel_2/` and `kernel_5/` use one fused launch. Time small
  shapes with the host (`../attention/measurement.md` §6).
- **Many keys per query: merge depth grows.** `kernel_1/` merges 34 partials a row at 1696 × 132768 causal and 32 at
  257 × 49152 unmasked (computed), compiled per depth, so a new depth compiles during serving; `kernel_2/`,
  `kernel_3/` round up to a warm-up menu; deep merges are recorded failing to launch with little free memory (S2).
- **Three or more launches a call**: cast and merge are launches, and in `kernel_1/`–`kernel_3/` each 65536-key
  segment is one assembly call (`../attention/split_kv.md` §1).
- **`kernel_4/`'s exp is a bit pattern** (about 35 dB, `../attention/softmax.md` §4) and its fp8 q is rounded after
  a scale of `sm_scale` · log2 e · 8, not the cast of q: rerun accuracy after touching the scales.
- **bf16 partials** in `kernel_4/`'s cut pairs and the short kernel's cut walks (fp32 on the assembly path): merge
  error grows with the pieces (`../attention/split_kv.md` §5).
- **`kernel_4/`'s combine reads past its piece counts** when the rows it covers are an odd count under 256 (entries
  12–15 of 12 at 5377 × 66048, computed); it stores nothing there and the delivered sizes are even.

## Mechanism

**One cast launch** (`kernel_1/`, `_2/`, `_3/`, `_6/`): q, k, v into one fp8 buffer, 16 bytes bf16 loaded
non-temporal, `cvt_pk_fp8_f32`, 8 bytes stored with the default policy so the next kernel finds them cached (S1);
at most 2^26 rows a launch, int32 offsets. `kernel_5/` converts with `cvt_scalef32_pk_fp8_bf16`.

**The assembly kernel walks one work list per CU (256)**: entries `[batch, partial row or −1, first/end query row,
first/end key, key offset, head range]`, a tile of up to 256 query rows of one head against a key range; −1 writes
the output, else 256 fp32 partial rows and their LSE go to scratch for the merge. The plans:

- **aiter's plan, ported** (`kernel_1/`, default of `kernel_3/`; §1): 4 clusters of 3 heads on 64 CUs each, a CU
  taking the same share of 128-key blocks for each of its 3 heads; every tile reduced. Built on the host per
  (n_q, n_kv, mask), cached. Permuted so cluster c runs on XCDs 2c, 2c + 1 (§2,
  `../attention/grid_dispatch.md` §2): an XCD's L2 holds 3 heads' K and V, not 12.
- **Key segments** (`kernel_1/`–`_3/`; §3): one assembly call per 65536 keys; over a prefix, the prefix unmasked in
  segments, then one causal call over the queries' own keys. `kernel_6/` plans the prefix in one call.
- **Causal cuts at 128-key boundaries at or before `prefix + 256 t`** (cost-model, dealt and key-aligned plans), so
  only a tile's last piece holds the mask; the ported plan cuts where a CU's share ends.
- **Cost-model plans** (`kernel_2/`; §5): pieces of at most θ keys, longest first on the least loaded CU (load = keys
  + `c0` per work); at listed row counts a capacity plan, an exact partition or pair-and-chain. 1 to 5 partials a row
  from 893 rows, against 2 to 14 on the ported plan (computed).
- **Per-shape plans, unmasked** (`kernel_3/`; §5): one call over all keys, coarser granularity or an XCD pair's CUs
  walking the same key blocks together (`lockstep_plan`, `segment_plan`, `packed_plan`).
- **Key-aligned plan, no LSE** (`kernel_6/`; §6): up to 20 tiles every tile cut at the same key ranges so a range's
  lists read the same keys together; up to 63 tiles the same within 6 blocks of aiter's plan; else aiter's planner.
- **Dealt plan, no LSE** (`kernel_5/`, from 2048 rows): tiles cut only when the busiest CU exceeds 1.5 × the mean
  (none at 9397 and 16384). 1025–2047 rows: aiter's assembly forward in group mode (`../attention/grid_dispatch.md` §4).

**The merge** (§4): partial j weighed by `exp2((lse_j − m) · log2 e)`, summed in descriptor order, LSE = m + ln(weight
sum) (`../attention/split_kv.md` §1); unrolled to the deepest tile, `kernel_2/`, `kernel_3/` rounding the depth up to
a menu of 36 depths about 1.25× apart with a bit-identical result. Without the LSE an uncut tile skips the merge.

**All-FlyDSL dual-wave, unmasked, with LSE** (`kernel_4/`):

- **Grid**: 8 waves, one workgroup per CU, 256 query rows of one head; waves 4–7 one phase behind so MFMAs overlap
  softmax (`../attention/registers_occupancy.md` §8). Persistent launch at all seven sizes (144 to 360 pairs on 256
  workgroups, computed).
- **Schedule** (§8): with more pairs than CUs each workgroup runs one pair whole and the rest is cut evenly; dropped
  for unsplit rounds plus one split launch when split work is small or segments exceed three.
- **K/V ring**: 64-key tiles by 16-byte global-to-LDS loads (`../attention/schedule_sync.md` §10), six tiles each,
  124672 of 163840 LDS bytes (computed). **MFMA** `mfma_scale_f32_32x32x64_f8f6f4` in Sᵀ orientation, P kept in the
  lane (`../attention/mfma_layout.md` §4, §8); V by inline-asm transposed reads, hence `s_waitcnt lgkmcnt(0)`
  (`../attention/lds.md` §2).
- **Softmax folded into the MFMA** (§7): q cast at `sm_scale` · log2 e · 8, the E8M0 scale and the accumulators'
  start make C the bit-pattern exp2's argument (`../attention/softmax.md` §3, §4); rescale past a threshold (4 past
  4096 keys, 6 up to it; §6.3 there). Measured on this body: `../attention/schedule_sync.md` §4, §5;
  `../flydsl/attention.md` § schedule_sync §6.

**Fused bf16, causal, up to 1024 rows** (`kernel_5/short_attn.py`; §9): 8 waves on 64 rows of one head, two waves per
row group merging through LDS; K, V double-buffered, XOR-swizzled (`../attention/lds.md` §4); keys walked from the
diagonal so only the first step is masked; long walks split over two workgroups on one XCD that merge without
waiting (`../attention/split_kv.md` §2, §3; its `iglp_opt(1)`: `../attention/schedule_sync.md` §3).

**Fused fp8 with LSE, causal, up to 257 rows** (`kernel_2/kernel.py`, `compile_small_attn`): one four-wave workgroup
per (16-query block, head), no LDS for operands, fp8 Sᵀ and bf16 P·V MFMAs, one LDS merge.

**Porting: constants to re-derive.**

| Constant | Where | Depends on; to re-derive |
|---|---|---|
| `TILE_Q` 256, key granularity 128, `N_CU` 256 | plans | the assembly kernel, the device (`kernel_4/`, `kernel_5/` read the CU count) |
| 4 clusters × 3 heads, 64 lists each | `_d1a`, cost-model and table plans, `_place` | heads and XCDs: pick clusters that divide both, rewrite the placement |
| `KV_SEGMENT` 65536 | `kernel_1/`–`kernel_3/` | not stated; `kernel_3/`'s tables and `kernel_6/` pass more in one call |
| `FILL_PLAN_N`, `PARTITION_PLAN_N`, `PAIR_CHAIN_N`; `c0` 448 and 640 | `kernel_2/` | the lengths served, a work's cost against a key: race the families per length |
| `PLAN_TABLE`, `LOCKSTEP_TABLE`, `SEGMENT_TABLE`, `PACKED_TABLE` | `kernel_3/` | exact shapes; lockstep and segment plans raise when a shape does not divide |
| `REDUCE_SPLITS`, `WARM_MAX_DEPTH` 128 | `host_plan.py`, `kernel_2/` | free device memory (S2) |
| `OWN_PLAN_CHUNKS` 21, `ALIGNED3_MAX_TILES` 64, slack 6 | `kernel_6/` | CUs per cluster over heads per cluster (21 × 3 + 1 spare = 64); costs by race |
| `SMALL_N_MAX` 257; `_SHORT_MAX_ROWS` 1024, `_FP8_MIN_ROWS` 2048, `_SPLIT_IMBALANCE` 1.5 | `kernel_2/`; `kernel_5/` | heads × blocks against the CUs (257 rows: 204 workgroups, one round); race at the boundaries |
| `MIN_SPLIT_KV`, `SEG_COST` 5, `MIN_SEG_TILES` 16, `PERSIST_MARGIN` 0.93 | `kernel_4/` | a segment's fixed cost against a tile, cache size, CUs |
| threshold 6 or 4, `FOLD_LOGIT_LOG2` −3 | `kernel_4/` | key count; the logits' range in e4m3 after the prescale |

Silent fallbacks: `_d1a` returns the plan unpermuted unless 4 clusters of 64 lists (it does at 257, 893, 1696 rows
with keys = queries); a missing table size takes the default plan; `kernel_2/`'s fused path needs contiguous bf16
and a Python-float `sm_scale`; `short_attn.py` cuts walks and maps XCDs only when `heads == 12`; `kernel_6/`'s
`_place` gives work to `N_HEADS // 3` clusters of 3 heads only; the merge needs V head dim / 4 to divide 256;
`kernel_4/` leaves the persistent launch and the 256-row tile by its gates, silently (its shape limits raise).

## Code

Port from the whole folders (table at the top); each entry points into one and shows the lines that are the point.

### 1. The work list of the ported planner: clusters of heads, one walk per cluster

`kernel_1/ps_plan.py`, the `work_indptr` loop: each head of a cluster restarts from the same saved position. At
another head count the walk carries over, the placement of §2 does not.

```python
        for h in range(heads):
            head = cluster * heads + h
            head_range = ((head + 1) << 16) | (head & 0xFFFF)
            saved = (tile, block, partial)
            capacity = (average + 1 if tg < remainder else average) * per_unit
```

### 2. Each 3-head cluster on two XCDs, or the plan as it came

`_d1a` in `kernel_1/kernel.py` (also `kernel_2/`, `kernel_3/`, `kernel_6/`): list i of cluster c moves to workgroup
(i // 2) · 8 + 2c + i % 2. Not this at another shape: `// 3`, `!= 4`, `!= 64` are 12 heads on 256 CUs, and both
early returns hand back the unpermuted plan silently. Derive the clusters from the head count.

```python
    if n != N_CU or len(clusters) != 4 or any(len(v) != 64 for v in clusters.values()):
        return work_indptr, work_info
    new = [None] * n
    for c, ls in clusters.items():
        for i, l in enumerate(ls):
            new[(i // 2) * 8 + 2 * c + (i % 2)] = info[wi[l] : wi[l + 1]]
```

### 3. Key segments, one assembly call each, and the merge descriptor

`_plan` in `kernel_1/kernel.py`: pieces `(first query, end query, first key, end key, causal)`, each planned as a
one-sequence problem; then a descriptor per query tile listing its partial rows, padded with the first.

```python
if causal:
    prefix = n_kv - n_q
    pieces = [(0, n_q, i, min(i + KV_SEGMENT, prefix), False) for i in range(0, prefix, KV_SEGMENT)]
```

### 4. The merge: weights from the partial LSEs, the output and the LSE

`reduce_kernel` in `kernel_1/kernel.py`. The partials are normalized outputs, so the weights are their own sums;
`kernel_6/` masks from `j >= 2` and has no `row_lse`.

```python
for j in fx.range_constexpr(ms):
    w = fx.Float32(fx.rocdl.exp2(T.f32, ((lses[j] - m) * _LOG2E).ir_value()))
    den = den + w
    v = parts[j]
    acc = [acc[i] + w * v[i] for i in fx.range_constexpr(VEC)]
```

### 5. The per-size tables

`kernel_2/kernel.py` (causal: 257 takes the fused path, 893 to 3392 `lpt_plan`, 8480 and 9397 pair-and-chain, 16384
the partition) and `kernel_3/kernel.py` (`PLAN_TABLE`, `LOCKSTEP_TABLE`, `SEGMENT_TABLE`, `PACKED_TABLE` by exact
(n_q, n_kv)). A lockstep value is a count of equal key parts: n_kv must divide by 128 × parts.

```python
FILL_PLAN_N = frozenset((6144, 7680, 15360))
PARTITION_PLAN_N = frozenset((16384,))
PAIR_CHAIN_N = frozenset((8480, 9397))
```

### 6. Causal over a prefix without LSE: which plan, and the hard-coded clusters

`_plan` and `_place` in `kernel_6/kernel.py`. The six delivered sizes of up to 14 tiles take the first branch
(computed); 16384 rows is 64 tiles and takes aiter's planner. `_place` hard-codes clusters of 3 heads.

```python
    if n_tiles <= OWN_PLAN_CHUNKS - 1:
        al = _aligned_items(n_q, n_kv, OWN_PLAN_CHUNKS, ALIGNED1_C_ITEM, spare=True)
```

### 7. The dual-wave kernel: q prescaled so that the QK MFMA's result is the exp's argument

`kernel_4/` (`kernel.py`, `fmha_pipeline.py`, `fmha_op_gemm.py`, `fmha_op_softmax.py`). The launch raises unless
softmax scale × log2 e × 2^3 is 1 within 1e-6. For other logits re-derive `FOLD_LOGIT_LOG2` so the prescaled q
stays inside e4m3's range, and rerun accuracy.

```python
FOLD_LOGIT_LOG2 = -3  # log2 of the folded launch's log2-domain logit factor
FOLD_LOG2_SCALE = _EXP2_MANT_BITS + FOLD_LOGIT_LOG2
```

### 8. The dual-wave kernel: when the persistent schedule is used

`_persist_plan` in `kernel_4/kernel.py`. At 6144 × 66048 the plan runs 256 pairs whole and cuts the other 32 into 8
pieces each; at 7680 rows 104 pairs are cut in 3 or 4 (computed). Not this: the function's unbounded cache, two
device tensors a plan (`kernel_5/` keeps 64 plans).

```python
if causal or n_kv < MIN_SPLIT_KV:
    return None
tiles = max((-(-n_kv // _FP8_BLOCK_N) + 1) // 2 * 2, 4)
```

### 9. The short kernel: cut walks sized to one round, and a grid decode for 12 heads

`kernel_5/short_attn.py`; at 893 rows 7 walks cut, a grid of 256 (computed). Not this at another head count: both
`heads == 12` tests silently turn off the cut and the XCD decode; derive them from heads against 8 XCDs and the CUs.

```python
t_cut = fits[0] if heads == 12 and fits else max_steps
xcd_heads = heads == 12 and xcd_load(slots) <= xcd_cap
grid = 8 * xcd_cap if xcd_heads else slots * heads
```

## Result

Baseline time over kernel time, per size (§ Applies when for the baseline). Not timed on this clock: `kernel_1/`
causal with keys = queries, `kernel_3/`, `kernel_4/`, `kernel_5/`, `kernel_6/`.

| Kernel | Form | Baseline / kernel | Kernel time |
|---|---|---|---|
| `kernel_1/` *(field, E1)* | LSE, causal over a prefix, its six | 1.75–3.06 | 1,244–14,579 µs |
| `kernel_1/` *(field, E1)* | LSE, unmasked, its eight | 1.76–5.05 | 162–7,190 µs |
| `kernel_2/` *(field, E2)* | LSE, causal, keys = queries, its eight | 2.22–8.85 | 9–545 µs |

Open until timed on the same tensors: `kernel_2/` against `kernel_1/` at the eight causal sizes, and `kernel_3/` on
its table plans against `kernel_4/` at 3072 × 66048, 6144 × 66048, 7680 × 33792 and 7680 × 66048.

## Unverified records

From comments in the sources (rulers as each states); no test case covers them.

- Non-temporal cast loads 0.4% to 1.8% faster end to end, under the book's 2% line; non-temporal stores slowed the
  assembly kernel more than they sped the cast (S1). Deep merges failing to launch with little free memory (S2).
  `kernel_4/`'s P headroom and split-in-two crossover (S3).
- Stored with the six carried kernels, one later run each: 1.741–8.838 at 46 sizes, none under 1.05 *(field, E3)*.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, baseline time / kernel time over paired readings of the library's graph timer (the call replayed in a CUDA graph, the cache flushed before each call), 8 rounds after one discarded, both arms in one process on one GPU] `kernel_1/` against sglang's fp8 path on aiter, n_q × n_kv: causal over a prefix 1696 × 132768: 3.06 (1,244.3 against 3,813.5 µs); 2732 × 104093: 2.56 (1,400.2 against 3,586.9 µs); 8480 × 139552: 2.05 (4,520.0 against 9,277.9 µs); 16384 × 116352: 1.78 (6,234.0 against 11,122.3 µs); 16384 × 131072: 1.78 (7,078.6 against 12,575.2 µs); 16384 × 262144: 1.75 (14,578.9 against 25,518.8 µs); unmasked 257 × 49152: 5.05 (198.6 against 1,002.8 µs); 2732 × 35107: 2.56 (450.8 against 1,155.0 µs); 3392 × 49152: 2.48 (704.5 against 1,745.0 µs); 8480 × 131072: 2.00 (4,165.5 against 8,334.2 µs); 16384 × 1664: 2.85 (161.9 against 461.2 µs); 16384 × 65536: 1.81 (3,607.5 against 6,538.2 µs); 16384 × 116352: 1.77 (6,384.1 against 11,257.5 µs); 16384 × 131072: 1.76 (7,189.8 against 12,684.4 µs); output SNR 30 dB or more and lse 131 dB or more against the baseline's (LSE; 12 heads, QK 192, V 128, one sequence)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=1, the ruler of E1] `kernel_2/` against the baseline, causal, keys = queries, rows: 257: 8.85 (8.6 against 76.4 µs); 893: 4.02 (26.1 against 104.6 µs); 1696: 4.05 (34.5 against 139.9 µs); 2732: 3.90 (47.7 against 186.0 µs); 3392: 3.77 (58.4 against 219.8 µs); 8480: 2.77 (186.9 against 517.8 µs); 9397: 2.70 (213.7 against 576.3 µs); 16384: 2.22 (545.4 against 1,207.7 µs); output SNR 35 dB or more, lse 144 dB or more (LSE; 12 heads, QK 192, V 128, one sequence)
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 6 carried kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_1/`, n_q, n_kv: speedup (µs): (257, 257): 1.985 (38.6); (893, 893): 2.495 (42.1); (1696, 1696): 2.394 (58.7); (2732, 2732): 2.023 (93.0); (3392, 3392): 2.205 (101.0); (8480, 8480): 2.124 (243.0); (9397, 9397): 2.108 (272.0); (16384, 16384): 2.087 (571.0); `kernel_2/`, n_q, n_kv: speedup (µs): (257, 257): 8.838 (8.68); (893, 893): 3.991 (26.4); (1696, 1696): 4.064 (34.5); (2732, 2732): 3.943 (47.3); (3392, 3392): 3.813 (57.4); (8480, 8480): 2.744 (186.0); (9397, 9397): 2.664 (213.0); (16384, 16384): 2.208 (544.0); `kernel_3/`, n_q, n_kv: speedup (µs): (257, 49152): 5.021 (200.0); (2732, 35107): 2.543 (456.0); (3392, 49152): 2.548 (715.0); (8480, 131072): 1.959 (4260.0); (16384, 1664): 2.831 (162.0); (16384, 65536): 1.772 (3660.0); (16384, 116352): 1.747 (6520.0); (16384, 131072): 1.741 (7360.0); `kernel_4/`, n_q, n_kv: speedup (µs): (3072, 66048): 2.824 (784.0); (4096, 66048): 2.506 (995.0); (4632, 62932): 2.534 (1120.0); (4712, 63012): 2.509 (1130.0); (6144, 66048): 2.231 (1460.0); (7680, 33792): 2.112 (919.0); (7680, 66048): 2.108 (1840.0); `kernel_5/`, n_q, n_kv: speedup (µs): (893, 893): 7.835 (11.9); (1696, 1696): 3.568 (35.4); (2732, 2732): 3.819 (45.7); (9397, 9397): 2.67 (200.0); (16384, 16384): 2.137 (522.0); `kernel_6/`, n_q, n_kv: speedup (µs): (257, 33025): 5.679 (121.0); (893, 35107): 4.254 (193.0); (1696, 34464): 3.397 (280.0); (2732, 35107): 2.831 (404.0); (2732, 104093): 3.078 (1160.0); (3392, 36160): 2.624 (494.0); (8480, 57344): 2.043 (1710.0); (9397, 104093): 2.211 (3380.0); (16384, 65536): 1.808 (3240.0); (16384, 131072): 1.776 (6930.0); the accuracy check stored with every size reads passed
- S1 a comment above the cast of `kernel_1/kernel.py` (also in `kernel_2/` and `kernel_3/`): non-temporal loads at unroll 2 against default loads at unroll 1–2, measured on cast + ASM + reduce in CUDA graphs, −1.2% at 893 × 35107, −0.6% at 2732 × 35107, −1.8% at 2732 × 104093, −0.5% at 9397 × 104093, −0.5% at 16384 × 65536, −0.4% at 16384 × 131072; unroll 2 beats 1, 3 and 4; non-temporal stores make the cast alone 19% faster at 893 × 35107 but the ASM slower by more; repeat count and flush not stated
- S2 comments in `kernel_2/kernel.py`: two row groups take the reduce 0.5 us under one at 3072 queries and 2.5 us at 15360; depth 448 failed to launch with 8 GiB free; at warm-up the deepest launches fail with an out-of-resources error, depth 768 with 8 GiB free and 384 with 4; ruler not stated
- S3 comments in `kernel_4/fa_fp8.py`: past 4096 keys the extra P headroom outweighs the about 0.3% it costs; the split-in-two crossover, measured on gfx950 with 256 CUs, causal self-attention, D = 128, min of 8 × 120, tracks key tiles over workgroups per CU at a ratio of roughly 50
