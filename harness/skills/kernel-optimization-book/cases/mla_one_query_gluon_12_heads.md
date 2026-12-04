---
title: "MLA of one query token per request over a page-size-1 fp8 latent cache, 12 heads, bf16 query, in Gluon (Kimi-K3, 1–256 requests): one source, a schedule per request count, two launches — fp32 partials over 32 interleaved splits, value blocks sized to keep 256 programs at 1–8 requests; bf16 partials from 24 requests, 8 contiguous splits from 40; lowest 1.31"
kind: case
ops: [mla, attention]
dtypes: [fp8, bf16]
regimes: ["one query token per request", "12 heads", "requests 1-8", "requests 12-32", "requests 40-256", "split-kv"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernel, one run; the rest is read from the kernel's source"
measured:
  - {metric: "speedup over SGLang 0.5.23's own Triton attention for the call (its Lean kernel from 8 requests, else its grouped split-K kernel), as stored with the kernel, one run", value: "pool of 655,361 rows / of 4,194,304 rows: 5.797 / 5.419 at 1 request, 4.224 / 4.011 at 2, 4.606 / 4.069 at 4, 5.8 / 6.098 at 8, 3.298 / 3.329 at 12, 3.505 / 3.136 at 16, 2.335 / 2.397 at 24, 1.986 / 2.085 at 32, 1.31 / 1.347 at 40, 1.374–1.872 / 1.396–2.163 at 48–80, 1.909–3.35 / 2.426–3.939 at 88–256", gpu: MI355X, workload: "12 heads, bf16 query of 576, fp8 cache rows of 576; 36 request counts from 1 to 256, 8,192 rows a request up to 80 requests and 655,360 rows in all above; two pool sizes", date: "2026-12"}
---

# MLA of one query token per request in Gluon (12 heads, fp8 latent cache, 1–256 requests): a schedule per request count

One Gluon source for an absorbed MLA attention with one query token a request: 12 heads, a bf16 query of 512
latent and 64 rotary values, and a page-size-1 fp8 cache whose rows a CSR pair names per request. `run` picks one
of seven schedules by the request count and every schedule is two launches, partials and a merge, with no atomic.
The schedules differ in how a request's rows are cut, how many value columns a program takes, and in what
precision the partials are kept. This page has the stored sizes, what each band launches, and the two schedules
read in full: 1 request and 40–256. The same op at 96 heads in FlyDSL is
[cases/mla_one_query_fp8_pool_96_heads](mla_one_query_fp8_pool_96_heads.md); Gluon's decisions for one query
token over a long KV are in [triton/attention](../triton/attention.md) §1, §2 and §10.

The kernels this page describes are written whole under `sources/mla_one_query_gluon_12_heads/` from the delivered files
(CONTRIBUTING.md § Code):

| File under `sources/mla_one_query_gluon_12_heads/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Gluon, one query token a request, 12 heads, bf16 query, fp8 cache rows of 576: seven schedules by request count, each a partial launch over splits of the rows, then a merge launch; bf16 MFMAs for the logits, f16 (bf16 at 12 and 16 requests) for the values; 1–256 requests (72 sizes) | 2,152 |

## Applies when

- **Op.** Request r attends the cache rows `kv_indices[kv_indptr[r]:kv_indptr[r + 1]]`. A score is q · row ×
  `sm_scale` over all 576 values; `output` is the softmax-weighted sum of the rows' first 512 values.
- **Operands.** `q` bf16 (requests × 12 × 576); the cache fp8 e4m3 (slots × 1 × 576); `kv_indptr` int32 (requests
  + 1); `kv_indices` int64; `sm_scale` a host float; `output` bf16 (requests × 12 × 512). No rotary step, no key
  scale, no log-sum-exp output.
- **Path replaced, and the baseline.** SGLang's `TritonAttnBackend.forward_decode` for an MLA layer after its KV
  write. The baseline is what SGLang 0.5.23 runs there as a CUDA graph bakes it: its Lean kernel from 8 requests
  on, else its grouped split-K kernel at the splits SGLang's own rule picks, with the backend's buffers allocated
  once. Each baseline call also computes those splits as SGLang does once a forward (`torch.diff(kv_indptr)`, then
  `get_num_kv_splits_triton`), so the stored ratios set the kernel against attention plus these two small kernels.
- **Sizes.** 36 request counts: 1, 2, 4, 8, 12, 16, 24, 32, then every 8 from 40 to 256, each at a pool of
  655,361 rows and at one of 4,194,304. A request has 8,192 rows on average up to 80 requests; above, the call has
  655,360 rows in all, 7,447 a request at 88 and 2,560 at 256. Lengths are unequal and sum to the table. `run`
  raises a `KeyError` for any other request count.
- **Accuracy.** `bounded`: `output` is held to an SQNR floor of 20 dB against an fp32 reference, and nothing is
  asked across runs. The check stored with each of the 72 sizes reads passed. The bound's note puts SGLang's own
  kernel, which rounds the query and the softmax weights to fp8, at about 27–29 dB on these sizes; this kernel's
  own SQNR is not stored.
- **Toolchain.** The kernel requires Triton 3.8 or later; the version of the stored run is not recorded.

## Counter-signals

- **The lowest sizes sit just past a schedule switch.** 1.31 and 1.347 at 40 requests, 1.374 and 1.396 at 48
  *(field, E1)*; no stored size is under 1.05. From 32 to 40 requests the kernel's stored time goes from 142 to
  233 µs at the smaller pool and from 167 to 304 µs at the larger, for a quarter more rows *(field, E1)*. 32
  requests run 16 splits a request, 512 programs; 40 run 8 splits, 320 programs that each walk twice the rows
  (§ Mechanism). The two schedules were not timed at one request count.
- **Above 80 requests the stored sizes get shorter, not larger.** The total stays 655,360 rows, so the time
  falls from 247 µs at 80 requests to 179 µs at 256 at the smaller pool *(field, E1)* and the speedup rises with
  it. Nothing is stored for many long requests.
- **The two pools take different load paths.** A cache of 2 GiB or more is read through 64-bit addresses
  (`gl.load` and `global_load_to_shared` in place of buffer loads); the pool of 4,194,304 rows is 2.25 GiB and
  takes them, the other does not. The larger pool stored the longer time at 31 of the 36 request counts
  *(field, E1)*; how much of that is the pool's size and how much the load path was not separated.
- **About 22% of the file is not reachable from `run`.** Two schedules, for 128 and for 256 requests with their
  device functions (lines 291–529 and 1253–1491), are in no entry of the schedule table: 128 and 256 requests run
  the 40–256 schedule. A third function, a generic one-launch kernel, runs only when the 12- and 16-request
  schedule's test on shapes and dtypes fails. None of these was checked or timed by a stored size
  ([triton/tuning](../triton/tuning.md) §14).
- **Scratch is allocated in every call.** Every schedule calls `torch.empty` or `new_empty` for its partials and
  statistics before the two launches; every schedule but the 12- and 16-request one also allocates an output it
  does not use when the caller passes one (inside the scratch block at 1, 2 and 4 requests).
- **Partials are rounded at 24 requests and more.** The 1–16 request schedules keep fp32 numerators; from 24 the
  numerators are stored in bf16 and the softmax weights enter the value MFMA as one f16 term, where the
  1-request schedule splits each weight into two f16 terms (§ Code 2). All pass the 20 dB floor; none was
  measured against a tighter one.
- **Not covered.** A head count other than 12 on the 12–16 schedule's fast path (a literal); a key or value
  scale (accepted by the host functions, read by none of the reachable device functions but the generic one);
  several query tokens a request; a log-sum-exp output.

## Mechanism

The seven schedules, from the host functions (grid and warps) and the stored values *(field, E1)*; speedups and
times are given as smaller pool / larger pool:

| Requests | Splits a request | Partial launch: programs × warps | Merge launch: programs | Stored speedup | Kernel, µs |
|---|---|---|---|---|---|
| 1 | 32 | 256 × 4 (8 blocks of 64 value columns) | 192 | 5.797 / 5.419 | 16.1 / 17.3 |
| 2 | 32 | 256 × 4 (4 blocks of 128) | 192 | 4.224 / 4.011 | 19.6 / 25.9 |
| 4 | 32 | 256 × 4 (2 blocks of 256) | 768 | 4.606 / 4.069 | 34.6 / 33.4 |
| 8 | 32 | 256 × 4 (all 512 columns) | 768 | 5.8 / 6.098 | 43.4 / 46.1 |
| 12, 16 | 16 | 192, 256 × 8 | 1,152, 1,536 | 3.298, 3.505 / 3.329, 3.136 | 78.1, 60.7 / 74.1, 98.0 |
| 24, 32 | 16 | 384, 512 × 4 | 1,152, 1,536 | 2.335, 1.986 / 2.397, 2.085 | 115.0, 142.0 / 132.0, 167.0 |
| 40–80 | 8 | 320–640 × 4 | 960–1,920 | 1.31–1.872 / 1.347–2.163 | 233.0–287.0 / 283.0–399.0 |
| 88–256 | 8 | 704–2,048 × 4 | 2,112–6,144 | 1.909–3.35 / 2.426–3.939 | 157.0–253.0 / 178.0–276.0 |

Every merge program is one warp.

**1 to 8 requests: 256 programs whatever the count** (§ Code 1–3). The grid is requests × 32 splits × value
blocks, and the block of value columns a program takes doubles with the request count, 64, 128, 256, 512, so
that the product stays 256, one round of the CUs ([triton/tuning](../triton/tuning.md) §6). The bullets are the
1-request schedule's device code, read in full; of the 2-, 4- and 8-request schedules only the host functions
were read.
- **A split is every 32nd block of 64 rows**, not a contiguous range: split p takes blocks p, p + 32, p + 64 …
  of the request, so requests of unequal length load the splits evenly.
- **Logits.** The keys of a block are loaded from the cache straight in the MFMA's operand layout, cast from fp8
  to bf16 in registers, and multiplied on bf16 `mfma` [16, 16, 32] against the query: the 64 rotary dims first,
  then the 512 latent ones. Twelve heads ride on 16 rows; the four spare rows load zero.
- **Every value block recomputes the logits.** At 1 request the 8 programs of a split differ only in their 64
  value columns: each gathers the same keys and forms the same softmax.
- **Values.** The block's 64 value columns go to LDS by an async copy, one panel (the function's 2- and 4-panel
  branches are for wider blocks, which `run` does not reach), issued before the logits and waited for after the
  softmax; they are cast to f16 as they are read from LDS.
- **Weights at fp32 accuracy from f16 MFMAs.** The softmax runs in fp32 on `exp2`. Each weight is split into an
  f16 high part and the remainder × 65536 as a second f16; two `mfma` calls a panel and the second scaled back by
  2⁻¹⁶ ([triton/numerics](../triton/numerics.md) §5).
- **Partials.** fp32 numerators, unnormalized, with the running max and sum of each (request, head, split). The
  merge launch takes one (request, head) and 32 value columns a program on one warp: the 32 maxima, `exp2`
  weights against their max, and one division.

**12 to 32 requests** (host functions only). 16 splits a request. At 12 and 16 requests a program is 8 warps on
blocks of 128 rows and all 512 value columns, behind a test that the call is exactly this op (12 heads, 576 and
512, bf16 query, fp8 cache, no scales); the partials are fp32. At 24 and 32 a program is 4 warps on blocks of 64
rows and the partials and statistics share one bf16 arena.

**40 to 256 requests: 8 contiguous splits** (§ Code 4; read in full). A program is one request and one split;
the split is a contiguous span of ⌈length / 512⌉ · 64 rows, walked in blocks of 64.
- The query is stored to LDS at every block, into the shared block the values are copied to afterwards, and read
  back in two 256-dim panels as the MFMA's A operand; the keys are loaded in a blocked layout, permuted and cast
  to bf16.
- `s_setprio 1` brackets the gather, the logits and the issue of the value copy; the softmax and the value MFMA
  run at priority 0.
- The weights are cast to f16 once and the values from fp8 to f16; the numerator is rounded to bf16 and stored
  with `.wt`, the max and sum packed in one 64-bit word.
- The merge takes (request, 4 heads, 64 value columns) a program.

**What is taken from the call, what is written in** (read from the source; no port was made or timed).

| | Taken from the call | Written in |
|---|---|---|
| Request count | selects the schedule and sizes the grid; nothing of it is compiled into the 40–256 schedule, requests × heads × splits is a constexpr of both launches at 24 and 32, and the other schedules compile in sizes or flags picked by it | the table's 36 counts; splits 32, 16, 8 |
| Heads | a constexpr in the 1–8 and 24–256 schedules, masked on 16 MFMA rows | 12 on the 12–16 fast path; at most 16; groups of 2 or 4 heads in the merges |
| Row | strides of the query and of the cache | 576 = 512 + 64, and 512 value columns, as literals in every schedule |
| Block of rows | | 64 (128 at 12 and 16 requests) |
| Request lengths | `kv_indptr`, read on the device | |
| Pool size | selects 64-bit addressing at 2 GiB | |

- **Another head count up to 16.** The 1–8 and 24–256 schedules mask rows past the head count; the merges of the
  2-request and the 24–256 schedules group 2 or 4 heads and need a count they divide (the 4- and 8-request merge
  masks the heads past the count, the 1-request merge takes one head). More than 16 heads needs a second MFMA row
  tile in every schedule.
- **Another request count.** Add it to the table against a schedule; between 8 and 40 the two 16-split schedules
  take any count their grids express. The table is the tuning: which schedule serves a count was set on these
  sizes.
- **Another row width.** 512, 64 and 256 (the key panels) are literals of the layouts and of the LDS shapes.
- **A log-sum-exp output.** The statistics hold each split's max and sum; no merge writes them out.

## Code

The whole source is `sources/mla_one_query_gluon_12_heads/kernel_1.py`: port from the file.

### 1. The value block that keeps the grid at 256 programs

The 1-request schedule's host function serves its configuration by token count; the 2-, 4- and 8-request
schedules write the same numbers in. The tuple is (splits, rows a block, value columns a program, record form).

```python
def _m1_launch_config(tokens):

    if tokens == 1:
        return (32, 64, 64, 0)
    if tokens == 2:
        return (32, 64, 128, 16)
    if tokens == 4:
        return (32, 64, 256, -16)
    if tokens == 8:
        return (32, 64, 512, 16)
    return (16, 128, 512, 8)
```

Not this past 8 requests: with all 512 columns in one program the grid is requests × splits, and the split count
has to fall instead.

### 2. Softmax weights as two f16 terms

`p` is the fp32 weights of a block; `high` and `low` are read back from LDS in the value MFMA's operand layout.

```python
@gluon.jit
def _m1_compensated_pv(high, low, values, acc):

    correction = gl.amd.cdna4.mfma(low, values, gl.full(acc.shape, 0.0, gl.float32, acc.type.layout))
    acc = gl.amd.cdna4.mfma(high, values, acc)
    return acc + correction * (1.0 / 65536.0)
```

```python
    p_high = p.to(gl.float16)
    p_low = ((p - p_high.to(gl.float32)) * 65536.0).to(gl.float16)
```

### 3. The merge of 32 splits

From `_m1_merge_small`, one (request, head) and 32 value columns. `s` are the splits, `d` the columns.

```python
    maximum = gl.amd.cdna4.buffer_load(stats_base, s * 2)
    denom = gl.amd.cdna4.buffer_load(stats_base + 1, s * 2)
    global_max = gl.max(maximum, 0)
    weights = _m1_softmax_exp(maximum - global_max)
    numerator = gl.amd.cdna4.buffer_load(base, s[:, None] * 512 + d[None, :])
    total = gl.sum(denom * weights, 0)
    out = gl.sum(numerator * weights[:, None], 0) * gl.div_rn(1.0, total)
```

Split the keys, merge in a later launch: [triton/attention](../triton/attention.md) §2.

### 4. 40–256 requests: a contiguous span per split, the online step

From `_m64_mla_split` and its softmax helper. `SPLITS` is 8 and `BLOCK_TOKENS` 64 here.

```python
    begin = gl.load(Indptr + row)
    length = gl.load(Indptr + row + 1) - begin
    span = gl.cdiv(length, SPLITS * BLOCK_TOKENS) * BLOCK_TOKENS
    first = split * span
    end = gl.minimum(first + span, length)
```

```python
    scores = gl.where(valid, scores, -float('inf'))
    next_max = gl.maximum(running_max, gl.max(scores, 1))
    probabilities = gl.where(valid, gl.exp2((scores - next_max[:, None]) * 1.4426950408889634), 0.0)
```

```python
        gl.amd.cdna4.async_copy.wait_group(0)
        v = v_smem.load(b_layout).to(gl.float16)
        pp = gl.convert_layout(p.to(gl.float16), a_layout)
        accumulator = gl.amd.cdna4.mfma(pp, v, accumulator)
        running_max = next_max
```

## Result

Nothing was timed for this page. What is stored with the kernel *(field, E1)*, against the baseline of § Applies
when, smaller pool / larger pool: 5.797 / 5.419 at 1 request, 4.224 / 4.011 at 2, 4.606 / 4.069 at 4, 5.8 / 6.098
at 8, 3.298 / 3.329 at 12, 3.505 / 3.136 at 16, 2.335 / 2.397 at 24, 1.986 / 2.085 at 32, 1.31 / 1.347 at 40,
1.374 / 1.396 at 48, 1.411 / 1.672 at 56, 1.612 / 1.414 at 64, 1.591 / 2.006 at 72, 1.872 / 2.163 at 80, then
1.909–3.35 / 2.426–3.939 at 88–256. The kernel's time is 16.1–46.1 µs up to 8 requests and at most 399.0 µs,
at 64 requests on the larger pool.

Not timed: one schedule against another at a request count; the interleaved against the contiguous split; the
two-term weights against one f16 term; fp32 against bf16 partials; the two unreachable schedules; the allocations;
any size with more than 8,192 rows a request; any port.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] 12 heads, bf16 query, fp8 cache rows of 576, `sm_scale` 0.0722, baseline SGLang 0.5.23's own Triton attention as a CUDA graph bakes it; 72 sizes, requests: speedup (µs) at a pool of 655,361 rows / of 4,194,304 rows: 1: 5.797 (16.1) / 5.419 (17.3); 2: 4.224 (19.6) / 4.011 (25.9); 4: 4.606 (34.6) / 4.069 (33.4); 8: 5.8 (43.4) / 6.098 (46.1); 12: 3.298 (78.1) / 3.329 (74.1); 16: 3.505 (60.7) / 3.136 (98.0); 24: 2.335 (115.0) / 2.397 (132.0); 32: 1.986 (142.0) / 2.085 (167.0); 40: 1.31 (233.0) / 1.347 (304.0); 48: 1.374 (268.0) / 1.396 (322.0); 56: 1.411 (268.0) / 1.672 (283.0); 64: 1.612 (260.0) / 1.414 (399.0); 72: 1.591 (287.0) / 2.006 (289.0); 80: 1.872 (247.0) / 2.163 (305.0); 88–256 in steps of 8: 1.909–3.35 (157.0–253.0) / 2.426–3.939 (178.0–276.0), 2.947 (179.0) / 3.671 (197.0) at 256; none below 1.05; the larger pool's time is the longer at 31 of the 36 request counts; the accuracy check stored with every size reads passed (MLA, one query token a request, 12 heads, Gluon)
