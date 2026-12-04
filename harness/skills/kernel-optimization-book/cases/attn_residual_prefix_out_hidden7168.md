---
title: "Attention residual with a separate prefix output (SGLang's form of Kimi-K3's residual mix): a softmax-weighted mix of 1–8 bank rows and the prefix, then an RMS norm, hidden 7168, fp32 score weight, bf16 out, 1–16384 tokens — one launch: 1–7 rows a 14-wave workgroup a token with an L2 helper up to 128 tokens; 8 rows split over 4 or 2 workgroups with launch-tagged exchange up to 96 tokens; 1–4 rows under the baseline at 8192 and 16384 tokens"
kind: case
ops: [attn_residual, norm]
dtypes: [bf16, fp32]
regimes: ["tokens 1-128", "tokens 144-512", "tokens 1696-16384"]
accuracy: bitwise
gens: [gfx950]
flydsl: 0.3.2
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over SGLang's HIP kernel for the op, as stored with each kernel, one run per kernel", value: "8 rows scored: 2.435–2.859 at 1–64 tokens (four workgroups a token), 1.747–2.017 at 80–256, 2.076–2.205 at 320–512, 1.829–2.326 at 2048–16384; 1–7 rows, with and without the bank write: 1.054–2.32 at 8–128 tokens, 1.121–2.002 at 144–256, 0.955–2.017 at 320–384, 0.667–1.957 at 8192 and 16384, all 16 sizes with 1–4 rows there under 1", gpu: MI355X, workload: "hidden 7168, 8 bank rows of which 1–8 are scored, no addend, 34 token counts from 1 to 16384", date: "2026-12"}
  - {metric: "speedup over SGLang's HIP kernel with the pending addend folded in, as stored with each kernel, one run per kernel", value: "8 rows scored: 1.888–2.287 at 1–128 tokens, 1.605–1.797 at 144–512, 1.257–1.371 at 2048–16384; 1–7 rows: 1.214–2.178 at 8–128 tokens, 1.303–1.762 at 144–256, 0.964–1.745 at 320–384, 0.765–1.64 at 8192 and 16384", gpu: MI355X, workload: "hidden 7168, 8 bank rows of which 1–8 are scored, with the addend, 34 token counts from 1 to 16384", date: "2026-12"}
---

# Attention residual with a separate prefix output (hidden 7168, fp32 score weight)

Kimi-K3 reads each layer's input as a softmax-weighted mix of the token's residual-bank rows and a running prefix;
this is the op as SGLang calls it: 48 FlyDSL kernels on five texts for 23 variants (1–8 rows scored; plain, with
the bank write, or with the pending addend). Every text is one launch, no atomic, every sum in a fixed order.
vLLM's form and the 14-wave token body two files share with it:
[cases/attn_residual_inplace_prefix_hidden7168](attn_residual_inplace_prefix_hidden7168.md) ("the in-place page").

| File under `sources/attn_residual_prefix_out_hidden7168/` | Kernel | Lines | Source of |
|---|---|---|---|
| `kernel_1.py` | plain, bank-write and add forms, 1–7 rows: a 14-wave workgroup a token, a helper pulling its bank rows into L2 up to 128 tokens; 8–16384 tokens | 518 | 42 kernels (28 plain or bank-write, 14 add) |
| `kernel_2.py` | plain, 8 rows: four workgroups a token up to 64 tokens and two at 96, exchanging partials through launch-tagged slots, else a 4-wave workgroup a token, 28 packed columns a thread; 1–512 tokens | 899 | 2 kernels |
| `kernel_3.py` | plain, 8 rows: a 4-wave workgroup a token, 28 packed columns a thread, prefix row issued late below 6144 tokens; 2048–16384 tokens | 505 | 1 kernel |
| `kernel_4.py` | add, 8 rows: a 7-wave workgroup a token, two 16 B vectors of every row a thread; 2048–16384 tokens | 273 | 1 kernel |
| `kernel_5.py` | add, 8 rows: a 14-wave workgroup a token built per token count, helper up to 128 tokens; 1–512 tokens | 542 | 2 kernels |

## Applies when

- **Op.** Plain: `p` = `prefix`. Add: `p` = bf16(`prefix` + `addend`), also returned as `prefix_out`; `prefix` is
  not written. Rows = the first `n_valid_rows` of the token's 8 bank rows, then `p`. Row r scores
  (r · score weight) × rsqrt(mean(r²) + `score_eps`); the softmax weights the rows into the mix; `normalized` = mix
  × rsqrt(mean(mix²) + `norm_eps`) × norm weight. With the bank write `p` also becomes bank row `n_valid_rows`.
- **Operands.** `prefix`, `addend`, `normalized`, `prefix_out` (tokens × 7168), `bank` (tokens × 8 × 7168) bf16;
  score weight (7168) fp32 (projection weight × its norm weight, by the caller); norm weight bf16; two fp32 scalars.
- **Baseline.** SGLang's HIP kernel `attn_res_hip` (SGLang 0.5.22, 0.5.23), one launch a call. Its source was not
  read.
- **Sizes.** 8 rows: 29 counts from 1 to 512, then 2048–16384. 1–7 rows: 23 counts from 8 to 384, then 8192 and
  16384, and 1696 with 5–7 rows only.
- **Accuracy** `bitwise` between runs; `normalized` within 2⁻¹² absolute plus 2⁻⁷ relative of float32,
  `prefix_out` and `bank` equal; passed at all 600 sizes. `score_eps` = `norm_eps` = 1e-5 with 1–7 rows, 1e-6
  with 8. FlyDSL 0.3.2+.

## Counter-signals

- **1–4 rows at 8192 and 16384 tokens (24 sizes, 0.667–0.983, 95.1–336.0 µs) and 1–2 rows at 320, 352, 384 (18
  sizes, 0.955–1.032): `kernel_1.py` only, every form.** 42 of its 534 sizes under 1.05, 30 under 1; 3–4 rows at
  320–384 read 1.069–1.141; 5–7 rows read 1.471–2.017 and 1.283–1.957 there *(field, E1)*. Plain and with the bank
  write, speedup (µs) and the µs 1.05 needs (≤, estimated: stored speedup × stored µs / 1.05) *(field, E2)*:

  | Rows, form | 320 tokens | 352 | 384 | 8192 | 16384 |
  |---|---|---|---|---|---|
  | 1, plain | 0.96 (6.73), ≤ 6.15 | 0.963 (6.85), ≤ 6.28 | 0.955 (7.02), ≤ 6.38 | 0.674 (95.1), ≤ 61.0 | 0.667 (188.0), ≤ 119.4 |
  | 1, bank write | 1.007 (7.07), ≤ 6.78 | 1.006 (7.25), ≤ 6.95 | 1.01 (7.4), ≤ 7.12 | 0.756 (98.0), ≤ 70.6 | 0.77 (192.0), ≤ 140.8 |
  | 2, plain | 1.022 (7.65), ≤ 7.45 | 1.032 (7.73), ≤ 7.6 | 1.025 (7.92), ≤ 7.73 | 0.734 (112.0), ≤ 78.3 | 0.737 (221.0), ≤ 155.1 |
  | 2, bank write | 1.02 (8.05), ≤ 7.82 | 1.021 (8.2), ≤ 7.97 | 1.024 (8.41), ≤ 8.2 | 0.815 (119.0), ≤ 92.4 | 0.854 (234.0), ≤ 190.3 |
  | 3, plain | 1.141 (8.38) | 1.137 (8.55) | 1.131 (8.77) | 0.908 (125.0), ≤ 108.1 | 0.884 (251.0), ≤ 211.3 |
  | 3, bank write | 1.114 (8.89) | 1.121 (9.04) | 1.126 (9.25) | 0.872 (139.0), ≤ 115.4 | 0.905 (271.0), ≤ 233.6 |
  | 4, plain | 1.112 (9.38) | 1.116 (9.56) | 1.099 (9.88) | 0.898 (147.0), ≤ 125.7 | 0.906 (287.0), ≤ 247.6 |
  | 4, bank write | 1.106 (9.86) | 1.107 (10.1) | 1.106 (10.4) | 0.898 (157.0), ≤ 134.3 | 0.935 (308.0), ≤ 274.3 |

  The add form reads 0.964–1.02 at 320–384 and 0.765–0.983 at 8192, 16384 with 1–4 rows.
- **Why 320–384: the grid passes 256 workgroups, and with 1–4 rows the baseline does not step.** Past 128 tokens
  (the file's one threshold) there is no helper and one 14-wave workgroup a token, the same code to 16384 (§ Code
  1). The 1-row plain kernel stored 4.47–4.58 µs at 8–256 tokens and 6.73 at 320; all 21 variants step
  ×1.47–1.58 from 256 to 320, as do `kernel_2.py` and `kernel_5.py` with 8 rows (9.19 to 12.6 µs, 9.14 to 14.2)
  *(field, E1)*. Plain and with the bank write, the baseline (estimated as speedup × kernel time) grows ×1.12–1.23 over that step with 1–4 rows
  and ×1.59–1.69 with 5–7: 1–4 rows fall from 1.226–1.466 to 0.955–1.141. A second round of the 256 CUs is
  estimated at one workgroup a CU (registers not read; at 72 or fewer two 14-wave workgroups fit a CU:
  `../gemm/grid_pricing.md` §1).
- **Why 8192, 16384: a workgroup a token against a cheap baseline.** 32 or 64 times the CUs, each reloading the
  two weights, 43,008 B, as much as a 1-row token's traffic (estimated). Plain at 16384 tokens: 188.0, 221.0, 251.0,
  287.0, 313.0, 351.0, 386.0 µs with 1–7 rows *(field, E1)*, about 11.5 ns a token plus 2.0 a row; the baseline
  (estimated) 7.7, 9.9, 13.5, 15.9 ns a token with 1–4 rows and 25.9, 37.2, 46.1 with 5–7: it steps between 4 and 5
  rows and the kernel does not. In bytes moved the baseline runs 5.17–6.36 TB/s and the kernel 3.7–5.34 with 1–4
  rows (estimated); writing streams measured 4.81–5.22 TB/s at 1–4 GiB and 5.9–6.14 at peak on another ruler
  (`../patterns/memory_bound.md` § Rule out first): with 1–4 rows the baseline is near a stream.
- **What to try (none timed for this form).**
  - *8192, 16384: a persistent walk.* One workgroup a CU (two for 1 row with neither addend nor bank write)
    loading the weights once and keeping the next tokens' rows in flight: the in-place page's `kernel_5.py`, same
    14-wave body. A 753-line text of it stored 58.0, 70.0, 91.6, 112.0 µs at 8192 tokens and 110.0, 137.0, 182.0,
    222.0 at 16384 with 1–4 rows, no addend, no bank write *(field, E3)* (two bf16 score weights, another
    baseline) against `kernel_1.py`'s 95.1–147.0 and 188.0–287.0; the table has what 1.05 needs.
  - *With a bank write that file walks otherwise* (`_launch_for`, read at 256 CUs): the fixed-stride walk above
    holds without a bank write and with one up to one token a workgroup; from 4 tokens a workgroup (8192, 16384)
    slots 0–3 are assigned and thread 0 claims later tokens by an atomic add on a counter the host zeroes
    (`torch.zeros`) every call; under 4 (320–384) it is `_body`, two tokens a trip. A 732-line text with that
    claimed walk stored 113.0, 122.0, 133.0, 149.0 µs at 8192 and 222.0, 252.0, 268.0, 328.0 at 16384 with 1–4
    rows *(field, E4)*, with the addend and two rows a token more than this form's bank write.
  - *Fewer waves a token.* `kernel_3.py` (four waves) stored 187.0 and 374.0 µs with 8 rows where `kernel_1.py`
    stored 198.0 and 386.0 with 7 *(field, E1)*; it has 9 rows written in.
  - *320–384:* 1–2 rows need 0.13–0.64 µs less for 1.05 (estimated, the table). Read the build's registers a wave first. The
    walk holds the grid at 256 workgroups there (for 1 row, plain, it launches the token count, two to a CU); the
    in-place form stores no bf16 size at 241–399 tokens.
- **No stored value at 385–8191 tokens with 1–4 rows, or 513–2047 with 8:** a count there runs a kernel of
  unknown speedup.
- **96 tokens: the two-workgroup split is one literal size.** It stored 6.95 µs, against 7.19 and 7.23 at 80 and
  112 on one workgroup a token *(field, E1)*: 3.3% and 3.9% under them (estimated), one run each, no one-workgroup
  run at 96.
- **The split's exchange is `nt` with no scope bit:** it rests on a token's splits sharing an XCD (ids equal mod
  8, `../gemm/schedule_and_locality.md` §2). Placed otherwise, both sides need `sc1`
  ([attention/split_kv](../attention/split_kv.md) §2). A partner missing the 2000-tick bound costs wave 0 the
  whole token again; how often was not counted.
- **`kernel_2.py`'s `run` reads neither `n_valid_rows` nor `write_bank`:** it computes 8 rows, no bank write,
  whatever is passed. `kernel_3.py` and `kernel_5.py` assert, `kernel_4.py` raises.
- **Few tokens sit near the profiled-clock floor** (about 4 µs, [pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)):
  4.29–6.52 µs at 8–128 tokens with 1–7 rows, 4.82–7.32 at 1–128 with 8, and the 1-row baseline an estimated
  4.79–5.04 µs *(field, E1)*; the ruler is not stored.
- **`kernel_2.py`–`kernel_4.py` launch through `@flyc.jit` every call** (`kernel_1.py`, `kernel_5.py` keep a
  `flyc.compile` object): graph-replay timings leave that host time out
  ([pitfalls/eager_call_host_time](../pitfalls/eager_call_host_time.md)).
- **Not covered.** The addend with the bank write; 8 rows with the bank write; the mix without the norm; hidden
  other than 7168; a bank of other than 8 rows in `kernel_2.py` to `kernel_5.py`.

## Mechanism

**`kernel_1.py`: the 14-wave token body, a helper only while CUs are idle** (§ Code 1). The body is the in-place
page's (its § Code 2, 3): 896 threads, 8 columns a thread, two partials a row reduce-scattered in the wave and
summed over 14 waves in one order, softmax across lanes, its denominator folded into the norm. Here:
- One fp32 score weight vector, two 16 B loads a thread, no multiply. `prefix` is only read; `p` is stored with
  `nt` to `prefix_out` (add) and the bank row (bank write). Without the addend the host passes `prefix`'s address
  for `addend` and `prefix_out`, never read.
- **Up to 128 tokens**, 16 workgroups per 8 tokens: a token's helper (8 ids later) loads its bank rows with no
  cache bits and ends; the token's workgroup issues `prefix`, `addend`, score weight, `s_sleep 12`, then the bank
  rows with `nt`.
- **Past 128** "every CU has tokens of its own and there is no helper": grid = token count, score weight issued
  first behind a `sched_barrier(0)`, LLVM's `max-ilp` scheduler ([attention/schedule_sync](../attention/schedule_sync.md) §6).
- Squares past float32 take a wave-uniform branch that reloads the rows and sums values scaled by 2⁻⁹⁶. One
  `flyc.compile` object per token count and variant.

**`kernel_5.py`: the same body for the addend and 8 rows, built per token count** (§ Code 7). Up to 128 tokens
the helper and sums of squares by packed FMA; past 128 score weight first, `max-ilp`, and `v_dot2_f32_bf16` on raw
bf16 pairs, "whichever schedules better in that bucket"; from 256 `p` skips the empty asm and the norm weight is
widened before the first barrier. Descriptors are bounded to the tensors; the helper drops its data by a store past
`normalized`'s bound (`../hardware/gfx950/memory_and_sync.md` §2.3). Preload count 9.

**`kernel_2.py` (above 64 tokens, but 96) and `kernel_3.py`: four waves a token, 28 columns a thread**
(§ Code 2, 5). 256 threads; thread `tid` owns 8-column chunks at 8·`tid`, +2048, +4096 and a 4-column chunk at
6144 + 4·`tid`. Score weight, 9 rows and norm weight are issued before any math; rows `nt` (`sc0 nt` in
`kernel_3.py`) "so they do not evict the shared weights from L2", kept packed (126 dwords for 9 rows). Pass 1
widens a row, forms dot and sum of squares, drops the fp32 copy; the mix widens again through an empty asm tied
to a softmax weight so LLVM cannot keep 28 fp32 a row live (`kernel_3.py` keeps the last 4 rows' first unpack,
`KEEP_K`). Squares on values × 2⁻³² ("a bf16 value up to ~2**89 squares and sums without overflow"), no rare
branch. A wave reduce-scatters the 18 partials, one LDS store, one barrier, lanes add the four waves in order;
weights normalized by `rcp` of their sum; a second exchange for the mix's squares. `kernel_3.py` below 6144 tokens
issues the prefix row after pass 1 of bank row 0: "issuing the prefix late on small grids paces the DRAM requests".

**`kernel_2.py` up to 64 tokens and at 96: several workgroups a token** (§ Code 3, 4). Four workgroups (1792
columns each) up to 64 tokens, two at 96. Workgroup b serves split (b // 8) mod K of token b mod 8 + 8·(b // 8K):
a token's splits are 8 ids apart, grid padded to a multiple of 8K, at most 256.
- **Exchange 1.** Each split reduces its 18 partials; lanes 0–8 of wave 0 store 16 B records (two sums and a 64-bit
  launch tag, `dispatch.id` × H1 + `queue.ptr` × H2) into the split's 256 B slot of a workspace allocated by
  `torch.empty` every call, never zeroed ([gemm/wait_free_fold](../gemm/wait_free_fold.md)). Lanes poll partners'
  records until every tag matches or 2000 ticks pass; "the poll's own vmcnt wait covers" the publish store.
  Every split adds the K sets in split order, so all form the same softmax. Exchange 2 does the mix's squares.
- **A partner that does not show up:** wave 0 recomputes every split's share in the same code and order (sums
  from −0.0, "the exact additive identity"), so the output is the same bytes either way: the bounded wait of
  [attention/split_kv](../attention/split_kv.md) §2 with a recompute as hand-off.

**`kernel_4.py`: seven waves a token** (§ Code 6). 448 threads, two 16 B vectors of every row a thread 3584
columns apart, loaded up front with `nt` from 64-bit per-token descriptors. bf16 pairs widen by `w << 16` and
`w & -65536` against a de-interleaved score weight; six `shuffle_xor` steps a wave sum; weights divided by their
sum; squares × 2⁻³²; the norm weight loaded "once score_weight is dead".

**Taken from the call, written in** (read from the sources; no port made or timed). Token count: kernel argument
in `kernel_1.py`, launch argument in `kernel_3.py`/`kernel_4.py`, build constant in `kernel_2.py`/`kernel_5.py`.
Rows scored: a build constant (1 to the bank's rows, asserted) in `kernel_1.py`, 8 in the others. Bank rows: from
`bank.shape[1]` in `kernel_1.py`, 8 elsewhere. Offsets: 32-bit from the tensor base in `kernel_1.py` (bank under
2³¹ B asserted: 18,724 tokens at most, estimated) and `kernel_2.py`; 64-bit per-token base in `kernel_3.py`,
`kernel_4.py`; bounded descriptors in `kernel_5.py`.

- **Another row count.** Only `kernel_1.py` unrolls over it; the others write 9 rows in (18 partials, lanes j < 9,
  and in `kernel_5.py` the literals 5 and 10 of the slot arithmetic).
- **Moving to another hidden size** (read from the sources; not built or timed). A module constant (`D`, `H`,
  `HIDDEN`), row stride twice it; only `aggregate` of `kernel_1.py`, `_launch_for` of `kernel_5.py` (asserts) and
  `run` of `kernel_4.py` (`NotImplementedError`) reject another size.
  - `kernel_1.py`, `kernel_5.py`: one 8-column vector a thread, `NTHR = D // 8` threads, `NW = NTHR // 64` waves
    (14); a partial last wave would not be summed. Wave partials at `slot * WPAD + wave`, `WPAD = 16`; the
    fixed-order sum has lane group q add waves 4q to 4q + 3 and zeroes waves 14 and 15 whatever NW is
    (`last = q == 3`, `_four_waves`): it holds at 14 waves only.
  - `kernel_2.py` (`_body`), `kernel_3.py` (`_load_row`, `attn_res_kernel`): byte offsets `16 * tid + {0, 4096, 8192}`
    and `8 * tid + 12288` of a row, `32 * tid + {0, 8192, 16384}` (+16) and `16 * tid + 24576` of the fp32 weight:
    they cover 7168 and nothing else.
  - `kernel_2.py`'s split path: a split owns `H // K` columns; `_SPLIT_GEOM` gives per K the active lanes (`act`)
    and chunks a lane, so lanes × 8 × chunks = H / K (`offs`).
  - `kernel_4.py`: `NTHREADS = 448` × two 16 B vectors, the second at `HALF_BYTES = 448 * 16` (twice that in the
    fp32 weight); 448 × 16 = 7168.
- **Another bank size.** `kernel_1.py` reads it from the tensor; the others stride a token's bank by `8 × 14,336 B`.
- **To the in-place form** (two bf16 score weights multiplied in the kernel, `p` stored to `prefix`, norm
  optional): none of these files has those paths. Its walk (`kernel_5.py` there) has no branch for squares past
  float32, only exponentials scaled by 2⁻⁴; `kernel_1.py`'s 2⁻⁹⁶ branch reloads the rows.

## Code

Port from `sources/attn_residual_prefix_out_hidden7168/`. Cache-bit arguments: 2 is `nt`, 3 `sc0 nt`.

### 1. `kernel_1.py`: the helper only up to 128 tokens

`_launch_for` (line 502); the token's first loads (line 274); build options (line 495, `max-ilp` without the
helper). Kernel-argument preload: [patterns/launch_floor_small_m](../patterns/launch_floor_small_m.md).

```python
    helped = n_tokens <= HELP
    grid = GROUP * -(-n_tokens // XCDS) if helped else n_tokens
```

### 2. `kernel_2.py`: 28 columns a thread, every load before any math

`_issue_point` (line 242, an empty memory-clobbering asm plus `sched_barrier(0)`); the one-workgroup path's loads
from line 261. Registers against occupancy: [patterns/register_pressure](../patterns/register_pressure.md).

```python
    roffs = [(vo16, 4), (add(vo16, 4096), 4), (add(vo16, 8192), 4), (add(vo8, 12288), 2)]
```

### 3. `kernel_2.py`: which workgroup serves which split, and the launch tag

Split index from line 683; `_split_cfg` (line 878); `_launch_tag` (line 461). Not with another `S` or where 8K
workgroups a group pass the CUs: the exchange bits assume one XCD.

```python
    if n == 96:
        return 2, 8, _XAUX_L2
```

### 4. `kernel_2.py`: publish, poll with a bound, recompute on a miss

`_poll` (line 487); `pub` and the poll in the first exchange from line 785 (second from line 831).
[gemm/wait_free_fold](../gemm/wait_free_fold.md).

```python
        _when(_arith.AndIOp(want, ok).result, put)
        _when(_arith.XOrIOp(alldone, true1()).result, cold1)
```

### 5. `kernel_3.py`: the order the rows are issued in, and the second unpack

`late_from` (line 290) is 8 below 6144 tokens, 9 above; `issue_row` (line 332); `_launder` (line 233). Fences:
`../gemm/schedule_and_locality.md` §3; cache bits on rows read once: `../hardware/gfx950/memory_and_sync.md` §2.4.

```python
        for r in fx.range_constexpr(late_from):
            rows.append(issue_row(r))
            fx.rocdl.sched_barrier(0)
```

### 6. `kernel_4.py`: packed bf16 widened by a shift and a mask, squares on scaled values

The row loop from line 154.

```python
            xlo = (xw << 16).bitcast(fx.Float32)
            xhi = (xw & -65536).bitcast(fx.Float32)
```

### 7. `kernel_5.py`: the code the token count switches

`_sum_sq` (line 191), `_p_pairs` (line 263). The source gives no number for any of these switches: race them at
another shape.

```python
    return pb2 if large else [_opaque(v, 32) for v in pb2]
```

## Result

Speedup over SGLang's HIP kernel, one run per kernel, ruler settings not stored *(field, E1)*; ranges over the
kernels and sizes of the row.

| Form, rows | Source | Design at these sizes | Tokens | Stored speedup | Kernel, µs |
|---|---|---|---|---|---|
| plain, bank write, add; 1–7 | `kernel_1.py` | 14 waves a token, a helper | 8–128 | 1.054–2.32 | 4.29–6.52 |
| | | 14 waves a token | 144–256 | 1.121–2.002 | 4.48–8.84 |
| | | | 320–384 | 0.955–2.017 | 6.73–14.6 |
| | | | 1696 (5–7 rows) | 1.377–1.836 | 38.4–51.4 |
| | | | 8192, 16384 | 0.667–1.957 | 95.1–445.0 |
| plain; 8 | `kernel_2.py` | four workgroups a token | 1–64 | 2.435–2.859 | 4.82–5.69 |
| | | two workgroups a token | 96 | 2.017 | 6.95 |
| | | four waves a token | 80, 112–256 | 1.747–1.964 | 7.19–9.19 |
| | | | 320–512 | 2.076–2.205 | 12.6–14.5 |
| plain; 8 | `kernel_3.py` | four waves a token | 2048–16384 | 1.829–2.326 | 61.3–374.0 |
| add; 8 | `kernel_5.py` | 14 waves a token, a helper | 1–128 | 1.888–2.287 | 5.34–6.84 |
| | | 14 waves a token | 144–512 | 1.605–1.797 | 7.32–17.7 |
| add; 8 | `kernel_4.py` | seven waves a token | 2048–16384 | 1.257–1.371 | 83.3–584.0 |

With 1–7 rows, plain: at 8–128 tokens 1.054–1.106 with 1 row to 2.051–2.32 with 7; at 8192 and 16384,
1.355–1.358 with 5 rows to 1.863–1.957 with 7.

Not timed: any port; the split against one workgroup a token at one size; the helper's sleep and `kernel_5.py`'s
switches as separate arms; a persistent grid for this form, or four waves a token with 1–7 rows; a second GPU.

## Evidence

- E1 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 48 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] hidden 7168, 8 bank rows, `score_eps` = `norm_eps` = 1e-5 with 1–7 rows scored and 1e-6 with 8, baseline SGLang's HIP kernel for the op; 600 stored sizes, of which 42 are below 1.05 and 30 below 1, all on the 14-wave kernel for 1–7 rows: 24 below 1 at 8192 and 16384 tokens with 1–4 rows (0.667–0.983), 18 below 1.05 at 320–384 tokens with 1–2 rows (0.955–1.032, 6 of them below 1); per source, size band and row count as in § Result and § Counter-signals; the accuracy check stored with every size reads passed (attention residual with a separate prefix output, plain and with the addend)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 28 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] `kernel_1.py` behind the 10-line host entry, plain and with the bank write, 1–7 rows scored, baseline SGLang's HIP kernel for the op: 356 stored sizes, 28 below 1.05 and 19 below 1, all with 1–4 rows at 320, 352, 384, 8192 and 16384 tokens, 6 of them below 0.8 (1 row and 2 rows plain and 1 row with the bank write, at 8192 and 16384 tokens); tokens: speedup (µs). 1 row, plain: 256: 1.226 (4.58); 320: 0.96 (6.73); 352: 0.963 (6.85); 384: 0.955 (7.02); 8192: 0.674 (95.1); 16384: 0.667 (188.0). 1 row, bank write: 256: 1.345 (4.74); 320: 1.007 (7.07); 352: 1.006 (7.25); 384: 1.01 (7.4); 8192: 0.756 (98.0); 16384: 0.77 (192.0). 2 rows, plain: 256: 1.357 (4.83); 320: 1.022 (7.65); 352: 1.032 (7.73); 384: 1.025 (7.92); 8192: 0.734 (112.0); 16384: 0.737 (221.0). 2 rows, bank write: 256: 1.315 (5.34); 320: 1.02 (8.05); 352: 1.021 (8.2); 384: 1.024 (8.41); 8192: 0.815 (119.0); 16384: 0.854 (234.0). 3 rows, plain: 256: 1.466 (5.39); 320: 1.141 (8.38); 352: 1.137 (8.55); 384: 1.131 (8.77); 8192: 0.908 (125.0); 16384: 0.884 (251.0). 3 rows, bank write: 256: 1.411 (5.86); 320: 1.114 (8.89); 352: 1.121 (9.04); 384: 1.126 (9.25); 8192: 0.872 (139.0); 16384: 0.905 (271.0). 4 rows, plain: 256: 1.385 (6.11); 320: 1.112 (9.38); 352: 1.116 (9.56); 384: 1.099 (9.88); 8192: 0.898 (147.0); 16384: 0.906 (287.0). 4 rows, bank write: 256: 1.413 (6.47); 320: 1.106 (9.86); 352: 1.107 (10.1); 384: 1.106 (10.4); 8192: 0.898 (157.0); 16384: 0.935 (308.0); the accuracy check stored with every size reads passed (attention residual with a separate prefix output, plain and with the bank write, 1–7 rows scored)
- E3 [2026-12, gfx950 (MI355X), FlyDSL 0.4.2 or later as the kernels require (the version of the runs is not recorded), N=1, the kernel time stored with each of four kernels of the in-place form as of this month, one run per kernel; the ruler's settings are not stored with the values] the in-place form (two bf16 score weights multiplied in the kernel, `prefix` only read without an addend, baseline vLLM's Triton kernel for the op), bf16 out with the norm, no addend, no bank write, 1, 2, 3 and 4 rows scored, on a 753-line text from which that page's `kernel_5.py` differs only in the walk a bank write takes at one token a workgroup, so the two build the same kernels for these variants (a persistent grid walked in a fixed stride): 58.0, 70.0, 91.6 and 112.0 µs at 8192 tokens, 110.0, 137.0, 182.0 and 222.0 µs at 16384; the accuracy check stored with these sizes reads passed (attention residual with the prefix updated in place, hidden 7168, 8 bank rows)
- E4 [2026-12, gfx950 (MI355X), FlyDSL 0.4.2 or later as the kernels require (the version of the runs is not recorded), N=1, the kernel time stored with each of four kernels of the in-place form as of this month, one run per kernel; the ruler's settings are not stored with the values] the in-place form (two bf16 score weights multiplied in the kernel, `p` stored back to `prefix`, baseline vLLM's Triton kernel for the op), bf16 out with the norm, with the addend and the bank write, 1, 2, 3 and 4 rows scored, on a 732-line text whose token body and claimed walk are those that page's `kernel_5.py` builds for a bank write at 4 or more tokens a workgroup (slots 0–3 assigned, later tokens claimed from a counter the host zeroes): 113.0, 122.0, 133.0 and 149.0 µs at 8192 tokens, 222.0, 252.0, 268.0 and 328.0 µs at 16384; the accuracy check stored with these sizes reads passed (attention residual with the prefix updated in place, hidden 7168, 8 bank rows)
