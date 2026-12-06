---
title: "MXFP4 fused MoE, hidden 6144, 257 experts, top-9, inter 256, 16×16-shuffled weights, at 8, 16, 32 and 64 tokens — the code of the kernel that folds the routing sort into stage 1: the sort rebuilt in LDS by every stage-1 workgroup, MXFP4 quantization of the gathered rows inside stage 1, an atomic stage 2"
kind: case
ops: [moe, fused_moe]
dtypes: [mxfp4]
regimes: ["tokens 8-64"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's fused MoE, per token count: one-sided Student-t lower bound of aiter's time over the kernel's, L2 flushed before each call, one run", value: "1.113, 1.079, 1.112, 1.094 at 8, 16, 32, 64 tokens", gpu: MI355X, workload: "bf16 tokens × MXFP4 experts in aiter's 16×16 preshuffle, MXFP4 activations, hidden 6144, 257 experts, top-9, inter 256; 8, 16, 32, 64 tokens", date: "2026-11"}
  - {metric: "speedup over aiter's fused MoE, as stored with the kernel, one run", value: "1.139, 1.099, 1.025, 1.106 at 8, 16, 32, 64 tokens", gpu: MI355X, workload: "the same layer and token counts", date: "2026-12"}
  - {metric: "what aiter's MXFP4 sort node costs in front of the folded kernel, differences paired per round", value: "3.9–6.0 µs on the per-kernel CUDA-graph timer, 2.8–5.8 µs back to back without a flush, at 8–64 tokens", gpu: MI355X, workload: "the same layer and token counts", date: "2026-11"}
---

# MXFP4 fused MoE at 8–64 tokens with the routing sort folded into stage 1: the kernel's code (hidden 6144, 257 experts, top-9, inter 256)

One kernel of the family of [fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md) (which calls it the 257/256 fold
kernel; its all-m kernel is the layer's kernel for every token count; "m" is the tokens in the call): FlyDSL, MXFP4
weights in aiter's 16×16 preshuffle, MXFP4 activations, built for 8, 16, 32, 64 tokens. Two launches, one per GEMM:
every stage-1 workgroup rebuilds in LDS the part of the routing sort it needs and the stage-1 grid zeroes the output,
so no sort launch runs. Technique: [moe/few_tokens](../moe/few_tokens.md) (FlyDSL side `../flydsl/moe.md`); in
evidence copied from it, "the port" is this kernel and "the source" the implementation it was ported from.

| File under `sources/fused_moe_shuffled_16x16_few_tokens/` | Kernel | Lines |
|---|---|---|
| `kernel_1/` (8 files, entry `kernel.py`) | FlyDSL, model dim 6144, 257 expert slots, top-9, intermediate dim 256, weights in the 16 × 16 shuffled layout; 8, 16, 32 and 64 tokens | 4,196 |

## Applies when

- **The op**: `w1` (257, 512, 6144) and `w2` (257, 6144, 256) fp4 e2m1 in aiter's 16×16 preshuffle, one E8M0 scale
  per 1×32 (shuffled, padded to (256, 8)); bf16 `hidden_states`, fp32 `topk_weights`, int32 `topk_ids` with 9
  distinct experts per token, no expert mask; SiLU on separate gate and up rows, activations quantized to MXFP4,
  routing weight applied in stage 2; bf16 `out`. A routed item is one (token, expert) pair.
- **8, 16, 32, 64 tokens**, where a call is tens of µs and the sort would be a graph node of its own (34.4–95.7 µs
  folded, on the source *(field, E1)*). The token count is a compile-time constant of stage 1.
- **The sort fits one 256-thread workgroup**: 72–576 items in 1–3 passes, one thread per expert in the scan with
  expert 256 counted apart, so up to 256 + 1 experts as written. Stage 1 runs tile-M 16 with inline activation
  quantization, and asserts both.
- **Baseline**: aiter's `fused_moe`, won from 1.03; its table picks the inline-quantizing `f16in` stage 1 for 4–128
  tokens here (S1).
- **Accuracy bounded**: SQNR ≥ 10 dB (13 dB when § Result was measured) against a bf16 reference that also quantizes
  input rows and intermediate to MXFP4; two runs need not match, so stage 2 may add with atomics.
- **Model**: GLM-5.2's MXFP4 MoE (256 routed + the fused shared expert, top-9); inter 256 is its 2048 split 8 ways.

## Counter-signals

- **32 tokens: stored 1.025 (76.0 µs), under 1.03** *(field, E11)*; two later paired checks read 1.030
  (`../moe/few_tokens.md` §2); the three earlier readings of 1.099–1.117 did not repeat. **16 tokens** is the thinnest
  margin in the earlier readings (1.079, 1.079, 1.087) *(field, E3, E4, E5)*.
- **Need identical bytes: use a fixed-order stage 2** (§ Code 7). Stage 2 adds a token's 9 weighted rows with bf16
  atomics in arrival order: 48.4–51.9 dB SQNR between two runs *(field, E2)*.
- **Other token counts: not built.** The layer's all-m kernel reads 2.489 and 2.016 at 1 and 2 tokens, 0.137 and
  0.314 at 4 and 128, so nothing reaches 1.03 at 4 and 128 *(field, E3)*. From 128 tokens the replicated sort grows
  with the items and runs in every workgroup of a growing grid (estimated).
- **The head is repeated, unmeasured work**: every stage-1 workgroup (144–554 at 8–64 tokens, surplus included)
  loads the items, builds the histogram and runs step d's scan; HBM is idle until step e names the expert. The early
  issue of the first weight stages is the mitigation, also unmeasured.
- **Read, not run**: that the source runs three graph nodes here (S2); stage 1's split-K exchange, n-fusion,
  item-direct head, k-rotation and stage 2's non-atomic epilogues are reached by no delivered token count.
- **Where the fold loses on other kernels**: `../moe/few_tokens.md`, Counter-signals.

## Mechanism

- **Two launches.** The source does not fold here: aiter's MXFP4 routing sort (which also zeroes `out`), stage 1,
  stage 2 (S2). This kernel drops the sort launch; what a node costs at a few tokens: `../moe/few_tokens.md` §1.
- **Stage 1**, per token count: the head, then gate/up GEMM on the block's 16 gathered hidden rows, quantized to
  MXFP4 inside (§ Code 6), SiLU(gate) · up, MXFP4 intermediate in sorted-row order. A 256-thread workgroup takes one
  m-block (16 sorted rows of one expert) and one of 2 n-blocks; upper-bound grid of 144, 288, 518, 554 workgroups
  (§ Code 5). K loop, rings, tile order: [fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md) § Mechanism, 4–128 tokens.
- **The head** (steps of `../moe/few_tokens.md` How to write it):
  - **a.** Zero `out` as int32 words over the whole grid, surplus included. **b.** Load the workgroup's `topk_ids`
    and weights into registers; padding reads −1. **c.** Zero a 272-word LDS histogram under those loads, then one
    LDS atomic add per item (§ Code 1, 8).
  - **d.** ⌈count / 16⌉ blocks per expert; DPP scan per wave, wave totals through LDS, exclusive offsets; expert 256
    placed last (§ Code 2, 3).
  - **e.** The thread whose expert owns the m-block writes expert id and block index to LDS. **f.** Rank that
    expert's items (DPP scan of `item == expert`), keep ranks [lo, lo + 16) as rows (§ Code 4). **g.** n-block 0
    publishes sorted ids, weights and expert for stage 2.

  a–d run in every workgroup; then the device bound (step d's blocks × 2) sends the surplus home; at 32 tokens the
  tile id is remapped per XCD after that test (`../moe/grouped_sorted_tokens.md` §2). The first two weight stages are
  issued as soon as step e has the expert, before f and g, so the head runs under the weight stream.
- **Stage 2**, one compile: a port of aiter's `mxfp4_gemm2.py`; per m-block 24 workgroups of 256 columns, K 256 in one
  tile, rows × routing weight added into `out` with bf16x2 atomics (§ Code 7), grids of 1728–6648 with device exit
  (`../moe/grouped_sorted_tokens.md` §2, §6).
- **Resources**: `functools.cache` compiles; workspace per call; sort scratch (352 + 256 · ⌈9M / 256⌉) LDS words,
  2.4–4.4 KiB.

## Code

Port from `kernel_1/` (table at the top); each entry points into its stage-1 or stage-2 kernel and shows the lines
that are the point. Explained in [moe/few_tokens](../moe/few_tokens.md) § How to write it.

### 1. The item loads, the zeroing of `out` and the expert histogram (steps a–c)

Top of the stage-1 kernel: step b's loads are issued first (`_MT` items, `_NREP` passes; `_TKWN` on, so weights load
beside ids), step a's zero stores of `out` behind them, and the histogram `cnt_tiles` is zeroed under the loads.

```python
for _r in range_constexpr(_NREP):  # (b) issue the loads of this thread's items; a padding item reads index 0
    _i = tx_i32 + fx.Int32(_r * 256)
    _m = _ashr(_i - fx.Int32(_MT), 31)      # -1 iff _i < MT
    _tk_regs.append((_global_i32_at(arg_topk, _i & _m), _m))
    if const_expr(_TKWN):
        _tkw_regs.append(_global_i32_at(arg_topkw, _i & _m))
```

### 2. An inclusive add-scan over the 64 lanes of a wave (the scan of steps d and f)

`_dpp_scan_wave`: `row_shr` 1, 2, 4, 8 (0x111–0x118), then `row_bcast15` (0x142, row mask 0xA) and `row_bcast31`
(0x143, row mask 0xC), `bound_ctrl` set so shifted-in lanes add 0. Needs a full EXEC mask
(`../moe/grouped_group_mapping.md` §5).

```python
    for ctrl in (0x111, 0x112, 0x114, 0x118):
        t = dpp_utils.update_dpp_i32(0, _raw(x), ctrl, 0xF, 0xF, True)
        x = x + fx.Int32(t)
    t = dpp_utils.update_dpp_i32(0, _raw(x), 0x142, 0xA, 0xF, True)
    x = x + fx.Int32(t)
    t = dpp_utils.update_dpp_i32(0, _raw(x), 0x143, 0xC, 0xF, True)
    x = x + fx.Int32(t)
    return x
```

### 3. Blocks per expert and their offsets (step d)

`_scan_d`: thread t turns expert t's count into ⌈count / 16⌉ blocks, scans in its wave (entry 2), lane 63 stores the
wave total, and each thread adds the earlier waves'. Expert 256 has no thread: counted apart, placed last. The last
value returned is the total from which the device computes the bound (entry 5).

```python
    _pref = (  # the totals of the waves before this one
        (_w0 & _ashr(fx.Int32(0) - wave, 31))
        + (_w1 & _ashr(fx.Int32(1) - wave, 31))
        + (_w2 & _ashr(fx.Int32(2) - wave, 31))
    )
    _t256 = _w0 + _w1 + _w2 + _w3  # expert 256's blocks start here: it is placed last
    _excl = _inc + _pref - _nb_a  # exclusive block offset of this thread's expert
```

### 4. The rank of an item among its expert's items, and the block's 16 rows (step f)

Step f in a workgroup that passed the bound: for an item of the block's expert `fold_e`, `_d` is its rank minus `_lo`;
with `_d` in [0, 16) it stores its token id (`rw_tiles`), `(slot << 24) | token` (`st_tiles`) and weight. A padding
item's −1 also tests equal but comes after every item, so it changes no rank; in the block's rows it stores a token
id at or above the token count, which stage 2 skips (read, not run).

```python
    _d = _base + _p2 + _inc2 - _x - _lo
    if _x == fx.Int32(1):
        if fx.Uint32(_d) < fx.Uint32(BM):
            _tok = _i // fx.Int32(_TOPK)
            _kk = _i % fx.Int32(_TOPK)
            _scalar_store(rw_tiles, _d, _tok, fx.Int32)
```

### 5. The upper bound of the stage-1 grid

The host's grid from the token count alone (`num_n_blocks` 2, `NF` 1): 144, 288, 518, 554 workgroups at 8–64 tokens.
The host reads no count back; the device bound comes from step d (`../moe/grouped_sorted_tokens.md` §2).

```python
# every routed item, plus up to BM - 1 padding rows for each expert the items can hit
active = min(n_tokens * TOPK, NE)
max_m_blocks = (n_tokens * TOPK + active * (BM - 1) + BM - 1) // BM
tiles = max_m_blocks * (num_n_blocks // NF)
```

### 6. MXFP4 quantization of the gathered rows inside stage 1

After the head, stage 1 quantizes its 16 gathered rows itself: per lane the max |x| of its 8 bf16 values, a DPP quad
max (`quad_perm` 0xB1 then 0x4E) so the four lanes holding a 32-value group share one amax, `_inline_e8m0` (rounded
up), then `cvt_scalef32_pk_fp4_bf16` packs 8 values into one fp4 dword for the swizzled LDS A tile.

```python
e8 = [_inline_e8m0(a[i]) for i in range_constexpr(n)]  # the E8M0 scale, rounded up
for i in range_constexpr(n):
    qs_raw = _raw(fx.Float32(_raw(e8[i] << fx.Int32(23)).bitcast(T.f32)))
    pk = _raw(fx.Int32(0))
    for j in range_constexpr(4):  # 8 bf16 values into one dword of fp4
        src_bf16x2 = _raw(
            fx.Vector.from_elements([h_dw[i][j]], fx.Int32).bitcast(fx.BFloat16)
        )
        pk = rocdl.cvt_scalef32_pk_fp4_bf16(T.i32, pk, src_bf16x2, qs_raw, j)
```

### 7. Stage 2 adds each row's bf16 pairs into `out` with atomics

The end of stage 2's epilogue: rows × routing weight packed as bf16 pairs, then one `atomicrmw fadd` (monotonic,
agent scope) per pair into the token's row of `out`; a padding row's token id is not below the token count `i32_M`.

```python
for mr in range_constexpr(M_REPS):
    token_id = packed[mr] & fx.Int32(0x00FFFFFF)
    if token_id < i32_M:
        row_base_addr = (
            token_id * fx.Int32(N_OUT) + n_block_idx * fx.Int32(BN) + col_start
        )
```

Not this: these adds where two runs must give the same bytes (48.4–51.9 dB between runs *(field, E2)*); a fixed-order
stage 2, e.g. one wave per route and an LDS sum in route order as the all-m kernel runs at 1–2 tokens
([fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md) § Mechanism, 1–2 tokens).

Not this: the loop in a plain Python helper, where the `if` runs at trace time and the guard is dropped silently, so
the atomics fire on padding rows; the epilogue is a `@flyc.jit` function. Without the guard FlyDSL's `a16wmix` stage 2
ran about 13× slower at 896 experts *(field, E6)* (`../flydsl/moe.md` § grouped_sorted_tokens §2;
`../flydsl/language/compile_errors.md`).

### 8. Steps c and f in short: the LDS atomic add and the rank from a scan

Step c is `_lds_atomic_add`, a copy atom from `fx.UniversalAtomicAdd(fx.Int32)` onto the histogram word; step f is
the rank: `_is_eq` flags the block's expert, `_dpp_scan_wave` scans the flags.

```python
_x = _is_eq(_v, fold_e)          # 1 where this item routes to the block's expert
_inc2 = _dpp_scan_wave(_x)       # inclusive scan inside the wave, then wave totals through LDS
_d = _base + _p2 + _inc2 - _x - _lo
```

## Result

Against aiter's `fused_moe`, per token count, one run each (rulers: `../gemm/measurement.md` §1):

| Reading | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| one-sided Student-t lower bound, 16 or 32 rounds of CUDA-graph replays, L2 flushed, Kineto, MI355X *(field, E3)* | 1.113 | 1.079 | 1.112 | 1.094 |
| lower-bound speedup, L2 flushed, FlyDSL 0.3.2, 2026-10 *(field, E4)* | 1.122 | 1.079 | 1.099 | 1.081 |
| a separate run of 2026-10, ruler not stated *(field, E5)* | 1.129 | 1.087 | 1.117 | 1.090 |
| stored with the kernel as delivered, later *(field, E11)* | 1.139 | 1.099 | 1.025 | 1.106 |

The layer's all-m kernel reads 0.925, 0.180, 0.820 and 0.813 at these counts *(field, E3)*.

**What the fold gained**, on the source with its fold off (three nodes) and on, one median per arm *(field, E1)*:
39.09 → 34.38, 53.20 → 49.68, 84.28 → 79.19, 102.04 → 95.67 µs at 8, 16, 32, 64 tokens (vs aiter 1.007 → 1.146, 1.015
→ 1.088, 1.058 → 1.132, 1.043 → 1.099): 3.5–6.4 µs a call, 6–12%. Remeasured, the sort node cost 3.9–6.0 µs on the
timer and 2.8–5.8 back to back, which bounds the saving *(field, E7)*.

**Accuracy**, 3 input sets per count *(field, E8)*: kernel vs aiter 45.9–49.9 dB, source vs aiter 45.8–51.9, kernel
vs source 48.5–51.5, kernel run 2 vs run 1 48.4–51.9: equivalent by `../moe/few_tokens.md` §3. Two calls at once on
two streams (unrestricted, and on the same 64 CUs): 0 wrong in 20 tries at every count *(field, E9)*.

To confirm the fold: a trace of one call shows two GEMM kernels and no `mxfp4_moe_sort` or `moe_sorting`
(`../moe/few_tokens.md`, How to confirm it took effect).

## Evidence

- E1 [2026-10, gfx950, FlyDSL 0.3.2, N=1, per-kernel CUDA-graph timer (Kineto); one run per arm, aiter re-timed in each arm] the source with the fold off at these counts (three nodes) against the fold on: 8 tokens 39.086 vs 34.376 µs, 16 53.201 vs 49.683, 32 84.284 vs 79.193, 64 102.04 vs 95.673; aiter / candidate 1.007 vs 1.146, 1.015 vs 1.088, 1.058 vs 1.132, 1.043 vs 1.099 (257 experts, inter 256, top-9, the bench's input sets)
- E2 [2026-10, gfx950, FlyDSL 0.3.2, N=3, three of the ruler's input sets per token count, SQNR of the bf16 output between two runs] 48.35–51.87 dB at m 8, 16, 32, 64 (the 257/256 fold kernel's sources, byte-identical)
- E3 [2026-11, gfx950, FlyDSL ?, N=1, one-sided Student-t lower bound of aiter's time over the kernel's after 16 or 32 rounds of CUDA-graph replays with L2 flushed before each call, kernel times from a rocprofiler-sdk tracer (the 257/256 fold kernel: through Kineto), one MI355X] speedup over aiter in the latest run, per token count m 1–4096: 257/256 all-m 2.489, 2.016, 0.137, 0.925, 0.180, 0.820, 0.813, 0.314, 0.855, 0.372, 0.431, 0.793, 0.741; 33-expert 1.272, 1.109, 1.052, 1.021, 0.973, 1.022, 1.053, 1.186, 1.237, 1.285, 1.670, 1.090, 1.072; 65-expert all-m 1.316, 1.085, 1.031, 0.984, 0.965, 0.998, 1.012, 0.898, 0.958, 1.020, 1.238, 0.868, 0.811; 257/256 fold at m 8, 16, 32, 64: 1.113, 1.079, 1.112, 1.094, from an earlier run and not re-measured in the latest
- E4 [2026-10, gfx950, FlyDSL 0.3.2, N=1, lower-bound speedup over aiter, one run, L2 flushed per call] 1.1220, 1.0786, 1.0987, 1.0805 at 8, 16, 32, 64 tokens (the same kernel sources as the 257/256 fold kernel)
- E5 [2026-10, gfx950, FlyDSL 0.3.2, N=1, a separate run of 2026-10, ruler not stated in the record; later builds of the kernel read differently] speedup over aiter 1.129, 1.087, 1.117, 1.090 at 8, 16, 32, 64 tokens (257 experts, top-9, model dim 6144, inter 256, the folded kernel)
- E6 [2026-08, gfx950 (the source does not name the GPU; its `NUM_CU = 256` is commented as gfx950's), FlyDSL ?, N=?, ruler not stated] FlyDSL's own source comment: without `@flyc.jit` on the atomic bf16 epilogue helper, its `token_id < M` guard runs at trace time and is dropped, so the atomic scatter fires on padded and out-of-range rows: stage 2 ~13× slower, 39 → ~490 µs at 896 experts (FlyDSL `moe_2stage_a16wmix` stage 2, shape not stated; ROCm/FlyDSL#948, commit 47ed57a6, read at dd8373349:kernels/moe/moe_2stage_a16wmix/gemm2.py:39-41)
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, aiter dbd8bf5, N=8 / 6 / 5 rounds; back-to-back replay of a 20-call graph without a flush, and the per-kernel CUDA-graph timer through a rocprofiler-sdk tracer and through Kineto; differences paired per round] the folded kernel with aiter's MXFP4 sort node (`mxfp4_moe_sort`) in front minus the folded kernel alone, at 8–64 tokens: back to back 2.80–5.82 µs, the timer through the rocprofiler-sdk tracer 3.96–6.03, through Kineto 3.85–5.80 (257 experts, top-9, model dim 6144, inter 256)
- E8 [2026-10, gfx950, FlyDSL 0.3.2, N=3, three of the bench's input sets per token count, SQNR of the bf16 outputs] port vs aiter 45.88–49.89 dB, source vs aiter 45.85–51.88, port vs source 48.49–51.53, port run 2 vs run 1 48.35–51.87 at 8, 16, 32, 64 tokens
- E9 [2026-11, gfx950, FlyDSL 0.3.2, N=20 tries per condition and token count, check (c) of E10 on the unmodified kernels] wrong output, tries out of 20 on unrestricted streams / on the shared 64 CUs: 33-expert m 1 16/20, m 2 19/20, m 4 18/20, m 8 19/20, m 16 19/20, m 32–4096 20/20; 65-expert all-m m 1 0/20, m 2 18/20, m 4–32 19/20, m 64–4096 20/20; 257/256 all-m m 1 0/0, m 2 0/3, m 4 20/20, m 8 0/20, m 16 20/20, m 32 19/20, m 64–128 20/20, m 256 19/20, m 512–2048 20/20, m 4096 20 of 20 unrestricted, then a GPU memory access fault in one of its grouped GEMM kernels; 257/256 fold 0 at every token count
- E10 [2026-11, gfx950, FlyDSL 0.3.2, N=20 tries per condition and token count (24 graph replays), stress checks on MI355X] 0 differing tries for the earlier builds of the five newer kernels at every token count they are built for under (a) a stream limited to 16 CUs, one limited to 64 CUs, a second call with the same inputs on another stream, replays of one captured graph; (b) one CUDA graph replayed 24 times with three input sets copied into its buffers, each replay compared with an eager call on the same inputs; (c) two calls at once on two streams, each with its own input set and outputs, on unrestricted streams and on two streams limited to the same first 64 CUs, each compared with an eager call alone
- E11 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over aiter's fused MoE and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] tokens: speedup (µs): 8: 1.139 (32.9); 16: 1.099 (48.0); 32: 1.025 (76.0); 64: 1.106 (93.4); the accuracy check stored with every size reads passed
- S1 aiter/configs/model_configs/glm5_fp4_tuned_fmoe.csv:52 tokens 4–128 at model_dim 6144, inter_dim 256, 257 experts: `flydsl_mxmoe_g1_a4w4_16x256x256_f16in_nt` (rows 52–57); tokens 1 and 2: `flydsl_moe1_afp4_wfp4_bf16_…_fp4` (rows 50–51)
- S2 the implementation the kernel was ported from (no public copy) folds only at M in {6, 12, …, 42} and otherwise calls aiter's `_fused_moe_impl`, whose sort is `aiter.mxfp4_moe_sort` (`aiter/fused_moe.py:161` of the baseline); the baseline's `aiter/ops/flydsl/moe_sorting.py:4-8` is a drop-in for `moe_sorting_fwd`, with the same signature
