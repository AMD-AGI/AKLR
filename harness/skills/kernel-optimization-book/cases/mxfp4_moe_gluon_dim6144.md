---
title: "DeepSeek-V2 / GLM Gluon MoE layer, MXFP4 experts, a shared expert, hidden 6144, top-8 of 256, inter 256 or 512: ticket-placed jobs, fixed-order reduce"
kind: case
ops: [moe, fused_moe, grouped_gemm, gemm, topk]
dtypes: [mxfp4, bf16, fp32]
regimes: ["tokens 1-16", "tokens 32-256", "tokens 1024-4192"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: measured N=1
measured:
  - {metric: "speedup over SGLang's path on aiter (router GEMM, biased_grouped_topk, fused_moe), per size, one run of the ruler per kernel", value: "1.030 (DS256, 128 tokens) to 2.186 (DS256, 2 tokens) over the 24 sizes", gpu: MI355X, workload: "expert intermediate dim 256 (DS256) at 1, 2, 4, 8, 16, 32, 128, 256, 1024, 2048, 3072, 4096 and 4192 tokens; 512 (DS512) at 1, 2, 4, 8, 16, 256, 1024, 2048, 3072, 4096 and 4192", date: "2026-11"}
---

# DeepSeek-V2 / GLM MXFP4 MoE layer in Gluon (model dim 6144, 256 routed experts and a shared expert)

Nineteen Gluon kernels for a whole MoE layer on one rank, a family of the library that
[triton/kernels/kernel_library](../triton/kernels/kernel_library.md) maps; techniques in
[triton/moe](../triton/moe.md), op card [../moe/INDEX.md](../moe/INDEX.md). Labels: DS256 and DS512 for the rank's
expert intermediate dimension ([triton/moe](../triton/moe.md) §1), then the token count (`DS256/m2`; `DS256/m8–m16`
is one kernel for several counts). Four are read whole: DS256/m1, DS256/m256, DS256/m4096–m4192 and DS512/m1–m2;
start a neighbouring shape from one of them.

## Applies when

- **Op.** SGLang's `DeepseekV2MoE.forward_normal` on one rank: bf16 router logits (`hidden_states` tokens × 6144,
  router weight 256 × 6144), sigmoid top-8 of 256 with an fp32 correction bias, weights renormalized × 2.5, the
  shared expert as slot 256 at weight 1, MXFP4 experts (e2m1, e8m0 per 32) in aiter's 16 × 16 preshuffle and
  `shuffle_scale` order ([triton/gluon/mfma](../triton/gluon/mfma.md) §7); `out` bf16. Sizes: § Result.
- **Baseline.** SGLang's path on aiter: router GEMM, `biased_grouped_topk`, shared-expert append, `fused_moe` (alone:
  [fused_moe_shuffled_16x16](fused_moe_shuffled_16x16.md)). All-to-all, EPLB, deterministic inference: not covered.
- **Accuracy.** `bounded`, SQNR floor 10 dB. 12 of the 19 kernels hold relaxed integer atomics (tickets, job
  counters, bitmasks): tickets place rows, every float sum is in a fixed order, no float atomic
  ([triton/moe](../triton/moe.md) §6, §10, [triton/numerics](../triton/numerics.md) §8). The reference rounds the
  logits to bf16 before the sigmoid and adds the bias in fp32; ties go to the lower id
  ([triton/moe](../triton/moe.md) §5.1, [triton/numerics](../triton/numerics.md) §9).

## Counter-signals

- **32–256 tokens are the lowest: DS256 1.086 at 32, 1.030 at 128, 1.160 at 256; DS512 1.043 at 256**
  (`../triton/moe.md` E1), where kernel and baseline both stream nearly every expert's weights (inferred). Outside that band
  the lowest are DS512 at 16 tokens (1.097) and at 1024 (1.152).
- **No kernel**: DS512 at 32–128 tokens, DS256 at 64, both between 256 and 1024 and above 4192.
- **One run does not resolve about 1%**: DS256 at 2 tokens against itself spread 0.9–3.2% over 3 runs
  *(field, E2)*, 3.05% over 14 *(field, E3)*; a later run moved 57 of 96 MoE sizes by −6.3% to +7.0% (`../triton/moe.md` E1).
- **Little room under the bound**: MXFP4 rounding of both GEMM inputs alone is 13.45 dB at 256 tokens (`../triton/numerics.md` E2)
  against the 10 dB floor; a further error must stay above about 12.6 dB (estimated;
  [moe/grouped_correctness](../moe/grouped_correctness.md) §6).
- **Shapes are literals.** 256 experts as `(256,)` vectors, top-8 plus shared as `row * 9`, × 2.5 in device
  code, 12 router splits in DS256/m8–m16's top-k: a port reads every literal, not only its size's branch
  ([triton/kernels/kernel_library](../triton/kernels/kernel_library.md) §1, [triton/moe](../triton/moe.md) §12).
- **Branches a size does not take** were not compiled or checked (DS256/m1's 2-token projection and non-peeled
  top-k). Count launches in a trace, not a docstring *(field, E5)*.
- **Not run:** DS256/m4096–m4192's buffer aliasing ([triton/moe](../triton/moe.md) §12); the XCD placement of
  § Code 7 ([triton/moe](../triton/moe.md) §7); the shared expert's combine alone.
- **The fusions were timed on toy kernels only** ([triton/moe](../triton/moe.md) §2, §4, §9): they saved time in a
  toy top-4-of-32 MoE, but on synthetic fp8 shapes with 256 experts, top-8 they replayed slower than a K-split design.

## Mechanism

| Tokens | DS256 | DS512 | Launches | Decomposition |
|---|---|---|---|---|
| 1–2 | a kernel per count (1), (2) | one kernel (1, 2) | 3–4 | router (split-K tiles, or one full-K program per expert at DS256, 2 tokens) beside the hidden-state MXFP4 quantization; the gate-up of every route split along K (4 splits at DS256, 12 at DS512 at 1 token) and finished by a small launch, or whole (DS512 at 2); down and combine over (token, column tile) |
| 4–16 | two kernels (4), (8, 16) | a kernel per count (4), (8), (16) | 3 (DS512 at 16 tokens: 5) | router + quantization; one launch runs the gate-up of every route; down + combine. DS512 at 16: front, selection writing masks, two grouped-expert launches, combine |
| 32–256 | a kernel per count (32), (128), (256) | one kernel (256) | 5 (DS512: 6) | router, quantization, counter init; selection on relaxed atomics; gate-up over expert jobs (DS256 at 128 and 256 derives the job from the counts); down; an atomic-free reduce writes `out` |
| 1024–4192 | two kernels (1024, 2048, 3072), (4096, 4192) | a kernel per count | 6 | full-K router + quantization; selection; a prepare launch writes job lists ([moe/grouped_tile_pricing](../moe/grouped_tile_pricing.md) §5); grouped gate-up; routed down; the shared expert's down writes `out` |

- **Techniques** (§ Code): router and quantization in one grid (§2), except DS256 at 128 and 256 tokens; experts
  selected in the kernel by a rank loop at 1–16 tokens but DS512 at 16, and recomputed in each gate-up program at
  DS256, 1 and 2 tokens (§1, §3; [../moe/few_tokens.md](../moe/few_tokens.md));
  SwiGLU and requantization in full-K gate-up epilogues ([triton/moe](../triton/moe.md) §7, §8); jobs derived by a
  scan (§4; [triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6); down + combine in registers at DS512, 1–2 tokens (§5).
- **Two calls, launch by launch** *(field, E5)*. DS256 at 2 tokens: router and quantization (304 programs); selection
  and gate-up (2306); activation and requantization (72); down and weighted combine (768). DS256 at 256 tokens:
  router; selection (top-8, relaxed tickets, quantization); gate-up over expert tiles; down; a fixed-order reduce.
- **The shared expert** (id 256, weight 1) is the ninth route up to 16 tokens; at 32–256 its jobs run first, its down
  stored straight into `out`, the reduce adding the 8 routed partials; from 1024 its down epilogue gathers the routed
  partials and writes `out`, no combine launch ([triton/moe](../triton/moe.md) §10).

**What the four kernels take from the call, and what is written in** (read from the source; not timed):

| | DS256/m1 | DS256/m256 | DS256/m4096–m4192 | DS512/m1–m2 |
|---|---|---|---|---|
| Launches, in order | `_router_linear` → `_select_and_up` → `_activate_quantize` → `_padded_down`: 4 | `_router_projection` → `_select_and_quantize` → `_expert_tiles` twice, the gate-up then the down → `_reduce_parts`: 5 | `_prologue` → `_select_routes` → `_prepare` → `_experts` → `_paired_down` → `_shared_down`: 6 | `_front_split` → `_split_gate_up` → `_finish_gate_up` → `_down_reduce`: 4 at 1 token; `_front_split` → `_expert` → `_down_reduce`: 3 at 2 |
| From the call (constexprs) | token count and model dim (`x.shape`), the input's row stride, intermediate dim (`w13.shape[1] // 2`) | the same | the same | the same |
| Asserted | nothing on the host | nothing on the host; `gl.static_assert`s in `_job_for_tile` that bound the token count (`9 * M < 16384`, `257 * (PAD // TM) <= 4096`) | nothing on the host; `gl.static_assert(K == 256 and BM == 128)` in `_paired_down` | nothing on the host |
| Written into the device code | 256 routed experts, 8 routes and the shared expert as a ninth at id 256 and weight 1, the factor 2.5; the router's K as 12 splits of 512 | the same routing; router tiles of 32 × 32 over K steps of 128; the gate-up's K tile 2048 (1024 up to 128 tokens); the down's K tile 256 | the same routing; expert ids in 9 bits (`info & 511`); gate-up tiles of 128 columns × 256 K; the down's K of 256 | the same routing; the router's K as 12 splits in steps of 256; the gate-up split 12 ways at 1 token, its K tile 1024 at 2; the down's K tile 512 |
| Picks by token count | the host's arms by `m`, written for 1 to 16 | `_tuning_for_rows(m)`: up to 128 tokens, or more | `_router_config(m)`, `_finish_config(m)` and `block_m` by `m` | `m == 1` or not |

**Porting** (no port was made or timed):

- **The routing is written in** (sigmoid top-8 of 256, × 2.5): another expert count, top-k or factor needs the
  selection rewritten and the literals 8, 9 and 256 followed through every launch.
- **Intermediate dim.** The down takes it as one K tile: DS256/m4096–m4192 asserts 256, DS256/m256 and
  DS512/m1–m2 pass 256 and 512 as that tile; DS256/m1 sizes its one `mfma_scaled` operand from the constexpr (512
  not compiled).
- **Model dim** must be a multiple of the K tiles above. Race the picks.

## Code

### 1. A gate-up program recomputes its route's expert (DS256, 2 tokens)

Each routed-route gate-up program calls this with its token (`row`) and route slot (`rank`) instead of waiting for
a top-k launch: `_routing_scores` gives the 256 ids and their sigmoid-plus-bias scores, `_next_expert` is one argmax
round (lowest id among the maxima), run `rank` + 1 times. Over 16384 one-wave programs this took 9.7–10.7 µs at
slots 0–4 and 11.3–11.4, 12.8–13.0 and 14.3–14.4 µs at slots 5, 6 and 7 *(field, E5)*
([triton/moe](../triton/moe.md) §4.1, §5.3).

```python
def _expert_at_rank(Logits, Bias, row, rank, SPLITS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [gl.num_warps()], [0])
    e, _, score = _routing_scores(Logits, Bias, row, SPLITS)
    available = gl.full((256,), True, gl.int1, layout)
    idx = _next_expert(score, available, e)
    for j in range(rank):
        available = available & (e != idx)
        score = gl.where(e == idx, -float("inf"), score)
        idx = _next_expert(score, available, e)
    return idx
```

### 2. Router tiles and the input's MXFP4 quantization in one grid, split by program id (DS256, 1 token)

`_router_linear` of DS256/m1: 192 one-wave programs each compute a 16 × 16
router tile over one K split of 512 and store its fp32 partial, beside 24 programs that quantize the token to MXFP4
*(field, E5)*; the role test is scalar, uniform over the program. On a toy router GEMV beside a 4-program phase, one
grid took 0.495–0.506× the time of two launches on the ruler's timer, 0.755–0.835× the replay time in three runs but
1.154× in the fourth (`../triton/moe.md` E10). Explained in [triton/moe](../triton/moe.md) §3.

```python
    program = gl.program_id(0)
    if program < 256 // BN * SPLITS:
        tile = program % (256 // BN)
        split = program // (256 // BN)
```

### 3. The top-k recomputed from the router's split partials in every gate-up program (DS256, 1 token)

`_expert_at_rank_peeled` of DS256/m1, in a launch of 1153 programs *(field, E5)*: program 0
publishes `Ids` and `Weights`, 1024 routed-route programs recompute their expert, 128 shared ones take id 256. It sums
the 12 split partials in split order, rounds once to bf16 (the reference's point), and runs `rank` + 1 ballot
elections, lowest id winning ([triton/moe](../triton/moe.md) §4.1, §5.3). Job j maps to slot 7 − j (untimed).

```python
    for part in gl.static_range(1, SPLITS):
        logits += gl.load(Logits + (row * SPLITS + part) * 256 + e)
    logits = logits.to(gl.bfloat16).to(gl.float32)
```

Not this: a gate-up copy whose bf16 rounding or tie rule differs from the publishing program's. With only the
gate-up copy changed, producer and consumer disagreed on a slot's expert on 12 of 13 inputs (`../triton/moe.md` E21); in the
accuracy check the copy without the bf16 rounding failed, the one with the higher-id tie rule passed *(field, E9)*.

### 4. A gate-up program derives its job from the per-expert counts (DS256, 256 tokens)

`_job_for_tile` of DS256/m256: no job-list launch; each gate-up program finds its tile from the
counts the selection's relaxed tickets left in `Counts`. Two prefix sums share one `gl.associative_scan` by bit
packing (tiles in the low 10 bits, routes above), `gl.max` keeps the expert whose tiles hold `tile`, and
`v_readfirstlane_b32` then makes the descriptor wave-uniform. Not compared against a job list
([triton/moe](../triton/moe.md) §4.2).

```python
        end = gl.associative_scan(chunks + (count << 10), 0, _add)
        begin = (end & 1023) - chunks
        row_begin = (end >> 10) - count
        chunk = tile - shared_jobs - begin
```

Not this: the 4-warp `gl.max` result used as it is where a `buffer_load` base depends on it: on a test kernel the
load became a waterfall loop (`v_readfirstlane_b32`, `s_and_saveexec_b64`, `s_cbranch_execnz`) *(field, E10)*.

### 5. Down and combine in one program: a token's routes against their experts' column slices (DS512, 1–2 tokens)

`_down_reduce` of DS512/m1–m2: one program per (token, column tile). `_tiny_projection` puts the
token's routes in the MFMA's A rows and the column slices of their 8 experts side by side in B; the `gl.gather`
keeps the diagonal blocks, route r against expert r, then they are weighted and summed in slot order in registers,
no partials in memory, no atomics; a second call adds the shared expert ([triton/moe](../triton/moe.md) §9).

```python
    acc = _tiny_projection(X, XS, W, WS, Ids, token, column, N, K, BN, BK, WARPS, False, CACHE)
    vn = gl.arange(0, 8 * BN, gl.SliceLayout(0, mma))
    diagonal = gl.gather(acc, vn[None, :] // BN, 0).reshape((8, BN))
```

### 6. One scratch allocation carved into typed regions (DS256, 128 tokens)

One `torch.empty` uint8 arena per call, carved into 11 typed regions on 64 KiB boundaries; what a launch reads
before writing is written by an earlier launch (program 0 of the router zeroes the per-expert counts the selection
takes tickets from). Explained in [triton/authoring](../triton/authoring.md) §6.

```python
# a DeepSeek-V2 MXFP4 MoE: one uint8 arena, each typed region starting on a 64 KiB boundary
regions = []
total_bytes = 0
for shape, dtype in specifications:  # ((jobs_count,), torch.int32), ((m, 8), torch.float32), ...
    region_bytes = dtype.itemsize * prod(shape)
    regions.append((total_bytes, region_bytes, shape, dtype))
    total_bytes += triton.cdiv(region_bytes, 65536) * 65536
arena = torch.empty((total_bytes,), dtype=torch.uint8, device=x.device)
return [arena.narrow(0, offset, size).view(dtype).view(shape) for offset, size, shape, dtype in regions]
```

Not this: a region at an offset that is not a multiple of 16 bytes: its tensor loses the `D` key and the launch
compiles another binary (a view at offset 8 of a 4 KiB buffer kept only the `S` key) *(field, E11)*.

### 7. A grouped walk of the router's tiles (DS256, 4192 tokens)

`_grouped_tile` of DS256/m4096–m4192. Program i runs on XCD i % 8 on the default stream
*(field, E12)* and on XCD (i + c) % 8 on a new one *(field, E13)*. Above 4096 tokens the router maps the 256 ids of
its 64 row tiles to (row tile, column tile) with 4 column tiles and `GROUP = 8`, so the 4 column tiles of one row
tile share an XCD (derived, not measured); at 1024–4096 tokens it walks the rows within a column. The gate-up from
1024 tokens uses the same helper ([triton/gluon/memory](../triton/gluon/memory.md) §14).

```python
    row = pid // (GROUP * COLS) * GROUP + pid % GROUP
    column = pid // GROUP % COLS
```

### 8. Shuffled e8m0 scale words unpacked into (row, group) bytes (DS512, 1–2 tokens)

`_unpack_bytes` and `_packed_weight` of DS512/m1–m2. In aiter's
`shuffle_scale` order one 32-bit word holds rows n and n + 16 at groups g and g + 4; two `gl.join` levels split
each word into bytes and a permute restores (row, group) order, the `[BN, BK // 32]` scale tile of `mfma_scaled`
([triton/gluon/mfma](../triton/gluon/mfma.md) §7).

```python
    raw = sw.reshape((BN // 32, BK // 256, 4, 16))
    scales = gl.permute(_unpack_bytes(raw), (0, 5, 3, 1, 4, 2))
    scales = scales.reshape((BN, BK // 32))
```

Not this: the scale words only reshaped to `[BN, BK // 32]`: relative error 0.94 on a test tile (`../triton/gluon/mfma.md` E5).

## Result

Speedups 1.030 (DS256, 128 tokens) to 2.186 (DS256, 2 tokens) over the 24 sizes *(field, E15)*; per size, one run
of the ruler each (`../triton/moe.md` E1) ([triton/tuning](../triton/tuning.md) §1):

| Tokens | 1 | 2 | 4 | 8 | 16 | 32 | 128 | 256 | 1024 | 2048 | 3072 | 4096 | 4192 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DS256 | 2.139 | 2.186 | 1.867 | 1.521 | 1.245 | 1.086 | 1.030 | 1.160 | 1.402 | 1.329 | 1.407 | 1.420 | 1.378 |
| DS512 | 2.093 | 1.829 | 1.324 | 1.184 | 1.097 | — | — | 1.043 | 1.152 | 1.391 | 1.235 | 1.161 | 1.166 |

- **At 2 tokens, launches.** The DS256 call took 19.06–19.61 µs in 4 launches, 4.76–4.90 µs each, on the ruler's
  Kineto timer *(field, E5)*, against a separately measured floor of 4.03–4.07 µs per launch there
  (`../triton/moe.md` E10): it fits a launch cost and does not isolate it. A kernel tracer reads a one-workgroup empty kernel at
  about 2.2 µs, rising with the grid (`../pitfalls/profiled_timer_floor.md` E9). On rocprofiler-sdk the kernel took 18.9–19.3 µs, the
  baseline 41.8–42.5 µs *(field, E3)*, which enqueues 8–11 device operations to these kernels' 3–4 *(field, E5)*.
- **At 256 tokens, bandwidth.** The DS512 call reads about 1.29 GB of weights in 225.5–236.8 µs *(field, E5)*, about
  80–95% of a 6.0–6.8 TB/s stream (estimated), which the baseline pays too.
- **Other one-constant changes**: [triton/moe](../triton/moe.md) §5.1, §7, §8, §9.

## Evidence

- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4 sessions, the ruler, one GPU, the implementation against itself and an identical copy] first session: Q2-R/m256 at 256 tokens 1.93, 1.92, 1.94; DS256/m2 at 2 tokens 2.18, 2.19, 2.17; second, (max − min)/mean of the first 3 runs: Q2-R/m256 0.91 %, DS256/m2 0.94 %; over all 8 runs (A and the copy) 0.95 % and 1.27 %; third and fourth, first 3 runs: Q2-R/m256 0.98 % and 2.46 %, DS256/m2 2.39 % and 3.17 %
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=14 runs per implementation, the ruler (rocprofiler-sdk), each run a new process, the implementation against itself] speedup: Q2-R/m256 at 256 tokens 1.972–2.008, (max − min)/mean 1.81 %; DS256/m2 at 2 tokens 2.169–2.236, 3.05 %, its time 18.9–19.3 µs and the baseline's 41.8–42.5 µs
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (the implementations' call times N=4, the top-k probes N=3), one GPU: launch traces with torch.profiler, the ruler's timer (Kineto) and bare graph replay on test kernels, the ruler on the implementations and on copies with one change (A/B: 4 alternated rounds per arm)] launch traces of the 96 MoE sizes: launches per call as in [triton/moe](../triton/moe.md) §1; every size compiles on its first call, none on its second, and 136 of 471 launches carry no token-count constexpr; DS256/m2 at 2 tokens grids 304, 2306, 72, 768; DS256/m1 at 1 token router launch 216 = 192 + 24 programs, selection and gate-up launch 1153; all 32 DeepSeek and MiniMax sizes from 1024 tokens sort before the gate-up; none of 185 kernel names is a quantizer alone; routers of 512 programs in MM256-FP4/m128, MM256-FP4/m256, MM256-FP8/m256, MM64-FP8/m128–m256 and of one full-K program per (token block, expert) in MM256-FP8/m1–m16, MM256-FP4/m2, MM64-FP4/m8–m16 above 1 token; Q2-E/m64 at 64 grids of 3072 and 4096, MM64-FP8/m128–m256 at 256 a persistent W13 kernel on 48 × 96; the same grids on two routings and graph replay equal to eager at 82 sizes; split-K finish launches in DS256/m2, DS256/m1, DS512/m1–m2 at 1 token and Q2-E/m8; the baseline enqueues 8–11 device operations at 1–2 tokens, these implementations 3–4; docstring lists differ from the trace at 7 sizes in 5 of 11 implementations; one trivial kernel reads 4.21 µs on the ruler's timer, each added one 4.06 µs, and a bare graph replay pays 1.815–1.844 µs per extra kernel; call times of the unchanged implementations, mean of 2 measurements of the ruler's timer, 4 runs: DS256/m2 at 2 tokens 19.06–19.61 µs (4.76–4.90 µs per launch), DS512/m256 at 256 225.5–236.8 µs, MM64-FP4/m128–m256 at 256 103.6–105.4 µs, MM256-FP4/m8192 at 8192 505.7–518.6 µs, an earlier batch of runs 225.8, 102.9 and 515.6 µs for DS512/m256, MM64-FP4/m128–m256 and MM256-FP4/m8192; DS256/m2 at 2 tokens, gate-up K splits 4 → 2 (grid 2306 → 1154): 2.183 → 2.175, 19.20 → 19.28 µs, runs 2.167–2.195 against 2.157–2.191, paired 95 % confidence interval of the ratio 0.991–1.001; top-8 of 256 at 16384 tokens: one wave per token 12.96–13.18 µs with no `s_barrier`, four waves 37.68–38.32 µs with 31, the same ids, no scratch in either; the keyed min (retired scores at −inf) 0 wrong of 4000 rows; MM64-FP8/m1–m16 exact at 8 and 16 tokens; MM64-FP4/m8–m16 at 2 tokens keeps 8 through its id tie rule; DS256/m2's election (§1, the form of [triton/moe](../triton/moe.md) §4.1) over 16384 programs 9.7–10.7 µs at slots 0–4, 11.3–11.4, 12.8–13.0 and 14.3–14.4 µs at slots 5–7, R² of a linear fit 0.724–0.774; MM256-FP8/m1–m16 and MM256-FP4/m2 give ±0 and every NaN payload one key each, Q2-RE/m1 gives 7 bf16 NaNs 7 keys; an MFMA-only fp16 loop with 4 useful rows: `instr_shape=[4, 64, 64]` 2432 µs, [16, 16, 32] 2810 µs; every finite E4M3FN code converts exactly to bf16; integer-scratch patterns over 100 calls: Q2-E/m64 at 64 tokens 9 and Q2-E/m128 at 128 4 in one run, 15 and 8 in another; 31 implementations with atomics, 20 runs each, one output each (the 96 MoE sizes; probe kernels)
- E9 [2026-11, gfx950 (MI355X), Triton not recorded, N=1, the ruler with its accuracy check (the unchanged implementations twice), one input set per size, copies of the implementations with one change; the selection copies also run directly] Q2-R/m256 at 256 tokens with token 0's first two ids swapped, everything else bitwise equal: a mismatch on `topk_ids` (violation fraction 2/2560), the unchanged implementation passed twice; DS512/m8 at 8 tokens ranking the unrounded logits: passed twice, no token's experts changed, error change unresolved; a gated-attention kernel at 32 rows with the attention kept in fp32 before the gate: passed twice, its scales' relative L2 against the float64 reference without that rounding 0.0032334 → 0.0032690; DS256/m1 at 1 token, the gate-up copy without the bf16 rounding of the summed logits: 6 of 16 tokens took another expert, the accuracy check failed; with the higher id winning ties: 4 tokens, the accuracy check passed
- E10 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] `x_ptr + e * (7168 * 2048)`, `e` an int32 from `gl.load`: `mul i32 %13, 14680064` in the LLVM IR, with `e.to(gl.int64)` `mul nsw i64`; `buffer_load` from a base offset by a program id, a kernel argument or a scalar `gl.load`: 1 `v_readfirstlane_b32`, no loop, by a 1-warp `gl.max` none, by a 4-warp `gl.max` 5 `v_readfirstlane_b32`, `s_and_saveexec_b64`, `s_cbranch_execnz`; bf16 offsets + 128 → `offset:256`, + 2048 → a second offset VGPR, + 2047 → 8 `buffer_load_ushort`; steps of 16 and 4080 bytes in the immediate; the 16×16 preshuffle offset from an i32 tile argument: 28 VALU (int32), 22 (`.to(gl.uint32)`), 28 (int32 with `gl.assume(tile >= 0)`); 2 bf16 per lane, int32 or uint32 offsets: 1 `buffer_load_dword` / `global_load_dword` either way; bf16 `[32, 64]`, 16 B per lane, base `X + slot * stride`: `stride` unmarked → 8 `buffer_load_ushort` and the async copy "failed to translate module to LLVM IR", `stride` "D", constexpr 4104 or `gl.multiple_of(slot * stride, 16)` → 1 `buffer_load_dwordx4` (`… lds`); a uniform `gl.load` ahead of any copy or store → `s_load_dword` (test kernels)
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 (the two-phase grid N=4), launches of small Gluon probe kernels with the binaries counted in the JIT cache; planted copies on one GPU checked against the op's reference in captured graphs with poisoned outputs (a first capture and two replays with new inputs, fresh captures per input set, a repeat, a check after the timing) and timed by the ruler, and direct calls against the op's reference; two toy Triton elementwise phases of 131072 elements as two launches and as one grid split by program id, timed as a CUDA graph replayed back to back (wall time) and by the ruler's timer (Kineto)] `INSTR=[16, 16, 32]` as a constexpr failed at the launch with `unhashable type: 'list'` while `triton.compile` of the same kernel succeeded, and a tuple launched; scales 0.5, 1e-6, 3.0, 2^-20 with flags True and False: 1 binary; a 1 KiB view at offset 0 of a 4 KiB buffer got `tt.divisibility = 16` and `tt.pointer_range = 32`, at offset 8 only the range, a 2 GiB + 16 KiB tensor only the divisibility, 3 binaries, `is_within_2gb` called twice per launch of a two-tensor kernel, cache hits included; an RMSNorm copy with `epsilon` hard-coded to 1e-5 passed every check at its sizes, and called with `epsilon` 1e-3 on 64 × 6144 inputs scaled by 0.01 had a maximum relative error of 2.235, the original kernel 0; a copy of an fp8 GEMM (N 3072, m = 16) storing 8 of its 16 rows: wrong values at the first capture with 24576 = 8 × 3072 non-finite mismatches, the original none (one run); the poison filled uint8, int32 and fp4 outputs with 0xFF bytes, fp32 and bf16 with NaN; a `run` keeping its first output in a module-level dict passed a source scan and gave wrong values at the first capture, the fresh captures, the repeat and the check after the timing; a math error: wrong values at the captures and after the timing; a changed reduction order: the same in one run, only a slower time in the other; state kept across calls: wrong values after the timing only; no difference between repeated runs in any; the two phases as one grid 6.33 / 4.30, 5.66 / 4.38, 5.66 / 4.33, 9.191 / 4.443 µs (replayed / the ruler's timer) against two launches 7.42 / 8.49, 7.39 / 8.57, 7.43 / 8.50, 8.471 / 8.610 µs, replay ratio 0.854, 0.766, 0.762, 1.085, outputs equal in every run (copies of a plain-Triton RMSNorm at hidden 6144 and of an fp8 GEMM, probe kernels)
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, 1 GiB read flush before each launch, 3 alternated rounds of 9 launches] every program's XCC id (`s_getreg`) equal to its id mod 8 on the default stream, in 4096-program launches and in 10 grids (1-D and multi-axis), 0 mismatches; 4 MiB L2 per XCD reported, a re-read per byte 2.22–2.23× slower at 8 than at 2 MiB per XCD; consecutive ids 21.3–21.6 µs (64 KB chunks) and 154.4–160.5 µs (512 KB), ids congruent mod 8 11.7–12.1 and 74.1–76.8 µs; ratio per round 1.76–1.82 and 2.07–2.17, round medians per run 1.78–1.80 and 2.08–2.12 (21.3–21.5 → 11.8–12.0, 156.3–159.0 → 74.4–74.6); one reader per chunk 0.98–1.01; the XCD remap of a bf16 GEMM at N 2624 × K 6144 a bijection for each grid of 1 to 699 programs; n = 7168 GEMM at m = 64 without its program-id permutation, the ruler (Kineto), 4 + 4 rounds, N=1: 6.262 → 6.262 µs, speedup ratio 1.001 (2048 programs × 4 warps, 8 readers per chunk; the two GEMMs named)
- E13 [2026-11, gfx950 (MI355X), HIP 7.15, N=2, one process, `HW_REG_XCC_ID` read back by every workgroup] default stream: XCC id = id % 8 for 1-D grids of 255–8192 workgroups and a 37 × 11 grid; on streams created in the process: (id + 7) % 8 with one created stream, 6 and 7 with two, 5, 6 and 7 with three, 5 on all four with four; a graph replayed on a stream took that stream's offset (one capture stream tested) (test kernel)
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run of the ruler, speedup against the op's baseline] DeepSeek-V2 MXFP4 MoE: lowest 1.030 at DS256, 128 tokens, highest 2.186 at DS256, 2 tokens, in two runs of the ruler (model dim 6144, 256 routed experts, aiter's 16 × 16 shuffled weights)
- S1 triton-lang/triton@c01b677:python/triton/compiler/code_generator.py:516 a block stops at its own `return`; a constexpr `if` traces only its taken block (:995-996), and a `return` inside it moves tracing into a dead block, so the statements after the `if` are traced (:551-554)
