---
title: "DeepSeek-V2 MoE layer in Gluon, fp8 experts with 128 × 128 block scales and a shared expert, model dim 7168, 256 routed experts in 8 groups, top-8 within the 4 best groups, intermediate dim 256 — sixteen kernels by token count from 1 to 16384, three to ten launches a call; at 8193–15360 tokens an atomic-free counting sort, a paired gate-up and a down GEMM that keeps a route block in registers over 14 weight tiles; the dims are literals behind an assert"
kind: case
ops: [moe, fused_moe, grouped_gemm]
dtypes: [fp8, bf16, fp32]
regimes: ["tokens 1-16", "tokens 32-256", "tokens 1024-16384"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: "measured N=2 for the kernels of § Result, one run on each of two GPUs; the speedups stored with the kernels are one run each; the rest is read from the kernels' source"
measured:
  - {metric: "baseline time / kernel time per size, the baseline what SGLang runs for the layer on aiter; 8 paired rounds on the graph timer with the cache flushed; one run on each of two GPUs, the first GPU's values", value: "the Gluon kernel for 8193–15360 tokens: 1.2915–1.3599; a FlyDSL kernel built for intermediate dim 512 with that dim set to 256: 0.7932–0.8939 (§ Result)", gpu: MI355X, workload: "model dim 7168, 256 routed experts and the shared one, intermediate dim 256", date: "2026-12"}
  - {metric: "baseline time / kernel time per size, as in the entry above", value: "the FlyDSL kernel built for this shape: 1.384–1.4892; the Gluon kernel for intermediate dim 256 stopped at its shape assert before any launch", gpu: MI355X, workload: "model dim 7168, 256 routed experts and the shared one, intermediate dim 512, a shape with no delivered kernel", date: "2026-12"}
  - {metric: "speedup over what SGLang runs for the layer on aiter, as stored with each kernel, one run per kernel", value: "1.116–5.518 over the 27 sizes (§ Result)", gpu: MI355X, workload: "model dim 7168, 256 routed experts and the shared one, intermediate dim 256, the 27 token counts of the 16 kernels", date: "2026-12"}
---

# DeepSeek-V2 MoE layer in Gluon with fp8 experts (model dim 7168, 256 routed experts in 8 groups, a shared expert)

Sixteen Gluon kernels for SGLang's `DeepseekV2MoE` layer on one rank with fp8 experts, each written for one token
count or a few, 1 to 16384 tokens ("DeepSeek-R1 FP8 MoE, TP8"). Terms as in [triton/moe](../triton/moe.md): a route
is a (token, expert) pair, its slot 0–7 in the token's top-8 (the shared expert's is 8), a job a run of routes of
one expert that one program takes. Neighbours: MXFP4 at model dim 6144
[cases/mxfp4_moe_gluon_dim6144](mxfp4_moe_gluon_dim6144.md); MiniMax-M2 fp8, dims from the call
[cases/fp8_moe_gluon_dim3072](fp8_moe_gluon_dim3072.md); fp8 at model dim 6144, one expert group
[cases/fp8_moe_gluon_dim6144](fp8_moe_gluon_dim6144.md).

| File under `sources/fp8_moe_gluon_dim7168/` | Kernel | Lines | Read |
|---|---|---|---|
| `kernel_1.py` | Gluon, 8193, 9216, 10240, 11264, 13312, 14336 and 15360 tokens | 958 | in full; measured (§ Result) |
| `kernel_2.py` | Gluon, 1 token | 1437 | in full |
| `kernel_3.py` | Gluon, 256 tokens | 877 | in full |

The FlyDSL kernel timed at intermediate dim 512 (§ Result; 1649 lines) was not delivered and is not carried. Of the
other thirteen Gluon kernels only the host entry was read.

## Applies when

- **Op.** Router logits rounded to bf16, sigmoid scores, plus the correction bias to rank the 256 routed experts.
  8 groups of 32; a group's score is the sum of its two best biased scores; a token's routes are its 8 best biased
  scores within its 4 best groups, the lower index first among equals, weighed by the unbiased scores renormalized
  over the 8 × `routed_scaling_factor` 2.5. The shared expert (slot 256) is a ninth route at weight 1. Each expert:
  down(silu(gate(x)) · up(x)), each linear's input quantized per 1 × 128 group to fp8 at amax / 448.
- **Operands.** Hidden states bf16 (tokens × 7168); router weight bf16 (256 × 7168); bias bf16 (256); gate-up e4m3
  (257 × 512 × 7168), fp32 scale per 128 × 128 block (257 × 4 × 56); down e4m3 (257 × 7168 × 256), scales
  (257 × 56 × 2); weights in aiter's 16 × 16 shuffled layout; `out` bf16.
- **Baseline.** SGLang's `DeepseekV2MoE.forward_normal` on aiter: tuned router GEMM with bf16 logits,
  `biased_grouped_topk`, the shared-expert append, `fused_moe` at `per_128x128` over 257 slots, 9 routes a token.
- **Accuracy.** `bounded`: SQNR floor of 30 dB ([triton/numerics](../triton/numerics.md) §1); every stored size
  reads passed. 27 token counts; another count has no kernel.

## Counter-signals

- **2048, 1024 and 64 tokens are the lowest stored (1.116, 1.159, 1.177)** *(field, E4)*, one run each; 16 and 32
  tokens store 1.238 and 1.203. Only `kernel_1.py` was timed again: 1.2915–1.3599 where it stores 1.273–1.372
  *(field, E1, E4)*. Not timed: the fifteen other kernels on this ruler, any change to the per-count picks.
- **Intermediate dim 512 (or another model dim): port, do not unassert.** Every host entry asserts model dim 7168,
  all but the 64-token one intermediate dim 256; `kernel_1.py` raised `w2.shape == (257, 7168, 256)` before any
  launch at 512, on both GPUs *(field, E3)*. Behind the assert the dims are literals (Porting, below), so removing it
  alone leaves offsets and strides for 256 (not run). `kernel_2.py` and `kernel_3.py` take both dims as constexprs but still
  hold the two 128-K groups of 256 as a pair.
- **At 512 the timed kernel is FlyDSL, and its result does not carry to 256.** It read 1.384–1.4892 at 512
  *(field, E2)* but 0.7932–0.8939 with its dim set to 256, where the Gluon kernel read 1.2915–1.3599 *(field, E1)*.
  Its time grew 1.318–1.381 times between the shapes, the baseline's 2.119–2.484 times (computed from § Result; the
  two shapes ran on different GPUs): the ratio at 512 goes with a baseline that costs more than twice as much. No
  Gluon kernel was timed at 512.
- **The routing is written in.** `run`, identical in all sixteen, receives `topk`, `num_expert_group`,
  `topk_group`, `renormalize`, `scoring_func`, `routed_scaling_factor` and passes none on; 8 groups of 32, 4
  groups, 8 routes, the sigmoid and 2.5 are literals (§ Code 2). One group needs that launch rewritten
  ([triton/moe](../triton/moe.md) §12).
- **Untaken branches.** `kernel_1.py`'s entry accepts 8192 to 32768 tokens and `_PrefillTuning` branches at 16384,
  24576 and 28672; only the seven delivered counts were timed ([triton/tuning](../triton/tuning.md) §14).
- **Row order from atomics at 16 to 256 tokens**: an `atomic_or` of token bits at 16, an add ticket on the
  expert's counter from 32; in `kernel_3.py` an expert's route order depends on arrival, values are summed in slot
  order. The sources from 1024 tokens up hold none ([triton/numerics](../triton/numerics.md) §8).

## Mechanism

What each host entry launches (function names as in the source; a name shared by two files is two different
copies):

| Tokens | Launches | Launched, in order |
|---|---|---|
| 1 | 3 | `_complete_router_and_quantize` → `_select_project_m1` → `_m1_cooperative_down` (`kernel_2.py`) |
| 2 | 3 | `_complete_router_and_quantize` → `_select_and_project` → `_m2_cooperative_down` |
| 4 | 3 | `_complete_router_and_quantize` → `_select_and_gate_m4` → `_cooperative_down_m4` |
| 8 | 3 | `_prepare` → `_w13_m8` → `_w2_owned_split` |
| 16 | 4 | `_prepare` → `_route_grouped` → `_grouped_w13` → `_w2_m16_owned` |
| 32 | 5 | `_prepare` → `_select_routes` → `_gate` → `_down_fused` → `_sum_contributions` |
| 64 | 5 | `_prepare` → `_select_routes` → `_gate` → `_down_m64` → `_sum_contributions` |
| 128 | 5 | `_prepare` → `_route` → `_gate_up_quantized` → `_down` → `_shared_down_sum` |
| 256 | 5 | `_prepare` → `_route` → `_gate_up_quantized_large` → `_down` → `_shared_down_sum` (`kernel_3.py`) |
| 1024, 3072 | 8, 9 | `_prepare_inputs` → `_router_gemm` → `_grouped_routes` → `_chunk_counts` (3072 only) → `_chunk_prefix` → `_scatter_and_describe` → `_w13_activate` → `_w2_pairs` (1024) or `_w2_reuse` (3072) → `_reduce_routes` |
| 2048, 8192 | 9 | `_prepare_inputs` → `_router_gemm` → `_grouped_routes` → `_chunk_counts` → `_chunk_prefix` → `_scatter_and_describe` → `_w13_activate` → `_w2_reuse` → `_reduce_routes` |
| 4096 | 9 | as at 2048, the last `_reduce_routes_rowwise` |
| 5120, 6144, 6145, 7168 | 9 | up to 6145: `_prepare_inputs_batched` → `_router_gemm` → `_grouped_routes_compact` → `_chunk_counts` → `_chunk_prefix` → `_scatter_and_describe` → `_w13_activate_compact` → `_w2_reuse_panel` → `_shared_w2_finish_panel`; at 7168 the nine of 2048 |
| 8193–15360 (7 counts) | 10 | below (`kernel_1.py`) |
| 12288, 16384 | 9 | `_router_gemm` → `_grouped_routes_quantized` → `_count_and_init_routes` → `_chunk_prefix` → `_offsets_and_blocks` → `_scatter_routes` → `_expert_w13_activated` → `_expert_w2_packed` → `_reduce_routes` |

**`kernel_1.py` (8193–15360 tokens)**, ten launches:

- **Router** (`_router_gemm`): bf16 `mfma` [32, 32, 16] on 64 tokens × 64 experts, 56 K steps of 128 loaded one step
  ahead; up to 11264 tokens ordered so 128 consecutive programs read the same 64 router rows.
- **Selection and input quantization** (`_route_and_quantize`, one wave per token; § Code 2), the fp8 row stored
  group-major below 16384 tokens, the order the gate-up's K loop reads.
- **Counting sort, no atomic** (four launches): per-chunk `gl.histogram` of expert ids; per-expert exclusive
  `gl.associative_scan` over chunks; segments padded to 128 rows and the gate-up's job list; `_scatter_routes` ranks
  a route among its expert's routes in the chunk by wave ballots (§ Code 3). Row order = route order, the same every
  run ([triton/moe](../triton/moe.md) §6, [triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6.1, §6.3).
- **Paired gate-up** (`_expert_w13_paired`; § Code 4): two 64-row blocks of one expert × one 128-column tile; the
  weight tile is loaded once per K group straight in the operand layout and used against both blocks. Unit-scale
  `mfma_scaled` [16, 16, 128] with the pre-multiplied fp32 scales applied by `gl.fma`
  ([triton/gluon/mfma](../triton/gluon/mfma.md) §2.1). The grid is sized for the worst case; programs past the
  device-written job count exit.
- **SwiGLU and fp8 quantization** (`_quantize_activated`), a launch of its own because a gate-up program holds gate
  or up columns of a row, not both.
- **Down** (`_expert_w2`; § Code 5): one 128-row block × 14 consecutive 64-column tiles; the block's two K groups
  stay in registers for the 14 tiles while weight tiles stream through a two-slot LDS ring of async copies
  ([triton/moe](../triton/moe.md) §9, [triton/gluon/memory](../triton/gluon/memory.md) §11, §13). Each result × the
  route weight, rounded to bf16, stored as the route's contribution (`.cs` above 12288 tokens).
- **The sum.** Below 14336 tokens the last launch runs the shared expert's down and adds the 8 routed contributions
  in slot order, rounded to bf16 after each add ([triton/moe](../triton/moe.md) §10); at 14336 and 15360 the shared
  expert is a ninth sorted route and `_reduce_routes` adds 9.

**`kernel_2.py` (1 token)**, 263, 289 and 224 programs: one `gl.dot_fma` program per expert logit; selection and
gate-up in one launch, each of 288 programs finding its route's expert itself ([triton/moe](../triton/moe.md)
§4.1), the 16 rows of the `mfma_scaled` A operand used as 16 K groups of the token; an eight-wave down that lays the
8 experts' weight tiles side by side as one 256-column operand and keeps each route's own columns.

**`kernel_3.py` (256 tokens)**: a split-K router (14 splits of 512) beside the input quantization; a route launch
(sorting network, 8 rounds of wave maximum, relaxed `gl.atomic_add` tickets, a job at every 32nd place); a gate-up
of 32 rows × 128 gate and up columns with SwiGLU and fp8 quantization in the same launch, weights `.ca` above 20
routes and `.cg` otherwise; a down of 256 columns (`.ca` above 10 routes); the shared down plus the sum.

**The FlyDSL kernel for intermediate dim 512** (not carried; not read from a mapped source), nine launches: a bf16
router, a grouped top-k with an `atomic_add` per chosen expert, a scan giving each expert whole 256-row tiles, a
ticketed scatter, input quantization, gate-up, SwiGLU, down, an fp32 combine of 9 rows. Both GEMMs are a variant of
the eight-wave 256 × 256 × 128 fp8 block-scale GEMM of [cases/a8w8_n3072_k5120_m1_16384](a8w8_n3072_k5120_m1_16384.md).

**Porting `kernel_1.py` to intermediate dim 512 or another model dim** (read from the source; not made, not timed).
From the call it takes only the token count, as constexprs, so a token count builds its own binaries. Everything
else is a literal:

| Literal | In | Stands for | To re-derive |
|---|---|---|---|
| `7168`, `56`, `112 // REUSE_N`, the reduces' grid `14` | every launch but the four of the sort and `_quantize_activated` | the model dim; its 128-blocks (the K groups of the router, of the input quantization and of the gate-up, and the scale columns); its 64-column tiles in the down; its 512-column blocks in the two reduces | another model dim: all of them; `REUSE_N` (14) has to divide the tile count; the gate-up's scale table is 64 wide (`sg < 56`), room for a model dim up to 8192 |
| `512`, `4` (`_w13_tile_ids(4, …)`, `expert * 4 * 56`, the grid `w13_capacity * 4`), `+ 256` | the paired gate-up, `_quantize_activated`, the fp32 buffer between them | the gate-up rows, 2 × 256; their 128-column tiles; the offset of the up half | 1024, 8 and `+ 512` at intermediate dim 512 |
| `256`, `2` (`static_range(2)`, `rows * 2`, a scale buffer 2 wide), the second group at `+ 128` | `_quantize_activated`, the down, the shared expert's down | the intermediate dim and its two 128 groups: the quant groups of a row and the K groups of the down, held as two named operands (`av0`, `av1`; `s0`, `s1`) | 512 and four groups: every pair becomes four |
| `4096`, `[2, 4, 4096]`, `_logical_weight_view(b_smem, 256, BN)` | the down, the shared expert's down | the bytes of a 16-column slab of the down weight, 16 × the intermediate dim; the ring's two slots of one 64-column tile | 8192 and a view of 512: the ring grows from 32 to 64 KiB and the block's A tiles from 32 to 64 KiB (estimated from the declared shapes) |
| `expert * 112`, `256 * 112`, `pid_n // 2 * 2 + group` | the down, the shared expert's down | the down scales of one expert, 56 model blocks × 2 intermediate blocks: the same number as the 112 column tiles of the first row | 224 at intermediate dim 512 while the tile count stays 112, so the two meanings of 112 have to be told apart; the index's `* 2` becomes `* 4` |
| `257`, `256`, 512 histogram bins, 9 id bits, `9` | the sort, the selection, the reduces | the expert slots, 256 routed and the shared one with id 256; 8 routes and the shared one a token | unchanged by either port |
| `_PrefillTuning` | the host entry | the picks by token count, made at intermediate dim 256 | race again |

The router, selection and input quantization, the sort and `_reduce_routes` hold no intermediate-dim constant; for
another model dim only the sort and `_quantize_activated` are free of it. 256 is the intermediate dim and also the
routed experts; 512 is the gate-up rows and also the histogram bins and the reduces' block: no port by search.

## Code

Port from `sources/fp8_moe_gluon_dim7168/kernel_1.py`; the entries are the pieces a port touches.

### 1. The shape asserts and the picks by token count

`_PrefillTuning.__init__` (line 768) and the host entry's asserts (line 804). Not this: the file called at
intermediate dim 512 *(field, E3)*. Per-size configuration: [triton/tuning](../triton/tuning.md) §14.

```python
    def __init__(self, m: int):
        self.paired_w13 = m < 16384
        self.w13_step = 2 if self.paired_w13 else 1
        self.compact_w2 = m >= 28672
        self.router_block_m = 64 if m < 24576 else 128
```

```python
    assert w2.shape == (257, 7168, 256)
```

### 2. Grouped route selection, every routing constant a literal

`_route_and_quantize` (line 167), one program per token; a tie goes to the lower index through `gl.min` over the
indices that hold the maximum. Not this under other routing attributes: it routes as below whatever `run` was passed.

```python
    for _ in gl.static_range(4):
        selected = gl.min(gl.where(group_scores == gl.max(group_scores, 0), groups, 8), 0)
        allowed |= groups == selected
        group_scores = gl.where(groups == selected, -float("inf"), group_scores)
```

### 3. A route's rank among the routes of its expert, from wave ballots

`_wave_ballot` (line 292) and `_scatter_routes` (line 300), one wave per 256-route chunk, 64 routes a panel. For
each of the 9 bits of an expert id a ballot masks the panel's routes with the bit set; ANDing that mask or its
complement over the bits leaves the routes with the same expert; `v_bcnt_u32_b32` counts them and `v_mbcnt` those in
lower lanes. Explained in [triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6.1, §6.3 and
[triton/moe](../triton/moe.md) §6.

```python
@gluon.jit
def _wave_ballot(predicate):
    return gl.inline_asm_elementwise(
        "v_cmp_ne_u32 $0, 0, $1", constraints="=s,v", args=[predicate.to(gl.int32)],
        dtype=gl.uint64, is_pure=True, pack=1,
    )
```

### 4. The paired gate-up: one weight tile against two row blocks

`_w13_weight_offsets` (line 64) and the K loop of `_expert_w13_paired` (line 369, loop at 417): `7168 * 16` is a
16-row slab of the gate-up weight, `256` a 16 × 16 tile, `2048` a 128-K group in a slab. Explained in
[triton/gluon/mfma](../triton/gluon/mfma.md) §2.1 and [triton/moe](../triton/moe.md) §7.

```python
            a0 = a_smem0.load(a_dot)
            b = gl.convert_layout(weight_values, b_dot, assert_trivial=True)
            scales0 = scale_groups0.index(group).load(gl.SliceLayout(1, mma))
            scales1 = scale_groups1.index(group).load(gl.SliceLayout(1, mma))
            product0 = _fp8_group_dot(a0, b, BM, BN, mma)
            accumulator0 = gl.fma(product0, scales0[:, None], accumulator0)
            a1 = a_smem1.load(a_dot)
            product1 = _fp8_group_dot(a1, b, BM, BN, mma)
            accumulator1 = gl.fma(product1, scales1[:, None], accumulator1)
```

### 5. The down GEMM: a route block in registers, the weight tiles through a two-slot ring

`_expert_w2` (line 524; the ring from line 611, the tile loop from 618) and `_logical_weight_view` (line 32), which
reads a slot as [K, N]. This is where intermediate dim 256 is written in most often: `256`, `+ 128`, `4096`, the two
groups. Explained in [triton/moe](../triton/moe.md) §9 and [triton/gluon/memory](../triton/gluon/memory.md) §11, §13.

```python
            b_smem = b_buffers.index(tile % 2)
            b_view = _logical_weight_view(b_smem, 256, BN)
            accumulator = gl.zeros((BM, BN), gl.float32, mma)
            for group in gl.static_range(2):
                a = (a0, a1)[group]
                scales_m = (s0, s1)[group]
```

## Result

Stored with the sixteen kernels *(field, E4)*: 5.518, 4.027, 2.58, 1.754 at 1, 2, 4, 8 tokens; 1.177–1.4 at 16–256;
1.116–1.425 from 1024 to 16384.

Timed for this page *(field, E1, E2)*: baseline time / kernel time over 8 paired rounds of the graph timer, cache
flushed, all kernels and the baseline in one process on the same tensors, one run on each of two GPUs (the first
GPU's values; the second's within 4.07% at 256 and 2.11% at 512). At 8193–15360 tokens:

| Intermediate dim | Baseline, µs | Kernel | Kernel, µs | Baseline / kernel |
|---|---|---|---|---|
| 256 | 1302.582–2301.833 | Gluon `kernel_1.py` | 1004.799–1772.786 | 1.2915–1.3599 |
| 256 | | FlyDSL kernel for 512, dim set to 256 | 1642.141–2663.795 | 0.7932–0.8939 |
| 256 | | second FlyDSL kernel, likewise | 2241.427–3433.537 | 0.5808–0.6716 |
| 512 | 3235.596–5119.988 | FlyDSL kernel built for 512 | 2164.351–3544.348 | 1.384–1.4892 |
| 512 | | second FlyDSL kernel | 2396.825–3656.726 | 1.3001–1.3955 |
| 512 | | Gluon `kernel_1.py` | did not run (assert) | |

`out` against the baseline's: the Gluon kernel SNR 44.575–48.357 dB, the FlyDSL kernels 33.964–34.182 dB at 256 and
34.06–34.131 dB at 512.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), FlyDSL 0.5.0, aiter 0.1.30, N=2, baseline time / kernel time over 8 paired rounds of the library's graph timer after one discarded, the cache flushed before each call, every kernel and the baseline in one process on the same tensors, times the medians of the rounds; each kernel's `out` compared with the baseline's in a process of its own; one run on each of two GPUs, the first GPU's values given] model dim 7168, 256 routed experts and the shared one, intermediate dim 256, `routed_scaling_factor` 2.5, tokens 8193 / 9216 / 10240 / 11264 / 13312 / 14336 / 15360, µs: baseline 1302.582 / 1458.383 / 1637.254 / 1733.031 / 2029.588 / 2199.604 / 2301.833; the Gluon kernel for these sizes 1004.799 / 1128.718 / 1208.043 / 1308.274 / 1548.875 / 1662.548 / 1772.786, ratio 1.2962 / 1.2915 / 1.3599 / 1.3285 / 1.3228 / 1.3247 / 1.2961 (second GPU 1.2876 / 1.2828 / 1.3828 / 1.2792 / 1.3257 / 1.3162 / 1.3048; the same source launched through the library's own loader 1.2989 / 1.2917 / 1.3616 / 1.3342 / 1.3269 / 1.3263 / 1.2893); the FlyDSL kernel built for intermediate dim 512 with that dim set to 256, 1642.141 / 1770.953 / 1934.547 / 2107.517 / 2338.325 / 2461.993 / 2663.795, ratio 0.7932 / 0.8175 / 0.849 / 0.8223 / 0.8704 / 0.8939 / 0.865 (second GPU 0.7971 / 0.8122 / 0.8747 / 0.7927 / 0.8774 / 0.9003 / 0.8797); a second FlyDSL kernel likewise, 2241.427 / 2482.27 / 2695.941 / 2836.185 / 3123.51 / 3291.346 / 3433.537, ratio 0.5808 / 0.5838 / 0.6093 / 0.6071 / 0.6492 / 0.6716 / 0.6696 (second GPU 0.5729 / 0.5795 / 0.6291 / 0.5862 / 0.6584 / 0.6812 / 0.6821); every ratio of the second GPU within 4.07% of the first's; `out` against the baseline's on both GPUs: the Gluon kernel within 0.161, SNR 44.575–48.357 dB, the FlyDSL kernels within 0.162, SNR 33.964–34.182 dB, non-finite values matching (DeepSeek-V2 fp8 MoE, model dim 7168)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.5.0, aiter 0.1.30, N=2, the ruler of E1] model dim 7168, 256 routed experts and the shared one, intermediate dim 512, `routed_scaling_factor` 2.5, tokens 8193 / 9216 / 10240 / 11264 / 13312 / 14336 / 15360, µs: baseline 3235.596 / 3556.058 / 3695.399 / 3894.531 / 4529.581 / 4661.126 / 5119.988; the FlyDSL kernel built for this shape 2164.351 / 2444.868 / 2610.427 / 2820.939 / 3150.814 / 3314.547 / 3544.348, ratio 1.4892 / 1.4531 / 1.4311 / 1.384 / 1.4342 / 1.4018 / 1.4371 (second GPU 1.475 / 1.4389 / 1.4134 / 1.3834 / 1.4171 / 1.376 / 1.4075); a second FlyDSL kernel built for this shape 2396.825 / 2713.579 / 2843.987 / 3001.585 / 3336.368 / 3461.725 / 3656.726, ratio 1.3495 / 1.3112 / 1.3115 / 1.3001 / 1.3562 / 1.3429 / 1.3955 (second GPU 1.3407 / 1.3029 / 1.2997 / 1.3004 / 1.3532 / 1.3237 / 1.3661); every ratio of the second GPU within 2.11% of the first's; `out` against the baseline's on both GPUs within 0.023, SNR 34.06–34.131 dB, non-finite values matching (DeepSeek-V2 fp8 MoE, model dim 7168, a shape with no delivered kernel)
- E3 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=2, the Gluon kernel written for 8193–15360 tokens at intermediate dim 256, its source unchanged, called in a process of its own on the operands of E2, starting with 8193 tokens, on each of two GPUs] at intermediate dim 512 the call raised an `AssertionError` at `assert w2.shape == (257, 7168, 256)` in the host function `deepseek_router_moe`, called from `run`, and the process exited with status 1; no size finished and the kernel was left out of the timing, the same on both GPUs (DeepSeek-V2 fp8 MoE, model dim 7168)
- E4 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the sixteen kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): 1: 5.518 (17.4); 2: 4.027 (24.4); 4: 2.58 (38.8); 8: 1.754 (61.2); 16: 1.238 (107.0); 32: 1.203 (150.0); 64: 1.177 (194.0); 128: 1.253 (228.0); 256: 1.4 (255.0); 1024: 1.159 (348.0); 2048: 1.116 (450.0); 3072: 1.259 (544.0); 4096: 1.271 (595.0); 5120: 1.319 (713.0); 6144: 1.319 (779.0); 6145: 1.303 (786.0); 7168: 1.314 (911.0); 8192: 1.314 (994.0); 8193: 1.273 (1020.0); 9216: 1.3 (1130.0); 10240: 1.372 (1200.0); 11264: 1.346 (1300.0); 12288: 1.425 (1370.0); 13312: 1.326 (1510.0); 14336: 1.297 (1650.0); 15360: 1.288 (1760.0); 16384: 1.408 (1770.0); the accuracy check stored with every size reads passed (DeepSeek-V2 fp8 MoE, model dim 7168, intermediate dim 256)
