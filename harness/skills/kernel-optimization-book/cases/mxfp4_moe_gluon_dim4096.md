---
title: "Qwen2-MoE block in Gluon, MXFP4 experts and a bf16 shared expert apart, model dim 4096, 512 routed experts, top-10, intermediate dim 256 — 23 kernels for 1 to 16384 tokens, 3 to 9 launches, the shared expert's GEMMs inside the routed launches; and the router + experts with an MXFP4 shared expert as an eleventh route at 4–40 tokens"
kind: case
ops: [moe, fused_moe, grouped_gemm, gemm, topk]
dtypes: [mxfp4, bf16, fp32]
regimes: ["tokens 1-16", "tokens 32-256", "tokens 1024-16384"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over what SGLang runs for the block on aiter with the shared expert apart, on one stream, as stored with each kernel, one run per kernel", value: "1.181–2.906 at the 32 token counts from 1 to 16384", gpu: MI355X, workload: "model dim 4096, 512 routed MXFP4 experts, top-10, intermediate dim 256, bf16 shared expert of intermediate dim 256", date: "2026-12"}
  - {metric: "speedup over what SGLang runs for the router and experts on aiter, the MXFP4 shared expert fused in, as stored with each kernel, one run per kernel", value: "1.119–1.427 at the 10 token counts from 4 to 40", gpu: MI355X, workload: "model dim 4096, 513 MXFP4 expert slots, top-10 and the shared slot, intermediate dim 256", date: "2026-12"}
---

# Qwen2-MoE block in Gluon with MXFP4 experts (model dim 4096, 512 routed experts, top-10, a shared expert)

Two ops of SGLang's `Qwen2MoeSparseMoeBlock` with MXFP4 experts on one rank ("Qwen3.5-397B-A17B-MXFP4 at TP4" by the
docstrings): 23 Gluon kernels for the whole block with the shared expert apart in bf16 (1–16384 tokens), and the
router + experts with the shared expert as MXFP4 slot 512 (a Gluon kernel at 4 and 8 tokens, a FlyDSL one at 12–40).
Terms (route, slot, job) and techniques: [triton/moe](../triton/moe.md). Neighbours:
[mxfp4_moe_gluon_dim6144](mxfp4_moe_gluon_dim6144.md) (sigmoid + bias ranking, shared expert as a ninth MXFP4 route),
[mxfp4_moe_gluon_dim3072](mxfp4_moe_gluon_dim3072.md) (no shared expert), the fp8 form of this block
[moe_router_experts_gluon_dim4096](moe_router_experts_gluon_dim4096.md).

| File under `sources/mxfp4_moe_gluon_dim4096/` | Kernel |
|---|---|
| `kernel_1.py` | Gluon, whole block, 1 token: three launches, router keys stored once and the top-10 replayed in each gate-up program, a 1-row MXFP4 tile, slot-ordered down; rows for 2, 4, 8 tokens too |
| `kernel_2.py` | Gluon, whole block, 256 tokens: five launches, relaxed-atomic tickets and a job per 32 routes, bodies of 4 to 64 rows picked at run time, the shared expert's GEMMs inside the routed launches |
| `kernel_3.py` | Gluon, whole block, 4096 tokens: five launches, a job per 128 routes with head jobs implicit, a down weight tile reused over 32-row fragments, shared tiles interleaved; policies for 1024–8192 |
| `kernel_4.py` | Gluon, whole block, 9216, 12288, 13312 tokens: seven launches, router and shared gate-up from one LDS ring, shard-local tickets, every gate-up operand by async copy |
| `kernel_5.py` | Gluon, router + experts with the MXFP4 shared expert as an eleventh route (slot 512), 4 and 8 tokens: `kernel_1.py`'s three launches, router sums in fp64 |

Of the other twenty kernels only the host entry was read.

## Applies when

- **Op, shared expert apart.** bf16-rounded router logits pick 10 of 512 experts by descending logit (lower id first
  among equals), weighed by their softmax; each routed expert computes down(silu(gate(x)) · up(x)) on MXFP4 weights;
  the shared expert the same on bf16 weights, weighed by sigmoid(hidden · `shared_gate_weight`).
- **Op, shared expert fused.** The same routing; the shared expert is MXFP4 slot 512, an eleventh route weighed by that
  sigmoid; both linears take MXFP4 input per 1 × 32.
- **Operands.** Hidden bf16 (tokens × 4096); router weight bf16 (512 × 4096); gate-up e2m1 (512 × 512 × 4096, gate rows
  then up; 513 slots in the second op), scales e8m0 per 1 × 32; down e2m1 (512 × 4096 × 256); weights in aiter's
  16 × 16 shuffle, scales in its shuffled order ([triton/gluon/mfma](../triton/gluon/mfma.md) §7); first op's shared
  gate-up (512 × 4096) and down (4096 × 256) bf16.
- **Baselines** (SGLang on aiter, one stream). First op: the shared expert's two bf16 GEMMs with `SiluAndMul`, the
  gate, `fused_topk`, the experts (SGLang's gfx950 small-M MoE kernel with bf16 activations where it accepts the
  call, else aiter's `fused_moe` at `per_1x32`) and the fused sigmoid-gate add. Second op: `_forward_router_experts`:
  SGLang's gfx950 small-M router where it accepts the call, else the gate, `fused_topk` and the shared-expert append
  with its fused gate, then the same experts step.
- **Sizes.** 32 token counts for the first op, 10 for the second (§ Mechanism); another count has no kernel.
- **Accuracy.** `bounded`: SQNR floor 11 dB (first op; reference leaves the expert inputs unquantized) and 10 dB
  (second; reference quantizes both inputs to MXFP4); the check stored with each of the 42 sizes reads passed
  ([triton/numerics](../triton/numerics.md) §1, §3).

## Counter-signals

- **128, 72, 120 tokens (first op: 1.181, 1.223, 1.224) and 16 tokens (second op, FlyDSL: 1.119) are the weakest**
  *(field, E1, E2)*. All eleven counts from 32 to 256 read 1.181–1.404, all but 32 tokens below every count outside the band (the lowest of those 1.403, at 7168), as in the neighbouring
  families ([triton/moe](../triton/moe.md) §11); the cause is not measured. Start there; no size is under 1.05.
- **The first op's baseline is a sum of kernel times on one stream.** SGLang overlaps the shared expert on a second
  stream under graph capture; the gain against that wall time was not measured.
- **The shape is written in.** Every host entry asserts model dim 4096 and top-10; 512 experts, 10 routes,
  intermediate dim 256 and their byte strides (`expert * 1048576`, `524288`, `65536`, `32768`) are device-code
  literals and no weight shape is asserted: other weights would be read at those strides without an error (not run).
- **Sources hold rows for several counts, delivered for one.** `kernel_1.py` has rows for 1, 2, 4, 8 tokens and the
  rows disagree between files (the 8-token `cta_stride` is 385, 63 or 191); `kernel_3.py` has policies for 1024–8192;
  `kernel_4.py` accepts 1025–16384 with an untaken eight-launch path for counts not multiples of 1024. Only the branch
  a delivered size selects was built and checked ([triton/moe](../triton/moe.md) §12).
- **Row order from atomics.** `kernel_2.py`–`kernel_4.py` place routes with relaxed `gl.atomic_add` tickets (§ Code 3,
  5); every contribution is added in slot order, so only the row order varies. `kernel_5.py` has no atomics
  ([triton/numerics](../triton/numerics.md) §8).
- **The rounding points are the kernels' own.** They quantize both expert inputs to MXFP4 per 32, round each route's
  weighted contribution to bf16 (`kernel_1.py`: each K-128 half, § Code 2), round the routed sum, then add the gated
  shared rows; `kernel_1.py` and `kernel_5.py` quantize silu(gate) · up without a bf16 rounding first. How little room
  the 11 dB floor leaves: § Unverified records.
- **Two selections that must agree.** In `kernel_1.py` and `kernel_5.py` one program publishes the routes and every
  gate-up program recomputes them (§ Code 1); change both copies together ([triton/moe](../triton/moe.md) §5.3).
- **Scratch that shares storage.** `kernel_2.py` (and `kernel_4.py` at 10240 and 14336) keeps partials in the first
  bytes of the contribution buffer, which the down launch overwrites after their last reader.
- **Not timed:** a stage alone, the FlyDSL kernel against a Gluon design at its sizes, a port to another shape.

## Mechanism

The whole block, shared expert apart: 23 kernels, speedup and time stored with each *(field, E1)*, and what the host
entry launches:

| Tokens | Stored speedup | Stored time, µs | Launches | Launched, in order |
|---|---|---|---|---|
| 1 | 2.906 | 14.1 | 3 | `_prepare` → `_project` → `_finish` (`kernel_1.py`) |
| 2; 4 | 2.871; 2.249 | 14.9; 20.8 | 3 | the same three names, a file each |
| 8 | 1.891 | 31.5 | 3 | `_prepare` → `_project` → `_finish_batched` |
| 16 | 1.474 | 54.2 | 3 | `_m16_prepare` → `_m16_up` → `_m16_finish` |
| 32, 64 | 1.404, 1.24 | 80.0, 117.0 | 5 | `_prepare` → `_grouped_select` → `_grouped_up` → `_grouped_down` → `_grouped_finish` |
| 56, 128 | 1.236, 1.181 | 115.0, 148.0 | 5 | `_projections_prepare` → `_topk_shared` → `_routed_projection` (gate-up) → `_routed_projection` (down) → `_finish` |
| 72, 120, 136, 144, 192 | 1.223, 1.224, 1.258, 1.269, 1.243 | 128.0, 141.0, 147.0, 147.0, 157.0 | 5 | `_prepare` → `_select_routes` or `_select_routes_packed` → `_up_with_shared` → `_down_with_shared` → `_merge_shared_routes`; the gate-up grid is 512 experts × 8 column tiles, no job list |
| 96 | 1.238 | 137.0 | 5 | `_prologue` → `_select` → `_up` → `_down` → `_merge` |
| 256 | 1.229 | 159.0 | 5 | `_projections_prepare` → `_topk_shared` → `_w13` → `_w2` → `_ordered_finish` (`kernel_2.py`) |
| 1024; 8192 | 1.42; 1.545 | 181.0; 546.0 | 5 | the five names of 4096, a file each |
| 2048 | 1.443 | 238.0 | 5 | `_front_fused` → `_router_finish` → `_up_experts` → `_down_routed` → `_down_merge` |
| 3072 | 1.416 | 301.0 | 6 | `_prepare_router` → `_select_route_rows` → `_build_jobs` → `_up_project` → `_down_project` → `_reduce_tiles` |
| 4096 | 1.55 | 333.0 | 5 | `_prepare_router` → `_select_route_rows` → `_up_project` → `_down_project` → `_reduce_tiles` (`kernel_3.py`) |
| 5120; 6144 | 1.406; 1.437 | 431.0; 469.0 | 6 | `_front_fused` → `_router_finish` → `_scatter_fused` → `_up_routed` (6144: `_up_experts`) → `_down_routed` → `_down_merge` |
| 7168 | 1.403 | 544.0 | 8 | `_prepare` → `_shared_up_async` → `_router_pipeline` → `_router_finish` → `_scatter_fused` → `_up_experts` → `_down_routed` → `_down_merge` |
| 9216, 12288, 13312 | 1.478, 1.506, 1.535 | 633.0, 766.0, 820.0 | 7 | `_prepare_inputs` → `_router_shared_project` → `_router_select` → `_build_scatter_routes` → `_routed_w13` → `_routed_w2` → `_shared_w2_merge` (`kernel_4.py`) |
| 10240; 11264; 16384 | 1.494; 1.536; 1.513 | 674.0; 709.0; 968.0 | 7 | the same seven names, a file each |
| 14336, 15360 | 1.553, 1.511 | 856.0, 925.0 | 7, 9 | the same seven names, one file; at 15360 the last two run twice, once per half of `out`'s columns |

The router + experts with the shared expert fused in *(field, E2)*:

| Tokens | Stored speedup | Stored time, µs | Launches | Launched, in order |
|---|---|---|---|---|
| 4, 8 | 1.427, 1.357 | 20.6, 31.7 | 3 | `_prepare` → `_project` → `_finish` (`kernel_5.py`) |
| 12, 16, 20, 24, 28, 32, 36, 40 | 1.285, 1.119, 1.222, 1.296, 1.308, 1.325, 1.215, 1.254 | 44.6, 58.6, 62.3, 67.5, 71.0, 75.9, 91.1, 93.2 | 4 | a FlyDSL kernel of 12 files: two Triton launches, `router_partials` (33 column tiles of 16 × 4 K splits) → `router_select` (a program per token), then `_fold_run`, two FlyDSL launches by the entry's docstring |

A name shared by two files is not one function: each kernel carries its own copy.

**Common to the five files read.** MXFP4 groups of 32: the e8m0 exponent from amax / 6 rounded up to a power of two,
codes packed by `v_cvt_scalef32_pk_fp4_f32` in inline asm (`kernel_2.py` encodes the hidden row by comparisons;
quantizer: [mxfp4_moe_gluon_dim3072](mxfp4_moe_gluon_dim3072.md) §8). Both expert GEMMs are `mfma_scaled` e2m1 × e2m1
([triton/gluon/mfma](../triton/gluon/mfma.md) §2.2). A gate-up column tile holds gate rows with their up rows, so
SwiGLU and the requantization are its epilogue ([triton/moe](../triton/moe.md) §7, §8). The shared gate is an fp32
dot on the VALU in the launch that quantizes the hidden row.

**1 token** (`kernel_1.py`; 529, 82 and 256 programs).
- `_prepare`: 256 programs compute two experts' logits each on the VALU (no `mfma`), round to bf16 and store bits and
  an integer key (§ Code 1); 256 the shared gate-up as 32 K partitions on bf16 `mfma`; 16 quantize the hidden row.
- `_project` (two waves, `iterative-ilp`, `waves_per_eu` 1): program 0 publishes the 10 routes, program 1 sums the
  shared partials; the other 80 are one route × 32 gate + 32 up rows, each recomputing its expert from the keys and
  running K 4096 as one `mfma_scaled` on a 1-row tile ([triton/moe](../triton/moe.md) §4.1). Program j takes job
  7j mod 80, the block index XORed with three bits of the expert id.
- `_finish` (one wave, `max-ilp`): 16 columns of `out` a program: the shared down on bf16 `mfma`, the 10 routes in slot
  order (§ Code 2), plus gate × shared.
- Scratch is one allocation, buffers on 4 KiB boundaries, the arena offset from a 2 MiB boundary by a per-count pick
  (`arena_alignment`, `arena_bias`).

**256 tokens** (`kernel_2.py`).
- `_projections_prepare` (grid 8 × 4 × 24; the third dim is the role): 8 router K splits, 8 shared gate-up K splits,
  8 roles that quantize the hidden row and compute the gate; eight router programs zero the counters
  ([triton/moe](../triton/moe.md) §3).
- `_topk_shared` (288): 256 sum a token's partials in split order, select on four sorted queues of 128 keys and take
  tickets (§ Code 3); 32 sum the shared partials.
- `_w13` (576 jobs × 8 column tiles; programs past the device-written job total exit): body height picked at run time
  from the expert's remaining rows (64, else 4, 16 or 32); weights with `.cg`.
- `_w2` (1216 × 16): the first 64 ids of dim 0 are the shared down, stored into `out`; the rest job × 128 columns,
  × the route's weight, bf16, stored by route. `_ordered_finish` adds the 10 contributions in slot order plus gate ×
  shared ([triton/moe](../triton/moe.md) §10).

**4096 tokens** (`kernel_3.py`).
- `_prepare_router` (1536): 512 router tiles 128 × 128 over 4 K partitions by async copies into LDS; 1024 quantize 4
  tokens each and compute gates.
- `_select_route_rows` (a wave per token): a relaxed `gl.atomic_add` on the expert's counter (16 ints apart) places the
  route; job e is the first 128 routes of expert e, a second atomic appends an overflow job per further 128.
- `_up_project` (1792): 128 shared gate-up programs; the rest job × 256 columns on `mfma_scaled` [32, 32, 64], 128 or
  64 + 32, 64, 32 rows by live rows ([triton/moe](../triton/moe.md) §7); activation rows dense in job order.
- `_down_project`: every fifth id a shared down tile until all 2048 are done (§ Code 6); routed jobs reuse the weight
  tile over up to four 32-row fragments ([triton/moe](../triton/moe.md) §9). `_reduce_tiles` adds the 10 rows in slot
  order.

**9216–13312 tokens** (`kernel_4.py`).
- `_prepare_inputs` quantizes and gates; `_router_shared_project` (grid tokens / 128 × 8, `waves_per_eu` 2) runs the
  router and the shared gate-up from one hidden tile (§ Code 4).
- `_router_select` takes shard-local tickets, `_build_scatter_routes` scatters and writes jobs of 128 padded rows
  (§ Code 5).
- `_routed_w13` (jobs × 4): all four operands by async copy into LDS, the input two K steps ahead in a 2-slot ring,
  read through `_reinterpret` views ([triton/gluon/memory](../triton/gluon/memory.md) §8). `_routed_w2` (jobs × 8):
  § Code 7, stored with `.wt`. `_shared_w2_merge`: shared down on bf16 `mfma` [32, 32, 16], slot-order sum, gate ×
  shared.

**`kernel_5.py`** is `kernel_1.py`'s design with three changes: router sums in fp64 on the VALU, rounded once with the
midpoint repair of [moe_router_experts_gluon_dim4096](moe_router_experts_gluon_dim4096.md) §1; 11 routes, slot 10
taking expert 512, added last by `_finish` weighed by the gate; logits kept in bf16 and selected on float queues with a
ballot per round ([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6.2).

**Porting** (read from the sources; no port was made or timed). Host asserts: `kernel_1.py`/`kernel_5.py` a policy row
for the count and a job stride coprime to the job count; `kernel_2.py` 128 or 256 tokens; `kernel_3.py` 1024–8192 in
steps of 1024; `kernel_4.py` 1025–16384; all dim 4096 and top-10.
- **Model dim.** 4096 is the row stride, 2048 bytes of a packed row, 128 scales, the K loops (`4096 // BK`); a gate-up
  expert is `1048576` bytes, its up half at `524288`, a 16-row slab `32768`, its scales `65536`.
- **Intermediate dim.** 256 is 128 bytes and 8 scales of an activation row, the down's K (one tile, or two K-128
  halves in `kernel_1.py`, asserted), 512 gate-up rows, and the shared expert's own literals.
- **Expert count or top-k.** 512 is 64 lanes × 8 keys, a 9-bit id in keys, tickets and job words, the head jobs and
  counters (`kernel_3.py`: overflow job `id << 16`; `kernel_4.py`: `& 511`, `<< 9`, slot `<< 24`); 10 is the route
  stride, the selection rounds and every merge's slot loop (11 in `kernel_5.py`).
- **Token count.** Through each file's table or policy functions (`_POLICIES[m]`, `_M256`/`_M128`, `kernel_3.py`'s six
  `_*_policy`, `kernel_4.py`'s host conditionals); rows a file is not delivered for are not evidence: race again
  ([triton/tuning](../triton/tuning.md) §14).

## Code

Entries 1 and 2 are from `kernel_1.py`, 3 from `kernel_2.py`, 6 from `kernel_3.py`, 4, 5 and 7 from `kernel_4.py`.

### 1. Router keys stored once, the top-10 replayed from them in every gate-up program

`kernel_1.py`: `_compact_key` line 204, `_store_router_logits` line 209, `_rank_expert` line 365. The key keeps the
upper 23 bits of the bf16 logit and puts the inverted id in the low 9 (zero in a bf16 value), so `gl.max` returns the
best logit and, among equals, the lowest id; for more than 512 experts this key does not fit
([triton/moe](../triton/moe.md) §4.1, §5.3; the fp8 block's 16-bit key:
[moe_router_experts_gluon_dim4096](moe_router_experts_gluon_dim4096.md) §2).

```python
def _compact_key(bits, ordered, expert):
    key = (ordered & -512) | (511 - expert).to(gl.int32)
    return gl.where((bits & 511) == 0, key, -2147483648)
```

### 2. The down in slot order, each K-128 half rounded to bf16 before it is added

`kernel_1.py`: `_add_down_pair` line 843, `_ordered_down` line 852 ([triton/moe](../triton/moe.md) §9, §10).

```python
    total += (acc0 * weight).to(gl.bfloat16).to(gl.float32)
    total += (acc1 * weight).to(gl.bfloat16).to(gl.float32)
```

### 3. Tickets on widened ids, and a job at every 32nd ticket

`kernel_2.py`, `_publish_routes` line 251: the 10 ids are widened to 256 distinct elements and all but the first 10
masked, so each route takes one ticket; unmasked copies would each take one ([triton/moe](../triton/moe.md) §6).

```python
    ticket = gl.atomic_add(Counts + pub_expert, 1, sem='relaxed', mask=pub_slots < TOPK)
    gl.amd.cdna4.buffer_store(row * TOPK + pub_slots, ExpertRoutes, pub_expert * M + ticket, pub_slots < TOPK)
    head = ((ticket % _JOB_ROWS) == 0) & (pub_slots < TOPK)
```

### 4. One hidden tile for two GEMMs: the router and the shared gate-up

`kernel_4.py`, `_router_shared_project` line 601, the K loop to line 677: a 2-slot LDS ring of the hidden tile feeds
the router product (from zero each 64-K step, added to `total`) and the shared one. Refill a one-slot tile only after
the barrier ([moe_router_experts_gluon_dim4096](moe_router_experts_gluon_dim4096.md) §5,
[triton/gluon/memory](../triton/gluon/memory.md) §12).

```python
        partial = cdna4.mfma(a, b, gl.zeros((BM, BN), gl.float32, ml))
        total += partial.to(gl.float32)
        shared_acc = cdna4.mfma(a, bs, shared_acc)
```

### 5. Shard-local tickets, then a scatter in which every program recomputes the global prefix

`kernel_4.py`: the ticket at line 705 on (expert, shard of 8 token ranges), stored above the 9-bit id;
`_build_scatter_routes` line 70: every program reloads the 512 × 8 counts, pads each expert to 128 rows, scans, and
adds the shards before its own; program 0 writes the starts and the jobs. One shard per program holds only at token
counts that are multiples of 1024 ([triton/moe](../triton/moe.md) §4.3, §6).

```python
    rank = gl.atomic_add(Hist + selected_ids * NC + row // gl.cdiv(M, NC), 1, slots < 10, sem='relaxed')
    gl.store(Ids + row * 10 + slots, selected_ids | (rank << 9), slots < 10)
```

### 6. Shared-expert tiles interleaved into the routed grid

`kernel_3.py`, `_down_project` line 1122: `CADENCE` 5 and `SHARED_GRID` 2048 at 4096 tokens; other ids map to a routed
tile by subtracting the shared ids before them ([triton/moe](../triton/moe.md) §3).

```python
    is_shared = (pid % CADENCE == 0) & (shared_id < SHARED_GRID)
    if is_shared:
        _shared_down_tile(SharedA, SharedW, SharedOut, M,
                         shared_id // 32, shared_id % 32)
    else:
        tile = pid - gl.minimum(gl.cdiv(pid + 1, CADENCE), SHARED_GRID)
```

### 7. The down: activation rows kept, weight tiles through an LDS ring, read through a reinterpreted view

`kernel_4.py`: `_fp4_weight_views` line 249, `_expert_w2` line 417. Activation rows and scales are loaded once; weight
tiles and scales stream through an `AHEAD`-slot ring as stored and are viewed as the [K / 2, N] operand without moving
them. The layouts are written for K 256 or 512 and N 64 or 128 ([triton/moe](../triton/moe.md) §9,
[triton/gluon/memory](../triton/gluon/memory.md) §11, §13; the fp8 form:
[fp8_moe_gluon_dim6144_experts160](fp8_moe_gluon_dim6144_experts160.md) §7).

```python
        acc = cdna4.mfma_scaled(av, sav, 'e2m1', wb, sb, 'e2m1', gl.zeros((BM, BN), gl.float32, mma))
        acc = gl.convert_layout((acc * weight[:, None]).to(gl.bfloat16), ol)
```

## Result

The stored speedups and times are in § Mechanism's two tables, one run each against the op's baseline, the ruler's
settings not stored *(field, E1, E2)*: first op 2.906 at 1 token falling to 1.181 at 128, then 1.403–1.553 from 1024;
second op 1.427 and 1.357 (Gluon), 1.119–1.325 (FlyDSL). Nothing else was timed.

## Unverified records

- A note kept with the first op's bound says that the routed experts' MXFP4 activations bring `out` to 13 to 16 dB
  on its test inputs, where SGLang's small-M kernel, which keeps them in bf16, comes to about 48 dB, and that a
  result without the shared expert, with it ungated, or with its gate and up rows swapped falls to 1 to 9 dB from
  4 tokens on. A note with the second op's bound gives 24 to 35 dB for kernels and under 3 dB without the shared
  expert. Neither states a run.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the 23 kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): 1: 2.906 (14.1); 2: 2.871 (14.9); 4: 2.249 (20.8); 8: 1.891 (31.5); 16: 1.474 (54.2); 32: 1.404 (80.0); 56: 1.236 (115.0); 64: 1.24 (117.0); 72: 1.223 (128.0); 96: 1.238 (137.0); 120: 1.224 (141.0); 128: 1.181 (148.0); 136: 1.258 (147.0); 144: 1.269 (147.0); 192: 1.243 (157.0); 256: 1.229 (159.0); 1024: 1.42 (181.0); 2048: 1.443 (238.0); 3072: 1.416 (301.0); 4096: 1.55 (333.0); 5120: 1.406 (431.0); 6144: 1.437 (469.0); 7168: 1.403 (544.0); 8192: 1.545 (546.0); 9216: 1.478 (633.0); 10240: 1.494 (674.0); 11264: 1.536 (709.0); 12288: 1.506 (766.0); 13312: 1.535 (820.0); 14336: 1.553 (856.0); 15360: 1.511 (925.0); 16384: 1.513 (968.0); the accuracy check stored with every size reads passed (Qwen2-MoE block, MXFP4 experts, bf16 shared expert apart, model dim 4096, 512 routed experts, top-10, intermediate dim 256)
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later for the Gluon kernel, FlyDSL 0.3.2 or later and Triton 3.4 or later for the FlyDSL kernel (the versions were not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): Gluon kernel 4: 1.427 (20.6); 8: 1.357 (31.7); FlyDSL kernel 12: 1.285 (44.6); 16: 1.119 (58.6); 20: 1.222 (62.3); 24: 1.296 (67.5); 28: 1.308 (71.0); 32: 1.325 (75.9); 36: 1.215 (91.1); 40: 1.254 (93.2); the accuracy check stored with every size reads passed (Qwen2-MoE router + experts, MXFP4 experts with the shared expert in slot 512, model dim 4096, top-10, intermediate dim 256)
