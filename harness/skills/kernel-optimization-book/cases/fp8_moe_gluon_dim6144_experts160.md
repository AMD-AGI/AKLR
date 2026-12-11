---
title: "Qwen3-MoE layer in Gluon, fp8 experts with 128 × 128 block scales, model dim 6144, 160 experts, softmax top-8, intermediate dim 640, no shared expert — 11 kernels for 1 to 16384 tokens, 3 to 9 launches; the top-8 recomputed in each gate-up program at 1 token, ticket-placed expert lists at 32, atomic-free sorts from 256, a 256-row down at 10240+"
kind: case
ops: [moe, fused_moe, grouped_gemm, gemm, topk]
dtypes: [fp8, bf16, fp32]
regimes: ["tokens 1-16", "tokens 32-256", "tokens 1024-16384"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over what SGLang runs for the layer on aiter, one run per kernel", value: "2.571, 2.098, 1.574, 1.382, 1.189 at 1, 2, 4, 8, 16 tokens; 1.126, 1.183, 1.298, 1.331 at 32, 64, 128, 256; 1.994, 2.218, 3.031, 3.142, 3.122 at 1024, 2048, 4096, 5120, 8192; 3.512, 3.64 at 10240, 16384", gpu: MI355X, workload: "model dim 6144, 160 experts, top-8, intermediate dim 640; the 16 token counts of the 11 kernels", date: "2026-12"}
---

# Qwen3-MoE layer in Gluon with fp8 experts (model dim 6144, 160 experts, top-8, intermediate dim 640)

Eleven Gluon kernels for SGLang's `Qwen3MoeSparseMoeBlock` on one rank (Qwen3-Coder-480B-A35B FP8 at TP4), each for
one token count or a few, 1 to 16384 tokens. Terms and techniques: [triton/moe](../triton/moe.md) (a route is one
(token, expert) pair, its slot its place 0–7 in the token's top-8). Neighbours: DeepSeek-V2's fp8 layer with grouped
selection and a shared expert ([cases/fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md)); MiniMax-M2's, dims from the
call ([cases/fp8_moe_gluon_dim3072](fp8_moe_gluon_dim3072.md)); Qwen2-MoE's with a gated shared expert
([cases/moe_router_experts_gluon_dim4096](moe_router_experts_gluon_dim4096.md)). Here: plain softmax top-8, no
shared expert, intermediate 640 (five 128-K groups), dims written in.

Five kernels are named by token count: the 1-token, 32-token, 256-token, 1024–8192 and 10240–16384 kernels. Of
the other six (2, 4, 8, 16, 64, 128 tokens) only the host entry was read.

## Applies when

- **Op.** Router logits rounded to bf16 pick 8 of 160 experts by descending logit (lower id first among equals),
  weighed by the softmax renormalized over the 8. Each expert: down(silu(gate(x)) · up(x)), each linear's input
  quantized per 1 × 128 to fp8 at amax / 448. `out` is this rank's share; no shared expert.
- **Operands.** Hidden bf16 (tokens × 6144); router bf16 (160 × 6144); gate-up e4m3 (160 × 1280 × 6144), gate rows
  then up rows, fp32 scale per 128 × 128 block; down e4m3 (160 × 6144 × 640); both in aiter's 16 × 16 shuffled
  layout; `out` bf16.
- **Baseline.** SGLang's `forward_normal` on aiter: aiter's bf16 GEMM gate, `fused_topk` with renormalize, aiter's
  `fused_moe` at `per_128x128`. Not this op: an expert-parallel rank, a top-k that masks padded rows.
- **Sizes:** the 16 token counts of § Mechanism; another count has no kernel.
- **Accuracy:** `bounded`, SQNR ≥ 30 dB against the reference, nothing across runs
  ([triton/numerics](../triton/numerics.md) §1).

## Counter-signals

- **32, 64 and 16 tokens are weakest: 1.126, 1.183, 1.189** *(field, E1)*. At 32 tokens about 81 %
  of the experts get a route (estimated, uniform routing), so the call reads most of the 1.89 GB of expert weights,
  as the baseline does; that this is the cause is inferred ([triton/moe](../triton/moe.md) §11). No stage was timed
  alone, so which launch the gain comes from is unknown.
- **The shape and top-8 are written in; a port re-derives them** (§ Mechanism, Porting).
- **A top-k ranked by fp32 score** orders logits whose scores round to one value by id
  ([triton/moe](../triton/moe.md) §5.1, §5.3).
- **Whether silu(gate) · up is rounded to bf16 before quantization moves fp8 codes**
  ([triton/numerics](../triton/numerics.md) §2).
- **Untaken branches:** the 1024–8192 kernel keeps a router and picks for ≤ 32 and < 1024 tokens; the 10240–16384
  kernel a whole path for < 8193 tokens (`_project_router`, `_project_down`, "for small-batch verification shapes");
  only the built sizes' branch was checked ([triton/moe](../triton/moe.md) §12).
- **Row order from atomics at 32 tokens** (relaxed `gl.atomic_add`, § Code 4; also `atomic_or` at 8 and `atomic_add`
  at 64): values are stored by route and summed in slot order ([triton/numerics](../triton/numerics.md) §8).
- **Not timed:** any kernel on a ruler of this page, any port, any change to the picks by token count.

## Mechanism

Speedup and time per kernel, one run *(field, E1)*, and what the host launches (each kernel has its own copy of shared
names such as `_reduce`):

| Tokens | Speedup | µs | Launches, in order |
|---|---|---|---|
| 1 | 2.571 | 26.6 | `_router_and_quantize` → `_route_project_w13` → `_activate_quantize` → `_project_w2_fused` |
| 2 | 2.098 | 39.7 | `_decode_router_quantize` → `_decode_w13` → `_decode_fused_tail` |
| 4 | 1.574 | 68.6 | `_router_partial` → `_router_routes` → `_project_w13` → `_activate` → `_w2_parallel` |
| 8 | 1.382 | 113.0 | `_router_partials` → `_router_rank_finish` → `_project_fp8` → `_activate_quantize` → `_project_fp8` → `_reduce` |
| 16 | 1.189 | 174.0 | `_router_and_quantize` → `_select_routes` → `_project_w13` → `_activate_quantize_fp8` → `_project_w2` → `_reduce` |
| 32 | 1.126 | 255.0 | `_decode_prepare` → `_decode_select` → `_project_experts_fp8` ×2 with `_activate_quantize_batched` between → `_reduce` |
| 64 | 1.183 | 306.0 | `_router_projection_quantize` → `_router_topk` → `_first_projection` → `_quantize_activation` → `_second_projection` → `_reduce_routes` |
| 128 | 1.298 | 300.0 | `_router_split_n16` → `_router_finish_topk` → `_prepare` → `_project_w13` → `_activate_quantize_batched` → `_project_w2` → `_reduce` |
| 256 | 1.331 | 319.0 | `_router_bf16_quantize` → `_select_routes` → `_pack_schedule` → `_project_activate` → `_project_w2` → `_reduce` |
| 1024–8192 | 1.994, 2.218, 3.031, 3.142, 3.122 | 428.0–1580.0 | router+quantize → top-k → histogram → prefix → scatter → `_fused_gate_up` → `_down_project` → `_reduce` |
| 10240, 16384 | 3.512, 3.64 | 1780.0, 2640.0 | router+quantize → top-k → prepare → prefix → scatter → `_project_gate_up` → `_project_down_compact` → `_project_down_tail` → `_reduce` |

**Common to the five kernels read.** One unit-scale `mfma_scaled` on e4m3 per 128-K group from a zero accumulator,
then the fp32 scales applied with `gl.fma` in group order (§ Code 1; [triton/gluon/mfma](../triton/gluon/mfma.md)
§2.1); weights read in the shuffled layout by offset arithmetic, never unshuffled; group scale amax × (1/448), 1.0 for
an all-zero group; the last add of a token's routes in fp32, `out` rounded to bf16 once (`_round_bf16`).

**1 token** (172, 2560, 40, 768 programs): 160 router programs, one per expert, full K with
`gl.dot_fma`, no `mfma`; each gate-up program (route × 16-row tile × one of 4 K partitions) finds its route's expert
itself, so no selection launch ([triton/moe](../triton/moe.md) §4.1), the token filling all 16 A rows; the down puts
the 8 routes as A rows and their 8 experts side by side as B columns and keeps the diagonal (§ Code 3;
[triton/moe](../triton/moe.md) §9).

**32 tokens**: a split-K router (24 splits of 256, bf16 `mfma`); selection with tickets into
per-expert lists (§ Code 4); gate-up grid (40 row tiles, 160 list entries), a −1 entry exits, an expert's ≤ 32 routes
as rows of a 32 × 32 tile, weights `.cg`; down stores each route's row in fp32; `_reduce` adds 8 rows in slot order
([triton/moe](../triton/moe.md) §10).

**256 tokens** (no atomic): the router tiles also quantize the input, no program of its own
([triton/moe](../triton/moe.md) §3); 80 packers of two experts rank routes by one prefix scan (§ Code 5) so rows are in
token order every run, an 81st program writes gate-up and down tile lists; `_project_activate` does a 32-row tile ×
128 gate + up columns on `mfma_scaled` [32, 32, 64] with SwiGLU and fp8 quantization in the epilogue
([triton/moe](../triton/moe.md) §8).

**1024–8192** (no atomic): sort in three launches (histogram per 256 routes, per-expert
`gl.associative_scan`, scatter: per (expert, block) at 1024, a bitonic `gl.gather` sort per block from 2048;
[triton/moe](../triton/moe.md) §6); `_fused_gate_up` on 64-row tiles, async copy of input rows into LDS, a
worst-case grid whose programs past the device-written tile total do nothing, live work cut into 8 stripes (4 at
2048). Picks by `rows`: router K splits 8, 8, 4, 2, 2 at 1024, 2048, 4096, 5120, 8192; gate-up `GROUP_M`, `XCD` 2, 4
at 2048, else 1, 8; down rows as 64 × 256 panels from 4096.

**10240, 16384**: router programs clear the fp8-saturation mode bit
([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §7); a stable radix-4 sort per 256 routes (§ Code 6); gate-up on
`mfma_scaled` [16, 16, 128] with weight scales by an inline-asm `s_load_dword` pair
([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §8), activation stored packed for the down; the down over four
full tiles (256 rows) of one expert with each 128 × 128 weight panel copied into one of two LDS banks while the next
is in flight (§ Code 7; [triton/moe](../triton/moe.md) §9, [triton/gluon/memory](../triton/gluon/memory.md) §11, §13);
left-over tiles in a tail launch.

**Porting to a neighbouring shape** (read; no port made):

- **Model dim:** 48 is its 128-groups (router K splits, gate-up K loop, scale strides); the 256-token kernel ties a
  router split's three groups to its three 64-expert tiles (`if n_tile == group`); column grids are model dim / tile
  width.
- **Intermediate dim:** 640 is 5 K groups in every down, 5 gate panels from 256 tokens, the up half 640 rows after
  the gate; the 256-token kernel's `_w13_panel` divides by a table "exact for 0 <= panel_work < 5*d <= 40"; the
  10240–16384 kernel reaches the up scale at byte 960 (5 × 48 × 4).
- **Expert count:** ids are 8-bit fields (`& 255`, a 256-bin `gl.histogram`, keys on `255 - experts`), 255 marks an
  empty slot in the 1024–8192 and 10240–16384 kernels; more than 255 experts need wider fields; the 10240–16384
  kernel's tail grid 640 is 160 × 4.
- **Top-k:** 8 is the route stride, the 1-token down's rows, every reduce's slot loop.
- **Token count:** only the 1024–8192 and 10240–16384 kernels accept another, on picks made for the built sizes: race
  again ([triton/tuning](../triton/tuning.md) §14).

## Code

Entries 1 and 5 are from the 256-token kernel, 2 and 3 from the 1-token kernel, 4 from the 32-token kernel, 6 and 7
from the 10240–16384 kernel.

### 1. Weight offsets in the 16 × 16 shuffled layout, and one unit-scale partial per 128-K group

`_weight_offset` and `_fp8_partial_dot`: a 128-K group is 2048 bytes of a 16-row slab; scales applied by the caller
in group order ([triton/gluon/mfma](../triton/gluon/mfma.md) §2.1, §7, [triton/numerics](../triton/numerics.md) §4).

```python
def _weight_offset(n, k, K: gl.constexpr) -> gl.tensor:
    """Preshuffled offset relative to an already-selected expert/panel."""
    return ((n // 16) * (K * 16) + (k // 32) * 512
            + ((k // 16) % 2) * 256 + (n % 16) * 16 + k % 16)
```

### 2. A gate-up program selects its route's expert on softmax-score keys

`_select_route`: the key is the score's bits above the inverted id, so one `gl.max` returns the best
score and, among equals, the lowest id; `route_slot + 1` rounds retire winners. It ranks the fp32 score, not the
bf16 logit ([triton/moe](../triton/moe.md) §4.1, §5.3).

```python
    keys = ((keys.to(gl.uint32) ^ 0x80000000).to(gl.uint64) << 32) | (255 - experts).to(gl.uint64)
    keys = gl.where(experts < 160, keys, 0)
    maximum = gl.cast(0, gl.uint64)
    for slot in range(route_slot + 1):
        maximum = gl.max(keys, 0)
        selected = keys.to(gl.int32) == maximum.to(gl.int32)
        keys = gl.where(selected, 0, keys)
```

### 3. The down for one token: routes as rows, their experts side by side, the diagonal kept

`_project_w2_fused`: column `c` of the 64-column B tile belongs to slot `c // 8`; the diagonal blocks
are kept, weighed, summed over routes. MXFP4 form: [cases/mxfp4_moe_gluon_dim6144](mxfp4_moe_gluon_dim6144.md) §5.

```python
    diagonal = gl.sum(gl.gather(acc, cn[None, :] // 8, 0), 0)
    weight = gl.load(Weights + row * 8 + cn // 8)
    contribution = diagonal * weight
    values = gl.reshape(contribution, (8, 8))
    result = gl.sum(values, 0)
```

### 4. Tickets into per-expert lists, and a list of the experts in use

The selection: a relaxed ticket places a route in its expert's list of 32; an expert's first route appends
the expert to `Schedule`. List order is arrival order ([triton/moe](../triton/moe.md) §6).

```python
        rank = gl.atomic_add(Counts + selected_ids, 1, sem="relaxed")
        gl.store(Routes + selected_ids * 32 + rank, row * 8 + slots)
        work = gl.atomic_add(Schedule + 160 + gl.zeros((8,), gl.int32, layout), 1,
                             rank == 0, sem="relaxed")
        gl.store(Schedule + work, selected_ids, rank == 0)
```

### 5. Packing without an atomic: two experts per program, one packed prefix scan

`_pack_schedule`: one scan carries both experts' counts 9 bits apart (1-D `BlockedLayout`,
[triton/moe](../triton/moe.md) §4.3).

```python
        prefix = gl.associative_scan(matched0 + (matched1 << 9), 0, _sum_int)
        rank0 = (prefix & 511) - 1
        rank1 = (prefix >> 9) - 1
```

### 6. A stable radix-4 sort of 256 routes through LDS

`_sort_route_block`: four 2-bit passes on the id (8 bits only); each pass counts three digit values
in 9-bit fields of one scan, infers the fourth from the position, and moves keys with `exchange.scatter`.

```python
    for shift in gl.static_range(8, 16, 2):
        digit = (ordered >> shift) & 3
        packed = gl.where(digit == 0, 1,
                          gl.where(digit == 1, 512,
                                   gl.where(digit == 2, 262144, 0)))
        prefix = gl.associative_scan(packed, 0, _sum_int)
```

### 7. The down over 256 rows of one expert: the weight panel through two LDS banks

`_project_down_compact`: the 128 × 128 panel is copied in its shuffled layout into bank `group % 2`, read through
a reshaped view, the next group's copy issued before the MFMA. `range(5)`, `16 * 640` and `_activation_offset`'s
`640` are the intermediate dim ([triton/moe](../triton/moe.md) §9, [triton/gluon/memory](../triton/gluon/memory.md)
§11, §13).

```python
            gl.amd.cdna4.async_copy.wait_group(0)
            # Physical (N//16, K//16, N%16, K%16) -> logical (K, N).
            weight_panel = weight_shared.index(group % 2).reshape((8, 8, 16, 16))
            weight_panel = weight_panel.permute((1, 3, 0, 2)).reshape((128, 128))
            w = weight_panel.load(gl.DotOperandLayout(1, ml, 32))
            if group < 4:
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    weight_shared.index((group + 1) % 2), weight_base,
                    weight_offset + (group + 1) * 2048)
```

## Result

Speedups in § Mechanism's table *(field, E1)*: 2.571 at 1 token falling to 1.126 at 32, 1.994–3.64 from 1024
tokens (highest at 16384). One run per kernel, against SGLang's path on aiter; nothing else was timed.

## Unverified records

- A record says that, emulated in float64, SGLang's path and the kernels come to 34 to
  38 dB at this shape against the floor of 30, because they form each 1 × 128 scale as amax × (1/448) where the
  reference divides, which moves the fp8 codes of values on a rounding tie. It states no GPU run.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] tokens: speedup (µs): 1: 2.571 (26.6); 2: 2.098 (39.7); 4: 1.574 (68.6); 8: 1.382 (113.0); 16: 1.189 (174.0); 32: 1.126 (255.0); 64: 1.183 (306.0); 128: 1.298 (300.0); 256: 1.331 (319.0); 1024: 1.994 (428.0); 2048: 2.218 (650.0); 4096: 3.031 (885.0); 5120: 3.142 (1040.0); 8192: 3.122 (1580.0); 10240: 3.512 (1780.0); 16384: 3.64 (2640.0); accuracy passed at every size (Qwen3-MoE fp8 layer, model dim 6144, 160 experts, top-8, intermediate dim 640)
