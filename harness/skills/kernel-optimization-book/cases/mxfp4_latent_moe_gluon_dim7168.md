---
title: "Latent MoE layer in Gluon (Kimi-K3 on one rank of 8: model dim 7168, one bf16 front projection for the shared expert, the router and a 3584-wide latent input, 896 routed MXFP4 experts on MXFP8 activations, top-16, SiTU) — nine schedules at 1–256 tokens, 3 to 7 launches; 18–240 tokens run padded to 32, 64, 128 or 256 rows and read 1.024–1.135"
kind: case
ops: [moe, fused_moe, grouped_gemm, gemm, topk]
dtypes: [mxfp4, fp8, bf16, fp32]
regimes: ["tokens 1-16", "tokens 18-256", "rows 6-14 (the tail between 8 ranks)"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.4.2
triton: 3.8.0
basis: "measured N=1 for the speedups stored with the kernels, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over what SGLang runs for the layer on aiter, as stored with each kernel, one run per kernel", value: "1.743, 1.868, 1.704, 1.511 at 1, 2, 4, 8 tokens; 1.181–1.403 at 5, 6, 10, 12, 15, 16; 1.154, 1.14, 1.115, 1.099 at 32, 64, 128, 256; padded sizes: 1.104–1.135 at 18–30, 1.08–1.113 at 35–60, 1.066–1.102 at 65–120, 1.024–1.052 at 130–240, 11 of those 12 under 1.05 (not 240)", gpu: MI355X, workload: "model dim 7168, 6016 front columns, 896 routed experts of latent dim 3584 and intermediate dim 384, top-16, shared intermediate dim 768; 47 token counts from 1 to 256", date: "2026-12"}
  - {metric: "speedup over vLLM's tail for the layer (all-reduce, RMS norm, addmm, all-reduce), as stored with the kernel, one run", value: "3.66, 3.496, 3.354, 3.223, 3.082 at 6, 8, 10, 12, 14 rows (17.7–22.7 µs)", gpu: MI355X, workload: "8 ranks, hidden 7168, latent 3584, 896 hidden columns up-projected a rank", date: "2026-12"}
---

# Latent MoE layer in Gluon: MXFP4 experts on MXFP8 activations (model dim 7168, latent dim 3584, 896 experts, top-16)

Gluon kernels for SGLang's `KimiK3MoE` layer on one rank of 8, up to the layer's all-reduce: one bf16 front
projection to 6016 columns (shared expert gate/up, router logits, 3584-wide latent input), top-16 over 896 experts,
the routed experts on MXFP4 weights with MXFP8 activations, and the shared expert's down projection; nine schedules
of 3 to 7 launches. A fifth source is the layer's tail between the 8 ranks (FlyDSL, § Mechanism). Terms as in
[triton/moe](../triton/moe.md): a route is one (token, expert) pair, its slot its place 0–15, a job a run of routes
of one expert that one GEMM program takes. Neighbours: fp8 experts with their own router GEMM,
[cases/fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md); MXFP4 activations too,
[cases/mxfp4_moe_gluon_dim6144](mxfp4_moe_gluon_dim6144.md); the expert step alone in FlyDSL,
[cases/fused_moe_interleave_swiglu_hidden7168](fused_moe_interleave_swiglu_hidden7168.md).

| File under `sources/mxfp4_latent_moe_gluon_dim7168/` | Kernel |
|---|---|
| `kernel_1/` (2 files, entry `kernel.py`) | Gluon: schedules for 1–2, 4, 8 (3 launches, top-16 recomputed in the gate-up, VALU dots), 12 (7 launches) and 16 tokens (5, scaled MFMA); delivered for those six |
| `kernel_2/` (2 files) | Gluon: `kernel_1/` with a `run` that gives any other count up to 16 to the 12-token schedule, and an unguarded 16-token front no size runs; delivered for 5, 6, 10, 15 |
| `kernel_3/` (2 files) | Gluon: schedules for exactly 32, 64, 128, 256 tokens, 5 or 6 launches, ticket-placed expert jobs, bf16 MFMA per 32-K group at 32, mixed-format scaled MFMA above |
| `kernel_4/` (2 files) | Gluon: `kernel_3/` with a `run` that pads to the next of 32, 64, 128, 256 rows and a K-split front at 256; delivered for 33 counts from 18 to 240, the weakest sizes |
| `kernel_5/` (5 files) | FlyDSL, the layer's tail between 8 ranks: two in-kernel all-reduces, RMS norm and a sharded up projection in one launch a rank; 6, 8, 10, 12, 14 rows |

Token counts each file takes (read from the sources): `kernel_1/`, `kernel_3/` only their own (`KeyError` else);
`kernel_4/` any up to 256; `kernel_2/` raises for none and is wrong from 17 tokens (its 12-token schedule projects
rows 0–15 only, `pid_m = 0` in `_m12_linear`).

## Applies when

- **Op.** `front` = bf16(`hidden_states` × `front_weight`ᵀ): 768 gate, 768 up, 896 logits, 3584 latent columns.
  `shared` = bf16(SiTU(gate, up)) × `shared_w2`ᵀ, SiTU(g, u) = 4 tanh(g / 4) · sigmoid(g) · 25 tanh(u / 25). Routes:
  the 16 largest sigmoid(logit) + `correction_bias` (ties: aiter's baseline by lane, 252 first, S1; the
  reference by `torch.topk`), weighed by the unbiased sigmoids renormalized over the 16. A routed expert computes
  down(SiTU(gate(x), up(x))) on the latent input, both linears on MXFP8 input, the SiTU product rounded to bf16 first.
  `latent` and `shared` are this rank's share.
- **Operands.** bf16 `hidden_states` (tokens × 7168), `front_weight` (6016 × 7168), `shared_w2` (7168 × 768); fp32
  `correction_bias` (896); e2m1 gate-up (896 × 768 × 3584) and down (896 × 3584 × 384) with e8m0 per 32, in aiter's
  16-row tiles, scales shuffled 2-D, groups padded to 8 ([triton/gluon/mfma](../triton/gluon/mfma.md) §7); gate-up
  alternates 16 gate and 16 up rows (§ Code 2). Outputs bf16, into the caller's buffers.
- **Baseline.** SGLang's `KimiK3MoE._forward_fused` up to its all-reduce (0.5.22, 0.5.23) on aiter: merged front GEMM,
  shared `SituAndMul` and down GEMM, `biased_grouped_topk`, `fused_moe` at `per_1x32` with `Situv2`. The expert step
  alone in FlyDSL: [cases/fused_moe_situv2_a8w4_dim3584](fused_moe_situv2_a8w4_dim3584.md).
- **Sizes.** 47 token counts 1–256. 4096, 5120, 6144, 8192 are named sizes of the op with no kernel.
- **Accuracy.** `bounded`: SQNR ≥ 20 dB on `latent`, 30 dB on `shared`; nothing asked across runs
  ([triton/numerics](../triton/numerics.md) §1). Triton 3.8 or later.

## Counter-signals

All values here are stored, one run per kernel, the ruler's settings not stored *(field, E1)*.

- **130–240 tokens (padded to 256 rows): 11 of 12 under 1.05**, 1.024 at 130 to 1.049 at 192, 1.052 at 240;
  unpadded 256 stores 1.099. Their kernel time barely moves (335.0 µs at 130 to 369.0 at 240, against 359.0 for 256),
  while the baseline runs the call's own count. Estimated µs short of 1.05 (baseline = speedup × time): 130: 8.3;
  140: 6.2; 144: 1.6; 150: 5.9; 160: 5.6; 176: 1.7; 192: 0.3; 200: 4.5; 208: 3.0; 220: 0.7; 224: 1.4. Time 130 again
  before designing for 8.3 (one run, the lowest baseline estimate). What to try (none made or timed):
  - *Drop the host copies.* `run` (§ Code 1) pads with `torch.cat` and copies `shared` out with `copy_`: two more
    launches on the ruler's timer, about 2.2 µs each or more with the grid since it signals only the timed kernels
    (about 4 µs each on the earlier tracer), estimated ([triton/authoring](../triton/authoring.md) §7,
    [triton/tuning](../triton/tuning.md) §1, [pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)
    E9). `_m256_linear` loads every front row unmasked and masks the shared
    store by the schedule's rows (`m < M`); `latent_moe_m256` takes its rows from `x.shape`. Pass the schedule's
    rows apart from the input height and put `n_valid` in both masks.
  - Front, latent quantization and shared expert run on every padded row (cost not timed); only routing, jobs and
    reduce stop at `n_valid`.
  - *The front in one launch* (`_m256_shared_split_front` of `kernel_3/` for `kernel_4/`'s two, `_shared_finish_router`
    with `PARTS=1`): stored, in different runs, 369.0 µs at 240 padded vs 359.0 at 256 unpadded, 10 µs
    less with the one-launch front; time both at one height.
  - *A schedule of the call's own height*: none delivered; `_m256_linear` asserts `M % BM == 0`.
- **18–120 tokens (padded to 32, 64, 128): 1.066–1.135**; 65 padded to 128 reads 1.072 where 128 reads 1.115, and 30
  padded to 32 stores 177.0 µs where 32 stores 172.0 (different kernels, not paired).
- **No kernel between 256 and 4096 tokens, nor from 4096.**
- **The shape is written in, in places unchecked.** Top-16: static assert in the 4-token and 64/128/256-row routers,
  a literal at 8, 12, 16. 1024 key slots asserted at 16 and 64–256 rows. Intermediate 384 asserted at 8 tokens and
  256 rows; the 4-token gate-up decodes its program id as 8 tiles then 4 with no assert. The 16-token schedule keeps a
  route index in a byte (≤ 16 tokens); the 64-row one asserts 1024 routes. Routing rule and SiTU constants are device
  code. Another shape computes the wrong thing where no assert stands ([triton/moe](../triton/moe.md) §12).
- **Host knobs that reach no device code**: the 12-token class's `front_k_first`, `max_scale`, `shortlist`,
  `row_owned`, `up_scale_word`, `normalize_weights` arrive as parameters no body reads; `_set_fp16_saturation(x,
  SATURATE)` sets the bit whatever `SATURATE` is. Read the device function before tuning a host flag.
- **Only the 16-token front guards its K-split partials against overflow** (§ Code 8). The 12-token (8 parts), 32-row
  (4), padded 256-row (4), the shared half at 128/256 rows and the wave-split fronts at 1–8 tokens add unchecked (no
  overflowing input was run).
- **From 16 tokens the routers take relaxed atomic tickets**, so job membership depends on arrival; every reduce sums
  a token's 16 partials in a fixed order ([triton/moe](../triton/moe.md) §6, §10,
  [triton/numerics](../triton/numerics.md) §8). Up to 12 tokens there is no atomic.

## Mechanism

| Tokens | Kernel, schedule | Stored speedup | Gluon launches |
|---|---|---|---|
| 1, 2, 4, 8 | `kernel_1/`, own | 1.511–1.868 | 3 |
| 5, 6, 10, 15 | `kernel_2/`, the 12-token schedule | 1.181–1.403 | 7 |
| 12, 16 | `kernel_1/`, own | 1.229, 1.216 | 7, 5 |
| 32, 64, 128, 256 | `kernel_3/`, own | 1.154, 1.14, 1.115, 1.099 | 5, 5, 6, 6 |
| 18–30, 35–60, 65–120, 130–240 | `kernel_4/`, padded to 32, 64, 128, 256 | 1.104–1.135, 1.08–1.113, 1.066–1.102, 1.024–1.052 | 5, 5, 6, 7 |

Launches by function: 1–2 `_m1_2_front_compact` → `_m1_2_gate_up_and_shared_compact` → `_m1_2_down_and_reduce`;
4 `_front_decode_4_8` → `_m4_experts_and_shared` → `_m4_down_and_reduce` (8: the same with `_m8_`); 12 `_m12_linear` →
`_m12_prepare_front` → `_m12_route_and_shared` → `_m12_expert_up` → `_m12_routed_activation_wide` → `_m12_expert_down`
→ `_m12_final`; 16 `_m16_front_split` → `_m16_front_postprocess` → `_m16_packed_gate_and_shared` →
`_m16_expert_down_packed` → `_m16_finish_decode`; 32 `_m32_front_projection` → `_m32_router_prepare` →
`_m32_w13_shared` → `_m32_grouped_expert` → `_m32_route_reduce`; 64 `_m64_front_fused` → `_m64_route_shared` →
`_m64_expert_gate_up` → `_m64_expert_down` → `_m64_finish`; 128 `_m128_shared_split_front` → `_shared_finish_router`
→ `_build_jobs_128_256` → `_m128_expert_packed` → `_m128_expert_shared` → `_m128_reduce` (256: the same with `_m256_`,
and in `kernel_4/` the front as `_m256_front_gemm` → `_m256_front_finish`). Expert grids from 16 tokens are sized for the worst case and idle programs
exit; a padded call keeps them (6000 and 14168 at 256 rows).

**Front**: one bf16 GEMM over K 7168 on `mfma` [16, 16, 32], consumers in its epilogue or the next launch, split by
program id ([triton/moe](../triton/moe.md) §3).
- 1–8 tokens: a program is 32 columns; 8 waves each take a 1024-wide K slice on a rank-3 MFMA layout, added in order,
  then SiTU, the latent's MXFP8 quantization, or a bitonic sort keeping each 32-expert panel's best 16 keys.
- 12 tokens: K split 8 ways into fp32 partials, summed in the next launch. 16: split 4 ways, guarded (§ Code 8).
  32 rows: split 4 ways, two-slot LDS ring. 64: whole K, four-slot ring. 128/256: shared half split in two, router and
  latent whole-K with 6/5-slot rings; `kernel_4/` at 256 splits all 6016 columns 4 ways
  ([triton/gluon/memory](../triton/gluon/memory.md) §8, §11).

**Routing** ranks 64-bit keys (monotonic score bits above the inverted id; [triton/moe](../triton/moe.md) §5.3).
- 1–8 tokens, no selection launch: each gate-up program finds its route's expert from the panels' sorted keys, merging
  at 4 and 8 tokens only the prefix that can hold the r + 1 best (§ Code 5; [triton/moe](../triton/moe.md) §4.1).
- 12 tokens: a program ranks 4 of 448 shortlisted keys by counting.
- From 16: one program a token pops 16 from per-lane sorted queues, then a relaxed atomic ticket per route (§ Code 4);
  at 128/256 rows four waves merge by `v_mov_b32_dpp` ([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6.6). A
  job is 8 routes at 16 tokens, 16 at 32/64 rows, 32 at 128/256 where a small launch turns tickets into a sorted
  buffer with one `gl.associative_scan` ([triton/moe](../triton/moe.md) §4.2, §6).

**MXFP8 × MXFP4 in three ways:**
1. 1–15 tokens: activation stored dequantized in bf16; weights widened by `scaled_upcast` at unit scale, `gl.dot_fma`
   dots, each 32-K group scaled by the weight's e8m0 in fp32 ([triton/gluon/mfma](../triton/gluon/mfma.md) §2.2, §2.6).
2. 32 rows: the same operands on a rank-3 bf16 `mfma` whose leading dim is the 32-K group, then `gl.fma(dot, scale,
   acc)` (§ Code 7).
3. 16 tokens and 64–256 rows: `mfma_scaled` [16, 16, 128], e4m3 × e2m1 with both e8m0 scales (§ Code 6). The 128-row
   gate-up swaps the operands (`transposed=not GATE_UP`).

SiTU and requantization sit in the gate-up's epilogue wherever a program holds whole-K gate and up rows
([triton/moe](../triton/moe.md) §7, §8); the 12-token gate-up splits K 14 ways and activates in its own launch. The
down takes all 16 routes of a token per program at 1–8 tokens (no combine; [triton/moe](../triton/moe.md) §9), one
route per program at 12, one job per program from 16, each then a reduce. The shared expert adds no launch.

**Porting** (read from the sources; not made, not timed). Dims come from the tensor shapes as constexprs, so a token
count builds its own binaries ([triton/authoring](../triton/authoring.md) §5).

| Change | Re-derive |
|---|---|
| Another token count | Padding costs what § Counter-signals shows; only the 12-token schedule takes any count up to 16 |
| Another intermediate dim | The 4/8-token gate-up tile decode; the 256-row down's K as 256 + 128, 12 scale groups padded to 16, the asserts |
| Another expert count | The 1024 key slots and the 10-bit expert field of job records (`& 1023`); shortlists assume a multiple of 32 |
| Another top-k | Pop loops, merge networks and the reduces' slot groups are written for 16 |
| Another model or latent dim | From the shapes, but the 8-wave front's 8192 limit; 128/256-row fronts assert multiples of 64 |
| Another activation | `_situ_op` in `common.py` and its copies (`_situ_op_m12`, `_m32_situ_value`) |

**The tail** (`kernel_5/`, FlyDSL; read from the source). Baseline: vLLM's all-reduce of the latent, latent RMS norm,
`addmm` of this rank's 896 hidden columns into its shared partial, all-reduce of the shared output. The kernel does
the four in one launch a rank (256 workgroups of 512): partials pushed to owner ranks over mapped peer buffers,
summed in rank order, normalized, 56 workgroups up-project 16 columns each by MFMA, result broadcast; every rank gets
the same bits (`bitwise`, SQNR ≥ 45 dB). Hand-offs are (word, tag) pairs polled until the tag is the launch's, so
nothing is zeroed between calls; a timed-out wait sets a sticky failure word. Stored 3.082–3.66 at 6–14 rows
*(field, E2)*, run by `kernel_small.py`; `kernel.py`'s form for 28–128 rows runs at no stored size. Written in: 8
ranks, hidden 7168, latent 3584, ≤ 128 rows; peer buffers set up once per device, every rank launching equally often.
FlyDSL 0.4.2 or later. Collectives: [communication/INDEX](../communication/INDEX.md).

## Code

Whole sources under `sources/mxfp4_latent_moe_gluon_dim7168/`; port from the files.

### 1. Padding a call to the next schedule

`run` of `kernel_4/kernel.py` (line 2075); `_SCHEDULES` (line 2072) maps 32, 64, 128, 256 to host functions;
`n_valid=m` is where routers, job builders and reduces stop. Not this for a count far under the schedule's rows
(§ Counter-signals).

```python
    rows = min(r for r in _SCHEDULES if r >= m)
    x, sh = hidden_states, shared
    if rows != m:
        # the schedule's rows past m repeat the last token and are not routed
        x = torch.cat((hidden_states, hidden_states[-1:].expand(rows - m, -1)))
        sh = shared.new_empty((rows, shared.shape[1]))
```

### 2. Offsets into the gate-up-interleaved MXFP4 weights and their scales

`_weight_offset` / `_scale_offset` of `kernel_1/common.py` (line 203) by row and K; `_m16_gate_weight_offset` /
`_m16_gate_scale_offset` of `kernel_1/kernel.py` (line 416) by logical row, `n < N // 2` a gate row. One 32-bit scale
word holds a gate row's and its up row's scales for two 32-K groups four apart: load words and shift
([triton/gluon/mfma](../triton/gluon/mfma.md) §7).

```python
    return (((((expert * (N // 32) + row // 16) * 2 + gate)
               * (K // 128) + byte // 64) * 4 + (byte // 16) % 4)
             * 16 + row % 16) * 16 + byte % 16
```

### 3. MXFP8 quantization of a 32-group and the e8m0 decode

`_m16_decode_e8m0` and `_m16_quantize_groups` of `kernel_1/kernel.py` (line 391; the other schedules carry copies):
the smallest power-of-two scale bringing the group's max to ≤ 448; code 127 for an all-zero group. Encoders and the
mode bit: [triton/numerics](../triton/numerics.md) §3, [triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §7.

```python
    bits = gl.div_rn(amax, 448.0).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    exponent = gl.minimum(127, gl.maximum(-127, exponent))
    code = gl.where(amax == 0, 127, exponent + 127).to(gl.uint8)
```

### 4. Top-16 from per-lane sorted queues, with tickets and a job every 16 routes

`_m32_router` of `kernel_4/kernel.py` (line 1183), one program a token: 1024 key slots as 256 sorted queues of 4, 16
pops of the best head, then tickets ([triton/moe](../triton/moe.md) §5.3, §6).

```python
    position = gl.atomic_add(Counts + selected, 1, sem='relaxed')
    gl.store(Map + selected * R + position, row * TOP + j)
    first = position % 16 == 0
    job = gl.atomic_add(Counter + j * 0, 1, mask=first, sem='relaxed')
```

### 5. A gate-up program finds its expert from a prefix of every panel's sorted keys

`_m4_select_expert` of `kernel_1/kernel.py` (line 1729), 4-token schedule: slot `rank` merges the best 1, 2, 4 or 8
keys of every panel, all 16 from slot 8 ([triton/moe](../triton/moe.md) §4.1).

```python
    elif rank < 4:
        expert = _m4_expert_from_prefix(RouteKeys, route, E, TOP, NW, 4)
    elif rank < 8:
        expert = _m4_expert_from_prefix(RouteKeys, route, E, TOP, NW, 8)
```

### 6. The mixed-format scaled MFMA of a gate-up job, with SiTU and requantization in the epilogue

`_m16_gate_job` of `kernel_1/kernel.py` (line 741): K loop over 256-K slabs, one scale word for both 128-K halves,
then SiTU and `_m16_quantize_groups` ([triton/gluon/mfma](../triton/gluon/mfma.md) §2.2, [triton/moe](../triton/moe.md)
§7, §8).

```python
            sb = (scale_words >> (half * 16 + (bsn[:, None] // (N // 2)) * 8)).to(gl.uint8)
            subtotal = gl.amd.cdna4.mfma_scaled(gl.convert_layout(a, ad), sa, 'e4m3',
                                              gl.convert_layout(b, bd), sb, 'e2m1', subtotal)
        acc += subtotal
    gate, up = gl.split(gl.permute(gl.reshape(acc, (BM, 2, BN // 2)), (0, 2, 1)))
```

### 7. MXFP4 weights on a bf16 MFMA, one 32-K group per batch row

K loop of `_m32_expert_tile` in `kernel_4/kernel.py` (line 1346): `BG` = 4 K groups as the MFMA's leading dim, weights
unpacked at unit scale, the scale applied after each MFMA.

```python
            dot = gl.amd.cdna4.mfma(a, b, gl.zeros((BG, 16, BN), gl.float32, ml))
            scale_word = (scale_pair >> half % 2 * 16).to(gl.uint16)
            scale = _m32_decode_scale_pair(scale_word, BG, BN, GATE or WIDE_W2, ml)
            acc = gl.fma(dot, scale[:, None, :].to(gl.float32), acc)
```

### 8. A K-split front guarded against a partial that overflows

`_m16_front_value` of `kernel_1/kernel.py` (line 629): sums the partials, and an element with a non-finite partial
is summed again over the whole K in order from `X` and `W`. Not this: an unchecked split-K sum where one part may
overflow (§ Counter-signals).

```python
    for part in gl.static_range(1, PARTS):
        p = gl.load(F + part * PART + offset, mask, 0)
        over = over | (gl.abs(p) == float("inf")) | (p != p)
        v += p
```

## Result

Nothing was timed for this page. Stored with the kernels *(field, E1)*: 1.511–1.868 at 1–8 tokens, 1.181–1.403 at
5–16, 1.099–1.154 on the unpadded 32–256-row schedules, 1.024–1.135 on the 33 padded sizes; the tail 3.082–3.66
*(field, E2)*. Not timed: schedules against each other at one count, the three arithmetic forms against each other,
any port, the launch count's share of a call.

## Unverified records

- A comment in `kernel_5/kernel.py` gives the reason for the 28-row switch between its two forms: 25.7 µs for the
  small form against 28.5 µs for the large at 24 rows, and 30.8 against 28.7 at 32, with 92 layers in a graph,
  cold weights, the slowest of 8 GPUs. No ruler is stated and no test case covers it.

## Evidence

- S1 ROCm/aiter@1bba3f6fa:csrc/kernels/topk_softmax_kernels_group.cu:326 `legacy_topk_tie_rank`: equal scores rank by the lane of the register kernel's reduction tree, then the place in the lane, not by expert id
- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the five kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): 1: 1.743 (36.5); 2: 1.868 (41.6); 4: 1.704 (51.0); 5: 1.365 (67.4); 6: 1.403 (72.5); 8: 1.511 (72.1); 10: 1.276 (92.8); 12: 1.229 (107.0); 15: 1.181 (119.0); 16: 1.216 (119.0); 18: 1.134 (134.0); 20: 1.135 (146.0); 24: 1.104 (157.0); 25: 1.13 (158.0); 30: 1.105 (177.0); 32: 1.154 (172.0); 35: 1.113 (193.0); 36: 1.093 (198.0); 40: 1.094 (204.0); 48: 1.1 (222.0); 50: 1.08 (231.0); 56: 1.11 (231.0); 60: 1.086 (248.0); 64: 1.14 (237.0); 65: 1.072 (259.0); 70: 1.07 (267.0); 80: 1.066 (283.0); 90: 1.087 (293.0); 96: 1.097 (294.0); 100: 1.087 (299.0); 110: 1.09 (307.0); 112: 1.102 (304.0); 120: 1.095 (314.0); 128: 1.115 (303.0); 130: 1.024 (335.0); 140: 1.031 (343.0); 144: 1.045 (335.0); 150: 1.032 (343.0); 160: 1.033 (347.0); 176: 1.045 (348.0); 192: 1.049 (353.0); 200: 1.037 (363.0); 208: 1.041 (355.0); 220: 1.048 (366.0); 224: 1.046 (358.0); 240: 1.052 (369.0); 256: 1.099 (359.0); the accuracy check stored with every size reads passed; 4096, 5120, 6144 and 8192 tokens are listed with no kernel and no value (latent MoE layer, model dim 7168, latent dim 3584, 896 routed experts, top-16, intermediate dim 384, shared intermediate dim 768)
- E2 [2026-12, gfx950 (MI355X), FlyDSL 0.4.2 or later (its version was not recorded), N=1, the speedup over vLLM's tail and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] rows: speedup (µs): 6: 3.66 (17.7); 8: 3.496 (19.0); 10: 3.354 (20.2); 12: 3.223 (21.3); 14: 3.082 (22.7); the accuracy check stored with every size reads passed (the latent MoE's tail between 8 ranks, hidden 7168, latent 3584)
