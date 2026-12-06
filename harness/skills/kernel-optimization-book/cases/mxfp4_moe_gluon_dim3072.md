---
title: "MiniMax-M2 MoE layer with MXFP4 experts in Gluon, model dim 3072, top-8 of 256 routed experts, all 256 on the rank at intermediate dim 512 or 64 of them at 1536 — an fp32 VALU router and three launches at 1–16 tokens, job queues from relaxed atomic tickets at 32–256, a ticket or wave-ballot sort before the expert GEMMs from 1024"
kind: case
ops: [moe, fused_moe, grouped_gemm, gemm, topk]
dtypes: [mxfp4, fp32, bf16]
regimes: ["tokens 1-16", "tokens 32-256", "tokens 1024-16384"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: measured N=1
measured:
  - {metric: "speedup over SGLang's path on aiter for the layer, per size, one reference run of the ruler per kernel", value: "MM256-FP4 1.178 (256 tokens) to 3.444 (1); MM64-FP4 1.190 (128) to 3.633 (1)", gpu: MI355X, workload: "15 token counts per rank shape, 1 to 16384; MM64-FP4 at expert offset 192", date: "2026-11"}
---

# MiniMax-M2 MXFP4 MoE layer in Gluon: a rank of all 256 experts or of 64 (model dim 3072, top-8 of 256)

Twenty-three Gluon kernels for MiniMax-M2's MoE layer with MXFP4 experts on one rank, a family of the library that
[triton/kernels/kernel_library](../triton/kernels/kernel_library.md) maps; techniques in [triton/moe](../triton/moe.md).
Labels: MM256-FP4 (rank holds all 256 experts, intermediate dim 512, 12 kernels), MM64-FP4 (64 experts from an offset,
intermediate dim 1536, 11 kernels), then the token count (`MM64-FP4/m128–m256` is one kernel for several counts).
Baseline: the router as `tgemm.mm` on fp32 activations, then `moe_fused_gate` and `fused_moe` at `per_1x32`
*(field, E1)*.

| File under `sources/mxfp4_moe_gluon_dim3072/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | MM256-FP4/m16384: ticket sort, six launches | 1,531 |
| `kernel_2.py` | MM256-FP4/m32: job queue from tickets, five launches | 871 |
| `kernel_3.py` | MM256-FP4/m1: VALU router, three launches | 1,411 |
| `kernel_4.py` | MM64-FP4/m1024 (experts from `expert_offset`): wave-ballot sort | 1,075 |

## Applies when

- **Op:** bf16 hidden states (model dim 3072); fp32 router weight (256 rows) and correction bias; top-8 by sigmoid +
  bias, weighed by the unbiased sigmoids renormalized to 1; no scaling factor, no shared expert; gate-up and down
  weights e2m1 with an e8m0 scale per 32 in aiter's 16 × 16 shuffled layout; bf16 `out`.
- **MM64-FP4** routes over all 256 experts and normalizes over all 8 routes; routes to experts held elsewhere add
  nothing; a token keeps about 2 routes (estimated) ([triton/moe](../triton/moe.md) §1).
- **Path replaced:** SGLang's `MiniMaxM2MoE.forward_normal` (not all-to-all, EPLB, deterministic inference); 15 sizes,
  1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 2048, 4096, 6144, 8192, 16384 tokens per rank shape.
- **Accuracy `bounded`:** SQNR floor 10 dB ([triton/numerics](../triton/numerics.md) §1). Eleven kernels hold relaxed
  integer atomics placing routes in a run-dependent order, every float sum in a fixed order; the library's 31 kernels
  with atomics still gave byte-identical outputs at every size in 10 runs *(field, E2)*.

## Counter-signals

- **32–256 tokens is each rank shape's weak band:** 1.178–1.230 (MM256-FP4), 1.190–1.275 (MM64-FP4), against
  1.252–1.735 from 1024 and 1.555–3.633 up to 16 *(field, E4)*. Inside a 1–16-token kernel for several counts the value
  falls as tokens grow (MM256-FP4/m4–m16: 2.549, 1.977, 1.595; MM64-FP4/m8–m16: 2.113, 1.555).
- **Only the 15 counts have kernels;** host arms for other counts (§ Code 7) were never compiled or checked
  ([triton/moe](../triton/moe.md) §12). Race the token-count picks again when porting.
- **Untested:** graph capture of other routings, worst-case sizing, the device-count exit; the expert offset (192 in
  every timed workload, 0 in all accuracy sets but one) and job heights
  ([triton/kernels/kernel_library](../triton/kernels/kernel_library.md) §3); the ticket with more than one count block.
  MM256-FP4/m2048–m4096's warp-aggregated scatter is taken at neither size ([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6).
- **MM64-FP4/m8–m16 at 8 tokens selects 9 experts on a tied 8th and 9th score** (counts only strictly higher scores);
  16 tokens not run *(field, E5)*.
- **Shape constants baked in:** MM256-FP4 ignores `expert_offset`; MM64-FP4 from 1024 tokens reads an expert from 6
  bits (`descriptor & 63`) and takes `expert_offset` as a constexpr ([triton/authoring](../triton/authoring.md) §5).
- **Write every token's row at the 64-expert rank:** about 10% of tokens have no local route (estimated, uniform
  routing); a copy storing only locally routed rows left 239616 non-finite mismatches *(field, E6)*.
- **Fill sentinels for unfilled sorted rows:** without its fill of `Sorted`, a MM256-FP4/m64 copy crashed *(field, E6)*.
- **2 GiB buffer limit:** guards exist per kernel (host or device), not per buffer base; the route-row scratch (routes
  × model dim) crosses it at a larger token count or model dim ([triton/moe](../triton/moe.md) §12).
- **Knobs measured:** removing `waves_per_eu` 3 at MM256-FP4/m8192 left 1.441 → 1.440 *(field, E7)*. `.cg` on the
  weights was faster in every pair at MM64-FP4/m128–m256 (each weight read once) and 17% slower at MM256-FP4/m16384
  (re-read), in one run *(field, E8)*. MM256-FP4/m4–m16 passes `enable_fp_fusion=False` at 16 tokens only, unexplained.
- **The bound leaves little room:** MXFP4 on both GEMM inputs alone measured 13.2 dB at 128 tokens against the 10 dB
  floor *(field, E9)*; any further independent error must stay above about 12.8 dB (estimated)
  ([moe/grouped_correctness](../moe/grouped_correctness.md) §6).

## Mechanism

A route is one (token, expert) pair; a ticket the position a relaxed `atomic_add` on its expert's counter returns; a
job a run of up to BM routes of one expert (one gate-up tile's rows).

| Tokens | MM256-FP4 kernels | MM64-FP4 kernels | Launches | Decomposition |
|---|---|---|---|---|
| 1–16 | (1), (2), (4, 8, 16) | (1, 2), (4), (8, 16) | 3 *(field, E10)* | router on fp32 VALU dots, no MFMA (full K 3072 but MM256-FP4/m4–m16); the last launch runs down and weighted combine |
| 32–256 | (32), (64), (128), (256) | (32, 64), (128, 256) | 5 *(field, E10)* | split-K router, counter/job init and hidden quantization; top-8 with relaxed tickets, a job every 16th ticket (64th at MM256-FP4 128, 256); gate-up over jobs; down; combine |
| 1024–16384 | (1024), (2048, 4096), (6144), (8192), (16384) | one per count | 6–8 *(field, E10)* | router on fp32 MFMAs (bf16 three-term MFMAs in five MM64-FP4 kernels); selection; sort (tickets at MM256-FP4, wave ballots at MM64-FP4); gate-up with requantization; down; combine |

- **Router accuracy:** sampled projections matched an exact sum *(field, E11)*; error against fp64 no larger than a GPU
  fp32 matmul's in L2 in 96 of 96 cases *(field, E14)* and 25 of 26 at 13 more branches *(field, E15)*.
- **Graph capture:** MM256-FP4 for 16384, 8192 and 2048–4096 replay with new inputs accurately *(field, E13)*.
  Resources *(field, E12)*: VGPR 9–244, LDS 0–35 KiB, no spills.

| | `kernel_1.py` | `kernel_2.py` | `kernel_3.py` | `kernel_4.py` |
|---|---|---|---|---|
| Launches | router (zeroes counters, fills sentinels) → select + tickets → scatter + quantize → gate-up → down → combine | prepare → select → up-gate → down → combine | router + quantize → gate-up (selects) → down + combine | router → select + quantize → route masks → finish routes → expert GEMM ×2 → combine |
| Asserted | model dim 3072, 256 experts, intermediate 512, top-8 | nothing of the shape | 1–16 tokens; as `kernel_1.py` | 64 held, 256 routed; dims multiples of 256; offset 0–192 |
| Written in | 256 experts in the selection and the 8-bit record id; 64-row tiles | `B == 256`; 16-row jobs; uint16 ids; `BK == 128 and UNROLL == 4` | stride 256 in the selection; 8 values in the combine | `E == 256 and ROWS == 4`; 64 experts as a wave's lanes; `descriptor & 63`; 64-row tiles, K 256 |
| Token-count picks | `_mxfp4_policy_2(m)` | `_launch_config(rows)` | `_launch_profile(rows)`, host arms | `_router_schedule(m, h)`, host arms |

**Porting** (read; no port timed). Another intermediate or model dim: `kernel_4.py` and `kernel_2.py` hold neither as
a number (`kernel_4.py` needs multiples of 256: on a 64-expert rank try it as is); `kernel_1.py`, `kernel_3.py` need
their host assert lifted, then meet the GEMMs' divisibility `static_assert`s. Another expert count needs device code rewritten (every
selection is shaped for 256; `kernel_4.py`'s sort for 64 held; `kernel_2.py` masks by `expert < E`: 129 to 256).

## Code

### 1. The prefix of the padded counts, recomputed in every scatter program (MM256-FP4, 16384 tokens)

`kernel_1.py`, `_scatter_bases_2`: each scatter program sums the count chunks, pads each expert to `BM`, scans and adds
the chunks before its own, so the ticket sort costs two launches; program 0 stores the total for the GEMMs (§6).

```python
    padded_vector = gl.convert_layout(padded, vector)
    start_vector = gl.associative_scan(padded_vector, 0, _add) - padded_vector
    start = gl.convert_layout(start_vector, gl.SliceLayout(0, layout))
```

Not this: `gl.associative_scan` on `gl.sum`'s `SliceLayout` fails to lower; convert to 1-D blocked *(field, E16)*.

### 2. A relaxed atomic ticket per route and the scatter that turns it into a row (MM256-FP4, 16384 tokens)

`kernel_1.py`, `_select_partitioned_2` (ticket, record `ticket << 8 | ids`, ticket below 2^23) and `_ticket_scatter_2`
(row = ticket + the expert's padded prefix of §1). The 8 ids sit in a 64-lane layout whose redundant copies are
predicated off, so they take 8 tickets *(field, E6)*. `relaxed` suffices since consumers run in a later launch; the
default `acq_rel` adds cache invalidates and L2 write-backs (S1).

```python
    ticket = gl.atomic_add(
        Counts + row * TOPK // COUNT_BLOCK * 256 + ids, 1, sem="relaxed"
    )
    record = ticket << 8 | ids
```

Not this: a result depending on ticket order: at 256 tokens tickets differed in 19 of 20 runs; the slot-order combine
kept one bit pattern, a float `atomic_add` gave 20 *(field, E6)*. [triton/moe](../triton/moe.md) §6.

### 3. A counting sort from seven wave ballots, no atomic (MM64-FP4, 1024 tokens)

`kernel_4.py`, `_route_masks`: a wave holds 64 routes, lane j also stands for expert j; seven ballots leave in lane j
the mask of routes to expert j, popcounts give the counts, and the masks fix the row order. `ids` are less the offset,
so foreign routes fall outside 0–63 ([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §6; *(field, E12)*).

```python
    mask = _wave_ballot_2((r < R) & (ids >= 0) & (ids < 64))  # ballot 1: the routes to an expert of this rank
    for bit in gl.static_range(6):  # ballots 2-7, one per bit of the expert id
        bits = _wave_ballot_2(ids & 1 << bit != 0)
        mask &= gl.where(expert[None, :] & 1 << bit != 0, bits, ~bits)  # lane j keeps the routes whose expert is j
```

### 4. SwiGLU and MXFP4 requantization in the gate-up epilogue (MM64-FP4, 4096 tokens)

`_activate_and_quantize` of `kernel_4.py` holds the same lines: a gate-up program owns full K for its gate and up
columns, so SwiGLU and requantization (`_quantize_groups_3`, the form of §8) run in its epilogue
([triton/moe](../triton/moe.md) §8). The two bf16 roundings are the kernel's; the reference stays fp32.

```python
    rounded = acc.to(gl.bfloat16).to(gl.float32)
    pairs = gl.permute(gl.reshape(rounded, (BM, 2, BN // 2)), (0, 2, 1))
    gate, up = gl.split(pairs)
    value = (gate * _sigmoid(gate) * up).to(gl.bfloat16)
```

### 5. Program 0 of the first launch writes what the next launch's atomics start from (MM256-FP4, 32 tokens)

`kernel_2.py`, `_prepare_3`: scratch comes from `torch.empty`, so program 0 zeroes `Counts` and `Total` and sets the
`Jobs` slots to −1 before the next launch's tickets (§10); then it goes on to its router tile.

```python
if pid == 0:  # one program of the first launch writes what the next launch's atomics start from
    expert = gl.arange(0, _next_power_of_2(max(E, MAX_JOBS)), layout=linear_layout)
    gl.store(Counts + expert, 0, expert < E)
    gl.store(Jobs + expert, -1, expert < MAX_JOBS)
    gl.store(Total, 0)
```

Not this: counters no launch of the call writes: a fold whose counters no graph node zeroed was wrong in 1999 of 1999
later replays at each of 9 sizes *(field, E17)*. [triton/authoring](../triton/authoring.md) §6.

### 6. A worst-case grid from shapes and an exit on the device's row count (MM256-FP4, 16384 tokens)

`kernel_1.py`, `_route_and_quantize`: the GEMM grids are sized from shapes for the worst case, since a replay keeps
the captured grid; on the device a gate-up program returns when its tile starts at or past `Total` (§1).

```python
capacity = (
    triton.cdiv(min(routes * block_m, routes + e * (block_m - 1)), block_m)
    * block_m
)
```

Not this: `torch.nonzero` or `.item()` to size the grid: each failed a capture *(field, E19)*.

### 7. The gate-up fold and the constants it is coupled to (MM256-FP4, 1 token)

`kernel_3.py`, the host's gate-up launch: several K chunks packed into the MFMA's 16 rows
([triton/gluon/mfma](../triton/gluon/mfma.md) §8), set per token count with the unroll and the scheduler attribute.
Change them together, from a combination that compiles elsewhere (here the 16-token branch).

```python
gate_fold = 4 if m <= 2 else 2 if m == 4 else 8 if m == 8 else 1
gate_unroll = 6 if m == 2 else 3
gate_attrs = (["amdgpu-sched-strategy", "iterative-ilp"],) if m <= 2 else ()
```

Not this: `FOLD` 1 in place of 4 at 1 token alone: every changed run crashed, exit −11, 4 of 4, and the launch compiled
alone segfaults in LLVM *(field, E21)*; fold 1 compiles with 1 warp, a 256-wide K tile, or without the attribute
*(field, E16)*. [triton/debugging](../triton/debugging.md) §6.

### 8. MXFP4 quantization of groups of 32 in registers (MM256-FP4, 64 tokens)

The group quantizer of the 64-token kernel (not carried); `x` fp32 (groups, 32). Ceil e8m0 from max / 6, multiply by
the reciprocal, NaN and ±0 to +0, `v_cvt_scalef32_pk_fp4_f32` packs two values a byte (RNE). In probe kernels 0 wrong
code or scale bytes on 100000 groups against a float64 model *(field, E22)*. `gl.split` needs each pair in one thread.

```python
peak = gl.max(gl.abs(x), 1)
ratio = gl.div_rn(peak, 6.0)
bits = ratio.to(gl.uint32, bitcast=True)
exponent = (bits >> 23 & 255).to(gl.int32) - 127 + (bits & 8388607 != 0)
exponent = gl.minimum(127, gl.maximum(-127, exponent))
scale = gl.exp2(exponent.to(gl.float32))
normalized = x * gl.div_rn(1.0, scale)[:, None]
normalized = gl.where((normalized == 0) | (normalized != normalized), 0.0, normalized)
even, odd = gl.split(gl.reshape(normalized, (x.shape[0], 16, 2)))
packed = gl.inline_asm_elementwise(
    "v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, 1.0 op_sel:[0,0,0]", constraints="=v,v,v",
    args=[even, odd], dtype=gl.uint32, is_pure=True, pack=1,
).to(gl.uint8)
return (packed, (exponent + 127).to(gl.uint8))
```

Not this: the asm result declared `dtype=gl.uint8`: with `pack=1` LLVM prints "could not allocate output register",
Triton raises nothing and the asm compiles to nothing; an unwritten output put every element over its bound
*(field, E9)*. [triton/numerics](../triton/numerics.md) §3.

### 9. A software e2m1 encoder: comparisons against the code midpoints (MM64-FP4, 128–256 tokens)

MM64-FP4/m128–m256 (not carried) encodes e2m1 in software; the other 22 kernels use §8's convert. Seven comparisons
count midpoints passed, alternating `>` and `>=` so ties go even; a NaN becomes code 0. The kernel measured 1.190 and
1.194 *(field, E4)*, the whole kernel's value.

```python
@gluon.jit
def _fp4_code(x):
    a = gl.abs(x)
    code = (a > 0.25).to(gl.uint8) + (a >= 0.75).to(gl.uint8)
    code += (a > 1.25).to(gl.uint8) + (a >= 1.75).to(gl.uint8)
    code += (a > 2.5).to(gl.uint8) + (a >= 3.5).to(gl.uint8)
    code += (a > 5.0).to(gl.uint8)
    return code | gl.where(x < 0, 8, 0).to(gl.uint8)
```

### 10. A ticket as the route's row in its expert's region, a job every 16th ticket (MM256-FP4, 32 tokens)

`kernel_2.py`, `_publish_routes`: at 32–256 tokens each expert owns a fixed region of the sorted buffer, so the row is
`expert · CAPACITY + ticket` with no scan; a ticket that is a multiple of 16 opens a job via a second relaxed atomic on
`Total` ([triton/numerics](../triton/numerics.md) §8).

```python
ticket = gl.atomic_add(Counts + experts, 1, valid, sem="relaxed")
gl.store(Sorted + experts * CAPACITY + ticket, row * TOPK + slot, valid)
new_job = valid & (ticket % 16 == 0)
```

Not this: `Counts` and `Total` left from the previous call: without a zeroing node the second replay's tickets started
at 4096 *(field, E2)*.

## Result

Speedup over the baseline, one run of the ruler per kernel ([triton/tuning](../triton/tuning.md) §1); 1.178 to 3.633
over the 30 sizes *(field, E23)*:

| Tokens | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 1024 | 2048 | 4096 | 6144 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MM256-FP4 *(field, E4)* | 3.444 | 3.309 | 2.549 | 1.977 | 1.595 | 1.179 | 1.230 | 1.210 | 1.178 | 1.352 | 1.272 | 1.261 | 1.415 | 1.423 | 1.389 |
| MM64-FP4, offset 192 *(field, E4)* | 3.633 | 2.797 | 2.554 | 2.113 | 1.555 | 1.231 | 1.275 | 1.190 | 1.194 | 1.252 | 1.318 | 1.590 | 1.689 | 1.735 | 1.619 |

Repeat runs moved a size's ratio 2% at the median, 6% at p90 *(field, E4)*: smaller gaps say nothing. Call times: MM64-FP4/m128–m256 at 256
tokens 103.6–105.4 µs, MM256-FP4/m8192 505.7–518.6 µs *(field, E5)*. With simulated routing MM256-FP4/m64 took
99.09–101.7 µs against 127.0–127.8 (1.249–1.285), touching 77.2% of the experts *(field, E24)*
([moe/grouped_measurement](../moe/grouped_measurement.md) §2).

## Evidence

- E1 [2026-11, CPU (target gfx950), Triton 3.8.0, N=1, each kernel's `run` replayed on the host with its launches recorded, no GPU] the baselines' calls: MiniMax-M2 routers `tgemm.mm` with the first operand cast to fp32, then `moe_fused_gate` and `fused_moe` at `per_1x32` (MXFP4)
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, runs on one GPU] repeated calls on the same inputs: the 31 bounded kernels with atomics byte-identical at every size in 10 runs; a 4096-program ticket kernel in a graph: second replay offset by 4096 without a zeroing node, identical with one (3 runs)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (graph replay, 1 GiB read flush, Kineto), speedup over the baseline of SGLang's path on aiter] MXFP4, 256 experts: 1 token 3.444, 2 3.309, 4, 8, 16 2.549, 1.977, 1.595 (MM256-FP4/m4–m16), 32 1.179, 64 1.230, 128 1.210, 256 1.178, 1024 1.352, 2048 1.272 and 4096 1.261 (MM256-FP4/m2048–m4096), 6144 1.415, 8192 1.423, 16384 1.389; MXFP4, 64 of 256 experts (expert_offset 192): 1 token 3.633 and 2 2.797 (MM64-FP4/m1–m2), 4 2.554, 8 2.113 and 16 1.555 (MM64-FP4/m8–m16), 32 1.231 and 64 1.275 (MM64-FP4/m32–m64), 128 1.190 and 256 1.194 (MM64-FP4/m128–m256), 1024 1.252, 2048 1.318, 4096 1.590, 6144 1.689, 8192 1.735, 16384 1.619; each implementation's value from one run; over repeat runs of the ruler on unchanged sources, the ratios at the same size differ by 2.03 % at the median, 6.2 % at p90 (1716 pairs at 170 sizes)
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (the implementations' call times N=4, the top-k probes N=3), one GPU: launch traces with torch.profiler, the ruler's timer (Kineto)] call times of the unchanged implementations, mean of 2 measurements, 4 runs: MM64-FP4/m128–m256 at 256 103.6–105.4 µs, MM256-FP4/m8192 at 8192 505.7–518.6 µs; MM64-FP4/m8–m16 at 2 tokens keeps 8 through its id tie rule, at 8 tokens selects 9 on a tied 8th and 9th (16 tokens not run)
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, test kernels and copies of the implementations' code on one GPU] a MM256-FP4/m64-form copy at 256 tokens: over 20 runs the tickets differ in 19 while the slot-order combine keeps one bit pattern (a float `atomic_add` in arrival order gives 20); 1000 programs of 8 ids in a 64-lane layout leave every counter at 1000; an MM64-FP4/m1024 copy storing only the rows with a local route: 239616 non-finite mismatches in `out`; a MM256-FP4/m64 copy without its fill of `Sorted`: crashes, exit −6
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 sessions, 4 alternated rounds per arm, the ruler, one GPU] MM256-FP4/m8192 at 8192 tokens gate-up `waves_per_eu` 3 → 0: 1.442 → 1.443 (515.56 → 514.69 µs) in the first session, 1.441 → 1.440 (510.9 → 511.8 µs) in the second; MM256-FP4/m1 K fold 4 → 1 alone: every changed run crashed (exit −11)
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler, 4 alternated rounds per arm, A/A controls; reuse classified from the schedule and the measured routing] `.cg` on the weight loads against none: faster in every pair at MM64-FP4/m128–m256 (read once) at 128 and 256 tokens; without `.cg` faster in every pair at MM256-FP4/m16384 (re-read), 17%; A/A offsets within 0.37%; every arm accurate
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the bound formulas applied to built outputs, or the accuracy check run on a library kernel and on an edited copy] MXFP4 round trip (ceil e8m0, RNE e2m1) of both expert-GEMM inputs inside the reference: MiniMax-M2 13.18 dB at 128 tokens; an unwritten output: fraction over the bound 1 at peak 128
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one call per size with its device launches recorded by the profiler] MiniMax-M2 MXFP4: 3 launches at the 10 sizes of 1–16 tokens, the last a down with the weighted combine, the router over K = 3072 in every kernel but MM256-FP4 for 4–16 tokens; 5 at 32–256 tokens; 6–8 at 1024–16384, the down one design in every MM256-FP4 kernel but the one for 2048–4096 tokens
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one input set per size, the router projection sampled against `math.fsum`, its ISA read; not timed] MXFP4 1–16 tokens 10 sizes / 492 comparisons, 1024–16384 12 / 912, all within tolerance; no MFMA in the routers at 1–16 tokens; bf16 MFMA in the MM64-FP4 kernels for 2048–16384 tokens, fp32 MFMA in every other router above 16 tokens
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, every kernel built and run once, the cached `.amdgcn` and `.json` read] 183 compiled MiniMax-M2 MXFP4 kernels: `num_warps` 1 (35), 2 (7), 4 (139), 8 (2); VGPR 9–244, no AGPRs; LDS 0–35 KiB; no spills; MM64-FP4 at 2048, 4096, 6144, 8192, 16384 tokens: 0 atomic instructions, popcounts (`s_bcnt`) 4, 2, 4, 8, 8
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, each kernel captured into a CUDA graph, replayed and checked for accuracy; eager launches recorded] MM256-FP4 for 16384, 8192 and 2048–4096 tokens: captured graphs replayed with new inputs, accurate; eager grids identical at two input sets, 6 launches each; other routings, worst-case sizing and the device early exit not tested
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per input, complete router logits against a GPU fp32 matmul and an fp64 matmul] MM64-FP4 at 2048 and 4096 tokens and MM256-FP4 at 1024, 4 distributions × 8 seeds: L2 error no larger than the fp32 matmul's in 96 of 96, max-abs in 93
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per input, as in E14] 13 router branches, a seed-0 random and a cancellation input each (26 inputs): error no larger than the fp32 matmul's in L2 on 25 (the cancellation input of MM256-FP4 for 6144 tokens 1.0000934×), in max-abs on 23; two residual inputs (MM64-FP4 at 6144 and 8192 tokens): the fp64 correction ran, error 0 on both
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compile only: `triton.compile` for gfx950 without a GPU] MM256-FP4/m1's gate-up at 1 token: K fold 4 compiles; K fold 1 with 4 warps and K tile 128 kills the compiling process with SIGSEGV; K fold 1 compiles with 1 warp, with 4 warps and K tile 256, or without `llvm_fn_attrs`; `gl.associative_scan` on the `SliceLayout` of MM256-FP4/m16384's scatter prefix fails to lower ("TODO: unsupported scan layout") and compiles after a `convert_layout` to a 1-D blocked layout, equal to `torch.cumsum`
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, Gluon fold kernels in CUDA graphs over 4–8 XCDs] counters zeroed by an earlier node: 2000 of 2000 replays right at each size; without a reset, 1999 of 1999 later replays wrong, at each of 9 sizes (Gluon fold probes)
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, `torch.cuda.graph` captures of single torch calls with `capture_error_mode="global"`] `.item()`, `torch.nonzero` and six other synchronizing or data-dependent calls, each called alone on a CUDA tensor after one eager call, failed the capture (in no kernel's launch code)
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler on one GPU, a copy with one change alternated with the unchanged kernel, 4 runs each; offline compiles for gfx950 of the crashing launch] MM256-FP4 at 1 token with its gate-up fold 4 → 1: the child process exited with code −11, in 4 of 4; the unchanged kernel passed 4 of 4; that FOLD = 1 launch compiled alone without a GPU segfaulted in `make_amdgcn` (2 of 2) and compiled without `llvm_fn_attrs` (2 of 2)
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, probe kernels on one GPU, against a float64 model] the recipe of §8 on 100000 groups (randn · 2^k, k from −100 to 100, tie rows): 0 wrong code and scale bytes against ceil e8m0 + RNE e2m1; `v_cvt_scalef32_pk_fp4_f32` with S2 = 1.0: 0 mismatches over 73347 pairs against ties-to-even (probe kernels, not library kernels)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, stored speedup against the op's baseline] MiniMax-M2 MXFP4 MoE, both in one run: lowest 1.178 at MM256-FP4 (intermediate dim 512), 256 tokens, highest 3.633 at MM64-FP4 (intermediate dim 1536), 1 token
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the ruler twice per run; routing simulated from the workload's router distribution and bias] MiniMax MXFP4, 256 experts, at 64 tokens: experts touched per call 77.19% on average; call 99.09–101.7 µs against the baseline's 127.0–127.8 µs (speedup 1.249–1.285)
- S1 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/LoadStoreOpToLLVM.cpp:2278 the redundant-thread predicate of an atomic, ANDed into its mask at :2338; `acq_rel`, the default of `atomic_add` (python/triton/language/core.py:2731), makes the backend insert buffer invalidates and L2 write-backs (:2354)
