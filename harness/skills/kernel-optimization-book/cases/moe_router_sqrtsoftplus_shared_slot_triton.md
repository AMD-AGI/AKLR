---
title: "MoE routing by sqrt(softplus) scores with the shared expert appended, in one plain-Triton launch (SGLang's `select_experts` on aiter's `topk_gating`): 128 experts with 3 routed slots or 384 with 6, plus one shared, bf16 logits and bias — a wave per token: aiter's sorting network in each lane, a k-way merge over the lanes, one store of each output"
kind: case
ops: [topk, moe]
dtypes: [bf16, fp32]
regimes: ["tokens 5-320 (128 experts, 3 routed + 1 shared)", "tokens 72-24455 (384 experts, 6 routed + 1 shared)"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, which are the ones stored with the kernels, one run per kernel; the rest is read from the kernel's source"
measured:
  - {metric: "speedup over aiter's `topk_gating` followed by SGLang's Triton kernel that appends the shared expert, as stored with the kernel, one run", value: "1.943 (40 tokens) to 2.048 (10) over 28 sizes; kernel time 4.4–4.68 µs at every size", gpu: MI355X, workload: "128 experts, 3 routed slots and 1 shared, renormalized, 5–320 tokens", date: "2026-12"}
  - {metric: "speedup over the same two calls, as stored with the kernel, one run", value: "2.447–2.841 at 72–2048 tokens; 2.015–2.467 at 2061–4096; 1.7–2.043 at 4157–8171; 1.749, 1.873, 1.71, 1.59, 1.542 at 8197, 8646, 11063, 15976, 24455; kernel time 4.36–26.0 µs", gpu: MI355X, workload: "384 experts, 6 routed slots and 1 shared, renormalized, 210 token counts from 72 to 24455", date: "2026-12"}
---

# MoE routing by sqrt(softplus) scores with the shared expert appended, in one plain-Triton launch

One `@triton.jit` kernel for the routing step of a MoE layer whose shared expert travels with the routed ones:
per token, the best experts by sqrt(softplus(logit)) + bias, their renormalized weights, and after them a column
for the shared expert. The path it replaces is two calls, aiter's top-k and then a kernel that appends the shared
column; the kernel does both in one launch of one wave per token, and by its docstring its result equals the two
calls' bit for bit, tie order included. The same source text is delivered for 128 and for 384 experts. Why plain
Triton fits a kernel with no matrix instruction: [triton/authoring](../triton/authoring.md) §2. A top-k by
sigmoid + bias in FlyDSL, 16 of 896, is [cases/biased_topk_eager_host_time](biased_topk_eager_host_time.md); a
router that also runs the projection is [cases/moe_router_experts_gluon_dim4096](moe_router_experts_gluon_dim4096.md).

The kernels this page describes are written whole under `sources/moe_router_sqrtsoftplus_shared_slot_triton/` from the delivered files
(CONTRIBUTING.md § Code):

| File under `sources/moe_router_sqrtsoftplus_shared_slot_triton/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Triton, routing by sqrt(softplus) + bias with shared columns: one wave per token, 1, 2, 4 or 6 experts a lane sorted by aiter's network, then a k-way merge; delivered for 128 experts (5–320 tokens) and 384 (72–24455) | 278 |

## Applies when

- **Op.** Per token: the score of expert e is s = sqrt(softplus(logit)) in fp32, with softplus(x) = x past 20 and
  +∞ clamped to the largest float; the key is s + bias. The routed slots take the experts with the largest keys,
  in the order aiter's kernel ranks them (§ Mechanism); a slot's weight is s without the bias, divided by the sum
  of the routed weights (floored at 1e-20) when `renormalize` is set, times `routed_scaling_factor`. Then one
  column per shared expert: id `experts + s`, weight `shared_scale`. With `num_token_non_padded` given, rows at
  or past it keep the shared ids and take routed ids 0 and weights 0.
- **Operands.** `router_logits` bf16 (tokens, experts), `correction_bias` bf16 (experts); `topk_weights` fp32 and
  `topk_ids` int32, both (tokens, slots). Delivered: 128 experts with 4 slots and 384 with 7, one shared expert,
  renormalized, no padding argument; `routed_scaling_factor` 1.5 and `shared_scale` 1.0 at every stored size.
- **Path replaced, and the baseline.** SGLang's `select_experts` on ROCm with aiter. The baseline is what it runs:
  aiter's `topk_gating` with `score_func` sqrtsoftplus into two temporaries, then SGLang's Triton kernel that
  appends the shared columns, one program per token.
- **Sizes.** 128 experts: 28 token counts, 5–320. 384 experts: 210 token counts, 72–24455.
- **Accuracy.** `bitwise`: every run on the same inputs gives the same bytes; the kernel has no atomics and each
  token's outputs are stored by its own wave. The ids are held exact, the weights to atol = rtol = 1e-4. Distinct
  bf16 logits can round to one fp32 score, so the order of equal keys is part of the op.

## Counter-signals

- **At 128 experts the stored time is the launch.** All 28 sizes store 4.4–4.68 µs *(field, E1)*, where the
  earlier tracer the values were stored on, reading about 4 µs for the shortest kernel, puts one launch
  ([pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)); the 1.943–2.048 is what one launch
  against the baseline's two calls reads on such a timer. The tracer since it signals only the timed kernels no
  longer holds such sizes at about 4 µs (its floor about 2.2 µs and more by the grid, E9, E10 there). Nothing above 320 tokens is stored at 128 experts.
- **At 384 experts the speedup falls with the token count**, from 2.447–2.841 up to 2048 tokens to 1.7–2.043 at
  4157–8171 and 1.542 at 24455, the lowest stored *(field, E2)*. The grid is one one-wave program per token, 24455
  at that size, each running the whole unrolled merge.
- **Expert counts other than 64, 128, 256 and 384 are not served and not rejected.** The lane holds
  `experts // 64` slots and the sorting network is written out for 2, 4 and 6 of them; `run` checks only for
  zero tokens. For 192 or 320 experts no branch sorts the lane and the fourth or sixth load reads past the row
  (read from the source; not run). 64 and 256 experts are written and were not delivered or timed.
- **Both outputs are addressed with the ids' row stride.** The store offset is `row * topk_ids.stride(0) + lane`
  for the weights too; outputs of different strides need a second offset.
- **Written and not exercised by a stored size:** the padded-row mask (no delivery passes
  `num_token_non_padded`), `renormalize` off, more than one row a program (`ROWS` is a constexpr that `run` sets
  to 1), fp32 logits or bias.
- **A binary per (experts per lane, routed slots, shared slots, renormalize, padding).** They are constexprs and
  the merge loop is unrolled over the routed slots; the first call of a new combination compiles
  ([triton/authoring](../triton/authoring.md) §5).

## Mechanism

One launch: grid (tokens), `num_warps` 1, so a program is one 64-lane wave and owns one token.

- **Load and score.** Lane l loads the logits and biases of experts l, l + 64, …, one per slot (2 slots at 128
  experts, 6 at 384), converts them to fp32 and scores them: `exp2(x · log2 e)`, `log2(1 + ·) · ln 2`, a
  correctly rounded `sqrt_rn`. A NaN score weighs 0, and a NaN key becomes −∞ so that it cannot win.
- **Sort inside the lane.** The lane's slots go through aiter's sorting network for that slot count (1 comparator
  for 2 slots, 5 for 4, 12 for 6), each a compare-and-swap of (key, score, id) that swaps only on a strictly
  smaller key, so equal keys keep the network's order.
- **Merge over the lanes** (entry 1). Keys become order-preserving int32, each slot carries a tag
  `lane << 9 | id`, and each round takes the maximum head over the 64 lanes, then the minimum tag among the lanes
  holding it: the lowest lane wins a tie. Only the winner pops: its slots shift up and the last refills with −∞.
  The winner's unbiased score is read as a masked sum over the lanes, exact because one lane wins, and added to
  the running total in round order. Round k's id and weight are kept in lane k.
- **Weights.** `routed_scaling_factor / max(total, 1e-20)` with a correctly rounded `div_rn`, times each kept
  score.
- **Shared columns, padding, store** (entry 2). Lanes past the routed slots take `shared_scale` and
  `experts + lane − routed`; the padding mask is applied in registers; one masked store per output writes lanes
  0 to slots − 1.

**What is taken from the call, what is written in** (read from the source; no port was made or timed). From the
call: tokens (the grid and a runtime bound, not specialized), experts per lane, routed and shared slot counts,
`renormalize`, whether padding is passed, the logits' row stride. Written in: 64 lanes a wave, the networks for
2, 4 and 6 slots a lane, six slot variables (384 experts at most), a 9-bit id in the tag (ids below 512), the
kept result in lanes 0–63 (64 slots a row at most), a unit column stride, a bias always present.

- **More experts.** Past 384, add slot variables, the load, aiter's network for the new count and the shift
  chain of the merge; past 512, widen the tag's id field.
- **Another score.** `_score` alone changes; the order of equal keys still has to be the replaced path's.
- **More tokens per program.** `ROWS` rows share a program as a [ROWS, 64] block; `run` passes 1 and no other
  value was run.

## Code

### 1. One merge round: the largest head, the lowest lane among equals, only the winner pops

`v0`, `t0`, `o0` are each lane's head key (as int32), tag and unbiased score; `v1`… the slots behind it, `vx`,
`tx` the exhausted sentinel, `EPT` the experts per lane. The shifts of the deeper slots follow the same pattern.

```python
for k in tl.static_range(TOPK):
    m = tl.max(v0, axis=1)[:, None]                                          # [ROWS, 1]
    tmin = tl.min(tl.where(v0 == m, t0, 0x7FFFFFFF), axis=1)[:, None]        # lowest lane
    win_idx = tmin & 511
    i_won = (t0 == tmin) & (cursor < EPT)
    my_orig = tl.where(i_won, o0, 0.0)
    cursor = cursor + i_won.to(tl.int32)
    if EPT == 1:
        v0 = tl.where(i_won, vx, v0)
        t0 = tl.where(i_won, tx, t0)
    else:
        v0 = tl.where(i_won, v1, v0)
        t0 = tl.where(i_won, t1, t0)
        o0 = tl.where(i_won, o1, o0)
```

Slots 1 to 5 shift up the same way, the last one refilling with the sentinel; the round then ends:

```python
    sel_idx = tl.where(lane == k, win_idx, sel_idx)
    # at most one lane won (unique idx): the lane sum is exactly the winner's weight
    w = tl.sum(my_orig, axis=1)                                              # [ROWS]
    total = total + w                                                        # sequential fp32
    sel_w = tl.where(lane == k, w[:, None], sel_w)
```

### 2. Renormalize, then the shared columns and the padding mask in registers before the two stores

`E` is the expert count, `rmask` the row bound, `stride_om` the ids' row stride.

```python
rsf = tl.zeros([ROWS], dtype=tl.float32) + routed_scaling_factor
if RENORM:
    scale = tl.div_rn(rsf, tl.maximum(total, 1e-20))
else:
    scale = rsf
weights = sel_w * scale[:, None]
ids = sel_idx

# ---- fused_append_shared_experts(scale_factor=shared_scale, N=E[, num_token_non_padded])
is_shared = lane >= TOPK
weights = tl.where(is_shared, shared_scale, weights)
ids = tl.where(is_shared, E + lane - TOPK, ids)
if HAS_PADDING:
    n_real = tl.load(ntnp_ptr)
    pad = rows2 >= n_real
    ids = tl.where(pad & (lane < TOPK), 0, ids)
    weights = tl.where(pad, 0.0, weights)
out_mask = rmask & (lane < TOPK + NUM_SHARED)
ooff = rows2.to(tl.int64) * stride_om + lane
tl.store(weights_ptr + ooff, weights, mask=out_mask)
tl.store(ids_ptr + ooff, ids, mask=out_mask)
```

### 3. The score and the launch

```python
@triton.jit
def _score(x):
    # aiter compute_score<SQRTSOFTPLUS>: +inf clamps to FLT_MAX, NaN passes, sqrt correctly rounded
    x = tl.where(x > _FLT_MAX, _FLT_MAX, x)
    t = tl.exp2(x * _LOG2_E)
    sp = tl.where(x > 20.0, x, tl.log2(1.0 + t) * _LN_2)
    return tl.sqrt_rn(sp)
```

```python
_fused_router_gate_kernel[(n_tokens,)](
    router_logits,
    correction_bias,
    topk_weights,
    topk_ids,
    num_token_non_padded if has_padding else topk_ids,
    n_tokens,
    router_logits.stride(0),
    topk_ids.stride(0),
    float(routed_scaling_factor),
    float(shared_scale),
    EPT=n_experts // 64,
    TOPK=topk_ids.shape[1] - n_shared,
    NUM_SHARED=n_shared,
    ROWS=1,
    HAS_BIAS=True,
    RENORM=bool(renormalize),
    HAS_PADDING=has_padding,
    num_warps=1,
)
```

## Result

Speedups are the time of the baseline's two calls over the kernel's, per size, as stored with each kernel: one
run per kernel, the ruler's settings not stored. A range is over the sizes of its row.

| Experts, routed + shared slots | Tokens | Sizes | Stored speedup | Kernel, µs |
|---|---|---|---|---|
| 128, 3 + 1 *(field, E1)* | 5–320 | 28 | 1.943–2.048 | 4.4–4.68 |
| 384, 6 + 1 *(field, E2)* | 72–312 | 20 | 2.561–2.667 | 4.36–4.49 |
| | 336–1024 | 18 | 2.673–2.806 | 4.45–4.65 |
| | 1042–2048 | 16 | 2.447–2.841 | 4.63–5.51 |
| | 2061–4096 | 76 | 2.015–2.467 | 5.51–7.54 |
| | 4157–8171 | 75 | 1.7–2.043 | 7.51–10.8 |
| | 8197, 8646, 11063, 15976 | 4 | 1.749, 1.873, 1.71, 1.59 | 11.2, 11.6, 13.8, 18.4 |
| | 24455 | 1 | 1.542 | 26.0 |

No stored size is under 1.05. Not timed: eager calls, 64 or 256 experts, the paths § Counter-signals lists.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, the speedup over the baseline and the kernel time stored with the kernel as of this month, one run; the ruler's settings are not stored with the values] 128 experts, 3 routed slots and 1 shared, bf16 logits and bias, renormalized, `routed_scaling_factor` 1.5, `shared_scale` 1.0, no padding argument, baseline aiter's `topk_gating` (sqrtsoftplus) then SGLang's Triton append of the shared columns; 28 token counts from 5 to 320 (every 5 to 40, every 10 to 160, every 20 to 320): speedup 1.943 (40 tokens) to 2.048 (10), kernel 4.4–4.68 µs; the accuracy check stored as passed at all 28
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later as the kernel requires (the version of the run is not recorded), N=1, as E1] 384 experts, 6 routed slots and 1 shared, the scalars and baseline of E1; 210 token counts from 72 to 24455; speedup (kernel µs) by tokens: 72–312 (20 sizes) 2.561–2.667 (4.36–4.49); 336–1024 (18) 2.673–2.806 (4.45–4.65); 1042–2048 (16) 2.447–2.841 (4.63–5.51), the 2.447 at 1920; 2061–4096 (76) 2.015–2.467 (5.51–7.54); 4157–8171 (75) 1.7–2.043 (7.51–10.8); 8197: 1.749 (11.2); 8646: 1.873 (11.6); 11063: 1.71 (13.8); 15976: 1.59 (18.4); 24455: 1.542 (26.0); the accuracy check stored as passed at all 210
