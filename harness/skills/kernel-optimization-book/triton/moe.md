---
title: "Whole MoE layers in Gluon on gfx950: decomposition by token count, routing, sorting, expert GEMMs, combine"
kind: topic
ops: [moe, fused_moe, grouped_gemm]
dtypes: [mxfp4, fp8, bf16]
regimes: ["tokens 1-16", "tokens 32-256", "tokens 1024-16384", sorted-tokens]
gens: [gfx950]
triton: 3.8.0
sources:
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim3072.md
  - cases/fp8_moe_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim6144_experts160.md
  - cases/fp8_moe_gluon_dim7168.md
  - cases/moe_router_experts_gluon_dim4096.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_gluon_dim3072.md
  - cases/mxfp4_moe_gluon_dim4096.md
  - cases/mxfp4_moe_gluon_dim6144.md
---

# Whole MoE layers in Gluon (gfx950)

How Gluon kernels compute a rank's router-and-expert portion of a SGLang MoE layer call in a few launches, and which
design to copy at which token count: the Triton side of [../moe/INDEX.md](../moe/INDEX.md), whose MoE-kernel numbers
are FlyDSL's unless it names another language. The numbers here are these Gluon kernels' on MI355X. *The ruler's
timer* is the ruler's per-call time ([tuning.md](tuning.md) §1), which holds every short kernel at its floor
([../pitfalls/profiled_timer_floor.md](../pitfalls/profiled_timer_floor.md)): about 4 µs in these runs (Kineto); since
the timer signals only the timed kernels, about 2.2 µs for a one-workgroup empty kernel, rising with the grid (that
page's E9, E10); *replay time* is a bare graph replay's.
The page covers 65 implementations of the library, each a host function that launches a few Gluon kernels
([kernels/kernel_library.md](kernels/kernel_library.md) §1, §7–§10), and quotes each one's speedup, the ruler's
stored value for one size against SGLang's path on aiter *(field, E1)*. m is a call's token count, a route one
(token, expert) pair. DS256 and DS512 are DeepSeek on a rank of that intermediate dimension; MM256-FP8, MM64-FP8,
MM256-FP4 and MM64-FP4 MiniMax on a rank that holds that many of its experts, with FP8 or MXFP4 weights; Q2-RE, Q2-R
and Q2-E Qwen2's router+experts, router and experts. DS256/m2 is DS256 at m = 2; DS256/m8–m16 is one implementation
built for several token counts.

## Route here when

- You write a fused Gluon replacement for an SGLang MoE layer, decide its launches per token count (§2), write its
  expert GEMMs as a grouped GEMM (§4, §6, §7, §9), or port a `../moe/` mechanism (tickets, job lists, recomputed top-k).
- A constant change in one of these kernels fails to compile or crashes, or a knob does nothing (§12).

## 1. The layers and what they replace

| Layer | Replaces (SGLang 0.5.22) | Op, rank | Token counts | Implementations | Launches per call (≤ 16, 32–256, ≥ 1024 tokens) *(field, E11)* |
|---|---|---|---|---|---|
| DeepSeek-V2 | `DeepseekV2MoE.forward_normal` | router, top-k and MXFP4 experts, the shared one last; rank intermediate dimension 256 (DS256) | 1, 2, 4, 8, 16, 32, 128, 256, 1024, 2048, 3072, 4096, 4192 | 9 | 3–4, 5, 6 |
| | | the same op, rank intermediate dimension 512 (DS512) | 1, 2, 4, 8, 16, 256, 1024, 2048, 3072, 4096, 4192 | 10 | 3–4 (5 at 16), 6, 6 |
| MiniMax-M2 | `MiniMaxM2MoE.forward_normal` | router, top-k and FP8 experts; all 256 experts on the rank, intermediate dimension 384 (MM256-FP8) | 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 2048, 4096, 8192, 16384 | 5 | 3, 5–6, 6–7 |
| | | the same, 64 of the experts on the rank, intermediate dimension 1536 (MM64-FP8) | same 14 | 4 | 4 (6 at 8–16), 5–6, 8 |
| | | router, top-k and MXFP4 experts; all 256 experts on the rank, intermediate dimension 512 (MM256-FP4) | 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 2048, 4096, 6144, 8192, 16384 | 12 | 3, 5, 6 |
| | | the same, 64 of the experts on the rank, intermediate dimension 1536 (MM64-FP4) | same 15 | 11 | 3, 5, 7–8 |
| Qwen2-MoE | `Qwen2MoeSparseMoeBlock._forward_router_experts` | router and FP8 experts in one op, intermediate dimension 256 (Q2-RE) | 1, 2, 4, 32 | 4 | 4, 7 |
| | | the router alone (Q2-R) | 8, 16, 64, 128, 256, 2232, 4096 | 7 | 2 |
| | | the FP8 experts alone (Q2-E) | 8, 64, 128 | 3 | 3, 5 |

- **Terms.** A route's *slot* is its place 0 … k−1 in its token's top-k (the kernels' `rank`; DeepSeek's shared
  expert is slot 8, Qwen2's slot 10); an expert's global *id* indexes the router, its local `w1` (W13) index is
  `id - expert_offset`; a route's place in the sorted buffer is its *row*; a *rank* is an expert-parallel rank.
- **Shapes and weights.** DeepSeek (model dim 6144): 256 routed experts, top-8 by sigmoid(bf16 logit) + correction
  bias, each route weighed by its unbiased sigmoid, renormalized over the 8, times `routed_scaling_factor` 2.5 (the
  bias only selects); the shared expert, id 256, is a ninth route at weight 1; MXFP4 weights, fp32 activations in the
  reference (quantizing them to MXFP4 moves `out` by rel L2 0.21 *(field, E4)*). MiniMax (3072): 256 experts, fp32
  router weight, top-8 by sigmoid + bias, weighed by the unbiased sigmoids renormalized to sum 1 (no factor, no shared
  expert). Qwen2 (4096): 512 experts, top-10 by bf16 logit, the lower id first on a tie, weighed by the softmax of the
  10 chosen logits; the shared expert, id 512, by sigmoid(hidden · `shared_gate_weight`); fp8 weights, 128 × 128
  block scales.
- **The 64-expert ranks** (MM64-FP8, MM64-FP4) hold 64 of MiniMax's 256 experts; `out` is the rank's share: top-k
  over all 256, weights normalized over all 8 routes, the routes outside `expert_offset` … `expert_offset` + 63 adding
  nothing. `expert_offset` is 192 in every timed workload but 0 in most accuracy inputs: take it from the call's
  arguments ([authoring.md](authoring.md) §5).
- **What they beat.** Each baseline reconstructs SGLang's aiter path (MiniMax's does not replay SGLang's
  process-wide small-batch sort patch): a router GEMM, a top-k kernel, the
  shared-expert append and aiter's `fused_moe`; for Qwen2 SGLang's gfx950 small-M router and MoE kernels where they
  accept the call. Not covered: all-to-all backends, EPLB, deterministic inference.
- **One implementation per token count or a few neighbours.** The configuration is a Python function of m (a
  constexpr in 335 of 471 launches): each token count compiles its own binaries on its first call *(field, E11)*
  ([tuning.md](tuning.md) §14). Q2-E/m8, Q2-E/m64 and Q2-E/m128 assert their one token count; the others keep
  branches for other counts (§12).
- **All 65 are held to an output bound, not to bitwise equality** (the MoE `out` uses SQNR; Qwen2's router weights a
  tolerance bound, its ids must match exactly; [numerics.md](numerics.md) §1, §8); atomics place routes, sums run in
  a fixed order (§6, §10).

## 2. Pick the decomposition by token count

Gluon has no grid barrier (`gl.barrier()` synchronizes one CTA, S24) and no kernel of the library uses cooperative
launch (S23). Ending a launch need not be the cost: on toy kernels (256 experts, H 6144) two launches for logits
before top-k took 0.26–0.51× the replay time of a last-arriving program doing top-k, while for counts before rows a
last arriver scanning 256 counts beat two launches at m = 1, 2 (two launches 1.16× its replay time; at m = 16 the two timers disagreed); one run. A
cooperative
counter barrier took 2.1–6.8× the two-launch replay time *(field, E12)*. The decompositions below are what the
measured implementations do:

| Tokens | One program does | Launch sequence of one implementation *(field, E11)* | Speedups over the baseline, DeepSeek and MiniMax |
|---|---|---|---|
| ≤ 16 | one route × one column tile (× one K split), no sort; at 8–16 tokens some run one local expert × one column tile over all its tokens (§4.1) | DS256/m2: router and quantization → selection and gate-up (the routed programs recompute their expert, §4.1) → activation and requantization → down and weighted combine | 1.097–4.115 over 30 sizes *(field, E1)* |
| 32–256 | one expert job × one column tile, 16–128-row bodies | DS256/m256: router → selection (top-8, atomic tickets) → gate-up (jobs derived, §4.2) → down → fixed-order reduce | 1.030–1.275 over 20 sizes *(field, E1)* |
| ≥ 1024 | one tile of a sorted, padded expert segment × one column tile: 64 or 128 rows (MiniMax), or 16–256 rows picked per tile at run time (DeepSeek, §7); all 32 sizes sort before the gate-up *(field, E11)* | MM256-FP4/m16384: router → selection (top-8 + tickets) → scatter (rows + hidden quantization) → gate-up → down → combine | 1.152–1.785 over 32 sizes *(field, E1)* |

These token counts set no boundary in routes per expert r = m·k/E, neither between the designs nor for another E or
top-k: a census of 89 sizes did
not classify the job forms *(field, E15)*.

- **≤ 16 tokens: fusions are candidates, measure the whole call.** In a toy top-4-of-32 MoE each fusion alone (top-k
  recomputed in the consumers, SwiGLU in the gate-up epilogue, down+combine) saved 3.30–4.64 µs on the ruler's timer,
  all three together took 0.667–0.751× the replay time of none *(field, E4)*. On synthetic fp8 VALU shapes (256
  experts, top-8, m = 1–16) SwiGLU and 1×128 requantization in a full-K gate-up epilogue saved 1.76–2.76 µs replayed
  against a separate activation launch but lost to the unfused K-split design, and all three fusions took 1.08–2.30×
  that design's replay time (one run; MXFP4 MFMA kernels not timed this way) *(field, E13)*.
- **32–256 tokens: group routes per expert.** Take a relaxed atomic ticket per route in the selection launch and
  either open a job every 16 (or BM) tickets there or let each GEMM program derive its job from the counts (§6,
  §4.2); sum the routes in a separate fixed-order launch *(field, E4)*. Uniform top-8-of-256 routing touches about
  64 % of the experts at 32 tokens and 98 % from 128 (estimated, 1 − (31/32)^m).
- **≥ 1024 tokens: a sorted grouped GEMM.** Counting sort into tile-padded segments (DeepSeek: variable-height tails,
  tallest first), a down GEMM that reuses one operand across tiles, a fixed-order combine (§6, §7, §9, §10).
- **Price the size before you design.** A launch costs about 2.2 µs on the ruler's timer for a one-workgroup empty
  kernel, more for larger grids (`../pitfalls/profiled_timer_floor.md` E9, E10; about 4 µs in these runs), about 1.8 µs per
  extra kernel replayed *(field, E11)* ([authoring.md](authoring.md) §7; FlyDSL: `../moe/few_tokens.md` §1–2). DS256/m2
  at 2 tokens reads about 42 MB, a 6–7 µs stream (estimated), yet took 19.06–19.61 µs in 4 launches *(field, E11)*
  against these runs' 4.03–4.07 µs launch floor *(field, E10)*, which fits a launch or latency cost but does not isolate it. At 256 tokens DS512/m256 reads about 1.29 GB in 225.5–236.8 µs, about 80–95 % of the
  stream rate (estimated), little left over a stream the baseline pays too *(field, E11)*. At thousands of tokens
  price each stage: at MM256-FP4/m8192 the fp32 router (82 µs on fp32 MFMAs, 16 µs as three bf16 MFMAs, §5.1) and the
  403 MB bf16 route-row round trip (118–134 µs) each exceed the expert GEMMs' 66 µs MFMA floor (all estimated at the
  rates of [tuning.md](tuning.md) §13).

## 3. Put independent work in one grid

When two phases read only call inputs, they can share a program-id-role grid; the scalar role test is uniform. A toy
router GEMV beside an elementwise phase in one grid took 0.495–0.506× the time of two launches on the ruler's timer,
but not in every replay run (1.154× in one) *(field, E10)*. DS256/m1 runs its router tiles beside 24 programs that
quantize the token to MXFP4 ([cases/mxfp4_moe_gluon_dim6144](../cases/mxfp4_moe_gluon_dim6144.md) §2); others select
beside the gate-up (DS256/m2), sort in one CTA beside quantizing ones (Q2-E/m128), or zero counters and fill
sentinels in the router launch (MM256-FP4/m16384).
- One binary serves every role, so a cheap role gets the heavy role's register allocation: a streaming role compiled
  at 256 VGPRs instead of 16 still took 0.966–0.974× the standalone stream's time, the heavy role not executed
  (latency- or compute-bound cheap roles not measured) *(field, E3, E10)*.
- DeepSeek quantizes the token twice, once per exponent rule (routed, shared): [numerics.md](numerics.md) §3.

## 4. Drop a launch by recomputing its result

Recomputing a small decision is a candidate, not a rule: in the toy MoE of §2, with the other two fusions in both arms,
recomputing top-k saved 2.89–3.87 µs on the ruler's timer *(field, E10)*; on the synthetic fp8 shapes recomputing in every consumer was slower on both
timers, and only in the gate-up it helped at two sizes within A/A noise *(field, E13)*.

### 4.1 Top-k in every gate-up program (≤ 16 tokens)

At 1 token DS256/m1 runs 1153 programs in its selection and gate-up launch: program 0 publishes `Ids`/`Weights` for
the down launch, the 1024 routed-route programs (8 routes × 4 K splits × 32 column tiles) each recompute their
route's expert, the 128 shared-expert ones take id 256. A recomputing program sums the router's 12 fp32 split
partials in split order, rounds once to bf16 (the reference's rounding point, §5), adds the bias to the sigmoid and
runs slot + 1 elections ([cases/mxfp4_moe_gluon_dim6144](../cases/mxfp4_moe_gluon_dim6144.md) §3; the ballot
election `_elect_rank` is §5.3, a written-out one [gluon/wave_ops.md](gluon/wave_ops.md) §6.2).

- **Cost and order.** A program pays slot + 1 rounds; DS256/m1 maps job j to slot `7 - j` so the costliest start
  first. No measurement compares orders.
- **Where.** DeepSeek and MiniMax at 1–16 tokens, Qwen2 router+experts at 1–4. At 8–16 tokens MM64-FP4 runs one
  program per local expert that keeps the tokens for which fewer than 8 experts beat it; MM64-FP8 and DS512/m16 add a
  selection launch.
- **Measured.** All 15 DeepSeek and MiniMax sizes above 2.0 over the baseline, at 1–8 tokens, recompute the routing
  inside the gate-up launch *(field, E1)*; none runs the same design with a separate selection launch.

### 4.2 GEMM programs that derive their own job

At 16–256 tokens five implementations skip the job-list launch: each gate-up program finds its tile from the
per-expert counts. DS256/m256 scans the counts ([cases/mxfp4_moe_gluon_dim6144](../cases/mxfp4_moe_gluon_dim6144.md)
§4); `PAD` (m rounded up to the tile height `TM`) is an expert's region (§6). Two prefix sums share one
`gl.associative_scan` by bit packing (ranges guarded by `gl.static_assert`), and `v_readfirstlane_b32` in inline
assembly makes the result wave-uniform. Other forms: ballots and popcounts over token bitmasks (DS512/m16), a DPP
prefix (DS256/m128). They measured 1.030–1.194 over
the baseline *(field, E1)*; nothing compares deriving the job with a written job list. Lookup forms and the
`readfirstlane` rule: [../moe/grouped_group_mapping.md](../moe/grouped_group_mapping.md) §5, §6.

### 4.3 The global prefix in every scatter program

A route's row needs the exclusive prefix of every expert's padded count: each program of MM256-FP4/m16384's scatter
launch reloads all count chunks, pads, scans and adds the earlier chunks' counts; program 0 stores `Total`
([cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §1). So an atomic-ticket sort costs two
launches (selection, scatter), not three.

Both `convert_layout`s are needed: `gl.associative_scan` on the `SliceLayout` that `gl.sum` returns fails to lower in
Triton 3.8.0 ("error: TODO: unsupported scan layout") *(field, E9)*; scan a 1-D `BlockedLayout`
([debugging.md](debugging.md) §4). The FlyDSL analog: `../moe/few_tokens.md` §2.

## 5. Router GEMV and top-k

### 5.1 Compute the logits at the reference's rounding point

| The reference's routing | What the kernels compute | Where |
|---|---|---|
| DeepSeek: logits in bf16 (what SGLang's gate returns on ROCm), sigmoid, plus an fp32 bias | bf16 MFMA tiles (16×16×32) write fp32 split-K partials; the consumer sums them in split order and rounds once to bf16 | DS256/m1 |
| | at 2 tokens a full-K dot per expert with `gl.dot_fma`, both tokens sharing the weight load; 48 `v_dot2c_f32_bf16`, no MFMA *(field, E8)* | DS256/m2 |
| Qwen2: bf16 logits, top-10 by logit, the lower id on a tie | the same split-order sum and one bf16 rounding | Q2-R/m256 |
| | router+experts: float64 products, rounded once to bf16 with a midpoint fix against double rounding ([cases/moe_router_experts_gluon_dim4096](../cases/moe_router_experts_gluon_dim4096.md) §1; on 512 crafted near-midpoint logits f64 → f32 → bf16 erred on 260, the helper on none *(field, E4)*) | Q2-RE/m1, Q2-RE/m32 |
| MiniMax: fp32 router weight, fp32 logits | fp32 multiply and `gl.sum` at 1–16 tokens; at many tokens either the fp32 weight split into three bf16 terms on bf16 MFMAs (exact products with the bf16 hidden; [cases/fp8_moe_gluon_dim3072](../cases/fp8_moe_gluon_dim3072.md) §2: MM64-FP4 at 2048–16384 tokens, MM256-FP8/m1024–m16384, MM64-FP8/m1024–m16384) or fp32 MFMA (MM256-FP8/m32–m64, the MM256-FP4 routers at 1024–16384 tokens) *(field, E1, E8)* | MM256-FP8/m1–m16, MM256-FP8/m256; MM256-FP8/m32–m64, MM256-FP4/m16384 |

Check the reference's rounding points first ([numerics.md](numerics.md) §5). Qwen2's ids must match exactly, in
order: on one input set, swapping token 0's first two ids, sending ties to the higher id or rounding the split partials to bf16 before
the sum each failed the accuracy check; split-K 4 → 2 passed *(field, E3, E18)*.

Skipping a rounding step need not fail: DS512/m8 ranking the unrounded logits passed twice and changed no token's
experts *(field, E18)*. But a wrong expert costs more than a skipped rounding: at DS256/m1, on four inputs with near
or exact ties, replacing slot 7's expert moved `out` 6.21–112.2 times as far as removing the activation product's
bf16 rounding *(field, E21)*.

**Three bf16 terms are a candidate, not a rule at many tokens.** On synthetic routers at K 3072 (M 1024–16384, 64 or
256 experts), three-bf16 logits kernels took 0.457–0.512× the fp32-MFMA baselines' time including the W split (logits only, a
bounded tuning search, one run), but
217 of 576 accuracy comparisons failed the exact-id check against the fp32 top-8 (all 192 near-tie inputs), one at a
lower logit error than fp32's: lower logit error does not guarantee unchanged ids *(field, E17)*.

### 5.2 Size the router grid for bytes in flight

At up to 256 tokens the router streams a 3–4 MB weight (estimated); a streaming probe roughly tracked bytes in flight
over 256–8192 programs, but matching nominal bytes did not reproduce the larger-grid rate at 96–192 programs
*(field, E10)* ([tuning.md](tuning.md) §4). Two forms, not compared: K split over small MFMA tiles whose fp32
partials every consumer sums in split order (DS256/m1, Qwen2's router), or one full-K program per expert that writes
a finished probability or ordered key, sparing every §4.1 consumer the split sum (DS256/m2, MiniMax at 1–16 tokens)
*(field, E11)*. On Qwen2 routers the as-written 256 four-wave CTAs were fastest or tied against half and
double splits (Q2-R/m256 half 1.33–1.34× call time, double 1.02–1.04×), but bytes in flight alone did not size it:
128 CTAs four K tiles ahead took 1.26×, and 256 CTAs four ahead 0.97× (N=1), so the as-written look-ahead is not
best everywhere *(field, E10, E14)*. At 1024 tokens and up K is split fewer ways or not at
all.

### 5.3 Top-k with cross-lane operations

Give a token one wave: for top-8 of 256 over 16384 tokens one wave per token took 12.96–13.18 µs, four waves
37.68–38.32 µs, same ids (512 experts, or four tokens a CTA, not tested) *(field, E11)*; four waves synchronize each round (41 `s_barrier` *(field, E8)*). Gluon 3.8.0 has no ballot, lane-read or DPP builtin, so the
kernels write them in inline assembly ([gluon/wave_ops.md](gluon/wave_ops.md) §6).

| Design | One round | Where |
|---|---|---|
| Election by ballot | `gl.max` over the wave; `v_cmp_*_e64` ballots the lanes holding the maximum, `s_ff1_i32_b64` takes the first, `v_readlane_b32` broadcasts its id: the lowest id wins a tie | DS256/m1 (`_elect_rank`, which the entry of §4.1 calls) |
| Keyed min, no inline asm | with retired experts' scores at −inf, `gl.max` of the scores, then `gl.min(where(available, where(score == max, e, e + 256), 512)) & 255`: the lowest available id holding the maximum (0 wrong of 4000 tie-heavy rows *(field, E11)*) | DS512/m16 |
| Per-lane sorted queues | sort each lane's keys once (a 5-compare network on 4 keys); a round compares only the queue heads and pops the winner's queue | MM256-FP8/m32–m64, MM256-FP8/m1–m16, Q2-R/m256 |
| Order-preserving integer keys | the score's bits made monotonic, −0 folded into 0, the inverted expert id in the low bits: one `gl.max` returns the score and the lowest id | Q2-RE/m1 (16-bit bf16 key above a 9-bit id: [cases/moe_router_experts_gluon_dim4096](../cases/moe_router_experts_gluon_dim4096.md) §2) |
| Packed float64 keys | for finite scores, the same order inside a double's mantissa in [1, 2), so one float compare decides (`v_max_f64`) | MM256-FP4/m2, MM64-FP8/m128–m256 |
| Packed uint64 keys, partitioned reduce | keys 4 per lane in a [4, 16] layout; a round pre-reduces each lane's 4 in registers, runs a 16-lane `gl.reduce`, finishes 4-way on the row roots; the winner's key becomes a tombstone | MM256-FP4/m16384; MM64-FP4/m4096 on (value, index) pairs |
| Rank counting, no rounds | one program per candidate expert counts, per token, the experts that beat it (higher score, or equal score and lower id); a count below k selects it and names its slot | MM64-FP8/m1–m16; MM64-FP4/m8–m16 returns a token bitmask, but its M8 branch counts only strictly higher scores, so a tied 8th/9th selects 9 *(field, E11)* |

No measurement compares designs. The selecting program also renormalizes weights and, in the ticket designs, takes
each route's ticket (§6). Traps:

- **One call, one tie rule.** Every §4.1 design selects at least twice per call: the program that publishes
  `Ids`/`Weights` and each gate-up program that recomputes its expert (DS256/m1: code in
  [cases/mxfp4_moe_gluon_dim6144](../cases/mxfp4_moe_gluon_dim6144.md) §3). The copies must share the score
  (split-order sum, bf16 rounding) and the lower-id rule: at DS256/m1 changing only the gate-up copy's rounding or tie
  rule made producer and consumer disagree on a slot's expert on 12 of 13 inputs *(field, E21)*; the accuracy check
  caught only the rounding change *(field, E18)*.
- **Read the winner from fixed lanes.** `gl.reduce` combines lane pairs in a butterfly; with a non-commutative
  combine (NaN scores) lanes disagree on the winner, so MM64-FP4/m4 reads it from lanes 60–63 with `ds_bpermute_b32`.
  MM256-FP8/m1–m16 and MM256-FP4/m2 fold ±0 and the NaN payloads to one key each; Q2-RE/m1 gives 7 bf16 NaN
  patterns 7 keys *(field, E11)*.

## 6. Sorting and bucketing (32 tokens and up)

- **Tickets.** In the selection launch each route takes `ticket = gl.atomic_add(Counts + …, 1, sem="relaxed")` and
  stores `ticket << 8 | expert`; the scatter launch turns prefix (§4.3) plus ticket into its row of `Sorted`, and
  segments are padded to the tile height so a tile never mixes experts (MM256-FP4/m16384:
  [cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §2). The 8-bit field holds ids 0–255, and in an
  int32 record the ticket must stay below 2^23; with more ids widen it as the DeepSeek and Qwen2 job words do
  (`expert | live << 9 | block << 17`, decoded `& 511`, DS512/m256; `expert | count << 16`, `& 1023`, Q2-E/m64), and
  bound every field with `gl.static_assert`.
- **Pass `sem="relaxed"`.** The consumers run in a later launch; the default `acq_rel` adds cache invalidates and L2
  write-backs around the atomics (S23).
- **Which atomic you get.** Under Gluon `gl.atomic_add` compiles to `global_atomic_add` (no buffer-op conversion,
  S23). `gl.amd.cdna4.buffer_atomic_add` takes a uint32 or uint64 counter, `buffer_atomic_or`, `and`, `xor` int32 or
  int64: a mismatch fails at trace time, `xchg` later *(field, E9)*.
- **One atomic per distinct element.** Copies the layout makes are predicated off (S23; `[8]` `ids` in a 64-lane
  layout take 8 tickets *(field, E4)*). Copies you build yourself are distinct elements: MM256-FP4/m64 widens its 8
  winners to `(8, 8)` with `+ replica[:, None] * 0` and masks all but one copy with `owner = replica[:, None] == 0`, or
  each copy takes a ticket.
- **Job queues (32–256).** Each expert owns a fixed region of the sorted buffer, as long as the routes it can
  receive. A route's row is `expert · stride + ticket`,
  written in the selection launch with no scan; a second relaxed atomic opens a job every 16th (or BM-th) ticket.
- **Sorts without global atomics** fix the row order: wave ballots and popcounts (MM64-FP4/m1024,
  [cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §3), or four 8-bit counters per word (the FP8
  64-expert rank). None compared with a ticket sort.
- **Graph capture.** Grids depend on shapes only (same grids on two routings at all 82 sizes *(field, E11)*): a
  worst-case tile bound on the host (MiniMax `cdiv(min(routes · bm, routes + E · (bm − 1)), bm) · bm`; DeepSeek
  `A + (8m − A) // block_m` with `A = min(256, 8m)`) and an exit on a device-written total
  ([authoring.md](authoring.md) §8). Scratch is `torch.empty`, filled by an earlier launch of the call: a
  `torch.zeros` would be one kernel more at the timer's floor. In FlyDSL:
  [../moe/grouped_group_mapping.md](../moe/grouped_group_mapping.md) §3, §4.
- **Ticket order is not deterministic.** Use tickets only to place rows whose result does not depend on the row, and
  sum a token's routes in slot order (§10): tickets differed in 19 of 20 runs, the slot-order sum kept one bit pattern
  *(field, E4)* ([numerics.md](numerics.md) §1, §8).

## 7. Gate-up GEMM

A gate-up program loads its expert's preshuffled weight words straight into the MFMA operand layout
(`assert_trivial=True` compiles for DS512/m1–m2: no data moves between lanes *(field, E9)*; S24) and issues `mfma_scaled`; the E8M0
scales go through LDS or load in the scale layout directly. Writing those loads: [gluon/mfma.md](gluon/mfma.md) §7, [gluon/memory.md](gluon/memory.md) §13,
[gluon/layouts.md](gluon/layouts.md) §6.3. Particular to MoE:

- **Instruction per weight format** ([gluon/mfma.md](gluon/mfma.md) §2.1–§2.3). MXFP4: `mfma_scaled` on e2m1 with
  both scales, 16×16×128 at ≤ 16 tokens *(field, E8)*. FP8 at 128 × 128 block scales:
  `mfma_scaled(a, None, "e4m3", b, None, "e4m3", zeros)` per 128-K group, the fp32 scales applied after each group
  ([gemm.md](gemm.md) §2). On a rank-3 layout (routes or K splits batched over warps), which `mfma_scaled` aborts on,
  use plain fp8 `mfma` [16, 16, 32] (`v_mfma_f32_16x16x32_fp8_fp8`, half the MACs per cycle) *(field, E2)*
  (MM256-FP8/m1–m16, MM256-FP8/m32–m64). Q2-E/m8 casts both operands to bf16; every e4m3 code converts exactly
  (checked on the CPU) *(field, E15)*.
- **Gate and up in one column tile.** A BN-column tile holds BN/2 gate rows and the matching BN/2 up rows
  (`n = column * (BN // 2) + n % (BN // 2) + n // (BN // 2) * (N // 2)`), so the epilogue applies SwiGLU (§8).
- **Few rows on a 16-row instruction.** Replicate one token over the 16 rows and store row 0 (DS256/m2); fold K into
  the rows (MM256-FP4/m1); put the routes' experts side by side along N and
  keep the diagonal (§9); or swap A and B so the weights fill M (Q2-E/m8). The 4-row instruction ran 1.155× the useful MACs
  of 16 padded rows in a Gluon loop with random padding rows *(field, E11)*. Q2-RE/m32 runs routed tasks of at most 4 rows on `instr_shape=[4, 64, 64]`. Register maps:
  [gluon/mfma.md](gluon/mfma.md) §8, §4.
- **Gate-up grid at 1–2 tokens: not simply wider.** Fewer or more K splits than as written were slower at every
  size tried (DS256/m2 splits 4 → 1 1.079× call time, 4 → 8 1.050×; one run, scratch and reducing launches changing
  with the split) *(field, E14)*, and DS256/m2's 4 → 2 was unresolved (1.004×) *(field, E11)*: no widest-grid rule.
- **Tile height at run time (DeepSeek).** A descriptor carries the live row count and the program branches to a body
  compiled for 16, 32, 64 or 128 rows; full tiles first, then the tails tallest first (DS512/m256). Not compared with
  padded heights.
- **The weights' cache policy is per size.** Put `.cg` (`cache_modifier=".cg"` on `gl.load`, `cache=".cg"` on
  `buffer_load`; it sets `nt`) on weights the call reads once: it won at seven of ten read-once sizes (1.6–9.6 %)
  with no measured loss, in one run, reuse classified from the schedule, not cache counters *(field, E16)*, and dropping it from MM64-FP4/m256 cost 1.7–4.0 % *(field, E7, E16, E23)*.
  Leave it off weights a program on another XCD re-reads in the same pass: it lost at both re-read sizes (DS512/m256
  0.2–0.8 %, MM256-FP4/m16384 17 %, N=1) *(field, E7, E16, E23)* ([gluon/memory.md](gluon/memory.md) §6). Store hints are unmeasured;
  `gl.store` waits after each `.wt` store, `buffer_store` does not *(field, E9)*.
- **Program order** (XCD placement of a column tile's programs) was not measured on MoE kernels:
  [gluon/memory.md](gluon/memory.md) §14.
- **`waves_per_eu` did not change the time where measured**: removing MM256-FP4/m8192's 3 left the speedup at 1.44
  *(field, E7)* ([tuning.md](tuning.md) §8, [debugging.md](debugging.md) §2).
- **A size's constants are coupled.** Changing MM256-FP4/m1's K fold from 4 to 1 alone crashed every run *(field, E7)*:
  LLVM dies with SIGSEGV on a K fold of 1 with 4 warps, a 128-wide K tile and `amdgpu-sched-strategy=iterative-ilp`
  *(field, E9)*. Change constants together, from a combination that compiles elsewhere (here the same source's
  16-token branch) ([debugging.md](debugging.md) §6).

## 8. Activation and requantization

| Situation | Where SwiGLU and requantization go | Examples |
|---|---|---|
| One program owns full K for its gate+up columns and a whole quantization group of the output | the gate-up epilogue | MXFP4 queued and sorted designs (MM64-FP4/m4096), DeepSeek from 4 tokens and DS512/m1–m2 at 2 |
| The gate-up is split along K over programs | a small launch that sums the split partials in order, then SwiGLU and quantization | DS256/m2 and DS256/m1, DS512/m1–m2 at 1 token, Q2-E/m8 *(field, E11)* |
| The down operand is fp8 per 1 × 128 | the gate-up stores bf16; the down kernel quantizes each 128-group as it loads it | MM256-FP8/m1–m16, MM64-FP8/m32–m64 |

MM64-FP4/m4096's epilogue rounds the accumulator and the SwiGLU product to bf16 and quantizes groups of 32 to MXFP4
([cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §4).

- **Take the activation from the reference.** These layers split `x @ W13ᵀ` into gate (columns `[0, I)`) and up and
  compute `silu(gate) · up` (SwiGLU here). Other fused MoE ops also have 'gelu', 'situv2', gpt-oss's 'swiglu'
  (`gate · sigmoid(1.702 · gate) · (up + 1)`) and silu on an interleaved `w1` (16-row gate and up tiles alternating);
  these two first clamp gate to ≤ L and up to [−L, L], L = `swiglu_limit`.
- Write the consumer's operand format: MM256-FP4/m2048–m4096 stores the quantized activation in the weights' 16 × 16
  shuffle and its scales in the shuffled E8M0 map, so the down GEMM loads A like B, where row-major words cost LDS
  *(field, E9)* ([gluon/mfma.md](gluon/mfma.md) §7).
- The MXFP4 and fp8 encoders and the little room the MXFP4 bound leaves: [numerics.md](numerics.md) §1–§3. FlyDSL's
  GLU-in-epilogue numbers: [../moe/grouped_lowprec.md](../moe/grouped_lowprec.md) §10.
- Most DeepSeek launches pass `enable_fp_fusion=False`; turning it on at DS512/m8 left the code unchanged
  *(field, E7)*.

## 9. Down GEMM

- **≤ 16 tokens: down+combine is a candidate, not a uniform win.** In the toy MoE, with the other two fusions in both
  arms, it saved 2.94–3.73 µs on the ruler's timer (replay not recorded) *(field, E10)*; on the synthetic fp8 shapes
  it added 0.25–8.18 µs of replay time *(field, E13)*; neither shows how MXFP4 MFMA kernels fare. The
  source form in DS512/m1–m2 puts routes in MFMA A rows and experts' column slices side by side in B, keeps the
  diagonal blocks and sums them weighted in slot order, without partials or atomics
  ([cases/mxfp4_moe_gluon_dim6144](../cases/mxfp4_moe_gluon_dim6144.md) §5); MM256-FP8/m1–m16 gives each of 8 waves
  one route (`warps_per_cta=[8, 1, 1]`) on plain fp8 `mfma` (§7).
- **≥ 1024 tokens: operand reuse across tiles (no gain where ablated).** MM256-FP4/m16384 holds a 64-row activation
  tile in registers across a strip of column tiles; DeepSeek loads one expert's weight panel and scales once and
  streams activation tiles through it. Turning DS256/m1024–m3072's weight reuse on at 2048 tokens changed the time by
  −0.04 % to −0.5 % *(field, E3)*. Atomics against a fixed-order reduce, on FlyDSL kernels:
  [../moe/grouped_sorted_tokens.md](../moe/grouped_sorted_tokens.md) §6.

## 10. Combine and the shared expert

- **Combine in slot order.** `out[t] = Σ_slot w[t, slot] · down[route]`, slot 0 to 7, from bf16 route rows
  (MM256-FP4/m16384), a `routes × H` scratch the down writes and the combine reads (805 MB each way at 16384 tokens,
  estimated). Other implementations store the rows in sorted order and read them through a map; none compared. At ≤ 16 tokens the combine is fused into the down (§9) except in
  MM64-FP8/m1–m16 and DS512/m16.
- **No float atomics** in the 65 implementations *(field, E8)*: integer counters, cursors, job indices, bitmasks,
  LDS markers. Q2-E/m64 and Q2-E/m128 reorder rows across calls, yet they and 29 global-ticket implementations repeat
  outputs *(field, E11)*.
- **DeepSeek's shared expert (id 256, weight 1)** changes the plan by size: at ≤ 16 tokens it is the token's ninth
  route; at 32–256 its jobs run first, its down result goes straight into `out` and the reduce adds the 8 routed
  partials on top (DS256/m256); at ≥ 1024 its down epilogue gathers the 8 routed partials and writes `out`, with no
  combine launch (DS256/m4096–m4192).
- **Qwen2's shared expert (id 512)** is weighted by `sigmoid(hidden · shared_gate_weight)`; its dot products come
  from its own gate-up programs (slot 10, tile 0), one partial dot per K group (Q2-E/m8).

## 11. What the measurements say

Runs of an unchanged implementation against itself spread 0.9–3.2 % ((max − min)/mean over 3 runs) *(field, E5)*: a
difference of about 1 % at these sizes is not resolved by one run of the ruler ([tuning.md](tuning.md) §1). The
speedups below are per size, from one run of the ruler, against SGLang's path on aiter; a later run moved 57 of the
96 sizes by −6.3 % to +7.0 % *(field, E1)*:

| Scenario | ≤ 16 tokens | 32–256 | ≥ 1024 |
|---|---|---|---|
| DS256 (DeepSeek, rank intermediate dimension 256) | 1.245 (16) – 2.186 (2) *(field, E1)* | 1.030 (128) – 1.160 (256) | 1.329 (2048) – 1.420 (4096) |
| DS512 (DeepSeek, rank intermediate dimension 512) | 1.097 (16) – 2.093 (1) *(field, E1)* | 1.043 (256) | 1.152 (1024) – 1.391 (2048) |
| MM256-FP8 (MiniMax FP8, 256 experts) | 1.732 (16) – 4.115 (1) *(field, E1)* | 1.106 (128) – 1.173 (64) | 1.248 (2048) – 1.388 (16384) |
| MM64-FP8 (MiniMax FP8, 64 of 256) | 1.325 (16) – 3.137 (1) *(field, E1)* | 1.102 (64) – 1.167 (32) | 1.216 (1024) – 1.785 (16384) |
| MM256-FP4 (MiniMax MXFP4, 256 experts) | 1.595 (16) – 3.444 (1) *(field, E1)* | 1.178 (256) – 1.230 (64) | 1.261 (4096) – 1.423 (8192) |
| MM64-FP4 (MiniMax MXFP4, 64 of 256) | 1.555 (16) – 3.633 (1) *(field, E1)* | 1.190 (128) – 1.275 (64) | 1.252 (1024) – 1.735 (8192) |
| Q2-RE (Qwen2 router+experts) | 1.119 (4) – 1.172 (1) *(field, E1)* | 1.063 (32) | — |
| Q2-R (Qwen2 router) | 1.074 (8) – 1.219 (16) *(field, E1)* | 1.295 (64) – 1.967 (256) | 1.226 (4096) – 1.416 (2232) |
| Q2-E (Qwen2 experts) | 1.208 (8) *(field, E1)* | 1.076 (128) – 1.171 (64) | — |

Each value belongs to the whole implementation at that size; gaps between sizes say nothing about designs. In every
DeepSeek and MiniMax scenario the smallest ratio sits at 32–256 tokens, where both sides stream nearly every expert
(§2), the largest at 1–2 tokens, where the baseline runs 8–11 device operations to these implementations' 3–4
*(field, E11)* (the link inferred).

## 12. Traps when changing one constant or branch

- **Dead branches.** An implementation grown from a multi-size source keeps paths its token count never takes
  (DS256/m1 a 2-token projection, Q2-R/m256 configurations for 64 and 128 rows); only the branch its constexprs
  select was compiled and checked. Follow your token count's branch before you copy or change a constant.
- **Scenario constants are baked in, and the entry function checks few of them**, so another scenario computes the
  wrong thing without an error: DeepSeek multiplies the routed weights by 2.5 in device code; MM256-FP8 and MM256-FP4
  ignore `expert_offset`; the MM64-FP4 ones at ≥ 1024 tokens read an expert from 6 bits (`descriptor & 63`); Qwen2's
  router+experts ignores `topk` and `out_dtype`; Q2-R/m128's `split = 8 if rows == 64 else 4` holds for 64, 128 and
  256 rows only. Re-derive them for another scenario.
- **Write every token's row at a 64-expert rank.** About 10 % of tokens have no route to a held expert (estimated,
  uniform routing); their `out` row is zero and must still be written: an MM64-FP4/m1024 copy that skipped them failed
  *(field, E4)*, and an accuracy check whose outputs start as NaN catches it ([authoring.md](authoring.md) §8).
- **Buffer ops stop at 2 GiB from one base** (a buffer load read 0 past 2 GiB *(field, E4)*; [gluon/memory.md](gluon/memory.md) §3).
  MM256-FP4/m6144, MM256-FP4/m8192 and MM256-FP4/m16384 guard their router/scale paths on the host,
  MM256-FP4/m2048–m4096 in device code, not a guard for every buffer base; route-row
  scratch is routes × H, so a larger token count or H would cross it.
- **A written launch list can be short.** DS256/m4's description lists two launches, a trace shows three
  *(field, E11)*: count launches from a trace or the host function.
- **A worst-case grid reaches entries no route fills.** Initialize the sentinels (MM256-FP4/m16384 fills `Sorted`
  with the route count) and the tails in an earlier launch of the same call: without its fill MM256-FP4/m64 crashed
  *(field, E4)*.
- **Scratch aliasing is source order, not a tested property.** DS256/m4096–m4192 aliases router logits with the
  activation buffer and quantized input with partials, each written, read and overwritten in launch order
  *(field, E15)*.

## Evidence

Triton paths are `triton-lang/triton@c01b677` (tag v3.8.0). "The ruler" and "the ruler's timer", its per-call time alone, are those of [tuning.md](tuning.md) §1; a speedup is the ruler's stored value against the baseline its line names. Kernel times were read with Kineto unless a line names rocprofiler-sdk.

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (graph replay, 1 GiB read flush, Kineto), speedup over the baseline of SGLang's path on aiter] speedup per size, the implementation in parentheses: DeepSeek-V2/GLM DS256: 1 token 2.139 (DS256/m1), 2 2.186 (DS256/m2), 4 1.867 (DS256/m4), 8 1.521 and 16 1.245 (DS256/m8–m16), 32 1.086 (DS256/m32), 128 1.030 (DS256/m128), 256 1.160 (DS256/m256), 1024 1.402, 2048 1.329 and 3072 1.407 (DS256/m1024–m3072), 4096 1.420 and 4192 1.378 (DS256/m4096–m4192); DS512: 1 token 2.093 and 2 1.829 (DS512/m1–m2), 4 1.324 (DS512/m4), 8 1.184 (DS512/m8), 16 1.097 (DS512/m16), 256 1.043 (DS512/m256), 1024 1.152 (DS512/m1024), 2048 1.391 (DS512/m2048), 3072 1.235 (DS512/m3072), 4096 1.161 (DS512/m4096), 4192 1.166 (DS512/m4192); MiniMax-M2 FP8, 256 experts: 1, 2, 4, 8, 16 tokens 4.115, 3.755, 2.452, 1.841, 1.732 (MM256-FP8/m1–m16); 32 1.158 and 64 1.173 (MM256-FP8/m32–m64); 128 1.106 (MM256-FP8/m128); 256 1.133 (MM256-FP8/m256); 1024–16384 1.257, 1.248, 1.348, 1.372, 1.388 (MM256-FP8/m1024–m16384); FP8, 64 of 256 experts (expert_offset 192): 1, 2, 4, 8, 16 tokens 3.137, 2.912, 1.672, 1.466, 1.325 (MM64-FP8/m1–m16); 32 1.167 and 64 1.102 (MM64-FP8/m32–m64); 128 1.146 and 256 1.164 (MM64-FP8/m128–m256); 1024–16384 1.216, 1.485, 1.681, 1.770, 1.785 (MM64-FP8/m1024–m16384); MXFP4, 256 experts: 1 token 3.444 (MM256-FP4/m1), 2 3.309 (MM256-FP4/m2), 4, 8, 16 2.549, 1.977, 1.595 (MM256-FP4/m4–m16), 32 1.179 (MM256-FP4/m32), 64 1.230 (MM256-FP4/m64), 128 1.210 (MM256-FP4/m128), 256 1.178 (MM256-FP4/m256), 1024 1.352 (MM256-FP4/m1024), 2048 1.272 and 4096 1.261 (MM256-FP4/m2048–m4096), 6144 1.415 (MM256-FP4/m6144), 8192 1.423 (MM256-FP4/m8192), 16384 1.389 (MM256-FP4/m16384); MXFP4, 64 of 256 experts (expert_offset 192): 1 token 3.633 and 2 2.797 (MM64-FP4/m1–m2), 4 2.554 (MM64-FP4/m4), 8 2.113 and 16 1.555 (MM64-FP4/m8–m16), 32 1.231 and 64 1.275 (MM64-FP4/m32–m64), 128 1.190 and 256 1.194 (MM64-FP4/m128–m256), 1024 1.252 (MM64-FP4/m1024), 2048 1.318 (MM64-FP4/m2048), 4096 1.590 (MM64-FP4/m4096), 6144 1.689 (MM64-FP4/m6144), 8192 1.735 (MM64-FP4/m8192), 16384 1.619 (MM64-FP4/m16384); Qwen2-MoE router+experts: 1 token 1.172 (Q2-RE/m1), 2 1.145 (Q2-RE/m2), 4 1.119 (Q2-RE/m4), 32 1.063 (Q2-RE/m32); router: 8 tokens 1.074 (Q2-R/m8), 16 1.219 (Q2-R/m16), 64 1.295 (Q2-R/m64), 128 1.417 (Q2-R/m128), 256 1.967 (Q2-R/m256), 2232 1.416 (Q2-R/m2232), 4096 1.226 (Q2-R/m4096); fp8 experts: 8 tokens 1.208 (Q2-E/m8), 64 1.171 (Q2-E/m64), 128 1.076 (Q2-E/m128); the values come from eight runs of the ruler, each implementation's from one run; a later run re-measured 57 of the 96 sizes, by −6.3% (MM256-FP8 at 1 token, 4.115 → 3.855) to +7.0% (Q2-R at 16 tokens, 1.219 → 1.304), median change 0.9%; over repeat runs of the ruler on unchanged sources, the ratios at the same size differ by 2.03 % at the median, 6.2 % at p90 and by more than 5 % in 16 % of 1716 pairs at 170 sizes, at most 54.8 % (Q2-RE at 1 token)
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4 (the rank-3 compile in a fifth run too), Gluon MFMA loops on register operands; the MiniMax MXFP4 layer's shapes, H 3072, 256 experts, top-8, intermediate dimension 512] plain fp8 16 × 16 × 32 at 0.498, 0.500, 0.498, 0.501 of the rate of `mfma_scaled` 16 × 16 × 128 without scales; at the measured MFMA rates the fp32-MFMA router over the expert GEMMs, per token, 1.255, 1.262, 1.270, 1.284 and the three-bf16 split 0.2386, 0.2392, 0.2410, 0.2452 (1.33 and 0.25 at the nominal MACs per cycle); three bf16 MFMA chains over the fp32 MFMA time 0.1888, 0.1887, 0.1890, 0.1891, and on 64 × 64 logits at K = 3072 (one seed) the max error against fp64 3.6e-6 for the split, 1.4e-5 for fp32 MFMA, the same in every run; `mfma_scaled` on a rank-3 e4m3 layout of two batched 16 × 16 × 128 tiles aborts the compiling child while tracing (exit −6, LLVM ERROR "Dimensions must match") and plain fp8 `mfma` 16 × 16 × 32 on that layout lowers to `v_mfma_f32_16x16x32_fp8_fp8`, in all 5 runs (probe kernels)
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the ruler, one GPU, A/B 4 alternated rounds per arm; the ruler's timer (Kineto) on a test kernel] Q2-R/m256 at 256 tokens: ties sent to the higher id fail the accuracy check (ids differ in 174 of 256 rows, 176 rows hold ties), fp32 split partials rounded to bf16 before the sum fail (66 rows), split-K 4 → 2 passes with no id changed, identical in the 3 runs; DS256/m1024–m3072 at 2048 tokens with the weight-resident down on (its down group 1 → 2: one expert's weight panel held across two 128-row activation tiles): 234.6 → 234.2, 230.8 → 229.6, 235.9 → 235.8 µs (−0.17 %, −0.52 %, −0.04 %), 12 alternated pairs B/A 0.974–1.006, speedup 1.311–1.321 off and 1.309–1.326 on, the 1024- and 3072-token controls within 1 %; a two-role test kernel at 256 VGPRs launched without heavy work: a flushed 128 MiB fp32 read and write stream 44.03, 44.00, 43.93 µs in it against 45.56, 45.19, 45.35 µs alone (0.967–0.974×) (test kernel)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 (the toy MoE N=4), test kernels and copies of the implementations' code on one GPU] DeepSeek's reference with both GEMMs' activations MXFP4-quantized moves `out` by rel L2 0.2103, max abs 31.19; a MM256-FP4/m64-form copy at 32, 128 and 256 tokens puts each route in a job of up to 16 rows of one expert, and over 20 runs at 256 tokens the tickets differ in 19 while the slot-order combine keeps one bit pattern (a float `atomic_add` in arrival order gives 20); 1000 programs of 8 ids in a 64-lane layout leave every counter at 1000; 512 crafted near-midpoint logits: f64 → f32 → bf16 wrong on 260, with the midpoint fix on 0; those 512 and 512 random values through Q2-RE/m1's helper alone: f64 → f32 → bf16 wrong on 260 of the 1024, the helper on 0; an MM64-FP4/m1024 copy storing only the rows with a local route: 239616 non-finite mismatches in `out`; a MM256-FP4/m64 copy without its fill of `Sorted`: the copy crashes, exit −6; under `launch_cooperative_grid` a counter barrier over 256 workgroups of 1024 threads finished in 0.2 ms, every program seeing every store; 4096 workgroups were refused (`hipErrorCooperativeLaunchTooLarge`); on a 2.5 GiB tensor `buffer_load` read the data at byte 2^31 − 64 and 0 at 2^31 + 64 with no fault, `gl.load` both; a toy decode MoE (32 experts, top-4, H 256, I 128, every gate-up program owning full K, no requantization) at 2 and 16 tokens against no fusion, 4 runs: each fusion alone, the other two off, saves on the ruler's timer (Kineto) top-k recomputed in the gate-up, down and combine programs 3.30–4.19 µs, SwiGLU in the gate-up epilogue 4.04–4.64 µs, down and combine in one program 4.19–4.43 µs (their replay times not recorded); the three together give call-time ratios of 0.667–0.751 replayed and 0.426–0.462 on the ruler's timer, rel L2 against no fusion 4.5e-8 and 5.1e-8; in the same runs, each taken as the last of the three with the other two on in both arms, top-k 2.89–3.87 µs and down and combine 2.94–3.73 µs (test kernels)
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4 sessions, the ruler, one GPU, the implementation against itself and an identical copy] first session: Q2-R/m256 at 256 tokens 1.93, 1.92, 1.94; DS256/m2 at 2 tokens 2.18, 2.19, 2.17; second, (max − min)/mean of the first 3 runs: Q2-R/m256 0.91 %, DS256/m2 0.94 %; over all 8 runs (A and the copy) 0.95 % and 1.27 %; third and fourth, first 3 runs: Q2-R/m256 0.98 % and 2.46 %, DS256/m2 2.39 % and 3.17 %
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 sessions (the `.cg` A/Bs three runs in the second), 4 alternated rounds per arm, the ruler, one GPU] first session: DS256/m2 at 2 tokens, `.cg` → none on the weight loads 2.164 → 2.170 (18.98 → 19.05 µs); MM64-FP4/m128–m256 at 256 tokens `.cg` → none 1.180 → 1.156, all 4 pairs (102.93 → 104.65 µs), its unchanged 128-token size 1.183 → 1.185; DS512/m256 at 256 tokens `.cg` added on the 128-row gate-up tiles 1.043 → 1.033, all 4 pairs (225.81 → 227.67 µs); DS512/m8 at 8 tokens `enable_fp_fusion=False` → `True` on all 3 launches 1.150 → 1.150 (56.63 → 56.66 µs), accuracy passed; MM256-FP4/m1 at 1 token K fold 4 → 1 alone: every changed run crashed (exit −11), unchanged runs 3.50–3.59; MM256-FP4/m8192 at 8192 tokens gate-up `waves_per_eu` 3 → 0 1.442 → 1.443 (515.56 → 514.69 µs); second session, three runs: DS256/m2 without `.cg` 2.171 → 2.171 (19.30 → 19.32 µs, pairs both ways), 2.205 → 2.180 and 2.217 → 2.195 (×1.009 and ×1.010, every pair slower); MM64-FP4/m128–m256 without `.cg` 1.189 → 1.150, 1.181 → 1.145, 1.180 → 1.144 (×1.029–1.035); DS512/m256 with `.cg` 1.040 → 1.034, 1.039 → 1.033, 1.032 → 1.027 (×1.005–1.007), each slower in all 4 pairs; a toy kernel whose 64 KiB blocks are each read by two adjacent programs 39.44–39.95 µs unhinted against 41.35–41.74 µs with `.cg`, one read of each block 27.17–27.93 against 24.19–25.39 µs; DS512/m8 1.147 → 1.146 (B/A 0.9994), accuracy passed in all 8 runs, its 3 launches compiled for gfx950 with and without the switch giving the same code (633, 1554 and 440 instructions); MM256-FP4/m8192 1.441 → 1.440 (510.9 → 511.8 µs); the K-fold crash in 4 of 4 changed runs, the unchanged implementation 3.535–3.570
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, every Triton implementation run once on the ruler on its own Triton cache, each compiled kernel's `.amdgcn` parsed; DS256/m2's router also compiled at its host code's launch constexprs] DS256/m2's router kernel 48 `v_dot2c_f32_bf16`, no MFMA; Qwen2 router+experts f64 VALU ops (`v_fma`, `v_mul`, `v_add_f64`) 23 in Q2-RE/m1 (1 token), 38 in Q2-RE/m2 (2), 69 in Q2-RE/m4 (4), no `v_mfma_f64`; Q2-RE/m32 (32), its router and shared-gate kernel, 64 `v_mfma_f64_16x16x4_f64`; MM256-FP8/m1–m16's key-preparing router (5 variants, 1–16 tokens) no MFMA, MM256-FP8/m32–m64's router (32–64) `v_mfma_f32_16x16x4_f32`, MM256-FP4/m16384's router (16384) only `v_mfma_f32_32x32x2_f32`; the MFMA-bearing router kernels of MM64-FP4/m2048, MM64-FP4/m4096, MM64-FP4/m6144, MM64-FP4/m8192, MM64-FP4/m16384, MM256-FP8/m1024–m16384, MM64-FP8/m1024–m16384 `v_mfma_f32_16x16x32_bf16` and no fp32 MFMA, of MM256-FP4/m1024, MM256-FP4/m2048–m4096 `v_mfma_f32_16x16x4_f32`, of MM256-FP4/m6144, MM256-FP4/m8192, MM256-FP4/m16384 `v_mfma_f32_32x32x2_f32`; MM256-FP4/m2048–m4096's selector (both variants 4 warps) 41 `s_barrier`, 25 `ds_write*`, 25 `ds_read*`; MM256-FP4/m16384's selector (1 warp) and MM64-FP4/m4096's (4 warps) no `s_barrier`; the 14 DeepSeek-V2 and MiniMax-M2 MXFP4 implementations whose token counts are all ≤ 16 contain `v_mfma_scale_f32_16x16x128_f8f6f4` and no `v_mfma_scale_f32_32x32x64_f8f6f4`; `v_mfma_f32_16x16x32_fp8_fp8` in MM256-FP8/m1–m16's down+combine (12 or 24 per variant) and one of its W13 projections (24), MM256-FP8/m32–m64's split W13 projection (24), one MM64-FP8/m32–m64 down variant (48); the 65 MoE implementations' kernels hold no float atomic, their atomic instructions `global_atomic_add` 57, `ds_add_rtn_u32` 27, `buffer_atomic_add` 8, `ds_wrxchg_rtn_b32` 4, `buffer_atomic_or` 1 (the 65 MoE implementations)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, compile only: `triton.compile` for gfx950 without a GPU, each size's constexprs and launch options; rechecked in later compiles] MM256-FP4/m1's gate-up at 1 token: K fold 4 compiles (160 VGPRs, 24 scaled MFMAs); K fold 1 with 4 warps and K tile 128 kills the compiling process with SIGSEGV (with 16 or 4 rows, transposed or not); K fold 1 compiles with 1 warp (K tile 128 or 256), with 4 warps and K tile 256, or without `llvm_fn_attrs` (29 VGPRs, 24 scaled MFMAs), and every crashing variant carried the `iterative-ilp` attribute MM256-FP4/m1 passes at m ≤ 2; MM256-FP4/m8192's gate-up at 8192 tokens 146 VGPRs with `waves_per_eu` 3 and 150 without, no spills (two compiles); `gl.atomic_add` gives one `global_atomic_add`, no buffer atomic; `gl.amd.cdna4.buffer_atomic_add` on uint32 or uint64 and `buffer_atomic_or`, `and`, `xor` on int32 or int64 compile, all 10 dtype mismatches raise at trace time, `buffer_atomic_xchg` on int32 or int64 traces and then fails in LLVM translation (no `llvm.amdgcn.raw.ptr.buffer.atomic.exch`); `gl.associative_scan` on the `SliceLayout` of MM256-FP4/m16384's scatter prefix (§4.3) fails to lower ("TODO: unsupported scan layout") and compiles after a `convert_layout` to a 1-D blocked layout, equal to `torch.cumsum`; DS512/m1–m2's expert kernel at 2 tokens compiles with `assert_trivial` on both operand conversions, row-major words raise; shuffled MXFP4 words become the [16, 16, 128] A operand with no instruction and no LDS, row-major ones take 8 `ds_write_b128`, 8 `ds_read_b128` and 8192 B of LDS; a `.wt` `gl.store` is followed by a wait after each of 4 stores, a `.wt` `buffer_store` by none
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 (the toy MoE and the one-grid router N=4), one GPU: 1 GiB stream probes timed as 2^30 bytes over the median of 9 rounds of 10 launches; the ruler's timer (Kineto) and bare graph replay on test kernels and on DS256/m2; the ruler A/B, 4 alternated rounds per arm] a 1 GiB bf16 tensor read once per launch by 2048 programs of 4 warps, 16 bytes per lane: 6013, 6009, 6009 GB/s plain with `buffer_load` (5994, 6000, 5993 with `gl.load`), 6823, 6805, 6802 GB/s with `.cg` (6803, 6791, 6785), so 6.0 and 6.8 TB/s; DS256/m2 at 2 tokens: 4 launches (router, selection and gate-up, activation, down) in every trace, call 19.00, 19.17, 19.04 µs, 4.75, 4.79, 4.76 µs per kernel against a per-launch floor (slope over chains of 1–8 trivial kernels) of 4.041, 4.029, 4.066 µs, so the 4 floors are 84–85 % of the call; 4 chained trivial kernels 16.41, 16.44, 16.42 µs, one kernel doing their 4 updates 4.30, 4.30, 4.32 µs; a 1 GiB `.cg` stream over 256–8192 programs of 1, 2, 4 or 8 warps with 1–8 independent 16-byte loads per lane: configurations with equal bytes in flight within 1.104× of each other (the widest at 4 MB: 256 programs × 4 warps × 4 loads 5697–5756 GB/s, 512 × 4 × 2 6287–6333 GB/s), 256 × 4 × 8 over 2048 × 4 × 1 1.067–1.070; at 3 MB 384 × 4 × 2 4920–4962 GB/s, 768 × 2 × 2 4898–4947, 96 × 4 × 8 3945–3995 (0.80×), 192 × 1 × 16 2454–2467 (0.495–0.499×); Q2-R/m256 at 256 tokens, B/A speedup: split 4 → 2 (256 → 128 CTAs) 0.749, 0.748, 0.753 (9.93–10.03 → 13.26–13.32 µs), 4 → 8 (512 CTAs) 0.961, 0.967, 0.978, look-ahead 2 → 1 0.889, 0.881, 0.890; a toy decode MoE (32 experts, top-4, H 256, I 128, every gate-up program owning full K, no requantization), on the ruler's timer, each fusion as the last of three, the other two (of top-k recompute, SwiGLU in the gate-up epilogue, down and combine in one program) on in both arms: top-k recomputed in the gate-up and down programs instead of a selection launch saves 3.07, 2.89, 3.22, 3.40 µs at 2 tokens and 3.44, 3.22, 3.41, 3.87 µs at 16 (replayed at 2 tokens 1.24–1.80 µs, call-time ratio 0.843–0.889), down and combine in one program per (token, 64-column tile) instead of a down and a combine launch 2.94, 2.97, 3.32, 3.23 µs at 2 tokens and 3.16, 3.18, 3.38, 3.73 µs at 16 (its replay time not recorded); in the same 4 runs each alone against no fusion 3.30–4.19 and 4.19–4.43 µs; a toy router GEMV (64 programs, 2 rows, K 2048) beside a 4-program elementwise phase in one grid: outputs equal, one grid over two launches 0.499, 0.495, 0.506, 0.498 on the ruler's timer, 0.835, 0.775, 0.755 and 1.154 (9.360 against 8.110 µs) replayed; a two-role test kernel compiles at 256 VGPRs and 32 B of LDS, its streaming role alone at 16 VGPRs and no LDS, its heavy role at 256 and 32 B (probe and toy kernels)
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (the implementations' call times N=4, the top-k probes N=3), one GPU: launch traces with torch.profiler, the ruler's timer (Kineto) and bare graph replay on test kernels, the ruler on the implementations and on copies with one change (A/B: 4 alternated rounds per arm)] launch traces of the 96 MoE sizes: launches per call as in §1; every size compiles on its first call, none on its second, and 136 of 471 launches carry no token-count constexpr; DS256/m2 at 2 tokens grids 304, 2306, 72, 768; DS256/m1 at 1 token router launch 216 = 192 + 24 programs, selection and gate-up launch 1153; all 32 DeepSeek and MiniMax sizes from 1024 tokens sort before the gate-up; none of 185 kernel names is a quantizer alone; routers of 512 programs in MM256-FP4/m128, MM256-FP4/m256, MM256-FP8/m256, MM64-FP8/m128–m256 and of one full-K program per (token block, expert) in MM256-FP8/m1–m16, MM256-FP4/m2, MM64-FP4/m8–m16 above 1 token; Q2-E/m64 at 64 grids of 3072 and 4096, MM64-FP8/m128–m256 at 256 a persistent W13 kernel on 48 × 96; the same grids on two routings and graph replay equal to eager at 82 sizes; split-K finish launches in DS256/m2, DS256/m1, DS512/m1–m2 at 1 token and Q2-E/m8; the baseline enqueues 8–11 device operations at 1–2 tokens, these implementations 3–4; docstring lists differ from the trace at 7 sizes in 5 of 11 implementations; one trivial kernel reads 4.21 µs on the ruler's timer, each added one 4.06 µs, and a bare graph replay pays 1.815–1.844 µs per extra kernel; call times of the unchanged implementations, mean of 2 measurements of the ruler's timer, 4 runs: DS256/m2 at 2 tokens 19.06–19.61 µs (4.76–4.90 µs per launch), DS512/m256 at 256 225.5–236.8 µs, MM64-FP4/m128–m256 at 256 103.6–105.4 µs, MM256-FP4/m8192 at 8192 505.7–518.6 µs, an earlier batch of runs 225.8, 102.9 and 515.6 µs for DS512/m256, MM64-FP4/m128–m256 and MM256-FP4/m8192; DS256/m2 at 2 tokens, gate-up K splits 4 → 2 (grid 2306 → 1154): 2.183 → 2.175, 19.20 → 19.28 µs, runs 2.167–2.195 against 2.157–2.191, paired 95 % confidence interval of the ratio 0.991–1.001; top-8 of 256 at 16384 tokens: one wave per token 12.96–13.18 µs with no `s_barrier`, four waves 37.68–38.32 µs with 31, the same ids, no scratch in either; the keyed min (retired scores at −inf) 0 wrong of 4000 rows; MM64-FP8/m1–m16 exact at 8 and 16 tokens; MM64-FP4/m8–m16 at 2 tokens keeps 8 through its id tie rule, at 8 tokens selects 9 on a tied 8th and 9th (16 tokens not run); DS256/m2's election (the form of §4.1) over 16384 programs 9.7–10.7 µs at slots 0–4, 11.3–11.4, 12.8–13.0 and 14.3–14.4 µs at slots 5–7, R² of a linear fit 0.724–0.774; with MM64-FP4/m4096's combine lanes disagree on 10000 of 10000 NaN rows and 0 of 10000 finite ones; MM256-FP8/m1–m16 and MM256-FP4/m2 give ±0 and every NaN payload one key each, Q2-RE/m1 gives 7 bf16 NaNs 7 keys; an MFMA-only fp16 loop with 4 useful rows: `instr_shape=[4, 64, 64]` 2432 µs, [16, 16, 32] 2810 µs; every finite E4M3FN code converts exactly to bf16; integer-scratch patterns over 100 calls: Q2-E/m64 at 64 tokens 9 and Q2-E/m128 at 128 4 in one run, 15 and 8 in another; 31 implementations with atomics, 20 runs each, one output each (the 96 MoE sizes; probe kernels)
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 9 rotated rounds per dependency and size at m = 1, 2, 16, CUDA-graph replay and the ruler's timer (Kineto); 1000 correctness calls per size] toy Gluon kernels, 256 experts, H 6144: logits → top-k: two launches took 0.26–0.51× the replay time of a last-arriving program doing top-k and 0.15–0.48× a cooperative counter-barrier launch; counts → rows, a last arriver scanning 256 counts against two launches: at m = 1, 2 two launches 1.16× its replay time and 1.48–1.50× on the ruler's timer, at m = 16 0.89× and 1.28×; all 1000 calls bitwise equal per size; under `launch_cooperative_grid` a bounded counter barrier completed over 256, 512 and 1024 one-wave workgroups in all 1000 eager and replayed calls, at 2.1–6.8× the two-launch replay time; co-residency against a plain launch and the captured node's cooperative attribute not checked (toy kernels)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 16 rotated rounds per size, 10 replays per round, CUDA-graph replay and the ruler's timer (Kineto), paired confidence intervals with A/A controls] synthetic fp8 VALU MoE, 256 experts, top-8, H6144 with intermediate dimension 256 and H3072 with 512, m = 1, 2, 8, 16: routing recomputed in every gate-up, down and combine consumer slower on both timers; recomputed only in the gate-up, which publishes ids and weights: H6144 m = 1 and 8 saved 2.87 and 2.45 µs replayed, 2.06 and 2.44 µs on the ruler's timer (A/A confidence intervals including zero); SwiGLU and 1×128 requantization in a full-K gate-up epilogue saved 1.76–2.76 µs replayed and 3.05–3.73 µs on the ruler's timer against a full-K gate-up with a separate activation launch, but lost to the unfused K-split design; down and combine fused in slot order: replay saving −8.18 to −0.25 µs on average (a loss); all fusions together 1.0841–2.2992× the K-split design's replay time; H6144/m16: one fp8 code flipped, relative L2 1.122e-5 against the reference; some A/A controls of the K-split design showed replay bias (toy kernels)
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (Q2-R/m256's half/double N=8 and one-tile look-ahead N=6, with the runs of E10), the ruler, 4 alternated rounds per arm, one GPU] Qwen2 routers against half and double splits: Q2-R/m256 at 256 tokens half 1.33–1.34×, double 1.02–1.04× the unchanged call time; Q2-R/m128 at 128 1.22× and 1.03×; Q2-R/m64 at 64 1.04× and 0.99×; Q2-R/m256 with 128 CTAs four K tiles ahead 1.26×, 512 CTAs one ahead 1.03×, 256 CTAs one ahead 1.12–1.14×, four ahead 0.97×; MoE gate-up splits at 1–2 tokens: DS256/m2 at 2 tokens 4 → 1 (2306 → 578 one-wave programs) 1.079×, 4 → 8 (4610) 1.050×; DS256/m1 at 1 token 1153 → 577 programs 1.020×, → 2305 1.028×; DS512/m1–m2 1728 → 864 1.035×; MM256-FP8/m1–m16 column tile 8 → 16 (385 → 193 four-wave programs) 1.031×; every arm accurate
- E15 [2026-11, CPU (no GPU), Triton 3.8.0, N=1, source and AST census of the host code; fp8 codes converted in torch] 89 MoE sizes of 58 implementations: r = m·k/E computed from each one's token count, top-k and routed-expert count, gate-up launches and grids traced from the host code, job forms not classified; Q2-E/m8's MFMA operands cast to bf16 in its gate-up and down kernels; all 256 e4m3 codes: the 254 finite values, both NaNs and signed zero convert to bf16 exactly; DS256/m4096–m4192's aliased buffers written, read and overwritten in launch order
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler, 4 alternated rounds per arm, 12 sizes of seven implementations, A/A controls at four sizes; reuse classified from the schedule and the measured routing, not from cache counters] `.cg` on the weight loads against none: read once at MM64-FP8/m1–m16 1, 4, 8, 16 tokens, DS256/m1 1, MM256-FP8/m1–m16 1, 2, MM64-FP4/m128–m256 128, 256 and DS256/m1024–m3072 2048, re-read at DS512/m256 256 and MM256-FP4/m16384 16384; `.cg` faster in every pair in call time and in speedup at six read-once sizes (MM64-FP8/m1–m16 at 4, 8, 16, MM64-FP4/m128–m256 at 128, 256, DS256/m1024–m3072 at 2048; 1.6–9.6%), MM256-FP8/m1–m16 at 2 tokens in aggregate only, no consistent effect at the three 1-token sizes; without `.cg` faster in every pair at both re-read sizes (DS512/m256 1.012 → 1.009, 0.2–0.5%; MM256-FP4/m16384 17%); A/A offsets within 0.37%; every arm accurate
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per size over eight sessions, graph-replay events after a 1 GiB flush and a 90 s ramp, 32 balanced AB/BA pairs per size, A/A controls; register-MFMA probes, grid 1536, 3072 iterations] synthetic router logits at K 3072, (M, E) = (1024, 64), (4096, 64), (16384, 64), (1024, 256), (4096, 256), (8192, 256), each arm's tiling from a bounded search: the three-bf16-term kernel took 0.457–0.512× the time of the two fp32-MFMA kernels (random input, seed 1201, W split in each call; sigmoid, bias, top-8 and the expert GEMMs excluded); 18 A/A controls within ±log(1.02); against the exact-id check on the fp32 top-8 over 8 sizes × 8 seeds × 3 input modes × 3 arms, 217 of 576 comparisons failed, all 192 near-tie inputs among them; at M16384/E64, random seed 705, both fp32 arms passed and the split failed with lower logit error (max abs 4.165e-6 against 1.149e-5, against fp64); M8192/E64 and M16384/E256 had no correct split candidate on seed 1201 and were not timed; probes: estimated matrix-core time of the fp32 router over the MXFP4 expert GEMMs 1.244–1.263, of the three-bf16 split 0.244–0.246 (K 3072, 256 experts, top-8, intermediate dimension 512) (toy kernels)
- E18 [2026-11, gfx950 (MI355X), Triton not recorded (MI355X image), N=1, the ruler with its accuracy check (the unchanged implementations twice), one input set per size, copies of the implementations with one change; the selection copies also run directly] Q2-R/m256 at 256 tokens with token 0's first two ids swapped, everything else bitwise equal: a mismatch on `topk_ids` (violation fraction 2/2560), the unchanged implementation passed twice; DS512/m8 at 8 tokens ranking the unrounded logits: passed twice, no token's experts changed, error change unresolved; a gated-attention kernel at 32 rows with the attention kept in fp32 before the gate: passed twice, its scales' relative L2 against the float64 reference without that rounding 0.0032334 → 0.0032690; DS256/m1 at 1 token, the gate-up copy without the bf16 rounding of the summed logits: 6 of 16 tokens took another expert, the accuracy check failed; with the higher id winning ties: 4 tokens, the accuracy check passed
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, copies of DS256/m1's selection and expert code run directly at 1 token on natural and saved inputs, frozen reference ids and slot weights] four saved inputs with near or exact ties: replacing only slot 7's expert (by an unselected one) in both gate-up and down moved `out` 6.21, 112.2, 6.13 and 9.47 times as far in L2 as removing only the bf16 rounding of the activation product, total errors against the reference 1.22, 3.03, 1.23 and 1.28×; changing only the gate-up copy's bf16 rounding or tie rule: producer and consumer disagreed on a slot's expert on 12 of 13 natural inputs, both sides changed alike: agreement on 36 of 36; the 12 split partials summed in reverse order on four saved inputs: ids, weights and outputs unchanged
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 sessions × 10 rounds, the ruler's timer (rocprofiler-sdk), 1 GiB read before each call, an unchanged copy A2/A −0.04 to +0.11%] time of a copy with one source line changed over the unchanged implementation: `.cg` removed from DS256/m2's weight loads at 2 tokens +0.20%; removed from MM64-FP4/m128–m256's at 256 tokens +3.76% (sessions +3.59 to +4.03%, slower in 30 of 30 rounds); added to DS512/m256's 128-row gate-up tiles at 256 tokens +0.29%; outputs bitwise equal
- S23 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:327 `gluon_to_ttgir`: no buffer-op conversion and no pipeliner (to :348; `make_ttgir` converts at :306); `launch_cooperative_grid: bool = False` (:95), launched with `hipModuleLaunchCooperativeKernel` (third_party/amd/backend/driver.c:674-677); triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/LoadStoreOpToLLVM.cpp:2278 the redundant-thread predicate of an atomic, ANDed into its mask at :2338; `acq_rel`, the default of `atomic_add` (python/triton/language/core.py:2731), makes the backend insert buffer invalidates and L2 write-backs (:2354)
- S24 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_semantic.py:245 `convert_layout(..., assert_trivial=True)` raises unless the conversion is trivial; triton-lang/triton@c01b677:python/triton/experimental/gluon/language/_core.py:703 `gl.barrier()` synchronizes the threads of one CTA; a cluster only with `cluster=True` and `num_ctas > 1` (:712-714), which the HIP backend rejects on gfx950 (third_party/amd/backend/compiler.py:162-163)
