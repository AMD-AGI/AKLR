---
title: "MXFP4 fused MoE with clamped SwiGLU on gate/up-interleaved weights, hidden 4096, top-6 (256 experts, or 32 / 64 local of 256) — one workgroup per route and bf16 MFMAs at 1–8 tokens; routes sorted into expert blocks inside stage 1, MX-fp8 activations and a mostly atomic stage 2 at 16–256 tokens"
kind: case
ops: [moe]
dtypes: [mxfp4, bf16, fp8]
regimes: ["tokens 1-2 (expert parallel)", "tokens 1-8 (all experts local)", "tokens 16-256"]
accuracy: bounded
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=1
measured:
  - {metric: "speedup over aiter's fused MoE, per token count, as stored with each kernel as delivered, one later run per kernel, the ruler's settings not stored", value: "32 local of 256 experts, inter 2048: 3.112, 2.702 at m 1, 2; 64 local of 256 experts, inter 2048: 3.054, 3.309 at m 1, 2; 256 experts, inter 256: 2.293, 2.097, 1.621, 1.178 at m 1, 2, 4, 8; 256 experts, inter 512: 3.318, 2.589, 1.783, 1.385 at m 1, 2, 4, 8", gpu: MI355X, workload: "the per-route kernel on its four shapes (hidden 4096, top-6: inter 2048 with 32 or 64 local of 256 experts under an expert mask; inter 256 and inter 512 with 256 experts), 12 token counts", date: "2026-12"}
  - {metric: "speedup over aiter's fused MoE, per token count, as stored with each kernel as delivered, one later run per kernel, the ruler's settings not stored", value: "32 local of 256 experts, inter 2048: 1.512, 1.41, 1.166, 1.305, 1.279 at m 16, 32, 64, 128, 256; 64 local of 256 experts, inter 2048: 1.424, 1.308, 1.254, 1.202, 1.185; 256 experts, inter 256: 1.303, 1.19, 1.182, 1.152, 1.086; 256 experts, inter 512: 1.565, 1.399, 1.308, 1.223, 1.192", gpu: MI355X, workload: "the four sorted-block kernels (hidden 4096, top-6: inter 2048 with 32 or 64 local of 256 experts under an expert mask; inter 256 and inter 512 with 256 experts); m 16, 32, 64, 128, 256", date: "2026-12"}
  - {metric: "speedup over aiter's fused MoE, per token count: one-sided lower bound of the aiter / kernel time ratio over 16 rounds of CUDA-graph replays, L2 flushed before each call", value: "1.358–1.962; 5 of 5 token counts ≥ 1.03 (m 16, 32, 64, 128, 256)", gpu: MI355X, workload: "the sorted-block kernel for all 256 experts local, intermediate 256 (the same operand formats, hidden 4096, top-6), measured on an earlier build with the same GPU code; m 16, 32, 64, 128, 256", date: "2026-11-09"}
---

# MXFP4 fused MoE with clamped SwiGLU, gate/up-interleaved weights, hidden 4096, top-6

DeepSeek-V4-Flash's MoE (hidden 4096, 256 routed experts, top-6) in four layer shapes: expert parallel with 32 or 64
local of 256 experts at inter 2048, and all 256 local at inter 256 or 512. Two kernels per shape, split by tokens m
(the input batch; a route is one (token, expert) pair, 6m per call):

- **1–8 tokens**: one source for the four shapes, the per-route kernel (m 1, 2 expert parallel; m 1–8 all local).
- **16–256 tokens**: one kernel per shape (the 32-local, 64-local, inter-256 and inter-512 kernels; together the
  sorted-block kernels). The three built on aiter's FlyDSL code carry copies of the aiter modules they use.

| File under `sources/fused_moe_interleave_swiglu/` | Kernel |
|---|---|
| `kernel_1.py` | FlyDSL, the per-route kernel: 1–8 tokens with 256 experts, 1–2 with 32 or 64 local of 256; two launches, no sort, a workgroup per (route, 16 columns), then a wave per route (599 lines) |
| `kernel_2.py` | FlyDSL, the inter-256 kernel: 256 experts, inter 256, 16–256 tokens; stage 1 per route or per expert on ballot route lists, stage 2 per token or, from 64 tokens, atomic per expert (904 lines) |

The 32-local, 64-local and inter-512 kernels (several files each, with their aiter copies) are not carried.

## Applies when

- Hidden 7168 (DeepSeek-V4-Pro) has its own kernels:
  [fused_moe_interleave_swiglu_hidden7168.md](fused_moe_interleave_swiglu_hidden7168.md).
- MXFP4 weights in aiter's gate/up-interleaved preshuffle: `w1` (experts, 2 × inter, 4096) with gate and up rows
  interleaved in 16-row tiles, fp4 e2m1 in 16 × 64-byte blocks; `w2` (experts, 4096, inter); E8M0 scales per 1×32.
  `gate_mode` interleave with `swiglu_limit` 10 (gate clamped to at most the limit, up to ± the limit, then
  SiLU(gate)·up). bf16 `hidden_states`, fp32 `topk_weights`, int32 `topk_ids` (distinct per token), bf16 `out`.
- Expert parallel: `expert_mask` over 256 global experts, ids global. No kernel here takes `num_local_tokens`; calls
  that pass it have two delivered kernels of their own: 32 local at m 2048, stored 1.483 (105.0 µs), and 64 local at
  m 1024, stored 1.142 (169.0 µs) *(field, E23)*.
- Accuracy: bounded, whole-output SQNR ≥ 10 dB against a reference that keeps activations unrounded; aiter's fp8
  activations past `AITER_BF16_FP8_MOE_BOUND` rows count as within the bound.
- Baseline: aiter's `fused_moe`. A task is timed with `AITER_BF16_FP8_MOE_BOUND=0` (fp8 activations at every row
  count); this page's own runs used 16, so below 16 rows their baseline ran bf16 activations, another aiter kernel
  family; the MoE card reads the re-timed ratios lower.

## Counter-signals

**1–8 tokens (the per-route kernel)**

- **Inter 256, m 8 (48 routes): stored 1.178, the per-route kernel's lowest** (own run 2.021) *(field, E24)*; no
  stored value under 1.05. Each route sits alone in its 16-row MFMA tile in both stages, 15 of 16 rows discarded;
  what that costs at these sizes is not measured.
- **m > 8 is not covered.** The path for more than 64 routes (mask-scan launch, routing launch, routes binned per
  local expert, four launches) runs at no measured size; m 16–256 belong to the sorted-block kernels.
- **Expert-parallel grids carry non-local routes**: stage 1 launches a workgroup row per route and the non-local ones
  exit. Stage 2 spreads K over 6 waves when a token has exactly one local route; which branch the measured inputs
  take is not recorded.
- **The baseline does not clamp** (aiter's CK-Tile decode path ignores `swiglu_limit`): check only from limit 10.
- **Scratch is allocated once per shape and shared by concurrent calls.** Two calls of one shape on two streams with
  different inputs gave wrong output on shared CUs: 32 local m 1, 2 in 2 and 20 of 20 tries; inter 256 m 2, 4, 8 in
  1, 3, 20; inter 512 m 2–8 in 15–20 (and m 8 in 15 of 20 on unrestricted streams); 64 local in none *(field, E14)*.
  That is consistent with the shared scratch, not shown by a per-call-allocation control on this kernel, and does
  not explain why 64 local did not fail. To try: allocate in the launch closure as `kernel_2.py` does (§ Code 1).

**16–256 tokens (the sorted-block kernels)**

- **Lowest stored per kernel: inter-256 1.086 at m 256 (own 1.362); 32-local 1.166 at m 64; 64-local 1.185 and
  inter-512 1.192 at m 256** *(field, E24)*. On the inter-256 kernel the baseline moved, not the kernel (§ Result);
  on the 32-local kernel at m 16–64 the kernel's time moved.
- **Output bits vary between runs**: stage 2 adds into `out` with bf16 atomics in arrival order, except the inter-256
  kernel at m 16, 32 (LDS sum in route order). Same-bytes runs need a fixed-order stage 2
  (`../moe/grouped_sorted_tokens.md` §6).
- **Activations and the intermediate pass through MX-fp8** (e4m3, E8M0 per 32) where the reference keeps them
  unrounded; every own run passed with worst violation fraction 0 *(field, E3, E4, E5, E6)*. Values that differ below
  fp8 resolution within a group lose the difference (estimated about 0 dB on a cancelling gate); aiter's fp8 path
  rounds the same way.
- **At m 16 several 32-local workgroups store the same activation rows**: same bytes from the same bf16 row, so no
  reader sees a mixed row (code read).
- **Copies of aiter's FlyDSL code (dbd8bf5bd)** in the 32-local, 64-local and inter-512 kernels: imports, environment
  reads and a few host-side lines edited; the 32-local kernel carries eight edited copies of aiter's stage builders
  (about 1.1 MB of its 1.7 MB). A later aiter fix reaches them only by copying it in.
- **Shapes are fixed in the code**: inter-256 asserts hidden 4096, inter 256, ≤ 1536 routes, no mask; inter-512
  hard-codes 256 experts, top-6, hidden 4096, inter 512; 32-local assumes 32 of 256, hidden 4096, inter 2048, ≤ 256
  tokens, builders for the five measured m only; 64-local asserts hidden = 16 × global experts, ≤ 64 local.
- **Scratch must be allocated in each call.** The four kernels do, and gave 0 differing tries under CU-limited and
  same-input checks, graph replay with three input sets, and two concurrent calls *(field, E12)*. The inter-256 GPU
  code with scratch allocated once per shape passed the first two and failed the third in 20 of 20 tries at m 32–256
  and at m 16 on shared CUs *(field, E13)*: same-input checks cannot show scratch that only receives plain stores;
  zeroed-then-atomic scratch showed in 1–2 of 200 back-to-back tries on a toy HIP op *(field, E15)*.
- **Unreached code**: inter-512's unfolded path below 256 tokens and its aiter v2 stage 2 above 256, the 64-local
  default configuration outside its table, and the copied modules' other dtypes and epilogues.

## Mechanism

**1–8 tokens: two launches, one workgroup per (route, 16 columns), no sort, no atomics.**
- Stage 1, grid (inter / 16, routes), 4 waves, 96–1536 workgroups. Expert parallel, the workgroup finds the route's
  local slot from the mask with four 64-bit `ballot`s and `ctpop` (−1: exit); column block 0 writes it for stage 2.
- K = 4096 over 4 waves (8 chunks of 128 each). Each wave stages its slice of the token row in LDS with its own lanes
  (no barrier), then issues every scale and weight load of its 8 chunks before the first MFMA, pinned in order by
  `sched_barrier`.
- Weights: one 16-byte load per lane for the gate tile and one for the up tile; each dword of 8 fp4 becomes 8 bf16
  scaled by `cvt_scalef32_pk_bf16_fp4`; one scale dword serves gate and up of two chunks. Then
  `mfma_f32_16x16x32_bf16` (`../gemm/mainloop.md` §5). Waves' partials summed through LDS in wave order
  (`../gemm/small_m.md` §4); wave 0 clamps, SiLU with `exp2`/`rcp`, stores bf16.
- Cache bit: non-temporal under expert parallelism, cached otherwise (`../moe/grouped_sorted_tokens.md` §4). At m 8
  with L2 flushed, non-temporal was 9.5–13% slower in five of six cases where 6 or 8 experts took all 48 routes and
  within 2.4% under random routing; a HIP copy's L2 hit rates 7–26% either way *(field, E19, E20)*.
- Stage 2, grid (4096 / 16, m), 6 waves, one per route; walk unrolled in blocks of 4 chunks while m × inter / 128 ≤ 8
  (runtime loop above: inter 256 at m 8, inter 512 at m 4, 8). Routes × routing weight added in LDS in route order
  (`../gemm/correctness.md` §8). Launch count at these sizes: `../moe/few_tokens.md` §1; the same plan as the
  1–2-token kernels of [fused_moe_shuffled_16x16.md](../cases/fused_moe_shuffled_16x16.md).

**16–256 tokens: routes sorted into expert blocks inside stage 1, MX-fp8 activations on scaled MFMAs, stage 2 adding
into `out`.**
- **Routing inside stage 1 up to 128 tokens.** Every stage-1 workgroup rebuilds the sort for its own block(s) in LDS
  from `topk_ids` (ballot ranks, or LDS histogram + prefix scan), publishes ids and weights for stage 2, and the grid
  zeroes `out` in stripes (`../moe/few_tokens.md` §2). At m 256 the 32-local, 64-local and inter-512 kernels run a
  separate sort+quantize launch; the 32-local one also requests W1's first k-tile per expert from stage 1's XCD (stage
  1 about 2% faster, but no L2 hits in a probe) *(field, E21)*. The inter-256 kernel has no sort: per-route stage 1 at
  m 16, from m 32 one workgroup per (expert, 32 columns) collecting its routes by ballots (§ Code 4).
  - One FlyDSL launch for sort, quantization and zeroing in place of aiter's: +12.7% at m 16 down to +4.9% at m 256
    (64-local), +14.2% to +6.3% (inter-512) *(field, E8)*. Folding it into stage 1: +5.2/+1.4/+0.8% at m 16/32/64
    (inter-512); +3.8/+3.3% at m 16/32 with a one-wave routing head (32-local); +0.8/+1.3% at m 16/64 (64-local)
    *(field, E9)*.
- **MX-fp8 activations**: one E8M0 scale per 32 from the group's absolute maximum (`cvt_scalef32_pk_fp8_bf16`, or a
  multiply and `cvt_pk_fp8_f32`); both stages run `mfma_scale_f32_16x16x128_f8f6f4` with both scales as operands. The
  32-local kernel at m 32–128 quantizes in stage 1's A loader straight into LDS. Stage 1's epilogue stores the
  intermediate as MX-fp8 (inter-256: bf16, requantized in stage 2).
- **Blocks cut to the routes**: 64-local 16-row blocks; inter-512 at most 8 routes (16 at m 256) per 32-row block,
  rows 16–31 skipped; 32-local blocks bounded by the routes. Padding rows read past the activations return zeros
  without a memory request (32-local; 64-local at m 16, 64, 128).
- **Weights non-temporal in most stages, K starts staggered.** Workgroups start their K loop at different tiles and wrap, so experts
  streamed at once do not hit the same address bits; each block's order stays fixed (`../gemm/small_m.md` §6). The
  32-local rotation in both GEMMs, paired against the version before it (the step may bundle more): +2.8% to +7.7% at
  m 16–256 *(field, E10)*. The inter-256 per-route stage 1 at m 16 reads w1 cached; with L2 flushed cached was 2–4%
  faster only when many routes shared an expert *(field, E19, E20)*.
- **Stage 2 adds into `out`** with packed bf16 atomics. The inter-256 kernel from m 64: one workgroup per (expert, 256
  or, at m 256, 512 columns); at m 16, 32 per (token, 32 columns) with a fixed-order LDS sum. Paired steps of its GPU code (a step may bundle more): per-expert stage 1 with
  expert-major stage 2: +10.4% to +21.5% at m 32–256; atomics in place of a combine kernel: +4.0% to +5.6% at m
  64–256 *(field, E11)*.
- **Occupancy and placement**: inter-256 and inter-512 preload 16 kernel arguments into SGPRs (`../gemm/small_m.md`
  §6); 64-local pads LDS to cap workgroups per CU at 7 (m 16), 10 (m 32) or 8; inter-256's per-route stage 1 places
  the routes of one expert on one XCD so each w1 tile is read from one L2 *(field, E16)*
  (`../gemm/schedule_and_locality.md` §2).

| Kernel | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| 32 local | routing in stage 1 (one-wave head); 64-column stage-2 tiles | routing in stage 1; activations quantized in the A loader | the same, LDS-histogram routing head | the same, two blocks per stage-1 workgroup | separate routing launch that also warms W1 |
| 64 local | routing in stage 1; 2-wave stage 2, K tile 128 | the same, 10 workgroups per CU | routing in stage 1; tiles dealt to XCDs in contiguous ranges | the same | separate routing launch; stage-1 K tile 1024 |
| inter 256 | per-route stage 1; per-token stage 2 | per-expert stage 1; per-token stage 2 | per-expert stage 1; expert-major atomic stage 2 | the same | the same; stage-2 weights issued before the route count is read |
| inter 512 | routing in stage 1, 8-route blocks | the same | the same | the same | separate routing launch, 16-route blocks |

**Porting** (read from the source; not timed):
- Both carried kernels take tokens, hidden, top-k, local experts and inter from the call's shapes and build once per
  shape; the SwiGLU limit is a launch argument.
- `kernel_1.py` asserts hidden and inter multiples of 256, ≤ 511 local and 512 global experts, and an even number of
  128-wide chunks per stage-1 wave (one scale dword serves two chunks). It stages the token row in LDS only when
  hidden is a multiple of 2048.
- `kernel_2.py`: the four switches are route thresholds (§ Code 3). A port to another expert count or top-k
  re-derives them; the one that issues weights before the route count is known assumes every expert is live, which
  depends on routes per expert. Another hidden or inter dim starts at its assert: LDS sizes and the K split are
  written in those dims and only 4096 / 256 ran.

## Code

Whole kernels: `sources/fused_moe_interleave_swiglu/kernel_1.py` (per-route) and `kernel_2.py` (inter-256); port from
those. `M` tokens, `D` hidden, `I` inter, `E` local experts, `G` global experts, `R` routes.

### 1. Per-route kernel: what the build takes from the shapes, and its plan

`kernel_1.py`, `_build` (from line 519): `DIRECT` is the per-route path, `UNROLL2` the unrolled stage-2 walk, and
`ws` the six scratch buffers, allocated once per shape. Not this last line: two calls of one shape at once share it
(§ Counter-signals); `kernel_2.py` allocates in its `launch` closure (line 862).

```python
DIRECT = R <= 64
KW1 = 4 if DIRECT else 1
PF1 = D // 128 // KW1 if DIRECT else 4
NT1 = 2 if G > 0 else 0
UNROLL2 = M * (I // 128) <= 8
ws = tuple(torch.empty((n,), dtype=dtype, device=device) for n, dtype in sizes)
```

### 2. Per-route kernel: the two grids and a wave's K slice in stage 1

`kernel_1.py`, `dispatch` (line 555) launches stage 1 on grid (inter / 16, routes) and `_stage2_ep` / `_stage2_tp` on
(D / 16, M); `_stage1` (line 230) gives wave `kw` chunks `c0` to `c0 + n − 1`, then `_reduce_waves` folds in wave
order (`../gemm/small_m.md` §4, `../gemm/correctness.md` §8).

```python
_stage1(X, W1, WS1, C, MAP, ROUTES, Y, LIM, IDS, MASK, NLT, LOC, D, I, E, R, TOP, BM,
        KW1, G, IDS64, HAS_NLT, DIRECT, PF1, PX1, NT1).launch(
    grid=(I // 16 // (4 // KW1), R if DIRECT else max_tiles), block=(256,),
    stream=stream)
if const_expr(G > 0):
    _stage2_ep(Y, W2, WS2, LOC, RW, OUT, D, I, TOP, BN).launch(
        grid=(D // BN, M), block=(TOP * 64,), stream=stream)
```

### 3. Inter-256 kernel: the route thresholds and the plan the build makes of them

`kernel_2.py`, module constants (line 16) and `_build` (line 747): `DIRECT` per-route stage 1, `S2EX` per-expert
atomic stage 2, `SPEC` weights issued before the route count is read, `NARROW` the 32-column per-token stage 2
(`../moe/grouped_sorted_tokens.md` §4, §6).

```python
DIRECT_MAX_ROUTES = 96
FLY_MAX_ROUTES = 1536
EXPERT_STAGE2_MIN_ROUTES = 384
SPEC_MIN_ROUTES = 1536
NARROW_STAGE2_MAX_ROUTES = 192
```

### 4. Inter-256 kernel: the grids of its four kernels and the block order of the per-route stage 1

`kernel_2.py`, `dispatch` (line 775) and `_stage1` (line 160): block `L` runs on XCD `L % 8` the 16-column tile `t16`
of route `L / 8 % R`, so the routes sharing an expert read its w1 lines from one L2
(`../gemm/schedule_and_locality.md` §2, `../moe/grouped_sorted_tokens.md` §2). The per-expert route list is
`_route_list` (line 467).

```python
L = fx.Int32(fx.gpu.block_idx.x)
q = L // 8
tile = q % R
t16 = (q // R) * 8 + L % 8
```

## Result

Own: this page's runs of 2026-11 on an MI355X, one-sided Student-t lower bound of aiter's time over the kernel's after
16 or 32 rounds of CUDA-graph replays, L2 flushed; 16–256 tokens on earlier builds with the same GPU code, every size
passing accuracy. Stored: with each kernel as delivered, one later run per kernel, the ruler's settings not stored
*(field, E24)*. Columns 1–8 are the per-route kernel, 16–256 the sorted-block kernel.

| Shape | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| 32 local of 256, inter 2048 *(field, E1, E3)* | 3.297 | 3.343 | – | – | 1.622 | 1.485 | 1.432 | 1.339 | 1.350 |
| stored | 3.112 | 2.702 | – | – | 1.512 | 1.41 | 1.166 | 1.305 | 1.279 |
| 64 local of 256, inter 2048 *(field, E17, E4)* | 2.805 | 4.053 | – | – | 1.406 | 1.363 | 1.285 | 1.243 | 1.241 |
| stored | 3.054 | 3.309 | – | – | 1.424 | 1.308 | 1.254 | 1.202 | 1.185 |
| 256 local, inter 256 *(field, E17, E5)* | 2.941 | 2.697 | 2.440 | 2.021 | 1.962 | 1.692 | 1.414 | 1.358 | 1.362 |
| stored | 2.293 | 2.097 | 1.621 | 1.178 | 1.303 | 1.19 | 1.182 | 1.152 | 1.086 |
| 256 local, inter 512 *(field, E17, E6)* | 2.991 | 2.535 | 1.853 | 1.479 | 1.662 | 1.432 | 1.318 | 1.263 | 1.250 |
| stored | 3.318 | 2.589 | 1.783 | 1.385 | 1.565 | 1.399 | 1.308 | 1.223 | 1.192 |

Own against stored: on the inter-256 sorted-block kernel the kernel times agree within 2% (5% at m 32; stored 25.1–75.2 µs, own
medians 25.42–76.50) while the baseline moved from 50.0–104.3 µs to an estimated 32.7–81.7 µs (stored speedup ×
stored kernel time). On the 32-local kernel the kernel moved: stored 30.0, 50.5, 71.6 µs at m 16, 32, 64 against own
25.87, 41.57, 55.63 *(field, E3, E5, E24)*. At 1–8 tokens the own runs give no kernel time, and their baseline ran bf16
activations.

## Evidence

- E1 [2026-11, gfx950, FlyDSL 0.3.2 (the pin of aiter dbd8bf5, installed over the image for the run), N=1, one-sided Student-t lower bound of the aiter / kernel time ratio after 16 or 32 rounds of CUDA-graph replays with L2 flushed before each call, kernel times from a rocprofiler-sdk tracer, one MI355X] speedup over aiter, the per-route kernel on 32 local of 256 experts, inter 2048: 3.297, 3.343 at m 1, 2 (3.251, 3.448 on the ruler's earlier version, E2); accuracy passed at both token counts
- E2 [2026-11, gfx950, FlyDSL ?, N=6, the earlier version of the ruler of E1; N=3 for 256 local, inter 256] range over the runs, the per-route kernel: 32 local of 256, inter 2048 m 1 3.190–3.364, m 2 3.255–3.448; 64 local of 256, inter 2048 m 1 2.756–2.886, m 2 3.929–4.120; 256 local, inter 256 m 1 2.894–2.957, m 2 2.702–2.723, m 4 2.366–2.429, m 8 1.984–2.015; 256 local, inter 512 m 1 2.894–3.051, m 2 2.467–2.592, m 4 1.831–1.880, m 8 1.496–1.512
- E3 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the ruler of E1 on one MI355X] speedup over aiter 1.622, 1.485, 1.432, 1.339, 1.350 at m 16, 32, 64, 128, 256; median kernel 25.87, 41.57, 55.63, 74.18, 78.33 µs, aiter 41.99, 61.91, 79.69, 99.51, 105.93 µs; accuracy passed, worst violation fraction 0 (32 local of 256 experts, inter 2048: an earlier build of the 32-local kernel)
- E4 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the ruler of E1 on one MI355X] speedup over aiter 1.406, 1.363, 1.285, 1.243, 1.241 at m 16, 32, 64, 128, 256; median kernel 58.16, 78.43, 110.41, 133.22, 140.32 µs, aiter 81.81, 106.91, 141.91, 166.05, 174.35 µs; accuracy passed, worst violation fraction 0 (64 local of 256 experts, inter 2048: an earlier build of the 64-local kernel)
- E5 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the ruler of E1 on one MI355X] speedup over aiter 1.962, 1.692, 1.414, 1.358, 1.362 at m 16, 32, 64, 128, 256; median kernel 25.42, 39.65, 57.21, 68.24, 76.50 µs, aiter 49.95, 67.09, 81.28, 92.76, 104.30 µs; accuracy passed, worst violation fraction 0 (256 experts local, inter 256: an earlier build of the inter-256 kernel); the same GPU code with its scratch allocated once per shape read 1.948, 1.669, 1.420, 1.333, 1.356 and 1.970, 1.687, 1.422, 1.352, 1.342
- E6 [2026-11, gfx950, FlyDSL 0.3.2, N=16 rounds, the ruler of E1 on one MI355X] speedup over aiter 1.662, 1.432, 1.318, 1.263, 1.250 at m 16, 32, 64, 128, 256; median kernel 45.67, 73.46, 108.29, 128.16, 140.47 µs, aiter 75.98, 105.59, 142.96, 163.51, 176.03 µs; accuracy passed, worst violation fraction 0 (256 experts local, inter 512: an earlier build of the inter-512 kernel)
- E8 [2026-11, gfx950, FlyDSL ?, N=?, paired timing: the version before the change over the version with it, minus one; a step may bundle more than the change named] one FlyDSL launch for sort, activation quantization and zeroing of `out` in place of aiter's: the 64-local kernel +12.7, +7.6, +5.5, +5.2, +4.9% at m 16, 32, 64, 128, 256; the inter-512 kernel +14.2, +9.4, +7.4, +6.5, +6.3%
- E9 [2026-11, gfx950, FlyDSL ?, N=?, paired timing: the version before the change over the version with it, minus one; a step may bundle more than the change named] that launch folded into stage 1: the inter-512 kernel up to 64 tokens +5.2, +1.4, +0.8% at m 16, 32, 64; the 32-local kernel at 16 tokens +2.8% at m 16, then up to 32 tokens with a one-wave routing head and the quantization before the W1 request +3.8, +3.3% at m 16, 32; the 64-local kernel at 16 and 64 tokens, dropping its prologue launch, +0.8, +1.3% at m 16, 64
- E10 [2026-11, gfx950, FlyDSL ?, N=?, paired timing: the version before the change over the version with it, minus one; a step may bundle more than the change named] the 32-local kernel, each block's K loop started at a rotated k-tile in both GEMMs: +2.8, +5.8, +7.7, +4.2, +4.4% at m 16, 32, 64, 128, 256
- E11 [2026-11, gfx950, FlyDSL ?, N=?, paired timing: the version before the change over the version with it, minus one; a step may bundle more than the change named] the inter-256 kernel's GPU code (as a build with its scratch allocated once per shape): per-expert stage 1 with in-kernel routing and an expert-major stage 2 +10.4, +21.5, +14.1, +14.6% at m 32, 64, 128, 256; bf16 atomics into `out` in place of the combine kernel +4.0, +4.8, +5.6% at m 64, 128, 256
- E12 [2026-11, gfx950, FlyDSL 0.3.2, N=20 tries per condition and token count (24 graph replays), stress checks on MI355X] 0 differing tries for the earlier builds of the 32-local, 64-local, inter-512 and inter-256 kernels at every token count under (a) same-input conditions: a stream limited to 16 CUs, one limited to 64 CUs, a second call with the same inputs on another stream, replays of one captured graph; (b) one CUDA graph replayed 24 times with three input sets copied into its buffers, each replay compared with an eager call on the same inputs; (c) two calls at once on two streams, each with its own input set and outputs, on unrestricted streams and on two streams limited to the same first 64 CUs, each compared with an eager call alone
- E13 [2026-11, gfx950, FlyDSL 0.3.2, N=20 tries per condition and token count, the checks of E12] the inter-256 kernel's GPU code with its scratch allocated once per shape in the cached compile function: under (c) wrong output at m 16 in 0 of 20 tries on unrestricted streams and 20 of 20 on the shared 64 CUs, at m 32, 64, 128 and 256 in 20 of 20 under both; under (a) and (b) 0 differing tries
- E14 [2026-11, gfx950, FlyDSL 0.3.2, N=20 tries per condition and token count, check (c) of E12 on the per-route kernel] wrong output, tries out of 20 on unrestricted streams / on the shared 64 CUs: 32 local of 256, inter 2048 m 1 0/2, m 2 0/20; 256 local, inter 256 m 1 0/0, m 2 0/1, m 4 0/3, m 8 0/20; 256 local, inter 512 m 1 0/0, m 2 0/16, m 4 0/15, m 8 15/20; 64 local of 256, inter 2048 0 at every token count
- E15 [2026-11, gfx950 (MI355X), HIP 7.15, N=200 tries per condition, two calls on two streams sharing scratch, same inputs, exact compare] scratch given plain stores of input-determined values: 0 of 200 wrong; scratch zeroed then added into with atomics: 1–2 of 200 enqueued back to back, 200 of 200 with both calls behind one event (a toy HIP routed op, not one of these kernels)
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=224 launches, `HW_REG_XCC_ID` recorded per block] block L of a launch on XCD (L + c) mod 8, one c per launch: c = 0 in 104 of 224 launches, 5–7 in the rest; blocks of one (expert, 16-column w1 tile) on more than one XCD in 0 of 32,256 groups (the inter-256 kernel's per-route stage 1, m 16, 8 and 13)
- E17 [2026-11, gfx950, FlyDSL 0.3.2, N=1, the ruler of E1, two more runs] speedup over aiter, the per-route kernel: 64 local of 256, inter 2048 2.805, 4.053 at m 1, 2 and 256 local, inter 512 2.991, 2.535, 1.853, 1.479 at m 1, 2, 4, 8 (one run); 256 local, inter 256 2.941, 2.697, 2.440, 2.021 at m 1, 2, 4, 8 (another run); accuracy passed at every token count
- E19 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=15 rounds, CUDA events, a 1 GiB read before each call, median non-temporal / cached time] stage 1 with only its w1 loads' cache bit changed: the per-route kernel's (32 local of 256, inter 2048) at m 8 (48 routes) 1.095–1.132 in 5 of 6 cases with 6 or 8 experts (0.966 with the same 6 at 256 local, inter 2048), 0.988–1.024 random; the inter-256 kernel's per-route one at m 16 and 8 1.021–1.039 with 6 or 8 experts, 0.993–1.001 random
- E20 [2026-11, gfx950 (MI355X), HIP 7.15, N=5 dispatches per arm, rocprofv3 TCC hits and misses, cache flushed before each] L2 hit rate cached / non-temporal: the inter-256 kernel's pattern at m 16 0.889 / 0.889 (6 experts) and 0.871 / 0.871 (8); the per-route kernel's (32 local of 256, inter 2048) at m 8, 6 or 8 experts, 0.070–0.258 / 0.202–0.264 (a HIP kernel with only stage 1's w1 loads, not one of these kernels)
- E21 [2026-11, gfx950 (MI355X), FlyDSL 0.3.2, N=8 rounds, CUDA graph, kernel times from a rocprofiler-sdk tracer, a 1 GiB read before each call; probe HIP 7.15, N=9 rounds] the 32-local kernel at m 256: stage 1 1.021× as fast with its routing launch's W1 requests (8 of 8 rounds); a HIP probe with the same requests and XCD placement: the next launch's L2 misses 133,296 with and without them
- E23 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's fused MoE and the kernel time stored with each kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] hidden 4096, top-6, inter 2048, an expert mask over 256 global experts and a count of local tokens: 32 local experts at m 2048 1.483 (105.0 µs); 64 local experts at m 1024 1.142 (169.0 µs); the accuracy check stored with each reads passed
- E24 [2026-12, gfx950 (MI355X), FlyDSL 0.3.2 or later as the kernels require (the version of the runs is not recorded), N=1, the speedup over aiter's fused MoE and the kernel time stored with each kernel as of this month, one run per kernel; the ruler's settings are not stored with the values] hidden 4096, top-6, SwiGLU limit 10; tokens: speedup (µs). The per-route kernel, 32 local of 256 experts, inter 2048: 1: 3.112 (9.75); 2: 2.702 (8.71); 64 local of 256, inter 2048: 1: 3.054 (8.6); 2: 3.309 (9.54); 256 experts, inter 256: 1: 2.293 (8.96); 2: 2.097 (9.76); 4: 1.621 (13.2); 8: 1.178 (20.6); 256 experts, inter 512: 1: 3.318 (10.0); 2: 2.589 (13.3); 4: 1.783 (21.2); 8: 1.385 (35.8). The sorted-block kernels, 32-local: 16: 1.512 (30.0); 32: 1.41 (50.5); 64: 1.166 (71.6); 128: 1.305 (71.8); 256: 1.279 (76.5); 64-local: 16: 1.424 (61.1); 32: 1.308 (77.0); 64: 1.254 (107.0); 128: 1.202 (132.0); 256: 1.185 (144.0); inter-256: 16: 1.303 (25.1); 32: 1.19 (41.7); 64: 1.182 (56.7); 128: 1.152 (67.6); 256: 1.086 (75.2); inter-512: 16: 1.565 (47.4); 32: 1.399 (73.0); 64: 1.308 (106.0); 128: 1.223 (126.0); 256: 1.192 (139.0); the accuracy check stored with every size reads passed
