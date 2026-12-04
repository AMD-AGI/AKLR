---
title: "Qwen2-MoE block in Gluon, model dim 4096, 512 routed experts, top-10 — a split-K router of exactly 256 programs at 8–256 tokens with per-row top-10; fp8 experts with the routing given; router + experts in one call with fp64 logits rounded once"
kind: case
ops: [moe, fused_moe, grouped_gemm, gemm, topk]
dtypes: [bf16, fp8, fp64]
regimes: ["tokens 1-32 (router + experts)", "tokens 8-128 (experts)", "tokens 8-4096 (router)"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: measured N=1
measured:
  - {metric: "speedup over what SGLang runs for the block, lowest and highest size per op; each kernel's value from one reference run of the ruler (the router's and the router + experts' in one run, the experts' two in two others)", value: "router 1.074 (8 tokens) to 1.967 (256); fp8 experts 1.076 (128) to 1.208 (8); router + experts 1.063 (32) to 1.172 (1)", gpu: MI355X, workload: "router at 8, 16, 64, 128, 256, 2232 and 4096 tokens; fp8 experts at 8, 64 and 128; router + experts at 1, 2, 4 and 32", date: "2026-11"}
---

# Qwen2-MoE block in Gluon: router, fp8 experts, router + experts (model dim 4096, 512 routed experts)

Fourteen Gluon kernels ([triton/kernels/kernel_library](../triton/kernels/kernel_library.md) §1, §2) for three ops
of Qwen3.5-397B-A17B's MoE block at TP4, model dim 4096, 512 routed experts, top-10; the experts ops add inter 256 and
a shared expert weighted by `sigmoid(hidden · shared_gate_weight)` (513). Labels as in [triton/moe](../triton/moe.md):
Q2-R router, Q2-E experts, Q2-RE router + experts, then the token count (`Q2-RE/m1`). A route is a (token, expert) pair.

| File under `sources/moe_router_experts_gluon_dim4096/` | Kernel | Lines |
|---|---|---|
| `kernel_1.py` | Gluon, Q2-R/m256: the router (512 routed experts, top-10) as a split-K projection and a per-row selection, delivered for 256 tokens | 318 |
| `kernel_2.py` | Gluon, Q2-R/m2232: the same router as a large-M GEMM with multi-row selection, delivered for 2232 tokens | 358 |
| `kernel_3.py` | Gluon, Q2-E/m128: the fp8 experts with the routing given (513 experts, intermediate dim 256), delivered for 128 tokens | 413 |
| `kernel_4.py` | Gluon, the router + experts kernel now delivered for 1, 2, 4 and 8 tokens; not Q2-RE/m1, m2 or m4 as measured here: it holds no fp64 (§ Counter-signals) | 1,562 |
| `kernel_5.py` | Gluon, router + experts in 7 launches over a job list of 16-row expert tiles, rows padded to 128 or 256 with copies of the last token; delivered for 72–240 tokens (13 sizes) | 578 |

## Applies when

- **Operands.** Router: hidden (bf16, tokens × 4096), router weight (bf16, 512 × 4096) → `topk_weights` (fp32),
  `topk_ids` (int32), tokens × 10. Experts: hidden, those two, `shared_gate_weight` (bf16, 1 × 4096), 513 e4m3 experts
  (gate then up rows 512 × 4096, down 4096 × 256, fp32 scales per 128 × 128) → `out` (bf16). Router + experts: both.
- **Baseline.** SGLang's `Qwen2MoeSparseMoeBlock._forward_router_experts` rebuilt on aiter ([triton/moe](../triton/moe.md)
  §1): its gfx950 small-M router where `smallm_router_supported(hidden_states)` accepts (it appends the shared expert),
  else the gate, `fused_topk` and the append; then its gfx950 small-M MoE kernel where accepted, else aiter's
  `fused_moe`. Not covered: all-to-all backends, EPLB, deterministic inference.
- **Sizes.** A kernel per token count (§ Mechanism); router + experts is now 10 kernels over 68 counts, 1–16384, none
  on the ruler of § Result. **Accuracy** `bounded`: `topk_ids` exact, `topk_weights` to a tolerance, `out` to SQNR
  ([triton/moe](../triton/moe.md) §1); the 8–256 routers bitwise identical over 20 repeats *(field, E1)*.

## Counter-signals

- **The thinnest margins: router at 8 tokens (1.074), experts at 128 (1.076), router + experts at 32 (1.063)**
  *(field, E2)*.
- **`kernel_5.py` at 96 tokens stores 1.1 (241 µs); none of its 13 sizes is under 1.05** *(field, E8)*. To try,
  neither timed at 96: the 64-row entry of the text stored for 32, 64 and 144 tokens, which its `run` takes for every
  count but 32, unpadded, in 6 launches (196 µs at 64 tokens, 259 at 144) *(field, E8)*; a 96-row entry in
  `_TUNING` (line 16). Every count up to 128 runs the 128-row build: at 96, 32 copies of token 95 add routes, so the
  experts run 128 × 11 = 1408 routes for 1056 real ones; 213 and 215 µs at 72 and 80 tokens, 241–254 µs at 88–120
  (gate-up workers by bands on the routing's job count, not stored). Baseline, estimated as stored speedup × stored
  time, 265 µs at 96: 1.05 needs about 252 µs, which the stored 241 µs meets.
- **Router at 2232 and 4096 tokens: ties and repeat runs untested** (the 20-repeat run with ties covered 8–256 only
  *(field, E1)*; both passed the ruler's accuracy check). Whether the 8–256 split sums round once is untested.
- **The measured router + experts kernels target the former float64 reference**; later ones hold no fp64.

## Mechanism

| Op | Tokens, a kernel each | Launches | Decomposition |
|---|---|---|---|
| router: bf16 logits, top-10 ids and softmax weights | 8, 16, 64, 128, 256, 2232, 4096 | 2 | a split-K projection, exactly 256 programs at 8–256 tokens, then per-row selection over the stored bf16 logits: top-10 with lower-id ties, weights within 2.3e-8 of those logits *(field, E1)*; at 2232 and 4096 a large-M GEMM with multi-row selection (read from the source) |
| fp8 experts: routing given, 513 experts, aiter's 16 × 16 shuffled weights | 8, 64, 128 | 3; 5; 5 | 8 tokens: per-route split-K gate-up, activation quantization, down with the ordered 11-route sum; 64 and 128: a route sort in LDS (one CTA at 64), gate-up, quantization, down, ordered reduce (at 64: persistent stages over device-counted tasks) |
| fp8 router + experts, the same weights | 1, 2, 4, 32 | 4; 4; 4; 7 | router logits in fp64 (VALU), rounded once to bf16 (§ Code 1); every gate-up CTA replays its row's top-k; activation quantization; one CTA per output tile multiplies all a token's routes in one MFMA and keeps the diagonal; at 32 tokens fp64 MFMA router partials, a counting sort, sparse gate-up, quantization, grouped down, ordered sum |

- **Techniques.** A `@gluon.constexpr_function` for grid and geometry (§ Code 3; [triton/tuning](../triton/tuning.md)
  §14), `llvm_fn_attrs` ([triton/tuning](../triton/tuning.md) §9), top-k replayed per CTA ([triton/moe](../triton/moe.md) §4), fp64 router products
  ([triton/numerics](../triton/numerics.md) §5), a one-CTA counting sort with `atomic_scatter_add` ([triton/moe](../triton/moe.md) §6).
- **Resources** *(field, E3)*: VGPR 41–192 (router), 16–110 (experts), 19–128 (both); LDS up to 130 KiB; no spills.

**Porting** (read from the files; no port was made or timed).

- **Another model dim or expert count.** Both routers hold the model dim as the literal `K: gl.constexpr = 4096` and
  512 experts as layouts and strides behind the host assert: re-derive both, with the K tiles and look-ahead.
  `kernel_3.py` asserts (tokens, model dim, inter, experts, routes) == (128, 4096, 256, 513, 11) and packs a task's
  expert, bucket start and valid rows into 10, 11 and 5 bits; `kernel_4.py` asserts 1–8 tokens, 4096, 256, 513.
- **Another token count.** `kernel_2.py` accepts any (arms from 1024 to above 4096 tokens; 2232 takes `rows <= 2560`)
  and was timed at 2232 only. `kernel_1.py` (`_shape_config`) and `kernel_4.py` (`_SCHEDULES_m1`,
  `_SCHEDULES_m2_m4_m8`) need a row in their tables, `kernel_3.py` its assert lifted and its picks made.
- **`kernel_4.py` has no time in § Result**: 3 launches, no fp64, bf16 activation from the gate-up launch.

## Code

Entries 1 and 2 are from Q2-RE/m1 as measured, not carried; 3 and 5 point into `kernel_1.py`, 4 into `kernel_2.py`.

### 1. Round an fp64 logit to bf16 once (router + experts, 1 token)

Not this: float64 → fp32 → bf16, which rounds twice: on 512 crafted near-midpoint logits it erred on 260, this
helper on none *(field, E4)* ([triton/moe](../triton/moe.md) §5.1).

```python
@gluon.jit
def _round_to_bf16(value):
    approximate = value.to(gl.float32)
    bits = approximate.to(gl.int32, bitcast=True)
    midpoint = (bits & 65535) == 32768
    inexact = value != approximate.to(gl.float64)
    toward_positive = value > approximate.to(gl.float64)
    step = gl.where(toward_positive == (approximate > 0), 1, -1)
    corrected = (bits + step).to(gl.float32, bitcast=True)
    return gl.where(midpoint & inexact, corrected, approximate).to(gl.bfloat16)
```

### 2. An integer key that orders by score, then by the lower id (router + experts, 1 token)

The top-10 takes one `gl.max` per round over keys of the bf16 logit's bits made monotonic, −0 folded into 0, and the
inverted expert id in the 9 low bits: the highest score wins, the lowest id on a tie ([triton/moe](../triton/moe.md) §5.3).

```python
    bits = logits.to(gl.uint16, bitcast=True).to(gl.uint32)
    bits = gl.where((bits & 32767) == 0, 0, bits)  # -0 folded into 0
    ordered = gl.where((bits & 32768) != 0, 65535 - bits, bits | 32768)  # negative scores below positive ones
    return (ordered << 9) | (511 - experts).to(gl.uint32)  # the inverted id below the score: the lower id wins a tie
```

### 3. One function gives the host its grid and the kernel its geometry (router, 256 tokens)

`kernel_1.py` `_shape_config` (line 28): split, expert tile, K tile, look-ahead, routing group by row count, read by
kernel and host alike; its 64- and 128-row arms are not taken at its one size ([triton/moe](../triton/moe.md) §12,
[triton/tuning](../triton/tuning.md) §3).

```python
    if rows == 64:
        return _ShapeConfig(8, 32, 128, 1, 16)
    if rows == 128:
        return _ShapeConfig(4, 32, 128, 2, 4)
    return _ShapeConfig(4, 64, 64, 2, 8)
```

### 4. The async-copy layout read off the padded LDS layout (router, 2232 tokens)

`kernel_2.py` `_copy_layout` (line 12): a direct-to-LDS copy writes a wave's lanes one after another, 16 bytes each, so
the copy layout is read off the padded destination's `offset_bases`: the first 3 one lane's 16 bytes, the next 6 the
64 lanes, the next log2(`num_warps`) the waves, the rest registers ([triton/gluon/layouts](../triton/gluon/layouts.md) §6.4).

```python
    wave_end = 9 + num_warps.bit_length() - 1
    return gl.DistributedLinearLayout(
        bases[:3] + bases[wave_end:], bases[3:9], bases[9:wave_end], [], shared.shape,
```

### 5. An LDS ring refilled at the top of the step (router, 256 tokens)

`kernel_1.py` `_project_split_k` (line 61; loop at line 113): the refill of stage `stage + AHEAD` goes out before the
wait and barrier, so with relaxed reads the ring holds `DEPTH = AHEAD + 2` slots. Not this: `DEPTH = AHEAD + 1` with
no barrier before the refill: four-wave toy rings, 2 ahead in 3 slots, gave wrong sums in every launch, 4 slots or 3
plus a barrier none *(field, E5)* ([triton/gluon/memory](../triton/gluon/memory.md) §12).

```python
        if stage >= 0:
            gl.amd.cdna4.async_copy.wait_group(min(AHEAD, STAGES - stage - 1))
            gl.barrier()
            a = gl.amd.cdna4.async_copy.load_shared_relaxed(a_buffers[stage % DEPTH], a_dot)
```

## Result

Over what SGLang runs for the block, each kernel's value from one run of the ruler *(field, E2, E6)*
([triton/tuning](../triton/tuning.md) §1; split-K and look-ahead moves: [triton/tuning](../triton/tuning.md) §3):

| Tokens | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 2232 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Router | — | — | — | 1.074 | 1.219 | — | 1.295 | 1.417 | 1.967 | 1.416 | 1.226 |
| fp8 experts | — | — | — | 1.208 | — | — | 1.171 | 1.076 | — | — | — |
| Router + experts | 1.172 | 1.145 | 1.119 | — | — | 1.063 | — | — | — | — | — |

Repeat runs on unchanged sources differ by 2.03% at the median, at most 54.8% (router + experts, 1 token); the router
at 16 tokens later read 1.304 (+7.0%) *(field, E6)*.

## The same op at model dim 2048

Qwen3-Next-80B-A3B at TP4 (dim 2048, 512 + 1 experts, top-10, inter 128): eleven kernels, not carried, host entries
read only; port to this shape from them. Stored, one run each, baseline as in § Applies when *(field, E7)*:

| Tokens | Kernels | Stored speedup (time, µs) | Launches | Design, as far as the host entry shows |
|---|---|---|---|---|
| 1, 2, 4, 8, 16 | one per count; every entry accepts all five | 2.834 (13.4), 2.854 (13.5), 2.728 (14.5), 2.235 (18.4), 1.668 (27.3) | 3 | that of `kernel_4.py`: a router launch that also quantizes the input, a gate-up of tokens + tokens × 11 routes × column tiles programs, a down that writes `out` |
| 32, 64 | one | 1.333 (50.8), 1.338 (68.3) | 5 | the grouped 32-token form in five launches: router partials with the preparation, selection, gate-up over 16-row jobs, down, ordered reduce |
| 128, 256 | one for both counts, one for 128, one for 256 | 1.157 (88.4), 1.157 (109.0); 1.186 (86.1); 1.32 (96.0) | 5 | the same five stages over a job list |
| 1024, 2048, 4096, 5120, 8192, 10240, 16384 | two, for the same seven counts | 1.095 (142.0), 1.176 (167.0), 1.264 (229.0), 1.339 (245.0), 1.387 (329.0), 1.402 (396.0), 1.563 (534.0); 1.095 (142.0), 1.179 (165.0), 1.283 (228.0), 1.342 (243.0), 1.386 (326.0), 1.404 (392.0), 1.583 (521.0) | 5 up to 2048 tokens, 7 above | a router GEMM, a selection that also quantizes, per-expert prefixes; gate-up and down in one launch up to 2048 tokens, or a route scatter, gate-up, down above; the shared expert's down with the ordered sum |

None is under 1.05. The two 1024–16384 sources differ in substance only in a run-time or constexpr token count;
their stored speedups differ by at most 1.6 % at a size, inside the 2.03 % median spread of repeat runs.

## Evidence

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the library's routers run 20 times on equal inputs with ties in every row] Qwen2-MoE routers at 8–256 tokens (five kernels): projection grid 256 programs; outputs bitwise identical over the 20 repeats; ids the top-10 of the stored bf16 logits, lower id first on ties; softmax weights within 2.3e-8 of those 10 logits; 2232 and 4096 tokens and once-rounded split sums not tested
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, stored speedup against the op's baseline] Qwen2-MoE: router 1.074 at 8 tokens and 1.967 at 256, in one run; fp8 experts 1.076 at 128 and 1.208 at 8, in two other runs; router + experts 1.063 at 32 and 1.172 at 1, in the router's run (model dim 4096, 512 routed experts, top-10)
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, every kernel built and run once, each with its own `TRITON_CACHE_DIR`, on 4 GPUs; the cached `.amdgcn` and `.json` read] `num_warps`, `waves_per_eu`, VGPR (`.vgpr_count`, AGPRs included), AGPR, LDS, spills, MFMA opcodes and the count of every opcode (loads, stores and atomics included, buffer loads into LDS apart) of every kernel function of the library (a `@gluon.jit` or `@triton.jit` def of a kernel's sources) compiled while running each of the library's 154 kernels once: 897 compiled-cache records among 1709 compiled kernels, one per compilation, not deduplicated; N 3072 fp8 GEMM LDS 9, 9, 12, 36, 48, 49 KiB at M 1, 2, 4, 8, 16, 32; N 7168 at M 16, 32, 64 64.0, 66.1, 72.0 KiB; MM64-FP4 at 2048, 4096, 6144, 8192, 16384 tokens: 0 atomic instructions (global, buffer, flat, ds), popcounts (`s_bcnt`) 4, 2, 4, 8, 8; every GDN prefill kernel (26) holds `v_mfma_f32_16x16x32_bf16` and `v_mfma_f32_16x16x4_f32`; 45 GDN decode compiled kernels, 0 MFMA; RMSNorm loads with the nt bit, stores sc0 sc1 only, 16 B of LDS (all 154 Triton kernels)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 (the toy MoE N=4), test kernels and copies of the implementations' code on one GPU] DeepSeek's reference with both GEMMs' activations MXFP4-quantized moves `out` by rel L2 0.2103, max abs 31.19; a MM256-FP4/m64-form copy at 32, 128 and 256 tokens puts each route in a job of up to 16 rows of one expert, and over 20 runs at 256 tokens the tickets differ in 19 while the slot-order combine keeps one bit pattern (a float `atomic_add` in arrival order gives 20); 1000 programs of 8 ids in a 64-lane layout leave every counter at 1000; 512 crafted near-midpoint logits: f64 → f32 → bf16 wrong on 260, with the midpoint fix on 0; those 512 and 512 random values through Q2-RE/m1's helper alone: f64 → f32 → bf16 wrong on 260 of the 1024, the helper on 0; an MM64-FP4/m1024 copy storing only the rows with a local route: 239616 non-finite mismatches in `out`; a MM256-FP4/m64 copy without its fill of `Sorted`: the copy crashes, exit −6; under `launch_cooperative_grid` a counter barrier over 256 workgroups of 1024 threads finished in 0.2 ms, every program seeing every store; 4096 workgroups were refused (`hipErrorCooperativeLaunchTooLarge`); on a 2.5 GiB tensor `buffer_load` read the data at byte 2^31 − 64 and 0 at 2^31 + 64 with no fault, `gl.load` both; a toy decode MoE (32 experts, top-4, H 256, I 128, every gate-up program owning full K, no requantization) at 2 and 16 tokens against no fusion, 4 runs: each fusion alone, the other two off, saves on the ruler's timer (Kineto) top-k recomputed in the gate-up, down and combine programs 3.30–4.19 µs, SwiGLU in the gate-up epilogue 4.04–4.64 µs, down and combine in one program 4.19–4.43 µs (their replay times not recorded); the three together give call-time ratios of 0.667–0.751 replayed and 0.426–0.462 on the ruler's timer, rel L2 against no fusion 4.5e-8 and 5.1e-8; in the same runs, each taken as the last of the three with the other two on in both arms, top-k 2.89–3.87 µs and down and combine 2.94–3.73 µs (test kernels)
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, two GPU runs of synthetic one- and four-wave rings with relaxed reads and a single buffer; 2048 programs, 200 launches per delay setting, 4 settings per run (one wave: 0, 20, 39, 39 dependent loads; four waves: spin delays 0, 1, 4, 16 µs)] one-wave ring refilling the just-read slot without a barrier: 2.8–5.1 % of programs read refilled data in every launch, zero wrong in 1600 launches with it; four waves, 2 groups ahead in 3 slots: wrong sums in every launch, a pinned variant 48–89 % of outputs wrong, zero wrong with 4 slots or 3 plus a barrier; single buffer without the barrier: wrong in all 200 launches at each delay (38–72 % of outputs), zero wrong in 1600 with it; the n3072 m = 8192 kernel without that barrier passed its accuracy check in six runs
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (graph replay, 1 GiB read flush, Kineto), speedup over the baseline of SGLang's path on aiter] speedup per size, the implementation in parentheses: DeepSeek-V2/GLM DS256: 1 token 2.139 (DS256/m1), 2 2.186 (DS256/m2), 4 1.867 (DS256/m4), 8 1.521 and 16 1.245 (DS256/m8–m16), 32 1.086 (DS256/m32), 128 1.030 (DS256/m128), 256 1.160 (DS256/m256), 1024 1.402, 2048 1.329 and 3072 1.407 (DS256/m1024–m3072), 4096 1.420 and 4192 1.378 (DS256/m4096–m4192); DS512: 1 token 2.093 and 2 1.829 (DS512/m1–m2), 4 1.324 (DS512/m4), 8 1.184 (DS512/m8), 16 1.097 (DS512/m16), 256 1.043 (DS512/m256), 1024 1.152 (DS512/m1024), 2048 1.391 (DS512/m2048), 3072 1.235 (DS512/m3072), 4096 1.161 (DS512/m4096), 4192 1.166 (DS512/m4192); MiniMax-M2 FP8, 256 experts: 1, 2, 4, 8, 16 tokens 4.115, 3.755, 2.452, 1.841, 1.732 (MM256-FP8/m1–m16); 32 1.158 and 64 1.173 (MM256-FP8/m32–m64); 128 1.106 (MM256-FP8/m128); 256 1.133 (MM256-FP8/m256); 1024–16384 1.257, 1.248, 1.348, 1.372, 1.388 (MM256-FP8/m1024–m16384); FP8, 64 of 256 experts (expert_offset 192): 1, 2, 4, 8, 16 tokens 3.137, 2.912, 1.672, 1.466, 1.325 (MM64-FP8/m1–m16); 32 1.167 and 64 1.102 (MM64-FP8/m32–m64); 128 1.146 and 256 1.164 (MM64-FP8/m128–m256); 1024–16384 1.216, 1.485, 1.681, 1.770, 1.785 (MM64-FP8/m1024–m16384); MXFP4, 256 experts: 1 token 3.444 (MM256-FP4/m1), 2 3.309 (MM256-FP4/m2), 4, 8, 16 2.549, 1.977, 1.595 (MM256-FP4/m4–m16), 32 1.179 (MM256-FP4/m32), 64 1.230 (MM256-FP4/m64), 128 1.210 (MM256-FP4/m128), 256 1.178 (MM256-FP4/m256), 1024 1.352 (MM256-FP4/m1024), 2048 1.272 and 4096 1.261 (MM256-FP4/m2048–m4096), 6144 1.415 (MM256-FP4/m6144), 8192 1.423 (MM256-FP4/m8192), 16384 1.389 (MM256-FP4/m16384); MXFP4, 64 of 256 experts (expert_offset 192): 1 token 3.633 and 2 2.797 (MM64-FP4/m1–m2), 4 2.554 (MM64-FP4/m4), 8 2.113 and 16 1.555 (MM64-FP4/m8–m16), 32 1.231 and 64 1.275 (MM64-FP4/m32–m64), 128 1.190 and 256 1.194 (MM64-FP4/m128–m256), 1024 1.252 (MM64-FP4/m1024), 2048 1.318 (MM64-FP4/m2048), 4096 1.590 (MM64-FP4/m4096), 6144 1.689 (MM64-FP4/m6144), 8192 1.735 (MM64-FP4/m8192), 16384 1.619 (MM64-FP4/m16384); Qwen2-MoE router+experts: 1 token 1.172 (Q2-RE/m1), 2 1.145 (Q2-RE/m2), 4 1.119 (Q2-RE/m4), 32 1.063 (Q2-RE/m32); router: 8 tokens 1.074 (Q2-R/m8), 16 1.219 (Q2-R/m16), 64 1.295 (Q2-R/m64), 128 1.417 (Q2-R/m128), 256 1.967 (Q2-R/m256), 2232 1.416 (Q2-R/m2232), 4096 1.226 (Q2-R/m4096); fp8 experts: 8 tokens 1.208 (Q2-E/m8), 64 1.171 (Q2-E/m64), 128 1.076 (Q2-E/m128); the values come from eight runs of the ruler, each implementation's from one run; a later run re-measured 57 of the 96 sizes, by −6.3% (MM256-FP8 at 1 token, 4.115 → 3.855) to +7.0% (Q2-R at 16 tokens, 1.219 → 1.304), median change 0.9%; over repeat runs of the ruler on unchanged sources, the ratios at the same size differ by 2.03 % at the median, 6.2 % at p90 and by more than 5 % in 16 % of 1716 pairs at 170 sizes, at most 54.8 % (Q2-RE at 1 token)
- E7 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the eleven kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): the five kernels for 1 to 16 tokens 1: 2.834 (13.4); 2: 2.854 (13.5); 4: 2.728 (14.5); 8: 2.235 (18.4); 16: 1.668 (27.3); the kernel for 32 and 64 tokens 32: 1.333 (50.8); 64: 1.338 (68.3); the kernel for 128 and 256 tokens 128: 1.157 (88.4); 256: 1.157 (109.0); the kernel for 128 tokens 128: 1.186 (86.1); the kernel for 256 tokens 256: 1.32 (96.0); the first kernel for 1024–16384 tokens 1024: 1.095 (142.0); 2048: 1.176 (167.0); 4096: 1.264 (229.0); 5120: 1.339 (245.0); 8192: 1.387 (329.0); 10240: 1.402 (396.0); 16384: 1.563 (534.0); the second 1024: 1.095 (142.0); 2048: 1.179 (165.0); 4096: 1.283 (228.0); 5120: 1.342 (243.0); 8192: 1.386 (326.0); 10240: 1.404 (392.0); 16384: 1.583 (521.0); the accuracy check stored with every size reads passed (Qwen2-MoE fp8 router + experts, model dim 2048, 512 routed experts and the shared one, top-10, intermediate dim 128)
- E8 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time stored with each of the two kernels as of this month, one run per kernel; the ruler's settings are not stored with the values] tokens: speedup (µs): `kernel_5.py` 72: 1.175 (213.0); 80: 1.162 (215.0); 88: 1.106 (242.0); 96: 1.1 (241.0); 104: 1.093 (247.0); 112: 1.119 (248.0); 120: 1.123 (254.0); 160: 1.127 (269.0); 176: 1.124 (269.0); 192: 1.131 (271.0); 208: 1.159 (274.0); 224: 1.199 (273.0); 240: 1.256 (275.0); the router + experts kernel for 32, 64 and 144 tokens 32: 1.177 (139.0); 64: 1.227 (196.0); 144: 1.152 (259.0); the accuracy check stored with every size reads passed (Qwen2-MoE fp8 router + experts, model dim 4096, 512 routed experts and the shared one, top-10, intermediate dim 256)
