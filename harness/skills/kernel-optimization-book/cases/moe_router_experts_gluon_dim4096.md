---
title: "Qwen2-MoE Gluon block, hidden 4096, top-10 of 512: a split-K router, fp8 experts with routing given, router + experts with fp64 logits rounded once"
kind: case
ops: [moe, fused_moe, grouped_gemm, gemm, topk]
dtypes: [bf16, fp8, fp64]
regimes: ["tokens 1-32 (router + experts)", "tokens 8-128 (experts)", "tokens 8-4096 (router)"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: measured N=1
measured:
  - {metric: "speedup over what SGLang runs for the block, lowest and highest size per op; each kernel's value from one run of the ruler (the router's on two GPUs in 2026-12, the router + experts' in one run, the experts' two in two others)", value: "router 1.189–1.2 (4096 tokens) to 2.022–2.037 (8); fp8 experts 1.076 (128) to 1.208 (8); router + experts 1.063 (32) to 1.172 (1)", gpu: MI355X, workload: "router at 8, 16, 64, 128, 256, 2232 and 4096 tokens; fp8 experts at 8, 64 and 128; router + experts at 1, 2, 4 and 32", date: "2026-11"}
---

# Qwen2-MoE block in Gluon: router, fp8 experts, router + experts (model dim 4096, 512 routed experts)

Fourteen Gluon kernels ([triton/kernels/kernel_library](../triton/kernels/kernel_library.md) §1, §2) for three ops
of Qwen3.5-397B-A17B's MoE block at TP4, model dim 4096, 512 routed experts, top-10; the experts ops add inter 256 and
a shared expert weighted by `sigmoid(hidden · shared_gate_weight)` (513). Labels as in [triton/moe](../triton/moe.md):
Q2-R router, Q2-E experts, Q2-RE router + experts, then the token count (`Q2-RE/m1`). A route is a (token, expert) pair.

## Applies when

- **Operands.** Router: hidden (bf16, tokens × 4096), router weight (bf16, 512 × 4096) → `topk_weights` (fp32),
  `topk_ids` (int32), tokens × 10. Experts: hidden, those two, `shared_gate_weight` (bf16, 1 × 4096), 513 e4m3 experts
  (gate then up rows 512 × 4096, down 4096 × 256, fp32 scales per 128 × 128) → `out` (bf16). Router + experts: both.
- **Baseline.** SGLang's `Qwen2MoeSparseMoeBlock._forward_router_experts` rebuilt on aiter ([triton/moe](../triton/moe.md)
  §1): its gfx950 small-M router where `smallm_router_supported(hidden_states)` accepts (it appends the shared expert),
  else the gate, `fused_topk` and the append; then its gfx950 small-M MoE kernel where accepted, else aiter's
  `fused_moe`. Not covered: all-to-all backends, EPLB, deterministic inference.
- **Sizes.** A kernel per token count (§ Mechanism); router + experts is 10 kernels over 68 counts, 1–16384, none
  on the ruler of § Result. **Accuracy** `bounded`: `topk_ids` exact, `topk_weights` to a tolerance, `out` to SQNR
  ([triton/moe](../triton/moe.md) §1); the 8–256 routers bitwise identical over 20 repeats *(field, E1)*.

## Counter-signals

- **The thinnest margins: router at 4096 tokens (1.189–1.2), experts at 128 (1.076), router + experts at 32 (1.063)**
  *(field, E2, E9)*.
- **A build for more rows than the call, padded with copies of a token, runs their routes too: 96 tokens on a
  128-row build make 128 × 11 = 1408 routes for 1056 real ones. Size the build to the calls.** The 72–240-token
  router + experts kernel (7 launches over a job list of 16-row expert tiles) measured 213 and 215 µs at 72 and 80
  tokens, 241–254 µs at 88–120, 1.1 at 96 (one run); an unpadded 64-row build in 6 launches, 196 µs at 64 tokens
  and 259 at 144, not timed at 96 *(field, E8)*.
- **Router at 2232 and 4096 tokens: ties and repeat runs untested** (the 20-repeat run with ties covered 8–256 only
  *(field, E1)*; both passed the ruler's accuracy check). Whether the 8–256 split sums round once is untested.

## Mechanism

| Op | Tokens, a kernel each | Launches | Decomposition |
|---|---|---|---|
| router: bf16 logits, top-10 ids and softmax weights | 8, 16, 64, 128, 256, 2232, 4096 | 2 | a split-K projection, exactly 256 programs at 8–256 tokens, then per-row selection over the stored bf16 logits: top-10 with lower-id ties, weights within 2.3e-8 of those logits *(field, E1)*; at 2232 and 4096 a large-M GEMM with multi-row selection (read from the source) |
| fp8 experts: routing given, 513 experts, aiter's 16 × 16 shuffled weights | 8, 64, 128 | 3; 5; 5 | 8 tokens: per-route split-K gate-up, activation quantization, down with the ordered 11-route sum; 64 and 128: a route sort in LDS (one CTA at 64), gate-up, quantization, down, ordered reduce (at 64: persistent stages over device-counted tasks) |
| fp8 router + experts, the same weights | 1, 2, 4, 32 | 4; 4; 4; 7 | router logits in fp64 (VALU), rounded once to bf16 (§ Code 1); every gate-up CTA replays its row's top-k; activation quantization; one CTA per output tile multiplies all a token's routes in one MFMA and keeps the diagonal; at 32 tokens fp64 MFMA router partials, a counting sort, sparse gate-up, quantization, grouped down, ordered sum |

- **Techniques.** A `@gluon.constexpr_function` for grid and geometry (§ Code 3; [triton/tuning](../triton/tuning.md)
  §14), `llvm_fn_attrs` ([triton/tuning](../triton/tuning.md) §9), top-k replayed per CTA ([triton/moe](../triton/moe.md) §4), fp64 router products
  ([triton/numerics](../triton/numerics.md) §5), a one-CTA counting sort with `atomic_scatter_add` ([triton/moe](../triton/moe.md) §6).

**Porting** (read from the code; no port was made or timed).

- **Another model dim or expert count.** Both routers hold the model dim as the literal `K: gl.constexpr = 4096` and
  512 experts as layouts and strides behind the host assert: re-derive both, with the K tiles and look-ahead.
  Q2-E/m128 asserts (tokens, model dim, inter, experts, routes) == (128, 4096, 256, 513, 11) and packs a task's
  expert, bucket start and valid rows into 10, 11 and 5 bits; the 1–8-token router + experts kernel asserts 1–8
  tokens, 4096, 256, 513.
- **Another token count.** Q2-R/m2232 accepts any (arms from 1024 to above 4096 tokens; 2232 takes `rows <= 2560`)
  and was timed at 2232 only. Q2-R/m256 (`_shape_config`) and the 1–8-token kernel (`_SCHEDULES_m1`,
  `_SCHEDULES_m2_m4_m8`) need a row in their tables, Q2-E/m128 its assert lifted and its picks made.
- **The 1–8-token kernel has no time in § Result**: 3 launches, no fp64, bf16 activation from the gate-up launch.

## Code

Entries 1 and 2 are from Q2-RE/m1, 3 and 5 from Q2-R/m256, 4 from Q2-R/m2232.

### 1. Round an fp64 logit to bf16 once (router + experts, 1 token)

Not this: float64 → fp32 → bf16, which rounds twice: on 512 crafted near-midpoint logits it erred on 260, this
helper on none (`../triton/moe.md` E4) ([triton/moe](../triton/moe.md) §5.1).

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

`_shape_config`: split, expert tile, K tile, look-ahead, routing group by row count, read by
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

`_copy_layout`: a direct-to-LDS copy writes a wave's lanes one after another, 16 bytes each, so
the copy layout is read off the padded destination's `offset_bases`: the first 3 one lane's 16 bytes, the next 6 the
64 lanes, the next log2(`num_warps`) the waves, the rest registers ([triton/gluon/layouts](../triton/gluon/layouts.md) §6.4).

```python
    wave_end = 9 + num_warps.bit_length() - 1
    return gl.DistributedLinearLayout(
        bases[:3] + bases[wave_end:], bases[3:9], bases[9:wave_end], [], shared.shape,
```

### 5. An LDS ring refilled at the top of the step (router, 256 tokens)

`_project_split_k`: the refill of stage `stage + AHEAD` goes out before the
wait and barrier, so with relaxed reads the ring holds `DEPTH = AHEAD + 2` slots. Not this: `DEPTH = AHEAD + 1` with
no barrier before the refill: four-wave toy rings, 2 ahead in 3 slots, gave wrong sums in every launch, 4 slots or 3
plus a barrier none (`../triton/gemm.md` E26) ([triton/gluon/memory](../triton/gluon/memory.md) §12).

```python
        if stage >= 0:
            gl.amd.cdna4.async_copy.wait_group(min(AHEAD, STAGES - stage - 1))
            gl.barrier()
            a = gl.amd.cdna4.async_copy.load_shared_relaxed(a_buffers[stage % DEPTH], a_dot)
```

## Result

Over what SGLang runs for the block, each kernel's value from one run of the ruler *(field, E2)* (`../triton/moe.md` E1), the
router's from two GPUs later *(field, E9)*
([triton/tuning](../triton/tuning.md) §1; split-K and look-ahead moves: [triton/tuning](../triton/tuning.md) §3):

| Tokens | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 2232 | 4096 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Router | — | — | — | 2.022–2.037 | 1.887–1.907 | — | 1.868–1.877 | 1.673–1.688 | 1.485–1.52 | 1.35–1.352 | 1.189–1.2 |
| fp8 experts | — | — | — | 1.208 | — | — | 1.171 | 1.076 | — | — | — |
| Router + experts | 1.172 | 1.145 | 1.119 | — | — | 1.063 | — | — | — | — | — |

Repeat runs on unchanged sources differ by 2.03% at the median, at most 54.8% (router + experts, 1 token).
At 256 tokens the router had read 1.967 *(field, E2)*. The fall is the baseline's: the same kernel took 8.22–8.28 µs over
SGLang 0.5.23, over 1.0.0 and on aiter 0.1.31.post1, the baseline 18.2, 13.3 and 12.4 µs *(field, E9)*. Do not use the
older timer's 1.074–1.417 at 8–128 tokens: it read 8.6–9.2 µs *(field, E9)* for these two launches and reads 8.28 for
two empty ones (`../triton/gemm.md` E19; [pitfalls/profiled_timer_floor](../pitfalls/profiled_timer_floor.md)).

## The same op at model dim 2048

Qwen3-Next-80B-A3B at TP4 (dim 2048, 512 + 1 experts, top-10, inter 128): eleven kernels, host entries
read only. One run each, baseline as in § Applies when *(field, E7)*:

| Tokens | Kernels | Speedup (time, µs) | Launches | Design, as far as the host entry shows |
|---|---|---|---|---|
| 1, 2, 4, 8, 16 | one per count; every entry accepts all five | 2.834 (13.4), 2.854 (13.5), 2.728 (14.5), 2.235 (18.4), 1.668 (27.3) | 3 | that of the 1–8-token kernel: a router launch that also quantizes the input, a gate-up of tokens + tokens × 11 routes × column tiles programs, a down that writes `out` |
| 32, 64 | one | 1.333 (50.8), 1.338 (68.3) | 5 | the grouped 32-token form in five launches: router partials with the preparation, selection, gate-up over 16-row jobs, down, ordered reduce |
| 128, 256 | one for both counts, one for 128, one for 256 | 1.157 (88.4), 1.157 (109.0); 1.186 (86.1); 1.32 (96.0) | 5 | the same five stages over a job list |
| 1024, 2048, 4096, 5120, 8192, 10240, 16384 | two, for the same seven counts | 1.095 (142.0), 1.176 (167.0), 1.264 (229.0), 1.339 (245.0), 1.387 (329.0), 1.402 (396.0), 1.563 (534.0); 1.095 (142.0), 1.179 (165.0), 1.283 (228.0), 1.342 (243.0), 1.386 (326.0), 1.404 (392.0), 1.583 (521.0) | 5 up to 2048 tokens, 7 above | a router GEMM, a selection that also quantizes, per-expert prefixes; gate-up and down in one launch up to 2048 tokens, or a route scatter, gate-up, down above; the shared expert's down with the ordered sum |

The two 1024–16384 kernels differ in substance only in a run-time or constexpr token count;
their speedups differ by at most 1.5 % at a size, inside the 2.03 % median spread of repeat runs.

## Evidence

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the library's routers run 20 times on equal inputs with ties in every row] Qwen2-MoE routers at 8–256 tokens (five kernels): projection grid 256 programs; outputs bitwise identical over the 20 repeats; ids the top-10 of the stored bf16 logits, lower id first on ties; softmax weights within 2.3e-8 of those 10 logits; 2232 and 4096 tokens and once-rounded split sums not tested
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one run of the ruler, speedup against the op's baseline] Qwen2-MoE: router 1.074 at 8 tokens and 1.967 at 256, in one run; fp8 experts 1.076 at 128 and 1.208 at 8, in two other runs; router + experts 1.063 at 32 and 1.172 at 1, in the router's run (model dim 4096, 512 routed experts, top-10)
- E7 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] tokens: speedup (µs): the five kernels for 1 to 16 tokens 1: 2.834 (13.4); 2: 2.854 (13.5); 4: 2.728 (14.5); 8: 2.235 (18.4); 16: 1.668 (27.3); the kernel for 32 and 64 tokens 32: 1.333 (50.8); 64: 1.338 (68.3); the kernel for 128 and 256 tokens 128: 1.157 (88.4); 256: 1.157 (109.0); the kernel for 128 tokens 128: 1.186 (86.1); the kernel for 256 tokens 256: 1.32 (96.0); the first kernel for 1024–16384 tokens 1024: 1.095 (142.0); 2048: 1.176 (167.0); 4096: 1.264 (229.0); 5120: 1.339 (245.0); 8192: 1.387 (329.0); 10240: 1.402 (396.0); 16384: 1.563 (534.0); the second 1024: 1.095 (142.0); 2048: 1.179 (165.0); 4096: 1.283 (228.0); 5120: 1.342 (243.0); 8192: 1.386 (326.0); 10240: 1.404 (392.0); 16384: 1.583 (521.0); accuracy passed at every size (Qwen2-MoE fp8 router + experts, model dim 2048, 512 routed experts and the shared one, top-10, intermediate dim 128)
- E8 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] tokens: speedup (µs): the 72–240-token kernel 72: 1.175 (213.0); 80: 1.162 (215.0); 88: 1.106 (242.0); 96: 1.1 (241.0); 104: 1.093 (247.0); 112: 1.119 (248.0); 120: 1.123 (254.0); 160: 1.127 (269.0); 176: 1.124 (269.0); 192: 1.131 (271.0); 208: 1.159 (274.0); 224: 1.199 (273.0); 240: 1.256 (275.0); the router + experts kernel for 32, 64 and 144 tokens 32: 1.177 (139.0); 64: 1.227 (196.0); 144: 1.152 (259.0); accuracy passed at every size (Qwen2-MoE fp8 router + experts, model dim 4096, 512 routed experts and the shared one, top-10, intermediate dim 256)
- E9 [2026-12, gfx950 (MI355X), Triton 3.8.0, aiter 0.1.31.post1, N=2 GPUs, one run each, each call's kernel time from a kernel trace in a CUDA graph of about 20 ms of calls replayed 10 times, the L2 cache flushed before each call, the flush left out, the median call; kernel and baseline in random order in each of three trials on new inputs; the speedup the geometric mean of the trials' ratios, the kernel time their median] the router at 256 tokens: 1.485 (8.27 µs) and 1.52 (8.22 µs), the baseline 12.4 µs on both; accuracy passed; the same kernel in earlier runs, N=1 each, on the aiter of SGLang's image: 2.198 (8.26) over SGLang 0.5.23 and 1.607 (8.28) over 1.0.0, the baselines 18.2 and 13.3 µs (speedup × kernel time); the other sizes in the same two runs, the speedup alone recorded: 8: 2.022, 2.037; 16: 1.887, 1.907; 64: 1.877, 1.868; 128: 1.688, 1.673; 2232: 1.35, 1.352; 4096: 1.189, 1.2; on the older timer, N=1, 8.6–9.2 µs at 8–128 tokens
