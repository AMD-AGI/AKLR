---
title: "MiniMax-M2 MoE layer in Gluon, fp8 experts with 128 × 128 block scales, model dim 3072, 256 routed experts, top-8 — nine kernels by token count for a rank that holds all 256 experts or 64 of them: the fp32 router on VALU dots, fp32 MFMAs or three bf16 terms; job queues from relaxed atomics or an atomic-free counting sort; both GEMM inputs quantized to fp8 per 1 × 128 in the kernels"
kind: case
ops: [moe, fused_moe, grouped_gemm]
dtypes: [fp8, bf16, fp32]
regimes: ["tokens 1-16", "tokens 32-256", "tokens 1024-16384"]
accuracy: bounded
gens: [gfx950]
triton: 3.8.0
basis: measured N=1
measured:
  - {metric: "speedup over what SGLang runs for the layer (`MiniMaxM2MoE.forward_normal` on aiter), per size, one run of the ruler per kernel", value: "4.115, 3.755, 2.452, 1.841, 1.732 at 1, 2, 4, 8, 16 tokens; 1.158, 1.173, 1.106, 1.133 at 32, 64, 128, 256; 1.257, 1.248, 1.348, 1.372, 1.388 at 1024, 2048, 4096, 8192, 16384", gpu: MI355X, workload: "MM256-FP8: all 256 experts on the rank, intermediate dim 384", date: "2026-11"}
  - {metric: "speedup over what SGLang runs for the layer (`MiniMaxM2MoE.forward_normal` on aiter), per size, one run of the ruler per kernel", value: "3.137, 2.912, 1.672, 1.466, 1.325 at 1, 2, 4, 8, 16 tokens; 1.167, 1.102, 1.146, 1.164 at 32, 64, 128, 256; 1.216, 1.485, 1.681, 1.770, 1.785 at 1024, 2048, 4096, 8192, 16384", gpu: MI355X, workload: "MM64-FP8: 64 of the 256 experts on the rank, from expert offset 192, intermediate dim 1536", date: "2026-11"}
  - {metric: "baseline time / kernel time per size, the baseline what SGLang runs for the layer on aiter; 8 paired rounds on the graph timer with the cache flushed, every kernel and the baseline in one process on the same tensors; one run on each of two GPUs, the first GPU's values", value: "MM64-FP8's kernel for 1024–16384 tokens, unchanged: 1.322, 1.4245, 1.865, 1.6778, 1.5699 at 1024, 2048, 4096, 8192, 16384 tokens (100.217–490.811 µs); two all-FlyDSL kernels built for this shape: 1.0107–1.2254 and 0.8217–1.0854; the second GPU's ratios within 0.53%", gpu: MI355X, workload: "a shape with no kernel of its own: 64 of the 256 experts on the rank, from expert offset 192, intermediate dim 384", date: "2026-12"}
---

# MiniMax-M2 MoE layer in Gluon with fp8 experts (model dim 3072, 256 routed experts)

Nine Gluon kernels for MiniMax-M2's MoE layer on one rank with fp8 experts, from the library that
[triton/kernels/kernel_library](../triton/kernels/kernel_library.md) maps; labels and techniques as in
[triton/moe](../triton/moe.md): MM256-FP8 (all 256 experts on the rank, intermediate 384, 5 kernels), MM64-FP8 (64 from
`expert_offset`, intermediate 1536, 4 kernels), then token counts (`MM256-FP8/m256`). A job is up to BM routes of one
expert, a ticket what a relaxed `atomic_add` on an expert's counter returns. The layer: fp32 router (sigmoid plus
bias, top-8 of 256, renormalized), e4m3 experts with fp32 scales per 128 × 128, both GEMM inputs quantized per 1 × 128
in the kernels ([triton/numerics](../triton/numerics.md) §2, §5). MXFP4: [cases/mxfp4_moe_gluon_dim3072](mxfp4_moe_gluon_dim3072.md).

| File under `sources/fp8_moe_gluon_dim3072/` | Kernel |
|---|---|
| `kernel_1.py` | Gluon, MM256-FP8, 1024–16384 tokens (1562 lines) |
| `kernel_2.py` | Gluon, MM64-FP8, 1024–16384 tokens; ran unchanged at intermediate dim 384 (1012 lines) |

For a neighbouring shape start from these files (§ Mechanism, Porting); DeepSeek-V2's fp8 layer has its dims
written in ([cases/fp8_moe_gluon_dim7168](fp8_moe_gluon_dim7168.md)).

## Applies when

- Operands: bf16 hidden states (tokens × 3072), fp32 router weight (256 × 3072) and correction bias, e4m3 gate-up and
  down weights of the experts held in aiter's 16 × 16 shuffled layout with fp32 per 128 × 128 block, `expert_offset`;
  bf16 `out` (on a 64-expert rank, the rank's share; [triton/moe](../triton/moe.md) §1).
- Path replaced: SGLang's `MiniMaxM2MoE.forward_normal`. The baseline reconstructs it on aiter: router as `tgemm.mm`
  with its first operand cast to fp32, then `moe_fused_gate` and `fused_moe` at `per_128x128` *(field, E1)*, without
  SGLang's small-batch sort patch; all-to-all backends, EPLB and deterministic inference stay on SGLang's path.
- Sizes: 1–16 (powers of two), 32, 64, 128, 256, 1024–16384 (powers of two) tokens per rank; no other count. MM64-FP8's
  1024–16384 kernel also ran unchanged at 64 experts, intermediate 384: SNR 34.182–34.316 dB against the baseline
  *(field, E19)* (MM256-FP8's at its own shape 33.809–34.12 dB *(field, E20)*).
- Accuracy: `bounded`, SQNR ≥ 30 dB on `out` ([triton/numerics](../triton/numerics.md) §1); all 28 sizes passed
  *(field, E2)*. Six kernels hold an integer atomic that places routes, values summed in a fixed order
  ([triton/numerics](../triton/numerics.md) §8); the library's 31 kernels with an atomic gave byte-identical outputs
  at every size in 10 runs *(field, E3)*.

## Counter-signals

- **32–256 tokens are the weakest sizes: MM256-FP8 1.106–1.173, MM64-FP8 1.102–1.167** *(field, E5)*, as in every
  MoE family of the library ([cases/mxfp4_moe_gluon_dim6144](mxfp4_moe_gluon_dim6144.md); [triton/moe](../triton/moe.md)
  §2, [triton/tuning](../triton/tuning.md) §14). Repeat runs move a ratio 2% at the median and 6% at p90 *(field, E5)*, so
  gaps of that order say nothing about designs ([triton/moe](../triton/moe.md) §11). MM256-FP8 at 1 token: 4.115,
  re-measured 3.855.
- **MM64-FP8 at 4, 8, 16 tokens: weight loads without `.cg`.** It loads them with no cache hint; `.cg` was faster in
  every pair, time without / with 1.023, 1.062, 1.096, one run *(field, E10)*
  ([triton/gluon/memory](../triton/gluon/memory.md) §6).
- **Router accuracy is shown on samples and selected inputs only.** Sampled projections matched an exact sum at all
  28 sizes, the inline bf16 terms of the bf16-MFMA routers not checked one by one *(field, E6)*; complete logits
  against fp64 at selected branches (MM256-FP8's VALU routers at 1, 2, 4, 16, its fp32-MFMA router at 32, both
  three-term routers at 1024–16384) *(field, E7)*. None of the four bf16-MFMA routers corrects residuals (§ Code 2);
  nothing guarantees the logits or the top-8 for every input
  ([triton/kernels/kernel_library](../triton/kernels/kernel_library.md) §3).
- **Untested or unmeasured**: job counts of the relaxed-atomic queues (MM64-FP8's 1024–16384 kernel replayed new
  inputs accurately under graph capture *(field, E9)*; other routings, worst-case sizing, the device early exit not,
  [triton/authoring](../triton/authoring.md) §8); counting sort against a ticket sort ([triton/moe](../triton/moe.md)
  §6); MM64-FP8's down on fp8 `mfma` at 64 tokens vs `mfma_scaled` at 32 ([triton/gluon/mfma](../triton/gluon/mfma.md)
  §2); MM256-FP8's program orders, derived from the formulas ([triton/moe](../triton/moe.md) §7).
- **`expert_offset`**: a constexpr in MM64-FP8, one value per process ([triton/authoring](../triton/authoring.md) §5);
  timed at 192, every accuracy input set but one at 0. A 64-expert rank still writes every token's row (about 10% have no held route,
  estimated) and its 32–64 combine loops over all 8 slots ([triton/moe](../triton/moe.md) §12).
- **The DPP asm scan showed no gain** over `gl.associative_scan` (MM64-FP8, 128–256): B/A 0.994–1.007, no consistent
  sign over 3 runs and no paired A/A of the noise *(field, E11)* ([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §9).
- **All-FlyDSL kernels of the layer were slower at both shapes timed** (§ Result): 1.160–1.520 and 1.531–1.726 times
  MM64-FP8's unchanged kernel at 64 experts / intermediate 384 *(field, E19)*; 1.182–2.193 and 1.482–2.153 times
  MM256-FP8's at its shape, 0.6404–0.6838 against the baseline from 2048 tokens *(field, E20)*. Read from their sources (not carried by the
  book), they run a launch per stage, 16 × 16 scaled-MFMA tiles straight from global with no LDS, and quantize SwiGLU in its own launch;
  the Gluon files put 64 or 128 routes on a four-wave program through LDS. Which difference costs was not measured.
- **MM256-FP8's 1024–16384 kernel needs every routed expert on the rank** (one expert count for logits, selection and
  sort; no `expert_offset`; 8-bit ids). On a partial rank start from MM64-FP8's file.

## Mechanism

| Tokens | MM256-FP8 | MM64-FP8 | Launches *(field, E12)* | Decomposition |
|---|---|---|---|---|
| 1–16 | one kernel | one kernel | MM256-FP8 3; MM64-FP8 4 (1–4), 6 (8–16) | router on fp32 VALU, no MFMA; MM256-FP8 runs down and combine in one launch of 8-warp CTAs per (token, column tile) |
| 32–256 | (32, 64), (128), (256) | (32, 64), (128, 256) | 5–6 | router on fp32 MFMAs (MM256-FP8 32–128, MM64-FP8 32–64), on bf16 MFMAs (MM256-FP8 256, MM64-FP8 128–256); MM64-FP8 at 256 a persistent gate-up on 48 × 96 |
| 1024–16384 | one kernel | one kernel | 6–8 | prepare or router first; router; selection and sort (MM256-FP8 chunked launches; MM64-FP8 an atomic-free SWAR counting sort: rank count, prefix scatter); gate-up with fused SwiGLU + fp8 quantization; down; combine |

- **Techniques**: one warp per route, `warps_per_cta=[8, 1, 1]` ([triton/moe](../triton/moe.md) §9); counting sort
  (§ Code 1, [triton/moe](../triton/moe.md) §6); inline asm in 6 kernels ([triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §4, §6).
- **Three-term routers** split the fp32 weight into three bf16 terms: RTZ ×3 plus an fp64 residual correction in
  the MM64-FP4 kernels from 2048 tokens ([cases/mxfp4_moe_gluon_dim3072](mxfp4_moe_gluon_dim3072.md)); RTZ, RNE, RNE in
  MM256-FP8 1024–16384; RTZ, RTZ, RNE at MM256-FP8/m256 (§ Code 2); RNE ×3 in MM64-FP8 128–256 and 1024–16384, none
  corrected ([triton/numerics](../triton/numerics.md) §5). The correction moved built-residual logits from 0 to 2^-23,
  the fp64 value *(field, E7)*.

**What the two 1024–16384 files take from the call** (read from the sources):

| | MM64-FP8, `kernel_2.py` | MM256-FP8, `kernel_1.py` |
|---|---|---|
| Launches | `_prepare_inputs` → `_router_compensated` → `_select_queue` → `_rank_counts` → `_prefix_scatter` → `_w13` → `_w2` → `_combine_7`: 8 | `_router` → `_select` → `_pack_routes` → `_staged_w13` → `_staged_down_compact` or `_staged_down` → `_combine_4`: 6; above 6144 `_prepare_router_and_quantize` first: 7 |
| Tokens, model dim | constexprs `M` (or routes `R`), `H`: one build per count; `H // 128` | the same |
| Experts on the rank | `w1.shape[0]`, `E % 4 == 0` asserted (§ Code 1) | `w1.shape[0]`, next power of two asserted 256, 8-bit ids: 129–256 |
| Routed experts | `router_weight.shape[0]`; `_select_queue` at 256, `_select_2` otherwise | the experts on the rank |
| Intermediate dim | `w1.shape[1] // 2`, used as `// 128` | the same, and `w2.shape[2]` |
| top-k | `512 % TOPK == 0 and 512 // TOPK < 256` asserted | `CHUNK % (4 * TOPK) == 0` asserted |
| `expert_offset` | constexpr of sort and combine | not read |
| Written in | 64-row tiles, 128-column and 128-K blocks, 512-route sort blocks; router tile and K step by thresholds at 1024, 2048, 4096; `PAIRED` up to 1024, `RING` from 4096; `down_group` | `_Schedule`: tile heights, groups, router K split, sort chunk, combine block, vector width and cache hint, thresholds at 1024, 2048, 4096, 6144 |

**Porting** (read from the files; not timed beyond § Result):
- Another expert count, intermediate or model dim: MM64-FP8's file as it is (constexprs from the call). Unchecked:
  both dims divisible by 128 and the model dim by the router's K step (512 to 1024 tokens, 256 to 2048, 128 above); a
  remainder is dropped silently. Not run: another expert count, model dim, routed count or top-k.
- The picks by token count are the delivered shape's (64 experts, intermediate 1536), not raced again at 384.
- MM256-FP8's file: 129–256 experts all on the rank; race `_Schedule` again at another shape.

## Code

Port from the two files. Entry 1 is from `kernel_2.py`; entries 2–6 are excerpts of kernels for other token counts,
not carried.

### 1. The rank of each route among the routes of its expert, four 8-bit counters per word (MM64-FP8, 1024–16384 tokens)

`_rank_counts` of `kernel_2.py` (line 161): the SWAR rank of every route among the same-expert routes of a 512-route
block, four experts per 32-bit word, one `gl.associative_scan` less the route's own increment
([triton/moe](../triton/moe.md) §6); `_prefix_scatter` then adds earlier blocks and experts. 8 bits hold because a
block is 512 // TOPK = 64 tokens choosing each expert once (asserted at line 170).

```python
shift = (ids & 3) * 8
increment = gl.full((512,), 1, gl.uint32, gl.SliceLayout(0, layout)) << shift
packed = gl.where(matches, increment[None, :], 0)
prefix = gl.associative_scan(packed, 1, _add) - packed
rank = prefix >> shift[None, :] & 255
```

Not this past 255 routes of one expert a block: in a test copy, 300 routes of one expert then 212 of the next gave
every route of the next a wrong rank (1, 2, 3, 4 for 0, 1, 2, 3) *(field, E18)*.

### 2. The router's fp32 weight as three bf16 terms, one bf16 MFMA accumulator each (MM256-FP8, 256 tokens)

The terms are exact unless a lower one falls below bf16's normal range, and bf16 products are exact in fp32
*(field, E3)*: only the accumulation rounds. RTZ is a bit truncation (S1) that turns a NaN with its payload in the
low 16 bits into Inf: route non-finite weights around it. No residual correction.

```python
        b0 = b.to(gl.bfloat16, fp_downcast_rounding="rtz")
        residual = b - b0.to(gl.float32)
        b1 = residual.to(gl.bfloat16, fp_downcast_rounding="rtz")
        b2 = (residual - b1.to(gl.float32)).to(gl.bfloat16)
        high = gl.amd.cdna4.mfma(a, b0, high)
        middle = gl.amd.cdna4.mfma(a, b1, middle)
        low = gl.amd.cdna4.mfma(a, b2, low)
    acc = high + (middle + low)
```

Not this: `bf16x3`. Under Gluon `mfma` compiled to the same ISA with `TRITON_F32_DEFAULT=bf16x3` as without it
*(field, E14)*. Explained in [triton/moe](../triton/moe.md) §5.1, [triton/numerics](../triton/numerics.md) §5,
[triton/gluon/mfma](../triton/gluon/mfma.md) §2.5.

### 3. fp8 quantization per 1 × 128 group, the amax taken on bf16 bit patterns (MM64-FP8, 64 tokens)

The down launch quantizes each group as it loads it: amax floored at 1e-10, scale amax / 448 corrected with its
residual, `v_rcp_f32` plus a Newton step, e4m3 cast without a clamp; at 64 tokens the amax is an integer max of bf16 bits.

```python
    if NARROW_PEAK:  # x holds bf16-rounded values: amax as an integer max of their bit patterns, sign cleared
        bits = (x.to(gl.bfloat16).to(gl.uint16, bitcast=True) & 32767).to(gl.uint16)
        peak_bits = gl.reduce(bits, 1, _max_bf16_magnitude_bits)
        peak = peak_bits.to(gl.bfloat16, bitcast=True).to(gl.float32)
    # ...
    error = gl.fma(-scale, inverse, 1.0)  # one Newton step on the reciprocal
    inverse = gl.fma(inverse, error, inverse)
    q = (x * inverse[:, None]).to(DTYPE)
```

Not this where a NaN must not win: a NaN pattern orders above Inf; map patterns above 0x7f80 to 0. Explained in
[triton/numerics](../triton/numerics.md) §2.

### 4. The weight load's cache hint chosen per job (MM256-FP8, 256 tokens)

Bit 24 of a job's descriptor marks an expert with more than `BM` routes (its jobs re-read the same weight tiles); the
worker drops `.cg` for those jobs (the hint is a constexpr, one call per branch; the first 128-K group is `.ca` in both).

```python
packed = gl.load(Jobs + job).to(gl.uint32)
if packed & 1 << 24 != 0:
    _run_w13_job(
        # ... (19 arguments, the same in both calls; ".ca" here, ".cg" in the else branch)
```

Not this: `.cg` on weights another XCD re-reads: at the two re-read sizes measured, both on other kernels, it lost at
DS512 256 tokens by 0.2–0.7% (4 runs), MM256-FP4 16384 by
17% (one run) *(field, E10)* ([triton/gluon/memory](../triton/gluon/memory.md) §6, [triton/moe](../triton/moe.md) §7).

### 5. Three K steps' operands in registers, rotated in a rolled loop (MM64-FP8, 8 tokens)

Operands load straight into MFMA layouts, so the look-ahead keeps up to three K steps' tuples in registers, rotated in
a rolled `range`; depth 2 at 1, 4, 16 tokens, 3 at 8; the second tuple cost 16–24 VGPRs, the third none *(field, E15)*
([triton/gluon/memory](../triton/gluon/memory.md) §12).

```python
for step in range(groups - 3):
    na, nb, nsa, nsb = _load_fp8_tile(
        # ... (operands, indices, the K group three ahead: split * groups + step + 3)
    )
    acc = _accumulate_fp8(a, b, sa, sb, acc)
    a, b, sa, sb = (a1, b1, sa1, sb1)
    a1, b1, sa1, sb1 = (a2, b2, sa2, sb2)
    a2, b2, sa2, sb2 = (na, nb, nsa, nsb)
```

### 6. A slot's relaxed reads retired before its refill, in a one-wave ring (MM64-FP8 router, 128–256 tokens)

Two-slot LDS ring in a one-warp launch: with one wave `gl.barrier()` emits no wait, so an inline `s_waitcnt lgkmcnt(0)`
retires the relaxed reads before the async copy refills the slot.

```python
a = gl.amd.cdna4.async_copy.load_shared_relaxed(ax0, ad)  # relaxed reads of the slot
b = gl.amd.cdna4.async_copy.load_shared_relaxed(bw0, bd)
gl.inline_asm_elementwise(  # retire them; the `=v` output is a dummy
    "s_waitcnt lgkmcnt(0)\n v_mov_b32 $0, 0",
    "=v,~{memory}",
    # ... (no operands, int32, is_pure=False, pack=1)
)
if step + 2 < steps:  # then the refill of the same slot
    _copy_router_panel(
        ax0, bw0, X, W, xo + (step + 2) * BK, wo + (step + 2) * BK
    )
```

Not this: `gl.barrier()` alone. In synthetic one-wave 2-slot rings of bank-conflicted 16 KiB tiles, 10–16% of
programs then read refilled data, none with `s_waitcnt lgkmcnt(0)` *(field, E16)*
([triton/gluon/memory](../triton/gluon/memory.md) §11, [triton/gemm](../triton/gemm.md) §5). Explained in
[triton/gluon/wave_ops](../triton/gluon/wave_ops.md) §8.

## Result

Speedups over the baseline, one run of the ruler per kernel *(field, E5)*, 1.102 to 4.115 over the 28 sizes
*(field, E17)*; the ruler: [triton/tuning](../triton/tuning.md) §1.

| Tokens | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MM256-FP8 | 4.115 | 3.755 | 2.452 | 1.841 | 1.732 | 1.158 | 1.173 | 1.106 | 1.133 | 1.257 | 1.248 | 1.348 | 1.372 | 1.388 |
| MM64-FP8 | 3.137 | 2.912 | 1.672 | 1.466 | 1.325 | 1.167 | 1.102 | 1.146 | 1.164 | 1.216 | 1.485 | 1.681 | 1.770 | 1.785 |

**The 1024–16384 files beside two all-FlyDSL kernels**, another ruler: baseline / kernel time over 8 paired rounds of
the graph timer, cache flushed, all in one process on the same tensors; first GPU's values. 64 of 256 experts
(`expert_offset` 192), intermediate 384, no kernel of its own: MM64-FP8's file unchanged, FlyDSL built for the shape
*(field, E19)*; all 256 experts, intermediate 384: MM256-FP8's kernel, FlyDSL set to 256 experts *(field, E20)*.

| Tokens | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| 64 experts: MM64-FP8's kernel, µs | 100.217 | 121.815 | 166.01 | 279.334 | 490.811 |
| Baseline / MM64-FP8's kernel | 1.322 | 1.4245 | 1.865 | 1.6778 | 1.5699 |
| Baseline / FlyDSL, 6 launches | 1.148 | 1.0107 | 1.2254 | 1.1675 | 1.0553 |
| Baseline / FlyDSL, 9 or 10 launches | 0.8781 | 0.8217 | 1.0854 | 1.0122 | 1.0182 |
| 256 experts: MM256-FP8's kernel, µs | 234.873 | 254.017 | 346.676 | 559.619 | 1025.611 |
| Baseline / MM256-FP8's kernel | 1.2667 | 1.2851 | 1.3688 | 1.4085 | 1.4063 |
| Baseline / FlyDSL, 6 launches | 1.0721 | 0.6675 | 0.661 | 0.6734 | 0.6404 |
| Baseline / FlyDSL, 9 or 10 launches | 0.8546 | 0.6551 | 0.6635 | 0.6546 | 0.6838 |

Second GPU within 0.53% (64 experts), 2.73% / 4.56% (256 experts, Gluon / FlyDSL). MM256-FP8's ratios here are 0.8–3.0%
above the first table's, inside the 6% p90 of repeat runs.

## Evidence

- E1 [2026-11, CPU (target gfx950), Triton 3.8.0, N=1, each kernel's `run` replayed on the host with its launches recorded, no GPU] the 24 fp8 GEMM sizes one launch each, the N 3072 kernel for M = 6144 rejecting independently strided A and B; at the 89 MoE sizes of 58 kernels the gate-up launch, its grid and the source of its W1; the baselines' calls: MiniMax-M2 routers `tgemm.mm` with the first operand cast to fp32, then `moe_fused_gate` and `fused_moe` at `per_1x32` (MXFP4) or `per_128x128` (FP8); GDN decode a conv update, the recurrence, the norm and the quantization; GDN prefill `causal_conv1d_fn`, `fused_gdn_gating`, `chunk_gated_delta_rule`, the norm and the quantization (`per_token_group_quant_fp8` in Qwen3.5)
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto); accuracy against each output's bound, speedup against what sglang runs for the op] every size with a recorded accuracy result passed: 198 of the 242 sizes of the library's 154 kernels, among them gated attention 9, Qwen3.5 GDN decode fp8 8 and prefill 21, MiniMax-M2 fp8 28, Qwen2-MoE fp8 7; the 44 sizes of the 20 Qwen3-Next kernels, which had no recorded result then, all passed in a later run of the ruler, the run their stored speedups are from; speedups: the MM64-FP4 kernel with the software e2m1 encoder 1.19 at 128 tokens and 1.194 at 256; the Qwen2-MoE fp8 router + experts kernels with a float64 router dot 1.172 at 1 token (on the VALU) and 1.063 at 32 (on the fp64 MFMA), 1.152 and 1.063 in a second run of the ruler with unchanged sources (image lmsysorg/sglang:v0.5.22-rocm10-mi35x)
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, runs on one GPU] the accuracy check on a `bitwise` and a `bounded` copy of one kernel ran the first input set 3 times (a first capture, the accuracy run, the repeat run) and 2 times, and bit flips planted in those runs produced no finding; bf16 × bf16 products in fp32's normal range exact for 748591 VALU and 16384 MFMA products; 512 crafted values near bf16 midpoints, alone and with 512 random values (1024): plain fp64 → fp32 → bf16 wrong on 260 either way, the nudge of the 1-token Qwen2-MoE router + experts kernel on 0; repeated calls on the same inputs: the 24 a8w8 blockwise kernels 0 non-identical outputs in 20 runs per size, the bf16 GEMM N 2624 × K 6144 1 bit pattern in 20 runs at m = 2, 4, 8, 64, the 31 bounded kernels with atomics byte-identical at every size in 10 runs (the DS512 kernel for 4096 tokens of E4 in 50); a 4096-program ticket kernel in a graph: second replay offset by 4096 without a zeroing node, identical with one (3 runs)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the kernel called 100 times with synchronization, its runtime records saved and their bytes hashed on CPU] the target block on the 128-row body (32 × 32 × 64 MFMAs) in all 100 calls, one hash of its route partials; at 15, 16, 17, 31, 32 and 33 live rows, each with the body that count selects and with the next larger one forced, the target's up codes, scales and down partials and token 0's 6144 outputs identical within each live count (1,040 hashes) (the DS512 kernel for 4096 tokens; the same check, in a run of its own, on the DS512 kernel for 256 tokens: the target on the 16-row body in all 100 calls, one hash of its route partials, no bit of its up codes, scales or down partials changed at those live rows)
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (graph replay, 1 GiB read flush, Kineto), speedup over the baseline of SGLang's path on aiter] speedup per size, the implementation in parentheses: DeepSeek-V2/GLM DS256: 1 token 2.139 (DS256/m1), 2 2.186 (DS256/m2), 4 1.867 (DS256/m4), 8 1.521 and 16 1.245 (DS256/m8–m16), 32 1.086 (DS256/m32), 128 1.030 (DS256/m128), 256 1.160 (DS256/m256), 1024 1.402, 2048 1.329 and 3072 1.407 (DS256/m1024–m3072), 4096 1.420 and 4192 1.378 (DS256/m4096–m4192); DS512: 1 token 2.093 and 2 1.829 (DS512/m1–m2), 4 1.324 (DS512/m4), 8 1.184 (DS512/m8), 16 1.097 (DS512/m16), 256 1.043 (DS512/m256), 1024 1.152 (DS512/m1024), 2048 1.391 (DS512/m2048), 3072 1.235 (DS512/m3072), 4096 1.161 (DS512/m4096), 4192 1.166 (DS512/m4192); MiniMax-M2 FP8, 256 experts: 1, 2, 4, 8, 16 tokens 4.115, 3.755, 2.452, 1.841, 1.732 (MM256-FP8/m1–m16); 32 1.158 and 64 1.173 (MM256-FP8/m32–m64); 128 1.106 (MM256-FP8/m128); 256 1.133 (MM256-FP8/m256); 1024–16384 1.257, 1.248, 1.348, 1.372, 1.388 (MM256-FP8/m1024–m16384); FP8, 64 of 256 experts (expert_offset 192): 1, 2, 4, 8, 16 tokens 3.137, 2.912, 1.672, 1.466, 1.325 (MM64-FP8/m1–m16); 32 1.167 and 64 1.102 (MM64-FP8/m32–m64); 128 1.146 and 256 1.164 (MM64-FP8/m128–m256); 1024–16384 1.216, 1.485, 1.681, 1.770, 1.785 (MM64-FP8/m1024–m16384); MXFP4, 256 experts: 1 token 3.444 (MM256-FP4/m1), 2 3.309 (MM256-FP4/m2), 4, 8, 16 2.549, 1.977, 1.595 (MM256-FP4/m4–m16), 32 1.179 (MM256-FP4/m32), 64 1.230 (MM256-FP4/m64), 128 1.210 (MM256-FP4/m128), 256 1.178 (MM256-FP4/m256), 1024 1.352 (MM256-FP4/m1024), 2048 1.272 and 4096 1.261 (MM256-FP4/m2048–m4096), 6144 1.415 (MM256-FP4/m6144), 8192 1.423 (MM256-FP4/m8192), 16384 1.389 (MM256-FP4/m16384); MXFP4, 64 of 256 experts (expert_offset 192): 1 token 3.633 and 2 2.797 (MM64-FP4/m1–m2), 4 2.554 (MM64-FP4/m4), 8 2.113 and 16 1.555 (MM64-FP4/m8–m16), 32 1.231 and 64 1.275 (MM64-FP4/m32–m64), 128 1.190 and 256 1.194 (MM64-FP4/m128–m256), 1024 1.252 (MM64-FP4/m1024), 2048 1.318 (MM64-FP4/m2048), 4096 1.590 (MM64-FP4/m4096), 6144 1.689 (MM64-FP4/m6144), 8192 1.735 (MM64-FP4/m8192), 16384 1.619 (MM64-FP4/m16384); Qwen2-MoE router+experts: 1 token 1.172 (Q2-RE/m1), 2 1.145 (Q2-RE/m2), 4 1.119 (Q2-RE/m4), 32 1.063 (Q2-RE/m32); router: 8 tokens 1.074 (Q2-R/m8), 16 1.219 (Q2-R/m16), 64 1.295 (Q2-R/m64), 128 1.417 (Q2-R/m128), 256 1.967 (Q2-R/m256), 2232 1.416 (Q2-R/m2232), 4096 1.226 (Q2-R/m4096); fp8 experts: 8 tokens 1.208 (Q2-E/m8), 64 1.171 (Q2-E/m64), 128 1.076 (Q2-E/m128); the values come from eight runs of the ruler, each implementation's from one run; a later run re-measured 57 of the 96 sizes, by −6.3% (MM256-FP8 at 1 token, 4.115 → 3.855) to +7.0% (Q2-R at 16 tokens, 1.219 → 1.304), median change 0.9%; over repeat runs of the ruler on unchanged sources, the ratios at the same size differ by 2.03 % at the median, 6.2 % at p90 and by more than 5 % in 16 % of 1716 pairs at 170 sizes, at most 54.8 % (Q2-RE at 1 token)
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one input set per size, the router launch's projection sampled against `math.fsum` with a tolerance per sample, its ISA read; not timed] 58 MiniMax-M2 router projections (hidden bf16 [M, 3072], weight fp32 [256, 3072], M from 1 to 16384): all 8520 sampled comparisons within tolerance, none non-finite; by subset (overlapping): MXFP4 1–16 tokens 10 sizes / 492 comparisons, MXFP4 1024–16384 12 / 912, FP8 1–16 10 / 180, FP8 32–256 8 / 3456, bf16-MFMA routers 18 / 1896; no MFMA in the routers at 1–16 tokens; bf16 MFMA in the MM64-FP4 kernels for 2048, 4096, 6144, 8192 and 16384 tokens, the MM256-FP8 kernels for 256 and for 1024–16384, and the MM64-FP8 kernels for 128–256 and for 1024–16384; fp32 MFMA in every other router above 16 tokens; the three bf16 terms of the MM64-FP4 routers checked on samples, the FP8 routers' inline terms not (MiniMax-M2 MoE kernels)
- E7 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per input, as in E8] 13 router branches at selected sizes (among them the VALU routers of MM256-FP8 at 1, 2, 4 and 16 tokens, the fp32 MFMA of MM256-FP8 at 32 and of MM256-FP4 for 2048–4096, for 6144 and for 8192 tokens, the bf16 three-term MFMA of MM64-FP4 for 6144 and for 8192 and of MM256-FP8 and MM64-FP8 for 1024–16384), a seed-0 random and a cancellation input each (26 inputs), plus two inputs built with nonzero weight residuals; on the 26 the kernel's error against fp64 no larger than the fp32 matmul's in L2 on 25 (the cancellation input of MM256-FP4 for 6144 tokens 1.0000934×), in max-abs on 23 (the cancellation inputs of MM256-FP4 for 2048–4096, for 6144 and for 8192 tokens 1.0319×, 1.0018×, 1.0451×), element by element on 3; in the two residual inputs (MM64-FP4 at 6144 and at 8192 tokens) 16 flags and 256 residual entries set, the fp64 correction ran, logits 0 without it and 2^-23 with it, equal to fp64 and to the fp32 matmul: error 0 on both (MiniMax-M2 MoE kernels)
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per input, complete router logits of the library kernel, of a GPU fp32 matmul (IEEE fp32 MFMA, no TF32) and of an fp64 matmul on the same inputs] MM64-FP4 at 2048 and at 4096 tokens and MM256-FP4 at 1024, 4 input distributions × 8 seeds each: the kernel's L2 error against fp64 no larger than the fp32 matmul's in 96 of 96 inputs, its max-abs error in 93 (MiniMax-M2 MXFP4 MoE kernels)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, each kernel captured into a CUDA graph, replayed and checked for accuracy; eager launches recorded by the profiler] MM256-FP4 for 16384, for 8192 and for 2048–4096 tokens and MM64-FP8 for 1024–16384: captured graphs replayed with new inputs, accurate; eager grids identical at two input sets, 6, 6, 6 and 8 launches; other routings, worst-case sizing and the device early exit not tested
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (MM64-FP4 and DS512 at 256 tokens N=4; DS256 at 2 tokens and the store A/Bs N=3), the ruler (Kineto), 4 A/B rounds per size, in time and in speedup over the baseline] weight-load `.cg` on and off at 12 sizes of 7 MoE kernels, 10 whose routing reads each weight tile about once (mean readers < 2) and 2 re-read; the ISA changed only in cache bits; accuracy passed; unchanged-binary controls within 0.37%; time without/with `.cg`: three 1-token sizes 0.995–1.004 with pairs both ways, MM256-FP8 at 2 tokens 1.037 (speedup 1.020, 3 of 4 speedup pairs agreeing), MM64-FP8 at 4/8/16 tokens 1.023/1.062/1.096, MM64-FP4 at 128 tokens 1.018 (speedup 1.016), at 256 tokens 1.028, DS256 at 2048 tokens 1.016, DS512 at 256 tokens 0.998, MM256-FP4 at 16384 tokens 0.854; `.cg` faster in every pair, in time and speedup, at six of the read-once sizes, slower in every pair at none; flipping the kernel's own hint won in every pair at MM64-FP8 at 4/8/16 tokens (time 0.909–0.982) and MM64-FP4 at 128 tokens (0.978–0.988); repeats: MM64-FP4 at 256 tokens 2.6–3.5% slower without `.cg` and DS512 at 256 tokens 0.2–0.7% slower with it (4 runs each), DS256 at 2 tokens 0.0–1.2% (3 runs, every pair the same way in two); removing `.cs` from the n = 3072 fp8 GEMM's output stores cost 1.7–1.9% at m = 6144 and gained 0.1–0.7% at m = 8193, every pair (3 runs) (MM64-FP8, MM256-FP8, MM64-FP4, MM256-FP4, DS256, DS512 and the n = 3072 fp8 GEMM)
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, the ruler (Kineto), A/B, 4 rounds per arm per run] DPP asm scan (A) against `gl.associative_scan` (B, E forced to 63), both accurate in every round; job-table builder compiled: A 6 DPP adds, 0 `ds_bpermute`, 67 instructions, B 6 `ds_bpermute`, 112 instructions; A / B µs per run at 128 tokens 153.25 / 153.44, 153.88 / 153.52, 153.06 / 153.08, at 256 tokens 158.25 / 159.74, 159.27 / 157.51, 156.29 / 156.48; B/A speedup 0.9939, 0.9987, 0.9951 at 128 tokens and 0.9942, 1.0066, 0.9996 at 256; the per-round speedups of the two arms overlap in every run (MM64-FP8, 128 and 256 tokens)
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one call per size with its device launches recorded by the profiler] MiniMax-M2 MXFP4: 3 launches at the 10 sizes of 1–16 tokens, the last a down with the weighted combine, the router over K = 3072 in every kernel but MM256-FP4 for 4–16 tokens; 5 at 32–256 tokens; 6–8 at 1024–16384, the down one design in every MM256-FP4 kernel but the one for 2048–4096 tokens, which has its own; MiniMax-M2 FP8: MM256-FP8 3 at 1–16 tokens, its down-and-combine launch 8 warps on a (token, column tile) grid, MM64-FP8 4 at 1–4 and 6 at 8–16, 5–6 at 32–256 with MM64-FP8 at 256 launching a persistent gate-up on 48 × 96 programs, MM256-FP8 6 at 1024–4096 and 7 at 8192–16384, MM64-FP8 8; GDN prefill at all 34 sizes 5–8 launches in the order prepare, chunk factors, summaries for long sequences, one sequential launch, epilogue; at the 21 Qwen3.5 sizes the final conv history the last three entries of the old history (zeros when fresh) followed by the inputs (MoE and GDN prefill kernels)
- E14 [2026-11, CPU (target gfx950), Triton 3.8.0, N=1, compiled, no GPU launch] default `gl.clamp`: one `v_med3_f32`; with `PropagateNan.ALL` one `v_cmp_u_f32` and one `v_cndmask_b32` more; `gl.maximum` with `ALL`: one `v_maximum3_f32`; a 16 × 16 × 64 fp32 `tl.dot`, both operands split by `bf16x3`: 6 bf16 MFMAs against 16 fp32 with `ieee`; Gluon `mfma` under `TRITON_F32_DEFAULT=bf16x3`: the same ISA as without it (test kernels, not library kernels)
- E15 [2026-11, gfx950, Triton 3.8.0, N=1, compile-only] `wait_group(n)` with `n` a kernel argument or a `range` variable: `CompilationError` at trace, "create_async_wait_group(): incompatible function arguments", a constexpr compiles; a 1-tuple grown in a `range` loop: "'scf.for' op different number of region iter_args and yielded values: 1 != 2", a fixed-length queue compiles; [triton/gluon/memory](../triton/gluon/memory.md) §12's rolled-ring structure for an fp8 block-scaled GEMM, M = 32, N = 4096, K = 7168, 16 columns, 2 waves, 6 slots, one step per trip: 325 instructions (1417 unrolled), 56 VGPRs, 45056 B of LDS, loop `vmcnt(12)`, drain `vmcnt(9)`, `(6)`, `(3)`, `(0)`; a weight scale `gl.load`ed at its group: `vmcnt(0)` and `vmcnt(12)` in the loop; a tuple of scales loaded with their groups' copies: `vmcnt(3)`, `(7)`, `(16)` at one step per trip, `(14)`–`(19)` at 5; a weight scale from a 1-D LDS table: 60 VGPRs, 45312 B, `vmcnt(12)`; 8 slots, 7 steps per trip: 57344 B, 88 VGPRs, `vmcnt(18)`; unrolled 96 VGPRs and 64 SGPRs, rolled 31 SGPRs, no spill; a `[64, 32]` fp32 table with a rank-2 layout: `.index(g)` fails, "rank must be equal to or one less than the shape size. Got 2 and 1", with a rank-1 layout the allocation or `.store` fails ("source has rank 2 but memdesc encoding has rank 1"); per group in a `range` loop, `.gather` (a 2-D table with `gl.full((32, 1), g)`, or a flattened table) or a rank-1 `_reinterpret` view's `.index(g)`: one 32-bit word per trip, 1 `ds_read_b32` in the one-trip loop, wider reads in the 8× unrolled one; 1 `s_barrier` per trip without a `gl.barrier()` after the staging, 0 with it; a uniform `gl.load` after an async copy or a `gl.store` → `global_load_dword`, also in a 4-trip `range` loop that LLVM unrolled; `WS.to(gl.uint64).to(gl.pointer_type(gl.float32, 4))` alone fails to compile, through [triton/gluon/memory](../triton/gluon/memory.md) §13's inline asm 4 `s_load_dword` after a copy or a store; MM64-FP8's fp8 projection kernel, M = 8, BN = 32, 2 warps: 68, 84, 84 VGPRs at look-ahead depth 1, 2, 3 (66, 90, 88 at one split), no spill (test kernels and MM64-FP8 at 1–16 tokens)
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, one process, 400 rounds with the variants in random order, outputs compared with their source tiles on the GPU; ISA of the launched binaries] 11 one-wave Gluon rings, each step `wait_group`, `load_shared_relaxed` of a slot, then its refill: with `gl.barrier()` every binary read before its DMA with no `lgkmcnt` wait between, and the static and rolled 2-slot 16 KiB bank-conflicted rings read refilled data in 400 of 400 launches (9.8–16.2 % of programs), the other nine in none; with an inline `s_waitcnt lgkmcnt(0)` added, zero wrong in all 11, 0.988–1.013× the time with `gl.barrier()` alone (synthetic rings, 4096 programs × 16 steps)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, stored speedup against the op's baseline] MiniMax-M2 FP8 MoE: lowest 1.102 at MM64-FP8 (intermediate dim 1536), 64 tokens, highest 4.115 at MM256-FP8 (intermediate dim 384), 1 token, in two runs of the ruler (model dim 3072, 256 routed experts)
- E18 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, a Gluon test kernel holding a copy of the rank count of §1, run on 512-route blocks (64 experts, expert offset 192, TOPK 8), its ranks compared with a stable ranking computed on the host] a block of 300 routes of one expert followed by 212 of the next: every rank of the next expert wrong, the first four 1, 2, 3, 4 against 0, 1, 2, 3, and 44 of the first expert's 300 ranks wrong; random routings at 64, 4000 and 4096 tokens: every rank equal to the stable ranking; a build with TOPK 3 fails at the static assert (test kernel)
- E19 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), FlyDSL 0.5.0, aiter 0.1.30, N=2, baseline time / kernel time over 8 paired rounds of the library's graph timer after one discarded, the cache flushed before each call, every kernel and the baseline in one process on the same tensors, times the medians of the rounds; each kernel's `out` compared with the baseline's in a process of its own; one run on each of two GPUs, the first GPU's values given] 64 of the 256 experts on the rank (expert offset 192), intermediate dim 384, model dim 3072, top-8, tokens 1024 / 2048 / 4096 / 8192 / 16384, µs: baseline 133.177 / 172.878 / 309.795 / 469.175 / 770.398; MM64-FP8's kernel for 1024–16384 tokens, the delivered source unchanged, 100.217 / 121.815 / 166.01 / 279.334 / 490.811, ratio 1.322 / 1.4245 / 1.865 / 1.6778 / 1.5699 (second GPU 1.3289 / 1.4307 / 1.8648 / 1.6824 / 1.5732); FlyDSL kernel of 6 launches 116.221 / 171.34 / 252.364 / 402.654 / 730.304, ratio 1.148 / 1.0107 / 1.2254 / 1.1675 / 1.0553 (second GPU 1.1445 / 1.0118 / 1.2283 / 1.1694 / 1.0589); FlyDSL kernel of 9 or 10 launches 153.42 / 210.24 / 284.506 / 465.222 / 756.576, ratio 0.8781 / 0.8217 / 1.0854 / 1.0122 / 1.0182 (second GPU 0.8789 / 0.824 / 1.0857 / 1.0141 / 1.0185); every ratio of the second GPU within 0.53% of the first's; `out` against the baseline's on both GPUs: the Gluon kernel within 0.004, SNR 34.182–34.316 dB, the FlyDSL kernels within 0.003, SNR 35.078–35.162 dB, non-finite values matching (MiniMax-M2 fp8 MoE on a shape with no kernel of its own)
- E20 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), FlyDSL 0.5.0, aiter 0.1.30, N=2, the ruler of E19] all 256 experts on the rank (expert offset 0), intermediate dim 384, model dim 3072, top-8, tokens 1024 / 2048 / 4096 / 8192 / 16384, µs: baseline 297.559 / 326.346 / 474.623 / 788.684 / 1442.157; MM256-FP8's kernel for 1024–16384 tokens 234.873 / 254.017 / 346.676 / 559.619 / 1025.611, ratio 1.2667 / 1.2851 / 1.3688 / 1.4085 / 1.4063 (second GPU 1.256 / 1.2501 / 1.3422 / 1.3832 / 1.3868; the same source launched through the library's own loader 1.2671 / 1.287 / 1.3723 / 1.4132 / 1.4067); the FlyDSL kernel of 6 launches with its expert count set to 256, 277.509 / 489.155 / 718.11 / 1171.157 / 2249.074, ratio 1.0721 / 0.6675 / 0.661 / 0.6734 / 0.6404 (second GPU 1.0312 / 0.6371 / 0.6604 / 0.6694 / 0.6399); the FlyDSL kernel of 9 or 10 launches likewise, 348.12 / 498.259 / 715.265 / 1204.59 / 2109.336, ratio 0.8546 / 0.6551 / 0.6635 / 0.6546 / 0.6838 (second GPU 0.837 / 0.6535 / 0.663 / 0.6518 / 0.6834); the Gluon kernel's ratios of the second GPU within 2.73% of the first's, the FlyDSL kernels' within 4.56%; `out` against the baseline's on both GPUs: the Gluon kernel within 0.041, SNR 33.809–34.12 dB, the FlyDSL kernels within 0.048, SNR 34.594–34.994 dB, non-finite values matching (MiniMax-M2 fp8 MoE, 256 experts on the rank)
- S1 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ConvertFpCastOpToLLVM.cpp:2127 fp32 → E4M3FN on CDNA4 via `scalePk4DowncastToFp8<CvtScaleF32PkFp8F32Op>`, scale 1.0 (:561), RTNE only (:2111); an fp8 cast marks its function with `SetFP8ClampingAttr` (:2473-2481); fp32 → bf16 RTNE in packed pairs on CDNA4 (:106), RTZ a 16-bit shift (:73-77)
