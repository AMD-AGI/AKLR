---
title: "MLA qkv_a projection + q and KV latent RMS norms in Gluon, N 2624 × K 6144, bf16 or fp8 weight — norms in the split-K fold launch"
kind: case
ops: [mla, attention, gemm, norm]
dtypes: [bf16, fp8, fp32]
regimes: ["tokens 1-64 (bf16 weight, 6 K splits)", "tokens 128-256 (bf16 weight, 3 K splits)", "tokens 1-80 (fp8 weight)"]
accuracy: bitwise
gens: [gfx950]
triton: 3.8.0
basis: "measured N=1 for the speedups, one run per kernel; the rest is read from the kernels' source"
measured:
  - {metric: "speedup over what SGLang runs for the step on aiter (its tuned bf16 GEMM, then its fused q and KV RMS norm), one run per kernel", value: "1.062 at 1 token and 1.093–1.123 at 12–56 (8.63–10.8 µs, the timer of E4 and E5); 1.078–1.158 at the other 16 sizes (10.8–13.0 µs up to 64 tokens, 17.2–17.4 at 128, 22.0–22.7 at 256, E1's timer)", gpu: MI355X, workload: "bf16 weight 2624 × 6144, 14 token counts from 1 to 256 over 18 kernels", date: "2026-12"}
  - {metric: "speedup over what SGLang runs for the step on aiter (per-1 × 128 quantization, the preshuffled fp8 GEMM, the fused norm, the quantization of q), one run", value: "2.34–2.503 at 1–16 tokens but 4.485 at 2; 2.167–2.204 at 18–32; 1.284–1.305 at 36–64; 1.743–1.75 at 68–80", gpu: MI355X, workload: "fp8 weight 2624 × 6144 in the 16 × 16 shuffled layout with 128 × 128 block scales, 33 token counts from 1 to 80, one kernel", date: "2026-12"}
---

# MLA qkv_a projection with the q and KV latent RMS norms in Gluon (hidden 6144, latent 2624)

Nineteen Gluon kernels for the first step of a compressed-query MLA on one rank: hidden × qkv_a weight, then the RMS
norms of the two latents. Eighteen take a bf16 weight (1–256 tokens), one an fp8 weight in aiter's 16 × 16 shuffled
layout (1–80 tokens, also quantizing q for the next projection). In all nineteen a split-K GEMM stores fp32 partials
and the launch that adds them in fixed order rounds, normalizes and stores. Related: the GEMM alone [cases/bf16_triton_small_m](bf16_triton_small_m.md); a norm alone
[cases/rmsnorm_triton_hidden6144](rmsnorm_triton_hidden6144.md); fp8 GEMM techniques
[cases/a8w8_gluon_n3072_n7168](a8w8_gluon_n3072_n7168.md), [triton/gemm](../triton/gemm.md).

## Applies when

- **Op.** Per token: latent = hidden (6144) × weightᵀ (2624 × 6144); columns 0–2047 (q) and 2048–2559 (KV) are each
  multiplied by rsqrt(mean(x²) + `eps`) over their own columns and by a bf16 norm weight; the last 64 (RoPE key) are
  returned as projected. fp8 form: hidden quantized per 128-group to e4m3 at max(amax, 1e-10) / 448, times the fp8
  weight with an fp32 scale per 128 × 128 block (21 × 48), and q's normalized bf16 latent also returned quantized
  the same way (e4m3 tokens × 2048, fp32 scales 16 × tokens, group-major).
- **Baseline.** The compressed-query branch of SGLang's `forward_absorb_rocm_prepare` (0.5.22, 0.5.23) on aiter. bf16:
  the projection through SGLang's unquantized linear (aiter's tuned GEMM), latent stored in bf16, then aiter's
  `fused_qk_rmsnorm`; the RoPE key is a view. fp8: `aiter_w8a8_block_fp8_linear` (per-1 × 128 quant, preshuffled
  GEMM), the same norm, then the 1 × 128 quant of q. Two calls for bf16, four for fp8.
- **Sizes.** bf16: 1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 128, 256 tokens, two kernels at each of 2, 4, 8, 16, 32,
  64, 128, 256. fp8: 1–16, 18, then every fourth count to 80.
- **Accuracy.** `bitwise` (no atomics; every K-split sum in fixed order, [triton/numerics](../triton/numerics.md) §8).
  Against a float32 reference that does not round the latent: normalized latents 2⁻¹² + 2⁻⁶·|y|, RoPE key 2⁻⁶ +
  (2⁻⁸ + 2⁻⁷)·|y| (bf16) or 2⁻¹² + (2⁻⁸ + 2⁻⁷)·|y| (fp8), q's codes 2⁻⁷ + (2⁻³ + 2⁻⁴)·|y|, scales 2⁻⁶ relative;
  passed at all 22 bf16 and 33 fp8 sizes. Triton 3.8 or later.

## Counter-signals

- **bf16 saves no launch against the baseline's two calls.** Every kernel stores fp32 partials and normalizes in a
  second launch; bf16 reads 1.062–1.158 on two timers *(field, E1, E4, E5)*, fp8 1.284–2.503 (four calls against two launches, three above
  64 tokens) *(field, E2, E3)*. A reduce launch costs 1.73–2.32 µs, 23–45% of a split-K call at M = 1
  ([patterns/launch_floor_small_m](../patterns/launch_floor_small_m.md), cause 4): this family pays it at every size.
  Untried: the norm in the GEMM's launch, folded by the last split ([gemm/wait_free_fold](../gemm/wait_free_fold.md);
  a separate merge took 0.03–0.65 of such a fold's costliest form in toys, [triton/authoring](../triton/authoring.md)
  §7; `../patterns/ops_in_one_launch.md`); split count: [triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §6.
- **bf16 sizes do not rank across timers.** 1 token *(field, E5)* and the 12–56-token kernel *(field, E4)* were read on a
  tracer that signals only the timed kernels, the other 16 kernels on E1's timer, which read the 1-token kernel at 11.0 µs
  against 8.63: the 1.062 there names no weakest size. On E1's timer alone the lowest were 1.07 at 40 and 1.071 at 48,
  the 12–56-token kernel's (1.114 and 1.108 in E4), then 1.078 at 16 (the other kernel there 1.158) *(field, E1, E4)*. No
  cause is visible in the source.
- **fp8 36–64 tokens: 1.284–1.305** *(field, E3)*. The 64-row producer computes and stores all 64 rows whatever the
  count; the times are flat per band (10.6–10.7 µs at 18–32, 14.8–15.1 at 36–64, 18.4–18.5 at 68–80 on 128 padded rows),
  so 36 tokens pays for 64 (read from source and the measured times; not timed).
- **fp8 2 tokens: 4.485, unexplained.** The kernel's own time sits between its neighbours'; the baseline side of that
  one run was about twice its neighbours' (estimated from the speedup and time) *(field, E2)*.
- **Two kernels of a size are separate runs:** at 128 tokens the faster time has the lower speedup
  *(field, E1)*; the speedups do not rank the two.
- **Two launches near the floor of a profiled clock** (fp8 9.02–9.73 µs, bf16 10.8–12.0 up to 16 tokens *(field, E1,
  E2)*): at about 4 µs or more a kernel, near that floor the ratio follows the launch counts.
- **The intermediate is wider than the latent:** 24 bytes a value at six splits, 12 at three, against 2 in bf16 (8.06 MB
  against 1.34 MB at 256 tokens); `torch.empty` every call ([triton/authoring](../triton/authoring.md) §6).
- **Shapes are written in.** The 8-token kernel is built for 8 tokens; its 16-row tile and pitch 3072 are literals to
  re-derive. The 12–56-token kernel's finish holds 2048, 512, 64 as literals.
- **The RoPE key becomes a copy** (a view in the baseline). **Untaken arms are not evidence** (the 12–56-token kernel's "tuned at TP4 for 64 tokens"; [triton/tuning](../triton/tuning.md) §14).
- **Read the compiled waits before changing slot counts** ([triton/gluon/memory](../triton/gluon/memory.md) §11).
- **Not covered:** counts with no kernel (bf16 3, 5–7 and between measured ones, above 256; fp8 17, 19 and the skipped
  ones, above 80); a row-major fp8 weight; another hidden size or latent split.

## Mechanism

| Step of the baseline's path | bf16 kernels | fp8, 1–64 tokens | fp8, 68–80 tokens |
|---|---|---|---|
| hidden to fp8 per 128-group | — | launch 1, in registers ahead of the MFMA; codes not stored | launch 1 of 3, stored as an fp8 panel |
| projection | launch 1, split-K: 6 splits up to 64 tokens, 3 at 128, 256 | launch 1: 6 splits (3 at 3–4 tokens), from 3 tokens also split across waves | launch 2 of 3, 6 splits |
| sum of the splits in order; round to bf16 in registers; q, KV norms; RoPE key | launch 2 | launch 2 | launch 3 |
| q to fp8 per 128-group | — | launch 2, from the registers holding bf16 q | launch 3 |

**Where the norm's reduction is.** In the second launch: a projection program holds one K split of a 16-, 32- or
64-column tile, and a row's mean square needs all 2048 (or 512) columns after the splits are added, two sums across
programs. So the epilogue only stores its fp32 accumulator, unrounded, with `.wt`, into its split's plane (§ Code 2).
A finish program holds one token's whole q or KV part in fp32 across 2, 4 or 8 waves: it adds the partials split by
split, rounds to bf16 and widens, `gl.sum(x * x)`, multiplies by `rsqrt(mean + eps)` and the norm weight (§ Code 3);
that cross-wave sum: [triton/gluon/layouts](../triton/gluon/layouts.md) §6.7.

**What the fusion removes.** The baseline's GEMM stores the tokens × 2624 latent in bf16 and its norm loads it back;
the kernels keep the rounding SGLang normalizes after as a register conversion (`.to(gl.bfloat16).to(gl.float32)`).
A split-K GEMM under a bitwise output needs a second launch anyway ([triton/gemm](../triton/gemm.md) §9;
[cases/bf16_triton_small_m](bf16_triton_small_m.md) §4): the norms ride in it, two launches, not three. A norm kernel
of its own had little to give ([cases/rmsnorm_triton_hidden6144](rmsnorm_triton_hidden6144.md)). Not a pass over memory: the partials are wider. fp8:
both quantization passes go, the input's codes living only in producer registers up to 64 tokens and q's formed in
the finish ([triton/numerics](../triton/numerics.md) §2).

**The family by size,** speedup and time, one run per kernel *(field, E1, E2, E3, E4, E5)*: bf16 at 1 token from E5 and at 12–56 from E4, fp8 at
36–80 from E3, on the tracer; the other rows on the older timer of E1 and E2, so compare rows of one timer only. Each kernel has its own copies of a
function name; "× w" is waves a program.

| Tokens (bf16 weight) | Speedup | µs | Launch 1: the projection | Launch 2: the finish | Kernel |
|---|---|---|---|---|---|
| 1 (E5) | 1.062 | 8.63 | `_project_async`, 984 × 1: 164 tiles of 16 columns × 6 splits, 128-K panels, 5 LDS stages | `_finish`, (1, 3) × 4: q, KV, RoPE key | 1-token |
| 2 | 1.144 | 11.1 | `_project_split_k`, 984 × 1, 16 columns, 256-K blocks | `_finish_compact`, 4 × 4: a q program a token, one KV and one RoPE program for both tokens | — |
| 2 | 1.147 | 10.9 | `_project_private`, 246 × 4 | `_finish`, (2, 3) × 4 | — |
| 4 | 1.149 | 10.8 | `_project_async`, 246 × 4: 64 columns, 128-K panels, 4 stages, `PRELOAD_A`, `WAVE_B` | `_finish`, (4, 3) × 4 | — |
| 4 | 1.156 | 10.8 | `_project_async`, 984 × 1, `DEPTH` 5 | `_finish`, (4, 2) × 8 | — |
| 8 | 1.124 | 11.3 | `_project_private_weights`, 246 × 4: 41 tiles of 64 columns × 6 splits, 16-row tile, 4 weight stages | `_finish`, (8, 3) × 4 | 8-token |
| 8 | 1.128 | 10.9 | `_project_async_small`, 984 × 1 | `_finish_two`, 16 × 8 | — |
| 12, 24, 40, 48, 56 (E4) | 1.093, 1.123, 1.114, 1.108, 1.106 | 9.74, 9.66, 10.1, 10.4, 10.8 | `_project`, 246 × 4: 64-row × 64-column tiles × 6 splits, 64-K steps, 4 stages | `_normalize_regular`, (tokens, 3) × 4: two q programs, one KV + RoPE | 12–56-token |
| 16 | 1.078 | 12.0 | `_project_async`, 984 × 1 | `_finish`, 32 × 8 | — |
| 16 | 1.158 | 11.2 | `_project_async`, 246 × 4: 64 columns, 128-K panels, 3 stages | `_finish`, (16, 3) × 4 | — |
| 32 | 1.111 | 12.0 | `_project_pipelined`, 246 × 4: 32-row × 64-column tiles, 64-K steps | `_finish`, 64 × 4 | — |
| 32 | 1.144 | 11.5 | `_project_async`, 246 × 4: 32-row × 64-column tiles | `_finish_fused`, (2, 32) × 8 | — |
| 64 | 1.106 | 12.5 | the 12–56-token kernel's code but for the scratch allocation: `_project`, 246 × 4 | `_normalize_regular`, (64, 3) × 4 | — |
| 64 | 1.129 | 13.0 | `_project_async`, 246 × 4: 64-row × 64-column tiles, 64-K steps | `_finish`, 128 × 4 | — |
| 128 | 1.101 | 17.2 | `_project_split`, 246 × 4: 2 row tiles of 64 × 41 column tiles × 3 splits | `_normalize`, (128, 2) × 4 | — |
| 128 | 1.108 | 17.4 | `_project`, 256 × 4, 64-row tiles, three planes of partials | `_normalize`, 256 × 4 | — |
| 256 | 1.158 | 22.0 | `_project_spare`, 246 × 8: 2 row tiles of 128 × 41 column tiles × 3 splits, 64-K steps | `_finish_split`, 512 × 4 | 256-token |
| 256 | 1.141 | 22.7 | `_project`, 256 × 8: 128-row × 64-column tiles, 3 splits, 64-K steps, 4 stages | `_finish`, 512 × 2 | — |

| Tokens (fp8 weight) | Speedup | µs | Launches before the finish | The finish |
|---|---|---|---|---|
| 1, 2 | 2.46, 4.485 | 9.02, 9.06 | `_project_native`, (164, 6) × 1: 16 columns, 6 splits of 8 K groups | `_finish`, (tokens, 2) × 4, plain Triton: q with its fp8 codes and scales; KV with the RoPE key |
| 3, 4 | 2.476, 2.503 | 9.1, 9.04 | `_project_two`, (82, 3) × 8: 4 rows × 32 columns, 3 splits of 16 groups | the same |
| 5–8 | 2.379–2.446 | 9.3–9.52 | `_project_stream_exchange`, (41, 6) × 8: 8 rows × 64 columns, 6 splits of 8 groups | the same |
| 9–16 | 2.34–2.39 | 9.56–9.73 | the same function, 16 rows | the same |
| 18–32 | 2.167–2.204 | 10.6–10.7 | `_project`, (6, 41) × 8: 32 rows × 64 columns | the same |
| 36–64 | 1.284–1.305 | 13.2–13.9 | the same function, 246 × 8: 64 rows × 64 columns | the same |
| 68–80 | 1.743–1.75 | 15.7–15.8 | `_quantize_wide`, 768 × 1, then `_project_lds`, 492 × 4: 128 padded rows as 64-row × 64-column tiles × 6 splits | the same, as a third launch |

**The projection launch in the four bf16 kernels named** (bf16 `mfma` into fp32 from async-copied LDS operands;
[triton/gemm](../triton/gemm.md) §5). 1 token: one wave on 1 × 16, ids remapped so ids equal mod 8 walk
consecutive (tile, split) pairs ([triton/gemm/small_m_gemm](../triton/gemm/small_m_gemm.md) §3), five 128-K panels in
flight, a step reads, `s_waitcnt lgkmcnt(0)`, refills the slot just read; no barrier. 8 tokens: four waves on
16 × 64 (rows 8–15 zeros), the split's A panels up front behind the only barrier, each wave owning its 16 columns of 4
weight stages, so it refills without a barrier (§ Code 5). 12–56: 64 × 64 whatever the count (rows past the
last token re-copy it), column panel `tile // 6 * 9 % 41`, 4 stages, wait, barrier, refill the stage read one step
earlier (§ Code 2), `waves_per_eu=1`. 256: eight waves on 128 × 64, A 5 slots and B 4 (112 KiB, estimated),
next copies between the two 32-K MFMAs of a step, tiles stored whole into per-tile planes (§ Code 6).

**The finish launch** (`enable_fp_fusion=False`, [triton/tuning](../triton/tuning.md) §9; run-time `eps`): one program
per q, KV, RoPE key in the 1- and 8-token kernels (§ Code 3); in the 12–56-token kernel two q programs each fold the
whole row and store half (q's partials read twice; § Code 4); in the 256-token kernel two a token across tile planes (§ Code 6).

**The fp8 kernel.** Producers up to 64 tokens quantize bf16 hidden groups in registers (scale = max(amax,
1e-10) × (1/448), codes x × `div_rn(1, scale)`, [triton/numerics](../triton/numerics.md) §2) and scale each group's
fp32 product by it and the block scale before any sum; weight byte at `n // 16 * K * 16 + k // 16 * 256 + n % 16 * 16
+ k % 16`. Unlike [cases/a8w8_gluon_n3072_n7168](a8w8_gluon_n3072_n7168.md) it splits K across programs and waves. 1–2
tokens: one unit-scale `mfma_scaled` [16, 16, 128] with K groups folded into rows, matching products kept (§ Code 7;
[triton/gemm](../triton/gemm.md) §4). 3–4: rank-3 layout on plain fp8 `mfma`, sums through fp32 LDS. 5–16: one K group
a wave, sums exchanged through LDS (§ Code 8; no `mfma_scaled` on rank 3, [triton/gluon/mfma](../triton/gluon/mfma.md)
§10). 17–64: chains of waves, all rows computed, the count masking loads. 68–80: an fp8 panel in the weight's layout,
then a 2-stage LDS ring of [32, 32, 64] `mfma_scaled`. The finish quantizes q from registers (§ Code 9).

**Porting** (read from the source; not timed). The bf16 kernels take count, hidden size and strides as constexprs.
Written in and to re-derive: at 1 token 6 splits, 128-K panels, ring depth, pitch 4096, copy swizzle `% 16 * 8` with
its read view, guards of `_projection_config`; at 8 tokens the 16-row tile, pitch 3072, `vmcnt(4 * …)`; at 12–56
2048, 1024, 512, 64, 6 splits, packet shapes, `% 41`, arms by `PITCH`; at 256 3 splits, slots 5 and 4 with their
waits, `m == 256`; the fp8 kernel asserts the four widths, bands by row count, split
count `k // (128 * pack * waves)`; K must divide every band's groups (2048 for 3–4 tokens, 3072 for the 32-row band).

## Code

The entries are the pieces that make the fusion.

### 1. The host: scratch for the partials, then two launches (12–56 tokens)

`pitch` is `n` (2624) plus 96; scratch allocated in the call, kept by nothing:

```python
    splits = 6
    pitch = n + (64 if m == 64 else 96)
    partials = torch.empty((splits * m * pitch,), device=hidden.device, dtype=torch.float32)
```

### 2. The projection's K loop and its epilogue: the fp32 tile into its split's plane (12–56 tokens)

`_project`'s K loop: `STAGES` 4, `STEPS` 16, partials `[row][split][PITCH]`, the epilogue a
`buffer_store` of `acc` with `cache=".wt"`.

```python
    acc = gl.full((BM, BN), 0, gl.float32, mma)
    for step in gl.static_range(STEPS):
        gl.amd.cdna4.async_copy.wait_group(min(STAGES - 1 - min(step, 1), STEPS - 1 - step))
        gl.barrier()
```

Not this: each split adding its tile into the output with a float atomic: 100 outputs in 100 runs on a test GEMM of
this shape ([cases/bf16_triton_small_m](bf16_triton_small_m.md) §4).

### 3. The fused finish in its plainest form: fold, round, norm, store (1 token)

`_finish_part`, one part of one token; `_finish` dispatches by part, the RoPE key with `NORM` false.
The sum is rounded to bf16 and widened before the mean square, as SGLang's bf16 latent is:

```python
    if NORM:
        value = value.to(gl.bfloat16).to(gl.float32)
        gamma = gl.load(G + d, d < WIDTH, 0).to(gl.float32)
        inv_rms = gl.rsqrt(gl.sum(value * value, 0) / WIDTH + eps)
        value = value * inv_rms * gamma
    gl.store(O + row * WIDTH + d, value, d < WIDTH)
```

### 4. Two programs for q's row, each summing the whole row's squares (12–56 tokens)

`_packet_squares` squares each lane's 8 values by `gl.dot_fma`; in `_normalize_regular` an empty asm pins `rounded`
before the split that picks the owned half:

```python
    packets = rounded.reshape((2, 256, 4)).permute((1, 0, 2))
    partial = _packet_squares(packets, 256, 8)
    square_sum = gl.sum(gl.sum(gl.sum(partial, 2), 1), 0)
    y = selected * gl.rsqrt(square_sum / 2048 + eps) * gamma
```

### 5. Each wave's weight columns through its own ring, no barrier in the loop (8 tokens)

`_project_private_weights`'s loop: `wait_group(STAGES)` lets the A group land; an inline
`s_waitcnt vmcnt(4 * min(STAGES - 1, chunks - i - 1))` counts this wave's own weight copies, then `lgkmcnt(0)`, then
the refill of the stage just read:

```python
        if i + STAGES < chunks:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                b_stages[i % STAGES], wb, bw + (i + STAGES) * BK, cache_modifier=".ca"
            )
            gl.amd.cdna4.async_copy.commit_group()
        acc = gl.amd.cdna4.mfma(a, b, acc)
```

### 6. A partial plane per tile, and the finish's addresses into it (256 tokens)

The projection's store; `_finish_split` finds column `qd` in tile `qd // 64`:

```python
    if TILE_LOCAL:
        base = P + ((pn * SPLIT + ps) * M + pm * BM) * BN
        offsets = (cm[:, None] - pm * BM) * BN + cn[None, :] - pn * BN
```

### 7. fp8: the hidden state quantized in the producer, K groups folded into the MFMA rows (1–2 tokens)

`_quantize_block` and `_packed_offset`; `_project_native` quantizes, runs one `mfma_scaled`, keeps matching groups with `_diagonal_eight`, then scales and sums:

```python
def _quantize_block(x, DTYPE: gl.constexpr):
    axis: gl.constexpr = len(x.type.shape) - 1
    scale = gl.maximum(gl.max(gl.abs(x), axis), 1e-10) * (1.0 / 448.0)
    return ((x * gl.expand_dims(gl.div_rn(1.0, scale), axis)).to(DTYPE), scale)
```

### 8. fp8: one K group a wave, the waves' sums exchanged through LDS (5–16 tokens)

`_project_stream_exchange`: each wave's MFMA product, scaled, stored to an LDS slice; one wave then sums the
eight:

```python
        dot = gl.amd.cdna4.mfma(a, b, gl.full((WAVES, M, FN), 0, gl.float32, ml))
        shared.slice(frag * FN, FN, 2).store((dot * factor[:, :, None]).to(exchange_dtype))
    value = gl.sum(shared.load(rl).to(gl.float32), 0)
```

### 9. fp8: the finish that also quantizes q

`_finish_q` (plain Triton): fold, round, norm, bf16 store, then each group's scale and codes, scales
group-major ([triton/numerics](../triton/numerics.md) §2):

```python
    y = y.to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(y), 1), 1e-10) * (1.0 / 448.0)
    codes = y * tl.math.div_rn(tl.full((GROUPS,), 1.0, tl.float32), scale)[:, None]
    tl.store(QF + row * Q + offsets, codes.to(QF.dtype.element_ty))
    tl.store(QS + group * n_tokens + row, scale)
```

## Result

One run per kernel, per size in § Mechanism. bf16 1.062–1.158 over 22 sizes on two timers *(field, E1, E4, E5)*; fp8 by band 2.34–2.503 (1–16, with 4.485 at 2),
2.167–2.204 (18–32) *(field, E2)*, 1.284–1.305 (36–64), 1.743–1.75 (68–80) *(field, E3)*. E3 was read
after the baseline's framework moved to SGLang 1.0.0, on a tracer that signals only the timed kernels: a move from E2 is
the timer's and the baseline's as much as the kernel's. E2's 1–32-token sizes read 9.02–10.7 µs, at or near the floor of
the timer they were read on (`../pitfalls/profiled_timer_floor.md`), and keep E2's values: such a reading does not hold
on another timer. Read as E3, the bf16 12–56-token kernel went from 11.7–12.6 µs to 9.66–10.8 *(field, E1, E4)*, the 1-token one
from 11.0 to 8.63 *(field, E1, E5)*: the timer's move.

## Evidence

- E1 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] tokens: speedup (µs), two kernels where two values are given: 1: 1.126 (11.0); 2: 1.144 (11.1), 1.147 (10.9); 4: 1.149 (10.8), 1.156 (10.8); 8: 1.124 (11.3), 1.128 (10.9); 12: 1.089 (11.7); 16: 1.078 (12.0), 1.158 (11.2); 24: 1.102 (12.0); 32: 1.111 (12.0), 1.144 (11.5); 40: 1.07 (12.5); 48: 1.071 (12.6); 56: 1.109 (12.6); 64: 1.106 (12.5), 1.129 (13.0); 128: 1.101 (17.2), 1.108 (17.4); 256: 1.141 (22.7), 1.158 (22.0); 12, 24, 40, 48 and 56 are one kernel; accuracy passed at every size (MLA qkv_a projection with the latent norms, bf16 weight 2624 × 6144)
- E2 [2026-12, gfx950 (MI355X), Triton 3.8 or later (its version was not recorded), N=1, the speedup over the baseline and the kernel time, one run per kernel; the ruler's settings not recorded] tokens: speedup (µs): 1: 2.46 (9.02); 2: 4.485 (9.06); 3: 2.476 (9.1); 4: 2.503 (9.04); 5: 2.421 (9.34); 6: 2.382 (9.45); 7: 2.379 (9.52); 8: 2.446 (9.3); 9: 2.355 (9.7); 10: 2.351 (9.67); 11: 2.34 (9.71); 12: 2.356 (9.73); 13: 2.359 (9.69); 14: 2.346 (9.73); 15: 2.35 (9.72); 16: 2.39 (9.56); 18: 2.172 (10.6); 20: 2.17 (10.7); 24: 2.167 (10.7); 28: 2.179 (10.7); 32: 2.204 (10.6); 36: 1.701 (14.9); 40: 1.676 (14.9); 44: 1.675 (14.8); 48: 1.69 (14.9); 52: 1.691 (14.9); 56: 1.701 (14.9); 60: 1.704 (15.0); 64: 1.709 (15.1); 68: 1.764 (18.4); 72: 1.768 (18.4); 76: 1.76 (18.5); 80: 1.77 (18.4); accuracy passed at every size (MLA qkv_a projection with the latent norms and q's fp8 quantization, fp8 weight 2624 × 6144 in the 16 × 16 shuffled layout)
- E3 [2026-12, gfx950 (MI355X), Triton version not recorded, N=1, the speedup over the baseline and the kernel time, one run per kernel, after the baseline's framework moved to SGLang 1.0.0; a kernel tracer that signals only the timed kernels, its other settings not recorded] E2's fp8 kernel and shapes; tokens: speedup (µs): 36: 1.298 (13.2); 40: 1.295 (13.3); 44: 1.291 (13.4); 48: 1.284 (13.5); 52: 1.292 (13.5); 56: 1.291 (13.6); 60: 1.305 (13.8); 64: 1.302 (13.9); 68: 1.748 (15.7); 72: 1.75 (15.7); 76: 1.743 (15.8); 80: 1.745 (15.8); confirmed on two GPUs (2026-12, MI355X, Triton 3.8.0, aiter 0.1.30.post2) at 36–80 tokens
- E4 [2026-12, N=1, as E3] E1's bf16 12–56-token kernel; tokens: speedup (µs): 12: 1.093 (9.74); 24: 1.123 (9.66); 40: 1.114 (10.1); 48: 1.108 (10.4); 56: 1.106 (10.8); the kernel time confirmed on two GPUs (2026-12, MI355X, Triton 3.8.0, aiter 0.1.30.post2) at 12–56 tokens, within 4%
- E5 [2026-12, N=1, as E3] E1's bf16 1-token kernel; tokens: speedup (µs): 1: 1.062 (8.63); the kernel time confirmed on two GPUs (2026-12, MI355X, Triton 3.8.0, aiter 0.1.30.post2), within 4%
