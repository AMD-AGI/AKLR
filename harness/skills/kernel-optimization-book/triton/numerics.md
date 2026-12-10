---
title: "Triton/Gluon numerics on gfx950: the contract, fp8 and MXFP4 quantization, block-scaled accumulation, transcendentals, determinism"
kind: topic
ops: [gemm, moe, attention, gdn, norm]
dtypes: [fp8, mxfp4, bf16, fp32]
regimes: [all]
gens: [gfx950]
triton: 3.8.0
sources:
  - cases/a8w8_gluon_n3072_n7168.md
  - cases/bf16_triton_small_m.md
  - cases/bmm_bf16_output_gate_gluon.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim3072.md
  - cases/fp8_moe_gluon_dim6144.md
  - cases/fp8_moe_gluon_dim6144_experts160.md
  - cases/fp8_moe_gluon_dim7168.md
  - cases/gated_attention_gluon.md
  - cases/gated_attention_many_tokens_gluon.md
  - cases/gdn_chunked_gluon.md
  - cases/gdn_step_gluon.md
  - cases/group_quant_fp8_hip_and_gemm_epilogue_triton.md
  - cases/kda_chunked_flydsl.md
  - cases/mhc_boundary_partials_triton_hidden5120.md
  - cases/mla_absorb_fp8_weight_gluon.md
  - cases/mla_one_query_gluon_12_heads.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/moe_router_experts_gluon_dim4096.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_gluon_dim3072.md
  - cases/mxfp4_moe_gluon_dim4096.md
  - cases/mxfp4_moe_gluon_dim6144.md
  - cases/paged_gqa_attention_triton_16_heads.md
  - cases/rmsnorm_triton_hidden6144.md
---

# Numerics of a Triton or Gluon kernel on gfx950

What a kernel must compute bit for bit, what it may approximate, and how the library's Triton and Gluon kernels
([kernels/kernel_library.md](kernels/kernel_library.md) §1) do both on gfx950 (MI355X) with Triton 3.8.0. MoE labels
(DS256, DS512, MM256-FP8, MM64-FP8, MM256-FP4, MM64-FP4) are [moe.md](moe.md) §1's. "Compiled for gfx950": Triton
3.8.0 wheel, no GPU.

## Route here when

- A kernel's output, or a GEMM input it produces, is fp8 E4M3FN with fp32 scales per 128, or MX (e2m1 or E4M3FN values,
  an e8m0 scale per 32) (§2, §3).
- You must decide which divisions, exponentials and roundings have to be exact and which may be fast.
- You need fp32 accuracy from bf16 or fp8 MFMAs: block-scaled GEMMs, router logits, P·V, GDN state products.
- A kernel fails its accuracy check or the repeat run of a `bitwise` op: §10 maps the failure to a cause.
- You weigh `enable_fp_fusion`, `allow_flush_denorm`, `amdgpu-ieee`, atomics, asm `v_rcp_f32`/`v_exp_f32`/`v_log_f32`.

Elsewhere: MFMA and scale layouts [gluon/mfma.md](gluon/mfma.md); inline asm [gluon/wave_ops.md](gluon/wave_ops.md);
compiled code [debugging.md](debugging.md) §3; ops [gemm.md](gemm.md), [moe.md](moe.md), [attention.md](attention.md),
[gdn.md](gdn.md); correctness gates [../gemm/correctness.md](../gemm/correctness.md).

## 1. Read the contract first

| Where | What it fixes |
|---|---|
| the determinism level | `bitwise` (every run byte-identical to the first) or `bounded`; under a bound no element may be past it |
| each output's error bound | a tolerance or an SQNR floor; an integer output (top-k ids, e8m0 bytes) has 0/0 and must equal the reference: two swapped ids of one token failed *(field, E17)* |
| the reference's docstring | rounding points to inspect, not to copy blindly (below) |

- **Both determinism levels compare runs, not kernels.** Accuracy against the reference is the bound's job. The
  `bitwise` check ran one input set three times in all *(field, E9)*: a rare race can pass (§8).
- **Tolerance** is per element, B = atol + rtol·|y|, y the reference in the output dtype. At 0/0 the output must equal
  the reference: move such a tensor without arithmetic. With one output rounding allowed against the unrounded
  reference, the round-to-nearest bf16 output passed and elements moved one step further failed *(field, E2)*.
- **SQNR floor** is one budget for the whole output; noise powers add. MXFP4 MoE outputs have 10 dB, where the
  MXFP4 activations alone come to about 13.5 (DeepSeek-V2) and 13.2 dB (MiniMax-M2) *(field, E2)*, so a further
  independent error must stay above about 12.6–12.8 dB (estimated). MiniMax-M2 fp8: 30 dB against about 36 dB for its
  fp8 activations.
- **Common bounds** (Primus-Turbo's): atol = rtol of 1e-4 (fp32), 1e-2 (bf16, fp16), 1e-1 (fp8); SQNR 45 dB (bf16
  GEMM), 50 (fp16), 25 (fp8 e4m3), 20 (e5m2), 10 (fp4), 20 (fp8 attention), 20 and 10 (MXFP8 and MXFP4 MoE).
  Accumulate in fp32 even under the loose ones: a bf16 running sum fails (§10).
- **Non-finite values must match under every bound**, SQNR included: a stray NaN fails, and so does a saturated finite
  value where the reference overflows to ±Inf (§2).
- **A bound is calibrated on the op's input distributions.** The a8w8 block scales are drawn from 2^U[-3, 0]; a wider
  2^U[-1, 1] put one element over the bound on a FlyDSL K 1024 GEMM (not Triton) *(field, E18)*, while a Triton test
  with 3 seeds of 4096 × 256 found none over in either *(field, E8)*. No guarantee for every input.

**Inspect the reference's rounding points, then check the outputs against the bound.** Neither "copy every rounding" nor
"anything fits the budget" held. Dropping one failed twice: a Qwen2-MoE router ranking unrounded fp32 logits changed the
ids of 97 of 256 tokens *(field, E2)*, a Qwen3.5 GDN decode kernel without its per-tap bf16 rounding failed values and
state *(field, E17)*, though both came closer to an unrounded float64 reference. Dropping one passed three times (GDN
prefill quantizing the fp32 precursor, DS512 without its router-logit rounding, gated attention keeping fp32 before the
gate *(field, E24)*): passing is not non-inferiority. Adding one can fail too: a bf16 round trip on each GDN prefill
conv tap product hit 12.56 times the bound *(field, E17)*. One input set settles neither way.

**Compute in fp32: a 16-bit tensor is not widened.** A Python float next to a bf16 tensor takes bf16, and bf16 with
bf16 stays bf16 except in `/` and `%` (S10): `x * 1.4426950408889634` multiplies by 1.4453125, and `gl.sum` of bf16
rounds every partial sum to bf16. Convert each 16-bit load with `.to(gl.float32)` first, or pass `dtype=gl.float32` to
`gl.sum`.

Spend the rest on fewer instructions: one reciprocal per group instead of a division per value (317 against 642 in a
16 × 128 epilogue), a bare `v_rcp_f32` or `gl.exp2` (23 and 24 against 33 on 64 values), bf16 MFMAs (4 against 32
fp32 in a 32 × 64 × 32 `tl.dot`); when each is accurate enough: §2, §4, §5, §6. Extra bf16 roundings inside MoE experts
(gate/up, SiLU, route contributions) spend the budget: about 33 to 38 dB on the test inputs against a 25 dB bound in the
Qwen2-MoE fp8 experts kernel.

## 2. The fused fp8 group-quant epilogue (groups of 128)

52 library kernels output E4M3FN with an fp32 scale per 128 values (gated attention, GDN decode and prefill) for the
next block-fp8 linear; 16 MoE kernels quantize their own GEMM inputs per 1×128 the same way. The recipe is in
[cases/gdn_chunked_gluon](../cases/gdn_chunked_gluon.md) §5.

- **Check quantization against the output's bound.** References quantize the bf16-rounded output. Quantizing the fp32
  precursor instead failed a two-rounding bound on synthetic groups *(field, E10)* but passed a GDN prefill kernel's own
  bounds (peak 0.64 of the bound, one input set) *(field, E17)*: the output's bound decides.
- **Floor the scale as the reference does.** All 68 quantizing kernels floor amax at 1e-10: an all-zero group gets
  zero codes (no floor: 0xFE *(field, E10)*). A reference clamping the scale at `max(amax / 448, fp32 tiny)` keeps
  groups far below 1e-10, which that floor leaves a few low codes or zero.
- **Keep each group of 128 inside one wave**, so its amax needs no LDS: no warps on the 128 axis, like
  `BlockedLayout([1, 8], [8, 8], [1, 1], [1, 0])` at `num_warps=1` (the recipe). `[1, 8], [16, 4], [2, 2]` on
  32 × 128 adds 256 bytes of LDS and an `s_barrier`.
- **The amax of values already rounded to bf16** can be an integer max of their bit patterns with the sign cleared
  ([cases/fp8_moe_gluon_dim3072](../cases/fp8_moe_gluon_dim3072.md) §3). A NaN pattern orders above Inf: map
  patterns above 0x7f80 to 0 where a NaN must not win.
- **Quantize an fp8 output in a normalization's last pass**: in a synthetic test the fused RMSNorm + quantization took
  0.55–0.61 of the time of norm then quant *(field, E10)*. In a plain-Triton bf16 GEMM epilogue it gained nothing
  (0.99–1.03) *(field, E22)*. A MoE GEMM input can instead be quantized by its consumer ([moe.md](moe.md) §8).

**Four ways to divide by the scale.** Most kernels form the scale as `amax · fl(1/448)`; then x/scale:

| Form | Rounding of the code |
|---|---|
| a division per value: `gl.div_rn(x, s)` or `x / s` | correctly rounded |
| one reciprocal per group: `x * gl.div_rn(1.0, s)` | one more rounding: a code can move at a tie |
| `v_rcp_f32` refined, then `x * r` (MiniMax-M2 fp8) | an extra rounding can move a code |
| `v_rcp_f32` + Newton step, then `q = x · r` corrected by `fma(fma(-s, q, x), r, q)` | matched IEEE division on all tested values near e4m3 midpoints, no proof *(field, E10)* |

All four pass their bounds *(field, E1)*. Default to the second: 236 against 550 VALU on 16 × 128 *(field, E10)*, a
saving no timing isolates. The fourth keeps the fp8 rounding boundary without a division per value; it matched every
code of nonzero x on exhaustive bf16 inputs, but x = −0 gave +0 (code 0x00, not 0x80) unless kept with
`gl.where(x == 0.0, x, q)` *(field, E23)*. Spelling: `r` from asm `"v_rcp_f32 $0, $1"` (`"=v,v"`, `gl.float32`),
`r = gl.fma(r, gl.fma(-s, r, 1.0), r)`, `q = x * r`, `q = gl.fma(gl.fma(-q, s, x), r, q)`. Where a correctly rounded
quotient is required, use `gl.div_rn(x, s)`. The 1e-10 floor keeps the reciprocals normal for amax from 0 to 1e30
*(field, E8)*; supplied scales need their own handling.

**Where the quantization is the op, match its reference's form**: the standalone fp8 group quantization's reference is
`fl32(max(amax, 1e-10) · fl32(1/448))`, then `fl32(1 / scale)` and `fl32(x · r)`. The correctly rounded `amax / 448`
is one ulp below that product for 71 of 128 bf16 significands and above for none: inside the bound, but biased, which
failed a bias test *(field, E10)*. Where the reference's code is 0 or subnormal, one step off is over the tolerance.

**Saturation and clamping.**
- Clamp to ±448 before converting: `gl.clamp` is one `v_med3_f32` (S22). The 16 MoE quantizers skip the clamp; with
  scale = amax/448 the overshoot is at most 448·2^-22 and Triton's cast stores 448 *(field, E10)*.
- With a NaN operand `v_med3_f32` returns `min(min(x, lo), hi)` (S23): a quiet NaN clamps to −448, a signaling one to
  +448; `torch.clamp` keeps the NaN. Where a NaN must reach the output, pass
  `propagate_nan=tl.PropagateNan.ALL` (`import triton.language as tl`; Gluon does not re-export it) to `gl.clamp`,
  `gl.maximum` or `gl.minimum` (S24): two more instructions, or one `v_maximum3_f32` *(field, E13)*.

**The convert.** `x.to(gl.float8e4nv)`, or `gl.store` into an E4M3FN pointer (S10), is
`v_cvt_scalef32_pk_fp8_f32 …, 1.0`, RNE only (S25), and makes Triton set MODE.FP16_OVFL at function entry:
`s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1), 1` (S22). Set, ±Inf and values above 448 convert to ±448; clear, to NaN
(S26; [gluon/wave_ops.md](gluon/wave_ops.md) §7).
- **Trap:** the set bit stays for the whole kernel and also saturates overflowing FP16 results, bf16 and scaled-e4m3
  MFMA results and bf16 converts to the finite maximum *(field, E10)* (S27), while the fp32-input
  `v_mfma_f32_16x16x4_f32` still returned ±Inf: a kernel with any Triton fp8 cast can return a finite maximum where the
  reference overflows, which fails (§1).
- A kernel with no Triton fp8 cast starts with the bit clear: an asm fp8 convert there turns overflow into NaN unless the
  asm sets bit 23.
- To keep IEEE overflow elsewhere and still saturate fp8, the Qwen3-Next GDN decode kernels either fix a finite bf16
  overflow to ±Inf by hand, or skip the Triton cast and set the bit in asm (`is_pure=False`) just before an inline
  `"v_cvt_scalef32_pk_fp8_f32 $0, $1, $2, 1.0"` (`dtype=gl.uint32`), stored through a uint16 pointer
  ([cases/gdn_step_gluon](../cases/gdn_step_gluon.md) §5; [gdn.md](gdn.md) §6).

## 3. MXFP4 activation quantization

All 42 MXFP4 MoE kernels quantize both expert-GEMM inputs to MXFP4 in registers (e2m1, an e8m0 scale per 32); the
references leave activations unquantized, so this error is charged to the 10 dB bound. Recipe:
[cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §8.

`x` is fp32 (groups, 32). `gl.split` needs at least 2 consecutive elements per thread along the 32, else "Fp4ToFpOp/SplitOp
requires at least 2 elements per thread". Load straight into a pair-holding layout and only `gl.reshape`: converting
`[1, 8], [16, 4]` to `[1, 2], [4, 16]` took 8–256 KiB of LDS and an `s_barrier`, loading into it took none
*(field, E14)*. Watch registers: 64·NW × 256 tiles spilled 164–193 VGPRs at NW ≤ 4 and 570–805 at NW = 8; 256 × 64
at NW = 4 did not *(field, E14)* (compile only).

**The e8m0 exponent: two rules.**

| Rule | Exponent from the block maximum amax | amax lands in | Used by |
|---|---|---|---|
| ceil | ⌈log2(amax/6)⌉ *(field, E11)* | (3, 6]·scale: nothing exceeds 6 | MiniMax-M2; DeepSeek-V2 routed experts |
| even (aiter's) | ⌊log2 amax⌋ − 2, plus one if amax ≥ 1.75·2^⌊log2 amax⌋ (aiter's `(bits + 0x200000) & 0xFF800000`) *(field, E11)* | [3.5, 7)·scale: the convert saturates values above 6 | DeepSeek-V2 shared-expert slot |

They differ exactly when amax's mantissa lies in (1.5, 1.75) *(field, E11)*. On Gaussian groups ceil saturated
nothing, yet even's SQNR was 0.25 dB higher *(field, E11)*. Reproduce aiter's codes or the op's reference where the
caller compares with them: a standalone MXFP8 quantization's e8m0 bytes must equal the reference's (§1). Clamp the
exponent to [−127, 127] so the byte stays short of 0xFF, the e8m0 NaN (S31).

**The flush in `gl.exp2`.** Scaling by a power of two is exact where the result is normal *(field, E11)*. But
`gl.exp2` is one bare `v_exp_f32`, which flushes denormals regardless of `allow_flush_denorm` (S32, S33): an all-zero
group gets e = −127, `gl.exp2(-127.0)` is 0, `1 / 0` is +Inf and `0 · Inf` is NaN. Pick one:
- **Sanitize before the convert**: map NaN and ±0 to +0, or NaN to 6.0. In an e2m1 encoder this is defensive (E2M1 has
  no NaN code, S26).
- **Avoid the Inf**: `ef = exponent.to(gl.float32)` (int32 fails to compile), `clipped = gl.minimum(ef, 126.0)`, then
  `gl.exp2(-clipped) * gl.exp2(clipped - ef)`.
- **Build the power of two from its bits**: `((e + 127) << 23).to(gl.float32, bitcast=True)` for e in [−126, 127].
  `gl.exp2(e)` was exact for all integers in range *(field, E11)*, but the ISA promises 1 ulp (S33).

Outside an e2m1 encoder (a decay, an fp8 code, a running sum) the same NaN reaches the output and fails (§1)
*(field, E2)*: use the last two, or `gl.exp` (§6).

**Two e2m1 values per byte.** `v_cvt_scalef32_pk_fp4_f32 D, S0, S1, 1.0` rounds two fp32 values to nearest even,
saturates to ±6, and writes one byte chosen by OPSEL[3:2]; "Other destination bits are preserved" (S23, S26)
*(field, E11)*. Declare `dtype=gl.uint32` and truncate with `.to(gl.uint8)`; to zero the other bytes, prefix
`v_mov_b32 $0, 0` with an early-clobber `"=&v,v,v"`. **Trap:** `dtype=gl.uint8` makes LLVM print `could not allocate
output register for constraint 'v'`, Triton raises nothing, and the kernel writes no codes
([gluon/wave_ops.md](gluon/wave_ops.md) §2). A software encoder (compare |x| with code midpoints, alternating `>` and
`>=` for ties to even) also works: [cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §9.

**Scales on the way to the MFMA.** The e8m0 bytes go into `mfma_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)`, applied
after the block's dot product (S31). Fill masked scale bytes with 127 (2^0) and words with `0x7F7F7F7F`: 0xFF is NaN
and poisons the whole block's row and column *(field, E8)*. Scale layout and aiter unshuffling:
[gluon/mfma.md](gluon/mfma.md) §7.

## 4. fp32 block-scaled GEMMs: one unit-scale MFMA per 128-K group

The a8w8 blockwise GEMMs and 13 of the 16 fp8 MoE kernels give each 128-K group its own MFMA from a zero accumulator
with unit scales, `gl.amd.cdna4.mfma_scaled(aa, None, "e4m3", bb, None, "e4m3", zero)`, and multiply the partial by
the fp32 scale pair, `dot * sx[…][:, None] * sw[…]` ([gluon/mfma.md](gluon/mfma.md) §2.1;
[cases/a8w8_gluon_n3072_n7168](../cases/a8w8_gluon_n3072_n7168.md) §9).

- **Why outside the MFMA.** Its scale operand is an e8m0 exponent (S31); the block scales are fp32, not powers of two
  *(field, E2)*. With both scales `None`, Gluon builds constant 0x7F scales (S38).
- **Inside a group** the MFMA rounds to nearest even; its summation order is undocumented and it can exceed an IEEE fp32
  rounding model slightly (one large product among small ones at K = 128: 4 elements over, peak 1.04 of it)
  *(field, E8)*.
- **Across groups** one program owns an output tile over all of K and folds the groups in a fixed order; no a8w8 kernel
  uses atomics or split-K, and outputs repeated bit for bit *(field, E9)*.
- **The scale step**: `acc + dot * sx * sw` and `gl.fma(partial * sx, sw, acc)` compile alike (§6); `gl.fma(partial,
  xs[:, None] * ws, acc)` rounds the other product, 20% of elements differ *(field, E10)*. The first two forms passed at
  N 7168 × K 2048, M = 64 (3 runs); write `gl.fma` to choose *(field, E2)*.
- **The output**: `.to(gl.bfloat16)` rounds once (S25). Convert before a cross-wave `gl.convert_layout`, which then moves
  half the bytes.
- **MoE fp8 experts**: a gate-up tile can mix weight-scale blocks, `sb = gl.where(col < BN, sg, su)`. Running fp8 on
  16-bit MFMAs, expand E4M3FN to bf16 or fp16 first (exact). Tiling: [gemm.md](gemm.md), [moe.md](moe.md).

## 5. fp32 accuracy from 16-bit MFMAs

The fp32 MFMA (`[16, 16, 4]`) runs at about 1/16 the bf16 `[16, 16, 32]` rate (S26; 15.71–15.84× measured
*(field, E5)*). The tested bf16 MFMA accumulated integer sums bit-exactly and randn under 1% of an fp32 dot-product
rounding bound *(field, E8)*; that does not establish IEEE fp32 accumulation or cover fp16.

**Split only the fp32 operand (MiniMax-M2 router).** The bf16 input times an fp32 weight split into three bf16 terms by
RTZ truncation, `high + (middle + low)`, is exact in fp32's normal range except in the accumulation *(field, E9)*
([cases/fp8_moe_gluon_dim3072](../cases/fp8_moe_gluon_dim3072.md) §2). RTZ turns a low-payload NaN into Inf: route
non-finite weights around it. Plain Triton's `input_precision="bf16x3"` splits both operands (S42; 6 MFMAs against 16
fp32); Gluon's `mfma` ignores `TRITON_F32_DEFAULT=bf16x3` *(field, E13)*. Redo the split on every call.

**Which fp32-accurate path, by token count (MiniMax-M2 routers).** VALU fp32 products and `gl.sum` at 1–16 tokens, the
fp32 MFMA at 32–256, the three-term split or the fp32 MFMA from 1024. Three bf16 MFMAs take about 3/16 of the fp32
MFMA's time (0.1887–0.1891 measured *(field, E5)*); when that pays: [moe.md](moe.md) §5.1. At 13 selected branches the
logits were within a GPU IEEE fp32 matmul's error against fp64 on 25 of 26 inputs (worst 1.00009×) *(field, E19)*;
finite inputs, no guarantee for every input or for the top-8.

**Routers: fp32 sums, rounded to bf16 where the reference rounds.** Sum fp32 partials in a fixed order and route from
`gl.sum(partial, 0).to(gl.bfloat16).to(gl.float32)`, the values the logits output exposes. Do not sum in fp64 to match
an fp32 reference; two Qwen2-MoE kernels do, written against a float64 reference, nudging midpoints so fp64 → fp32 →
bf16 does not round twice *(field, E9)*.

**P·V in attention.** Plain bf16 P passes the attention bounds (baselines are lossier: sglang's DSA rounds P to fp8,
about 33 dB against 20). With fp8 V, convert P and V to fp16: E4M3FN converts exactly and fp16 keeps 11 bits of P in
[2^-14, 1] *(field, E11)*; with bf16 V keep both bf16. A bf16 high + residual stacked as extra MFMA rows keeps about 16
bits, free where the rows would be padding (8 heads in a 16-row MFMA), twice the MFMA work otherwise *(field, E5)*.
Per kernel: [attention.md](attention.md) §10.

**Compensated products where the result is rounded anyway (GDN prefill).** Only output reconstruction uses split bf16
products; solves and state stay fp32. Form products of decays directly, not ratios of prefixes, which become 0/0 once
they underflow *(field, E11)*. Code: [gdn.md](gdn.md) §10.

## 6. Transcendentals, division and contraction on gfx950

What each fp32 call becomes (lowering S22, S25, S51, S10; precision S33):

| Call | Instructions | Precision | Use it for |
|---|---|---|---|
| `x / y`, `gl.div_rn`, `gl.fdiv` | 11 VALU (`v_div_scale` ×2, `v_rcp`, 5 FMAs, `v_div_fmas`, `v_div_fixup`) | correctly rounded *(field, E8)* | quotients at rounding points, once per group |
| `gl.exp2(x)` | `v_exp_f32` | 1 ulp; denormals flushed | `1 + exp(·)`, softmax, decays |
| `gl.exp(x)` | `v_mul` by fl32(log2 e), `v_exp_f32`, `v_ldexp_f32` (9 VALU) | subnormal result kept; error grows with x (64.8 × 2^-24 on [80, 88]) *(field, E8)* | a subnormal result that is divided by or output |
| `libdevice.exp(x)` | `__ocml_exp_f32` (14 VALU, S51) | barely better than `gl.exp` ahead of bf16 *(field, E8)* | GDN prefill conv SiLU |
| `gl.log(x)` | `v_log_f32` among 13 VALU | denormal input kept *(field, E8)* | |
| `gl.log2(x)` | `v_log_f32` among 7 VALU | denormals kept *(field, E8)* | |
| `gl.rsqrt`, `gl.sqrt` | `v_rsq_f32`, `v_sqrt_f32` | within 1 ulp; denormals flushed *(field, E8)* | RMS norm ahead of bf16 |
| `gl.sqrt_rn(x)` | 17 VALU | correctly rounded *(field, E8)* | |
| `gl.fma(a, b, c)` | `v_fma_f32`/`v_fmac_f32`, `v_pk_fma_f32` on pairs | one rounding | pinning a contraction |
| `gl.clamp(x, lo, hi)` | `v_med3_f32` | quiet NaN → `lo`, signaling → `hi` (§2) | the ±448 clamp |
| `gl.maximum`, `gl.max` | `v_max_f32` plus a quieting `v_max_f32 v, v, v` per load in IEEE mode | maxnum: NaN dropped | amax of finite groups |
| `.to(gl.bfloat16)` | `v_cvt_pk_bf16_f32` | RNE | rounding points |
| `.to(gl.bfloat16, fp_downcast_rounding="rtz")` | bit truncation | toward zero | exact splits (§5) |

**`gl.exp2` or `gl.exp` for a decay.** A flushed decay changes `state · decay` by under 2^-126·|state| *(field, E11)*,
far inside GDN state bounds: the Qwen3.5 GDN decode kernel for 2 tokens takes `gl.exp2` for it and passes *(field, E1)*.
Keep `gl.exp` where a subnormal result is itself an output, or is divided by (x above about −88.7, estimated)
*(field, E11)*.

**Native `v_rcp_f32`, `v_exp_f32` and `v_log_f32`.** Write asm only for `v_log_f32`: `gl.exp2` already is one
`v_exp_f32` and `libdevice.fast_dividef(1.0, x)` one `v_rcp_f32` (S51; [../attention/softmax.md](../attention/softmax.md)
§2; asm rules [gluon/wave_ops.md](gluon/wave_ops.md) §2, §4, §9.1).
- `v_rcp_f32` instead of a division: 1 instruction instead of 11, 1 ulp, denormals flushed; one Newton step brings it to
  0.5 ulp *(field, E8)*. Bare, use it only where the caller rounds to bf16 at once (one bf16 ulp off in 7e-6 of inputs
  *(field, E8)*); where the result can be subnormal, scale the argument by 2^-64 and the reciprocal again
  ([cases/gdn_step_gluon](../cases/gdn_step_gluon.md) §6). Where the quotient is a rounding point, add §2's correction.
- `v_exp_f32`: squaring `v_exp_f32(x · log2(e) / 2)` restores gradual underflow without a branch.
- `v_log_f32` for `gl.log`'s 13 instructions: differs from `gl.log` in 27% of results *(field, E8)*; the Qwen3-Next GDN decode
  softplus uses it, its argument at least 1.

Single-instruction asm `v_exp_f32`/`v_rcp_f32` took 1.045× the intrinsic's time (99% interval 1.018–1.072)
*(field, E16)*, so a slowdown of 3% or more is not established; outputs matched.

**FP contraction is on by default** (`TRITON_DEFAULT_FP_FUSION`, S32): `a * b + c` is one `v_fmac_f32`; with
`enable_fp_fusion=False` a `v_mul_f32` and a `v_add_f32`. A select keeps them apart too: `c += gl.where(m, a * b, 0.0)`.
Where the reference fixes how a product is rounded, write `gl.fma` for one rounding or `enable_fp_fusion=False` for two
*(field, E8)*. 42 library kernels pass `False`, none with a comment why *(field, E15)*; §7.

**`allow_flush_denorm=True` flushes nothing here**: it sets `denormal-fp-math-f32` to `preserve-sign` (S32), yet the
compiled transcendentals, division and `.amdhsa_float_denorm_mode_32 3` are unchanged *(field, E12)*.

**`amdgpu-ieee` false** (`llvm_fn_attrs=[["amdgpu-ieee", "false"], …]`) clears IEEE mode (`.amdhsa_ieee_mode 0`) and
drops the quieting `v_max_f32`: `gl.maximum` of two loads is one instruction instead of three. A min or max then returns
the other operand for any NaN (S57, S27).

To confirm in a build ([debugging.md](debugging.md) §1, §3): count `v_div_fixup_f32` (one per division); find
`s_setreg_imm32_b32 hwreg(HW_REG_MODE, 23, 1)`, `v_cvt_scalef32_pk_fp8_f32`, FMAs against a separate multiply and add;
read `.amdhsa_ieee_mode` and `.amdhsa_float_denorm_mode_32`.

## 7. Numerics switches: measured sizes, not a no-speed rule

Speedups are the ruler's ([tuning.md](tuning.md) §1). `enable_fp_fusion` `False` → `True` on the DS512 kernel left the
ISA unchanged (1.147 → 1.146); removing `amdgpu-ieee` false from a Qwen2-MoE router gave 1.910 → 1.921 within noise;
removing `allow_flush_denorm` changed no ISA *(field, E12)*. But fusion can matter: a Qwen3-Next GDN prefill kernel ran
1.0342× and 1.0260× faster with it on, and 82 of 226 `False` launches compile differently *(field, E15)*. No tested
kernel needed its setting to pass. Keep a switch where the reference requires its rule; measure at the target size
before changing it for speed. Other options: [tuning.md](tuning.md) §9.

## 8. Determinism and atomics

- **Bitwise kernels use no atomics** (none of the 65), and fix their reduction order in code. The plain-Triton bf16
  GEMM's split-K writes fp32 partials and a second kernel adds them in a fixed order: bitwise reproducible
  *(field, E9)*; when that split pays: [gemm/small_m_gemm.md](gemm/small_m_gemm.md) §6.
- **Bounded kernels use integer atomics, for positions only.** 31 kernels' atomics are all `sem="relaxed"` integer adds
  or ors handing out tickets, slots, cursors and masks
  ([cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §10). No kernel has a float atomic.
- **Trap:** counters must read zero at the start of every call, graph replays included (unzeroed, a replay's tickets
  started at 4096 *(field, E9)*); zero them in an earlier launch of the same call ([moe.md](moe.md) §6).
  `gl.atomic_add` defaults to `acq_rel` at `gpu` scope (S10); `relaxed` suffices for counters a later launch reads.
- Where reservations reorder rows, scatter every contribution back to its entry before a fixed-order reduction.
- A run-time code-path switch (a DS512 kernel picking its MFMA shape from live rows) changed no bit in the tested
  calls *(field, E20)*; a switch between bodies across runs is untested.

What a new kernel should do: under `bitwise`, no atomic split-K: fp32 partials to scratch, reduced in a fixed order, or
one program per output ([../gemm/correctness.md](../gemm/correctness.md) §8). Under `bounded`, let atomics place work,
keep float sums ordered anyway. A new tile or split count changes bits and stays correct: judge by the bound, and repeat
a kernel with atomics or cross-wave races many more times yourself ([../gemm/correctness.md](../gemm/correctness.md)
§8, §3).

## 9. Matching the reference beyond rounding points

- **Ties.** Qwen2-MoE top-k ties go to the lower expert id and the ids must equal it: build order-preserving integer
  keys mapping −0 to +0 with `511 - expert` in the low bits. Elsewhere take the lower id too:
  `(av > bv) | (av == bv) & (ai < bi)`.
- **The reference, not the baseline.** DeepSeek-V2 adds the correction bias in fp32 as the reference does, not in bf16
  as sglang's top-k receives it.
- **NaN on purpose.** `gl.maximum(x, -float("inf"))` turns a NaN into −inf *(field, E11)*. `gl.maximum`/`gl.max` drop a
  NaN where `torch.amax` propagates it, and `gl.clamp` returns its lower bound for a quiet NaN *(field, E11)*. `gl.max`
  takes no `propagate_nan`: `gl.reduce(x, axis, combine)` with `gl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)`.
- **Neutral padding.** Masked activations 0, e8m0 scales 127, GDN padding decay 1 and beta 0; empty attention splits
  publish `(max = -inf, den = 0, num = 0)`, merge weight 0 *(field, E11)*.
- **Casts at stores.** `gl.store` casts to the pointer's type (S10); `gl.amd.cdna4.buffer_store` does not and fails to
  compile on a mismatch (S61): cast first ([gluon/memory.md](gluon/memory.md) §3).
- **Repeated selections must agree.** Where several programs recompute one routing choice, every copy must use the same
  rounding and tie rule: changing one side only made producer and consumer slots disagree on 12 of 13 inputs, and one
  wrong expert, on four near-tie inputs, moved the output 6–112 times as far as a missing rounding *(field, E21)*.
- **Dead fp8 variants.** 12 kernels keep a 224 (240) group-maximum branch for FNUZ fp8; no op takes FNUZ: do not copy
  them.

## 10. Pitfalls

Have a failed bound report the fraction over it, the peak (error / B) and the non-finite mismatches (SQNR: the SQNR
against the floor):

| The report | Look first at |
|---|---|
| non-finite mismatches | NaN from `0 · (1 / gl.exp2(-127.0))` or a 0xFF scale byte (§3); Inf from RTZ (§5); a finite maximum where the reference overflows (Triton fp8 cast's FP16_OVFL), or NaN from an asm fp8 convert without it (§2) *(field, E2)* |
| many elements far over the bound | arithmetic left in bf16 (§1; a bf16 running sum over K = 2048: 94% over, peak 58 × B); garbage in the other bytes of an fp4 code word (§3); an unwritten output from an asm result declared `gl.uint8` (§3) *(field, E2)*; then indexing ([debugging.md](debugging.md) §5) |
| a few elements over (about 0.01%, peak up to about 3 × B) | a rounding point missed or doubled: the round trip (§1), contraction (§6), `x * (1 / s)` for `x / s` (§2) *(field, E2)* |
| SQNR short | a further lossy step (§1; an extra e5m2 rounding before MXFP4 cost 1.7 dB), the e8m0 rule (§3), P's precision (§5; fp8 P gave 23 dB) *(field, E2)* |
| the repeat of a `bitwise` op differs, or a mismatch comes and goes | arrival-order sums: a 6-program fp32 atomic sum took 3 bit patterns in 300 runs, yet 281 of 299 consecutive pairs agreed *(field, E11)* (§8) |

## Evidence

Triton at v3.8.0 (`triton-lang/triton@c01b677`). "The ruler" is [tuning.md](tuning.md) §1's.
- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler (Kineto); accuracy against each output's bound, speedup against what sglang runs for the op] every size with a recorded accuracy result passed: 198 of the 242 sizes of the library's 154 kernels, among them gated attention 9, Qwen3.5 GDN decode fp8 8 and prefill 21, MiniMax-M2 fp8 28, Qwen2-MoE fp8 7; the 44 sizes of the 20 Qwen3-Next kernels, which had no recorded result then, all passed in a later run of the ruler, the run their stored speedups are from; speedups: the MM64-FP4 kernel with the software e2m1 encoder 1.19 at 128 tokens and 1.194 at 256; the Qwen2-MoE fp8 router + experts kernels with a float64 router dot 1.172 at 1 token (on the VALU) and 1.063 at 32 (on the fp64 MFMA), 1.152 and 1.063 in a second run of the ruler with unchanged sources (image lmsysorg/sglang:v0.5.22-rocm10-mi35x)
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, runs on one GPU: the bound formulas applied to built outputs, or the accuracy check run on a library kernel and on an edited copy] a 0/0 tolerance on bf16 in the form B = atol + (rtol + u)·|y|, y the unrounded reference and u = 2^-8 the unit roundoff of bf16: B = 2^-8·|y|, the round-to-nearest output passed, 1% of elements one step further failed (fraction over the bound 0.00995); MXFP4 round trip (ceil e8m0, RNE e2m1) of both expert-GEMM inputs inside the references, first input set: DeepSeek-V2 13.45 dB at 256 tokens, MiniMax-M2 13.18 dB at 128; an fp32 dot-product rounding bound at K = 6144: fp32 sums in 1, 6 and 16 parts passed at peak 0.69; bias test, n = 10^6, every error +0.5·u·|y|: |mean|/rms 0.80, the output-rounding and dot-product bounds failed, the tolerance, the SQNR floor and a bound relative to a same-mean baseline passed; RTZ to bf16 of positive values 0.68; the check's large-magnitude input set, every floating-point input scaled by one exact power of two, the largest that keeps the tensors and the dot-product outputs in range: 2^54 for the N 2624 × K 6144 bf16 GEMM and 2^55 for the N 6144 × K 2048 bf16 GEMM at all 10 sizes; Qwen3.5 GDN decode bounds: 65536 codes moved one e4m3 step and 512 scales moved one ulp all passed; a8w8 block scales, 2400 drawn: log2 from −2.999 to −0.0009, none an integer; failures: `0 · (1 / gl.exp2(-127))` 256 of 256 non-finite mismatches, a 0xFF scale, an RTZ'd NaN, saturated 448, 65504 and fp32 maximum, NaN against 448 one each; a bf16 running sum over K = 2048 fraction over the bound 0.941 at peak 58.4, a stray fp4 nibble 0.438, an unwritten output 1 at peak 128; missing tap rounding, a contracted product and x·(1/s) at injected ties 1.4e-4, 9.5e-5, 1.2e-4 at peaks 1.84, 1.95, 2.67 under bounds chosen for the test; fp8 P on P·V 23.1 dB; MXFP4 18.77 dB, 17.07 with an e5m2 rounding first; the Qwen2-MoE router kernel for 256 tokens, seed 0: fp32 logits rounded once to bf16, then ranked, gave the reference's top-10 ids for all 256 tokens, the unrounded sum ranked changed 97 tokens and failed the id comparison (fraction of ids differing 0.0809) in both checked runs of each run; the a8w8 GEMM N 7168 × K 2048 at m = 64: `dot * sx * sw` against `dot * (sx * sw)` in K stages 0–2 of 8 (stages 3–7 multiply by a precomputed sx · sw in both arms), 2 checked runs per arm in each run: all 12 passed, worst fraction over the bound 0
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=4, chained MFMAs on register operands, one wave per program, 2048 programs, median of 7 rounds × 3 launches] bf16 [16, 16, 32] over fp32 [16, 16, 4] rate 15.71–15.84 (2447–2468 against 155.2–156.1 TFLOP/s); three bf16 [16, 16, 32] chains against one fp32 [16, 16, 4] chain on the same 64 × 64 tile and K: 0.1887–0.1891 of the fp32 chain's time (3/16 = 0.1875); a 32 × 128 tile on [32, 32, 16] against a 16 × 128 tile on [16, 16, 32], same K: 1.930–1.978 times the time (probe kernels, not library kernels)
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, probe kernels on one GPU, errors against float64] floored `v_rcp_f32` scale reciprocals for amax 0 to 1e30 all normal, at least 4.48e-28, and `v_rcp_f32(2^127)` = 0; division spellings 0 mismatches over 2^24 normal pairs; `gl.exp(-100)` = 3.784e-44, 0.45 subnormal ulp off; max relative error × 2^24 of `gl.exp` 2.2, 15.9, 64.8 and of `libdevice.exp` 2.0, 12.35, 45.5 on [0.5, 1], [8, 16], [80, 88]; bf16 mismatches over 2^24 x in [−60, 60]: 2209 (`gl.exp`), 2117 (`libdevice.exp`); `gl.log(1e-40)` = −92.1; `gl.log2` of 2^-140 and 2^-149 exact; `gl.sqrt`, `gl.rsqrt` at most 0.92, 0.86 ulp over 2^24 inputs in 2^±100, 0 and +Inf at 1e-40; an RMS norm with `gl.rsqrt` on 1000 × 1024 randn: every bf16 output within 0.5 ulp; `gl.sqrt_rn` 0 mismatches over 2^24; bare `v_rcp_f32` 10.87% of 2^24 fp32 results off, 124 (7.4e-6) one bf16 ulp off after rounding to bf16; `v_log_f32(1 + gl.exp(a)) · fl(ln 2)` against `gl.log`: 0.2704 of 2^24 a in [−20, 20] differ; `a * b - fl32(a * b)`: default and `gl.fma` exact on all 2^24, `enable_fp_fusion=False` 0; `mfma_scaled` e4m3 with per-row scales 2^-90 to 2^-60: 359 of 1024 outputs differ in bits from float64 rounded once, all subnormal, 23 of 505 expected nonzero subnormals 0; one 0xFF scale byte: its row and column NaN, the rest exact; K = 128 with one 448 × 448 product: 4 elements over an fp32 dot-product rounding bound, peak 1.04; bf16 [16, 16, 32] MFMA: integer data exact at K = 128 and 512, randn peak 0.0081 of the bound (fp8 0.871); rows of A and B permuted: outputs permuted bit for bit (16x16x128, 32x32x64 e4m3, e4m3 × e2m1); a8w8 at K = 1024 with scales from 2^U[-3, 0] and from 2^U[-1, 1]: 0 elements over atol = rtol = 1e-2 in 3 seeds of 4096 × 256 (65536 elements per seed in the first run); the counts the same in all 3 runs (probe kernels, not library kernels)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, runs on one GPU] the accuracy check on a `bitwise` and a `bounded` copy of one kernel ran the first input set 3 times (a first capture, the accuracy run, the repeat run) and 2 times, and bit flips planted in those runs produced no finding; bf16 × bf16 products in fp32's normal range exact for 748591 VALU and 16384 MFMA products; 512 crafted values near bf16 midpoints, alone and with 512 random values (1024): plain fp64 → fp32 → bf16 wrong on 260 either way, the nudge of the 1-token Qwen2-MoE router + experts kernel on 0; repeated calls on the same inputs: the 24 a8w8 blockwise kernels 0 non-identical outputs in 20 runs per size, the bf16 GEMM N 2624 × K 6144 1 bit pattern in 20 runs at m = 2, 4, 8, 64, the 31 bounded kernels with atomics byte-identical at every size in 10 runs (the DS512 kernel for 4096 tokens of E20 in 50); a 4096-program ticket kernel in a graph: second replay offset by 4096 without a zeroing node, identical with one (3 runs)
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, probe kernels on one GPU] against an fp32 mirror of the reference and a bound of two output roundings (2·u_out·|y|): the fp32 precursor quantized instead of the bf16 output put 100000 of 100000 scales outside the bound and changed 282120 of 12.8M codes (repeated once on the same data, same result); all-zero group: scale 2.232e-13 and code 0 with the floor, scale 0 and code 0xFE without it; fused norm + quant 12.22 µs against 22.37 µs for the two kernels at 4096 rows, 13.63 against 22.49 at 131072 (median over 9 rounds of 50 back-to-back launches, no flush, the fused kernel timed first); 12.8M fp32 values within 2 ulps of e4m3 midpoints: x/s against x·fl32(1/s) 624683 codes moved, each one step, the fourth form 0 code and 0 quotient mismatches against IEEE division; bf16 inputs, |x|/amax from 2^-10 to 2: 0 of 491520 pairs moved; `amax / 448` against `amax · fl32(1/448)`: one ulp below for 71 of 128 significands in each of 25 binades, above for none; 100000 groups with divided scales: no element over the bound, |mean|/rms 0.309 against 0.0158; VALU 550 (division per value), 236 (reciprocal per group), 252 (fourth form); without a clamp and with scale = amax/448: x/scale above 448 in 325 of 4096 rows, within 448·(1 + 2^-22), Triton's cast 0x7E at every row's amax, no NaN code; a kernel with a Triton fp8 cast against one without: fp16 multiply 0x7BFF against 0x7C00, bf16 and scaled-e4m3 MFMAs 0x7F7FFFFF against 0x7F800000, fp32 → bf16 0x7F7F/0xFF7F against 0x7F80/0xFF80; 2^20 elements: `gl.fma(p * sx, sw, acc)` and `acc + p * sx * sw` 0 elements differ, `gl.fma(p, sx * sw, acc)` 213955 (probe kernels, not library kernels)
- E11 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, probe kernels on one GPU, against a float64 model] the §3 recipe on 100000 groups (randn · 2^k, k from −100 to 100, tie rows): 0 wrong code and scale bytes against ceil e8m0 + RNE e2m1; ceil exponent on 104000 maxima from 2^-122 to 2^127: 0 wrong, amax/scale in (3, 6]; even exponent on 105564 maxima from 2^-126 to below 1.75·2^127: 0 mismatches against aiter's rule, amax/scale in [3.5, 7) from 2^-124 to 2^125; 100256 maxima from 2^-120 to 2^121: the rules differ on exactly the 25551 with mantissa in (1.5, 1.75), ceil at (3.0000002, 3.4999998)·scale, even at (6.0000005, 6.9999995)·scale; 99900 Gaussian groups scaled by 2^-100 to 2^100: ceil 0 and even 19937 elements above 6·scale, SQNR 18.74 and 18.99 dB; the MXFP8 group quantization's reference formula on 100000 groups 0 wrong bytes and codes, `amax / 448` giving the same bytes; power-of-two scaling 0 differ on 200000 values with normal results (e in [−60, 60]); `gl.exp2(e)` exact for all 254 integers e in [−126, 127]; `v_cvt_scalef32_pk_fp4_f32` with S2 = 1.0: 0 mismatches over 73347 pairs against ties-to-even, byte select 0 to 3 right with the other bytes unchanged, ±100 to 0x7/0xF with FP16_OVFL 0 and 1; S2 = 4.0 gave the codes of x/4; attention P at 8 tokens (DSA, Qwen3.5): in fp16 max relative error 4.865e-4 for P ≥ 2^-14 (282 of 131072 below); all 254 finite E4M3FN codes exact in bf16 and fp16; e = −127: `0 · gl.div_rn(1, gl.exp2(e))` NaN, the two-factor and from-bits forms 0; decay 0.5 per token: prefixes 0 at 170 and 200 tokens, their ratios NaN, the direct products 2^-10; 65536 decays below 2^-126: |state·exp − state·exp2| at most 0.94 of 2^-126·|state|; x = −88.5: `gl.exp` 3.672e-39 with reciprocal 2.723e38, `gl.exp2` 0 with Inf; x = −100: both reciprocals Inf; 16384 merges of an empty split with a finite one, both orders: weight 0, result bit-equal; `gl.maximum` of [qNaN, sNaN, 1.0] with a −inf loaded from memory: [−inf, −inf, 1.0]; 1000064 normal fp32 values, none ±0: `gl.maximum`, `gl.max` and `gl.clamp(±448)` bit-equal to torch; a 6-program fp32 atomic sum into one cell: 3 bit patterns in 300 runs, 281 of 299 consecutive pairs identical (probe kernels, not library kernels)
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler with its accuracy check, on one GPU, 4 runs per arm alternated, 2 for each DSA kernel; both arms' launches compiled and their ISA compared] the DS512 kernel for 8 tokens, `enable_fp_fusion` `False` → `True` on all 3 launches: speedup 1.147 → 1.146 (A 1.142, 1.147, 1.15, 1.149; B 1.147, 1.147, 1.151, 1.14), B/A 0.9994, the same instructions and `.amdhsa_` fields (633, 1554, 440 instructions); the Qwen2-MoE router kernel for 256 tokens, `["amdgpu-ieee", "false"]` removed from the routing launch: 1.910 → 1.921 (A 1.905, 1.922, 1.907, 1.904; B 1.926, 1.911, 1.923, 1.927), B/A 1.006, A's (max − min)/mean 0.94%, the routing launch 612 → 734 instructions and `.amdhsa_ieee_mode` 0 → 1, the split-K projection launch unchanged; accuracy passed in all 16 runs of the two; `allow_flush_denorm=True` removed from the 4 DSA 64-head kernels at 12, 16, 24, 32 tokens: speedup ratio 1.0007, 1.0033, 0.9986, 0.997, accuracy passed in every B run, the split and the merge kernel the same instructions and `.amdhsa_` fields in 8 of 8 kernels
- E13 [2026-11, CPU (target gfx950), Triton 3.8.0, N=1, compiled, no GPU launch] default `gl.clamp`: one `v_med3_f32`; with `PropagateNan.ALL` one `v_cmp_u_f32` and one `v_cndmask_b32` more; `gl.maximum` with `ALL`: one `v_maximum3_f32`; a 16 × 16 × 64 fp32 `tl.dot`, both operands split by `bf16x3`: 6 bf16 MFMAs against 16 fp32 with `ieee`; Gluon `mfma` under `TRITON_F32_DEFAULT=bf16x3`: the same ISA as without it (test kernels, not library kernels)
- E14 [2026-11, CPU (target gfx950), Triton 3.8.0, N=2 compile runs of 144 builds each, no GPU correctness or timing] SwiGLU + MXFP4 on 256 bf16 columns, NW = 1, 2, 4, 8: `BlockedLayout([1, 8], [16, 4], [NW, 1], [1, 0])` at 16 to 64·NW rows and `BlockedLayout([1, 32], [64, 1], [NW, 1], [1, 0])` at 64·NW rows: no LDS, no barrier; converted to `[1, 2], [4, 16]`: 8–256 KiB of LDS, a barrier at NW ≥ 2; NW = 4 with the second layout: 64 rows two zero warp bases and 177 / 179 VGPRs spilled (codes / codes and scales), 128 rows one zero base and 177 / 179, 256 rows none and 177 / 177; a 256 × 64 tile at NW = 4 no spill; 64·NW × 256 rows: 164–193 VGPRs spilled at NW ≤ 4, 570–805 at NW = 8 (test kernels, not library kernels)
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 run, 3 alternated runs of the ruler per arm; a source census and the compiled ISA of every `False` launch] of the library's 154 kernels 42 pass `False` at every size and four set it per size (the Qwen3.5 GDN prefill kernel whose only size is 1024 tokens gets `True`); 82 of 226 `False` launches, counted per size, compile to different ISA with `True`, the DS512 kernel of E12 0 of 3; a Qwen3-Next GDN prefill kernel at 1024 tokens in 1 sequence B/A 1.0342 (A spread 0.56%, 96.63 → 93.82 µs), at 2048 in 2 B/A 1.0260 (spread 0.84%, 114.28 → 111.62 µs); a Qwen3.5 GDN prefill kernel at 512 tokens 0.9983, the DS256 kernel of E21 at 1 token 0.9998; no failing run in either arm
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 run, 40 alternating AB/BA pairs of 10 event-timed launches per arm on identical finite random inputs, 40 A/A controls, 10 batches of four pairs, 99% t(9) interval] asm against intrinsic `v_exp_f32` / `v_rcp_f32`: geometric-mean time ratio 1.0448 (99% interval 1.0180–1.0722), A/A 0.9979 (0.9854–1.0107); six configurations (1 or 16 values per thread, 1 or 8 iterations), 131072 or 2097152 elements per arm, zero mismatches; one LLVM-added wait state on both forms at 1 value per thread and other work in between at all 16-value pairs; `mov`, `add` and `exp` asm reading their result at once also get one (probe kernels, not library kernels)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 run, one input set per size, 2 runs of the accuracy check per arm, not independent samples] A the library kernel, B with one rounding changed: the Qwen2-MoE router kernel at 256 tokens ranking the fp32 logit sum instead of its bf16 rounding: weights' relative L2 against an unrounded float64 reference 0.004103544 → 2.836419e-7, fraction of top-k ids differing 0.08086, B failed both; a Qwen3.5 GDN decode kernel at 128 tokens without the per-tap bf16 rounding: values' relative L2 0.015502125 → 0.001760144, B failed both (values and state peaks 1.689 and 2.019); a Qwen3.5 GDN prefill kernel at 16384 tokens quantizing the fp32 precursor of its normalized output: values and scales changed, A and B passed both, peaks 0.353679, 0.64, 0.348193; the same kernel with a bf16 round trip on each conv tap product: failed once, scales peak 12.56; the DS512 kernel of E12 at 8 tokens without its router-logit rounding: passed both, paired mean 1.238747e-9, SE 3.271610e-7; the Qwen3.5 gated attention kernel of E24 at 32 rows with the attention kept in fp32 before the gate: scales' relative L2 0.0032333552 → 0.0032689805, passed both; the router kernel with two ids of token 0 swapped: id mismatch on 2 of 2560 elements, failed
- E18 [2026-11, gfx950 (MI355X), FlyDSL ?, N=1, outputs compared under the a8w8 tolerance bound, 24 input sets per size, each with block scales from 2^U[-3, 0] and from 2^U[-1, 1]] 2^U[-1, 1]: one element over the bound, at N 32768, M 2048, seed 0; 2^U[-3, 0]: none at any of the 39 sizes (K 1024 FlyDSL fp8 block-scaled GEMMs)
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 per input, complete router logits of the library kernel, of a GPU fp32 matmul (IEEE fp32 MFMA, no TF32) and of an fp64 matmul on the same inputs] 13 MiniMax-M2 router branches at selected sizes (VALU at 1–16 tokens, fp32 MFMA, three-term bf16 MFMA), a seed-0 random and a cancellation input each (26 inputs), plus two inputs built with nonzero weight residuals; on the 26 the kernel's error against fp64 no larger than the fp32 matmul's in L2 on 25 (the cancellation input of the MM256-FP4 kernel for 6144 tokens 1.0000934×), in max-abs on 23 (the cancellation inputs of the MM256-FP4 kernels for 2048 and 4096, for 6144 and for 8192 tokens 1.0319×, 1.0018×, 1.0451×), element by element on 3; in the residual inputs (two MM64-FP4 kernels, at 6144 and at 8192 tokens) 16 flags and 256 residual entries set, the fp64 correction ran, logits 0 without it and 2^-23 with it, equal to fp64 and to the fp32 matmul: error 0 on both (MiniMax-M2 MoE kernels)
- E20 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the kernel called 100 times with synchronization, its runtime records saved and their bytes hashed on CPU] the target block on the 128-row body (32 × 32 × 64 MFMAs) in all 100 calls, one hash of its route partials; at 15, 16, 17, 31, 32 and 33 live rows, each with the body that count selects and with the next larger one forced, the target's up codes, scales and down partials and token 0's 6144 outputs identical within each live count (1,040 hashes) (the DS512 kernel for 4096 tokens; the same check, in a run of its own, on the DS512 kernel for 256 tokens: the target on the 16-row body in all 100 calls, one hash of its route partials, no bit of its up codes, scales or down partials changed at those live rows)
- E21 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the kernel at 1 token with controlled edits, outputs compared on saved inputs] only the up side's bf16 rounding or lower-id tie rule changed: producer and consumer slots disagreed on 12 of 13 inputs; the same change on both sides: agreement on 36 of 36; the 12 split partials summed in reverse on four saved inputs: ids, weights and slot tags equal, output change 0; four near-tie inputs with the reference's ids frozen and the same fp32 slot weights, slot 7's expert changed in up and down against the activation-product bf16 rounding removed: ratio of output changes (L2) 6.206585, 112.211530, 6.133820, 9.468969, ratio of errors against the reference 1.217284, 3.027979, 1.232866, 1.283387 (the DS256 kernel for 1 token)
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=7 rounds, the fused arm and the GEMM + standalone quantization kernel alternated AB/BA, a 1 GiB read before each call, event-timed, the median of the per-round ratios] fused over separate, plain Triton (`tl`) probes with the same quantization function: bf16 GEMM, N = K = 4096, a 128-column tile per group: M = 16 1.033, M = 512 0.989, M = 8192 0.987; outputs bit-identical (probe kernels, not library kernels)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a Gluon probe dividing each value by its own scale s = fl32(max(amax, fl32(1e-10)) · fl32(1/448)), default `denormal-fp-math-f32` (`ieee`); against fl32(fl64(x) / fl64(s)) on the host] the fourth form on 169.6M values (every bf16 |x| ≤ amax for amax in 31 binades, 100000 random fp32 groups of 128): 0 code mismatches for nonzero x; 420471 quotients one ulp off, all where |x| < 2^-100 or the quotient < 2^-126; x = −0 gave +0, code 0x00 against 0x80; `gl.div_rn` 0 mismatches (probe kernels, not library kernels)
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, 64 input sets drawn from the op's input distributions at 32 rows, the library kernel and a copy without the attention's bf16 rounding before the gate] scales' relative L2 against a float64 reference without that rounding, the copy's over the library kernel's: geometric mean 0.849, lower on 62 of 64 sets; both passed the accuracy check on all 64 sets (Qwen3.5 gated attention with an fp8 group-quantized output, the kernel for 32 rows)
- S10 triton-lang/triton@c01b677:python/triton/language/semantic.py:1243 `store` casts the value to the pointer's element type; float downcasts default to RTNE (:824-826); `maximum` is `maxnumf` unless `propagate_nan=ALL` (:383-390), and `gl.max` reduces with it (`python/triton/language/standard.py:177-191`); atomics default to `ACQUIRE_RELEASE` (:975) at `GPU` scope (:990); a Python scalar of no higher kind than the tensor takes the tensor's type, fp32 only for `/` and `%` on fp16 and bf16 (:73-79); bf16 with bf16 gives bf16 except for `/` and `%` (:98-102); `sum` widens only integers narrower than 32 bits (`standard.py:270-281`, applied at :289-292)
- S22 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ElementwiseOpToLLVM.cpp:451 `ClampFOp` → `v_med3`, a NaN select only for `PropagateNan::ALL` (:453-458); `adjustModeRegister` sets MODE bit 23 (fp16_ovfl) at the entry of a function marked by an fp8 cast (:487-496); `arith.divf` → LLVM `fdiv` (:74), `div_rn` too (:511); `gl.exp` → `llvm.exp2.f32(x · log2e)` (:277-283); `gl.exp2` → `llvm.amdgcn.exp2.f32` under FTZ (:312-313); `gl.rsqrt` → `llvm.amdgcn.rsq.f32` (:346); `gl.sqrt` → `llvm.amdgcn.sqrt.f32` without refinement (:387-417)
- S23 hardware/gfx950/cdna4/ch12_11_vop3a_vop3b_instructions.md:2717 V_MED3_F32 returns `v_min3_f32` of its operands when one is NaN (:2717-2718), V_MIN3_F32 being `v_min_f32(v_min_f32(S0, S1), S2)` (:2655); V_CVT_SCALEF32_PK_FP4_F32 converts two values, round to nearest even, into one byte chosen by OPSEL[3:2], "Other destination bits are preserved" (:3915-3927)
- S24 triton-lang/triton@c01b677:python/triton/language/core.py:2956 `clamp(x, min, max, propagate_nan=PropagateNan.NONE)`; `maximum` (:2934) and `minimum` (:2912) take the same flag; `PropagateNan` (:23) is exported by `triton.language` (`python/triton/language/__init__.py:32`), not by `python/triton/experimental/gluon/language/__init__.py`
- S25 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUToLLVM/ConvertFpCastOpToLLVM.cpp:2127 fp32 → E4M3FN on CDNA4 via `scalePk4DowncastToFp8<CvtScaleF32PkFp8F32Op>`, scale 1.0 (:561), RTNE only (:2111); an fp8 cast marks its function with `SetFP8ClampingAttr` (:2473-2481); fp32 → bf16 RTNE in packed pairs on CDNA4 (:106), RTZ a 16-bit shift (:73-77)
- S26 hardware/gfx950/cdna4/ch07_matrix_arithmetic_instructions.md:795 FP16_OVFL rule for F32 → FP8/BF8 (table :798-808); F32 MFMA results "clamped to +/- MAX" when the bit is set (:115); Table 28: F32 16x16x4 takes 32 cycles (:81), BF16 16x16x32 takes 16 (:101); Table 30: FP4 E2M1 has no INF or NaN (:712); conversion to F4/F6 ignores FP16_OVFL (:772) and saturates (:780)
- S27 hardware/gfx950/cdna4/ch03_kernel_state.md:105 MODE.FP16_OVFL: "an overflowed FP16 result is clamped to +/- MAX_FP16"; MODE.IEEE (:102)
- S31 hardware/gfx950/matrix_core.md:171 e8m0 scale "valid values in: -127, 127 (0xFF is NaN)", applied "after the normal dot product prior to output/accumulation"; MFMAs force RNE and keep input and output denormals per the ISA, the F32-input `16x16x4` and `32x32x2` measured following MODE's f32 denorm field (:95-107)
- S32 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:383 `__HIP_FTZ = True`, not a kernel option (:376-382); `enable_fp_fusion` defaults to `knobs.language.default_fp_fusion` (:179-180; `TRITON_DEFAULT_FP_FUSION`, true, `python/triton/knobs.py:497`) and goes to `llvm.optimize_module` (:505); `allow_flush_denorm` sets `denormal-fp-math-f32` to `preserve-sign` (:473-474); `llvm_fn_attrs` are added to the kernel (:479-481)
- S33 hardware/gfx950/cdna4/ch12_08_vop1_instructions.md:482 V_EXP_F32: "1ULP accuracy, denormals are flushed."; V_LOG_F32 the same (:504), V_RSQ_F32 (:584) and V_SQRT_F32 (:638) too; V_RCP_F32: "Accuracy converges to < 0.5ULP when using the Newton-Raphson method and 2 FMA operations. Denormals are flushed." (:531)
- S38 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/_ops.py:68 both scales `None` → `uint8` 0x7F (:68-69), built as constant tensors (:99); `dot_scaled(..., fast_math=False, ..., out_dtype=ttgl.float32)` (:105-106)
- S42 triton-lang/triton@c01b677:lib/Dialect/TritonGPU/Transforms/F32DotTC.cpp:94 `bf16x3` splits both operands (:94-95) and sums mid·hi + hi·mid + hi·hi (:118-126); the pass runs in plain Triton's `make_ttgir` (`third_party/amd/backend/compiler.py:270`), not in `gluon_to_ttgir` (:327-348)
- S51 triton-lang/triton@c01b677:third_party/amd/language/hip/libdevice.py:79 `libdevice.exp` → `__ocml_exp_f32` (:82); `fast_dividef` → `__triton_hip_fast_fdividef` (:102-104)
- S57 hardware/gfx950/cdna4/ch12_07_vop2_instructions.md:185 V_MAX_F32: a signaling NaN is quieted only in IEEE mode; otherwise a NaN operand returns the other (:189-192); V_MIN_F32 the same (:158-165)
- S61 triton-lang/triton@c01b677:third_party/amd/include/Dialect/TritonAMDGPU/IR/TritonAMDGPUOps.td:454 `BufferStoreOp`: "value element type matches the pointed type of ptr"
