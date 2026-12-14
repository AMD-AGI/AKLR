---
title: "Attention — exp2, scale and shift, row reductions and the online-softmax rescale"
kind: topic
lever: attn_softmax
ops: [attention, mla]
gens: [gfx950]
dtypes: [bf16, fp8]
regimes: [many query rows, few query rows, dQ dK dV, causal]
flydsl: 0.3.2
sources:
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:432
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:3317
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:3710
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:3766
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:3840
  - cases/attn_residual_inplace_prefix_hidden7168.md
  - cases/dsa_sparse_mla_8_heads.md
  - cases/dsa_sparse_mla_many_tokens_gluon.md
  - cases/kda_chunked_flydsl.md
  - cases/kda_conv_bf16_proj1536_width4.md
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/mla_causal_output_gate_gluon.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_one_query_fp8_pool_96_heads.md
  - cases/mla_sparse_fp8_kv_pool.md
  - cases/mla_varlen_many_query_rows.md
  - cases/paged_gqa_attention_triton_16_heads.md
---

# Softmax and exp2 in an attention kernel

> Everything between the QK MFMAs and the P·V MFMAs: exp, scale and shift, row max and sum, online rescale. Guards
> for `-inf − -inf` and empty partitions: `../flydsl/debug-flydsl-kernel.md` §1; carrying the running max and sum
> through a FlyDSL loop: `../flydsl/guides.md` § prefetch-data-load; how many exps fit under the MFMAs:
> `mfma_layout.md` §1, `registers_occupancy.md` §8.

## Route here when
- `v_exp_f32` is the largest VALU class, or `v_ldexp_f32` / an `__ocml_exp2_f32` call sits next to it.
- You are deciding where the softmax scale, the max shift or a clamp is applied.
- A fixed reference max, a skipped or lazy rescale, or a cheaper exp is proposed.
- A gradient output (dQ, dK or dV) is all NaN, or an accuracy gate fails for one exp mode only.

## 1. What one exp costs on gfx950
- `v_exp_f32` (and log, rcp, sqrt) takes 8 cycles per wave64 instruction; `v_mul_f32`/`v_add_f32`/`v_fmac_f32`
  reach 2 per SIMD with two or more waves, so one exp costs four multiplies of VALU time *(field, E1)*. It never
  runs beside other VALU work (exp + mul in one wave: 12 cycles) *(field, E1)*.
- It is a trans op (CDNA4 ISA Table 12): a non-trans VALU reader of its result needs one wait state. The compiler
  pads that for inline-asm `v_exp_f32` too, but an MFMA reading an inline-asm result, or inline asm reading an MFMA
  result, is left short (`schedule_sync.md` §7).
- To place exps between MFMAs use the transcendental class `0x400` in `sched_group_barrier`; the VALU class `0x002`
  does not match `v_exp_f32` (`schedule_sync.md`).
- The tile fixes the count: one `v_exp_f32` per 64 scores; only fewer scores (causal tile skipping, tile geometry)
  lowers it.
- Deleting every softmax exp of a D=64 forward loop (diagnostic only) bought ~8% *(field, E2)*; in backward bodies
  hardware exp cost 4–6% *(field, E4, E5)*. Price your own with a subtractive arm that keeps the consumers alive
  (`attribution.md` §5).

## 2. exp2: one `v_exp_f32` is enough
- `__ocml_exp2_f32` and `llvm.exp2.f32` keep f32 denormals while the function's f32 denormal mode is IEEE (LLVM's
  default): about 8 VALU (compare, bias, `v_exp_f32`, `v_ldexp_f32`). The backend chooses by the denormal mode, not
  by `afn`/`fast` (LLVM `AMDGPUTargetLowering::lowerFEXP2`). One `v_exp_f32` comes from `llvm.amdgcn.exp2.f32`, or
  from `llvm.exp2.f32` with f32 input denormals flushed (`preserve-sign`). Read which one your language reaches from
  the ISA (FlyDSL: `../flydsl/attention.md` § softmax §2).
- After the max shift every argument is ≤ 0 and every result lies in (0, 1], where a denormal is worthless next to
  bf16 P, so the single instruction is enough: +20% and +25% in two backward kernels *(field, E5, E7)*.
- `v_exp_f32(-inf) = 0` exactly (ISA): write `-inf` into masked scores and no select is needed after the exp.
- Prefer the `llvm.amdgcn.exp2.f32` intrinsic to inline-asm `v_exp_f32`: same instruction, visible to the scheduler
  and hazard recognizer. In an hd64 backward it added 1.06% to dkdv (more `s_nop`) until the dP MFMAs were issued
  ahead of the exps; then 0.3–0.5% less than inline asm *(field, E43)*. Measure it per kernel.
- **Reference pattern** — FlyDSL's gfx950 forward: Q multiplied once by `rsqrt(D)·log2e` in f32 and truncated to
  bf16 (`scale_all`), scores and running max in log2 units, every exp the intrinsic (no `v_ldexp_f32`, no OCML
  call), LSE converted back to natural log at the store.

In FlyDSL: `../flydsl/attention.md` § softmax §2.

## 3. Scale, shift, clamp and pack at zero instruction cost
- **Shift through the MFMA C operand.** Seeding C with the negative shift (`-ref` forward, `-log2e·lse` backward)
  makes the subtraction free. Build the seed inside the QK step from a scalar: a seed vector built outside the loop
  stays resident (16 VGPRs for a 32x32 C fragment; price in `registers_occupancy.md` §3). Fold it in the masked
  loop too (`gradients.md` §8).
- **Choose where the scale goes.** Pre-scaling Q is free but rounds `q·sm·log2e` to bf16, which the backward must
  reproduce (`correctness.md` §5). Scaling the accumulator removed a dQ correction pass that cost up to 8.5× when
  triggered, for an 8–13% slower forward *(field, E8)*, but every value seeded into it must be pre-divided by the scale; one missed
  seed site applies the scale twice, and a `-3e38` floor divided by a scale < 1 overflows fp32. If you scale the
  accumulator, shift inside the scaling FMA (`fma(acc, c, -ref)`) and seed zero. Multiplied into a raw score, `sm·log2e`
  can overflow fp32 where `q·k` does not: scale only `s − m`. A −3e38 max identity sits above biased scores near
  −3.1e38: use −inf.
- **A seed must not cost the accumulator its precision.** The Schraudolph-prescaled LSE (~1e9) cannot be seeded:
  f32 spacing there is 64. Keep that FMA as the last per-element step.
- **Clamp in the exp's modifier.** `min(max(exp2(x), 0), 1)` (max first) folds into the VOP3 clamp bit;
  `max(min(e, 1), 0)` does not (`min(NaN, 1) = 1`) and costs two VALU. A clamp turns an overflow into silent mass
  loss: a backstop on a path whose arguments are provably ≤ 0, never the fix (§6.1).
- **Pack natively.** An f32→bf16 `fptrunc` of a 2-vector lowers to one `v_cvt_pk_bf16_f32`; as inline asm it is
  invisible to the hazard recognizer and an MFMA reading that P needs explicit padding (`schedule_sync.md` §7).

In FlyDSL: `../flydsl/attention.md` § softmax §3.

## 4. Precision tiers and the LSE format
| exp | per element | accuracy *(field, E5, E10, E11)* |
|---|---|---|
| Schraudolph bit trick (FMA into the exponent field, convert to int, reinterpret) | one convert | ~35 dB: a linear mantissa |
| `v_exp_f32` | one 8-cycle trans op | ~50.5–52.6 dB, the bf16-pack ceiling |
| polynomial `2^n·P(f)` | round, subtract, convert, shift-add, 2–3 FMAs | degree 3 equal to hardware, degree 2 ~1 dB lower |

- An accurate software exp2 needs six or more VALU against one `v_exp_f32` *(field, E1)*: it cannot win on gfx950
  (degree 2 −13%, degree 3 −17% *(field, E12)*). `v_exp_f16` is a trans op too and the f32↔f16 round trip only adds
  VALU (−39%) *(field, E13)*.
- Pick the exp by the accuracy gate: the bit trick is ~3% faster *(field, E5)* and passes only gates below ~35 dB
  *(field, E10)*.
- **The LSE prescale belongs to the exp mode.** Hardware exp takes `-log2e·lse`; the bit trick
  `-log2e·lse·2^23 + (127·2^23 − 486411)`. Fed the other mode's LSE, exp2 overflows and the output is all NaN.
  Derive both from one function keyed by the mode; when one output is all NaN and the others fine, check that
  output's input preprocessing first.
- **R ≡ 1.** With the forward's true LSE every row of `exp2(s − lse₂)` sums to 1: a backward that renormalizes by a
  carried row sum does dead work (removing it: about +4%, SNR unchanged) *(field, E15)*.
- **The backward's exp arguments are ≤ 0 only because lse ≥ the row max.** A forward shortcut that loses mass (a
  clamp, a dropped tile) makes the backward overflow: a forward with clean outputs produced ~8·10⁵ non-finite
  gradients *(field, E17)*. Gate forward and backward together (`correctness.md`).

## 5. Row max and row sum
- Orientation sets the cross-lane cost: with S computed as Sᵀ a lane holds one q row, and one `permlane32_swap`
  finishes each reduction (`mfma_layout.md` §4).
- Max: a ternary tree of `max(max(a, b), c)` groups keeps one `v_max3_f32` per triple and cuts the depth from 16 to
  4 *(field, E18)*. gfx950 has no `v_pk_max_f32`; packed f32 exists for add, mul, fma and mov only.
- Sum: dependency depth did not matter (0.03%) *(field, E20)*; packing into `v_pk_add_f32` lost 1.45%
  *(field, E21)*. The matrix-pipe row sum (`mfma_layout.md` §6) removes the adds and the cross-lane step.
- Sum the same bf16-rounded P that feeds P·V, so numerator and denominator share one rounding (51.26 → 51.61 dB)
  *(field, E22)*.

## 6. Online softmax
### 6.1 A fixed reference max is not a general lever
- With a constant reference r, P = 2^(s − r): scores more than 128 log2 above r overflow, a clamp P ≤ 1 silently
  drops the mass above r, a row ~126 log2 below gives l = 0 and 0/0. Any fixed r is exact inside a data-dependent
  window and silently wrong outside it.
- Reference = first-block row max + 96 log2 degraded silently beyond that window, where online softmax kept 44.8 dB
  *(field, E23, E24)*. iid Gaussian inputs only reached the window's edge *(field, E25)*: trained
  attention is concentrated, random data is not.
- Gate every softmax shortcut with spike inputs (a few keys with large logits far from the first block), raise the
  spike until the gate fails, and check norm ratios of O, LSE, dq, dk, dv, not `isfinite` counts.
- A max over a fully masked block is `-inf`, and `exp2(s − (−inf)) = +inf` → NaN once a real score meets it. Floor
  it before use (`-3e38` for a max applied only to its own masked scores, FlyDSL's `floor_masked_max`); a bound
  reused as the reference for later tiles needs a floor those scores cannot overflow against.
- With P packed to fp8 e4m3 (max 448) a fixed reference cannot replace the rescale.
- The exact path can be nearly as fast: a tuned online forward reached ~99–100% of the fixed-reference speed
  *(field, E26)*.

### 6.2 What the rescale must touch
- Per tile: `m_new = max(m_old, m_tile)` before the tile's exps, `corr = exp2(m_old − m_new)`, O and l multiplied
  by `corr`; the running max loop-carried. A reset max is correct at short S, the row-sum ratio falling with S
  (0.53 at 2048) *(field, E27)*.
- Rescale O and l, not P already packed: let in-flight P·V steps consume it on the old reference, then scale O and l
  once. Dropping the carried P's unpack-multiply-repack removed 5 pp of a 21% online overhead *(field, E28)*.
- The cost centre is the per-tile shift and O rescale, not the max (about 2.8 pp of a D=128 forward's ~16%) *(field, E29)*.
- Do not seed the shift with the previous iteration's max: P loses its ≤ 1 bound and a narrower window comes back
  (inf at the next input scale) *(field, E30)*.

### 6.3 Skipping rescales
- A skip branch must be wave-uniform; one wave holds 32 rows.
- A runtime branch in a hand-pipelined loop costs by itself (~1.3 pp per branch point) *(field, E32)*: count branch
  points; static instruction counts misprice both sides.
- Lazy rescale (keep the old reference while the max moved less than a threshold) pays only where its branch breaks
  no pipeline. FlyDSL's forward skips when every lane has `m_tile − m_row ≤ 8.0` (log2), tested as
  `ballot == exec`, so P may reach 2⁸. In a sparse-MLA forward the same branch was 31% slower (it broke a store
  pipeline) *(field, E33)*; on dense fp8 MLA decodes (D_v 512, bf16 P) it paid in all four kernels that tried it:
  2.7% at threshold 8 *(field, E37)*, 4–6% at threshold 0 *(field, E39)*, and at threshold 8 in single runs 8%
  *(field, E40)* and 7–13% *(field, E42)*.
- The threshold need only keep P, O and l finite: with bf16 P, threshold + log2(keys × max|V|) < 128; fp8 P caps it
  near 8. On those decodes 8 → 64 paid 4% *(field, E39)*, 8 → 80 re-based 48 above the new max 2.6–6.2%
  *(field, E41)*.
- Check that a skip stayed a branch: the backend if-converts a short body (2–3 scaled vectors) into `v_pk_mul_f32` +
  `v_cndmask` on every trip; an empty side-effecting inline asm in the body keeps the branch *(field, E38)*.

In FlyDSL: `../flydsl/attention.md` § softmax §6.3.

### 6.4 Rare rebase without a window
- Keep the reference loop-carried and seeded (§3). Per tile decide whether any score can exceed it; only then
  compute the exact tile max, raise the reference, multiply O and l by `2^−Δ` and recompute the tile.
- Decide before exp2: a test on the row sum sees an overflow after it happened, at any check frequency
  *(field, E34)*. A clamp under such a test only makes the error silent.
- A test that cannot miss: `‖q_i‖·max_j‖k_j‖` (q scaled by `sm_scale·log2e`) bounds every score of row i
  (Cauchy–Schwarz). With key norms from a pass over K, one comparison per row decides whether a rebase is reachable.
  NaN-free to spike 96 and bit-identical; arming it cost 2.0 pp at D=128, so that kernel arms it at D=64 only
  *(field, E35)*.

### 6.5 fp8 P with a fresh accumulator per tile: fold the rescale into the P·V MFMA
- If each tile's P·V goes into a fresh accumulator merged as `O·alpha + tile·beta`, exponentiate against
  `max(m_running, m_tile)` (beta then sits inside P and its sum) and pass `O·alpha` as the P·V MFMA's C: −10%
  instructions, producer 1.2–3.8% faster, and lower error, because beta had scaled the fp8 quantization error up
  *(field, E36)*.

## Verify
- ISA: one `v_exp_f32` per score per lane, no `v_ldexp_f32` or `__ocml` in the hot loop, clamps as `clamp`
  modifiers.
- A spike-input gate raised until it fails, norm ratios on every output; forward and backward gated together.
- The LSE prescale and the exp mode come from one place.
- Every value seeded into a score accumulator is accounted for: all seed sites, the scaling, the floor.

## Related
`mfma_layout.md` · `registers_occupancy.md` · `schedule_sync.md` · `correctness.md` · `gradients.md` · `split_kv.md` ·
`attribution.md` · `../flydsl/debug-flydsl-kernel.md` · `../flydsl/guides.md` § prefetch-data-load

## Evidence

- E1 [2026-10, gfx950, hipcc inline asm (no FlyDSL kernel), N=7, s_memtime slope method, median of 7 launches] `v_exp_f32` (and log, rcp, sqrt) 8.000 cycles per wave64 instruction, `v_mul_f32`/`v_add_f32`/`v_fmac_f32` 4.000 from one wave; at 2 and 4 waves/SIMD exp stays at 8.0 per SIMD while mul reaches 2.0; exp + mul in one wave 12.0 cycles per pair (microbenchmark)
- E2 [2026-08, gfx950, FlyDSL ?, N=2–4, palindromic arms, one process per arm, JIT and debug caches cleared per arm, ISA gate on vgpr/agpr/spill/LDS] softmax `v_exp_f32` pool priced by subtraction: 64 exps (deployed) 1.8363 / 1.8502 ms; 32 exps 1.7704 / 1.7685 ms (+4.3%); 0 exps 1.7041 / 1.6953 / 1.7109 / 1.7107 ms (+7.8%, 1293.8 TF/s), vgpr/agpr/spill/LDS bit-identical (gpt-oss D=64 attention forward, scored cell `d64_gptoss_b4`)
- E4 [2026-08, gfx950, FlyDSL ?, N=3, palindrome, three rounds per arm] exp2 replaced by an identity: 5.5701 against 5.8051 ms (−4.05%) (gpt-oss D=64 full-causal fused attention backward, B=4, Sq=Skv=8192, Hq64/Hkv8)
- E5 [2026-07, gfx950, FlyDSL ?, N=?, conv TF/s] dkdv: the range-reduced `ArithValue.exp2()` 974 → one bare `v_exp_f32` 1165 TF/s (+20%), dk/dv SNR 52.6 dB, deterministic; Schraudolph exp 1202; exp replaced by an identity 1237 (hd64 deterministic attention backward, dkdv, 16x16x32)
- E7 [2026-07, gfx950, FlyDSL ?, N=?, conv TF/s] dq: `ArithValue.exp2()` (v_exp + v_ldexp) 897 → one bare `v_exp_f32` 1118 TF/s (+25%), MfmaUtil 47 → 52.6, SNR 52.5 dB (hd64 deterministic attention backward, dq)
- E8 [2026-09, gfx950, FlyDSL ?, N=?, ?] softmax scale moved from Q to the score accumulator: backward at a spike that fires the dQ untwist gate 3.55683 → 0.40137 ms at D=128 and 12.04823 → 1.41074 ms at D=64 (8.52× and 8.53× → 1.00× and 0.99×); forward 0.5238 → 0.5935 ms at D=64 (+13.3%) and 0.1310 → 0.1415 ms at D=128 (+8.0%); of the D=64 +13.3%, +8.9% is the fold and +4.1% the rebase seed compensation, priced by an uncompensated build (0.5705 ms on d64_b4_s4096) (FlyDSL attention forward and backward, Primus-Turbo; Primus-Turbo 438692bc, 4099eaea)
- E10 [2026-07, gfx950, FlyDSL ?, N=?, SNR against a reference] Schraudolph exp2: dq/dk/dv SNR 34.8 / 34.9 / 34.9 dB; hardware exp 52.5 / 50.6 / 50.5, described as the bf16-pack ceiling; both deterministic (hd64 deterministic attention backward)
- E11 [2026-07, gfx950, FlyDSL ?, N=?, dk/dv SNR against a reference, all arms deterministic] hardware exp 52.6 / 52.6 dB; degree-3 polynomial 52.6 / 52.6; degree-2 polynomial 51.6 / 51.5 (≈ −1 dB) (hd64 deterministic attention backward, dkdv, B4 Hq128 Hkv16 D64 Skv16384)
- E12 [2026-07, gfx950, FlyDSL ?, N=?, tuning run bench conv TF/s] hardware exp 1113–1115 TF/s, degree-3 polynomial 925.5 (−16.7%), degree-2 polynomial 965.1 (−13.3%) (same dkdv)
- E13 [2026-07, gfx950, FlyDSL ?, N=?, ?] `v_exp_f16` with the f32↔f16 round trip against `v_exp_f32`: 1136 → 689 TF/s (−39%), SNR 49.7 dB, deterministic (hd64 deterministic attention backward, dkdv; the kernel's comment on its gated-off probe)
- E15 [2026-07, gfx950, FlyDSL ?, N=?, conv TF/s per shape; SNR over 4 seeds/shapes] Schraudolph dq without the row sum and renorm: 1202 → 1245 TF/s at 8192, 1179 → 1229 at 16384 (+4%), SNR Δ < 0.01 dB (34.79 → 34.79), deterministic (hd64 deterministic attention backward, dq)
- E17 [2026-09, gfx950, FlyDSL ?, N=?, ?] with the clamped fixed-reference forward entirely finite, its backward returned 815693 non-finite gradients at D=128 and 491459 at D=64 at an input scale of 8, 9.6e6 at 16 (FlyDSL attention forward and backward, B1 S4096 Hq32 Hkv8)
- E18 [2026-09, gfx950, FlyDSL ?, N=?, ISA of the build] online forward: the per-lane max fold grouped three at a time "still emits one three-operand max per triple at a quarter of the chain's dependency depth" (FlyDSL attention forward, online softmax; Primus-Turbo c4a0db7f)
- E20 [2026-07, gfx950, FlyDSL 0.2.2, N=1, tuning run scorer conv TF/s, one read per arm] row-sum fold with 4 independent accumulators (depth 32 → 8): 1128.1 against 1127.8 TF/s (Primus-Turbo hd64 attention forward, B=1, Sq=Skv=16384, full causal)
- E21 [2026-07, gfx950, FlyDSL ?, N=?, ?] row sum packed into `v_pk_add_f32`: 46 `v_pk_add_f32`, `v_add_f32` 86 → 0 (40 fewer instructions), vgpr 166 → 166, SNR 51.26 dB deterministic, wall −1.45% (same hd64 forward; unverified)
- E22 [2026-07, gfx950, FlyDSL 0.2.2, N=3, interleaved A/B in one session, three reads per arm, scorer] online-softmax row sum as `v_mfma_f32_16x16x32_bf16` with an all-ones A over the packed P: 1159.4 / 1159.1 / 1159.9 against 1137.0 / 1137.0 / 1137.2 TF/s (+1.96%); SNR 51.26 → 51.61 dB (same hd64 forward)
- E23 [2026-09, gfx950, FlyDSL ?, N=?, ?] fixed reference (prologue row max + REF_MARGIN 96, P clamped): the clamp narrows the bit-exact window from a gap of 206 to 96 log2, beyond which "the answer degrades instead of failing"; past it the path "silently drops the mass above the reference" (FlyDSL attention forward and backward)
- E24 [2026-09, gfx950, FlyDSL ?, N=?, against an fp32 reference] online path at a gap of 158.7 binades: 44.8 dB and gradient ratio 1.001 (FlyDSL attention forward and backward, D=128)
- E25 [2026-09, gfx950, FlyDSL ?, N=?, iid Gaussian inputs (`torch.randn` × alpha) swept in logit scale] row max − prologue tile max: the commit gives the measured spread as "near 97 even at a max logit of 140" (FlyDSL attention forward; Primus-Turbo d1f276a9)
- E26 [2026-09, gfx950, FlyDSL ?, N=2, tuning run score: geometric mean over llama-8b D=128 and gpt-oss D=64 of reference_ms / candidate_ms against a frozen pre-fix fixed-max tree, reference and candidate timed adjacently in one process, two repeats] online forward 0.9320 → 0.9961 (0.996244 / 0.995958; per cell D=128 1.0003 / 0.9989, D=64 0.9922 / 0.9930) (FlyDSL attention forward, online softmax; Primus-Turbo e3e3008c)
- E27 [2026-09, gfx950, FlyDSL ?, N=?, row sum against an fp32 reference] running max reset every iteration: row sum unchanged at 256 keys, 0.803 of the true value at 1024, 0.531 at 2048 (FlyDSL attention forward, D=128)
- E28 [2026-09, gfx950, FlyDSL ?, N=2, same process, two independent runs, against the kernel's own fixed-max path] dropping the rescale of the carried P: llama-8b D=128 +21.0 / +20.5% → +15.8 / +16.0%, llama-70b +21.1 / +21.6% → +16.0 / +16.5%, "worth 5.0 and 5.1 points" (FlyDSL attention forward)
- E29 [2026-09, gfx950, FlyDSL ?, N=2, same process, two independent runs, against the kernel's own fixed-max path; ablation] online overhead +15.8 / +16.0% (llama-8b D=128); by ablation the rest divides into 197 subtracts for the shift and 138 packed multiplies for the O rescale, the row-max reduction itself about 2.8 points (FlyDSL attention online forward)
- E30 [2026-09, gfx950, FlyDSL ?, N=?, ?] shift seeded with the previous iteration's max: P unbounded between the fold and the rescale, 6.2e15 at one input scale and inf at the next (FlyDSL attention forward, online softmax)
- E32 [2026-09, gfx950, FlyDSL ?, N=?, ?] ablation of the rare-rebase residual: detection (a max tree over 32 scores) ≈ 1.7 pp, `scf.if` rebase branch ≈ 2.6 pp (about 1.3 pp per site, two per main-loop iteration), loop-carried reference + QK seed ≈ 1.2 pp (FlyDSL attention online forward)
- E33 [2026-07, gfx950, FlyDSL ?, N=?, ?] lazy O rescale ported on its own into the sparse-MLA forward: cr4 −31%, the branch conflicting with the pstore pipeline (DeepSeek-V4 sparse-MLA attention forward)
- E34 [2026-09, gfx950, FlyDSL ?, N=?, non-finite outputs at a row far above the prologue tile] rebase detected from the row sum, one check per 8 tiles (`KV_UNROLL=4`): `KV_UNROLL` 4 → 1 "moved the failure point by zero" (FlyDSL attention forward and backward)
- E35 [2026-09, gfx950, FlyDSL ?, N=?, NaN gate at spike 1/8/24/36/48/96 × D=128/D=64 on O, LSE, dq, dk, dv; gradient norms against an fp32 reference] Cauchy–Schwarz skip, the key norms from a pre-pass over K and one comparison for the whole KV walk: no non-finite output up to spike 96; outputs bit-identical to the tree without the skip (D=128 dv 0.98890 / 0.97488 / 0.95148 at spike 24 / 48 / 96 on both); armed at D=128 as well it cost 2.0 pp of E26's tuning run score, so it is armed at D=64 only (FlyDSL attention forward, online softmax; Primus-Turbo e3e3008c)
- E36 [2026-09, gfx950, FlyDSL 0.3.2, N=2, same-process ABBA, two independent repeats; relL2 over 6 scorer runs] rescale folded into the P·V MFMA's C: 16 `v_pk_mul_f32` + 16 `v_pk_add_f32` fewer per tile and wave (128 of 1284 instructions); producer −1.30 / −1.65% (seq48), −1.22 / −1.33% (seq60), −3.78 / −3.39% (seq84), −1.19 / −1.58% (seq14); relL2 0.026227 → 0.024898 (GLM-5.2 TP4/EP4 sparse-MLA decode producer, fp8 P)
- E37 [2026-10, gfx950, FlyDSL 0.3.2, N=?, per-kernel CUDA-graph timer, paired timing the step was kept on (one-sided 95% bounds), tuning run noise floor 0.09%] wave-uniform lazy rescale (`ballot(m_blk > m_run + 8)`, rescale of the 32 accumulator vectors and the running sum inside the branch) as the only change of its step: +2.70% kept, +2.71% re-read (+2.67 … +2.75%), faster on 11 of 11 workloads (+0.04% at batch 8 to +4.6% at batch 112); threshold 0 (skip only when no max grows) measured 0.960–1.074× per workload in that step's own probe (dense fp8 MLA decode, 96 heads, query length 1, page size 1, batch 8–112)
- E38 [2026-10, gfx950, FlyDSL 0.3.2, N=1, compile-and-run probe, ISA dump] a runtime loop whose `if ballot(alpha != 1) != 0` body multiplies k f32x4 accumulators by alpha: k = 2 / 3 gave 40 / 60 `v_cndmask_b32` beside the `v_pk_mul_f32` with the branch still in `20_llvm_ir.ll`; with `_llvm.inline_asm(None, [], "", "", has_side_effects=True)` first in the body, 0 `v_cndmask` and the branch kept; k = 4, 6, 7, 24 kept the branch either way; outputs equal to torch; on a dense fp8 MLA decode the same pass had turned a per-head rescale branch into 36 `v_pk_mul` and 72 `v_cndmask` per step
- E39 [2026-10, gfx950, FlyDSL 0.3.2, N=? for the first two (local Kineto A/B), N=1 for the third (the bench harness's total over 11 batch sizes)] wave-uniform skip (`ballot` of `m_tile > m_ref + τ`, the rescale in a runtime loop of 0 or 1 trips) against none: speed 1.042 / 1.045 / 1.061 at batch 8 / 32 / 112, bitwise identical; τ 0 → 8: 1.032 / 1.014 / 1.021 (max diff 0.023, accuracy check passed); τ 8 → 64: bench-harness total 11.618 → 11.149 ms (−4.0%), accuracy check passed on 11 batch sizes (dense MLA decode, 96 heads, one query, fp8 KV, up to 112431 keys per row, fp32 accumulators; MI355X)
- E40 [2026-10, gfx950, FlyDSL 0.3.2, N=1, per-kernel CUDA-graph timer via the run's bench harness, warmup 3, 20 iterations, sum over 11 batch sizes, one run per arm] lazy rescale at threshold 8 log2 (`ballot` of `m_tile > m_ref + 8` over the wave, then a 0/1-trip runtime `range` around the O and l multiply) against rescaling every step: 8.542 → 7.846 ms (8.1% less time), the lazy build at 256 VGPRs and 0 spills; no NaN with logits 8× and 30× larger (dense MLA decode over paged fp8 KV, 96 heads, D 576/512, 32-key steps, 6 waves of 16 heads, batch 8–112, cache_seqlens 15–110k)
- E41 [2026-10, gfx950, FlyDSL 0.3.2, N=?, ablation ladder: the step against the version before it, recorded on the per-kernel CUDA-graph timer] threshold 8 → 80 log2 with the reference re-based to the new max + 48 on a rescale: gain +4.15% (time without it over time with it; one-sided 95% bounds +3.71…+4.60%), faster on 11 of 11 batch sizes, 2.6–6.2% less time each; max_diff 5.09e-7; inputs had sm_scale 1, logit std 34.6 and max 179 log2 at batch 8, where a simulation put the share of steps that rescale at 0.43 (36-step segments) and 0.085 (420-step) for threshold 8, 0.029 and 0.010 for 64 (same kernel as E40)
- E42 [2026-10, gfx950, FlyDSL 0.3.2, N=1, local harness (random lengths, n_pages 760149, width 112431), one run per arm, arms not alternated] wave-ballot lazy rescale (rescale and its 64 `v_pk_fma_f32` in an `scf_if_dispatch` branch) against the same kernel without it, b8/b16/b32/b112: 0.2806/0.4640/0.6997/1.9095 ms; threshold 0: 0.2706/0.4372/0.6989/1.7240; threshold 8 (log2): 0.2604/0.4157/0.6345/1.6642 (−7.2/−10.4/−9.3/−12.8%); the kept change (with bare exp and direct fp8→bf16 convert) +16.58% on the ablation ladder (3 pairs), 11/11 cases faster (96-head MLA decode, query length 1, fp8 KV, page size 1, batch 8–112)
- E43 [2026-07, gfx950, FlyDSL ?, N=2, each arm in its own process, alternated over two rounds, host-timed median of 9 blocks of 40 back-to-back calls] the softmax exp as inline-asm `v_exp_f32` behind the kernel's compiler-visible `v_min` anchors, against the `llvm.amdgcn.exp2.f32` intrinsic with the anchors removed: dq 0.79% less time, dkdv 1.06% more (the dkdv main loop's estimated nop cycles 205 → 439); dkdv all-intrinsic with the dP MFMAs issued before the exps 0.42% and 0.46% less time than the inline-asm base, issued one q-tile at a time between the exps 0.32% less (hd64 deterministic attention backward, B=1, Sq=Skv=16384)
