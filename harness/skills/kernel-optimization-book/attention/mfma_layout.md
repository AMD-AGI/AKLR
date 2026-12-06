---
title: "Attention — MFMA timing, atom choice, fragment layouts and fp8 MFMAs on gfx950"
kind: topic
lever: attn_mfma_layout
ops: [attention, mla]
gens: [gfx950]
dtypes: [bf16, fp8]
regimes: [many query rows, few query rows, dQ dK dV, causal]
flydsl: 0.3.2
basis: measured N=3; the lane maps of §3 and the layout reasoning of §4 and §8 are source-semantics
sources:
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:3500
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:3732
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:182
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:3199
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_utils.py:5560
  - ROCm/FlyDSL@dd8373349:kernels/attention/flash_attn_gfx950.py:520
  - cases/dsa_sparse_mla_8_heads.md
  - cases/fp8_paged_mqa_logits.md
  - cases/fp8_paged_mqa_logits_32_heads.md
  - cases/mla_causal_bf16_fixed_rows.md
  - cases/mla_cprr_split_kv.md
  - cases/mla_one_query_fp8_pool_96_heads.md
  - cases/mla_sparse_fp8_kv_pool.md
  - cases/mla_varlen_many_query_rows.md
---

# MFMA atoms and fragment layouts in an attention kernel

> Attention chains GEMMs through registers: S (or dP) leaves one MFMA as a C fragment and enters the next one as an
> operand. The atom therefore fixes the softmax lane map, the reductions, the store and the register footprint, not
> only the MAC rate. GEMM-side atom facts: `../gemm/mainloop.md` §5; per-lane register counts per atom:
> `../hardware/gfx950/matrix_core.md`; transposed-read lane maps: `lds.md` §3.

## Route here when
- You are choosing the atom of an attention GEMM, or porting a kernel from one atom to another.
- You need the lane ↔ (row, column) map of an operand or accumulator to write a mask, a reduction, a pack or a store.
- You are counting how much softmax work fits under the MFMAs, or considering fp8 for one of the GEMMs.

## 1. MFMA timing on gfx950 (measured)
HIP inline-asm microbenchmarks, one wave per SIMD, one accumulator chain, VALU ops that do not read the MFMA's result:

| Instruction | Pipe cycles | Issue blocked | VALU shadow per MFMA |
|---|---|---|---|
| `v_mfma_f32_16x16x32_bf16` | 16 | 8 | 8: one `v_exp_f32` or two `v_mul_f32` *(field, E23)* |
| `v_mfma_f32_32x32x16_bf16` | 32 | 8 | 24: three exps or six multiplies *(field, E23)* |
| `v_mfma_f32_16x16x16_bf16` | 16 | 4 | 12: one exp or three multiplies *(field, E23)* |

- An MFMA followed by k VALU ops takes `max(pipe cycles, X + 8·k_exp + 4·k_mul)` cycles in one wave, X = 8 for the
  two 128-bit-operand atoms and 4 for 16x16x16, within 2 % at all 52 points measured (k_exp ≤ 6, k_mul ≤ 12) *(field, E23)*. A filled shadow
  is free; each op past it costs its full price (16x16x32 + 2 exps 1.48× the kernel time) *(field, E23)*. A VALU op
  that reads the MFMA's own result also waits for it; the formula does not cover that.
- A chain dependent through srcC runs at the pipe rate in one wave *(field, E23)*, but not with every SIMD busy (§8):
  count the chains a loop needs at the occupancy it runs at, not from a one-wave probe.
- **One MFMA pipe per SIMD.** MFMA streams of two waves on one SIMD run one after the other (1.93× the time), four
  waves on four SIMDs run at one wave's rate *(field, E24)*. Another wave's VALU on that SIMD issues only inside the
  MFMA's shadow, and makes no progress while the MFMA wave fills its own *(field, E24)*: moving softmax to another
  wave on the same SIMD adds no VALU throughput (waves w and w + 4 of a 5-wave workgroup share a SIMD *(field, E24)*;
  exp and mul draw on the same shadow, `softmax.md` §1).
- `16x16x16_bf16` takes 16 cycles like `16x16x32` for half the K: half the MAC rate (2.03× the time at the same MACs)
  *(field, E23)*. The "4-cycle issue, 12-cycle shadow" figure belongs to 16x16x16, not to 16x16x32.
- 16x16x32 and 32x32x16 have the same MAC rate (one-wave loops at equal MACs: 0.98) *(field, E23)*, but 32x32x16
  leaves 1.5× the VALU shadow per MAC; register footprint and lane maps (§3) decide between them.
- An MFMA microbenchmark with one inline-asm statement per MFMA reads 17.2 cycles per 16x16x32, not 16.0
  *(field, E23)*: put the whole loop, with `.p2align`, in one asm statement.
- **Softmax budget.** A 32 kv × 32 q tile at head dim D needs D/8 `32x32x16` MFMAs for QK and P·V together, i.e. 3·D
  shadow cycles, against 16 `v_exp_f32` per wave (128 cycles) plus max, shift, pack and sum: the exps alone take two
  thirds of the shadow at D = 64, one third at D = 128. FlyDSL's forward groups one `32x32x16` with three exps
  (`_sched_barrier_exp_pairs(traits, 6, 3, …)`), exactly one shadow.
- These are pipe facts: at the power cap rank by wall time and sclk (`attribution.md` §8,
  `registers_occupancy.md` §8).

## 2. A bf16, int8 or fp8 MFMA ignores EXEC
- On gfx950 the 16-bit and 8-bit MFMAs (bf16, f16, i8, and the e4m3 f8f6f4 forms) read every lane's A and B and wrote
  the full-K result to all 64 lanes under every EXEC mask tried, 0 included *(field, E25)*. The F32-input MFMAs look at
  EXEC but do not mask cleanly: depending on the mask they wrote all 64 lanes with partial sums, or only some
  lanes; only EXEC = 0 wrote nothing *(field, E25)* (`../gemm/correctness.md` §6). Rely on EXEC for no MFMA; for a form
  not listed, run the probe first.
- A bf16 builtin under a divergent `if` in plain HIP, under the half-wave masks, overwrote all masked-off lanes with partial sums and left no lane
  right *(field, E25)*.
- Skip MFMA work with a wave-uniform branch, and mask scores with `-inf` (exp2 then gives exactly 0). Per-wave
  classification of diagonal blocks: `gradients.md` §8.

## 3. Fragment layouts (bf16, wave64)
`D[m][n] = Σ_k A[m][k]·B[k][n] + C[m][n]`; s indexes the 8 bf16 values of an operand register group, t and e the f32
accumulator elements of a lane.

| Atom | A | B | C / D |
|---|---|---|---|
| 16x16x32 | m = lane%16, k = (lane//16)·8 + s | n = lane%16, k = (lane//16)·8 + s | n = lane%16, m = (lane//16)·4 + t, t < 4 |
| 32x32x16 | m = lane%32, k = (lane//32)·8 + s | n = lane%32, k = (lane//32)·8 + s | n = lane%32, m = (e//4)·8 + (lane//32)·4 + e%4, e < 16 |

- In C the lane is the column n: 16x16x32 gives a lane 4 consecutive m, 32x32x16 four runs of 4 (the others in
  lane ^ 32).
- Prove a map element by element with a position-encoded input (a ramp in one operand, ones in the other), the ramp
  exact in bf16 (integers ≤ 256). Row-sum and sum-over-k checks are permutation-invariant.

## 4. Orientation: compute Sᵀ and keep P inside the lane
- **Sᵀ.** Issue QK with A = K and B = Q. C is then Sᵀ: a lane holds the scores of one q row (16 kv per 32x32x16 tile,
  the other 16 in lane ^ 32). Row max and row sum are in-lane folds plus one `permlane32_swap`, and per-row values
  (running max, l, LSE, delta) are one per lane. FlyDSL's gfx950 forward computes QK this way (`qk`,
  `_reduction_pair`). Both QK operands stay contiguous in d; the only transposed read is Vᵀ for P·V (`lds.md`).
- **P or dS feeding the next GEMM is locked to the previous GEMM's C layout.** Orient the previous GEMM so the next
  GEMM's contraction index is C's element index m, never the lane index n; P then packs inside the lane (FlyDSL's
  forward passes P as B of P·V with A = Vᵀ). With the contraction index on the lane, the cross-lane transpose of P
  alone took a Triton tile loop to 1.08–1.40× the in-lane time at 4–8 kv steps per tile and 1.51–1.59× at 32–64,
  and with online softmax to 9.6–13.3× *(field, E26)*.
  The dS orientation of a backward follows the same argument but was not timed.
- In Triton, write `S = tl.dot(q, tl.trans(k))` and `tl.dot(p, v)`: the AMD backend picks the transposed MFMA layout
  and P stays in the lane. The Sᵀ form `tl.dot(k, tl.trans(q))` with a transpose of Pᵀ is not rewritten
  *(field, E26)*. Check the ISA for `ds_write_b16` or `permlane16` between the two dots.
- Count `v_mfma` when a tile dimension divided over the waves falls below the atom width: a [kv = 64, q = 128] dot over
  4 waves with a 32-wide atom issues 96 QK MFMAs instead of 64 at head dim 64; at head dim 128 the on-lane form spilled
  116–152 registers *(field, E26)*.
- The k order is free as long as both operands of an MFMA agree: address the other operand's transposed reads to
  produce C's kv order (`(e//4)·8 + (lane//32)·4 + e%4` for 32x32x16), and the C elements pack straight into B
  registers.
- **Store.** A 32x32x16 O fragment holds runs of 4 consecutive d per lane; FlyDSL swaps halves with
  `permlane32_swap` to store 16 B per lane (`_store_permlane_o`). A 16x16x32 fragment's 4 values go out as one
  8-byte store.

## 5. Choosing the atom per GEMM
- Dump the atom of every GEMM in every kernel before reasoning; changing the atom is a port (fragment layout,
  transposed reads, registers, softmax lane map): read the ISA delta before timing.
- **P·V with few query rows per head (MLA decode): the K = 32 atom (`16x16x32` bf16 or f16), not the half-rate K = 16
  one.** Changing only the P·V MFMA, K = 16 took 1.10–1.16× the time at 128–4096 keys where P·V runs on dedicated
  value waves (1.24–1.26× at 112,431 keys) *(field, E27, E28)*, and 1.029–1.047× where the same waves run QK and P·V,
  no difference at batch 32 (gaps this small can differ by GPU) *(field, E29)*; it was never faster. K = 32 needs at least 32 keys per P·V step.
- The smaller atom can clock higher at the power cap (`../gemm/mainloop.md` §5): rank atoms on wall time, sclk and
  power, never on MFMA utilization.

In FlyDSL: `../flydsl/attention.md` § mfma_layout §5.

## 6. Row sums on the matrix pipe
- The softmax row sum can be an MFMA with a constant all-ones A over the packed P. Use 16x16x32: half the pipe cycles
  of a 32x32x16 row sum, which by the measured kernel's own accounting would cost more than the VALU adds it replaces.
- With packed P as B of a 32x32x16 P·V (n = q = lane%32, k = kv), read the same registers as B of a 16x16x32 and fill A
  with bf16 1.0 (`0x3F803F80` per dword) in lanes where `lane%4 == 0 and (lane//4)%2 == (lane//16)%2`, zero elsewhere:
  element 0 of each lane's D is its own q's sum, the adds and the `permlane32_swap` disappear. With 16x16x32 QK and P·V
  and one q row per lane, a plain all-ones A gives every element the row's sum *(field, E31)*.
- *(field, E30)* It is not a speed lever where the VALU row sum is already cheap: in a FlyDSL bf16 causal forward
  whose VALU row sum is 7 adds per kv step with the lane reduction deferred, the MFMA row sum made no difference
  (0.996–1.006). Expect a gain only where the VALU row sum is large per step and VGPRs bind.
- It can anchor register allocation at the VGPR limit (`registers_occupancy.md` §4): 2–6 more VGPRs there, no spills
  *(field, E31)*; check the spill count before and after.
- **An MFMA that reads P straight from an inline-asm pack (`v_cvt_pk_bf16_f32`) can read stale registers**: the
  compiler's hazard recognizer does not see inline-asm results (`schedule_sync.md`). At one shape the pack gave SNR
  −10.34 dB against 53.56 dB and calls were not bit-identical; the same source at another shape was correct
  *(field, E32)*, so a clean shape clears nothing. `sched_barrier(0)` + `s_nop 1` between the pack and its MFMAs, or
  the compiler's conversion, was clean at both *(field, E32)*; gate every build on run-to-run bit equality.

## 7. More rows per wave
- Two M tiles per wave sharing every K/V fragment halve the operand reads per MAC but double the output state: O is
  `ROWS·D/64` and Q `ROWS·D/128` dwords per lane.
- *(field, E33)* In aiter's Triton flash-attention forward, doubling rows per wave (32 → 64) lost at every causal
  shape: 1.30–1.59× the time at 128–512 workgroups, 1.04× at B = 4, S = 8192, D = 64 (occupancy 2 → 1 waves per SIMD),
  1.24× at D = 128 with 156 spills (3.11× with `waves_per_eu=1`: lifting the hint does not rescue an over-wide tile);
  non-causal it gained 2.5 % (no difference with `waves_per_eu=1`; small enough to differ by GPU). Price the occupancy step first (`registers_occupancy.md` §3), keep several workgroups per
  CU after halving the tile count, and time causal and non-causal separately.

## 8. fp8 MFMAs
- **Only the wide-K f8f6f4 forms raise MFMA throughput.** The legacy fp8 forms cost the bf16 cycles for the same K
  (`32x32x16` 32.09 cycles both), the wide forms do 4× the K in 2× the cycles (`32x32x64` 64.36, `16x16x128` 32.11);
  the scaled forms at scale 1.0 made no difference *(field, E34)*. Name the shape whenever an fp8 speed-up is quoted.
- **Wall time is not cycles.** With all 256 CUs MFMA-bound on random operands (32x32 forms) the clock under bf16 fell to 1731 MHz,
  under legacy fp8 it stayed near 2154 MHz: legacy fp8 took 0.80× the bf16 time; with 32 CUs, or zero operands, no
  difference *(field, E34)*. Measure wall time and the shader clock, on random data.
- A dependent chain of 32x32x16 MFMAs issued every 44.06 cycles with all CUs busy, a 32x32x64 f8f6f4 chain every 64.37,
  so a latency-bound loop took 2.56× as long in bf16 as in the wide form at the same FLOPs *(field, E34)*.
- The scaled forms (`v_mfma_scale_f32_16x16x128_f8f6f4`, `…_32x32x64_…`) take E8M0 scales (bias 127): scale bytes of
  127 give the unscaled product (`../hardware/gfx950/matrix_core.md` §2). In LLVM the wide-K forms exist only as the
  scale intrinsics; with both scales the constant 0 the backend selects the unscaled encoding
  (`SIInstrInfo.td:316-327`, LLVM `e2a39f50`).
- A GEMM qualifies when its contraction fills the wide form's K: 64 for 32x32x64, 128 for 16x16x128. At D = 64, QK and
  dP (contraction D) and dV and dK (contraction BLOCK_Q = 64) can use only 32x32x64, which puts S and dP in the 32x32
  C layout; dQ can use either once BLOCK_KV ≥ 128.
- A scale must be constant along the contraction axis to leave the MFMA. A tensor contracted along different axes in
  two GEMMs (dO in dP = dO·Vᵀ and dV = Pᵀ·dO; dS) needs a per-tensor scale or two quantized copies: why fp8 attention
  defaults to per-tensor scales.
- fp8 operands do not shrink the f32 accumulators (16 VGPRs per lane per 32x32 tile, 4 per 16x16); legacy fp8 halves
  the operand registers and a wide-K MFMA doubles them (146 / 138 / 162 VGPRs for bf16 / legacy fp8 / f8f6f4 in a
  probe) *(field, E34)*.
- Converting e4m3 to bf16: `v_cvt_scalef32_pk_bf16_fp8` with scale 1.0 converts a pair in one instruction, against
  two for `v_cvt_pk_f32_fp8` + `v_cvt_pk_bf16_f32`, both bit-exact; the two-step path took 1.21× the time in a
  VALU-bound loop at one wave per SIMD, 1.49× with 16 waves per SIMD *(field, E35)*.
- **Treat accuracy as a budget:** error powers of independent quantizations add (P and V both in e4m3: 0.998–1.001×
  the sum of each alone) *(field, E36)*. In a model of a D = 64 forward, e4m3 P alone gives 32.0–32.2 dB SNR at logit
  std ≤ 1 and e5m2 is 5.8–6.0 dB worse *(field, E36)*, so fp8 P puts a D = 64 forward below a 48 dB gate. Re-run the
  model on your logits' distribution.
- fp8 P also constrains the softmax shift (`softmax.md` §6.1, §6.5).

In FlyDSL: `../flydsl/attention.md` § mfma_layout §8.

## Verify
- The atom of every GEMM in every kernel is read from the ISA, not assumed.
- Lane maps and k orders are proven element by element with position-encoded inputs.
- No MFMA relies on EXEC to be masked or skipped.
- An atom or rows-per-wave change reports VGPR, spill, occupancy and sclk next to the wall time.

## Related
`softmax.md` · `lds.md` · `registers_occupancy.md` ·
`schedule_sync.md` · `gradients.md` · `attribution.md` ·
`../gemm/mainloop.md` · `../hardware/gfx950/matrix_core.md`

## Unverified records

Recorded once on kernels not in this repository, no test case; measure before acting.

- (§5) Kernels that hold S, dP and dS of a tile (dQ, dK/dV): 16x16x32, whose 4-f32 C fragment lowers the transient
  register peak and stores without a permlane. Rewriting a dK/dV kernel from 32x32x16 took the backward from 581 to
  632 TF/s (a full rewrite; the cause was not isolated) *(field, E7)*.
- (§5) The O kernel with many query rows per tile: 32x32x16 (FlyDSL's gfx950 forward, `flash_attn_utils.py:3500`); a
  spill-free D = 64 port to 16x16x32 ran 8.4 % slower *(field, E11)*.
- (§8) Storing only the dQ partials in fp8 saved bytes, not MFMA time: +3.5–4.1 % with dQ SNR 47.9 → 31.3 dB
  *(field, E18)*.

## Evidence

A FlyDSL version is given only where the cited run, or another round in the same container and venv, printed it
(`flydsl.__version__`, an import path with its version, or a `pip install flydsl==` in the run's own setup); otherwise
`FlyDSL ?`. E23–E25, E34 and E35 are HIP microbenchmarks, E26 and E33 Triton kernels and E36 a PyTorch model, not
FlyDSL kernels. The month is the run's, or, where the number is unverified, of the date it was reported.

- E7 [2026-07, gfx950, FlyDSL ?, N=?, the tuning run's bench (backward TF/s)] dK/dV kernel rewritten from 32x32x16 to 16x16x32 (each 32x32 accumulator split into 4 independent 16x16 chains): backward 581 → 632 TF/s; the tuning run's best before the rewrite read 581.26, and Primus-Turbo 482981f5, which carries the rewrite, starts its message from 632 (gpt-oss attention backward, b1 s8192 causal, D=64, GQA 64/8; Primus-Turbo 482981f5)
- E11 [2026-08, gfx950, FlyDSL ?, N=1, tuning run scorer `fwd64` (WARMS=5, REPS=40, min of 40, five fresh processes)] the spill-free, numerically exact 16x16x32 port (vgpr 128, spill 0, SNR bit-identical): `fwd64` 0.9234, 2.0407 ms = 1077.6 TF/s, −8.4% (gpt-oss D=64 attention forward, B=4 Hq=64 Hkv=8 S=8192 causal)
- E18 [2026-08, gfx950, FlyDSL ?, N=3, tuning run bench, three reads of the score cell; the round's gate read two (+3.51% against the previous best 978.30)] dQ split-K partials stored as E4M3: 1015.7 / 1015.4 / 1015.2 TF/s against a ~975 clean-tree median (+4.1%); dq SNR 31.32–31.39 dB at D64 against 47.9 dB in bf16, dk/dv unchanged; the tuning run's total over its four kept changes 970.5 → 1012.65 (+4.34%) (gpt-oss D=64 attention backward, B=4 Hq=64 Hkv=8 S=8192 full causal)
- E23 [2026-11, gfx950 (MI355X), hipcc inline asm and compiler builtins (no FlyDSL kernel), N=3, s_memtime cycles inside the kernel (a 64-unit minus a 32-unit loop body, 21 reads) and paired CUDA-graph replay times of one-workgroup kernels with the cache flushed before each call, run again on a second GPU] one wave, one accumulator chain: cycles per MFMA 16x16x32 16.00, 32x32x16 32.0, 16x16x16 16.0 (14.41-20.35, irregular in a bare stream); with VALU after each MFMA, max(pipe, X + 8·k_exp + 4·k_mul) with X = 8 (16x16x32, 32x32x16) and 4 (16x16x16) within 2% at 52 points (k_exp ≤ 6, k_mul ≤ 12, mixed, exps independent or chained), e.g. 16x16x32 +1 exp 16.13, +2 mul 16.17, +2 exp 23.87, +3 mul 20.18; 32x32x16 +3 exp 32.3, +6 mul 31.82, +4 exp 39.84, +7 mul 36.0; 16x16x16 +1 exp 16.15, +3 mul 16.18, +2 exp 19.85; kernel-time ratios: filled shadow 1.011 (16x16x32) and 1.013 (32x32x16), one op past it 1.48 (+2 exp) and 1.25 (+3 mul, 16x16x32), 1.25 (+4 exp) and 1.13 (+7 mul, 32x32x16), 16x16x16 +1 exp 0.975 and +3 mul 0.979 against its bare stream, +2 exp 1.207; 1, 2 or 4 chains 16 or 32 cycles, 4 against 1 chain 1.000 (asm 16x16x32), 1.002 (32x32x16), 0.996 (builtin), no `s_nop` between dependent MFMAs in the builtin loops; 16x16x16 against 16x16x32 at the same count 1.032, at the same MACs 2.029; 32x32x16 against 16x16x32 at the same MACs 0.984; one asm statement per MFMA read 17.2 cycles per 16x16x32 (an `s_nop 0` between statements, loop unaligned) (MFMA microbenchmark, one workgroup, 6144 16x16 or 3072 32x32 MFMAs) check: checks/attention__mfma_layout__01_1_mfma_timing_on_gfx950_measured/check_1.py
- E24 [2026-11, gfx950 (MI355X), hipcc inline asm (no FlyDSL kernel), N=3, s_memtime per wave (21 reads) and paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] 16x16x32 MFMA waves of one CU: two MFMA waves on one SIMD 1.934× the time of two on two SIMDs (32.37 against 16.39 cycles per MFMA per wave), four waves on four SIMDs 1.001× one wave; a VALU wave beside an MFMA wave: `v_exp_f32` 16.22 cycles on the same SIMD, 7.63 on another, 8.42 alone; `v_mul_f32` 8.30, 3.63, 4.5; the MFMA wave 16.22 against 16.18 cycles; VALU worth two shadows 1.433× (exp) and 1.396× (mul) the time on another SIMD, worth one shadow 1.002 and 1.011 against one MFMA wave alone; partner VALU beside an MFMA wave that fills its own shadow 251 (exp, 16x16x32 + 1 exp), 138 (mul, + 2 mul) and 476 cycles per op (32x32x16 + 3 exp), beside a bare 32x32x16 stream 12.5 cycles per exp; waves w and w + 4 of a 5-wave workgroup on one SIMD (HW_REG_HW_ID) (6144 MFMAs per wave) check: checks/attention__mfma_layout__01_1_mfma_timing_on_gfx950_measured/check_2.py
- E25 [2026-11, gfx950 (MI355X), hipcc inline asm (no FlyDSL kernel), N=3, one wave per launch, all 64 lanes read back, 3 launches per process, run again on a second GPU] under EXEC = all, 0x1, low 32, high 32, 0xFFFF0000FFFF0000 and 0: bf16 16x16x32 and 32x32x16, f16 16x16x32, i8 16x16x64, e4m3 f8f6f4 16x16x128 and 32x32x64 (C inline 0 or a VGPR) wrote 64 of 64 lanes with every element equal to the full-K sum; `v_mov_b32` in the same region wrote 64, 1, 32, 32, 32, 0 lanes; `v_mfma_f32_16x16x4_f32` wrote 4 lanes (0x1) and 64 lanes with partial sums (low 32, high 32, 0xFFFF0000FFFF0000), 0 under EXEC = 0; `v_mfma_f32_32x32x2_f32` wrote 2 lanes (0x1), 64 with partial sums (low 32, high 32), exactly the 32 active lanes with full sums (0xFFFF0000FFFF0000), 0 under EXEC = 0; a bf16 16x16x32 builtin under a divergent `if` in plain HIP: 32 masked-off lanes overwritten under the three half-wave masks, 0 of 256 elements right, nothing written under EXEC = 0 (A = B = 1.0, C = 0) check: checks/attention__mfma_layout__02_2_a_bf16_int8_or_fp8_mfma_ignores_exec/check_1.py
- E26 [2026-11, gfx950 (MI355X), Triton 3.8.0 (no FlyDSL kernel), N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] attention tile loop, kv on lane (P = transpose of Sᵀ, cross-lane through LDS) over kv in-lane (P from S's element index), both 32x32x16, same MFMA count, no spills, SNR 52.5-53.1 dB: no softmax (P = exp2(S)), BM 128 BN 128, 4 waves: 1.396 (16 batch·heads, seq 1024, D 64), 1.586 (16, 4096, D 64), 1.083 (16, 1024, D 128), 1.561 (16, 4096, D 128), 1.136 (64, 512, D 128), 1.510 (4, 8192, D 64); online softmax, BM 128 BN 64: 10.892 (16, 1024, D 128), 13.343 (16, 4096, D 64), 9.553 (64, 512, D 128); the in-lane `tl.dot(q, tl.trans(k))` form compiles to a transposed MFMA layout with 4-8 `ds_write` and no `permlane16` between the dots; the BN 64 on-lane form issues 96 instead of 64 QK MFMAs at D 64 and at D 128 uses 512 VGPRs with 116-152 spilled, the in-lane form 220-299 VGPRs, no spill (Triton attention forward tile loop, bf16) check: checks/attention__mfma_layout__04_4_orientation_compute_s_and_keep_p_insid/check_1.py
- E27 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times of the whole call (producer and combine) with the cache flushed before each call, run again on a second GPU] P·V as two `v_mfma_f32_16x16x16bf16_1k` over one `v_mfma_f32_16x16x32_bf16` (same operands, 242 VGPRs, no spill, same output): 1.148 (batch 4, 4096 keys), 1.148 (batch 8, 1024), 1.236 (batch 8, 112431), 1.150 (batch 64, 4096), 1.258 (batch 64, 112431), 1.236 (batch 112, 112431); control 1.000 (dense fp8 MLA decode, P·V on 7 dedicated value waves, 96 heads, query length 1, page size 1, 760,149-page pool) check: checks/attention__mfma_layout__05_5_choosing_the_atom_per_gemm/check_1.py
- E28 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times of the whole call with the cache flushed before each call, run again on a second GPU] the same two arms at small batch and context: 1.039 (batch 1, 64 keys), 1.156 (batch 1, 512), 1.154 (batch 1, 2048), 1.103 (batch 2, 128), 1.159 (batch 16, 256); control 1.001 (same dense fp8 MLA decode) check: checks/attention__mfma_layout__05_5_choosing_the_atom_per_gemm/check_3.py
- E29 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times of the whole call with the cache flushed before each call, run again on a second GPU] P·V as two `v_mfma_f32_16x16x16f16` over one `v_mfma_f32_16x16x32_f16` (229 VGPRs, no spill, same output), waves running QK and P·V: 1.031 (batch 16, 1501 pages), 1.047 (batch 16, 5145), 1.012 (batch 32, tie), 1.029 (batch 64), 1.045 (batch 128); batch 8, whose path both arms share, 1.000; control 1.000 (sparse fp8 MLA decode, 64 heads, query length 1, 128 + 1024 indices) check: checks/attention__mfma_layout__05_5_choosing_the_atom_per_gemm/check_2.py
- E30 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] VALU row sum (7 `v_add_f32` per kv step, permlane reduce at the end of the walk) over one all-ones `v_mfma_f32_16x16x32_bf16` row sum per step: 1.005 (n_q 128), 1.000 (256), 1.000 (512), 0.999 (893), 1.003 (1024), 1.001 (4096), 1.006 (16384) at 12 heads, 0.996 (512) and 0.997 (1024) at 48 heads, all ties; control 1.000; SNR against fp32 at n_q 893 53.47 (VALU) and 53.56 dB (MFMA) (bf16 causal online-softmax forward, qk head dim 192, v head dim 128, 16x16x32 QK and P·V, one q row per lane, 64-row workgroups, n_q = n_kv) check: checks/attention__mfma_layout__06_6_row_sums_on_the_matrix_pipe/check_1.py
- E31 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, ISA dump of each arm, run again on a second GPU] whole-kernel `v_add_f32` 21 → 2, permlane swaps 6 → 4, MFMAs 40 → 42 with the MFMA row sum, whose all-ones A puts each lane's own row sum in every D element (no end-of-walk reduction); `.vgpr_count` VALU / MFMA row sum 116 / 118 at n_q 893 and 110 / 116 at n_q 4096, `.vgpr_spill_count` 0 in every arm (same forward) check: checks/attention__mfma_layout__06_6_row_sums_on_the_matrix_pipe/check_3.py
- E32 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, SNR against fp32 over 8 calls, bitwise equality of the 8 calls, per-row error, run again on a second GPU] MFMA row sum with P packed by inline-asm `v_cvt_pk_bf16_f32`: n_q 893 unpadded SNR −10.34 dB, calls not bit-identical, MSE of rows (q//4)%2 == 0 over the others 5.088e6; with `sched_barrier(0)` + `s_nop 1` 53.56 dB, bit-identical, ratio 1.083; compiler pack 53.56 dB, 1.083; n_q 4096: all three 53.6 dB, bit-identical, ratio 1.078 (same forward with the MFMA row sum) check: checks/attention__mfma_layout__06_6_row_sums_on_the_matrix_pipe/check_2.py
- E33 [2026-11, gfx950 (MI355X), Triton 3.8.0 (no FlyDSL kernel), N=3, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] 32 rows per wave (BLOCK_M 128, 4 waves) over 64 rows per wave (BLOCK_M 256), and over 64 rows with `waves_per_eu=1`: B4 Hq64 Hkv8 S8192 D64 causal 0.959 / 0.964, non-causal 1.026 / 1.016 (tie); B1 Hq64 Hkv8 D64 causal S2048 0.772 / 0.803, S1024 0.681 / 0.838, S512 0.630 / 0.755; B4 S8192 D128 causal 0.808 / 0.322; control 0.999; registers (arch + acc VGPRs) D64 causal 177 (0 spills), 256 (26 spills), 282 (0); D128 335 (0), 512 (156), 512 (170); every arm SNR 52.5-54.1 dB against fp32 (aiter's Triton flash-attention forward, bf16, config overrides) check: checks/attention__mfma_layout__07_7_more_rows_per_wave/check_1.py
- E34 [2026-11, gfx950 (MI355X), hipcc builtins (no FlyDSL kernel), N=3, s_memtime cycles per MFMA and paired CUDA-graph replay times with the cache flushed before each call, shader clock as s_memtime cycles over wall time, run again on a second GPU] every wave loops one form on two alternating register operand sets, same FLOPs per arm: cycles per MFMA bf16 and fp8_fp8 32x32x16 32.09, 16x16x32 18.52 (8 accumulators), f8f6f4 32x32x64 and its scaled form 64.36, 16x16x128 32.11; dependent single chain 32x32x16 44.06, 32x32x64 64.37; wall time, 32x32, 8 accumulators: 256 CUs random operands fp8_fp8 / bf16 0.804 (1 wave per SIMD) and 0.803 (2), clock 2154 against 1731 MHz, bf16 / wide 2.242 and 2.241, fp8_fp8 / wide 1.802 and 1.799; zero operands fp8_fp8 / bf16 0.996 (tie), bf16 / wide 1.948, fp8_fp8 / wide 1.939, bf16 clock 2254 MHz (1731 on random operands); 32 CUs 0.993 (tie), 1.966, 1.951; one chain fp8_fp8 / bf16 unstable (the GPUs disagreed, no winner), bf16 / wide 2.560, fp8_fp8 / wide 2.433; 16x16, 256 CUs fp8_fp8 / bf16 unstable (the GPUs disagreed, no winner), bf16 / wide 2.170, fp8_fp8 / wide 2.114; 32 CUs 0.996 (tie), 2.254, 2.244; scaled / unscaled wide form 1.000-1.009 (tie) everywhere; VGPRs (8 accumulators + 2 operand sets) 146 / 138 / 162 for bf16 / fp8_fp8 / f8f6f4 32x32, 50 / 42 / 66 for 16x16, accumulators 16 and 4 dwords per lane for every form (MFMA probe) check: checks/attention__mfma_layout__08_8_fp8_mfmas/check_1.py
- E35 [2026-11, gfx950 (MI355X), hipcc builtins (no FlyDSL kernel), N=3, ISA counts, bitwise comparison with torch, paired CUDA-graph replay times with the cache flushed before each call, run again on a second GPU] e4m3 → bf16, per 4 codes: 2 `v_cvt_scalef32_pk_bf16_fp8` against 2 `v_cvt_pk_f32_fp8` + 2 `v_cvt_pk_bf16_f32`; 0 of 256 codes differ from torch's float8_e4m3fn → bfloat16 on either path; loop of 16 codes per lane per iteration plus add and xor, two-step over one-step 1.215 (256 CUs, 1 wave per SIMD), 1.216 (8 CUs), 1.493 (16 waves launched per SIMD); control 1.000 (conversion probe) check: checks/attention__mfma_layout__08_8_fp8_mfmas/check_2.py
- E36 [2026-11, CPU float64 model (no GPU kernel), torch, N=3, SNR of O against a float64 reference over 5 seeds, run again on a second GPU host] D = 64, 256 q rows, per-row scale to the format max: kv 8192 logit std 1: bf16 P 56.07, e4m3 P 32.0, e5m2 P 25.96 dB (gap 6.03), P and V in e4m3 28.91 dB, noise power over the sum of each alone 0.998; kv 1024 std 1: 56.26 / 32.16 / 26.15 (5.94), 1.001; kv 8192 std 4: 64.08 / 39.9 / 33.92 (5.92), 0.999; kv 512 std 4: 64.77 / 40.45 / 34.44 (5.81), 1.000; kv 8192 std 0.25: 56.14 / 32.16 / 26.13 (6.00), 1.001 (PyTorch model of an attention forward's P quantization) check: checks/attention__mfma_layout__08_8_fp8_mfmas/check_3.py
