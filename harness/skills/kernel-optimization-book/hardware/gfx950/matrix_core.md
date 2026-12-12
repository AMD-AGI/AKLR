---
title: CDNA4 ISA — the matrix cores (MFMA) for a GEMM main loop
kind: topic
ops: [gemm, moe, attention]
dtypes: [bf16, fp16, fp8, mxfp8, mxfp4]
regimes: [any]
gens: [gfx950]
flydsl: 0.3.2
basis: measured N=3 (one-wave inline-asm probes compared bit for bit against a host reference, and graph-timed inline-asm loops, every check run again on a second GPU) for the statements marked with an E line; the rest is source-semantics, read from the CDNA4 ISA guide
sources:
  - cases/fused_moe_swiglu_shuffled_16x16_dim6144_top4.md
---

# Matrix cores (MFMA) in the CDNA4 ISA

> What AMD's CDNA4 ISA guide says about MFMA, for someone writing or tuning a gfx950 GEMM main loop, and what
> gfx950 did where a probe tested it. Every statement cites the guide, except the gfx950 measurements, which have
> `E` lines under Evidence, each with its test case. Values marked *(derived)* are arithmetic on cited numbers, not
> text from the guide.
> Short names: **ch07** = `cdna4/ch07_matrix_arithmetic_instructions.md`, **vop3p** =
> `cdna4/ch12_10_vop3p_instructions.md`, **ch13** = `cdna4/ch13_microcode_formats.md`, **ch03** =
> `cdna4/ch03_kernel_state.md`. General instruction lookup is in `lookup.md`; memory instructions, `s_waitcnt`,
> LDS and barriers are in `memory_and_sync.md`.

## Route here when
- You are choosing an MFMA atom and need its shape, opcode, register count or cycle count.
- You are building operand fragments or reading accumulators and need the lane-to-element map.
- You are writing inline asm around MFMAs and must count the wait states yourself.
- A GEMM card makes a claim about MFMA hazards, register files or rates and you want the spec text.

## 1. MFMA families on gfx950

**Naming.** "V_MFMA_[output type]\_[M]X[N]X[K][\_[B]B]\_[input type] where B (which is 1 if not specified) is the
number of matrices (or blocks)" (ch07 §7.1). Each instruction but the two `V_MFMA_SCALE_*` is a `#### V_MFMA_…` or `#### V_SMFMAC_…` heading
in vop3p, followed by `Opcode: N`; from the skill folder,
`rg -n '^#### V_S?MFMA' hardware/gfx950/cdna4/ch12_10_vop3p_instructions.md` lists them and ch13 §13.3.6.1 Table 90 maps the
numbers. Chapter 7 gives the dense list with cycle counts (§7.1.2 Table 28), the F8F6F4 forms (§7.1.5) and the
sparse list (§7.5 Table 33).

The atoms a dense GEMM uses (C and D are F32, I32 for I8):

| Instruction (opcode) | A, B | Registers A / B / C,D per lane | Cycles (Table 28) | Passes |
|---|---|---|---|---|
| `V_MFMA_F32_16X16X32_BF16` (53), `…_F16` (84) | bf16, f16 | 4 / 4 / 4 *(derived)* | 16 | 4 |
| `V_MFMA_F32_32X32X16_BF16` (55), `…_F16` (85) | bf16, f16 | 4 / 4 / 16 *(derived)* | 32 | 8 |
| `V_MFMA_I32_16X16X64_I8` (54) | i8 | 4 / 4 / 4 *(derived)* | 16 | 4 |
| `V_MFMA_I32_32X32X32_I8` (56) | i8 | 4 / 4 / 16 *(derived)* | 32 | 8 |
| `V_MFMA_F32_16X16X32_{FP8,BF8}_{FP8,BF8}` (112–115) | fp8 or bf8 per operand | 2 / 2 / 4 *(derived)* | 16 | 4 |
| `V_MFMA_F32_32X32X16_{FP8,BF8}_{FP8,BF8}` (116–119) | fp8 or bf8 per operand | 2 / 2 / 16 *(derived)* | 32 | 8 |
| `V_MFMA_F32_16X16X128_F8F6F4` (45) | FP8, BF8, FP6, BF6 or FP4 per operand | F8 8, F6 6, F4 4 / same / 4 | 32 if either is F8, else 16 | 8 or 4 |
| `V_MFMA_F32_32X32X64_F8F6F4` (46) | as above | as above / 16 | 64 if either is F8, else 32 | 16 or 8 |
| `V_MFMA_SCALE_F32_16X16X128_F8F6F4`, `…_32X32X64_…` | as above, plus E8M0 scales | as above, plus one scale source each for A and B | as unscaled | — |

- **Passes.** vop3p states "This instruction performs N passes" for 84, 85 and 112–119. It states none for
  45, 46 and 53–56; for those the column is Table 28's cycles ÷ 4, from "PASS | 4 clock cycles" (ch07 §7.6).
- **Register counts** *(derived)* follow ch07 §7.1.4: `K_L = K / (64 / (M * B))` items per lane, two per register
  for 16-bit, four for 8-bit, eight for 4-bit; 6-bit inputs need "six contiguous registers" for 32 values. C and D
  hold M·N·B/64 32-bit items. The F8F6F4 counts are stated: F8 in both ch07 §7.1.5 and the vop3p entries'
  "Matrix size requirements", F6 and F4 only in ch07 §7.1.5.
- **XF32:** no XF32 instruction appears in any chapter file.
- **Other dense families** (Table 28): F32 inputs (`32x32x1_2B`, `16x16x1_4B`, `4x4x1_16B`, `32x32x2`,
  `16x16x4`); the older F16/BF16 (`32x32x8`, `16x16x16`) and I8 (`32x32x16`, `16x16x32`) forms with half the K;
  the multi-block `_2B`/`_4B`/`_16B` forms; F64 (`16x16x4`, `4x4x4_4B`).
- **Sparse SMFMAC** (ch07 §7.5): "a 4:2 structurally-sparse matrix A and dense matrices B, C, and D"; "Only the
  A-matrix may be sparse". Table 33 has F16/BF16, I8 and FP8/BF8 forms in 16x16 and 32x32, e.g.
  `V_SMFMAC_F32_16X16X64_BF16` (16 cycles). "the C and D matrices are identical, referenced by the instruction's
  VDST field"; SRC2 holds the sparsity index and "can only be VGPR", whatever ACC_CD says.

## 2. Operands and layout

### Register files and operand fields
VOP3P-MAI fields (ch13 §13.3.6.1 Table 89): VDST [7:0], CBSZ [10:8], ABID [14:11], ACC_CD [15], OP [22:16],
SRC0 [40:32], SRC1 [49:41], SRC2 [58:50], ACC [60:59], BLGP [63:61].

- **A and B choose their file independently; C and D share one.** "ACC[0] : 0 = read SRC-A from Arch VGPR; 1 =
  read SRC-A from Acc VGPR", ACC[1] the same for SRC-B; ACC_CD "Indicates that SRC-C and VDST use ACC VGPRs"
  (Table 89; same in ch07 §7.1). On gfx950 `v_mfma_f32_16x16x32_bf16` with A in AccVGPRs and B in arch VGPRs, and
  the reverse, gave all 256 elements of the exact A·B+C, and the assembler rejects a C and D in different files
  *(field, E2)*: to accumulate in AccVGPRs, C must be there too. Only this opcode was run; the others share the
  encoding field.
- **Sources.** Table 89 has no SGPR codes ("0 - 107 | Reserved"): 128 is 0, 129–208 are small integers,
  240–248 float constants, 256–511 VGPRs. ch07 §7.1.2 rules: "Src0/1 can be only VGPR, SRC2 can be
  inline/constant"; F8F6F4 (§7.1.5 rules): "Src0/1 can be only VGPR/ACC_VGPR. SRC2 can be
  VGPR/ACC_VGPR/Constant". A zero accumulator can therefore be the inline constant 0.
- **Alignment.** ch07 §7.1: the registers "must be contiguous, and … the first register must be aligned to the
  number of registers required"; the §7.1.2 and §7.1.5 rules tables only say "need to be even aligned". gfx950
  binds the even rule, not the count rule: for `v_mfma_f32_16x16x32_bf16` the assembler rejects a 4-register A or
  C/D at an odd start (v[5:8], v[1:4]) and accepts one at an even start that is not 4-aligned (v[2:5]), and on
  hardware A or C/D in v[42:45] gave all 256 elements exact; a one-register A and B of `v_mfma_f32_16x16x4_f32` in
  odd VGPRs (v41, v43) were assembled and exact too *(field, E3)*. So a multi-register operand starts at an even
  VGPR and a one-register operand anywhere. Measured on these two opcodes; for another, assemble it and compare one
  wave against a reference.
- **Capacity.** ch03 §3.1 Table 2: V0–V255 and AV0–AV255. ch03 §3.6.4: "A wave may have up to 512 total VGPRs,
  256 of each type"; below 512 the split "is flexible"; "VGPRs are allocated in groups of eight Dwords".
- **Moves.** `V_ACCVGPR_READ` (vop3p, opcode 88), `V_ACCVGPR_WRITE` (89), `V_ACCVGPR_MOV_B32`
  (`cdna4/ch12_08_vop1_instructions.md`, opcode 82). VOP3P instructions are VALU instructions (ch06 §6.3).
  AccVGPRs "can also be loaded directly from memory" (ch03 §3.6.4): the DS, MUBUF/MTBUF and FLAT encodings carry
  an ACC bit (ch13 §13.4.1 bit 25, §13.5–§13.6 bit 55); see `memory_and_sync.md`.
- **EXEC, rounding, denormals.** "ignores exec mask from MODE and forces it to 1 for all threads"; "forces it to
  RNE"; input and output denormals are kept (ch07 §7.1.2 and §7.1.5 rules). §7.4 agrees for inputs narrower
  than 32 bits but says the F32-input MFMAs "honor the denormal-handling flags in MODE", which the §7.1.2 rules
  table contradicts (§6 below). On gfx950, one wave, MODE and EXEC set right before the MFMA *(field, E1)*:
  - all three opcodes tested, `v_mfma_f32_16x16x4_f32`, `v_mfma_f32_32x32x2_f32` and `v_mfma_f32_16x16x32_bf16`,
    rounded 4 of 4 inexact sums to nearest even under all four MODE round modes;
  - `16x16x32_bf16` kept a denormal A, C, product and result under every f32 denorm field, and wrote the full result
    in all 64 lanes with EXEC = lanes 0–15 or 32–63;
  - the F32-input forms follow MODE's f32 denorm field, C and result too, which §7.4 exempts: 0 flushes a denormal A, C and result but keeps
    a denormal product added to a normal C; 1 keeps denormal inputs and flushes a denormal result; 2 flushes
    denormal inputs and a denormal result; 3 keeps all, and so does the launch MODE of a hipcc kernel (0x3F0);
  - the F32-input forms do not ignore EXEC, nor mask cleanly: with EXEC = lanes 0–15, `16x16x4_f32` wrote all 64
    lanes as if A and B of the off lanes were 0 (0 lanes equal to the full result, also with lanes 32–63), and
    `32x32x2_f32` left lanes 16–31 and 48–63 unwritten and wrote C plus only the k = 0 term, whose operands sit in
    lanes 0–31, so the off lanes 16–31 were still read; with lanes 32–63 it wrote all 64 lanes with C plus the
    k = 1 term.

  Keep EXEC full around every MFMA, and do not rely on MODE for the denormals of an F32-input MFMA; other opcodes
  were not run. Correct FP8/BF8 results need "SH_MEM_CONFIG, bit[8] … set to 1" (ch07 §7.3), a privileged register
  the driver sets.
- **Negate.** The vop3p notes of 45, 46 and 53–56 say "NEG[1:0] and ABS[1:0] must be zero. NEG[2] and ABS[2]
  may be used to control matrix C". Table 89 has no NEG or ABS field. The F64 MFMAs reuse BLGP as negate bits for
  A, B and C (ch07 §7.1.6.4). On gfx950 only the F64 form negates: `neg:[…]` on `v_mfma_f64_16x16x4_f64`
  assembles into bits 61–63 and negated A, B or C exactly (256 of 256 elements each), the assembler rejects
  `neg_lo` and `abs` on `v_mfma_f32_16x16x32_bf16` and `neg` on `v_mfma_f32_16x16x4_f32`, and bit 63 (the notes'
  NEG[2]) set by hand on the bf16 MFMA changed nothing (256 of 256 equal to the plain A·B+C) *(field, E4)*. To
  subtract, negate C, A or B with a VALU op before the MFMA.

### Lane layout (ch07 §7.1.4)
- **Inputs.** "A[b,i,k] is placed in the item `k % K_L` of lane `i + M * (b + B * (k / K_L))`"; B[b,k,j] the
  same with j and N (§7.1.4.1). Items fill each 32-bit register little-endian from bit 0 (§7.1.4).
- **Outputs.** H = 4 for every non-F64 MFMA, `B_I = ceil(64 / (N * M / H))`, `M_I = (64 / B_I) / N`,
  `G = M / (H * M_I)`; D[b,i,j] is item `(i % H) + H * (i/(H * M_I) + G * (b / B_I))` of lane
  `j + N * ((i / H) % M_I + M_I * (b % B_I))` (§7.1.4.2).

Worked out for the GEMM atoms *(derived; they agree with the BF16 and IU8 tables in §7.1.5.1 and the
32x32 example in §7.1.3.1)*:

| Atom | Lane l holds of A (B: column instead of row) | Register r of lane l holds D[i][j] with |
|---|---|---|
| 16x16x32 bf16/f16 | row l%16, k = 8·(l/16) … +7 | i = 4·(l/16) + r, j = l%16, r = 0..3 |
| 32x32x16 bf16/f16 | row l%32, k = 8·(l/32) … +7 | i = 8·(r/4) + 4·(l/32) + r%4, j = l%32, r = 0..15 |
| 16x16x64 i8 | row l%16, k = 16·(l/16) … +15 | as 16x16 |
| 16x16x32 fp8/bf8 | row l%16, k = 8·(l/16) … +7 | as 16x16 |

- **F8F6F4** (§7.1.5.1 tables). FP4 and FP6 follow the formula: lane l holds k = 32·(l/MN) + item, item 0–31
  (MN = 16 in 16x16x128, 32 in 32x32x64). The FP8 tables do not, and gfx950 follows the tables: in 16x16x128 item q
  of lane l holds k = 16·(l/16) + q for q < 16 (v0–v3) and 64 + 16·(l/16) + (q − 16) for q ≥ 16 (v4–v7); in
  32x32x64, 16·(l/32) + q and 32 + 16·(l/32) + (q − 16). Read from the A operand of both scaled atoms, through the
  block scales and against an FP4 B: every FP8 item sat at the tables' k and every FP6 and FP4 item at the
  formula's, 2048 of 2048 in each probe *(field, E5)*. An FP8 lane therefore holds 32 bytes from two 32-wide scale
  blocks. The order shows only where k does: with block scales that vary along K, and when FP8 meets FP4 or FP6 in
  one instruction; FP8 on both sides with uniform scales gives the same sum for any k order A and B share. In
  those two cases lay out FP8 fragments by this map. B was not probed on its own.
- The LDS transpose reads that produce MFMA operand layouts (`DS_READ_B64_TR_B16/_B8/_B4`,
  `DS_READ_B96_TR_B6`) are in ch11 §11.4; see `memory_and_sync.md`.

### CBSZ, ABID, BLGP (ch07 §7.1.6)
- **CBSZ and ABID** broadcast one block of A's lanes: `S = 64 / (1 << CBSZ)`, `p_a(l_a) = (l_a % S) + (S * ABID)`.
  "The largest legal value of CBSZ is 4"; (1 << CBSZ) above the block count is "undefined"; ABID ≥ (1 << CBSZ)
  "is not legal" (§7.1.6.1).
- **BLGP** permutes B's lanes (Table 29): 0 none; 1 and 2 broadcast the first or second 32 lanes; 3 "Rotate 16
  lanes left", `(l_b + 16) % 64`; 4–7 broadcast one 16-lane group.
- On gfx950 BLGP 4 (bit 63) on `v_mfma_f32_16x16x32_bf16` gave the plain A·B+C in 256 of 256 elements, not the
  broadcast of B's lanes 0–15 (3 of 256 matched it) *(field, E4)*: test a BLGP broadcast on the atom you use before
  you build on it.
- The documented output layout needs "CBSZ, ABID, and BLGP … all set to 0" (§7.1.3.1).
- **F8F6F4 repurposes them.** "CBSZ[2:0] defines the matrix A format, BLGP[2:0] defines the matrix B format":
  000 E4M3 (FP8), 001 E5M2 (BF8), 010 E2M3 (FP6), 011 E3M2 (BF6), 100 E2M1 (FP4); any mix is allowed and no
  broadcast happens (§7.1.5 rules, §7.1.6.2, §7.1.6.5). ABID[0] becomes the scale enable.

### Scaled MFMA (ch07 §7.2, §7.2.1, §7.1.5 rules)
- **Format.** The scale block is 32 along K, for F4, F6 and F8. The scale is "an 8-bit exponent (bias 127) with
  valid values in: -127, 127 (0xFF is NaN)", applied "after the normal dot product prior to output/accumulation"
  (§7.2).
- **Encoding.** A 4-dword instruction "that looks like two back-to-back VOP3P's": a Load-Scale pair, then the
  MFMA (§7.2.1). SRC0 is the A scale and SRC1 the B scale (9-bit `SCALE_SRC0/1` in figure
  `cdna4/images/x280.png`). `{OP_SEL_HI[n], OP_SEL[n]}` selects one byte of every lane: 00 → [7:0], 01 → [15:8],
  10 → [23:16], 11 → [31:24]. "Scale values (SRC0 and SRC1) can be either VGPRs or Inline constants (floats,
  using only the exponent portion)."
- **Lane map.** 64 scales per operand per instruction, "one-quarter of one VGPR across 64 lanes" (§7.2.1). Lane l
  carries row l%16, K block l/16 for 16x16x128, and row l%32, K block l/32 for 32x32x64 (§7.2.1 scale tables).
  On gfx950 the scale of lane group s multiplied k = 32s … 32s+31 of FP4 and FP6 A in both atoms (2048 of 2048
  items) *(field, E5)*; for FP8 the bytes a lane group holds span two blocks (§2 Lane layout). One VGPR holds four
  instructions' scales *(derived)*.
- **Enable.** "ABID[0] = 1'b1 : Must be set for V_MFMA_SCALE_…"; "ABID[0] = 1'b0 : forces all scales into the
  ALU as 1.0f" (§7.1.5 rules). "The scale value is used just for one instruction and does not carry forward into
  non-"scale" MFMA ops" (§7.2.1). On gfx950 the scaled MFMA is the `v_mfma_ld_scale_b32` prefix (0xD3AC) followed
  by the plain `v_mfma_f32_16x16x128_f8f6f4` opcode (0xD3AD) with ABID[0] (bit 11) set. With E4M3 A and B and
  lane-uniform scales, the prefix with ABID[0] = 1 scaled the plain result by exactly 2^(scale_a + scale_b − 254)
  (8 at 129 / 128, 0.001953 at 120 / 125), the prefix with ABID[0] = 0 left it exactly unscaled, and a plain MFMA
  right after a scaled one, or one with ABID[0] = 1 and no prefix, gave the unscaled result bit for bit: no scale
  carries over *(field, E6)*. LLVM's `v_mfma_scale_*` mnemonic and `__builtin_amdgcn_mfma_scale_*` always set
  ABID[0] and the assembler takes no `abid:` modifier, so the bit matters only in raw-encoded (`.long`) code. Run
  on 16x16x128 E4M3 only; for 32x32x64 or FP4/FP6 run the check with those encodings first.
- **Exponent rule as printed:** "d_exp = (a0_exp+b0_exp) + (a1_exp+b1_exp) + … + c_exp + scale_a + scale_b"
  (§7.1.5 rules); PDF page 59 prints the same, with every term added.

## 3. Dependencies and wait states

Why they exist: "their partially-written results may be observable, a certain amount of independent instructions
must sometimes be present between the issuance of a matrix core instruction and accesses to its results or
modification of the registers that hold its inputs" (ch07 introduction). The rules are ch07 §7.6 Table 38
("VOP3P-Matrix Opcodes Required NOPs"); ch04 §4.5 Table 11 has no MFMA row. The program supplies them: "insert
NOPs (or independent VALU instructions)" (§7.6). `S_NOP n` covers n+1 ("s_nop 0 // Wait 1 cycle", "s_nop 0xf //
Wait 16 cycles", `cdna4/ch12_05_sopp_instructions.md` S_NOP), so a wait of 18 or 20 takes two.

gfx950 does not interlock these hazards: a 2-pass `v_mfma_f32_4x4x4_f16` chained on its own accumulator gave
wrong values in every output with 0 or 1 wait and in none with 2 *(field, E7)*, and a VALU read right after
`v_mfma_f32_16x16x32_bf16` returned the old value in 89% of outputs *(field, E9)*. A missing wait does not always
show: that probe read the 8-pass `32x32x16` bf16 result right at 0 waits, where the probe of §5 read 448 of 1024
dwords stale *(field, E10)*. A test that passes without a wait does not prove the wait unneeded; cover Table 38.

**Terms** (§7.6): "XDLOP | Matrix math on {I8, F16, BF16}", "DGEMM | V_MFMA…F64", "PASS | 4 clock cycles".
"SGEMM" is used but not defined. FP8/BF8, F8F6F4 and the SCALE forms are not named; applying the XDL rows to
them is a reading, not text.

**Reading caveat.** Table 38 prints four values in each multi-value row, with no labels. The order 2, 4, 8, 16
passes of the first (writing) MFMA is inferred: the SGEMM block names its four rows `V_MFMA_F32_4X4X4F16`,
`…16X16X16F16`, `…32X32X8F16` and `…32X32X4F16`, which Table 28 gives 8, 16, 32 and 64 cycles. The table runs over
PDF pages 74–77; the Markdown places all of it under the page-74 marker.

**XDL or V_SMFMA\* writes a VGPR, then** (Table 38; the pass-count column labels are inferred):

| Second instruction | 2 pass | 4 pass | 8 pass | 16 pass | ISA comment |
|---|---|---|---|---|---|
| XDL reads SrcC exactly the same as the 1st vDst | 2 | 0 | 0 | 0 | "the two V_MFMA must be the same number passes and vDst and vSrc start from the same offset and same VGPR size"; gfx950: exact at these counts for 2, 4, 8 and 16 passes *(field, E7)* |
| XDL reads SrcC overlapped with the 1st vDst | 4 | 6 | 10 | 18 | "overlapped with XDL" |
| S/DGEMM reads SrcC | 3 | 6 | 10 | 18 | "Overlapped with S/DGEMM" |
| V_MFMA reads SrcA/SrcB (V_SMFMA\* also its index SrcC) | 5 | 8 | 12 | 20 | "No internal forwarding path, need to wait previous V_MFMA/V_SMFMA* commit result to VGPR" |
| VM, LDS, FLAT, Export read overlapped with the 1st vDst; VALU read/write (RAW + WAW) | 5 | 8 | 12 | 20 | |

Other rows:

| First instruction | Second instruction | Waits | ISA comment |
|---|---|---|---|
| Non-DLops VALU writes a VGPR | V_MFMA\* or V_SMFMA\* reads it | 2 | "No internal 4 & 8 cycle forwarding path." |
| XDL/SMFMA reads SrcC | VALU writes a VGPR overlapping the 1st SrcC (WAR) | 1 / 3 / 7 / 15 | "XDL read at S11, VALU write at S11, so needs 1 wait for this case" |
| V_CMPX\* writes EXEC | V_MFMA\* | 4 | "Doesn't support execution mask forwarding with XDL/DGEMM" |
| SGEMM writes a VGPR | SrcC exact · S/DGEMM SrcC overlapped · XDL SrcC overlapped · SrcA/B · VALU/VM/LDS | 2,0,0,0 · 2,4,8,16 · 0 · 4,6,10,18 · 4,6,10,18 | |

The DLops and F64 rows are in the same table; they do not bear on a dense GEMM loop.

**Applied to a GEMM loop** *(derived, under the reading above)*:
- **K chain on one accumulator.** The same atom accumulating into the same registers needs 0 for every atom in §1
  (all have at least 4 passes). On gfx950 such chains were exact at 0 waits on bf16 `16x16x32` and `32x32x16` and
  f16 `32x32x4_2b` *(field, E7)*, and on fp8 `16x16x128` and `32x32x64` and the F32-input `16x16x4` and `32x32x2`
  *(field, E10)*. The chain costs no time either: one accumulator chained back to back against 4 accumulators in
  turn showed no difference (under 2%) for bf16 `16x16x32` and f16 `32x32x4_2b` at 1 and 2 waves per SIMD and for
  bf16 `32x32x16` at 2; at 1 wave per SIMD the `32x32x16` chain was 2.8% faster, a gain this small can differ by
  GPU and is to be timed at the reader's own shape *(field, E8)*. A 4-, 8- or 16-pass atom needs no extra
  accumulators to hide its latency. A 2-pass atom's 2 waits make the one-accumulator chain 35.5% slower at
  1 wave per SIMD and cost nothing at 2 (1.3%) *(field, E8)*: interleave accumulators or run 2 waves per SIMD.
  FP8 chains were not timed. If the pass count (an F8F6F4 operand switching between F8 and F6/F4), the start
  register or the size differs, the overlapped row applies: 6 / 10 / 18.
- **MFMAs on disjoint registers** match no row.
- **Reading accumulators out** (`V_ACCVGPR_READ`, any VALU, `ds_write`, `buffer_store`) or a VALU overwriting
  them: 8 after a 4-pass atom (16x16x32 bf16; 16x16x128 with FP6/FP4), 12 after an 8-pass atom (32x32x16 bf16;
  16x16x128 with F8), 20 after a 16-pass atom (32x32x64 with F8). Table 38 says "VGPR" throughout and does not
  separate AccVGPRs from arch VGPRs. On gfx950 a `v_mov` read of D, with only `s_nop` in between, needed at least
  7 waits after bf16 `16x16x32` (table: 8), 11 after fp8 `16x16x128` (12), 5 after bf16 `32x32x16` (12) and 7 after
  fp8 `32x32x64` (20); with fewer it silently read the old value, and three MFMAs queued ahead on other
  accumulators did not change the minimum *(field, E10)*. The minimum does not follow the pass count, and read last-written
  first it is the table's (`../../gemm/correctness.md` §7): do not trim below the table. The F32-input `16x16x4` and `32x32x2` read right at
  0 waits where the SGEMM row asks 10 and 18 *(field, E10)*; follow the table there too.
- **Zero-initialised accumulator.** A VALU zero-fill needs 2 before the MFMA reads it; an inline-constant 0 in
  SRC2 needs none, and gave exactly A·B on gfx950 (bf16 `16x16x32`, 0 of 256 dwords off) *(field, E10)*.
- **An MFMA result used as A or B** of a later MFMA (not a plain GEMM): 8 / 12 / 20.
- **Overwriting A/B fragments** while an MFMA that read them is in flight: Table 38 has no row for a VALU, LDS or
  VMEM write to an MFMA's SrcA/SrcB registers. The guide is silent; probe the compiler (`llc`) instead.

## 4. Throughput

Measured on gfx950, one-workgroup inline-asm loops of 3072 MFMAs per wave, bf16 atoms:
- **VALU work hides under an in-flight MFMA up to its shadow**, issued by the same wave or by another wave on the
  same SIMD. 1 `v_exp_f32` or 2 `v_mul_f32` after each `16x16x32`, or 3 `v_exp_f32` after each `32x32x16`, showed
  no difference from the MFMAs alone (22.84 against 22.60 µs, 43.17 against 42.61 µs), against 1.35–1.68x for the
  serial sum; 3072 exps in wave 4 next to wave 0's 3072 MFMAs added 1.3% (`16x16x32`) and 0.6% (`32x32x16`)
  *(field, E12)*. Each op past the shadow adds its full cost: `16x16x32` with 2 exps took 1.46x the MFMAs alone,
  with 4 exps 2.36x; `32x32x16` with 6 exps 1.73x *(field, E12)*. Budget VALU work per MFMA against this shadow
  (`../../attention/mfma_layout.md` §1). LDS, VMEM and fp8 or F8F6F4 atoms were not measured.
- **A second MFMA stream on the same SIMD does not overlap**: two waves of one SIMD issuing the same `16x16x32`
  stream took 43.12 µs against a serial sum of 40.93 µs (+5.3%); for `32x32x16`, 83.62 against 80.97 µs (+3.3%, a
  gap this small can differ by GPU) *(field, E13)*. Waves sharing a SIMD hide VALU work, not matrix time: put MFMA
  waves on different SIMDs.

What the guide states:
- "The core operation implemented inside the matrix core is the 4 × 1 times 1 × 4 outer matrix product, yielding
  16 output values", combined "both in parallel and in series" (ch07 introduction).
- Cycle counts (Tables 28 and 33), "PASS | 4 clock cycles" (§7.6), pass counts in vop3p, and for F8F6F4 "Larger
  cycle count if either matrix A or B is F8" (Table 28).
- Co-execution: Table 38's WAR row is headed "Co-Execution Anti-Dependency" and says "XDL and VALU could access
  arch VGPR"; §7.6 says "insert NOPs (or independent VALU instructions)". "XDL 2x opcodes read SRCC Faster"
  (SGEMM block) is not explained.
- Not stated in any chapter file: the MFMA issue rate per SIMD or CU, whether the cycle count blocks the next
  MFMA, whether LDS or VMEM instructions issue during an MFMA, the core clock frequency, or peak FLOP/s.

MACs per cycle *(derived: M·N·K·B ÷ Table 28 cycles)*:

| Atoms | MAC / cycle |
|---|---|
| f16/bf16 `32x32x8`, `16x16x16` | 256 |
| f16/bf16 `16x16x32`, `32x32x16`; fp8/bf8 `16x16x32`, `32x32x16`; i8 `32x32x16`, `16x16x32` | 512 |
| i8 `16x16x64`, `32x32x32`; F8F6F4 with an F8 operand | 1024 |
| F8F6F4 with FP6/BF6/FP4 on both operands | 2048 |

- fp8 through F8F6F4 runs at twice the per-cycle rate of the fp8 `16x16x32` form.
- A 16x16 atom and its 32x32 sibling tie per cycle. They differ in C/D registers per instruction (4 vs 16) and in
  the wait before the accumulators can be read (8 vs 12 for bf16).

## 5. Where this meets the GEMM cards

| Card section | Here |
|---|---|
| `../../gemm/mainloop.md` §5 MFMA atom choice | §1 atom table, §4 rates |
| mainloop §4 Register plan and inline-asm constraints | §2 register files and sources; §3 "VALU writes → MFMA reads: 2" (its constraint rule 1) |
| mainloop §2 8-wave pipeline, §3 4-wave whole loop | §3: K chains need no padding (exact at 0 waits on bf16, fp8 and F32-input atoms); the peeled first phase's `src2=0` is the inline constant and gives exactly A·B; an epilogue scheduled between the closing MFMAs must still cover 8 / 12 / 20 between the last MFMA writing an accumulator and any read of it: on gfx950 a read inside that window silently returned the old value *(field, E10)* |
| mainloop §7 Occupancy and allocation knobs | ch03 §3.6.4: granule 8, 256 + 256 per wave. The card's occupancy tiers and round-to-4 rule are not in the guide |
| `../../gemm/correctness.md` §6 Bounds (MFMA ignores EXEC) | §2 "forces it to 1 for all threads": on gfx950 bf16 `16x16x32` and `32x32x16` and fp8 `16x16x128` and `32x32x64` wrote the full result in all 64 lanes under every mask tested (lanes 0–31, 32–63, 0–15, lane 0, none). The F32-input `16x16x4` and `32x32x2` do not ignore it: EXEC = 0 wrote nothing, and under every partial mask D was wrong in all 64 lanes (`32x32x2` left 32 lanes unwritten under lanes 0–15, both left 60–62 unwritten under lane 0) *(field, E11)*. Mask no MFMA with EXEC; bound ragged tiles with the buffer descriptor |
| correctness §7 Register classes and inline asm | §3: the card's 8 / 8 / 12 / 20 match the VALU row at 4 / 4 / 8 / 16 passes |

## 6. Gaps and inconsistencies in the chapter text
- **Table 38:** four values per row with no pass-count labels (§3 caveat).
- **Load-Scale prefix:** the prose and figure x280 give 0xD3AC; the operand table gives "0xCC35 in bits [31:16]".
- **SCALE opcodes:** Table 90 and vop3p give no opcode number for `V_MFMA_SCALE_*`.
- **Clamp:** the ch07 rules tables say "Supported. uses the FP16_OVFL bit"; vop3p notes for 45, 46 and 53–56 say
  "CLAMP is not supported".
- **NEG[2]/ABS[2]** are named in vop3p notes but have no field in Table 89; on gfx950 bit 63 does nothing on the
  bf16 MFMA (§2).
- **Alignment:** count-aligned (§7.1) versus even-aligned (rules tables); gfx950 binds the even rule (§2).
- **FP8 F8F6F4 layout** tables disagree with the §7.1.4 formula (§2).
- **F64 `4X4X4_4B`:** 32 cycles in Table 28, "4 passes" in vop3p.
- **Denormals of F32-input MFMAs:** §7.4 says they honor MODE; the §7.1.2 rules table says the MFMAs ignore
  MODE's denorm control. gfx950 honors MODE (§2).

## Related
`INDEX.md` · `lookup.md` · `memory_and_sync.md` · `../../gemm/mainloop.md` ·
`../../gemm/correctness.md` · `../../gemm/schedule_and_locality.md`

## Evidence
- E1 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, MODE set by `s_setreg_imm32_b32` and EXEC by `s_mov_b64` right before the MFMA, outputs compared bit for bit against a host reference, run again on a second GPU] round modes 0–3: 4 of 4 inexact sums rounded to nearest even on all three opcodes; f32 denorm field 0: the F32-input forms flushed a denormal A, C and result and kept a denormal product added to a normal C (2^-125 + 2^-140); field 1: denormal inputs kept, a denormal result (2^-70 · 2^-70) flushed; field 2: inputs and result flushed; field 3 and the launch MODE 0x3F0: all kept; bf16 kept all four under every field; EXEC = lanes 0–15: `16x16x4_f32` wrote 64 lanes, 0 equal to the full-EXEC result; `32x32x2_f32` wrote 32 lanes (0–15, 32–47), 512 of 512 elements equal to C + the k = 0 term; EXEC = lanes 32–63: `16x16x4_f32` 64 lanes written, 0 equal; `32x32x2_f32` 64 written, 1024 of 1024 equal to C + the k = 1 term; bf16 64 of 64 lanes equal to the full-EXEC result under both masks; control: two launches equal in 256 of 256 (`v_mfma_f32_16x16x4_f32`, `v_mfma_f32_32x32x2_f32`, `v_mfma_f32_16x16x32_bf16`, one wave) check: checks/hardware__gfx950__matrix_core__03_register_files_and_operand_fields/check_1.py
- E2 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, outputs compared bit for bit against a host reference, run again on a second GPU] A from a[4:7] with B in v[48:51] and C/D in a[0:3], and A in VGPRs with B from a[8:11] and C/D in VGPRs: 256 of 256 elements of the exact A·B+C each; the gfx950 assembler accepts A acc / B arch, A arch / B acc and C/D both acc, and rejects D acc with C arch and D arch with C acc (`v_mfma_f32_16x16x32_bf16`, one wave) check: checks/hardware__gfx950__matrix_core__03_register_files_and_operand_fields/check_1.py
- E3 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, outputs compared bit for bit against a host reference, run again on a second GPU] assembler: accepts A v[4:7], A v[2:5], C/D v[2:5] and a one-register A, B in v5, v7; rejects A v[5:8] and C/D v[1:4]; hardware: A in v[42:45], C/D in v[42:45] and one-register A v41, B v43: 256 of 256 elements exact each (`v_mfma_f32_16x16x32_bf16`, `v_mfma_f32_16x16x4_f32`, one wave) check: checks/hardware__gfx950__matrix_core__03_register_files_and_operand_fields/check_1.py
- E4 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, outputs compared bit for bit against a host reference, run again on a second GPU] assembler rejects `neg_lo` on A and C and `abs` on C of `v_mfma_f32_16x16x32_bf16` and `neg` on A of `v_mfma_f32_16x16x4_f32`, accepts `neg` on A and C of `v_mfma_f64_16x16x4_f64`; f64 with A, B or C negated: 256 of 256 elements equal to the negated reference each; bf16 with bit 63 set: 256 of 256 equal to the plain A·B+C, 2 of 256 to the C-negated reading, 3 of 256 to the BLGP 4 broadcast of B (`v_mfma_f32_16x16x32_bf16`, `v_mfma_f64_16x16x4_f64`, one wave) check: checks/hardware__gfx950__matrix_core__03_register_files_and_operand_fields/check_1.py
- E5 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, outputs compared bit for bit against a host reference, run again on a second GPU] scale probe (scale_a of lane group s on k block s) and pairing probe (one-hot A against an FP4 B laid out by the formula) on A: FP8 items at the §7.1.5.1 table's k 2048 of 2048 (at the formula's k 512 of 2048 at 16x16x128, 1024 at 32x32x64); FP6 and FP4 items at the formula's k 2048 of 2048, with each scale lane group multiplying its k block; 0 D rows unreadable (`v_mfma_scale_f32_16x16x128_f8f6f4`, `v_mfma_scale_f32_32x32x64_f8f6f4`, one wave) check: checks/hardware__gfx950__matrix_core__04_lane_layout_ch07_7_1_4/check_1.py
- E6 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, outputs compared bit for bit against a host reference, run again on a second GPU] hand-encoded `v_mfma_ld_scale_b32` + `v_mfma_f32_16x16x128_f8f6f4`, E4M3 A and B, 4 seeds, uniform E8M0 scales: scaled / plain per element 8 at 129 / 128, 0.001953125 at 120 / 125, 1 at 127 / 127 with ABID[0] = 1; 1 with ABID[0] = 0; a plain MFMA after a scaled one and one with ABID[0] = 1 but no prefix: ratio 1, max |difference| 0 over 3072 elements (one wave) check: checks/hardware__gfx950__matrix_core__06_scaled_mfma_ch07_7_2_7_2_1_7_1_5_rules/check_1.py
- E7 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, outputs compared bit for bit against a host reference, run again on a second GPU] a chain of 16 MFMAs per loop step on one accumulator (SrcC = vDst exactly) against the same chain with 64 waits: `4x4x4_f16` (2 passes) wrong in every output at 0 and 1 waits, in none at 2; `16x16x32_bf16` (4), `32x32x16_bf16` (8) and `32x32x4_2b_f16` (16) wrong in none at 0 waits (18 launches each, one wave) check: checks/hardware__gfx950__matrix_core__07_3_dependencies_and_wait_states/check_1.py
- E8 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] time of one accumulator chained back to back over 4 accumulators in turn: `4x4x4_f16` with its 2 waits 1.355 at 1 wave per SIMD (412.5 against 302.6 µs), 0.987 at 2 (tie); 0 waits: `16x16x32_bf16` 0.993 / 0.993, `32x32x4_2b_f16` 0.999 / 0.999 at 1 / 2 waves per SIMD (ties), `32x32x16_bf16` 0.972 at 1 (227.3 against 234.1 µs) and 0.986 at 2 (tie); control (4 accumulators twice) 1.000 (inline-asm MFMA loop, one workgroup) check: checks/hardware__gfx950__matrix_core__07_3_dependencies_and_wait_states/check_1.py
- E9 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, outputs compared bit for bit against a host reference, run again on a second GPU] a `v_mov` read of D after `s_nop` waits against a read after 64: `16x16x32_bf16` 89% of outputs differ at 0 waits, none at 4 and 8; `32x32x16_bf16` none at 0 and 12; `32x32x4_2b_f16` none at 0 and 20 (one wave) check: checks/hardware__gfx950__matrix_core__07_3_dependencies_and_wait_states/check_1.py
- E10 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, outputs compared bit for bit against a host reference, run again on a second GPU] fewest `s_nop` waits from which a `v_mov` read of D (D[0], or all of D in order) is right: bf16 `16x16x32` 7, bf16 `32x32x16` 5, fp8 `16x16x128` 11, fp8 `32x32x64` 7, F32-input `16x16x4` and `32x32x2` 0; stale dwords at 0 waits 256 / 448 of 1024 / 256 / 1024 of 1024 / 0 / 0; with 3 MFMAs queued ahead on other accumulators the minimum stayed 7 (bf16 `16x16x32`) and 11 (fp8 `16x16x128`); a K chain with src2 = D and 0 waits: 0 wrong dwords on all six atoms; `src2 = 0` inline: 0 of 256 dwords off the host A·B (bf16 `16x16x32`); control: repeat launch, 0 lanes differ (9 launches each, one wave) check: checks/hardware__gfx950__matrix_core__09_5_where_this_meets_the_gemm_cards/check_1.py
- E11 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, one-wave inline-asm probe, outputs compared bit for bit against a host reference, run again on a second GPU] EXEC set by `s_mov_b64` right before the MFMA, D pre-filled with a sentinel, masks lanes 0–31, 32–63, 0–15, lane 0 and none against full EXEC: bf16 `16x16x32` and `32x32x16`, fp8 `16x16x128` and `32x32x64`: 0 lanes unwritten, 0 differ under every mask; `16x16x4_f32`: unwritten 0 / 0 / 0 / 60 / 64, `32x32x2_f32`: 0 / 0 / 32 / 62 / 64, and all 64 lanes differ from full EXEC under every mask; control: repeat launch, 0 lanes differ (9 launches each, one wave) check: checks/hardware__gfx950__matrix_core__09_5_where_this_meets_the_gemm_cards/check_1.py
- E12 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] 3072 MFMAs per wave, one workgroup: `16x16x32` alone 22.60 µs, with 1 `v_exp_f32` per MFMA 22.84 µs (serial sum 30.88, 1.351x), with 2 `v_mul_f32` 22.83 µs (31.51, 1.379x), with 2 exps 32.99 µs (1.460x the MFMAs alone; serial 1.266x), with 4 exps 53.35 µs (2.361x; serial 1.188x), with 3072 exps in wave 4 of the same SIMD 22.88 µs (1.013x; serial 1.357x); `32x32x16` alone 42.61 µs, with 3 exps per MFMA 43.17 µs (1.013x; serial 72.58, 1.681x), with 6 exps 73.73 µs (1.730x; serial 1.425x), with exps in wave 4 42.88 µs (1.006x; serial 1.191x); controls (same arm twice) 1.000 (bf16 inline-asm loops) check: checks/hardware__gfx950__matrix_core__08_4_throughput/check_1.py
- E13 [2026-11, gfx950 (MI355X), hipcc (HIP 7.15; no FlyDSL kernel), N=3, graph timer with the cache flushed, paired rounds, run again on a second GPU] waves 0 and 4 (one SIMD) issuing the same 3072-MFMA stream: `16x16x32` 43.12 µs against a serial sum (2 × MFMA only − empty) of 40.93 µs, `32x32x16` 83.62 against 80.97 µs (bf16 inline-asm loops, one workgroup) check: checks/hardware__gfx950__matrix_core__08_4_throughput/check_1.py
