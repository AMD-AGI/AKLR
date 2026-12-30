---
title: CDNA5 ISA — WMMA, the matrix instructions of a GEMM main loop on gfx1250
kind: topic
ops: [gemm, moe, attention]
dtypes: [bf16, fp16, fp32, fp8, mxfp8, mxfp6, mxfp4, int8]
regimes: [any]
gens: [gfx1250]
flydsl: 0.3.2
basis: source-semantics
sources:
  - https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf (CDNA5 ISA reference guide, 27-July-2026)
---

# Matrix instructions (WMMA) in the CDNA5 ISA

> What AMD's CDNA5 ISA guide says about its matrix instructions, for someone writing or porting a GEMM main loop to
> gfx1250. Short names: **ch07** = `cdna5/ch07_vector_alu_operations.md` (§7.12 p.103–116 is the WMMA section),
> **vop3p** = `cdna5/ch15_10_vop3p_instructions.md`, **vop3px2** = `cdna5/ch15_11_vop3px2_instructions.md`, **ch14** =
> `cdna5/ch14_microcode_formats.md`, **ch05** = `cdna5/ch05_program_flow_control.md`. Instruction lookup in general is
> `lookup.md`; loads, waits and barriers are `memory_and_sync.md`; rates are `architecture.md` §4.

## Route here when
- You are choosing a WMMA shape and type for a tile and need its operand sizes and register counts.
- You are building A, B, C fragments or reading D and need the lane-to-element map.
- You are porting an MFMA main loop: there is no MFMA and no AGPR on CDNA5 (`architecture.md` §5).
- You are writing inline assembly around WMMAs and must count the independent instructions between them yourself.
- You are using block-scaled FP8/FP6/FP4 (MX) WMMAs and need the scale layout and the 4-dword encoding.

## 1. The instructions

There is one family, WMMA (dense) and SWMMAC (A 4:2 structured-sparse), all VOP3P, plus four block-scaled WMMAs in the
4-dword VOP3PX2 encoding (ch07 §7.12 p.103–116, Table 43 on p.104–105; the encodings on p.106). Two unscaled WMMAs on
the 4- to 8-bit float types, in VOP3P, are in chapter 15 and the VOP3P opcode table but not in Table 43:
`V_WMMA_F32_16X16X128_F8F6F4` (opcode 51, p.449–450) and `V_WMMA_F32_32X16X128_F4` (opcode 136, p.473; ch14 p.199). The
guide has no `V_MFMA_*` and no accumulation registers (AGPRs): A, B, C and D are VGPRs. From the skill folder, `rg -n
'^#### V_S?WMMA' hardware/gfx1250/cdna5/` lists all 43.

| Inputs (A × B) | Dense shapes M×N×K | Output (C and D) | Sparse (SWMMAC) |
|---|---|---|---|
| F32 | 16×16×4 | F32 | — |
| F16 | 16×16×32 | F32 or F16 | 16×16×64, F32 or F16 |
| BF16 | 16×16×32 | F32, BF16, or BF16 with an F32 C (`BF16F32`) | 16×16×64, same outputs |
| FP8, BF8 (any mix of the two) | 16×16×64 and 16×16×128 | F32 or F16 | 16×16×128, F32 or F16 |
| IU8 (signed or unsigned, set by NEG) | 16×16×64 | I32 | 16×16×128, I32 |
| FP8/BF8/FP6/BF6/FP4 mixed, unscaled | `V_WMMA_F32_16X16X128_F8F6F4`: A's type by OPSEL[2:0], B's by OPSEL_HI[2:0] (§3's codes 0–4) | F32 | none |
| FP4, unscaled | `V_WMMA_F32_32X16X128_F4` (M = 32) | F32 | none |
| FP8/BF8/FP6/BF6/FP4 mixed, block-scaled | `V_WMMA_SCALE_F32_16X16X128_F8F6F4`, `…SCALE16…` | F32 | none |
| FP4, block-scaled | `V_WMMA_SCALE_F32_32X16X128_F4`, `…SCALE16…` (M = 32) | F32 | none |

`SCALE` shares one scale among 32 K-values, `SCALE16` among 16 (ch07 §7.12.6.2 p.114–116 table). Sparse shapes give A's
size after expansion. Restrictions common to all (ch07 §7.12 p.103–116, "WMMA Instruction Capabilities and
Restrictions"): wave32 only; EXEC "must be set to all 1's"; float results round to nearest even, integers do not round;
MODE's denorm setting is ignored and denormals are kept; any NaN input gives NaN and 0 × Inf gives NaN; no exceptions;
no DPP. A WMMA is not skipped when EXEC is 0 (ch03 §3.2.2.1 p.23).

## 2. Operands and register layout

SRC0 is A, SRC1 is B, SRC2 is C for WMMA and the sparse index VGPR for SWMMAC, VDST is D; an SWMMAC reads its C from
VDST and accumulates into it (ch07 §7.12.2 p.108–110 Table 44). SRC0, SRC1 and VDST must be even VGPRs; a WMMA's SRC2 is
an even VGPR or the inline constant zero (ch07 §7.12 p.103–116, VOP3P fields, PDF p.105).

The layouts (ch07 §7.12.2 p.108–110). Row M (0–15) of A lies along the VGPRs of lanes M and 16 + M, which split its K
values (a 32-row A is two of these, M = 16..31 in the second set of VGPRs, p.110); a row of B, C or D lies across the
lanes of one VGPR. A dense WMMA's B uses A's tables with N in place of M (p.108). An SWMMAC's B has its own layout
(p.111), not A's: 16-bit B (64×16): VGPR v (0–7) holds K = 2v, 2v + 1 in lanes 0–15 and K = 16 + 2v, 17 + 2v in lanes
16–31, VGPRs 8–15 the same with K + 32; 8-bit B (128×16): VGPR v (0–3) holds K = 4v..4v + 3 in lanes 0–15 and K = 16 +
4v.. in lanes 16–31, VGPRs 4–7 with K + 32, VGPRs 8–15 with K + 64 (§7).

| Operand | Lanes 0–15 | Lanes 16–31 | VGPRs |
|---|---|---|---|
| C/D 32-bit 16×16 | VGPR v holds row M = v, lane = N | row M = 8 + v | 8 (32×16: 16, M = 16..31 in VGPRs 8–15) |
| C/D 16-bit 16×16 | VGPR v holds rows 2v ([15:0]) and 2v + 1 ([31:16]) | rows 8 + 2v, 9 + 2v | 4 |
| A 32-bit 16×4 | lane = M; VGPR 0: K = 0, VGPR 1: K = 1 | K = 2, K = 3 | 2 |
| A 16-bit 16×32 | VGPR v (0–3): K = 2v, 2v + 1; VGPRs 4–7: K + 16 | VGPR v: K = 8 + 2v, 9 + 2v; VGPRs 4–7: K + 16 | 8 |
| A 8-bit 16×64 | VGPR 0: K = 0..3, 1: 4..7, 2: 16..19, 3: 20..23; VGPRs 4–7: K + 32 | VGPR 0: K = 8..11, 1: 12..15, 2: 24..27, 3: 28..31; VGPRs 4–7: K + 32 | 8 (16×128: two of these, 16) |
| A 4-bit 16×128 | VGPR v (0–3): K = 8v..8v + 7; VGPRs 4–7: K + 64 | VGPR v: K = 32 + 8v..; VGPRs 4–7: K + 64 | 8 (32×128: two, 16) |

The block-scaled WMMAs have their own layouts (ch07 §7.12.6.1 p.113–114; PDF p.114), with 16 or 32 K-values per lane
half:

| A of a block-scaled WMMA | Lanes 0–15 | Lanes 16–31 | VGPRs |
|---|---|---|---|
| 8-bit 16×128 | V0–V3: K = 0..15, 4 a VGPR; V4–V7: K = 32..47; V8–V11: 64..79; V12–V15: 96..111 | K + 16 of the same VGPR on the left | 16 |
| 6-bit 16×128 | V0–V5 together: K = 0..31; V6–V11: K = 64..95 | K = 32..63; K = 96..127 | 12 |
| 4-bit 16×128 | V0–V3: K = 0..31; V4–V7: K = 64..95 | K = 32..63; K = 96..127 | 8 |

**The 8-bit layouts differ.** In VGPR 0, lanes 16–31 hold K = 8..11 for a dense FP8 WMMA and K = 16..19 for a
block-scaled one: an FP8 fragment loaded for `V_WMMA_F32_16X16X128_FP8_FP8` is not a valid A for
`V_WMMA_SCALE_F32_16X16X128_F8F6F4` without moving bytes. The 4-bit layouts match.

Register counts, *counted* from the layouts (A + B + C, in VGPRs):

| Instruction | A | B | C/D | Extra |
|---|---:|---:|---:|---|
| `V_WMMA_F32_16X16X4_F32` | 2 | 2 | 8 | — |
| `V_WMMA_F32_16X16X32_{F16,BF16}` | 8 | 8 | 8 (F16/BF16 D: 4) | — |
| `V_WMMA_F32_16X16X64_{FP8,BF8}_*`, `…_I32_16X16X64_IU8` | 8 | 8 | 8 | — |
| `V_WMMA_F32_16X16X128_{FP8,BF8}_*` | 16 | 16 | 8 | — |
| `V_WMMA_SCALE[16]_F32_16X16X128_F8F6F4` | 16 / 12 / 8 (FP8 / FP6 / FP4) | same | 8 | scales: half of 1 VGPR (32 a scale) or of 2 (16 a scale), for A and for B |
| `V_WMMA_SCALE[16]_F32_32X16X128_F4` | 16 | 8 | 16 | scales: 1 VGPR (32 a scale) or 2 (16) for A, as above for B |
| `V_SWMMAC_F32_16X16X64_{F16,BF16}` | 8 (16×32 packed) | 16 | 8 | 1 index VGPR |
| `V_SWMMAC_F32_16X16X128_{FP8,BF8}_*` | 8 (16×64 packed) | 16 | 8 | 1 index VGPR |

**Sparse A** (ch07 §7.12.3–§7.12.5 p.110–111): 2 of every 4 K-values are zero; the index VGPR holds two 2-bit indices
for each group of 4 (Idx0 < Idx1). For 16-bit A, lane L (0–15) holds the indices of packed K = 0..15 of row L and lane
16 + L those of K = 16..31 (p.111, and its pseudocode's `lane = col[5]*16 + row`); p.110's other wording, that the index
VGPR is laid out like A's columns, would put K = 0..7 and 16..23 in lane L instead (§7). For 8-bit A, index bits [1:0]
apply to V0[7:0], [3:2] to V0[15:8], up to [31:30] for V3[31:24] (p.111): V0–V3 of the 8 VGPRs packed A takes (§7). B
must be K × 16 dense, "loaded in column-major order"; ch07 §7.12.4 p.110–111 gives the expansion as pseudocode.

## 3. Block-scaled WMMA (VOP3PX2)

One 4-dword instruction: bits [63:0] are the scale load ("LD_SCALE"), bits [127:64] the WMMA (ch14 §14.3.7 p.199–201
Tables 97–98). For `S_DELAY_ALU` the pair is one instruction (ch05 §5.8 p.66–67).

- **Data types** (ch07 §7.12.6 p.112–116): A by OPSEL[2:0], B by OPSEL_HI[2:0]: 0 FP8 E4M3, 1 BF8 E5M2, 2 FP6 E2M3,
  3 BF6 E3M2, 4 FP4 E2M1.
- **Scale types**: A's by the scale dword's NEG[1:0] (SCL_NEG [62:61]), B's by NEG_HI[1:0] (SCL_NEG_HI [9:8]): 0 E8M0, 1
  E5M3, 2 E4M3 (ch07 §7.12.6 p.112–116; ch14 Table 97). E8M0 scales any of FP8/FP6/FP4 against any of them scaled by
  E8M0; E5M3 or E4M3 scales only an FP4 operand, and the other operand is then either FP8/FP6 scaled by E8M0 or FP4 with
  the same scale type (the legal-combinations table, PDF p.113). Exponent bias: E4M3 7, E5M3 15, E8M0 127.
- **Scale registers** (ch07 §7.12.6.2 p.114–116): SCL_SRC0 (A's scales) and SCL_SRC1 (B's) are a VGPR, an SGPR (bits
  [7:0], one scale for the whole operand) or inline zero (read as 0x7F, scale 1.0). For a 16×128 operand with 32 values
  a scale, lanes 0–15 or 16–31 of one VGPR (SCL_OPSEL[0] / SCL_OPSEL_HI[0]) hold row M's 4 scales in bytes [7:0] (K =
  0..31) to [31:24] (K = 96..127); with 16 values a scale, 2 even-aligned VGPRs, lanes 0–7 and 8–15 holding rows 0–7 and
  8–15. The scale fields ignore the VGPR-MSB bits (always VGPRs 0–255), as does `V_WMMA_LD_SCALE` (ch03 §3.3.2.3
  p.26–27).
- **Reuse**: the scale part's OPSEL[2] / OPSEL_HI[2] (SCL_OPSEL[13], SCL_OPSEL_HI[14]) hint that A / B is used again
  by the next instruction (ch07 §7.12.6.2 p.114–116; ch14 Table 97).
- **Clauses** (ch07 §7.12.6 p.112–116): a clause holding VOP3PX2 instructions is at least 3 instructions long (a VOP3PX2
  counts as 2), does not end with one, and must not start with EXEC = 0 or have EXEC turn 0 while it runs.
- **Converting** to and from the MX formats and E5M3 scales: `lookup.md` §5.

## 4. Modifiers and reuse (VOP3P fields, PDF p.105–106)

| Field | Bit 2 | Bit 1 | Bit 0 |
|---|---|---|---|
| NEG, IU8 | 0 | B signed | A signed |
| NEG, float types | negate C | 0 | 0 |
| NEG_HI, float types | absolute value of C | 0 | 0 |
| OPSEL, SWMMAC and dense WMMA but F8F6F4 / F4 | reuse A | 0 | 0 |
| OPSEL_HI, SWMMAC and dense WMMA but F8F6F4 / F4 | reuse B | 0 | 0 |

For the unscaled `V_WMMA_F32_16X16X128_F8F6F4` and `V_WMMA_F32_32X16X128_F4`, OPSEL[2:0] and OPSEL_HI[2:0] are A's and
B's data types and there is no reuse bit (PDF p.106); `V_WMMA_F32_32X16X128_F4`'s own entry says both must be zero
(p.473; §7). A and B cannot be negated (for FP8/BF8, NEG and NEG_HI "must be set to zero for the A- and B-matrices"). A
reuse hint "should only be set to 1 if the current instruction is the same as the previous instruction, otherwise
results are undefined" (ch07 §7.12 p.103–116). CM (clamp) must be 0 for a float result and clamps an integer one to
[INT_MIN, INT_MAX]. For a WMMA or SWMMAC on 16-bit or smaller data, MODE.FP16_OVFL = 1 makes a result that overflows
±max instead of ±infinity, and IU8 saturates (ch07 §7.12 p.103–116; ch03 §3.4.3 p.31–32).

## 5. Dependencies and scheduling

The hardware does not check these ("Hardware does not detect data dependencies between co-executing multicycle
instructions from the same wave", ch05 §5.7.2 p.65). In the table (ch07 §7.12.1 p.107–108) "V_NOP" means a `V_NOP` or an
independent VALU instruction; the guide does not define its "Coexec Slots" ("5 V_NOP instruction is needed / 1 NOP + 4
Coexec Slots. If co-exec is disabled: 1 V_NOP required", p.107).

| First instruction | Next XDL WMMA/SWMMAC reads its D as A, B or index | Next VALU reads its D, writes its D, or writes its A/B/index |
|---|---|---|
| Dense F16, BF16 | 5 (1 NOP + 4 co-exec) | 4 |
| Dense FP8/BF8 16×16×64; F8F6F4 with both A and B FP4 | 2 (1 + 1) | 1 |
| Dense FP8/BF8 16×16×128; F8F6F4 otherwise; F4 32×16×128 | 4 (1 + 3) | 3 |
| Dense IU8 | 9 (1 + 8) | 8 |
| Sparse F16, BF16, FP8/BF8 | 3 (1 + 2) | 2 |
| Sparse IU8 | 5 (1 + 4) | 4 |
| Any, with co-exec disabled | 1 | 0 |

The table has no row for a WMMA whose C is the previous WMMA's D (an accumulator chain), and none for
`V_WMMA_F32_16X16X4_F32`, which the `S_DELAY_ALU` tracking rule below (16-bit data and smaller) does not name either.

- **Tracking**: "XDL WMMA ops (16-bit data and smaller) are tracked as if they were TRANS ops" by `S_DELAY_ALU`, so a
  wave can wait for a WMMA with DEP codes 5–7 ("transcendental VALU 1–3 back") without waiting for the VALU work
  issued since (ch05 §5.8 p.66–67 Table 26).
- **Issue stall**: after a multi-cycle WMMA the wave may not issue until it has executed ("after issuing a 16-cycle
  WMMA, it does not allow that wave to issue other instructions until 16 cycles have passed"), so other waves can
  co-execute VALU work. SCHED_MODE bit[2] `DISABLE_XDL_ARB_STALL` lets a wave issue WMMAs back to back, "likely
  beneficial primarily when a single wave is running on a SIMD" (ch05 §5.7.2.1 p.65).
- **TRANS ops** (SIN, COS, SQRT, RCP, RSQ, TANH, EXP, LOG) need one independent VALU instruction or `V_NOP` before their
  result is read or their sources are overwritten (ch05 §5.7.2 p.65, §5.8 p.66–67).

## 6. Feeding the operands

- **Transposing loads** (ch10 §10.9 p.146–147, ch11 §11.2.4 p.163–164; wave32 only): `GLOBAL_LOAD_TR16_B128` (16×16 of
  16-bit, 4 VGPRs), `GLOBAL_LOAD_TR8_B64` (16×16 of 8-bit, 2 VGPRs), `GLOBAL_LOAD_TR6_B96` (16×32 of 6-bit, 3 VGPRs),
  `GLOBAL_LOAD_TR4_B64` (16×32 of 4-bit, 2 VGPRs), and `DS_LOAD_TR16_B128`, `DS_LOAD_TR8_B64`, `DS_LOAD_TR6_B96`,
  `DS_LOAD_TR4_B64` from LDS. Use them when the matrix's memory order is the opposite of the VGPR layout §2 needs; same
  order: a plain `GLOBAL_LOAD_B128` (16-bit) or `_B64` (8-bit), the guide's table names no others (ch10 p.147). The
  global ones need EXEC all ones (EXEC = 0 makes them a NOP); the LDS ones ignore EXEC.
- **Sparse A** loads as the 16×16 loads above do, with or without transpose; for the 16-bit A of §7.12.3 "two load
  instructions are used and they load into the next consecutive group of VGPRs" (ch07 §7.12.3 p.110). The guide gives
  no loads for 8-bit sparse A, whose 8 VGPRs (p.111) are four `_TR8_B64` loads' worth (*counted*).
- **VGPRs above 255**: A, B, C and D may live there through `S_SET_VGPR_MSB` (ch03 §3.3.2.3 p.26–27, `lookup.md` §3);
  the scale operands of §3 may not.
- **Into LDS first**: async loads, the Tensor Data Mover and multicast cluster loads → `memory_and_sync.md` §2–3.

## 7. Gaps and inconsistencies in the guide

- **No cycle counts** for any WMMA; `architecture.md` §4 estimates them from the peak rates and says where the guide
  points instead.
- **IU8 width**: "IU8" means "either signed or unsigned (4 or 8 bits)" (ch07 §7.12 p.103–116), yet Table 43 lists only
  8-bit integer shapes.
- **An SWMMAC's B layout**: §7.12.2 p.108–110 says the A tables describe B with N for M (p.108), but §7.12.4–§7.12.5
  p.110–111 give an SWMMAC's 16-bit and 8-bit B layouts that differ from A's (p.111: 16-bit lanes 16–31 hold K = 16, 17
  where A's table has 8, 9; 8-bit K = 16..19 where A's has 8..11). §2 follows p.111 for SWMMAC. Not checked on hardware.
- **Sparse index lanes**: p.111 (text and pseudocode) puts packed K = 0..15 of row L in index lane L; p.110 says the
  index lanes follow A's columns, under which lane L would hold K = 0..7 and 16..23 (A's 16-bit table, p.109). §2
  follows p.111. Not checked on hardware.
- **8-bit sparse index**: the indices cover V0–V3 (p.111), the packed A "is stored in 8 VGPRs" (p.111); what indexes
  V4–V7 is not stated.
- **Table 43 omits** the unscaled `V_WMMA_F32_16X16X128_F8F6F4` and `V_WMMA_F32_32X16X128_F4` (PDF p.104–105), which
  ch14's VOP3P opcode table (p.199) and chapter 15 (p.449–450, p.473) list. Of their layouts, the dense 4-bit 16×128
  table of §7.12.2 (p.110) serves them and matches the block-scaled 4-bit one; 6-bit has only the block-scaled table;
  8-bit has a dense table and a block-scaled one that differ, and which the unscaled `…F8F6F4` uses is not said.
- **OPSEL of the unscaled F4 WMMA**: p.106 makes OPSEL[2:0] / OPSEL_HI[2:0] the data types of "F8F6F4 / F4"; the
  `V_WMMA_F32_32X16X128_F4` entry says "OPSEL[2:0] and OPSEL_HI[2:0] must be zero" (p.473). FP4's type code is 4, so
  the two cannot both hold.
- **VOP3PX2 encodings**: ch14 §14.3.7 p.199–201 gives SCLOP and OP (0x33 = 51) only for the two 16X16X128_F8F6F4
  scaled WMMAs and calls the format "used only for" them; ch07 (p.106) and §15.11 p.474–477 put the two
  `…32X16X128_F4` scaled WMMAs in VOP3PX2 too, with opcode 136 (§15.11), and no part of the guide gives their SCLOP.
- **F32 WMMA**: neither the dependency table (p.107–108) nor `S_DELAY_ALU`'s tracking rule (p.67) covers
  `V_WMMA_F32_16X16X4_F32`.

## Related
`INDEX.md` · `lookup.md` · `memory_and_sync.md` · `architecture.md` · `../../gemm/mainloop.md`
