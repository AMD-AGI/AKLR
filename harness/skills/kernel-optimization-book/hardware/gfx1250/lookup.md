---
title: CDNA5 ISA — finding an instruction, encoding, operand rule, register limit or data format for gfx1250
kind: method
ops: [any]
gens: [gfx1250]
flydsl: 0.3.2
basis: source-semantics
sources:
  - https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf (CDNA5 ISA reference guide, 27-July-2026)
---

# Finding and reading things in the CDNA5 ISA

> Paths in the text are relative to this folder (`hardware/gfx1250/`); the shell commands run from the skill folder.
> § and table numbers and quoted strings are the guide's own. Its chapters are numbered differently from the earlier
> CDNA guides': instructions are chapter 15, encodings chapter 14.

## Route here when
- A disassembly or a kernel shows an instruction and you need what it does, its opcode or its encoding.
- You need an operand code, the rule for VGPRs above 255, a MODE bit or a data format.
- Not here: WMMA → `matrix_core.md`; counters, barriers, async loads, the Tensor Data Mover, LDS →
  `memory_and_sync.md`; chip sizes, rates and per-WGP limits → `architecture.md`.

## 1. Finding an instruction

Every instruction is a heading `#### NAME` in a `cdna5/ch15_*.md` file, followed by `Opcode: N`, a description,
usually an `**Expression**` block of pseudocode and sometimes `**Notes**`. From an assembler mnemonic: drop an
encoding suffix (`_e32`, `_e64`, `_dpp`; no heading has one), upper-case, match the whole line.

```sh
n=$(echo v_add_f32_e64 | sed -E 's/_(e32|e64|dpp)$//' | tr a-z A-Z)
rg -n "^#### $n\$" hardware/gfx1250/cdna5/                       # or: grep -rn "^#### $n\$" hardware/gfx1250/cdna5/
awk -v h="#### $n" '/^#/{p=($0==h); if(p) print "== " FILENAME} p' hardware/gfx1250/cdna5/ch15_*.md   # full entries
awk -v h="#### $n" '/<!-- page/{pg=$3} $0==h{print FILENAME": PDF page "pg}' hardware/gfx1250/cdna5/ch15_*.md
rg -n '^#### V_WMMA_SCALE' hardware/gfx1250/cdna5/                 # a family
awk '/^#### /{n=$2} /^Opcode: 51$/{print n}' hardware/gfx1250/cdna5/ch15_11_vop3px2_instructions.md   # opcode -> name
```

| File | § | Encoding |
|---|---|---|
| `cdna5/ch15_01_sop2_instructions.md` … `ch15_05_sopp_instructions.md` | §15.1–15.5 p.218–303 | SOP2, SOPK, SOP1, SOPC, SOPP (`S_WAIT_*`, `S_BARRIER_*`, `S_DELAY_ALU`, `S_SET_VGPR_MSB`) |
| `cdna5/ch15_06_smem_instructions.md` | §15.6 p.304–314 | SMEM (`S_LOAD_*`, `S_PREFETCH_*`) |
| `cdna5/ch15_07_vop2_instructions.md` | §15.7 p.315–334 | VOP2 |
| `cdna5/ch15_08_vop1_instructions.md` | §15.8 p.335–376 | VOP1 (`V_TANH_*`, `V_PRNG_B32`, …) |
| `cdna5/ch15_09_vopc_instructions.md` | §15.9 p.377–434 | VOPC (`V_CMP*`, `V_CMPX*`) |
| `cdna5/ch15_10_vop3p_instructions.md` | §15.10 p.435–473 | VOP3P: `V_PK_*`, `V_DOT*`, `V_FMA_MIX*`, `V_WMMA_*`, `V_SWMMAC_*` |
| `cdna5/ch15_11_vop3px2_instructions.md` | §15.11 p.474–477 | VOP3PX2: the four block-scaled `V_WMMA_SCALE*` |
| `cdna5/ch15_12_vopd_instructions.md`, `ch15_13_vopd3_instructions.md` | §15.12–15.13 p.478–505 | VOPD, VOPD3 (`V_DUAL_*`, X list then Y list) |
| `cdna5/ch15_14_vop3_vop3sd_instructions.md` | §15.14 p.506–713 | VOP3, VOP3SD (`V_CVT_SCALE*`, `V_PERMLANE*`, `V_S_*` pseudo-scalar ops, …) |
| `cdna5/ch15_15_vds_instructions.md` | §15.15 p.714–759 | VDS (`DS_*`, `DS_LOAD_TR*`, `DS_ATOMIC_*BARRIER*`) |
| `cdna5/ch15_16_vbuffer_instructions.md` | §15.16 p.760–778 | VBUFFER (`BUFFER_*`) |
| `cdna5/ch15_17_vimage_instructions.md` | §15.17 p.779 | VIMAGE: `TENSOR_LOAD_TO_LDS`, `TENSOR_STORE_FROM_LDS` |
| `cdna5/ch15_18_flat_scratch_and_global_instructions.md` | §15.18.1–3 p.780–832 | VFLAT, VSCRATCH, VGLOBAL (`*_ASYNC_*_LDS_*`, `CLUSTER_LOAD_*`, `GLOBAL_LOAD_TR*`, `*_BLOCK`, `*_PREFETCH_B8`, `*_MONITOR_*`) |

A name can appear in several files: VOP1, VOP2 and VOPC operations are listed again in §15.14 with their VOP3 opcodes
(the VOP1 opcode + 0x180, VOP2 + 0x100, VOPC + 0; §15.8.1 p.375, §15.7.1 p.334, §15.9.1 p.434), and a `V_DUAL_*` name
can be in the X and the Y list and in both VOPD and VOPD3; take the entry in the file whose encoding you have.

## 2. Encodings (chapter 14)

| Format | Bits | § in `cdna5/ch14_microcode_formats.md` |
|---|---:|---|
| SOP2, SOPK, SOP1, SOPC, SOPP | 32 | §14.1 p.172–179 |
| SMEM | 64 | §14.2 p.180 |
| VOP2, VOP1, VOPC | 32 | §14.3.1–14.3.3 p.181–188 |
| VOP3, VOP3SD, VOP3P | 64 | §14.3.4–14.3.6 p.188–199 |
| VOP3PX2 (scale load + WMMA) | 128 | §14.3.7 p.199–201 |
| VOPD / VOPD3 (two VALU ops in one) | 64 / 96 | §14.3.8–14.3.9 p.201–205 |
| DPP16, DPP8 (extra dword) | 32 | §14.3.10–14.3.11 p.205–207 |
| VDS | 64 | §14.4 p.208–209 |
| VBUFFER, VIMAGE, VFLAT, VGLOBAL, VSCRATCH | 96 | §14.5–14.7 p.210–216 |

ch14 Table 71; literals and DPP words come on top. Each section has the bit layout (as a figure) and a field table.

## 3. Operands

**Source codes** (ch04 §4.1 p.41–48): the code table is on p.43 of `cdna5/ch04_shader_instruction_set.md`; 256–511 are
VGPRs 0–255. A 64-bit literal is only legal in VOP1, VOP2, VOPC, SOP1, SOP2 and SOPC (VALU: SRC0 only). BF16 operands
take a float constant's upper half through OPSEL.

**VGPRs 256–1023** (ch03 §3.3.2.3 p.26–27; ch15_05 `S_SET_VGPR_MSB`): an instruction field addresses VGPRs 0–255; the
two MSBs of each operand's 10-bit VGPR address come from MODE, set by `S_SET_VGPR_MSB` (SIMM16[1:0] SRC0, [3:2] SRC1,
[5:4] SRC2, [7:6] DST) or `S_SETREG_B32 MODE`, for every following instruction until changed. Which field each MSB pair
applies to depends on the encoding (ch03 table: in VDS, SRC0 is ADDR and SRC1/SRC2 are DATA0/DATA1; in VGLOBAL, SRC0 is
ADDR and SRC1 is VSRC). Exceptions: FMAAK uses the SRC0 and SRC1 MSBs, FMAMK SRC0 and SRC2; accumulating ops
(`V_FMAC_*`) use the DST MSBs for SRC2; `V_WMMA_LD_SCALE` and the WMMA scale operands ignore them (p.27, p.115). An
`S_SETREG` of MODE followed immediately by `S_SET_VGPR_MSB` needs an instruction between them (ch05 §5.7.2 p.65). A
range may cross the 255/256 boundary. With 16-bit VGPR addressing the MSBs reach only `v0..v127.[lh]` and
`v256..v383.[lh]`; for `V_LSHLREV` and `V_SUBREV` the SRC0 and SRC1 MSBs follow the operands' order in the instruction,
before the reversing; VIMAGE's VADDR3–4 (VIMAGE is also the Tensor DMA's encoding) are VGPRs 0–255 only (ch03 §3.3.2.3
p.26–27).

**Alignment** (ch03 §3.3.1.2 p.24, §3.3.2.1 p.25): 64-bit VGPR operands are even-aligned, in VALU and memory
instructions; 64-bit SGPR data even, more than 64 bits quad-aligned. VOPD's banks and ports, which "hardware does not
function correctly" without: ch07 §7.8 p.95–97.

**Out of range** (ch03 §3.3.2.2 p.25–26): a destination out of range makes the instruction a NOP (VMEM issues it with
EXEC = 0 to keep the counters right); a source reads VGPR0 (VOPD: VGPR address % 4).

## 4. Kernel state and limits (chapter 3)

Wave size, VGPRs, SGPRs, work-groups and clusters: `architecture.md` §1–2; LDS: `memory_and_sync.md` §3.

| Item | Limit | § |
|---|---|---|
| Scratch | 0 to 16M − 64 DWORDs a wave, 64-DWORD granularity | §3.3.5 p.29 |
| Code padding | 256 bytes past the end (`S_CODE_END`) | ch02 §2.4 p.20 |

MODE (§3.4.3 p.31–32): FP_ROUND [3:0], FP_DENORM [7:4], the four VGPR-MSB pairs [19:12], FP16_OVFL [23] (overflow clamps
to ±max; WMMA saturates with it), SCALAR_PREFETCH_EN [24]. Hardware IDs (§3.4.9 p.33–35): HW_ID1 (wave, SIMD, WGP),
HW_ID2 (work-group in the WGP, VMID), IB_STS2 (cluster ID, work-group in cluster); HW_ID1 and HW_ID2 are "read only.
debug only - not predictable values" (p.29). Launch state (§3.5 p.38–40): VGPR0 = {Z, Y, X} work-item position, 10 bits
each; user SGPRs, then the work-group size in waves and ordered-append data; TTMP6 carries the work-group's place in
its cluster and the cluster's size, TTMP7 the work-group's Y and Z in the grid, TTMP9 its X (with clusters, the
cluster's place in the grid); TTMP8 the wave's ID in the work-group and the dispatch index. TTMP6 is not set without
clusters, TTMP7 not for a 1D grid (p.39).

## 5. Data formats and conversions

Formats (ch01 Table 3, p.13; sign, exponent and mantissa bits): F32 and F64 IEEE; F16 E5M10; BF16 E8M7; FP8 E4M3; BF8
E5M2; FP6 E2M3; BF6 E3M2; FP4 E2M1. Scales E8M0, E5M3 and E4M3, with their biases: `matrix_core.md` §3.

Conversions (ch07 §7.6 p.88–91): single, packed (`PK`) and stochastic-rounding (`SR`, a random VGPR added then
truncated; `V_PRNG_B32` makes the numbers) forms; `V_CVT_SCALE_*` (4/6/8-bit to 16/32-bit with an E8M0 scale a block of
16 or 32, chosen by an OPSEL bit; below) and `V_CVT_SCALEF32_*` (to 4/6/8-bit with an F32 scale); with CLAMP = 1,
`V_CVT_PK_FP8_F32`, `V_CVT_SR_FP8_F32` and `V_CVT_F32_FP8` read and write E5M3. FP16_OVFL decides what an F32 → FP8/BF8
overflow gives (±max or NaN for FP8, ±max or ±Inf for BF8; ch07 §7.6.2 p.89–90). Rounding, denormals and NaNs of memory
atomics: ch12.

The guide's text and tables disagree here. The `V_CVT_SCALE_*` text says the E8M0 scale "is shared by each group of 16
values" (p.90), while its Tables 36 and 37 (p.90–91) list Block32 (opsel[2] or opsel[3] = 0) and Block16 (= 1).
FP16_OVFL "applies when the destination is FP16 or BF16" (p.88) and "is applied to data conversions from F32 to FP8/BF8
formats" (p.90); this section follows p.90 and its table. More in `matrix_core.md` §7 and `memory_and_sync.md` §7.

## Related
`INDEX.md` · `matrix_core.md` · `memory_and_sync.md` · `architecture.md` (§5: what changed from the previous generation)
