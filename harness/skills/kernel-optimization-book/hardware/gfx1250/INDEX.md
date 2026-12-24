---
title: CDNA5 (gfx1250, MI455X) ISA — the reference guide, the white paper's machine, and how to use them
kind: index
gens: [gfx1250]
---

# CDNA5 ISA

`cdna5/` holds AMD's `"CDNA5" Instruction Set Architecture: Reference Guide` (27-July-2026, 832 pages), the ISA of
gfx1250 (MI455X), converted from the PDF to Markdown and split by chapter (chapter 15, the instructions, by section).
The guide's Specification Agreement and notices are in `cdna5/00_front_matter.md`; figures are in `cdna5/images/`.
`architecture.md` distills AMD's CDNA 5 white paper (its PDF's metadata dated 22 July 2026): the chip's units,
storage, caches and peak rates.

Use the guide to settle what an instruction does, which encoding and operands it takes, what a counter or barrier
requires, and what the hardware limits are. Nothing in this folder was measured: the pages say what the guide and
the white paper say; *estimated* marks arithmetic on their numbers, *counted* what is read off their tables.

## Start here

| You want to… | Read |
|---|---|
| port a CDNA4 (gfx950) kernel: what changed | `architecture.md` §5, then the page each row names |
| the chip: WGPs, register files, LDS, L2, HBM, peak rates and ridge points | `architecture.md` |
| find an instruction, an encoding, an operand rule, a register limit or a data format | `lookup.md` |
| use WMMA in a GEMM: shapes, operand layout, block scale, dependencies | `matrix_core.md` |
| move data and synchronize: `S_WAIT_*` counters, async loads, the Tensor Data Mover, multicast, LDS, barriers, cache scope | `memory_and_sync.md` |
| read a chapter in full | the file map below, or `cdna5/01_contents.md` |

## File map

| File | PDF pages | Covers |
|---|---|---|
| `cdna5/00_front_matter.md` | 1–3 | title page, Specification Agreement, notices |
| `cdna5/01_contents.md` | 4–9 | table of contents, linked to the chapter files |
| `cdna5/02_preface.md` | 10–11 | scope, audience, organization |
| `cdna5/ch01_introduction.md` | 12–17 | terminology, instruction suffixes, hardware overview (WGP, caches, device memory) |
| `cdna5/ch02_shader_concepts.md` | 18–20 | wave32, work-groups, workgroup clusters, code padding |
| `cdna5/ch03_wave_state.md` | 21–40 | PC, EXEC, SGPRs, VGPRs (up to 1,024), LDS, scratch, MODE and status registers, counters, initial state |
| `cdna5/ch04_shader_instruction_set.md` | 41–48 | operand codes, literals, cache SCOPE and temporal hints, non-volatile accesses |
| `cdna5/ch05_program_flow_control.md` | 49–67 | program control, clauses, messages, branches, barriers (named, cluster), `S_WAIT_*`, `S_DELAY_ALU` |
| `cdna5/ch06_scalar_alu_operations.md` | 68–75 | SALU formats, operands and instruction groups |
| `cdna5/ch07_vector_alu_operations.md` | 76–116 | VALU encodings and operands, conversions (with scale), packed math, VOPD dual issue, DPP, WMMA |
| `cdna5/ch08_scalar_memory_operations.md` | 117–122 | SMEM, scalar prefetch |
| `cdna5/ch09_vector_memory_buffer_instructions.md` | 123–133 | buffer instructions and resources |
| `cdna5/ch10_global_scratch_and_flat_address_space_operations.md` | 134–156 | flat, global, scratch; prefetch, block loads, multicast, async loads, transposing loads, monitors, the Tensor Data Mover |
| `cdna5/ch11_local_data_share_operations.md` | 157–164 | LDS: access, atomics, barriers in LDS, permutes, transposing loads |
| `cdna5/ch12_float_memory_atomics.md`, `ch13_error_correction_codes_ecc.md` | 165–169 | float atomics' rounding, denormals and NaNs; ECC |
| `cdna5/ch14_microcode_formats.md` | 170–216 | the bit layout of every encoding |
| `cdna5/ch15_00_instructions.md` … `ch15_18_flat_scratch_and_global_instructions.md` | 217–832 | every instruction, one file an encoding: SOP2, SOPK, SOP1, SOPC, SOPP, SMEM, VOP2, VOP1, VOPC, VOP3P, VOP3PX2, VOPD, VOPD3, VOP3/VOP3SD, VDS, VBUFFER, VIMAGE, FLAT/scratch/global |

## Conventions in the text

- **Page numbers.** `p.N` in this folder's pages is the ISA guide's PDF page N, as a PDF viewer counts it; the
  guide's own footer prints N − 9 ("94 of 823" on PDF page 103). **WP p.N** is the white paper's page (its PDF and
  printed numbers agree). A reference `chNN §x.y p.A–B` spans the section's pages: from the page it starts on to
  the one the next section of its level starts on, or the page before when that section opens its page.
- `<!-- page N -->` marks the PDF page the following text comes from; a table or code block that crosses a page sits
  under its first page's marker. The PDF's dotted-leader contents (pages 4–9) are replaced by a table generated from
  the headings, in `cdna5/01_contents.md`.
- Bookmarked headings keep the PDF's levels; numbered headings below them (N.N.N.N.) are level 4 or 5. Grey code
  boxes are fenced blocks with the PDF's line breaks; code inside a table cell is `<pre><code>`. Bit-field layouts of
  the encodings are figures; the field tables beside them carry the same bits in text.
- A table cell that spans columns or rows has its text in the first cell it covers and leaves the others blank: in the
  matrix layouts of ch07 §7.12 p.103–116, a value under lane 0 holds for lanes 0–15 and one under lane 16 for lanes
  16–31. Where rows share one description (ch05 Table 25, ch10 p.153) they are one row, their names and values in order
  with `<br>` between. A PDF cell that lists codes with their meanings, as ch14's source operands do, has one row a
  code. A `|` in a cell is written `\|`.

## Related
`../../SKILL.md` (this skill's map) · `../gfx950/INDEX.md` (CDNA4) · `../gfx942/INDEX.md` (CDNA3) ·
`../../gemm/INDEX.md`
