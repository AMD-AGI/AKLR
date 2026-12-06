# Stops: Message, Meaning, Owner

Sources at `886c9fd`: `A/` is `crates/frontend/volta_amd_analysis/src/`, `amd.rs` is
`crates/volta_pipeline/src/frontend/amd.rs`, `cli/` is `crates/volta_cli/src/`. The message texts are in
`A/error.rs:134-330`. `_volta.py` reports any `error:` line as `unsupported: <text>` and an abort as
`aborted: instruction N: <text>`.

## AKLR's own details

| Detail | Meaning |
|---|---|
| `launch: ...` | The extractor recorded the launch and could not turn it into a launch file (`_extractor.py:62-70`); the text is AKLR's own. |
| `extract: ...` | The workload's call, compile or extractor process failed; Volta facts do not apply. |
| `requires: ...` | The kernel's toolchain requirement is unmet in this environment. |
| `crashed: volta exited N`, `timeout: ...` | Volta ended without a conclusion or an `error:` line, or hit `_volta.py`'s memory tiers or CPU limit. |

## Volta refuses (`error:`, exit 1, no conclusion)

Volta checks in this order and a path shows only the first failure: the launch file's format, the ISA's
text, the launch against the AMD front end (`unsupported launch`), lowering, the launch against the
kernel descriptor (`invalid launch`) (`cli/commands/kernel.rs:137-209`, `amd.rs:33-47`,
`A/analysis.rs:84-86`). A path refused for its launch therefore has an ISA that parses and has not been
lowered yet.

| Text after `unsupported:` | Meaning | Owner |
|---|---|---|
| `<launch.json>: ...` | The JSON breaks the format: an unknown key, a zero-length array, a base that is not a multiple of the element width, overlapping arrays, `contents` on an `out` array. | AKLR launch |
| `unsupported launch: AMD array ... has N-byte elements` | An element width other than 4 or 2 (`amd.rs:162-170`). | AKLR launch |
| `unsupported launch: ...` (other) | `inout` or `index`, `sym`, `struct`, `globals`, an `int` outside i32, a `float` that is not an f32 (`amd.rs:98-214`). | AKLR launch |
| `invalid launch: ...` | The evaluator's check of the launch against the kernel descriptor: workgroup size, grid, LDS size, `contents` length, an array over the argument buffer, an unsupported or missing `.amdhsa_` setting (`A/eval/launch.rs:110-276`, `A/eval/global.rs:121-146`). | AKLR launch, except a descriptor setting Volta does not provide |
| `AMD assembly parse error: unsupported operand "..."` | An operand form the parser does not know (`A/frontend/parse.rs:35-178`, `:256-264`). | Volta |
| `AMD assembly parse error:` (other) | Missing target, kernel label or descriptor, or a directive inside the body (`parse.rs:266-383`). | AKLR's ISA text if the disassembly dropped it, else Volta |
| `lowering failed: instruction N (<op>): unsupported instruction` | An opcode outside the match (`A/lower/mod.rs:179-1218`). | Volta |
| `lowering failed: instruction N (<op>): <reason>` | A known opcode in an operand form it does not take. | Volta |

## Volta aborts (`aborted:`)

| Text | Meaning | Decide the owner by |
|---|---|---|
| `4-byte read at A is not an element of an input array` | No `in` array, written `out` word or argument word holds the whole word at A (`A/eval/global.rs:167-190`). | A outside every array and its gap in `launch.json` (0, or a device address): a pointer that never became an array, AKLR. A inside an array declared `out` (usually its base, the kernel's first read of it): AKLR's `kind`, unless the kernel also writes that array. A in the gap past an array's end: the kernel's overrun, which VR6 rejects. A inside an array whose last word straddles its end: VR6 rejects it only as a write into a 2-byte `out` array, where only a dword store can fail; anywhere else it is unchecked. |
| `4-byte write at A is not an element of an output array` | No `out` array holds the word (`store_dword`, `global.rs:239-254`), or, for a 16-bit store, no bf16 `out` array holds the half (`store_bf16`, `global.rs:216-224`): the message says 4-byte either way. | The same reading of A; inside an array declared `in`, AKLR's `kind` unless the kernel also reads it first. |
| `integer operand in lane L must be a concrete 32-bit word`, `scalar register sN must contain a concrete 32-bit word`, `address register ... must contain a concrete 32-bit word` | An integer, bitwise or address operand is symbolic. | The load that produced it: an integer array without `contents` is AKLR; float data the kernel handles as bits (rounding or packing by shifts and masks, sign tricks) is Volta. |
| `VCC bit ... must be concrete`, `EXEC would hold a symbolic comparison`, `... runs while EXEC holds a symbolic comparison` (master) | Control flow or active lanes depend on symbolic data. | As above; a branch on real data is Volta. |
| `uninitialized scalar register sN` | A read of an SGPR nothing wrote. | sN below `.amdhsa_user_sgpr_count`: a launch input Volta leaves unwritten (`A/eval/launch.rs:174-202`), Volta. Otherwise the kernel reads a register it never wrote on this path, which hardware tolerates when the value is discarded: read the instruction. |
| `scalar read at A is outside the kernel argument buffer` | A scalar load past the `params` bytes (`A/eval/scalar.rs:24-37`). | AKLR launch: the segment is short. |
| `f32 output at A must not be a NaN or wider than 32 bits`, `the word stored to the bf16 output ... is not two bf16 values` | A stored word that is not a float of the output's element (`global.rs:257-279`). | Volta for an integer output; AKLR when the array's width is declared wrong. |
| `vN in lane L holds two bf16 halves, which this instruction does not read`, `lane L reads bf16 halves from a symbolic word` | A 2-byte array's data met a word instruction, or a word array's data met a bf16 one. | AKLR when the array's width is declared wrong (an `f16` or 16-bit integer array is read as bf16), else Volta. |
| `... has a pending load` | A register read before the `s_waitcnt` that completes it. | The kernel: VR3 rejects. |
| `LDS access at A is misaligned or outside the N-byte allocation` | N is the fixed group segment plus `dynamic_shared_bytes`. | The kernel (VR4), after checking the launch's dynamic LDS size. |
| `LDS read at A of a word no wave has written` | | VR5 lists it, never rejects. |
| `LDS race at A: wave W lanes ... both write it` | Two lanes of one instruction store one LDS word with values Volta cannot show equal (`A/eval/lds.rs:37`). | Volta (ptx_verifier#41); VR1 marks it `aborted, exempted by duplicate_ds_write` (unchecked) for every language, unless a listed conflict is not exempted (`rejected`) or Volta omits more (`undecided`). |
| `unsupported buffer resource: swizzling enabled` or `ADD_TID_ENABLE set` | `A/eval/buffer.rs:31-56`. | Volta |
| `lane L converts to fp8 an f32 that is symbolic or needs rounding` | Only exact fp8 conversions are modelled. | Volta |

## After the run (rules)

`uninitialized-read` and `unknown` are `_rules.py`'s own classes; `exempted by` and `aborted, exempted by`
(unchecked) come from the exemptions applied after the rules (`_exemptions.py`); all are described in
`aklr/plugins/README.md`. `undecided: volta omitted N more conflicts` exists because the CLI prints the
first three findings of a check and a count of the rest (`cli/output.rs:43-51`): AKLR cannot classify
what it cannot read.

## What Volta models

- **Values.** A symbolic value is an exact real: no rounding, no NaN, no bit pattern. Integers and
  addresses are concrete words. A word of a bf16 array is two reals; an f64 is a register pair.
- **Control.** EXEC, branch conditions, LDS and global addresses are concrete, one workgroup, waves
  run to a barrier or exit; master adds the guarded if/else (SKILL.md).
- **Instruction set, the same at both commits.** Scalar integer, compare, branch, EXEC-mask and
  `s_load_dword*` instructions; 32-bit vector integer and bitwise instructions with SDWA only on `and`,
  `or`, `xor`, `lshlrev_b32` and `cndmask` and only `DWORD`, `WORD_0`, `WORD_1` source selectors
  (`parse.rs:48-67`); f32 and f64 arithmetic, compares and conversions, packed f32; DPP on `v_mov_b32` and
  VOP2; lane reads, writes and exchanges; `v_mfma_f32_16x16x4_f32`, `v_mfma_f32_32x32x16_bf16` and
  `v_mfma_f32_16x16x32_bf16` without `cbsz`, `abid` or `blgp`; `global_`, `buffer_` and `scratch_`
  loads and stores of dwords and of 16 bits, `buffer_load ... lds`; `ds_read` and `ds_write` of 32 to 128
  bits and their two-access forms, `ds_read_b64_tr_b16`, `ds_write_b16`, `ds_bpermute_b32`,
  `ds_swizzle_b32`. The match in `A/lower/mod.rs:179-1218` is the authority; test an ISA rather than
  reading it (SKILL.md step 2).
- **Not modelled.** Byte loads and stores and byte SDWA selectors; every atomic (`global_atomic_*`,
  `buffer_atomic_*`, `ds_add_*`); fp8, fp4, scaled, f16, integer and other-shape MFMA; `v_cvt_scalef32_*`;
  f16 conversions; 64-bit vector right shifts; `v_cmp_class`; `v_cmpx_*` (`lower/mod.rs:193-195`); the
  `clamp` modifier; `vcc_lo`, `vcc_hi`, `exec_lo`, `exec_hi` as operands; four-entry `op_sel`
  (`parse.rs:94-110`); `s_sext_*`, `s_sleep`, `s_ff1_*`, `s_memrealtime`, `buffer_inv`; other workgroups;
  races on global memory; u32 outputs from a launch file.
