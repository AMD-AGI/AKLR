# Baseline: Why Paths Were Unchecked on 2026-12-03

Full validation on MI355X with Volta `886c9fd`, five reports (aiter, two sglang, two vllm), 34,994 path
records: 1,968 proved, 33,026 unchecked, none rejected. Counts are path records summed over the reports,
each at its first stop; a path that gets past its stop meets the next one, so a count is an upper bound
on what a fix decides. Of the 18,768 records that reached Volta, 10% were proved (FlyDSL 1,029 of 9,786,
Triton 919 of 8,352, HIP 20 of 450, hsaco 0 of 180).

| Stage | Records |
|---|---|
| AKLR's extractor made no launch (`launch:`, `extract:`, `requires:`) | 16,226 |
| Volta refused AKLR's launch file (its ISA parsed; lowering not reached) | 1,994 |
| Volta refused the ISA (parse 6,118, lowering 5,114) | 11,232 |
| Volta aborted | 3,508 |
| A rule declined, or Volta crashed | 66 |

## Fixable in AKLR

| Bucket | Records | What decides it |
|---|---|---|
| `launch: %x: a global_buffer kernel argument for PointerJitArg` (FlyDSL) | 9,101 | The extractor takes only tensor-like pointer arguments (`_flydsl.py:144-146`); this one is a raw address. `KernelLaunch.address` (`_launch.py:146`) already maps a raw address to the call's tensor or the allocation holding it, as the HIP and hsaco extractors do. Volta needs only that the address lies in a declared array. |
| `launch: the grid ... or block ... is not constant` (FlyDSL) | 6,166 | The extractor reads grid, block and LDS size as constants of the launcher's `gpu.launch_func` (`_flydsl.py:114-125`); here the launcher computes them. Volta takes literal numbers (`launch_file.rs:211-235`) and the workgroup size sets its waves. Take the launch's real values: evaluate the operands in the launcher's IR at the call's arguments, or record the launch at the HIP call as the HIP extractor does (`_hip.py:31-49`). |
| `launch: the kernel argument %x is not an argument of its launcher` (FlyDSL) | 453 | The same: an argument the launcher computes. |
| `unsupported launch: AMD array ... has N-byte elements` | 1,994 | 1-byte arrays 1,802, 8-byte 192: `_launch.py:49-67` passes the tensor's dtype and Volta takes 4-byte words or bf16 (`amd.rs:162-170`). Declared as words the launch is accepted. Integer arrays then also need `contents`; fp8 data then meets Volta's limits (no fp8 or scaled MFMA, no byte selectors, no byte loads). |
| `integer operand in lane N must be a concrete 32-bit word` 923, `scalar register sN must contain a concrete 32-bit word` 297 | 1,220 | AKLR where the word comes from an integer array without `contents`: only named i32 inputs of at most 65,536 words get them (`_launch.py:134-142`), and Volta sets no size limit. Volta where the kernel handles float data as bits. The split is not known: read the instruction (SKILL.md step 5). |
| `4-byte read at ... is not an element of an input array` 628, `4-byte write ... output array` 330 | 958 | 300 writes are at address 0 and 18 reads at device addresses (above 2^46): a pointer the launch left null or wrote as it was. 559 reads and 30 writes are at a 64 KiB multiple, where AKLR's layout puts arrays: the array there is declared the other `kind`, is bf16 under a scalar load, or the address is past every array; `launch.json` tells which. AKLR declares `out` every mutable tensor and every tensor first seen (`_launch.py:126-128`); an array read and written in one run is Volta's limit (`amd.rs:146-158`). |
| `extract:` and `requires:` | 420 | Extractor killed by a signal 208, an uninitialized process group 95, a call that launched no kernel 45, an unmet toolchain requirement 71, a timeout 1: the environment and the extractor, no Volta fact. |
| `launch: array ... is passed as two different arrays` | 86 | One tensor reaches the kernel under two shapes or dtypes (`_launch.py:210-214`). One array for the region, its pointers as base plus offset (launch.md). |

## Needs Volta

| Bucket | Records | What decides it |
|---|---|---|
| Parse: `cbsz` on MFMA 1,937; a four-entry `op_sel` on `v_cvt_scalef32_*` 2,147; SDWA `BYTE_n` sources and non-`DWORD` destinations 1,387; `clamp` 381; `vcc_lo`, `vcc_hi`, `exec_lo`, `exec_hi` 251; others 15 | 6,118 | `A/frontend/parse.rs:35-178`, the same at master. |
| Lowering: `v_lshrrev_b64` 1,601; `ds_read_u16` 540; `s_sleep` 462; atomics 416; `s_sext_*` 408; `v_cvt_f32_f16` 293; `v_cmp_class_f32` 276; MFMA variants 153; a known opcode in a refused operand form 564; others 401 | 5,114 | `A/lower/mod.rs:179-1218`, the same at master. `s_sleep` is only in FlyDSL GEMMs, whose split-K paths upstream describes as spinning on flags other workgroups raise, out of reach of a one-workgroup run (`external/amd/aklr/README.md`). |
| `LDS race at ...: wave W lanes ... both write it` | 732 | All Triton. Volta cannot show the lanes' values equal (ptx_verifier#41). VR1 lists every one as `undecided: volta omitted N more conflicts`, not `equal-writes`, because `volta solve` prints three findings per check (`cli/output.rs:43-51`) and has no option that prints the rest; 48 more records are `undecided` in runs that completed. |
| `LDS read at ... of a word no wave has written` | 61 | VR5 lists it by design. |
| `f32 output ... must not be a NaN`, bf16 halves, uninitialized VGPR or SCC | 42 | Outputs are f32 words only (`amd.rs:151-152`); the others per stops.md. |

## Not determined

`uninitialized scalar register sN`, 495 records: 456 are `s22` in one Triton attention kernel. `s22` is
above the 16 user SGPRs, so it is not a launch input Volta leaves unwritten; whether the kernel reads a
value it discards or the launch takes a path the real one does not needs the instruction read (stops.md).

## Reading the order

The three FlyDSL `launch:` buckets are one gap, the launch as recorded from the launcher's IR instead of
from the launch call, and hold 15,720 records, 48% of everything unchecked. Whatever they turn into is
bounded by the ISA: before working on a launch bucket, run step 2 of SKILL.md over its kernels' ISA to
count how many Volta can lower at all.
