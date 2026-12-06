---
name: volta
description: Use Volta (francois141/ptx_verifier) correctly on AMD gfx950 ISA from AKLR's `verify` validator - write or fix a launch file, read a Volta run, and decide whether an unchecked path is AKLR's extractor, AKLR's launch file or a Volta limit. Use when a verify report lists paths as unchecked, when changing `aklr/core/validation/validators/verify/`, or before moving the Volta pin in `scripts/install_volta.sh`.
---

# Use Volta on AMD ISA

Volta runs workgroup 0 of one kernel launch symbolically from two inputs: the kernel's ISA (`.s` text)
and a launch file (JSON: grid, block, arrays, the kernel-argument bytes). A path is unchecked for one of
three owners: AKLR's extractor never produced the two inputs, AKLR's launch file is one Volta refuses or
is not the launch the kernel really gets, or Volta cannot run the ISA. Only the first two are fixable in
AKLR, so name the owner before changing anything.

## Required Context

Read [references/launch.md](references/launch.md) (the launch file contract and how to lay out a real
launch), [references/stops.md](references/stops.md) (every message, what it means, its owner, and what
Volta models), [references/baseline.md](references/baseline.md) (the buckets of the 2026-12-03 full
validation and what each needs), the verify section of `aklr/plugins/README.md` (what `proved` claims) and
`aklr/core/validation/validators/verify/`: `_extractors/` records each launch, `_extractors/_launch.py`
builds the launch, `_volta.py` lays out the arrays, runs Volta and reads its output, `_rules.py` judges.

Citations in the references are `file:line` in ptx_verifier at the pin, `886c9fd`, unless marked
`@master` (`e968e1ca`).

## Procedure

1. **Name the stage from the detail.** A path's `detail`
   (`validators[name=verify].path_records[].verdicts[].detail` in `report.json`) starts with where it
   stopped: `launch:`, `extract:` or `requires:` (AKLR never ran Volta), `unsupported:` (Volta refused
   before running: the ISA's text, the launch file, or an instruction it does not lower), `aborted:`
   (Volta ran and stopped at an instruction), `crashed:` or `timeout:` (`_volta.py`'s limits), and
   `aborted, exempted by`, `undecided`, `uninitialized-read` or `unknown` (the run ended and a rule declined to
   judge); `exempted by` is an unchecked path whose conflicts an exemption covers (`_exemptions.py`). stops.md maps each message to its owner.
2. **Test the ISA alone first.** Parsing and lowering read only the ISA: `volta solve <isa.s> -k <kernel>`
   with no launch file prints the parse or lowering error when the ISA is outside Volta's instruction set,
   and otherwise aborts at its first argument read. Lowering stops at the first instruction it does not
   know, so one kernel can hold several. A launch fix cannot decide a path whose ISA fails here.
3. **Reproduce the path with its artifacts.** The validator deletes its work directory
   (`_validator.py:131`), so extract the schema again into a directory you keep, in the environment the
   validation ran in: `Extraction.of_schema` writes each launch's ISA and `extractions.jsonl`, and
   `Volta().run` writes `launch.json` with the arrays laid out and `volta.log`.
4. **Run Volta by hand and read four things.** `volta solve <isa.s> --config <launch.json> --no-log-file
   --print-outputs 0` prints (a) `error: ...` and exits 1 with no conclusion when it refuses the ISA or the
   launch; (b) one line per graph check, `PASS`, `FAIL` with its first three findings, or `UNKNOWN`;
   (c) `no outputs: wave W aborted at instruction N: <why>` when the run stopped, N counting the kernel's
   instructions from 0 (labels and directives are not counted); (d) `GRAPH VERIFICATION: VERIFIED |
   REJECTED | UNKNOWN`, exit 0, 1 or 2. An aborted run concludes `UNKNOWN` with its checks passing on
   the prefix it recorded: a `PASS` there proves nothing.
5. **For an abort, read the instruction and the launch together.** Find instruction N in the ISA, then
   the array or argument word it touches in `launch.json`: an address outside every array (0, or a
   device address) is a pointer the launch never turned into an array, an address inside an array is an
   array of the wrong `kind` or width, and a symbolic integer is a word of an array without `contents` or
   float data handled as bits (stops.md).
6. **Fix a launch by the contract.** The launch must be the bytes and memory the kernel gets: the whole
   kernel-argument segment as the runtime writes it (explicit and hidden arguments at their metadata
   offsets), every dereferenced address inside a declared array, each array of the extent the launch
   owns, `in` or `out` by what the kernel does to it, concrete `contents` for integer data it addresses
   or branches on, and the real grid, block and dynamic LDS size (launch.md). Never widen an array,
   flip a `kind` or add `contents` only to get past a stop without checking that the real launch agrees.
7. **For a Volta limit, stop at naming it.** Record the instruction or operand, the file and line in
   Volta that refuses it, and how many paths it holds; do not rewrite the ISA or drop the kernel's
   instruction so the run continues, since that checks a different kernel.
8. **Change AKLR test-first and count again.** After a change under `aklr/` (the `aklr:tdd` loop), rerun
   verify on the affected schemas and compare the details before and after: a path that moved from one
   stop to a later one is not decided, and a path that became `proved` must have a `volta.log` whose run
   completed.

## The pin and master

- Parsing, lowering and the AMD launch contract are the same at `886c9fd` and `e968e1ca`
  (`volta_amd_analysis/src/{frontend,lower,ir}` have no diff), so moving the pin decides none of the
  `unsupported:` buckets.
- Master's AMD evaluator (one commit, `04bfb09f`) adds an if/else on a symbolic comparison: EXEC becomes
  a predicate per lane and register writes are guarded, while a memory access, lane exchange or MFMA
  under it still aborts (`eval/divergence.rs:118-156@master`). It also reads a sign-mask `v_bfi_b32` as
  `copysign` and a select between a symbolic exponent and a constant (`eval/arithm.rs:416`, `:476@master`).
- Master prints the opcode in the abort line, `aborted at instruction N (<opcode>): <why>`
  (`amd.rs:76@master`), which `_volta.py:180` does not match: at master an aborted run would be read as
  complete and every rule would say `proved`. The line `the graph is only a prefix: <why>` is the same at
  both.
- Master holds gitlinks under `lean/.lake` that the pin does not, on which `cargo install --git` was
  reported to fail (2026-12-03, not re-run for this skill); a checkout builds with `cargo install --path
  crates/volta_cli`, whose `.crates.toml` record carries no commit, so `scripts/install_volta.sh:13` and
  `_volta.py:96-101` no longer see which commit is installed.

## Boundary

Change only the verify validator and its tests unless asked for more. Ask the user before moving the
pin, before giving `contents` to float data (the verdict then holds for the drawn values only, not for
the workload's arguments) and before turning a stop that is unchecked today into a rejection.

## Completion

For each bucket or path worked on: its owner, the message and the Volta file and line that decide it, the
change made or the limit named, and the count of paths by detail before and after.
