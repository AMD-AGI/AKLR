# Program: implement @NAME@ in @LANGUAGE@

## Objective

Make `run` in `kernel.py` faster than AKLR's baseline on as many of the @N_WORKLOADS@ workloads below as
possible, keeping every one of them correct: a candidate that wins on time and loses a workload is rejected.@SCORED@

## Contract

- `@OP_TYPE@`: @DESCRIPTION@
- Attributes: `@ATTRS@`. Inputs: @INPUTS@. Outputs: @OUTPUTS@.
- Fixed axes: `@CONSTANT_AXES@`. Varying axes: `@VARIABLE_AXES@`.
- `run` takes AKLR's call keys as keyword arguments and writes each output into its preallocated argument;
  it returns nothing and allocates no output.
- `kernel.py` may import modules beside it relatively (`from .helpers import f`): those modules are part of the
  kernel AKLR publishes; a file `kernel.py` does not reach, such as a probe, is not.
- AKLR compares the outputs with `@COMPARE@`.
- Every shape, dtype, layout and error bound is in the schema: `@SCHEMA_JSON@`.
- What a kernel may and may not do (the audit, the ABI, determinism) is AKLR's rule:
  `@AKLR_ROOT@/aklr/plugins/aiter/README.md`.

## Workloads

@WORKLOAD_TABLE@

## Where to start

Before a plan or a line of kernel code, ask the kernel optimization book about these shapes:

    python @AKLR_ROOT@/harness/scripts/kernel_book/advise.py @SCHEMA_JSON@

Part 2 of its answer lists the case pages written for this op with the whole kernels they carry, part 3 the kernels
AKLR delivers for the op's other shapes. The first candidate is the nearest whole kernel written in @LANGUAGE@, run on
these workloads before any kernel of your own; one in another language is read for its structure. The book's entry
page says how to go on from there: `@AKLR_ROOT@/harness/skills/kernel-optimization-book/SKILL.md` § The book over a
run.
Even a port must work when only some of its workgroups can run at once. Within one launch, polling another
workgroup's flag can hang or give a wrong result on a stream limited to a few CUs. When you split work across
workgroups of one launch, fold it wait-free (see
`@AKLR_ROOT@/harness/skills/kernel-optimization-book/gemm/wait_free_fold.md` § How to write it). A separate reduce
launch or a split kept inside one workgroup waits on no other workgroup and remains an option. When you introduce or
change a handoff between workgroups of one launch, run `python driver.py --stress` and check that it prints
`stress: PASS` before you time the kernel with `python driver.py --bench-mode`. If AKLR benchmarks the op on more
than one rank, `--stress` only reruns validate and never limits CUs or adds a second call, so its `stress: PASS`
does not cover the handoff. There, keep such a handoff only with comparable evidence from each rank under the same
contention, and otherwise choose a structure without one.
A round that is reverted keeps an unfinished structure under `forge_experiments/wip/<name>/`, which the revert does
not touch.

## Where the numbers come from

`driver.py` judges correctness with `python -m aklr validate` and times the candidate with AKLR's graph
timer on the inputs of validate's first trial. It is the measurement boundary and is not editable.

@ANCHOR@
