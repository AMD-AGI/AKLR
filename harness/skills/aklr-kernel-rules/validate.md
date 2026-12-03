# Validating, reproducing and rolling back a kernel

`python -m aklr validate` checks a definition file with two validators: audit (the file and its sources against
the rules, no GPU) and bench (each Point correct and timed, on a GPU). The commands and their options are in
`aklr/plugins/aiter/README.md` § Commands and `python -m aklr validate --help`. How to read the report is the
`read-validation` skill (`harness/skills/read-validation/SKILL.md`). This page is the procedures around it.

## Before you run

- **A git checkout.** Validate asks git for the repository root and takes only files inside it.
- **The file at its path, in the exact text.** After any edit to the kernel, `requires`, `author` or the Points,
  delete `accuracy`, `speedup` and `microseconds` from every workload and rename the file to the path
  `python -m aklr export check` names (README § Workflow, step 4; writing the file: `docs/ops_tutorial.md` § 2).
  Under `--base`, a measured field you kept or wrote is `perf_edited`.
- **The environment CI uses.** For `aklr/plugins/aiter`, the baseline aiter at the commit `aiter` in `stack.json`,
  installed as `CONTRIBUTING.md` § The AITER baseline says. For an op of the sglang or vLLM plugin, the engine image
  in `stack.json` as it ships.
  A toolchain outside the file's `kernel.requires` skips the file, as dispatch does; the report lists it.
- **One idle GPU, one validate.** `--devices 0` picks the GPU. Two validates on one GPU give wrong ratios
  (`../kernel-optimization-book/triton/tuning.md` §2). Give each run its own `--out`: the default
  `aklr_validation/` is overwritten.
- **A checkout of your own.** Do not validate in a clone that a forge_task run is using: its driver writes each
  candidate into `aklr/plugins/aiter/`.
- Run the Python snippets below from the repository root with `PYTHONPATH=.`, so that they import this checkout.

## Which command

`validate` below is `python -m aklr validate`. Always name the file: with no path and no base it takes every
committed file, which is hours.

| Call | Benched | Judged |
|---|---|---|
| `validate --validators audit <file>` | nothing; no GPU needed | the file's text, path and sources |
| `validate --base origin/main --devices 0 --out <dir> <file>`, file not on the base | the file | as CI does: each Point held to 1.05 against the file the base serves there (the "incumbent") when that file has a stored speedup, else against the baseline. Two exceptions are held to 0.99 against the baseline, as a kept kernel: a Point where a file of the base holds this same kernel (`author` aside), as after an edit of `author` or of the workloads alone, which renames the file; and every Point when the base has no definition file at all (a first release). A pass there does not show that a Point cleared 1.05: read each record's `threshold`. The file still needs one Point at 1.05 |
| the same, file unchanged from the base | nothing, unless the branch changes `aklr/core/` code, `stack.json`, or the op's reference or baseline | audit only |
| `validate --devices 0 --out <dir> <file>` (no base) | the file | as a kept kernel: 0.99 against the baseline at each Point, no incumbent; the file still needs one Point at 1.05 |
| `validate --base origin/main` (no path) | every definition file the branch adds, untracked ones included, and the files of an op whose reference or baseline it changes; every committed file if the branch changes `aklr/core/` code or `stack.json` | as CI does |
| add `--no-timing` | builds and checks, times nothing, writes nothing back | every finding fails the run |

The run writes `<dir>/report.md`, `<dir>/report.json` and `<dir>/schemas/` (each file whose measurements this run
changed, with them; only a file whose `kernel.targets` is one item, this machine's arch and hardware). It writes
nothing into the checkout. Exit 0 passed, 1 failed, 2 usage, 3 aborted: the platform failed.

## What bench does at each Point

Source: `aklr/core/validation/validators/bench/_measure/` (`_op_bench.py`); how a Point is judged:
`harness/skills/read-validation/references/ruler.md`.

| Step | What runs | It catches |
|---|---|---|
| build | The kernel is built in a child process | `build_failed`: an import or compile error |
| a trial's check | New inputs, drawn from the schema's distributions with a seed from the schema name, the workload and the trial. The reference runs on them, then the kernel once, eagerly, the way dispatch calls it. Its outputs are judged by the reference's `check` against the contract's error bounds | `numeric_mismatch`; `wrong_outputs`: an output's shape or dtype; `candidate_raised`: the call raised |
| a trial's timing | Once its check passes: the kernel and its opponent (the baseline, or the incumbent) once each on the trial's inputs, in a seeded shuffled order, each in a CUDA graph behind the flush ([timing.md](timing.md)) | `candidate_raised` with `timing against …: candidate: …`: the capture failed, as with a host read of a device value in `run` |
| judging | The geometric mean of the trials' ratios, each clamped to [0.5, 2] for this gate only, against the Point's threshold. The stored `speedup` comes from the unclamped ratios ([timing.md](timing.md) § The ruler), so the two can fall on different sides of a threshold: a Point can fail the gate with a stored `speedup` above it | `not_faster`, `regressed` |

There are `--num-trials` trials, 3 by default. A Point that fails a trial stops there and has no timings. The
outputs are new buffers that nothing fills before the call: an element the kernel never wrote holds what the
allocation held. A task, up to 16 workloads of one file, gets 900 s to build plus 300 s per workload before
`task_timeout`.

**What bench no longer checks.** It does not call the kernel twice on the same inputs, replay a capture on new
values, look for a compile inside a capture, or compare the read-only inputs after a call. Outputs that differ from
run to run inside the bounds, a compile key that is not a function of the Point, and a write into a read-only input
all pass. State kept across calls shows only where it makes a later trial's eager call wrong
(`numeric_mismatch` at `trial 1` or `trial 2`). Check these yourself: § Stress, a repeated call compared bytewise
(`../kernel-optimization-book/gemm/correctness.md` §3), and
`../kernel-optimization-book/pitfalls/state_kept_across_calls.md`.

## What a finding usually means

Which findings fail the run and which only demote a Point: `read-validation` skill, step 2.

| Finding | Usual cause | Read |
|---|---|---|
| `schema_invalid` | not at its uuid path, not the exact text, measured on some workloads only | README § Schema fields |
| `source_rejected` | an audit rule; the detail names rule, file and line | README § The kernel section and ABI |
| `build_failed` | an import error, a compile error while the kernel is built | [languages.md](languages.md) |
| `candidate_raised` | the kernel's call raised: at `trial <i>`, the eager call (a compile error at the first call, a first call that fell back); at `timing against …`, the capture (a synchronization or a host read in `run`) | [languages.md](languages.md); `../kernel-optimization-book/triton/authoring.md` §8 |
| `wrong_outputs` | an output has the wrong shape or dtype | — |
| `numeric_mismatch` | the math. An element the kernel never wrote holds stale bytes. An arrival-order sum past its bound also lands here. At `trial 1` or `trial 2` only: state kept across calls | `../kernel-optimization-book/gemm/correctness.md`; `../kernel-optimization-book/triton/numerics.md` §10; `../kernel-optimization-book/pitfalls/state_kept_across_calls.md` |
| `task_crashed` | the child process died (`exited with code -11`: a segfault, which the compiler can raise too; `-6`: an abort) | `../kernel-optimization-book/triton/debugging.md` §6 |
| `task_timeout` | a hang: a workgroup waiting for another, a device loop on a value never written | § Stress below |
| `no_qualifying_workload` | no Point is both correct and at 1.05: the demoted list gives each Point's cause | `read-validation` |
| `baseline_unbound` | the baseline declines a Point: the engine does not serve this workload | README § Reference and baseline |
| `platform_fault` | the tracer or the machine, a baseline, incumbent or reference that raised: not the kernel | [timing.md](timing.md) § Tracer faults |

A finding's detail carries the last line of the child's error. The child's other output is not kept: to read a
compiler diagnostic or a device print, run the launch outside validate (§ Reproduce one trial outside validate).

## A/B one change

1. **Write B as a copy of A at its own uuid**, in the same directory, with the one change:

   ```python
   import json
   from pathlib import Path
   from aklr.core.contract.expr import json_file_text
   from aklr.core.contract.locate import schema_uuid
   from aklr.core.contract.op import OpContract

   a = Path("<A>.json")
   schema = json.loads(a.read_text())
   for w in schema["workloads"]:                       # only CI writes these
       for field in ("accuracy", "speedup", "microseconds"):
           w.pop(field, None)
   entry_file = schema["kernel"]["entry_point"].partition("::")[0]   # mostly kernel.py; main.py in some files
   source = next(s for s in schema["kernel"]["sources"] if s["path"] == entry_file)   # or the file you change
   assert source["content"].count(OLD) == 1
   source["content"] = source["content"].replace(OLD, NEW)
   uuid = schema_uuid(schema["name"], OpContract.authored_parts(schema))
   (a.parent / f"{uuid}.json").write_text(json_file_text(schema))
   ```

2. **If A is the committed file that serves the Points**, run `validate --base origin/main --devices 0 --out <dir>
   <B>.json`. Where A serves a Point on the base with a stored speedup, B's entry in the bench validator's
   `records` in `report.json` has `versus: "incumbent"` and A as `versus_name`: its `comparison` holds
   `candidate_ms` (B) and `opponent_ms` (A) of each trial, timed on the same inputs in shuffled order, and
   `speedup`, A's time over B's. The incumbent is the file with the best stored speedup at that Point on the base.
   A Point that no file on the base serves is timed against the baseline (`versus: "baseline"`).
3. **Otherwise alternate** A, B, A, B on one idle GPU, four runs each without a base, and compare the medians of
   `candidate_ms`.
4. **The exit code is not the A/B.** Against an incumbent B is held to 1.05 over A: a B that is faster by less is a
   `not_faster` demotion at that Point, and the run fails with `no_qualifying_workload` when no Point clears it.
   Three trials make a small difference uncertain. Read the timings, and read B's accuracy.
5. **Read the result against the noise**: `../kernel-optimization-book/triton/tuning.md` §1–§2.
6. **Clean up.** Delete the copies you do not ship: `validate --base` with no path benches every new file. Ship B
   in place of A, or as a second file that lists only the Points where it wins: dispatch serves each Point with
   the best measured file.

## Reproduce a stored number

1. Check out the commit whose stored values you want, install the baseline of its `stack.json`, and take one idle
   MI355X.
2. `python -m aklr validate --devices 0 --out <dir> <file>`, with no base: a base that has the file skips bench.
3. Compare per Point. First check that every workload was timed: each has an entry with a `comparison` in the
   bench validator's `records` in `report.json`. Exit 0 alone does not say so: a file whose `kernel.requires` the
   environment misses is skipped, with no records, and the run still passes (the report lists it under Skipped).
   Then, if the run passed and `<dir>/schemas/` does not hold the file, every Point reproduced: the same accuracy,
   and a speedup within 2% of the stored one. Otherwise the copy there holds this run's values. Read the records'
   timings either way.
4. Compare `microseconds` as well as `speedup`: a ratio also moves with the baseline's build.
5. Say what you ran on. The report's first lines name the commit, GPU, ROCm, torch and FlyDSL and the bench's
   protocol; `report.json` adds Triton under `platform`. aiter is not recorded: print
   `importlib.metadata.version("amd-aiter")`.

Two CI runs of the same sources differ by a few percent ([timing.md](timing.md) § How far a number moves by itself).

## Reproduce one trial outside validate

Draw the trial's inputs with AKLR's own code, then call the kernel and the reference yourself:

```python
from pathlib import Path
import torch
import aklr.core.utils.testing                 # registers AKLR's tracer: keep it before the first draw on the GPU
from aklr.core.contract import semantics
from aklr.core.contract.registry import ContractRegistry
from aklr.core.validation.validators.bench._measure._contract_workload import ContractWorkload

path = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k4096/<uuid>.json"
schema = ContractRegistry.default().parse_schema(Path(path).read_bytes(), path)
request = ContractWorkload.of(schema, {"m": 16})
contract = request.contract
args = request.draw("trial 1", "cuda")                              # the inputs of the second trial
call = {k: v for k, v in request.assemble_call(args, "cuda").items() if k in schema.kernel_call_keys}
for name in contract.allocated_outputs:
    call[name] = torch.empty(contract.storage_shape_of(name, request.point),
                             dtype=semantics.torch_dtypes(request.point.dtypes[name])[0], device="cuda")
expected = contract.reference.reference(**request.reference_call(args, "cuda"))
```

- Import the kernel as a package: write its sources into a directory (SKILL.md § Where the kernels are), put the
  directory's parent on `sys.path`, and import the entry that `kernel.entry_point` (`"<file>.py::<symbol>"`) names:
  `from <directory>.<file> import <symbol> as run`. Most files have `kernel.py::run`; some have `main.py::run` or
  another symbol in `kernel.py`.
- `run(**call)` returns nothing. Take `outputs = {n: call[n] for n in contract.mutable_tensors}`;
  `contract.reference.check(outputs, expected, request.schema)` returns each failed tensor with the finding's detail.
- To time it with AKLR's timer: `contract.baseline.profile(lambda: run(**call))`
  (`aklr/core/contract/baseline.py`) returns milliseconds per call. The snippet imports
  `aklr.core.utils.testing` before its first draw on the GPU, as bench's own child process does before it
  initializes the device: the tracer registers at that import, and a rocprofiler-sdk below 1.4.0 takes no tool
  after it has configured. Call `contract.baseline.setup()` before the first reading, and drop the first reading.
- A contract with `ranks` needs one process per rank. This recipe does not cover it.
- `harness/scripts/forge_task/assets/aklr_forge_driver.py` does all of this for a forge_task workspace (`_calls`,
  `_load_candidate`, `_measure_candidate`).

## Stress

Validate gives a kernel the GPU alone and calls it once per trial, so it passes a kernel whose workgroups wait for
each other, and one whose output depends on the order its workgroups finish in. The stress check
runs every listed Point on streams limited to 16 and to 64 CUs, and beside a second call of its own on another
stream. Each output must equal the output of the call alone: the same bytes under `bitwise`, within a few ulps
under `bounded`. A call not finished after 60 s counts as hung.

This gate holds for a contract without mutable inputs. The driver gives every call the same input tensors and
compares the outputs only. With a mutable input (`kda_conv`'s `conv_state`, a KV cache) each stressed call starts
from the state the calls before it left, the second call on the other stream writes that same state, and the state
a call leaves is never compared. There a correct kernel can differ from its call alone, or race with its twin, and
`stress: PASS` says nothing about the state. Until the driver gives each call its own copy of the mutable inputs
and compares them too, run the conditions yourself on such a contract, with the mutable inputs cloned for every
call, and compare them as well as the outputs.

- In a forge_task workspace: `HIP_VISIBLE_DEVICES=0 python $RUN/workspace/driver.py --stress` must end with
  `stress: PASS` (`harness/scripts/forge_task/README.md`, step 5 and § When something goes wrong).
- For a kernel written elsewhere, run the same conditions: `_stress_conditions` and `_run_stress` in
  `harness/scripts/forge_task/assets/aklr_forge_driver.py`.
- A kernel that fails is not delivered. Make its fold wait-free or bound its wait
  (`../kernel-optimization-book/gemm/wait_free_fold.md`, `../kernel-optimization-book/attention/split_kv.md` §2).

## Roll back

A Point whose stored `speedup` CI rewrites below `AKLR_MIN_SPEEDUP`, or whose `accuracy` it rewrites to `failed`,
stops being served by itself. A slower measurement is not always written: CI rewrites a file only when a
workload's accuracy changes, a measured field comes or goes, or a speedup moves by more than 2% (README § Inputs
and workloads). A Point measured under the threshold but within 2% of its stored value keeps that value and stays
served, unless another workload of the file brings the rewrite.
A key shared by workloads that differ only in `any_size` axes is another exception: a slow measurement alone does
not withdraw it while a sibling qualifies and none fails accuracy; remove the kernel file or disable the op.
Roll back for what CI's inputs do not reach: a wrong result on inputs outside the contract's distributions, a hang
or NaN under contention, a scalar value first seen inside a capture, a toolchain upgrade that changes the kernel.

| Scope | Do | Effect |
|---|---|---|
| One deployment, at once | `AKLR_DISABLE=<contract_id>[,...]`, or `AKLR_DISABLE=1` | Every file of those contracts falls back (`disabled`), not one file: `gemm@1.0` turns off every 16-bit GEMM kernel |
| One file | Delete the definition file, in a PR | Each of its Points goes to the next best file of the same `<name>` that reaches the threshold, in any language, else to the caller's own code |
| Some Points of a file | Remove those workloads, delete the measured fields, rename the file (`export check`) | The file is new: its other Points are not served until CI has measured it |
| A fix | Edit the source; then as the row above | The same |

Afterwards run the model with `AKLR_TRACE=op` and read which kernel, or which fallback reason, each Point gets. A
withdrawn kernel's PR says why: `harness/skills/open-pr/SKILL.md`.
