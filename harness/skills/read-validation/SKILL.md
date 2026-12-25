---
name: read-validation
description: Read a AKLR validation result, local or from CI, and decide what it means for a kernel - which Points pass, which fail and why, whether a failure is the kernel or the measurement, and which Points to keep. Use after `python -m aklr validate` or a failed CI `aiter-test`, `sglang-test` or `vllm-test` job.
---

# Read a AKLR Validation Result

A verdict is per Point. Before changing a kernel or its workloads, read the trials behind each
failing Point in the report: the log names the failing schema, and only the report names the Point.

## Required Context

Read [references/ruler.md](references/ruler.md) (how a Point is timed and judged),
[references/ci.md](references/ci.md) (what CI validates and where its report is) and
`aklr/plugins/aiter/README.md`.

## Procedure

1. **Get the report.** Locally, `python -m aklr validate --base origin/main --validators audit,bench
   <schemas> --out <dir>` writes `<dir>/report.md` and `report.json`. From CI, download the run's
   artifact `validation-report-aiter-test-<attempt>` (`aklr/plugins/aiter`), `validation-report-sglang-test-<attempt>`
   (sglang's plugins) or `validation-report-vllm-test-<attempt>` (vLLM's); the `aiter-test`, `sglang-test` and
   `vllm-test` jobs' `Validate` step logs end with the findings, and `Enforce the overall CI result` only names the job that failed.
2. **Separate findings from demotions.** The bench validator's `findings` decide it: `failed` on a
   candidate's or schema's fault (`no_qualifying_workload`: no Point is correct and clears Hard Entry, or
   Soft Entry where the base holds its kernel;
   `baseline_unbound`: the baseline declines a Point), `aborted` on the platform's
   (`platform_fault`: a Baseline, Incumbent or Reference that raised, a tracer fault, an unreadable
   base file, a GPU not in the kernel's `targets`). `demotions` are Points that failed accuracy
   (`numeric_mismatch`, `wrong_outputs`, `candidate_raised`, `build_failed`, `task_crashed`,
   `task_timeout`; under `--check-repeat` also `not_repeatable`) or performance (`regressed`, `not_faster`); they are
   written back so dispatch
   skips them, and fail nothing by themselves. A `--no-timing` run writes nothing back, so it has
   no demotions: each of these is a finding there.
3. **Read an accuracy failure.** The detail names each tensor past its bound: a `tolerance` bound gives
   the `violation_fraction` (elements past it; one fails it) and the `peak_bound_multiple` (the worst
   error over the bound), an `sqnr` bound the SQNR against its minimum. The bound is the contract's
   (`error_bounds` in `aklr/plugins/aiter/provider/<op>/contract.py`), the expected values the reference's (`reference.py`),
   and the judgment its `check`, which an op may override ("Reference and baseline" in
   `aklr/plugins/aiter/README.md`). Before blaming the bound, compute the baseline's error on the same inputs: when
   the engine's own code is within the bound and the kernel is not, the kernel is wrong.
4. **Read the failing Point's trials.** In `report.json`, the bench validator's `records` entry with that
   `schema_path` and `workload` (its key: `{"axes": {...}}`) gives its `verdict`, `is_demoted`,
   `versus` (`baseline`, `incumbent` or `nothing`), `versus_name` and `comparison`: per-trial
   `candidate_ms` and `opponent_ms`, `ratio` (the gate's) and `speedup` (unclamped). Compare the
   trials, then look for a timing far above its side's others.
5. **Classify the failure.**
   - **Spikes**: one trial of one side well above its others, the other trials' ratios clearing the
     threshold, and spikes on either side elsewhere in the run: the node, not the kernel.
   - **Floor**: both medians near the dispatch floor (~2.2 µs): the Point's gain is a fixed latency
     difference that does not carry across nodes (ruler.md).
   - **Real**: the medians are close or inverted.
6. **Decide per Point** (thresholds in ruler.md). Keep a Point whose stored speedup is at least the
   dispatch threshold, 1.05, with margin; one under 1.05 can merge when another Point of the file
   qualifies, but is never served. A file the report lists under `Admitted at Soft Entry only`
   (`soft_admissions`) passed because the base holds its kernel and a Point reached 1.03: no Point
   of it reached 1.05 in this run. A Point written back under 1.05 is not served, and stays so
   until a later measurement is written back at 1.05 or more: main writes one back only when it
   differs from the stored speedup by more than 2%. Remove only Points the report shows failing or under 1.05, never others on a guess. Rerun a spike failure
   before removing a Point its medians support.
7. **Change and rerun on the new head.** Removing a workload renames the schema (its uuid hashes the
   workloads); the kernel's sources and content hash stay.

## Boundary

Read-only unless the invoking user asks for the change. Do not request GPU nodes or rerun CI on
their behalf.

## Completion

For each failing Point: the finding, its ratio, both medians, the spike trials if any, the
classification, and the change proposed with its evidence.
