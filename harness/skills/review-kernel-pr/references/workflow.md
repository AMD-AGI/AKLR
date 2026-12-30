# Kernel Pull Request Review Workflow

1. **Define the diff.** Identify the kernel files (`impls/<arch>/<id>.json`),
   the workloads and traces they rely on, and unrelated changes, which belong
   in a PR of their own. Resolve the claimed workloads and performance target.
2. **Review the kernel file.** Check its fields against section 3 of
   `aklr/core/README.md`, where its sources came from, that its `workloads`
   claim no more than was measured, and that the sources take no path only for
   the inputs the evaluation runs.
3. **Review correctness.** The evaluation's `correctness` task compares the
   kernel with the operator's Reference on every workload the kernel file
   claims. Read its result, then look for what the workloads leave out: inputs
   at their limits, and unsupported inputs, which must fail or fall back
   explicitly.
4. **Review runtime safety.** Run available sanitizer or memory-checking paths
   appropriate to the kernel and inspect synchronization, bounds, aliasing,
   dtype conversion, and error propagation. The evaluation's `waitcheck` and
   `race` tasks check missing waits and races. A failed one stops the
   evaluation before `performance`, so the kernel qualifies on no workload:
   `CHANGES REQUIRED`. Both show `not measured` when their tools are missing,
   which does not stop a kernel from qualifying, and CI does not run `race`;
   but `not measured` is not a pass. Run them, or list them as not run.
5. **Review performance.** Reproduce baseline and candidate in the same
   environment, confirm the selected kernel, include warm-up and repeated
   measurements, disclose every tested case, and preserve unfavorable results.
   The evaluation's `performance` task times the kernel against the Baseline.
6. **Audit reward hacking.** Check for weak baselines, benchmark-only code paths,
   cherry-picked shapes, hidden skips, swallowed failures, cache asymmetry,
   timeout bias, missing synchronization, or summaries that hide regressions.
7. **Issue a verdict.** Findings come before summaries. State what was tested,
   what could not be tested, and the exact evidence needed to clear blockers.
