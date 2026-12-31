# Do not call the reference or the baseline from a kernel

## Rule

A kernel does not import or call its operator's Reference or Baseline. For inputs the kernel does not run faster
than the Baseline, do not hand them to the Baseline from inside the kernel. Leave them out of the kernel file's
`workloads`, or leave them in: AKLR does not use the kernel on a workload that does not qualify, and that alone
does not send the pull request back.

## Bad case

On the old main, the FlyDSL kernel for `fused_moe@1.0` at model dim 7168, 385 experts (PR #237) ran its own code up
to 70 tokens. Above that it imported the operator's Baseline, `fused_moe_baseline`, and called it, and its kernel file listed
workloads up to 224 tokens.
When the baselines became classes, the import failed and the runtime could not load any kernel.

## Why it is wrong

- AKLR checks a kernel against its Reference and times it against its Baseline. A kernel that calls them depends
  on what it is measured against: a change to the Baseline breaks the kernel.
- Above 70 tokens the kernel ran the Baseline itself, so it could not be faster (0.98x); those workloads were
  listed only to fail to qualify.

## Do instead

Remove the call and the workloads it served: here the workloads above 70 tokens were removed, and the runtime
falls back to the original implementation for them. The evaluation's `static_check` rejects such an import:
a kernel source does not import `aklr`, `aiter`, `sglang` or `vllm` ([aklr/evaluation/TASK_LIST.md](../../../../aklr/evaluation/TASK_LIST.md)).

## Check

- Does a kernel source import or call the Reference or the Baseline?
- Does the kernel take another path for some inputs, and are those inputs in its kernel file's `workloads`?
