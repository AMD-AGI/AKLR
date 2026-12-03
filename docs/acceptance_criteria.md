# Acceptance criteria for kernels and plugins

[中文](acceptance_criteria.zh.md)

Your kernel PR or plugin PR must meet these criteria:

| Criterion | Applies to | Requirement | How it is checked |
|---|---|---|---|
| Kernel | every kernel file | at least one workload is 5% or more faster than the baseline | CI checks it automatically |
| End to end | a new plugin route | the model is 2% or more faster on a workload you name | you report it in the PR |

## Kernel criterion: 5%

- CI measures each workload and writes its speedup over the baseline into the kernel file.
- A kernel file can be merged when at least one of its workloads is correct and 5% or more faster. Otherwise
  validation fails with `no_qualifying_workload`.
- A kernel file already on the base branch stays when at least one workload the base already holds, with
  the same kernel, axes and scalars, is correct and 3% or more faster (Soft Entry, 1.03 by default; `AKLR_SOFT_MIN_SPEEDUP`). A workload new
  to the file still needs 5%. A speedup measured near 5% moves across it from run to run, and this keeps
  such a kernel from failing the CI of PRs that do not touch it.
  When validation has no base to compare with (no `--base`, as a run of everything on main), a workload
  the file itself stores as correct at Soft Entry or more counts as held. The report lists the
  files that passed this way under `Admitted at Soft Entry only`. Run time goes by the speedup stored in
  the file, as the next two items say: main writes a measurement back when it differs from the stored one
  by more than 2%, and a workload stored under `AKLR_MIN_SPEEDUP` is not served on its own.
- At run time, an exact workload key is served only when it reaches `AKLR_MIN_SPEEDUP` (1.05 by default).
- Workloads differing only in `any_size` axes share a key. The schema serves that key when at least one
  workload reaches the bar and none records failed accuracy. This covers all values of those axes within
  the contract, including a measured sibling below the speedup bar; there is no separate speedup floor
  for every sibling.
- The baseline is defined in the op's `baseline.py`. For ops in `aklr/plugins/aiter/`, it is usually the AITER op. For plugin
  ops, it is the original SGLang or vLLM code.

## End-to-end criterion: 2%

A plugin route replaces a function in SGLang or vLLM. CI checks the kernel, but it does not run the model. So you
measure the gain on the whole model and report it in the PR.

### When to report it

| PR | End-to-end data |
|---|---|
| Adds a route (`@sglang_route`, `@vllm_route` or `@sglang_call_route`) | required |
| Makes an existing route handle more cases, such as a new branch or a new serving configuration | required |
| Adds or changes kernels or workloads of an existing op or route | recommended, not required |
| Adds an op to `aklr/plugins/aiter/` | recommended, not required |

### What to report

Put this in the `End to end` section of the PR description:

- **Setup**: the model, the GPU type and count, and the workload (input and output lengths, concurrency).
- **Result**: run with this PR's ops turned off (`AKLR_DISABLE=<contract id>,...`) and turned on, with everything
  else the same. Give the throughput or latency of both, and the gain.
- **Commands**: the commands that start the server and run the benchmark.
