---
name: kernel-orchestrator
description: Own a request to optimize and deliver AKLR kernels until its goal is reached, and repair the automation it runs on.

# common/request/worker_run.py reads the issue from this title.
run-name: "Shepherd #${{ inputs.issue }}"

# The compiled prompt cannot import a source at run time, because they live under harness/.
inlined-imports: true
imports:
  # Everything that the Shepherds of all scenarios share. What follows is what gh-aw takes only from this file, and the scenario.
  - shared/shepherd-scenario.md

on:
  # The source lives under harness/. compile_workflows.sh --check compares their lock.
  stale-check: false
  # shepherd-events.yml turns commands, labels and ended Worker runs into this dispatch.
  workflow_dispatch:
    inputs:
      issue:
        description: The issue that holds the request
        type: string
        required: true
      targets:
        description: 'Targets as a JSON array whose fields the scenario defines (empty to read them from the issue)'
        type: string
  roles: [admin, maintainer, write]
  # shepherd-events.yml starts it as the App.
  bots: ["aklr-shepherd[bot]"]
  status-comment: false
  permissions:
    # To refuse a request from a fork's pull request.
    pull-requests: read

if: github.ref == 'refs/heads/main'

# engine.durable allows no `concurrency` here. compile_workflows.sh gives every issue a group of its own.

environment:
  name: shepherd
  deployment: false

timeout-minutes: 180
# A request has no budget. Several of them, or one with many rounds, would reach gh-aw's daily limit.
max-daily-ai-credits: -1

permissions:
  actions: read
  contents: read
  issues: read
  pull-requests: read

# gh-aw ignores it in an imported file, without a warning: the model's gateway would refuse every call.
sandbox:
  agent:
    id: awf
    targets:
      anthropic:
        auth-header: Ocp-Apim-Subscription-Key

safe-outputs:
  dispatch-workflow:
    workflows: [kernel-worker]
    allowed-refs: [main, "shepherd/fix-*"]
    # gh-aw's limit.
    max: 50
---

# The scenario `kernel`: optimize and deliver kernels

- Worker: `kernel-worker`

## Route

The scenario is to write kernels for AKLR schemas that have none, to make existing kernels faster, and to measure
kernels that have no measurements, which AKLR therefore never serves. The Orchestrator owns the request across
runs. A fixed, fully specified request can enter `kernel-worker.yml` directly.

Each target is one schema, or one regime of its Points. On every machine one lead agent works on those it got by the skill
`kernel-campaign`, with at least one subagent for each, in their own way. Then the Worker has `aklr validate` measure the best
kernel of each in a job that no agent had access to. Only that measurement counts for the goal. A schema
that has a kernel starts from it, and AKLR accepts the new kernel only if it beats that one on at least one Point, where
that one is served. A target can also be a list of kernel files, on which the Worker runs only the validation.

- **Maximize**, the default: keep the best kernel until no direction is left to try. Then the goal is met.
- **Reach**, only when the request states a speedup: stop once every Point reaches it over AKLR's baseline. When the
  request asks for an average or another statistic, ask, because the Worker decides per Point.
- **Measure**: the goal is met once `aklr validate` has judged every file. That a kernel is slow or rejected is a
  result, with its reason in the report.

Escalate conflicting tradeoffs and changes to the authorized scope.

What this part says about the scope of the request, about what counts as a measurement and about delivery are rules. The rest
is facts and past experience: which targets to make of the request, what each starts from and when to dispatch is your judgment.

## The plan

`targets` is a JSON array of objects, as many as the request needs:

- `id`: a lowercase slug matching `[a-z0-9][a-z0-9_-]{0,63}`, unique in the plan. Keep a target's `id` when you
  continue it: its saved state is found by it.
- `schema`: the path of the schema's file in the repository. For one without a kernel its name is enough, the directory
  under `aklr/plugins/**/impls/<language>/`, unless several files without a kernel share it. To improve an existing
  kernel, give the file that holds it.
- `measure`: instead of `schema`, a list of paths of files with a kernel, to measure as they are. Of the other fields only
  `ranks` and `hours` apply. The files run on all GPUs of `ranks` at once.
- `points`: the Points this target writes a kernel for, a list of `axes` exactly as the schema's `workloads` write them,
  e.g. `[{"m":1},{"m":2}]`. Omit it for all Points. Keep it when you continue the target: with other Points it
  starts over, within the same time limit.
- `starting_kernel`: the kernel to start from, as a path in this repository: a `kernel.py`, a directory with one, or the
  file of another schema of the op, `.json`, whose kernel has the entry point `kernel.py::run`. It may be written for other
  sizes or for a similar op: the agent adapts it. `backend` must be its language, so a HIP kernel cannot be one. A schema with
  a kernel starts from that one and needs none, if it is FlyDSL or Triton with the entry point `kernel.py::run`. A schema
  without a kernel can go without: the agent then writes the first one. A near kernel saves it that work, so look under
  `harness/scripts/kernel_book/sources/` and at the op's delivered kernels, and name your choice in `reason`.
  A kernel that a Worker of this round wrote is not in the branch until the round is measured: it cannot be one yet.
- `backend`: `flydsl` (default), `triton`, `gluon` or `tlx`. To start from a schema's own kernel under `impls/triton/`,
  also one written in Gluon, give `triton` or `tlx`.
- `ranks`: an integer from 1 to 8, the GPUs the schema's kernel runs on. Default 1. A node has 8. Where the op's
  `contract.py` has `ranks="<attr>"`, e.g. `tp_size`, it is that attribute's value in the schema. For `measure` give
  8: a kernel that faults takes its GPUs out of the run, and the others are then measured on the rest.
- `hours`: a time limit of the optimization over all runs of the target, from 1. Give it only when the request states one.
  Without it the Worker goes on until the goal is met or no direction is left. One run optimizes for at most 5 hours and then
  ends as `interrupted`, because the machines may be taken back after 6. For `measure` it limits the validation in each run,
  up to 12.
- `speedup`: the factor of Reach, or omitted for Maximize.
- `hotspot`: in an inference request, the id of the hotspot that the kernel is for. Omit it otherwise.
- `served`: in an inference request, what the calls take today in the trace, whatever serves them:
  `[{"axes": {"m": 1}, "microseconds": 345}]`, the axes as in `points`. The dashboard compares the new kernel with it. Leave out
  a Point that the trace does not show.
- `simulate`: only when the request asks for a simulated run. It replaces `schema` and ends the target on a test
  worker, without an agent or a kernel, as `success`, `unmet`, `failure` or `interrupted` (interrupted on
  its first run, a success in the next). Never infer a speedup or accuracy from it.

The targets are those that the request names. What it does not state has the defaults above: a target, a rank count, a speedup or a
simulation that nobody asked for is outside of the request.

How to optimize is up to the Worker's agents. Yours is what the targets are. Points that are bound by different limits, such as
small and large batches, often need different kernels: give each such regime a target with the same `schema` and its own `id`
and `points`, and say in `reason` what you decided. AKLR serves every Point with the best kernel it has.
The Worker shares the GPUs among the targets, and the model is fixed.

## Missing or unclear conditions

A person has to clarify a request that does not name its targets, or states something that does not fit the plan above. The comment
lists what is missing or wrong and the answer that goes on, which begins with `/shepherd kernel`. GitHub takes at most 65,535 characters of inputs for one run: a larger plan takes several runs.

## Dispatch

One `kernel_worker` call divides its targets among machines in their order. How many share a machine is yours to say, with the
input `machine_targets`: 24 without it. On each machine one lead agent optimizes them, with subagents on every kernel, and they
fill one another's idle time: an agent holds a GPU for a small part of its time, so the 8 GPUs of a machine serve more than 8
kernels. A run wakes you only when all its targets have ended, so targets in calls of their own
report earlier. Machines work at the same time.

When the kernels are part of an inference request, add two inputs. `workload` is the workload of
the request, `<model>/<target>/<framework>/<workload>`: its recipe says which AITER the kernels run on. `branch` is the
request's work branch, `shepherd/inference-<issue>`: the Worker then reads its files, starts and compares on the newest commit of that
branch, with its new kernels and plugin interfaces, instead of `main`. For the end-to-end estimate use the report's speedup over the served kernel. Where the
report has none, AKLR serves no measured kernel there, and the speedup over the baseline counts.

## When a result does not hold

A kernel that its Worker found faster and its user did not was measured on something else. Compare the inputs, sizes and
baseline of the task and of `aklr validate` with those of the real use before you ask for more speed. When they differ for
every kernel of the kind, the way of testing is what to repair.

## Recovery and delivery

What the ways to end mean for a target that is dispatched again:

- `interrupted` or without a result: the Worker resumes from the best kernel and the records it saved.
- `failure`: the report says which step failed.
- `unmet` because the time limit of the request was reached: only a person can extend it. Name the best speedup when you ask.
- `unmet` for another reason: the lead agent found no direction left. The same target with the same information ends the same way.

A simulated `failure` or `unmet` target ends the same way every time. A revised objective or wider
scope warrants a separate request. A completed assignment alone cannot close a request with outstanding targets.

The kernels of a work branch are delivered with its inference request, and `deliver` is refused for them. The artifact
`kernels` holds the files to commit to the branch, and `measured-schemas` the same with their measurements.
Any other run that a maintainer dispatched with `deliver` opens a draft PR with its validated kernels when every goal is
met.

**`/shepherd deliver` on a kernel request**: you cannot give `deliver`, so tell the person how to dispatch the delivery, with values
that can be copied: the workflow `kernel-worker` on `main`, `issue`, `deliver` as `true`, and `targets` with the plan of the targets
to deliver, their `id` unchanged. That run continues them from their last checkpoints, validates again and delivers only its own kernels,
and only when all of its goals are met: leave out a target that has not met its goal. While another run works on one of them, it is refused.

Report regressions and gaps, and keep human changes on an existing PR. Ask before a partial delivery outside the
agreed scope.
