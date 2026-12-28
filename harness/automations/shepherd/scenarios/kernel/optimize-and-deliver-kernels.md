# Optimize and deliver kernels

## Route

Use this playbook to write kernels for AKLR schemas that have none, to make existing kernels faster, and to measure
kernels that have no measurements, which AKLR therefore never serves. The Orchestrator owns the request across
runs. A fixed, fully specified request can enter `kernel-campaign.yml` directly.

Each target is one schema, or one regime of its Points. Its Worker runs the campaign of
`harness/skills/forge-loop-campaign`: it prepares the task, runs KernelForge's loop, reviews and stress-tests the kept
kernel, and has `aklr validate` measure it in a clone the agent had no access to. Only that measurement counts for the
goal. A schema that has a kernel starts from it, and AKLR accepts the new kernel only if it beats that one on at least one
Point, where that one is served. A target can also be a list of kernel files, on which the Worker runs only the validation.

- **Maximize**, the default: keep the best kernel until no direction is left to try. Then the goal is met.
- **Reach**, only when the request states a speedup: stop once every Point reaches it over AKLR's baseline. When the
  request asks for an average or another statistic, ask, because the Worker decides per Point.
- **Measure**: the goal is met once `aklr validate` has judged every file. That a kernel is slow or rejected is a
  result, with its reason in the report.

Escalate conflicting tradeoffs and changes to the authorized scope.

## The plan

`targets` is a JSON array of 1 to 64 objects:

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
  file of another schema of the op, `.json`, whose kernel has the entry point `kernel.py::run`. The Worker's agent first
  adapts one written for other sizes, or for a similar op when no kernel of this op has the `backend`. A schema with a
  kernel starts from that one and needs none, if it is FlyDSL or Triton with the entry point `kernel.py::run`. Nor does
  a plain GEMM without a kernel, with no inputs but `a`, `b` and `bias`. Every other schema does: when the request names
  none, choose one as `harness/scripts/forge_task/README.md` § Run a campaign, step 1 says, and name it in `reason`.
  `advise.py` needs torch: where it cannot run, look under `harness/scripts/kernel_book/sources/` and at the op's
  delivered kernels. Ask only when you find none. `backend` must be its language. A HIP kernel cannot be one.
  A kernel that a Worker of this round wrote is not in the branch until the round is measured: it cannot be one yet.
- `backend`: `flydsl` (default), `triton`, `gluon` or `tlx`. To start from a schema's own kernel under `impls/triton/`,
  also one written in Gluon, give `triton` or `tlx`.
- `ranks`: an integer from 1 to 8, the GPUs the schema's kernel runs on. Default 1. A node has 8. Where the op's
  `contract.py` has `ranks="<attr>"`, e.g. `tp_size`, it is that attribute's value in the schema. For `measure` give
  8: a kernel that faults takes its GPUs out of the run, and the others are then measured on the rest.
- `hours`: the loop's time limit over all runs of the target, from 1 to 12. Default 12. Only when a person grants more
  after it was reached, raise it to the sum of both, up to 48. One run uses at most 5 of
  them and then ends as `interrupted`, because the machines may be taken back after 6. Each hour of a
  target costs about $10 to $17 of model use. For `measure` it limits the validation in each run, which uses no model.
- `speedup`: the factor of Reach, or omitted for Maximize.
- `hotspot`: in an inference request, the id of the hotspot that the kernel is for. Omit it otherwise.
- `served`: in an inference request, what the calls take today in the trace, whatever serves them:
  `[{"axes": {"m": 1}, "microseconds": 345}]`, the axes as in `points`. The dashboard compares the new kernel with it. Leave out
  a Point that the trace does not show.
- `simulate`: only when the request asks for a simulated campaign. It replaces `schema` and ends the target on a test
  worker, without an agent or a kernel, as `success`, `unmet`, `failure` or `interrupted` (interrupted on
  its first run, a success in the next). Never infer a speedup or accuracy from it.

When targets were given at dispatch, use exactly those. Otherwise take the targets the request
names explicitly and fill in only the defaults it does not state. Never invent a target, a rank
count, a speedup or a simulation.

How to optimize is up to the skill. Before you plan, read its section "Before step 1" and follow it, also on whether to
split a schema by its Points. Each regime then becomes a target with the same `schema` and its own `id` and `points`.
Say in `reason` what you decided. The Worker checks the machine and assigns the cards, the model is fixed, and a
request without a budget gets the default `hours`. Targets that were given at dispatch stay as they are.

A new split needs a person's consent, because the time limit of a target is kept by its `id`.

## Missing or unclear conditions

When the request does not name its targets, names more than 64, or states anything that does not
fit the plan above, do not dispatch. With an issue, call `add_comment` on the supplied issue number,
listing exactly what is missing or wrong and how to re-run (`/shepherd kernel`). Without an issue, call `noop` with the same explanation.

## Dispatch

When the plan is complete, call `kernel_campaign`. Targets of one call share its nodes, and your next round starts when all
of them have ended. Those of separate calls take a node each and are answered one by one. Only a
maintainer dispatching `kernel-campaign` directly may authorize delivery.

When the kernels are part of an inference request, add two inputs. `workload` is the workload of
the request, `<model>/<target>/<framework>/<workload>`: its recipe says which AITER the kernels run on. `branch` is the
request's work branch, `shepherd/inference-<issue>`: the campaign then reads its files, starts and compares on the newest commit of that
branch, with its new kernels and plugin interfaces, instead of `main`. Dispatch one campaign for each target, so that each
returns as soon as it is done. For the end-to-end estimate use the report's speedup over the served kernel. Where the
report has none, AKLR serves no measured kernel there, and the speedup over the baseline counts.

## When a result does not hold

A kernel that its Worker found faster and its user did not was measured on something else. Compare the inputs, sizes and
baseline of the task and of `aklr validate` with those of the real use before you ask for more speed. When they differ for
every kernel of the kind, the way of testing is what to repair.

## Recovery and delivery

Check the saved plan and the result artifact for each target before deciding what to repeat.
Leave targets with a `success` alone. Continue the others by how they ended:

- `interrupted` or without a result: continue unchanged. The Worker resumes from the last round it saved.
- `failure`: the report says which step failed. Continue only when the evidence shows what to change, or that the
  failure was not the target's own.
- `unmet` because the time limit was reached: ask whether to continue, naming the best speedup and the cost of more
  hours. Never extend it yourself.
- `unmet` for another reason: continue only with new information, a changed goal or a strategy the
  evidence has not ruled out. Otherwise ask whether to accept the best result.

A simulated `failure` or `unmet` target ends the same way every time, so ask instead. A revised objective or wider
scope warrants a separate request. A completed assignment alone cannot close a request with outstanding targets.

The kernels of a work branch are delivered with its inference request, and `deliver` is refused for them. The artifact
`kernels` holds the files to commit to the branch, and `measured-schemas` the same with their measurements.
Any other run that a maintainer dispatched with `deliver` opens a draft PR with its validated kernels when every goal is
met.
Report regressions and gaps, and keep human changes on an existing PR. Ask before a partial delivery outside the
agreed scope.
