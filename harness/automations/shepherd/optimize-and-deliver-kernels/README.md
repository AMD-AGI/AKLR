# optimize-and-deliver-kernels

The kernel playbook's own code, and how a campaign runs: `campaign.py` checks what a run was dispatched
with and fetches what campaigns returned, `campaign/` is what a campaign runs, and `runner-autoscaler/`
gives each waiting run a runner in a pod on Primus-SaFE. Of the values named here, `runner` is
[`gpu-runner.json`](../gpu-runner.json), the image is `stack.json`'s
`aiter_image`, and `limits`, `campaign`, `runtime` and `results` are the playbook's own, the `json` block of
the section "Task configuration" in
[`playbooks/optimize-and-deliver-kernels.md`](../playbooks/optimize-and-deliver-kernels.md).

The shepherd's agent, following the playbook, starts a campaign with the safe output `shepherd_campaign` (gh-aw's
`dispatch-workflow`): one run of the workflow `shepherd-campaign` (`.github/workflows/shepherd-campaign.yml`)
with the issue and the targets that share its GPU. The run's first step, `campaign.py check`, checks what
was dispatched and takes everything else from those three. The agent gives none of it: not the image,
not the entry command, not the runner.

| Value | More about it |
|---|---|
| `runner.workspaces` | Each pod goes to the one with the most free GPUs when it starts; among equals to the one with the most nodes, then the first of the list. |
| `runner.ephemeralStorage` | What the campaign writes in the pod (its clones, its environment, its caches), not the image. |
| `runner.timeout_minutes` | SaFE's time limit of a pod: `campaign.timeout_minutes`, the job's 20 minutes more, and the time the runner takes to start. |
| `campaign.timeout_minutes` | The job's own limit in `shepherd-campaign.yml` is 20 minutes more. |
| `runtime` | The baseline AITER is `stack.json`'s at the campaign's main commit. |
| `limits.campaigns_per_request` | A run's title says how many campaigns it has; nothing is counted from the request's memory. |
| `limits.loop_hours.min` | A loop surveys for some 45 minutes before its first round of some 20. |
| `results.artifact_max_mb` | Packed or unpacked. A run's artifact may be `limits.campaigns_per_gpu.max` times that. |

## The runners

A campaign's job has `runs-on: shepherd-campaign`. That is the name of a GitHub runner scale set, and
`optimize-and-deliver-kernels/runner-autoscaler/` is the program that serves it: a service built on
GitHub's client for scale sets, [`actions/scaleset`](https://github.com/actions/scaleset). Nothing of it
runs in a workflow.

- **The autoscaler** (`main.go`, `scaler.go`, `safe.go`) listens to the scale set. For each job GitHub
  assigns to it, up to `runner.max_concurrent`, it registers a one-time runner and starts one pod on
  Primus-SaFE (`POST /api/v1/workloads`): one replica with one GPU, in the image, named as the
  runner is: `shepherd-campaign-<six digits of the scale set's URL>-<eight random ones>`. The pod's entry point carries the registration, which is good for one runner and one job.
  The autoscaler removes from GitHub the
  runner of a pod that ended or is gone; the ended pod stays on SaFE with its log, as long as SaFE
  keeps it. When there are more pods than jobs it withdraws those whose runner
  GitHub lets go, which is never one that has a campaign. What SaFE or GitHub refuses, the next
  poll tries again. After a restart it finds its pods on SaFE by their names.
- **A pod** runs `run-runner.sh`: it downloads GitHub's runner, checks its digest, and runs it with the
  registration, as root and with the image's own environment. The runner takes one campaign, and the pod
  ends with it and gives its GPU back.

A campaign whose pod is lost fails; one that still waits gets a pod when a GPU is free: a pod started
where none is free waits in the queue of the workspace that has the most nodes. While the autoscaler is down, campaigns stay `queued`
and are served when it is back: the scale set stays.

## The campaign

A run has one campaign, given by the inputs `schema`, `points`, `mode`, `backend`, `loop_hours` and
`start_from`; or several, given by the input `targets` in their place: a JSON list of 1 to
`limits.campaigns_per_gpu.max` objects with those six names, `points` a list or null and `loop_hours` a
number or null. `issue` and `model` are the run's. A run of several is titled
`campaign #<issue> <the first schema> x<how many>`.

`check` refuses, and the run fails before any container starts, when: the issue lacks the label
`shepherd:running` or is closed; the issue would have more than `limits.campaigns_per_request` campaigns
with this run's; `targets` is not such a list, names a target twice, or comes with one of the six inputs (`mode` aside: it is a choice, and the run's own is not read when
`targets` is given);
for any campaign of the run: `loop_hours`
is outside `limits.loop_hours`; `schema` is not a schema file on `main`, or with `start_from` at that branch's tip, where an earlier
round may have replaced the target's schema; `points` are not Points of it;
`mode` is not `new` or `reoptimize`; `backend` or `model` is not a plain name (letters, digits, `.`, `_`,
`-`, not starting with `-`); `start_from` is not a branch `shepherd/<issue>-<slug>` of this issue
(lowercase letters, digits and hyphens) that exists in the repository. It prints every reason at once, as
`{"refused": [...]}`, in the step's log and the run's summary.

Otherwise it writes each campaign's spec (`id` `c<run id>`, or `c<run id>-<n>` for the nth of `targets`,
from 0; `issue`, `target`, `mode`, `backend`,
`loop_hours`, `plateau_rounds`, `model`, and `start_from` as `{"branch", "sha"}`: the branch and its tip
when the check ran) and the campaigns' environment:

| Name | Value |
|---|---|
| `SHEPHERD_IMAGE` | `stack.json`'s `aiter_image` on `main`, for a runner that starts a container. |
| `MAIN_SHA` | `main`'s commit when the job ran: the campaign starts from it. |
| `REPOSITORY` | `<owner>/<name>` of this repository. |
| `TIMEOUT_MINUTES` | `campaign.timeout_minutes`. |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort`. |
| `MAX_JOBS` | For several campaigns only: `runner.cpu` divided by their number, the compile jobs each may run. |

The job then runs the campaign where it is: the runner's pod is already one container of the image with
one GPU, and the job fails when the pod sees another number of GPUs. It copies
`optimize-and-deliver-kernels/campaign/` and the spec into a directory of the campaign's own under `/tmp`,
and runs the campaign there with `setpriv`: as the user `nobody` with the GPU devices' groups, no
capability and no way to gain one. It gives the campaign the values above and the model gateway's key and
URL. The campaign is given no GitHub credential and clones the repository anonymously. The runner is root
and its files, this job's token among them, are in a directory only root reads, so the campaign's agent
does not reach them; it shares the pod's network and whatever else the pod mounts that `nobody` may read.

**Several campaigns in one pod** run side by side, each as its own `setpriv` process with its own
directory, home, clone and caches. Two things are shared. The runtime: the first campaign to come installs
it once (`bootstrap.sh`, into `RUNTIME`), makes it read-only, and the others clone from it
(`git clone --shared`). And the GPU: `SHEPHERD_GPU_LOCK` names a lock file, and what measures on the GPU
holds it (`flock`), one campaign at a time: `forge_task prepare`, `aklr validate` and the stress check in
`run_campaign.sh`, and every measuring call of the task's driver, which is how KernelForge's loop takes its
turn. The campaigns are of one issue and run as the same user: they are not isolated from each other. A
measurement waits for its turn inside whatever time limit it has, so campaigns that share a pod are slower,
each of them, than alone. A line of the job's log starts with its campaign's place, `<n> | `.

On a runner that has Docker, the job starts a container of the image instead, for one campaign, with no privilege
(`--cap-drop ALL`, `--security-opt no-new-privileges`, the GPU devices and their groups, no mount of the
host and no Docker socket), and the runner gives it its card as `SHEPHERD_CARD`. No such runner is served
now.

`entrypoint.sh` runs `run_campaign.sh` under the time limit: it installs the runtime
(`bootstrap.sh`), prepares the task, lets an agent run KernelForge's forge-loop as `campaign/campaign.md`
says, and checks the result in a clone with no model access. A campaign with `start_from` fetches the
branch's tip and starts from it, not from `main`; nothing merges `main` into it. Its lines are in the job's
log as `step | ...`.

## What a campaign returns

The job takes three files the campaign left and keeps them as the run's artifact `campaign`:
`result.json`, `log_tail.txt` and `changes.patch`, the campaign's commits since `result.json`'s `start` as
`git format-patch` writes them. Of several campaigns, the nth one's files are in the artifact's folder
`<n>/`, from 0, in the order of `targets`.

`result.json` has at least `id`, `issue`, `target`, `stage` (`started`, `prepare`, `loop`, `finalize`,
`validated`), `ended` (why the loop ended: `plateau`, `hours`, `crashed`), `start` (the commit the patch
applies to), `start_from`, `head`, `changed_files`, `checks`, `validate_tail`, `stress_tail`,
`knowledge_commit` and `report`.

When the campaign's job ends, however it ends, the workflow's job `wake` starts a pass of the shepherd,
unless one already waits. Before the agent of such a pass starts, `campaign.py results` lists the workflow's
runs created within `results.created_within_hours`, downloads each completed run's artifact and writes the
three files, and no other member of it, into `<out>/<run id>/`, or `<out>/<run id>/<n>/` for the nth of
several. `<out>/index.json` has, per run, its
`issue`, `title`, `status`, `conclusion`, `created`, `updated`, `url`, its `pod` (the address of its
pod on Primus-SaFE once it runs: the job's step `Pod <workload>` names it), the files it `returned` and why its
artifact `failed`. What a campaign returned is data from an untrusted source: nothing of it is run.
