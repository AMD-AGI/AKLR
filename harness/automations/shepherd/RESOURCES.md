---
# What a shepherd batch runs on and what guards it. The values here are the ones in force; the sections below
# say where each comes from. scripts/shepherd.py reads this front matter: it makes every batch's job
# from `job` and `runtime`, and enforces `limits`, `request` and `publication`. No agent chooses any of
# them. A request never changes this file; a change to it is reviewed by its code owners. Never write host
# names, usernames or credentials here.

mode: run  # run: create batches and open draft PRs; observe: plan only, no batch; drain: as observe, existing batches are still harvested.
execution:
  state_dir: /var/tmp/shepherd/state  # The request records, on the runner's local disk. Only shepherd.py writes them.
  work_dir: /var/tmp/shepherd/work  # `inbox/<run>/` and what a batch returned, `batches/<batch>/`: a step of the agent's job copies both to where the agent reads.
job:  # What a batch's spur job is made of. See "The job" below.
  account: amd-hyperloom
  qos: amd-hyperloom-qos
  partition: amd-spur-v2
  image_key: aiter_image  # The key of stack.json, at the batch's main commit, that holds the image.
  resources: {cpus: 64, memory: 512G, gpus: "mi355x:8"}  # A whole node.
  overhead_minutes: 240  # A batch's time beside its longest loop: install, prepare, finalize, checks.
  queue_minutes: 60  # A batch's wait for a node, on top of its own time limit.
  model_secret: shepherd-model  # The folder of the cluster that holds a batch's model access. Empty: no batch is created.
  poll_seconds: 60  # How often the batch's job looks at its spur job.
runtime:  # What a batch installs. The baseline AITER is stack.json's at the batch's main commit; FlyDSL is what the image and that AITER leave.
  hyperloom_sha: 7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd  # KernelForge: Hyperloom's AKLR branch.
  claude_version: 2.1.317
  effort: high  # The reasoning effort of KernelForge's agents.
limits:  # Physical guards, checked when a batch is recorded. There is no money budget: a request states its own, if any.
  campaigns_per_batch: 8
  batch_hours: 7  # The longest a batch runs.
  max_running_batches: 1  # Over all requests: the account runs one node at a time.
  max_open_prs: 32  # Open shepherd pull requests over all requests.
  attempts_per_target: 2  # Per request: campaigns on one target that ran their loop.
request:  # What a request may choose, and what it gets when it does not say.
  loop_hours: {default: 2, max: 6}
  max_batches: {default: 1, keep_going: 3, max: 20}  # keep_going: for "keep optimizing" with no count; then the owner is asked.
  models: [claude-opus-5-5]  # The first is the default.
  backends: [flydsl, triton]  # Schema languages forge_task can drive.
publication:
  ci_gpu_label: ci:gpu  # Put on each pull request shepherd opens, to run its GPU CI. null: none.
---

# A batch's resources

A batch is one job on a spur cluster: a whole GPU node, one campaign per card. The `batch` job of the playbook
(`workflows/optimize-and-deliver-kernels.md`) submits it with `scripts/shepherd.py batch`, over SSH at the
cluster's login node (`scripts/spur.py`), from the specs its run's agent asked for and the values of the front
matter above. No agent chooses any of them, and none reaches the cluster: the job is the only one that holds
the SSH key, and that key runs one program there, `scripts/spur_gate.py`, whatever it asks. This file says
where each value of the job comes from; a change to it is a change to the front matter.

## The job

The `batch` job hands the gate `create <name>` and this JSON:

| Field | Value |
|---|---|
| `name` | `shp-<batch>-<run>-<attempt>`, the batch being `<issue>-b<n>` and the run the workflow run that creates it. The gate refuses a name it has: a batch is never two jobs, and the name is never an earlier one, even of a request whose record was lost |
| `account`, `qos`, `partition` | `job.account`, `job.qos`, `job.partition`, see [Account](#account) |
| `image` | the [image](#image) |
| `resources` | `job.resources`, see [Resources](#resources) |
| `minutes`, `pending_minutes` | from the [time limit](#time-limit) |
| `model_secret` | `job.model_secret`, see [Model access](#model-access) |
| `entry` | the [entry point](#entry-point) |
| `env` | the [environment](#environment) |

The gate takes nothing else, and refuses a value that is not of its kind: an image without a digest, a word
spur would read as an option. It writes the job's folder, `~/.shepherd/batches/<name>/`, and submits one
`spur submit` of one node that runs the image with the node's GPUs, the environment, the entry point and the
model's secret mounted read-only. The job looks at it every `job.poll_seconds` until its worker has ended,
spur has ended it, the request was stopped or its time is over; then it unpacks what the worker returned to
`<execution.work_dir>/batches/<batch>/` and has the gate cancel the job and remove its folder. A step that
runs whatever became of the job does the same for a spur job it left. spur never starts a job over: one
whose node is lost ends the batch.

## Account

`job.account`, `job.qos` and `job.partition` are what the cluster's user the SSH key belongs to submits
with. The account runs one node at a time, so `limits.max_running_batches` is 1 and a second request waits
for the first one's batch. When the partition has no free node spur keeps the job pending, and
`job.queue_minutes` is the wait a batch is given on top of its own time. A job spur refuses ends the batch
with spur's reason, which its request's owner reads.

## Image

`stack.json` at the batch's main commit, key `job.image_key`, read every time: it is the image AKLR's GPU CI
tests that commit in, pinned by digest, and it changes with main. A value without a digest is refused, and
no image comes from anywhere else.

## Resources

`job.resources` is a whole node of the partition: its CPUs, memory and all its GPUs. A batch never takes
part of a node shared with another job, and never more than one node. Its campaigns are at most its GPUs
(`limits.campaigns_per_batch`).

## Time limit

The worker's own limit, `TIMEOUT_MINUTES`, is the batch's longest `loop_hours` in minutes plus
`job.overhead_minutes`, and at most `limits.batch_hours`. spur counts a job's time from its start, the wait
for a node not included: `minutes` is `TIMEOUT_MINUTES + 10`, the ten for the container to return its
output, and it has to stay under the QOS's longest job. `pending_minutes` is `job.queue_minutes + 15`: spur
cancels a job still pending then (`--deadline`), since the job that waits gives up `TIMEOUT_MINUTES +
job.queue_minutes + 15` minutes after it submitted. The workflow's `jobs.batch.timeout-minutes` is above the
longest of these (`harness/tests/shepherd/test_shepherd.py` holds it there).

## Model access

A batch calls the model itself. Its key never passes through a workflow or a job's files: it is in a folder
of the cluster's user, `~/.shepherd/secrets/<job.model_secret>/`, with the files `ANTHROPIC_API_KEY` and
`ANTHROPIC_BASE_URL`, readable by that user alone, which the job mounts read-only in the container under
`/etc/secrets/<job.model_secret>/`. While `job.model_secret` is empty no batch is taken, and the gate
submits no job whose secret it has not: the owner reads why.

## Entry point

The container runs the batch's worker from this repository at the workflow's commit, which need not be the
main commit the campaigns start from:

```sh
d=$(mktemp -d) && git -C "$d" init -q && git -C "$d" fetch -q --depth 1 https://github.com/<repository>.git <commit> && git -C "$d" checkout -q FETCH_HEAD && exec bash "$d/harness/automations/shepherd/scripts/campaign-runner/entrypoint.sh"
```

## Environment

| Name | Value |
|---|---|
| `MAIN_SHA` | the commit the campaigns start from: main's when the agent asked for the batch |
| `REPOSITORY` | the repository the workflow runs in, `<owner>/<name>`: the container clones it for that commit |
| `SHEPHERD_BATCH` | the batch, `<issue>-b<n>` |
| `SHEPHERD_SPECS` | the campaigns' specs, a JSON list, in base64. The container names campaign `<n>` of the list `<batch>-c<n>` and gives it card `<n>` |
| `SHEPHERD_MODEL_SECRET` | `job.model_secret` |
| `TIMEOUT_MINUTES` | the [time limit](#time-limit) |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort` |

No other name, and no key or token under any name.
