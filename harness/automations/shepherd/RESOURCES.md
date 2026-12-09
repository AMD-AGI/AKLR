---

mode: run
execution:
  state_dir: /var/tmp/shepherd/state
  work_dir: /var/tmp/shepherd/work
job:
  account: amd-hyperloom
  qos: amd-hyperloom-qos
  partition: amd-spur-v2
  image_key: aiter_image
  resources: {cpus: 64, memory: 512G, gpus: "mi355x:8"}
  overhead_minutes: 240
  queue_minutes: 60
  node_minutes: 720
  idle_minutes: 30
  watch_minutes: 50
  model_secret: shepherd-model
  poll_seconds: 60
runtime:
  hyperloom_sha: 7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd
  claude_version: 2.1.317
  effort: high
limits:
  campaigns_per_batch: 8
  batch_hours: 7
  queued_batches: 2
  max_nodes: 1
  node_hours: 48
  doctor_retries: 2
  max_open_prs: 32
  attempts_per_target: 2
request:
  loop_hours: {default: 2, min: 1.5, max: 6}
  max_batches: {default: 1, keep_going: 3, max: 20}
  models: [claude-opus-5-5]
  backends: [flydsl, triton]
publication:
  ci_gpu_label: ci:gpu
release:
  anchor: 2026-12-18
---

# A batch's resources

A request holds one node of a spur cluster, a whole GPU node, and its batches run on it one after another, one
campaign per card. The node's workflow (`.github/workflows/shepherd-spur.yml`) does both with
`scripts/shepherd.py node`, over SSH at the cluster's login node (`scripts/spur.py`), from the specs the
playbook's agent asked for and the values of the front matter above. No agent chooses any of them, and none
reaches the cluster: the node's job is the only one that holds the SSH key, and that key runs one program
there, `scripts/spur_gate.py`, whatever it asks. This file says where each value comes from; a change to it
is a change to the front matter.

## The values

`scripts/shepherd.py` reads the front matter: it makes every node and batch from `job` and `runtime`, and
enforces `limits`, `request` and `publication`. The sections below say where the values of `job` and the limits
of a node and a batch come from; the others are:

| Value | What it is |
|---|---|
| `mode` | run: create batches and open draft PRs. observe, drain: no new batch; the agents still plan, and batches already queued are harvested. |
| `execution.state_dir` | The request records, on the runner's local disk. Only shepherd.py writes them. |
| `execution.work_dir` | `inbox/<run>/` and what a batch returned, `batches/<batch>/`: a step of the agent's job copies both to where the agent reads. |
| `runtime` | What a batch installs. The baseline AITER is stack.json's at the batch's main commit; FlyDSL is what the image and that AITER leave. |
| `runtime.hyperloom_sha` | KernelForge: Hyperloom's AKLR branch. |
| `runtime.effort` | The reasoning effort of KernelForge's agents. |
| `limits` | Physical guards, checked when a batch is recorded. There is no money budget: a request states its own, if any. |
| `limits.doctor_retries` | Per request: stops the doctor may lift before the owner is asked. |
| `limits.max_open_prs` | Open shepherd pull requests over all requests. |
| `limits.attempts_per_target` | Per request: campaigns on one target that ran their loop. |
| `request` | What a request may choose, and what it gets when it does not say. |
| `request.loop_hours` | min: a loop surveys for some 45 minutes before its first round of some 20; a shorter one runs none. |
| `request.max_batches` | keep_going: for "keep optimizing" with no count; then the owner is asked. |
| `request.models` | The first is the default. |
| `request.backends` | Schema languages forge_task can drive. |
| `publication.ci_gpu_label` | Put on each pull request shepherd opens, to run its GPU CI. null: none. |
| `release.anchor` | The first release day, of any weekday (now a Friday); every release day after it is a whole number of 14 days later, and a release pull request is opened on the day before each. The timer of `workflows/fortnightly-release.md` fires on the weekday before the anchor's and is written there by hand: an anchor moved to another weekday needs that `cron` edited and the locks compiled again in the same change, or no release pull request opens. `harness/tests/shepherd/test_workflows.py` fails when the two disagree. No test ties the stack upgrade's timer (`workflows/fortnightly-stack-upgrade.md`, Monday) to the anchor: with a Friday anchor it looks upstream four days ahead of a release day, and an anchor moved to a Monday or a Tuesday leaves it none or one, so move that `cron` too, and the `cron` `test_workflows.py` expects of it. `scripts/release.py` reads it and nothing else of this file: the release and the stack upgrade do not follow `mode`, and are stopped by disabling their workflows. |

A request never changes this file; a change to it is reviewed by its code owners. Never write host names,
usernames or credentials here.

## The node

The node's job hands the gate `node shp-r<issue>` and this JSON:

| Field | Value |
|---|---|
| `account`, `qos`, `partition` | `job.account`, `job.qos`, `job.partition`, see [Account](#account) |
| `resources` | `job.resources`, see [Resources](#resources) |
| `minutes` | `job.node_minutes`: spur's time limit of the node |
| `pending_minutes` | `job.queue_minutes + 15`: spur cancels a node still pending then |
| `idle_minutes` | `job.idle_minutes`: a node with nothing queued for this long ends itself |

The gate writes the request's folder, `~/.shepherd/requests/shp-r<issue>/`, and submits one `spur submit` of
one node, unless the request has one that waits or runs. The node runs the request's queued batches in the
order they were queued, each in a container of its own, and skips one that has ended. The folder's `work/` is
mounted in every one of them: what the first batch installed, and each campaign's clone, task and loop
rounds, are there for the next batch and for the next node. Three things end a node, none of them an agent:
spur at `minutes`, the node itself after `idle_minutes` with nothing queued, and the node's job when the
request has nothing more to run (`release`; `drop` also removes the folder, for a request that is closed or
stopped).

A request's nodes follow one another. When spur ends a node at its time limit, or it ended idle, while batches
are queued, the node's job takes the next one without asking anybody: a batch that had finished is not run
again, and the one that was interrupted is, each campaign of it from where it was (`campaign_io.py begin`): its
loop goes on from the last round it wrote. A node that ended any other way stops the request for the doctor
(`needs-doctor`). `limits.node_hours` is how long a request holds nodes, one after another, before its batches
are ended and its owner is asked. It counts the time a node ran the request's batches, and starts over when the
owner labels the issue again.

## The job

For each batch the node's job hands the gate `create <name>` and this JSON:

| Field | Value |
|---|---|
| `name` | `shp-<batch>-<run>-<attempt>`, the batch being `<issue>-b<n>` and the run the workflow run that creates it. The gate refuses a name it has: a batch is never two jobs, and the name is never an earlier one, even of a request whose record was lost |
| `request` | `shp-r<issue>`: the node whose queue the batch joins |
| `image` | the [image](#image) |
| `model_secret` | `job.model_secret`, see [Model access](#model-access) |
| `entry` | the [entry point](#entry-point) |
| `env` | the [environment](#environment) |

The gate takes nothing else, and refuses a value that is not of its kind: an image without a digest, a word
spur would read as an option. It writes the batch's folder, `~/.shepherd/batches/<name>/`, and adds the batch
to the request's queue; the node runs the image with its GPUs, the environment, the entry point, the
request's `work/` and the model's secret mounted read-only. The node's job looks at the batch every
`job.poll_seconds`, one run of the workflow for `job.watch_minutes` and then the next; when its worker has
ended it unpacks what the worker returned to `<execution.work_dir>/batches/<batch>/` and has the gate remove
the batch. `limits.queued_batches` is how many batches of a request are at the gate at once: one that runs
and one behind it, so the node does not wait for the agent that judges the first.

## Account

`job.account`, `job.qos` and `job.partition` are what the cluster's user the SSH key belongs to submits
with. The account runs one node at a time, so `limits.max_nodes` is 1 and a second request waits
for the first one's node. A request stopped for the doctor or its owner counts only while it holds a
node, and no longer than spur lets a node live (`job.node_minutes` after its wait in the queue). Once let
go on, it waits for the node another request took meanwhile: its node's job ends, the job that lets a
node go starts the foreman, and the foreman's last job starts the node's job again once a node is free. When the partition has no free node spur keeps the node pending,
for `job.queue_minutes` at most. A node spur refuses stops the request for the doctor, with spur's reason.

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
`job.overhead_minutes` (install, prepare, finalize, checks), and at most `limits.batch_hours`. It counts from
the batch's start on a node, and starts over on the next node when the first was lost: a campaign's loop does
not, it is given what is left of its `loop_hours`. `job.node_minutes` is above `limits.batch_hours`, so a batch
fits one node's time, and under the QOS's longest job. One run of the node's workflow waits `job.watch_minutes`,
under the hour its App token lasts, and its `jobs.node.timeout-minutes` is above that
(`harness/tests/shepherd/test_shepherd.py` holds both there). A batch still running 30 minutes past its limit is
ended by the node's job, and the request is the doctor's.

## Model access

A batch calls the model itself. Its key never passes through a workflow or a job's files: it is in a folder
of the cluster's user, `~/.shepherd/secrets/<job.model_secret>/`, which the job mounts read-only in the
container under `/etc/secrets/<job.model_secret>/` ([README](README.md#enable-it) says how to make it). While
`job.model_secret` is empty no batch is taken, and the gate submits no job whose secret it has not: the owner
reads why.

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
| `SHEPHERD_IMAGE` | the [image](#image): what the request's first batch installed is kept while it is the same |
| `TIMEOUT_MINUTES` | the [time limit](#time-limit) |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort` |

No other name, and no key or token under any name.

## What a batch returns

The job's entry point checks out the workflow's commit and runs `scripts/campaign-runner/entrypoint.sh`, which
installs nothing itself: it puts the folder at `$INPUT` with `specs.json` (from the job's
`SHEPHERD_SPECS`), takes the model's key from the secret the cluster mounts, and runs `run_campaigns.sh`. That leaves
`$OUTPUT/batch.json` (`{"stage": "campaigns"}` once its setup passed) and `$OUTPUT/<campaign id>/result.json`
with at least `stage` (`started`, `prepare`, `loop`, `finalize`, `validated`) and `changed_files`.

A container has no way to hand over a file, so `$OUTPUT` rides its job's log, which is all the node's job reads of it:

| Line | |
|---|---|
| `step \| ...` | what `run_campaigns.sh` printed |
| `SHEPHERD_DATA <base64>` | `$OUTPUT` as a tar.gz, in order |
| `SHEPHERD_DONE <exit code> <lines> <sha256>` | the output is whole: that many `SHEPHERD_DATA` lines, with this checksum |
| `SHEPHERD_ERROR <text>` | the container could not start the batch or return its output |

The job rebuilds `$OUTPUT` from the log (`campaign_io.py unpack`, which refuses one whose lines or checksum
do not match) into `<execution.work_dir>/batches/<batch>/` on the runner, kept three days, and deletes the
batch at the gate. The next playbook run's `handover` copies that folder beside the agent's inbox.

What a campaign writes while it runs (its clone, its task, the loop's rounds) is in the request's folder on the
cluster, which every node of the request mounts. `campaign_io.py begin` reads there where a campaign goes on:
from its prepare, from its agent (told that it was started before, and how long its loop has run), from its
checks, or not at all when it is done.
