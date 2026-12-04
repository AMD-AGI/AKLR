---
# What a shepherd batch runs on and what guards it. The values here are the defaults and the names that exist;
# the sections below say how each is chosen and where it comes from. scripts/shepherd.py reads this front
# matter and enforces `limits`, `request` and `publication`; scripts/batch_workload.py computes a batch's
# workload from `workload` and `runtime`, and the workflow's agent chooses only the workspace, as the text
# below says. A request never changes this file; a change to it is reviewed by its code owners. Never write
# host names, usernames or credentials here.

mode: run  # run: create batches and open draft PRs; observe: plan only, no batch; drain: as observe, existing batches are still harvested.
execution:
  state_dir: /var/tmp/shepherd/state  # The request records, on the runner's local disk. Only shepherd.py writes them.
  work_dir: /var/tmp/shepherd/work  # `inbox/<run>/`, which a step of the agent's job copies to where the agent reads.
workload:  # What `workload_create` takes for a batch. See "The workload" below.
  kind: Deployment
  priority: 1  # CI's medium, a pull request's: main's GPU runs, at high, go first.
  workspace_id: crusoe-hyperloom-dev  # DEBUG: for this branch's test runs (owner, 2026-12-04): its nodes are not preempted, and it does not queue behind CI. crusoe-hyperloom-cicd, the workspace AKLR's GPU CI runs in, otherwise.
  image_key: aiter_image  # The key of stack.json, at the batch's main commit, that holds the image.
  resources: {replica: 1, gpu: "8", cpu: "96", memory: 512Gi, sharedMemory: 64Gi, ephemeralStorage: 300Gi}  # A whole node, as AKLR's GPU CI asks (.github/scripts/safe_gpu_job.py).
  overhead_minutes: 240  # A batch's time beside its longest loop: install, prepare, finalize, checks.
  queue_minutes: 60  # A batch's wait for a node, on top of its own time limit.
  model_secret: shepherd-model  # The ID of the SaFE general secret a batch mounts for its model access. Empty: no batch is created.
runtime:  # What a batch installs. The baseline AITER is stack.json's at the batch's main commit; FlyDSL is what the image and that AITER leave.
  hyperloom_sha: 7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd  # KernelForge: Hyperloom's AKLR branch.
  claude_version: 2.1.317
  effort: high  # The reasoning effort of KernelForge's agents.
limits:  # Physical guards, checked when a batch is recorded. There is no money budget: a request states its own, if any.
  campaigns_per_batch: 8
  batch_hours: 7  # The longest a batch runs.
  max_running_batches: 4  # Over all requests; a request runs one at a time.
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

A batch is one Primus-SaFE workload: a whole GPU node, one campaign per card. The foreman
(`workflows/optimize-and-deliver-kernels.md`) creates it with the SaFE tool `workload_create`, with the
arguments its tool `batch_workload` (`scripts/batch_workload.py`) computes from this file: the front matter
holds every value with its default, and the sections below say where each comes from. The agent chooses one
thing, the [workspace](#workspace), and with another workspace than the default the node's
[resources](#resources); everything else it passes as computed. `safe --help` lists the SaFE tools and
`safe <tool> --help` a tool's arguments.

## The workload

What `batch_workload` prints as `workload_create`:

| `workload_create` | Value |
|---|---|
| `display_name` | `shp-<batch>`, the batch as the inbox names it (`next_batch`, `<issue>-b<n>`) |
| `kind`, `priority` | `workload.kind`, `workload.priority`: never others |
| `workspace_id` | [Workspace](#workspace) |
| `images` | one, the [image](#image) |
| `resources` | one entry, the [resources](#resources) |
| `timeout` | seconds, from the [time limit](#time-limit) |
| `secrets` | `[{"id": "<workload.model_secret>", "type": "general"}]`, see [Model access](#model-access) |
| `entry_points` | one, the [entry point](#entry-point) in base64 |
| `env` | the [environment](#environment) |

Nothing else is set. SaFE answers with the workload's ID: that ID is the batch's name from then on.

## Workspace

The default, `workload.workspace_id`, is the workspace AKLR's GPU CI runs in. Use it unless it cannot take the
batch now and another can:

1. `safe workspace_list` gives the workspaces the key may use; `safe workspace_get` one's flavor, scopes and
   quota.
2. A workspace fits when its flavor's GPU is the one the kernels are for (MI355X, `gfx950`; `safe flavor_get`)
   and a whole node of it is free (`safe flavor_avail`, or `safe node_list` with `workspace_id` and
   `available`).
3. No workspace has a free node: create the batch in the default one. SaFE queues it, and
   `workload.queue_minutes` is the wait a batch is given.

A workspace SaFE refuses (`workload_create` says why) is not retried in that pass: say so in `message`.

## Image

`stack.json` at the batch's main commit, key `workload.image_key`, which a step of the workflow fetches for the
tool each run: it is the image AKLR's GPU CI tests that commit in, pinned by digest, and it changes with main.
Never a tag without a digest, and never an image from anywhere else.

## Resources

The default, `workload.resources`, is a whole node of the default workspace's flavor, as AKLR's GPU CI asks
for it (`RESOURCES` in `.github/scripts/safe_gpu_job.py`). In another workspace, give the tool `resources`: a
whole node of its flavor, every GPU (`safe flavor_get`), and CPU, memory and storage in the default's
proportion per GPU, never above what `safe flavor_avail` shows free on one node. A batch never takes part of
a node shared with another workload, and never more than one node (the tool refuses a `replica` other than
1). Its campaigns are at most its GPUs (the tool refuses fewer `gpu` than campaigns).

## Time limit

The worker's own limit, `TIMEOUT_MINUTES`, is the batch's longest `loop_hours` in minutes plus
`workload.overhead_minutes`, and at most `limits.batch_hours`. SaFE's `timeout` counts from the moment the
workload is created, the wait for a node included: `(TIMEOUT_MINUTES + workload.queue_minutes) * 60`
seconds. `SAFE_DEADLINE` is that moment in epoch seconds, taken when the tool computes the workload: create
the workload right after.

## Model access

A batch calls the model itself. Its key never passes through the foreman: it is in a SaFE general secret
whose ID is `workload.model_secret`, with the keys `ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL`, which SaFE
mounts in the pod under `/etc/secrets/<ID>/`. `safe secret_list` shows whether the secret exists (names
only). When `workload.model_secret` is empty or SaFE has no such secret, create no batch: `status:
needs-owner`, and say what is missing.

## Entry point

The pod runs the batch's worker from this repository at the workflow's commit, `<commit>` (the inbox's
`commit`), which need not be the main commit the campaigns start from:

```sh
d=$(mktemp -d) && git -C "$d" init -q && git -C "$d" fetch -q --depth 1 https://github.com/<repository>.git <commit> && git -C "$d" checkout -q FETCH_HEAD && exec bash "$d/harness/automations/shepherd/scripts/campaign-runner/entrypoint.sh"
```

`entry_points` takes it in base64, as one line, with nothing added.

## Environment

| Name | Value |
|---|---|
| `MAIN_SHA` | the inbox's `main_sha`: the commit the campaigns start from |
| `SHEPHERD_BATCH` | the batch, `<issue>-b<n>` |
| `SHEPHERD_SPECS` | the campaigns' specs, a JSON list, in base64. The pod names campaign `<n>` of the list `<batch>-c<n>` and gives it card `<n>` |
| `SHEPHERD_MODEL_SECRET` | `workload.model_secret` |
| `TIMEOUT_MINUTES`, `SAFE_DEADLINE` | the [time limit](#time-limit) |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort` |

No other name, and no key or token under any name.

## What SaFE's tools cannot set

`workload_create` has no argument for the workspace's low-utilization exemption, which the REST API has. A
workspace with a low-utilization policy may stop a batch while it installs or its agent thinks, the GPUs
idle. A batch SaFE stopped that way is told from its phase and `message`: say so, do not create it again
in that workspace.
