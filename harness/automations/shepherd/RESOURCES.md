---
# What a shepherd batch runs on and what guards it. The values here are the ones in force; the sections below
# say where each comes from. scripts/shepherd.py reads this front matter: it makes every batch's workload
# from `workload` and `runtime`, and enforces `limits`, `request` and `publication`. No agent chooses any of
# them. A request never changes this file; a change to it is reviewed by its code owners. Never write host
# names, usernames or credentials here.

mode: run  # run: create batches and open draft PRs; observe: plan only, no batch; drain: as observe, existing batches are still harvested.
execution:
  state_dir: /var/tmp/shepherd/state  # The request records, on the runner's local disk. Only shepherd.py writes them.
  work_dir: /var/tmp/shepherd/work  # `inbox/<run>/` and what a batch returned, `batches/<batch>/`: a step of the agent's job copies both to where the agent reads.
workload:  # What a batch's SaFE workload is made of. See "The workload" below.
  url: https://global.primus-safe.amd.com  # SaFE's REST API.
  ca_urls:  # AMD's own CA, which signed SaFE's certificate.
    - https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-root-ca.crt
    - https://raw.githubusercontent.com/AMD-AGI/Primus-SaFE/main/Scripts/setup-certs/amd-issuing-ca.crt
  kind: Deployment
  priority: 1  # CI's medium, a pull request's: main's GPU runs, at high, go first.
  workspace_id: crusoe-hyperloom-dev  # DEBUG: the development workspace, for this branch's test runs (owner, 2026-12-05). crusoe-hyperloom-cicd, the workspace AKLR's GPU CI runs in, otherwise.
  image_key: aiter_image  # The key of stack.json, at the batch's main commit, that holds the image.
  resources: {replica: 1, gpu: "8", cpu: "96", memory: 512Gi, sharedMemory: 64Gi, ephemeralStorage: 300Gi}  # A whole node, as AKLR's GPU CI asks (.github/scripts/safe_gpu_job.py).
  overhead_minutes: 240  # A batch's time beside its longest loop: install, prepare, finalize, checks.
  queue_minutes: 60  # A batch's wait for a node, on top of its own time limit.
  model_secret: shepherd-model  # The ID of the SaFE general secret a batch mounts for its model access. Empty: no batch is created.
  low_utilization_exempt: false  # DEBUG: no exemption is asked of the development workspace, where the key's owner has no grant (owner, 2026-12-05). true otherwise: it keeps the workspace's low-utilization policy from stopping a batch while it installs or its agents think, and the key's owner needs the workspace's low-util-exempt grant.
  poll_seconds: 60  # How often the batch's job looks at its workload.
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
  loop_hours: {default: 0.5, max: 3}  # DEBUG: half an hour, and three at most, for this branch's test runs (owner, 2026-12-05). default: 2, max: 6 otherwise.
  max_batches: {default: 1, keep_going: 3, max: 20}  # keep_going: for "keep optimizing" with no count; then the owner is asked.
  models: [claude-opus-5-5]  # The first is the default.
  backends: [flydsl, triton]  # Schema languages forge_task can drive.
publication:
  ci_gpu_label: ci:gpu  # Put on each pull request shepherd opens, to run its GPU CI. null: none.
---

# A batch's resources

A batch is one Primus-SaFE workload: a whole GPU node, one campaign per card. The `batch` job of the playbook
(`workflows/optimize-and-deliver-kernels.md`) creates it with `scripts/shepherd.py batch`, over SaFE's REST
API (`scripts/safe.py`), from the specs its run's agent asked for and the values of the front matter above.
No agent chooses any of them, and none reaches SaFE: the job is the only one that holds the SaFE key. This
file says where each value of the workload comes from; a change to it is a change to the front matter.

## The workload

| Field of `POST /api/v1/workloads` | Value |
|---|---|
| `workloadId`, `displayName` | `shp-<batch>-<run>-<attempt>`, the batch being `<issue>-b<n>` and the run the workflow run that creates it. SaFE refuses a second workload of that name: a batch is never two. It creates nothing for an ID it has had, so the name is never an earlier one, even of a request whose record was lost |
| `groupVersionKind`, `priority` | `workload.kind`, `workload.priority` |
| `workspaceId` | `workload.workspace_id`, see [Workspace](#workspace) |
| `images` | one, the [image](#image) |
| `resources` | one entry, `workload.resources`, see [Resources](#resources) |
| `timeout` | seconds, from the [time limit](#time-limit) |
| `lowUtilizationExempt` | `workload.low_utilization_exempt`, see [Idle GPUs](#idle-gpus) |
| `secrets` | `[{"id": "<workload.model_secret>", "type": "general"}]`, see [Model access](#model-access) |
| `entryPoints` | one, the [entry point](#entry-point) in base64 |
| `env` | the [environment](#environment) |
| `useWorkspaceStorage` | `false`: a batch keeps nothing on the workspace's storage |

Nothing else is set. The job looks at the workload every `workload.poll_seconds` until its worker has ended,
SaFE has ended it, its pod has stopped running after it ran (a node taken back: SaFE would queue the
workload again and the worker would start over), the request was stopped or its time is over; then it
unpacks what the worker returned to `<execution.work_dir>/batches/<batch>/` and deletes the workload. A step
that runs whatever became of the job deletes a workload it left.

## Workspace

`workload.workspace_id` is the workspace AKLR's GPU CI runs in. Every batch is created there. When it has no
free node SaFE queues the workload, and `workload.queue_minutes` is the wait a batch is given on top of its
own time. A workload SaFE refuses ends the batch with SaFE's reason, which its request's owner reads.

## Image

`stack.json` at the batch's main commit, key `workload.image_key`, read every time: it is the image AKLR's
GPU CI tests that commit in, pinned by digest, and it changes with main. A value without a digest is refused,
and no image comes from anywhere else.

## Resources

`workload.resources` is a whole node of the workspace's flavor, as AKLR's GPU CI asks for it (`RESOURCES` in
`.github/scripts/safe_gpu_job.py`). A batch never takes part of a node shared with another workload, and
never more than one node. Its campaigns are at most its GPUs (`limits.campaigns_per_batch`).

## Time limit

The worker's own limit, `TIMEOUT_MINUTES`, is the batch's longest `loop_hours` in minutes plus
`workload.overhead_minutes`, and at most `limits.batch_hours`. SaFE's `timeout` counts from the moment the
workload is created, the wait for a node included: `(TIMEOUT_MINUTES + workload.queue_minutes) * 60`
seconds. `SAFE_DEADLINE` is that moment in epoch seconds. The job that waits gives up 15 minutes after it,
and the workflow's `jobs.batch.timeout-minutes` is above the longest of these
(`harness/tests/shepherd/test_shepherd.py` holds it there).

## Idle GPUs

A workspace with a low-utilization policy stops a workload whose GPUs idle, and a batch's do while it
installs and while its agents think. `workload.low_utilization_exempt: true` asks SaFE to exempt the batch,
which needs the key's owner to hold the workspace's `workload/low-util-exempt` grant. Set it to `false`
where the owner has none: SaFE may then stop an idle batch, which ends with SaFE's phase and message.

## Model access

A batch calls the model itself. Its key never passes through a workflow: it is in a SaFE general secret
whose ID is `workload.model_secret`, with the keys `ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL`, which SaFE
mounts in the pod under `/etc/secrets/<ID>/`. While `workload.model_secret` is empty no batch is taken. The
secret is bound to `workload.workspace_id` (its `workspaceIds`): SaFE accepts a workload whose workspace has
not its secret and never starts its pod, so no workload is created for one and the owner reads why.

## Entry point

The pod runs the batch's worker from this repository at the workflow's commit, which need not be the main
commit the campaigns start from:

```sh
d=$(mktemp -d) && git -C "$d" init -q && git -C "$d" fetch -q --depth 1 https://github.com/<repository>.git <commit> && git -C "$d" checkout -q FETCH_HEAD && exec bash "$d/harness/automations/shepherd/scripts/campaign-runner/entrypoint.sh"
```

## Environment

| Name | Value |
|---|---|
| `MAIN_SHA` | the commit the campaigns start from: main's when the agent asked for the batch |
| `SHEPHERD_BATCH` | the batch, `<issue>-b<n>` |
| `SHEPHERD_SPECS` | the campaigns' specs, a JSON list, in base64. The pod names campaign `<n>` of the list `<batch>-c<n>` and gives it card `<n>` |
| `SHEPHERD_MODEL_SECRET` | `workload.model_secret` |
| `TIMEOUT_MINUTES`, `SAFE_DEADLINE` | the [time limit](#time-limit) |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort` |

No other name, and no key or token under any name.
