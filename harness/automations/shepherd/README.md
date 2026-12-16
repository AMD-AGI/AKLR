# shepherd

shepherd optimizes AKLR kernels on request, with nobody watching: a team member asks in a GitHub issue, a GPU
node does the work, and the results come back as draft pull requests for a person to review and merge. It also
maintains selected shepherd pull requests on request, upgrades AKLR's stack and releases AKLR every two weeks,
and changes the kernel optimization book every week. It runs on
[GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw).

Everything of the shepherd's is written here: its workflows' sources in [`workflows/`](workflows), their
compiler [`compile_workflows.sh`](compile_workflows.sh), the [`playbooks/`](playbooks) and the
[`scripts/`](scripts). GitHub runs the locks `compile_workflows.sh` publishes to `.github/workflows/`, and
the workflows written there by hand, `run-on-safe.yml`, `shepherd-wake.yml` and `book-gpu-verify.yaml` (see
[Change the workflows](#change-the-workflows)). Shepherd handles both routing and campaign decisions.

## Ask for something

Write the request in your own words and label the issue
`shepherd`, or start the shepherd by hand with the issue's number
(`gh workflow run shepherd.lock.yml -f item_number=<n>`). A label or `item_number` starts a targeted run in
that issue's group.
Whoever labels it or starts the run must have write access to the repository (gh-aw's default `roles`). A request
can name what to optimize (schemas, a model, an op), a goal, a deadline, GPU-hours and other limits within
the ranges the kernel playbook gives.

- **Reach** a goal: "make Kimi-K3's GEMMs 20% faster" or "reach 85% of roofline". Shepherd stops a target
  once one verified result meets it.
- **Maximize**: "make `bmm_n128_k512` as fast as possible" or "keep going". Shepherd continues until
  KernelForge exhausts its directions, the budget ends or the deadline passes.
- One issue may mix goals by target. A target without a stated goal uses Maximize. A fresh `reoptimize`
  target compares with its original incumbent. AKLR admission remains separate.
- Limits: "finish by Friday", "use 24 GPU-hours" or "at most 10 rounds". The defaults are 12 GPU-hours
  and 30 days.

For questions, reviews and changes to code or documents, the agent follows the ordinary task playbook.

The agent keeps one comment on the issue, which it rewrites as the request moves. The request's status is a label: `shepherd:running` (a playbook's
work goes on), `shepherd:idle` (nothing to do until you label again), `shepherd:needs-diagnose` (it could not go on, and
`diagnose-stops` is looking), `shepherd:needs-owner` (the question `diagnose-stops` asked you) or `shepherd:done`.

- Editing the issue changes nothing until you label it `shepherd` again. A changed text starts the request over.
- Labeling again without an edit means "go on".
- While the label `shepherd` is on the issue, the shepherd has not answered yet, or its run failed.
- Closing the issue stops the request: no pass starts anything more, and the pass that finds none of its
  runs left writes every target's final status and marks it `done`. Open pull requests stay. Merging is
  always a person's.

## Maintaining pull requests

The `shepherd` workflow checks the request and dispatches `maintain-pull-requests` on `main`.
Only the maintenance agent runs. It reads [the maintenance playbook](playbooks/maintain-pull-requests.md)
from `main` before switching to the pull request branch.
The playbook currently handles only open, same-repository pull requests authored by `aklr-shepherd[bot]` and
labeled `upgrade-stack`.

A request comes from one of these sources:

- A new top-level pull request comment that mentions `@aklr-shepherd` anywhere, for example
  `@aklr-shepherd`, `@aklr-shepherd fix the CI failures` or `请 @aklr-shepherd 看一下`. Edited comments and
  review comments do not start it.
- A manual run on `main` with only the `pr` input, e.g. `gh workflow run shepherd.lock.yml -f pr=644`.

The comment author or the person who starts the manual run must be in `SHEPHERD_ALLOWED_USERS`. A comment
author also needs write, maintain or admin permission on the repository. The gate binds the comment by its ID
and checks the comment and bound head again before `safe_outputs` starts. A bare `@aklr-shepherd` or a manual run
maintains the whole pull request; other text narrows the run to what it asks. A question or analysis gets
one reply and no other write. The run repairs CI failures only when the comment asks for it, reading the
bound head's job logs through GitHub's MCP server.

The workflow binds the pull request's current head. The agent reads its reviews, comments and review threads through
GitHub's MCP server, limited to this repository. It installs the trusted `babysit-pr`, `root-cause-fix`,
`tdd` and `upgrade-stack` skills from `main`. gh-aw applies a push first, then replies, body updates and fix
comments that depend on that push, then resolves that depend on their replies. A later push to the pull request
can still race with comments and thread resolutions. Unfixed findings get evidence and stay open. The push's
activation comment and run summary carry the real commit link. It never approves, merges, enables auto-merge,
force-pushes or opens a replacement pull request.

`fortnightly-stack-upgrade` remains the owner of automatic `AKLR-CI` follow-up for these pull requests: it
repairs red runs, writes green-run evidence, marks the pull request ready and sends the green notification. A
maintenance request handles the pull request's current state once and leaves those automatic steps to that
workflow.

## What happens to an issue request

One kernel request is one campaign. The issue supplies the goal. The [kernel playbook](playbooks/optimize-and-deliver-kernels.md)
tells Shepherd how to record it in plain language in the bot's status comment, alongside the original
start, deadline, experiment limits, targets and links. The default deadline is 30 days from the start.
One experiment runs KernelForge on one target. The GPU workflow calls an experiment a `campaign`.

[Shepherd](workflows/shepherd.md) uses gh-aw `cache-memory` keyed by issue number for disposable notes
in `/tmp/gh-aw/cache-memory/<issue>.md`. A missing or stale file is normal. Recover the accepted goal
and budget from the status comment, attempts from Actions, measurements from artifacts and delivered
work from branches and PRs. A missing cache never resets the budget. Diagnosis reads GitHub directly.

## On events

| Event | Shepherd action |
|---|---|
| `shepherd` label or manual `item_number` | Dispatch a routing pass on main. Record the goal and limits. Set `shepherd:running` for kernel work, or post a plan and set `shepherd:idle` for a plan-only request. |
| The App adds `shepherd:running` | Dispatch the first measured pass. The shared `shepherd-issue-<issue>` queue serializes it with memory writes, Track updates and diagnosis. |
| `run-on-safe` completes on main | [shepherd-wake](../../../.github/workflows/shepherd-wake.yml) checks the actor, source, issue and attempt, drops stale or already handled wakes and dispatches a measured pass named `shepherd <issue> wake <run>-<attempt>`. |
| Daily schedule | Visit running issues. Skip the agent for requests with open GPU work. |
| Manual `running_issue` or empty manual run | Reconcile one running request or all of them. |

Labels and GPU completions dispatch through the App. In gh-aw v1.2.2 the cache save job runs on
`workflow_dispatch` after a successful agent and detection. Its event list excludes `issues` and
`workflow_run`. The wake workflow reports handoff, and the dispatched Shepherd run reports the result.

To resume a running request immediately, use `gh workflow run shepherd.lock.yml -f running_issue=<n>`.
Adding a label already present does not emit a new label event.

## When it stops

Shepherd harvests results even when new launches are blocked. Once all runs drain, it posts
the final status. A blocker goes in the status comment and sets `shepherd:needs-diagnose`.
The safe-output step refuses a dispatch paired with a terminal status. The issue stays
`shepherd:running` while runs were open at preflight.

The diagnosis workflow ([`workflows/diagnose-stops.md`](workflows/diagnose-stops.md)) is started by that label, at once,
and by a `main` run of `shepherd`, `shepherd-wake`, `maintain-pull-requests`, `fortnightly-release`,
`fortnightly-stack-upgrade`, `weekly-book-update` or `run-on-safe` that ends `failure` or `timed_out`. It settles a labeled request and returns it to `shepherd:running`, or asks you with
`shepherd:needs-owner`, which only it sets. A run-triggered pass first filters the run in its `pre_activation` job,
without an agent: a campaign counts once it has failed a second time, and a failed run of `run-on-safe`
whose request is still `shepherd:running` is not a stop at all,
since its wake resumes the shepherd, which harvests it. Diagnosis checks for newer attempts and
successful continuations before acting. A network failure before the resumed agent starts can be
retried once. A release whose only
failed job is a rejected `approve` is no stop. Otherwise the agent's jobs are skipped. It reads a failed run's logs
with the `agentic-workflows` tool, the request's campaigns with its GitHub tools, and their pods' phases,
events and logs, while SaFE still has them, with the same read-only `primus-safe` tools as the shepherd. A run for one issue (its label,
or `issue` by hand) waits in that issue's group `shepherd-issue-<n>`. A sweep uses its own group and reports by comment or issue alone.
A failed run whose title names its
request (a pass of `shepherd` on an issue, an experiment of `run-on-safe`, or a wake of a campaign's attempt,
read back from GitHub), held by `shepherd`, `shepherd:running` or `shepherd:needs-diagnose`, is handed over
instead: `pre_activation`, past its membership check and only for this repository's own run, dispatches
`diagnose-stops` with that `issue` through the shepherd's app and starts no agent itself. That run waits in the issue's
group and skips its agent when the request has gone on since. A sweep by hand never hands over, and a run
the app started does not count as the last sweep. A cause in what its `allowed-files` lists (the playbooks,
the campaign's runtime `scripts/campaign/runtime/`, which runs as the campaign's user, and
`harness/tests/shepherd/`) gets one draft pull request. The workflow sources and `compile_workflows.sh`, the
pod's trusted supervisor and collector `scripts/campaign/pod/`, the scripts that hold credentials or decide
wakes (`scripts/safe/`, `scripts/github/`, `scripts/http_transport.py`, `scripts/wake_preflight.py`,
`scripts/campaign/track.py`) and
anything under `.github/` are an owner's: `diagnose-stops` reports a fix there to an owner instead. A cause elsewhere gets a comment, or an
issue titled `[shepherd-diagnose]` when no request is involved. Of a
request's status it changes only that: to go on after `shepherd:needs-owner`, fix the cause or edit the issue,
then label it again. A run of the shepherd that failed left
the label `shepherd` on the issue: take it off first, since only putting it on starts the shepherd.

gh-aw v1.2.2 also adds a `workflow_run` guard to `diagnose-stops.lock.yml`: an automatic run starts only when
the completed run is from this repository and that repository is not a fork. A fork gets no automatic
`diagnose-stops` run; in the fork, sweep recent failures by hand with `gh workflow run diagnose-stops.lock.yml --repo <owner>/<repo>`,
or diagnose one request with `gh workflow run diagnose-stops.lock.yml --repo <owner>/<repo> -f issue=<n>`.

## Fortnightly release and stack upgrade

`fortnightly-release` runs every second Friday at 00:00 Beijing time, and `fortnightly-stack-upgrade` runs two
days later on that Sunday at 00:00 Beijing time. A manual release follows the same fortnightly schedule
unless you set `now=true`. Manual stack upgrades and `AKLR-CI` completion runs can run on any day.
Release versions are `v<yy>.<m>.<n>`: year, month, and zero-based count of releases that month (for example,
`v26.12.0`).

| When (Beijing time) | Who | What |
|---|---|---|
| Friday 00:00, every second week | `fortnightly-release` | Starts a full `AKLR-CI` run on `main`, or drafts immediately if one is already green on `main`'s head. |
| When that `AKLR-CI` run finishes | `fortnightly-release` | If green, builds and checks the wheel, drafts GitHub Release `v<yy>.<m>.<n>` with the wheel, the source distribution and `SHA256SUMS`, and writes notes with the model and kernel performance CI measured for that commit. If red, opens an issue labeled `release`. |
| When a reviewer approves | Reviewer (`approve` job), then `publish` | Reads the draft on the Releases page and may edit its notes (not its title, tag or target), then approves `approve` in `release-approval`; `publish` then publishes and tags. |
| Sunday 00:00, two days after Friday's release | `fortnightly-stack-upgrade` | If a newer SGLang, vLLM, or aiter exists, adapts AKLR and opens a draft PR (`upgrade-stack`, `ci:gpu`). |
| Each `AKLR-CI` run on the upgrade PR | `fortnightly-stack-upgrade` | Fixes failures or demotes kernels that no longer qualify. Once green, adds CI evidence, marks the PR ready, and pings reviewers. |

Releases commit nothing to the repository and do not publish to PyPI yet. Rejecting the approval publishes nothing
and starts no `diagnose-stops` run (delete the draft, or let the next release replace it); retry a failed `publish` with
"Re-run failed jobs". While a release waits for approval, later runs of `fortnightly-release` wait behind it:
approve or reject it to let them run.
The wheel and the source distribution are signed with where they were built: check a downloaded file with
`gh attestation verify <file> --repo <owner>/<repo>`.
Stack upgrade PRs never block a release; code owners merge them when green. If upstream publishes again before
one is merged, it is closed and a new one is opened from `main`. The upgrade's agent cannot change anything
under `.github/`: a pull request or a push that does is refused, and what a new stack needs there (a check or
a time limit of CI's, the image table in `.github/README.md`) is changed on `main` by a person. A run of either workflow that fails or
times out on `main` starts `diagnose-stops`.

- **Patch release / retry after fixing `main`**: `gh workflow run fortnightly-release.lock.yml -f now=true`
  (to patch from the latest tag instead of `main`, see `harness/skills/release/SKILL.md`).
- **Trial release**: `gh workflow run fortnightly-release.lock.yml -f now=true -f trial=true` (starts no CI
  run and asks for no approval, so nothing is published; drafts release and notes when `main` has a green
  full `AKLR-CI` run, started with `gh workflow run ci.yaml --ref main -f gpu_priority=high` — delete the
  draft afterwards).
- **Manual stack upgrade**: `gh workflow run fortnightly-stack-upgrade.lock.yml` (close a trial PR before CI
  turns green, since green CI marks it ready and notifies reviewers).
- **Stop**: disable `fortnightly-release` or `fortnightly-stack-upgrade` on GitHub.
- **Labels**: `release` and `upgrade-stack`.
- **GitHub App**: the stack upgrade needs workflows write as well, because a merge of `main` into its pull
  request's branch can carry CI's files.
- **Environment**: before the first release, a repository admin creates the environment `release-approval`
  under Settings → Environments with Required reviewers; publishing is refused while it has none.
- **Model**: both pin theirs in their sources and read no `SHEPHERD_LLM_MODEL`.

## Weekly book change

`weekly-book-update` has a daily timer (21:13 Beijing time). It does nothing while a pull request labeled
`book-weekly` is open, or until a whole week has passed after the newest finished window; a backlog is read a week a
day until it is caught up (`scripts/book_week.py` decides the phase and the window, `book-weekly/<since>_<until>` in
the branch name). A script reads the week's pull requests that changed `aklr/plugins/` (their descriptions' tradeoffs
and limits, the review threads their authors answered, their fix and revert commits, `main`'s later fixes of their
files) and the case pages whose numbers `main` no longer stores (`book_case_kernels.py`'s DRIFT). Its agent decides
every candidate, refreshes drifted pages until five are refreshed, each with a claim, and keeps the book from growing;
a post-step refuses a run whose decisions `book_weekly.py decisions` fails, or that changed the book with no pull
request. It opens one draft pull request that changes the book's pages, their kernel mappings and the measured points
alone. A change only a GPU can confirm goes with a claim and a throwaway test; `book-gpu-verify` runs them on a whole
GPU node of a development workspace (`crusoe-hyperloom-dev`, waiting in its queue at most 150 minutes, at SaFE's
default priority), each on two GPUs, and `weekly-book-update` then keeps what both GPUs confirmed, takes back or
rewrites the rest and makes the pull request ready for review. A person reviews and merges it. A window is finished by
its merged pull request, or by an opening run on `main` that decided every candidate and changed nothing (the
`book-weekly-window` artifact); a window whose pull request is closed unmerged is read again.

- **Run now / another window**: `gh workflow run weekly-book-update.lock.yml [-f since=YYYY-MM-DD]`.
- **Hand a run on by hand**: `workflow_run` runs `main`'s files and follows runs on `main` alone, so a run on another
  ref (or one GitHub's chain of three did not reach) goes on with `gh workflow run book-gpu-verify.yaml --ref <ref> -f
  claims_run=<the opening run>`, then `gh workflow run weekly-book-update.lock.yml --ref <ref> -f verify_run=<that
  GPU check>`.
- **Stop**: disable `weekly-book-update` (and `book-gpu-verify`) on GitHub.
- **Failure**: a run of `weekly-book-update` that fails or times out on `main` (an agent cut off, a refused
  change, a push that did not land) starts `diagnose-stops`; no job of the run starts it.

## The parts

| | |
|---|---|
| [`workflows/`](workflows) | The gh-aw sources of `shepherd` (requests, campaigns and PR routing), `maintain-pull-requests` (one PR), `diagnose-stops` (failures), the scheduled and CI-driven `fortnightly-stack-upgrade` and `fortnightly-release`, and the weekly `weekly-book-update`, and the imports under `shared/`. GitHub runs their locks in `.github/workflows/`. |
| [`compile_workflows.sh`](compile_workflows.sh) | Compiles the sources and publishes their locks; `--check` only compares. See [Change the workflows](#change-the-workflows). |
| [`.github/workflows/shepherd-wake.yml`](../../../.github/workflows/shepherd-wake.yml), [`scripts/wake_preflight.py`](scripts/wake_preflight.py) | Hand-written: a `run-on-safe` run attempt's end on `main`, however it ended, checked by `wake_preflight.py preflight` and resumed as one request's pass of `shepherd.lock.yml`. |
| [`workflows/shared/safe-mcp.md`](workflows/shared/safe-mcp.md) | Primus-SaFE's read-only MCP server, how agents read it, and its `## Resource configuration`: `allowed_workspaces`, per-GPU `defaults` and `limits` for `cpu`, `memory_gi`, `shared_memory_gi` and `ephemeral_storage_gi`, `timeout_minutes`, and `max_concurrent`. Every pod is a `PyTorchJob` whose MI355X GPU count is derived by `check` from its targets' schema (`ranks`); its image is `stack.json`'s `aiter_image`, and `workload.py`'s API origin comes from the MCP URL. The shepherd and `diagnose-stops` have it in their prompts; `scripts/safe/config.py` reads and scales its resources for `workload.py`, from this path in the run's checkout. |
| [`scripts/safe/`](scripts/safe) | `config.py` names the pod sizes (`RESOURCE_FIELDS`, `SCALED_RESOURCE_FIELDS`) and reads and scales the resource configuration for a pod's GPU count; only its `safe_origin` parses the frontmatter, with PyYAML imported there, so `scripts/campaign/manager.py` and the pods need no PyYAML. `client.py` is the SaFE API client (its origin, TLS trust, errors and retries). `workload.py` submits the pod (`provision`) under the workload id `shepherd-<repo_id>-<run_id>-<attempt>` it derives from the run attempt and, in `execute`'s step `Delete SaFE workload` or the job `cleanup`, deletes that one workload of the run attempt (its command `cleanup`). `ssh.py` reaches the pod over SaFE's SSH, trusting only the host keys of `SHEPHERD_SAFE_KNOWN_HOSTS`, which it writes to a temporary file of its own when it runs: it is `wait`'s step `Wait for SaFE pod` (`wait`) and `execute`/`cleanup`'s step `Revoke temporary SSH key` (`revoke`). |
| [`scripts/campaign/`](scripts/campaign) | Experiment admission, execution, progress and delivery evidence. See [Kernel campaigns](#kernel-campaigns). |
| [`scripts/github/`](scripts/github), [`scripts/http_transport.py`](scripts/http_transport.py) | What the scripts share, standard library alone: `http_transport.py` is the HTTPS transport of `github/api.py` and `safe/client.py`; `api.py` reads GitHub's REST API (pages, errors), and `run_on_safe.py` is what they agree on about a `run-on-safe` run (its published path, its title, its jobs `provision`, `wait` and `execute` and an attempt's state from them). |
| [`playbooks/`](playbooks) | Each agent reads its task instructions from `main`. The kernel playbook also defines campaign limits under `## Task configuration`. [`example-playbook.md`](playbooks/example-playbook.md) is a template for issue playbooks. |
| [`run-on-safe.yml`](../../../.github/workflows/run-on-safe.yml) | GPU jobs, [Track](#the-track) updates and cleanup. |
| [`workflows/shared/run-on-safe.md`](workflows/shared/run-on-safe.md) | Grants one `run_on_safe` call per pass using gh-aw's default dispatch limit. |
| [`scripts/pr_maintenance.py`](scripts/pr_maintenance.py) | Checks the requester and the pull request for `shepherd` and `maintain-pull-requests`. Maintenance and stack upgrades share the checks in `workflows/shared/code-lint.md`. |
| [`scripts/release.py`](scripts/release.py) | What the two fortnightly workflows run without a model: which phase a run is in, the build, the draft, the report, the publishing. |
| [`scripts/book_week.py`](scripts/book_week.py), [`scripts/book_verify.py`](scripts/book_verify.py) | What the weekly book change runs without a model: `book_week.py` decides a run's phase and window; `book_verify.py` checks the claims, runs them on a GPU in `book-gpu-verify` and refuses a pull request that changes more than the book or keeps a claim that did not pass. |
| [`.github/workflows/book-gpu-verify.yaml`](../../../.github/workflows/book-gpu-verify.yaml) | The book's GPU check, written by hand there: when a `weekly-book-update` run ends, it runs that run's claims on a GPU node of a development workspace and hands only results back. |

## Enable it

Give the repository the runner (see [The runner](#the-runner)), the issue label `shepherd`, the pull request
labels `shepherd-pr` (every shepherd kernel pull request carries it; `push-to-pull-request-branch` pushes only
to a pull request with it), `ci:gpu` and `book-weekly` (the weekly book change's), and a GitHub App installed on it with issues, pull requests, contents,
and actions write, and no administration. Safe outputs act as the App. A campaign clones the repository anonymously over HTTPS.
Give it also the dedicated SaFE runner (see [The SaFE runner](#the-safe-runner)).
Then:

- **The environment `shepherd`** (Settings → Environments) is the preferred home for the shepherd's secrets
  and variables, as `bot`, `agentx-bot` and `e2e-perf-bot` hold those of the other workflows: every job that
  reads one names it (`environment: {name: shepherd, deployment: false}`, so a run leaves no deployment
  record). Repository secrets with the same names also work; an environment secret overrides one. Limit its
  deployment branches to `main`. Give it no required reviewers and no wait timer: one run has several jobs
  in the environment, and each would wait.
  - Secrets, in the environment or the repository: `SHEPHERD_LLM_API_KEY` (the model gateway's subscription key, for the workflows' agents and
    the campaigns), `SHEPHERD_APP_PRIVATE_KEY`, and `SHEPHERD_SAFE_API_KEY` (a Primus-SaFE API key of an
    account that may read, start and delete workloads in `allowed_workspaces`; the pods are that account's).
    The MCP gateway reads it; the SaFE runner uses it only where the platform injects no `USER_APIKEY`.
    `shepherd-wake` uses the App to dispatch the next run, which loads its own environment.
  - Required secret `SHEPHERD_CHECKPOINT_KEY` holds 64 hexadecimal digits, a 32-byte AES-GCM key. Only
    `run-on-safe`'s `execute` job reads it, on `aklr-shepherd-safe`, to encrypt returned checkpoints and
    decrypt a requested resume. Create it with `openssl rand -hex 32`. Rotating it makes older checkpoints
    unreadable.
  - Variables: `SHEPHERD_ALLOWED_USERS` (a JSON list of logins for PR maintenance),
    `SHEPHERD_APP_ID`, `SHEPHERD_LLM_MODEL` and `SHEPHERD_LLM_BASE_URL` (the model gateway's
    URL for a campaign).
  - Optional secret `SHEPHERD_SAFE_CA` holds the PEM chain of the CA that signs SaFE's certificate,
    when the system's trust lacks it. The MCP gateway trusts SaFE with it (`ca-cert-file` in
    `workflows/shared/safe-mcp.md`, whose step writes it, or without it the CA roots alone of the runner's bundle); `scripts/safe/`, on
    the SaFE runner, adds it to the system's trust for SaFE's calls alone, never GitHub's.
  - Required secret `SHEPHERD_SAFE_KNOWN_HOSTS` holds the OpenSSH `known_hosts` line of SaFE's SSH gateway,
    `[global.primus-safe.amd.com]:2222 ssh-rsa <public key>`, one line per key. Take the key from a source
    you trust, such as SaFE's administrators, and check it against that source; do not trust whatever
    `ssh-keyscan` returns unchecked. `check`'s step `Check the task` fails the run before a pod starts
    when it is empty; besides that check, only `wait`'s step `Wait for SaFE pod` and `execute`'s step
    `Run campaigns as UID 65534` read it.
- **The App's tokens.** Of `run-on-safe`'s jobs, only `publish-track` and `publish-running` mint one, with `Issues`
  write and `Actions` read, to read the run's attempt and its `execute`, while label routing, fan-out and GPU wakes use
  `Actions` write to dispatch a pass per request. Install these permissions on the App; it needs no
  `Administration`. See [The GPU pods](#the-gpu-pods).
- **Primus-SaFE.** A pod must reach GitHub and the model gateway, and the SaFE runner must reach the pod
  over SaFE's SSH.
- **The image** (`stack.json`'s `aiter_image`) has `bash`, `git`, `curl`, `tar`, `setpriv`, `flock` and
  `python3`. It runs no Docker; a campaign gets no `SHEPHERD_IMAGE` or `SHEPHERD_CARD`.
- **Older requests.** Preserve the original start, limits and PR branches when migrating a legacy status. If they cannot be recovered, diagnose before launching.
  Older artifacts without direct measurements cannot prove a goal. Shepherd continues to update its existing issue comment.

The model gateway's URL is not a variable: `workflows/shared/agent-base.md` names it
(`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

### Check a deployment

Before the first real dispatch, and after a change to the SaFE account, the image or the runners:

1. On each `aklr-shepherd` runner, `python3 -I -c 'import yaml'` succeeds. The SaFE runner brings its own
   PyYAML in each job (see [The SaFE runner](#the-safe-runner)).
2. `SHEPHERD_APP_PRIVATE_KEY`, `SHEPHERD_SAFE_API_KEY`, `SHEPHERD_LLM_API_KEY` and
   `SHEPHERD_CHECKPOINT_KEY` are each set in the `shepherd` environment or as repository secrets. In a
   fork, repository secrets are enough.
   `SHEPHERD_SAFE_KNOWN_HOSTS` is set in the `shepherd` environment or as a repository secret, with a host
   key checked against SaFE's own.
3. The dedicated SaFE runner is online with the label `aklr-shepherd-safe`, and its runner group is
   restricted as [The SaFE runner](#the-safe-runner) says.
4. From that runner, `workload.py provision` starts a test pod in an allowed workspace, `ssh.py wait`
   reaches it over SSH, `ssh.py revoke` removes its key and `workload.py cleanup` deletes it; before the deletion, check that its spec and
   `entryPoints` carry no secret.
5. In a shepherd run, the agent's network log shows `global.primus-safe.amd.com` blocked, and its
   `primus-safe` tools only read and list no `workload_get`. In a run without `SHEPHERD_SAFE_API_KEY` (a
   fork's), the MCP gateway logs a warning for the optional server `primus-safe` and the run goes on.

Print and keep no secret value while checking.

## The runner

A self-hosted runner carries the label `aklr-shepherd`, and nothing else. Every job that runs a script of the
shepherd's or calls a model runs on it, threat detection included; gh-aw's other housekeeping jobs run on
GitHub's runners, and `run-on-safe`'s jobs `publish-track` and `publish-running` run on it too. It must reach GitHub and the
model gateway. `run-on-safe`'s other jobs run elsewhere: on [the SaFE runner](#the-safe-runner), and the campaigns in a pod of their
own on Primus-SaFE.

The runner is a container with its own `/tmp` and Docker, because gh-aw writes under `/tmp/gh-aw` and starts its
sandbox and MCP gateway with Docker. Its image is not in this repository; whoever runs the runner keeps it. It is
`ghcr.io/actions/actions-runner` with `gh`, `jq`, coreutils `timeout`, `python3`, PyYAML for that `python3` (found under
`python3 -I`, so not in a user site or `PYTHONPATH`) and `iptables` added, and an entrypoint that starts
the inner Docker, registers the runner once and runs it. A job on it installs nothing, so a new dependency goes
into the image before the workflow that needs it merges. A pod needs no PyYAML.

```sh
docker run -d --name aklr-shepherd-runner --privileged --restart unless-stopped \
  -e RUNNER_URL=https://github.com/AMD-AGI/AKLR -e RUNNER_NAME=aklr-shepherd \
  -e RUNNER_TOKEN="$(gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token)" \
  -v aklr-shepherd-dind:/var/lib/docker aklr-shepherd-runner
```

Run two of them, so `diagnose-stops` does not wait for a pass of the shepherd. The entrypoint gives a runner
its name as its one label, so a second container (`RUNNER_NAME=aklr-shepherd-2`, its own volume
`aklr-shepherd-dind-2`) is given the label once it has registered:
`gh api -X PUT repos/AMD-AGI/AKLR/actions/runners/<its id>/labels -f 'labels[]=aklr-shepherd'`. Stop a container
with `docker stop`, not `docker rm -f`, or GitHub holds the runner's session for a while.

### The SaFE runner

`run-on-safe`'s jobs `check`, `provision`, `execute` and `cleanup` run on a dedicated pool of CPU runners with the fixed label
`runs-on: aklr-shepherd-safe`, the same in the fork and upstream; no variable selects it. It is a trusted
runner pool the platform provides; the shepherd creates no runner and asks for no
privilege to register one. Primus-SaFE's CICD runner API makes a new GitHub runner pool only with a
GitHub registration token (`validateGithubRunnerAuth` in SaFE's `apiserver/pkg/handlers/resources/cicd.go`,
at commit 72e31bd: "github runner requires type registration_token"), which is the privilege this design
avoids.

- **Its credential.** The platform injects `USER_APIKEY` into the runner's environment, and the scripts
  prefer it. Where it is absent (the fork) the job's `SAFE_API_KEY`, from the secret
  `SHEPHERD_SAFE_API_KEY`, is used instead. The model gateway's key reaches only the command of the step
  `Run campaigns as UID 65534`.
- **Limit who may use it.** Its environment holds the SaFE credential and an SSH path to GPU pods, so put
  it in a runner group of its own, separate from the runners pull requests and CI use, restricted to this
  repository and to the workflow `.github/workflows/run-on-safe.yml` on `refs/heads/main` (Settings →
  Actions → Runner groups → "Selected workflows").
- **What it reaches.** GitHub, Primus-SaFE's API, PyPI and PyTorch's CPU wheel index, and the pods over
  SaFE's SSH. It needs `jq` and
  OpenSSH's `ssh`, `scp` and `ssh-keygen`. It may be SaFE's stock `ghcr.io/actions/actions-runner`
  (Ubuntu, user `runner`, tool cache under `/home/runner`) without Python packages: each job runs
  `actions/setup-python` (v7.1.0, pinned by SHA) for Python 3.12 right after checkout and installs PyYAML
  into it, `check` also pydantic, packaging and CPU-only torch, so `python3 -I` finds them: the check reads
  the schema with `main`'s contracts.
- **Its queue and size.** Each job of a run waits for a free runner of the pool. `execute` holds its
  runner through the GPU wait, the campaigns and the deletion of its pod; `check`, `provision` and
  `cleanup` hold one for minutes. `max_concurrent` bounds the pods, not the pool: a pod admitted while
  every runner is busy waits for one before its campaigns start, and its time limit runs from when SaFE
  starts it, so keep the pool large enough that `execute` seldom waits. `provision` admits one run at a time (see [The job of a run](#the-job-of-a-run)), so the count of
  pods and the submit are one step against other runs. GitHub cancels a job that waits 24 hours for a
  runner, which ends the run and wakes the request.

## The GPU pods

Shepherd reads capacity through the optional Primus-SaFE MCP server. Its
[resource configuration](workflows/shared/safe-mcp.md) defines allowed workspaces, quotas,
fallbacks and per-GPU sizes. The controller uses the [playbook](playbooks/optimize-and-deliver-kernels.md)
for experiment limits. A run uses its own revision of main, including `stack.json`'s AITER image.

### The job of a run

[run-on-safe](../../../.github/workflows/run-on-safe.yml) accepts requests on main from
`aklr-shepherd[bot]`. Check these jobs in order when investigating a missing result.

| Job | What to check |
|---|---|
| `check` | [manager.py](scripts/campaign/manager.py) checks the open issue, running label, run count, target schema and branch, matching GPU counts and available loop time. See `campaign-input-<attempt>`. |
| `provision` | The shared `shepherd-safe-provision` queue serializes admission. [workload.py](scripts/safe/workload.py) counts live pods including orphans and creates `shepherd-<run id>-<attempt>`. See `safe-workload-<attempt>` for the workload ID and workspace. |
| `wait` | [ssh.py](scripts/safe/ssh.py) checks readiness. SaFE's 21,600-second pending timeout is separate from the running timeout. A failed wait still leads to cleanup. |
| `execute` | [execute.py](scripts/campaign/execute.py) copies checked specs and scripts over SSH, runs experiments and retrieves results. Look for `Run campaigns as UID 65534`. The step has 20 minutes beyond the experiment budget for transfer. |
| `cleanup` | If execution did not confirm release, derive the workload ID from repository, run and attempt, check ownership, delete the pod and revoke the temporary SSH key. |

SaFE and GitHub credentials stay on the runners. The pod supervisor runs each experiment as
UID 65534 with no capabilities. Only the experiment gets the model gateway key.
[read_output.py](scripts/campaign/pod/read_output.py) reads bounded regular files after dropping
privileges and rejects symlinks in every path component. Treat all returned files as untrusted data.

### The Track

`publish-track` adds the run and pod links after provisioning. `publish-running` advances the status
when the pod is ready. [track.py](scripts/campaign/track.py) edits the matching rows of the existing
Shepherd comment under the issue's concurrency group. Both jobs recheck the current attempt and
execution state. If either update fails, use the workload artifact during reconciliation.

## Kernel campaigns

### The campaign

The agent rotates through unresolved targets, one experiment per pod. Each payload carries the exact
`Goal:` line, UTC deadline, `max_rounds`, `roofline_target` and remaining `gpu_minutes`. By default a loop
requests 4 hours. [manager.py](scripts/campaign/manager.py) caps pod minutes by remaining GPU minutes
divided by the pod's GPUs and by the deadline, then refuses fewer than 150 minutes. It reserves 45 minutes for a
shared installation and 10 minutes per target for preparation. With the default 300-minute budget,
one target has an estimated 200 minutes. The pod recalculates the budget from actual elapsed time.

The [worker script](scripts/campaign/runtime/run_campaign.sh) uses KernelForge's native early stop, time
budget, round limit and roofline target. KernelForge chooses techniques, plans rounds and audits exhausted
directions. [forge_task](../../scripts/forge_task/workspace.py) supplies the kernel optimization
book, language skills and AKLR rules. The worker disables shared experience, warm-start and PR
knowledge stores. Shepherd never supplies tuning advice through `forge-say` or the launch payload.

When KernelForge pauses for time, the worker saves a checkpoint before finalization. Shepherd resumes the
same KernelForge campaign from the latest checkpoint, even after a loop with no KEEP. It stops only when
KernelForge reports `directions_exhausted`, the request's limits end or the target is otherwise retired.
A target payload's `resume` is `{"run_id": <int>, "attempt": <int>, "index": <int>}` and excludes
`start_from`. New campaigns use checkpoints only. Validation and stress cover the entire schema.

### What a campaign returns

Each attempt returns `campaign-<attempt>` containing `result.json`, `changes.patch` and `log_tail.txt`.
The runner uploads encrypted checkpoints separately as `campaign-checkpoint-<attempt>`.
Resuming requires the same main revision, request, target, backend, mode, round cap and roofline target.
On a continuation
`manager.py collect-results` reads the bot's status via [track.py](scripts/campaign/track.py) and collects the
current attempts since the recorded start. It writes the index and measurements under
`/tmp/gh-aw/agent/shepherd-campaigns/` before the agent starts.

[progress.py](scripts/campaign/progress.py) computes `progress.json` from validated experiments.
It reports minimum and geometric mean direct speedups by measured comparator. For reoptimization,
the worker also benchmarks the original and published sources with the same Forge task driver,
including regression-only Points. The `incumbent` summary records those ratios separately from
AKLR admission. Running pods reserve their full allocation. For completed attempts the estimate
uses elapsed minutes from pod readiness through workflow completion, rounded up and capped by the
allocation. When readiness is unknown the estimate starts at provisioning.
Shepherd judges the goal against one verified experiment and compares only
results from that comparator. It opens one PR per target with the best verified result when the target is
retired or the campaign closes.

Safe outputs check the snapshot's deadline, GPU minutes, experiment safety cap of 512, per-loop hours,
group size, target status and PR capacity. Each dispatched target consumes budget, including refused runs.
Eight open bot PRs labeled `shepherd-pr` pause new targets.
Concurrent issues can see the same free slots. If the budget, run history or evidence of a
successful run is unavailable, reconcile it before dispatching again.

## Change the workflows

The gh-aw sources are in [`workflows/`](workflows): the six workflows and their imports under `shared/`.
Never edit the locks published under `.github/workflows/`. `run-on-safe.yml`, `shepherd-wake.yml` and `book-gpu-verify.yaml` are not compiled: edit them in `.github/workflows/`, where they have no other copy. After changing a source or
`run-on-safe.yml`, whose inputs the shepherd's lock checks its dispatch against, publish with gh-aw v1.2.2
(`gh extension install github/gh-aw@v1.2.2`) and commit them and what it writes together. The first command compiles
and publishes; the second, with `--check`, compiles and only compares:

```sh
harness/automations/shepherd/compile_workflows.sh
harness/automations/shepherd/compile_workflows.sh --check
```

GitHub runs a workflow, and calls a reusable one, only from `.github/workflows/`, and `gh aw compile --dir`
does not resolve these sources, so the script copies them, with `.github/workflows/run-on-safe.yml` as the
dispatch target the shepherd's lock is checked against, into a throwaway repository of gh-aw's standard
layout, runs `gh aw compile --no-check-update` there, and publishes to this repository: the six
`.lock.yml`, `.github/aw/actions-lock.json` and `.gitattributes` when the compile changed them. A
`workflow_run` names its workflow and compiles the same without it, so `shepherd-wake.yml` and
`book-gpu-verify.yaml` are not copied. It never writes a workflow written by hand. It removes a copy of a source left under
`.github/workflows/`, and no other file there. It fails when a source compiles to no lock. `--check` writes
nothing and fails on any difference; it is the `gh-aw-compile` pre-commit hook, beside `shepherd-workflows`,
which runs `gh aw lint` on the sources. A published workflow keeps its path and name: `uses:`, dispatches and
`workflow_run` name `.github/workflows/<name>`, while scripts read a source by its path here, as
`--config harness/automations/shepherd/workflows/shared/safe-mcp.md`.

Every gh-aw source sets `inlined-imports: true` and `on.stale-check: false`: the lock carries the prompt and
its imports, and a run reads no source. The compiler still names `.github/workflows/<name>.md` in a lock's
source links (`GH_AW_WORKFLOW_SOURCE_URL`), the layout it compiled in; the source is here. In gh-aw sources,
hand-written steps name actions by version tag and the compiler writes each tag's commit into the lock.
The hand-written workflows are not compiled, so they pin commit SHAs themselves. gh-aw v1.2.2 cuts a long prompt into
pieces of some 20 KB, and a piece that starts with an indented line (inside a list item) does not compile:
the error is `could not inspect compiled workflow` at a line of the prompt. Move a sentence so the cut
falls on a line that starts at the margin.

A new kind of issue request needs a playbook: a page `playbooks/<name>.md`, started from
[`playbooks/example-playbook.md`](playbooks/example-playbook.md), and a row for it in the table of "Route a request" in
`workflows/shepherd.md`: its name, what a request that fits asks, what does not fit, and the page's path.
Keep the two in sync. The page has no front matter and
is not compiled: the agent reads it from its checkout of `main` once a request is routed to it, so a
change to a page needs no new lock, and only the table costs every run its words. What a playbook needs of
gh-aw (a safe output, a tool, a step before the agent) belongs in the workflow that uses it or its imports. PR maintenance declares its own tools and write targets in
`workflows/maintain-pull-requests.md`. A playbook with code of its own puts it under `scripts/`, as the
kernel playbook's is in `scripts/campaign/`.

The shepherd's `create-pull-request` has no `allowed-files`, since an ordinary task may change any part
of the repository: what a kernel's pull request may hold is the playbook's check of a campaign's patch,
threat detection, the draft state and the code owners' review. `push-to-pull-request-branch` keeps the
kernel paths as its list.
