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
[Change the workflows](#change-the-workflows)). There are no periodic scans:
[`shepherd-wake.yml`](../../../.github/workflows/shepherd-wake.yml) brings the shepherd back to a request on
events (see [On events](#on-events)).

## Ask for something

Write the request in your own words ("make Kimi-K3's GEMMs 20% faster", "bring `bmm_n128_k512` as close to its
roofline as it gets", "write kernels for the GEMM schemas that have none, and keep going") and label the issue
`shepherd`, or start the shepherd by hand with the issue's number
(`gh workflow run shepherd.lock.yml -f item_number=<n>`). A label or `item_number` starts a targeted run in
that issue's group.
Whoever labels it or starts the run must have write access to the repository (gh-aw's default `roles`). A request
can name what to optimize (schemas, a model, an op), how far (a speedup; the default is AKLR's entry bar) and
limits (loop hours, number of campaigns, a deadline) within the ranges the kernel playbook's `## Task configuration` gives.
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

1. **Entry.** A member with write access labels an issue to start `shepherd` for that issue.
   After that, a pass over one request is started by [`shepherd-wake.yml`](../../../.github/workflows/shepherd-wake.yml)
   when one of its campaigns' runs ends, however it ended (see [On events](#on-events)); it calls
   `shepherd.lock.yml` (`workflow_call`) with that request. A run by hand without `item_number` or `pr` is a
   fan-out with no agent: a job lists every issue labeled `shepherd:running`, open or closed, and
   dispatches `shepherd.lock.yml -f item_number=<n>` for each, which resumes that request in a pass of its
   own. Every run works on one request. A pass waits in its issue's group `shepherd-issue-<n>` (`queue: max`,
   cancelling none that runs; GitHub keeps at most 100 waiting in a group and cancels any more), shared by that issue's labeled, manual and resumed passes, the `diagnose-stops` runs for that
   issue and `run-on-safe`'s jobs `publish-track` and `publish-running` for it: one of them at a time writes the issue's comment and
   file, and passes over different requests run side by side. A fan-out run is in a group of its own
   (`shepherd-fanout-<run id>`), and so is a pull request's routing (`shepherd-pr-<run id>`).
2. **Route.** The agent records `Playbook: <name>` in the issue's file. It reads the
   [kernel playbook](playbooks/optimize-and-deliver-kernels.md) or the
   [ordinary task playbook](playbooks/ordinary-task.md) and follows it in the same run. A request asking
   why the shepherd stopped goes to `diagnose-stops` through the `shepherd:needs-diagnose` label.
   A later pass uses the recorded route. It replaces the label
   `shepherd` by the request's status (`replace-label`), so the issue is never without one. Each request
   has one file, `<issue>.md`, on the branch `memory/shepherd` (`repo-memory`, shared with `diagnose-stops`): the
   text as labeled, its playbook, the gate, the plan, the campaigns, the pull requests and a log. Agents
   read and write it; nothing is counted from it. A run keeps only its own issue's file: its `repo-memory`
   `file-glob` is `<issue>.md`, so gh-aw drops any other file before it pushes, and passes over different
   requests never revert each other's files.
3. **Gate.** Following the kernel playbook, the agent writes the request's **gate** from the text: the target schemas (or
   some of their Points), the rows a result has to reach (`performance` `speedup` `at_least` 1.2, say) and a
   budget. It derives each campaign's configuration (its loop hours, how many share a pod) from what the
   request asks and how hard the target is, comments the gate and starts the campaigns at once.
4. **Campaign.** The agent starts campaigns with gh-aw's `dispatch-workflow` (`run_on_safe`, at most 32
   per pass): each call is a run of the hand-written workflow `run-on-safe` on `main`, with `task`,
   `issue`, a Primus-SaFE `workspace`, optional pod sizes (strings of whole numbers) and `payload`, a JSON string with the first
   target's `slug`, `model` and 1 to 4 `targets`. The run is titled `campaign #<issue> <slug> x<count>`.
   Its campaigns share the run's pod and run there one after another. In the pod, as a user without privileges,
   each campaign is prepared by a script, optimized by KernelForge's forge-loop under an agent, and checked
   by a script in a clone with no model access. The check refuses a pod whose minutes leave a campaign no
   loop (see [The campaign](#the-campaign)). The run keeps `result.json`, the log tail and the patch of
   each campaign's commits as its artifact `campaign-<run attempt>`. A campaign may carry `start_from`, its target's branch
   `shepherd/<issue>-<slug>`: it starts from that branch's tip and returns only what it adds.
5. **Pods.** Nothing holds a GPU while no campaign needs one. The agent reads Primus-SaFE through a
   read-only MCP server (`workflows/shared/safe-mcp.md`) and picks each run's workspace and pod sizes.
   The run's jobs `check`, `provision`, `wait`, `execute` and `cleanup` run on the dedicated SaFE runner pool
   `aklr-shepherd-safe` (see [The SaFE runner](#the-safe-runner)). `check` checks the call. `provision`
   admits the run while fewer than `max_concurrent` shepherd pods have not ended, submits the pod
   with as many GPUs as the targets' schema requires (`shepherd-<run id>-<attempt>`), whose entry point only sleeps, and keeps the workload as `workload.json`,
   the only file of the artifact `safe-workload-<run attempt>`, which the pass's `index.json` reads.
   `wait` waits for the pod (`Wait for SaFE pod`), `execute` runs the campaigns in it over SSH (`Run campaigns as
   UID 65534`) and deletes the pod however that ended; `cleanup` deletes it when `execute` did not. None of
   them registers a runner or writes to the issue: the run's jobs [`publish-track` and `publish-running`](#the-track), on
   `aklr-shepherd`, put the run's and the pod's links in its targets' rows of the request's comment and advance `queued` to `running` once the pod is ready. A pod
   that never starts ends its run (see [The job of a run](#the-job-of-a-run)).
   No agent stops or deletes a pod.
6. **Judge.** `shepherd-wake` starts a pass when the run completes on `main`, however it ended. Before the
   agent of such a pass starts (not of one a label started on a new request, which has nothing to harvest), a step runs `scripts/campaign/manager.py collect-results`, which downloads the artifacts of the campaigns of the last days to
   `/tmp/gh-aw/agent/shepherd-campaigns/` with an `index.json`. The agent reads that as data, judges each
   campaign against the gate and keeps **one branch and one draft pull request per target**,
   `shepherd/<issue>-<slug>`: the first round with a verified gain applies its patch and opens the pull
   request (`create-pull-request`, the branch keeps its name); each later round with a gain adds its patch to
   the same pull request (`push-to-pull-request-branch`). A pull request below the gate stays a draft and says
   how far it is. What the rounds learned goes into the target's pull request, or into a pull request of its
   own that changes only the kernel optimization book. A pull request that changes a kernel gets the label
   `ci:gpu`, its GPU CI being the independent check; one of knowledge alone does not.
7. **Finish.** When nothing is left, the agent comments the outcome and sets `shepherd:done`, or `idle` when
   more could still pay.

The agents hold no key and write only through gh-aw safe outputs. The secret `SHEPHERD_SAFE_API_KEY` is
read by the MCP gateway (the agent's container is started without it, and its tools there only read). On
the dedicated SaFE runner, `run-on-safe`'s jobs use the `USER_APIKEY`
the platform injects into the runner's environment, or else `SAFE_API_KEY`, which each job sets from
`SHEPHERD_SAFE_API_KEY`. The agents of the shepherd and `diagnose-stops` do not have
`workload_get`, since a workload's whole spec is not theirs to read, and their firewall blocks
`global.primus-safe.amd.com`: only the gateway reaches it. No pod sees the SaFE key, and nothing of
GitHub's reaches a pod: the pod's `entryPoints` only sleep, and `execute` copies the checked campaigns and
the runtime into it. The `GITHUB_TOKEN` of `provision` and `execute` holds only `contents: read`, and
neither of them writes to GitHub but their artifacts. The campaign runs as UID 65534 (`nobody`) without capabilities, in a directory of its
own: it is given the model gateway's key and nothing of GitHub, and root's copy of the scripts is out of
its reach.

The shepherd's safe-output step `Write for this run's request alone` reads the agent's outputs before
gh-aw's handler writes any. Each `add_comment`, `push_to_pull_request_branch`, `add_labels`,
`create_pull_request`, `dispatch_workflow` and `replace_label` may carry only its type's canonical fields
(those gh-aw's validation declares for it, without `repo`) and `type`, `output_id` and `depends-on`: an
alias of a field (`issue_number`, `pr-number`, `pullRequestNumber`, ...), `comment_id`, `repo` or any
unknown field refuses it. `add_comment` names the request or a pull request the shepherd opened for it in
`item_number`, `push_to_pull_request_branch` and `add_labels` such a pull request in `pull_request_number`
and `item_number`; `create_pull_request` is on a branch `shepherd/<issue>-<slug>`; `dispatch_workflow`
takes only `run-on-safe`'s inputs, with `issue` the request. One output refused, the step fails the run and
writes none of them.

## On events

The shepherd comes back to a request on events alone, with no periodic scans, no timer and no service of
its own: `shepherd-wake.yml` has one trigger, `workflow_run` `completed` of `run-on-safe` on `main`.

1. `publish-track` starts once `provision` has recorded the pod and writes the targets' `Track` as
   `queued` (or `running` if the pod is already ready), and `publish-running` runs once `wait` finds the pod
   ready to advance `queued` to `running`, as [The Track](#the-track) says.
2. A pod that never starts needs no timer and no agent: SaFE stops a workload that stays pending too
   long, `Wait for SaFE pod` fails when the workload fails or its own wait limit passes, `execute` (or
   else `cleanup`) deletes the pod, and the run completes. Every run attempt on `main` that ends, however
   it ended, starts a wake.
3. `preflight` runs `scripts/wake_preflight.py preflight` with no agent. It takes the request's issue from the
   completed run's title (`campaign #<issue> ...`) and routes by the run's attempt. It drops stale attempts,
   requests that have lost the `shepherd:running` label, wakes already handled and anything started by a
   bot other than `aklr-shepherd[bot]` or a person without write access. The `resume` job then calls
   `shepherd.lock.yml` with `resume_issue`, `resume_run_id` and `resume_attempt`.
4. That pass works on that one request alone. The agent logs the wake's run and attempt, and a repeated or
   late wake changes nothing. A run that completed with `failure` is harvested all the same: campaigns that
   ran may have returned files. The pass reruns a target only for a cause that may not repeat: a run whose
   pod was lost or never started, or whose step `Run campaigns as UID 65534` never started, runs again
   once, in another workspace. A deterministic failure (`prepare` refused the target, a Point needs more
   GPUs than the pod has, the same error as the last round) is never run again as it was, and a crash
   whose cause `log_tail.txt` does not name stops the request.
5. A pass leaves a request `shepherd:running` only with a run queued, in progress or just dispatched,
   since nothing else brings it back. For the same reason `diagnose-stops` returns a request to
   `shepherd:running` only while one of its runs is queued or in progress; otherwise it sets
   `shepherd:needs-owner`, and the owner labels the issue `shepherd` again to go on.

A wake's title, `shepherd-wake <run id>-<attempt> completed`, is its key and its concurrency group: a
duplicate waits for the first and then drops at `preflight`; wakes of other runs never wait for each other.

## When it stops

The shepherd never asks you: a request it cannot go on with (a target they cannot resolve,
a limit it does not fit, a failure that repeats) gets a `Stopping:` line in its file, with what stopped it.
From then on it dispatches nothing, but its runs still end and are harvested, deliveries included: their
wakes are its only way back. Only the pass that finds none of its runs `queued` or `in_progress` writes
every target's final status and then sets `shepherd:needs-diagnose`. The shepherd's safe outputs enforce
this: `check_request` lists the request's runs of `run-on-safe` not ended before the agent starts, and the
agent's prompt and `manager.py collect-results` get that list. Unless the list is exactly `[]` (a run is
listed, or the list could not be read), gh-aw's own `replace-label` takes `shepherd:running` alone as its
`label_to_add` (`allowed-add` is `${{ needs.check_request.outputs.open_runs == '[]' && '*' ||
'shepherd:running' }}`): it refuses a call that sets another status, and that call alone, so the issue
keeps its label, the pass's other outputs are written, and `safe_outputs` fails. A pass that dispatches a
run and sets any status but `shepherd:running` writes nothing: the safe-output step fails the run before
gh-aw's handler starts. Either failed run goes to `diagnose-stops` like any other.
The diagnosis workflow ([`workflows/diagnose-stops.md`](workflows/diagnose-stops.md)) is started by that label, at once,
and by a `main` run of `shepherd`, `shepherd-wake`, `maintain-pull-requests`, `fortnightly-release`,
`fortnightly-stack-upgrade`, `weekly-book-update` or `run-on-safe` that ends `failure` or `timed_out`. It settles a labeled request and returns it to `shepherd:running`, or asks you with
`shepherd:needs-owner`, which only it sets. A run-triggered pass first filters the run in its `pre_activation` job,
without an agent: a campaign counts once it has failed a second time, and a failed run of `run-on-safe`
whose request is still `shepherd:running` is not a stop at all,
since its wake resumes the shepherd, which harvests it. A failed wake of a request still
`shepherd:running` is no stop when the wake or its campaign has been run again since, or another wake of
that request has resumed it since: a wake that completed with `success` whose job `resume / agent`
succeeded and started after the failed wake last changed (its `updated_at`). A wake that is still
requested, queued, waiting or in progress, or one whose agent started before that, suppresses nothing:
it may still fail, and the failed one is diagnosed or run again. Otherwise a wake whose
first attempt failed only on a network error before its agent started, in its failed step up to and with
its first error line, is run again once, whole, instead of diagnosed; an attempt GitHub reports malformed,
or a listing of wakes it cannot read whole, is diagnosed. A release whose only
failed job is a rejected `approve` is no stop. Otherwise the agent's jobs are skipped. It reads a failed run's logs
with the `agentic-workflows` tool, the request's campaigns with its GitHub tools, and their pods' phases,
events and logs, while SaFE still has them, with the same read-only `primus-safe` tools as the shepherd. A run for one issue (its label,
or `issue` by hand) waits in that issue's group `shepherd-issue-<n>` and keeps only that issue's file of
the repo memory; a run a failed run started, or a sweep by hand, is in a group of its own and writes no
repo memory and changes no label, reporting by comment or issue alone. A failed run whose title names its
request (a pass of `shepherd` on an issue, a campaign of `run-on-safe`, or a wake of a campaign's attempt,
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
| [`workflows/`](workflows) | The gh-aw sources of `shepherd` (issues and PR routing), `maintain-pull-requests` (one PR), `diagnose-stops` (failures), the scheduled and CI-driven `fortnightly-stack-upgrade` and `fortnightly-release`, and the weekly `weekly-book-update`, and the imports under `shared/`. GitHub runs their locks in `.github/workflows/`. |
| [`compile_workflows.sh`](compile_workflows.sh) | Compiles the sources and publishes their locks; `--check` only compares. See [Change the workflows](#change-the-workflows). |
| [`.github/workflows/shepherd-wake.yml`](../../../.github/workflows/shepherd-wake.yml), [`scripts/wake_preflight.py`](scripts/wake_preflight.py) | Hand-written: a `run-on-safe` run attempt's end on `main`, however it ended, checked by `wake_preflight.py preflight` and resumed as one request's pass of `shepherd.lock.yml`. |
| [`workflows/shared/safe-mcp.md`](workflows/shared/safe-mcp.md) | Primus-SaFE's read-only MCP server, how agents read it, and its `## Resource configuration`: `allowed_workspaces`, per-GPU `defaults` and `limits` for `cpu`, `memory_gi`, `shared_memory_gi` and `ephemeral_storage_gi`, `timeout_minutes`, and `max_concurrent`. Every pod is a `PyTorchJob` whose MI355X GPU count is derived by `check` from its targets' schema (`ranks`); its image is `stack.json`'s `aiter_image`, and `workload.py`'s API origin comes from the MCP URL. The shepherd and `diagnose-stops` have it in their prompts; `scripts/safe/config.py` reads and scales its resources for `workload.py`, from this path in the run's checkout. |
| [`scripts/safe/`](scripts/safe) | `config.py` names the pod sizes (`RESOURCE_FIELDS`, `SCALED_RESOURCE_FIELDS`) and reads and scales the resource configuration for a pod's GPU count; only its `safe_origin` parses the frontmatter, with PyYAML imported there, so `scripts/campaign/manager.py` and the pods need no PyYAML. `client.py` is the SaFE API client (its origin, TLS trust, errors and retries). `workload.py` submits the pod (`provision`) under the workload id `shepherd-<repo_id>-<run_id>-<attempt>` it derives from the run attempt and, in `execute`'s step `Delete SaFE workload` or the job `cleanup`, deletes that one workload of the run attempt (its command `cleanup`). `ssh.py` reaches the pod over SaFE's SSH, trusting only the host keys of `SHEPHERD_SAFE_KNOWN_HOSTS`, which it writes to a temporary file of its own when it runs: it is `wait`'s step `Wait for SaFE pod` (`wait`) and `execute`/`cleanup`'s step `Revoke temporary SSH key` (`revoke`). |
| [`scripts/campaign/`](scripts/campaign) | The kernel playbook's own code (see [Kernel campaigns](#kernel-campaigns)). On the runner: `manager.py` (checks a campaign, fetches what campaigns returned), `execute.py` (`execute`'s step `Run campaigns as UID 65534`, over `scripts/safe/ssh.py`) and `track.py` (`run-on-safe`'s jobs `publish-track` and `publish-running`: the Track links and status). In the pod, `pod/` is the trusted supervisor and collector: `run.sh` (what that step runs in the pod as root), `reap.py` (ends every process a campaign left), `collect_outputs.py` (takes in what each campaign returned, or writes the outputs of one that did not start), `result.py` (the returned files and the shape of `result.json`, which `runtime/campaign_io.py` shares) and `read_output.py` (reads one returned file, run after `setpriv` as the campaign's user). `runtime/` is what a campaign runs as its user, copied whole into each campaign's own directory in the pod, with its agent's prompt `campaign.md`. Only `pod/` and `runtime/` go into the pod. |
| [`scripts/github/`](scripts/github), [`scripts/http_transport.py`](scripts/http_transport.py) | What the scripts share, standard library alone: `http_transport.py` is the HTTPS transport of `github/api.py` and `safe/client.py`; `api.py` reads GitHub's REST API (pages, errors), and `run_on_safe.py` is what they agree on about a `run-on-safe` run (its published path, its title, its jobs `provision`, `wait` and `execute` and an attempt's state from them). |
| [`playbooks/`](playbooks) | Each agent reads its task instructions from `main`. The kernel playbook also defines campaign limits under `## Task configuration`. [`example-playbook.md`](playbooks/example-playbook.md) is a template for issue playbooks. |
| [`.github/workflows/run-on-safe.yml`](../../../.github/workflows/run-on-safe.yml) | Written by hand there, with no agent of gh-aw's. `run-on-safe` is the campaign's workflow: its jobs `check`, `provision`, `wait`, `execute` and `cleanup`, on `aklr-shepherd-safe`, check the call, admit and submit the pod, wait for it, run the campaigns in it over SSH and delete it (see [The job of a run](#the-job-of-a-run)); its jobs `publish-track` and `publish-running`, on `aklr-shepherd`, write the run's `Track` and `running` status (see [The Track](#the-track)); the run's end wakes `shepherd-wake`. |
| [`workflows/shared/run-on-safe.md`](workflows/shared/run-on-safe.md) | Grants the issue agent the `run_on_safe` tool, at most 32 calls a pass. The kernel playbook decides when to use it and how to choose a workspace. |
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
    `shepherd-wake` passes these three secrets and the optional `SHEPHERD_SAFE_CA` to `shepherd.lock.yml`, not `secrets: inherit`.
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
  write and `Actions` read, to read the run's attempt and its `execute`, and the manual fan-out one with
  `Actions` write, to dispatch a pass per request. Install these permissions on the App; it needs no
  `Administration`. See [The GPU pods](#the-gpu-pods).
- **Primus-SaFE.** A pod must reach GitHub and the model gateway, and the SaFE runner must reach the pod
  over SaFE's SSH.
- **The image** (`stack.json`'s `aiter_image`) has `bash`, `git`, `curl`, `tar`, `setpriv`, `flock` and
  `python3`. It runs no Docker; a campaign gets no `SHEPHERD_IMAGE` or `SHEPHERD_CARD`.
- **Nothing running.** Merge a change to the shepherd when no campaign is `queued` or `in_progress` and no
  request is `shepherd:running`: a campaign started under the old design returns its results in a form the
  new one does not read.

The model gateway's URL is not a variable: `workflows/shared/agent-base.md` names it
(`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

### Check a deployment

Before the first real dispatch, and after a change to the SaFE account, the image or the runners:

1. On each `aklr-shepherd` runner, `python3 -I -c 'import yaml'` succeeds. The SaFE runner brings its own
   PyYAML in each job (see [The SaFE runner](#the-safe-runner)).
2. `SHEPHERD_APP_PRIVATE_KEY`, `SHEPHERD_SAFE_API_KEY` and `SHEPHERD_LLM_API_KEY` are each set in the
   `shepherd` environment or as repository secrets; in a fork, repository secrets are enough.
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

No service runs beside the workflows. The shepherd's agent reads Primus-SaFE through its MCP server
(`https://global.primus-safe.amd.com/api/v1/safe-mcp/mcp`), with only the reading tools
`workflows/shared/safe-mcp.md` lists, and writes nothing there.

- **`run_on_safe`** is gh-aw's `dispatch-workflow` to `run-on-safe` on `main`. When a pass labels a
  request `shepherd:running`, the dispatches depend on that `replace_label`. The run's job `provision`
  submits the pod only after `check` passed (`scripts/campaign/manager.py check`): a workspace of
  `allowed_workspaces`, every size within `limits`, fewer than `max_concurrent` shepherd pods not yet
  ended when it lists them, orphans included, the pod
  `shepherd-<run id>-<attempt>`, whose workload id `shepherd-<repo_id>-<run_id>-<attempt>` the attempt
  itself names, in `stack.json`'s `aiter_image` at the run's commit of `main`. Its
  `workload_id` goes from `provision` to `execute`, which deletes the pod however it ended; `cleanup`,
  which deletes it when `execute` did not, derives the same id from the attempt; the artifact `safe-workload-<attempt>` is the run's
  own record of its pod.

The agent matches a dispatched run by issue, first slug and count to the one run not yet in the request's
file, then its pod by the `workload_id` and `workspace` the index has for that run's current attempt, or,
while the index has none for it (a run still provisioning, a record that failed, a run from before
records), from the pod link `publish-track` wrote beside that run in `Track`. It reads no job's log for
it. It never waits for SaFE to list a pod, which the run has deleted once it ended, and keeps
both links in `Track`. It records run id, attempt, workload id and workspace in the request's file; an
ambiguous match is left for a later pass. GPUs may be scarce for hours,
so a pod may stay `Pending` for hours before SaFE stops it. `Wait for SaFE pod` fails when the workload
fails or its own wait limit passes ([The job of a run](#the-job-of-a-run) has the limits); the run
deletes the pod, and its end wakes the request. A pass never stops or deletes a pod. An index with
`complete: false` (GitHub listed fewer runs than were created) proves no run
absent from it ended: the pass dispatches nothing for a target such a run may hold.

A call of the agent's is not yet an action. `run_on_safe` acts in a safe-output job after the agent ends,
and may refuse or fail; `provision` and `execute` act later still, and the campaigns start only once the
pod runs. A
pass reads what happened, never what it asked for. A change to the resource configuration,
`scripts/safe/` or `stack.json`'s `aiter_image` takes effect with the next run from `main`.

The `primus-safe` server is optional (`required: false`): when its connectivity check fails (an empty
or missing secret gives 401, or SaFE is down), gh-aw v1.2.2's gateway only warns and starts with its other
servers. The agent then does not guess: it takes workspaces from `allowed_workspaces` in their listed
order with the `defaults` sizes and logs that SaFE could not be read. Matching pods needs no SaFE.

## Kernel campaigns

How a campaign of the kernel playbook runs and what it returns. Of the values named here, `runner` is the
json block of the section "Resource configuration" of
[`workflows/shared/safe-mcp.md`](workflows/shared/safe-mcp.md), which `scripts/safe/workload.py` reads and
`scripts/campaign/manager.py` does not; the image is `stack.json`'s `aiter_image`, and `limits`,
`campaign`, `runtime` and `results` are the playbook's own, the `json` block of the section "Task
configuration" in [`playbooks/optimize-and-deliver-kernels.md`](playbooks/optimize-and-deliver-kernels.md).

The shepherd's agent, following the playbook, starts a run of the workflow `run-on-safe`
(`.github/workflows/run-on-safe.yml`) with gh-aw's `dispatch-workflow` tool `run_on_safe`, on `main`, at most 32 a pass:
`task` `optimize-and-deliver-kernels`, `issue`, `workspace`, optional pod sizes as strings of whole numbers,
and `payload`, a JSON string `{"slug", "model", "targets"}` with 1 to `limits.campaigns_per_gpu.max`
targets. The agent chooses the workspace and sizes within `runner`; the image, entry command and runner
are not its to give.

| Value | More about it |
|---|---|
| `runner.allowed_workspaces` | The agent picks one per run from what Primus-SaFE's MCP tools show free, within any quota they report; `provision` refuses any other. |
| `runner.defaults`, `runner.limits` | The pod's per-GPU sizes when the call gives none, and the ranges a call's sizes stay within: for a pod of `N` GPUs (derived by `check` from its targets' schema `ranks`), `defaults` and `limits.*.max` for `cpu`, `memory_gi`, `shared_memory_gi` and `ephemeral_storage_gi` scale by `N`, while `min` and `timeout_minutes` do not. |
| `runner.defaults.ephemeral_storage_gi` | What the campaign writes in the pod (its clones, its environment, its caches), not the image. |
| `runner.defaults.timeout_minutes` | SaFE's time limit of a pod, counted from when it runs: it must cover the 320 minutes of `execute`'s step `Run campaigns as UID 65534` (`campaign.timeout_minutes` and 20 more), and at least `limits.loop_hours.max` and 90 minutes more. It and `runner.limits.timeout_minutes.max` are 360: SaFE refuses a longer timeout in the allowed workspaces without the long-runtime grant. A test holds all three. |
| `runner.max_concurrent` | 32: the most shepherd pods not yet ended at once over every allowed workspace, orphans included; `provision` refuses a run when it lists this many. Runs' `provision` jobs take turns, so no two count at once. It bounds SaFE's pods, not the SaFE runner pool. |
| `campaign.timeout_minutes` | The limit of `execute`'s step `Run campaigns as UID 65534` in `run-on-safe.yml` is 20 minutes more. |
| `runtime` | The baseline AITER is `stack.json`'s at the campaign's main commit. |
| `limits.campaigns_per_request` | A run's title says how many campaigns it has; nothing is counted from the request's memory. |
| `limits.loop_hours.min` | A loop surveys for some 45 minutes before its first round of some 20. |
| `results.artifact_max_mb` | Packed or unpacked. A run's artifact may be `limits.campaigns_per_gpu.max` times that. |

### The job of a run

A run has seven jobs, all in the `shepherd` environment, only on `main` and only for a run
`aklr-shepherd[bot]` dispatched: `check`, `provision`, `wait`, `execute` and `cleanup` on
[the SaFE runner](#the-safe-runner), and `publish-track` and `publish-running` on `aklr-shepherd`. `provision` and `execute`
hold only `contents: read`. Each checks out `github.sha`, the commit of `main` the run was dispatched at: a run's scripts, configuration,
`stack.json` and playbook are those of one commit, however long it queues.

1. `check` fails at once when `task` is not `optimize-and-deliver-kernels` or `SHEPHERD_SAFE_KNOWN_HOSTS`
   is empty, then `scripts/campaign/manager.py check` with `SHEPHERD_INPUTS_JSON` checks the call into
   `$RUNNER_TEMP/campaign` before anything is spent (see [The campaign](#the-campaign)). The checked
   campaign is kept for a day as the artifact `campaign-input-<run attempt>`.
2. `provision` runs one at a time across all runs, in the group `shepherd-safe-provision` (`queue: max`,
   cancelling none; GitHub keeps at most 100 waiting in a group and cancels any more).
   [`scripts/safe/workload.py`](scripts/safe/workload.py) `provision` lists the shepherd pods not yet
   ended in every allowed workspace, refuses the run at `max_concurrent`, and submits one pod named
   `shepherd-<run id>-<run attempt>`: one replica with the GPU count `check` derived from its targets' schema (`POD_GPUS`), in the image, whose entry point only sleeps
   until the pod's time limit. No credential is in the pod's `entryPoints`. The pod's `workloadId` is not
   SaFE's to choose: the attempt names it `shepherd-<repo_id>-<run_id>-<attempt>` (the repository's id,
   the run's id and its attempt), so a create that SaFE answers late, or answers `409`, finds the same
   workload again instead of starting another. Before it counts, `workload.py` reads its own SaFE user
   (`GET /api/v1/users/self`), and it takes a workload for the attempt's only when SaFE has it with that
   `workloadId`, that `displayName`, the run's `workspace`, that user as its `userId` and the kind
   `PyTorchJob`. It holds the group until SaFE lists the new pod, at most 120 seconds, so the next run
   counts it; that listing asks only for the run's workspace and workload id. A pod it cannot see listed it
   deletes. The job keeps the workload, with the run id, as `workload.json`, exactly `{workload_id,
   workspace, run_id, workload_name, attempt}`, in the artifact `safe-workload-<run attempt>`; a record
   missing one of them fails the job, and `cleanup` deletes the pod.
3. `publish-track` starts once `provision` succeeded, on `aklr-shepherd` in the issue's group
   `shepherd-issue-<issue>`, and puts the run's and the pod's links in `Track` (see
   [The Track](#the-track)); its failure loses only that write.
4. `wait` runs `Wait for SaFE pod` (`scripts/safe/ssh.py wait`, job `timeout-minutes: 390`) on
   `aklr-shepherd-safe`: it waits until the pod runs with an `sshCommand`, and fails at once when the
   workload is `Failed`, `Evicted` or `Stopped`; it names SaFE's pending timeout only when a `Stopped`
   workload never started (no `startTime`) and its `AdminStopped` condition is `True` with SaFE's message
   `the workload has been pending longer than its pending timeout`. `workload.py` sets SaFE's
   `pendingTimeout` to 21600 seconds from the workload's creation, apart from its running `timeout`.
   Separately, `ssh.py` starts no SaFE request, a retry included, 365 minutes after it began waiting, and
   then fails. The step sets no `timeout-minutes`, whose documented maximum is 360; the runner may still end
   the step earlier.
5. `publish-running` starts once `provision` and `wait` succeeded, on `aklr-shepherd` in the issue's group
   `shepherd-issue-<issue>`, and runs the same `track.py` step to advance `queued` to `running`; its failure
   loses only that write.
6. `execute` starts once `provision` and `wait` succeeded (`timeout-minutes: 360`), downloads
   `campaign-input-<run attempt>` and runs these steps, each that reads SaFE
   with the run's `workspace` as `WORKSPACE`:
   - `Run campaigns as UID 65534` runs `scripts/campaign/execute.py` (at most 320 minutes), which reaches the pod over SSH, copies the checked specs and the runtime into it, runs
     the campaigns there as UID 65534 (see [The campaign](#the-campaign)), and brings their outputs back for
     the artifact `campaign-<run attempt>`. Only that step has the model gateway's key and URL. Both
     `Wait for SaFE pod` and `Run campaigns as UID 65534` trust only the host keys of
     `SHEPHERD_SAFE_KNOWN_HOSTS`.
   - `Delete SaFE workload` and `Revoke temporary SSH key` run however the steps before ended:
     `workload.py cleanup` deletes the attempt's one workload (`DELETE /api/v1/workloads/<id>`), only when
     SaFE has it as `provision` takes it for the attempt's (its id, `shepherd-<run id>-<run attempt>`, the
     run's `WORKSPACE`, its own user, `PyTorchJob`), and `ssh.py revoke` removes the attempt's SSH key. The
     job reports the pod released only when both succeeded.
7. `cleanup` runs once `provision`, `wait` and `execute` finished, unless `provision` was skipped or
   `execute` reported the pod released: when `provision` or `wait` failed or was cancelled, or when `execute`
   failed before or in those steps, never got a runner, or lost it. It derives the
   attempt's workload id itself, so it needs no output of `provision`, and deletes that one workload in
   the run's `WORKSPACE`, with the same checks; it scans no workspace for others. It revokes the attempt's
   SSH key.

An attempt has its own check, pod and artifacts. `provision` fails at once when `check` ran in another
attempt, and `wait` and `execute` when `provision` did, so "Re-run failed jobs" starts no pod and the failed
job asks for "Re-run all jobs".

A completed run on `main`, whatever its conclusion, starts a wake at once through `shepherd-wake`'s
`workflow_run`. While a run is in progress, it is `queued` until `wait`'s step `Wait for SaFE pod` succeeds
(and `running` once the pod is ready); once completed without artifacts, only when `execute`'s step
`Run campaigns as UID 65534` never started did the campaign not run.

### The Track

`run-on-safe`'s jobs `publish-track` (after `provision`) and `publish-running` (after `wait`) run on
`aklr-shepherd`, in the issue's group `shepherd-issue-<issue>` (`queue: max`): they write the request's comment between the
shepherd's passes over that request, never during one, and reads the comment as it is then. Its token is
the shepherd's App's, with `Issues` write and `Actions` read. `track.py` takes the issue, the run's
payload, the workload id and `provision`'s attempt from the job, and reads the run back from GitHub: a
dispatched run of `run-on-safe` on `main` by `aklr-shepherd[bot]`, titled for that issue, at that attempt
as its latest, whose `wait` has not failed and whose `execute`, when GitHub lists it yet, has not ended or
skipped `Run campaigns as UID 65534`; otherwise it writes nothing,
since the run's completion wakes the request and that pass writes the row. A listing it cannot read whole
or that names a job twice writes nothing. It puts the run's and the pod's links in `Track` of the
payload's targets' rows, refusing a row whose `Track` is another run's, and moves their `Status` forward
to `running` once `wait`'s step `Wait for SaFE pod` has succeeded, and `queued` before. Both jobs run the
same idempotent write: if the pod was already ready before `publish-track` ran, `publish-running` finds
nothing to change.
It never moves a row back and changes no other row.

A campaign whose pod is lost fails. One whose pod waits in its workspace's queue stays `queued`; the
shepherd's pass knows the pod from the index or its `Track` link and, while SaFE still lists it, reads its
phase and events with `workload_list` and `workload_events` (its agent has no `workload_get`), and changes
nothing there. The run bounds the wait: when SaFE stops a pod pending too long, `Wait for SaFE pod`'s
limit passes, or the workload is `Failed`, `Evicted` or `Stopped`, `execute`
fails and deletes the pod (or else `cleanup` does), and the run's end wakes the request. That pass runs the targets again once, in
another workspace, when the step `Run campaigns as UID 65534` never started, its index is complete and
the match is exact; an ambiguous match or an index with `complete: false` dispatches nothing.

### The campaign

A run's campaigns are `payload.targets`: a JSON list of 1 to `limits.campaigns_per_gpu.max` objects with
`schema`, `points`, `mode`, `backend`, `loop_hours` and `start_from`, `points` a list or null,
`loop_hours` a number or null, `start_from` a branch or null. `payload.slug` is the first target's slug and
`payload.model` the campaigns' model. The run is titled `campaign #<issue> <slug> x<count>`, `x1` for one.

`check` refuses, and the run fails before any pod starts, when: `task` is not
`optimize-and-deliver-kernels`; `payload` is not such an object, or `slug` is not lowercase letters, digits
and hyphens; the issue lacks the label
`shepherd:running` or is closed; the issue would have more than `limits.campaigns_per_request` campaigns
with this run's, counted over every page of the workflow's runs (a listing it cannot read whole refuses);
`targets` is not such a list or names a target twice; `timeout_minutes` is given and is not a number, or
for one campaign is under its `loop_hours` (`limits.loop_hours.default` for one left out) in minutes plus
90; for several, which run in turn, the pod's minutes (`timeout_minutes`, given or the default) leave any of
them a loop under 20 minutes: each gets a `slot_minutes` of the campaigns' minutes (`TIMEOUT_MINUTES`
below) divided by their number, less 5 minutes and a third of the slot, at most 75, for its setup and
checks, and its loop is at most its `loop_hours`, as `loop_budget` in `runtime/campaign_io.py` computes
for the check and again for each campaign in the pod;
for any campaign of the run: `loop_hours`
is outside `limits.loop_hours`; `schema` is not a schema file at the run's commit of `main`, or with `start_from` at that branch's tip, where an earlier
round may have replaced the target's schema, or `main`'s contracts do not parse it; `points` are not Points
of it, as `forge_task prepare --points` matches them (`scored_case_ids`: the same JSON values as the
schema's `workloads[].axes`, each Point once); a schema's `ranks` is not a positive integer, or targets sharing one pod require different GPU counts;
`mode` is not `new` or `reoptimize`; `backend` or `model` is not a plain name (letters, digits, `.`, `_`,
`-`, not starting with `-`), or `backend` is not one `forge_task prepare` takes (`flydsl`, `gluon`,
`triton`); `start_from` is not a branch `shepherd/<issue>-<slug>` of this issue
(lowercase letters, digits and hyphens) that exists in the repository. It prints every reason at once, as
`{"refused": [...]}`, in the step's log and the run's summary. For several campaigns it also prints each
one's `slot_minutes` and `max_loop_minutes`, a ceiling: the shared install and each `prepare` take
their minutes first. `points` narrow only the loop's score: `forge_task prepare --points` tags the other
Points `unscored`, and the baseline, stress, publish and validate still cover every Point of the schema.

Otherwise it writes each campaign's spec (`id` `c<run id>`, or `c<run id>-<n>` for the nth of `targets`,
from 0; `issue`, `target`, `mode`, `backend`,
`loop_hours`, `plateau_rounds`, `model`, and `start_from` as `{"branch", "sha"}`: the branch and its tip
when the check ran) and the campaigns' environment:

| Name | Value |
|---|---|
| `MAIN_SHA` | The commit of `main` the run was dispatched at, which `execute` checks out: the campaign starts from it. |
| `REPOSITORY` | `<owner>/<name>` of this repository. |
| `TIMEOUT_MINUTES` | `campaign.timeout_minutes`, at most the pod's `timeout_minutes` (the call's, or the resource configuration's default) less 30, so the outputs come back before SaFE ends the pod. |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort`. |
| `POD_GPUS` | The GPU count derived by `check` from the targets' schema `ranks`, which `provision` requests and `pod/run.sh` verifies. |
| `MAX_JOBS` | For several campaigns only: the pod's CPUs (the call's `cpu`, or the per-GPU default scaled by `POD_GPUS`): the compile jobs each may run, one campaign at a time. |

The check runs on the SaFE runner, not in the pod. The step `Run campaigns as UID 65534` then copies the
checked specs and this commit's scripts into the pod over SSH, into a directory only root reads, and runs
[`scripts/campaign/pod/run.sh`](scripts/campaign/pod/run.sh) there as root, the campaigns' trusted supervisor. It fails when the pod sees
another number of GPUs than `POD_GPUS`. It copies [`scripts/campaign/runtime/`](scripts/campaign/runtime) and
the spec into a directory of the campaign's own, and runs the campaign there with `setpriv` under `pod/reap.py`, which ends every process the campaign left: as UID 65534
(`nobody`) with the GPU devices' groups, no capability and no way to gain one. It gives the campaign the
values above, the image's runtime variables that name no credential, and the model gateway's key and URL.
The campaign is given no GitHub credential and clones the repository anonymously; the SaFE key never
reaches the pod. It shares the pod's network and whatever else the pod mounts that `nobody` may read.

**Several campaigns in one pod** run one after another, so each has the GPU alone and nothing waits for
it inside a time limit; the next starts only once every process of the one before has ended. Each is its
own `setpriv` process with its own directory, home, clone and caches, and its outputs are collected as
soon as it ends, whether it passed or failed. They share the runtime:
`pod/run.sh` first installs it once (`entrypoint.sh bootstrap`, `bootstrap.sh` into `RUNTIME_DIR`)
and makes it read-only; each campaign clones from it (`git clone --shared`). When the install fails or
the pod has no minutes left, the targets not yet run do not start, and every target keeps its own failure
outputs. The pod's `TIMEOUT_MINUTES` covers the install and every campaign: a campaign's own
`TIMEOUT_MINUTES` is the minutes left divided by the campaigns still to run, and it keeps a third of that,
at most 75 minutes, after its loop for finalizing and checks; a campaign that ends early leaves its time
to the next. The campaigns are of one issue and run as the same user: they are not isolated from each other.

`entrypoint.sh` runs `run_campaign.sh` under the time limit: it installs the runtime
(`bootstrap.sh`), prepares the task, lets an agent run KernelForge's forge-loop as `runtime/campaign.md`
says, and checks the result in a clone with no model access. `runtime/campaign.md` is the campaign agent's
prompt in the pod, not a playbook of the shepherd's. A campaign with `start_from` fetches the
branch's tip and starts from it, not from `main`; nothing merges `main` into it. It still prepares and
publishes with the runtime's `forge_task` (`FORGE_TASK`, of `MAIN_SHA`), so its driver is `main`'s whatever
the branch's copy is. Its log stays in the pod:
the job's log has only `execute.py`'s status lines, and the campaign's last 20,000 bytes come back as
`log_tail.txt`.

### What a campaign returns

The job takes three files the campaign left and keeps them as the artifact `campaign-<run attempt>`, named anew on every attempt:
`result.json`, `log_tail.txt` and `changes.patch`, the campaign's commits since `result.json`'s `start` as
`git format-patch` writes them. Of several campaigns, the nth one's files are in the artifact's folder
`<n>/`, from 0, in the order of `targets`.

As each campaign ends, `pod/collect_outputs.py collect` copies those files into a directory of root's in
the pod, and the step brings that directory back to the runner for the artifact; for a campaign that did not
start, `pod/collect_outputs.py unstarted` writes the three files with the reason.
Root opens nothing the campaign's user owns: `pod/read_output.py` reads each file after `setpriv` as that user (no
other group, no capability, no way to gain one), and a file is kept only when it is a regular file of at
most 16 MiB reached through no symbolic link, in any directory on its path or as the file itself. A file
that fails this, or takes over a minute to read, is left out of the artifact.

`result.json` has at least `id`, `issue`, `target`, `stage` (`started`, `prepare`, `loop`, `finalize`,
`validated`), `loop` (`session_status`, `termination_reason` and `iteration` of KernelForge's
`forge_experiments/run_state.json`; null when the loop never wrote one), `ended` (why the loop ended, from
`loop`: `gate`, `plateau`, `rounds`, `hours`, or `crashed` for a loop KernelForge did not record as ended
or ended for a reason `pod/result.py` does not know), `failure`, `start` (the commit the patch applies
to), `start_from`, `head`, `changed_files`, `checks`, `validation`, `validate_tail`, `stress_tail`,
`knowledge_commit` and `report`. `failure` is null only for a campaign whose steps all exited 0, ran
`prepare`, then `agent`, then `end` last, and whose loop ended as KernelForge recorded; `execute.py`
recomputes `ended` from `loop` and `failure` from the steps, and fails the step on any mismatch.
`validation` is the step `validate`'s summary of AKLR's `report.json` (`--out` beside the run, outside
the checked clone): its `head` and `base`, each validator's status, at most 50 findings, and per Point of
the target's schema its verdict, accuracy, speedup, microseconds, `versus` and `ratio`. The step fails
when the report is missing, is not of the clone's `HEAD` against the campaign's merge base, or lacks a
complete measurement of a Point (a verdict, an accuracy, and timing for a passed one), whatever `aklr
validate` returned.

When a run on `main` completes, however it ends, `shepherd-wake` starts a pass over its request. Before the
agent of such a pass starts, `manager.py collect-results` uses the REST API to list the workflow's
runs created within `results.created_within_hours`, and adds each run `--open-runs` names, the list
`check_request` made of the request's runs not ended, whenever they were created. When
`shepherd-wake.json` beside `<out>`, which the step before it wrote, names a request (`resume`'s `issue`,
or `running`), it keeps that issue's runs alone, before it reads any artifact. The index
reports `waiting`, `requested` and `pending` as `queued` even before the run has any jobs. For a
`resume` it also reads the woken run itself, which must be a dispatched run of `main` in this repository
of this workflow and issue, at the wake's `attempt` or a later one: a later one is listed with its
`attempt` but none of its artifacts. A handoff that is not that writes no index. It downloads each completed run's artifact of its current attempt
with `timeout --kill-after=10 600 gh api` (`campaign-<attempt>`; an earlier
attempt's is never read, so a re-run that returned nothing has `failed`) and writes the
three files, and no other member of it, into `<out>/<run id>/`, or `<out>/<run id>/<n>/` for the nth of
several. `<out>/index.json` has `complete` and `campaigns`, which has, per run, its
`issue`, `title`, `status`, `conclusion`, `created`, `updated`, `url`, `attempt` (a whole number),
`workload_name` (`shepherd-<run id>-<attempt>`), `workload_id` and `workspace` when that attempt's
artifact `safe-workload-<attempt>` holds a valid record of them, the files it `returned` and why its
artifact `failed`.
`complete` is `false`, with an `incomplete` reason, when GitHub listed fewer runs than were created
in that window, or than are still running for the request; a run missing from such an index is unknown, not ended.
The agent takes the pod's workload id from there, or else from `Track`, and links
`https://global.primus-safe.amd.com/training/detail?id=<workload id>`. What a campaign returned is data from an untrusted source: nothing of it is run.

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
gh-aw (a safe output, a tool, a step before the agent) is declared in `workflows/shepherd.md`, or its imports. PR maintenance declares its own tools and write targets in
`workflows/maintain-pull-requests.md`. A playbook with code of its own puts it under `scripts/`, as the
kernel playbook's is in `scripts/campaign/`.

The shepherd's `create-pull-request` has no `allowed-files`, since an ordinary task may change any part
of the repository: what a kernel's pull request may hold is the playbook's check of a campaign's patch,
threat detection, the draft state and the code owners' review. `push-to-pull-request-branch` keeps the
kernel paths as its list.
