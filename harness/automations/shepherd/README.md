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
the doctor is looking), `shepherd:needs-owner` (the doctor's question for you) or `shepherd:done`.

- Editing the issue changes nothing until you label it `shepherd` again. A changed text starts the request over.
- Labeling again without an edit means "go on".
- While the label `shepherd` is on the issue, the shepherd has not answered yet, or its run failed.
- Closing the issue stops the request: the next pass marks it `done` and starts nothing more; a campaign
  that runs ends by itself. Open pull requests stay. Merging is always a person's.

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
   when one of its campaigns' runs ends or reaches its queue deadline (see [On events](#on-events)); it calls
   `shepherd.lock.yml` (`workflow_call`) with that request. A run by hand without `item_number` or `pr` is a
   fan-out with no agent: a job lists every issue labeled `shepherd:running`, open or closed, and
   dispatches `shepherd.lock.yml -f item_number=<n>` for each, which resumes that request in a pass of its
   own. Every run works on one request. A pass waits in its issue's group `shepherd-issue-<n>` (`queue: max`,
   never cancelling), shared by that issue's labeled, manual and resumed passes, the doctor's runs for that
   issue and `run-on-safe`'s `publish-track` for it: one of them at a time writes the issue's comment and
   file, and passes over different requests run side by side. A fan-out run is in a group of its own
   (`shepherd-fanout-<run id>`), and so is a pull request's routing (`shepherd-pr-<run id>`).
2. **Route.** The agent records `Playbook: <name>` in the issue's file. It reads the
   [kernel playbook](playbooks/optimize-and-deliver-kernels.md) or the
   [ordinary task playbook](playbooks/ordinary-task.md) and follows it in the same run. A request asking
   why the shepherd stopped goes to the doctor through the `shepherd:needs-diagnose` label.
   A later pass uses the recorded route. It replaces the label
   `shepherd` by the request's status (`replace-label`), so the issue is never without one. Each request
   has one file, `<issue>.md`, on the branch `memory/shepherd` (`repo-memory`, shared with the doctor): the
   text as labeled, its playbook, the gate, the plan, the campaigns, the pull requests and a log. Agents
   read and write it; nothing is counted from it. A run keeps only its own issue's file: its `repo-memory`
   `file-glob` is `<issue>.md`, so gh-aw drops any other file before it pushes, and passes over different
   requests never revert each other's files.
3. **Gate.** Following the kernel playbook, the agent writes the request's **gate** from the text: the target schemas (or
   some of their Points), the rows a result has to reach (`performance` `speedup` `at_least` 1.2, say) and a
   budget. It derives each campaign's configuration (its loop hours, how many share a GPU) from what the
   request asks and how hard the target is, comments the gate and starts the campaigns at once.
4. **Campaign.** The agent starts campaigns with gh-aw's `dispatch-workflow` (`run_on_safe`, at most 32
   per pass): each call is a run of the hand-written workflow `run-on-safe` on `main`, with `task`,
   `issue`, a Primus-SaFE `workspace`, optional pod sizes (strings of whole numbers) and `payload`, a JSON string with the first
   target's `slug`, `model` and 1 to 4 `targets`. The run is titled `campaign #<issue> <slug> x<count>`.
   Its campaigns share the run's pod and take turns on its GPU. In the pod, as a user without privileges,
   each campaign is prepared by a script, optimized by KernelForge's forge-loop under an agent, and checked
   by a script in a clone with no model access. A `timeout_minutes` the call gives must cover its longest
   `loop_hours` and 90 minutes more; the default does for any `loop_hours` the playbook allows. The run keeps `result.json`, the log tail and the patch of
   each campaign's commits as its artifact `campaign-<run attempt>`. A campaign may carry `start_from`, its target's branch
   `shepherd/<issue>-<slug>`: it starts from that branch's tip and returns only what it adds.
5. **Pods.** Nothing holds a GPU while no campaign needs one. The agent reads Primus-SaFE through a
   read-only MCP server (`workflows/shared/safe-mcp.md`) and picks each run's workspace and pod sizes.
   The run's job `provision`, on `aklr-shepherd`, runs `scripts/campaign/manager.py check` and then
   `scripts/safe/launcher.py provision`: it checks the workspace and sizes, registers a one-time runner
   with a random label `shepherd-jit-<12 hex>`, stores its registration in a SaFE secret of its own, and
   starts the one-GPU pod `shepherd-<run id>-<attempt>`, which mounts that secret. After a successful
   launch, `provision` adds the pod's SaFE link to its Actions step summary; that best-effort write never fails
   the job, and `provision` writes nothing to the issue.
   Its job `execute` runs on that label alone, and its job `cleanup` deletes the secret however the run
   ends. `run-on-safe`'s job `publish-track` puts the run's and the pod's links in the `planned` rows of the
   run's targets in the request's comment, with the status its `execute` has when it writes (see
   [Kernel campaigns](#kernel-campaigns)); later passes keep those links.
   A pod `Pending` for more than 6 hours, or `Failed` or `Evicted` before its campaign started, is
   cancelled by one pass and its targets run again only on a later pass that sees the run cancelled before its campaign began and the pod gone or ended.
   [Kernel campaigns](#kernel-campaigns) says how.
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

The agents hold no key and write only through gh-aw safe outputs. The SaFE key, the secret
`SHEPHERD_SAFE_API_KEY`, is read by the MCP gateway (the agent's container is started without it, and its tools there only read), by
`run-on-safe`'s jobs `provision`, which also holds the App's token that registers runners, and `cleanup`,
and by the safe-output job `cancel-safe-workload`. The agents of the shepherd and the doctor do not have
`workload_get`, since a workload's whole spec is not theirs to read, and their firewall blocks
`global.primus-safe.amd.com`: only the gateway reaches it. No pod sees either key. A pod gets one
registration, good for one runner and one job, as the file `/etc/secrets/<secret id>/jitconfig` of a
general secret only the SaFE account owns, never in its `entryPoints`. In the pod the runner is root: it
reads the file and makes `/etc/secrets` root's alone before it takes the job. The campaign runs as
`nobody` without capabilities, in a directory of its own: it is given the model gateway's key and nothing
of GitHub, and the registration, the runner's files and the job's token are out of its reach.

## On events

The shepherd comes back to a request on events alone, with no periodic scans and no service of its own:
GitHub holds the one queue deadline a run has.

1. Once SaFE has taken a run's pod, `provision`'s launcher dispatches `shepherd-wake.yml` on `main` with the
   inputs `run_id` and `run_attempt` (strings), with the token that registered the runner, which also has
   `Actions` write. `publish-track` then puts the run's and the pod's links in its targets' rows of the
   request's comment, as `queued` or `running` by what it reads of `execute` then. `execute` starting later
   wakes nothing: the row says `queued` until a later pass rewrites the comment.
2. A dispatched wake's job `queue_timeout` is in the environment `shepherd-queue-timeout`, whose 360-minute
   wait timer holds it before any runner takes it (`deployment: false`, so it leaves no deployment record).
   No runner, service or agent waits meanwhile. The run's end (`workflow_run` completed) starts another
   wake at once, which skips that job.
3. `preflight` runs `scripts/wake.py preflight` with no agent: only after a completion, or after a wait that
   succeeded, never past a skipped, failed or cancelled one. It drops stale attempts, requests that have
   lost the `shepherd:running` label, wakes already handled and anything dispatched by a bot other than
   `aklr-shepherd[bot]` or a person without write access. A queue deadline also needs the run's
   `execute` still waiting for its runner, and at least 360 minutes passed since the wake's run was created,
   after `provision` dispatched it, with no allowance for an earlier wake: one let through sooner for a
   request that still runs is refused, as a sign the wait timer is missing or too short. The `resume` job then calls
   `shepherd.lock.yml` with `resume_issue`, `resume_run_id`, `resume_attempt` and `resume_reason`
   (`completed` or `queue_timeout`).
4. That pass works on that one request alone. The agent logs the wake's run, attempt and reason, and a
   repeated or late wake changes nothing. A queue deadline whose pod is `Pending`, `Failed` or `Evicted` is
   cancelled; one whose pod is `Running` without its runner is diagnosed (`shepherd:needs-diagnose`). A
   cancelled run's targets run again only once the cancel and the pod's end are confirmed.
5. A pass leaves a request `shepherd:running` only with a run queued, in progress or just dispatched,
   since nothing else brings it back. For the same reason the doctor returns a request to
   `shepherd:running` only while one of its runs is queued or in progress; otherwise it sets
   `shepherd:needs-owner`, and the owner labels the issue `shepherd` again to go on.

A wake's title, `shepherd-wake <run id>-<attempt> <reason>`, is its key and its concurrency group: a
duplicate waits for the first and then drops at `preflight`; wakes of other runs never wait for each other.

## When it stops

The shepherd never asks you: a request it cannot go on with (a target they cannot resolve,
a limit it does not fit, a failure that repeats) gets the label `shepherd:needs-diagnose`, with what stopped it
in the request's file. The **doctor** ([`workflows/diagnose-stops.md`](workflows/diagnose-stops.md)) is started by that label, at once,
and by a `main` run of `shepherd`, `shepherd-wake`, `maintain-pull-requests`, `fortnightly-release`,
`fortnightly-stack-upgrade`, `weekly-book-update` or `run-on-safe` that ends `failure` or `timed_out`. It settles a labeled request and returns it to `shepherd:running`, or asks you with
`shepherd:needs-owner`, which only it sets. A run-triggered pass first filters the run in its `pre_activation` job,
without an agent: a campaign counts once it has failed a second time. A release whose only
failed job is a rejected `approve` is no stop. Otherwise the agent's jobs are skipped. It reads a failed run's logs
with the `agentic-workflows` tool, the request's campaigns with its GitHub tools, and their pods' phases,
events and logs with the same read-only `primus-safe` tools as the shepherd. A run for one issue (its label,
or `issue` by hand) waits in that issue's group `shepherd-issue-<n>` and keeps only that issue's file of
the repo memory; a run a failed run started, or a sweep by hand, is in a group of its own and writes no
repo memory and changes no label, reporting by comment or issue alone. A failed run whose title names its
request (a pass of `shepherd` on an issue, a campaign of `run-on-safe`, or a wake of a campaign's attempt,
read back from GitHub), held by `shepherd`, `shepherd:running` or `shepherd:needs-diagnose`, is handed over
instead: `pre_activation`, past its membership check and only for this repository's own run, dispatches the
doctor with that `issue` through the shepherd's app and starts no agent itself. That run waits in the issue's
group and skips its agent when the request has gone on since. A sweep by hand never hands over, and a run
the app started does not count as the last sweep. A cause in what its `allowed-files` lists (the playbooks,
the campaign's runtime `scripts/campaign/runtime/` and `harness/tests/shepherd/`) gets one draft pull
request. The workflow sources and `compile_workflows.sh`, the scripts that hold credentials or decide
wakes (`scripts/safe/`, `scripts/wake.py`, `scripts/github_api.py`) and anything under `.github/` are an
owner's: the doctor reports a fix there to an owner instead. A cause elsewhere gets a comment, or an
issue titled `[shepherd-doctor]` when no request is involved. Of a
request's status it changes only that: to go on after `shepherd:needs-owner`, fix the cause or edit the issue,
then label it again. A run of the shepherd that failed left
the label `shepherd` on the issue: take it off first, since only putting it on starts the shepherd.

gh-aw v1.2.2 also adds a `workflow_run` guard to `diagnose-stops.lock.yml`: an automatic run starts only when
the completed run is from this repository and that repository is not a fork. A fork gets no automatic doctor
run; in the fork, sweep recent failures by hand with `gh workflow run diagnose-stops.lock.yml --repo <owner>/<repo>`,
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
and starts no doctor (delete the draft, or let the next release replace it); retry a failed `publish` with
"Re-run failed jobs". While a release waits for approval, later runs of `fortnightly-release` wait behind it:
approve or reject it to let them run.
The wheel and the source distribution are signed with where they were built: check a downloaded file with
`gh attestation verify <file> --repo <owner>/<repo>`.
Stack upgrade PRs never block a release; code owners merge them when green. If upstream publishes again before
one is merged, it is closed and a new one is opened from `main`. The upgrade's agent cannot change anything
under `.github/`: a pull request or a push that does is refused, and what a new stack needs there (a check or
a time limit of CI's, the image table in `.github/README.md`) is changed on `main` by a person. A run of either workflow that fails or
times out on `main` starts the doctor.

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

`weekly-book-update` has a timer every Sunday at 21:13 Beijing time. It does nothing while a pull request labeled
`book-weekly` is open. Otherwise a script reads the pull requests merged into `main` in whole UTC days up to the day
before the run, from the day after the newest merged book pull request's window, or where the earliest unmerged one
started, or seven days back (the window is in the branch name, `book-weekly/<since>_<until>`): what their
descriptions gave up or did not run, their review threads, their fix and revert commits, and `main`'s later fixes of
their files. Its agent changes the book by those alone and leaves it smaller than it found it, by no set amount
(`maintenance/book_budget.py --check --weekly`), and opens one draft pull request labeled `book-weekly`. A pull request that changes anything but the
book's pages, the case pages' mappings to kernels and the measured points under `harness/scripts/kernel_book/`
(`maintenance/`, `CONTRIBUTING.md` and the scripts included) is refused.
A change only a GPU can confirm goes with a claim and a throwaway test: when the run ends,
`book-gpu-verify` runs them on a CI GPU node (`aklr-safe`, `gpu_job.sh`, at most 150 minutes, medium priority),
each on two GPUs, and judges them by rule (`scripts/book_verify.py`). `weekly-book-update` then starts on the pull
request: it keeps what both GPUs confirmed, with their values, takes back or rewrites the rest, and makes the pull
request ready for review; a script refuses a pull request that still holds a claim that did not pass. One GPU check
a pull request: GitHub starts no workflow when that update ends, so it writes no new claim. A person reviews and
merges it; a window whose pull request is closed unmerged is read again,
whole, and a window is at most 21 days: a longer one is read three weeks at a time.

- **Run now / another window**: `gh workflow run weekly-book-update.lock.yml [-f since=YYYY-MM-DD]`.
- **Stop**: disable `weekly-book-update` (and `book-gpu-verify`) on GitHub.
- **Failure**: a run of `weekly-book-update` that fails or times out on `main` (an agent cut off, a refused
  change, a push that did not land) starts the doctor; no job of the run starts it.

## The parts

| | |
|---|---|
| [`workflows/`](workflows) | The gh-aw sources of `shepherd` (issues and PR routing), `maintain-pull-requests` (one PR), `diagnose-stops` (failures), the scheduled and CI-driven `fortnightly-stack-upgrade` and `fortnightly-release`, and the weekly `weekly-book-update`, and the imports under `shared/`. GitHub runs their locks in `.github/workflows/`. |
| [`compile_workflows.sh`](compile_workflows.sh) | Compiles the sources and publishes their locks; `--check` only compares. See [Change the workflows](#change-the-workflows). |
| [`.github/workflows/shepherd-wake.yml`](../../../.github/workflows/shepherd-wake.yml), [`scripts/wake.py`](scripts/wake.py) | Hand-written: a `run-on-safe` run's end, or its queue deadline after the `shepherd-queue-timeout` environment's wait timer, checked by `wake.py preflight` and resumed as one request's pass of `shepherd.lock.yml`. |
| [`workflows/shared/safe-mcp.md`](workflows/shared/safe-mcp.md) | Primus-SaFE's read-only MCP server, how agents read it, and its `## Resource configuration`: `allowed_workspaces`, `defaults` and `limits` for `cpu`, `memory_gi`, `shared_memory_gi`, `ephemeral_storage_gi` and `timeout_minutes`, and `max_concurrent`. Every pod is a `PyTorchJob` with one MI355X GPU, fixed in code; its image is `stack.json`'s `aiter_image`, and the launcher's API origin comes from the MCP URL. The shepherd and the doctor have it in their prompts; `scripts/safe/config.py` reads its resources for the launcher, from this path in the run's checkout. |
| [`scripts/safe/`](scripts/safe) | `config.py` names the pod sizes (`RESOURCE_FIELDS`) and reads the resource configuration; only its `safe_origin` parses the frontmatter, with PyYAML imported there, so `scripts/campaign/manager.py` and the pods need no PyYAML. `run-on-safe`'s job `provision` runs `launcher.py` to check the call, register a one-time runner, store its secret and start its pod, undoing each step when a later one fails; its job `cleanup` runs it to delete the secret; the safe-output job `cancel-safe-workload` runs it to delete the exact pod of a run attempt; `start_jit_runner.sh` is what the pod runs. |
| [`scripts/campaign/`](scripts/campaign) | The kernel playbook's own code (see [Kernel campaigns](#kernel-campaigns)): `manager.py` (checks a campaign, takes in the pod what each campaign returned, fetches what campaigns returned), `read_output.py` (reads one returned file as the campaign's user for `manager.py take-outputs`) and `runtime/` (what a campaign runs, copied whole into each campaign's own directory in the pod, with its agent's prompt `campaign.md`). |
| [`scripts/github_api.py`](scripts/github_api.py), [`scripts/run_on_safe.py`](scripts/run_on_safe.py) | What the scripts share, standard library alone: reading GitHub's REST API (pages, errors), and what they agree on about a `run-on-safe` run (its published path, its title, its job `execute` and that job's states). |
| [`playbooks/`](playbooks) | Each agent reads its task instructions from `main`. The kernel playbook also defines campaign limits under `## Task configuration`. [`example.md`](playbooks/example.md) is a template for issue playbooks. |
| [`.github/workflows/run-on-safe.yml`](../../../.github/workflows/run-on-safe.yml) | The campaign's workflow, written by hand there: it has no agent of gh-aw's. `provision` checks the call and starts the pod, `execute` runs the campaigns on its one-time runner, `cleanup` deletes the runner's secret, and `publish-track` puts the run's and the pod's links in its targets' rows of the request's comment. `provision` dispatches the run's queue deadline to `shepherd-wake` and links a started pod in its step summary; `shepherd-wake` also handles completion. |
| [`workflows/shared/run-on-safe.md`](workflows/shared/run-on-safe.md) | Grants the issue agent the `run_on_safe` and `cancel_safe_workload` tools, each at most 32 calls a pass. The kernel playbook decides when to use them and how to choose a workspace. |
| [`scripts/pr_maintenance.py`](scripts/pr_maintenance.py) | Checks the requester and the pull request for `shepherd` and `maintain-pull-requests`. Maintenance and stack upgrades share the checks in `workflows/shared/code-lint.md`. |
| [`scripts/release.py`](scripts/release.py) | What the two fortnightly workflows run without a model: which phase a run is in, the build, the draft, the report, the publishing. |
| [`scripts/book_week.py`](scripts/book_week.py), [`scripts/book_verify.py`](scripts/book_verify.py) | What the weekly book change runs without a model: `book_week.py` decides a run's phase and window; `book_verify.py` checks the claims, runs them on a GPU in `book-gpu-verify` and refuses a pull request that changes more than the book or keeps a claim that did not pass. |
| [`.github/workflows/book-gpu-verify.yaml`](../../../.github/workflows/book-gpu-verify.yaml) | The book's GPU check, written by hand there: when a `weekly-book-update` run ends, it runs that run's claims on a CI GPU node and hands only results back. |

## Enable it

Give the repository the runner (see [The runner](#the-runner)), the issue label `shepherd`, the pull request
labels `shepherd-pr` (every shepherd kernel pull request carries it; `push-to-pull-request-branch` pushes only
to a pull request with it), `ci:gpu` and `book-weekly` (the weekly book change's), and a GitHub App installed on it with issues, pull requests, contents,
actions and administration write. Safe outputs act as the App. A campaign clones the repository anonymously over HTTPS.
Then:

- **The environment `shepherd`** (Settings → Environments) is the preferred home for the shepherd's secrets
  and variables, as `bot`, `agentx-bot` and `e2e-perf-bot` hold those of the other workflows: every job that
  reads one names it (`environment: {name: shepherd, deployment: false}`, so a run leaves no deployment
  record). Repository secrets with the same names also work; an environment secret overrides one. Limit its
  deployment branches to `main`. Give it no required reviewers and no wait timer: one run has several jobs
  in the environment, and each would wait.
- **The environment `shepherd-queue-timeout`** holds a run's queue deadline: give it a 360-minute wait
  timer, deployment branches limited to `main`, no required reviewers, and no secrets or variables. Only
  `shepherd-wake`'s job `queue_timeout` names it, with `deployment: false`. Create it before the first
  campaign: GitHub makes a missing environment anew, without the timer, on first use, and `preflight` then
  refuses the early wake. On GitHub Free, Pro and Team a wait timer needs a public repository; a private
  one needs GitHub Enterprise.
  - Secrets, in the environment or the repository: `SHEPHERD_LLM_API_KEY` (the model gateway's subscription key, for the workflows' agents and
    the campaigns), `SHEPHERD_APP_PRIVATE_KEY`, and `SHEPHERD_SAFE_API_KEY` (a Primus-SaFE API key of an
    account that may read, start and delete workloads in `allowed_workspaces`, and create and delete its own
    general secrets; the pods and secrets are that account's).
    `shepherd-wake` passes exactly these three named secrets to `shepherd.lock.yml`, not `secrets: inherit`.
  - Variables: `SHEPHERD_ALLOWED_USERS` (a JSON list of logins for PR maintenance),
    `SHEPHERD_APP_ID`, `SHEPHERD_LLM_MODEL` and `SHEPHERD_LLM_BASE_URL` (the model gateway's
    URL for a campaign). `SHEPHERD_SAFE_CA`, optional: the PEM chain of the CA that signs SaFE's certificate,
    when the system's trust lacks it. The MCP gateway trusts SaFE with it (`ca-cert-file` in
    `workflows/shared/safe-mcp.md`, whose step writes it, or the system's bundle without it); `scripts/safe/launcher.py`, in
    `provision`, `cleanup` and `cancel-safe-workload`, adds it to the system's trust for SaFE's calls alone,
    never GitHub's.
- **The App's tokens.** `run-on-safe`'s `provision` job mints a token with only repository
  `Administration` write, to register runners, and `Actions` write, to dispatch the run's queue deadline to
  `shepherd-wake`. The safe-output job `cancel-safe-workload` mints a separate token with `Actions` write,
  `publish-track` one with `Issues` write and `Actions` read, to read the run's attempt and its `execute`,
  and the manual fan-out one with `Actions` write, to dispatch a pass per request. Install these
  permissions on the App. See [The GPU pods](#the-gpu-pods).
- **Primus-SaFE.** A pod must reach GitHub and the model gateway, and mount the account's general secret
  at `/etc/secrets/<secret id>/jitconfig`. If the secret cannot be created, `provision` starts no pod.
  If the pod cannot mount or read it, the pod may already exist but its runner does not start; nothing
  falls back to the entry point, and the run's cleanup and the shepherd's later passes handle the pod.
- **The image** (`stack.json`'s `aiter_image`) has `git`, `curl`, `tar`, `sha256sum`, `setpriv`, `flock`, `python3` and the libraries
  GitHub's runner needs. It runs no Docker; a campaign gets no `SHEPHERD_IMAGE` or `SHEPHERD_CARD`.
- **Nothing running.** Merge a change to the shepherd when no campaign is `queued` or `in_progress` and no
  request is `shepherd:running`: a campaign started under the old design returns its results in a form the
  new one does not read.

The model gateway's URL is not a variable: `workflows/shared/agent-base.md` names it
(`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

### Check a deployment

Before the first real dispatch, and after a change to the SaFE account, the image or the runners:

1. On each `aklr-shepherd` runner, `python3 -I -c 'import yaml'` succeeds.
2. `SHEPHERD_APP_PRIVATE_KEY`, `SHEPHERD_SAFE_API_KEY` and `SHEPHERD_LLM_API_KEY` are each set in the
   `shepherd` environment or as repository secrets; in a fork, repository secrets are enough.
3. As the SaFE account, create a general secret with a dummy `jitconfig` (no registration), and a
   one-GPU pod in an allowed workspace, image `aiter_image`, that mounts it and only lists
   `/etc/secrets`. Check that the file is at `/etc/secrets/<secret id>/jitconfig`, that the pod's spec
   and `entryPoints` carry no secret, and that after `start_jit_runner.sh`'s restriction `nobody` cannot read
   it. Delete the pod and the secret, and check both are gone.
4. In a shepherd run, the agent's network log shows `global.primus-safe.amd.com` blocked, and its
   `primus-safe` tools list no `workload_get`.

Print and keep no secret value, real or dummy, while checking.

Also compare a new pod's `creationTime` with the time it was created: when SaFE gives it without a zone,
it must be UTC, as the 6-hour `Pending` rule assumes.

## The runner

A self-hosted runner carries the label `aklr-shepherd`, and nothing else. Every job that runs a script of the
shepherd's or calls a model runs on it, threat detection included; gh-aw's other housekeeping jobs run on
GitHub's runners. It must reach GitHub and the model gateway. A campaign's job runs elsewhere: on the
one-time runner registered for it, in a pod of its own on Primus-SaFE.

The runner is a container with its own `/tmp` and Docker, because gh-aw writes under `/tmp/gh-aw` and starts its
sandbox and MCP gateway with Docker. Its image is not in this repository; whoever runs the runner keeps it. It is
`ghcr.io/actions/actions-runner` with `gh`, `jq`, coreutils `timeout`, `python3`, PyYAML for that `python3` (found under
`python3 -I`, so not in a user site or `PYTHONPATH`) and `iptables` added, and an entrypoint that starts
the inner Docker, registers the runner once and runs it. A job installs nothing, so a new dependency goes into
the image before the workflow that needs it merges. Only these control runners need PyYAML; a pod does
not.

```sh
docker run -d --name aklr-shepherd-runner --privileged --restart unless-stopped \
  -e RUNNER_URL=https://github.com/AMD-AGI/AKLR -e RUNNER_NAME=aklr-shepherd \
  -e RUNNER_TOKEN="$(gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token)" \
  -v aklr-shepherd-dind:/var/lib/docker aklr-shepherd-runner
```

Run two of them, so the doctor does not wait for a pass of the shepherd. The entrypoint gives a runner
its name as its one label, so a second container (`RUNNER_NAME=aklr-shepherd-2`, its own volume
`aklr-shepherd-dind-2`) is given the label once it has registered:
`gh api -X PUT repos/AMD-AGI/AKLR/actions/runners/<its id>/labels -f 'labels[]=aklr-shepherd'`. Stop a container
with `docker stop`, not `docker rm -f`, or GitHub holds the runner's session for a while.

## The GPU pods

No service runs beside the workflows. The shepherd's agent reads Primus-SaFE through its MCP server
(`https://global.primus-safe.amd.com/api/v1/safe-mcp/mcp`), with only the reading tools
`workflows/shared/safe-mcp.md` lists, and writes nothing there.

- **`run_on_safe`** is gh-aw's `dispatch-workflow` to `run-on-safe` on `main`. When a pass labels a
  request `shepherd:running`, the dispatches depend on that `replace_label`. The run's `provision` job
  (one at a time, `main` only) runs `scripts/campaign/manager.py check` with `SHEPHERD_INPUTS_JSON` before spending anything,
  then `scripts/safe/launcher.py provision`: a workspace of `allowed_workspaces`, every size within `limits`,
  fewer than `max_concurrent` pods; a one-time runner `shepherd-jit-<12 hex>` in the default runner group;
  a general secret of the SaFE account with the registration as `jitconfig`; the pod
  `shepherd-<run id>-<attempt>` (`stack.json`'s `aiter_image` at the run's commit of `main`, entry point
  `scripts/safe/start_jit_runner.sh`, the secret mounted). A step that fails removes what the steps before it made.
  Its outputs `runner_label`, `workload_id` and `secret_id` go to `execute` and `cleanup`; `cleanup`
  deletes the secret after `execute`, however it ended.
- **`cancel_safe_workload`** takes `workload_id`, `run_id`, `attempt` and `reason`. Its job runs only when
  threat detection's verdict is `success`. The issue it may act for, `ISSUE`, comes from the shepherd run's
  own workflow context, never from the call. It acts only when the
  pod's `displayName` is exactly `shepherd-<run_id>-<attempt>` in an allowed workspace and that attempt
  is the latest of this repository's dispatched `run-on-safe` run on `main` whose title names that issue,
  and its one `execute` job was never taken by a runner. It cancels the GitHub run first;
  the pod is deleted only after that attempt is `completed` with conclusion `cancelled`, `execute` is still
  untaken, and SaFE still shows the same pod and workspace. An attempt not yet terminal leaves the pod for a later pass.

The agent matches a dispatched run by issue, first slug and count to the one run not yet in the request's
file, then its pod by exact `displayName` and workspace, and records run id, attempt, workload id and
workspace in the request's file; an ambiguous match is left for a later pass. GPUs may be scarce for hours,
so a pod may stay `Pending` for up to 6 hours, counted from SaFE's `creationTime`; a `creationTime`
without a zone is taken as UTC. The pod is created before `provision` dispatches the run's queue deadline,
so when that wake comes, at least 360 minutes after its dispatch, the pod has waited longer still. A pass
cancels only a pod `Pending` for more than 6 hours,
or `Failed` or `Evicted`, before its campaign started; it dispatches nothing for those targets. A later
pass runs them again only when its index is complete; the cancelled attempt is still the run's latest,
`completed` with conclusion `cancelled`; its `execute` never started; and the pod is gone or has ended
(its workload phase `Succeeded`, `Failed`, `Stopped` or `Evicted`; an eviction in the pod's history while
the workload is `Running` never counts). A run whose `execute` started is harvested
instead, and a pod still `Pending` after its run ended is cancelled again. An index with
`complete: false` (GitHub listed fewer runs than were created) proves no run
absent from it ended: the pass dispatches nothing for a target such a run may hold.

A call of the agent's is not yet an action. `run_on_safe` and `cancel_safe_workload` act in safe-output
jobs after the agent ends, and may refuse or fail; `provision` acts later still, and `execute` starts only
when the pod's runner takes it. A pass reads what happened, never what it asked for. A runner whose pod never started stays offline in
Settings → Actions → Runners until GitHub removes it. A change to the resource configuration,
`start_jit_runner.sh` or `stack.json`'s `aiter_image` takes effect with the next run from `main`.

**Limit who may use the runners.** A one-time runner carries only its random label and is good for one
job; it is registered just before `execute` and only that job names it.

## Kernel campaigns

How a campaign of the kernel playbook runs and what it returns. Of the values named here, `runner` is the
json block of the section "Resource configuration" of
[`workflows/shared/safe-mcp.md`](workflows/shared/safe-mcp.md), which the launcher reads and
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
| `runner.allowed_workspaces` | The agent picks one per run from what Primus-SaFE's MCP tools show free; `provision` refuses any other. |
| `runner.defaults`, `runner.limits` | The pod's sizes when the call gives none, and the ranges a call's sizes stay within. Every pod has one GPU, which is not a setting. |
| `runner.defaults.ephemeral_storage_gi` | What the campaign writes in the pod (its clones, its environment, its caches), not the image. |
| `runner.defaults.timeout_minutes` | SaFE's time limit of a pod: at least `campaign.timeout_minutes`, the job's 20 minutes more and the time the runner takes to start, and at least `limits.loop_hours.max` and 90 minutes more. It and `runner.limits.timeout_minutes.max` are 360: SaFE refuses a longer timeout in the allowed workspaces without the long-runtime grant. A test holds all three. |
| `runner.max_concurrent` | The most shepherd pods not yet ended, over every allowed workspace; `provision` refuses a run past it. |
| `campaign.timeout_minutes` | The job `execute`'s own limit in `run-on-safe.yml` is 20 minutes more. |
| `runtime` | The baseline AITER is `stack.json`'s at the campaign's main commit. |
| `limits.campaigns_per_request` | A run's title says how many campaigns it has; nothing is counted from the request's memory. |
| `limits.loop_hours.min` | A loop surveys for some 45 minutes before its first round of some 20. |
| `results.artifact_max_mb` | Packed or unpacked. A run's artifact may be `limits.campaigns_per_gpu.max` times that. |

### The jobs of a run

A run has four kinds of job. Each of them, `provision`, `publish-track`, `execute` and `cleanup`, checks out
`github.sha`, the commit of `main` the run was dispatched at, never `main`'s head when the job starts: a
run's scripts, configuration, `stack.json` and playbook are those of one commit, however long it queues.
`provision` runs on `aklr-shepherd`, one at a time and only on `main`: it
runs `scripts/campaign/manager.py check` with `SHEPHERD_INPUTS_JSON` before spending anything, then
[`scripts/safe/launcher.py`](scripts/safe/launcher.py) `provision`, which registers a one-time runner
with a random label `shepherd-jit-<12 hex>` alone, stores the registration, good for one runner and one
job, as `jitconfig` in a general secret only the SaFE account owns, and starts one pod on Primus-SaFE
named `shepherd-<run id>-<run attempt>`: one replica with one GPU, in the image, that mounts the secret.
No credential is in the pod's `entryPoints`. When the secret cannot be created, no pod starts; when the
pod cannot mount or read it, the pod may already exist but its runner does not start.
A step that fails removes what the steps before it made. It writes `runner_label`, `workload_id` and
`secret_id` as outputs, then adds the pod's SaFE link to the step summary; a summary write failure is
only a warning. `execute` runs on that label, checks the inputs again and runs the campaigns.
`cleanup`, on `aklr-shepherd`, deletes the secret once `execute` has ended, however it ended.
Once SaFE has taken the pod, `provision` also dispatches `shepherd-wake` with the run's id and attempt, its
queue deadline, which waits 360 minutes on the environment `shepherd-queue-timeout`. A completed run on `main`,
whatever its conclusion, starts a wake at once through `shepherd-wake`'s `workflow_run`.

`publish-track` runs after `provision`, in the issue's group `shepherd-issue-<issue>` (`queue: max`), so it
writes the request's comment between the shepherd's passes over that request, never during one, and reads
the comment as it is then. It first reads the run's current attempt and that attempt's `execute` job.
When this run's attempt is no longer the current one it writes nothing. When `execute` has ended it writes
nothing either: the run's completion wakes the request, and that pass writes the row. Otherwise it puts the
run's and the pod's links in `Track` of each row of the run's targets that is still `planned`, with
`running` when a runner has taken `execute` and `queued` while `execute` still waits for one. It never
moves a row back (a `running` row stays `running`), and it changes no other row. No wake comes when
`execute` starts later: a row it wrote `queued` stays `queued` until a later pass rewrites the comment.

A pod runs [`start_jit_runner.sh`](scripts/safe/start_jit_runner.sh) as root: it reads the registration from
`/etc/secrets/<secret id>/jitconfig`, makes `/etc/secrets` root's alone, downloads GitHub's runner,
checks its digest, and runs it with the registration and the image's own environment. The registration
goes in `ACTIONS_RUNNER_INPUT_JITCONFIG`, which runner v2.338.2 (`RUNNER_VERSION` in the script) reads as
its `jitconfig`, masks as a secret and removes from its environment
([`CommandSettings.cs`](https://github.com/actions/runner/blob/d1eb12d4b115c301201de27d667284e1a80f2ab5/src/Runner.Listener/CommandSettings.cs#L112-L138)). The runner takes
one job, and the pod ends with it and gives its GPU back.

A campaign whose pod is lost fails. One whose pod waits in its workspace's queue stays `queued`; the
shepherd's pass finds the pod by its exact `displayName` in `workload_list` (its agent has no
`workload_get`). Past 6 hours `Pending` (GPUs may be scarce for hours), or once the pod `Failed` or was
`Evicted`, before its campaign started, the pass calls `cancel_safe_workload` (workload id, run id and
attempt; at most 32 a pass) and dispatches nothing for those targets. The cancel acts after the agent: it checks the pod's
name and workspace, and that the attempt is the run's latest and no runner took `execute`; it cancels
the GitHub run first, then deletes the pod only when that attempt ended `cancelled`, `execute` is still
untaken, and SaFE still shows the same pod. A later pass runs the targets again in another workspace only when
its index is complete, has the run `completed`, and the pod is gone or its workload phase is
`Succeeded`, `Failed`, `Stopped` or `Evicted`; an eviction in the pod's history while the workload is
`Running` never counts. A refused or failed cancel, an attempt not yet terminal, a pod not ended, an
ambiguous match or an index with `complete: false` dispatches nothing.

A pass's call is a request, not yet an action: the safe outputs act after its agent ends, `provision`
after that, and `execute` only when the pod's runner takes it. Each pass reads what happened.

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
is under the longest `loop_hours` of the run (`limits.loop_hours.default` for one left out) in minutes
plus 90;
for any campaign of the run: `loop_hours`
is outside `limits.loop_hours`; `schema` is not a schema file at the run's commit of `main`, or with `start_from` at that branch's tip, where an earlier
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
| `MAIN_SHA` | The commit of `main` the run was dispatched at, which every job of the run checks out: the campaign starts from it. |
| `REPOSITORY` | `<owner>/<name>` of this repository. |
| `TIMEOUT_MINUTES` | `campaign.timeout_minutes`. |
| `HYPERLOOM_SHA`, `CLAUDE_VERSION`, `EFFORT` | `runtime.hyperloom_sha`, `runtime.claude_version`, `runtime.effort`. |
| `MAX_JOBS` | For several campaigns only: the CPUs the check may use in the pod (its CPU affinity, capped by its cgroups' CPU quota) divided by their number, at least 1: the compile jobs each may run. |

The job then runs the campaign where it is: the runner's pod is already one container of the image with
one GPU, and the job fails when the pod sees another number of GPUs. It copies
[`scripts/campaign/runtime/`](scripts/campaign/runtime) and the spec into a directory of the campaign's own under `/tmp`,
and runs the campaign there with `setpriv`: as the user `nobody` with the GPU devices' groups, no
capability and no way to gain one. It gives the campaign the values above and the model gateway's key and
URL. The campaign is given no GitHub credential and clones the repository anonymously. The runner is root
and its files, this job's token among them, are in a directory only root reads, and `/etc/secrets` is
root's alone, so the campaign's agent reaches neither; it shares the pod's network and whatever else the
pod mounts that `nobody` may read.

**Several campaigns in one pod** run side by side, each as its own `setpriv` process with its own
directory, home, clone and caches. Two things are shared. The runtime: the first campaign to come installs
it once (`bootstrap.sh`, into `RUNTIME_DIR`), makes it read-only, and the others clone from it
(`git clone --shared`). And the GPU: `SHEPHERD_GPU_LOCK_FILE` names a lock file, and what measures on the GPU
holds it (`flock`), one campaign at a time: `forge_task prepare`, `aklr validate` and the stress check in
`run_campaign.sh`, and every measuring call of the task's driver, which is how KernelForge's loop takes its
turn. The campaigns are of one issue and run as the same user: they are not isolated from each other. A
measurement waits for its turn inside whatever time limit it has, so campaigns that share a pod are slower,
each of them, than alone. A line of the job's log starts with its campaign's place, `<n> | `.

`entrypoint.sh` runs `run_campaign.sh` under the time limit: it installs the runtime
(`bootstrap.sh`), prepares the task, lets an agent run KernelForge's forge-loop as `runtime/campaign.md`
says, and checks the result in a clone with no model access. `runtime/campaign.md` is the campaign agent's
prompt in the pod, not a playbook of the shepherd's. A campaign with `start_from` fetches the
branch's tip and starts from it, not from `main`; nothing merges `main` into it. Its lines are in the job's
log as `step | ...`.

### What a campaign returns

The job takes three files the campaign left and keeps them as the artifact `campaign-<run attempt>`, named anew on every attempt:
`result.json`, `log_tail.txt` and `changes.patch`, the campaign's commits since `result.json`'s `start` as
`git format-patch` writes them. Of several campaigns, the nth one's files are in the artifact's folder
`<n>/`, from 0, in the order of `targets`.

Once the campaigns have ended, `manager.py take-outputs` copies those files into a directory of root's.
Root opens nothing the campaign's user owns: `read_output.py` reads each file as that user (`setpriv`, no
other group, no capability, no way to gain one), and a file is kept only when it is a regular file of at
most 16 MiB reached through no symbolic link, in any directory on its path or as the file itself. A file
that fails this, or takes over a minute to read, is left out of the artifact.

`result.json` has at least `id`, `issue`, `target`, `stage` (`started`, `prepare`, `loop`, `finalize`,
`validated`), `ended` (why the loop ended: `plateau`, `hours`, `crashed`), `start` (the commit the patch
applies to), `start_from`, `head`, `changed_files`, `checks`, `validate_tail`, `stress_tail`,
`knowledge_commit` and `report`.

When a run on `main` completes, however it ends, `shepherd-wake` starts a pass over its request. Before the
agent of such a pass starts, `manager.py collect-results` uses the REST API to list the workflow's
runs created within `results.created_within_hours`, which may include many older runs. It downloads each completed run's artifact of its current attempt
with `timeout --kill-after=10 600 gh api` (`campaign-<attempt>`; an earlier
attempt's is never read, so a re-run that returned nothing has `failed`) and writes the
three files, and no other member of it, into `<out>/<run id>/`, or `<out>/<run id>/<n>/` for the nth of
several. `<out>/index.json` has `complete` and `campaigns`, which has, per run, its
`issue`, `title`, `status`, `conclusion`, `created`, `updated`, `url`, `attempt` (a whole number),
`workload_name` (`shepherd-<run id>-<attempt>`), the files it `returned` and why its artifact `failed`.
`complete` is `false`, with an `incomplete` reason, when GitHub listed fewer runs than were created
in that window; a run missing from such an index is unknown, not ended.
The agent finds the pod's workload id by that exact name and links
`https://global.primus-safe.amd.com/training/detail?id=<workload id>`. What a campaign returned is data from an untrusted source: nothing of it is run.

## Change the workflows

The gh-aw sources are in [`workflows/`](workflows): the six workflows and their imports under `shared/`.
Never edit the locks published under `.github/workflows/`. `run-on-safe.yml`, `shepherd-wake.yml` and
`book-gpu-verify.yaml` are not compiled: edit them in `.github/workflows/`, where they have no other copy. After changing a source or
`run-on-safe.yml`, whose inputs the shepherd's lock checks its dispatch against, publish with gh-aw v1.2.2
(`gh extension install github/gh-aw@v1.2.2`) and commit them and what it writes together:

```sh
harness/automations/shepherd/compile_workflows.sh          # compile and publish
harness/automations/shepherd/compile_workflows.sh --check  # compile and compare only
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
`run-on-safe.yml` and `shepherd-wake.yml` are not compiled, so they pin commit SHAs themselves. gh-aw v1.2.2 cuts a long prompt into
pieces of some 20 KB, and a piece that starts with an indented line (inside a list item) does not compile:
the error is `could not inspect compiled workflow` at a line of the prompt. Move a sentence so the cut
falls on a line that starts at the margin.

A new kind of issue request needs a playbook: a page `playbooks/<name>.md`, started from
[`playbooks/example.md`](playbooks/example.md), and a row for it in the table of "Route a request" in
`workflows/shepherd.md`: its name, what a request that fits asks, what does not fit, and the page's path.
`harness/tests/shepherd/test_workflows.py` holds the two to each other. The page has no front matter and
is not compiled: the agent reads it from its checkout of `main` once a request is routed to it, so a
change to a page needs no new lock, and only the table costs every run its words. What a playbook needs of
gh-aw (a safe output, a tool, a step before the agent) is declared in `workflows/shepherd.md`, or its imports. PR maintenance declares its own tools and write targets in
`workflows/maintain-pull-requests.md`. A playbook with code of its own puts it under `scripts/`, as the
kernel playbook's is in `scripts/campaign/`.

The shepherd's `create-pull-request` has no `allowed-files`, since an ordinary task may change any part
of the repository: what a kernel's pull request may hold is the playbook's check of a campaign's patch,
threat detection, the draft state and the code owners' review. `push-to-pull-request-branch` keeps the
kernel paths as its list.
