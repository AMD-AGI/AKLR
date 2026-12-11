# shepherd

shepherd optimizes AKLR kernels on request, with nobody watching. A team member opens a GitHub issue, labels it
`shepherd` and says what they want. Agents read the request, campaigns on MI355X GPUs run the optimization, and
what passes comes back as draft pull requests. A person reviews and merges them. It also upgrades AKLR's
stack and releases AKLR every two weeks. It runs on
[GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw), and uses gh-aw's own features wherever one
exists.

## Ask for something

Write the request in your own words ("make Kimi-K3's GEMMs 20% faster", "bring `bmm_n128_k512` as close to its
roofline as it gets", "write kernels for the GEMM schemas that have none, and keep going") and label the issue
`shepherd`, or start the shepherd by hand with the issue's number
(`gh workflow run shepherd.lock.yml -f item_number=<n>`).
Whoever labels it or starts the run must have write access to the repository (gh-aw's default `roles`). A request
can name what to optimize (schemas, a model, an op), how far (a speedup; the default is AKLR's entry bar) and
limits (loop hours, number of campaigns, a deadline) within the ranges the kernel playbook's `## Task configuration` gives. A
request no playbook does (a question, a review, a change to code or documents) is an ordinary task, which the
same agent does itself.

The agent keeps one comment on the issue, which it rewrites as the request moves. The request's status is a label: `shepherd:running` (a playbook's
work goes on), `shepherd:idle` (nothing to do until you label again), `shepherd:needs-diagnose` (it could not go on, and
the doctor is looking), `shepherd:needs-owner` (the doctor's question for you) or `shepherd:done`.

- Editing the issue changes nothing until you label it `shepherd` again. A changed text starts the request over.
- Labeling again without an edit means "go on".
- While the label `shepherd` is on the issue, the shepherd has not answered yet, or its run failed.
- Closing the issue stops the request: the next pass marks it `done` and starts nothing more; a campaign
  that runs ends by itself. Open pull requests stay. Merging is always a person's.

## How a request runs

1. **Entry.** One workflow, the **shepherd** (`workflows/shepherd.md`), has the one agent that works on
   requests. The label starts it (`label_command`, for members only: `roles`); so does a campaign that
   ends (`workflow_dispatch`, as the App) and every hour (`schedule`), and those two make a pass over every
   request labeled `shepherd:running`. A step of its `pre_activation` job looks for such an issue first,
   without an agent: with none, a timed or woken run ends there. Runs queue behind one another
   (`concurrency` with `queue: max`), so one run at a time writes the requests' files.
2. **Route.** The agent routes a new request by the table in its prompt: to a **playbook**, a page under
   `playbooks/` that says how one kind of work is done (`optimize-and-deliver-kernels`); to the doctor,
   when the request asks why the shepherd stopped (the label `shepherd:needs-diagnose` starts it); or to
   an ordinary task, which it does itself and answers with a draft pull request. It writes
   `Playbook: <name>` into the request's file and, in the same run, reads that playbook's page and follows
   it: no second workflow starts. A later pass reads the line and classifies nothing. It replaces the label
   `shepherd` by the request's status (`replace-label`), so the issue is never without one. Each request
   has one file, `<issue>.md`, on the branch `memory/shepherd` (`repo-memory`, shared with the doctor): the
   text as labeled, its playbook, the gate, the plan, the campaigns, the pull requests and a log. Agents
   read and write it; nothing is counted from it.
3. **Gate.** Following the kernel playbook, the agent writes the request's **gate** from the text: the target schemas (or
   some of their Points), the rows a result has to reach (`performance` `speedup` `at_least` 1.2, say) and a
   budget. It derives each campaign's configuration (its loop hours, how many share a GPU) from what the
   request asks and how hard the target is, comments the gate and starts the campaigns at once.
4. **Campaign.** The agent starts one **campaign** per target with `dispatch-workflow`: a run of the
   hand-written workflow `shepherd-campaign`, with the issue, the schema and a few plain inputs. A run
   has four campaigns unless the request names another number ("a pod each", "2 campaigns in one pod"):
   they share the run's pod and take turns on its GPU. Its job runs
   on a one-time runner in a pod of its own on Primus-SaFE, with one GPU. A script,
   `optimize-and-deliver-kernels/campaign.py check`, checks the inputs against the playbook's limits and the issue;
   then, in that pod, which is a container of the campaign's image, as a user
   without privileges, the campaign is prepared by a script, optimized by KernelForge's forge-loop under an agent, and checked by a
   script in a clone with no model access. The job keeps `result.json`, the log tail and the patch of the
   campaign's commits as the run's artifact. A campaign may carry `start_from`, its target's branch
   `shepherd/<issue>-<slug>`: it starts from that branch's tip and returns only what it adds.
5. **Runners.** Nothing holds a GPU while no campaign needs one. The campaign's `runs-on` names a GitHub
   runner scale set; the runner autoscaler, a service, registers a one-time runner for each campaign that
   waits and starts a one-GPU pod on Primus-SaFE for it. The pod ends with its campaign.
   [`optimize-and-deliver-kernels/README.md`](optimize-and-deliver-kernels/README.md) says how.
6. **Judge.** A campaign's run ends by starting a pass of the shepherd, and one also runs every hour while an
   issue is labeled `shepherd:running`. Before the agent of such a pass starts (not of one a label
   started, which has nothing to harvest), a step runs `campaign.py results`, which downloads the artifacts of the campaigns of the last days to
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

The agents hold no key and write only through gh-aw safe outputs, and no workflow holds a key of
Primus-SaFE. The credential that registers runners and the SaFE key are the autoscaler's, on its host, and
no pod sees them: a pod gets one registration, good for one runner and one job. In the pod the runner is
root and the campaign runs as `nobody` without capabilities, in a directory of its own: it is given the
model gateway's key and nothing of GitHub, and the runner's files and the job's token are out of its
reach.

## When it stops

The shepherd never asks you: a request it cannot go on with (a target they cannot resolve,
a limit it does not fit, a failure that repeats) gets the label `shepherd:needs-diagnose`, with what stopped it
in the request's file. The **doctor** (`workflows/diagnose-stops.md`) is started by that label, at once, and
every 15 minutes. It settles a labeled request and returns it to `shepherd:running`, or asks you with
`shepherd:needs-owner`, which only it sets. A timed pass first looks, in its `pre_activation` job and without an agent, for
runs that failed or timed out since the pass before it: of every compiled workflow (`*.lock.yml`) but its own, the two fortnightly ones included, and of `shepherd-campaign.yml`, where a campaign counts once
it has failed a second time. With none, the pass ends there and the agent's jobs are skipped. It reads a failed run's logs
with the `agentic-workflows` tool and the request's campaigns with its GitHub tools. A cause in the shepherd's
own files (`harness/automations/shepherd/`, `harness/tests/shepherd/`) gets one draft pull request; a cause
elsewhere gets a comment, or an issue titled `[shepherd-doctor]` when no request is involved. Of a
request's status it changes only that: to go on after `shepherd:needs-owner`, fix the cause or edit the issue,
then label it again. A run of the shepherd that failed left
the label `shepherd` on the issue: take it off first, since only putting it on starts the shepherd.

## Fortnightly stack upgrade and release

`fortnightly-stack-upgrade` has a timer every Monday and `fortnightly-release` every Thursday. A timer does
nothing when a version was released in the seven days before it, so with a release approved on Friday each
acts every second week; a week that releases nothing is tried again the next week. Release versions are
`v<yy>.<m>.<n>`: year, month, and zero-based count of releases that month (for example, `v26.12.0`).

| When (Beijing time) | Who | What |
|---|---|---|
| Monday 09:00, every second week | `fortnightly-stack-upgrade` | If a newer SGLang, vLLM, or aiter exists, adapts AKLR and opens a draft PR (`upgrade-stack`, `ci:gpu`). |
| Each `AKLR-CI` run on the upgrade PR | `fortnightly-stack-upgrade` | Fixes failures or demotes kernels that no longer qualify. Once green, adds CI evidence, marks the PR ready, and pings reviewers. |
| Thursday 10:00 of the same week | `fortnightly-release` | Starts a full `AKLR-CI` run on `main`, or drafts immediately if one is already green on `main`'s head. |
| When that `AKLR-CI` run finishes | `fortnightly-release` | If green, builds and checks the wheel, drafts GitHub Release `v<yy>.<m>.<n>` with the wheel, the source distribution and `SHA256SUMS`, and writes notes with the model and kernel performance CI measured for that commit. If red, opens an issue labeled `release`. |
| When a reviewer approves | Reviewer (`approve` job), then `publish` | Reads the draft on the Releases page and may edit its notes (not its title, tag or target), then approves `approve` in `release-approval`; `publish` then publishes and tags. |

Releases commit nothing to the repository and do not publish to PyPI yet. Rejecting the approval publishes nothing
and starts no doctor (delete the draft, or let the next release replace it); retry a failed `publish` with
"Re-run failed jobs". While a release waits for approval, later runs of `fortnightly-release` wait behind it:
approve or reject it to let them run.
The wheel and the source distribution are signed with where they were built: check a downloaded file with
`gh attestation verify <file> --repo <owner>/<repo>`.
Stack upgrade PRs never block a release; code owners merge them when green. If upstream publishes again before
one is merged, it is closed and a new one is opened from `main`. The upgrade's agent cannot change anything
under `.github/`: a pull request or a push that does is refused, and what a new stack needs there (a check or
a time limit of CI's, the image table in `.github/README.md`) is changed on `main` by a person. A run of either workflow that failed is found by the doctor's
next timed pass.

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

## The parts

| | |
|---|---|
| [`workflows/`](workflows) | The workflows, compiled to `.github/workflows/`: `shepherd.md`, the agent that works on requests, `diagnose-stops.md`, the doctor, and `fortnightly-stack-upgrade.md` and `fortnightly-release.md`, which run on timers and on no request. `shared/` has only what every agent has: `agent-base.md`, front matter alone (the engine, the App, the empty workspace, the network, threat detection), and `output-style.md`, how a comment reads. A workflow declares its own tools, the requests' memory included; the shepherd's prompt says what a request is, its status labels and its file. |
| [`gpu-runner.json`](gpu-runner.json) | The pod a GPU job runs in on Primus-SaFE: one MI355X GPU with `cpu`, `memory`, `sharedMemory` and `ephemeralStorage`, in the workspace of `workspaces` that has the most free GPUs, for at most `timeout_minutes`; `max_concurrent` is the most pods at once. `campaign.py` and the runner autoscaler read it, and an agent reads it when it needs a pod's size: it is in no prompt. The pod's image is `stack.json`'s `aiter_image`. No host name, username or credential is written there. |
| [`playbooks/`](playbooks) | One page per kind of work, read by the shepherd's agent when a request is routed to it, and not compiled. A playbook's own limits are the `json` block of its `## Task configuration`. [`example.md`](playbooks/example.md) is what every playbook has: copy it to start one. |
| [`optimize-and-deliver-kernels/`](optimize-and-deliver-kernels) | The kernel playbook's own code, and its `README.md` on how a campaign runs and what it returns: `campaign.py` (checks a campaign, fetches what campaigns returned), `campaign/` (what a campaign runs, with its agent's prompt `campaign.md`) and `runner-autoscaler/` (the service that gives each waiting campaign a runner in a pod on Primus-SaFE, and the script that pod runs). |
| `.github/workflows/shepherd-campaign.yml` | The campaign's workflow, written by hand: it has no agent of gh-aw's. Its job `track` puts the run's link into the request's comment, which was written before the run existed; `campaign` runs the campaign; `wake` starts a pass of the shepherd when that ends. |
| [`scripts/release.py`](scripts/release.py) | What the two fortnightly workflows run without a model: which phase a run is in, the build, the draft, the report, the publishing. |
| [`compile_workflows.sh`](compile_workflows.sh) | Compiles the workflows. |

## Enable it

Give the repository the runner (see [The runner](#the-runner)), the issue label `shepherd`, the pull request
labels `shepherd-pr` (every shepherd kernel pull request carries it; `push-to-pull-request-branch` pushes only
to a pull request with it) and `ci:gpu`, and a GitHub App installed on it with issues, pull requests, contents
and actions write. Safe outputs act as the App, and both workflows let its bot `aklr-shepherd[bot]` start them
(`on.bots`). The repository must be readable without credentials: a campaign clones it anonymously over https.
Then:

- **The environment `shepherd`** (Settings → Environments) holds the shepherd's secrets and variables, as
  `bot`, `agentx-bot` and `e2e-perf-bot` hold those of the other workflows: every job that reads one names
  it (`environment: {name: shepherd, deployment: false}`, so a run leaves no deployment record). Limit its
  deployment branches to `main`. Give it no required reviewers and no wait timer: one run has several jobs
  in the environment, and each would wait.
  - Secrets: `SHEPHERD_LLM_API_KEY` (the model gateway's subscription key, for the workflows' agents and
    the campaigns), and `SHEPHERD_APP_PRIVATE_KEY`.
  - Variables: `SHEPHERD_APP_ID`, `SHEPHERD_LLM_MODEL` and `SHEPHERD_LLM_BASE_URL` (the model gateway's
    URL for a campaign).
- **Primus-SaFE.** The runner autoscaler, see [The runner autoscaler](#the-runner-autoscaler). A pod must
  reach GitHub and the model gateway.
- **The image** (`stack.json`'s `aiter_image`) has `git`, `curl`, `tar`, `sha256sum`, `setpriv`, `flock`, `python3` and the libraries
  GitHub's runner needs.
- **Nothing running.** Merge a change to the shepherd when no campaign is `queued` or `in_progress` and no
  request is `shepherd:running`: a campaign started under the old design returns its results in a form the
  new one does not read.

The model gateway's URL is not a variable: `workflows/shared/agent-base.md` names it
(`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

## The runner

A self-hosted runner carries the label `aklr-shepherd`, and nothing else. Every job that runs a script of the
shepherd's or calls a model runs on it, threat detection included; gh-aw's other housekeeping jobs run on
GitHub's runners. It must reach GitHub and the model gateway. A campaign's job runs elsewhere: on the
one-time runners of the scale set `shepherd-campaign`, each in a pod on Primus-SaFE.

The runner is a container with its own `/tmp` and Docker, because gh-aw writes under `/tmp/gh-aw` and starts its
sandbox and MCP gateway with Docker. Its image is not in this repository; whoever runs the runner keeps it. It is
`ghcr.io/actions/actions-runner` with `gh`, `jq`, `python3` and `iptables` added, and an entrypoint that starts
the inner Docker, registers the runner once and runs it. A job installs nothing, so a new dependency goes into
the image before the workflow that needs it merges.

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

## The runner autoscaler

`optimize-and-deliver-kernels/runner-autoscaler/` is a Go program on GitHub's client for runner scale sets
([`actions/scaleset`](https://github.com/actions/scaleset)), which is why it is the one part in Go. It runs
as a service of an account on any host that reaches GitHub and Primus-SaFE, and holds no GPU itself.

```sh
cd harness/automations/shepherd/optimize-and-deliver-kernels/runner-autoscaler
go test ./... && CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -o runner-autoscaler .
scp runner-autoscaler ../../gpu-runner.json ../../../../../stack.json <host>:.shepherd/
scp shepherd-runner-autoscaler.service <host>:.config/systemd/user/
```

On that host, `~/.shepherd/runner-autoscaler.env` (mode 600) has:

| Name | Value |
|---|---|
| `SHEPHERD_URL` | Where the scale set is registered: `https://github.com/AMD-AGI/AKLR`, or the organization's URL when the runner group is the organization's. |
| `SHEPHERD_RUNNER_GROUP` | The scale set's runner group; `default` for the default one. |
| `SHEPHERD_APP_CLIENT_ID`, `SHEPHERD_APP_INSTALLATION_ID`, `SHEPHERD_APP_PRIVATE_KEY_FILE` | A GitHub App that may register runners there: repository `Administration` write, or organization `Self-hosted runners` write. |
| `GITHUB_TOKEN` | Instead of the App: a token of an account that administers the repository. |
| `SHEPHERD_SAFE_KEY_FILE` | A file (mode 600) with a Primus-SaFE API key of an account that may start workloads in `runner.workspaces`. The pods are that account's. |

Then `systemctl --user enable --now shepherd-runner-autoscaler`, and `loginctl enable-linger` once so the
service outlives the login. Its log is `~/.shepherd/logs/runner-autoscaler.log`; a pod's is
its workload's on Primus-SaFE, named as the runner is; an ended pod stays there. Where several hosts share the home, keep the
service on one of them with a drop-in that has `ConditionHost=<that host>`.

The program makes the scale set `shepherd-campaign` when the group has none and never deletes it. After a
change to `gpu-runner.json` or to `stack.json`'s `aiter_image`, copy the file again and restart the service; after a
change to `run-runner.sh`, build and copy the program again, which carries it. A restart leaves the
running pods as they are.

**Limit who may use the runners.** In an organization, put the scale set in a runner group of its own that
allows only this repository and only the workflow
`AMD-AGI/AKLR/.github/workflows/shepherd-campaign.yml@refs/heads/main`, and give the group's name as
`SHEPHERD_RUNNER_GROUP`. A repository of a personal account has only the default group, where every
workflow of the repository may name the scale set in `runs-on`.

## Change the workflows

Each workflow's source is in `workflows/`; the `.lock.yml` gh-aw compiles from it is in `.github/workflows/`.
Both are committed. After changing a source's front matter or prompt, compile:

```sh
harness/automations/shepherd/compile_workflows.sh          # compiles, and moves the locks to .github/workflows/
harness/automations/shepherd/compile_workflows.sh --check  # fails when a committed lock is not its source's
```

A `dispatch-workflow` needs its targets where gh-aw looks for them beside the sources, so the script puts
the sources and `shepherd-campaign.yml` there while it compiles. `harness/tests/shepherd/test_workflows.py` runs
`--check` where gh-aw is installed. A step written by hand names its action by version tag, and the compiler
writes the tag's commit into the lock. gh-aw v1.2.2 cuts a long prompt into
pieces of some 20 KB, and a piece that starts with an indented line (inside a list item) does not compile:
the error is `could not inspect compiled workflow` at a line of the prompt. Move a sentence so the cut
falls on a line that starts at the margin.

A new kind of work is a new playbook: a page `playbooks/<name>.md`, started from
[`playbooks/example.md`](playbooks/example.md), and a row for it in the table of "Route a request" in
`workflows/shepherd.md`: its name, what a request that fits asks, what does not fit, and the page's path.
`harness/tests/shepherd/test_workflows.py` holds the two to each other. The page has no front matter and
is not compiled: the agent reads it from its checkout of `main` once a request is routed to it, so a
change to a page needs no new lock, and only the table costs every run its words. What a playbook needs of
gh-aw (a safe output, a tool, a step before the agent) is declared in `workflows/shepherd.md`, which all
playbooks share. A playbook with code of its own puts it in `<its name>/`.

The shepherd's `create-pull-request` has no `allowed-files`, since an ordinary task may change any part
of the repository: what a kernel's pull request may hold is the playbook's check of a campaign's patch,
threat detection, the draft state and the code owners' review. `push-to-pull-request-branch` keeps the
kernel paths as its list.
