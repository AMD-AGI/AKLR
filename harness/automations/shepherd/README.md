# shepherd

shepherd optimizes AKLR kernels on request, with nobody watching. A team member opens a GitHub issue, labels it
`shepherd` and says what they want. Agents read the request, a GPU node on a spur cluster (a Slurm-like
scheduler) runs the optimization in batches, and what passes comes back as draft pull requests. A person
reviews and merges them. It runs on [GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw).

## Ask for something

Write the request in your own words ("make Kimi-K3's GEMMs 20% faster", "bring `bmm_n128_k512` as close to its
roofline as it gets", "write kernels for the GEMM schemas that have none, and keep going") and label the issue `shepherd`.
A member must have written the issue and a member must label it; members are the logins in the repository
variable `SHEPHERD_ALLOWED_USERS`. A request can name what to optimize (schemas, a model, an op), how far (a
speedup; the default is AKLR's entry bar) and limits (loop hours, number of batches, a deadline),
which the ranges in [`RESOURCES.md`](RESOURCES.md) clip. A request that is not kernel optimization (a question, a
review, a change to code or documents) is an ordinary task, which the foreman (below) does itself.

One comment on the issue shows the agent's message and a table of campaigns with their pull requests. The
request's status is also a label `shepherd:<status>`: `queued` (waits for an agent), `running` (a batch is queued
or running), `idle` (nothing to do until you label again), `needs-doctor` (a script stopped it; the doctor
looks), `needs-owner` (waits for you) or `done`.

- Editing the issue changes nothing until you label it again (remove `shepherd`, add it back). A changed text
  replaces the request and starts it over.
- Labeling again without an edit means "go on" to a request that is `idle`, `needs-owner` or `needs-doctor`.
- Closing the issue stops the request: its batches are deleted and its node is given up. Open pull requests
  stay. Merging is always a person's.

## How a request runs

1. **Intake.** The **foreman** is the entry workflow. Its gate, a script with no model, checks that the label
   comes from a member, freezes the issue's text as the **request**, and writes the comment and label.
2. **Choice.** The foreman's agent starts a **playbook**, a workflow for one kind of work; there is one,
   `optimize-and-deliver-kernels`. A request no playbook covers the foreman does itself: a draft pull request
   for what it changed, and an answer to the owner.
3. **Plan.** The playbook's agent turns the text into targets (schemas, or some of their Points) with a goal, and
   asks for **batches**. Its run is over in minutes; it never waits for a batch.
4. **Run.** `shepherd-spur.yml`, written by hand with no agent, takes one GPU **node** on spur for the request
   and runs its batches there one after another. A batch is a container with several **campaigns**, one per GPU:
   a script prepares each, an agent runs its KernelForge forge-loop, and a script checks the result in a fresh
   clone with no model access. When spur ends a node at its time limit and batches remain, the script takes the
   next node; an interrupted campaign goes on from the last round its loop wrote.
5. **Judge.** When a batch ends, the foreman starts the playbook again. Its agent judges the result, opens a draft
   pull request for each campaign that passed, and asks for the next batch. The node queues
   `limits.queued_batches` batches, so the next one already runs while the agent judges.
6. **Finish.** When nothing is left, the agent closes the request or asks the owner. Each pull request gets the
   label `ci:gpu`; its GPU CI is the independent check.

Nothing of a request runs on a timer: every run starts from an issue event or from the last step of another run.
The two workflows on a timer are the release and the stack upgrade ([the release](#the-release)). The agents
hold no key and write only through gh-aw safe outputs. The scripts own the records, comment, labels and limits,
in jobs that hold the GitHub App's token. Only `shepherd-spur.yml` holds the SSH key of the spur login node, and
that key runs one program there, `scripts/spur_gate.py`.

## The release

AKLR is released every two weeks, and its stack is upgraded in a pull request of its own. No issue asks for
either and the foreman starts neither: two workflows run on timers, and a third on an event.

| When (Beijing time) | Who | What |
|---|---|---|
| Monday 09:00 before a release day (once a fortnight, now four days ahead) | agent, `workflows/fortnightly-stack-upgrade.md` | Checks upstream. When a newer SGLang, vLLM or aiter exists and no upgrade pull request is open, adapts AKLR to them in full and opens one from `upgrade-stack/...`, as a draft: `stack.json` on the newest release images and their aiter, and every route, monokernel spec, provider version and baseline adapted to them, labeled `upgrade-stack` and `ci:gpu`. When one is open, acts on its head's CI as the next row says. |
| 10:00 on the day before a release day (now a Thursday) | agent, `workflows/fortnightly-release.md` | Opens the release pull request from `release/<version>`, labeled `release` and `ci:gpu`. With the label `release`, `AKLR-CI` validates every schema, not only the pull request's own change. It holds only the version's section of `RELEASE-NOTES.md`: a release ships what `main` holds. An earlier release pull request still open is closed. |
| Each time `AKLR-CI` finishes on either pull request's branch | agent | Reads the CI of the pull request's head, writes the head's evidence into the body, and comments once, mentioning the reviewers, when the final head is green. On the upgrade pull request it starts from the pull request (its branch, its body's breaking-change table and the failed jobs' logs), repairs all that a red head's CI shows or demotes a kernel that no longer qualifies, and makes the pull request ready for review when the head is green: until then it is a draft, which asks nobody to review. |
| When a release pull request is merged | script, no model, `fortnightly-release-publish.yml` | Tags the merge commit `v<yy>.<m>.<n>`, builds the wheel and creates the GitHub Release from the notes. It reads no CI: `main`'s required checks decide what can be merged. |

A release day is `release.anchor` of [`RESOURCES.md`](RESOURCES.md) plus a whole number of fortnights: now every
second Friday. Its weekday is the anchor's; the timers of `workflows/fortnightly-release.md` (the day before
it) and of `workflows/fortnightly-stack-upgrade.md` (Monday) are the other places that name a weekday. The
version is `v<yy>.<m>.<n>`: the year and month of the release day, and the number of releases that month
before it, from 0 (2026-12-18 is `v26.12.0`, 2027-01-01 `v27.1.0`). Code owners sign a release by
approving and merging its pull request; nothing else confirms it, and the merge publishes. A release pull request
still open when the next period's is due to open is closed and a new one opened from `main`. An upgrade pull
request is merged whenever its CI is green and a code owner approves; it has no deadline and blocks no release.
When upstream publishes again before it is merged, the next check closes it and opens a new one from `main`.
The upgrade's timer fires every Monday, since a `cron` cannot say every second week: `scripts/release.py upgrade-phase`
looks upstream only when the next release day is less than a week away and answers `off` in the other week,
when no agent runs. A run started by hand looks upstream on any day. When a release
pull request's CI is red, the fault is on `main`: the fix goes to `main` through a normal pull request, and the
agent then merges `main` into the release branch. A release pull request that changes any file but
`RELEASE-NOTES.md`, or lacks `ci:gpu`, fails `code-lint` instead, before any GPU job: what it adds goes to
`main` in a pull request of its own. Neither pull request is ever rebased or force-pushed.

The agents follow the skills `release` and `upgrade-stack` (`harness/skills/`); `scripts/release.py` decides what
a run is for and publishes. PyPI is not published to yet. A release or upgrade run has no AI-credit cap
(`max-ai-credits: -1`): adapting AKLR to a new stack passed gh-aw's default of 1000 a run in its first minutes.
An upgrade run has in effect no cap on model calls either (`max-turns: 100000`; gh-aw takes no `-1` here, and
`0` means its default of 500): the first upgrade that passed used 468 calls, and the next was stopped at 500
before it had opened its pull request. Its jobs' time limits are what bound it.

- **Stop either** by disabling its workflow on GitHub (`fortnightly-release`, `fortnightly-stack-upgrade`, or
  `fortnightly-release-publish` for publishing). `mode` in `RESOURCES.md` does not reach them.
- **Try them** with `gh workflow run fortnightly-release.lock.yml -f open=true -f draft=true` and
  `gh workflow run fortnightly-stack-upgrade.lock.yml`. A release's trial opens its pull request as a draft,
  but the pull request is a real one, with a full GPU CI: close it afterwards, and never merge it, since merging
  a release pull request publishes it. The upgrade has no trial input: its pull request is a draft whoever
  started the run, and the first run that finds its CI green makes it ready for review and tells the
  reviewers, so close a trial's pull request before then. A release pull request opened on a release day or the day before it is that
  period's, a trial's included, and the timer opens no other: after closing such a trial, take its label
  `release` off and run `gh workflow run fortnightly-release.lock.yml`.
- **A patch release**: the fix lands on `main` through a normal pull request, then
  `gh workflow run fortnightly-release.lock.yml -f open=true` opens a release pull request on any day when none is open.
  Merging it publishes. The skill `release` also gives the steps a code owner runs by hand to patch from the
  latest tag when `main` holds changes that must not ship; nothing automates them.
- **A fix for a red release pull request landed on `main`**: nothing starts a run on its account. Run
  `gh workflow run fortnightly-release.lock.yml`, or press "Update branch" on the pull request.
- **A publish that failed**: run it again with `gh workflow run fortnightly-release-publish.yml -f pr=<number>`.
  It keeps a tag, a Release and a wheel that already exist.
- **What keeps a red release from being published** is `main`'s ruleset, not the publish: every merged release
  pull request is published. The ruleset must require the check `coverage-report`, the last job of `AKLR-CI`: it
  always runs, and fails unless `code-lint` succeeded and, on a pull request with `ci:gpu`, all three GPU jobs
  did. Requiring `code-lint` alone is not enough: a GPU job can fail beside it. A release pull request without
  `ci:gpu` fails `code-lint`. A merge that bypasses the ruleset publishes what it merged, and so does a
  repository without the ruleset, a fork included.
- The CI run the agent reads is the one of this repository's `release/<version>` branch on the pull request's
  head. Of the head's runs the newest that was not cancelled counts: opening a labeled pull request starts
  several at once and cancels all but one.
- A run of `fortnightly-release`, `fortnightly-stack-upgrade` or `fortnightly-release-publish` that fails starts
  the doctor, as a failed shepherd run does.

## When it stops

A script marks a request `needs-doctor` when:

- a batch started no optimization loop, or ran past its time limit;
- the node could not be submitted, or ended other than at its time limit, idle, or given up by the script;
- a batch the agent asked for was refused, or its answer left nothing running;
- the node's job failed, or nothing looked at the queued batches for 90 minutes;
- three runs' agents left the request unanswered.

It marks it `needs-owner` when the agent asks a question or finds
the goal out of reach, two batches in a row delivered nothing, or its nodes were held for `limits.node_hours`.

The **doctor** (`workflows/diagnose-stops.md`) starts for a `needs-doctor` request, and for any shepherd run that
fails. A cause in the shepherd's own files (`harness/automations/shepherd/`, `harness/tests/shepherd/`) gets one
draft pull request; a cause elsewhere gets a comment, or an issue titled `[shepherd-doctor]` when no request is
involved. Of the request it says `retry` (it goes on from where it stopped) or `needs-owner`. A doctor that
fails or says nothing leaves the request to its owner, and so does a request already retried
`limits.doctor_retries` times. To go on from `needs-owner`, fix the cause or edit the issue, then label it again.

## The parts

| | |
|---|---|
| [`workflows/`](workflows) | The foreman, the playbook, the doctor, the release and the stack upgrade, compiled to `.github/workflows/`; `shared/shepherd.md` is the engine, network, tools and App all five import, and `shared/fortnightly-pull-request.md` what the release and the stack upgrade share: the model, the gate, the safe outputs and the prompt's rules. |
| [`fortnightly-release-publish.yml`](../../../.github/workflows/fortnightly-release-publish.yml) | Publishes a merged release pull request, with no model; written by hand and not compiled. |
| [`shepherd-spur.yml`](../../../.github/workflows/shepherd-spur.yml) | The node's workflow: holds a request's node, runs its batches. |
| [`RESOURCES.md`](RESOURCES.md) | Every limit, what a batch's job is made of and what it returns; the scripts read its front matter. |
| [`scripts/`](scripts) | `shepherd.py` does everything deterministic for a request; `release.py` does it for the release and the stack upgrade; `spur.py` and `spur_gate.py` reach spur; `targets.py` lists targets; `campaign-runner/` is what a batch runs. |

## Enable it

Give the repository the runner (see [The runner](#the-runner)), the issue label `shepherd` (the script creates
the `shepherd:<status>` labels itself), the labels `release` and `upgrade-stack`, and a GitHub App
installed on it with issues, pull requests, contents, actions and workflows write. The release and the stack
upgrade ask for workflows write on every run: a merge of `main` into their pull request's branch can carry CI's
files. The foreman starts workflows as the App, and the workflows expect its bot login to
be `aklr-shepherd[bot]`. Then add:

- The secrets `SHEPHERD_LLM_API_KEY` (the model gateway's subscription key, for the workflows' agents),
  `SHEPHERD_SPUR_SSH_KEY` (the private key the spur login node knows, below) and `SHEPHERD_APP_PRIVATE_KEY`.
- The variables `SHEPHERD_SPUR_HOST` (`<user>@<login node>`, a node that takes commands over SSH),
  `SHEPHERD_SPUR_KNOWN_HOSTS` (the login node's host keys, as `ssh-keyscan` prints them: one line per key of
  every node behind the name), `SHEPHERD_APP_ID` (the App's id), `SHEPHERD_ALLOWED_USERS` (a JSON list such as
  `["alice", "bob"]`) and `SHEPHERD_LLM_MODEL` (the model of the foreman's, the playbook's and the doctor's
  agents).

The release and the stack upgrade read no variable for their model: `workflows/shared/fortnightly-pull-request.md`
names it for both (`model: Claude-Opus-5.5`, the name the gateway takes), and changing it is a change to that
file and both locks. The model gateway's URL is not a variable either:
`workflows/shared/shepherd.md` names it (`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it
compiles.

On the spur cluster, as the user of `SHEPHERD_SPUR_HOST`, who may submit with `job.account`, `job.qos` and
`job.partition` of `RESOURCES.md` and run Docker on its nodes:

```sh
mkdir -p -m 700 ~/.shepherd/secrets/shepherd-model         # job.model_secret
cp harness/automations/shepherd/scripts/spur_gate.py ~/.shepherd/spur_gate.py
(umask 077; cat > ~/.shepherd/secrets/shepherd-model/ANTHROPIC_API_KEY; cat > ~/.shepherd/secrets/shepherd-model/ANTHROPIC_BASE_URL)
echo 'command="python3 $HOME/.shepherd/spur_gate.py",restrict <the public key>' >> ~/.ssh/authorized_keys
```

The key is one made for the shepherd alone (`ssh-keygen -t ed25519`), its private half the secret
`SHEPHERD_SPUR_SSH_KEY`. The two files in `shepherd-model` are a batch's model access, mounted read-only in its
container; no batch is created while `job.model_secret` is empty or the cluster has no such folder. The home
directory must be the same on the login nodes and the GPU nodes: a job's folder and log are there. A person
copies `spur_gate.py` to the cluster again after a change: no workflow writes it. A node that takes jobs and never
starts them is named in `~/.shepherd/exclude` (`node-180,node-[7-9]`, as `spur submit -x` takes it): no job is
given it, and no host name enters this repository.

**What holds the key to the gate, and what does not.** With the line above, the login node runs the gate for the
key whatever it asks, with no shell, forwarding or terminal: the key submits, reads and cancels the shepherd's
own jobs and nothing else. A job is still what its sender says: the gate checks that the image is pinned by
digest and that no value reads as an option, not which image or entry command it is, so whoever holds the key
runs a container of their choice as the cluster's user. A login node whose `sshd_config` has a `ForceCommand` of
its own does not hold it: that command runs in place of the key's, and the key then runs any command as its
user. Check once that `ssh -i <key> <user>@<login node> id` is refused by the gate. On such a node the line also
begins `from="<the runner host's address>",`, which holds the key to that host, and the user is one made for the
shepherd where the cluster has one.

`mode: observe` in `RESOURCES.md` creates no batch; the agents still plan and report.

## The runner

A self-hosted runner carries the label `aklr-shepherd`, and nothing else. Every job that runs a script of the
shepherd's or calls a model runs on it; gh-aw's housekeeping jobs run on GitHub's runners, and so does the
`publish` job of `fortnightly-release-publish.yml`, which installs what builds the wheel. It must reach GitHub,
the spur login node (SSH) and the model gateway.

The node's job holds a runner for as long as batches are queued, and with one runner nothing else of the
shepherd's would run meanwhile, not even the gate that stops a request when its issue is closed. So run at least
two runners, one more than `limits.max_nodes`, on the same host. Each is the container below, under its own name
and Docker volume, with the same `/var/tmp/shepherd` mounted: the request records and the runs' inboxes, which
outlive the container.

The runner is a container with its own `/tmp` and Docker, because gh-aw writes under `/tmp/gh-aw` and starts its
sandbox with Docker. Its image is not in this repository; whoever runs the runner keeps it. It is
`ghcr.io/actions/actions-runner` with `gh`, `jq`, `python3-yaml`, `openssh-client` and `iptables` added, and an
entrypoint that starts the inner Docker, registers the runner once and runs it. A job installs nothing, so a new
dependency goes into the image before the workflow that needs it merges.

```sh
docker run -d --name aklr-shepherd-runner --privileged --restart unless-stopped \
  -e RUNNER_URL=https://github.com/AMD-AGI/AKLR -e RUNNER_NAME=aklr-shepherd \
  -e RUNNER_TOKEN="$(gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token)" \
  -v aklr-shepherd-dind:/var/lib/docker -v /var/tmp/shepherd:/var/tmp/shepherd aklr-shepherd-runner
```

The entrypoint gives a runner its name as its one label, so a second container (`RUNNER_NAME=aklr-shepherd-2`,
its own volume `aklr-shepherd-dind-2`) is given the label once it has registered:
`gh api -X PUT repos/AMD-AGI/AKLR/actions/runners/<its id>/labels -f 'labels[]=aklr-shepherd'`.
Stop a container with `docker stop`, not `docker rm -f`, or GitHub holds the runner's session for a while and the
next one waits for it.

## Change the workflows

Each workflow's source is in `workflows/`; the `.lock.yml` gh-aw compiles from it is in `.github/workflows/`.
Both are committed. `shepherd-spur.yml` is written by hand and not compiled. After changing a source's front
matter or prompt, compile:

```sh
harness/automations/shepherd/scripts/compile_workflows.sh          # compiles, and moves the locks to .github/workflows/
harness/automations/shepherd/scripts/compile_workflows.sh --check  # fails when a committed lock is not its source's
```

`harness/tests/shepherd/test_workflows.py` runs `--check` where gh-aw is installed, and a pre-commit hook runs
the `gh aw lint` rules listed in `.pre-commit-config.yaml` on a changed source. `action-pin` is not among them:
a step written by hand names its action by version tag, and the compiler writes the tag's commit into the lock.

A new kind of work is a new playbook: a workflow under `workflows/` that a dispatch starts with the input
`issue` and that lets the App start it (`on.bots`). List it in the foreman's `safe-outputs.dispatch-workflow`
and its prompt's table, give it a gate that runs `shepherd.py observe --issue`, and a step that runs
`shepherd.py handover --playbook <its name>`. Its `run-name` ends with ` #<issue>`: that is how the foreman's
last step sees that a run was started for a request, and gives the request another pass when none was.
