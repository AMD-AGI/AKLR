# shepherd

shepherd optimizes AKLR kernels on request, with nobody watching: a team member asks in a GitHub issue, a GPU
node does the work, and the results come back as draft pull requests for a person to review and merge. It also
maintains selected shepherd pull requests on request, upgrades AKLR's stack and releases AKLR every two weeks,
and changes the kernel optimization book every week. It runs on
[GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw).

## Requesting work

Open a GitHub issue describing what you want in plain language (for example, "make Kimi-K3's GEMMs 20% faster"
or "write kernels for GEMM schemas that have none") and label it `shepherd`. Both the author and the person
adding the label must be in `SHEPHERD_ALLOWED_USERS`. You can name targets (schemas, a model, or an op), a
speedup goal (default: AKLR's entry bar), and limits (loop hours, batches, or a deadline), clipped by
[`RESOURCES.md`](RESOURCES.md). Non-kernel requests (questions, reviews, code or doc edits) are handled
directly, returning an answer and a draft pull request if files changed.

One comment tracks progress and lists campaigns with their pull requests. A `shepherd:<status>` label shows the
state: `queued`, `running`, `idle` (paused until re-labeled), `needs-doctor` (under automated diagnosis),
`needs-owner` (waiting for you), or `done`.

- **Change**: editing alone does nothing; remove and re-add `shepherd` to restart with the edited text.
- **Resume**: remove and re-add `shepherd` without editing to continue an `idle`, `needs-owner`, or
  `needs-doctor` request.
- **Stop**: close the issue to delete its batches and give up its GPU node. Open pull requests stay.

## Maintaining pull requests

Foreman also accepts a request to maintain one pull request and starts the `maintain-pull-requests` playbook.
The playbook currently handles only open, same-repository pull requests authored by `aklr-shepherd[bot]` and
labeled `upgrade-stack`.

A request comes from one of these sources:

- A new top-level pull request comment that mentions `@aklr-shepherd` anywhere, for example
  `@aklr-shepherd`, `@aklr-shepherd fix the CI failures` or `请 @aklr-shepherd 看一下`. Edited comments and
  review comments do not start it.
- A manual Foreman run with its `pr` input set to the pull request number.

The comment author or the person who starts the manual run must be in `SHEPHERD_ALLOWED_USERS`. A comment
author also needs write, maintain or admin permission on the repository. The gate binds the comment by its ID
and checks the comment and bound head again before `safe_outputs` starts. A bare `@aklr-shepherd` or a manual run
maintains the whole pull request; other text narrows the run to what it asks. A question or analysis gets
one reply and no other write. The run repairs CI failures only when the comment asks for it, reading the
bound head's job logs through GitHub's MCP server.

The playbook binds the pull request's current head and reads its reviews, comments and review threads through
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

## What happens to a request

1. **Plan.** An agent turns the request into targets and queues batches (or completes a non-kernel task itself).
2. **Run.** A GPU node on spur runs batches one after another, one campaign per GPU, using KernelForge and
   checking results in a fresh clone without model access. If a node hits its time limit, work resumes on the
   next node from each campaign's last saved round.
3. **Deliver.** After each batch, an agent opens a draft pull request (labeled `ci:gpu`) for each passing
   campaign and queues follow-up batches if needed. Humans always review and merge.
4. **Recover.** On failure (`needs-doctor`), an automated doctor opens a draft fix pull request for bugs in
   shepherd itself, reports external causes in a comment (or a `[shepherd-doctor]` issue), and either retries
   the request or hands it to you (`needs-owner`).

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
a time limit of CI's, the image table in `.github/README.md`) is changed on `main` by a person. A run of either workflow that fails starts the doctor.

- **Patch release / retry after fixing `main`**: `gh workflow run fortnightly-release.lock.yml -f now=true`
  (to patch from the latest tag instead of `main`, see `harness/skills/release/SKILL.md`).
- **Trial release**: `gh workflow run fortnightly-release.lock.yml -f now=true -f trial=true` (starts no CI
  run and asks for no approval, so nothing is published; drafts release and notes when `main` has a green
  full `AKLR-CI` run, started with `gh workflow run ci.yaml --ref main -f gpu_priority=high` — delete the
  draft afterwards).
- **Manual stack upgrade**: `gh workflow run fortnightly-stack-upgrade.lock.yml` (close a trial PR before CI
  turns green, since green CI marks it ready and notifies reviewers).
- **Stop**: disable `fortnightly-release` or `fortnightly-stack-upgrade` on GitHub; `mode: observe` in
  `RESOURCES.md` pauses new kernel batches only.

## Weekly book change

`weekly-book-update` has a timer every Sunday at 21:13 Beijing time. It does nothing while a pull request labeled
`book-weekly` is open. Otherwise a script reads the pull requests merged into `main` in whole UTC days up to the day
before the run, from the day after the newest finished window, or where the earliest unmerged one started, or seven
days back (the window is in the branch name, `book-weekly/<since>_<until>`), searched as one
`merged:<since>..<until>` range and kept by merge day. Of those that changed `aklr/plugins/` (the measurement bot's
aside) it reads the Tradeoffs and Known limits of their descriptions, the review threads their authors answered,
their fix and revert commits, and `main`'s later fixes of their plugin files, one candidate a line in `todo.tsv`;
and `book_case_kernels.py`'s DRIFT pages, the case pages whose numbers `main` no longer stores (`drift.tsv`). Its
agent decides every candidate in `decisions.tsv` (at most one in five deferred, each with its own reason), takes
drifted pages from the top until five are refreshed, each refreshed kernel with a claim of its own (a page is `new`
by the commit that wrote its own definitions' values, and one the last run found nothing to refresh on, the same
drift, is taken last), and keeps the book from growing (`maintenance/book_budget.py --check`: as many words
removed as added); a post-step refuses a run whose decisions `book_weekly.py decisions` fails, or whose decisions
changed the book with no pull request, and keeps the tables as the `book-weekly-decisions` artifact. It opens one draft pull
request labeled `book-weekly`. A pull request that changes anything but the
book's pages, the case pages' mappings to kernels and the measured points under `harness/scripts/kernel_book/`
(`maintenance/`, `CONTRIBUTING.md` and the scripts included) is refused.
A change only a GPU can confirm goes with a claim and a throwaway test, and in the opening run the residue step
refuses a measured number a page gains that no claim states (`scripts/book_verify.py unclaimed`; a speed order with no
number is the prompt's to require): when the run ends,
`book-gpu-verify` runs them on a CI GPU node (`aklr-safe`, `gpu_job.sh`, at most 150 minutes, medium priority),
each on two GPUs, and judges them by rule (`scripts/book_verify.py`). `weekly-book-update` then starts on the pull
request: it keeps what both GPUs confirmed, with their values, takes back or rewrites the rest, and makes the pull
request ready for review; a script refuses a pull request that still holds a claim that did not pass. One GPU check
a pull request: GitHub starts no workflow when that update ends, so it writes no new claim. A person reviews and
merges it; a window whose pull request is closed unmerged is read again,
whole, and a window is at most 7 days, what one run decides: a longer one is read a week at a time. A window is
finished by its merged pull request, or by an opening run on `main` that decided every candidate, changed nothing
(`noop`) and ended in success: it leaves the window as the `book-weekly-window` artifact (90 days), which the gate
reads, so a quiet week is not read again.

- **Run now / another window**: `gh workflow run weekly-book-update.lock.yml [-f since=YYYY-MM-DD]`.
- **Hand a run on by hand**: `workflow_run` runs `main`'s files and follows runs on `main` alone, so a run on another
  ref (or one GitHub's chain of three did not reach) goes on with `gh workflow run book-gpu-verify.yaml --ref <ref> -f
  claims_run=<the opening run>`, then `gh workflow run weekly-book-update.lock.yml --ref <ref> -f verify_run=<that
  GPU check>`.
- **Stop**: disable `weekly-book-update` (and `book-gpu-verify`) on GitHub.

## Enable it

- **Labels**: `shepherd` (`shepherd:<status>` labels are auto-created), `release`, `upgrade-stack`, and
  `book-weekly`.
- **GitHub App**: login `aklr-shepherd[bot]` with write access to issues, pull requests, contents, actions, and
  workflows (the stack upgrade needs workflows write because a merge of `main` into its pull request's branch
  can carry CI's files).
- **Environments**: a repository admin creates two under Settings → Environments.
  - `shepherd`, restricted to the `main` branch, holds the secrets and variables below. The jobs that read
    them run in it with `deployment: false`, so no deployments are recorded.
  - `release-approval`, with Required reviewers, before the first release; publishing is refused while it has
    none. Only the release's `approve` job runs in it.
- **Secrets** of `shepherd`: `SHEPHERD_LLM_API_KEY` (the model gateway's key), `SHEPHERD_SPUR_SSH_KEY` (the
  private key the spur login node knows, below), and `SHEPHERD_APP_PRIVATE_KEY`.
- **Variables** of `shepherd`: `SHEPHERD_SPUR_HOST` (`<user>@<login node>`), `SHEPHERD_SPUR_KNOWN_HOSTS`
  (`ssh-keyscan` keys for every login node behind the hostname), `SHEPHERD_APP_ID`, `SHEPHERD_ALLOWED_USERS`
  (JSON list, e.g. `["alice", "bob"]`), and `SHEPHERD_LLM_MODEL` (for request/doctor workflows; release and
  upgrade pin theirs).

### Spur cluster

Run these as the user of `SHEPHERD_SPUR_HOST`. That user must be allowed to submit jobs with `job.account`,
`job.qos` and `job.partition` of `RESOURCES.md` and to run Docker on the GPU nodes, and its home directory
must be the same on the login nodes and the GPU nodes.

```sh
mkdir -p -m 700 ~/.shepherd/secrets/shepherd-model         # job.model_secret
cp harness/automations/shepherd/scripts/spur_gate.py ~/.shepherd/spur_gate.py
(umask 077; cat > ~/.shepherd/secrets/shepherd-model/ANTHROPIC_API_KEY; cat > ~/.shepherd/secrets/shepherd-model/ANTHROPIC_BASE_URL)
echo 'command="python3 $HOME/.shepherd/spur_gate.py",restrict <the public key>' >> ~/.ssh/authorized_keys
```

The two files under `shepherd-model` are the model key and the gateway URL a batch uses; the third command
reads each from standard input. Make a key for shepherd alone (`ssh-keygen -t ed25519`); its private half is
the secret `SHEPHERD_SPUR_SSH_KEY`. Copy `spur_gate.py` again after it changes: no workflow does. Name a node
that takes jobs and never starts them in `~/.shepherd/exclude` (as `spur submit -x` takes it).

**What the SSH key can do.** With the `authorized_keys` line above, the key can only run `spur_gate.py`: no
shell, no forwarding, no terminal. It submits, reads and cancels shepherd's own jobs. The gate does not check
which image or command a job runs, only that the image is pinned by digest, so whoever holds the key can run a
container of their choice as that user. Check once that `ssh -i <key> <user>@<login node> id` is refused. If it
is not, the login node's `sshd_config` has a `ForceCommand` of its own, which replaces the key's command and
lets the key run anything. On such a node, begin the line with `from="<the runner host's address>",` and use a
user made for shepherd alone.

### Self-hosted runner

shepherd's jobs run on self-hosted runners labeled `aklr-shepherd` and nothing else. They must reach GitHub,
the spur login node (SSH) and the model gateway. A GPU node's job holds one runner for as long as batches are
queued, so run one more runner than `limits.max_nodes`, at least two, on the same host. All of them mount the
same `/var/tmp/shepherd`, where the requests' records are kept.

The image is not in this repository; whoever runs the runners keeps it. It is `ghcr.io/actions/actions-runner`
with `gh`, `jq`, `python3-yaml`, `openssh-client` and `iptables` added, and an entrypoint that starts an inner
Docker, registers the runner and runs it:

```sh
docker run -d --name aklr-shepherd-runner --privileged --restart unless-stopped \
  -e RUNNER_URL=https://github.com/AMD-AGI/AKLR -e RUNNER_NAME=aklr-shepherd \
  -e RUNNER_TOKEN="$(gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token)" \
  -v aklr-shepherd-dind:/var/lib/docker -v /var/tmp/shepherd:/var/tmp/shepherd aklr-shepherd-runner
```

A runner's label is its name. Give each further runner its own name and Docker volume (`aklr-shepherd-2`,
`aklr-shepherd-dind-2`), then add the label once it has registered:
`gh api -X PUT repos/AMD-AGI/AKLR/actions/runners/<its id>/labels -f 'labels[]=aklr-shepherd'`. Stop a
container with `docker stop`, not `docker rm -f`, or the next runner waits for GitHub to let go of the old
session.

### Compiling workflows

Sources in `workflows/` compile to `.github/workflows/*.lock.yml` (both committed; `shepherd-spur.yml` is
hand-written). After editing a workflow source, run:

```sh
harness/automations/shepherd/scripts/compile_workflows.sh          # compile and update .github/workflows/
harness/automations/shepherd/scripts/compile_workflows.sh --check  # verify committed locks match sources
```
