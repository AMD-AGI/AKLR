# shepherd

shepherd works unattended on what its users ask for in GitHub issues. A member (a login in the
repository variable `SHEPHERD_ALLOWED_USERS`) writes an issue in their own words ("make Kimi-K3's GEMMs
20% faster", "bring `bmm_n128_k512` to its roofline", "write kernels for the GEMM schemas that have
none, and keep going") and labels it `shepherd`. The foreman routes the request to a playbook, the
playbook's batches run on GPU nodes, and what passes comes back as draft pull requests. One comment on
the issue shows where every campaign stands, with its pull request; a `shepherd:<status>` label says
whether it is `queued`, `running`, `idle`, `done`, or waits for its owner (`needs-owner`).

[DESIGN.md](DESIGN.md) is the record of why it is built this way.

## The parts

| | |
|---|---|
| [`foreman/SKILL.md`](foreman/SKILL.md) | The agent's entry: reads the inbox, routes each request, runs its playbook, writes the outbox. |
| [`foreman/PLAYBOOKS.md`](foreman/PLAYBOOKS.md), [`playbooks.yaml`](foreman/playbooks.yaml) | What a playbook is, the inbox and outbox formats, and the registry. |
| [`foreman/scripts/shepherd.py`](foreman/scripts/shepherd.py) | Everything deterministic: who may ask, the frozen text, batches, limits, the progress comment, labels, pull request records. |
| [`foreman/scripts/safe_job.py`](foreman/scripts/safe_job.py) | A shell script as one Primus-SaFE workload. |
| [`playbooks/optimize-and-deliver-kernels`](playbooks/optimize-and-deliver-kernels/SKILL.md) | The first playbook: schema targets with a goal, each optimized by a KernelForge forge-loop campaign. |
| [`doctor/SKILL.md`](doctor/SKILL.md) | A second agent, in its own workflow: why a request stopped or a run failed, and a draft pull request when the shepherd's own files are the cause. |
| [`policy.yaml`](policy.yaml) | Where batches run, the guards, and the ranges a request chooses within. |
| [`models/`](models) | Which schemas each model's serving calls, and how often. |

## How a run goes

The runtime is [GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw):
[`.github/workflows/shepherd-foreman.md`](../../../.github/workflows/shepherd-foreman.md) is the source,
`gh aw compile --approve shepherd-foreman` writes the `.lock.yml` beside it, and both are committed.

| Job | Calls a model | Holds | Does |
|---|---|---|---|
| gate | no | the App token, the SaFE key | Checks the member, freezes or stops the request, collects and deletes ended batches, records pull requests, writes the inbox, rewrites the comment and label. Decides whether the agent has anything to do. |
| agent | yes | nothing that spends | The foreman and the request's playbook: what the text asks for, the next batch's specs, what to do with results. Writes the outbox; asks for draft pull requests through safe outputs. |
| dispatch | no | the SaFE key, the model key | Checks the outbox against the request and `policy.yaml`, records it, submits the batch: the playbook's registered worker, with the specs as data. |
| progress | no | the App token | Rewrites the comment and label again; uploads the request records as the run's artifact. |

The agent's sandbox mounts only `/var/tmp/shepherd/work` and cannot reach SaFE. The request records
(`/var/tmp/shepherd/state/requests/<issue>.json`) are written by `shepherd.py` alone.

A batch is one whole node, one campaign per card. Inside it
([`worker/`](playbooks/optimize-and-deliver-kernels/worker)) a script installs and checks the
environment once, then per campaign: a script runs `forge_task prepare`, an agent follows
`harness/skills/forge-loop-campaign/SKILL.md` from the loop to the commit, and a script checks the result
in a fresh clone with no model access (`aklr export check`, `aklr validate`, the stress gate). The pull
request's GPU CI is the independent check.

## When it stops

[`.github/workflows/shepherd-doctor.md`](../../../.github/workflows/shepherd-doctor.md) starts when a request
gets the `shepherd:needs-owner` label and when a shepherd run fails. The doctor reads the progress comment,
the batches' returns and the failed jobs' logs, and tells a stop that belongs to the request or the moment
from one the next request would hit too. For the second kind it opens one draft pull request, titled
`[shepherd-doctor]`, that changes what the shepherd follows (`playbooks/`, `foreman/*.md`, `runner/`); a cause
anywhere else it reports in a comment. It cannot change `policy.yaml`, `foreman/scripts/`, `playbooks.yaml`,
a workflow or itself, and it never touches the request: the owner labels the issue `shepherd` again once the
fix is merged.

## Who can ask, and what

- Only the logins in `SHEPHERD_ALLOWED_USERS` count. The issue must be written by a member and labeled
  `shepherd` (or closed) by a member; a manual dispatch must be a member's. Anyone else's label, edit,
  close or comment is ignored.
- The request is the issue's text as the labeling event carried it; the comment shows that text.
  Editing the issue changes nothing until a member labels it again (remove the label, add it back),
  which replaces the request. Labeling again without an edit answers "go on" to a request that waits
  for its owner.
- A request says what to optimize and how far: schemas, a model, an op, a speedup, "to roofline", an
  order, how long each campaign runs, how many batches, a budget. Within `policy.yaml`'s ranges these
  are the requester's; what it cannot give is said in the comment.
- There is no money budget in the policy. Without one stated, a request gets what its goal needs within
  the defaults: one batch, or three for "keep going", after which its owner is asked. What always
  holds: a batch's time limit, two attempts per target, the count of running batches, and the stops
  below.
- shepherd stops by itself and asks (`needs-owner`) when a batch started no optimization loop, when two
  batches in a row delivered nothing, and when a goal is provably out of reach.
- Closing the issue stops the request: its batch is deleted and the comment gets the final summary.
  Open pull requests stay. Merging is always a person's.

## Enable it

Give the repository: the `aklr-claude` self-hosted runner (below); the secrets `SHEPHERD_LLM_API_KEY`
(the model gateway's subscription key; batches get it in their environment), `SHEPHERD_SAFE_API_KEY`
(a Primus-SaFE key for `execution.safe.workspace`) and `SHEPHERD_APP_PRIVATE_KEY`; the variables
`SHEPHERD_APP_ID` (the shepherd's GitHub App, installed on the repository with issues, pull requests and
contents write), `SHEPHERD_ALLOWED_USERS` (a JSON list such as `["alice", "bob"]`),
`SHEPHERD_LLM_BASE_URL`, `SHEPHERD_LLM_MODEL` and `SHEPHERD_SCHEDULE_ENABLED` (`true` starts the
schedule, which is what collects a batch when it ends).

`mode: observe` in `policy.yaml` plans and reports without submitting anything.

## The runner

gh-aw takes the runner's machine as its own: before the agent starts it rewrites and checks every Git
checkout under `/tmp`, and it starts its sandbox with Docker. On a machine other people use, run the runner
in a container that has its own `/tmp` and its own Docker, built from `runner/`:

```sh
docker build -t aklr-claude-runner harness/automations/shepherd/runner
docker run -d --name aklr-claude-runner --privileged --restart unless-stopped \
  -e RUNNER_URL=https://github.com/AMD-AGI/AKLR -e RUNNER_NAME=aklr-claude \
  -e RUNNER_TOKEN="$(gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token)" \
  -v aklr-claude-dind:/var/lib/docker -v aklr-claude-shepherd:/var/tmp/shepherd aklr-claude-runner
```

The container registers itself once, as a runner with the one label `aklr-claude`. The `aklr-claude-shepherd`
volume is `/var/tmp/shepherd`, the request records and the batches' returns: keep it when the container is replaced. The host needs
local disk for Docker and a route to GitHub, SaFE and the model gateway. Stop the container with `docker stop`,
not `docker rm -f`, or GitHub holds the runner's session for a while and the next one waits for it.

## Model call tables

`models/<model>.json` says which Points a model's serving calls and how often: `calls` maps a schema's `name`
to its workloads' axes (`m=1,n=32`, as the schema writes them) and each to the calls made at it per the unit
`per` names: `forward pass` in every table, one decode step or one prefill chunk that reaches the Point, so a
GEMM every one of 61 layers calls counts 61. `source` names the run the counts are from. `targets.py --model` keeps only the schemas a model calls, and its
`gap` order weighs each workload's time over the roofline by these calls. A `1` is a seed, not a
measurement. A PR that adds a schema or a Point adds it to the table of each model whose serving calls it;
`harness/tests/shepherd/test_model_calls.py` checks that every committed schema is in some table.

To measure a table, serve the model with AKLR on and `AKLR_EXPORT=1` under the load to weigh by, then at the
repository root:

```bash
python -m aklr export --from <calls dir> --to <scratch dir> --language flydsl |
  python harness/automations/shepherd/playbooks/optimize-and-deliver-kernels/scripts/model_calls.py \
    record --model <model> --source "<engine, layout, load, hardware, date>" \
    --per "forward pass" --units <forward passes the run made>
```

It divides each count by `--units`, so record a run whose forward passes all reach the same Points (one batch
size, a fixed number of steps, warmup kept out). `per` is in the file because a count means nothing without
it; a run counted per another unit is refused, and the test refuses tables whose `per` differ, since counts
per different units do not add up over the target models.

It writes the calls of every Point the run reached, on any GPU: a call is counted whether or not a kernel
served it. A Point the run did not reach keeps its value.

The roofline a workload is measured against is the shepherd's own
(`playbooks/optimize-and-deliver-kernels/scripts/roofline.py`): the least time one call's matrix math and bytes
take on MI355X, from the schema file alone. It has formulas for the GEMM contracts and `fused_moe`, and
counts bytes alone for the memory-bound ones; a schema of any other contract is skipped by `roofline`.
