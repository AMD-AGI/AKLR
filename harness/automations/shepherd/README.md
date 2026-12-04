# shepherd

shepherd works unattended on what its users ask for in GitHub issues. A member (a login in the
repository variable `SHEPHERD_ALLOWED_USERS`) writes an issue in their own words ("make Kimi-K3's GEMMs
20% faster", "bring `bmm_n128_k512` to its roofline", "write kernels for the GEMM schemas that have
none, and keep going") and labels it `shepherd`. The foreman turns the request into targets, their
batches run on GPU nodes, and what passes comes back as draft pull requests. One comment on
the issue shows where every campaign stands, with its pull request; a `shepherd:<status>` label says
whether it is `queued`, `running`, `idle`, `done`, or waits for its owner (`needs-owner`).

## The parts

| | |
|---|---|
| [`workflows/optimize-and-deliver-kernels.md`](workflows/optimize-and-deliver-kernels.md) | The workflow that takes requests: its gh-aw jobs, and the agent's prompt. The prompt is the foreman's pass (reads the inbox, answers each request) and its four sections, Plan, Launch, Harvest and Close: schema targets with a goal, each optimized by a KernelForge forge-loop campaign. |
| [`workflows/diagnose-shepherd-stops.md`](workflows/diagnose-shepherd-stops.md) | The doctor, a second agent in its own workflow: why a request stopped or a run failed, and a draft pull request when the shepherd's own files are the cause. |
| [`INTERFACE.md`](INTERFACE.md) | Where the agent and the scripts meet: the inbox, the `answer_request` safe output, what a batch returns, what the scripts decide. |
| [`RESOURCES.md`](RESOURCES.md) | The resource manual. Its front matter holds every value and default: what a batch's workload is made of, the guards, and the ranges a request chooses within; the scripts read it. Its text tells the agent how to choose and obtain each value of a workload. The paths a pull request may change are the workflow's `allowed-files`. |
| [`scripts/shepherd.py`](scripts/shepherd.py) | Everything deterministic: who may ask, the frozen text, the record of every batch, limits, the progress comment, labels, pull request records. |
| [`scripts/targets.py`](scripts/targets.py), [`roofline.py`](scripts/roofline.py), [`model_calls.py`](scripts/model_calls.py) | What the agent lists targets with: the schemas a request can mean, their roofline, the models' calls. |
| [`scripts/compile_workflows.sh`](scripts/compile_workflows.sh) | Compiles `workflows/` into `.github/workflows/`. |
| [`scripts/campaign-runner/`](scripts/campaign-runner) | What a batch runs on its GPU node: the pod's entry (`entrypoint.sh`), the worker script, and the files beside it. |
| [`models/`](models) | Which schemas each model's serving calls, and how often. |

A workflow is its agent's entry, so the foreman and the doctor have no file besides their workflow. There is
no `agents/` (for agents of a general ability, such as a reviewer) and no `skills/` (for a general skill or
fixed steps): the shepherd has neither yet.

## How a run goes

The runtime is [GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw). The sources are in
[`workflows/`](workflows); `.github/workflows/` holds only the `.lock.yml` gh-aw compiles from each, and both
are committed. After changing a source, frontmatter or prompt:

```sh
harness/automations/shepherd/scripts/compile_workflows.sh          # compiles, and moves the locks to .github/workflows/
harness/automations/shepherd/scripts/compile_workflows.sh --check  # fails when a committed lock is not its source's
```

A lock compiled outside `.github/workflows/` would look for its source there at run time, twice. `stale-check:
false` drops the lock's own check that it is its source's, which `--check` replaces
(`harness/tests/shepherd/test_workflows.py` runs it where gh-aw is installed). `inlined-imports: true` puts the
prompt in the lock, so a change to the prompt needs a compile too.

| Job | Calls a model | Holds | Does |
|---|---|---|---|
| gate | no | the App token | Checks the member, freezes or stops the request, records pull requests, finds the batches due a look, writes the inbox, rewrites the comment and label. Decides whether the agent has anything to do. |
| agent | yes | SaFE's workload tools, through gh-aw's MCP gateway | The foreman's pass: what the text asks for, the next batch's specs and its workload, what its live batches are doing, what to do with results. Answers through the `answer_request` safe output; asks for draft pull requests through safe outputs. |
| answer_request | no | nothing | gh-aw's safe-output job for the agent's answers, when the agent finished and its threat detection found nothing: checks each against the request and `RESOURCES.md`, and records it. |
| progress | no | the App token | Rewrites the comment and label again; uploads the request records as the run's artifact. |

The agent's sandbox mounts nothing of the shepherd's: a step hands it its run's inbox, less the requests that
changed while the run waited for the agent's slot, at `/tmp/gh-aw/agent/shepherd/`. It reaches SaFE only as the `safe` command, each call one of the tools the
workflow's `mcp-servers.safe.allowed` lists, made by gh-aw's gateway outside the sandbox: the SaFE key is the
gateway's, and the sandbox never holds it. No script talks to SaFE. Every job on the runner starts from an empty workspace, since an agent's sandbox
writes the runner's checkout, `.git` included. The request records
(`/var/tmp/shepherd/state/requests/<issue>.json`) are written by `shepherd.py` alone.

A batch is one SaFE workload the agent creates as [`RESOURCES.md`](RESOURCES.md) says: one whole node, one
campaign per card, in the image `stack.json` names. Its pod starts bare: the entry point checks out the
workflow's commit, and what a batch needs (Claude Code, Hyperloom) is installed at start. Inside it
([`scripts/campaign-runner/`](scripts/campaign-runner)) a script installs and checks the
environment once, then per campaign: a script runs `forge_task prepare`, an agent follows
`harness/skills/forge-loop-campaign/SKILL.md` from the loop to the commit, and a script checks the result
in a fresh clone with no model access (`aklr export check`, `aklr validate`, the stress gate). What the batch leaves rides the
pod's log, which the agent reads and unpacks before it deletes the workload ([`INTERFACE.md`](INTERFACE.md)).
The pull request's GPU CI is the independent check.

## When it stops

[`workflows/diagnose-shepherd-stops.md`](workflows/diagnose-shepherd-stops.md) starts when a request
gets the `shepherd:needs-owner` label and when a shepherd run fails. The doctor reads the progress comment,
the batches' returns and the failed jobs' logs, and tells a stop that belongs to the request or the moment
from one the next request would hit too. For the second kind it opens one draft pull request, titled
`[shepherd-doctor]`, that changes the shepherd (anything under this folder, its tests, its workflows); a cause
anywhere else it reports in a comment. It never touches the request: the owner labels the issue `shepherd`
again once the fix is merged.

## Who can ask, and what

- Only the logins in `SHEPHERD_ALLOWED_USERS` count. The issue must be written by a member and labeled
  `shepherd` (or closed) by a member; a manual dispatch must be a member's. Anyone else's label, edit,
  close or comment is ignored.
- The request is the issue's text as the labeling event carried it; the comment shows that text.
  Editing the issue changes nothing until a member labels it again (remove the label, add it back),
  which replaces the request. Labeling again without an edit answers "go on" to a request that waits
  for its owner.
- A request says what to optimize and how far: schemas, a model, an op, a speedup, "to roofline", an
  order, how long each campaign runs, how many batches, a budget. Within `RESOURCES.md`'s ranges these
  are the requester's; what it cannot give is said in the comment.
- There is no money budget in the manual. Without one stated, a request gets what its goal needs within
  the defaults: one batch, or three for "keep going", after which its owner is asked. What always
  holds: a batch's time limit, two attempts per target, the count of running batches, and the stops
  below.
- shepherd stops by itself and asks (`needs-owner`) when a batch started no optimization loop, when two
  batches in a row delivered nothing, and when a goal is provably out of reach.
- Closing the issue stops the request: its batch is deleted and the comment gets the final summary.
  Open pull requests stay. Merging is always a person's.

## Enable it

Give the repository: the `aklr-shepherd` self-hosted runner (below); the secrets `SHEPHERD_LLM_API_KEY`
(the model gateway's subscription key, for the agents of the workflows), `SHEPHERD_SAFE_API_KEY`
(a Primus-SaFE key whose owner may create workloads in `workload.workspace_id`) and
`SHEPHERD_APP_PRIVATE_KEY`; the variables
`SHEPHERD_APP_ID` (the shepherd's GitHub App, installed on the repository with issues, pull requests and
contents write), `SHEPHERD_ALLOWED_USERS` (a JSON list such as `["alice", "bob"]`),
`SHEPHERD_LLM_MODEL` and `SHEPHERD_SCHEDULE_ENABLED` (`true` starts the
schedule, which is what looks at a batch again). The model gateway's URL is not a variable: each workflow's
source names it (`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

Give SaFE, in that workspace, a general secret with the keys `ANTHROPIC_API_KEY` and `ANTHROPIC_BASE_URL`,
and put its ID in `RESOURCES.md` as `workload.model_secret`: a batch's model access is that secret, mounted
in its pod, and no batch is created while the value is empty.

`mode: observe` in `RESOURCES.md` plans and reports without creating anything.

## The runner

One self-hosted runner carries the label `aklr-shepherd`, and nothing else. Every job that runs a script of the
shepherd's or calls a model runs on it (gate, agent, detection, answer_request, progress). gh-aw's own jobs do
not: pre_activation, activation and conclusion run on GitHub's `ubuntu-slim`, and safe_outputs, which opens the
pull requests, on `ubuntu-latest`. gh-aw takes the runner's machine as its own: it writes under `/tmp/gh-aw`, before the agent starts it
rewrites and checks every Git checkout under `/tmp`, and it starts its sandbox with Docker. So the runner is a
container with its own `/tmp` and its own Docker. Its image is not in this repository: whoever runs the runner
keeps it. It is `ghcr.io/actions/actions-runner` with `gh`, `jq`, `python3-yaml` and `iptables` added, and an
entrypoint that starts the inner Docker, registers the runner once and runs it.

```sh
docker run -d --name aklr-shepherd-runner --privileged --restart unless-stopped \
  -e RUNNER_URL=https://github.com/AMD-AGI/AKLR -e RUNNER_NAME=aklr-shepherd \
  -e RUNNER_TOKEN="$(gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token)" \
  -v aklr-shepherd-dind:/var/lib/docker -v /var/tmp/shepherd:/var/tmp/shepherd aklr-shepherd-runner
```

The image carries what the jobs' own steps use (`gh`, `jq`, PyYAML for `python3 -I`): a job installs nothing, so
a new dependency goes into the image and the container is replaced before the workflow that needs it merges.
The container registers itself once, as a runner with the one label `aklr-shepherd`. The host's `/var/tmp/shepherd`
is the request records and the runs' inboxes: it outlives the container, which takes it over for its own
user at its first start. The `aklr-shepherd-dind` volume is only the inner Docker's images. The host needs local
disk for Docker and a route to GitHub, SaFE and the model gateway. Stop the container with `docker stop`, not
`docker rm -f`, or GitHub holds the runner's session for a while and the next one waits for it.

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
  python harness/automations/shepherd/scripts/model_calls.py \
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
(`scripts/roofline.py`): the least time one call's matrix math and bytes
take on MI355X, from the schema file alone. It has formulas for the GEMM contracts and `fused_moe`, and
counts bytes alone for the memory-bound ones; a schema of any other contract is skipped by `roofline`.
