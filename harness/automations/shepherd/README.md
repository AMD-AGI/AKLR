# shepherd

shepherd works unattended on what its users ask for in GitHub issues. A member (a login in the
repository variable `SHEPHERD_ALLOWED_USERS`) writes an issue in their own words ("make Kimi-K3's GEMMs
20% faster", "bring `bmm_n128_k512` to its roofline", "write kernels for the GEMM schemas that have
none, and keep going") and labels it `shepherd`. The foreman starts the workflow the request needs; that
workflow's agent turns it into targets, their batches run on GPU nodes, and what passes comes back as draft
pull requests. A request no workflow does (a question, a review, a change to the code or the documents) is an
ordinary task: the foreman does it itself. One comment on the issue shows the agent's answer and where every
campaign stands, with its pull request; a `shepherd:<status>` label says whether it is `queued`, `running`,
`idle`, `done`, stopped for the doctor to look at (`needs-doctor`), or waits for its owner (`needs-owner`).

## The parts

| | |
|---|---|
| [`workflows/foreman.md`](workflows/foreman.md) | The entry. Its gate takes every event (a `shepherd` label, a closed issue, a run of the playbook's, the node's or the doctor's that ended); its agent, the foreman, chooses the workflow each request needs now and starts it, and does none of that workflow's work. A request no workflow does it does itself: a draft pull request for what it changed, and an answer to its owner. |
| [`workflows/optimize-and-deliver-kernels.md`](workflows/optimize-and-deliver-kernels.md) | A playbook, the one there is: a workflow the foreman starts for one request. Its agent's prompt has four sections, Plan, Launch, Harvest and Close: schema targets with a goal, each optimized by a KernelForge forge-loop campaign. Its run is over in minutes: it waits for no batch. |
| [`.github/workflows/shepherd-node.yml`](../../../.github/workflows/shepherd-node.yml) | The node's workflow, written by hand, with no agent: it holds a request's node on spur, queues the batches the agent asked for, takes the next node when one's time ends, and starts the playbook again each time a batch is over. The only workflow with the key of spur's login node. |
| [`workflows/diagnose-stops.md`](workflows/diagnose-stops.md) | The doctor: why a script stopped a request or a run failed, a draft pull request when the shepherd's own files are the cause, and its verdict on the request: it goes on, or it is its owner's. |
| [`INTERFACE.md`](INTERFACE.md) | Where the agents and the scripts meet: how a request moves, the inbox, the foreman's tools, the `answer_request` safe output, what a batch returns, what the scripts decide. |
| [`RESOURCES.md`](RESOURCES.md) | The resource manual. Its front matter holds every value: what a batch's job is made of, the guards, and the ranges a request chooses within; the scripts read it. Its text says where each value of a job comes from. The paths a pull request may change are the playbook's `allowed-files`. |
| [`scripts/shepherd.py`](scripts/shepherd.py) | Everything deterministic: who may ask, the frozen text, the record of every batch, limits, a request's node and its batches' jobs, the progress comment, labels, pull request records. |
| [`scripts/spur.py`](scripts/spur.py), [`spur_gate.py`](scripts/spur_gate.py) | A request's node and its batches on a spur cluster, over SSH, for the one job that holds the key; and the one program that key runs on the login node. |
| [`scripts/targets.py`](scripts/targets.py), [`roofline.py`](scripts/roofline.py), [`model_calls.py`](scripts/model_calls.py) | What the agent lists targets with: the schemas a request can mean, their roofline, the models' calls. |
| [`scripts/compile_workflows.sh`](scripts/compile_workflows.sh) | Compiles `workflows/` into `.github/workflows/`, the foreman after the workflows it starts. |
| [`scripts/campaign-runner/`](scripts/campaign-runner) | What a batch runs on its GPU node: the container's entry (`entrypoint.sh`), the worker script, and the files beside it. |
| [`models/`](models) | Which schemas each model's serving calls, and how often. |

A workflow is its agent's entry, so the foreman, a playbook's agent and the doctor have no file besides their
workflow. There is no `agents/` (for agents of a general ability, such as a reviewer) and no `skills/` (for
a general skill or fixed steps): the shepherd has neither yet.

A new kind of work is a new playbook: a workflow under `workflows/` that a dispatch starts with the input
`issue` and that lets the shepherd's App start it (`on.bots`), listed in the foreman's
`safe-outputs.dispatch-workflow` and in its prompt's table, with a gate that runs `shepherd.py observe
--issue` and a step that runs `shepherd.py handover --playbook <its name>`.

## How a run goes

The runtime is [GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw). The sources are in
[`workflows/`](workflows); `.github/workflows/` holds the `.lock.yml` gh-aw compiles from each, and both
are committed. The node's workflow is the one written by hand: no agent runs in it. After changing a source, frontmatter or prompt:

```sh
harness/automations/shepherd/scripts/compile_workflows.sh          # compiles, and moves the locks to .github/workflows/
harness/automations/shepherd/scripts/compile_workflows.sh --check  # fails when a committed lock is not its source's
```

A lock compiled outside `.github/workflows/` would look for its source there at run time, twice. `stale-check:
false` drops the lock's own check that it is its source's, which `--check` replaces
(`harness/tests/shepherd/test_workflows.py` runs it where gh-aw is installed). `inlined-imports: true` puts the
prompt in the lock, so a change to the prompt needs a compile too. A step written by hand names its action by
version tag, the one gh-aw uses for its own steps: the compiler writes the tag's commit into the lock. A
pre-commit hook runs `gh aw lint` on a changed source, every rule but `action-pin`, which wants a commit there.

Four workflows, each a run of its own. Nothing runs on a timer: the foreman's runs start on a `shepherd`
issue's events and when another workflow's run ends, by a dispatch from that run's last step.

| Workflow | Starts when | Its agent |
|---|---|---|
| `foreman` | a member labels an issue `shepherd` or closes it; a run of another workflow ended and dispatched it; a member dispatches it | chooses the workflow each request needs now, and starts it; does an ordinary task itself |
| `optimize-and-deliver-kernels` | the foreman starts it for a request | plans, judges what a batch returned, opens pull requests, asks for the next batches |
| `shepherd-node` | a playbook's run recorded batches to run; its own last run, while batches are queued; the doctor let a request go on | none: a script holds the request's node and runs its batches |
| `diagnose-stops` | the run that left a request stopped starts it for the request, or the foreman does; a shepherd run failed | finds the cause, fixes it when it is the shepherd's own, and says whether the request goes on |

The playbook's jobs:

| Job | Calls a model | Holds | Does |
|---|---|---|---|
| gate | no | the App token | Looks at the run's request as a member froze it: records its pull requests, writes the inbox, rewrites the comment and label. Decides whether the agent has anything to do. |
| agent | yes | nothing | What the text asks for, what the last batch returned is worth, the next batch's specs. Answers through the `answer_request` safe output; asks for draft pull requests through safe outputs. |
| answer_request | no | nothing | gh-aw's safe-output job for the agent's answers, when the agent finished and its threat detection found nothing: checks each against the request and `RESOURCES.md`, and records it. |
| progress | no | the App token | Rewrites the comment and label again; uploads the request records as the run's artifact; starts what comes next: the node's workflow for the batches the answer asked for, the doctor for a stop, the foreman. |

A request holds one node for all its batches. The node's workflow asks spur for it when the first batch is
queued, and the batches run on it one after another: the second starts when the first is over, with no wait in
spur's queue and no second install. Each time a batch is over the playbook is started again, and its agent
judges that batch while the node runs the next, so the agent asks for up to `limits.queued_batches` ahead.
One run of the node's workflow looks at the node for `job.watch_minutes` and then starts the next. When spur
ends the node at its time limit (`job.node_minutes`) the script takes another by itself and the batches go on:
one that had finished is not run again, and an interrupted campaign goes on from the last round its loop
wrote. A node lost any other way stops the request for the doctor. The node ends itself when nothing has been
queued for it for `job.idle_minutes`, and spur ends it at its limit, whatever became of the workflows.

The foreman's gate does what only it may: it holds whoever caused the event to the members and freezes or
stops the issue's request. Its agent holds no key. It has a shell, the checkout and GitHub's read tools, and
writes only through its safe outputs: it starts the workflows its `safe-outputs.dispatch-workflow` lists,
asks for draft pull requests against `main` (any path: a task is whatever a member asked for, and merging is
a person's), and answers a request it did itself through `answer_request`, which `shepherd.py` refuses for a
request a playbook has. Its `answer_request` and `progress` jobs do what the playbook's do.

An agent's sandbox mounts nothing of the shepherd's: a step hands it its run's inbox at
`/tmp/gh-aw/agent/shepherd/`, with what the request's batches returned. No agent reaches spur's cluster: its SSH
key is the node's workflow's alone, where no model runs. Every job on the runner starts from an empty workspace,
since an agent's sandbox writes the runner's checkout, `.git` included. The request records
(`/var/tmp/shepherd/state/requests/<issue>.json`) are written by `shepherd.py` alone.

A batch is one container on its request's node, as [`RESOURCES.md`](RESOURCES.md) says: the whole node, one
campaign per card, in the image `stack.json` names. Its container starts bare: the entry point checks out the
workflow's commit, and what a batch needs (Claude Code, Hyperloom) is installed by the request's first batch
into the request's folder on the cluster, which the later ones find. Inside it
([`scripts/campaign-runner/`](scripts/campaign-runner)) a script installs and checks the
environment once, then per campaign: a script runs `forge_task prepare`, an agent follows
`harness/skills/forge-loop-campaign/SKILL.md` from the loop to the commit, and a script checks the result
in a fresh clone with no model access (`aklr export check`, `aklr validate`, the stress gate). What the batch leaves rides the
job's log, which the node's job unpacks ([`INTERFACE.md`](INTERFACE.md)). The foreman then starts the
playbook again, and that run's agent judges what returned.
The pull request's GPU CI is the independent check.

## When it stops

A stop nobody asked for goes to the doctor first, never straight to the owner. The script marks the request
`needs-doctor`, and [`workflows/diagnose-stops.md`](workflows/diagnose-stops.md) is started for it by the run
that found the stop, or by the foreman; the last step of a shepherd run that failed starts it too, for that
run. A question the agent asks its owner is no stop, and starts nothing. The doctor reads the progress comment,
the batches' returns and the failed jobs' logs, and tells a stop that belongs to the request or the moment
from one the next request would hit too. For the second kind it opens one draft pull request, titled
`[shepherd-doctor]`, that changes the shepherd (anything under this folder, its tests, its workflows); a cause
anywhere else it reports in a comment. Of the request it says one thing, through its `doctor_verdict` safe
output: `retry`, and the request goes on from where it stopped (queued batches run, on a new node when theirs
was lost); or `needs-owner`, and the owner labels the issue `shepherd` again once the cause is gone. A doctor
that fails or says nothing leaves the request to its owner, and so does a request the doctor already let go
on `limits.doctor_retries` times.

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
  holds: a batch's time limit, two attempts per target, one node for a request and `limits.node_hours` of
  it, and the stops below.
- shepherd stops by itself (`needs-doctor`, then `needs-owner` when the doctor cannot lift it) when a batch
  started no optimization loop, when a node was lost, when a batch could not be taken; and asks its owner
  (`needs-owner`) when a goal is provably out of reach, when two batches in a row delivered nothing or when
  its node time is used up. A request at
  `needs-doctor`, `needs-owner` or `idle` goes on when a member labels its issue `shepherd` again.
- Closing the issue stops the request: its batches are deleted, its node and what it wrote on the cluster are
  given up, and the comment gets the final summary.
  Open pull requests stay. Merging is always a person's.

## Enable it

Give the repository: the `aklr-shepherd` self-hosted runner (below); the secrets `SHEPHERD_LLM_API_KEY`
(the model gateway's subscription key, for the agents of the workflows), `SHEPHERD_SPUR_SSH_KEY`
(the private key the spur cluster's login node knows, below) and
`SHEPHERD_APP_PRIVATE_KEY`; the variables `SHEPHERD_SPUR_HOST` (`<user>@<login node>`, a node that takes commands over SSH),
`SHEPHERD_SPUR_KNOWN_HOSTS` (the login node's host keys, as `ssh-keyscan` prints them: one line per key of
every node behind the name),
`SHEPHERD_APP_ID` (the shepherd's GitHub App, installed on the repository with issues, pull requests,
contents and actions write: the foreman starts workflows as the App),
`SHEPHERD_ALLOWED_USERS` (a JSON list such as `["alice", "bob"]`) and `SHEPHERD_LLM_MODEL`. The model
gateway's URL is not a variable: each workflow's
source names it (`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

On the spur cluster, as the user of `SHEPHERD_SPUR_HOST`, who may submit with `job.account`, `job.qos` and
`job.partition` of `RESOURCES.md` and run Docker on its nodes:

```sh
mkdir -p -m 700 ~/.shepherd/secrets/shepherd-model         # job.model_secret
cp harness/automations/shepherd/scripts/spur_gate.py ~/.shepherd/spur_gate.py
(umask 077; cat > ~/.shepherd/secrets/shepherd-model/ANTHROPIC_API_KEY; cat > ~/.shepherd/secrets/shepherd-model/ANTHROPIC_BASE_URL)
echo 'command="python3 $HOME/.shepherd/spur_gate.py",restrict <the public key>' >> ~/.ssh/authorized_keys
```

The key is one made for the shepherd alone (`ssh-keygen -t ed25519`), its private half the secret
`SHEPHERD_SPUR_SSH_KEY`. With that line the login node runs the gate for it whatever it asks, with no shell,
forwarding or terminal: the key submits, reads and cancels the shepherd's own jobs and nothing else. Check
it once (`ssh -i <key> <user>@<login node> id` has to be refused by the gate): a login node whose `sshd_config`
has a `ForceCommand` of its own runs that in place of the key's, and the key then runs any command as its
user. On such a node the line also begins `from="<the runner host's address>",`, which holds the key to
that host, and the user is one made for the shepherd where the cluster has one. A batch's
model access is the folder's two files, mounted read-only in its container; no batch is created while
`job.model_secret` is empty or the cluster has no such folder. The home directory has to be the same on the
login nodes and the GPU nodes: a job's folder and its log are there. A change to `spur_gate.py` is copied to
the cluster again by a person: no workflow writes it. A node that takes jobs and never starts them is named in
`~/.shepherd/exclude` there (`node-180,node-[7-9]`, as `spur submit -x` takes it): no job is given it, and no
host name enters this repository.

`mode: observe` in `RESOURCES.md` plans and reports without creating anything.

## The runner

A self-hosted runner carries the label `aklr-shepherd`, and nothing else. Every job that runs a script of the
shepherd's or calls a model runs on it (gate, agent, detection, answer_request, progress, and the node's
workflow's two jobs). The node's job holds a runner while it looks at a request's node, `job.watch_minutes` a
run and one run after another for as long as batches are queued: with one runner nothing else of the
shepherd's runs meanwhile, not the agent that judges a batch, not even the gate that stops a request when
its issue is closed. So there are at least two runners with the label, one more than `limits.max_nodes`, on
the same host: each is the container below again, under its own name and Docker volume,
with the same `/var/tmp/shepherd` mounted, which is all the jobs share (the records' lock holds across the
containers of one host). The runner resolves and reaches the login node (`SHEPHERD_SPUR_HOST`): when ssh
does not, the node's job looks again at its next poll, and fails after 15 minutes without it. gh-aw's own jobs do
not: pre_activation, activation and conclusion run on GitHub's `ubuntu-slim`, and safe_outputs, which opens the
pull requests, on `ubuntu-latest`. gh-aw takes the runner's machine as its own: it writes under `/tmp/gh-aw`, before the agent starts it
rewrites and checks every Git checkout under `/tmp`, and it starts its sandbox with Docker. So the runner is a
container with its own `/tmp` and its own Docker. Its image is not in this repository: whoever runs the runner
keeps it. It is `ghcr.io/actions/actions-runner` with `gh`, `jq`, `python3-yaml`, `openssh-client` and `iptables` added, and an
entrypoint that starts the inner Docker, registers the runner once and runs it.

```sh
docker run -d --name aklr-shepherd-runner --privileged --restart unless-stopped \
  -e RUNNER_URL=https://github.com/AMD-AGI/AKLR -e RUNNER_NAME=aklr-shepherd \
  -e RUNNER_TOKEN="$(gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token)" \
  -v aklr-shepherd-dind:/var/lib/docker -v /var/tmp/shepherd:/var/tmp/shepherd aklr-shepherd-runner
```

The entrypoint gives a runner its name as its one label, so a second container (`RUNNER_NAME=aklr-shepherd-2`,
its own volume `aklr-shepherd-dind-2`) is given the label once it has registered:
`gh api -X PUT repos/AMD-AGI/AKLR/actions/runners/<its id>/labels -f 'labels[]=aklr-shepherd'`.

The image carries what the jobs' own steps use (`gh`, `jq`, PyYAML for `python3 -I`): a job installs nothing, so
a new dependency goes into the image and the container is replaced before the workflow that needs it merges.
The container registers itself once, as a runner with the one label `aklr-shepherd`. The host's `/var/tmp/shepherd`
is the request records and the runs' inboxes: it outlives the container, which takes it over for its own
user at its first start. The `aklr-shepherd-dind` volume is only the inner Docker's images. The host needs local
disk for Docker and a route to GitHub, spur's login node (SSH) and the model gateway. Stop the container with `docker stop`, not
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
