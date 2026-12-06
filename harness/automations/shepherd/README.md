# shepherd

shepherd optimizes AKLR kernels on request, with nobody watching. A team member opens a GitHub issue, labels it
`shepherd` and says what they want. Agents read the request, a GPU node on a spur cluster (a Slurm-like
scheduler) runs the optimization in batches, and what passes comes back as draft pull requests. A person
reviews and merges them. It runs on [GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw).

## Ask for something

Write the request in your own words ("make Kimi-K3's GEMMs 20% faster", "bring `bmm_n128_k512` to its
roofline", "write kernels for the GEMM schemas that have none, and keep going") and label the issue `shepherd`.
A member must have written the issue and a member must label it; members are the logins in the repository
variable `SHEPHERD_ALLOWED_USERS`. A request can name what to optimize (schemas, a model, an op), how far (a
speedup, "to roofline"; the default is AKLR's entry bar) and limits (loop hours, number of batches, a deadline),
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

Nothing runs on a timer: every run starts from an issue event or from the last step of another run. The agents
hold no key and write only through gh-aw safe outputs. The scripts own the records, comment, labels and limits,
in jobs that hold the GitHub App's token. Only `shepherd-spur.yml` holds the SSH key of the spur login node, and
that key runs one program there, `scripts/spur_gate.py`.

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
| [`workflows/`](workflows) | The foreman, the playbook and the doctor, compiled to `.github/workflows/`; `shared/shepherd.md` is the engine, tools and App all three import. |
| [`shepherd-spur.yml`](../../../.github/workflows/shepherd-spur.yml) | The node's workflow: holds a request's node, runs its batches. |
| [`RESOURCES.md`](RESOURCES.md) | Every limit, what a batch's job is made of and what it returns; the scripts read its front matter. |
| [`scripts/`](scripts) | `shepherd.py` does everything deterministic; `spur.py` and `spur_gate.py` reach spur; `targets.py`, `roofline.py`, `model_calls.py` list targets; `campaign-runner/` is what a batch runs. |
| [`models/`](models) | Which schemas each model's serving calls, and how often. |

## Enable it

Give the repository the runner (see [The runner](#the-runner)), the issue label `shepherd` (the script creates
the `shepherd:<status>` labels itself), and a GitHub App installed on it with issues, pull requests, contents and
actions write. The foreman starts workflows as the App, and the workflows expect its bot login to be
`aklr-shepherd[bot]`. Then add:

- The secrets `SHEPHERD_LLM_API_KEY` (the model gateway's subscription key, for the workflows' agents),
  `SHEPHERD_SPUR_SSH_KEY` (the private key the spur login node knows, below) and `SHEPHERD_APP_PRIVATE_KEY`.
- The variables `SHEPHERD_SPUR_HOST` (`<user>@<login node>`, a node that takes commands over SSH),
  `SHEPHERD_SPUR_KNOWN_HOSTS` (the login node's host keys, as `ssh-keyscan` prints them: one line per key of
  every node behind the name), `SHEPHERD_APP_ID` (the App's id), `SHEPHERD_ALLOWED_USERS` (a JSON list such as
  `["alice", "bob"]`) and `SHEPHERD_LLM_MODEL`.

The model gateway's URL is not a variable: `workflows/shared/shepherd.md` names it
(`engine.env.ANTHROPIC_BASE_URL`), since gh-aw has to read it when it compiles.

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
shepherd's or calls a model runs on it; gh-aw's housekeeping jobs run on GitHub's runners. It must reach GitHub,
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
`shepherd.py handover --playbook <its name>`.

## Model call tables

`models/<model>.json` says which Points (a schema's workloads) a model's serving calls and how often per forward
pass. `targets.py --model` keeps only the schemas a model calls and weighs its `gap` order by these calls. A `1`
is a seed, not a measurement. A pull request that adds a schema or a Point adds it to the table of each model
whose serving calls it. The tables are behind `main`: the test that every schema is in some table
(`harness/tests/shepherd/test_model_calls.py`) is marked as an expected failure until they catch up. To measure
a table, serve the model with AKLR on and `AKLR_EXPORT=1` under the load to weigh by, then at the repository
root:

```bash
python -m aklr export --from <calls dir> --to <scratch dir> --language flydsl |
  python harness/automations/shepherd/scripts/model_calls.py \
    record --model <model> --source "<engine, layout, load, hardware, date>" \
    --per "forward pass" --units <forward passes the run made>
```

`record` divides each count by `--units`, so record a run whose forward passes all reach the same Points (one
batch size, a fixed number of steps, warmup kept out). A Point the run did not reach keeps its value, and a run
counted per another unit than the table's `per` is refused.
