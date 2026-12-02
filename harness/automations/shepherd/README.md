# shepherd

shepherd optimizes AKLR kernels unattended, on what its users ask for in GitHub issues. A member
(a login in the repository variable `SHEPHERD_ALLOWED_USERS`) writes an issue that says what to optimize, in their own words
("make Kimi-K3's GEMMs 20% faster", "write kernels for the fused MoE schemas that have none, and keep
going"), and labels it `shepherd`. From then on every run of the workflow works on that request:
it observes GitHub and its GPU workloads, advances each KernelForge campaign as far as confirmed results
allow, admits what the request selects into free slots, validates the kernel and opens a draft PR. The
request stays open, and keeps being worked on, until a member closes the issue.

## How it runs

The runtime is [GitHub Agentic Workflows](https://github.github.com/gh-aw/) (gh-aw):
[`.github/workflows/shepherd-foreman.md`](../../../.github/workflows/shepherd-foreman.md) is the source,
`gh aw compile` writes the `.lock.yml` beside it, and both are committed. The skills stay here:

| | |
|---|---|
| [`skills/foreman`](./skills/foreman/SKILL.md) | The workflow's entry: reads the requests, records what each selects, hands the run on. |
| [`skills/optimize-and-deliver-kernels`](./skills/optimize-and-deliver-kernels/SKILL.md) | One pass over the ledger: observe, advance, admit, validate, deliver. |
| [`policy.yaml`](./policy.yaml) | Who may ask, where campaigns run, and the caps. A request never changes it. |
| [`models/`](./models) | Which schemas each model's serving calls, and how often. |

They are not slash skills, and they reuse the optimization, GPU, validation, PR and reporting skills in
`harness/skills/`.

A run of the workflow has two parts:

1. **gate**, a plain job on the shepherd's runner, with no model. It reads the members, freezes the
   request of a labeled issue or stops the request of a closed one
   ([requests](./skills/optimize-and-deliver-kernels/references/requests.md)), rewrites the requests'
   progress comments, and asks the ledger whether a run is due
   ([state](./skills/optimize-and-deliver-kernels/references/state.md)). A schedule trigger with nothing
   to wait for ends here.
2. **agent**, the foreman, in gh-aw's sandbox on the same runner, one at a time. It writes to GitHub only
   through the workflow's safe outputs (draft PRs, comments, labels), applied after it returns.

Campaigns outlive runs: each step is a Primus-SaFE workload, submitted through SaFE's API the way AKLR's
GPU CI submits its tests, and the ledger on the runner's disk says where each one stands. The schedule brings the next run.

## Who can ask, and what

- Only the logins in the repository variable `SHEPHERD_ALLOWED_USERS` count (a repository admin edits it). The issue must be written by a member, labeled `shepherd` by a
  member and closed by a member; a manual dispatch must be a member's. Anyone else's label, edit, close
  or comment is ignored.
- The request is the issue's text as it read when the member labeled it. Editing the issue changes
  nothing until a member labels it again (remove the label and add it back), which replaces the request.
- A request selects what is optimized (models, ops, schemas, new or faster kernels), a speedup to reach
  and what to look at first. It cannot change a budget, a cap, the mode, a model or a rule: those are
  `policy.yaml`, changed by pull request.
- Closing the issue stops the request: nothing more is admitted, its campaigns without a PR are stopped
  and cleaned, and its comment becomes the final report. Open PRs stay.

## Enable it

1. Fill the `null`s of `policy.yaml` by pull request, with `mode: observe`.
2. Give the repository what the workflow reads: the `aklr-claude` self-hosted runner (see [The runner](#the-runner)); the
   secrets `SHEPHERD_LLM_API_KEY` (the subscription key of the model gateway at `SHEPHERD_LLM_BASE_URL`), `SHEPHERD_SAFE_API_KEY` (a Primus-SaFE API key
   for `execution.safe.workspace`) and `SHEPHERD_APP_PRIVATE_KEY`, with the variable `SHEPHERD_APP_ID` (the shepherd's GitHub App, installed
   on the repository: it writes issues, pull requests and contents); the variables `SHEPHERD_ALLOWED_USERS`
   (the logins that may ask, a JSON list such as `["alice", "bob"]`), `SHEPHERD_LLM_BASE_URL`, `SHEPHERD_LLM_MODEL` and
   `SHEPHERD_SCHEDULE_ENABLED` (`true` starts the schedule).
3. A member dispatches the workflow once with `init` to create the state directory.
4. Label an issue and read the run: in `observe` it lists candidates and writes a report, and changes
   nothing. Then switch to `mode: run` on probation (one campaign's budget, `max_parallel_campaigns: 1`,
   `max_open_prs: 1`) until a real campaign reaches a draft PR, and raise the caps after.

After editing `shepherd-foreman.md`, run `gh aw compile shepherd-foreman` and commit the lock file with it.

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
volume is `/var/tmp/shepherd`, the shepherd's state: keep it when the container is replaced. The host needs
local disk for Docker and a route to GitHub, SaFE and the model gateway. Stop the container with `docker stop`,
not `docker rm -f`, or GitHub holds the runner's session for a while and the next one waits for it.

## Model call tables

`models/<model>.json` says which Points a model's serving calls and how often: `calls` maps a schema's `name`
to its workloads' axes (`m=1,n=32`, as the schema writes them) and each to the calls made at it per the unit
`per` names: `forward pass` in every table, one decode step or one prefill chunk that reaches the Point, so a
GEMM every one of 61 layers calls counts 61. `source` names the run the counts are from. `policy.target_models` keeps only the schemas a target model calls, and the
`roofline` strategy weighs each workload's time over the roofline by these calls. A `1` is a seed, not a
measurement. A PR that adds a schema or a Point adds it to the table of each model whose serving calls it;
`harness/tests/shepherd/test_model_calls.py` checks that every committed schema is in some table.

To measure a table, serve the model with AKLR on and `AKLR_EXPORT=1` under the load to weigh by, then at the
repository root:

```bash
python -m aklr export --from <calls dir> --to <scratch dir> --language flydsl |
  python harness/automations/shepherd/skills/optimize-and-deliver-kernels/scripts/model_calls.py \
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
(`skills/optimize-and-deliver-kernels/scripts/roofline.py`): the least time one call's matrix math and bytes
take on MI355X, from the schema file alone. It has formulas for the GEMM contracts and `fused_moe`, and
counts bytes alone for the memory-bound ones; a schema of any other contract is skipped by `roofline`.
