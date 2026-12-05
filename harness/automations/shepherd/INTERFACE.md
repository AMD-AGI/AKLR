# The agents and the scripts

Two workflows' agents decide, and `scripts/shepherd.py` owns the rest.

- The **foreman** (`workflows/foreman.md`) decides which workflow a request needs now, and starts it:
  a playbook, or the doctor. It does none of their work. A request no workflow does is an ordinary task,
  which the foreman does itself and answers.
- A **playbook's agent** (`workflows/optimize-and-deliver-kernels.md`) decides what a request's text asks
  for, what its last batch returned is worth, and what runs next.
- **`shepherd.py`** owns who may ask, freezing the text, the record of every batch, the limits, the batch's
  machine, the progress comment, the status label, pull request records and stopping. A batch is a
  job on a spur cluster, and spur is the script's alone: the playbook's `batch` job submits the job from
  the specs the agent asked for ([`RESOURCES.md`](RESOURCES.md)), waits for it, keeps what it returned and
  deletes it.

## How a request moves

| What happens | Who | The request's `why` gets |
|---|---|---|
| a member labels the issue `shepherd` | the foreman's gate | `new`; `replaced` when the text changed; `resumed` when it waited for its owner or was idle |
| a batch's worker ended and a loop ran | the playbook's `batch` job | `harvest` |
| a script stopped the request for its owner | whichever job found the cause | `stopped`, with `alert` saying why |
| the issue was closed and no batch of it is left | a gate | `stopping` |

The foreman's gate runs on every event of a `shepherd` issue and when a playbook's run ends: the run's last step
dispatches the foreman, with no issue, as the shepherd's App. Nothing runs on a timer, and nothing by a
`workflow_run`, which gh-aw does not start in a fork. When a request's `why` is not empty its agent starts and is handed the request: `stopped` goes to
the doctor, once, and anything else to the request's playbook, or to the foreman itself when no workflow
does what the text asks. The playbook's run has its own gate, which
looks at that one request; its agent answers; its `batch` job runs the batch the answer asked for, for
hours; and when the run ends the foreman's gate runs again. A request whose answer left it nothing to wait
for (no batch, and no status that says who acts next) is stopped for its owner.

Both gates write their run's inbox on the runner, and a step of the agent's job (`shepherd.py handover`)
writes to `/tmp/gh-aw/agent/shepherd/` the requests of it as they are then. A request another run's agent
has is left out, and with none left the model is not started. From then until the run ends the request is
that run's pass: a gate still records what it finds and marks it to do, without changing the `rev` the
agent answers. An answer counts only for a request that run's agent was handed. A foreman's run that ends
lets go of every request it was handed: the workflow it started takes the request, and one it neither
started a workflow for nor answered is handed to the next event's foreman.

| The playbook's section | When | Writes |
|---|---|---|
| Plan | the text is new or replaced | `plan`, `limits` |
| Launch | a batch may run | `batch`: the specs |
| Harvest | a batch returned | `outcomes`, pull requests, `plan.items` |
| Close | the request is stopped, or nothing is left | the last `message`, `status: done` |

## What a batch returns

The job's entry point checks out the workflow's commit and runs `scripts/campaign-runner/entrypoint.sh`, which
installs nothing itself: it puts the folder at `$INPUT` with `specs.json` (from the job's
`SHEPHERD_SPECS`), takes the model's key from the secret the cluster mounts, and runs `run_campaigns.sh`. That leaves
`$OUTPUT/batch.json` (`{"stage": "campaigns"}` once its setup passed) and `$OUTPUT/<campaign id>/result.json`
with at least `stage` (`started`, `prepare`, `loop`, `finalize`, `validated`) and `changed_files`.

A container has no way to hand over a file, so `$OUTPUT` rides its job's log, which is all the `batch` job reads of it:

| Line | |
|---|---|
| `step \| ...` | what `run_campaigns.sh` printed |
| `SHEPHERD_DATA <base64>` | `$OUTPUT` as a tar.gz, in order |
| `SHEPHERD_DONE <exit code> <lines> <sha256>` | the output is whole: that many `SHEPHERD_DATA` lines, with this checksum |
| `SHEPHERD_ERROR <text>` | the container could not start the batch or return its output |

The job rebuilds `$OUTPUT` from the log (`campaign_io.py unpack`, which refuses one whose lines or checksum
do not match) into `<execution.work_dir>/batches/<batch>/` on the runner, kept three days, and deletes the
spur job. The next run's `handover` copies that folder beside the agent's inbox.

## Inbox: `/tmp/gh-aw/agent/shepherd/inbox.json`

```json
{
  "main_sha": "<the base branch's commit this pass plans against>",
  "commit": "<the workflow's commit: what a batch's container checks out>",
  "mode": "run",
  "running_batches": 1,
  "limits": {"campaigns_per_batch": 8, "attempts_per_target": 2, "...": "RESOURCES.md's limits",
             "request": {"loop_hours": {"default": 2, "max": 6}, "max_batches": {"default": 1, "keep_going": 3, "max": 20},
                         "models": ["..."], "backends": ["..."]}},
  "attempts": [{"issue": 438, "schema": "<path>", "points": null, "outcome": "no-gain", "worker": "<sha256>", "pr_state": null}],
  "requests": [{
    "issue": 438, "rev": 7, "why": ["harvest"], "status": "queued", "alert": null,
    "playbook": "optimize-and-deliver-kernels",
    "stopped": false, "text": "<the frozen text>", "limits": {}, "plan": null, "refused": [],
    "batches": [{"name": "shp-438-b1-47359014611-1", "batch": "438-b1", "state": "returned", "phase": "Running",
      "ended": "the worker ended", "stage": "campaigns", "files": "438-b1", "campaigns": [
      {"id": "438-b1-c0", "target": {"schema": "<path>", "points": null}, "stage": "validated",
       "outcome": null, "proposed": null, "pr": null, "pr_state": null}]}],
    "batches_left": 0, "next_batch": "438-b2"
  }]
}
```

The foreman's inbox lists every request that needs work; a playbook's, its run's one request.
`attempts` covers every request, so one can leave alone what another settled. `playbook` is the workflow
whose agent last had the request, null before the first and for a request the foreman does itself. A
batch's `state` is `live` while its job waits
for it, `returned` once it is over and until an agent was handed it, `ended` after. `ended` says how it
ended, `phase` is what spur last said of it, and `files` names the folder beside the inbox that holds what
it returned, null when it returned nothing. `next_batch` names the batch a `batch` in the answer becomes.

## The foreman's answer

One tool for each workflow it may start, named after the workflow (`optimize_and_deliver_kernels`,
`diagnose_stops`), which the foreman's agent gives the request's `issue` and nothing else (the doctor's other input, `run`, is
for the last step of a run that failed). gh-aw dispatches the workflow as the
shepherd's App. A workflow the foreman may start is listed in its `safe-outputs.dispatch-workflow`, takes
the input `issue`, and lets the App start it (`on.bots`).

For an ordinary task, the foreman answers with its own `answer_request`, once for each request it did
itself: `issue`, `rev`, `message` and `status` (`done`, `needs-owner` or `idle`), as below and nothing
else. What it changed is a draft pull request it asks for with `create_pull_request`, against `main`, with
the line `Refs #<issue>`. The script refuses the foreman's answer for a request that has a `playbook`: what
that request's batches returned is its playbook's agent's to judge.

## A playbook's answer: the `answer_request` tool, once

The tool's inputs are strings, so what is structured is JSON in a string. gh-aw filters every input as text
before the script reads it, and the filter breaks JSON: write plain words only, with no URL other than a
github.com one, no `data:`, no template or markup syntax (`${`, `{{`, `{%`, `{#`, `<%`, `<!--`, `&#...;`) and
no full-width quotes. An answer that cannot be read, or whose `plan`, `limits`, `outcomes` or `batch` is not
the JSON object or list it should be, counts for nothing: the request stays due, and the next inbox and the
progress comment say why (`refused`).

```json
{
  "issue": "438", "rev": "7",
  "status": "idle",
  "message": "For the owner.",
  "limits": "{\"max_batches\": 3, \"loop_hours\": 4}",
  "plan": "{\"items\": [{\"target\": \"<path or name>\", \"state\": \"planned\", \"note\": \"one line\"}], \"...\": \"the agent's own\"}",
  "outcomes": "[{\"campaign\": \"438-b1-c0\", \"outcome\": \"no-gain\", \"summary\": \"one measured line\"}]",
  "batch": "{\"campaigns\": [\"<spec, as Launch writes it>\"]}"
}
```

- `rev`: as read. A stale one is refused whole and the request stays due.
- `status`: omit it when the answer asks for a batch. `idle`: nothing is left to do until the owner labels
  the issue again. `needs-owner`: a question is in `message`; no batch is taken until a member labels the
  issue again. `done`: the request is finished. `running` and `queued` are the script's.
- `limits`: what the text asked for, clipped to `RESOURCES.md`'s ranges.
- `plan`: kept as written and handed back next pass. `plan.items` also feeds the progress table.
- `outcomes`: only for campaigns whose `outcome` is null. `no-gain` settles one. `delivered` or
  `delivered-below-goal` says a pull request was requested this pass; the script settles it when it
  sees the pull request, whose body must hold the line `shepherd-campaign: <id>`.
- `batch`: the specs of the batch to run next, and nothing else: `{"campaigns": [...]}`. The script checks
  every spec field and the counts against `RESOURCES.md`, names the batch and its campaigns, and sets its
  time limit; the run's `batch` job then submits its job. What the script refuses is shown in the
  progress comment and never changes the limits.

## What the scripts decide, not the agent

| Outcome | When |
|---|---|
| `infra-failed` | the batch's setup failed, the node was lost, the loop never started, the batch ended without reporting the campaign, or the agent harvested it and gave no verdict; costs no attempt |
| `prepare-failed` | the campaign's preparation failed; costs no attempt |
| `rejected` | the batch's own checks failed, or the reported `changed_files` leave the workflow's `allowed-files` |
| `delivered`, `delivered-below-goal` | the campaign's pull request exists |

A script stops a request for its owner (`needs-owner`, with a warning in the progress comment, and the
doctor started for it) when a batch started no loop, when two batches in a row delivered nothing, when the
batch an answer asked for was refused or its job never ran, when an answer left the request nothing to wait
for, and when three runs' agents were handed the request and left it unanswered. The owner labels the issue
`shepherd` again to go on.
