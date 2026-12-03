# The agent and the scripts

The agent of `workflows/optimize-and-deliver-kernels.md` decides: what a request's text asks for, what
runs next, the machine a batch runs on, what to do with what came back. A batch is a Primus-SaFE workload
the agent creates, watches, reads and deletes itself with SaFE's own MCP tools (the `safe` command), by
[`RESOURCES.md`](RESOURCES.md). `scripts/shepherd.py` owns the rest: who may ask, freezing the text, the
record of every batch, limits, when a batch is next looked at, the progress comment, status labels, pull
request records, stopping. It never talks to SaFE. They meet twice. The gate job writes its run's inbox on the runner, and a step of the agent's job
(`shepherd.py handover`) writes to `/tmp/gh-aw/agent/shepherd/` what of it is still as the gate saw it: a
request answered, replaced or stopped since, or one another run's agent has, is left out, and with none left
the model is not started. From then until the run ends the request is that run's pass: a gate still records
what it finds and marks it to do, without changing the `rev` the agent answers. The agent answers through the `answer_request` safe output, a job that runs
`shepherd.py dispatch` only when the agent finished and gh-aw's threat detection found nothing. An answer
counts for a request of that run's inbox, at most 20 a run.

| The prompt's section | When | Writes |
|---|---|---|
| Plan | the text is new or replaced | `plan`, `limits` |
| Launch | a batch may be created | a SaFE workload, `batch` |
| Watch | a batch is live and due a look, the request stopped, or a workload is a stray | `batches`; deletes workloads |
| Harvest | a batch ended with its output, or a pull request changed | `outcomes`, pull requests, `plan.items` |
| Close | the request is stopped, or nothing is left | the last `message`, `status: done` |

## What a batch returns

The workload's entry point checks out the workflow's commit and runs `scripts/campaign-runner/entrypoint.sh`, which
installs nothing itself: it puts the folder at `$INPUT` with `specs.json` (from the workload's
`SHEPHERD_SPECS`), takes the model's key from the workload's SaFE secret, and runs `run_campaigns.sh`. That leaves
`$OUTPUT/batch.json` (`{"stage": "campaigns"}` once its setup passed) and `$OUTPUT/<campaign id>/result.json`
with at least `stage` (`started`, `prepare`, `loop`, `finalize`, `validated`) and `changed_files`.

A pod has no way to hand over a file, so `$OUTPUT` rides its log, which is all the agent reads of it:

| Line | |
|---|---|
| `step \| ...` | what `run_campaigns.sh` printed |
| `SHEPHERD_DATA <base64>` | `$OUTPUT` as a tar.gz, in order |
| `SHEPHERD_DONE <exit code> <lines> <sha256>` | the output is whole: that many `SHEPHERD_DATA` lines, with this checksum |
| `SHEPHERD_ERROR <text>` | the pod could not start the batch or return its output |

`campaign_io.py unpack <log> <dir>` rebuilds `$OUTPUT` from a saved log and refuses one whose lines or checksum
do not match. The pod then idles until it is deleted; the files are gone with it.

## Inbox: `/tmp/gh-aw/agent/shepherd/inbox.json`

```json
{
  "main_sha": "<the base branch's commit this pass plans against>",
  "commit": "<the workflow's commit: what a batch's pod checks out>",
  "mode": "run",
  "running_batches": 1,
  "limits": {"campaigns_per_batch": 8, "attempts_per_target": 2, "...": "RESOURCES.md's limits",
             "request": {"loop_hours": {"default": 2, "max": 6}, "max_batches": {"default": 1, "keep_going": 3, "max": 20},
                         "models": ["..."], "backends": ["..."]}},
  "attempts": [{"issue": 438, "schema": "<path>", "points": null, "outcome": "no-gain", "worker": "<sha256>", "pr_state": null}],
  "requests": [{
    "issue": 438, "rev": 7, "why": ["watch"], "status": "running",
    "stopped": false, "text": "<the frozen text>", "limits": {}, "plan": null, "refused": [],
    "batches": [{"name": "<the workload's ID>", "batch": "438-b1", "state": "live", "phase": "Running",
      "overdue": false, "campaigns": [
      {"id": "438-b1-c0", "target": {"schema": "<path>", "points": null}, "stage": null,
       "outcome": null, "proposed": null, "pr": null, "pr_state": null}]}],
    "batches_left": 0, "next_batch": "438-b2", "strays": []
  }]
}
```

`attempts` covers every request, so one can leave alone what another settled. `why` says what made the
request due: `watch` (a live batch's next look has come), `stopping` (stopped with a batch alive), `stray`
(a workload in `strays` still exists), besides a new text, a changed pull request and the like. `phase` is
what the agent last reported of the batch, `overdue` that its time limit and SaFE's wait for a node have
both passed. `next_batch` names the request's next batch: its workload is `shp-<next_batch>`.

## Answer: the `answer_request` tool, once per request

The tool's inputs are strings, so what is structured is JSON in a string. gh-aw filters every input as text
before the script reads it, and the filter breaks JSON: write plain words only, with no URL other than a
github.com one, no `data:`, no template or markup syntax (`${`, `{{`, `{%`, `{#`, `<%`, `<!--`, `&#...;`) and
no full-width quotes. An answer that cannot be read, or whose `plan`, `limits`, `outcomes`, `batch` or `batches`
is not the JSON object or list it should be, counts for nothing: the request stays due, and the next inbox and the
progress comment say why (`refused`).

```json
{
  "issue": "438", "rev": "7",
  "status": "idle",
  "message": "For the owner.",
  "limits": "{\"max_batches\": 3, \"loop_hours\": 4}",
  "plan": "{\"items\": [{\"target\": \"<path or name>\", \"state\": \"planned\", \"note\": \"one line\"}], \"...\": \"the agent's own\"}",
  "outcomes": "[{\"campaign\": \"438-b1-c0\", \"outcome\": \"no-gain\", \"summary\": \"one measured line\"}]",
  "batch": "{\"workload\": \"<the ID SaFE gave>\", \"timeout_minutes\": 360, \"campaigns\": [\"<spec, as Launch writes it>\"]}",
  "batches": "[{\"name\": \"<a live batch>\", \"phase\": \"Running\", \"look_in_minutes\": 120}]"
}
```

- `rev`: as read. A stale one (the text was replaced, or the request stopped, during the pass) is refused
  whole and the request comes back next pass; a workload its `batch` names is kept in `strays`.
- `status`: omit it normally. `idle`: nothing to do until main's schemas change. `needs-owner`: a
  question is in `message`; no batch is taken until a member labels the issue again. `done`: the
  request is finished. `running` and `queued` are the script's.
- `limits`: what the text asked for, clipped to `RESOURCES.md`'s ranges.
- `plan`: kept as written and handed back next pass. `plan.items` also feeds the progress table.
- `outcomes`: only for campaigns whose `outcome` is null. `no-gain` settles one. `delivered` or
  `delivered-below-goal` says a pull request was requested this pass; the script settles it when it
  sees the pull request, whose body must hold the line `shepherd-campaign: <id>`.
- `batch`: the workload the agent created this pass, one per request per pass. The script checks every
  spec field, the time limit and the counts against `RESOURCES.md`, and records the batch with each
  campaign's `id` and card. What it refuses is shown in the progress comment, never changes the limits,
  and comes back in `strays` for the agent to delete.
- `batches`: one entry for each live batch looked at. `{"name", "phase", "look_in_minutes"}` (15 to 240)
  for one that goes on. `{"name", "ended", "stage", "campaigns": [{"id", "stage", "changed_files"}]}` for
  one that is over and deleted, with what its `batch.json` and `result.json` files said; `{"name",
  "ended"}` for a deleted stray. A live batch nobody reports stays due.

## What the scripts decide, not the agent

| Outcome | When |
|---|---|
| `infra-failed` | the batch's setup failed, the node was lost, the loop never started, the batch ended without reporting the campaign, or the agent harvested it and gave no verdict; costs no attempt |
| `prepare-failed` | the campaign's preparation failed; costs no attempt |
| `rejected` | the batch's own checks failed, or the reported `changed_files` leave the workflow's `allowed-files` |
| `delivered`, `delivered-below-goal` | the campaign's pull request exists |

A batch in which no loop started, two batches in a row that delivered nothing, and three passes whose agent
was handed the request and left it unanswered each set `needs-owner` without asking the agent.
