# The agent and the scripts

The agent of `workflows/optimize-and-deliver-kernels.md` decides: what a request's text asks for, what
runs next, what to do with what came back. `scripts/shepherd.py` owns the rest: who may ask, freezing the
text, batches' lives, limits, the progress comment, status labels, pull request records, stopping. They
meet twice. The gate job writes its run's inbox on the runner, and a step of the agent's job copies it to
`/tmp/gh-aw/agent/shepherd/`. The agent answers through the `answer_request` safe output, a job that runs
`shepherd.py dispatch` only when the agent finished and gh-aw's threat detection found nothing. An answer
counts for a request of that run's inbox, at most 20 a run.

| The prompt's section | When | Writes |
|---|---|---|
| Plan | the text is new or replaced | `plan`, `limits` |
| Launch | a batch may be submitted | `batch` |
| Harvest | campaigns returned, or a pull request changed | `outcomes`, pull requests, `plan.items` |
| Close | the request is stopped, or nothing is left | the last `message`, `status: done` |

A batch runs `scripts/gpu-batch/batch.sh` in its pod. The files beside it ride along at `$INPUT`, with
`specs.json`. It leaves `$OUTPUT/batch.json` (`{"stage": "campaigns"}` once its setup passed) and
`$OUTPUT/<campaign id>/result.json` with at least `stage` (`started`, `prepare`, `loop`, `finalize`,
`validated`) and `changed_files`.

## Inbox: `/tmp/gh-aw/agent/shepherd/inbox.json`

```json
{
  "main_sha": "<the base branch's commit this pass plans against>",
  "mode": "run",
  "limits": {"campaigns_per_batch": 8, "attempts_per_target": 2, "...": "policy.yaml's limits",
             "request": {"loop_hours": {"default": 2, "max": 6}, "max_batches": {"default": 1, "keep_going": 3, "max": 20},
                         "models": ["..."], "backends": ["..."]}},
  "attempts": [{"issue": 438, "schema": "<path>", "points": null, "outcome": "no-gain", "worker": "<sha256>", "pr_state": null}],
  "requests": [{
    "issue": 438, "rev": 7, "why": ["results"], "status": "queued",
    "stopped": false, "text": "<the frozen text>", "limits": {}, "plan": null, "refused": [],
    "batches": [{"name": "shp-438-b1", "state": "ended", "campaigns": [
      {"id": "438-b1-c0", "target": {"schema": "<path>", "points": null}, "stage": "validated",
       "outcome": null, "proposed": null, "result": "438/shp-438-b1/438-b1-c0/result.json", "pr": null, "pr_state": null}]}],
    "batches_left": 0
  }]
}
```

`attempts` covers every request, so one can leave alone what another settled. `result` is
relative to the inbox's folder; the campaign's other files are beside it.

## Answer: the `answer_request` tool, once per request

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

- `rev`: as read. A stale one is refused whole and the request comes back next pass.
- `status`: omit it normally. `idle`: nothing to do until main's schemas change. `needs-owner`: a
  question is in `message`; nothing is submitted until a member labels the issue again. `done`: the
  request is finished. `running` and `queued` are the script's.
- `limits`: what the text asked for, clipped to the policy's ranges.
- `plan`: kept as written and handed back next pass. `plan.items` also feeds the progress table.
- `outcomes`: only for campaigns whose `outcome` is null. `no-gain` settles one. `delivered` or
  `delivered-below-goal` says a pull request was requested this pass; the script settles it when it
  sees the pull request, whose body must hold the line `shepherd-campaign: <id>`.
- `batch`: one per request per pass. The script assigns each campaign its `id` and card, checks every
  spec field against the policy, and submits the worker. What it refuses is shown in the
  progress comment and never changes the limits.

## What the scripts decide, not the agent

| Outcome | When |
|---|---|
| `infra-failed` | the batch's setup failed, the node was lost, the loop never started; costs no attempt |
| `prepare-failed` | the campaign's preparation failed; costs no attempt |
| `rejected` | the batch's own checks failed, or the change leaves the workflow's `allowed-files` |
| `delivered`, `delivered-below-goal` | the campaign's pull request exists |

A batch in which no loop started, two batches in a row that delivered nothing, and three unanswered
passes each set `needs-owner` without asking the agent.
