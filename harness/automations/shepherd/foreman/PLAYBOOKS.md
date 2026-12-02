# Playbooks

A playbook handles one kind of request. The foreman owns what every kind shares: who may ask, freezing
the text, batches' lives, limits, the progress comment, status labels, pull request records, stopping.
A playbook answers three questions: what does this text ask for, what runs next, what to do with what
came back.

## Adding one

1. A folder `playbooks/<name>/` with a `SKILL.md` that has the four sections below, by these names.
2. An entry in [playbooks.yaml](playbooks.yaml): `skill`, `use_when`, `pr_paths`, and `worker` when it
   has GPU work.
3. A worker, when it has GPU work: a shell script that runs in the batch's pod. The files beside it ride
   along at `$INPUT`, with `specs.json`. It leaves `$OUTPUT/batch.json` (`{"stage": "campaigns"}` once
   its setup passed) and `$OUTPUT/<campaign id>/result.json` with at least `stage` (`started`,
   `prepare`, `loop`, `finalize`, `validated`) and `changed_files`.

`harness/tests/shepherd/test_playbooks.py` checks every entry.

## The four sections

| Section | When | Writes |
|---|---|---|
| Plan | the text is new or replaced | `plan`, `limits` |
| Launch | a batch may be submitted | `batches` |
| Harvest | campaigns returned, or a pull request changed | `outcomes`, pull requests, `plan.items` |
| Close | the request is stopped, or nothing is left | the last `message`, `status: done` |

## Inbox: `/var/tmp/shepherd/work/inbox.json`

```json
{
  "main_sha": "<the base branch's commit this pass plans against>",
  "mode": "run",
  "limits": {"campaigns_per_batch": 8, "attempts_per_target": 2, "...": "policy.yaml's limits",
             "request": {"loop_hours": {"default": 2, "max": 6}, "max_batches": {"default": 1, "keep_going": 3, "max": 20},
                         "models": ["..."], "backends": ["..."]}},
  "playbooks": {"<name>": "<use_when>"},
  "attempts": [{"issue": 438, "schema": "<path>", "points": null, "outcome": "no-gain", "worker": "<sha256>", "pr_state": null}],
  "requests": [{
    "issue": 438, "rev": 7, "playbook": "<name or null>", "why": ["results"], "status": "queued",
    "stopped": false, "text": "<the frozen text>", "limits": {}, "plan": null,
    "batches": [{"name": "shp-438-b1", "state": "ended", "campaigns": [
      {"id": "438-b1-c0", "target": {"schema": "<path>", "points": null}, "stage": "validated",
       "outcome": null, "proposed": null, "result": "438/shp-438-b1/438-b1-c0/result.json", "pr": null, "pr_state": null}]}],
    "batches_left": 0
  }]
}
```

`attempts` covers every request, so a playbook can leave alone what another one settled. `result` is
relative to `/var/tmp/shepherd/work`; the campaign's other files are beside it.

## Outbox: `/var/tmp/shepherd/work/outbox/<issue>.json`

```json
{
  "issue": 438, "rev": 7, "playbook": "<name>",
  "status": "idle",
  "message": "For the owner.",
  "limits": {"max_batches": 3, "loop_hours": 4},
  "plan": {"items": [{"target": "<path or name>", "state": "planned", "note": "one line"}], "...": "the playbook's own"},
  "outcomes": [{"campaign": "438-b1-c0", "outcome": "no-gain", "summary": "one measured line"}],
  "batches": [{"campaigns": ["<spec, the playbook's>"]}]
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
- `batches`: at most one per pass. The script assigns each campaign its `id` and card, checks every
  spec field against the policy, and submits the registered worker. What it refuses is shown in the
  progress comment and never changes the limits.

## What the scripts decide, not the playbook

| Outcome | When |
|---|---|
| `infra-failed` | the batch's setup failed, the node was lost, the loop never started; costs no attempt |
| `prepare-failed` | the campaign's preparation failed; costs no attempt |
| `rejected` | the batch's own checks failed, or the change leaves `pr_paths` |
| `delivered`, `delivered-below-goal` | the campaign's pull request exists |

A batch in which no loop started, two batches in a row that delivered nothing, and three unanswered
passes each set `needs-owner` without asking the playbook.
