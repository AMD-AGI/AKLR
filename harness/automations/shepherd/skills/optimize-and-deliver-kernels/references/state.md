# Persistent state

Run the helper on the same host with the same `--root` every time. It expands `$VAR` and `~`, needs
Python 3.10+ with PyYAML on Linux, and refuses a root that another user owns or could swap.

```bash
STATE="python3 -I harness/automations/shepherd/skills/optimize-and-deliver-kernels/scripts/state.py --root <execution.state_dir>"
$STATE init                                                         # once per host, by its owner
$STATE due --config harness/automations/shepherd/policy.yaml [--now] [--observation "$SEEN"]   # the workflow's gate; --root defaults to execution.state_dir
$STATE show
$STATE save --config harness/automations/shepherd/policy.yaml --revision "$REVISION" --patch "$PATCH"
```

The workflow's gate runs `due` before it starts an agent:

1. Unless `--now` is given (an issue event or a manual dispatch gives it), it prints
   `{"waiting_until": ...}` while the ledger's `wake_at` is ahead, at most two hours ahead, and the
   policy file is unchanged since the last run that was due. The limit is 24 hours when `--observation`
   equals the ledger's `idle_observation` (see [idle runs](#idle-runs)). No agent starts.
2. Otherwise it prints `{"due": true, "revision": ...}`, records the observation the run begins with in
   `run.json`, and drops the ledger's `wake_at` and `idle_observation`: they are the last run's, and a
   run that is cut off before its own last save must not leave the next trigger waiting.

Nothing owns the ledger between saves. The workflow starts one agent at a time (the agent job's
concurrency group), and a run GitHub cancels or times out is killed with its job. Should two ever write,
the revision decides: a save names the revision it read and is refused when the ledger has moved on, so
under the save-intent-first rule the later reader starts no side effect from a stale plan.

`save` accepts a write only at the ledger's current revision. Write a
**patch** to a temporary file and pass it with the current revision; it prints the next revision. The
patch is a JSON merge patch of the state object: only the keys it names change, a mapping merges key by
key, `null` removes a key, and a list is replaced whole. `campaigns` and `pools` are addressed by id, and
one patch may change several entries, which are then saved together:

```json
{"campaigns": {"<id>": {"phase": "optimizing", "operations": {"loop": {"intent_at": "...", "deadline": "..."}}}},
 "pools": {"<id>": {"end": "2026-11-12T08:30:00+00:00"}},
 "wake_at": "2026-11-11T08:30:00+00:00"}
```

The top-level `wake_at` and `idle_observation` are the exception: every save removes them unless its
patch sets them, so a run that sets no `wake_at` leaves none behind.

It refuses every save unless `mode` is `run` or `drain`, a stale revision, and a patch whose result:

- removes a campaign or pool, has an `id` that is not letters, digits, `_` or `-`, lacks
  `bounds.model_usd` (campaign) or `bounds.node_hours` (pool), or changes `bounds` once saved: the
  committed budget is derived from them;
- removes an operation, or adds one that already has a `result`: the intent is saved first, in an
  earlier save than its result;
- sets or changes an entry's `archive`: the helper alone writes it;
- sets `idle_observation` while a campaign has not ended or a pool is not settled, or to anything but
  the observation this run began with (`run.observation`);
- saves a new campaign in any phase but `admitted`, moves a phase backward, leaves `ended`, or takes a
  campaign off its GPU (to `ready_to_deliver`, `pr_open` or `ended`) from a phase other than `cleaning`,
  except `admitted` straight to `ended`;
- has a campaign in `admitted`…`cleaning` with `settled_model_usd`, or one past them without it; settles
  one between 0 and its bound, or changes a settled amount;
- settles a pool in the save that creates it, while a campaign holds one of its GPUs, at a negative or
  non-numeric amount, or a second time;
- has a campaign in `admitted`…`cleaning` without `pool` and `gpu`, or two on the same GPU: the
  campaigns alone record who holds a GPU, a pool keeps no copy;
- places a campaign on a pool that has no `end` yet (not started), is settled, or ends at or before the
  campaign's `bounds.deadline`;
- adds a campaign in `mode: drain`, or above `campaign.max_model_usd`, or a holder of a GPU beyond
  `policy.max_parallel_campaigns`;
- adds a campaign or pool that takes the committed model USD or node hours above
  `budget.total_model_usd` or `budget.total_node_hours`.

The caps hold only against a save that adds a campaign, a pool or a holder of a GPU, so lowering one
blocks new admissions and never the saves that clean up, settle or end what was already admitted. A cap
left `null` blocks them the same way, and the refusal names it. A pool
settles at what it used, even above its bound.

Never edit `state.json`, `run.json` or an archive by hand.

## Archive

The save that ends a campaign or settles a pool writes the whole entry to `runs/<id>/campaign.json` or
`runs/<id>/pool.json` and keeps in the ledger only its `archive` path and what deduplication, cooldown and
the budget read: `id`, `bounds`, the settled use, and for a campaign `phase`, `outcome`, `schema_path`,
`input_sha256`, `regime`, `contract`, `backend`, `branch`, `delivered_input`, `cooldown_until`,
`observed_model_usd`. So put
everything worth keeping in the entry before or in that save. Read the archive when a finished entry's
history is needed; a later patch may still add a key to what the ledger kept, such as a lifted cooldown.

## Idle runs

A run that found nothing to do, with every campaign ended and every pool settled, waits only on the
base branch's head, the open PRs' heads, this checkout's commit, `readiness.md` and the issue requests.
`scripts/observation.py --config harness/automations/shepherd/policy.yaml` prints their fingerprint, taken before
the run begins. Such a run saves the fingerprint the gate gave `due` (never one taken later, which would
cover a change the run did not look at) as the top-level `idle_observation`, with a `wake_at` at the
next time-based change (a cooldown's end), at most 24 hours ahead; `due --observation` with the same
fingerprint then skips until that `wake_at`.

## Ledger contents

`init` creates `campaigns: []` and `last_main_sha: null`, and any missing parent directories (mode 700).
The envelope records the layout's `schema`. `due` migrates an older ledger before the run starts,
keeping the files it replaces in `schema-<old>/`, and refuses to start if the result would break a rule
above; a ledger written by a newer helper is refused. This happens in every mode, `observe` included.
Update the helper while no run is running: `save` is refused on a ledger not yet migrated. If `due`
refuses to migrate, change nothing by hand:
check out the earlier helper, let its runs finish and settle what the message names, then update.
The caps and the authorization stay in the policy. The committed budget is not stored: model USD
is the sum over campaigns, node hours the sum over `pools`, each its settled use, or its admitted bounds
until settled. Changing the
authorization or a cap erases no commitment. Each run may set the top-level `wake_at` that `due` reads; `save` keeps one beyond `due`'s limit
(two hours, 24 with an `idle_observation`) as that limit.

Each campaign records:

- Identity: `id` (unique, required), repository, schema path, SHA-256 of the input, strategy (and a roofline
  candidate's `gap_us`), regime (M range and workloads, or none),
  base SHA, the `contract_key` its candidate was listed with, config snapshot, creation time.
- Bounds: `bounds`, fixed at admission (`model`, `model_usd`, absolute `deadline`); the automatic resume
  count; and once cleanup is confirmed `settled_model_usd` with the observations it came from, outside
  `bounds`.
- Work: `phase`, `pool` id and `gpu` index, local/remote run and checkout paths, task handles.
- Operations: `operations`, a mapping from each operation's ID to its kind, intent time, unique external
  name, deadline, `result` (or `unknown`) and last observation. A pool records its allocation and release
  the same way.
- Evidence: candidate digest, intended head, validation base, validator/environment versions, report paths,
  per-Point verdicts, and the last freshness check (main SHA, relevant paths).
- Cleanup: stop intent, the `release` output, each node's `cleaned.<node>` marker, the `ls` observation,
  and whether it is confirmed or unconfirmed-but-bounded, with the time.
- Request: `issue`, the number of the issue whose [request](requests.md) admitted it; `pr_url` and a
  one-line `summary` of the result, which that issue's report shows.
- Delivery: branch, campaign marker, PR number/URL, head/base, CI/review state, merge commit, comment hashes.
- Next action, `outcome` once `ended` (delivered, merged, closed, failed, no gain, blocked, stopped), failure or blocked reason, delivered input identity, cooldown-until time.

Each pool (`pools`, created on first use) records its `id` (unique), `bounds` fixed before allocating
(`node_hours` as nodes times the time limit), the allocation intent and exact handle(s),
`CANCEL_FAILED` handles, scheduler start and, once started, its `end` (ISO 8601 with a UTC offset; a
campaign is placed only on a pool that has one), the release observations, and once released
`settled_node_hours`. Which campaign holds which GPU is read from the campaigns' `pool` and `gpu`. `save` rejects dropping a pool or changing its `bounds`, as for campaigns.

## Phases

A campaign moves through
`admitted → preparing → optimizing → finalizing → validating → cleaning → ready_to_deliver → pr_open`
only on a confirmed result, never on a log line alone; skipping ahead is allowed up to `cleaning`, going
back is not. It holds its GPU through `cleaning` and leaves it only from there, once cleanup is
confirmed: to `ready_to_deliver`, or to `ended` (with its `outcome` and time). It may also end from
`admitted` before any container, and from `ready_to_deliver` or `pr_open`. The deadline is absolute
across resumes; `max_auto_resumes` caps automatic resumes.

## Settling

Settle once, from facts the worker cannot write: a campaign in the save that confirms its cleanup and
moves it from `cleaning` to `ready_to_deliver` or `ended` (or ends it from `admitted`), a pool in the
save that confirms its release:

- a campaign's model USD (`settled_model_usd`): 0 if no model-calling step (loop, finalize, distill) ever
  had a saved intent, else the admitted bound. Usage the worker reports is never used to lower it.
- a pool's node hours (`settled_node_hours`): for each allocation, from its scheduler start time (the
  allocation intent's time when the start was never observed) to the first observation of it gone, times
  its node count.

A campaign or pool not yet settled keeps its admitted bounds.

When this host can read the provider's own billing for the campaign's key or gateway, also save it as
`observed_model_usd` with its source and time. It is what the report shows as spent; it never lowers
the commitment, and the worker's own usage report is never its source.

## Blocked contracts

A starting-kernel failure adds an entry to the top-level `blocked_contracts` list (a list is replaced
whole, so send every entry): `contract`, `op`, `at`, `campaigns`, `cause`, and `lifts_when_changed`, the
campaign's `contract_key`. The key holds `op_dir_tree_without_impls` (the op directory on main, whose
measurement updates under `impls/` are expected), `forge_task_tree` (this checkout's
`harness/scripts/forge_task`) and `runtime_revision`. `candidate.py list` skips every candidate of that
`op` while its current key equals a recorded one, so the block lifts when any of the three changes and
never by time.

Store each campaign's snapshots and reports under `runs/<campaign_id>/`, under any name but
`campaign.json`, which is the helper's archive. Beyond the rules above the helper
checks none of this; `optimize-and-deliver-kernels` and the owner keep it correct.

## Crash and recovery

A crashed or cut-off run needs no operator: the next trigger starts a run, which reconciles the intents
it saved first. Keep the workflow's time limit above the longest step a run waits on in one go, so a run
is not cut off mid-step by design.

A run that hangs is ended by the workflow's time limit. Never add a force-unlock or a second ledger.

Back up `state.json`, `run.json`, `requests/`, `runs/` and the evidence while paused, to another machine as well. Recovery
covers one host, not multi-host availability.
