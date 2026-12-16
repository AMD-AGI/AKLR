# Optimize and deliver kernels

The labeled request is the campaign. Each target has one branch, `shepherd/<issue>-<slug>`, and at most
one draft PR, opened when the campaign ends. An experiment runs KernelForge on one target for a bounded
time, and one `run_on_safe` packs one into a pod (its wire format, titles and artifacts call an experiment
a `campaign`).
KernelForge alone chooses optimization directions and ends its loop. You judge each validated result
against the request's goal.

## Request state

GitHub holds the record: the issue's status comment, `run-on-safe` runs titled
`campaign #<issue> <slug> x<count>` with their artifacts, and PRs with
`shepherd-target: <issue>-<slug>`. `/tmp/gh-aw/cache-memory/<issue>.md` holds disposable notes:

- `## Plan`: per target its slug, schema, `mode`, Points, pinned comparator, branch, PR, values with one
  line of why, latest checkpoint, and best verified run, attempt and index.
- `## Experiments`: per dispatch its slug, targets, workspace, pod sizes, run id, `attempt`,
  `workload_name`, workload id and workspace once matched, then the outcome and decision.
- `## Log`: dated wakes, ambiguities, stops and answers from `diagnose-stops`.

When the notes are missing, stale or disagree with GitHub, rebuild them from the status comment, runs,
PRs and returned files. GitHub wins.

## Passes

- **Routing** (label `shepherd` or manual `item_number`): resolve targets, write the status comment and
  `## Plan`, then `replace_label` to `shepherd:running` depending on the comment's `output_id`. Dispatch
  no GPU work. A plan-only request gets its plan as the comment and `shepherd:idle`. A relabeled issue
  that already has runs open waits for its next wake or recovery.
- **Continuation** (that label event, manual `running_issue`, a completion wake, or daily recovery):
  `progress.json` and `index.json` in `/tmp/gh-aw/agent/shepherd-campaigns/` come from the status
  comment and current attempts. Reconcile each current attempt once, including failures and
  cancellations, and log the wake's run ID and attempt. A stale or duplicate wake repeats nothing.
  Harvest, check PRs, decide, and dispatch at most one pod. On a closed issue, record results and
  dispatch or deliver nothing.

| `progress.json` status | Action |
|---|---|
| `active` | Judge the goal and launch only as Launch allows. |
| `deadline` or `budget` | Harvest, then deliver each target's best verified result and close once no run is open. |
| `incomplete` | Reconcile visible runs, keep recorded gains and log missing evidence. Launch nothing. Escalate if it repeats. |
| `unconfigured` | Repair the Track table from GitHub, preserving any recorded goal and budget. For a legacy request see Goal and budget. Launch nothing until a later pass measures it. |

`progress.json` also gives `goal_line`, `budget_line`, `deadline`, `remaining`, `remaining_gpu_minutes`,
`campaigns_per_gpu`, the `loop_hours` cap, `targets` with each `slug`, `schema` and `status`, and
`measurements` for every validated run and attempt. Judge a target met only from one measurement's direct
speedups against the target's pinned comparator. A missing measurement never proves success, and
measurements from different experiments or comparators never combine.

**A request you cannot go on with** (unresolvable target, unfit limit, repeated failure, non-kernel
request) goes to `diagnose-stops`, never to the owner. Log a dated `Stopping:` line and stop
dispatching, but keep harvesting under `shepherd:running` while any run is open. Then write the final
status with no row `planned`, `queued`, `running` or `reworking`, its cause after the table, and
`replace_label` to `shepherd:needs-diagnose`.

## Goal and budget

In the routing pass, pin the owner's goal in the status comment as one plain-language `Goal:` line. It may
give different targets different goals, such as
`Goal: target:gemm Reach at least 1.2x over aiter on every requested Point, target:moe Maximize direct speedup over its original incumbent`.

- **Reach** stops a target when one verified result meets its goal. "Make it 20% faster" means
  `Goal: Reach at least 1.2x over aiter on every requested Point`. "20% faster on average" means their
  geometric mean. "Reach 85% of roofline" sets `roofline_target` to `0.85`.
- **Maximize** keeps improving until KernelForge exhausts its directions, the budget ends or the deadline
  passes. "As fast as possible", "as close to roofline as it gets" and "keep going" mean
  `Goal: Maximize direct speedup over aiter on every requested Point`.
- Without a goal, use Maximize. A fresh `reoptimize` target compares with its original incumbent. A
  `new` target compares with aiter. AKLR admission stays a separate check.
- "At most 10 rounds" sets `max_rounds` to `10`. A model throughput or latency goal stays a separate,
  unverified objective until a matched end-to-end benchmark measures it.

Write the budget as this one visible line, with UTC times in whole seconds:

```text
Budget: 2026-12-16T00:00:00Z to 2027-01-15T00:00:00Z, 512 experiments, 1 per pod, 4 h each, 12 GPU-hours
```

The start is the routing time. Unless the request says otherwise, the cutoff is 30 days after the
original start and GPU-hours are 12. GPU-hours may be decimal, such as `7.5 GPU-hours`. Experiments stay a
safety cap of at most 512. "At most N experiments" sets that cap, "N rounds" limits KernelForge
across resumes. Default to one target per pod and 4 h each. Keep explicit pod lifetimes, round caps,
roofline fractions and target-specific conditions on the Goal line. A monetary limit requires a
known billing rate. If it cannot be enforced, route it for clarification before dispatch.
Copy the `Goal:` line and `budget_line` exactly
into every rewrite.
Only an edited request relabeled `shepherd` starts a new campaign. Never reset the start on recovery or
retry.

**Legacy status.** When the status lacks the line, migrate once. Take the original start, goal and
limits from the bot's comments, logged dispatches and, for old requests, the existing issue file
on the legacy branch if available. Keep prior PRs and evidence. When the original limits cannot
be established, go to `diagnose-stops`. Never substitute a fresh default budget.

## Targets

Targets are schemas on `main` (`git ls-files 'aklr/**/impls/**/*.json'`). `mode` is `new` for empty
`kernel.sources`, else `reoptimize`, and never changes.

**Scored Points** determine the optimization score and the reported speedup. Derive them from the
performance objective in `Goal:`. For "maximize M=8 and 16, keep M=32 correct and avoid regressions",
send `"points": [{"m":8},{"m":16}]`. Stress and validation already cover **all** Points. Keep
correctness-only and regression-only Points out of the score. Use exact `workloads[].axes` JSON
(`16`, never `16.0`), or null to score all. Before the first dispatch, correct any plan, Track row or
cached list that includes guard-only Points. Keep the scored set fixed across resumes.

An op, backend or "the kernel-less ones" covers its schemas, a
model only those you can name with a reason, and nothing is guessed. Split small-M and large-M into
separate targets. Exclude kernel-less non-GEMM schemas `forge_task` cannot seed. Slugs are short,
unique and stable: lowercase letters, digits and hyphens, the schema name plus a regime when one schema
is two targets.

Statuses `planned`, `queued`, `running` and `reworking` may get more experiments. `passed`, `stopped`
and `skipped` are retired.

Pin each target's comparator in routing: the requested opponent, the original incumbent for a fresh
`reoptimize` target, or aiter at `stack.json`'s commit for a `new` target. Use that same comparator for
every result of the target.

## Evidence

Read returned files and never execute them. `index.json` lists runs since the start with their current
attempt's pod and `returned` files. When `complete` is false, a run may exist that it lacks. Each
`<run id>/` (`<run id>/<n>/` per experiment in a shared pod) holds `result.json`, `log_tail.txt` and
`changes.patch`.

- **Match** an unmatched `## Experiments` line only to the single unclaimed run titled
  `campaign #<issue> <slug> x<count>`, otherwise log the ambiguity. Its pod comes from the index or that
  attempt's `Track` link, never from a prefix, time or SaFE listing. A new `attempt` drops the old pod link.
- **Unmatched.** Redispatch only if the pass's `safe_outputs` log shows failure or no matching
  `run-on-safe` run exists.
- **Ended runs.** A failed `check` started no pod. A failed `provision` with no successful `cleanup` may
  leave `shepherd-<run id>-<attempt>`, so note it and never delete it. A completed run returning nothing did
  not run only if `Run campaigns as UID 65534` never started. Otherwise its result is unknown.
- **Queued runs** wait for capacity and bound their own wait, so never cancel or redispatch them.

## Task configuration

The experiment's check reads this block.

```json
{
  "limits": {
    "campaigns_per_request": 512,
    "campaigns_per_gpu": {"default": 1, "max": 4},
    "loop_hours": {"min": 1.5, "max": 4, "default": 4}
  },
  "campaign": {"timeout_minutes": 300},
  "runtime": {
    "hyperloom_sha": "7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd",
    "claude_version": "2.1.317",
    "effort": "high"
  },
  "results": {"created_within_hours": 72, "artifact_max_mb": 16}
}
```

Derive per-target values and record them in `## Plan`. Text wins, and a rework says why it runs.

| Value | Derive it from |
|---|---|
| `loop_hours` | Use the largest allowed by the recorded per-loop limit. The pod clips it to the remaining window. |
| `backend`, `model` | The schema's language and `claude-opus-5-5`, unless the text names others. |
| `workspace` | `primus-safe`: an allowed workspace with free MI355X GPUs and the shortest `Pending` queue. Relaunch a never-started pod elsewhere. |
| pod sizes | Whole-number strings within "Resource configuration", omitted for defaults. The check caps pod minutes by `remaining_gpu_minutes` divided by the pod's GPUs and by the deadline, then refuses fewer than 150 minutes. |

At 300 minutes, one experiment per pod loops about 200 minutes.

## Launch

Harvest first. Dispatch only when the request has no open run, before `deadline`, within `remaining`, and
with positive `remaining_gpu_minutes`. When the open PR backlog blocks new work, log it and keep
`shepherd:running`.

1. Take one eligible target in Plan order, untried before least recently tried. Each experiment counts
   against the budget, even if refused.
2. Call `add_comment` with the status, then `run_on_safe` once depending on its `output_id`:

   ```json
   {"task": "optimize-and-deliver-kernels", "issue": "<issue>", "workspace": "crusoe-hyperloom-dev", "cpu": "16",
    "payload": "{\"slug\": \"<target slug>\", \"model\": \"claude-opus-5-5\", \"goal\": \"Goal: Maximize direct speedup over aiter on every requested Point\", \"deadline\": \"2027-01-15T00:00:00Z\", \"max_rounds\": 0, \"roofline_target\": 0.0, \"gpu_minutes\": 720, \"targets\": [{\"schema\": \"<path>\", \"points\": null, \"mode\": \"new\", \"backend\": \"flydsl\", \"loop_hours\": 4, \"start_from\": null}]}"}
   ```

   Copy the exact `Goal:` line, `deadline`, request's round and roofline limits, target's `mode` and
   ordered Points. Top-level values apply to every target in the run. `max_rounds` and
   `roofline_target` default to `0`, which means no limit. `gpu_minutes`
   is `remaining_gpu_minutes`. A first experiment uses null `start_from`. A later one omits `start_from`
   and continues the same KernelForge campaign with
   `"resume": {"run_id": <run id>, "attempt": <attempt>, "index": <experiment index>}` from its latest
   checkpoint. Require `result.checkpoint.available` and the same revision of main. Missing or
   incompatible checkpoints go to `diagnose-stops` with the saved best result. The index is `0`
   for a single-target run. New campaigns use checkpoints only, and
   `start_from` never appears with `resume`.
3. Log each dispatch under `## Experiments`.

## Harvest

Use each Point's `direct_speedup` over the target's pinned comparator. Review every Point for delivery,
including those outside the goal.

For a goal against the original kernel, use the measurement's `incumbent` summary. It compares the
original and published sources on the same driver (`original_ms / delivered_ms` per Point).
`all_points_min` includes regression-only Points. AKLR admission can independently compare against
aiter. If the requested comparison is missing, report the gap in evidence. Keep loop estimates
separate from the verified result.

- **Verified result**: `stage: validated`, the pinned comparator, changes only under `aklr/**`,
  `tests/**` or `harness/skills/kernel-optimization-book/**` (never `aklr/core/runtime/**`), and no
  Point slower on `reoptimize`. Record it as the best only if it beats the target's current best.
- Record each returned checkpoint, even when the loop kept nothing. Earlier stages: why, from
  `log_tail.txt`.
- Deliver nothing until the target is retired or the campaign closes.
- A target ending with no verified result delivers its latest `knowledge_commit` alone (after `git am`,
  `git reset -q --hard` to it) as `docs(kernel-optimization-book): what <schema name>'s experiments learned`.

Apply with `git am --3way < changes.patch` only, refusing the whole patch outside those paths.

At delivery, branch from the best result's `start`, never rebased, apply only its patch, and
`create_pull_request` titled `feat(<language>): <schema name> kernel` with `labels: ["ci:gpu"]` if it
touches `aklr/**` or `tests/**`.

Write the body as `harness/skills/open-pr/SKILL.md` says for a kernel: `validation.base`, the pinned
comparator, the goal and its gap, and per-Point direct speedups marking
those outside the goal. Include `shepherd-target: <issue>-<slug>` and `Refs #<issue>`, credit no model or
tool, and keep a PR short of the goal a draft that says its gap.

## Decide

A Reach target whose verified result meets the goal is `passed`. Otherwise
`result.loop.termination_reason` decides. Use `ended` only for failures without a loop reason.

| Loop reason or failure | Action |
|---|---|
| `directions_exhausted` | Stop the target with its best verified result and gap. |
| `roofline_target_met` | Reach is met only if the `Goal:` line names that roofline target. Otherwise resume. |
| `round_cap_reached` | Stop the target at `max_rounds` with its best verified result and gap. |
| `budget_exhausted`, `round_budget_exhausted` or a loop that kept nothing | Resume the same checkpoint while the goal is unmet and budget remains. |
| `force_stop` | Go to `diagnose-stops`. |
| Input or resource refusal | Fix the input or resource, never the direction, before retrying. Skip siblings with the same cause. |
| Pod lost or never started | Budget is spent. Retry once elsewhere if `remaining` allows. |
| Repeated failure, unexplained crash, missing evidence after execution | Go to `diagnose-stops`. |

A merged PR finishes its target, and an owner's closure stands. Leave CI failures to PR maintenance.
**Close** when no run is open and no target is eligible: deliver each target's best verified result, write
the final status, then `shepherd:done`, or
`shepherd:idle` when the deadline or budget stopped a target short of the goal.
Give a threshold gap only for Reach. For Maximize, report the best measured gain and the reason
exploration ended. A resource limit leaves the achievable maximum unknown.

## Output format

Keep one issue comment (`replace-older-comments`) with every target. Rewrite it when a state or link
changes or it is missing. It is one sentence, the `Goal:` line, the budget line, one table and at most
two sentences after.

**Status** is `planned`, `queued`, `running`, `reworking`, `passed`, `stopped` or `skipped`. **Track** is
`[<run id>](<url>)`, plus ` · [pod](https://global.primus-safe.amd.com/training/detail?id=<workload id>)`
once matched, or `—`. On dispatch set Track to `—` for the selected row, including a resumed target.
The workflow fills it with the current run and pod. Put earlier evidence below the table. The first cell
holds the full `schema` path in backticks, then `` `target:<slug>` ``, and `` `run:<slug>` `` with the
run's payload slug when a path starts several rows. Give the pinned comparator and scored Points
in that cell. Describe other correctness or regression checks separately.

| Target | Status | Track |
|---|---|---|
| `aklr/example/impls/flydsl/gemm/kernel.json` `target:gemm` | planned | — |

After results:

| Kernel | Speedup over aiter | Points | PR | Status | Track |
|---|---|---|---|---|---|
| `aklr/example/impls/flydsl/gemm/kernel.json` `target:gemm` | 1.06x | 7/11 | — | running | [48462109812](...) · [pod](...) |

Name the comparator and metric. Show the slowest Point and its passing count for a minimum goal, or the
mean and coverage for a geometric mean. After the table, give a stop's cause and any owner action.

## Never

- Dispatch with a run open, for a retired target, on a closed issue, or with an unsettled `Stopping:` line.
- Propose optimization ideas, hypotheses or backends, or steer KernelForge (`forge-say` included).
- Run returned code, or open a second PR, edit, rebase, ready or merge a PR, or change a workflow.
