# Optimize and deliver kernels

Each target has one KernelForge campaign and at most one draft PR. A pod runs one segment of the
search. KernelForge chooses directions and judges diminishing returns. Shepherd checks the user's
goal against verified results and delivers the best eligible result when the search ends.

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
  Harvest, check PRs, decide, and dispatch independent targets in parallel. On a closed issue, record results and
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
  at least 1.2x over the pinned comparator on every requested Point. "20% faster on average" means their
  geometric mean. "Reach 85% of roofline" sets `roofline_target` to `0.85`.
- **Maximize** keeps improving until KernelForge exhausts its directions, the budget ends or the deadline
  passes. "As fast as possible", "as close to roofline as it gets" and "keep going" mean
  maximize direct speedup over the pinned comparator on every requested Point.
- Without a goal, use Maximize. A fresh `reoptimize` target compares with its original incumbent. A
  `new` target compares with aiter. AKLR admission stays a separate check.
- "At most 10 rounds" sets `max_rounds` to `10`. A model throughput or latency goal stays a separate,
  unverified objective until a matched end-to-end benchmark measures it.

For a simple request to optimize a named kernel, resolve the schema and maximize its
speedup. Record the UTC routing time followed by only the limits the user specified, in this order:

```text
Budget: <start>[ to <deadline>][, N GPU-hours][, N experiments][, N per pod]
```

With no limits write only `Budget: 2026-12-16T00:00:00Z` using the actual start. No default
deadline, GPU-hour budget or experiment count applies. "Within 8 hours" includes queue time.
"8 GPU-hours" caps the request's cumulative consumption. "Up to four sequentially on each GPU"
adds `, 4 per pod`. One campaign per kernel means one target each. Resuming that campaign uses
another experiment. Only an explicit cap on experiments limits resumes. A round is a judged
candidate across all resumes. Preserve explicit limits, Points and comparison conditions in the
goal. A monetary limit needs a known billing rate. Seek clarification through diagnosis if needed.
Copy both lines exactly on every pass. Only an edited request relabeled `shepherd` starts a new budget.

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
    "campaigns_per_gpu": {"default": 1, "max": 4},
    "loop_hours": {"min": 1, "max": 6}
  },
  "campaign": {"timeout_minutes": 330},
  "runtime": {
    "hyperloom_sha": "7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd",
    "claude_version": "2.1.317",
    "effort": "high"
  },
  "results": {"created_within_hours": 72, "artifact_max_mb": 16}
}
```

## Launch

1. Harvest all results. From an active snapshot, dispatch distinct unfinished targets in parallel
   up to free PR slots less `experiments_running`, available SaFE capacity and eight pods per pass.
   Try untried targets first, then the least recently tried. Exclude `active_slugs`. Wait if that
   list is null (a shared pod is still active) or a GPU-hour budget has outstanding runs.
   `remaining` limits experiments across all pods only when set.
   Default to one target per pod. When sequential sharing is requested, pack compatible fresh
   targets up to `campaigns_per_gpu`. At 360 minutes, setup and checks leave room for two
   one-hour minimum loops. Use a separate pod for each resume.
2. Use the schema's backend, `claude-opus-5-5` and an allowed workspace with the shortest MI355X
   queue unless specified. Omit `timeout_minutes` and `loop_hours` by default. The platform allows
   360 minutes. Scripts cap that by the available GPU time and deadline and give KernelForge the
   remaining window after setup and checks. Honor explicit shorter limits, including legacy ones.
3. Call `add_comment` once with all target rows, then one `run_on_safe` per pod depending on that
   comment's `output_id`. Use the first target's slug. Send the exact `goal_line`. Omit null
   limits. Include `deadline` when set. For a GPU budget, split `remaining_gpu_minutes` between
   pods as positive integer `gpu_minutes` shares whose total fits. Example without limits:

   ```json
   {"task":"optimize-and-deliver-kernels","issue":"<issue>","workspace":"crusoe-hyperloom-dev",
    "payload":"{\"slug\":\"<slug>\",\"model\":\"claude-opus-5-5\",\"goal\":\"Goal: Maximize speedup over the original kernel\",\"targets\":[{\"schema\":\"<path>\",\"points\":null,\"mode\":\"reoptimize\",\"backend\":\"flydsl\"}]}"}
   ```

   Set top-level `max_rounds` or `roofline_target` only when requested. Keep them and the ordered
   Points fixed. On a time pause add `"resume":{"run_id":<id>,"attempt":<attempt>,"index":0}` **inside
   the target**. Use the latest run with `checkpoint: true` in the index and a matching target
   (zero-based index in shared pods). A single-target run may return its checkpoint even if
   finalization or result upload failed. Recover it with the same slug, goal, mode and Points.
   Checkpoint availability alone proves no gain.
   Resume uses the original code revision even when main advances. Reserve `start_from` for legacy
   PR-based requests. A failed restore goes to diagnosis with the previous best and checkpoint IDs.
4. Record the dispatch under `## Experiments`. Recovery always uses the original goal and budget.

## Harvest

Use each Point's `direct_speedup` over the target's pinned comparator. Review every Point for delivery,
including those outside the goal.

For a goal against the original kernel, use the measurement's `incumbent` summary. It compares the
original and published sources on the same driver (`original_ms / delivered_ms` per Point).
`all_points_min` includes regression-only Points. AKLR admission can independently compare against
aiter. If the requested comparison is missing, report the gap in evidence. Keep loop estimates
separate from the verified result.

For Reach, inspect `validation.repeat` when judging a provider comparison. Require both runs to
meet the goal on the same Points. For the original kernel, use the paired driver measurements
in `incumbent`. If `original_comparison.available` is false, report its reason.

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
| `roofline_target_met` | Check the requested roofline against verified evidence. Diagnose a missing or mismatched measurement. |
| `gate_met` | Check the verified result against the user's goal. Diagnose a mismatch. |
| `round_cap_reached` | Stop the target at `max_rounds` with its best verified result and gap. |
| `budget_exhausted`, `round_budget_exhausted` | The pod window ended. Resume while active, even with zero KEEP. Retain the previous verified best. |
| `force_stop` | Go to `diagnose-stops`. |
| Input or resource refusal | Fix the input or resource, never the direction, before retrying. Skip siblings with the same cause. |
| Pod lost or never started | If active, retry once using the last checkpoint or the original task when none exists. Report missing evidence and charge actual usage. |
| Execution interrupted | Recover once from the latest checkpoint. If none exists, retry once from the original task within the remaining budget. |
| Repeated failure or incompatible checkpoint | Go to `diagnose-stops` with the run link and last verified result. |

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
On the next pass, add the confirmed links from the index. Put earlier evidence below the table. The first cell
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

- Dispatch a target already in flight, for a retired target, on a closed issue, or with an unsettled `Stopping:` line.
- Propose optimization ideas, hypotheses or backends, or steer KernelForge (`forge-say` included).
- Run returned code, or open a second PR, edit, rebase, ready or merge a PR, or change a workflow.
