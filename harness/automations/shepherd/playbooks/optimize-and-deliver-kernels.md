# Optimize and deliver kernels

Each target has one KernelForge campaign and at most one draft PR. A pod runs one segment of the
search. KernelForge chooses directions and judges diminishing returns. Shepherd checks the user's
goal against verified results and delivers the best eligible result when the search ends.

## Route

On the `shepherd` label or manual `item_number`, read the issue, resolve targets and pin the
comparison for each. A plan-only request gets a short plan and `shepherd:idle`. Wait for any
open pods before rerouting. For a new optimization request:

1. Write `/tmp/gh-aw/cache-memory/request.json` with the issue number, current UTC start, natural
   language goal and ordered targets. Each target has exactly the five fields in this example.
   Use the real schema path. Omit optional limits the user did not specify.

   ```json
   {
     "issue": 123,
     "started": "2026-12-17T00:00:00Z",
     "goal": "Reach at least 1.05x geometric mean over the original for each kernel at 5 and 10 tokens",
     "campaigns_per_gpu": 4,
     "targets": [
       {"slug":"blocks1","schema":"aklr/example/impls/flydsl/blocks1/kernel.json","points":[{"n_tokens":5},{"n_tokens":10}],"mode":"reoptimize","backend":"flydsl"}
     ]
   }
   ```

2. Keep the original issue text, plan, comparisons, best verified run/attempt/index, checkpoint
   references and decisions in `/tmp/gh-aw/cache-memory/<issue>.md`. Reuse the accepted record for
   unchanged requests, including the original start and previous limits.
3. Post the dashboard. Call `replace_label` to `shepherd:running` depending on the comment's
   `output_id`. Safe outputs persist the request as `shepherd-request-<issue>`. Dispatch on continuation.

## Goals and explicit limits

- **Reach** a threshold on every scored Point unless the owner asks for an aggregate.
  "5% faster on average" means at least 1.05× geometric mean per kernel.
- **Maximize** by default. Stop when KernelForge exhausts its directions or the owner's limits
  end exploration. Never estimate diminishing returns. An end-to-end goal needs a matched benchmark.
- `deadline` is a UTC timestamp like `started`, including queue time. `gpu_minutes` is a positive
  integer shared across the request. "8 GPU-hours" means 480 GPU minutes. Only set `experiments`
  for an explicit dispatch cap. One campaign per kernel can span many time-limited experiments.
- `campaigns_per_gpu` is the user's ceiling (1–4). A 360-minute pod fits at most two campaigns.
  Use the actual batch size when describing the next dispatch. `max_rounds` limits judged candidates across
  resumes. `roofline_target` is a fraction, e.g. 0.85 for 85%. A monetary limit needs a billing rate.
  Record target-specific goals and comparisons in prose.

## Continue

On the running label, a completion wake, manual `running_issue` or daily recovery, read
`/tmp/gh-aw/agent/shepherd-campaigns/`. Use `progress.json` for the accepted `request`, active slugs,
remaining limits and dispatch eligibility. Use `index.json` for attempts and artifacts. Reconcile
each run and attempt once, including failures. On a closed issue only harvest and finish.

- `active`: harvest, check PRs, decide and launch eligible work.
- `deadline` or `budget`: harvest and deliver the best verified results after open runs drain.
- `incomplete`: wait for missing evidence, then diagnose if it stays missing.
- `unconfigured`: recover the accepted parameters on a routing pass from the original issue,
  checked campaign inputs, runs and PRs. If the original limits cannot be recovered, diagnose.
  Never reset a budget on cache loss or infer scheduling parameters from a dashboard.

On cache loss rebuild notes from those records. The workflow restores `request.json` before
the agent runs. Only append retired target slugs to its optional `retired` array. Keep all other
fields identical. Retire targets after delivery or a final decision to stop or skip. Recover an
already delivered target by its PR marker. Escalate unresolvable requests to `diagnose-stops`
with the cause and evidence once no pod is open. Use `shepherd:needs-diagnose`.

## Targets

Targets are schemas on `main` (`git ls-files 'aklr/**/impls/**/*.json'`). `mode` is `new` for empty
`kernel.sources`, else `reoptimize`, and never changes.

**Scored Points** determine the optimization score and the reported speedup. Derive them from the
performance objective in the goal. For "maximize M=8 and 16, keep M=32 correct and avoid regressions",
send `"points": [{"m":8},{"m":16}]`. Stress and validation already cover **all** Points. Keep
correctness-only and regression-only Points out of the score. Use exact `workloads[].axes` JSON
(`16`, never `16.0`), or null to score all. Keep the scored set fixed across resumes.

An op, backend or "the kernel-less ones" covers its schemas, a
model only those you can name with a reason, and nothing is guessed. Split small-M and large-M into
separate targets. Exclude kernel-less non-GEMM schemas `forge_task` cannot seed. Slugs are short,
unique and stable: lowercase letters, digits and hyphens, the schema name plus a regime when one schema
is two targets.

Pin each target's comparator in routing: the requested opponent, the original incumbent for a fresh
`reoptimize` target, or aiter at `stack.json`'s commit for a `new` target. Use that same comparator for
every result of the target.

## Evidence

Read returned files and never execute them. `index.json` lists runs since the start with their current
attempt's pod and `returned` files. When `complete` is false, a run may exist that it lacks. Each
`<run id>/` (`<run id>/<n>/` per experiment in a shared pod) holds `result.json`, `log_tail.txt` and
`changes.patch`.

- **Match** a dispatch in the notes only to the single unclaimed run titled
  `campaign #<issue> <slug> x<count>`, otherwise log the ambiguity. Its pod comes from that attempt’s workload record, never from a prefix, time or SaFE listing. Discard stale links on rerun.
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
   Use `progress.max_targets_per_pod` as the hard grouping limit. It accounts for the user's
   ceiling and available loop time. Use a separate pod for each resume.
2. Use the schema's backend, `claude-opus-5-5` and an allowed workspace with the shortest MI355X
   queue unless specified. Omit `timeout_minutes` and `loop_hours` by default. The platform allows
   360 minutes. Scripts cap that by the available GPU time and deadline and give KernelForge the
   remaining window after setup and checks. Honor explicit shorter limits, including legacy ones.
3. Send one `run_on_safe` call per pod. Use the workflow's `request_run_id`, issue number,
   workspace and `task: optimize-and-deliver-kernels`. Encode `payload` as a JSON string with
   `slug` of the first target, `model`, exact `request.goal` as `goal`, and `targets` copied from
   the accepted request **without the per-target slug**. Copy any deadline. Split remaining
   GPU minutes between pods only for a budgeted request. For each dispatch record the ordered
   slugs, workspace and resource allocation in the notes. Report the submitted batch once.

   Set top-level `max_rounds` or `roofline_target` only when requested. Keep them and the ordered
   Points fixed. On a time pause add `"resume":{"run_id":<id>,"attempt":<attempt>,"index":0}` **inside
   the target**. Use the latest run with `checkpoint: true` in the index and a matching target
   (zero-based index in shared pods). A single-target run may return its checkpoint even if
   finalization or result upload failed. Recover it with the same slug, goal, mode and Points.
   Checkpoint availability alone proves no gain.
   Resume uses the original code revision even when main advances. Reserve `start_from` for legacy
   PR-based requests. A failed restore goes to diagnosis with the previous best and checkpoint IDs.


## Harvest

Use one experiment's `validation.points` at a time. Match its issue, target, scored axes,
`validation.head` and base to the experiment. Require passing accuracy on every Point,
no missing Points or validation problems, and positive finite timings.

- Against the original, use `original_ms / delivered_ms` from the paired driver on each Point.
  Check regressions across all Points. For provider comparisons use `direct_speedup` only
  where `opponent` matches. Report missing evidence and keep loop estimates separate.
- Use `validation.scored.original` or `validation.scored.provider` for `min` or `geomean`.
  For older artifacts compute the same statistic from the individual matched Points.
  Include per-Point timings when requested. Keep AKLR admission separate.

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

## Dashboard

Use `add_comment` to maintain one replaceable snapshot in the owner's language. Update on
acceptance, dispatch, verified results, resume, a meaningful blocker or final outcome. Combine
changes in one update. Skip unchanged queues, individual rounds, ordinary KEEP/DISCARD and
transient retries. When there is no other action, call `noop`.

For one kernel give the goal, current best verified result, status and next step. For several,
use short names. For links use absolute HTTPS URLs only, including
`https://github.com/<owner>/<repo>/blob/<sha>/<full-schema-path>.json` for a schema.
Use a plain short name when the URL is uncertain. Keep the overview, goal, progress and best measured gains
visible. Show remaining limits only when requested. For example, with the actual numbers and
only sections that have evidence:

### Kernel Optimization · In progress

Optimizing Kimi-K3 MLA on MI355X. Each kernel needs ≥1.05× geometric mean over its original.

| Progress | Goal met | Optimizing | Pending | Blocked |
|---|---|---|---|---|
| 1/3 completed | 1 | 1 | 1 | 0 |

| Kernel | 5 tokens | 10 tokens | GeoMean | Status | PR |
|---|---:|---:|---:|---|---|
| Blocks 1 | 1.08× | 1.12× | **1.10×** | Goal met | #123 |

<details>
<summary>All kernels and before → after latency</summary>

| Kernel | 5 tokens (μs) | 10 tokens (μs) | GeoMean |
|---|---:|---:|---:|
| Blocks 1 | 54.0 → 50.0 | 67.2 → 60.0 | 1.10× |

</details>

<details>
<summary>Active campaigns</summary>

| Pod | Sequential kernels | GPU | Last confirmed state | Run |
|---|---|---|---|---|
| A | Blocks 2 | 8× MI355X | Submitted | Actions |

</details>

**Next** — Validate Blocks 2. *Updated Dec 17, 01:30 UTC.*

Include all requested latencies in the details, with units, and show missing evidence explicitly.
At submission link to `https://github.com/<owner>/<repo>/actions/workflows/run-on-safe.yml`.
Use individual run and pod links when confirmed. Until the run index supplies `gpus`, omit
the GPU count. Each target may require multiple GPUs.
Distinguish assigned targets from kernels actually executing. Keep raw paths, internal identifiers,
logs and scheduling fields out of visible prose. Finish with 3–5 short findings for a multi-kernel
request, including any gap and the next decision.

## Never

- Launch a retired or already active target or dispatch on a closed issue.
- Suggest techniques or steer KernelForge, including through `forge-say`.
- Execute returned code, open a second PR for a target, edit, rebase, ready or merge a PR, or change workflows.
