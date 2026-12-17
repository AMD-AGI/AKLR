# Optimize and deliver kernels

Each target has one campaign across pods. KernelForge chooses techniques and when directions run out.
Shepherd schedules work, judges the user's goal and delivers the best eligible result.

## Route

For plan-only requests give a short plan and set `shepherd:idle`. Wait for open runs before
rerouting. For new work write `/tmp/gh-aw/cache-memory/request.json` following this example.

```json
{
  "issue": 123,
  "baseline_sha": "<git rev-parse HEAD>",
  "started": "2026-12-17T00:00:00Z",
  "goal": "Reach 1.05x geometric mean speedup per kernel over the original at 5 and 10 tokens",
  "targets": [
    {"slug":"blocks1","schema":"aklr/example/impls/flydsl/blocks1/kernel.json","points":[{"n_tokens":5},{"n_tokens":10}],"mode":"reoptimize","backend":"flydsl","gpus":8}
  ]
}
```

- Record the UTC start and full baseline SHA. Resolve every schema there, its backend and op
  benchmark ranks. Empty `kernel.sources` means `new`, otherwise `reoptimize`. Explain exclusions
  such as kernel-less non-GEMMs that forge_task cannot seed.
- Use one campaign per schema unless separate regimes are requested or independently deliverable.
  Use unique stable slugs (lowercase letters, digits and hyphens). Copy scored `workloads[].axes`
  into `points` or use null for all. Exclude correctness-only Points from scoring. Pin the requested
  comparator, defaulting to the original implementation or the pinned AITER provider for new work.
- **Maximize** by default. **Reach** applies to each scored Point unless an aggregate was requested.
  Preserve explicit statistics. Default “5% faster on average” to ≥1.05× geometric mean per kernel.
  Set `repeat_benchmark: true` on reoptimization targets requiring threshold confirmation or
  an explicit repeat. Near ties are always rechecked. End-to-end claims need matched benchmarks.
- Add only explicit limits at request level. `deadline` includes queuing (UTC like started).
  `gpu_minutes` is shared across all GPUs and pods (GPU-hours × 60). Money requires a rate.
  `campaigns_per_gpu` is a sequential ceiling. `max_rounds` counts native rounds across resumes,
  `loop_hours` bounds one invocation and `roofline_target` is a fraction.
- Save the request, comparisons, plan and decisions in the issue's working notes. Set
  `shepherd:running` with `depends-on` referencing the first dashboard's `output_id`.

## Continue

Read `/tmp/gh-aw/agent/shepherd-campaigns/{progress,index}.json` alongside the accepted request
and PRs. Queued runs own their targets. Keep incomplete history pending for recovery. Preserve
the best validated and best deliverable results across resumes and `rejected_attempts`.
Append only finished slugs to `retired`, including those awaiting delivery.

- **Validation passed** requires matching issue, target, base, head and axes, stress and accuracy
  on every schema Point, finite positive timings on scored Points and no validation problems.
- **Goal met** requires passed validation and one candidate's `validation.scored` against the
  requested comparator and statistic (original, provider or matching `versus`, min/mean/geomean).
  Check `validation.points` for paired original_ms / delivered_ms or direct_speedup. A repeat
  scores the whole confirmation pass. Check it against each `first` pair and report disagreements.
- **Delivery eligible** requires stage validated, AKLR acceptance, allowed changes and no regression
  on any reoptimized Point. Report a passing mean and regressing Points separately. A shortfall
  against Reach still allows a qualified draft with the gap.

Judge Reach even after native `gate_met` or `roofline_target_met`. Continue after “Goal met ·
Delivery blocked” within limits. Finish on eligible Reach, exhausted directions, force stop or
a user limit. A short launch window affects new pods only. On closure harvest without dispatch.
Resume time pauses even at zero KEEP. Missing checkpoints or uncertain round balances block only
their targets. Resolve contention or orchestration failures before one safe retry. Escalate
unrecoverable gaps via `shepherd:needs-diagnose` after independent work drains.

## Launch

Backfill `launchable` targets on every pass, untried first. Maximize independent pods within
runner, workspace and GPU capacity. Share sequentially only with owner permission, scarce
capacity, matching ranks and sufficient time. Resume alone.

Send one `run_on_safe` per pod with task `optimize-and-deliver-kernels`, issue, request_run_id,
workspace and JSON-string payload `{"targets":["blocks1"]}`. The scheduler binds the latest
checkpoint automatically. Use default model and longest pod unless otherwise requested.
Only for explicit GPU budgets allocate integer `gpu_minutes` from the unreserved balance,
at least ranks × min_minutes_by_count[group size − 1].

## Deliver after search

Find PRs in all states by head `shepherd/<issue>-<slug>` or marker `shepherd-target: <issue>-<slug>`.
Honor closed and merged PRs. Open at most one kernel draft per target. At PR capacity retain eligible
patches and stay running. Never rerun a kernel to obtain a PR slot or artifact.

Split the best eligible changes.patch with git mailsplit. Review each diff. For the kernel branch
apply only messages confined to aklr/ and tests/ with `git am --3way` from the result's start.
Reject aklr/core/runtime/ and mixed or unexpected paths. Check the final branch diff before delivery.
For one schema wait for all regimes. Prefer a single validated candidate covering them all.
Combine compatible changes in one draft with all markers. Use ci:gpu to validate the exact
combined head across the full schema. Keep it pending until CI passes and matching measurements
confirm its gains. Report conflicts or missing evidence as blockers.

Follow harness/skills/open-pr/SKILL.md. Include Refs #<issue>, a plain-text
`shepherd-target: <issue>-<slug>` line, validation.base, comparator, Point results, goal and gap. Use
`feat(<language>): <schema name> kernel` and ci:gpu for code. Deliver reusable verified lessons
in a separate draft from standalone harness/skills/kernel-optimization-book/ messages only.
Combine related lessons across this issue. Report absent deliverables.
Leave CI to PR maintenance. Never edit, rebase, ready or merge PRs.

When open runs and pending deliveries drain, finish with `shepherd:done`, or `shepherd:idle` for
closure or limits stopping exploration short. Report why Maximize ended or the Reach gap.

## Dashboard

On first publication or material change, use `add_comment` with the issue's `item_number` and
English `body`. Omit `comment_id`: gh-aw replaces the existing `aklr-shepherd[bot]` dashboard.
Never make `add_comment` depend on `run_on_safe` or `dispatch_workflow`. Confirm dispatch from Actions
on the next wake and refresh links and pod transitions. Lead with **Kernel Optimization**,
status, workload, platform, **Goal** against the pinned baseline and any explicit limits remaining.

In **Highlights**, explain gains and regressions. Count goals met, eligible targets and distinct
PRs separately. Count each target once as Pending, Assigned (queued or active), Completed (eligible
Reach or normal Maximize finish), Stopped (early end or shortfall) or Blocked (needs recovery).
Keep search status while delivery waits. Use Assigned until `running_slug` confirms single-target
execution or kernel logs identify the active target. Resumed and Validating need their own evidence.

Keep **Campaigns** expanded with `Kernel | Status | Speedup | PR`. List every target in request
order from the first plan. Link each short name, distinguished by specialization and Points, to
`https://github.com/<owner>/<repo>/blob/<request.baseline_sha>/<target.schema>` using the full SHA.
Show status and best validated speedup as plain text. Link PRs by number, flag deferred or
withheld delivery and use — for missing values. For same-pass drafts give each `create_pull_request`
a unique `temporary_id` and `output_id`. Use plain `Draft #aw_pr1` for temporary ID `aw_pr1` in
`add_comment` with `depends-on` referencing those output IDs. Use separate `<details>` for these tables.

- **Benchmark results** — show paired baseline → candidate latency with units and speedup per
  Point. Link the evidence and separate **Best validated** from **Delivered** when they differ.
- **GPU resources** — `Kernel | GPU | Status`, one row per attempt including `previous_attempts`
  and resumes. Group shared kernels in order. Link the workflow until run IDs arrive, then use
  `Queued · [Actions](url)` in the runner queue. A verified `workload_id` adds the Pod link.
  Show GPU wait until `pod_ready`, then `Running · [Pod](url) · [Actions](url)`. Use
  `<SaFE origin>/training/detail?id=<workload_id>` and `<run URL>/attempts/<attempt>`. Count GPUs
  once per live pod. On completion show Released only for `release: success`, otherwise unconfirmed.
  Flag failed cleanup and any full-window budget charge.

Show **Blockers** only for unresolved problems, linking affected runs and explaining recovery.
Close with **What's next** or 3–5 final findings, then a UTC **Snapshot** timestamp linked to this
Shepherd run. Reconcile counts and include all verified links before posting.

## Task configuration

```json
{
  "runtime": {
    "hyperloom_sha": "7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd",
    "claude_version": "2.1.317",
    "effort": "high"
  },
  "results": {"created_within_hours": 72, "artifact_max_mb": 16}
}
```
