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

When this pass writes a new request (no accepted request run, or changed text the owner relabeled),
run the gate's new-request check from the checkout root before any safe output. Replace 123
with the issue number from the workflow input.

```bash
python3 -I harness/automations/shepherd/scripts/campaign/manager.py check-request \
  /tmp/gh-aw/cache-memory/request.json --issue 123
```

If it fails, correct the fields its error names and rerun it until it passes. State the comparator
and statistic in `goal`, and record per-target attempt limits such as one attempt per target in the
working notes. Never remove, raise or replace an explicit limit to pass. If the check refuses a
requested limit, explain in `add_comment` which limit Shepherd cannot honor and set `shepherd:idle`.
Plan-only passes and reroutes of an unchanged accepted request skip this check.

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
  `loop_hours` bounds one invocation. Put roofline targets in the goal and require measured
  evidence. Only older Hyperloom baselines accept the optional `roofline_target` fraction.
- Save the request, comparisons, plan and decisions in the issue's working notes. Set
  `shepherd:running` with `depends-on` referencing the first dashboard's `output_id`.

## Continue

Read `/tmp/gh-aw/agent/shepherd-campaigns/{progress,index}.json`, the accepted request, returned
evidence and PRs. Preserve the best validated and best deliverable results across resumes and
`rejected_attempts`. Keep incomplete history pending. Escalate an unrecoverable request via
`shepherd:needs-diagnose` after independent work drains.

- **Validation passed** requires matching issue, target, base, head and axes, accuracy and stress
  on all Points, finite positive scored timings and no validation problems.
- **Goal met** requires one passing candidate's `validation.scored` against the requested comparator
  and statistic (min/mean/geomean). Use `original_ms → delivered_ms` for the original, or matched
  `versus`, `opponent_ms → candidate_ms` and `direct_speedup` in `points` (`provider_points` for a
  separate provider test). Score a repeat as one pass and report disagreement with `first`.
- **Delivery eligible** requires stage validated, AKLR acceptance, allowed changes and no regression
  on any reoptimized Point. Report a passing mean and regressing Points separately. An eligible
  draft below Reach must state the gap.

Judge Reach even after native `gate_met` or `roofline_target_met`. Continue within limits if the
candidate fails delivery checks. Append finished slugs to `retired` on eligible Reach, direction
exhaustion, force stop or user limit, including targets awaiting delivery. A short launch window
affects new pods only. On closure harvest without dispatch.

## Launch

Backfill `launchable` targets every pass, untried first. Maximize independent pods within runner,
workspace and GPU capacity. Share sequentially only with owner permission, scarce capacity, equal
ranks and enough time. Resume time pauses and pods lost mid-loop or mid-finalization alone even at zero KEEP. Missing checkpoints or uncertain
rounds block only affected targets. Resolve contention or orchestration failures before one safe retry.

Send one `run_on_safe` per pod with task `optimize-and-deliver-kernels`, issue, request_run_id,
workspace and JSON-string payload `{"targets":["blocks1"]}`. The scheduler binds the latest
checkpoint automatically. Use default model and longest pod unless otherwise requested.
Only for explicit GPU budgets allocate integer `gpu_minutes` from the unreserved balance,
at least ranks × min_minutes_by_count[group size − 1].

## Deliver after search

Find PRs in every state by head `shepherd/<issue>-<slug>` or marker `shepherd-target: <issue>-<slug>`.
Honor closed and merged PRs. Open at most one kernel draft per target. At capacity retain eligible
patches and stay running. Never rerun a kernel for a PR slot or artifact.

Use `git mailsplit` on the best eligible changes.patch. Review each message. From the result's
start, apply kernel-only messages confined to aklr/ and tests/ with `git am --3way`. Reject
aklr/core/runtime/, mixed or unexpected paths. Check the final branch diff. Wait for all regimes
of one schema. Prefer one validated candidate covering them. Combine compatible changes in one
draft with all markers, pending ci:gpu and matched measurements on the exact combined head across
the full schema. Report conflicts and missing evidence.

Follow harness/skills/open-pr/SKILL.md. Include Refs #<issue>, the plain-text marker,
validation.base, comparator, Point results, goal and gap. Use `feat(<language>): <schema name> kernel`
and ci:gpu for code. Combine verified reusable lessons from standalone
harness/skills/kernel-optimization-book/ messages in a separate draft. Report absent deliverables.
Leave CI to PR maintenance. When runs and deliveries drain, set `shepherd:done` or `shepherd:idle`
for closure or limits cutting search short. Explain the stop or Reach gap.

## Dashboard

On first publication or material change, use `add_comment` with the issue's `item_number` and
English `body`. Omit `comment_id`: gh-aw replaces the existing `aklr-shepherd[bot]` dashboard.
Before deciding, read the last published dashboard on the issue and compare the facts it reports
with those you would post now. Ignore the whole **Snapshot** line, differences of wording or
format, and GPU minutes that grew only because live pods ran longer. Refresh them when you post for
another change. Any other changed fact is material, including one target's phase (Preparing →
Running) with unchanged counts, a pod's GPU status, a new link, a speedup, a PR, a blocker, a new
or full-window charge, or an explicit limit or budget threshold reached or changed. With no
material change, skip `add_comment` and still emit this pass's other outputs. Use `noop` only when
none remain.
Never make `add_comment` depend on `run_on_safe` or `dispatch_workflow`. Confirm dispatch from Actions
on the next wake and refresh links and pod transitions. Lead with **Kernel Optimization**,
status, workload, platform, **Goal** against the pinned baseline and any explicit limits remaining.

In **Highlights**, explain gains and regressions. Count goals met, eligible targets and distinct
PRs separately. Count each target once as Pending, Assigned (queued or active), Completed (eligible
Reach or normal Maximize finish), Stopped (early end or shortfall) or Blocked (needs recovery).
Keep search status while delivery waits. Only `active_target.slug` gets its observed `phase`
(Preparing, Running, Finalizing or Validating). Count these under Assigned. Keep queued peers Assigned.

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
    "claude_version": "2.1.317",
    "effort": "high"
  },
  "results": {"created_within_hours": 72, "artifact_max_mb": 16}
}
```
