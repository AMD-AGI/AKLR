# Crystal correctness qualification

The qualification workflow verifies native GPU CI and sends a pinned AKLR commit
to Crystal for model accuracy checks. Crystal checks out that SHA and installs
AKLR in the pinned official SGLang runtime, following native `sglang-test`.

## Operator setup

- Deploy the [companion Crystal API and Check publisher](https://github.com/AMD-AI-CHIEF-OF-STAFF/Crystal/pull/41)
  with support for source-based requests before enabling this workflow on
  AKLR's default branch. The sender uses schema version 3 and sets the pull
  request number to null for main and release commits.
- Provide the self-hosted runner label `aklr-crystal-submit` on a trusted
  control runner with Crystal service access. Protect the `crystal-submit`
  environment with maintainer approval and restrict it to the default branch.
  Set `CRYSTAL_URL` and `CRYSTAL_AKLR_SUBMISSION_SECRET` in that environment.
- Leave repository variable `CRYSTAL_SCHEDULE_ENABLED` unset or `false` during
  setup. Enable scheduling after the evaluation owners agree on the models,
  task settings, workload coverage, cadence, GPU capacity and approvals.
  Scheduled runs still require the configured environment approvals.
- Set `CRYSTAL_MANUAL_ACTORS` to a comma-separated list of approved GitHub logins.
  Both the original actor and rerun actor must appear in it. An empty list
  disables manual submissions. GitHub repository permissions still apply.
- Set `CRYSTAL_QUALIFICATION_PROFILE` to the deployed, allowlisted profile to use
  for scheduled runs and manual runs with an empty `profile_id`. Crystal's service
  owner deploys the profile and adds its ID to `CRYSTAL_AKLR_ALLOWED_PROFILE_IDS`.
  Declare the intended task list explicitly in the profile's `accuracy.tasks`.
- Give Crystal's GPU workers read access to the AKLR repository and the official
  SGLang runtime pinned in AKLR's `stack.json`. Crystal owns the install and
  evaluation on its isolated workers.

## Scheduled runs: merged changes only

The proposed schedule is Saturday at **10:17 UTC**, once each week. GitHub captures the latest `main` commit when it starts
the scheduled run. That exact SHA is used throughout submission, evaluation and
Check publication, even if more PRs merge while it runs. Scheduled runs never
select an open PR or require a PR number. They cover the changes already merged
into that commit.

Scheduled jobs are **disabled by default** behind `CRYSTAL_SCHEDULE_ENABLED`.
The timer may appear as a skipped workflow while disabled; no qualification
runner or submission starts. The workflow must be merged onto the default
branch for GitHub's timer to take effect. No branch protections or required
checks are changed; periodic qualification is not a per-PR merge requirement.

For main/release commits, the latest native `ci.yaml` **push** run on `main` for
the exact SHA must have passed, including `aiter-test`, `sglang-test`, and `vllm-test`.
Missing, incomplete, failed or skipped GPU validation stops qualification. It
does not quietly substitute an older passing commit or fall back to PR CI.

## Manual runs

Select **Actions → Crystal Correctness Qualification → Run workflow** using
`main`. Choose the candidate as follows.

- Leave `pull_request` and `commit_sha` empty to test the merged `main` commit
  captured at dispatch.
- Enter an open same-repository PR number for an optional pre-merge test. The PR
  must carry `ci:gpu` or `ci:gpu-direct` and have successful native GPU CI for
  its exact head. The workflow rechecks the PR head before submission.
- Enter a full commit SHA to recheck a release candidate already on `main`.
  The workflow verifies that it is an ancestor of the captured main head and
  applies the same native push-CI gate. Provide either a commit SHA or a PR number.

Optionally set `profile_id` to a deployed, allowlisted Crystal profile. Leave it
empty to use the repository default. Crystal owns the model, tasks, samples,
scoring settings and publication policy for that ID. Verify that the profile's
model and serving settings work with AKLR's pinned SGLang image.

After validation the workflow sends the exact SHA and profile ID to Crystal via
a signed `POST /api/v1/qualification-runs`. The PR number, when present, and the
Actions run URL identify the source of the request.
Crystal acknowledges the queued run with HTTP 202. The Actions summary links to
the tested commit. Resubmitting the same payload with the same Actions run ID
reuses the Crystal run. Start a new workflow for a new evaluation.

Crystal runs the GPU evaluation asynchronously and its GitHub App updates
**Crystal / AKLR Correctness** on the tested SHA. The public check shows generic
status by default. An explicitly approved profile can publish released model
and benchmark names and numeric reference comparisons. Detailed results and logs
are available in Crystal. The App uses Checks write and Metadata read permissions.

## Pilot rollout

1. Run `aklr-sglang-smoke-v1` from AKLR on an eligible commit. Confirm Crystal
   receives the request, checks out and installs the submitted commit, records
   GSM8K and HellaSwag results and AKLR dispatch evidence, and publishes a final
   `neutral` check on the same commit.
2. After the text tests and serving settings are stable, deploy and allowlist an
   informational Crystal profile covering GSM8K, MMLU, HellaSwag, HumanEval,
   GPQA Diamond, MathArena Apex and IFBench. Dispatch that profile from AKLR and
   verify each task's completed sample count and score in Crystal, plus the
   check on the tested SHA. Keep scheduling disabled during the pilot.

The planned model-specific pilot also evaluates GPQA Diamond on
DeepSeek-V4.1-Flash, Kimi-K3.1-Pro, Qwen3.8-2.4T-A95B and Muse-Spark-Open.
DeepSeek additionally runs MathArena Apex, and Qwen runs IFBench. Use the
corresponding profile (`aklr-text-deepseek-v1`, `aklr-text-kimi-v1`,
`aklr-text-qwen-v1` or `aklr-text-muse-v1`) after Crystal deploys and allowlists it.


## Dashboard publication plan

Use the existing `site-data` workflow. The commit Check reports validation
status on the tested SHA. AKLR Pages will show a history of approved outcomes
on `main`. [AKLR #319](https://github.com/AMD-AGI/AKLR/pull/319)

1. **Export eligible results from Crystal.** Provide a versioned JSON feed
   authenticated with a read-only credential. Return terminal outcomes for
   real AKLR main/release runs from profiles approved for Pages. Include the
   exact tested SHA, completion time, conclusion, and a stable public result
   ID. Require approval per profile to include released model and task labels,
   metrics, scores and sample counts. Keep prompts, responses, logs, private links
   and image references inside Crystal.
2. **Publish through the AKLR bot.** Add a separate, main-only workflow with
   manual and scheduled entry points. An isolated fetch job reads the Crystal
   feed. A separate publish job takes only that JSON from the same workflow
   run, validates its fields, verifies the SHAs are on `main`, and renders
   `index.html`, `data.json` and `section.json` using code
   under `benchmarks/crystal`. Reuse the AKLR bot App and
   `.github/scripts/commit_site_data.sh accuracy` to write only
   `site-data/accuracy`. Merge by result ID so retries and late arrivals
   preserve history. The Crystal App retains its Check publishing role.
3. **Deploy through the existing site workflow.** Add the publisher to the
   main-branch completion triggers and build condition in `site.yaml`.
   The shared builder discovers the new `section.json`. Test rendering and
   replay on fixtures first, then publish one allowlisted smoke result and
   match its SHA to the Crystal Check. Test that malformed exports leave the
   last good dashboard intact. Enable periodic publication after the manual
   run and approval of the public fields.

This plan is a follow-up to the qualification workflow.

## Verification and scope

`python3 -m unittest discover -s .github/scripts/tests -v` tests request signing,
validation and public output. `node --test .github/scripts/tests/*.test.cjs`
tests native-CI eligibility and profile selection. Validate the YAML with actionlint before deployment.
The separate `Crystal integration contract tests` workflow runs the Python and
Node tests on relevant PRs without credentials, service access, or GPU runners.

Crystal enables `AKLR_SGLANG_PLUGIN=1` and retains normal dispatch admission in
the official SGLang runtime. New unmeasured PR kernels can
fall back. Crystal collects run-level `AKLR_TRACE=all` evidence and rejects fallback-only
qualification. This does not prove coverage of every changed kernel. Informational
pilots return a neutral Check; a release gate also needs comparable benchmark
recipes, full sample counts and explicitly approved tolerances. Do not bypass kernel validation to obtain a model pass.
