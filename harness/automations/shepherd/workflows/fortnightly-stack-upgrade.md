---
name: fortnightly-stack-upgrade
description: >-
  The fortnightly stack upgrade (harness/automations/shepherd). It runs on a timer and on the upgrade pull
  request's CI, not through the foreman. Once a fortnight, on the Monday before a release day, a script checks
  for newer SGLang and vLLM release images and their aiter (the timer fires every Monday and the script
  answers off in the other week); when one is newer its agent adapts AKLR to them in full (stack.json and all
  it forces: every route and monokernel spec, the aiter provider, the baselines), opens the upgrade pull
  request as a draft and ends: the pull request's AKLR-CI is what tests the new stack. Each time that CI
  finishes the agent starts from the pull request: while it is red it repairs what the CI shows or demotes
  kernels, and when it is green it writes the evidence, makes the pull request ready for review and tells the
  reviewers once. A newer upstream closes the pull request and opens it again from main. The code owners
  approve and merge it whenever it is green; it never blocks a release.

on:
  schedule:
    - cron: "0 1 * * 1"
  workflow_run:
    workflows: [AKLR-CI]
    types: [completed]
    branches: ["upgrade-stack/**"]
    conclusion: [success, failure, timed_out]
  workflow_dispatch:
  bots: ["aklr-shepherd[bot]"]
  stale-check: false

imports:
  - shared/shepherd.md
  - uses: shared/fortnightly-pull-request.md
    with:
      fortnightly-label: upgrade-stack
      fortnightly-command: upgrade-phase
      fortnightly-draft: "true"
inlined-imports: true

runs-on: aklr-shepherd
timeout-minutes: 120
max-turns: 100000

sandbox:
  agent:
    id: awf
    targets:
      anthropic:
        auth-header: Ocp-Apim-Subscription-Key

permissions:
  contents: read
  pull-requests: read
  actions: read

safe-outputs:
  mark-pull-request-as-ready-for-review:
    target: ${{ needs.gate.outputs.pr }}
    required-labels: [upgrade-stack]
---

# Stack upgrade

The pull request is the stack upgrade pull request. How the stack is upgraded, a red head repaired, a kernel
demoted, the evidence written and the pull request made ready, and how the green notification reads, is in
`harness/skills/upgrade-stack/SKILL.md`; the pull request's title and body are in
`harness/skills/open-pr/SKILL.md`. Read both before you change anything, and the documents they name as you
need them.

The upgrade is one piece of work: a pull request adapted to the new stack in full, green in its `AKLR-CI`,
and ready for review. The phase above says where it stands, and this run takes it from there as far as it
can (the skill's "What a Run Does"):

- `open`: no open pull request carries the candidate. Do the whole adaptation in this run, before the
  pull request opens: `stack.json`, every SGLang and vLLM route, every monokernel spec, the aiter provider,
  the fallbacks, the baselines, their tests and the documents. Make the skill's check of the declarations
  (Open, step 4), then open the pull request and end the run; do not wait for its CI.
- `update`: the pull request is open, and it is all you start from: what its branch changed, the
  breaking-change table in its body (`body.md`), and `status.json`. Its head's CI failed: read every
  failure in `failed-steps.log` and `artifacts/`, fix all of them or demote the kernels that no longer
  qualify, and push once. Its head's CI is green: write the evidence, make the pull request ready for review
  and post the notification.

Its branch is the `branch` of `phase.json`: the one to open in `open`, the pull request's head in `update`.
`candidate`, when it is not null, is what the script found upstream.

The pull request opens as a draft: the workflow decides that, and a draft asks nobody to review. Its
`AKLR-CI` is what tests the new stack, the plugins' tests included, on GPU nodes this runner does not have.
Each time it finishes, a run starts from the pull request. Run what the runner can
(`python3 -m pip install pytest pyyaml` when they are missing) and say what you could not run. Read the
upstream source of the old and the new versions in a clone of each release's tag under `/tmp/gh-aw/agent`.

One more safe output is yours here, once in a run: `mark_pull_request_as_ready_for_review`, with
`pull_request_number` and `reason`. Call it only when the skill's Notification says to make the pull request
ready. It posts `reason` as a comment on the pull request, so `reason` is the green notification, its first
line exactly as the skill gives it, and that run posts no `add_comment`.
