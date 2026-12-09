---
name: fortnightly-stack-upgrade
description: >-
  The fortnightly stack upgrade (harness/automations/shepherd). It runs on a timer and on the upgrade pull
  request's CI, not through the foreman. Once a fortnight, on the Monday before a release day, a script checks
  for newer SGLang and vLLM release images and their aiter (the timer fires every Monday and the script
  answers off in the other week); when one is newer its agent opens the upgrade pull request (stack.json and
  the adaptations it forces), then fixes interfaces or demotes kernels while the pull request's CI is red,
  writes the evidence when it is green and tells the reviewers once. A newer upstream closes the pull request
  and opens it again from main. The code owners approve and merge it whenever it is green; it never blocks a
  release.

on:
  schedule:
    - cron: "0 1 * * 1"
  workflow_run:
    workflows: [AKLR-CI]
    types: [completed]
    branches: ["upgrade-stack/**"]
    conclusion: [success, failure, timed_out]
  workflow_dispatch:
    inputs:
      draft:
        description: A trial - open the pull request as a draft.
        type: boolean
        default: false
  bots: ["aklr-shepherd[bot]"]
  stale-check: false

imports:
  - shared/shepherd.md
  - uses: shared/fortnightly-pull-request.md
    with:
      fortnightly-label: upgrade-stack
      fortnightly-command: upgrade-phase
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
---

# Stack upgrade

The pull request is the stack upgrade pull request. How the stack is upgraded, a kernel demoted, the pull
request tended and its evidence written, and how the green notification reads, is in
`harness/skills/upgrade-stack/SKILL.md`; the pull request's title and body are in
`harness/skills/open-pr/SKILL.md`. Read both before you change anything, and the documents they name as you
need them.

Its branch is the `branch` of `phase.json`: the one to open in `prepare`, the pull request's head in `tend`.
`candidate`, when it is not null, is what the script found upstream.

The plugins' tests run in the pull request's `AKLR-CI`. Run what the runner can
(`python3 -m pip install pytest pyyaml` when they are missing) and say what you could not run. Read the
upstream source of the new versions through `gh api` or a clone of the release's tag under
`/tmp/gh-aw/agent`.
