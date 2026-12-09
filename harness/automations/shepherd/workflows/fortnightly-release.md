---
name: fortnightly-release
description: >-
  The fortnightly release (harness/automations/shepherd). It runs on a timer and on the release pull request's
  CI, not through the foreman. On the day before a release day its agent opens the release pull request
  (this version's section of RELEASE-NOTES.md and nothing else), then acts on the pull request's CI and tells
  the reviewers once when it is green; a person can open one on any day for a patch release. The code owners
  sign a release by approving and merging its pull request, and merging it is what publishes it, through
  fortnightly-release-publish.yml, a workflow with no model. The stack upgrade is the
  fortnightly-stack-upgrade workflow's.

on:
  schedule:
    - cron: "0 2 * * 4"
  workflow_run:
    workflows: [AKLR-CI]
    types: [completed]
    branches: ["release/**"]
    conclusion: [success, failure, timed_out]
  workflow_dispatch:
    inputs:
      open:
        description: >-
          Open a release pull request now, on any day (a patch release). Nothing opens while another release
          pull request is open.
        type: boolean
        default: false
      draft:
        description: >-
          A trial: open the pull request as a draft. Merging a release pull request publishes it, so close a
          trial's draft; never merge it.
        type: boolean
        default: false
  bots: ["aklr-shepherd[bot]"]
  stale-check: false

imports:
  - shared/shepherd.md
  - uses: shared/fortnightly-pull-request.md
    with:
      fortnightly-label: release
      fortnightly-command: release-phase
      fortnightly-draft: ${{ inputs.draft == true }}
inlined-imports: true

runs-on: aklr-shepherd
timeout-minutes: 120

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

# Release

The pull request is the release pull request. What it holds, what counts as its evidence and how the green
notification reads is in `harness/skills/release/SKILL.md`. Read it before you change anything, and the
documents it names as you need them.

A release ships only what is already on `main`: the stack upgrade is another workflow's pull request, not
yours. Merging the release pull request is what publishes it, and no agent does that: a trial's draft is
closed, never merged.

Its branch is `release/<version>` and its title `release: <version>`, with the `version` of `phase.json`.
