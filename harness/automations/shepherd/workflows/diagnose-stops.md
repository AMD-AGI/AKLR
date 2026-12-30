---
name: diagnose-stops
description: Find why a run of the automation failed or a request cannot go on, and propose the fix as a draft pull request.

run-name: "Diagnose stops #${{ inputs.issue || '0' }}"

inlined-imports: true

on:
  stale-check: false
  # What no request answers for. A failed Worker is news for Shepherd, which repairs its cause itself.
  workflow_run:
    workflows: [shepherd, kernel-orchestrator, inference-orchestrator, shepherd-events, shepherd-dashboard, maintain-pull-requests, Fortnightly release, Fortnightly stack upgrade]
    types: [completed]
    branches: [main]
    conclusion: [failure, timed_out]
  workflow_dispatch:
    inputs:
      issue:
        description: The issue of the request that stopped (empty for the failed run below, or for all recent ones)
        type: string
      question:
        description: What to find out, with the ids of the runs
        type: string
  roles: [admin, maintainer, write]
  bots: ["aklr-shepherd[bot]", "github-actions[bot]"]
  status-comment: false

if: github.ref == 'refs/heads/main'

concurrency:
  # Failures that come together often have one cause. The newest waiting run looks at all of them.
  group: diagnose-stops-${{ inputs.issue || 'automation' }}
  cancel-in-progress: false
  queue: single
  job-discriminator: ${{ github.run_id }}

environment:
  name: shepherd
  deployment: false

runs-on: aklr-shepherd
timeout-minutes: 30

permissions:
  actions: read
  contents: read
  issues: read
  pull-requests: read

checkout:
  pull-request: false
  fetch-depth: 0

engine:
  id: claude
  env:
    ANTHROPIC_API_KEY: ${{ secrets.SHEPHERD_LLM_API_KEY }}
    ANTHROPIC_BASE_URL: https://llm-api.amd.com/Anthropic
    GIT_AUTHOR_NAME: aklr-shepherd[bot]
    GIT_AUTHOR_EMAIL: 360608838+aklr-shepherd[bot]@users.noreply.github.com
    GIT_COMMITTER_NAME: aklr-shepherd[bot]
    GIT_COMMITTER_EMAIL: 360608838+aklr-shepherd[bot]@users.noreply.github.com

model: Claude-Opus-5.5

sandbox:
  agent:
    id: awf
    targets:
      anthropic:
        auth-header: Ocp-Apim-Subscription-Key

network:
  allowed: [defaults, github, python, llm-api.amd.com]

pre-steps:
  - name: Start from an empty workspace
    run: find "$GITHUB_WORKSPACE" -mindepth 1 -maxdepth 1 -exec rm -rf {} +

tools:
  bash: [":*"]
  edit:
  agentic-workflows:
  github:
    toolsets: [repos, issues, pull_requests, actions]

safe-outputs:
  report-failure-as-issue: false
  github-app:
    client-id: ${{ vars.SHEPHERD_APP_ID }}
    private-key: ${{ secrets.SHEPHERD_APP_PRIVATE_KEY }}
  threat-detection:
    runs-on: aklr-shepherd
  add-comment:
    target: "*"
    max: 1
  create-issue:
    max: 1
    title-prefix: "[shepherd-diagnose] "
  create-pull-request:
    draft: true
    max: 1
    base-branch: main
    auto-close-issue: false
    fallback-as-issue: false
    # Any file but .github/. A person decides what is merged, but a workflow runs on the branch before that, and .github/ says who
    # may do what. Of .github/ only the workflows, which compile_workflows.sh writes there: a repair of one is tried in a real run.
    # Every other name that gh-aw protects by default is listed here: one that it adds later is refused until it is too.
    protected-files:
      policy: blocked
      exclude:
        - "/.github/workflows/*.yml"
        - .agents/
        - .claude/
        - .claude-plugin/
        - .codex/
        - AGENTS.md
        - CLAUDE.md
        - CODE_OF_CONDUCT.md
        - CONTRIBUTING.md
        - DESIGN.md
        - README.md
        - SECURITY.md
        - Pipfile
        - Pipfile.lock
        - pyproject.toml
        - requirements.txt
        - setup.cfg
        - setup.py
        - uv.lock
    allow-workflows: true

jobs:
  detection:
    timeout-minutes: 20
    pre-steps:
      - name: Start from an empty workspace
        run: find "$GITHUB_WORKSPACE" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
---

# Diagnose stops

Find out why the automation of ${{ github.repository }} stopped, and whether the next run would stop the same way. If it
would, propose the change that prevents it. Read `harness/skills/diagnose-stops/SKILL.md` in full and follow it.

- Request: `${{ inputs.issue }}` (empty: a run failed that belongs to no single request)
- Question: `${{ inputs.question }}`
- Failed run: `${{ github.event.workflow_run.id }}` (empty: started by a person)

Without any of them, take the automation's runs on `main` that failed in the last 24 hours.

- You work beside the request: you start, stop and rerun nothing.
- Use the `agentic-workflows` tools for the logs of the Shepherds and other gh-aw workflows, and the job logs for the rest.
- You may change any file of the repository outside of `.github/`, where the cause lies: a person decides on the merge. Of `.github/`
  only the workflows that `compile_workflows.sh` generates, `.github/workflows/*.yml`: a pull request that changes anything else
  there is refused, so name in it what a person has to change there. For a cause upstream or on the
  machines, report the change that is needed.
- Begin the pull request with what needs the most care: a changed rule of acceptance or measurement, a permission or a secret, a
  file below `aklr/core/runtime/`. The code owners allow the last for a repair.
- When you changed the source of a workflow, run `harness/automations/shepherd/compile_workflows.sh`. Where it cannot run, say in
  the pull request that a person has to.
- An issue on the same cause has the title prefix `[shepherd-diagnose]`.
- Give the report once: with `add_comment` on the request's issue, without a request with `create_issue`. Call `noop` when
  there is nothing to report.
