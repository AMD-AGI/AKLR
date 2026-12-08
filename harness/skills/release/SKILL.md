---
name: release
description: Prepare and tend AKLR's fortnightly release pull request - open `release/<version>` with the stack upgrade and the version's section of `RELEASE-NOTES.md`, act on the CI of its current head, write that head's evidence into the body, and remind the reviewers. Use in the release workflow's `prepare` and `tend` phases, and when a person releases AKLR by hand or asks what the release PR still needs. It never merges, tags or publishes.
---

# Release AKLR

A release is one pull request. Code owners sign it by approving and merging it; on the release
Friday a script, not an agent, tags the merge commit and publishes. This skill is everything
before that: the PR, its evidence and its reminders.

## Required Context

Read [upgrade-stack](../upgrade-stack/SKILL.md) (the upgrade the PR carries, and how a kernel is
demoted), [open-pr](../open-pr/SKILL.md) (the body and its evidence),
[read-validation](../read-validation/SKILL.md) (what a red GPU job means) and
[references/release-notes.md](references/release-notes.md) (the section of `RELEASE-NOTES.md`).

## Inputs

`python3 harness/automations/shepherd/scripts/release.py <command>` prints one JSON object, reads
only, and needs `gh` logged in. A workflow run has already run it and hands over the same objects
as `/tmp/gh-aw/agent/release/phase.json`, `status.json` and `stack.json`: read those there; run the
commands when releasing by hand.

| Command | What it gives |
|---|---|
| `phase` | `phase` (`off`, `prepare`, `tend`, `publish`), `version` (like `v27.1.0`), `friday` (the release Friday), `pr` (the release PR's number, or null), `older` (open release PRs of earlier versions), `remind` (`""`, `"daily"` or `"green"`), `rebase` |
| `stack` | The candidate `stack.json` and which of its four fields change: [upgrade-stack](../upgrade-stack/SKILL.md), step 1 |
| `status --pr <number>` | `head`, `state`, `merged`, the `AKLR-CI` `run` on that head (`url`, `status`, `conclusion`), `jobs` (`aiter-test`, `sglang-test`, `vllm-test`), `green`, `conflict` (the branch does not merge into `main` cleanly), `approvals`, `reviewers` |

- The release week runs Monday to Friday, on Asia/Shanghai dates. Take the version, the Friday and
  the phase from `phase`; do not derive them.
- `green` is true only when `AKLR-CI` concluded success on the PR's current head and all three GPU
  jobs ran and succeeded. Nothing else counts as "CI passed" in this skill.
- Act on `prepare` and `tend` only. `off` is nothing to do. `publish` belongs to the workflow's
  script job, as do `release.py update-branch` (the one rebase onto `main`, on Thursday) and
  `release.py publish`: do not run them.
- A workflow run writes through its safe outputs: one PR opened, pushes to that PR's branch, its
  body replaced, one PR closed, one comment. By hand the same writes go through `git` and `gh`.

## Prepare

When `phase` is `prepare`: this version has had no release PR yet.

1. **Close what it supersedes.** An earlier version's release PR that is still open (`phase`'s
   `older`: label `release`, head `release/<earlier version>`) is closed with one sentence naming
   the version that supersedes it. Its changes are not carried over: this PR starts again from
   `main`. A later version's PR is not this one's to close.
2. **Branch** `release/<version>` from `main` as it is now.
3. **Upgrade the stack** with [upgrade-stack](../upgrade-stack/SKILL.md). When `stack` reports
   nothing changed, there is no upgrade: the PR is still opened and carries `RELEASE-NOTES.md`
   only.
4. **Write the notes.** Add this version's section at the top of `RELEASE-NOTES.md`, as
   [references/release-notes.md](references/release-notes.md) says. The first release PR creates
   the file.
5. **Open the PR** with exactly these, which the script and the workflow recognise:
   - head `release/<version>`, base `main`;
   - title `release: <version>` (this title, not `open-pr`'s Conventional Commits form);
   - labels `release` and `ci:gpu`;
   - ready for review, not a draft: only a ready PR gets its reviewers requested from
     `.github/CODEOWNERS`. The workflow decides this, not the agent: a trial (a run given a day)
     opens its PR as a draft.
6. **Write the body** as `open-pr` asks for the kinds the diff has, with these differences:
   - It stays one PR: do not split kernels, contracts or CI changes out of it.
   - `Scope` lists what changed by directory, and for each entry why this release needs it.
   - CI changes are listed on their own for the code owners
     ([upgrade-stack](../upgrade-stack/SKILL.md), step 8).
   - `Verification` starts as "CI has not finished on this head": no run exists yet. Adding the
     labels restarts `AKLR-CI`, so the run that counts is the latest one on the head.

## Tend

When `phase` is `tend`: the release PR is open. Start from `status`, never from an earlier run's
memory or from the PR's check list.

1. **Read the head's run.** `run` is null or not completed: change nothing on its account, and go to
   the evidence and the reminder. A job that is not `success`: read it with
   [read-validation](../read-validation/SKILL.md) before changing anything.
2. **Fix or demote**, by [upgrade-stack](../upgrade-stack/SKILL.md)'s steps and rules: an interface
   the new stack broke is adapted, a kernel whose schema fails validation on the new baseline is
   demoted to a kernel-less schema. A node's spike or a platform fault is neither: say so on the PR
   and leave the rerun to a person.
3. **Push** the changes to the same PR as new commits. Never force-push; when the push is refused
   because the branch moved, stop, and let the next run start from the new head.
4. **Hand a conflict over.** `conflict` true: the branch could not be rebased on `main`. Resolving
   it rewrites the branch, which this skill does not do: say so on the PR (Reminders, below) and
   leave it to a person. Unresolved by Friday, the PR cannot merge and the period has no release.
5. **Write the evidence** when nothing was changed and the head's run has completed (below).
6. **Remind** when `remind` is not empty (below).

## Evidence

What the body says this PR passed is the completed `AKLR-CI` run on its current head, and nothing
else: no local run, no run of an earlier head, no run still in progress.

- Write the run's URL, the head commit, and each of `aiter-test`, `sglang-test` and `vllm-test`
  with its result, as `status` reports them.
- When the head moves (a push, the Thursday rebase), mark the evidence in the body as out of date,
  naming the head it was for, and rewrite it when the new head's run completes.
- A demoted kernel is no longer on the final head. Its failing measurement comes from the last run
  that measured it: give that run's URL and head beside the numbers
  ([upgrade-stack](../upgrade-stack/SKILL.md), step 10).
- Updating the body replaces all of it: carry every existing section over, changed or not.

## Reminders

One comment per run, and only when `remind` says so. The first line is fixed: the script finds
today's reminder by it, so write it exactly, with nothing before it.

| `remind` | When | First line |
|---|---|---|
| `daily` | Wednesday and Thursday, once a day | `Release <version>: review reminder <YYYY-MM-DD>`, the date today in Asia/Shanghai |
| `green` | The final head's CI turned green (Thursday or Friday) | `Release <version>: CI is green on <first 12 characters of the head commit>` |
| `""` | Any other run | No reminder |

After the first line:

- The head commit, the run's URL and state, and what is still missing before the release.
- Each login in `status`'s `reviewers`, mentioned with `@`, those who already reviewed included:
  someone still has to merge. When the list is empty, post anyway and say that nobody was requested
  to review.
- Ask for approval only when `green` is true: ask them to approve and merge before Friday 10:00
  Beijing time. Otherwise name the job that is red or still running, and do not ask for approval.
  A `green` reminder is posted only with `green` true.
- What the release cannot do itself and hands to a person: a change under `aklr/core/runtime/`
  that the upgrade needs (which files, what change, why there is no way around it), a branch that
  conflicts with `main`, a job to rerun.

When there is something to hand over and `remind` is empty, post it as a note by itself, with a
first line that is neither of the two above. With both in one run, write one comment: the
reminder's first line, then the hand-over.

## Scope of the change

The release may change any file, CI's own included, but only what this release needs: the
adaptations, demotions and documents the stack upgrade brings, and `RELEASE-NOTES.md`. A
refactoring on the way, an unrelated fix or a reformatting goes in another PR. The body's `Scope`
is the check: an entry with no reason tied to this release does not belong.

## Boundary

- Do not merge, approve, tag or publish, and do not create the GitHub Release. Approval and merge
  by a code owner are the sign-off; there is no other confirmation step.
- Do not edit anything under `aklr/core/runtime/`. When the release cannot be done without it,
  stop before editing and ask a code owner on the PR, as the repository's `AGENTS.md` says: in the
  body when opening the PR, in a comment after.
- Do not change or call `qualify-downstream`.
- Do not claim a job passed that is pending, cancelled or did not run.
- Publishing to PyPI is not done yet: the release is the tag, the GitHub Release and its wheel.

## Completion

Report the version and the phase acted on, the PR's URL and head, the state of the head's run and
of each GPU job, what was pushed, which kernels were demoted, the comment posted (its first line),
and what was handed to a person.
