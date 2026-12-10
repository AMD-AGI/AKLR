---
name: release
description: Open and update AKLR's fortnightly release pull request - open `release/<version>` from `main` with the version's section of `RELEASE-NOTES.md` and nothing else, act on the CI of its current head, write that head's evidence into the body, and tell the reviewers once when it is green. Also the patch release, from `main` or by hand from the latest tag. Use in the fortnightly-release workflow, and when a person releases AKLR by hand or asks what the release PR still needs. It never merges, tags or publishes.
---

# Release AKLR

A release is one pull request that holds this version's section of `RELEASE-NOTES.md` and nothing
else: it ships what `main` already holds. The stack upgrade is a pull request of its own
([upgrade-stack](../upgrade-stack/SKILL.md)). Code owners sign a release by approving and merging
its pull request, and the merge publishes: `.github/workflows/fortnightly-release-publish.yml`, a script with no
model, runs `release.py publish --pr` and tags the merge commit, builds the wheel and creates the
GitHub Release. The publish reads no CI: what keeps a red release PR from being merged is `main`'s
required checks. This skill is everything before the merge: the PR, its notes and its evidence.

## Required Context

Read [open-pr](../open-pr/SKILL.md) (the body and its evidence),
[read-validation](../read-validation/SKILL.md) (what a red GPU job means) and
[references/release-notes.md](references/release-notes.md) (the section of `RELEASE-NOTES.md`).

## Inputs

`python3 harness/automations/shepherd/scripts/release.py <command>` prints one JSON object, reads
only, and needs `gh` logged in. A workflow run has already run it and hands over the same objects
as `/tmp/gh-aw/agent/release/phase.json` and `status.json`: read those there; run the commands when
releasing by hand.

A workflow run has no `gh`. Beside those two files it is handed `body.md`, the PR's body as it is
now, and, when the head's run completed without `green`, what that run left: `failed-steps.log`,
the log of every step that failed, and `artifacts/`, the run's unit test logs and validation
reports, one folder for each artifact. By hand: `gh run view <the run's id> --log-failed` and
`gh run download <the run's id>`.

| Command | What it gives |
|---|---|
| `release-phase` | `phase` (`off`: nothing to do; `open`: open the release PR; `update`: the release PR is open, act on its head), `version` (like `v26.12.0`), `date` (the release day), `pr` (the release PR's number, or null), `superseded` (open release PRs this one replaces), `announce_green` (true when the green notification is due), `reason` |
| `status --pr <number>` | `head`, the `AKLR-CI` `run` on that head (`url`, `status`, `conclusion`), `jobs` (`aiter-test`, `sglang-test`, `vllm-test`), `green`, `conflict` (the branch does not merge into `main` cleanly), `behind` (commits on `main` the head lacks), `reviewers` (the logins GitHub asked to review) |

- The version is `v<yy>.<m>.<n>`: the two-digit year and the month, not zero-padded, of the release
  day in Beijing, and `<n>` the number of releases that month before it, from 0. Regular and patch
  releases share the count: 2026-12-18 is `v26.12.0`, 2027-01-01 `v27.1.0`, 2027-01-15 `v27.1.1`,
  and a patch between the last two takes `v27.1.1` and moves the regular release to `v27.1.2`.
  The version is fixed when the PR is opened. Take it and the date from `release-phase`; never
  derive them.
- `green` is true only when `AKLR-CI` concluded success on the PR's current head and all three GPU
  jobs ran and succeeded. Nothing else counts as "CI passed" in this skill.
- `off` is nothing to do; `reason` says why. Publishing belongs
  to `fortnightly-release-publish.yml`: do not run `release.py publish`.
- A workflow run writes through its safe outputs: one PR opened, pushes to that PR's branch, its
  body replaced, the PRs it replaces closed, and one comment, which is the green notification and
  nothing else. By hand the same writes go through `git` and `gh`.

## Open

When `phase` is `open`: no release PR is open, or those `superseded` lists are replaced.

1. **Close what it replaces.** Each release PR `superseded` lists (normally one: two are not meant to
   be open at once) is closed with one sentence naming the version that replaces it. A release PR
   still open when the next period's is due to open is closed this way, and its version is not
   published.
2. **Branch** `release/<version>` from `main` as it is now.
3. **Write the notes.** Add this version's section at the top of `RELEASE-NOTES.md`, as
   [references/release-notes.md](references/release-notes.md) says. The first release PR creates
   the file. Change no other file, and commit it on that branch.
4. **Open the PR** with exactly these, which the scripts and the workflows recognise:
   - head `release/<version>`, base `main`;
   - title `release: <version>` (this title, not `open-pr`'s Conventional Commits form);
   - labels `release` and `ci:gpu`: `release` makes `AKLR-CI` validate every schema, since a PR
     that changes only the notes would otherwise validate none, and `ci:gpu` starts the GPU jobs.
     `code-lint` fails a PR labeled `release` that lacks `ci:gpu` or changes any file but
     `RELEASE-NOTES.md`;
   - ready for review, not a draft: only a ready PR gets its reviewers requested from
     `.github/CODEOWNERS`. The workflow decides this, not the agent: a trial opens its PR as a
     draft. Merging any release PR publishes it, so a trial's PR is closed, never merged.
5. **Write the body** as `open-pr` asks for a document change, with these differences:
   - `Scope` says what the release holds: the range of `main` it ships, from the previous tag (or
     the start, for the first release) to the branch's head, and the notes as the one file changed.
   - `Verification` starts as "CI has not finished on this head": no run exists yet. Adding the
     labels restarts `AKLR-CI`, so the run that counts is the latest one on the head that was not
     cancelled: the label events start several runs at once and all but one are cancelled.

## Update

When `phase` is `update`: the release PR is open. Start from `status`, never from an earlier run's
memory or from the PR's check list.

1. **Read the head's run.** `run` is null or not completed: change nothing on its account, and go to
   the evidence.
2. **Green**: write the evidence (below) and, when `announce_green` is true, post the notification
   (below).
3. **Red**: the release PR holds no code, so the fault is on `main`. Read the job that is not `success` with
   [read-validation](../read-validation/SKILL.md), then say in the body, under its own heading,
   which job failed and why, and that the fix goes to `main` through a normal pull request. Post
   no comment for it, and change nothing else here: no fix, no demotion, no rerun. The one
   exception is a run that failed before any GPU job ran: `failed-steps.log` then shows
   `code-lint` failed at its step `Hold a release PR to its notes`, and the fault is in this PR.
   It changes a file other than the notes, which goes to `main` in a pull request of its own, or
   it lacks `ci:gpu`, which a person adds. Say which in the body, under its own heading.
4. **Merge `main` into the branch** only when `conflict` is true, or when the fix a red job needs
   has landed on `main` (`behind` is not 0 and those commits hold it): a merge starts a full GPU
   run again. Merge, never rebase, amend or force-push, and resolve what conflicts. Then bring the notes up
   to what the merge brought, and push both as new commits, in one push. When the push is refused because the branch moved, stop, and let the next
   run start from the new head.
5. **Write the evidence** when the head's run has completed (below).

A person can do step 4 with "Update branch" on the PR. Nothing starts a run when a fix lands on
`main`: after it lands, a person starts one with `gh workflow run fortnightly-release.lock.yml`, and that run
updates the PR.

## Evidence

What the body says this PR passed is the completed `AKLR-CI` run on its current head, and nothing
else: no local run, no run of an earlier head, no run still in progress.

- Write the run's URL, the head commit, and each of `aiter-test`, `sglang-test` and `vllm-test`
  with its result, as `status` reports them.
- When the head moves (a merge of `main`), mark the evidence in the body as out of date, naming
  the head it was for, and rewrite it when the new head's run completes.
- Updating the body replaces all of it: carry every existing section over, changed or not.

## Notification

Exactly two notifications exist. GitHub requests the code owners' review when the PR opens. The
bot comments once when the final head's CI is green: `announce_green` is true. There is no reminder by
date, and no other comment: a red run, a conflict that could not be resolved and anything handed to a person are
written in the body, each under its own heading.

The comment's first line is fixed, and the script finds the comment by it, so write it exactly,
with nothing before it:

`Release <version>: CI is green on <first 12 characters of the head commit>`

After the first line: the run's URL, then each login in `status`'s `reviewers`, mentioned with `@`
and asked to approve and merge. When the list is empty, post
anyway and say that nobody was requested to review. Post it only with `green` true.

## Patch releases

Only the latest release is patched.

**From `main`**, the usual path:

1. The fix lands on `main` first, through a normal pull request.
2. A person runs `gh workflow run fortnightly-release.lock.yml -f open=true`. On any day when no release PR is
   open, `release-phase` answers `open` with today as the date, and the run opens a release PR as in
   Open. When one is open, the run opens nothing and `reason` names it; the fix reaches that PR
   by merging `main` into it (Update, step 4).
3. Merging it publishes, as for any release. Its version is the month's next number, and the
   regular release after it takes the one after.

**By hand from the latest tag**, only when `main` holds changes that must not ship. Nothing
automates this path, and `fortnightly-release-publish.yml` does not cover it: a code owner runs each step.

0. Close the open release PR first, when there is one: it was given the month's next number, the
   one this patch takes, and could not be published after it.
1. Branch from the latest tag: `git switch -c <branch> <latest tag>`, under a name outside
   `release/` and `upgrade-stack/`.
2. Cherry-pick the fix's commits from `main`: `git cherry-pick -x <commit>...`.
3. Push the branch and run `AKLR-CI` on it: `gh workflow run ci.yaml --ref <branch>`. `AKLR-CI`
   does not run on pull requests into a branch other than `main`; a manual run validates every
   schema and runs the GPU jobs.
4. When that run is green (success, all three GPU jobs success), tag the branch's head with the
   month's next number: `git tag <version> <head>` and `git push origin <version>`.
5. Build the wheel from the tag, in a clean checkout of it: `python -m build --wheel`. The wheel's
   version comes from the tag.
6. Write the version's section as [references/release-notes.md](references/release-notes.md) says,
   and create the GitHub Release from it: `gh release create <version> <wheel> --title <version>
   --notes-file <the section>`.
7. Add the version's section to `RELEASE-NOTES.md` on `main` through a normal pull request.

## Boundary

- Do not merge, approve, tag or publish, and do not create the GitHub Release. Approval and merge
  by a code owner are the sign-off and the publish; there is no other confirmation step. The one
  exception is the patch by hand from a tag, which a code owner runs, not this skill.
- The release PR changes `RELEASE-NOTES.md` only, besides what a merge of `main` brings. A fix, a
  demotion or a stack upgrade goes to `main` in a pull request of its own.
- Do not change or call `qualify-downstream`.
- Do not claim a job passed that is pending, cancelled or did not run.
- Publishing to PyPI is not done yet: the release is the tag, the GitHub Release and its wheel.

## Completion

Report the version and the phase acted on, the PR's URL and head, the state of the head's run and
of each GPU job, what was pushed (the notes, a merge of `main`), the PR closed, and the comment
posted (its first line).
