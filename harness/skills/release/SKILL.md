---
name: release
description: Release AKLR - what a fortnightly release is (a full AKLR-CI run green on a commit of `main`, a draft GitHub Release with that commit's wheel, its notes, and a required reviewer's approval that publishes it), how its notes are written into the draft, and how a person approves, rejects, patches or tries one. Use in the fortnightly-release workflow to write a draft release's notes, and when a person releases AKLR, asks what a release still needs, or patches the latest release. It never approves, tags or publishes.
---

# Release AKLR

A release is a commit of `main` that a full `AKLR-CI` run found green, published as a GitHub Release
with that commit's wheel. Nothing is committed for it: there is no release pull request and no notes
file in the repository. The stack upgrade is a pull request of its own
([upgrade-stack](../upgrade-stack/SKILL.md)), and a release ships whatever stack `main` holds.

The `fortnightly-release` workflow does it in four steps, and only the third has a model:

1. **Validate.** On the day before a release day, or when a person asks, a job starts `AKLR-CI` on
   `main` as a manual run: such a run validates every schema and runs the three GPU jobs.
2. **Draft.** When the run ends green, a job builds the wheel of the commit it validated and creates
   a draft GitHub Release for it. A run that is not green drafts nothing: a job opens one issue
   labeled `release` that names the failed jobs.
3. **Notes.** The agent writes the notes into the draft. This is the skill's part.
4. **Approve.** The `publish` job waits in the environment `release-approval` until a required reviewer
   approves it. Approving publishes the draft, and GitHub tags the commit.

## Required Context

Read [references/release-notes.md](references/release-notes.md) (how the notes are found and
written) and, to read a validation report, [read-validation](../read-validation/SKILL.md).

## Inputs

`python3 harness/automations/shepherd/scripts/release.py release-phase` prints one JSON object,
reads only, and needs `gh` logged in. A workflow run has already run it and hands the object over as
`/tmp/gh-aw/agent/release/phase.json`, with the validation reports of the green run under
`artifacts/`, one folder for each artifact. A workflow run has no `gh`. By hand:
`gh run download <the run's id>`.

| Field | What it is |
|---|---|
| `phase` | `off`: nothing to do. `validate`: no full `AKLR-CI` run is green on the head of `main`, so one is started. `report`: the run that was started is not green. `draft`: it is green, and `commit` is released |
| `version` | The version to release, like `v26.12.0` |
| `commit` | The commit of `main` the run validated: what the release ships |
| `previous` | The newest version tag, or null for the first release |
| `run` | The `AKLR-CI` run: `id`, `url`, `status`, `conclusion` |
| `jobs` | `aiter-test`, `sglang-test` and `vllm-test`, each with its result |
| `reason` | Why the phase is what it is |

- The version is `v<yy>.<m>.<n>`: the two-digit year and the month, not zero-padded, of the release
  day in Beijing, and `<n>` the number of releases that month before it, from 0. Regular and patch
  releases share the count: 2026-12-18 is `v26.12.0`, 2027-01-01 `v27.1.0`, 2027-01-15 `v27.1.1`,
  and a patch between the last two takes `v27.1.1` and moves the regular release to `v27.1.2`.
  Take the version from `phase.json`; never derive it.
- Green means `AKLR-CI` concluded success on `commit` and all three GPU jobs ran and succeeded.
  Nothing else counts as "CI passed" in this skill.
- What the release holds is `<previous>..<commit>`. `main` may have moved on since: name `commit`,
  never `HEAD`.

## Notes

When `phase` is `draft`: the draft release of `version` exists, with the wheel and a placeholder
where its notes go.

1. **Find what changed** in `<previous>..<commit>`, the code diff first and the commit log second,
   as [references/release-notes.md](references/release-notes.md) says.
2. **Take the numbers from the green run**: `run.url` is the evidence the notes link to, and
   `artifacts/` holds its validation reports. A speedup is what CI wrote into a schema file or what
   those reports hold, never a local measurement.
3. **Write the notes into the draft**, all of them, in one write: the workflow's `update_release`
   safe output with `tag` (the `version`), `operation` `replace` and `body`. By hand:
   `gh release edit <version> --notes-file <file>`.

A run that cannot write the notes writes nothing and says why. The draft then keeps its placeholder,
and `release.py publish` refuses a draft whose notes are the placeholder.

## Approval

A person does this, never the agent.

1. Read the draft on the repository's Releases page, and edit its notes there when they need it.
   Leave the tag and the target as they are: the publish checks both.
2. In the workflow run, open "Review deployments" and approve `release-approval`. The `publish` job then
   publishes the draft, and GitHub creates the tag `version` on `commit`.
3. To turn a release down, reject the deployment and delete the draft. A draft left behind is
   deleted when the next release is drafted.

The environment `release-approval` and its required reviewers are set under Settings → Environments by a
repository admin. `release.py publish` refuses to publish when the environment has no required
reviewer, because then nobody approved.

## Patch releases

Only the latest release is patched.

**From `main`**, the usual path:

1. The fix lands on `main` first, through a normal pull request.
2. A person runs `gh workflow run fortnightly-release.lock.yml -f now=true`. On any day,
   `release-phase` answers `validate` for the head of `main`, or `draft` when a full `AKLR-CI` run
   is already green on it, and the release goes on as above.
3. Its version is the month's next number, and the regular release after it takes the one after.

**By hand from the latest tag**, only when `main` holds changes that must not ship. Nothing
automates this path: a code owner runs each step.

1. Delete the draft release that is waiting, when there is one: it was given the month's next
   number, the one this patch takes.
2. Branch from the latest tag: `git switch -c <branch> <latest tag>`, under a name outside
   `upgrade-stack/`.
3. Cherry-pick the fix's commits from `main`: `git cherry-pick -x <commit>...`.
4. Push the branch and run `AKLR-CI` on it: `gh workflow run ci.yaml --ref <branch>`. `AKLR-CI`
   does not run on pull requests into a branch other than `main`; a manual run validates every
   schema and runs the GPU jobs.
5. When that run is green (success, all three GPU jobs success), tag the branch's head with the
   month's next number: `git tag <version> <head>` and `git push origin <version>`.
6. Build the wheel from the tag, in a clean checkout of it: `python -m build --wheel`. The wheel's
   version comes from the tag.
7. Write the notes as [references/release-notes.md](references/release-notes.md) says, and create
   the GitHub Release from them: `gh release create <version> <wheel> --title <version>
   --notes-file <the notes>`.

## Trial

`gh workflow run fortnightly-release.lock.yml -f now=true -f trial=true` starts no `AKLR-CI` run and
never reaches `publish`. When a full `AKLR-CI` run is green on the head of `main` it drafts the
release and writes its notes; otherwise it ends, and `reason` says what is missing. Delete a trial's
draft afterwards.

## Boundary

- Do not approve, tag or publish, and do not create or delete a GitHub Release: the draft is the
  `draft` job's and the publish is the reviewer's. The one exception is the patch by hand from a
  tag, which a code owner runs, not this skill.
- A release changes no file of the repository. A fix, a demotion or a stack upgrade goes to `main`
  in a pull request of its own, and the release is validated again after it.
- Do not change or call `qualify-downstream`.
- Do not claim a job passed that is pending, cancelled or did not run.
- Publishing to PyPI is not done yet: the release is the tag, the GitHub Release and its wheel.

## Completion

Report the version, the commit and the previous tag, the green run's URL and each GPU job's result,
and that the notes were written into the draft (or why they were not).
