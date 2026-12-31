---
name: release
description: Release AKLR - what a release is (a commit of `main` that a full ci run found green, published as a GitHub Release with that commit's wheel, source distribution and notes), how a version is numbered, how the notes are written from the code diff and the speedups in the results files of that commit, and how the latest release is patched. Use when writing or reviewing a release's notes, when a person releases AKLR or asks what a release still needs, or when the latest release needs a patch. It never approves, tags or publishes.
---

# Release AKLR

A release is a commit of `main` that a full `ci` run found green, published as a GitHub Release
with that commit's wheel, its source distribution and `SHA256SUMS`, the digests of both. Nothing is
committed for it: there is no release pull request and no notes file in the repository. The stack
upgrade is a pull request of its own
([upgrade-stack](../upgrade-stack/SKILL.md)), and a release ships whatever stack `main` holds.

A release has four parts, in this order. This skill writes the third:

1. **A validated commit.** A full `ci` run is green on a commit of `main`. A run started by hand on `main`, with its
   default `kernels`, is a full one: it evaluates every kernel that has no results of its code of now, on every GPU
   model. `ci` then writes the new results back in commits of their own. The release is the validated commit with those
   that follow it directly.
2. **A draft.** A draft GitHub Release targets that commit and holds the wheel and the source
   distribution built from it, and `SHA256SUMS`. The wheel is checked before it is drafted: it
   holds every file the commit tracks under `aklr/`, and installed alone into a clean
   environment it imports, reports the release's version and is found under the entry points of
   SGLang, vLLM and aiter. It holds no kernels compiled ahead: those work only with the libraries of one image, so
   each kernel compiles when it is first called. A file CI built carries a build provenance attestation:
   `gh attestation verify <file> --repo <owner>/<repo>` confirms a downloaded file is the one the
   repository's workflow built.
3. **Notes.** The notes are written into the draft.
4. **Approval.** A person reads the draft and approves it. Publishing the draft is what creates
   the tag, on that commit.

## Required Context

Read [references/release-notes.md](references/release-notes.md) (how the notes are found and
written) and [aklr/core/README.md](../../../aklr/core/README.md) section 4 (when the runtime uses a kernel).

## Inputs

Writing a release's notes takes these. Whoever asks for the notes gives them; by hand, find them
as the last column says.

| Input | What it is | By hand |
|---|---|---|
| `version` | The version to release, like `v26.12.0` | The draft release's tag |
| `commit` | The commit of `main` the release ships (A release has four parts, step 1) | The draft release's target |
| `previous` | The newest version tag, or none for the first release | `git tag --list 'v*' --sort=-v:refname` |
| `run` | The green `ci` run: its URL, and the result of each of `aiter / speed`, `sglang / speed` and `vllm / speed` | `gh run list --workflow ci.yaml --event workflow_dispatch --commit <the validated commit>` |
| Measured performance | What `ci` measured of the kernels of `commit`, from their results files | `python3 harness/automations/shepherd/scripts/release.py perf --commit <commit> --previous <previous>`, where AKLR is installed |
| GitHub's generated notes | The pull requests merged in `<previous>..<commit>` with their authors, and who contributed for the first time | `gh api repos/<owner>/<repo>/releases/generate-notes -f tag_name=<version> -f target_commitish=<commit> -f previous_tag_name=<previous>`, which takes write access |

- The version is `v<yy>.<m>.<n>`: the two-digit year and the month, not zero-padded, of the day in
  Beijing the draft is made, and `<n>` the number of releases that month before it, from 0. Regular
  and patch releases share the count: a draft made on 2026-12-17 is `v26.12.0`, on 2026-12-31
  `v26.12.1`, on 2027-01-14 `v27.1.0`, and a patch between the last two takes `v27.1.0` and moves
  the regular release to `v27.1.1`. Take the version the draft carries; never derive another.
- Green means `ci` concluded success, and each plugin's `speed` succeeded, or was skipped because all its kernels had
  results. Nothing else counts as "CI passed" in this skill. Such a run does not see a change to `aklr/core/`,
  `aklr/evaluation/` or `stack.json` (docs/ci.md, section 5.2): the run of the push that made it evaluated the kernels.
- What the release holds is `<previous>..<commit>`. `main` may have moved on since: name `commit`,
  never `HEAD`.

## Notes

The draft release of `version` exists, with its files, and its body is where the notes go.

1. **Find what changed** in `<previous>..<commit>`, the code diff first and the commit log second,
   as [references/release-notes.md](references/release-notes.md) says.
2. **Take the numbers from the results files**, by the measured performance: `ci` alone writes them. Never a local
   measurement. The green run's URL is the evidence the notes link to. The kernels added and withdrawn are what
   `<previous>..<commit>` adds and deletes.
3. **Write the notes into the draft**, all of them, in one write that replaces its body:
   `gh release edit <version> --notes-file <file>`, or the write its caller gives for it.
4. **After writing by hand, add the authors**; the release workflow does it itself. Save the `body`
   that `gh api repos/{owner}/{repo}/releases/generate-notes` returns for `tag_name`,
   `target_commitish` and `previous_tag_name`, and run
   `python3 harness/automations/shepherd/scripts/release.py credits --release <the draft's id>
   --commit <commit> --version <version> --generated-notes <file>`.

Notes that cannot be written in full are not written: say why, and leave the draft's body as it is.

## Patch releases

Only the latest release is patched.

**From `main`**, the usual path:

1. The fix lands on `main` first, through a normal pull request.
2. `main` is released again as any release is: validated in full, drafted, its notes written,
   approved.
3. Its version is the month's next number, and the regular release after it takes the one after.

**By hand from the latest tag**, only when `main` holds changes that must not ship. Nothing
automates this path: a code owner runs each step.

1. Delete the draft release that is waiting, when there is one: it was given the month's next
   number, the one this patch takes.
2. Branch from the latest tag: `git switch -c <branch> <latest tag>`, under a name outside
   `upgrade-stack/`.
3. Cherry-pick the fix's commits from `main`: `git cherry-pick -x <commit>...`.
4. Push the branch and run `ci` on it: `gh workflow run ci.yaml --ref <branch>`. It writes no results back outside
   `main`, so a kernel whose code the fix changes has none in the patch, and the runtime does not use it.
5. When that run is green, tag the branch's head with the
   month's next number: `git tag <version> <head>` and `git push origin <version>`.
6. Build the wheel and the source distribution from the tag, in a clean checkout of it:
   `python -m build`. Their version comes from the tag. Install the wheel alone into a new virtual
   environment (`pip install --no-deps <wheel>`) and see that `import aklr` works there and
   `importlib.metadata.version("aklr")` is the version.
7. List both files' digests, in the folder that holds them: `sha256sum <wheel> <sdist> > SHA256SUMS`.
8. Write the notes as [references/release-notes.md](references/release-notes.md) says, and
   draft the GitHub Release from them: `gh release create <version> <wheel> <sdist> SHA256SUMS
   --draft --target <head> --title <version> --notes-file <the notes>`. Files built by hand carry
   no attestation: say so in the notes. Add the authors (step 4 of Notes), then publish it:
   `gh release edit <version> --draft=false`.

## Boundary

- Do not approve, tag or publish, and do not create or delete a GitHub Release: writing the notes
  changes a draft's body and nothing else, and a person approves a release. The one exception is
  the patch by hand from a tag, which a code owner runs, not this skill.
- A release changes no file of the repository. A fix, a withdrawn kernel or a stack upgrade goes to `main`
  in a pull request of its own, and the release is validated again after it.
- Do not claim a job passed that is pending, cancelled or did not run.
- Publishing to PyPI is not done yet: the release is the tag, the GitHub Release and its files.

## Completion

Report the version, the commit and the previous tag, the green run's URL and each plugin's result,
and that the notes were written into the draft (or why they were not).
