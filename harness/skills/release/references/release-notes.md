# Writing a Section of `RELEASE-NOTES.md`

`RELEASE-NOTES.md`, at the repository root, has one section per released version, newest first.
The release PR adds the section; when the PR is merged, the publish script makes the section, as
written at the merge commit, the body of the GitHub Release (`release.py notes --version <version>`
prints it the same way). Nothing rewrites it on the way, so what is in the PR is what users read.

Sources this page is adapted from:

- obra/superpowers' `RELEASE-NOTES.md`, for the style: behaviour first, then the measured numbers.
- github/awesome-copilot's `github-release` skill, for the procedure: the code diff first, the
  commit log second.
- gh-aw's release workflow pattern (`.github/aw/release-workflow.md`), for Highlights a reader
  takes in within 30 seconds.

## Heading

`## <version> (<date>)`: `version` and `date` from `release.py phase`. For example
`## v26.12.0 (2026-12-18)` or `## v27.1.0 (2027-01-01)`. The script finds the section by this
heading: no other text on the line, and one section per version.

## Find what changed

1. **The previous release** is the newest version tag: `git tag --list 'v*' --sort=-version:refname`.
2. **The code diff is the primary source.** From that tag to `main`, which is the release
   branch's head: `git diff --stat <tag>..HEAD -- aklr stack.json`, then read the files that
   define what a user meets: `stack.json`, the routes and their `versions` under
   `aklr/plugins/sglang/` and `aklr/plugins/vllm/`, the provider under
   `aklr/plugins/aiter/provider/`, and `aklr/core/platform/env.py`. For kernels,
   `git diff --name-status <tag>..HEAD -- aklr/plugins` lists the schema files added and deleted.
3. **The commit log is secondary**: `git log --oneline --no-merges <tag>..HEAD` gives intent and
   the PR numbers. Where a commit message and the diff disagree, write what the diff does.
4. **The first release has no previous tag**: describe what AKLR contains now (the stack it
   supports, the engines and routes, the ops and how many kernels serve them) instead of a change.
5. **A version that was not released.** When `RELEASE-NOTES.md` has a section whose version has no
   tag, that release was skipped (its pull request was merged on a head that was not green). Fold
   its content into this version's section and delete its heading: its changes ship now, under this
   version. It usually is this same version, since a version with no tag is given out again: then
   rewrite that section in place, with the `date` `phase` gives, instead of adding a second one.

## Sections

In this order. Leave out a section with nothing to say; do not write "None".

1. **Opening paragraph**, no heading: two or three plain sentences on what this release changes
   for someone serving a model with AKLR.
2. **`### Highlights`**: three to five bullets, readable in 30 seconds. Each is a change a user
   notices, with its number where it has one.
3. **`### Breaking changes and upgrading`**: the stack before and after (SGLang, vLLM and aiter:
   version, image tag, aiter commit), filled from `stack.json` at the tag and at the head, and
   present only when a stack upgrade PR was merged in between; the engine versions no longer
   declared, anything a user must change (an environment variable, a flag, an import), and what
   now falls back to the engine's own code.
4. **`### Kernels`**: the kernels added and the kernels withdrawn, one line or table row each.
   Added: the op, the shape or model, the measured speedup range over the baseline, the link to the
   CI run or PR that measured it. Withdrawn: the same, with the measurement that withdrew it and
   its threshold, and whether its workloads stay as a kernel-less schema.
5. **`### Fixes`**: wrong results, crashes and regressions fixed, each by its symptom.
6. **`### Known issues`**: what a user can run into in this version, and the way around it.
7. **`### Pull requests and thanks`**: the PR numbers behind the section, and the people who
   reported or contributed.

```markdown
## v27.1.0 (2027-01-01)

<What this release changes for someone serving a model with AKLR, in two or three sentences.>

### Highlights

- **<The behaviour that changed.>** <The evidence: a measured number and where it was measured.> (#<PR>)

### Breaking changes and upgrading

| | Before | After |
|---|---|---|
| SGLang | | |
| vLLM | | |
| aiter | | |

- **<What no longer works as before.>** <What to do instead.> (#<PR>)

### Kernels

| Kernel | Change | Speedup over the baseline | Measured by |
|---|---|---|---|
| <op, shape or model> | added | <lowest> – <highest> | <CI run or PR link> |
| <op, shape or model> | withdrawn | <best>, under <threshold> | <CI run link> |

### Fixes

- **<The symptom, as a user saw it.>** <The cause in a clause.> (#<PR>)

### Known issues

- **<What happens, and when.>** <The way around it.>

### Pull requests and thanks

#<PR>, #<PR>. Thanks to @<login> for <what>.
```

## Rules

- **Behaviour first, evidence second.** Each entry opens with what now behaves differently, in
  bold where it helps scanning, then gives the evidence. "Qwen3-MoE's router and experts run as one
  op" is an entry; "refactor moe_blocks" is not.
- **Only numbers CI measured.** A speedup comes from the `speedup` CI wrote into the schema file or
  from a validation report of an `AKLR-CI` run, with the link. No local measurement, no estimate,
  no number from a PR description that its CI did not confirm. A range is lowest – highest over
  the workloads, as measured.
- **Say what it was measured against**: the baseline (aiter at the stack's commit, or the engine's
  own code) and the GPU.
- **Write for a user of AKLR**, not for a reviewer of the diff: no file-by-file account, no
  internal renames, no test or CI changes unless a user is affected.
- **Do not announce what is not there.** Publishing to PyPI is not done yet: the notes point to
  the GitHub Release's wheel, never to `pip install` from PyPI.
- **Short sentences, plain words, no emoji.** A reader should finish Highlights knowing whether to
  upgrade.
