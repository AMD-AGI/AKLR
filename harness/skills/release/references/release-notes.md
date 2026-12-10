# Writing a Release's Notes

The notes of a version are the body of its GitHub Release, and they are written straight into the
draft release: no file in the repository holds them. A person may edit the draft before approving
it; nothing else rewrites it, so what the draft says is what users read.

Sources this page is adapted from:

- obra/superpowers' release notes, for the style: behaviour first, then the measured numbers.
- github/awesome-copilot's `github-release` skill, for the procedure: the code diff first, the
  commit log second.
- gh-aw's release workflow pattern (`.github/aw/release-workflow.md`), for Highlights a reader
  takes in within 30 seconds.

`version`, `commit`, `previous` and `run` below are the release's inputs
([the skill's Inputs](../SKILL.md#inputs)): the version, the commit it ships, the newest version tag
before it, and the green `AKLR-CI` run on that commit, with its validation reports.

## Find what changed

1. **The previous release** is `previous`, the newest version tag. The release holds
   `<previous>..<commit>`.
2. **The code diff is the primary source**: `git diff --stat <previous>..<commit> -- aklr stack.json`,
   then read the files that define what a user meets: `stack.json`, the routes and their `versions`
   under `aklr/plugins/sglang/` and `aklr/plugins/vllm/`, the provider under
   `aklr/plugins/aiter/provider/`, and `aklr/core/platform/env.py`. For kernels,
   `git diff --name-status <previous>..<commit> -- aklr/plugins` lists the schema files added and
   deleted.
3. **The commit log is secondary**: `git log --oneline --no-merges <previous>..<commit>` gives
   intent, the PR numbers and the authors. Where a commit message and the diff disagree, write what
   the diff does.
4. **The first release has no previous tag** (there is no `previous`): describe what AKLR contains at
   `commit` (the stack it supports, the engines and routes, the ops and how many kernels serve them)
   instead of a change.

## Sections

In this order, with no heading above them: the release's title is its version. Leave out a
section with nothing to say; do not write "None".

1. **Opening paragraph**, no heading: two or three plain sentences on what this release changes
   for someone serving a model with AKLR.
2. **`### Highlights`**: three to five bullets, readable in 30 seconds. Each is a change a user
   notices, with its number where it has one.
3. **`### Breaking changes and upgrading`**: the stack before and after (SGLang, vLLM and aiter:
   version, image tag, aiter commit), filled from `stack.json` at `previous` and at `commit`, and
   present only when a stack upgrade PR was merged in between; the engine versions no longer
   declared, anything a user must change (an environment variable, a flag, an import), and what
   now falls back to the engine's own code.
4. **`### Kernels`**: the kernels added and the kernels withdrawn, one line or table row each.
   Added: the op, the shape or model, the measured speedup range over the baseline, the link to the
   CI run or PR that measured it. Withdrawn: the same, with the measurement that withdrew it and
   its threshold, and whether its workloads stay as a kernel-less schema.
5. **`### Fixes`**: wrong results, crashes and regressions fixed, each by its symptom.
6. **`### Known issues`**: what a user can run into in this version, and the way around it.
7. **`### Pull requests and thanks`**: the PR numbers behind the notes, and the people who
   reported or contributed.
8. **The last line**, always, with the repository's own owner and name:
   `**Full Changelog**: https://github.com/<owner>/<repo>/compare/<previous>...<version>`. For the
   first release, which has no previous tag: `https://github.com/<owner>/<repo>/commits/<version>`.

A patch release stays short: the opening paragraph, `### Fixes`, `### Pull requests and thanks` and
the last line. Add another section only when the patch changes what it covers.

```markdown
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

**Full Changelog**: https://github.com/<owner>/<repo>/compare/v26.12.1...v27.1.0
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
- **Installing is the GitHub Release's wheel.** Where the notes say how to install, they say to
  download the wheel attached to this release and install that file. They never write
  `pip install aklr`, which installs from an index AKLR is not on.
- **Short sentences, plain words, no emoji.** A reader should finish Highlights knowing whether to
  upgrade.
