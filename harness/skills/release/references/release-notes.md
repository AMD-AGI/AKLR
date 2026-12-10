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
before it, and the green `AKLR-CI` run on that commit, with its validation reports. Two more inputs
come with them: the performance comparison, which is the answer of `release.py perf-diff`, and
GitHub's generated notes.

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

## Find what got faster

The performance comparison holds what CI measured at `commit` and at `previous`. It reads the
`site-data` branch, where CI publishes its measurements, and the green run's validation reports;
nothing in it is computed from a local run.

- **`models`** has one entry for each model, target and engine CI measures end to end. `after` is
  the newest complete run on `commit` or an ancestor of it, `before` the same for `previous`. Each
  holds the geomean of throughput and of interactivity with AKLR on over AKLR off
  (`tput_geomean_ratio`, `intvty_geomean_ratio`), the commit and the engine image it measured, and
  the run's URL.
  - `same_run` is true: nothing measured this model since `previous`. Give the one number and say
    it was not measured again.
  - `image_changed` is true: the engine's image differs between the two runs, so AKLR off, the
    baseline, changed too, and the two ratios do not compare. Say the image changed, and give
    `enabled_tput_change`, the change of absolute throughput with AKLR on.
  - `enabled_tput_change` and `enabled_intvty_change` are null when the two runs measured
    different points: give the two ratios and no absolute change.
  - `before` is null: `previous` has no measurement of this model, or this is the first release.
    Give this release's ratio alone, as where it stands over AKLR off.
- **`kernels`** compares the kernel measurements published for the two commits.
  - `before` and `after` are the totals: contracts, points measured, points a kernel serves, and
    the kernels serving them. `exact` is false when the measurement is of the commit's newest
    measured ancestor (its `commit`), not of the commit itself: name the commit it measured.
  - `added` and `withdrawn` are the kernels only one side serves, each with its geomean, lowest
    and highest speedup over the baseline.
  - `changed` is a kernel both serve whose geomean moved, on the points both measured, and
    `contracts` gives each contract's `matched` geomeans the same way. A kernel whose files the
    diff does not touch did not get faster or slower: the same kernel measured twice differs by a
    few percent. Report a move as a change of the kernel only when `<previous>..<commit>` changes
    that kernel or the stack under it.
- **`validation`** summarises each validation report of the green run: the points that passed and
  the points demoted. `matches_commit` is false for a report of another commit: do not use it.

When there is no `site-data` branch the comparison is empty: leave `### Model performance` out and
write `### Kernels` from the schema files and the validation reports alone.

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
4. **`### Model performance`**: one table row for each entry of the comparison's `models`:
   throughput and interactivity with AKLR on over AKLR off, at the previous release and at this
   one, the change of absolute throughput with AKLR on, and the link to each run. The first
   release has one column of ratios, this release's. Under the table, one line for each model that
   was not measured again or whose engine image changed.
5. **`### Kernels`**: first the totals against the previous release, in a sentence or two: the
   points a kernel serves out of the points measured, and the kernels serving them, before and
   after (the first release gives this release's totals alone). Then the kernels added and the
   kernels withdrawn, one line or table row each. Added: the op, the shape or model, the measured
   speedup range over the baseline, the link to the CI run or PR that measured it. Withdrawn: the
   same, with the measurement that withdrew it and its threshold, and whether its workloads stay
   as a kernel-less schema. Then the kernels this release made faster or slower, with the geomean
   before and after on the points both measured. When many were added, group them by op or model
   and give the range of each group.
6. **`### Fixes`**: wrong results, crashes and regressions fixed, each by its symptom.
7. **`### Known issues`**: what a user can run into in this version, and the way around it.
8. **`### Pull requests and thanks`**: the PR numbers behind the notes, and the people who
   reported or contributed.
9. **`### New Contributors`**: one line for each person GitHub's generated notes list under
   `## New Contributors`, as `@<login> made their first contribution in #<PR>`. Take the names
   from there and from nowhere else, without the bots (a login ending in `[bot]`); leave the
   section out when there are none.
10. **The last line**, always, with the repository's own owner and name:
   `**Full Changelog**: https://github.com/<owner>/<repo>/compare/<previous>...<version>`. For the
   first release, which has no previous tag: `https://github.com/<owner>/<repo>/commits/<version>`.

A patch release stays short: the opening paragraph, `### Fixes`, `### Pull requests and thanks`,
`### New Contributors` when there is one, and the last line. Add another section only when the
patch changes what it covers: `### Model performance` and `### Kernels` only when a model was
measured again or a kernel was added, withdrawn or changed since the release it patches.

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

### Model performance

Throughput and interactivity with AKLR on, over AKLR off, on <GPU>.

| Model | Engine | Throughput, v26.12.1 → v27.1.0 | Interactivity, v26.12.1 → v27.1.0 | Throughput with AKLR on | Measured by |
|---|---|---|---|---|---|
| <model> | <engine> | <before>x → <after>x | <before>x → <after>x | <change, as +N%> | <before's run>, <after's run> |

- <Model> on <engine> was not measured again since v26.12.1.
- <Model> on <engine>: the engine's image changed from <tag> to <tag>, so the two ratios have different baselines.

### Kernels

<Points served out of points measured, and the kernels serving them, at v26.12.1 and at v27.1.0.>

| Kernel | Change | Speedup over the baseline | Measured by |
|---|---|---|---|
| <op, shape or model> | added | <lowest> – <highest> | <CI run or PR link> |
| <op, shape or model> | withdrawn | <best>, under <threshold> | <CI run link> |
| <op, shape or model> | faster | <before> → <after> | <CI run or PR link> |

### Fixes

- **<The symptom, as a user saw it.>** <The cause in a clause.> (#<PR>)

### Known issues

- **<What happens, and when.>** <The way around it.>

### Pull requests and thanks

#<PR>, #<PR>. Thanks to @<login> for <what>.

### New Contributors

- @<login> made their first contribution in #<PR>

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
- **A gain over the previous release is two measurements, both linked.** Give the number before,
  the number after and the run that measured each. Where a model was not measured again, say so
  instead of repeating its number as this release's; where the engine's image changed between the
  two runs, say so, and give the change of absolute throughput beside the two ratios.
- **Say what it was measured against**: the baseline (aiter at the stack's commit, or the engine's
  own code) and the GPU.
- **Write for a user of AKLR**, not for a reviewer of the diff: no file-by-file account, no
  internal renames, no test or CI changes unless a user is affected.
- **Installing is the GitHub Release's wheel.** Where the notes say how to install, they say to
  download the wheel attached to this release and install that file. They never write
  `pip install aklr`, which installs from an index AKLR is not on.
- **Short sentences, plain words, no emoji.** A reader should finish Highlights knowing whether to
  upgrade.
