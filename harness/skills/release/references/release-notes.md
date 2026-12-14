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
come with them: the measured performance, which is the answer of `release.py perf`, and GitHub's
generated notes.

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

## Find what was measured

The measured performance holds what CI measured for `commit`: the release as it stands. It reads
the `site-data` branch, where CI publishes its measurements, and the green run's validation
reports. `release.py perf` checks the source runs through the GitHub Actions API (requires
Actions read access). It selects the latest eligible data from successful runs.

- **`models`** has one entry for each model, target and engine CI measures end to end: the newest
  complete run on `commit` or an ancestor of it. It holds the geomean of throughput and of
  interactivity with AKLR on over AKLR off (`tput_geomean_ratio`, `intvty_geomean_ratio`), the
  geomean throughput per GPU with AKLR off and on (`disabled_tput_geomean`,
  `enabled_tput_geomean`), the commit (`aklr_sha`) and the engine image it measured, and the run's
  URL.
- **`kernels`** holds the kernel measurements published for `commit`.
  - `totals`: the contracts, the points measured, the points a kernel serves, and the kernels
    serving them, with the URL of the run that published the snapshot (`run_url`). `exact` is false when
    the measurement is of the commit's newest measured ancestor (its `commit`), not of the commit
    itself: name the commit it measured.
  - `areas`: the same counts for each engine and kind of package (`aiter.provider`,
    `sglang.layers`, `vllm.models` and so on), with the geomean, the lowest and the highest
    speedup over the baseline on the points served.
  - `contracts`: the same for each contract, with its status.
- **`validation`** summarises each validation report of the green run: the points that passed and
  the points demoted. `matches_commit` is false for a report of another commit: do not use it.

The kernels a release adds and withdraws are the schema files `<previous>..<commit>` adds and
deletes under `aklr/plugins` (Find what changed, step 2). An added kernel's speedup is the one CI
wrote into its schema file; a withdrawn kernel's measurement is in the validation report that
demoted it, or in the PR that withdrew it.

When `models` is empty, omit `### Model performance`. When `kernels` is null, write
`### Kernels` from the schema files and matching validation reports alone.

## Sections

In this order, with no heading above them: the release's title is its version. Leave out a
section with nothing to say; do not write "None".

1. **Opening paragraph**, no heading: two or three plain sentences giving the release's scale
   (merged PR and contributor counts), the target hardware (such as AMD Instinct MI355X (`gfx950`)),
   and the headline user-facing gains. Keep caveats, parity setups and limitations in
   `### Known issues`, not at the end of the opening paragraph.
2. **`### Highlights`**: three to five bullets, readable in 30 seconds. Each is a change a user
   notices, with its number where it has one.
3. **`### Breaking changes and upgrading`**: the stack before and after (SGLang, vLLM and aiter:
   version, image tag, aiter commit), filled from `stack.json` at `previous` and at `commit`, and
   present only when a stack upgrade PR was merged in between; the engine versions no longer
   declared, anything a user must change (an environment variable, a flag, an import), and what
   now falls back to the engine's own code. When a release has no previous tag or documents
   installation, give a short copy-pasteable wheel install and plugin enable snippet, the
   supported hardware and validated stack (`stack.json`), and the model families covered. Never
   leave a table's first column header empty.
4. **`### Model performance`**: state the units explicitly — throughput is total `tok/s/GPU`
   (input + output) and interactivity is `P90 tok/s/user`. Give one table row for each entry of
   `models`: throughput and interactivity ratios with AKLR on over AKLR off, the geomean total
   throughput (`tok/s/GPU`) with AKLR off and on, and the link to the run. Under the table, one
   line naming the commits the runs measured, where they are ancestors of `commit` and not
   `commit` itself.
5. **`### Kernels`**: first this release's coverage, in a sentence or two, from `totals`: the
   points a kernel serves out of the points measured, the kernels serving them, and the
   contracts. Then one table row for each entry of `areas`: its contracts, the points served out
   of the points measured, its kernels, and the geomean, lowest and highest speedup over the
   baseline. Cite `kernels.totals.run_url` and `kernels.totals.commit` for the snapshot, naming
   the ancestor when `exact` is false. Cite the release's green `AKLR-CI` run (`run.url`) for
   its matching validation reports. Describe validation results in
   user-facing terms (workloads clearing the accuracy and speedup bar are served by AKLR; shapes
   below the threshold automatically fall back to the engine's or aiter's baseline path at
   runtime) rather than internal validation jargon such as "demoted as regressed". Then list the
   kernels this release adds and withdraws, one table row each; the first release has no such
   table. Added: the op, the shape or model, the measured speedup range over the baseline, the
   link to the CI run or PR that measured it.
   Withdrawn: the same, with the measurement that withdrew it and its threshold, and whether its
   workloads stay as a kernel-less schema. When many were added, group them by op or model and
   give the range of each group.
6. **`### Fixes`**: wrong results, crashes and regressions fixed, each by its symptom.
7. **`### Known issues`**: what a user can run into in this version, and the way around it.
8. **`### Pull requests and thanks`**: the PR numbers behind the notes, and the people who
   reported or contributed. Write GitHub handles as plain `@<login>`, never wrapped in backticks.
9. **`### New Contributors`**: one line for each person GitHub's generated notes list under
   `## New Contributors`, as `@<login> made their first contribution in #<PR>`. Take the names
   from there and from nowhere else, without backticks around `@<login>` and without the bots (a
   login ending in `[bot]`); leave the section out when there are none.
10. **The last line**, always, with the repository's own owner and name:
   `**Full Changelog**: https://github.com/<owner>/<repo>/compare/<previous>...<version>`. For the
   first release, which has no previous tag: `https://github.com/<owner>/<repo>/commits/<version>`.

A patch release stays short: the opening paragraph, `### Fixes`, `### Pull requests and thanks`,
`### New Contributors` when there is one, and the last line. Add another section only when the
patch changes what it covers: `### Model performance` only when a model was measured since the
release it patches, and `### Kernels` only when a kernel was added or withdrawn since then.

```markdown
<What this release changes for someone serving a model with AKLR, in two or three sentences.>

### Highlights

- **<The behaviour that changed.>** <The evidence: a measured number and where it was measured.> (#<PR>)

### Breaking changes and upgrading

| Component | Before | After |
|---|---|---|
| SGLang | | |
| vLLM | | |
| aiter | | |

- **<What no longer works as before.>** <What to do instead.> (#<PR>)

### Model performance

Throughput (total tok/s/GPU, input + output) and interactivity (P90 tok/s/user) with AKLR on, over AKLR off, on <GPU>.

| Model | Engine | Throughput | Interactivity | Total throughput (tok/s/GPU), off → on | Measured by |
|---|---|---|---|---|---|
| <model> | <engine> | <ratio>x | <ratio>x | <off> → <on> | <CI run link> |

- <The commits these runs measured, where they are ancestors of this release's commit.>

### Kernels

<Points served out of points measured, the kernels serving them and the contracts, in this release.>

| Kernels for | Contracts | Workloads served | Kernels | Speedup, geomean | Lowest – highest |
|---|---|---|---|---|---|
| <area> | <count> | <served> of <measured> | <count> | <geomean>x | <lowest> – <highest> |

<The run that published the kernel snapshot and the commit it covers.>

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
- **This release's numbers, each with its run.** The notes show the release as CI measured it: a
  model's ratios with the run that measured them, the kernels' coverage and speedups with the run
  that published the snapshot. Link only green CI runs — never cite a failed, cancelled or stopped run.
  Where a run measured an ancestor of `commit`, name the commit it measured.
- **Say what it was measured against**: the baseline (aiter at the stack's commit, or the engine's
  own code) and the GPU.
- **Write for a user of AKLR**, not for a reviewer of the diff: no file-by-file account, no
  internal renames, no internal validation jargon (such as "demoted as regressed"), and no test
  or CI changes unless a user is affected.
- **Keep GitHub handles clickable.** Write `@<login>` in plain text, never inside backticks, so
  GitHub links contributor profiles.
- **Installing is the GitHub Release's wheel.** Where the notes say how to install, they say to
  download the wheel attached to this release and install that file. They never write
  `pip install aklr`, which installs from an index AKLR is not on.
- **Short sentences, plain words, no emoji.** A reader should finish Highlights knowing whether to
  upgrade.
