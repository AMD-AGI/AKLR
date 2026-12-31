# Writing a Release's Notes

The notes of a version are the body of its GitHub Release, and they are written straight into the
draft release: no file in the repository holds them. A person may edit the draft before approving
it, so what the draft says is what users read.

Sources this page is adapted from:

- obra/superpowers' release notes, for the style: behaviour first, then the measured numbers.
- github/awesome-copilot's `github-release` skill, for the procedure: the code diff first, the
  commit log second.
- gh-aw's release workflow pattern (`.github/aw/release-workflow.md`), for Highlights a reader
  takes in within 30 seconds.

`version`, `commit`, `previous` and `run` below are the release's inputs
([the skill's Inputs](../SKILL.md#inputs)): the version, the commit it ships, the newest version tag
before it, and the green `ci` run. Two more inputs
come with them: the measured performance, which is the answer of `release.py perf`, and GitHub's
generated notes.

## Find what changed

1. **The previous release** is `previous`, the newest version tag. The release holds
   `<previous>..<commit>`.
2. **The code diff is the primary source**: `git diff --stat <previous>..<commit> -- aklr stack.json`,
   then read the files that define what a user meets: `stack.json`, `README.md`, the declarations and operators under
   `aklr/plugins/` and the `PLUGIN_LIST.md` files, and `aklr/core/platform/`. The kernel files added and deleted are
   in the measured performance.
3. **The commit log is secondary**: `git log --oneline --no-merges <previous>..<commit>` gives
   intent and the PR numbers. Where a commit message and the diff disagree, write what
   the diff does.
4. **The first release has no previous tag** (there is no `previous`): describe what AKLR contains at
   `commit` (the stack it supports, the engines, the operators and how many kernels serve them)
   instead of a change.

## Find what was measured

The measured performance is what the results files at `commit` say. `ci` alone writes them, one for each kernel and GPU
model, and the runtime chooses kernels by them.

- **`areas`** has one entry for each plugin or module of it (`aiter`, `sglang/layers`, `vllm/models` and so on) and GPU
  model: the kernels the runtime uses, the workloads measured, those a kernel serves, and the geomean, the lowest and
  the highest speedup over the baseline on the workloads served.
- **`kernels`** has the same for each kernel file and GPU model.
- **`added`** and **`withdrawn`** are the kernel files `<previous>..<commit>` adds and deletes. An added kernel's speedup
  is in `kernels`. A withdrawn kernel's measurement is in the PR that withdrew it.

A lowest speedup under 1.05 is of a workload the baseline gets wrong, where a right kernel is used however fast it is.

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
4. **`### Kernels`**: one table row for each entry of `areas`: the GPU, the kernels, the workloads served out of those
   measured, and the geomean, lowest and highest speedup over the baseline. Under it, the link to the green `ci` run,
   and one line saying that on the other workloads the engine's or aiter's own code runs. Then the kernels this release
   adds and withdraws, one table row each; the first release has no such table. Added: the operator, the shape or
   model, the measured speedup range. Withdrawn: the same, with the PR that withdrew it and why. When many were
   added, group them by operator or model and give the range of each group.
5. **`### Fixes`**: wrong results, crashes and regressions fixed, each by its symptom.
6. **`### Known issues`**: what a user can run into in this version, and the way around it.
7. **`### Pull requests`**: the PR numbers behind the notes.

What follows is not written here: `release.py credits` adds `### Thanks`, `### New Contributors` and
the `**Full Changelog**` line from GitHub's generated notes. Name no author and write no `@<login>`:
the release workflow's write puts every one in backticks.

A patch release stays short: the opening paragraph, `### Fixes` and `### Pull requests`. Add
another section only when the patch changes what it covers: `### Kernels` only when a kernel was added or
withdrawn since the release it patches.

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

### Kernels

| Kernels for | GPU | Kernels | Workloads served | Speedup, geomean | Lowest – highest |
|---|---|---|---|---|---|
| <area> | <machine> | <count> | <served> of <measured> | <geomean>x | <lowest>x – <highest>x |

Validated by <the ci run link>. On the other workloads the engine's or aiter's own code runs.

| Kernel | Change | Speedup over the baseline | PR |
|---|---|---|---|
| <operator, shape or model> | added | <lowest>x – <highest>x | #<PR> |
| <operator, shape or model> | withdrawn | <why> | #<PR> |

### Fixes

- **<The symptom, as a user saw it.>** <The cause in a clause.> (#<PR>)

### Known issues

- **<What happens, and when.>** <The way around it.>

### Pull requests

#<PR>, #<PR>.
```

## Rules

- **Behaviour first, evidence second.** Each entry opens with what now behaves differently, in
  bold where it helps scanning, then gives the evidence. "Qwen3-MoE's router and experts run as one
  op" is an entry; "refactor moe_blocks" is not.
- **Only numbers CI measured.** A speedup comes from the measured performance. No local measurement, no estimate,
  no number from a PR description that its CI did not confirm. A range is lowest – highest over
  the workloads, as measured. Link only green CI runs.
- **Say what it was measured against**: the baseline (aiter at the stack's commit, or the engine's
  own code) and the GPU.
- **Write for a user of AKLR**, not for a reviewer of the diff: no file-by-file account, no
  internal renames, no internal validation jargon (such as "demoted as regressed"), and no test
  or CI changes unless a user is affected.
- **Installing is the GitHub Release's wheel.** Where the notes say how to install, they say to
  download the wheel attached to this release and install that file. They never write
  `pip install aklr`, which installs from an index AKLR is not on.
- **Short sentences, plain words, no emoji.** A reader should finish Highlights knowing whether to
  upgrade.
