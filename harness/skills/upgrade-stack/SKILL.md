---
name: upgrade-stack
description: Upgrade AKLR's stack (`stack.json` - the SGLang and vLLM release images and the aiter commit) in a pull request of its own, adapted to the new stack in full before it opens - list the breaking changes, adapt every declaration, operator and baseline of the three plugins, and open `upgrade-stack/...` from `main` as a draft; then act on the CI of its current head, repair what it shows, withdraw kernels that no longer qualify, write that head's evidence, and make it ready for review when it is green. Use when moving AKLR to a new SGLang, vLLM or aiter, and when opening, repairing or finishing the stack upgrade pull request. It never merges.
---

# Upgrade AKLR's Stack

`stack.json` names the images CI evaluates in and the aiter the kernels are timed against. Changing it makes the
results of the kernels stale (docs/ci.md, section 5.2), so an upgrade is three things in one pull request: the new
versions, the adaptations they force, and the kernels the new baseline outruns.

The PR opens as a draft once the whole adaptation is done. Its `ci`, with the label `ci:eval`, evaluates the kernels on
GPU machines: a red head is repaired, and a green one is made ready for review, which is when somebody is first asked to
review it. It is merged whenever its CI is green and a code owner approves.

## Required Context

Read `stack.json`, [docs/rules.md](../../../docs/rules.md), [docs/ci.md](../../../docs/ci.md) section 5,
[aklr/plugins/README.md](../../../aklr/plugins/README.md) and the README of each module it lists,
[aklr/core/README.md](../../../aklr/core/README.md) section 4 (when a kernel qualifies), and
[open-pr](../open-pr/SKILL.md) (the body and its title).

## Inputs

Where the PR stands decides what is done, so find that before changing anything. Whoever asks for
the upgrade may hand these over; by hand, find them as the last column says.

| Input | By hand |
|---|---|
| The candidate: the newest SGLang and vLLM release images and the aiter they pin, as `stack.json` would hold them | `python3 harness/automations/shepherd/scripts/stack_upgrade.py stack` (Procedure, step 1) |
| The open upgrade PRs (label `upgrade-stack`, branch `upgrade-stack/...`) and the `stack.json` each carries | `gh pr list --label upgrade-stack` |
| The PR's head, whether it is still a draft, whether its branch merges into `main` cleanly, and the commits of `main` it lacks | `gh pr view <number>` |
| The `ci` run on that head, and the result of each of `aiter / speed`, `sglang / speed` and `vllm / speed` | `gh pr checks <number>` |
| What a run that is not green left: the log of every step that failed, and the results of the kernels (the artifacts `<plugin>-results-<job>`) | `gh run view <the run's id> --log-failed`, `gh run download <the run's id>` |
| The PR's body as it is now | `gh pr view <number> --json body` |

Green means `ci` concluded success on the PR's current head and evaluated the kernels: each plugin's `speed`
succeeded, or was skipped because the new stack makes none of its results stale, and one succeeded at least. Nothing else counts as "CI passed" in this skill.

The work takes the PR from where it stands as far toward its end as it can:

| Where the PR stands | Do |
|---|---|
| No open upgrade PR carries the candidate | The whole adaptation, then open the draft: Open |
| The head's run completed and is not green | Repair the head: Repair |
| The head's run is green | Write the evidence and make the PR ready: Finish |
| The head has no run, or its run has not completed | Nothing on that run's account. Merge `main` when the branch does not merge into it cleanly (Repair, step 5) |

## Open

When upstream has something newer, and no open upgrade PR carries it.

The whole adaptation is done before the draft opens (Procedure, steps 1 to 6). No image can be run here, so a target is
compared in the upstream source at the old release's tag and at the new one's. The PR's CI then shows what only a GPU can.

1. **Close what it replaces.** Each open upgrade PR that carries an older stack than the candidate
   is closed with one sentence naming the newer versions that replace it. Its changes are not
   carried over: this PR starts again from `main`.
2. **Branch** `upgrade-stack/sglang-<version>-vllm-<version>` from `main` as it is now.
3. **Upgrade**, by the Procedure, and commit on that branch.
4. **Check the declarations.** List every declaration and every operator's `requires` that names an engine's version
   (`rg -n 'version=|requires = |VERSION = ' aklr/plugins -g '*.py'`). One that still names the old release serves
   nothing on the new stack, and CI skips its kernels without failing. None is left before the PR opens, except those the
   body names with the reason.
5. **Open the PR**, once the checks pass (Checks Before a Push):
   - head that branch, base `main`;
   - title as `open-pr` asks, for example `chore(stack): sglang 1.0.0, vLLM 0.36.0, aiter 42154d8e`;
   - labels `upgrade-stack` and `ci:eval`;
   - a draft (`gh pr create --draft`): nobody is asked to review a stack its CI has not passed.
6. **Write the body** as `open-pr` asks for the kinds the diff has, with the evidence of the Procedure's step 8. What CI
   needs changed on `main` is listed on its own for the code owners (Procedure, step 6). `Verification` starts as "CI has not finished on this head".
7. **Stop.** The PR's `ci` takes hours. When it finishes, the work goes on from the PR (Repair or Finish).

## Procedure

1. **Fix the versions.** Take the candidate from
   `python3 harness/automations/shepherd/scripts/stack_upgrade.py stack`, which reads only and prints one JSON object, or
   from whoever hands that object over. In it `stack` is the new `stack.json`, `changed` says which of its four fields
   move, `versions` the SGLang and vLLM releases, `aiter` the commit each release pins.
   - Write `stack` into `stack.json` as given: images pinned by digest, one for each arch, `aiter` a 40-character commit.
     Do not edit a value the script gave. When the script fails, report its message and stop; do not guess.
   - `aiter` is the newer of the two commits the releases pin, and never older than the script's `AITER_FLOOR`.
   - Change the documents that name these versions with it: `README.md`, the READMEs and the `PLUGIN_LIST.md` files under
     `aklr/plugins/`.
   - When `changed` is false for all four, say that there is nothing newer and stop here: open no PR.
2. **List the breaking changes.** For the target of every declaration, compare the upstream source at the old release and
   at the new one: a signature, a rename, a moved file, the shape of a return value, a new parameter, a changed
   computation. Write a table: the target, what changed, and what this PR does about it. For aiter, compare each op's
   version and signature in `tests/plugin_contracts.json` of ROCm/aiter at the old commit and the new.
3. **Adapt every declaration**, as its module's README says:
   - A target that did not change: declare the new release.
   - One that changed: follow it. Write the target as the file that defines it, not one that imports it. What the
     operator does not cover of the new behaviour, `supports` refuses, so the engine's own code runs.
   - One that is gone: remove the declaration, and say so in the body.
   - A subclass that repeats code of the engine (`sglang/models`, `sglang/monokernels`, `vllm/models`) follows what
     changed in that code. A monokernel supports one exact release
     (`aklr/plugins/sglang/monokernels/README.md`, section 4.3).
   - aiter's ops: `op_version` follows the new contract of the op.
4. **Adapt the operators**: `requires`, the inputs when the function's changed, and `baseline.py`, which still calls the
   function the engine calls. The Reference changes only when what the engine computes changed: never to make a kernel pass.
5. **Do not edit results.** CI writes the files under `results/`. A kernel file changes only when its operator's inputs did.
6. **Leave the framework and CI to `main`.** Change nothing under `aklr/core/`, `aklr/evaluation/` and `.github/`. When
   the new stack needs it, say so in the body, under its own heading: the file and its lines, what the new stack needs of
   them, and the run that shows it. A person changes them on `main` in a PR of their own, and this PR takes the change by
   taking `main` (Repair, step 5).
7. **Withdraw the kernels that no longer qualify**, once the PR's CI has evaluated them on the new stack:
   - `speed` failed for it: it is fast enough on no machine. Or it failed `correctness` or another task on a machine.
   - First rule out the machine: a job that found someone on the GPU, was lost or ran out of time withdraws nothing. A
     kernel that is wrong because step 3 or 4 missed a change is repaired there, not withdrawn.
   - Withdrawing is deleting its `impls/<arch>/<id>.json`, and with it its files under `results/`, as lint refuses results
     without a kernel. This is the only change to `results/` the PR makes. Do not re-optimize the kernel in this PR.
8. **Write the evidence** in the PR body (`open-pr`'s sections):
   - the breaking-change table of step 2;
   - the images and the aiter;
   - the withdrawn kernels, one row each: the kernel, the CI run (URL and head) that measured it, its best speedup over
     the new baseline or the task it failed;
   - under `Not run`, a real server with the new engines: the evaluation does not run the code that connects an operator
     to its engine. Name the modules whose code changed, for a person to try with AKLR off and on (`AKLR_PLUGIN=0` and `1`);
   - the risk.

## Checks Before a Push

`ci` starts with `lint`, `static-check` and `tests`, which need no GPU, and runs no GPU job when one of them fails. Run the
first two and what the third can run here, from the repository's root, on the commits about to be opened or pushed. The PR
opens, or takes a push, only when all pass:

1. `pre-commit run --all-files`.
2. `python -m aklr evaluate --tasks static_check --out <a folder outside the checkout>`: it exits 0 whatever the kernels'
   results are, so read them: no `<id>.results.json` there has a task whose `passed` is false.
3. `python -m pytest tests`. Tests that need a GPU, an engine or a compiler skip.

## Repair

When the head's run completed and is not green. The PR is all the repair starts from: never an
earlier session's memory, and never the PR's check list.

1. **Read the PR**: its head and that head's run (Inputs); what the branch changed
   (`git diff origin/main...HEAD`); and the body, whose breaking-change table says what each
   target changed to and what the PR did about it.
2. **Read the head's run** (the failed steps' log and the kernels' results, Inputs): every job that is
   not `success`, and every failure in it, not the first one, before changing anything.
3. **Fix or withdraw**, all that the run shows, by the Procedure's steps and the Rules. A machine's fault is neither: say
   so in the body, under its own heading, and leave the rerun to a person. A job that fails on a check or a time limit of
   CI's own is not repaired here either (Procedure, step 6). On a pull request a plugin's failure stops the other jobs, so
   a run may not show every kernel that fails: say which jobs did not run.
4. **Push** the changes to the same PR as new commits, in one push, once the checks pass (Checks
   Before a Push): every push starts a full GPU run. When the push is refused because the branch
   moved, stop: the repair starts again from the new head.
5. **Take `main` into the branch** only when the branch does not merge into `main` cleanly, or
   when a fix this PR needs has landed on `main` since the branch last took it. A branch that
   merges cleanly is updated by GitHub (`gh pr update-branch <number>`), so that what `main`
   changed under `.github/` arrives as `main` has it. One that does not is merged by hand:
   merge, never rebase, amend or force-push, and resolve what conflicts.
6. **Bring the body up to date**: the breaking-change table with what this repair changed, each
   withdrawn kernel with the run that measured it, and the evidence marked as out of date (Evidence).

## Finish

When the head's run is green.

1. **The branch does not merge into `main` cleanly**: merge `main` into it (Repair, step 5), push,
   mark the evidence as out of date and stop. The head moved, and its new run decides what comes
   next.
2. **Otherwise change no code.** Write the evidence of the head's run (Evidence).
3. **Make the PR ready for review** (Ready for Review).

## Evidence

What the body says this PR passed is the completed `ci` run on its current head, and nothing
else: no local run, no run of an earlier head, no run still in progress.

- Write the run's URL, the head commit, and each of `aiter / speed`, `sglang / speed`
  and `vllm / speed` with its result, as the run reports them.
- When the head moves, mark the evidence in the body as out of date, naming the head it was for,
  and rewrite it when the new head's run completes.
- A withdrawn kernel is no longer on the final head. Its failing measurement comes from the last run
  that measured it: give that run's URL and head beside the numbers (Procedure, step 8).
- Updating the body replaces all of it: carry every existing section over, changed or not.

## Ready for Review

The PR is made ready for review when its current head's run is green and the body holds that
run's evidence, and not before: `gh pr ready <number>`. GitHub then requests the code owners'
review, and that is the first time anybody is asked.

- Nobody is asked to review while the head is red, and there is no reminder by date. A red run, a
  conflict that could not be resolved and anything handed to a person are written in the body,
  each under its own heading.
- A red head that gets no push waits for a person, so the PR is then labeled `shepherd:needs-owner` and one
  comment mentions the code owners (`.github/CODEOWNERS`) with what failed, why no push repairs
  it and what they are asked to do, once for each attempt of the run. The label comes off with
  the next push or a green head.
- A PR that is ready already, whose head moved and is green again, gets its evidence rewritten
  for the new head: the reviewers are told once that the new head is green, with the run's URL.
- A PR a person made a draft again stays a draft.

## Rules

- **Do not declare a version no CI job installs.** Declare the releases in `stack.json`, which CI evaluates.
- **A parameter that moves keeps its guard.** When upstream moves an argument that `supports` refused some values of,
  read it where it now is and keep refusing them.
- **A path AKLR newly takes over needs a real server run** (`open-pr`, step 3). Without it, leave the path to the engine.
- **A withdrawn kernel needs measured evidence** from a run whose jobs for that plugin ran to the end.

## Boundary

- Do not edit anything under `aklr/core/`, `aklr/evaluation/` or `.github/` (Procedure, step 6).
- Do not change a criterion, a Reference, a trace or a test to make a kernel or a job pass.
- Do not merge or approve.

## Completion

Report where the PR stood and what was done (Open, Repair or Finish), the PR's URL and head, the PRs closed, the stack
before and after, the breaking-change table, what CI or the framework needs changed on `main` and why, the kernels withdrawn
with their evidence, the state of the head's run and of each plugin, whether the PR was made ready for review, any comment
posted, and what did not run.
