---
name: upgrade-stack
description: Upgrade AKLR's stack (`stack.json` - the SGLang and vLLM release images and the aiter commit) in a pull request of its own, adapted to the new stack in full before it opens - test the SGLang, vLLM and aiter plugins' interfaces, list the breaking changes, adapt every route and monokernel spec, the aiter provider, fallbacks and baselines, and open `upgrade-stack/...` from `main` as a draft; then act on the CI of its current head, repair what it shows, demote kernels that no longer qualify to kernel-less schemas, write that head's evidence, and make it ready for review and tell the reviewers once when it is green. Use in the fortnightly-stack-upgrade workflow, and when a person moves AKLR to a new SGLang, vLLM or aiter by hand. It never merges.
---

# Upgrade AKLR's Stack

`stack.json` names the images CI tests in and the aiter the kernels are timed against. Changing
it re-measures every schema against a new baseline, so an upgrade is three things in one pull
request: the new versions, the adaptations they force, and the kernels the new baseline outruns.
The steps are what PR #253 (sglang 0.5.23, vLLM 0.34.0, aiter v0.1.29) did; the rules are what its
review found.

The upgrade is its own pull request, apart from the release, and it is one piece of
work: a PR adapted to the new stack in full, green in its own `AKLR-CI`, and ready for review.
Once a fortnight, at 09:00 Beijing time on the Monday before a release day, the workflow checks
upstream; when something is newer and no upgrade PR is open, a run does the whole adaptation and
opens the PR as a draft. The PR's `AKLR-CI` is what tests the new stack, on GPU nodes. Each time
it finishes, a run starts from the PR: it repairs a red head, and it makes a green one ready for
review, which is when somebody is first asked to review it. The PR
is merged whenever its CI is green and a code owner approves: it has no deadline and never blocks
a release, which ships what `main` holds with or without it. When upstream publishes again before
it is merged, the next check closes it and opens a new one from `main`.

## Required Context

Read `stack.json`, `aklr/plugins/README.md` ("Enabling the plugin and upgrading SGLang"),
[docs/acceptance_criteria.md](../../../docs/acceptance_criteria.md) (the thresholds),
[read-validation](../read-validation/SKILL.md) (a failing validation) and
[open-pr](../open-pr/SKILL.md) (the body and its title).

## Inputs

`python3 harness/automations/shepherd/scripts/release.py <command>` prints one JSON object, reads
only, and needs `gh` logged in. A workflow run has already run it and hands over the same objects
as `/tmp/gh-aw/agent/upgrade-stack/phase.json` (its `candidate`, when the run has one)
and `status.json`: read those there; run the commands when upgrading by hand.

A workflow run has no `gh`. Beside those two files it is handed `body.md`, the PR's body as it is
now, and, when the head's run completed without `green`, what that run left: `failed-steps.log`,
the log of every step that failed, and `artifacts/`, the run's unit test logs and validation
reports, one folder for each artifact. By hand: `gh run view <the run's id> --log-failed` and
`gh run download <the run's id>`.

| Command | What it gives |
|---|---|
| `upgrade-phase` | `phase` (`off`: nothing to do; `open`: no open upgrade PR carries the candidate, open one; `update`: one does, act on its head), `pr` (the open upgrade PR's number, or null), `superseded` (open upgrade PRs the candidate replaces), `announce_green` (true when the green notification is due), `branch` (the branch to open in `open`, the open PR's head branch in `update`), `candidate` (the `stack` command's object, or null when the run did not look upstream), `reason` |
| `stack` | The candidate `stack.json` and which of its four fields change: Procedure, step 1 |
| `status --pr <number>` | `head`, `draft` (the PR is still a draft), the `AKLR-CI` `run` on that head (`url`, `status`, `conclusion`), `jobs` (`aiter-test`, `sglang-test`, `vllm-test`), `green`, `conflict` (the branch does not merge into `main` cleanly), `behind` (commits on `main` the head lacks), `reviewers` (the logins GitHub asked to review) |

- `green` is true only when `AKLR-CI` concluded success on the PR's current head and all three GPU
  jobs ran and succeeded. Nothing else counts as "CI passed" in this skill.
- `off` is nothing to do; `reason` says why.
- A workflow run writes through its safe outputs: one PR opened, pushes to that PR's branch, its
  body replaced, the PRs it replaces closed, the PR made ready for review, and one comment, which
  is the green notification and nothing else. By hand the same writes go through `git` and `gh`.

## What a Run Does

A run takes the PR from where it stands as far toward that end as it can. `phase` and `status` say
where the PR stands.

| Where the PR stands | The run |
|---|---|
| `open`: no open upgrade PR carries the candidate | Does the whole adaptation, then opens the draft: Open |
| `update`, the head's `run` completed and `green` is false | Repairs the head: Repair |
| `update`, `green` is true | Writes the evidence, makes the PR ready and notifies: Finish |
| `update`, `run` is null or not completed | Changes nothing on that run's account. Merges `main` when `conflict` is true (Repair, step 5) |

## Open

When `phase` is `open`: upstream has something newer, and no open upgrade PR carries it.

The whole static adaptation is done before the draft opens: `stack.json`, every SGLang and vLLM
route, every monokernel spec, the aiter provider, the fallbacks, the baselines, their tests and
the documents (Procedure, steps 1 to 8). Where no image can be run, a target is compared in the
upstream source at the old release's tag and at the new one's. The PR's CI then shows what only
a GPU can: a test that fails in the image, a kernel the new baseline outruns.

1. **Close what it replaces.** Each upgrade PR `superseded` lists is closed with one sentence naming the
   newer versions that replace it. Its changes are not carried over: this PR starts again from
   `main`.
2. **Branch** `branch` (`upgrade-stack/sglang-<version>-vllm-<version>`) from `main` as it is now.
3. **Upgrade**, by the Procedure's ten steps below, all of them, and commit on that branch.
4. **Check the declarations.** Three tests fail on a route or a spec that is not declared for
   the installed release, and skip where the engine is not installed:
   `test_every_route_was_tested_on_the_installed_sglang` (`tests/plugins/sglang/test_hook.py`),
   `test_every_spec_was_tested_on_the_installed_sglang` (`tests/plugins/sglang/test_monokernels.py`)
   and `test_every_route_was_tested_on_the_installed_vllm` (`tests/plugins/vllm/test_hook.py`).
   Where they skip, make their three lists yourself, by their own conditions, with the new release
   in place of the installed one. All three are empty before the PR opens. The one exception is a
   route that cannot be adapted without `aklr/core/runtime/`: it is named in the body, for a code
   owner (Boundary).
5. **Open the PR**, once the checks pass (Checks Before a Push):
   - head `branch`, base `main`;
   - title as `open-pr` asks, for example #253's `chore(stack): sglang 0.5.23, vLLM 0.34.0, aiter
     v0.1.29`;
   - labels `upgrade-stack` and `ci:gpu`;
   - a draft: nobody is asked to review a stack its CI has not passed, and GitHub requests the
     reviewers from `.github/CODEOWNERS` when the PR is made ready (Notification). The workflow
     decides this, not the agent; by hand, `gh pr create --draft`.
6. **Write the body** as `open-pr` asks for the kinds the diff has, with the evidence of step 10.
   What CI needs changed on `main` is listed on its own for the code owners (step 8).
   `Verification` starts as "CI has not finished on this head": no run exists yet.
7. **Stop.** The PR's `AKLR-CI` tests the new stack on GPU, and that takes hours. A workflow run
   does not wait for it: another run starts when it finishes, from the PR (Repair or Finish).

## Procedure

1. **Fix the versions.** Take the candidate from
   `python3 harness/automations/shepherd/scripts/release.py stack` (in a workflow run, `candidate`
   of `/tmp/gh-aw/agent/upgrade-stack/phase.json`). In it `stack` is the new `stack.json`, `changed` says which of
   its four fields move, `versions` the SGLang and vLLM releases, `aiter` the commit each image
   pins.
   - Write `stack` into `stack.json` as given: images pinned by digest, `aiter` a 40-character
     commit. Do not work the stack out by hand, and do not edit a value the script gave. When the
     script fails, it could not resolve something: report its message and stop; do not guess.
   - `aiter` is the newer of the two commits the images pin, and never older than the fixed floor
     `a6c759b1fc700cbe856ebc57770c549ac010ea3b`, the first aiter that supports kernel providers.
     The floor does not move with `stack.json`.
   - Change the documents that name these versions with it: the image table in
     `.github/README.md`, the tutorials under `docs/` (`sglang_plugin_tutorial.md`,
     `vllm_plugin_tutorial.md` and their `.zh.md`), and `aklr/plugins/README.md`.
   - When `changed` is false for all four, say that there is nothing newer and stop here: open no
     PR. What Open's step 1 closed stays closed.
2. **Test the interfaces** of the three plugins on the new stack, and write the breaking-change
   table from what fails: for each target, what changed (a signature, a rename, an import that
   moved, the shape of a return value, a new parameter) and what this PR does about it.

   | Plugin | Tests | CI job, and its environment |
   |---|---|---|
   | SGLang | `tests/plugins/sglang/test_hook.py`, `tests/plugins/sglang/test_monokernels.py`: they list the routes and specs to adapt | `sglang-test`: `sglang_image` as shipped, with the aiter inside it |
   | vLLM | `tests/plugins/vllm/test_hook.py` | `vllm-test`: `vllm_image` as shipped, with the aiter inside it |
   | aiter | `tests/plugins/aiter/provider/test_provider*.py`, against `tests/plugin_contracts.json` of ROCm/aiter at the new commit (each op's version and signature) | `aiter-test`: `aiter_image` with `stack.json`'s `aiter` built from source |

   `stack.json`'s `aiter` reaches `aiter-test` only; the other two jobs run the aiter their image
   ships, which can be older or newer. By hand, run them in each image on a GPU node before
   pushing. A workflow run has no image and no GPU, and these tests run in the PR's `AKLR-CI`:
   there, write the table from the upstream source instead, comparing every route's target and
   the spec interface at the old release's tag and the new one's, and aiter's
   `tests/plugin_contracts.json` at the old commit and the new.
3. **Adapt the SGLang routes** (`aklr/plugins/sglang/`), every one, and every spec in
   `monokernels.SPECS`. Each ends this step declared for the new release.
   - A target that did not change: add the new release beside the ones its `versions` had.
   - A target whose signature or behaviour changed: follow it, and declare the new release only.
     What the op does not cover of the new behaviour falls back (step 6).
   - Follow imports that moved.
   - A spec: follow the new release's spec interface, and add the release to the spec's releases
     in `monokernels.SPECS`.
   - A route declared for a model image's development build alone stays on that build.
4. **Adapt the vLLM routes** (`aklr/plugins/vllm/`), every one, the same way. Declare exact
   versions, and only those a CI job installs (Rules). Follow renamed classes and functions, and
   take the parameters the image's aiter added to the functions the routes replace. A route
   declared on a build of no release alone stays on that build.
5. **Adapt the aiter provider** (`aklr/plugins/aiter/provider/`): `op_versions` (each selector's
   version) and `api_versions` follow the new aiter's contracts, and the contracts the tests in
   `tests/plugins/aiter/provider/` restate follow with them.
6. **Add fallbacks.** Upstream behaviour an op does not cover (a new argument, another layout, a
   mode the route never handled) goes back to the engine's own code: the route returns
   `FallbackReason.OUT_OF_CONTRACT`. Use that reason only; adding one means editing
   `aklr/core/runtime/`, which this skill does not do. Each new fallback gets a regression test,
   written first ([tdd](../tdd/SKILL.md), `tests/AGENTS.md`).
7. **Update the baselines** (`baseline.py` beside each contract): follow the upstream imports and
   arguments, so the baseline still calls what the engine calls.
8. **Leave CI's workflows to `main`.** The workflows under `.github/workflows/` judge this PR,
   so this PR changes none of them: not a check, not a time limit. When the new stack cannot
   pass one as it is written (a check that reads the installed aiter by a string a release tag
   does not carry, a job's time limit that a whole re-measurement outruns), say so in the body,
   under its own heading: the workflow and its lines, what the new stack needs of them, and the
   run that shows it. A person changes them on `main` in a PR of their own, and this PR takes the
   change by merging `main` (Repair, step 5).
   - `scripts/install_aklr.sh` carries patches written against aiter `a6c759b1` and asserts that
     they still apply. `.github/workflows/e2e-perf-ci.yaml` runs it; `AKLR-CI` does not. When you
     change it, say in the body that the PR's CI did not exercise the change.
   - A PR's own CI run is not evidence for the lines of `scripts/` it changes (`open-pr`). List
     them apart in the body: which lines, and why the new stack needs each, for the code owners
     to judge. The upgrade PR carries them, as `open-pr` allows.
9. **Re-validate the kernels.** Once `stack.json` changes, `AKLR-CI` re-measures every schema
   against the new baseline.
   - A kernel no longer qualifies when validation fails its schema file with
     `no_qualifying_workload`: no workload is both correct and over the threshold
     ([docs/acceptance_criteria.md](../../../docs/acceptance_criteria.md)).
   - First rule out the node and the platform with [read-validation](../read-validation/SKILL.md):
     a spike, a `platform_fault` or an aborted run demotes nothing.
   - Demote as #253 did: delete the schema file that holds the kernel, and keep its workloads in a
     kernel-less schema of the same name (`kernel.sources` empty, no `accuracy`, `speedup` or
     `microseconds`), at the path `python -m aklr export check` names. When one already exists,
     deleting is enough. The workloads stay for a later optimization round; do not re-optimize the
     kernel in this PR.
10. **Write the evidence** in the PR body (`open-pr`'s sections):
    - the breaking-change table of step 2;
    - the test environment of each image: GPU, the image, and the aiter, FlyDSL, Triton, torch and
      ROCm inside it;
    - the demoted kernels, one row each: the kernel and its hash, the CI run (URL and head) that
      measured it, its best measured speedup over the new baseline, the threshold it missed;
    - what did not run, and the risk.

## Checks Before a Push

`AKLR-CI` starts with `code-lint`, which needs no GPU, and runs no GPU job when it fails. What it
runs is run first here, from the repository's root, on the commits about to be opened or pushed.
The PR opens, or takes a push, only when all three pass:

1. `pre-commit run --from-ref origin/main --to-ref HEAD`: the hooks, on what the branch changes.
2. `python -m aklr export check`: every schema file is at its path and holds its schema's own
   text. That text is `schema_text()` of the schema the file holds (`OpContract`,
   `aklr/core/contract/op.py`): a schema file is written with it, never by hand, and so is one
   the check names.
3. `python -m aklr validate --base origin/main --validators audit --out <a folder outside the
   checkout>`: the audit of the schemas the branch changes, as `code-lint` runs it.

They need what `code-lint` installs: `requirements.txt` and a CPU torch. A workflow run is given
a Python that has them; its prompt says where.

## Repair

When `phase` is `update` and the head's run completed without `green`. The PR is all a run starts
from: never an earlier run's memory, and never the PR's check list.

1. **Read the PR**: `status`; what the branch changed (`git diff origin/main...HEAD`); and the
   body, whose breaking-change table says what each target changed to and what the PR did about
   it.
2. **Read the head's run** (`failed-steps.log` and `artifacts/`, Inputs): every job that is not
   `success`, and every failure in it, not the first one, with
   [read-validation](../read-validation/SKILL.md), before changing anything.
3. **Fix or demote**, all that this run shows, by the Procedure's steps and the Rules. An
   interface the new stack broke is adapted. A kernel whose schema fails validation on the new
   baseline is demoted to a kernel-less schema. A node's spike or a platform fault is neither:
   say so in the body, under its own heading, and leave the rerun to a person. A job that fails
   on a workflow's own check or time limit is not repaired here either: the change goes to
   `main` (Procedure, step 8).
4. **Push** the changes to the same PR as new commits, in one push, once the checks pass (Checks
   Before a Push): every push starts a full GPU run. When the push is refused because the branch
   moved, stop, and let the next run start from the new head.
5. **Merge `main` into the branch** only when `conflict` is true, or when a fix this PR needs has
   landed on `main` (`behind` is not 0 and those commits hold it). Merge, never rebase, amend or
   force-push, and resolve what conflicts.
6. **Bring the body up to date**: the breaking-change table with what this run changed, each
   demoted kernel with the run that measured it, and the evidence marked as out of date (Evidence).

## Finish

When `phase` is `update` and `green` is true.

1. **`conflict` is true**: merge `main` into the branch (Repair, step 5), push, mark the evidence
   as out of date and stop. The head moved, and the run that follows its CI finishes it.
2. **Otherwise change no code.** Write the evidence of the head's run (Evidence).
3. **Make the PR ready and notify** when `announce_green` is true (Notification).

## Evidence

What the body says this PR passed is the completed `AKLR-CI` run on its current head, and nothing
else: no local run, no run of an earlier head, no run still in progress.

- Write the run's URL, the head commit, and each of `aiter-test`, `sglang-test` and `vllm-test`
  with its result, as `status` reports them.
- When the head moves, mark the evidence in the body as out of date, naming the head it was for,
  and rewrite it when the new head's run completes.
- A demoted kernel is no longer on the final head. Its failing measurement comes from the last run
  that measured it: give that run's URL and head beside the numbers (step 10).
- Updating the body replaces all of it: carry every existing section over, changed or not.

## Notification

Exactly two notifications exist, both when the final head's CI is green: `announce_green` is true.
GitHub requests the code owners' review when the PR is made ready, and the bot comments once.
There is no reminder by date, and no other comment: a red run, a conflict that could not be resolved
and anything handed to a person are written in the body, each under its own heading.

| `announce_green` | `draft` | Do |
|---|---|---|
| true | true | Make the PR ready for review, with the comment below. A workflow run does both in one call: the safe output that makes the PR ready posts its `reason` as the comment, so the comment is that `reason` and nothing else is posted. By hand: `gh pr ready <number>`, then the comment |
| true | false | Post the comment: the head moved after the PR became ready, and is green again |
| false | either | Nothing. A PR a person made a draft again after the comment stays a draft |

The comment's first line is fixed, and the script finds the comment by it, so write it exactly,
with nothing before it:

`Stack upgrade: CI is green on <first 12 characters of the head commit>`

After the first line: the run's URL, then who is asked to approve and merge. On a PR that was a
draft, say that it is now ready for review and that GitHub asks its code owners, and mention
nobody: `reviewers` is empty until the PR is ready. On a PR that was ready already, mention each
login in `status`'s `reviewers` with `@`; when the list is empty, post anyway and say that nobody
was requested to review. Post it only with `green` true.

## Rules

- **Do not declare a version no CI job installs.** The PR's `AKLR-CI` tests the routes on the
  releases in `stack.json`, so those are declared before that CI has run: declaring them is what
  puts them under test, and the PR stays a draft until the test passes. A build no job installs
  is not declared: #253 dropped a development build from the vLLM routes' `versions` because only
  the release had run.
- **A parameter that moves keeps its guard.** When upstream moves an argument a route fell back
  on (#253: a `forward_normal` argument became a value of the forward context), read it where it
  now is and keep the fallback.
- **Where the original path is a PyTorch kernel, compare with it before removing it.**
- **A path AKLR newly takes over needs end-to-end evidence**
  ([docs/acceptance_criteria.md](../../../docs/acceptance_criteria.md)). Without it, leave the
  path to upstream: fall back.
- **Shared tests keep the small Point.** A larger Point goes only to the test that needs it.
- **A demoted kernel needs measured evidence from a complete GPU CI run**: all three GPU jobs ran
  to the end. Which run counts is in "Evidence".

## Boundary

- Do not edit anything under `aklr/core/runtime/`. When the upgrade cannot be done without it,
  stop before editing and tell a code owner on the PR which files, what change and why, as the
  repository's `AGENTS.md` says: in the body, under its own heading.
- Do not change anything under `.github/workflows/`. What the new stack needs of CI goes to
  `main` in a PR of its own (Procedure, step 8).
- Do not change or call `qualify-downstream`.
- Do not loosen a threshold, a bound or a test to make a kernel or a job pass.
- Do not merge or approve.

## Completion

Report where the PR stood and what the run did (Open, Repair or Finish), the PR's URL and head,
the PRs closed, the stack before and after, the
breaking-change table, the routes, provider versions, fallbacks and baselines adapted, what CI
needs changed on `main` and why, the kernels demoted with their evidence, the state of the head's
run and of each
GPU job, whether the PR was made ready for review, the comment posted (its first line), and what
did not run.
