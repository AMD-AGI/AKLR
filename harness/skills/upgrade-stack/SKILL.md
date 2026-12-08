---
name: upgrade-stack
description: Upgrade AKLR's stack (`stack.json` - the SGLang and vLLM release images and the aiter commit) and adapt AKLR to it - test the SGLang, vLLM and aiter plugins' interfaces, list the breaking changes, adapt routes, the aiter provider, fallbacks and baselines, demote kernels that no longer qualify to kernel-less schemas, and write the evidence. Use when the `release` skill upgrades the stack, and when a person moves AKLR to a new SGLang, vLLM or aiter by hand.
---

# Upgrade AKLR's Stack

`stack.json` names the images CI tests in and the aiter the kernels are timed against. Changing
it re-measures every schema against a new baseline, so an upgrade is three things in one pull
request: the new versions, the adaptations they force, and the kernels the new baseline outruns.
The steps are what PR #253 (sglang 0.5.23, vLLM 0.34.0, aiter v0.1.29) did; the rules are what its
review found.

## Required Context

Read `stack.json`, `aklr/plugins/README.md` ("Enabling the plugin and upgrading SGLang"),
[docs/acceptance_criteria.md](../../../docs/acceptance_criteria.md) (the thresholds),
[read-validation](../read-validation/SKILL.md) (a failing validation) and
[open-pr](../open-pr/SKILL.md) (the body). Inside a release, [release](../release/SKILL.md) owns
the pull request, its title and its comments.

## Procedure

1. **Fix the versions.** Take the candidate from
   `python3 harness/automations/shepherd/scripts/release.py stack` (in a workflow run,
   `/tmp/gh-aw/agent/release/stack.json`): `stack` is the new `stack.json`, `changed` says which of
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
   - When `changed` is false for all four, say that there is nothing newer and stop here.
2. **Test the interfaces** of the three plugins on the new stack, and write the breaking-change
   table from what fails: for each target, what changed (a signature, a rename, an import that
   moved, the shape of a return value, a new parameter) and what AKLR does about it.

   | Plugin | Tests | CI job, and its environment |
   |---|---|---|
   | SGLang | `tests/plugins/sglang/test_hook.py`, `tests/plugins/sglang/test_monokernels.py`: they list the routes and specs to adapt | `sglang-test`: `sglang_image` as shipped, with the aiter inside it |
   | vLLM | `tests/plugins/vllm/test_hook.py` | `vllm-test`: `vllm_image` as shipped, with the aiter inside it |
   | aiter | `tests/plugins/aiter/provider/test_provider*.py`, against `tests/plugin_contracts.json` of ROCm/aiter at the new commit (each op's version and signature) | `aiter-test`: `aiter_image` with `stack.json`'s `aiter` built from source |

   `stack.json`'s `aiter` reaches `aiter-test` only; the other two jobs run the aiter their image
   ships, which can be older or newer. Inside a release these tests run in the PR's `AKLR-CI`;
   by hand, run them in each image on a GPU node before pushing.
3. **Adapt the SGLang routes** (`aklr/plugins/sglang/`).
   - A target that did not change: add the new release beside the ones its `versions` had.
   - A target whose signature or behaviour changed: declare the new release only, and follow it.
   - Follow imports that moved.
   - Add the new release to each route's `versions` and to each spec's releases in
     `monokernels.SPECS`.
4. **Adapt the vLLM routes** (`aklr/plugins/vllm/`). Declare only the exact versions tested.
   Follow renamed classes and functions, and take the parameters the image's aiter added to the
   functions the routes replace.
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
8. **Fix CI only where the new stack breaks CI's own checks.** Change CI's files
   (`.github/workflows/`, `scripts/`) just enough to run, and nothing else in them. #253 did this:
   `aiter-test` identified the installed aiter by its version string, which a release tag does not
   carry, so it now reads the commit pip recorded.
   - `scripts/install_aklr.sh` carries patches written against aiter `a6c759b1` and asserts that
     they still apply. `.github/workflows/e2e-perf-ci.yaml` runs it; `AKLR-CI` does not. When you
     change it, say in the body that the PR's CI did not exercise the change.
   - A PR that changes CI runs its own CI, so that run alone is not evidence for those lines
     (`open-pr`). List them apart in the body: which lines, and why the new stack needs each, for
     the code owners to judge. A release PR may carry them; a stand-alone upgrade follows
     `open-pr` and keeps them in a PR of their own.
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

## Rules

- **Do not declare a version that was not tested.** #253 dropped a development build from the
  vLLM routes' `versions` because only the release had run.
- **A parameter that moves keeps its guard.** When upstream moves an argument a route fell back
  on (#253: a `forward_normal` argument became a value of the forward context), read it where it
  now is and keep the fallback.
- **Where the original path is a PyTorch kernel, compare with it before removing it.**
- **A path AKLR newly takes over needs end-to-end evidence**
  ([docs/acceptance_criteria.md](../../../docs/acceptance_criteria.md)). Without it, leave the
  path to upstream: fall back.
- **Shared tests keep the small Point.** A larger Point goes only to the test that needs it.
- **A demoted kernel needs measured evidence from a complete GPU CI run**: all three GPU jobs ran
  to the end. Which run counts is in [release](../release/SKILL.md), "Evidence".

## Boundary

- Do not edit anything under `aklr/core/runtime/`. When the upgrade cannot be done without it,
  stop before editing and tell a code owner which files, what change and why, as the repository's
  `AGENTS.md` says.
- Do not change or call `qualify-downstream`.
- Do not loosen a threshold, a bound or a test to make a kernel or a job pass.
- Do not merge.

## Completion

Report the stack before and after, the breaking-change table, the routes, provider versions,
fallbacks and baselines adapted, the CI lines changed and why, the kernels demoted with their
evidence, and what did not run.
