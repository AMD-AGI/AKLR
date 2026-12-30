---
name: open-pr
description: Open or update an AKLR pull request, draft or ready, whose body carries the evidence each kind of change needs (operators, kernels, code, withdrawn kernels, documents), following .github/pull_request_template.md. Use before any `gh pr create` or `gh pr edit` in AKLR, and whenever the user asks to open, create, submit, raise or update a PR or draft PR, in any language, even when the change is already committed or pushed.
disable-model-invocation: true
---

# Open an AKLR Pull Request

The PR body is a one-minute briefing for a reviewer who has the diff, and the only evidence a
reviewer has when GPU CI did not run. Write it from runs on the PR's head, never from memory.

## Required Context

Read [.github/pull_request_template.md](../../../.github/pull_request_template.md), the rules in
[AGENTS.md](../../../AGENTS.md) and [docs/rules.md](../../../docs/rules.md), [docs/ci.md](../../../docs/ci.md) (what CI runs and its labels) and
[bad-cases](../bad-cases/SKILL.md); check the change against them before opening the pull request.

## Procedure

1. **Find the kinds** in `git diff --name-status origin/main...HEAD`:
   - `aklr/plugins/**/impls/<arch>/<id>.json`: deleted is a **withdrawn kernel**; otherwise a **kernel**.
   - `operator.py`, `reference.py`, `baseline.py`, `initializer.py`, `traces/` or `workloads/` in an operator's
     directory: an **operator**.
   - `results/` in an operator's directory: only CI writes these. Take them out of the PR.
   - `docs/`, `harness/` or `*.md`: a **document** (docs, agent skills and knowledge).
     Anything else: **code**.
2. **Split** when kernels or operators are mixed with code: the framework is everything outside the
   operator and model directories and `PLUGIN_LIST.md`, and a change to it needs its own reason in the PR
   (AGENTS.md, rule 2). The change check lists such files (`git diff --raw --no-renames main...HEAD |
   python3 .github/scripts/check_changes.py`). Ask the user before splitting their branch.
3. **Gather evidence on the head commit**; rerun when the head moves.
   - Operators: where the workloads came from (the model, the serving config, the trace), and
     `python3 -m aklr evaluate --tasks static_check --kernels <operator directory> --out <dir>`.
   - Kernels: `python3 -m aklr evaluate --kernels <kernel files> --repeats 3 --out <dir>` on the kernel's
     arch. One table row per kernel file: qualified / all workloads, by the
     standard in section 4 of [aklr/core/README.md](../../../aklr/core/README.md), and lowest – highest
     speedup. Name the GPU model, and note every `AKLR_*` variable set while it ran.
     Add the `waitcheck` and `race` results to each row. A failed one stops the evaluation before
     `performance`, so the kernel qualifies on no workload. Both show `not measured` when their tools are
     missing, which does not stop a kernel from qualifying, and CI does not run `race`: install them with
     `bash scripts/install_rocjitsu.sh ~/.aklr-tools` and put `~/.aklr-tools/bin` on `PATH`
     (aklr/evaluation/TASK_LIST.md, section 1.5), and list any `not measured` under `Not run`.
   - Code: the tests run and their result (`python3 -m pytest tests`, [tests/README.md](../../../tests/README.md)).
     A change to `aklr/core/` or `aklr/evaluation/` makes every kernel's results stale, and one to `stack.json`
     those of the plugins whose image or aiter it changes (docs/ci.md, section 5.2): add the `ci:eval` label
     so CI evaluates them, and link the run.
   - A new plugin route, or one that now handles more cases: a real server run of a model it serves, with
     AKLR off and on (`AKLR_PLUGIN=0` and `1`), in `Verification`. Kernels for an existing operator or
     route need only the kernel table.
     A PR that changes CI (`.github/`, `scripts/`) runs its own CI, so that run is not evidence: code
     owners decide; keep such changes in a PR of their own.
   - `aklr/core`: also which kernels change verdict against main (a task that no longer passes, or a
     workload that no longer qualifies).
4. **Write the body** from the template: keep the sections the kinds need, delete the rest and
   every unfilled comment. Paste only real output; put long logs in `<details>` or link them.
   `Not run` lists every check the kinds need that did not run; "Nothing" only when all ran.
   `Risk` names what is affected, how it fails if wrong, and how to undo it.
5. **Title**: Conventional Commits, `type(scope): subject`, e.g. `feat(plugins/aiter): ...`.
6. **Open or update** with `gh pr create --base main --body-file <file>` or `gh pr edit`. Add
   `--draft` when the user asked for a draft; a draft carries the same body and evidence. Add
   `ci:eval` for kernels, and for operators and code that make results stale (docs/ci.md, section 5.2).
7. **Check** `gh pr checks <number>`: report each check's real state, pending included.

## Boundary

Do not merge, force-push, approve, or remove another person's changes. Do not claim a check
passed that is pending or did not run; pending is not success.

## Completion

Report the PR URL, the kinds found, the checks' states, and what did not run.
