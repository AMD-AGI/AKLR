---
name: root-cause-fix
description: Root-cause discipline for AKLR bug fixes. Use when fixing any bug, error, crash, wrong output, regression, or failing or flaky test or CI run, including CI failures and review findings handled by PR maintenance, before the first edit to non-test code.
---

# Root-cause fix

A fix is done when the **bug class** is gone, not when the red test turns green. The symptom tells you where
to start looking. The fix goes where the violated **invariant** should have been enforced: its **owner**.

In AKLR, change code under `aklr/` test-first as `harness/skills/tdd/SKILL.md` says. In a gh-aw run, the
workflow prompt limits the files, commands, writes, time, and tools you may use. When this procedure needs
something outside those limits, stop and report the missing permission or environment.

## 1. Red loop

Get one command that goes red on this exact symptom, and run it once. If that is hard to build and the
`/mattpocock-skills:diagnosing-bugs` skill is available, follow its Phase 1.

In gh-aw, when the symptom needs hardware or services the runner lacks, use the CI command, log and artifact
the workflow hands over as the observed red evidence. Do not claim a local red run that did not happen.

Done when you can show the command and its red output.

## 2. Chain

Trace backwards from the symptom to the first point where the state was already wrong. Confirm each link by
observing it (log, debugger, assertion, test). Reading code alone does not confirm a link.

Done when you can write `source → … → symptom` with evidence for every arrow.

## 3. Design gap

Ask why the design let the source produce the wrong state. Run every check and write one line of findings per
row:

| Check | How | Hit when | Fix at the root |
|---|---|---|---|
| Siblings | grep the same call, field or pattern | another site has the same latent bug | fix the shared cause, so all of them are fixed |
| History | `git log -S<symbol>`, `git log -L<range>:<file>` | earlier fixes for similar symptoms here | remove the old patches the root fix makes redundant |
| Owner | name the module that should enforce the invariant | callers enforce it, or nobody does | move the check into the owner; delete caller-side guards |
| Illegal state | read the types, schema, config | the bad state can be constructed | make it unconstructible, or reject it at the boundary |
| Source of truth | find every place the value is stored or derived | two copies kept in sync by hand | keep one, derive the other |
| Temporal coupling | check call-order and init assumptions | correctness relies on an order nothing enforces | enforce the order in code (constructor, state type) |
| Swallowed error | look upstream for catch, default, fallback | the failure surfaced far from its origin | fail at the origin |
| Seam | place the regression test where the real pattern runs | no such place exists | add the seam the test needs |

Stop at the deepest cause that is in code you own and whose change removes the whole class. "This line passed
null" is too shallow; "the language has null" is too deep.

Done when every row has a finding and you can finish this sentence: "Invariant `I` belongs to `owner`; it
broke because `gap`."

## 4. Lock the class

Write the regression test at the owner's seam, against the invariant rather than the one failing input, so a
naive new caller would be caught too. A type that rejects the bad state also locks it. Watch the test go red.

If the only seam needs hardware or services the gh-aw runner lacks, write the test at that seam when the
workflow allows it, run what the runner can, and report that CI must show its red and green result.

## 5. Fix at the level found

- **Local slip** (every row clean): the local fix is the root fix. Make it and change nothing else.
- **Design defect** (any row hits): apply each hit row's root fix, so that a naive new caller could not
  reintroduce the bug. Fix every sibling.
- **External** (the source is in code you do not own: dependency, compiler, driver, remote service): contain
  it in one adapter at the boundary, mark it `WORKAROUND: <upstream issue or version>; remove when
  <condition>`, and add a test that fails once upstream is fixed.

Minimal means the smallest change that makes the class impossible. Code that let the bug happen is broken,
so changing it traces to the request.

Stop and present options before editing when the fix changes something code outside this repo depends on
(public API, CLI, wire or file format, DB schema) or touches more than 5 non-test files. Present the step-3
sentence, the root fix with its blast radius, and a contained stopgap marked `WORKAROUND:`. The user picks.
A gh-aw run puts these options in its report channel and makes no edit for that fix.

When the user asks for a stopgap, make it, mark it `WORKAROUND:`, and still report the chain and the design
gap.

After three failed fix attempts you are at the wrong layer, not the wrong line: go back to step 3.

Done when the step-4 test and the step-1 loop are green and the test suite passes. In gh-aw, done for the
run means every check the runner can execute is green and the report names each check left for CI.

## 6. Audit the diff

Every added line of these kinds is either the root fix at the owner, which you can show, or a `WORKAROUND:`
listed in the report: retry, sleep, longer timeout; catch-all, log-and-continue, fallback default; special
case for the failing input; null guard in a consumer; skipped, loosened or re-snapshotted test, widened
tolerance; type or lint suppression, cast; version pin; the same fix pasted in several places.

| Thought | Reality |
|---|---|
| "Smallest diff wins" | A guard at the symptom leaves the class open. It is incomplete, not small. |
| "The test is flaky" | Flaky is a symptom. A rerun, a longer timeout or a skip is never a hypothesis. |
| "Add a check to be safe" | Ask why the value can get here. If it never should, fix the producer or the type. |
| "It passes now" | Without the step-2 chain you do not know why it passes. |
| "Fix the design later" | Then it is a `WORKAROUND:`. Mark it and report it now. |
| "Not my module" | In this repo and on the chain means in scope. |

## 7. Report

Fill every field:

```
Symptom:
Chain:            source → … → symptom (evidence per link)
Invariant/owner:
Design gap:       which step-3 rows hit, and how
Level:            local slip | design defect | external
Fix:              what changed at the owner; siblings fixed
Class locked by:  test name or type
Workarounds:      none | each with its removal condition
Seen, not fixed:  other defects found on the way
```
