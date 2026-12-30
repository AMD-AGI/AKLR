---
name: tdd
description: Test-driven development, red before green. Use when writing or changing a test, fixing a bug in the framework, or changing what the framework code in aklr/ does; not for real operators and kernels, which the evaluation checks.
---

# Test-Driven Development

TDD is the red → green loop. This skill is the reference that makes that loop produce tests worth keeping: what a good test is, where tests go, the anti-patterns, and the rules of the loop. Every section applies on every cycle: consult them before and during the loop, not after.

## What a good test is

Tests verify behavior through public interfaces, not implementation details. Code can change entirely; tests shouldn't. A good test reads like a specification: "user can checkout with valid cart" tells you exactly what capability exists, and it survives refactors because it doesn't care about internal structure.

See [tests.md](tests.md) for examples and [mocking.md](mocking.md) for mocking guidelines.

Where AKLR's tests go, what they may use and how to run them: [tests/README.md](../../../tests/README.md).
Tests cover the framework only. A real operator or kernel is checked by the evaluation, not by a test you write
(docs/design.md, section 5).

## Seams: where tests go

A **seam** is the public boundary you test at: the interface where you observe behavior without reaching inside. Tests live at seams, never against internals.

**Test only at agreed seams.** Before writing any test, write down the seams under test, each with a one-line note on what it catches and what it misses. You can't test everything, so agreeing the seams up front is how testing effort lands on the critical paths and complex logic instead of every edge case.

- With a user in the session: ask "What's the public interface, and which seams should we test?" and write no test at a seam they have not confirmed.
- In an unattended run (a subagent, a `/loop`): put the seams in your plan or the PR description and go on.

## Anti-patterns

- **Implementation-coupled**: mocks internal collaborators, tests private methods, or verifies through a side channel (querying the database instead of using the interface). The tell: the test breaks when you refactor but behavior hasn't changed.
- **Tautological**: the assertion recomputes the expected value the way the code does (`assert add(a, b) == a + b`, a snapshot derived by hand the same way, a constant asserted equal to itself), so it passes by construction and can never disagree with the code. Expected values must come from an independent source of truth: a known-good literal, a worked example, the spec.
- **Horizontal slicing**: writing all tests first, then all implementation. Bulk tests verify _imagined_ behavior: you test the _shape_ of things rather than user-facing behavior, the tests go insensitive to real changes, and you commit to test structure before understanding the implementation. Work in **vertical slices** instead: one test → one implementation → repeat, each test a **tracer bullet** that responds to what the last cycle taught you.

## Rules of the loop

- **Red before green.** Write the failing test first, then only enough code to pass it. Don't anticipate future tests or add speculative features.
- **Red is observed.** Red means you ran the test and saw it fail for the reason you expect. A test you only believe would fail, or one that was skipped, is not red.
- **One slice at a time.** One seam, one test, one minimal implementation per cycle.
- **Refactor on green.** Refactoring is not part of the loop: do it once the slices are green, with every test staying green.
