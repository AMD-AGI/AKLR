<!-- A one-minute briefing for a reviewer who has the diff. Drop a section with nothing to say.
What each kind of change needs (the kinds come from the files the diff touches):
- contract (schema, empty kernel.sources): Why, Scope, Verification (export), Risk. No GPU run.
- kernel (schema with kernel.sources): every section. GPU validation (ci:gpu).
- code, aklr/core above all: every section. CI validation of every schema and a code owner's approval.
  A new plugin route, or one that now handles more cases: also End to end (docs/acceptance_criteria.md).
- withdrawn kernel (deleted schema): Why, Scope, Risk.
- document (docs/, harness/, .claude/, *.md: docs and agent skills): Why only.
Kernels and contracts in a PR of their own merge on their evidence alone; mixed with code they
wait for the code. -->

## Why

<!-- Required, every kind. The problem and the approach, 1–3 short sentences. -->

## Scope

<!-- Required for every kind but documents. 1–3 items: what this covers (models, ops, shapes) and what it leaves to the caller's own path or defers. -->

## Tradeoffs

<!-- Optional, any kind: only an alternative a reviewer would ask about (another baseline, language, bound). -->

## Verification

<!-- Required when the PR has contracts, kernels or code; delete it for documents and withdrawn
kernels only. Everything below ran on this PR's head. Keep only the subsections of the kinds
this PR has; delete the others. -->

<!-- Required: both lines. -->
**Environment**: <!-- head commit, GPU, image, ROCm / FlyDSL / Triton / AITER versions -->
**Gate overrides**: <!-- AKLR_* or AITER_* variables set for the run that loosen a check, or "none" -->

### Contracts

<!-- Required when the PR adds or changes a contract; delete otherwise.
Where the workloads come from: the model, its serving config, the AKLR_EXPORT run. -->

```text
$ python -m aklr export check
<output>
```

### Declarations

<!-- Required when the PR adds or changes a reference.py or a baseline.py; delete otherwise.
No unit test covers these (the tests-scope pre-commit hook rejects one): a code owner reads them against their source.
One row per contract: what the reference states (the formula, or the upstream function it restates),
what the baseline calls, and the upstream repository and commit both were read at. -->

| contract | reference states | baseline calls | upstream @ commit |
|---|---|---|---|
| | | | |

### Kernels

<!-- Required when the PR adds or changes a kernel; delete otherwise.
One row per contract. Measured: workloads benched / all (a timeout is not measured).
Accuracy: passing / measured, and the bound. Speedup: over the baseline, lowest – highest.
Each kernel file needs one workload at 1.05 or more (docs/acceptance_criteria.md). -->

| contract | baseline | measured | accuracy (bound) | speedup |
|---|---|---|---|---|
| | | n/n | n/n (SqnrBound 30 dB) | x – x |

<!-- Required: the CI run of this head; without one, the local log below. -->
<details><summary>Validation log</summary>

```text
$ python -m aklr validate --base origin/main --validators audit,bench <schemas>
<output>
```

</details>

### End to end

<!-- Required when the PR adds a plugin route or makes one handle more cases; delete otherwise.
What docs/acceptance_criteria.md asks: the model, GPUs and workload; this PR's ops off
(AKLR_DISABLE=<contract id>,...) and on, and the gain (2% or more); the commands to reproduce. -->

| model / config | workload | metric | ops off | ops on | gain |
|---|---|---|---|---|---|
| | | | | | |

<details><summary>Commands</summary>

```bash
<server and benchmark commands>
```

</details>

### Code

<!-- Required when the PR changes code (any file but a schema or a document); delete otherwise.
Required: tests run and their result, new tests added; and the CI run whose `aiter-test`,
`sglang-test` and `vllm-test` jobs passed on this head (they validate every schema). -->

<!-- Required when aklr/core changes, delete otherwise: does a schema or measurement version change? Which kernels changed result
against main (fell below the baseline, now fail the audit or accuracy)? "None" is an answer. -->

## Not run

<!-- Required for contracts, kernels and code. What was not run or not measured, and why. "Nothing" only when every check its kinds
need ran on this head. -->

## Risk

<!-- Required for every kind but documents. -->
Affects: <!-- models, ops, shapes; for code, which kernels or validators (often: every kernel) -->
If wrong: <!-- wrong output, a crash, slower than the baseline, a CI failure -->
Undo: <!-- `AKLR_DISABLE=<contract id>` turns one op off; otherwise `git revert`, and what that
does not undo (a schema or measurement version, published measurements) -->
