# What CI Validates and Where Its Report Is

Sources: `.github/workflows/ci.yaml` (`aiter-prepare`, `sglang-prepare`, `vllm-prepare`, `static-validation`,
`aiter-test`, `sglang-test`, `vllm-test` and `coverage-report` jobs), `.github/scripts/validation_shards.py`,
`aklr/core/validation/validators/validation_scope.py` (`ValidationScope.of_working_tree`).

## Scope

- `ci.yaml` runs on PRs, pushes to main and dispatches. On a PR, validation jobs need the `ci:gpu` label
  (`ci:gpu-direct` is an alias). `code-lint` and `coverage-report` run on GitHub-hosted `ubuntu-latest`.
  CPU validation jobs use `aklr-validation-cpu` (SaFE `global-cpu`, no GPU), GPU jobs use
  `aklr-validation-gpu`, and high priority adds `-high`. Each job runs in the stack image pinned by digest
  in `stack.json`. A PR's jobs get no secrets.
- The four SaFE pools `aklr-validation-cpu`, `aklr-validation-cpu-high`, `aklr-validation-gpu` and
  `aklr-validation-gpu-high` require external provisioning, by SaFE ARC or an equivalent isolated
  ephemeral JIT provisioner, and are not deployed yet. A job with no matching runner stays queued for up
  to 24 hours. Each runner takes one job. Its job pod must hold no runner home, JIT secret or SaFE
  `USER_APIKEY`, and needs an init process, `64Gi` shared memory, and on GPU pools `/dev/kfd` and render
  nodes.
- `code-lint` runs the audit on CPU. A failed audit stops every downstream validation job.
- `<stack>-prepare` first precompiles the stack's bench kernels on CPU into
  `bench-cache-<stack>-<attempt>`, then runs unit tests with coverage. `static-validation` shards
  `sanitize` and `verify` on CPU (`<stack>-static-<index>`), planned from the audit report and weighed
  by `schema_weight`, the same weight `--shard` splits a scope by.
  `<stack>-test` runs only `bench` on a GPU after `code-lint`, its own prepare job and every static shard
  succeeded. A missing prepare cache fails it, and a partial cache makes bench compile the misses. It also
  restores the native Triton cache each of its stack's shards uploaded in the same attempt; a shard a partial
  rerun did not run again supplies none, and bench compiles its kernels.
- A stack gets shards and a GPU job only when it validates a bench path: its own plugins', or, for `sglang`
  and `vllm`, `aklr/plugins/aiter`'s, checked in their images. A change to `aklr/plugins/sglang` schemas
  alone runs `sglang-test` and skips `aiter-test` and `vllm-test`. `coverage-report` fails the run unless
  each needed job succeeded and each prepare job left coverage and, with bench paths, a cache.
- A SaFE CPU job asks for at most `264Gi` ephemeral storage, 60% of a `global-cpu` node's `440Gi`: SaFE
  rejects `300Gi` there.
- `python -m aklr validate --base <base>` with no schema paths, as CI runs it, picks:
  - **every committed schema** when the PR changes `aklr/core/` (but a `*.md` there) or
    `stack.json` (`ValidationScope.path_kind`; one such run: 88 schemas, 559 Points, 39 minutes on
    8 GPUs). Then another kernel's workload that fails is demoted, and another schema left with no
    qualifying workload fails the run;
  - the schema files the PR adds otherwise, whatever else it changes (an op's Python, tests, docs):
    a changed kernel is a new file, its uuid hashing the kernel.
- CI validates the merge of the PR head into its base, so main's newest kernels are in it.

## Where the result is

- The GPU jobs' bench steps, whose log ends with bench (`aiter-test`: `aklr/plugins/aiter`; `sglang-test` and `vllm-test`: their plugins, then `aklr/plugins/aiter` untimed): a line per batch (schema, Points, speedup range, accuracy),
  then the validator's findings, e.g. `no_qualifying_workload <schema>: no workload passed accuracy and cleared Hard Entry (1.05), or Soft Entry (1.03) where the base holds this kernel`,
  and its count of demotions. A finding names the schema; a demotion's Point is in the report.
- The run's artifacts `validation-report-<job>-<attempt>` for each of the three jobs, and
  `validation-check-sglang-test-<attempt>` and `validation-check-vllm-test-<attempt>` (`aklr/plugins/aiter` built and checked
  in each image, no timing, no `schemas/`): `report.md` (one row per Point: verdict,
  what it was timed against, ratio, speedup, both medians, and its inputs: drawn, or the serving
  trace calls it was measured on and each one's ratio (`assets/traces/`); then the demotions, the schemas
  skipped for a `kernel.requires` the image misses, and the findings), `report.json` and `schemas/`
  (the schemas with the measured fields).
- Each static shard uploads `validation-check-cpu-<stack>-<index>of<count>-<attempt>` with `sanitize` and
  `verify` for its share of the stack's plugins (`index` from 0), even when its share is empty. `sglang` and
  `vllm` shards also upload `validation-check-cpu-aiter-<stack>-<index>of<count>-<attempt>` for
  `aklr/plugins/aiter` in their images. Read every shard of a stack: one shard's report covers only its share.
  A shard that passed also uploads its Triton cache, `static-triton-<stack>-<attempt>-<index>of<count>`.
- The prepare jobs upload `unittest-<stack>-cpu-<attempt>-logs` and `coverage-<stack>-cpu-<attempt>`.
- A rerun uploads new names under its own attempt, and the run keeps the earlier attempts' artifacts. A job
  the rerun did not run again keeps its artifact from the attempt that ran it: for each name without its
  `-<attempt>`, read the highest attempt.
- Nothing else is kept: each runner and its files go when its job ends. Use the artifact. A job cancelled
  or timed out before its tests ended has no reports, only its step log.

## `report.json`

- Top level: `head_sha`, `base_sha`, `platform`, `schema_paths`, `bench_paths`, `validators`.
- `validators[]`, one entry per validator the command named, in the order written, has `name`
  (`audit`, `bench`, `verify`), `status`, `findings[]` (`code`, `schema_path`,
  `workload`, `detail`; `workload` is the workload's key, `{"axes": {"M": 4}}`, or null); the bench
  validator adds `demotions[]`, `records[]`, `profile` (the measurement profile: trials, graph budget,
  the clamp), `protocol` (its digest, with the timer's sources: results under another protocol are
  not comparable), `bars` (Hard Entry, Soft Entry, Retain), `evaluations` (what is written back, by schema path and
  the workload key's text, `M=4`: the workload with its `speedup`, `accuracy` and `microseconds`)
  `skipped_schemas` (by schema path, the `kernel.requires` this environment misses) and
  `soft_admissions` (the schema paths admitted with no Point at Hard Entry, ruler.md); the verify
  validator adds `path_records[]` (`schema_path`, `workload`, `kernel`, and `verdicts[]`: each
  rule's `status`, `proved`, `rejected` or `unchecked`, with its `detail`), `rules` (each rule's
  number) and `tools` (the Volta build).
- Within one `python -m aklr validate` invocation, each validator runs whatever the others report, so one
  run can list both (`report.md`'s first line: `failed (audit), aborted (bench)`). Exit 1 when any
  validator failed, else 3 when any aborted, else 0. `skipped` means the run had no schema.
- A record: `schema_path`, `workload`, `verdict` (its first finding's code, or `passed`),
  `is_demoted`, `versus` (`baseline`, `incumbent` or `nothing`), `versus_name` (the
  baseline class's dotted name or the Incumbent's path), `threshold` (`hard_entry` or
  `retain`; null where nothing is timed), `kernel_hash`, and `comparison` (null when not timed):
  `ratio` (the gate's, clamped), `speedup` (unclamped), and the per-trial `candidate_ms` /
  `opponent_ms`.

```python
import json, statistics as st
r = json.load(open("report.json"))
bench = next(v for v in r["validators"] if v["name"] == "bench")
for w in bench["records"]:
    c = w["comparison"]
    if "<schema name>" in w["schema_path"] and c:
        cm, om = c["candidate_ms"], c["opponent_ms"]
        print(w["workload"]["axes"], w["verdict"], w["versus"], round(c["ratio"], 4),
              round(st.median(om) / st.median(cm), 4), max(cm) / st.median(cm))
```
