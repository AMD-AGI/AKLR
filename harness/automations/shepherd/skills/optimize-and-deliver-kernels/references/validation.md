# Validation and freshness

## Freshness

Evidence is bound to candidate digest, head, validation base, validator revision and image digest. It is
stale when the head, validator or image changes, or when

```bash
python3 -I harness/automations/shepherd/skills/optimize-and-deliver-kernels/scripts/candidate.py freshness --schema <path> --base <validation base> --main <main>
```

run at the repository root exits 1 (relevant changes, or rewritten history). Exit 2 is `unknown`. Never
judge relevance by hand. A summary never replaces the reports.

## Validating

As one workload for the pool, `<pool>-validate` ([worker](worker.md#workloads)), which validates every
campaign of the pool that returned a frozen commit, each in a clone of its own on its card, at the same
time. Start it only after the worker's workload is observed `absent`. Per campaign: Its `$INPUT` is the frozen commit's Git
bundle, the hash-matched schema, the reviewed knowledge patch and this checkout's `forge_task`, and it
gets no model access. Its script makes a fresh validator clone at the pinned revision, checks its hash,
and checks the frozen commit out of the bundle by hash. Allow only the new implementation, the
hash-matched schema and the reviewed knowledge patch. It fetches main and records it as the validation
base, and merges the frozen commit into it there. A conflict, or a schema file that differs byte for
byte from the candidate after the merge, means no PR.

Run `aklr export check`, a targeted `aklr validate --base <validation base> --validators audit,bench`, and the
stress gate with a driver made in the validator: `python harness/scripts/forge_task prepare` from the
validator clone into a directory of its own, the frozen `kernel.py` placed in that workspace, then its
`driver.py --stress`. Never run the worker's driver. Read every target Point with
`harness/skills/read-validation/SKILL.md`. A re-optimization's Points are judged against the incumbent
(`graph/incumbent`), not the baseline: deliver it only when at least one Point's lower bound against the
incumbent reaches 1.05, and list those Points in the PR body; the new file goes beside the incumbent,
which keeps serving the other Points (dispatch serves the faster file at each Point). The script leaves the reports of the target Points, the validation base and each command's
exit code in `$OUTPUT`; `collect` them to this host at once and record the SHA-256 it prints in the
ledger; delivery uses only that copy. Any failure means no PR and no automatic repair.

Before cleanup, while the slot is still held, fetch main and run freshness from the validation base. If it
is stale, validate again against the new main, as a new operation and a new workload
(`<pool>-validate-2`, for the campaigns that are stale) within the campaign's deadline; when those run out, hand the candidate to the owner.
