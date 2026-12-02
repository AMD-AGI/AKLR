# Campaign worker

A campaign runs KernelForge in a Primus-SaFE workload, the way AKLR's GPU CI runs its tests. Workers
never run on this host.

## Workloads

A step is a shell script, and one workload runs it:

```bash
JOB="python3 -I harness/automations/shepherd/skills/optimize-and-deliver-kernels/scripts/safe_job.py"
$JOB submit --config "$POLICY" --name <campaign>-<step> --script <file> --timeout-minutes <n> [--input <dir>] [--env-file <file>]
$JOB status --config "$POLICY" --name <campaign>-<step>
$JOB collect --config "$POLICY" --name <campaign>-<step> --output <new dir>
$JOB delete --config "$POLICY" --name <campaign>-<step>
```

- The name is the operation's unique external name, at most 40 of `a-z`, `0-9` and `-`: keep a campaign
  ID to 28 of them. A second `submit` of a name is refused, so a lost reply is reconciled with `status`,
  never by submitting again.
- Nothing can be sent to a workload or fetched from it afterwards, and it shares no storage with this
  host or with another workload. What a step needs rides in with it: `--input`, a directory of regular
  files of at most 512 KiB with the script, found at `$INPUT`. Everything else the script gets itself,
  from public URLs.
- What a step returns is the files it leaves in `$OUTPUT`, through the pod's log, which the node rotates
  at 10 MiB: return only the named files delivery needs, a few MiB at most, and print little (a long
  step writes its own log to a file and prints its last lines).
- `status` prints the workload's `phase`, the end of the step's `output`, and its `exit_code` once the
  step ended (124: its time limit). `error` means the pod could not run the step, or the container
  restarted during it: the step is failed, and never run again by itself.
- `collect` takes an ended step's `$OUTPUT`, whole or not at all, refuses anything but regular files, and
  prints the archive's SHA-256. Collect into `<execution.work_dir>/<campaign>/<step>`, at once, and
  record the hash.
- A workload ends by its time limit or by `delete`, never by itself: a step that ended still holds its
  node until it is deleted.

Scripts, inputs and collected outputs live under `<execution.work_dir>/<campaign>/` on this host.

## Isolation

The worker gets the model only through `--env-file <execution.work_dir>/../secrets/model.env`, which the
workflow's gate leaves there (mode 600, only `ANTHROPIC_*` variables); only the worker's workload gets
it, never print it. SaFE stores a workload's environment, so whoever can read the workspace's workloads
can read that key: the provider-side limit named by `budget.model_hard_limit_ref` bounds it. No GitHub
token, SaFE key or state ever goes into a workload.

The worker cannot see the validator, earlier evidence, this host or any credential but the model's.
Nothing it returned is trusted here or by the validator: use only the named files delivery needs, and
run no code from them on this host.

## Running the campaign

One workload, `<campaign>-worker`, runs the whole campaign from setup to finalize, because a later
workload would not see its files. Its script:

1. Installs Claude Code at the version `execution.runtime_revision` records (the image has none).
2. Clones AKLR at the recorded main and Hyperloom at `execution.runtime_revision` from their public
   URLs, replaces the clone's `harness/scripts/forge_task` with this checkout's (carried in `$INPUT`,
   never fetched from main: the pack runs with the forge_task it was tested with; the validator does the
   same, and the ledger records its tree hash), and installs as forge_task's README says into a venv
   whose `image.pth` holds `import site; site.addsitedir("<the image python's site-packages>")` (that
   python is itself a venv, so `--system-site-packages` would hide torch, and a plain path line would
   skip the image's editable installs such as sglang), with the baseline AITER from AKLR CI's
   `AKLR_BASELINE_AITER`.
3. Follows `harness/skills/forge-loop-campaign/SKILL.md` for every command, as its "Called by an
   automation" section says: no timers, one card (`HIP_VISIBLE_DEVICES=0`, set once, and no KernelForge
   GPU flags), the loop in the foreground under its own `timeout`, then finalize, and distill for a
   FlyDSL kernel. Prepare with `--kernel-backend <the candidate's language>`, and a re-optimization with
   `--schema-file <its emptied schema> --starting-kernel <the incumbent's directory> --anchor start`
   too, so the loop starts from the incumbent and is scored against it; both come in `$INPUT`. For a
   Triton or Gluon kernel, finalize without `--review-guide` and skip distill.
4. Leaves in `$OUTPUT` the frozen commit as a Git bundle over the recorded main, the knowledge patch,
   forge-loop's result and the end of its log, and nothing else. The stress gate runs in the validator
   (see [validation](validation.md)).

KernelForge has no spending limit of its own, so the model bound holds only through time: the loop,
finalize and distill each get a `timeout` whose hours times `campaign.model_usd_per_hour` fit in the
model USD the campaign has left, and `--timeout-minutes` covers the whole script and ends before the
campaign's deadline. For kernel reasoning read `harness/skills/kb/SKILL.md`.

A worker whose workload is gone before its output was collected has lost its work: the campaign ends
`failed`, and is not resumed. Stopping a campaign deletes its workload, and loses what it had not
returned.

## Cleanup

After collecting, delete every workload the campaign saved an intent for. Failed and blocked runs are
cleaned too.

Cleanup is confirmed when `delete` (or a later `status`) printed `absent` for each of them. Until then
the campaign holds its slot, whatever its phase. Save what was observed, settle the campaign and move it
to `ready_to_deliver` or `ended` in that one save (see [state](state.md#settling)), then free its slot.
