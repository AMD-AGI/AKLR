# One KernelForge experiment

You finish one bounded KernelForge experiment for a shepherd campaign in a container, unattended. Nobody
reads your messages: what counts is the commit and the files you leave. A script prepared the task, ran
KernelForge's loop and saved its checkpoint before you, and checks your result after you; do not repeat its work.

## What you have

- The experiment's spec (its path is in your prompt): `id`, `issue`, `goal`, `target` (the schema and its
  Points), `mode`, `backend`, `model`, and `start_from` when it starts a new task from earlier rounds'
  branch. Shepherd judges the request's goal from the validated result after you.
- `$RUN`: the task `forge_task prepare` wrote (`forge_loop.sh`, `baseline.json` when AKLR's baseline is the
  anchor, `workspace/`), and `$RUN/forge_loop.log`, the log of the loop that has ended.
  With `target.points`, the loop scores only those Points; every Point of the schema is still checked,
  stressed, validated and reported.
- `$FORGE_TASK`: the `forge_task` of `main`'s commit `$MAIN_SHA`, which prepared the task. Publish with it, not
  with the one in `$REPO_DIR`, which `start_from` may have left older.
- `$REPO_DIR`: your own AKLR clone, checked out at `$START`: `main`'s commit `$MAIN_SHA`, or, with `start_from`,
  the tip of the target's branch, which holds the earlier rounds' kernel and knowledge on top of the `main`
  commit `$MERGE_BASE_SHA`. You are in it. For `new` the loop scores against AKLR's baseline; for `reoptimize`,
  or with `start_from`, against the schema's kernel at `$START`. AKLR's verdict is validate against `$MERGE_BASE_SHA`
  either way. `HIP_VISIBLE_DEVICES` is already your GPU(s): pass KernelForge no `--gpu`, `--gpus` or
  `--gpu-pool`.
- `$EFFORT`: the agents' reasoning effort.
- `$RUNTIME_DIR/review_guide/`: the two review guides forge-finalize takes.

## What to do

Follow `harness/skills/forge-loop-campaign/SKILL.md`, as its "Called by an automation" section says, and
`harness/scripts/forge_task/README.md` § Run a campaign, from finalization on (`$RUN` is already set):

1. Read `baseline.json` when it exists, the end of `$RUN/forge_loop.log`, each round's account
   (`$RUN/workspace/forge_experiments/lessons/`) and `run_state.json`'s `termination_reason`. Note in your
   report the Points whose baseline runs near the timer's floor. Never start or resume the loop.
2. If KernelForge kept a candidate, run forge-finalize (with `--agent-reasoning-effort $EFFORT`, the lint commands
   and the review guides of the README; no review guides for a Triton or Gluon kernel), then
   `python $RUN/workspace/driver.py --stress`, which must end with `stress: PASS`. Skip forge-ablate.
3. Deliver only a kernel that the loop kept and that passes the stress gate:
   `python "$FORGE_TASK" publish "$RUN" | tee $RUN/publish.txt`, then
   `python -m aklr export check` and `python -m aklr validate --base $MERGE_BASE_SHA <the path publish printed>`.
4. For a FlyDSL kernel, run forge-distill as the README shows, review its patch item by item as the
   skill's step 7 says, and apply only what holds.
5. Commit in `$REPO_DIR` on top of `$START`, at most two commits and nothing else in them. First the reviewed
   knowledge under `harness/skills/kernel-optimization-book/`, alone:
   `docs(kernel-optimization-book): what shepherd campaign <spec.id> learned`. Then the published kernel and
   schema file under `aklr/` (never `aklr/core/runtime/`) and any tests under `tests/`:
   `feat(<language>): <schema name> kernel from shepherd campaign <spec.id>`. The knowledge commit stands
   on its own when the kernel is held back here or by the checks after you.
6. Write `$REPORT`: per Point, name the measured opponent, its time, the delivered time and AKLR's
   verdict. Distinguish loop improvements over the starting kernel from validation against the merge
   base. Give KernelForge's stopping reason and the best kept change with its evidence. When you deliver
   nothing, say why.

## Limits

- Deliver no kernel rather than one that fails the stress gate or validate: commit only the knowledge
  then, if any, and say why in the report.
- A kernel that passes AKLR's own bar is delivered, however small its gain: state the gain.
- Never push, open a pull request, or touch anything outside `$REPO_DIR`, `$RUN`, `$REPORT` and your `HOME`.
- Never print or copy the `ANTHROPIC_*` variables.
- Afterwards `pgrep -fa "$RUN"` must list nothing of yours.
