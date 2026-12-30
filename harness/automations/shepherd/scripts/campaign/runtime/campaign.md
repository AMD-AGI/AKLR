# Finalize a KernelForge campaign

The loop has ended. Finalize its kept candidate in `$RUN` using the pinned `$FORGE_TASK` and
`$RUNTIME_DIR/review_guide/`. You are in `$REPO_DIR` at `$MAIN_SHA`. The spec names the goal
and scored Points. The caller owns checkpoints, checks the committed result in a clean clone
and reports measurements to Shepherd. Inherit `HIP_VISIBLE_DEVICES`.

## What to do

Follow `harness/skills/forge-loop-campaign/SKILL.md`, as its "Called by an automation" section says, and
`harness/scripts/forge_task/README.md` § Run a campaign, from finalization on (`$RUN` is already set):

1. Read `baseline.json` when it exists, the end of `$RUN/forge_loop.log`, each round's account
   (`$RUN/workspace/forge_experiments/lessons/`) and `run_state.json`'s `termination_reason`. Note in your
   report the Points whose baseline runs near the timer's floor. Never start or resume the loop.
2. If KernelForge kept a candidate, run forge-finalize (with `--model "$MODEL" --agent-reasoning-effort $EFFORT`, not
   the README's model, the lint commands and the review guides of the README; no review guides for a Triton or Gluon
   kernel), then
   `python $RUN/workspace/driver.py --stress`, which must end with `stress: PASS`. Skip forge-ablate.
3. Publish a stress-tested KEEP with `python "$FORGE_TASK" publish "$RUN" | tee $RUN/publish.txt`.
   Leave export checks and full AKLR validation to the caller.
4. For a FlyDSL kernel, run forge-distill as the README shows, but with `--model "$MODEL"`, review its patch item by item as the
   skill's step 7 says, and apply only what holds.
5. Commit in `$REPO_DIR` on top of `$MAIN_SHA`, at most two commits and nothing else in them. First the reviewed
   knowledge under `harness/skills/kernel-optimization-book/`, alone:
   `docs(kernel-optimization-book): what shepherd campaign <spec.id> learned`. Then the published kernel and
   schema file under `aklr/` (never `aklr/core/runtime/`) and any tests under `tests/`:
   `feat(<language>): <schema name> kernel from shepherd campaign <spec.id>`. The knowledge commit stands
   on its own when the kernel is held back here or by the checks after you.
6. Write the stopping reason, best kept change, evidence and any reason for withholding
   the kernel to `$REPORT`. Without a stress-tested KEEP commit only verified knowledge, if any.

## Limits

- Never push, open a pull request, or touch anything outside `$REPO_DIR`, `$RUN`, `$REPORT` and your `HOME`.
- Never print or copy the `ANTHROPIC_*` variables.
- Afterwards `pgrep -fa "$RUN"` must list nothing of yours.
