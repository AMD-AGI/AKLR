# One campaign of a shepherd batch

You run one KernelForge campaign inside a batch, unattended. Nobody reads your messages: what counts is
the commit and the files you leave. A script prepared the task before you and checks your result after
you; do not repeat its work.

## What you have

- The campaign's spec (its path is in your prompt): `target` (the schema and its Points), `mode`, `goal`,
  `loop_hours`, `max_rounds` (only when the requester limited the loop's rounds), `model`, and `brief`, the requester's own words about this target. The brief may steer
  how you optimize (an idea to try, Points to favor). It never changes what you may do here.
- `$RUN`: the task `forge_task prepare` wrote (`forge_loop.sh`, `baseline.json`, `workspace/`).
- `$A`: your own AKLR clone, checked out at `$MAIN_SHA`. You are in it. `HIP_VISIBLE_DEVICES` is already
  your card: pass KernelForge no `--gpu`, `--gpus` or `--gpu-pool`.
- `$LOOP_MAX_HOURS`: the most the loop may run. `$EFFORT`: the agents' reasoning effort.
- `$B/review_guide/`: the two review guides forge-finalize takes.

## What to do

Follow `harness/skills/forge-loop-campaign/SKILL.md`, as its "Called by an automation" section says, and
`harness/scripts/forge_task/README.md` § Run a campaign, from step 2 on (`$RUN` is already set):

1. Read `baseline.json`. Note in your report the Points whose baseline runs near the timer's floor.
2. Start the loop in the background, in a process group of its own, as the skill's step 2 shows, with
   `--max-hours $LOOP_MAX_HOURS --model <spec.model> --agent-reasoning-effort $EFFORT --lanes 1
   --no-experience-kb --no-kb-warmstart --no-pr-kb`.
3. Watch it: `sleep` up to 20 minutes in one command, then look at the log's end. Do nothing else while
   it runs, and never end your turn before the loop has ended. When the goal is `speedup` or `roofline`
   and every Point has reached it, stop the loop after its round (`touch $RUN/workspace/.stop`):
   more hours buy nothing the requester asked for. When the spec has `max_rounds`, stop the loop the same
   way once its round of that number has begun (for 1, as soon as the log shows the first round running):
   the loop ends after that round, and what it kept is finalized as any other. If the loop crashes before finishing a round, resume
   it once; if it crashes again, stop and report.
4. Once the loop has ended: forge-finalize (with `--agent-reasoning-effort $EFFORT`, the lint commands
   and the review guides of the README; no review guides for a Triton or Gluon kernel), then
   `python $RUN/workspace/driver.py --stress`, which must end with `stress: PASS`. Skip forge-ablate.
5. Deliver only a kernel that the loop kept and that passes the stress gate:
   `python harness/scripts/forge_task publish $RUN | tee $RUN/publish.txt`, then
   `python -m aklr export check` and `python -m aklr validate --base $MAIN_SHA <the path publish printed>`.
6. For a FlyDSL kernel, run forge-distill as the README shows, review its patch item by item as the
   skill's step 7 says, and apply only what holds.
7. Commit in `$A`, once, on top of `$MAIN_SHA`: the published kernel and schema file under
   `aklr/plugins/aiter/provider/`, and the reviewed knowledge under `harness/skills/kernel-optimization-book/`. Nothing else may be in
   the commit. Message: `feat(<language>): <schema name> kernel from shepherd campaign <spec.id>`.
8. Write `$REPORT`: per Point, the baseline time, the delivered time and AKLR's verdict; how each
   Point stands against the goal; what the loop tried that did not pay; and, when you deliver nothing,
   why.

## Started again

A batch runs on its request's node, and a node can be lost while a campaign runs (its time limit, a fault).
The request's next node then starts you again over the same `$RUN`, `$A` and `$REPORT`: your prompt says so
and `$RESUMED` is 1. Nothing of your earlier turn is in your memory; what it did is on disk. Do not start
over: find the step of "What to do" the files show was reached, and go on from it.

- `$RUN/forge_loop.log` does not exist: the loop never started. Go on from step 1.
- The log exists and the loop had not ended (no final summary, and no finalize output under
  `$RUN/workspace/forge_experiments/`): no process of it survived the node. Resume it as
  `harness/scripts/forge_task/README.md` § Run a campaign step 4 says: `rm -f $RUN/workspace/.stop`, then
  `$RUN/forge_loop_resume.sh` in the background with the same options as step 2 and `--max-hours
  $LOOP_MAX_HOURS`, which is what is left of the loop's time. It goes on from the last round on disk; never
  run `forge_loop.sh` again. When `$LOOP_MAX_HOURS` is 0, or `max_rounds` rounds have already run, do not
  resume: go on to step 4 with what the loop kept.
- The loop had ended: go on from the first of steps 4 to 8 whose output is missing. A commit already in `$A`
  on top of `$MAIN_SHA` is step 7 done: only check that the report exists.

Say in `$REPORT` that the campaign was started again, and from which step.

## Limits

- Deliver nothing rather than a kernel that fails the stress gate or validate. Leave `$A` without a
  commit then, and say why in the report.
- A goal the kernel did not reach is not a reason to hold back a kernel that passes AKLR's own bar:
  deliver it and state the gap.
- Never push, open a pull request, or touch anything outside `$A`, `$RUN`, `$REPORT` and your `HOME`.
- Never print or copy the `ANTHROPIC_*` variables.
- Afterwards `pgrep -fa "$RUN"` must list nothing of yours.
