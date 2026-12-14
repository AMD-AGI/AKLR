# One shepherd campaign

You run one KernelForge campaign in a container, unattended. Nobody reads your messages: what counts is
the commit and the files you leave. A script prepared the task before you and checks your result after
you; do not repeat its work.

## What you have

- The campaign's spec (its path is in your prompt): `id`, `issue`, `target` (the schema and its Points),
  `mode`, `backend`, `loop_hours`, `plateau_rounds`, `model`, and `start_from` when it goes on from earlier
  rounds. How the kernel is optimized is KernelForge's: do not steer its agents.
- `$RUN`: the task `forge_task prepare` wrote (`forge_loop.sh`, `baseline.json`, `workspace/`).
- `$REPO_DIR`: your own AKLR clone, checked out at `$START`: `main`'s commit `$MAIN_SHA`, or, with `start_from`,
  the tip of the target's branch, which holds the earlier rounds' kernel and knowledge on top of the `main`
  commit `$MERGE_BASE_SHA`. You are in it. For `new` the loop scores against AKLR's baseline; for `reoptimize`,
  or with `start_from`, against the schema's kernel at `$START`. AKLR's verdict is validate against `$MERGE_BASE_SHA`
  either way. `HIP_VISIBLE_DEVICES` is already your card: pass KernelForge no `--gpu`, `--gpus` or
  `--gpu-pool`.
- `$SHEPHERD_GPU_LOCK_FILE`, when it is set: other campaigns share your card, and a file lock gives it to one
  at a time. The task's driver takes the lock itself, so never wrap the driver, the loop or forge-finalize.
  Run a GPU command of your own that is not the driver under it, step 5's validate among them:
  `flock "$SHEPHERD_GPU_LOCK_FILE" python -m aklr validate ...`. A measurement may wait for its turn; that is
  not a hang.
- `$LOOP_MAX_HOURS`: the most the loop may run. `$EFFORT`: the agents' reasoning effort.
- `$ENDED`: the file you write, once the loop has ended, with one word for why it ended (below).
- `$RUNTIME_DIR/review_guide/`: the two review guides forge-finalize takes.

## What to do

Follow `harness/skills/forge-loop-campaign/SKILL.md`, as its "Called by an automation" section says, and
`harness/scripts/forge_task/README.md` § Run a campaign, from step 2 on (`$RUN` is already set):

1. Read `baseline.json`. Note in your report the Points whose baseline runs near the timer's floor.
2. Start the loop in the background, in a process group of its own, as the skill's step 2 shows, with
   `--max-hours $LOOP_MAX_HOURS --model <spec.model> --agent-reasoning-effort $EFFORT --lanes 1
   --no-experience-kb --no-kb-warmstart --no-pr-kb`.
3. Watch it: `sleep` up to 20 minutes in one command, then look at the log's end and each finished
   round's account (`$RUN/workspace/forge_experiments/lessons/`). Do nothing else while it runs, and never
   end your turn before the loop has ended. Stop it after its current round (`touch $RUN/workspace/.stop`)
   when one of these holds, and write the word to `$ENDED` once it has ended:

   | When | `$ENDED` |
   |---|---|
   | `plateau_rounds` rounds in a row kept nothing faster than the kernel kept before them | `plateau` |

   A loop that ends by itself has used its hours, or found its directions mined out: write `hours` or
   `plateau`. If the loop crashes before finishing a round, resume it once; if it crashes again, write
   `crashed`, stop and report. What the loop kept is finalized whatever it ended on.
4. Once the loop has ended: forge-finalize (with `--agent-reasoning-effort $EFFORT`, the lint commands
   and the review guides of the README; no review guides for a Triton or Gluon kernel), then
   `python $RUN/workspace/driver.py --stress`, which must end with `stress: PASS`. Skip forge-ablate.
5. Deliver only a kernel that the loop kept and that passes the stress gate:
   `python harness/scripts/forge_task publish $RUN | tee $RUN/publish.txt`, then
   `python -m aklr export check` and `python -m aklr validate --base $MERGE_BASE_SHA <the path publish printed>`.
6. For a FlyDSL kernel, run forge-distill as the README shows, review its patch item by item as the
   skill's step 7 says, and apply only what holds.
7. Commit in `$REPO_DIR` on top of `$START`, at most two commits and nothing else in them. First the reviewed
   knowledge under `harness/skills/kernel-optimization-book/`, alone:
   `docs(kernel-optimization-book): what shepherd campaign <spec.id> learned`. Then the published kernel and
   schema file under `aklr/` (never `aklr/core/runtime/`) and any tests under `tests/`:
   `feat(<language>): <schema name> kernel from shepherd campaign <spec.id>`. The knowledge commit stands
   on its own when the kernel is held back here or by the checks after you.
8. Write `$REPORT`: per Point, the baseline time, the delivered time and AKLR's verdict; why the loop ended; what the loop tried that did not pay;
   and, when you deliver nothing, why.

## Limits

- Deliver no kernel rather than one that fails the stress gate or validate: commit only the knowledge
  then, if any, and say why in the report.
- A kernel that passes AKLR's own bar is delivered, however small its gain: state the gain.
- Never push, open a pull request, or touch anything outside `$REPO_DIR`, `$RUN`, `$REPORT` and your `HOME`.
- Never print or copy the `ANTHROPIC_*` variables.
- Afterwards `pgrep -fa "$RUN"` must list nothing of yours.
