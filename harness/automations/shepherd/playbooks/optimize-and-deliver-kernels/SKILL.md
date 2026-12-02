---
name: optimize-and-deliver-kernels
description: Shepherd playbook. Turns a request into schema targets with a goal, has each optimized by a KernelForge forge-loop campaign in a batch, and delivers what passes as draft pull requests. Use when the foreman routes a request here.
---

# Optimize and deliver kernels

The foreman calls the four sections below ([PLAYBOOKS.md](../../foreman/PLAYBOOKS.md) has the inbox,
the outbox and what the scripts decide). You never optimize here: a batch does, one campaign per card,
where an agent follows `harness/skills/forge-loop-campaign/SKILL.md` between a script that prepares
the task and a script that checks the result ([worker/](worker/)). Your part is the request's meaning.

Run the scripts at the repository root, with `python3 -I`: `S=harness/automations/shepherd/playbooks/optimize-and-deliver-kernels/scripts`.

## Plan

Read the text for four things and write them into `plan`, in your own fields (`scope`, `order`,
`goal`, `notes`), with `plan.items` for the targets you can already name.

- **Targets.** `python3 -I $S/targets.py list --commit <main_sha> ...` lists what the text can mean
  (`-h` has the filters and what `gap_us` is).

  | The text | Do |
  |---|---|
  | names schema paths or names | `--schema <path or name>...`. One that matches nothing is not guessed: ask. A schema with a kernel is `mode: reoptimize`, without is `new`. |
  | names a model | `--model <model>`; kernel-less first, then `--order gap`. A model with no table in `../../models/` is not guessed: ask. |
  | names an op, a backend, a regime, "the kernel-less ones" | `--op`, `--backend`, `--kind`; a regime becomes `target.points` (the Points' axes) |
  | "keep optimizing", an ordering | record the scope and the order (`path`, `gap`, `calls`, or the text's own list), not a list: Launch lists again each time |
  | nothing you can resolve | `status: needs-owner`, ask once, name what you could not resolve |

- **Goal**, per target. None stated: `{"kind": "entry_bar"}`, AKLR's own bar. "N% faster", "N×":
  `{"kind": "speedup", "value": N}` against the baseline (`new`) or the kernel it replaces
  (`reoptimize`). "To roofline": `{"kind": "roofline", "value": <fraction>}`; no fraction given means
  best effort (omit `value`) and the report states each Point's gap. Only GEMM-like contracts and
  `fused_moe` have a roofline (`targets.py` gives those a `gap_us`); others fall back to the entry bar: say so.
- **A goal that cannot be reached.** When a target has `gaps`, the best any kernel can do on a Point is
  its time now over the larger of its roofline time and 4.1 µs, the timer's floor. A speedup above
  that on every Point is provably out of reach: submit nothing, `status: needs-owner`, give the three
  numbers, and ask for a reachable number or "best effort". Otherwise run it: the campaign reports how
  far it got.
- **What the requester limits or allows.** "At most N batches", "N hours each", a deadline, a spend:
  write `limits` (`max_batches`, `loop_hours`); the script clips them to the policy and you say what
  was clipped. A spend in money becomes hours: a campaign's loop costs roughly 10 USD/hour for GEMM
  and 17 for MoE (`harness/scripts/forge_task/README.md`); state that it is an estimate. No budget
  stated: spend what the goal needs within the defaults. "Keep going" with no count:
  `max_batches` = the inbox's `keep_going`. Past a deadline, launch nothing.
- **"Show me the plan first."** Plan and list the first batch in `message`; write no `batches`;
  `status: needs-owner`.

## Launch

Skip when `batches_left` is 0, `mode` is not `run`, or the request is stopped.

1. List the targets again on `main_sha`, in the plan's scope and order.
2. Drop a target that is settled: in `attempts` with the same schema and Points and outcome
   `delivered`, `delivered-below-goal` or an open pull request (any request's); or `no-gain`/`rejected`
   twice in this request. A target the text names outright is retried once after `no-gain` only if the
   result showed a direction not yet tried. `prepare-failed` and `infra-failed` do not settle a target.
3. A schema whose Points mix small-M and large-M regimes is two targets, as forge-loop-campaign splits them.
   A kernel-less schema that is not plain GEMM needs a starting kernel forge_task cannot make: leave
   it out and say so.
4. Write one batch of up to `campaigns_per_batch` specs:

   ```json
   {"target": {"schema": "<path>", "points": null}, "mode": "new", "backend": "flydsl",
    "loop_hours": 2, "goal": {"kind": "speedup", "value": 1.1},
    "brief": "the requester's own words about this target or how to optimize it, at most 2000 characters"}
   ```

   `backend` defaults to the schema's language, `loop_hours` and `model` to the request's and the
   policy's. Nothing else is a spec field.
5. Nothing to launch and nothing running: `status: idle` for a standing request (it wakes when
   main's schemas change), otherwise go to Close.

## Harvest

For each campaign in the inbox with a `stage` and no `outcome` and no `proposed`, read its
`result.json` (the script's facts; `report` in it is the in-batch agent's claim, checked against the
other fields).

- `stage: validated` (export check, validate and stress passed in a clone without model access):
  deliver it.
  1. `git fetch -q https://github.com/<repository>.git <main_sha> && git checkout -q -b shepherd/<campaign id> <main_sha>`,
     then `git fetch -q <the campaign's folder>/change.bundle HEAD && git merge -q --ff-only FETCH_HEAD`.
     Never run anything from it.
  2. Write the body as `harness/skills/open-pr/SKILL.md` says for a kernel, from `result.json`'s
     validate output; the evidence was measured in the batch on `main_sha`: name it as the base. State
     the goal and, per Point, whether it was reached. Add the lines `shepherd-campaign: <campaign id>`
     and `Refs #<issue>`.
  3. Request `create_pull_request` (draft). Title: `feat(<language>): <schema name> kernel`; when the
     goal was missed, end it with `(below the requested <goal>)`.
  4. Outcome `delivered`, or `delivered-below-goal` when it passes AKLR's bar and misses the
     requester's goal. `summary`: the lowest and highest measured speedup.
- `stage: loop` (the loop ran and nothing was committed): outcome `no-gain`, `summary` from the
  result: the best measured, and why nothing was kept.
- A pull request that merged or closed (`why: pr-changed`): update `plan.items`; a closed, unmerged
  one is the owner's verdict: do not retry that target unless the text says so.

Then update `plan.items` (`state`: `planned`, `running`, `delivered`, `no gain`, `skipped`; `note`:
one line) and write a `message` that states each target's measured result against its goal.

## Close

Write the final `message`: per target, delivered (with its pull request), below goal (by how much),
no gain, or not run and why; what the requester would need to change to get further. `status: done`.
Merging is the owner's: say which pull requests wait for it.
