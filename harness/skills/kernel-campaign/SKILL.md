---
name: kernel-campaign
description: Use to make many AKLR kernels faster at once on one machine with several GPUs, each at up to dozens of Points. One lead agent has a subagent or more on every kernel and keeps the GPUs busy through gpulock. For a single quick change of a kernel, use kernel-optimization-book.
---

# Kernel campaign: many kernels, many agents, one machine

You lead the campaign. Subagents optimize the kernels, and the GPUs of the machine are shared through `gpulock`. How a kernel
becomes faster, and when a direction is exhausted, is for the agents to decide.

## The campaign directory

Every kernel to optimize has a directory `campaign/<id>/`. When nobody prepared them, make them first.

| File | What it is |
| --- | --- |
| `task.json` | The goal, the op's directory, the language, the GPUs that one call takes (`ranks`), and `hours_left`, if there is a limit |
| `schema.json` | What the kernel computes, and its Points in `workloads`. It has no kernel, and nobody changes it |
| `best/` | The best kernel so far, or the one to start from: `kernel.py` with the entry point `run`, and the modules it imports relatively. Empty when the first one has to be written |
| `notes.md` | What was tried and what it gave, also what failed. The shared memory of all agents, and of a later campaign |
| `ending.txt` | Written last: `goal` when every Point has the speedup that was asked for, `exhausted` when no promising direction is left |

Only `campaign/` survives the machine. Whatever is not in `best/` and `notes.md` is lost, so save every gain at once.

## Lead

1. Read all tasks. Start one subagent for **every** kernel in your first answer, all in the background, before you study any of
   them yourself. Give each its `campaign/<id>/`, this skill and what you know, and leave the way to it.
2. While GPUs are free (`gpulock status`), start more: another range of Points of a kernel with many, another idea, a rewrite.
   20 to 30 agents at work are normal for 8 GPUs, because an agent mostly thinks and compiles. Prefer the kernels that are
   furthest from their goal. When jobs wait in the queue all the time, start no more.
3. Whenever a subagent ends, start the next one at once, before you wait for the others: on the same kernel with fresh eyes and
   what `notes.md` calls promising, or on another when nothing is left to try there. Keep as many at work as at the start until
   the time is nearly up or every kernel has an `ending.txt`. A kernel is exhausted when an agent that did not write the best
   version finds nothing better.
4. Tell the others what one found when it applies to their kernels too.
5. Do not optimize a kernel yourself: while you do, nobody hands out work.
6. Tell every subagent the time by which it has to save, and look at the clock (`date`) whenever one ends. Start none that
   could not finish a validation any more; that takes about 10 minutes. Then see that every `best/` and `notes.md` is saved.
7. End only when every kernel has an `ending.txt`, or when the time is up. That all subagents have ended is no reason to end:
   while there is time and a kernel without an `ending.txt`, start more. Do not end while subagents work.

## Subagent

Work in a git worktree of AKLR of your own, on a local disk, so that no other agent changes your files.

**CPU and GPU code are two scripts.** Whatever gives the same result without a GPU is CPU code.

- Run the CPU script directly: it compiles FlyDSL, generates the inputs, computes the reference answers and analyzes results.
  It saves what it produces to disk.
- Submit the GPU script with `gpulock`. It only reads what the CPU script saved, compiles Triton, runs the kernel, compares with
  the reference answers, times and profiles.
- Shapes, dtypes and compile options have to be the same on both sides, and so has `FLYDSL_RUNTIME_CACHE_DIR`. Otherwise FlyDSL
  compiles again while it holds the GPU.
- Load a kernel as AKLR does, with `BuiltKernel.build` and `bind` as in [scripts/stress.py](scripts/stress.py). A `run` that is imported
  directly may generate the FlyDSL code again in every call, about 1,000 times slower than the kernel itself.
- Starting Python and opening the GPU takes seconds, and a kernel microseconds. Compare many variants and Points in one GPU script.

```bash
python3 harness/skills/gpu-lock/gpulock run -q 64 -n "<id>: <what>" -- timeout 900 python gpu_script.py
```

`-q 64` is for a machine that the campaign has to itself. On a shared one, follow the gpu-lock skill. A kernel of several GPUs
takes `-N <ranks>`. Run it in the background and go on with CPU work.

**What counts as better.** Your own timings only guide you. Before a version replaces `best/`, let AKLR judge it in your worktree:

1. `python harness/skills/kernel-campaign/scripts/write_schema.py campaign/<id>/schema.json <op> <kernel directory>` writes the schema
   file with the kernel and prints its path. Commit it.
2. `aklr validate --validators audit,bench --num-trials 7 --base HEAD~1 --out <directory> <path>` under `gpulock`. The base has to hold
   the present best with its measurements, so that both run on the same GPU in turns. Set `AKLR_MIN_SPEEDUP=0`, or a small gain
   is not compared.
3. It is better when it is accurate at every Point and faster over all of them in every trial. A version that is faster only at
   some Points is worth a note: AKLR can serve each Point with another kernel.
4. A kernel may have to share the GPU: run `scripts/stress.py <path>` under `gpulock` too.

Then replace `best/`: write the new files to a directory beside it, look again whether another agent was faster meanwhile, and move
it into place. Add a line to `notes.md`, also for what was not better.

**Limits.** The kernel has to be right for every input its schema allows. Do not cache results, recognize the test's inputs, skip
work, lower the precision or touch the timing. A result beyond what the hardware can do is an error.

**Knowledge**, as far as it helps: [kernel-optimization-book](../kernel-optimization-book/SKILL.md) on kernels for this GPU, and
[aklr-kernel-rules](../aklr-kernel-rules/SKILL.md) on what AKLR accepts. Where they describe another way to run a campaign, this skill
counts.

Before a kernel is exhausted, have an agent that did not write it read the best version for anything the limits forbid.
