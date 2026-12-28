---
name: start-op-work
description: Start work on an AKLR op for a model - find where the model's time goes and which calls AKLR already serves, decide whether the work is new Points, a new kernel, a new op or a new plugin route, and take the first steps of each in the right order, with the stop rules that keep a kernel from being written where it cannot pay. Use when asked to add, cover, speed up or optimize an op or a model in AKLR, when handed an op task as a subagent, or before briefing another agent on one.
---

# Start AKLR op work

For an agent that has an op task and has not worked in AKLR before. This skill orders the work and names what to
read at each step; the rules themselves are in the files it points to, and those win where this page disagrees.

## Read first (15 minutes)

| File | What you need from it |
|---|---|
| `AGENTS.md`, `tests/AGENTS.md` | protected code (`aklr/core/runtime/`), tests first; tests are fast, use the toy kernels in `tests/op_case.py` with mocks at the system boundary, and keep fixtures where they are used |
| `docs/ops_tutorial.md` § 0 | contract, reference, baseline, api, schema; axis, scenario, workload (Point) |
| `aklr/plugins/aiter/README.md` § Workflow, § The kernel section and ABI | export → fill → check → validate; what a kernel may not do |
| `aklr/plugins/README.md` § Call flow, § Rules for routes | how a framework call reaches an op, and when it falls back |
| `aklr-kernel-rules` skill | what a kernel must do to be served, how AKLR times it, how to A/B and roll one back |
| `docs/acceptance_criteria.md` | a kernel needs 1.05 over the baseline on a workload; a new route needs 2 % end to end |

Words used below: a **Point** is one scenario at one value of its var axes; a Point is **served** when a committed
kernel there is measured correct and at least `AKLR_MIN_SPEEDUP` (1.05) faster than the baseline.

## Step 1: measure before choosing an op

Do these on the target GPU with the model and serving configuration the task names (a remote node: the
`remote-gpu` skill). Record the image, the model revision and the command with every number.

1. **Where the time goes.** Capture a trace of the workload's dominant phase (`kernel-optimization-book`, `profile.md`) and list the
   kernels by share of GPU time, with shapes and the module that calls each. A share is of that phase, at that
   concurrency: say which.
2. **What AKLR already does there.** Run the server once with `AKLR_TRACE=all`; each distinct call is logged once:
   `grep '\[aklr op\]'` gives the contract, the Point and `result=served` or the `FallbackReason`.
3. **Which Points the model calls.** Run it with `AKLR_EXPORT=1` and `AKLR_EXPORT_DIR` outside the checkout, then
   `python -m aklr export --language <language>`. The Point set is complete; the counts are not throughput
   weights (a CUDA graph replay is not counted).

Then place the op in one row. The fallback reason decides most of it:

| What step 2 and 3 show | The work | Start at |
|---|---|---|
| `no_workload`: the op exists, the shape is not a Point of any kernel | add Points to a kernel, or a kernel for the scenario | Step 3 |
| `not_measured`: a kernel lists the Point, CI has not measured it | nothing to write: find the PR that carries it; to serve it locally before it merges, `AKLR_MEASURED_DIR` | - |
| `not_qualified` or `inaccurate` | a faster or correct kernel for those Points | Step 3 |
| `out_of_contract` | read why the route or the contract declines; a contract is not changed to fit a kernel (`bad-cases`) | Step 2 |
| no `[aklr op]` line for the call | no route or no op reaches it: a new op, a new route, or both | Step 2 |

## Step 2: a new op or route

Only when no existing contract covers the computation. In this order:

1. **Capture the real call before writing the contract.** Hook the framework function and record, for a real
   request, every argument's shape, dtype, contiguity and which are `None`, plus the invariants between them.
   A contract written from reading the source is a guess: flags and environment variables of the recipe change
   which arguments arrive.
2. **Write the op** as `docs/ops_tutorial.md` § 6 says (contract, reference from the math, baseline that calls the
   framework's own function, api), test-first with the `tdd` skill. A plugin op and its route:
   `docs/sglang_plugin_tutorial.md` or `docs/vllm_plugin_tutorial.md`.
3. **Time the baseline class** on the captured shapes, in the image, before any kernel exists. That number, not
   the trace's, is what a kernel is judged against.
4. The op's code goes in a PR of its own, before the kernel's (`open-pr` step 2).

## Step 3: decide whether a kernel can pay

Stop and report, without writing a kernel, when any of these holds:

- **The op is a small share.** Its time, at the row counts and sizes the workload really sends, is under about
  3 % of the phase it runs in. A kernel 1.5 times faster on a 3 % op gains 1 %.
- **The baseline is at the roof.** Compute the baseline's FLOP/s or bytes/s against the best any kernel of that
  family reaches in the tree (`kernel-optimization-book` § By symptom, `gemm/attribution.md`). Under 5 % of headroom cannot reach 1.05.
- **The baseline sits on the timing floor.** A call near 4 µs reads as parity in CI whatever the kernel does
  (`kernel-optimization-book`, `pitfalls/profiled_timer_floor.md`).
- **The existing kernels, recast to the shape, already lose.** Copy a committed kernel of the family, set the
  shape, and run it through `python -m aklr validate`: a quick probe of what the family can do there.

Give each regime its own kernel file: small row counts (launch and latency bound) and large ones (compute bound)
are different kernels (`forge-loop-campaign` § Before step 1).

## Step 4: write, validate, deliver

1. Write or tune the kernel: `kernel-optimization-book` first for the op and the symptom, then `docs/forge_task.md` or the
   `forge-loop-campaign` / `geak-campaign` skills for an agent-run loop. One change a round; keep a change by its
   measurement, not by its reasoning.
2. `python -m aklr export check`, then `python -m aklr validate --base origin/main --stages audit,bench <schema>`
   on the target GPU. Read the result per Point with `read-validation`. Never write `accuracy`, `speedup` or
   `microseconds` into a schema: only CI does.
3. A new route, or a route that handles more cases, also needs the end-to-end pair: the same server with the op
   off (`AKLR_DISABLE=<contract id>`) and on, everything else equal, repeated in swapped order.
4. Open the PR with `open-pr`; go through `bad-cases` first.

## Traps that cost a day

- **Python.** The repository needs Python 3.11 or later, and GPU-marked tests skip without the GPU: run the tests
  in the runtime image on the node, not on a login host. A skip is neither red nor green.
- **A local pass is not a measurement.** `validate` on your node decides nothing; CI measures after `ci:gpu`.
  Compare validate's baseline time with a steady loop of the same call: where they differ by more than a few
  percent, a 1.05 pass at that Point does not show a faster kernel.
- **Partial chunks.** A prefill of N rows arrives as full chunks plus a remainder, and the remainder's row count
  is a Point of its own: check `no_workload` lines for remainder sizes before reporting coverage.
- **Compiles under load.** A kernel compiles at its Point's first call. After a server reports ready, look for
  compile lines and scheduler gaps of several seconds in the log before trusting a throughput number.
- **One arm, one change.** An end-to-end pair differs in exactly one thing; a different node, day, image or
  recipe flag makes it two numbers, not a comparison. State the run-to-run spread before calling a gain.
- **Shared nodes.** Use only the job and GPUs you were given; another process on a card makes its timings
  meaningless (`rocm-smi --showpids`).

## Briefing another agent

A brief that lets an agent start without asking: the goal and the model, image and recipe; the row of Step 1's
table the op is in and the evidence for it; the node, job and GPUs it may use; the stop rules of Step 3 with
their thresholds; what it may not do (push, write to GitHub, edit `aklr/core/runtime/`); and what to hand back
(patches, measured numbers with their paths, what was inferred, what did not run).

## Completion

Report: the op's share and how it was measured; the row it was placed in; what was written (contract, route,
kernel, Points) or which stop rule ended the work; validation per Point; the end-to-end pair if one was needed;
and everything not run.
