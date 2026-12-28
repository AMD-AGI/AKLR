---
name: diagnose-inference
description: Find what limits the throughput or latency of an LLM serving workload from its profiler traces - account for all of the step's time, locate each hotspot in the engine, explain why it is slow with evidence, and bound the end-to-end gain. Runs AMD's TraceLens on SGLang or vLLM traces and writes hotspots.json and a readable diagnosis. Use when given serving traces and asked where the time goes, what to optimize, or how much a faster part could give. It does not capture traces, run the workload or change code.
---

# Diagnose an inference workload

Input: the engine's traces of a steady window, the metrics measured without the profiler and their noise, and the server's log
of that measurement where there is one.

Result: `hotspots.json` for programs, and `diagnosis.md` for people, where the caller asks for them. They say where the time goes and why. Who could make it
faster, and with what, is decided elsewhere.

The sections ask what has to be known for a sound answer. Take them in the order that fits the evidence, go back when a finding
changes an earlier answer, and ask other questions where these do not suffice. The most visible kernel is often not what
limits the metric.

## 1. Fix the question

Name the metric, the workload and its concurrency. The model, precision, load and hardware are fixed. Take performance
numbers only from the run without the profiler, because profiling slows the server.

## 2. Check that the trace is complete

- Every rank has steps and GPU kernels, of prefill and of decode.
- With replayed graphs, the graphs' own captures are there too. A graph's kernels have shapes and stacks only in them. Find
  the capture of each replayed graph: of the batch size in the step annotation, and where several have it (SGLang captures
  one with candidate filtering and one without), the one whose kernels are the replay's, but for a few copies and fills at
  its start. With speculative decoding the drafter and the model have a capture each.
- The kernels' time in a step fits the step's duration. A gap that no wait explains is lost data.

If a part is missing, set `complete` to `false`, say what is missing, and report only what the rest confirms.

## 3. Find the phase that decides the metric

Queueing, prefill, decode, or one disturbing the other? The server's log shows how many requests ran and waited over time. The mean and the P90 can have different causes. Total throughput at a
fixed concurrency follows the time of all steps. P90 TPOT follows the slow decode steps, often those that a prefill
interrupts.

Traces of single phases hold a number of steps that says nothing about the workload. Weigh the phases first: the steps each
takes for one request's tokens at this concurrency, times the duration of a step. The step annotations give the tokens of a
prefill step. With speculative decoding a decode step yields the accepted length, which a load of random tokens sets in the
serving recipe (SGLang: `SGLANG_SIMULATE_ACC_LEN`).

The sum has to fit the time measured without the profiler. When it is too long, compare the time in which the GPU works: a
profiler slows the CPU, so idle time that does not fit is the profiler's. Leave it out and say how much. Each `share` below
is of the fitting whole.

## 4. Account for all of the time

Run TraceLens's own skill first, in full. Where it is not installed yet, `scripts/install_tracelens.sh <commit>` of this skill puts
it into the current directory, as `TraceLens/` and `venv/`. Take the commit that split the traces, when the caller names it. Read
`TraceLens/TraceLens/Agent/Analysis/skills/analysis-orchestrator/SKILL.md` and its `reference.md`, and follow them with this
config, scope `multi_trace`, locally in the virtual environment `venv`. Nobody answers questions: the config has all that it
asks for, and the analytical roofline stays off. Start its subagents for every category that it names.

Before that, copy the captures that step 2 found for rank 0, of the model and of the drafter, into a directory of their own.
From the whole folder TraceLens can take the wrong one of a batch size, which loses kernels, and it reads every file for that.

```yaml
analysis_mode: inference
output_dir: <workspace>/analysis
enable_pseudo_ops: true
group_by_num_kernels: true
include_call_stack: true
group_by_parent_module: true
aggregation: {policy: combine_by_node}
jobs:
  - phase: prefill
    node: 0
    platform: MI355X
    trace_path: <traces>/<prefill trace of rank 0>
  - phase: decode
    node: 0
    platform: MI355X
    trace_path: <traces>/<decode trace of rank 0>
    capture_folder: <workspace>/captures
```

`analysis/analysis.md` and the findings beside it are evidence for the steps below, not the answer. They see one rank, and the
system-level part only the first job: look at decode's idle time and overlap yourself. TraceLens ends with 0 even when it
could not join a capture. Compare the kernels and the time of each report with the trace, and take what differs from the trace
itself. A bandwidth above the hardware's limit means that its model of the operator assumes more work than is done. Add its
multi-rank communication report, `TraceLens_generate_multi_rank_collective_report_pytorch`, for the differences between ranks.

Then divide the wall-clock time of a step of each phase, each moment in one class, so that they add up to 100%:

| Class | Ask |
|---|---|
| GPU computation | Is each call needed? Limited by arithmetic, memory bandwidth or launches? |
| Communication | A slow transfer, or waiting for another rank? Could it overlap with computation? |
| Copies and data movement | Is the amount needed? Does it block computation? |
| GPU waits for the CPU | Which code makes it wait: scheduling, batching, Python, launches, synchronization? |
| GPU waits for another rank | Which rank is slow? The same one in every step? |
| No work | Is it the load itself, or a limit of the server? |
| Unknown | Which evidence is missing? |

List the time in which computation and communication overlap apart, and never add up the two. A communication kernel's
duration contains its wait: compare the same call on all ranks.

## 5. Locate

For each large class name the function of the engine that causes it, with its file and line from the trace's stacks (where the
function starts), its shapes with a dtype for each, the calls in a step and the time of one. Add the names of interfaces that
stand in the stack around it, `<...>`. Copy the stack itself, from the engine's function down to the function that launches the
kernel: whoever replaces the call has to know what really ran, which the source of another version does not show. Join the launches of one function with the same shapes into one hotspot, whatever calls it.

## 6. Explain, and try to refute it

Too much work, slow work, or waiting? How far is it from the hardware's limit? State a cause that the trace could contradict,
then look for the contradiction: other shapes, other steps, other ranks. For a cause that the
traces do not settle, say so in `why`, and name in `diagnosis.md` the measurement that would settle it.

## 7. Bound the gain

`share` is the part of the metric's total time that the hotspot decides, not of the GPU's busy time. Work that something
else hides behind does not count. Removing the hotspot gives at most `1 / (1 - share) - 1`. `max_gain` is what is realistic
at the hardware's limit: 10% of the time made 1.3 times faster gives 2.4%. The limit is the slowest of arithmetic, memory and
links for the work of the call, with the peaks in `mi355x.json` (weights below 8 bits compute at the rate of the activations)
and 77 GB/s in each direction of a link between two GPUs. Add 2 us for each launch that the call cannot do without. Say in
`evidence` which one limits, and the rate that the call reaches now. It is an upper bound: do not lower it by a guess of what
an author will manage, and where the work is not known, such as the experts that a step reads, take the least it can be and
say so. A hotspot whose `max_gain` is below the noise belongs in the list too: several of them can be worth it together. Leave out
only those too small to matter even so, and give their sum in `diagnosis.md`.

With a diagnosis of the round before, check first that the time which was to shrink did shrink.

## Write the result

`hotspots.json`, the largest `max_gain` first:

```json
{
  "complete": true,
  "missing": "",
  "hotspots": [
    {
      "id": "moe-gate",
      "metric": "total_token_throughput",
      "where": "decode, GPU computation: the gate of every expert layer",
      "why": "three launches for each layer, each limited by its launch",
      "call_site": "sglang/srt/models/example.py:120 MoEGate.forward",
      "stack": ["sglang/srt/models/example.py:120 MoEGate.forward", "aiter/ops/gemm.py:88 gemm"],
      "shapes": ["[48, 4096]", "[4096, 256]"],
      "dtypes": ["bfloat16"],
      "calls_per_step": 58,
      "share": 0.06,
      "max_gain": 0.04,
      "confidence": "confirmed",
      "evidence": "analysis/perf_report_csvs/..., rows ...: 58 calls, 41 us each, the same on all ranks"
    }
  ]
}
```

- `id`: a short slug. Keep the id of a hotspot that the round before had, also for the largest part of one that you split.
- `share`, `max_gain`: fractions of the whole.
- `confidence`: `confirmed` when the traces settle that this call site decides this share, also where the cause is open.
  Otherwise `hypothesis`, for example when the share could be the profiler's.
- A hotspot is what one kernel could replace: one function with its shapes, or consecutive short launches of one layer that
  one kernel could do. For such a chain `call_site` is the function around it, `stack` and `shapes` name its parts, and
  `max_gain` is that of the one kernel. Count no launch in two hotspots.
- Every text is filled in, and ids are unique.

Check it with `python3 harness/skills/diagnose-inference/scripts/check_hotspots.py <hotspots.json>`, and fix what it reports.

`diagnosis.md`, at most two pages: the answer in two sentences, the table of all time, a paragraph for each hotspot with its
evidence, what changed since the round before, and what is unknown. No host names and no paths outside the workspace.
