# <Model line>: fusion map

<!-- One page per model line, about 110 lines for one framework and checkpoint (more configurations: more rows, not more prose). Plain, exact English; no filler; every claim either measured
(say where) or read from source (file:line) or marked (inferred). Use the skill's vocabulary: launch, chain, tier A /
A+ / B, heavy / whole / each, "inside an AKLR op" vs "across a framework function". -->

**Scope.** <model, checkpoint format, framework and version or image, TP/DCP/EP, speculative decoding and rows per
request, which serving points the trace data covers, date; which source trees and commits were read; what could NOT
be found in source (dev-image kernels) and is therefore inferred.>

## The step at a glance

<Say whether a batch size counts requests or rows (speculative decoding: rows = requests x (draft + 1)). Paste the relevant rows of `survey.sh`'s summary (`summary.md`, a level each) (keep at most 8 rows: the smallest, a middle and the largest
concurrency of each framework), then 2-3 sentences: how launch-bound the step is and where it stops mattering.>

## Chains of a decode step

| Chain (kernels in launch order) | Per step | Owning function (file:line) | What each kernel needs of the one before |
|---|---|---|---|
| ... | ... | ... | each / whole / heavy per kernel; where a cross-GPU collective cuts the chain |

<The 4-8 chains that carry most launches. Kernel names as they appear in the trace.>

## Already fused: do not redo

- <what the framework itself or an upstream flag already runs as one launch, with the condition (row counts, flags,
  KV format) under which that path is taken, and whether the daily recipe takes it>

## AKLR today

- <per route / op that matters for this model: served, or why not (version policy, shape, row-count holes, a
  fall-back predicate), with file:line; launches per call of the AKLR kernel where known>

## Candidates, ranked

| # | Run | Kind | Launches now -> tier A / A+ / with waits | Floor saving (share of the step, at which rows) | Technique (T-row of techniques.md) | Difficulty | Main risk |
|---|---|---|---|---|---|---|---|
| 1 | ... | inside an AKLR op / across a function / coverage gap (not fusion) / framework-side (a hoist, an upstream path not taken) | ... | ... | ... | low / medium / high | ... |

<Coverage gaps that are cheaper than any fusion go in this table too, marked as such, priced by what the op gains where it is served. Whole-layer (tier C) work that upstream owns is listed under "Already fused" or "Open questions", not here.>

## Open questions

- <what has to be measured or read before starting candidate N>
