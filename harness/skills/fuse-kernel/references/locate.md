# Locating a chain in the framework: the source-reading step

`chains` gives kernel names and counts. Before a candidate is picked, each chain that matters has to be tied to
the code: which function launches it, what each kernel needs of the one before, what the framework or AKLR
already fuses there, and at which row counts. That is reading, not measuring, and it is the same work for every
model, so it is written here once. It can be done by hand or handed to an agent with the brief below; either way
the result is the model's page under [models/](models/) (template: [models/TEMPLATE.md](models/TEMPLATE.md)) and
a kernel catalogue for `chains --catalogue` (format: [models/CATALOGUE_FORMAT.md](models/CATALOGUE_FORMAT.md)).

## What to bring

- The model, the framework and its version or image tag, TP / DCP / EP, speculative decoding and the rows one
  request adds to a decode step (a verify step of an n-token draft is n + 1 rows per request; the trace's step
  annotations give the rows of each step, which settles it).
- `survey.sh`'s output for each batch-size bucket that is served (`summary.md`, and each level's `segments.txt`
  and `gaps.txt`: the ledger, the ranked sites with who runs them; `chains` for a stretch's merges by tier), the
  `served` output of the same run, and the `census` rows of the AKLR contracts the model
  uses.
- Checkouts of the framework at the served version, of aiter at the stack's commit, and of AKLR. The image and
  the checkout rarely match exactly: a kernel in the trace that is not in the checkout is reported as inferred
  (the image is newer), and a path in the checkout that the trace does not show is reported as "in the tag, not
  traced" (the image is older, or a flag is off). Both decide whether a candidate still exists on the image that
  will be served: check that image before pricing.

## The brief

Read-only: nothing is modified, nothing runs on a GPU. Report with file:line references, as tables.

1. **Each kernel of the largest chains**: the function that launches it (call site, then the kernel's source),
   what it computes (inputs, outputs, shapes, dtypes, the weights it reads and their size), and any state it reads
   or writes that outlives the call (KV cache, indexer cache, recurrent state, top-k buffers).
2. **The enclosing function of each chain**: the single framework function that contains it, its signature, and
   everything else it does that a replacement would have to reproduce (other branches, hand-offs, cache writes,
   alternate streams, cross-rank steps). For vLLM: whether that function runs under `torch.compile` (a route can
   only replace a function looked up at run time inside an opaque custom op or an uncompiled model).
3. **What each kernel needs of the one before**: `each` (element by element, or independent per token and head),
   `whole` (needs whole rows of the previous output), `heavy` (its own output is split over the workgroups), or a
   cross-GPU step (name the kernel). From that, the fewest launches of the chain at tier A, at A+ and with waits
   ([method.md](method.md), Tiers).
4. **What is already fused**: by the framework (a merged weight, a fused kernel, a monokernel flag), with the row
   counts, formats and flags under which that path is taken, and whether the served recipe takes it. Also what
   upstream is about to ship: the framework's and aiter's recent commits around these kernels, and aiter's tuned
   tables (`aiter/configs/model_configs/`), which name the kernels a newer image will pick.
5. **What AKLR does there today**: for each route and op, the function it replaces, the versions it lists, the
   launches its kernel takes per call (census), the row counts its workloads cover against the ones served, the
   contract constraints and fall-back predicates that exclude the served configuration.
6. **Candidates, ranked** by the price of SKILL.md step 6 (the three sources, not the launch floor alone: a heavy
   kernel far above its floor outranks launches), as a share of the step at the batch sizes the daily e2e serves:
   launches now, at tier A, at A+ and with waits; whether it is inside an AKLR op, across a function, a coverage gap
   that is not fusion at all, a framework-side change, or a stretch no AKLR op fits yet; difficulty; main risk.
   Chains change with the row count (a framework switches kernels at its own thresholds): say for which rows each
   count holds.

End with what to do first and why, in five lines.

## What this step has found (six model lines, 2026-11)

- In every line some AKLR route for the model was not running at the served configuration: a route listing two
  framework versions on an image one version newer; a row-count hole at the served batch; a contract cap (a KV
  pool above 2 GB); a route that serves plain decode on a model served with speculative verify steps. Those are
  cheaper than any fusion and come first.
- Where a framework already has a whole-layer kernel, its limits (rows, KV format, draft model, a flag the recipe
  has to pass) decide whether the served recipe uses it: for three model lines the traced recipe did not, and for
  a fourth it did at 6 rows and not at 192.
- The same four shapes recur across models: a quantizer in front of a GEMM; a split kernel followed by its fold;
  several GEMMs on one input; small per-layer kernels that do not depend on the layer.

## Two questions that decide whether a candidate is real

- **Which binding can a route replace?** The function that holds the chain may be the body of a custom op bound
  at registration, or reached only through a name another module imported: the route has to name the binding
  the caller looks up at run time (on vLLM, `rocm_mxfp8_block32_gemm_quant` as imported by `rocm_native`, not the
  `_impl` the custom op wraps). A route on the wrong binding installs and is never called. And the chain may not
  sit in one function at all (a norm in one method, its GEMM in another, on three prepare paths): then there is
  no stretch to replace.
- **Why does upstream stop where it stops?** If the framework already fuses the same pair up to some row count
  (a `_MAX_M` constant, a tile table that ends), find the comment or the measurement that set the limit: it is
  the price of the fusion beyond it. And if upstream moved the light kernel's work into the kernel before it (a
  quantizer emitted by the norm that produces its input), there is no launch left to remove.
