---
name: op-census
description: From a served point's torch-profiler traces to candidate AKLR problems, on the CPU - census every GPU kernel by phase and operator class, take the hot ones, tie each to the op that launched it (dims, dtypes, strides, scalar values, call site) from a shape pass, and bind it to every schema of an AKLR checkout by the op's signature (add rows to a schema, a new variant, a new contract, evidence missing, or by hand). Use when choosing which kernels of a model's serving AKLR should take, from a profile, or to see what AKLR already covers of it.
---

# From a profile to candidate problems

The code is [`harness/scripts/op_census`](../../scripts/op_census/cli.py): `cd harness/scripts; python3 -m op_census -h`.
It reads traces; it serves, captures and measures nothing.

## Inputs

- **The timing point**: a directory with `point.json` and `traces/w<N>/`, one torch-profiler trace (`.json` or
  `.json.gz`) a rank for each window, of the server on its own recipe and load with its CUDA graphs. `point.json`
  names the point: its `id` and what the report should say of it (model, framework, image, concurrency, ...).
  Steps are the servers' own spans (SGLang `step[<STAGE> bs= toks=]`, vLLM
  `execute_context_<n>(<t>)_generation_<m>(<u>)`), so any profile of them will do.
- **A shape pass**: the same recipe at the same concurrency without CUDA graphs (a replayed graph records no op),
  its profiler recording shapes (`record_shapes`) and, in one window at least, the Python stack (`with_stack`): the
  stack names the call site of a kernel launched outside any op. Its times are no number. Rank 0's trace of each
  window will do where the ranks run one shape (tensor parallel).
- **fk_calls** (optional): `fk-calls/1` documents of a framework function whose arguments the op's dims do not
  show, `{"format": "fk-calls/1", "function": "<module>:<name>", "calls": [{"rows", "site", "args"}]}` with a tensor
  argument as `{"shape", "dtype", "stride", "attrs"}` (`attrs`: the plain attributes set on it), written by
  whatever records the calls ([`problem_setting/recorder`](../../scripts/problem_setting/recorder/sitecustomize.py)
  does for a capture). How a weight is stored is a mark its owner sets on the tensor, which neither its strides nor a
  trace shows: the MoE rule reads it from the calls of `fused_moe` and `aiter_dsv3_router_gemm`, and leaves the
  layout to confirm where a document has no `attrs`. The MoE rule reads `select_experts` (either framework's: an argument by the last part of its name) at
  the MoE call's rows: the router's experts (`router_logits`), its score bias (`*correction_bias`) and its other
  scalar arguments, each checked against a schema's attr of the same name (`top_k` is `topk`). The routed experts a
  token (`topk`) are read from the kernel's top-k, which counts the shared experts fused into its slots (the expert
  slots beyond the router's width), and the calls', each of which may or may not count them: they must fit one
  count. A value no call records is missing; one the calls record two ways (that fit no one count, for top-k) is
  disputed. Where a contract that takes the router in fixes it, the problem waits for it (`needs_evidence`), every
  candidate kept.
- **An AKLR checkout**: its schemas under `aklr/plugins/**/impls/` are the coverage.

## Run

```bash
python3 -m op_census parse <point>                    # <point>/census.json
python3 -m op_census report <point>/census.json       # its checks first, then the tables
python3 -m op_census problems --point <point> --shape-trace <window 0 rank 0> --shape-trace <window 1 rank 0> \
  --calls <fk_calls dir> --aklr <AKLR checkout> --out <dir> --note "<model, recipe, image, AITER, AKLR on or off>"
```

Trust a census only when its checks hold: activity outside every step and without a launch record near 0, no
decode step without GPU work (a profiler that does not record a replayed graph's kernels gives such steps), a small
rank spread. `problems` writes `hot.json` (the hot kernels with their launch groups, as the traces name them),
`problems.json` and `problems.md`; the notes head the table, so name there what the data was taken on.

`problems.md`, the list to hand on, tells each problem by its op's family, dims and dtypes, and names contracts,
variants, kernels, ops and call sites by neutral refs (`C-`, `V-`, `K-`, `O-`, `S-` and eight hex digits of the
identifier's SHA-1: the same in every run): it carries no identifier of the checkout or of the traces, whatever they
name. `problems.json` is the evidence and the interface for tools: each problem keeps its contract, variant, schema
files, kernels with their launch groups (op, dims, call site) and the call sites of its launches (`sites`) as they
are, and its `refs` give each ref of `problems.md` its identifier.

## How a problem is set

1. **Hot kernels**: in each phase (decode, prefill, mixed), the census's kernels by share of the phase down to
   `--cover` (0.9) of it.
2. **Shapes**: each one's launches in the shape pass, in the same phase, by its exact name. A launch is tied to its
   runtime call (`correlation`), the call to its op (`External id`: input dims, types, strides and scalar values) or,
   without one, to the innermost op around it, to the Python frames around it (the framework's own frame first) and
   to its step. The launches are grouped by stage, batch, op, dims, types, strides, scalar values, grid and call
   site: one shape run from two call sites is two groups. A launch a window recorded no stack for joins the group of
   its kind with a call site where there is one, and stays apart where there are several.
3. **Rules** (`RULES` in `problems.py`) read a group by its op, a library's op by its own signature: they state its
   computation in a contract's terms, as operands, each a shape of named dims (operands sharing a dim name share the
   dim) with the dtype and layout the trace shows (strides tell row- from column-major; an op family that names its
   preshuffled form tells B's), and the steps before the op a contract may take in with it: the router before a
   MoE's experts, the activation's quantization before a MoE on a quantized input. A rule names no contract.

   | op | operands | steps a contract may take in |
   |---|---|---|
   | `aiter::fmoe*` | out, input, w1, w2, the routing (top-k from its scalar), the input's and weights' scales | the router (from fk_calls, with the routed top-k), the input's quantization |
   | `aiter::gemm_a8w8*`, `aiter::gemm_a16w16*` | A, B (preshuffled or plain), A's and B's scales, out, bias | - |
   | `aiter::dynamic_per_token_scaled_quant` | out, input (viewed a group a row), a scale a group | - |
   | `aiter::add_rmsnorm` | out, input, residual in and out, weight | - |
   | `sgl_kernel::fast_topk_transform_fused` | score, lengths, out, page table, cu_seqlens, row starts | - |

4. **Candidates**: every schema of the checkout. One fits where the operands bind to its inputs and outputs one to
   one, ranks equal, each dim name to one of its axes and no two names to one axis, and every tensor input of it is
   bound; it matches where the constants, dtypes, layouts and attrs the trace shows agree too. The order schemas are
   read in and the names of their contracts play no part. What the trace does not show is not assumed: a match lists
   it (`unverified`), and where it tells the candidates apart the problem waits for it (`missing`).
   Where no schema matches, the nearest contracts are the candidates: those with a schema of the call's shapes that
   differs in attrs only, else in constants and attrs only, else all that fit.
5. **Problems**: a launch group at a time (a communication op's group is communication, left by hand where the
   op's name names more than its collective and how it is called, which may be work fused in, or where the
   kernel's name or the call site names a fusion; the kernel's other groups are read by their ops), each group
   placed on its own, then the groups of one problem merged: a variant's groups make one problem with each
   workload kept (on all of the variant's var axes); elsewhere the groups of one signature (dims, dtypes, layouts)
   and candidates make one. The order of kernels, groups and schemas plays no part.

   | verdict | meaning |
   |---|---|
   | `add_rows` | one variant matches and does not measure a workload the point runs: a definition each |
   | `new_variant` | no schema matches, the schemas of one contract fit: a new one, by hand |
   | `needs_evidence` | the candidates differ in what the trace does not show (`missing`), or rest on a step it has no call of (the router): each candidate is listed with its own measurements |
   | `ambiguous` | several contracts or variants match or fit and nothing a trace shows tells them apart: by hand |
   | `no_contract` | no schema of the checkout fits the op's signature |
   | `no_rule` | no rule reads the op or its dims (communication fused with compute among them): by hand |
   | `manual` | launched with no op around it (no dims; its call site is given) |
   | `covered` | one variant matches and measures every workload |
   | `no_data` | not launched in the shape pass: nothing is filled in |
   | `not_a_problem` | pure communication |

   Shares are of the census's summed GPU time per rank. A kernel that runs several shapes gives its whole share to
   each of its problems as an upper bound (`share_shared`), never split by guess. A group on a MoE op's path (by
   op or call site) joins a MoE problem (`parts`) only where it is a step the MoE's rule names, of an op whose
   rule reads it, with every fact the step fixes (the router: a GEMM of the call's rows, its model dim as K, the
   router's width as N; the input's quantization: a quant of the call's rows and model dim to its dtype, in its
   scale's groups; each operand's dtype the one the MoE's candidate fixes for it, where both are known), in the
   same phase, stage and batch as one of that problem's calls, and where that problem's contract takes the step
   in. Elsewhere, an op no rule reads among them, it is a problem of its own, saying why.

## What stays manual

- A kernel launched outside any op (a Triton kernel called from Python): its dims are read from the code at the
  call site the table gives.
- A kernel the shape pass did not launch (one only a graph's capture selects, a path eager mode does not take, a
  batch the pass did not reach): `no_data`, until a shape pass launches it.
- An op no rule reads: a rule in `RULES` (the op pattern and a function stating its operands and steps), or by
  hand. A new contract needs no rule: its schemas are candidates as they are.
- The verdicts are candidates: an `add_rows` problem goes through the schema's usual definition and measurement, a
  new variant or contract is written by hand.
