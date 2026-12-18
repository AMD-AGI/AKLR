---
name: op-census
description: From a served point's torch-profiler traces to candidate AKLR problems, on the CPU - census every GPU kernel by phase and operator class, take the hot ones, tie each to the op that launched it (dims, dtypes, call site) from a shape pass, and read it against an AKLR checkout's schemas by rules of the op's signature (add rows to a schema, a new variant, a new contract, or by hand). Use when choosing which kernels of a model's serving AKLR should take, from a profile, or to see what AKLR already covers of it.
---

# From a profile to candidate problems

The code is [`harness/scripts/op_census`](../../scripts/op_census/cli.py): `cd harness/scripts; python3 -m op_census -h`.
It reads traces; it serves, captures and measures nothing.

## Inputs

- **The timing point**: a directory with `point.json` and `traces/w<N>/`, one torch-profiler trace (`.json` or
  `.json.gz`) a rank for each window, of the server on its own recipe and load with its CUDA graphs. `point.json`
  holds `id` and `row` (`image`, `model`, `framework`, `conc`, `exp-name`), and may hold `acceptance_length`, `gpus`,
  `config_key` and `variant`; a `deviations.json` (`[{"env", "reason"}]`) and an `events.jsonl` (`window_start` and
  `window_stop` with the server's load) beside it go into the report. Steps are the servers' own spans (SGLang
  `step[<STAGE> bs= toks=]`, vLLM `execute_context_<n>(<t>)_generation_<m>(<u>)`), so any profile of them will do.
- **A shape pass**: the same recipe at the same concurrency without CUDA graphs (a replayed graph records no op),
  its profiler recording shapes (`record_shapes`) and, in one window at least, the Python stack (`with_stack`): the
  stack names the call site of a kernel launched outside any op. Its times are no number. Rank 0's trace of each
  window will do where the ranks run one shape (tensor parallel).
- **fk_calls** (optional): `fk-calls/1` documents (`{"format": "fk-calls/1", "function": "<module>:<name>",
  "calls": [{"rows", "site", "args"}]}`, a tensor argument as `{"shape", "dtype", "stride"}`) of a framework function
  whose arguments the op's dims do not show. The MoE rule reads `select_experts`: the router's bias dtype and its
  expert groups, which the MoE contracts' variants differ by. Without it those are not matched, and a variant of
  another bias dtype can be taken for the point's.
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
rank spread. `problems` writes `hot.json` (the hot kernels with their launch groups), `coverage.json` (the schemas
read), `problems.json` and `problems.md`; the notes head the table, so name there what the data was taken on.

## How a problem is set

1. **Hot kernels**: in each phase (decode, prefill, mixed), the census's kernels by share of the phase down to
   `--cover` (0.9) of it.
2. **Shapes**: each one's launches in the shape pass, in the same phase, by its exact name. A launch is tied to its
   runtime call (`correlation`), the call to its op (`External id`: input dims and types) or, without one, to the
   innermost op around it, to the Python frames around it (the framework's own frame first) and to its step. The
   launches are grouped by stage, batch, op, dims, types and grid.
3. **Rules** (`RULES` in `problems.py`) read a group by its op: the facts its dims give and the contracts to search.
   A schema matches where its constant axes equal the facts the rule names, its inputs' dtypes and its attrs agree
   with the facts that name them, and B's layout is the schema's (`b_shuffled` in its name for a preshuffled B).

   | op | facts | contracts | constants matched |
   |---|---|---|---|
   | `aiter::fmoe*` | rows, model dim, experts, w1 rows, intermediate dim, dtypes; router from fk_calls | `deepseek_v2_fp8_moe`, `deepseek_v2_mxfp4_moe`, `fused_moe` | model_dim, n_routed, inter_dim, n_experts, gate_up_rows |
   | `aiter::gemm_a8w8_blockscale*` | rows, N, K, dtypes, B preshuffled | `gemm_a8w8_blockwise_scaled` | n, k |
   | `aiter::gemm_a16w16` | rows, N, K, dtypes | `gemm` | n, k |
   | `aiter::dynamic_per_token_scaled_quant` | rows, hidden size | `per_group_quant_fp8` | hidden_size |
   | `aiter::add_rmsnorm` | rows, hidden size | `rmsnorm_with_add` | hidden_size |
   | `sgl_kernel::fast_topk_transform_fused` | rows, top-k | `dsa_topk_transform` | topk |

4. **Problems**: the groups that land on one variant make one problem, its rows gathered.

   | verdict | meaning |
   |---|---|
   | `add_rows` | a schema matches and does not measure rows the point runs: a definition row each |
   | `new_variant` | the contract has schemas, none with these constants, dtypes and layout: a new one, by hand |
   | `no_contract` | no contract fits the op (or no rule reads it; communication fused with compute): by hand |
   | `manual` | launched with no op around it (no dims; its call site is given), or dims the rule does not read |
   | `covered` | a schema matches and measures every row |
   | `no_data` | not launched in the shape pass: nothing is filled in |
   | `not_a_problem` | pure communication |

   Shares are of the census's summed GPU time per rank. A kernel that runs several shapes gives its whole share to
   each of its problems as an upper bound (`share_shared`), never split by guess. Kernels on a MoE op's path
   (router GEMM, top-k, sorting, by op or call site) join its problem (`parts`): AKLR's MoE contracts serve the block.

## What stays manual

- A kernel launched outside any op (a Triton kernel called from Python): its dims are read from the code at the
  call site the table gives.
- A kernel the shape pass did not launch (one only a graph's capture selects, a path eager mode does not take, a
  batch the pass did not reach): `no_data`, until a shape pass launches it.
- An op no rule reads: a rule in `RULES` (the op pattern, a facts function, the contracts, the constants), or by hand.
- The verdicts are candidates: an `add_rows` problem goes through the schema's usual definition and measurement, a
  new variant or contract is written by hand.
