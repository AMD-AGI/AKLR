# Serving traces

A serving trace records the requests of a real serving run. `bench` uses them to build realistic kernel inputs.

## Why

Dispatch selects kernels by their `bench` speedups, so those speedups should match what users get. By default,
`bench` draws each input tensor independently, at sizes the schema chose. Real calls depend on the traffic and
the server: how many requests a step batches, how long each sequence is, which rows share KV pages, and how
wide the server pre-allocated its tables. A kernel's latency can depend on any of these.

For example, a server that allows a 1M-token context allocates 1M-wide tables even when its sequences are
much shorter. A kernel that splits its work by table width rather than sequence length looks fast on synthetic
tables sized to the sequences, and slow in serving.

## How

1. **Record:** A trace holds a serving run's startup settings and the requests of every forward step
   (`scripts/traces/record_trace.py` makes one from a run directory).
2. **Turn into calls:** An op's `trace.py`, beside its `contract.py`, says how a trace's steps become the op's
   calls, how much work a call is, and which input tensors carry a call's requests
   (`aklr.core.validation.traces.TraceOp`, registered by the contract's name).
3. **Configure:** `schemas.json` maps each schema name to the traces it runs against.
4. **Sample:** For each workload of a listed schema, `bench` takes the trace calls with the workload's dispatch
   key, orders them by work, splits them into as many parts of equal count as it runs trials, and takes each
   part's median call. A call sets the sizes the server fixed and the tensors that carry its requests
   (sequence lengths, page tables, sequence start offsets); `bench` draws the other inputs as usual.
5. **Measure:** Each call is one of the workload's trials: the kernel is checked against the reference on it,
   then it and its opponent are timed on it. The workload's ratio is the geometric mean of its trials', as for
   any workload; `report.md`'s `inputs` column lists each call's own.
6. **Fallback:** If no trace call has the workload's key, `bench` draws all inputs as before.

The thresholds stay the same, and a workload on trace calls costs what a drawn one does. A change to a trace,
to `schemas.json` or to an op's `trace.py` re-benches the schemas it affects.

## Files

- `<model>/<run>.jsonl.xz`: a trace (`xzcat` to read), named in `schemas.json` by its path without the suffix. Its first line is the
  server's settings, then a line per forward step: each request's `[q, kv]`, its query rows and the keys its last row
  attends. A step is a prefill, a decode or both: under speculative decoding a verify is `draft_tokens` rows, and an op's
  `trace.py` tells its calls apart by `q`.
- `schemas.json`: the traces each schema uses.

## Traces

| Trace | Run |
| --- | --- |
| `glm52-fp8/tp8-mi355x-agentx-c10` | AgentX at concurrency 10 for 0.26 h: `zai-org/GLM-5.2-FP8`, TP8 on 8x MI355X, SGLang 0.5.19, EAGLE with 6 draft tokens. 26,714 steps, 26,160 of them decode verifies. |
| `ergo/tp8ep-mi355x-daily-routes` | Ergo's daily e2e recipe (`benchmarks/e2e_perf/recipes/Ergo/mi355x/vllm/serving.ergo-fp4.json`) with AKLR off: `Amazon-FMR/Ergo` MXFP4, TP8 with expert parallelism on 8x MI355X, vLLM 0.35.0rc1.dev928, DSpark with 6 draft tokens; random 8192-token prompts, 1024 out, at concurrency 1 to 48. No request steps: its header holds the routes (`topk_ids`) of 60 captured MoE calls at each decode step's rows, 7 k for k = 1..48 (the CUDA graphs' padding calls, ids -1, dropped); a row count the captures do not hold takes the next captured count's calls cut to their first rows (whole requests of 7 verify rows), listed in the header's `cut`. It holds them because routed experts read the weights of the experts a step's routes activate, which the steps do not record and the contract's draw overstates. |
| `ergo/tp8ep-mi355x-daily-routes-layers` | Every decode step's rows, 7 k for k = 1..48: 60 calls a row count drawn from serving's own topk_ids under the daily recipe (c8, c16 and c48; the CUDA graphs' padding calls, ids -1, dropped), each call's decoder layer in the header's `layers` (an EP balance with per-layer replica tables, `heat4.py`, balances a call by its own layer's table); a row count the captures do not hold takes the next captured count's calls cut to their first rows (whole requests of 7 verify rows), listed in the header's `cut`. |
