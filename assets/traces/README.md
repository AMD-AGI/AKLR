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
  `trace.py` tells its calls apart by `q`. A routes trace records a MoE's calls instead: a line per call, each row's
  top-k experts as the server's router chose them.
- `schemas.json`: the traces each schema uses.

## Traces

| Trace | Run |
| --- | --- |
| `glm52-fp8/tp8-mi355x-agentx-c10` | AgentX at concurrency 10 for 0.26 h: `zai-org/GLM-5.2-FP8`, TP8 on 8x MI355X, SGLang 0.5.19, EAGLE with 6 draft tokens. 26,714 steps, 26,160 of them decode verifies. |
| `minimax_m3/tp4-mi355x-daily-routes` | A routes trace of the daily e2e's MiniMax-M3.1-Flash server: `amd/MiniMax-M3.1-Flash-Quark-MXFP4`, TP4 on 4x MI355X, vLLM 0.35.0, DSpark with 7 draft tokens at synthetic acceptance (8 rows a request), concurrency 1-48, 2026-12-13. Every decode MoE call's routes were recorded; 60 calls of 1,140 (57 layers x 20 steps) a width, seeded, at 8, 16, 64, 72, 80, 120, 128, 136 and 384 rows: 540 calls. |
| `kimi-k3-fp4/tp8-mi355x-random-prefill` | `moonshotai/Kimi-K3` prefill under the daily's SGLang recipe (TP8, DCP8, MI355X), prompts of 8192 random token ids as the daily's client sends them, 2026-12-22. Not a request trace: its one line lists, a captured layer's step each, the rows every routed expert got (`expert_rows`), which `kimi_k3_a8w4_gateup`'s `trace.py` turns into aiter's sort of that step. 16384 rows: the middle of three captured steps by median blocks, all 92 layers. |
