---
name: add-aklr-plugin
description: Give a hotspot of a running model an AKLR interface - find out whether AKLR already covers the call and why it is not served, choose between an aiter op, an SGLang or vLLM route and a monokernel, write the op, its route and its kernel-less schema, and prove that a real run dispatches the measured kernel. Use when profiling found a slow function, kernel or sequence of kernels that no AKLR schema covers, when a call falls back, or when asked to add an AKLR plugin, route, op, contract or schema. Writing or tuning the kernel itself is not part of it.
---

# Add an AKLR plugin

Input: a hotspot of a real workload, with the engine and its version, the call site, shapes, dtypes and layouts, the
number of ranks, calls per step and share of the time.

Result: a schema that kernel work can start from, on an interface the workload is known to call. Once the kernel is
written, step 6 proves that it is served.

The tutorials hold the code to write. This page holds the decisions, their order and the checks between them.

## 1. Find out why AKLR does not serve the call

Run the workload once with `AKLR_TRACE=all` and AKLR enabled as in production, then look for the call in the log. CUDA
graph replays log nothing: read the lines of the warm-up and the capture.

| What the log shows | What is missing | Do |
|---|---|---|
| `result=served` | nothing | Improve the existing kernel. Stop here |
| `not_measured` | a measurement | Step 6. Do not write anything new |
| `not_qualified` or `inaccurate` | a faster or a correct kernel | Kernel work on the existing schema. Stop here |
| `no_schema` or `no_workload` | a schema or a Point | Step 5 |
| `out_of_contract` | the contract or the route declines this configuration | Read which check declines it. Extend the route, or add a contract when the math differs |
| `not_warmed` | an eager call of this Point before the capture | Fix the warm-up |
| `disabled` | nothing | Read `AKLR_DISABLE` |
| no line for the call | an interface, or the plugin is off | Check that the plugin is on and that the start-up log counts its hooks, then step 2 |

Search `aklr/plugins/` for the operation too, also under another model or engine: an op that computes the same
function only needs a new route.

A vendored monokernel (`aklr/plugins/sglang/monokernels/VENDORED.md`) has no contract. This page and `aklr validate` do
not apply to its launches.

## 2. Choose where to attach

Find the function that the engine calls for the hotspot, in the installed versions of the engine and of
aiter, and take the first row that fits. aiter routes a function only from some version on: a selector for one that the installed
aiter does not route is never called.

| The hotspot is | Attach as | Guide |
|---|---|---|
| one aiter function, and nothing around it would be fused in | an op in `aklr/plugins/aiter/provider/<op>/`, with a selector if aiter routes that function | [ops tutorial, section 6](../../../docs/ops_tutorial.md), [aiter's kernel plugin interface](../../../aklr/plugins/README.md#aiters-kernel-plugin-interface) |
| the engine's or a model's own function, or several steps that one kernel can fuse | an op with a route in `aklr/plugins/sglang/` or `aklr/plugins/vllm/` | [SGLang tutorial](../../../docs/sglang_plugin_tutorial.md), [vLLM tutorial](../../../docs/vllm_plugin_tutorial.md) |
| most of a decode step, where the launches between the ops are the cost | a monokernel | [rules for monokernels](../../../aklr/plugins/README.md#rules-for-monokernels) |

- A route does not replace an aiter function, or a function that only wraps one: aiter asks AKLR itself.
- An aiter function that aiter does not route cannot reach an AKLR op by itself. Attach at the engine's function that
  calls it, if the op fuses the engine's own work. Otherwise report that aiter has to route it.
- Fuse only what the profile shows to be worth it. A wider op is harder to write and serves fewer calls.
- Time spent waiting, on the host or in communication that no kernel can shorten, needs no plugin. Report it.

## 3. Write the op

Follow the guide's steps for `contract.py`, `reference.py`, `baseline.py`, `api.py` and `__init__.py`. What reviews send
back:

- **Contract:** describes the math, with names that belong to no kernel or engine. It takes what the engine passes
  today, including padding, strides and packed layouts. Never narrow or loosen it to fit a kernel.
- **Reference:** written from the math in float32, without calling the baseline or copying a kernel.
- **Baseline:** what this workload runs today for the whole replaced part, as the engine calls it. A slower path makes
  every later speedup false.
- **Several ranks:** set `ranks` and use `DistOpReference` and `DistOpBaseline`. Every rank must take the same decision.
  AKLR's validation joins the ranks through a file, and aiter's custom all-reduce needs a `TCPStore`: a baseline that
  builds it wraps that in `tcp_default_store`, as `aklr/plugins/vllm/models/minimax_m3/tp_store.py` has it.
- **Test input:** a small Point in the plugin's `SMALL_POINTS`. The kernel, reference and baseline get no unit test.

`aklr/core/runtime/` is not changed for a plugin. Other behavior under `aklr/` is written test-first.

## 4. Write the route

Skip this for an aiter op. Follow [Rules for routes](../../../aklr/plugins/README.md#rules-for-routes): the replaced
function's exact parameters, its exact return value, the tested `versions`, and a `FallbackReason` for every
unsupported configuration. Decide before doing expensive preparation, and leave shapes and dtypes to the op.

Then run the plugin's hook tests, `tests/plugins/<engine>/test_hook.py`.

## 5. Take the schema from the real workload

1. Run the workload with `AKLR_EXPORT=1` and `AKLR_EXPORT_DIR` set to an absolute path outside the checkout.
2. `python -m aklr export --from <dir> --to <dir> --language <language>` writes a schema without a kernel for every
   Point that was called and is not served.
3. Keep the Points of the hotspot, copy the file to its place under `impls/` and run `python -m aklr export check`.

If the hotspot's Points are not among them, the workload does not reach the interface: go back to step 2 before anyone
writes a kernel. Do not write Points by hand to get past this.

The schema without a kernel is the hand-over. Name its path, the hotspot's share of the time and the measured baseline.

## 6. Prove that the kernel is served

**A kernel without a measurement is never dispatched.** The engine then silently runs its own code, and an end-to-end
run compares the old code with itself. A Point is served only when its workload has `accuracy: passed` and a `speedup` of
at least `AKLR_MIN_SPEEDUP` (1.05 by default).

1. Commit the kernel's file without `accuracy`, `speedup` and `microseconds`. Only CI writes them into the repository.
2. `python -m aklr validate --base <revision> --out <out> <file>` measures it and writes the measured schema to
   `<out>/schemas/`.
3. Start the engine from that checkout with `AKLR_MEASURED_DIR=<out>/schemas`. It replaces committed files of the same
   path and adds none, so the kernel's file must be in the checkout. Several kernels share one directory.
4. In a run of its own, set `AKLR_TRACE=op` and check for `result=served` with this kernel's hash at every Point of the
   hotspot, on every rank. Logging costs time, so take the performance numbers from a run without it.
5. Compare the model end to end with the op off (`AKLR_DISABLE=<contract id>`) and on, and check its output. A new route
   needs [2%](../../../docs/acceptance_criteria.md#end-to-end-criterion-2).

An end-to-end run in which the kernel was not served is invalid. It says nothing about the kernel. Do not use
`AKLR_MIN_SPEEDUP=0` to get past a missing measurement: it also serves every other unmeasured kernel.

## Report

- where the hotspot attaches, and what step 1 showed
- contract id, route and schema paths
- the exported Points, and which of them are served
- end-to-end result, or that no kernel exists yet
- what was not checked
