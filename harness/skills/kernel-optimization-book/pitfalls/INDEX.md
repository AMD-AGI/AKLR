---
kind: index
---

# Pitfalls

Silent wrong results, FlyDSL version traps and measurement artifacts.

<!-- generated:start (maintenance/book_index.py) -->
| Page | Scope | Gens | FlyDSL | Basis |
|---|---|---|---|---|
| [Profiled AKLR timing can mask differences between short kernels](aklr_dispatch_floor.md) | aklr validate and AKLR CI timing, measurement profiles 17 through 19, any kernel or baseline shorter than about 4.5 µs | gfx950 | 0.3.2 | measured N=3 |
| [The baseline you time against can return wrong values, and AKLR's bench does not check it](baseline_silently_wrong.md) | aiter gemm_a4w4 asm path at K % 256 != 0, hipBLASLt MX GEMMs through torch._scaled_mm, any baseline a AKLR Point is timed against | gfx950 | 0.3.2 | single-observation |
| [Points with degenerate inputs let a kernel win on a path serving does not take](degenerate_points.md) | AKLR Points and the contract distributions that draw their inputs, kernels with a fast path keyed on input values (per-request lengths, pool sizes), case pages that cite CI speedups | gfx950 | 0.3.2 | single-observation |
| [A speedup timed in CUDA-graph replays leaves out the host time an eager call pays](eager_call_host_time.md) | AKLR CI and validate speedups, kernels called outside a CUDA graph, launchers that run Python on every call (FlyDSL `@flyc.jit`) | gfx950 | 0.3.2 | single-observation |
| [A GPU memory access fault names the kernel that faulted, not the one that wrote out of bounds](fault_in_the_wrong_kernel.md) | runs of many kernels (a server, an e2e step) with FlyDSL kernels whose buffer descriptors are wider than their buffers | gfx950 | 0.3.2 | single-observation |
| [The code you timed is not the code you edited](measured_a_different_build.md) | remote or synced campaign harnesses, servers and benches that import another checkout, FlyDSL's compile cache, several venvs or FlyDSL versions, AKLR validate and e2e runs | gfx950 | 0.3.2 | single-observation |
| [A collective's trace time includes each GPU's wait for the others; with CUDA graphs off the wait is expected to grow](nograph_trace_inflates_collectives.md) | per-kernel tables from multi-GPU traces, aiter's custom allreduce kernels and the allreduce fused with RMSNorm | gfx950 | 0.3.2 | source-semantics |
| [Kineto can drop the kernels a HIP graph launches; AKLR's timer up to measurement profile 18 reported the all-dropped case as a platform failure](profiler_misses_kernels.md) | torch profiler (Kineto) traces of HIP-graph replays, AKLR's bench_cudagraph timer up to measurement profile 18 and harnesses that call it, sglang /start_profile with CUDA graphs on | gfx950 | 0.3.2 | single-observation |
| [A speedup measured by another harness does not predict the per-Point speedup AKLR CI writes](speedup_from_another_ruler.md) | any kernel headed for AKLR, scores from agent optimization loops (KernelForge, AgentKernelArena), ad hoc timing probes | gfx950 | 0.3.2 | single-observation |
| [State kept between calls lets a kernel pass the checks it should fail, or time faster than it runs in serving](state_kept_across_calls.md) | launch code and kernels in any AKLR language, kernels written by an optimization loop, harnesses that time or check repeated calls on one set of buffers, ops that update state in place | gfx950 | 0.3.2 | single-observation |
<!-- generated:end -->
