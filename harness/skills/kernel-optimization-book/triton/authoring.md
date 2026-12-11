---
title: "Authoring a Triton or Gluon kernel"
kind: method
ops: [gemm, moe, attention, gdn]
gens: [gfx950]
triton: 3.8.0
basis: source-semantics
sources:
  - cases/bf16_triton_small_m.md
  - cases/dsa_indexer_prepare_gluon_dim6144.md
  - cases/dsa_sparse_mla_gluon.md
  - cases/fp8_moe_gluon_dim3072.md
  - cases/gated_attention_gluon.md
  - cases/gdn_chunked_gluon.md
  - cases/gdn_step_gluon.md
  - cases/mla_qkv_a_norm_gluon_hidden6144.md
  - cases/moe_router_sqrtsoftplus_shared_slot_triton.md
  - cases/mxfp4_latent_moe_gluon_dim7168.md
  - cases/mxfp4_moe_gluon_dim3072.md
  - cases/mxfp4_moe_gluon_dim6144.md
  - cases/paged_gqa_attention_triton_16_heads.md
  - cases/rmsnorm_triton_hidden6144.md
---

# Authoring a Triton or Gluon kernel

How to write a Triton or Gluon kernel that replaces one op of an inference framework at a fixed list of sizes, and
check it at each of them, on gfx950 (MI355X) with Triton 3.8.0. The setting: a host function, `run` in the examples,
receives the op's tensors and scalars with every output preallocated and launches the kernel or kernels; a "size" is
one value of each variable dimension of the op (a token count); the caller sends it only calls of those sizes, takes its
own path for the rest, and may capture the call into a CUDA graph and replay it.

## Route here when

- You write a new Triton or Gluon kernel for an op, or port one.
- You choose between plain `tl.*` and Gluon, or are about to add a launch.
- A check of the kernel fails, eagerly or under graph capture or replay (§11).

Elsewhere: layouts [gluon/layouts.md](gluon/layouts.md), data movement [gluon/memory.md](gluon/memory.md), the matrix
core [gluon/mfma.md](gluon/mfma.md), lane-level code [gluon/wave_ops.md](gluon/wave_ops.md), a working kernel's speed
[tuning.md](tuning.md), its IR, ISA and errors [debugging.md](debugging.md), accuracy [numerics.md](numerics.md), the
kernels by family [kernels/kernel_library.md](kernels/kernel_library.md).

## 1. The procedure

Closest existing kernel (§10) → language (§2) → files (§3) → a `run` that writes its outputs, keeps no state, does not
synchronize (§4) → constexprs vs runtime (§5) → scratch initialized in every call (§6) → launches and capture (§7, §8)
→ offline compile (§10) → check and time every size, fix or drop the failures (§11).

## 2. Plain Triton (`tl.*`) or Gluon

Of the library's 154 kernels ([kernels/kernel_library.md](kernels/kernel_library.md) §1), 4 are plain `@triton.jit`
(bf16 GEMMs at M ≤ 64, RMSNorm and add-RMSNorm) and 150 `@gluon.jit` (fp8 GEMMs, whole MoE layers, attention,
GatedDeltaNet). Both share the launcher and the JIT cache (S1); Gluon replaces `make_ttir` + `make_ttgir` with
`gluon_to_ttgir` (S2).

| | plain `tl.*` | Gluon |
|---|---|---|
| Layouts | assigned by the compiler (`kpack` is forced to 1 on gfx950, S4) | written by you; a `gl.arange`, `gl.zeros` or `gl.full` whose layout no other tensor fixes fails to compile ("Failed to infer return type") |
| Software pipelining | `num_stages`; in the N 2624 × K 6144 bf16 GEMM `num_stages=1` took 2.2–2.3× the time of the kernel's 3 at m = 2, 4, 8 *(field, E1, E2)* | prefetch by hand ([gluon/memory.md](gluon/memory.md) §12): Gluon's AMD stages ignore `num_stages`, `matrix_instr_nonkdim`, `kpack` and `schedule_hint` (S2, S4); 9 such option variants left the instructions of 36 kernel configurations identical *(field, E3)* |
| Buffer instructions | where a pass proves the range, from the `S` key (§5) or range analysis (S2, S3) | only where you call `gl.amd.cdna4.buffer_load` / `buffer_store`; `gl.load` stays `global_load` ([gluon/memory.md](gluon/memory.md) §2, §3). Buffer against pointer accesses in a GDN decode kernel: both accurate *(field, E4)*, 8.79 against 8.81 µs *(field, E1)*, no general speed rule *(field, E5)* |
| Matrix core | `tl.dot`, `tl.dot_scaled` | `gl.amd.cdna4.mfma`, `mfma_scaled` with e8m0 scales (`None` passes scale 1); `gl.dot_fma` is a VALU dot product ([gluon/mfma.md](gluon/mfma.md) §1) |

- **`num_warps` is part of a Gluon kernel.** The verifier rejects a layout with another warp count ("Layout has 4 warps
  per CTA, but the context requires 8 warps per CTA") or other than 64 lanes (S1). A launch without `num_warps` gets
  4 (S4), which hard-coded 4-warp layouts rely on.

The plain bf16 GEMMs and norms ([gemm/small_m_gemm.md](gemm/small_m_gemm.md); [gemm.md](gemm.md) §9) are starting
points for plain `tl.*`; keep their `num_stages` (fewer stages: the N 6144 × K 2048 GEMM 1.533–1.625× slower at m = 2–16, one run *(field, E6)*). Gluon adds
e8m0 `mfma_scaled`, explicit LDS and async-copy depth and lane-level code ([gluon/wave_ops.md](gluon/wave_ops.md));
Gluon fp8 GEMMs at N 3072 × K 1536 took 0.755–0.781× the time of aiter's plain-Triton kernel at m = 2, 8, 16
(one run) *(field, E6)*, a comparison of two
implementations, not of the languages.

## 3. The kernel's files

- **Sizes**: the list of sizes it is written for. **Source files**: a small Python package, `kernel.py` (`run`) plus
  helpers imported relatively (`from .adapter import validate_inputs`); no kernel imports another's files.
- **Triton version.** State the Triton a kernel needs. Triton 3.7.0 lacks `gl.clamp`, `gl.aggregate_replace`, `gl.expect_zero`, `gl.amd.slice`, `llvm_fn_attrs` and `gl.amd.cdna4`'s
  `compute_efficient_padded_shared_layout` and `scaled_upcast` (S8); under it none of the 11 N 3072 fp8 GEMM kernels
  from m = 16 up compiles *(field, E20)*. Require 3.8 for every Gluon kernel you have not run with 3.7.0: 12 kernels
  that state no requirement call 3.8-only API.

**One op or a whole function** (an MoE layer's forward, a GatedDeltaNet layer): the second may take framework state
as mutable inputs.

**Outputs in a packed format** are compared as integers and must equal the reference ([numerics.md](numerics.md) §1):
MXFP4 codes leave packed in `uint8`, MXFP8 as row-major e4m3 codes and uint8 e8m0 bytes; the fp8 group quantization
stores its scales group-major, as (groups, tokens). Read an MoE's scratch format from its own producer and consumer
code (MoE layer labels: [moe.md](moe.md) §1).

## 4. `run`: what it receives, what it must not do

`run` takes the op's arguments keyword-only (an absent optional input is `None`) and every output, preallocated; it
returns nothing, must write every output (§8), write no read-only input, and be right for every value of a scalar's
range. MXFP4 and e8m0 tensors may arrive as `torch.float4_e2m1fn_x2` /
`torch.float8_e8m0fnu`, which Triton 3.8.0 cannot type (`KeyError: 'float4_e2m1fn_x2'` at the launch, S20): pass
`.view(torch.uint8)`.

A kernel may assume only what its caller guarantees (layout, alignment `data_ptr() % 16 == 0`, no aliasing, one value
of a scalar). Do not hard-code a dimension the caller may vary within a size (a GDN state pool's slot count), and pass a
ranged scalar at run time: an RMSNorm copy with `epsilon` hard-coded to 1e-5 passed every check at its sizes, yet
called with `epsilon` 1e-3 was off by up to 224% *(field, E8)*.

The caller may capture the call (§8), so launch code must not synchronize, read device data back to the host or time
itself, and keeps no state:

- **No `@triton.autotune` or `@triton.heuristics`**: choose the configuration in a compile function (§5). An autotuner
  times its configurations at a key's first in-process miss (S17), so processes can run one size with different
  binaries *(field, E9, E23)*.
- **Find a write to an input by comparing its bytes, not by reading the source**: a write through a helper parameter
  renamed `buf` passed a source scan and was caught by the byte comparison *(field, E10)*.
- **A JIT body does not read a plain module-level Python constant**: pass it as a `tl.constexpr` / `gl.constexpr`
  argument, compute it in a `@gluon.constexpr_function`, or make the global with `gl.constexpr(...)`; a plain
  `BLOCK = 64` fails the compile (S16). Reassigning a global the kernel reads after the first compile raised
  `RuntimeError` at the next launch *(field, E3)*.

## 5. One binary per size

**Pass the token count as a constexpr**, one binary per size: a constexpr M that covers the tile removed the mask
instructions (3–56 with a runtime M) *(field, E11)*. Make that first call outside any CUDA-graph capture, with every
variant the size's scalars select (§8). A `gl.static_range` over a constexpr count unrolls fully (a 4-load body: 6513
instructions at 512 trips, 129 with `range` *(field, E21)*): fine for 1–8 sequences, use `range` for the 2047 an op
allows.

**Choose the configuration once, where host and kernel both read it.** A `@gluon.constexpr_function` returns its
Python value outside JIT and a constexpr inside (S17), so one function gives the launch its grid and the kernel its
tile shapes, as the skeleton of §10 does with `_config`.

**A `@functools.cache` compile function** of shapes holds compiled code, constants and per-shape scratch only: a launch
closure per shape ([cases/bf16_triton_small_m](../cases/bf16_triton_small_m.md) §6), a constant tensor built once per
device ([cases/gated_attention_gluon](../cases/gated_attention_gluon.md) §10).

**What enters Triton 3.8.0's JIT key** (S17): `(tuple(specialization), str(options))`, in a cache per device
*(field, E3)*.

| Argument | Enters the key as | So |
|---|---|---|
| `tl.constexpr` / `gl.constexpr` | its value, which must be hashable (S17) | one binary per value; a list fails at the launch (§10) |
| int | `i32` / `i64` / `u64`; the value 1 becomes a constexpr; a multiple of 16 gets `D` (S20) | sizes share a binary only within one class; `do_not_specialize=[...]` drops the value keys |
| runtime float, bool | `fp32`, `u1` (S20) | one binary for all the values tried, inf and NaN included *(field, E3)* |
| `None` | a constexpr (S20) | an absent optional input compiles its own variant |
| tensor (HIP) | its dtype, `D` when `data_ptr() % 16 == 0`, `S` when buffer passes are on and its storage is at most 2^31 − 1 bytes (S20, S21), from a Python callback per tensor at every launch *(field, E8)* | a misaligned view, or a storage that crosses 2 GiB, compiles another binary |
| launch options | `str(options)`, in keyword order (S17) | launch from one call site; an option Gluon ignores (`num_stages`) still splits the key |

**Keep runtime** what may change while the size stays the same, since a changed key compiles again, possibly inside a
capture (§8): floats, scalar inputs unless one value per process is guaranteed, a pool's slot count, the alignment of
pointers into a buffer you carve (§6); put such ints in `do_not_specialize`.

## 6. Scratch

- **Allocate inside the call**, sized from the shapes; one allocation can be carved into typed regions at aligned
  offsets ([cases/mxfp4_moe_gluon_dim6144](../cases/mxfp4_moe_gluon_dim6144.md) §6); an offset that is not a multiple
  of 16 bytes loses `D` and gets another binary (§5).
- **`torch.empty` holds whatever was there**, in an eager call and in every replay. In every call, write before any read
  what a launch reads before it writes: atomic counters and cursors, `-1` job sentinels, padding rows, accumulators
  added into. The library uses no `torch.zeros` or `fill_`: an earlier launch of the call writes the initial values
  ([cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §5). A fold whose counters no node of the graph
  zeroed was wrong in every replay after the first (§7).
- **State that must start fresh** is cleared by a small launch reading its flag on the device
  ([cases/gdn_chunked_gluon](../cases/gdn_chunked_gluon.md) §4).
- **Nothing carries from one call to the next.** A `run` that kept its first output in a module-level dict passed a
  source scan *(field, E10)* and was caught only by comparing outputs over captures with new inputs, the one after the
  timing included *(field, E8)* ([../pitfalls/state_kept_across_calls.md](../pitfalls/state_kept_across_calls.md)).
- **Reuse a region within a call in stream order**: a last reader launched before the region's next writer saw the old
  values in 20 of 20 calls and replays *(field, E2)*.

## 7. Launches: what one costs, where a boundary goes

| Where | One more launch costs |
|---|---|
| A replayed CUDA graph (as SGLang replays its decode steps) | 1.82–1.84 µs of replay time per chained trivial kernel, in a bare CUDA graph *(field, E13)* |
| The ruler's timer ([tuning.md](tuning.md) §1) | a one-workgroup empty kernel reads about 2.2 µs, more with the grid, since the timer signals only the timed kernels ([../pitfalls/profiled_timer_floor.md](../pitfalls/profiled_timer_floor.md) E9–E10); on the earlier timer (Kineto) no kernel read below about 4.2 µs *(field, E13)* |
| An eager call | 6.25 µs + 1.00 µs per tensor + 0.12 µs per int argument of host time *(field, E13)* ([debugging.md](debugging.md) §8) |

Host time lengthens an eager call only while the GPU finishes kernels faster than Python issues them *(field, E13)*;
eager calls (prefill batches, calls outside a graph) should keep tensor arguments few.

**Where the kernels end a launch**: 1 per call in the fp8 GEMMs and the norms, 2 in the split-K bf16 GEMM, 2–8 in the
MoE layers, 2–3 in DSA, 3 in gated attention, 1–2 in GDN decode, 5–8 in GDN prefill *(field, E14)*; the stages they
separate: [moe.md](moe.md) §2, [attention.md](attention.md) §2, [gdn.md](gdn.md) §3 and §7.

**End a launch where a value crosses workgroups or a phase needs a separate initialization or conversion.**
`gl.barrier()` synchronizes one workgroup, and gfx950 has no CTA clusters (`num_ctas > 1 not supported on gfx950`, S4);
a launch's workgroups need not all be resident, so no result may depend on a spin on a partner. A token's expert logits
before its top-k, every split before a merge, every reader of a state before it is overwritten end the launch, and
stream order is the synchronization. An in-launch fold ([../gemm/wait_free_fold.md](../gemm/wait_free_fold.md)) in
Gluon needs its counters at zero before each replay (without a reset 1999 of 1999 later replays were wrong) and an
`acq_rel` ticket or write-through (`.wt`) partial stores (a `relaxed` ticket read stale partials in 3000 of 3000
replays) *(field, E15, E22)*. A separate merge launch took 0.03–0.65× the replay time of the `acq_rel` fold, the
fold's time including its zeroing node *(field, E15)*. Phases that are independent, or cheap to recompute, can share one launch:

- independent phases can share a grid that splits roles by program id ([moe.md](moe.md) §3): two toy phases took
  0.762–0.854× the replay time of two launches in three of four runs and 1.085× in the fourth, 0.506–0.516× on the
  ruler's earlier timer *(field, E8)*;
- a small decision may be recomputed instead of published ([moe.md](moe.md) §4): in a toy MoE at 2 tokens, top-4 of
  32 recomputed in 40 consumer programs took 0.843–0.889× the replay time of a separate selection launch
  *(field, E2)*, while in two synthetic MoEs top-8 of 256 recomputed in every consumer was slower on both timers
  *(field, E16)*;
- a split reduction that must be bitwise reproducible gets a fixed-order reduce launch, not float atomics
  ([gemm/small_m_gemm.md](gemm/small_m_gemm.md) §6).

Measure publishing against recomputation; a fixed launch cost predicted the faster arm in only 49 and 50 of 56
configurations *(field, E16)*. A torch op in `run` is a launch too (`q.to(torch.bfloat16)` adds a kernel per call).

## 8. CUDA-graph capture

SGLang captures its decode batches; a call whose launches depend on its lengths (GDN prefill) must stay out of a
capture. Check a kernel under capture: a first capture replayed twice
with new values copied into the same buffers, fresh captures per input set, a repeat where the result must be bitwise
reproducible, and a check after the timing, with the outputs filled with NaN (0xFF bytes for integer and sub-byte
dtypes) before the call, so an unwritten element shows (8 unwritten rows of an fp8 GEMM failed the first capture
*(field, E8)*).

| Breaks | Why | Do |
|---|---|---|
| A size's first call inside a capture | the first call compiles (§5); a caller that guards against it keeps its own path in the graph | call every size once eagerly first, as SGLang does |
| A JIT key that changes after the size's first call (§5) | Triton compiles at a call that may be captured | make every key a function of the size; a tripwire on `JITFunction._do_compile` during the capture reports it *(field, E9, E23)*. A warm `TRITON_CACHE_DIR` does not help: every in-process miss calls `_do_compile` (S17) *(field, E9)* |
| `.item()`, `.cpu()`, `.tolist()`, `torch.cuda.synchronize()`; a torch op whose output size depends on data: `torch.nonzero`, `x[mask]`, `torch.argwhere`, `repeat_interleave` without `output_size` | no synchronization is allowed while a stream captures (S44); each failed a capture *(field, E10, E24)* | a source scan does not find the data-dependent-size ops *(field, E10)*: compute indices in a kernel into a worst-case buffer (below) |
| A host decision on device data: a grid or a branch from a count the GPU computed | it needs a synchronization, and a replay keeps the captured decision | size the grid from shapes for the worst case and exit early on a count read on the device (below) |
| State written once and assumed afterwards | a replay reruns only the kernels, never `run`'s Python | write counters, sentinels and padding in every call |
| A Python value that changes per call | frozen into the graph at capture | read it on the GPU |
| Allocation | a `torch.empty` tensor allocated in a capture kept its address over 3 replays *(field, E9)* | allocate per call (§6) and do not depend on what the buffer held |

The worst-case grid with an early exit: the host launches
`capacity = cdiv(min(routes * block_m, routes + e * (block_m - 1)), block_m) * block_m` rows of tiles, and a program
returns at once when `tile * BM >= gl.load(Total)`, the row count the GPU computed
([cases/mxfp4_moe_gluon_dim3072](../cases/mxfp4_moe_gluon_dim3072.md) §6).

## 9. Fallbacks: when the call is not yours

- **The kernel does not fall back**: an exception from `run` is raised to the caller. **The caller decides** when a
  call is not the kernel's and takes its own path. To cover more or fewer sizes, change the list, not `run`. A size you add runs a branch nobody has measured (a GDN prefill kernel's `m > 4096` path
  static-asserts a row stride its output cannot meet): build, check and time each added size on a GPU.
- **Decide before the inputs cost work**: from the shapes, dtypes and alignment of stand-ins.

## 10. Starting a new kernel

1. **Start from the closest family** ([kernels/kernel_library.md](kernels/kernel_library.md) §3) and copy its file
   layout. Read only the branch your size takes, and keep that branch's constants together: changed alone, one of them
   broke a working kernel (a DSA kernel's key splits 8 → 4 failed to build, an MoE kernel's fold factor 4 → 1 crashed)
   *(field, E1)*.
2. **Or start from this skeleton**, a bf16 GEMM (`out = a @ b.T`, `a` (m, k) and `b` (n, k) row-major) for a shape
   such as N 6144 × K 2048. It is correct and capturable *(field, E6)*, but ran at 0.373–0.434 of the speed of aiter's
   bf16 GEMM *(field, E6)*: tune it before use.

```python
"""bf16 GEMM out = a @ b.T (a is (m, k), b is (n, k), no bias) on gfx950 in Gluon: each program owns
BLOCK_N output columns for every row of a, walks all of K with fp32 MFMA accumulation and stores once."""

from typing import NamedTuple

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

_Config = NamedTuple("_Config", [("block_m", int), ("block_n", int), ("block_k", int), ("warps", int)])

@gluon.constexpr_function
def _config(m):
    """The configuration of one size, read by run and by the kernel."""
    block_m = 16 if m <= 16 else 32 if m <= 32 else 64
    return _Config(block_m, 64, 128, 4)

@gluon.jit
def _gemm(A, B, Out, M: gl.constexpr, N: gl.constexpr, K: gl.constexpr):
    cfg: gl.constexpr = _config(M)
    BM: gl.constexpr = cfg.block_m
    BN: gl.constexpr = cfg.block_n
    BK: gl.constexpr = cfg.block_k
    WARPS: gl.constexpr = cfg.warps
    gl.static_assert((M <= BM) & (N % BN == 0) & (K % BK == 0))
    # 8 bf16 (16 bytes) per lane along K, which is contiguous in both a (m, k) and b (n, k).
    a_load: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [WARPS, 1], [1, 0])
    b_load: gl.constexpr = gl.BlockedLayout([8, 1], [8, 8], [1, WARPS], [0, 1])
    mma: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 32], transposed=True,
                                              warps_per_cta=[1, WARPS])
    a_op: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma, k_width=8)
    b_op: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mma, k_width=8)

    col0 = gl.program_id(0) * BN
    rows = gl.arange(0, BM, layout=gl.SliceLayout(1, a_load))
    ka = gl.arange(0, BK, layout=gl.SliceLayout(0, a_load))
    kb = gl.arange(0, BK, layout=gl.SliceLayout(1, b_load))
    cols = col0 + gl.arange(0, BN, layout=gl.SliceLayout(0, b_load))
    acc = gl.zeros([BM, BN], gl.float32, layout=mma)
    for k0 in range(0, K, BK):
        a = gl.amd.cdna4.buffer_load(A, rows[:, None] * K + (k0 + ka)[None, :], mask=(rows < M)[:, None])
        b = gl.amd.cdna4.buffer_load(B, cols[None, :] * K + (k0 + kb)[:, None], cache=".cg")  # read once
        acc = gl.amd.cdna4.mfma(gl.convert_layout(a, a_op), gl.convert_layout(b, b_op), acc)

    out_rows = gl.arange(0, BM, layout=gl.SliceLayout(1, mma))
    out_cols = col0 + gl.arange(0, BN, layout=gl.SliceLayout(0, mma))
    gl.amd.cdna4.buffer_store(acc.to(gl.bfloat16), Out, out_rows[:, None] * N + out_cols[None, :],
                              mask=(out_rows < M)[:, None])

def run(*, a, b, trans_b, bias, out_dtype, out):
    m, k = a.shape
    n = b.shape[0]
    cfg = _config(m)
    _gemm[(n // cfg.block_n,)](a, b, out, M=m, N=n, K=k, num_warps=cfg.warps, waves_per_eu=2)
```

   `version=4` is gfx950's MFMA (S38; [gluon/mfma.md](gluon/mfma.md) §1). Keep the masks: the buffer descriptor covers
   2^31 − 2 bytes from the base, not the tensor, so an unmasked `buffer_load` past a tensor's end read the memory behind
   it; masked lanes read 0 without `other` *(field, E13)* ([gluon/memory.md](gluon/memory.md) §4). The two
   `convert_layout`s go through 8 KiB of LDS ([gluon/layouts.md](gluon/layouts.md) §6, §9). Prefetching one K step ahead made it 1.695–1.729× faster (register allocation and scheduling changed
   too) *(field, E6)*, and a stream of
   96 programs rose from 876–886 to 3945–3995 GB/s with eight loads per lane in flight instead of one *(field, E2)*
   ([tuning.md](tuning.md) §3, §4, §6–§8, §10; [gemm/small_m_gemm.md](gemm/small_m_gemm.md)).
3. **Compile for gfx950 without a GPU.** `triton.compile` with an `ASTSource` (`GluonASTSource` for Gluon) and
   `GPUTarget("hip", "gfx950", 64)` builds the launch's instructions, given its constexprs and specialization
   (signature and attributes: [debugging.md](debugging.md) §1). A kernel whose `kernel.py` imports a sibling relatively
   fails `from kernel import ...` ("attempted relative import with no known parent package"): write its sources into
   `kpkg/`, put its parent on `sys.path` and `from kpkg.kernel import ...`. Offline compiles gave the launch's amdgcn
   in 12 of 12 comparisons *(field, E3)*:

```python
import triton
from triton.backends.amd.compiler import HIPBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from kernel import _gemm

def compile_gfx950(fn, signature, constexprs, attrs, options):
    sig = dict(signature, **{name: "constexpr" for name in constexprs})
    index = {name: (fn.arg_names.index(name),) for name in sig}
    source = GluonASTSource if fn.is_gluon() else ASTSource
    src = source(fn, sig, {index[n]: v for n, v in constexprs.items()},
                 {index[n]: HIPBackend.parse_attr(d) for n, d in attrs.items()})
    return triton.compile(src, target=GPUTarget("hip", "gfx950", 64), options=options)

k = compile_gfx950(_gemm, signature={"A": "*bf16", "B": "*bf16", "Out": "*bf16"},
                   constexprs={"M": 16, "N": 6144, "K": 2048}, attrs={"A": "DS", "B": "DS", "Out": "DS"},
                   options={"num_warps": 4, "waves_per_eu": 2})
print(k.metadata.shared, k.asm["amdgcn"].count("v_mfma_f32_16x16x32_bf16"))    # 8192 8
```

   LDS is `k.metadata.shared` (8192 here) while the amdgcn's `.amdhsa_group_segment_fixed_size` reads 0
   *(field, E6)*. A Gluon kernel's `k.asm` holds `source`, `ttgir`, `llir`, `amdgcn`, `hsaco`
   ([debugging.md](debugging.md) §1–§2).
4. **Know what only a launch catches.**
   - A constexpr must be hashable: `INSTR=[16, 16, 32]` at launch failed with `unhashable type: 'list'` where
     `triton.compile` worked *(field, E8)* (S17): pass a tuple.
   - A misspelled launch option raises `KeyError: Keyword argument ... was specified but unrecognised` (S17);
     `triton.compile` silently drops options that are not `HIPOptions` fields (S4).
   - The launch derives `D` and `S` from the real tensors, and raises if a `gl.constexpr` global the kernel read has
     changed (§4, S17).
   - LDS over the 160 KiB (163840 bytes) a workgroup may take: `triton.compile` builds it and the first launch raises
     `out of resource: shared memory` (S4; [debugging.md](debugging.md) §4).

## 11. Validating

Check and time the kernel on one GPU at each of its sizes: every output against the op's reference, every call
captured as in §8, the time against the op's baseline and against the kernel it would replace. A size counts on its own
speedup, not the mean: a plain-Triton RMSNorm read 1.023–1.029 at its 7 sizes of 3–18 tokens, under the
bar ([tuning.md](tuning.md) §1), and 1.04 or more at the others *(field, E17)*.

**Failed sizes.** A failure at one size (wrong, no build, crash, hang, not faster) fails that size only: fix it or drop
it from the kernel's list (§3), then check again.

- **The image.** Time kernel and baseline in the image the kernel will run in: a baseline that reaches aiter moves with
  the aiter build (7.02 against 7.95 µs at m = 8 *(field, E1)*), installing another aiter can replace Triton (use
  `AITER_USE_SYSTEM_TRITON=1`, S40), and on Triton 3.7.0 the launch rejects `llvm_fn_attrs` and `schedule_hint` changes
  the build (S8, S2) *(field, E18)*: check `triton.__version__`.

Correctness: bitwise or within each output's error bound, as the op requires ([numerics.md](numerics.md) §1, §8).

| Failure | Usually | § |
|---|---|---|
| It does not build or run at its first call | an import error, an entry that cannot take the op's arguments, a compile error at the first call | 3, 6, 10 |
| It crashes | a memory fault or segfault, an output of the wrong shape or dtype | 6, 10 |
| It hangs | a workgroup waiting inside a launch for another (§7), a device loop on a value never written (§6) | 6, 7 |
| It fails under capture | compiled in the capture, synchronized, or a replay with new inputs gave another result | 8 |
| An input changed | a read-only input written | 4 |
| Wrong values; wrong values after the timing | the math ([numerics.md](numerics.md)) or an arrival-order sum past its bound; wrong only after the timing: state kept across calls *(field, E8)* | 6, 8 |
| It is not faster than the baseline | the speed ([tuning.md](tuning.md)) | — |

**A/B a variant** as a copy with the one change, alternated with the original on one idle GPU (A, B, A, B, at least
four runs per arm): the same kernel's speedup moved by 0.4–3.2% between sessions *(field, E19)*; [tuning.md](tuning.md) §2.

## Evidence

Triton paths are `triton-lang/triton@c01b677` (tag v3.8.0), aiter's `ROCm/aiter@dbd8bf5`; "the ruler" is
[tuning.md](tuning.md) §1's, reading kernel durations from Kineto.

- E1 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler on one GPU, a kernel (A) and a copy with one change (B) alternated, 4 runs per arm (3 for the aiter builds), median kernel time] a Qwen3.5 GDN decode kernel at 2 tokens and 4 slots, recurrence with buffer `.cs` (A) against pointer `.cs` (B): 8.79 against 8.81 µs as the mean of each run's median call time, 8.827 against 8.813 µs as the median (B/A 0.9985); the N 6144 × K 2048 bf16 GEMM on the image's aiter (e7d2453f2) against a pinned one (dbd8bf5): baseline 7.02 against 7.95 µs at m = 8 (13.3%), 7.50 against 7.16 µs at m = 16 (4.5%), the candidate within 0.1–1.7%; a DSA sparse-MLA decode kernel (24 tokens) with KV splits 8 → 4: failed to build (CompilationError) in 4 of 4 runs; MM256-FP4 (1 token) with the fold factor of its gate launch 4 → 1: crashed in 4 of 4; both unchanged kernels passed 4 of 4
- E2 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 (the toy MoE N=4), Gluon kernels in CUDA graphs: one stream writing a 16,777,216-float region, reading it last, then overwriting it, 20 eager calls and 20 replays; the ruler on one GPU, a kernel (A) and a copy with one change (B) alternated, 4 runs per arm, median kernel time; a Gluon stream reading a 1 GiB bf16 tensor, timed with CUDA events; small Triton kernels timed as a CUDA graph replayed back to back (wall time) and by the ruler's timer (Kineto)] the last reader saw the values from before the overwrite in 20 of 20 eager calls and 20 of 20 replays; the N 2624 × K 6144 bf16 GEMM with `num_stages` 3 → 1 on the m ≤ 16 launch, speedup B/A 0.433–0.453 (2.21–2.30× the time), the unchanged m = 64 launch 1.003, 1.000, 0.9948, both arms accurate in every run; the stream at 96 programs × 4 warps with one 16-byte load per lane in flight (0.375 MB) against eight (3 MB): 885.2 against 3995, 876 against 3945, 885.9 against 3985 GB/s; a toy decode MoE (32 experts, top-4, hidden 256, intermediate 128, 2 tokens) recomputing top-k in its 40 consumer programs against a selection launch, the other two fusions on in both arms, same output (relative L2 0): 9.67 / 9.69 against 11.41 / 12.76, 9.89 / 9.52 against 11.13 / 12.75, 9.67 / 9.78 against 11.47 / 12.68, 9.875 / 9.793 against 11.621 / 13.193 µs (replayed / the ruler's timer) (the N 2624 × K 6144 bf16 GEMM and probe kernels)
- E3 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, launches of small Gluon and plain-Triton probe kernels with the JIT cache inspected; offline compiles for gfx950 compared by text] 12 specialization and option combinations gave 12 binaries in each frontend; 9 floats (0, 1, −1, 16, 1e30 among them) with True and False used one binary per frontend, and 15 more floats, inf and NaN included, added none (one run); reassigning a `gl.constexpr` global the kernel reads (4 → 5) or an allowed plain global (3 → 4) raised `RuntimeError` at the next launch, the same value or an unread global did not; a launched copy kernel built with 9 option variants got 9 cache entries with the same code; 36 kernel configurations from 8 Gluon families, each built with the 9 variants, kept identical instructions across them; offline compiles matched the launch's amdgcn in 12 of 12 comparisons (one run); `S` changed the code of 3 plain-Triton probes only with AMD buffer passes on, and of 3 Gluon copy and gather probes neither way (probe kernels and Gluon kernels of the 8 families)
- E4 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, direct calls of `run` checked against the op's reference, 3 seeds × 3 slot patterns × 2 output poisons; offline compiles for gfx950 with `DS` attributes] a Qwen3.5 GDN decode kernel at 2 tokens and 4 slots with its recurrence on buffer `.cs` and on pointer `.cs` accesses: 36 calls, 144 output comparisons within the op's bounds, 18 repeat pairs bitwise equal; the recurrence compiled to 4 buffer loads, 4 buffer stores, 1 global load and no global store on the buffer arm against 0, 0, 5 and 4 on the pointer arm, 1024 B of LDS on both
- E5 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the sum of the two target kernels' device durations per call, each call after restoring the state and a 1 GiB read flush, neither counted; 32 balanced A/B profiler rounds per input, each 10 replays of 20 calls; 8 A/A pairs] the recurrence with buffer `.cs` (A) against pointer `.cs` (B) at 3 seeds × 3 slot patterns: within ±1% for 4 of 9 inputs, B slower by more than 1% for 3 (B/A 1.02797, 1.01344, 1.01179), 2 straddling the boundary; every A/A interval contained 1; the accuracy checks after the timing passed (a Qwen3.5 GDN decode kernel, 2 tokens, 4 slots)
- E6 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, the ruler on one GPU: `num_stages` A/B 4 runs per arm, the skeleton against the plain-Triton N 6144 × K 2048 GEMM and the skeleton with one-step K prefetch 3 runs per arm in a fixed order; Gluon fp8 GEMMs against aiter's plain-Triton kernel in 5 flushed graph rounds in one process; the skeleton's direct calls against the op's reference, 20 eager calls, 20 replays and a second process per input] fewer stages: the N 6144 × K 2048 bf16 GEMM at m = 2, 4, 8, 16 1.533–1.625× slower, RMSNorm at 1024, 2048, 4096 tokens 1.047–1.120×, 1.092–1.095×, 1.051–1.052× slower; unshuffled E4M3 fp8 GEMMs with fp32 block scales (N 3072, K 1536) at m = 2, 8, 16 0.777–0.781×, 0.755–0.764×, 0.759–0.768× of aiter's time, both within bounds; the skeleton at N 6144, K 2048 and M = 2, 3, 4, 8, 12, 16, 17, 32, 33, 48, 64 with one positive and one signed input each: bitwise stable, 0–1 bf16 ulp on the positive input, 0.960–0.984 of the bound on the signed one, 8192 B of `metadata.shared` passed at every launch while the amdgcn's group segment read 0; checked and timed at m = 2, 4, 8, 16, 32, 64: no correctness, build or capture failure, all six sizes in each of 3 runs at speedup 0.373–0.434 over the baseline; 2.882–3.158× the time of the plain-Triton N 6144 × K 2048 GEMM at m = 2, 4, 8, 16, and 1.695–1.729× faster with one-step K prefetch
- E8 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2 (the two-phase grid N=4), launches of small Gluon probe kernels with the binaries counted in the JIT cache; planted copies on one GPU checked against the op's reference in captured graphs with poisoned outputs (a first capture and two replays with new inputs, fresh captures per input set, a repeat, a check after the timing) and timed by the ruler, and direct calls against the op's reference; two toy Triton elementwise phases of 131072 elements as two launches and as one grid split by program id, timed as a CUDA graph replayed back to back (wall time) and by the ruler's timer (Kineto)] `INSTR=[16, 16, 32]` as a constexpr failed at the launch with `unhashable type: 'list'` while `triton.compile` of the same kernel succeeded, and a tuple launched; a 1 KiB view at offset 0 of a 4 KiB buffer got `tt.divisibility = 16` and `tt.pointer_range = 32`, at offset 8 only the range, a 2 GiB + 16 KiB tensor only the divisibility, 3 binaries, `is_within_2gb` called twice per launch of a two-tensor kernel, cache hits included; an RMSNorm copy with `epsilon` hard-coded to 1e-5 passed every check at its sizes, and called with `epsilon` 1e-3 on 64 × 6144 inputs scaled by 0.01 had a maximum relative error of 2.235, the original kernel 0; a copy of an fp8 GEMM (N 3072, m = 16) storing 8 of its 16 rows: wrong values at the first capture with 24576 = 8 × 3072 non-finite mismatches, the original none (one run); the poison filled uint8, int32 and fp4 outputs with 0xFF bytes, fp32 and bf16 with NaN; a `run` keeping its first output in a module-level dict passed a source scan and gave wrong values at the first capture, the fresh captures, the repeat and the check after the timing; a math error: wrong values at the captures and after the timing; a changed reduction order: the same in one run, only a slower time in the other; state kept across calls: wrong values after the timing only; no difference between repeated runs in any; the two phases as one grid 6.33 / 4.30, 5.66 / 4.38, 5.66 / 4.33, 9.191 / 4.443 µs (replayed / the ruler's timer) against two launches 7.42 / 8.49, 7.39 / 8.57, 7.43 / 8.50, 8.471 / 8.610 µs, replay ratio 0.854, 0.766, 0.762, 1.085, outputs equal in every run (copies of a plain-Triton RMSNorm at hidden 6144 and of an fp8 GEMM, probe kernels)
- E9 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, CUDA-graph captures and JIT probes on one GPU, with a tripwire on `JITFunction._do_compile` during each capture; the captured checks of E8 on an RMSNorm copy whose JIT key changed per call; an autotuner probe in 16 fresh processes] a constexpr warmed at 16 and launched at 32 inside a capture compiled there with one `_do_compile` call, and the tripwire raised "compiled in the capture"; the RMSNorm copy failed at every size; two fresh processes sharing a warm `TRITON_CACHE_DIR` each called `_do_compile` once; an autotuner with two equal-cost configurations, listed in alternating order, timed both at its first call and neither afterwards in each of 16 processes run four at a time, 6 picking the first-listed configuration and 10 the second; a `torch.empty` tensor allocated in a capture kept its address over 3 replays and held the third replay's values; `.item()`, `.cpu()`, `.tolist()`, `torch.cuda.synchronize()` and `torch.nonzero`, each called alone on a CUDA tensor in a fresh process, failed the capture (a plain-Triton RMSNorm copy and probe kernels)
- E10 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (input mutation and capture N=3), a source scan of the launch code for writes to inputs by name, `global` statements and synchronizing calls (CPU), and the captured checks of E8 on one GPU of planted copies, the read-only inputs compared byte for byte around each call; `torch.cuda.graph` captures of single torch calls with `capture_error_mode="global"`] `x.add_(1)` in `run` and `weight.add_(1)` in a helper taking the input's name were found by the scan, and the same write through a helper parameter named `buf` passed it and failed the byte comparison at the first capture on all 14 RMSNorm sizes; `global` and `nonlocal` were found by the scan, a module-level dict written in `run` passed it; planted one at a time at the top of `run`, `.item()`, `.cpu()`, `.tolist()` and `torch.cuda.synchronize()` were found by the scan and `torch.nonzero`, `x[mask]`, `torch.argwhere` and `repeat_interleave` without `output_size` passed it; each of the eight, called alone on a CUDA tensor after one eager call, failed the capture, two controls (`repeat_interleave` with `output_size` among them) captured (plain-Triton RMSNorm copies)
- E11 [2026-11, gfx950 (offline), Triton 3.8.0, N=1, `triton.compile` for gfx950 without a GPU] 108 builds of row tiles: with a constexpr M covering an 8-, 16-, 32- or 64-row tile no mask instructions (3–56 with a runtime M), masks kept where M did not fill the tile; over M = 1–128 a `range(M)` loop compiled without a branch at M = 1–22 and with 1–2 at 23–128, using 17–74 VGPRs against 66 with a runtime M; of 11 sizes of existing kernels compiled with a constexpr and with a runtime token count, not all became simpler (Gluon row-tile probes)
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, trivial Gluon kernels (one 64-float load, add and store per program): replays of a bare CUDA graph of 1–64 chained kernels timed with CUDA events, least-squares slope; eager launches, 2000 × 5 rounds, host clock; the ruler's timer (Kineto); probe kernels reading past a view with `gl.amd.cdna4.buffer_load`] replay 1.815 µs per further kernel at grid 1 and 1.844 µs at grid 256, intercept 3.643 and 3.754 µs; host time 6.249 µs + 1.004 µs per tensor + 0.1186 µs per int; `get_tensor_specialization` 0.576 µs per call, 8 calls per 8-tensor launch; 8 launches of 395.6 µs kernels 3166 µs wall against 3165 µs of kernels, of trivial kernels 171.9 µs wall against 171.7 µs of host time; the ruler's timer: median of 45 one-kernel readings 4.23 µs; on a 64-element view of a larger allocation, unmasked `buffer_load` offsets 64–79 returned 64.0–79.0, the allocation's next elements, and masked lanes without `other` returned 0; all 85 buffer ops of 27 compiled probe kernels have `num_records` `0x7ffffffe` (probe kernels)
- E14 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=?, Kineto trace of the calls at each size] kernel launches per call over the 242 sizes of the library's 154 kernels: 1 in the fp8 GEMMs and the norms; 2 in the N 2624 × K 6144 bf16 GEMM at m = 64; 2–8 in the MoE layers; 2–3 in DSA; 3 in gated attention; 1–2 in GDN decode; 5–8 in GDN prefill
- E15 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1 (the self-resetting counter N=3), Gluon fold and merge kernels in CUDA graphs over 4–8 XCDs, replay time and the ruler's timer (Kineto)] 4, 16, 64 splits × 4096, 16384, 65536 fp32 outputs, 64 outputs per one-wave program: counters zeroed by an earlier node, 2000 of 2000 replays right with `acq_rel` and with `relaxed` at each size, the `relaxed` fold reading a scratch the reference had just filled with the same partials (E22); without a reset, 1999 of 1999 later replays wrong; the merge launch 0.03–0.65× the replay time of the `acq_rel` fold and 0.51–0.92× of the `relaxed` one, 0.12–0.82× on the ruler's timer at up to 16 splits and 16384 outputs, each fold's time including its zeroing node; a counter the last arrival reset itself: 1000 of 1000 replays right in each of 3 runs (Gluon fold probes)
- E16 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, synthetic fp8 VALU MoEs and a decision sweep, CUDA-graph replay time and the ruler's timer (Kineto), arms rotated per round] two MoE layouts × 1, 2, 8, 16 tokens, 16 paired rounds per size: recomputing the top-8-of-256 decision in every consumer slower on both timers, the output bitwise equal to the baseline configuration's; 7 decisions × 2 or 16 tokens × 40, 256, 1024 or 4096 consumer programs = 56 configurations, 12 rounds each, the recomputing and publishing arms bitwise equal: top-8 of 256 with 4 or 16 split partials faster recomputed at 1024 programs and published at 4096; median extra-launch cost 3.2696 µs replayed and 4.4679 µs on the ruler's timer, which as a constant predicted the faster arm in 49 and 50 of the 56; identical-arm intervals excluded zero at 8 configurations replayed and 3 on the ruler's timer, not corrected for multiple comparisons (synthetic probe kernels)
- E17 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, a reference run of the ruler, stored speedup against the op's baseline] a plain-Triton RMSNorm at hidden 6144: 1.023–1.029 at its 7 sizes of 3–18 tokens and 1.040–1.214 at 64–4096 tokens
- E18 [2026-11, gfx950 (offline), Triton 3.7.0 and 3.8.0, N=1, `triton.compile` for gfx950 without a GPU, static instruction count of the whole kernel] a plain bf16 `tl.dot` K loop (64 × 64 × 64 tile, 4 warps, 2 stages, `schedule_hint="memory-bound-attention"`, a runtime trip count with `D`): 274 instructions, 16384 B of LDS and 12 `v_mfma_f32_32x32x16_bf16` on 3.7.0 against 405, 33968 B and 16 on 3.8.0; the hint changed 3.7.0's build (278 → 274 instructions, `iterative-ilp` added) and left 3.8.0's identical (probe kernel)
- E19 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3 runs in each of 3 sessions, the ruler on one idle GPU, each kernel alone: the kernel (A) alternated with a copy whose first line carries a comment (A'), 4 runs per arm, the spread taken over the first 3 runs of A; then three runs of the fp8 GEMM's A' timed in the same rounds as A; ratio = the exponential of the mean log ratio of baseline time to kernel time, time = median kernel time] ratio spread (max − min) / min over 3 runs of A: 2.385% (an fp8 GEMM at N 3072, m = 16), 0.911% (a Qwen2-MoE router, 256 tokens), 1.731% (a Qwen3.5 GDN decode kernel, 2 tokens), 0.942% (DS256, 2 tokens); the fp8 GEMM's A' in the rounds of A 2.77%; mean kernel time of A' over A 0.987, 1.002, 1.005, 0.997 in the order of the four; in two later sessions the ratio spread 2.51% and 2.32% (the fp8 GEMM), 0.98% and 2.50% (the router), 0.41% and 1.51% (GDN decode), 2.42% and 3.22% (the MoE), the fp8 GEMM's A' in the rounds of A 1.8% and 4.0%, A' over A 0.995–1.003 and 1.003–1.011
- E20 [2026-11, gfx950 (offline), Triton 3.7.0 and 3.8.0, N=1, `triton.compile` for gfx950 without a GPU] the 11 N 3072 × K 1536 fp8 GEMM kernels from m = 16 up (m = 16, 32, 64, 128, 256, 1024, 2048, 4096, 6144, 8192, 8193) all compiled under 3.8.0 and all failed under 3.7.0: m = 16 and 64 because `shared_memory_descriptor._reinterpret()` requires `dtype`, m = 32 on an `AssertionError` in `core.py` `__getitem__`, m = 128 on its offsets layout, the other seven on the missing `compute_efficient_padded_shared_layout`
- E21 [2026-11, gfx950 (offline), Triton 3.8.0, N=1, `triton.compile` for gfx950 without a GPU, amdgcn instruction count] a test kernel with a 4-load loop body: `gl.static_range` gave 120 instructions at 8 trips and 6513 at 512, `range` 120 at 8 and 129 at 512 (test kernel)
- E22 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, Gluon fold kernels in CUDA graphs, 3000 replays per arm and size, the partials set to NaN before every replay, counters zeroed by an earlier node] 8 and 32 splits × 16384 and 262144 fp32 outputs: `relaxed` 3000 of 3000 replays wrong at each size, `acq_rel` and `relaxed` with `.wt` partial stores 0 of 3000; one `buffer_wbl2` and one `buffer_inv` in each `acq_rel` fold, none in the `relaxed` ones (Gluon fold probes)
- E23 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=1, `triton.autotune` over two configurations differing only in an unused constexpr, fresh processes on one GPU sharing a warm Triton cache; the captured checks of E8 with E9's tripwire on `JITFunction._do_compile`] 16 processes run one at a time and 16 run four at a time each timed both configurations at its first call and none at its second; one at a time all 16 picked the configuration timed second, four at a time 10 the first-listed and 6 the second; an RMSNorm and a GEMM copy whose JIT key changed per call: every size failed as "compiled in the capture" (copies of a plain-Triton RMSNorm and of the N 6144 × K 2048 bf16 GEMM)
- E24 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=2, the captured checks of E8 on one GPU] a copy of a plain-Triton RMSNorm whose `run` reads a device value on the host after its launch (`float(x[0, 0])`), at 512 tokens: the first capture failed in both runs (a copy of a plain-Triton RMSNorm at hidden 6144)
- S1 triton-lang/triton@c01b677:python/triton/experimental/gluon/_runtime.py:45 `GluonJITFunction(JITFunction)` swaps only the AST source; the module takes `ttg.num-warps` from the options (:32) and `ttg.threads-per-warp` from the warp size (:34); the verifier requires a layout's warp count to equal the module's (lib/Dialect/TritonGPU/IR/Dialect.cpp:3877, lanes :3863)
- S2 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:585 `add_stages`: Triton `make_ttir` + `make_ttgir`, Gluon `gluon_to_ttgir` (:327–349, no pipeliner, no buffer-op pass); `make_ttgir` coalesces (:269), reads `matrix_instr_nonkdim` and `kpack` (:273) and `num_stages` (:288–289), runs the buffer-op passes under `use_buffer_ops` (:303); `schedule_hint` "right now no effect" (:104); `AMDGCN_USE_BUFFER_OPS` defaults to on (python/triton/knobs.py:517)
- S3 triton-lang/triton@c01b677:third_party/amd/lib/TritonAMDGPUTransforms/ConvertToBufferOps.cpp:135 `canUseBufferOps`: a splatted base plus 32- or 64-bit offsets, safe by `tt.pointer_range` 32 on the argument (:112–130) or by a byte offset proven under 2 GiB
- S4 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:78 `HIPOptions.num_warps = 4`; warp size 64 (:114); a power of two (:116); `kpack` other than 1 overwritten with 1 on gfx950, with a deprecation warning (:119–123); `parse_options` raises `num_ctas > 1 not supported on gfx950` (:162–163; `supportsMultiCTALaunch` is false there, third_party/amd/lib/Dialect/TritonAMDGPU/IR/TargetFeatures.cpp:240) and keeps only `HIPOptions` fields (:181); `gl.barrier()` synchronizes a CTA, `gl.barrier(cluster=True)` a cluster when `num_ctas > 1` (python/triton/experimental/gluon/language/_core.py:703); a kernel whose `metadata.shared` exceeds the device's `max_shared_mem` raises `OutOfResources` when its first launch loads it (python/triton/compiler/compiler.py:466)
- S8 triton==3.7.0+gitb4e20bbe.rocm7.14.0a20260608:python/triton/runtime/jit.py:697 in Triton 3.7.0 (that ROCm wheel), a launch keyword that is not an option raises `KeyError`; its `HIPOptions` has no `llvm_fn_attrs`; its Gluon has no `clamp`, `aggregate_replace`, `expect_zero`, `amd.slice`, `amd.cdna4.compute_efficient_padded_shared_layout` or `amd.cdna4.scaled_upcast`, all present in 3.8.0; `schedule_hint` `memory-bound-attention` sets `amdgpu-sched-strategy` `iterative-ilp` (backends/amd/compiler.py:393)
- S16 triton-lang/triton@c01b677:python/triton/compiler/code_generator.py:387 the globals a JIT body may read; `NameError` at :411
- S17 triton-lang/triton@c01b677:python/triton/runtime/jit.py:593 the key `(tuple(specialization), str(options))`, a constexpr entering it as `("constexpr", value)` (:409); caches per device (:738); an in-process miss calls `_do_compile` (:757), which reads the disk cache inside (:877); unknown launch keyword `KeyError` (:715); changed globals `RuntimeError` (:761); `ConstexprFunction.__call__` returns the raw value outside JIT, a constexpr inside (:1153); `Autotuner.run` times every config at a key's first call (python/triton/runtime/autotuner.py:240)
- S20 triton-lang/triton@c01b677:python/src/specialize.cc:274 an int equal to 1 becomes a constexpr, otherwise `i32` or `i64` by range (:281), `u64` above (:297), `D` for a multiple of 16 (:283); each tensor's dtype goes through Python's `canonicalize_ptr_dtype` (:329), whose table has no `float4_e2m1fn_x2` or `float8_e8m0fnu` (python/triton/_utils.py:77) and raises `KeyError` (:120); a Python callback per tensor without native tensor specialization (:342–370); bool `u1` (:377), float `fp32` (:385), `None` a constexpr (:522)
- S21 triton-lang/triton@c01b677:third_party/amd/backend/compiler.py:236 `get_tensor_specialization`: `D` by alignment (python/triton/backends/compiler.py:89), `S` by `is_within_2gb` on the storage (:211); HIP opts out of native tensor specialization (:140); `parse_attr`: `S` → `tt.pointer_range` 32 (:229), `D` → `tt.divisibility` 16 (python/triton/backends/compiler.py:75)
- S38 triton-lang/triton@c01b677:python/triton/experimental/gluon/language/amd/_layouts.py:34 `AMDMFMALayout` version 4 is gfx950
- S40 ROCm/aiter@dbd8bf5:setup.py:124 without `AITER_USE_SYSTEM_TRITON=1`, aiter's setup.py replaces the installed Triton (:131–139)
- S44 torch==2.12.0+rocm7.14.0a20260608:torch/_torch_docs.py:8242 `torch.nonzero` on a CUDA tensor "causes host-device synchronization", `torch.argwhere` too (:6861); `repeat_interleave`'s `output_size` "will avoid stream synchronization" (:13248); a bool index goes through `nonzero` (torch/_meta_registrations.py:3634); the same notes in the public docs, https://docs.pytorch.org/docs/stable/generated/torch.nonzero.html, torch.argwhere.html, torch.repeat_interleave.html
