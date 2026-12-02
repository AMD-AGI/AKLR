---
name: debug-flydsl-kernel
description: >
  Diagnose a FlyDSL kernel that is wrong, NaN, zero, hanging, or refusing to compile.
  Symptom-indexed: start from what you observed, land on the cause. Covers the stale-cache
  false negative and what the JIT cache key does not see, shape-dependent bounds baked from
  host integers, softmax -inf arithmetic, partition/stride addressing, FP8 error budgets,
  the three loop forms and what each carries, non-short-circuit and/or in traced code,
  buffer_load offset units, and barrier divergence. Use when a FlyDSL kernel produces
  incorrect output or fails to build.
allowed-tools: Read Edit Bash Grep Glob Agent
basis: "measured N=3 (outputs, errors, NaN counts and the final ISA read back on FlyDSL 0.5.0 and Triton 3.8.0, every check an evidence line names run again on a second GPU); the cache-key list, the conditionals and the rest are read from FlyDSL source"
---

# Debugging a FlyDSL kernel

## Before anything else: clear the cache
FlyDSL caches compiled kernels aggressively, and a stale cache makes a correct fix appear not to work.
**Do this before you believe any result**, including a failing one:

```bash
rm -rf "${FLYDSL_RUNTIME_CACHE_DIR:-$HOME/.flydsl/cache}"
```

If the launch wrapper is memoized, clear that too:

```python
compile_my_kernel.cache_clear()      # any @functools.lru_cache on the compile path
```

Everything below assumes you have done this. Debugging that skips it can burn hours
"fixing" a bug that was already fixed.

### What the cache key sees
Clearing is the blunt fix; knowing the key tells you when a result was stale without one. On FlyDSL 0.5.0
no source enters the key: every call of a `@flyc.jit` function traces again, and the key is the traced IR
with the pipeline, the target, the toolchain and eight environment variables (the five below, plus
`FLYDSL_KTRACE_ENABLE`, `FLYDSL_KTRACE_BLOCKS`, `FLYDSL_KTRACE_BUFFER_BYTES`; read from its
`jit_function.py`). An edit that changes what the kernel computes gets a new binary wherever the edited
code lives; a stale binary comes from a launch cache in front of FlyDSL that keeps one compiled launch
per jit object and does not trace it again *(field, E1)*. Check `flydsl.__version__` before you rely on
the v0.3.2 key below. In FlyDSL v0.3.2 (`python/flydsl/compiler/jit_function.py`) the key of a
`@flyc.jit` call is built from:

- the FlyDSL toolchain — the Python sources of `flydsl.{compiler,expr,extension,runtime,utils}` and the
  native libraries (C++ passes) — plus the `.py` files of every directory in `FLYDSL_EXTRA_SOURCE_DIRS`;
- the launcher's source, and the source of the functions it reaches (`@flyc.kernel` / `@flyc.jit`
  functions and plain helpers). On FlyDSL 0.5.0 the directory does not matter: a plain helper in another
  directory, read as a module global and edited from returning 1 to 2, gave 2 in a second process sharing
  the cache directory, with and without `FLYDSL_EXTRA_SOURCE_DIRS` *(field, E1)*;
- the methods it calls on the class the launcher is defined on;
- closure values that are `int`, `float`, `bool`, `str`, `None`, `tuple` or `Enum`, and module globals
  the launcher reads (scalars and builtin containers by value);
- the GPU target the backend resolved, and the compile hints in effect (`flyc.compile[{...}]`);
- each argument's signature — for a raw `torch.Tensor`: dtype, rank and which axis has unit stride,
  **not its shape** (raw tensors are wrapped layout-dynamic; `flyc.from_dlpack(t)` makes the shape
  static and part of the key); for an `fx.Pointer` (`from_c_void_p`): element type, address space and
  alignment only;
- five environment variables: `FLYDSL_COMPILE_OPT_LEVEL`, `FLYDSL_COMPILE_BACKEND`,
  `FLYDSL_COMPILE_LLVM_DIR`, `FLYDSL_DEBUG_ENABLE_DEBUG_INFO`, `FLYDSL_EXTRA_SOURCE_DIRS`.

On FlyDSL 0.5.0's own launch path no change tested kept a stale binary. A probe kernel storing a value
`V` changed from 1 to 2 stored 2 in 3 of 3 runs for each of these changes: a method of a helper class
instantiated inside the kernel, a helper from another directory read as a module global or through a
module attribute, a closure `dict`, a closure scalar, or an environment variable the kernel's own code
reads, each changed between two processes sharing the cache directory; a closure `dict` mutated, or a
closure scalar rebound, on the same jit object; the same jit object with `FLYDSL_RUNTIME_ENABLE_CACHE=0`
after the environment variable changed. A raw-tensor kernel launched at 2048, 8192 and 65536 rows left
one disk cache entry, because the shape is not in the IR *(field, E1)*.

Behind a launch cache that keeps one compiled launch per jit object for the life of the process, a value
changed after the jit object's first call keeps the first binary: a mutated closure `dict`, a rebound
closure scalar and a changed environment variable each stored 1 after the change to 2, with
`FLYDSL_RUNTIME_ENABLE_CACHE=0` as well. A new factory call (a new jit object) or a new process stored 2
*(field, E1)*. Under such a cache, build a new launcher or start a new process after you change anything
the trace reads.

Two more cases:
- A module global read through `const_expr` is safe when it lives in the kernel's file or directory:
  changing it after the first compile raises `RuntimeError: global '…' changed since first compile`. A
  global in a helper module **from another directory** is not in the key, so the same jit object silently
  keeps the old branch. Aliasing it to a local of the factory function makes new jit objects and new
  processes recompile; the existing jit object still keeps the old binary.
- A module-level dict that is first filled during tracing (e.g. a cache of generated asm strings) makes the
  next call of the same jit object, `flyc.compile` included, raise `RuntimeError: global '<dict>' … changed
  since first compile`. Fill it before the first call, or keep the cache inside the builder.

Three checks that settle "did my change run?":
- **Break it on purpose.** Make the kernel compute something wrong (scale by 2) without clearing the
  cache. If the old correct result comes back, every earlier measurement of that edit was stale.
- **Identical numbers are a signal.** Variants that should differ but report byte-identical timings, or
  identical `VGPR_Count` / `Accum_VGPR_Count` / `SGPR_Count` in a rocprofv3 kernel trace, may be one
  cached binary; two real variants can also share register counts, so confirm with the next check. Two
  probe variants with different instructions both read 2 VGPR and 14 SGPR in the final ISA, and one
  FlyDSL GEMM binary (N=1024, K=7168, M=1) timed under two labels showed no difference *(field, E1)*.
- **Read what was compiled.** In a fresh process, `FLYDSL_DUMP_IR=1` skips the disk cache and writes every
  pass and `NN_final_isa.s` under `$FLYDSL_DUMP_DIR/<kernel>/` (default `~/.flydsl/debug`;
  `python/flydsl/utils/env.py:249-251`, `python/flydsl/compiler/jit_function.py:1414`). How to read the dump:
  `../gemm/mainloop.md` §10.

## Start from the symptom
| What you observe | Causes to check | Section |
|---|---|---|
| Output is all NaN | `-inf` minus `-inf` in softmax, or divide by zero | [§1](#1-all-nan) |
| Output is all zeros | wrong output address, or an unwritten intermediate | [§2](#2-all-zeros) |
| Errors far larger than the data path's precision | missing partitions, or a layout/addressing mismatch | [§3](#3-mostly-wrong) |
| Some shapes partly unwritten, depending on the order shapes ran | a bound baked from a host integer | [§3](#a-bound-or-address-baked-from-a-host-integer) |
| Errors about the size of the data path's precision | FP8 quantization, or a scale near 1 applied twice | [§4](#4-slightly-off) |
| Won't compile, or crashes at trace time | `range` vs `range_constexpr`, loop-state typing, scalar/vector mismatch | [§5](#5-wont-compile) |
| GPU hangs | loop bounds (`step == 0`); on gfx950 a divergent barrier can give stale LDS but does not hang: every launch of 9 barrier arms at 2, 4 and 16 waves per workgroup completed *(field, E2)* | [§6](#6-hang) |

The distinction that matters most is **§3 versus §4**. A large mismatch is structural — you have the
wrong data. A small mismatch is numeric — you have the right data at the wrong precision. Classify before
you dig, but the two cause sets overlap: a scale far from 1 applied twice puts every element far off, and an
addressing bug confined to a tail tile leaves only a few elements wrong.

---

## 1. All NaN

### `-inf` minus `-inf`
When every token in a partition is masked out (past the end of the context), `qk_max` stays at `-inf`.
Then `exp(s - qk_max)` becomes `exp(-inf - (-inf))` = `exp(NaN)` = NaN, and it propagates through the
whole reduction.

```python
safe_diff = (qk_max > NEG_INF).select(diff, ZERO_F)
```

### Divide by zero in normalization
If every probability is zero, `exp_sum` is zero and `1/exp_sum` is `inf`.

```python
safe_sum = (running_sum > ZERO_F).select(running_sum, fx.Float32(1.0))
inv_sum  = fx.Float32(1.0) / safe_sum
```

### Locate it from the host
Do not guess which buffer went bad — print them. Probes like these are temporary: put them in the
kernel or in a scratch script, and remove them before you hand the kernel back.
A submitted kernel carries no `print`, and a probe left behind reads to the next session as
something the operator is supposed to emit. It also stops the kernel being timed: a host
`torch.cuda.synchronize()` + `print` left in the launch function of a FlyDSL GEMM (N=1024, K=7168, M=64)
made CUDA-graph capture fail (`hipErrorStreamCaptureInvalidated`) in 3 of 3 runs *(field, E11)*:

```python
torch.cuda.synchronize()
print(f"exp_sums   nan={exp_sums.isnan().sum()}  inf={exp_sums.isinf().sum()}")
print(f"max_logits nan={max_logits.isnan().sum()}  range=[{max_logits.min():.4f}, {max_logits.max():.4f}]")
print(f"temp_out   nan={temporary_output.isnan().sum()}")
```

Fill the intermediates with a sentinel before the call, then read the NaN counts in chain order
(`exp_sums` / `max_logits`, then `temporary_output`, then the output). The first buffer with a NaN is where
to look, among the buffers this launch wrote: on aiter's FlyDSL split-KV paged-attention decode (bf16,
batch 4, 16 query / 2 KV heads, head dim 128, page 16, contexts 1024–4096), a plan with `max_partitions=1`
writes the output directly and leaves all three intermediates unwritten. A clean `max_logits` does not clear
the QK path: the max drops a NaN operand, so with `max_partitions=64` a NaN or `+inf` in Q or K left
`max_logits` at 0 NaN and showed in `exp_sums` (4–16 entries) and in whole rows of `temporary_output`
(512–2048), while a NaN in V showed in `temporary_output` alone (8) with `exp_sums` clean. A NaN in K past
the context end showed nowhere, because it is masked *(field, E11)*. Another kernel's max and reduce may
carry a NaN differently: inject one into K and one into V once to learn how your chain behaves. When the
bug is found, the fix goes into the kernel and the probes do not.

---

## 2. All zeros

Zeros can mean *the write went somewhere else*, not *the compute produced zero*: rule that out before you
debug the compute.

### Wrong stride
A wrong output stride (such as `stride_out_seq`) sends every store with a non-zero index along that axis to the
wrong address, while index 0 lands right:

```python
print(f"out strides: {output.stride()}, temp strides: {temporary_output.stride()}")
```

### Partition slot versus partition index
If the reduce kernel reads partial results from slots `0 .. n-1` (**`part_z`**, counted from the first
partition this launch or this window covers), each partition's output must be written to its slot, not to
its absolute partition index counted from token 0. The two coincide when the first live partition is 0 (no
sliding window, or a window as long as the context), so only a test with a window shorter than the context
catches the mistake. On a Triton split-KV paged-attention decode with a separate merge kernel (batch 1–64,
up to 2048 blocks of 16 tokens per sequence), absolute-index stores gave the slot kernel's output at window
0 and 32768 (SNR 49.3–49.5 dB) and wrong output at windows 32, 1024 and 8192. What the wrong output looks
like depends on the scratch: with zero-filled scratch 58–100% of the rows were exactly zero, with
`torch.empty` scratch 10–74% of the outputs were non-finite and no row was zero *(field, E12)*, so this bug
also belongs under §1. Check which index your reduce kernel reads.

### The intermediate was never written
If the main kernel never writes `exp_sums` / `max_logits`, the reduce kernel faithfully reduces
uninitialized memory. Prove it with a sentinel:

```python
exp_sums.fill_(-999.0)
# ... launch ...
torch.cuda.synchronize()
print(f"exp_sums[0,0,0,:4] = {exp_sums[0,0,0,:4]}")   # must NOT still be -999
```

This distinguishes "wrote zeros" from "wrote nothing", which look identical otherwise.

---

## 3. Mostly wrong

### Missing partitions
If `grid_z < total_partitions` and the kernel handles exactly one partition per CTA with no loop, the last
`total_partitions − grid_z` partitions of the context are silently skipped:

```python
total_parts = math.ceil(context_len / KV_COMPUTE_BLOCK)
print(f"grid_z={grid_z}, total_parts={total_parts}")
assert grid_z == total_parts or kernel_has_multi_partition_loop
```

### The all-1s isolation test
Fill every input with `1.0`. All softmax probabilities become equal and the PV output is exactly
`1.0`, so any deviation is a layout or addressing bug rather than a data-dependent one:

```python
query.fill_(1.0); key_cache.fill_(1.0); value_cache.fill_(1.0)
```

**Know its blind spot.** With all-1s inputs every softmax weight is equal and every V row is 1, so any
kernel that outputs a convex combination of *some* V rows gives exactly 1.0. On a Triton paged-attention
decode (16 query / 2 KV heads, head dim 64, block 16, batch 1 and 8) with injected bugs, all-1s output was
bit-exact for V/P misalignment (V token rows reversed in the 32-token tile, V rows of the two KV heads
swapped), Q/K misalignment, a skipped second tile per segment, an online softmax that never rescales, and
every token reading the next block-table entry; random inputs put the misalignments at −0.4 to −2.9 dB
against 49.3–49.6 dB for the correct kernel. All-1s caught a merge that does not divide by the softmax sum
(−85 dB), and the in-tile V reversal only where a context is not a multiple of the tile, and weakly: 29.1
and 54.2 dB, the second above what the correct kernel reaches on random inputs, so only an exact `== 1.0`
check sees it *(field, E13)*. Passing all-1s clears normalization; it clears
neither the layout, nor the addressing, nor dropped partitions. Clear those with random Q/K/V whose V rows
differ by token and by head.

### Single-partition isolation
Force `max_context_partition_num=1` (one-shot mode) to bypass the reduce kernel entirely. If it passes
here and fails with multiple partitions, the bug is in partitioning or reduction, not in the main
compute.

### A bound or address baked from a host integer
A Python `int` folded into the IR — a `num_records_bytes`, a stride, an address constant — belongs to
the one compiled artifact. If it was derived from a shape and reached the kernel through a channel the
cache key does not see (a `dict` in a closure, a helper object's attribute; see
[What the cache key sees](#what-the-cache-key-sees)), every later shape with the same dtype reuses the
first shape's value.

Signature, behind a launch cache that keeps one compiled launch per jit object without tracing again: part
of the output is wrong, only for shapes run after the first one compiled in the same process. On a 2-D
int32 store kernel over four shapes (64×256 to 512×2048, 64 KiB–4 MiB of output), a byte bound from a
closure `dict` left each later, larger shape unwritten from byte 65536 on with no wrong value when the
smallest ran first, 4 of 4 shapes correct when the largest ran first, and 2 of 4 in the order 256 KiB,
4 MiB, 64 KiB, 1 MiB; a stride from a closure `dict` left the three later shapes partly unwritten and partly
wrong in each of three orders; each shape alone was correct. FlyDSL 0.5.0's own launch path traces every
call and gave 4 of 4 correct in every order *(field, E3)*, so a test through it can pass while the kernel
fails behind such a cache: test through the path that will run it. **The decisive experiment is to run the
same shapes in reverse order:** failures that follow the shape are shape-specific; failures that follow the
position are a stale bound or stride.

Fix: derive every quantity that varies with the shape from the kernel's traced arguments
(`fx.Int32` sizes, the tensor's layout); a traced `num_records_bytes` and stride were correct at every shape
and order *(field, E3)*. Keep host constants for what genuinely changes the code — branch choice, unroll
count, vector width — but pass them as `fx.Constexpr` arguments or closure scalars, not as a `dict` or object
read at trace time. On an element-wise add whose vector widths 4 and 8 compile to 2 and 4
`buffer_load_dwordx4`, a width from an `fx.Constexpr` argument or a closure `int` changed from 4 to 8 ran
the width-8 binary on both launch paths; a width from a closure `dict` mutated on the same jit object ran the
width-4 binary behind the per-jit-object launch cache, and width 8 after a second factory call, in a second
process, and on FlyDSL's own path *(field, E4)*.

### Differential against another backend
```python
torch.testing.assert_close(flydsl_output, gluon_output, atol=5e-3, rtol=5e-3)
```
An element-wise comparison against a Gluon or Triton implementation of the same math localizes the
divergence far faster than reasoning about the layout.

Read the mismatch mask, not the pass or fail of `assert_close`: count the mismatches per 16×16 tile and look
at the densest tiles. Two correct bf16 GEMMs with fp32 accumulation, FlyDSL against Triton, were bitwise
equal at (N, K, M) = (28672, 512, 256) and (1536, 1536, 64), but `atol=rtol=5e-3` flagged 2 and 11 correct
elements at (6144, 2048, 8) and (6144, 2048, 64), 84 at (1536, 7168, 1024) and 498 (0.13%) at
(6144, 16384, 64); they passed from rtol 5.9e-3–7.7e-3. With two 16-column blocks swapped, or one 16×16 tile
missing its last 32 K values, the densest tile of the mask was the planted one at all 6 shapes *(field, E14)*.
A failing `assert_close` with a scattered mask of that size at K ≥ 2048 is rounding; a dense block is a bug.

---

## 4. Slightly off

Before treating a small mismatch as a bug, check whether it is the expected error budget.

| Source | Expected magnitude | Verdict |
|---|---|---|
| FP8 data path (Q per row and P in FP8 for the MFMAs) vs an fp32 reference | set by how sharp the softmax is: on aiter's FlyDSL FP8-KV paged-attention decode (head dim 128), max abs error 0.0030–0.0039 with U(−1,1) inputs at group 8, contexts 256–4096 (0% of elements failing `atol=rtol=5e-3`), 0.0070–0.0073 at group 16, page 16, contexts to 8192 (0.3–0.4% failing); 0.0053 / 0.0115 / 0.048 with Q×2 / ×4 / ×8 (0.03% / 3% / 46% failing), 0.13 with N(0,3²) Q (67%) *(field, E5)* | **not a bug** if the kernel sits much closer to an emulation of the same FP8 path (online softmax per 256-token tile, P quantized against the running max): 0.0014–0.0017 at U(−1,1), 0.0066–0.0078 at Q×8, but 0.016–0.063 at N(0,3²). With U(−1,1) inputs most of the error comes from quantizing P (P alone 0.0030–0.0037, Q alone 0.0011–0.0013); from Q×4 on, from quantizing Q *(field, E5)* |
| Reference quantizes Q per row, kernel per tensor (or the reverse) | in float64 attention (8 query heads, head dim 128, batch 4–64, contexts 256–4096, e4m3), relative L2 0.73–0.87% for U(−1,1) Q, 1.9–2.2% for N(0,1), 5.4% (context 256) to 7.5% (context 4096) for N(0,4²), 8.3% (4.5–16% by seed) when one query head in 8 is 16× larger, because the per-tensor scale follows the largest head; only N(0,4²) and the outlier heads fail `atol=rtol=5e-3` *(field, E6)* | quantization mode mismatch: emulate both modes and see which one the kernel sits on (aiter's FlyDSL FP8 pa_decode, per row: 0.2–1.2% from a per-row emulation, 2.5–5.2% from a per-tensor one *(field, E6)*), then make kernel and reference use the same mode |
| `_scale` composition | arbitrary | verify `_scale = softmax_scale * q_scale * k_scale` |

A real bug in this class is **applying `v_scale` twice** — once while scaling the
probabilities and again after the PV product. It scales every output by `v_scale` once more: when `v_scale`
is near 1 the error is small and uniform, and easy to mistake for quantization noise.

---

## 5. Won't compile

### The three loop forms
Only `range_constexpr` unrolls at trace time: its induction variable is a Python `int` and can index a
Python list. Both `range` forms emit an `scf.for` whose induction variable is an SSA value, and indexing a
Python list with it raises `TypeError: list indices must be integers or slices, not ArithValue` *(field, E15)*:

```python
for i in range(4):            # WRONG if i indexes a Python list: i is an SSA value
    result[i] = ...

for i in range_constexpr(4):  # CORRECT: i is a Python int
    result[i] = ...
```

What each form carries across iterations (`compiler/ast_rewriter.py`):

| Form | Lowers to | Loop-carried state | Bounds |
|---|---|---|---|
| `range_constexpr(n)` | unrolled at trace time | none needed | Python `int` |
| `range(a, b, s)` | `scf.for` on `i32` | **inferred**: every name bound before the loop and reassigned in the body becomes an `iter_arg`, so `data = next_data` is carried | Python `int` or `fx.Int32`; `fx.Int64` raises `TypeError: for-loop start must be i32, got i64` (FlyDSL 0.5.0 *(field, E15)*) |
| `range(a, b, s, init=[...])` | `scf.for` on `index` with explicit `iter_args` | only what you `yield`; rebinding a Python name in the body is not carried | Python `int` is fine (becomes an index constant), as is `fx.Int32` / `fx.Int64` |

Python-int bounds do not make FlyDSL unroll a `range(..., init=...)` loop or drop `init=`:
`range(0, 15, 1, init=[acc])` emits one `scf.for %argN = %c0 to %c15 step %c1 iter_args(...)` (`scf_range`,
`compiler/ast_rewriter.py:1074-1097` in FlyDSL 0.5.0), and a plain `range` does carry a rebound name as an
`iter_arg`. LLVM may still unroll either form afterwards: with Python-int bounds and a one-load, one-add body,
the final ISA had no `s_cbranch` left at 15, 16 and 32 trips and kept the loop at 64, 256 and 1024; a runtime
`fx.Int32` bound kept it. A larger body moves that line lower; count `s_cbranch` in the dumped ISA to know.
A name rebound in an `init=` body but not yielded, then read after the loop, fails to compile with
`operand #0 does not dominate this use`. A name that is `None` before a runtime loop, `if`/`else` or `while`
and assigned inside it raises `TypeError: Variable(s) [...] initialized as None before a dynamic ...`
*(field, E15)*: give it a typed initial value (`fx.Float32(0.0)`), or wrap a compile-time condition in
`const_expr()`.

### Runtime versus compile-time conditionals
Runtime comparisons in a Python `if` are supported — the rewriter lowers dynamic conditions to
`scf.IfOp`. Write them with DSL operators, not hand-built MLIR predicates:

```python
tid  = gpu.thread_id("x")
lane = tid % fx.Int32(64)

if lane == fx.Int32(0):                       # lowered to scf.IfOp
    fx.printf("lane zero")

val = (lane < fx.Int32(8)).select(good, zero) # runtime predicate for select
```

Only reach for `arith.cmpi(arith.CmpIPredicate.slt, …)` when you are deliberately constructing
low-level MLIR. Passing a condition straight to `scf.IfOp` requires unwrapping the DSL boolean:

```python
cond   = arith.unwrap(partition_idx >= visible_tile_count)
if_op  = scf.IfOp(cond, has_else=False)
```

`const_expr(...)` is for **compile-time** decisions only:

```python
if const_expr(trans_v):
    ...
```

**Do not write `const_expr(lane == 0)`.** Even with `known_block_size`, `gpu.thread_id("x")`, `lane`,
and `warp_id` are runtime SSA values — the compiler knows their *range*, not which lane is executing.
On an `fx` value (`lane`, `warp_id`, `gpu.lane_id()`) `const_expr` fails at trace time with
`RuntimeError: cannot evaluate dynamic 'Boolean' as Python bool`; on the raw `gpu.thread_id("x")` it fails
silently: `const_expr(gpu.thread_id("x") == 5)`, `== 0` and `!= 0` raised nothing and ran the branch on 256
of 256 threads, with or without `known_block_size`. The runtime `if` in the kernel body was correct on all
three (4, 64 and 1 of 256 threads) *(field, E16)*.

**`and` / `or` short-circuit only on a Python `bool`.** The rewriter turns `A and B` into
`A if (isinstance(A, bool) and A == False) else dsl_and_(A, B)` (`or` likewise with `True`;
`compiler/ast_rewriter.py:541-574`), so with an `int`, `None` or DSL value on the left both sides are
evaluated first. `if const_expr(S and K % S == 0):` raises `ZeroDivisionError` at trace time when `S == 0`,
although the same line is fine in plain Python. When the right side is only legal if the left is true (modulo,
division, indexing, `.shape[i]`), make the guard a `bool` (`S > 0 and K % S == 0`) or nest two `if`s.

**Only `@flyc.kernel` / `@flyc.jit` functions are rewritten.** A plain Python helper the kernel calls
runs as ordinary Python at trace time. On an `fx` value, `if <runtime value>:` inside it raises
`RuntimeError: cannot evaluate dynamic 'Boolean' as Python bool during tracing`; on a raw MLIR value
(`gpu.thread_id("x") == 0`) it raises nothing and emits the branch for every thread (256 of 256, against 1
in the kernel body). A `.select()` in a plain helper, and a runtime `if` in a helper decorated with
`@flyc.jit`, were correct (4 of 256) *(field, E16)*. Keep plain helpers branch-free (`range_constexpr`
loops, `.select()`, masked loads/stores), put a runtime `if` in the decorated body or decorate the helper,
and wrap raw indices in `fx` types (`fx.thread_idx.x`) so a misplaced `if` fails loudly. Settle this before
planning a refactor that moves code into helpers.

**An `if` body is rewritten into its own function.** A value assigned inside the branch is not seen by a
closure that was defined before the `if` and is called inside the branch: the closure reads the old
value. This holds for a runtime `if` and also for a literal `if True:`. With `if const_expr(...)`, a
closure defined inside the branch, or the value passed as an argument, the closure sees the new value. A
name first assigned inside the branch raises `NameError` at trace time. Pass values into closures as
arguments.

### `AssertionError: unexpected ast node <ast.ClassDef ...>`
Raised by `ASTRewriter.transform`. The rewriter re-reads the kernel's source from disk with
`inspect.getsource`, using the line numbers recorded when the module was imported; if the file changed
since (an edit or sync under a long-running server or benchmark process), the lookup lands on whatever
now sits there, for example a decorated class. The rewrite runs when the decorator executes, so it hits a
kernel defined inside a factory function that runs after the edit; a module-level kernel, decorated at import, is
not affected (`language/compile_errors.md`). It says nothing about the kernel — restart the process,
and keep sources frozen for the lifetime of a process that compiles lazily.
A variant `exec`'d from a string fails the same way under the file's name (`OSError: could not get source code`
under any other): in a sweep harness, write each variant to its own file and import it.

### Loop-carried state typing
Pass FlyDSL values (`fx.Int32`, `fx.Float32`, `Vector`) straight into `init=` and `yield`: the rewriter
converts them with `as_ir_value` itself. Unwrap to a raw `ir.Value` only where a low-level helper
demands one. Every slot keeps one MLIR type across `init`, the per-iteration `state`, `yield` and the
post-loop results.

Through `init=` a slot can carry any value of one MLIR type, a raw `ir.Value` included, and it stays the raw
value inside the body and after the loop. On FlyDSL 0.5.0 the inferred forms (a plain `range` loop, a runtime
`if`, `while`) carry `fx` numerics, `Vector`, raw scalar or `index` values (an `ArithValue` or a bare op
result) and any vector-typed op result, a raw `vector<4xf32>` from `arith.AddFOp` included. A raw scalar
comes back as an `fx` numeric inside the body and after the region, so a raw dialect op applied to it in
the body fails at trace time:
unwrap it with `as_ir_value` first. A buffer resource (`!llvm.ptr<8>`) raises
`TypeError: as_dsl_value cannot wrap ir.Value of type !llvm.ptr<8>` in all three inferred forms and is
carried through `init=` *(field, E7)*. The inferred forms also carry a name bound to a `list`, `tuple`,
`dict` or `SimpleNamespace` of such values, nested, as one `iter_arg` per leaf, and rebuild it after the
region; a bare Python initial value is promoted (`0` to `fx.Int32`, `0.0` to `fx.Float32`). A body that
changes a leaf's type (an `acc = 0` reassigned to an `f32`), a list's length or a dict's keys raises
`TypeError: … does not match the region entry` (`_promote`, `_flatten_like`,
`compiler/ast_rewriter.py:75-128` in FlyDSL 0.5.0). `init=` does not unpack containers: two values in one
slot raise at trace time, so pass one value per slot *(field, E7)*.

### `buffer_load` offset units
The offset is counted in units of `dtype`, not bytes. For FP8 data whose addresses you computed in
bytes, divide:

```python
k_addr_bytes = ...   # for FP8, elements == bytes
k_4xi32 = buffer_ops.buffer_load(k_rsrc, k_addr_bytes // 4, vec_width=4, dtype=T.i32)
```

Getting this wrong reads from a 4×-off address, computed in 32 bits. For FP8 buffers of 64 KiB–256 MiB
exactly a quarter of the threads read inside the buffer, at the wrong place; the rest run past its end, where
a descriptor given `num_records_bytes` returns 0 and the default `max_size=True` reads whatever is mapped
there (a pattern placed after the buffer, or zeros) or raises a GPU memory access fault (at 64 and 256 MiB
as standalone allocations) *(field, E8)*. Above 1 GiB the 4× offset passes 2^32 and wraps back into the
buffer: at 1.5 GiB half the threads read buffer data, and `num_records_bytes` does not zero the wrapped
ones *(field, E8)*. Output that is three-quarters zeros identifies this mistake only below 1 GiB; above it,
compare against a reference element by element.

### Vector stores need vector values
```python
Vec(scalar_i32).store(lds_ptr, [idx])                     # WRONG
Vec.from_elements([scalar_i32], fx.Int32).store(lds_ptr, [idx])   # CORRECT
```

---

## 6. Hang

### Loop bounds
Both `range` forms lower to a loop whose only test is a signed `iv < stop` (plain `range`: `icmp slt i32`;
`init=`: `icmp slt i64`); nothing checks the step, and the induction variable's add wraps. So `stop <= start`
runs zero times whatever the step's sign: with runtime `fx.Int32` bounds, (10, 2, 1), (4, −4, 1), (5, 5, 1)
and (10, 2, −1) ran 0 iterations and (−4, 4, 1) ran 8, in both forms *(field, E9)*. A step `<= 0` with
`start < stop` never ends and hangs the GPU: `step == 0`, and also a negative step, since `range` does not
count down (this follows from the IR; neither was run). With a plain `range`, an induction variable that
passes 2^31 − 1 wraps: (2147483631, 2147483632, 1073741825) ran 4 iterations instead of 1, and 1 with
`init=` (an `i64` induction variable) *(field, E9)*. Print the bounds on the host before launching, and assert
`step > 0` there — it costs nothing:

```python
print(f"loop: start={part_start}, stop={part_end}, step={cpb}")
```

### Divergent barrier
`gpu.barrier()` requires **every** thread in the workgroup to reach it. If a runtime `if` sends some
threads down another path, gfx950 does not deadlock — `s_barrier` is counted per wave, a wave executes it
when any of its lanes does, and waves that have ended are not waited for — but when whole waves skip a
barrier or run an extra one, the waves pair up the wrong barriers and can read stale LDS *(field, E2)*. Across
2, 4, 8 and 16 waves per workgroup and 64 and 1024 workgroups no launch hung; a barrier taken by 1, 32 or 63
of 64 lanes of each wave sits behind `s_cbranch_execz` in the ISA and read nothing stale *(field, E10)*, and
one that only lane 0 of each wave reaches acted as a full barrier *(field, E2)*. Hoist the barrier out of the
conditional, or keep it in wave-uniform arms as below.

A few clean launches do not clear a mismatch. One extra barrier in wave 0 was stale on every launch at 2 and
4 waves but on 23–41 of 100 at 16 waves *(field, E2)*, and waves that skip the only barrier left only part of
their reads stale (384–88,220 words per launch) *(field, E10)*: compare the whole output. A mismatch after the
last LDS exchange read nothing stale *(field, E10)*; the harm is a later LDS read that depends on a mispaired
barrier, and a loop in which each wave runs a different number of barriers (wave w runs w + 1) was stale on
every launch *(field, E2)*.

Branches that every lane of a wave takes the same way (wave roles) may hold barriers only if each wave
executes the same number of `s_barrier`; a mismatch can give stale LDS instead of a hang. Count them per arm
in the ISA: two adjacent barriers in one arm compile to one (`language/limits.md`, Unclassified), and a
wave-uniform `if`/`else` whose two arms both end in `gpu.barrier()` compiles to one `s_barrier` after the
join *(field, E10)*, so count on the final ISA, not on the source.

### Recovery
```bash
rocm-smi                # 100% busy with no progress confirms the hang
sudo amd-smi reset -G -g <gpu_index>   # or reboot; without -g it resets every GPU
```

---

## The workflow, in order
1. Clear the compile cache (`FLYDSL_RUNTIME_CACHE_DIR`). (Everything below is meaningless without this.)
2. All-1s input. Passes? The layout is probably fine and it is a data-dependent bug.
3. Single partition (one-shot). Passes? The bug is in partitioning or the reduce.
4. Host-side prints: shapes, strides, NaN counts.
5. Walk the intermediate buffers in order (`exp_sums` → `max_logits` → `temp_out`) and find the first
   one that is wrong.
6. Still suspecting layout? Trace one thread's addresses by hand — `tid=0` gives `lane16id=0`,
   `rowid=0`, `warp_id=0`, which is tractable on paper.
7. MFMA suspected? Check operand order: `mfma(LHS, RHS, acc)` maps LHS→M and RHS→N. For QK, K is the
   LHS and Q is the RHS.

## Checklist
- [ ] Cleared the compile cache (`FLYDSL_RUNTIME_CACHE_DIR`) after the last code change
- [ ] Edits outside the cache key (helper classes, other-directory helpers, closure dicts) re-run uncached
- [ ] Shape-dependent bounds and addresses come from traced arguments, not host integers
- [ ] `range_constexpr()` wherever the induction variable indexes a Python structure
- [ ] No `const_expr` on a runtime GPU value (`lane`, `warp_id`, `thread_id`)
- [ ] `buffer_load` offset units match `dtype` (bytes ÷ 4 for `i32`)
- [ ] Vector stores pass `Vector` values, not scalars
- [ ] Loop-carried state uses FlyDSL types, unwrapped only at hard boundaries
- [ ] Partial outputs written to the index the reduce kernel reads (`part_z` slot or absolute partition index)
- [ ] `exp_sums` / `max_logits` strides match the real tensor layout
- [ ] Softmax guards `-inf - (-inf)`
- [ ] Division guarded with `select(sum > 0, sum, 1.0)`
- [ ] K/V addressing matches the tensor rank (4-D vs 5-D `trans_v`)
- [ ] MFMA operand order verified — all-1s will not catch this one

## Evidence
- E1 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, value stored by a probe kernel read back, each scenario in new processes with a new cache directory, run again on a second GPU] probe kernel y = x + V, V changed 1 → 2 after the first compile; FlyDSL's own launch path stored 2 in every scenario: a closure `dict`, a closure scalar or an environment variable read by the kernel's code changed in a second process sharing the cache (with or without `FLYDSL_RUNTIME_ENABLE_CACHE=0` or `FLYDSL_EXTRA_SOURCE_DIRS` on the helper directory), the environment variable changed on the same jit object with `FLYDSL_RUNTIME_ENABLE_CACHE=0`, a `dict` mutated or a scalar rebound on the same jit object, a second factory call, an edited helper in another directory read as a module global, through a module attribute or as a method of a class made in the kernel, each in a second process; behind a launch cache keeping one compiled launch per jit object: 1 for the `dict`, the scalar and the environment variable changed on the same jit object (`FLYDSL_RUNTIME_ENABLE_CACHE=0` included), 2 after a second factory call or in a second process; a raw `torch.Tensor` at 2048 / 8192 / 65536 rows: 1 disk cache entry on both paths; variants V=1 and V=2: different instructions, both `.vgpr_count` 2 and `.sgpr_count` 14 in the final ISA; one FlyDSL GEMM binary timed under two labels in paired CUDA-graph replays with the cache flushed: ratio 1.001, tie (probe kernel; GEMM N=1024, K=7168, M=1) check: checks/flydsl__debug-flydsl-kernel__01_what_the_cache_key_sees/check_1.py
- E2 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 100 launches per arm with a 60 s timeout, LDS read back, run again on a second GPU] `gpu.barrier()` under a runtime `if`, 9 arms at 2, 4 and 16 waves per workgroup: every launch completed; 32 of 64 lanes of each wave, or lane 0 only, skipping the barrier or running an extra one, and wave-uniform arms with one barrier each: 0 stale reads; whole waves skipping the only barrier, or wave w running w + 1 barriers in a loop: stale LDS on 100 of 100 launches; wave 0 running one extra barrier: 100 of 100 at 2 and 4 waves, 23–41 of 100 at 16 waves; no barrier (control): 100 of 100 (1024 workgroups) check: checks/flydsl__debug-flydsl-kernel__02_start_from_the_symptom/check_1.py
- E3 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, output prefilled with -1 and read back, run again on a second GPU] four shapes in one process, bound or stride from a closure `dict`; behind a launch cache keeping one compiled launch per jit object: `num_records_bytes` smallest first 1 of 4 shapes fully written, each later shape unwritten from byte 65536 with no wrong value; largest first 4 of 4; order 256 KiB, 4 MiB, 64 KiB, 1 MiB 2 of 4; the stride in each of three orders 1 of 4 correct, the others partly unwritten and wrong in places; each shape alone 4 of 4; FlyDSL's own launch path, and bound and stride from traced `fx.Int32` on both paths: 4 of 4 in every order (2-D int32 store kernel, 64×256 to 512×2048, 64 KiB–4 MiB) check: checks/flydsl__debug-flydsl-kernel__15_a_bound_or_address_baked_from_a_host_int/check_1.py
- E4 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, final ISA counted, the width that ran read from the output, run again on a second GPU] vector width 4 and 8 compile to 2 and 4 `buffer_load_dwordx4`; width from a closure `dict` compiled at 4, then 8: width 4 ran after a mutation on the same jit object behind a launch cache keeping one compiled launch per jit object, width 8 after a second factory call, in a second process sharing the cache, and in every case on FlyDSL's own path; width from a closure `int` or an `fx.Constexpr` argument: width 8 on both paths (element-wise int32 add) check: checks/flydsl__debug-flydsl-kernel__15_a_bound_or_address_baked_from_a_host_int/check_1.py
- E5 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 seeds × 3 runs, max abs error against an fp32 reference over dequantized K/V and against an FP8-path emulation with the online softmax per 256-token tile, run again on a second GPU] U(−1,1) inputs, group 8, page 64, contexts 256/1027/4096: 0.0030–0.0039, 0% of elements failing `atol=rtol=5e-3`, Q alone 0.0011–0.0013, P alone 0.0030–0.0037, kernel against the emulation 0.0014–0.0017; group 16, page 16, contexts 64/300/8192: 0.0070–0.0073, 0.3–0.4% failing; Q×2 / ×4 / ×8: 0.0053 / 0.0115 / 0.048, 0.03% / 3.0% / 46% failing; Q×4: Q alone 0.011, P alone 0.007; Q×8: Q alone 0.045, P alone 0.011, against the emulation 0.0066–0.0078; N(0,3²) Q: 0.13, 67% failing, against the emulation 0.016–0.063 (aiter's FlyDSL FP8-KV paged-attention decode, head dim 128, per-tensor K/V scales) check: checks/flydsl__debug-flydsl-kernel__17_4_slightly_off/check_1.py
- E6 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=5 seeds × 3 runs, relative L2 between outputs, run again on a second GPU] attention in float64 with Q quantized to e4m3 per row against per tensor: U(−1,1) Q 0.73–0.87%, N(0,1) 1.9–2.2%, N(0,4²) median 5.4% (context 256) and 7.5% (context 4096), 6.7% at batch 64; N(0,1) with one head in 8 scaled ×16: 8.3% (4.5–16%); elements failing `atol=rtol=5e-3`: 0, except 25–50% with N(0,4²) and 5.4% with the outlier head; aiter's FlyDSL FP8 pa_decode (per-row Q) against a per-tensor emulation 2.5% (U), 4.0% (N(0,1)), 5.2% (N(0,4²)), 3.3% (outlier head), against a per-row emulation 0.2–1.2% (batch 4 and 64, 8 query heads, head dim 128, contexts 256–4096) check: checks/flydsl__debug-flydsl-kernel__17_4_slightly_off/check_2.py
- E7 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, outputs and trace errors read back, run again on a second GPU] carried values × 4 forms (`init=`, plain `range`, runtime `if`, `while`): an `!llvm.ptr<8>` buffer resource carried through `init=`, `TypeError: as_dsl_value cannot wrap ir.Value of type !llvm.ptr<8>` in the three inferred forms; a raw `vector<4xf32>` from `arith.AddFOp`, raw `ArithValue` i32/f32 and raw `index` results carried correctly in every form tested, raw scalars an `fx` numeric after an inferred region; a raw arith op on a carried value in a plain `range` body raised; a nested dict / tuple / SimpleNamespace / list carried; bare `0` and `0.0` promoted to `fx.Int32` and `fx.Float32`; a leaf type, a list length or dict keys changed in the body: `does not match the region entry`; two values in one `init=` slot raised (single-workgroup probe kernels) check: checks/flydsl__debug-flydsl-kernel__22_loop_carried_state_typing/check_1.py
- E8 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 runs × 2 launches, exit status and read-back, run again on a second GPU] byte offsets passed to `buffer_load(..., vec_width=4, dtype=T.i32)` over FP8 buffers: 64 KiB, 4 MiB, 64 MiB, 256 MiB: 0.25 of the threads read inside the buffer; `num_records_bytes`: every past-the-end read 0; `max_size=True` with the buffer as its own allocation: memory access fault at 64 and 256 MiB, 0 read at 64 KiB and 4 MiB; with a pattern placed after the buffer, every past-the-end thread read it (64 KiB, 64 MiB, 1.5 GiB); 1.5 GiB: 0.5 of the threads read inside the buffer, 0.25 of them through the 4× offset wrapping at 2^32, with `num_records_bytes` too; dword offsets (control): every thread read its own 16 bytes check: checks/flydsl__debug-flydsl-kernel__23_buffer_load_offset_units/check_1.py
- E9 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3 × 5 launches per bounds and form, iteration count read back and the LLVM IR read, run again on a second GPU] runtime `fx.Int32` bounds, plain `range` and `init=`: (10, 2, 1), (4, −4, 1), (5, 5, 1), (10, 2, −1) 0 iterations; (−4, 4, 1) 8; (−2^31, −2^31 + 8, 1) 8; (0, 10, 3) 4; (−7, 7, 5) 3; (0, 3, 100) 1; (2147483631, 2147483632, 1073741825) 4 plain, 1 with `init=`; the only compare `icmp slt i32` (plain) and `icmp slt i64` (`init=`), no step guard, the induction add without `nsw`; `step == 0` and a negative step with `start < stop` not run (64 threads) check: checks/flydsl__debug-flydsl-kernel__26_loop_bounds/check_1.py
- E10 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, 20 launches per arm, LDS read back, final ISA read, 240 s timeout per arm, run again on a second GPU] global load → own LDS slot → barrier arm → read the next wave's slot, 2 / 4 / 8 / 16 waves per workgroup, 64 and 1024 workgroups: no launch hung; a barrier under `if lane < split` with 1, 32 or 63 of 64 lanes taking it, behind `s_cbranch_execz`: 0 stale words; wave 0 running an extra barrier before the LDS store: stale on every launch, median 58,370–63,100 words (2,368 at 64 workgroups); waves skipping the only barrier: stale on every launch, median 384–88,220 words; a mismatch after the last LDS exchange: 0 stale; a wave-uniform `if`/`else` with both arms ending in `gpu.barrier()`: 1 `s_barrier` in the final ISA, the arms kept apart: 2, 0 stale either way (probe kernel, 1024 workgroups × 128–1024 threads) check: checks/flydsl__debug-flydsl-kernel__27_divergent_barrier/check_1.py
- E11 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, NaN counts read on the host after a synchronize, intermediates prefilled with a sentinel, run again on a second GPU] one fault injected per run, `max_partitions=64`, NaN counts in max_logits / exp_sums / temporary_output / output: none 0/0/0/0 (max abs error 1.1e-4 against fp32); NaN in Q 0/16/2048/128; NaN in K 0/8/1024/1024; +inf in K 0/4/512/512; NaN in V 0/0/8/8; NaN in K past the context end 0/0/0/0; `max_partitions=1`: 0 elements of temporary_output written, output 1024 (aiter's FlyDSL split-KV paged-attention decode, bf16, batch 4, 16 query / 2 KV heads, head dim 128, page 16, contexts 4096/3000/2048/1024); a FlyDSL GEMM (N=1024, K=7168, M=64) with a host synchronize + print in its launch function: CUDA-graph capture failed in 3 of 3 runs check: checks/flydsl__debug-flydsl-kernel__06_locate_it_from_the_host/check_1.py
- E12 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, output compared with the unmodified kernel's, run again on a second GPU] partials stored at the absolute partition index instead of the slot counted from the first live partition, batch 1 / 16 / 64, up to 2048 blocks of 16 tokens per sequence: windows 0 and 32768: SNR 49.3–49.5 dB, as the slot kernel; windows 32, 1024, 8192: `torch.empty` scratch 10–74% of outputs non-finite, zero-filled scratch 58–100% of rows exactly zero, SNR 0–2.1 dB (Triton split-KV paged-attention decode with a separate merge kernel) check: checks/flydsl__debug-flydsl-kernel__09_partition_slot_versus_partition_index/check_1.py
- E13 [2026-11, gfx950 (MI355X), Triton 3.8.0, N=3, SNR of the output against the unmodified kernel's, 200 dB = bit-exact, run again on a second GPU] injected bugs; random inputs: correct kernel 49.3–49.6 dB, V token rows reversed in the 32-token tile −0.4 to −1.0 dB, V rows of the two KV heads swapped −2.4 to −2.9 dB, K token rows reversed −0.4 to −1.0 dB; all-1s inputs, contexts a multiple of 32: 200 dB for these three and for a skipped second tile per segment, an online softmax that never rescales and each token reading the next block-table entry; −85 dB for a merge that does not divide by the softmax sum; contexts not a multiple of 32: V reversal 29.1 dB (batch 1) and 54.2 dB (batch 8), the other two 200 dB (Triton paged-attention decode, 16 query / 2 KV heads, head dim 64, block 16, batch 1 with up to 64 blocks and batch 8 with up to 2048) check: checks/flydsl__debug-flydsl-kernel__13_the_all_1s_isolation_test/check_1.py
- E14 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, Triton 3.8.0, N=3, element-wise comparison of two correct outputs and of an output with a planted defect, run again on a second GPU] bf16 GEMM with fp32 accumulation, FlyDSL against Triton, (N, K, M): (28672, 512, 256) and (1536, 1536, 64) bitwise equal, 0 elements failing `atol=rtol=5e-3`; (6144, 2048, 8) 2, (6144, 2048, 64) 11, (1536, 7168, 1024) 84, (6144, 16384, 64) 498 failing, passing from rtol 5.9e-3 to 7.7e-3; two 16-column blocks swapped in one 16-row block, or one 16×16 tile missing its last 32 K values: the densest 16×16 tile of the mismatch mask the planted one at all 6 shapes check: checks/flydsl__debug-flydsl-kernel__16_differential_against_another_backend/check_1.py
- E15 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, pre-lowering MLIR and final ISA counted, outputs and errors read back, run again on a second GPU] `range_constexpr(4)`: 0 `scf.for`, indexes a Python list; `range(4)` indexing a Python list: `TypeError: list indices must be integers or slices, not ArithValue`; `range(0, 15, 1)` and `range(0, 15, 1, init=[acc])`: one `scf.for` each, `i32` and `index` induction variable, rebound name an `iter_arg`, 105 as expected; `fx.Int64` bounds: `TypeError: for-loop start must be i32, got i64` plain, 105 with `init=`; a name rebound in an `init=` body, not yielded, read after the loop: `operand #0 does not dominate this use`; `None` before a runtime `for`, `if`/`else` or `while`: `TypeError`; one-load, one-add body with Python-int bounds: 0 `s_cbranch` in the final ISA at 15, 16 and 32 trips, 1 at 64, 256 and 1024, in both forms; runtime `fx.Int32` bound: 6 check: checks/flydsl__debug-flydsl-kernel__19_the_three_loop_forms/check_1.py
- E16 [2026-11, gfx950 (MI355X), FlyDSL 0.5.0, N=3, trace errors and the threads that took the branch read back, run again on a second GPU] 1 workgroup × 256 threads: `const_expr` on `lane == 0`, `lane == fx.Int32(0)`, `warp_id == 0`, `gpu.lane_id() == 0`: `RuntimeError: cannot evaluate dynamic 'Boolean' as Python bool during tracing`; on `gpu.thread_id("x") == 0`, `!= 0`, `== 5`: no error, branch on 256 of 256 threads, with and without `known_block_size`; a runtime `if` in the kernel body on the lane, the warp and the raw thread id: 4, 64 and 1 of 256; in a plain helper, `if lane == fx.Int32(0)`: the RuntimeError, `if gpu.thread_id("x") == 0`: 256 of 256, `.select()`: 4 of 256; a runtime `if` in a `@flyc.jit` helper: 4 of 256 check: checks/flydsl__debug-flydsl-kernel__20_runtime_versus_compile_time_conditionals/check_1.py
