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
basis: "measured N=3 on FlyDSL 0.5.0 and Triton 3.8.0, each check run again on a second GPU; the cache-key list and the conditionals are read from FlyDSL source"
---

# Debugging a FlyDSL kernel

## Before anything else: clear the cache
A stale cache makes a correct fix look broken. **Clear it before you believe any result:**

```bash
rm -rf "${FLYDSL_RUNTIME_CACHE_DIR:-$HOME/.flydsl/cache}"
```

If the launch wrapper is memoized, clear that too (`compile_my_kernel.cache_clear()`).

### What the cache key sees
On FlyDSL 0.5.0 every call of a `@flyc.jit` function traces again and the key is the traced IR (with the pipeline,
the target, the toolchain and eight `FLYDSL_*` environment variables, `jit_function.py`): any edit that changes what
the kernel computes gets a new binary, wherever the edited code lives, and on its own launch path no change tested
kept a stale binary *(field, E1)*. A raw `torch.Tensor`'s shape is not in the IR (one cache entry at 2048, 8192 and
65536 rows) *(field, E1)*. Check `flydsl.__version__`: v0.3.2 builds the key from the sources the launcher reaches,
its closure scalars, module globals, a raw tensor's dtype, rank and unit-stride axis (not its shape) and five
`FLYDSL_COMPILE_*`/debug variables (`python/flydsl/compiler/jit_function.py`); `flyc.from_dlpack(t)` makes a tensor's
shape static.

**The stale binary comes from a launch cache in front of FlyDSL** that keeps one compiled launch per jit object: a
closure `dict`, closure scalar or environment variable changed after the first call keeps the first binary, even with
`FLYDSL_RUNTIME_ENABLE_CACHE=0`; a new factory call or process picks it up *(field, E1)*: rebuild the launcher
or restart after any change the trace reads.

Two more cases:
- A module global read through `const_expr` in the kernel's file or directory raises `RuntimeError: global '…' changed
  since first compile` when changed; one in a helper module **from another directory** is not in the key, so the same
  jit object silently keeps the old branch.
- A module-level dict first filled during tracing (a cache of asm strings) makes the next call raise `RuntimeError:
  global '<dict>' … changed since first compile`: fill it before the first call, or keep it inside the builder.

Three checks that settle "did my change run?":
- **Break it on purpose.** Make the kernel compute something wrong (scale by 2) without clearing the
  cache. If the old correct result comes back, every earlier measurement of that edit was stale.
- **Identical numbers are a signal.** Identical timings or register counts across variants may be one cached binary;
  real variants can share them too (two probe variants with different instructions both read 2 VGPR and 14 SGPR
  *(field, E1)*), so confirm with the next check.
- **Read what was compiled.** In a fresh process, `FLYDSL_DUMP_IR=1` skips the disk cache and writes every pass and
  `NN_final_isa.s` under `$FLYDSL_DUMP_DIR/<kernel>/` (default `~/.flydsl/debug`). How to read the dump:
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
| GPU hangs | loop bounds (`step == 0`); a divergent barrier can give stale LDS on gfx950, not a hang *(field, E2)* | [§6](#6-hang) |

Classify **§3 versus §4** first: a large mismatch is structural (wrong data), a small one numeric (right data, wrong
precision); a scale applied twice or a tail-tile addressing bug can blur the line.

---

## 1. All NaN

### `-inf` minus `-inf`
When every token in a partition is masked out, `qk_max` stays at `-inf` and `exp(-inf - (-inf))` is NaN:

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
Fill the intermediates with a sentinel before the call, then print NaN counts per buffer in chain order (`exp_sums` /
`max_logits`, then `temporary_output`, then the output); the first buffer this launch wrote with a NaN is where to look
(on aiter's FlyDSL split-KV decode, `max_partitions=1` leaves the intermediates unwritten). A clean `max_logits` does
not clear the QK path: the max drops a NaN operand, so there a NaN in Q or K showed in `exp_sums` and
`temporary_output` with `max_logits` clean, a NaN in V in `temporary_output` alone *(field, E11)*; another kernel may
carry a NaN differently, so inject one into K and one into V once. Remove the probes afterwards: a host `torch.cuda.synchronize()`
+ `print` left in a launch function made CUDA-graph capture fail *(field, E11)*.

---

## 2. All zeros

Zeros can mean *the write went somewhere else*: rule that out before you debug the compute.

### Wrong stride
A wrong output stride (such as `stride_out_seq`) sends every store with a non-zero index along that axis to the
wrong address, while index 0 lands right: print `output.stride()` and the intermediates' strides.

### Partition slot versus partition index
If the reduce kernel reads partials from slots `0 .. n-1` (**`part_z`**, counted from the first live partition), write
each partition to its slot, not its absolute index. Only a sliding window shorter than the context catches the
mistake: 58–100% of rows exactly zero with zero-filled scratch, 10–74% non-finite with `torch.empty` scratch
*(field, E12)* (so also §1).

### The intermediate was never written
If the main kernel never writes `exp_sums` / `max_logits`, the reduce kernel reduces uninitialized memory. A sentinel
tells "wrote zeros" from "wrote nothing":

```python
exp_sums.fill_(-999.0)
# ... launch ...
torch.cuda.synchronize()
print(f"exp_sums[0,0,0,:4] = {exp_sums[0,0,0,:4]}")   # must NOT still be -999
```

---

## 3. Mostly wrong

### Missing partitions
If `grid_z < total_partitions` and the kernel handles one partition per CTA with no loop, the last partitions are
silently skipped:

```python
assert grid_z == math.ceil(context_len / KV_COMPUTE_BLOCK) or kernel_has_multi_partition_loop
```

### The all-1s isolation test
Fill every input with `1.0`: the PV output is then exactly `1.0`.

```python
query.fill_(1.0); key_cache.fill_(1.0); value_cache.fill_(1.0)
```

**Know its blind spot.** Any convex combination of *some* V rows gives exactly 1.0: all-1s output was bit-exact for
V/P and Q/K misalignment, a skipped tile, a softmax that never rescales and a wrong block-table entry, while random
inputs put the misalignments at −0.4 to −2.9 dB *(field, E13)*.
All-1s clears normalization (a merge that does not divide by the softmax sum gave −85 dB); clear layout, addressing and
dropped partitions with random Q/K/V whose V rows differ by token and by head.

### Single-partition isolation
Force `max_context_partition_num=1` to bypass the reduce kernel (workflow step 3).

### A bound or address baked from a host integer
A shape-derived Python `int` folded into the IR (a `num_records_bytes`, a stride) through a channel the launch cache
does not see (a closure `dict`, an object's attribute; [What the cache key sees](#what-the-cache-key-sees)) is reused
by later shapes:
part of the output is wrong or unwritten, only for shapes run after the first in the same process, and each shape alone
is correct *(field, E3)*. FlyDSL 0.5.0's own launch path was correct in every order *(field, E3)*, so test through the
path that will run the kernel. **The decisive experiment is to run the same shapes in reverse order:** failures that
follow the shape are shape-specific; failures that follow the position are a stale bound or stride.

Fix: derive shape-dependent quantities from traced arguments (`fx.Int32` sizes, the layout) *(field, E3)*; pass
code-changing constants (unroll, vector width) as `fx.Constexpr` arguments or closure scalars, not a `dict`: a vector width from a mutated closure
`dict` ran the old binary behind the per-jit-object cache *(field, E4)*.

### Differential against another backend
```python
torch.testing.assert_close(flydsl_output, gluon_output, atol=5e-3, rtol=5e-3)
```
Read the mismatch mask, not the pass or fail: count mismatches per 16×16 tile. Two correct bf16 GEMMs failed `atol=rtol=5e-3` on up to 0.13% of
scattered elements at K ≥ 2048, while a planted bug was the densest tile at all 6 shapes *(field, E14)*: a scattered
mask of that size at K ≥ 2048 is rounding, a dense block is a bug.

---

## 4. Slightly off

Before treating a small mismatch as a bug, check whether it is the expected error budget.

| Source | Expected magnitude | Verdict |
|---|---|---|
| FP8 data path (Q and P in FP8) vs an fp32 reference | grows with the softmax's sharpness: max abs error 0.0030–0.0039 with U(−1,1) inputs at group 8, 0.13 with N(0,3²) Q (67% failing `atol=rtol=5e-3`) *(field, E5)* | **not a bug** if the kernel sits much closer to an emulation of the same FP8 path (0.0014–0.0017 at U(−1,1) *(field, E5)*) |
| Reference quantizes Q per row, kernel per tensor (or the reverse) | relative L2 0.73–0.87% for U(−1,1) Q, up to 7.5% for N(0,4²), 8.3% with one outlier query head *(field, E6)* | emulate both modes and see which one the kernel sits on (aiter's FlyDSL FP8 pa_decode: 0.2–1.2% from per-row, 2.5–5.2% from per-tensor *(field, E6)*), then align kernel and reference |
| `_scale` composition | arbitrary | verify `_scale = softmax_scale * q_scale * k_scale` |

A real bug in this class: **`v_scale` applied twice**; near 1 it looks like quantization noise.

---

## 5. Won't compile

### The three loop forms
Only `range_constexpr` unrolls at trace time: its induction variable is a Python `int` and can index a Python list.
Both `range` forms emit an `scf.for` with an SSA induction variable, and indexing a Python list with it raises
`TypeError: list indices must be integers or slices, not ArithValue` *(field, E15)*:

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
| `range(a, b, s)` | `scf.for` on `i32` | **inferred**: every name bound before the loop and reassigned in the body becomes an `iter_arg` | Python `int` or `fx.Int32`; `fx.Int64` raises `TypeError: for-loop start must be i32, got i64` *(field, E15)* |
| `range(a, b, s, init=[...])` | `scf.for` on `index` with explicit `iter_args` | only what you `yield`; rebinding a Python name in the body is not carried | Python `int`, `fx.Int32` or `fx.Int64` |

Python-int bounds do not unroll a `range` loop at trace time; LLVM may unroll it afterwards (a one-load, one-add body had no
`s_cbranch` left at 15, 16 and 32 trips, kept the loop at 64, 256 and 1024; a larger body moves that line lower *(field, E15)*): count `s_cbranch` in the dumped ISA. A name
rebound in an `init=` body but not yielded, then read after the loop, fails with `operand #0 does not dominate this
use`. A name that is `None` before a runtime loop, `if`/`else` or `while` and assigned inside it raises
`TypeError: Variable(s) [...] initialized as None before a dynamic ...` *(field, E15)*: give it a typed initial value
(`fx.Float32(0.0)`), or wrap a compile-time condition in `const_expr()`.

### Runtime versus compile-time conditionals
Runtime comparisons in a Python `if` are lowered to `scf.IfOp`; write them with DSL operators
(`if lane == fx.Int32(0):`, `(lane < fx.Int32(8)).select(good, zero)`), not hand-built MLIR predicates. A condition
passed straight to `scf.IfOp` needs `arith.unwrap(...)`.

`const_expr(...)` is for **compile-time** decisions only (`if const_expr(trans_v):`).

**Do not write `const_expr(lane == 0)`.** Thread ids are runtime values even with `known_block_size`. On an `fx` value
`const_expr` fails at trace time (`RuntimeError: cannot evaluate dynamic 'Boolean' as Python bool`); on the raw
`gpu.thread_id("x")` it fails silently and runs the branch on every thread *(field, E16)*.

**`and` / `or` short-circuit only on a Python `bool`** (`compiler/ast_rewriter.py:541-574`): with an `int`, `None` or
DSL value on the left both sides are evaluated, so `if const_expr(S and K % S == 0):` raises `ZeroDivisionError` when
`S == 0`. Make the guard a `bool` (`S > 0 and K % S == 0`) or nest two `if`s.

**Only `@flyc.kernel` / `@flyc.jit` functions are rewritten.** In a plain helper an `if <runtime value>:` raises on an
`fx` value and silently runs for every thread on a raw MLIR value *(field, E16)*: keep plain helpers branch-free
(`.select()`, masked loads/stores) or decorate them, and use `fx` indices (`fx.thread_idx.x`).

**An `if` body is rewritten into its own function** (a runtime `if`, and also `if True:`; not `if const_expr(...)`): a
closure defined before it reads the old value of a name assigned in the branch. Pass values into closures as arguments.

### `AssertionError: unexpected ast node <ast.ClassDef ...>`
The source file changed under a running process (the rewriter re-reads it with `inspect.getsource` at the old line
numbers): restart the process and keep sources frozen while it compiles lazily (`language/compile_errors.md`). A variant `exec`'d from a string fails the same way (`OSError: could not get source
code`): write each variant to its own file and import it.

### Loop-carried state typing
Pass FlyDSL values straight into `init=` and `yield`; every slot keeps one MLIR type. The inferred forms (plain `range`, runtime `if`, `while`) carry
`fx` numerics, `Vector`, raw scalars and vector op results, and containers (`list`, `tuple`, `dict`,
`SimpleNamespace`) as one `iter_arg` per leaf; a raw scalar comes back as an `fx` numeric, so unwrap it with
`as_ir_value` before a raw dialect op *(field, E7)*. A buffer resource (`!llvm.ptr<8>`) raises `TypeError: as_dsl_value
cannot wrap ir.Value of type !llvm.ptr<8>` in the inferred forms: carry it through `init=`, one value per slot
*(field, E7)*. A body that changes a leaf's type, a list's length or a dict's keys raises `TypeError: … does not match
the region entry`.

### `buffer_load` offset units
The offset is counted in units of `dtype`, not bytes. For FP8 data whose addresses you computed in bytes, divide:

```python
k_addr_bytes = ...   # for FP8, elements == bytes
k_4xi32 = buffer_ops.buffer_load(k_rsrc, k_addr_bytes // 4, vec_width=4, dtype=T.i32)
```

Getting this wrong reads a 4×-off address: for FP8 buffers of 64 KiB–256 MiB a quarter of the threads read inside the buffer, the rest past its end (0,
whatever is mapped, or a memory access fault); above 1 GiB the offset wraps at 2^32 back into the buffer
*(field, E8)*, so three-quarters zeros identifies it only below 1 GiB.

### Vector stores need vector values
```python
Vec(scalar_i32).store(lds_ptr, [idx])                     # WRONG
Vec.from_elements([scalar_i32], fx.Int32).store(lds_ptr, [idx])   # CORRECT
```

---

## 6. Hang

### Loop bounds
Both `range` forms test only a signed `iv < stop`: `stop <= start` runs zero times whatever the step's sign, and with a
plain `range` (`i32`) an induction variable past 2^31 − 1 wraps *(field, E9)*. A step `<= 0` with `start < stop` never
ends and hangs the GPU (from the IR; not run). Assert `step > 0` on the host before launching.

### Divergent barrier
On gfx950 a divergent `gpu.barrier()` does not deadlock (`s_barrier` counts per wave, and a wave executes it when any
lane does), but when whole waves skip a barrier or run an extra one, the waves pair up the wrong barriers and read
stale LDS *(field, E2)*. A
barrier taken by only some lanes of each wave read nothing stale *(field, E10)*. Hoist the barrier out of the
conditional, or keep it in wave-uniform arms that each execute the same number of `s_barrier`.

A few clean launches do not clear a mismatch (one extra barrier was stale on only 23–41 of 100 launches at 16 waves
*(field, E2)*): compare the whole output. Count
barriers per arm on the final ISA, not the source: adjacent barriers merge, and a wave-uniform `if`/`else` whose arms
both end in `gpu.barrier()` compiles to one `s_barrier` after the join *(field, E10)* (`language/limits.md`).

### Recovery
```bash
rocm-smi                # 100% busy with no progress confirms the hang
sudo amd-smi reset -G -g <gpu_index>   # or reboot; without -g it resets every GPU
```

---

## The workflow, in order
1. Clear the compile cache (`FLYDSL_RUNTIME_CACHE_DIR`).
2. All-1s input. Passes? Normalization is fine; the bug may still be layout or addressing (§3).
3. Single partition (one-shot). Passes? The bug is in partitioning or the reduce.
4. Host-side prints: shapes, strides, NaN counts per intermediate in chain order (§1).
5. Still suspecting layout? Trace `tid=0`'s addresses by hand.
6. MFMA suspected? `mfma(LHS, RHS, acc)` maps LHS→M and RHS→N; for QK, K is the LHS and Q the RHS (all-1s will not
   catch this). Check K/V addressing against the tensor rank (4-D vs 5-D `trans_v`).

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
