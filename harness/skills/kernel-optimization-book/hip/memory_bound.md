# Memory-Bound HIP Kernels: What Moved add + RMSNorm

The case: residual add + RMSNorm, bf16, hidden 6144, one workgroup of 256 threads per row, against
AITER's `rmsnorm2d_fwd_with_add` on MI355X. Ratios are AITER time over kernel time, ablated as in §5.

## 1. Try the output stores' cache policy on full-line stores

Both outputs (`residual_out`, `normalized`) are written once and not read again. AITER stores `normalized` with no
cache bits and `residual_out` with `sc0 nt`; storing both with `sc0 sc1` (system scope; `aux = 17` in
`__builtin_amdgcn_raw_buffer_store_b128(v, rsrc, voffset, soffset, aux)`) carried nearly all of the gain: 1.035 –
1.085 at 16 – 16384 tokens, against 0.992 – 1.017 with AITER's store bits, all else equal (1.7 of 4.6 points left at
1024 tokens).

System scope bypasses L2 (CDNA4 Table 50; `../hardware/gfx950/memory_and_sync.md`); why that is faster here is
inferred, not measured. Load cache bits were not ablated.

Check it per kernel: with caches flushed, `sc0 sc1` on full-line 16-byte stores cut 2 – 10 % for add + RMSNorm at
hidden 2048 and 8192 and a bf16 add up to 32 MiB a tensor, but cost 43 – 71 % more on an MXFP8 quantization whose stores cover half lines
and single bytes; without the flush (16384 tokens) it took 10 – 11 % longer than AITER's bits *(field, E1)*.

## 2. Ablate schedule changes before crediting them

Reverted one at a time, interleaving the `x` / `residual` loads, hiding the weight preparation under the LDS read
and the store-hazard handling (§6) are each within ±1.1 % at every token count; loading the weight first gains
2.7 % at 1024 tokens only and loses at 16384. None of them is where the speedup came from.

## 3. Match AITER bit for bit from its built ISA

AITER compiles with `-ffast-math`, so its source order is not its arithmetic: reproduce its built ISA (§4) in the
source (this kernel is built with `-O3` only):

- squares rounded one by one and summed in element order (`#pragma clang fp contract(off)`);
- the same in-wave DPP tree and cross-wave order (`(W0 + W1) + (W2 + W3)`);
- `1/H` as `v_rcp_iflag_f32` through inline asm, which the compiler would otherwise fold to the correctly rounded
  constant;
- epsilon added in double, then rounded to fp32;
- `normalized = (s * r) * (w + 0.0f)` in that order (`+ 0.0f` turns a −0 weight into +0);
- AITER's fp32 denormal mode (flush, `s_setreg` of `MODE.FP_DENORM`) set at entry.

Check on enough rows: the source-order kernel matched AITER up to 32 rows and differed (1 ulp) from 64 on. The exact
kernel matched byte for byte at 14 row counts up to 16384, on edge inputs (±0, denormals, fp32 overflow) and under graph replay;
NaN payloads are not guaranteed. The extra arithmetic was free (the shorter source arithmetic within ±0.7 % of it, 3 % slower at 512 rows).

## 4. Disassemble a built library

```bash
cp lib.so /tmp/lib.so   # llvm-objcopy with no output file rewrites its input in place
llvm-objcopy --dump-section=.hip_fatbin=/tmp/fatbin /tmp/lib.so /tmp/lib_out.so
clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx950 \
  --input=/tmp/fatbin --output=/tmp/co
llvm-objdump -d --mcpu=gfx950 /tmp/co                  # code
llvm-objdump -D --mcpu=gfx950 -j .rodata /tmp/co       # kernel descriptors (denorm mode, ...)
```

AITER's JIT modules are in `$AITER_JIT_DIR` if set, else `aiter/jit/` if writable, else `~/.aiter/jit/` (S1;
`module_rmsnorm_quant.so` here). Diff the instruction counts per kernel (`v_fma`, `v_add_f32`, ...) against AITER's.

## 5. Ablate one change at a time

Generate each variant by a text substitution on the final source, check its outputs are byte-identical to the final
kernel's, and time all arms in one process, arm order shuffled every round, after a 60 s warm-up. Five rounds
resolved 0.1 – 0.5 %.

## 6. Store-data hazard

CDNA4 Table 11: after a 12- or 16-byte store (`BUFFER_STORE_DWORD_X3` / `_X4`, FLAT, global, scratch), writing the
VGPRs that hold its data needs 1 wait state, 2 when a VALU writes them. Two fixes gave byte-exact output at the same
speed (§2): keep every store's data registers live to the end of the kernel, or put an `s_nop` after each store.

## Evidence

- E1 [2026-11, gfx950 (MI355X), HIP 7.15 (hipcc), N=5, per-kernel CUDA-graph timer (1 GiB read before each call), also with a kernel reading the outputs after each call, and as a 40-call graph back to back; arms differing only in the stores' cache bits] time with `sc0 sc1` over time with no cache bits, flushed: add + RMSNorm hidden 2048 0.903–0.979 and hidden 8192 0.946–0.972 at 16 / 1024 / 16384 tokens; bf16 add 0.963 / 0.953 / 1.002 at 2 / 32 / 256 MiB per tensor; MXFP8 quantization, hidden 7168, 1.427 / 1.713 at 1024 / 16384 tokens. Over AITER's bits at 16384 tokens, hidden 6144 / 8192: back to back 1.096 / 1.114, outputs read next 1.107 / 1.061 (this page's add + RMSNorm, a bf16 add and an MXFP8 quantization in HIP)
- S1 ROCm/aiter@dbd8bf5:aiter/jit/core.py:514 `get_user_jit_dir`: `AITER_JIT_DIR` if set, else `aiter/jit` if writable, else `~/.aiter/jit`
