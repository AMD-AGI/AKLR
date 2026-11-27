"""Generates, compiles and runs the HIP probe kernels of the checks of gemm/correctness.md section 7.

build(folder) writes probe.hip, compiles it to an executable and to device assembly (probe.s) with hipcc for
gfx950; run(folder) runs the executable and returns its JSON (per variant: outputs compared bitwise with the
compiler-scheduled reference). static(folder) reads the device assembly (s_nop wait states, registers chosen)."""
import json
import os
import re
import subprocess
from pathlib import Path

# name: (A/B dwords per lane, accumulators per lane, asm instruction suffix, intrinsic call, LLVM wait states
#        before a read of the accumulator as stated on the page (None: page names none))
MFMA = {
    "bf16_16x16x32": (4, 4, "v_mfma_f32_16x16x32_bf16 {acc}, {a}, {b}, {acc}",
                      "__builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, A_), __builtin_bit_cast(bf16x8, B_), acc, 0, 0, 0)", 8),
    "fp4_16x16x128": (4, 4, "v_mfma_scale_f32_16x16x128_f8f6f4 {acc}, {a}, {b}, {acc}, {s}, {s} op_sel_hi:[0,0,0] cbsz:4 blgp:4",
                      "__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(wide(A_), wide(B_), acc, 4, 4, 0, s, 0, s)", 8),
    "fp8_16x16x128": (8, 4, "v_mfma_scale_f32_16x16x128_f8f6f4 {acc}, {a}, {b}, {acc}, {s}, {s} op_sel_hi:[0,0,0]",
                      "__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(A_, B_, acc, 0, 0, 0, s, 0, s)", 12),
    "fp4_32x32x64": (4, 16, "v_mfma_scale_f32_32x32x64_f8f6f4 {acc}, {a}, {b}, {acc}, {s}, {s} op_sel_hi:[0,0,0] cbsz:4 blgp:4",
                     "__builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(wide(A_), wide(B_), acc, 4, 4, 0, s, 0, s)", None),
    "fp8_32x32x64": (8, 16, "v_mfma_scale_f32_32x32x64_f8f6f4 {acc}, {a}, {b}, {acc}, {s}, {s} op_sel_hi:[0,0,0]",
                     "__builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(A_, B_, acc, 0, 0, 0, s, 0, s)", 20),
}
KITER = 4                      # MFMAs chained on one accumulator, each with its own A
WAITS = [0, 1, 2, 4, 6, 8, 10, 12, 16, 18, 20]   # wait states put in the asm string after the tail MFMA
BLOCKS = 1024                  # one wave each

HEAD = r"""
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef int i8 __attribute__((ext_vector_type(8)));
typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f16v __attribute__((ext_vector_type(16)));
__device__ inline i8 wide(i4 x) { i8 r = {x[0], x[1], x[2], x[3], 0, 0, 0, 0}; return r; }
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("{\"error\": \"%s\"}\n", hipGetErrorString(e_)); exit(1); } } while (0)
"""


def nops(w):
    out = []
    while w > 0:
        n = min(w, 16)
        out.append(f"s_nop {n - 1}")
        w -= n
    return out


def _kernels():
    src, launches = [], []
    for name, (dw, nacc, ins, call, _) in MFMA.items():
        vt = "i4" if dw == 4 else "i8"
        at = "f4" if nacc == 4 else "f16v"
        accr = f"a[0:{nacc - 1}]"
        clob = ", ".join(f'"a{i}"' for i in range(nacc))
        # reference: the compiler schedules the chain and its wait states
        src.append(f"""
__global__ void ref_{name}(const {vt}* A, const {vt}* B, float* out, int s) {{
  int t = blockIdx.x * 64 + threadIdx.x; {at} acc = {{}};
  {vt} B_ = B[t];
  #pragma unroll
  for (int i = 0; i < {KITER}; ++i) {{ {vt} A_ = A[i * {BLOCKS * 64} + t]; acc = {call}; }}
  for (int j = 0; j < {nacc}; ++j) out[t * {nacc} + j] = acc[j];
}}""")
        # what LLVM's hazard model puts between an MFMA writing AGPRs and v_accvgpr_read (compiled, never run)
        src.append(f"""
__global__ void llvm_{name}(const {vt}* A, const {vt}* B, float* out, int s) {{
  int t = blockIdx.x * 64 + threadIdx.x; {at} acc = {{}};
  {vt} B_ = B[t], A_ = A[t];
  asm volatile("" : "=a"(acc) : "0"(acc));
  acc = {call};
  asm volatile("" : "+a"(acc));
  for (int j = 0; j < {nacc}; ++j) out[t * {nacc} + j] = acc[j] * 2.0f;
}}""")
        src.append(src[-2].replace(f"ref_{name}(", f"ref3_{name}(").replace(f"i < {KITER};", f"i < {KITER - 1};"))
        # the chain in one asm string: accumulators in AGPRs, no wait states between the chained MFMAs,
        # W wait states after the tail MFMA, then v_accvgpr_read of every accumulator
        for w, rev in [(w, r) for r in (0, 1) for w in WAITS]:
            lines = [f"v_accvgpr_write_b32 a{i}, 0" for i in range(nacc)] + ["s_nop 4"]
            for i in range(KITER):
                lines.append(ins.format(acc=accr, a=f"%{nacc + i}", b=f"%{nacc + KITER}", s=f"%{nacc + KITER + 1}"))
            lines += nops(w)
            lines += [f"v_accvgpr_read_b32 %{j}, a{j}" for j in (reversed(range(nacc)) if rev else range(nacc))]
            outs = ", ".join(f'"=&v"(o[{j}])' for j in range(nacc))
            ins_ = ", ".join([f'"v"(A_[{i}])' for i in range(KITER)] + ['"v"(B_)', '"v"(s)'])
            src.append(f"""
__global__ void asm_{name}_w{w}{"_rev" if rev else ""}(const {vt}* A, const {vt}* B, float* out, int s) {{
  int t = blockIdx.x * 64 + threadIdx.x; float o[{nacc}];
  {vt} B_ = B[t]; {vt} A_[{KITER}];
  for (int i = 0; i < {KITER}; ++i) A_[i] = A[i * {BLOCKS * 64} + t];
  asm volatile("{'\\n'.join(lines)}" : {outs} : {ins_} : {clob});
  for (int j = 0; j < {nacc}; ++j) out[t * {nacc} + j] = o[j];
}}""")
        # the compiler's MFMA chain read by inline asm (v_max3_f32 of |acc|) vs the same max as plain ops
        m = ["v_max3_f32 %0, |%1|, |%2|, |%3|"]
        k = 4
        while k + 2 <= nacc:
            m.append(f"v_max3_f32 %0, %0, |%{k}|, |%{k + 1}|")
            k += 2
        if k <= nacc:
            m.append(f"v_max_f32_e64 %0, %0, |%{k}|")
        ins_ = ", ".join(f'"v"(acc[{j}])' for j in range(nacc))
        for form in ("asm", "asmnop", "ops"):
            if form.startswith("asm"):
                pre = nops(20) if form == "asmnop" else []
                body = f'float r; asm volatile("{"\\n".join(pre + m)}" : "=&v"(r) : {ins_});'
            else:
                body = "float r = fabsf(acc[0]);" + "".join(f" r = fmaxf(r, fabsf(acc[{j}]));" for j in range(1, nacc))
            src.append(f"""
__global__ void max_{form}_{name}(const {vt}* A, const {vt}* B, float* out, int s) {{
  int t = blockIdx.x * 64 + threadIdx.x; {at} acc = {{}};
  {vt} B_ = B[t];
  #pragma unroll
  for (int i = 0; i < {KITER}; ++i) {{ {vt} A_ = A[i * {BLOCKS * 64} + t]; acc = {call}; }}
  {body}
  out[t] = r;
}}""")
    # an asm pin of a value into an AGPR: untied ("=a" out, "v" in) vs tied ("=a" out, "0" in)
    src.append(r"""
__global__ void pin_untied(const float* in, float* out) {
  int t = blockIdx.x * 64 + threadIdx.x; float x = in[t] * 3.0f; float y;
  asm volatile("; pin_untied %0 %1" : "=a"(y) : "v"(x)); out[t] = y;
}
__global__ void pin_tied(const float* in, float* out) {
  int t = blockIdx.x * 64 + threadIdx.x; float x = in[t] * 3.0f; float y;
  asm volatile("; pin_tied %0 %1" : "=a"(y) : "0"(x)); out[t] = y;
}
__global__ void pin_untied_acc(const i4* A, const i4* B, float* out) {
  int t = blockIdx.x * 64 + threadIdx.x; f4 acc = {};
  acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, A[t]), __builtin_bit_cast(bf16x8, B[t]), acc, 0, 0, 0);
  f4 y; asm volatile("; pin_untied_acc %0 %1" : "=a"(y) : "v"(acc));
  y = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, A[t]), __builtin_bit_cast(bf16x8, B[t]), y, 0, 0, 0);
  for (int j = 0; j < 4; ++j) out[t * 4 + j] = y[j];
}
__global__ void pin_tied_acc(const i4* A, const i4* B, float* out) {
  int t = blockIdx.x * 64 + threadIdx.x; f4 acc = {};
  acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, A[t]), __builtin_bit_cast(bf16x8, B[t]), acc, 0, 0, 0);
  f4 y; asm volatile("; pin_tied_acc %0 %1" : "=a"(y) : "0"(acc));
  y = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, A[t]), __builtin_bit_cast(bf16x8, B[t]), y, 0, 0, 0);
  for (int j = 0; j < 4; ++j) out[t * 4 + j] = y[j];
}
__global__ void pin_none_acc(const i4* A, const i4* B, float* out) {
  int t = blockIdx.x * 64 + threadIdx.x; f4 acc = {};
  acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, A[t]), __builtin_bit_cast(bf16x8, B[t]), acc, 0, 0, 0);
  acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, A[t]), __builtin_bit_cast(bf16x8, B[t]), acc, 0, 0, 0);
  for (int j = 0; j < 4; ++j) out[t * 4 + j] = acc[j];
}
""")
    # early clobber on an arch-VGPR asm output that is written before an input is read
    ec = {
        # one output, written (zeroed) before the input is read: expected o = x
        "one_out": ('"v_mov_b32 %0, 0\\n v_add_u32 %0, %0, %1\\n ; regs %0 %1"', 1, ["x"], "x"),
        # four outputs (as a fragment range) written in turn, inputs (a base and an offset) read after the first
        "four_out": ('"v_mov_b32 %0, %4\\n v_mov_b32 %1, %4\\n v_add_u32 %2, %4, %5\\n v_add_u32 %3, %4, %5\\n ; regs %0 %1 %2 %3 %4 %5"', 4, ["x", "y"], None),
        # E30: output tied to an input, a second input of the same value: expected 3a
        "tied": ('"v_add_u32 %0, %0, %2\\n v_add_u32 %0, %0, %2\\n ; regs %0 %1 %2"', 1, ["x", "x"], "3x"),
        "plus": ('"v_add_u32 %0, %0, %1\\n v_add_u32 %0, %0, %1\\n ; regs %0 %1"', 1, ["x"], "3x"),
    }
    for nm, (asm, nout, ins, _) in ec.items():
        for amp in ("", "&"):
            tag = f"ec_{nm}_{'amp' if amp else 'noamp'}"
            asm_t = asm.replace("; regs", f"; {tag} regs")
            if nm == "tied":
                cons = f'"={amp}v"(o[0]) : "0"(x), "v"(x)'
            elif nm == "plus":
                cons = f'"+{amp}v"(o[0]) : "v"(x)'
            else:
                cons = ", ".join(f'"={amp}v"(o[{j}])' for j in range(nout)) + " : " + ", ".join(f'"v"({v})' for v in ins)
            init = "o[0] = x;" if nm == "plus" else ""
            src.append(f"""
__global__ void {tag}(const int* in, int* out) {{
  int t = blockIdx.x * 64 + threadIdx.x; int x = in[t] + 7; int y = in[t + {BLOCKS * 64}] + 3; int o[4] = {{0, 0, 0, 0}};
  {init} asm volatile({asm_t} : {cons});
  for (int j = 0; j < 4; ++j) out[t * 4 + j] = o[j];
}}""")
    return src, launches, ec


def source():
    src, launches, ec = _kernels()
    n = BLOCKS * 64
    main = [HEAD] + src + [r"""
static unsigned long long rng = 88172645463325252ull;
static unsigned rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (unsigned)rng; }
int main() {
  const int N = %d, KI = %d;
  // fp8 e4m3 bytes with bit 6 clear (|x| < 2, never NaN); fp4 codes are all finite; bf16 from floats in [-1, 1]
  std::vector<int> a8(N * 8 * KI), b8(N * 8), a4bf(N * 4 * KI), b4bf(N * 4), a4f4(N * 4 * KI), b4f4(N * 4);
  for (auto& v : a8) v = rnd() & 0xBFBFBFBF;
  for (auto& v : b8) v = rnd() & 0xBFBFBFBF;
  for (auto& v : a4f4) v = rnd();
  for (auto& v : b4f4) v = rnd();
  auto bf = [](float f) { unsigned u; memcpy(&u, &f, 4); return u >> 16; };
  for (auto& v : a4bf) v = bf(rnd() / 2147483648.0f - 1.0f) | (bf(rnd() / 2147483648.0f - 1.0f) << 16);
  for (auto& v : b4bf) v = bf(rnd() / 2147483648.0f - 1.0f) | (bf(rnd() / 2147483648.0f - 1.0f) << 16);
  auto up = [](std::vector<int>& h) { void* d; CK(hipMalloc(&d, h.size() * 4)); CK(hipMemcpy(d, h.data(), h.size() * 4, hipMemcpyHostToDevice)); return d; };
  void *dA8 = up(a8), *dB8 = up(b8), *dAbf = up(a4bf), *dBbf = up(b4bf), *dAf4 = up(a4f4), *dBf4 = up(b4f4);
  float* dO; CK(hipMalloc(&dO, N * 16 * 4));
  std::vector<float> ref(N * 16), got(N * 16), ref3(N * 16);
  int s = 127;  // E8M0 scale 1.0
  printf("{");
""" % (n, KITER)]
    body = []
    for name, (dw, nacc, *_rest) in MFMA.items():
        dA, dB = ("dA8", "dB8") if dw == 8 else (("dAbf", "dBbf") if name.startswith("bf16") else ("dAf4", "dBf4"))
        vt = "i4" if dw == 4 else "i8"
        L = f"({vt}*){dA}, ({vt}*){dB}, dO, s"
        body.append(f'  CK(hipMemset(dO, 0, N * 64)); hipLaunchKernelGGL(ref_{name}, dim3({BLOCKS}), dim3(64), 0, 0, {L}); CK(hipDeviceSynchronize());')
        body.append(f'  CK(hipMemcpy(ref.data(), dO, N * {nacc} * 4, hipMemcpyDeviceToHost));')
        body.append(f'  {{ int nz = 0; for (int i = 0; i < N * {nacc}; ++i) nz += ref[i] != 0.0f; printf("\\"ref_{name}_nonzero\\": %d, ", nz); }}')
        body.append(f'  CK(hipMemset(dO, 0, N * 64)); hipLaunchKernelGGL(ref3_{name}, dim3({BLOCKS}), dim3(64), 0, 0, {L}); CK(hipDeviceSynchronize()); CK(hipMemcpy(ref3.data(), dO, N * {nacc} * 4, hipMemcpyDeviceToHost));')
        for w, rev in [(w, r) for r in (0, 1) for w in WAITS]:
            kn = f"asm_{name}_w{w}" + ("_rev" if rev else "")
            body.append(f'  CK(hipMemset(dO, 0xFF, N * 64)); hipLaunchKernelGGL({kn}, dim3({BLOCKS}), dim3(64), 0, 0, {L}); CK(hipDeviceSynchronize());')
            body.append(f'  CK(hipMemcpy(got.data(), dO, N * {nacc} * 4, hipMemcpyDeviceToHost));')
            body.append(f'  {{ int bad = 0, tail = 0; for (int i = 0; i < N * {nacc}; ++i) {{ int b = memcmp(&ref[i], &got[i], 4) != 0; bad += b; tail += b && memcmp(&ref3[i], &got[i], 4) == 0; }} printf("\\"{kn}\\": [%d, %d, %d], ", bad, N * {nacc}, tail); }}')
        # the max of |acc| per lane from the reference accumulators
        body.append(f'  {{ std::vector<float> mx(N); for (int t = 0; t < N; ++t) {{ float r = 0; for (int j = 0; j < {nacc}; ++j) r = fmaxf(r, fabsf(ref[t * {nacc} + j])); mx[t] = r; }}')
        for form in ("asm", "asmnop", "ops"):
            body.append(f'    CK(hipMemset(dO, 0xFF, N * 64)); hipLaunchKernelGGL(max_{form}_{name}, dim3({BLOCKS}), dim3(64), 0, 0, {L}); CK(hipDeviceSynchronize());')
            body.append(f'    CK(hipMemcpy(got.data(), dO, N * 4, hipMemcpyDeviceToHost));')
            body.append(f'    {{ int bad = 0; for (int i = 0; i < N; ++i) bad += memcmp(&mx[i], &got[i], 4) != 0; printf("\\"max_{form}_{name}\\": [%d, %d], ", bad, N); }}')
        body.append("  }")
    body.append(r"""
  { std::vector<int> hi(N * 2); for (auto& v : hi) v = rnd() %% 100000; void* dI = up(hi);
    std::vector<float> fin(N); for (int i = 0; i < N; ++i) fin[i] = (float)(hi[i] %% 1000) + 0.5f; std::vector<int> fi(N); memcpy(fi.data(), fin.data(), N * 4); void* dF = up(fi);
    for (int which = 0; which < 2; ++which) {
      CK(hipMemset(dO, 0xFF, N * 64));
      if (which == 0) hipLaunchKernelGGL(pin_untied, dim3(%d), dim3(64), 0, 0, (float*)dF, dO); else hipLaunchKernelGGL(pin_tied, dim3(%d), dim3(64), 0, 0, (float*)dF, dO);
      CK(hipDeviceSynchronize()); CK(hipMemcpy(got.data(), dO, N * 4, hipMemcpyDeviceToHost));
      int bad = 0; for (int i = 0; i < N; ++i) bad += got[i] != fin[i] * 3.0f;
      printf("\"%%s\": [%%d, %%d], ", which ? "pin_tied" : "pin_untied", bad, N);
    }
    std::vector<float> pref(N * 4);
    CK(hipMemset(dO, 0xFF, N * 64)); hipLaunchKernelGGL(pin_none_acc, dim3(%d), dim3(64), 0, 0, (i4*)dAbf, (i4*)dBbf, dO); CK(hipDeviceSynchronize());
    CK(hipMemcpy(pref.data(), dO, N * 16, hipMemcpyDeviceToHost));
    for (int which = 0; which < 2; ++which) {
      CK(hipMemset(dO, 0xFF, N * 64));
      if (which == 0) hipLaunchKernelGGL(pin_untied_acc, dim3(%d), dim3(64), 0, 0, (i4*)dAbf, (i4*)dBbf, dO); else hipLaunchKernelGGL(pin_tied_acc, dim3(%d), dim3(64), 0, 0, (i4*)dAbf, (i4*)dBbf, dO);
      CK(hipDeviceSynchronize()); CK(hipMemcpy(got.data(), dO, N * 16, hipMemcpyDeviceToHost));
      int bad = 0; for (int i = 0; i < N * 4; ++i) bad += memcmp(&got[i], &pref[i], 4) != 0;
      printf("\"%%s\": [%%d, %%d], ", which ? "pin_tied_acc" : "pin_untied_acc", bad, N * 4);
    }
    std::vector<int> io(N * 4);
""" % ((BLOCKS,) * 5))
    for nm, (asm, nout, ins, expect) in ec.items():
        for amp in ("noamp", "amp"):
            tag = f"ec_{nm}_{amp}"
            body.append(f'    CK(hipMemset(dO, 0xFF, N * 64)); hipLaunchKernelGGL({tag}, dim3({BLOCKS}), dim3(64), 0, 0, (int*)dI, (int*)dO); CK(hipDeviceSynchronize());')
            body.append(f'    CK(hipMemcpy(io.data(), dO, N * 16, hipMemcpyDeviceToHost));')
            if nm == "four_out":
                chk = "int x = hi[t] + 7, y = hi[t + N] + 3; bad += io[t*4] != x || io[t*4+1] != x || io[t*4+2] != x + y || io[t*4+3] != x + y;"
            elif expect == "x":
                chk = "int x = hi[t] + 7; bad += io[t*4] != x;"
            else:
                chk = "int x = hi[t] + 7; bad += io[t*4] != 3 * x;"
            body.append(f'    {{ int bad = 0; for (int t = 0; t < N; ++t) {{ {chk} }} printf("\\"{tag}\\": [%d, %d], ", bad, N); }}')
    body.append('  }\n  printf("\\"done\\": 1}\\n");\n  return 0;\n}')
    return "\n".join(main + body)


def build(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "probe.hip").write_text(source())
    cc = ["hipcc", "--offload-arch=gfx950", "-O3"]
    subprocess.run(cc + ["-o", str(folder / "probe"), str(folder / "probe.hip")], check=True, capture_output=True, text=True)
    subprocess.run(cc + ["--offload-device-only", "-S", "-o", str(folder / "probe.s"), str(folder / "probe.hip")],
                   check=True, capture_output=True, text=True)
    return folder


def run(folder):
    out = subprocess.run([str(Path(folder) / "probe")], check=True, capture_output=True, text=True, timeout=300).stdout
    return json.loads(out.strip().splitlines()[-1])


def functions(folder):
    """Device assembly per kernel: {name: [instruction lines]}."""
    text = (Path(folder) / "probe.s").read_text()
    funcs, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^(_Z\w+|\w+):\s*(;.*)?$", line)
        if m and not line.startswith(".") and not m.group(1).startswith(".L"):
            cur = m.group(1)
            funcs[cur] = []
        elif cur and line.strip() and not line.lstrip().startswith((".", ";")):
            funcs[cur].append(line.strip())
        if line.startswith(".Lfunc_end"):
            cur = None
    return funcs


def waits_between(lines, first, then):
    """Wait states of s_nop between the last line matching `first` and the first later line matching `then`."""
    idx = max(i for i, l in enumerate(lines) if re.search(first, l))
    w = 0
    for l in lines[idx + 1:]:
        if re.search(then, l):
            return w
        m = re.match(r"s_nop (\d+)", l)
        w += int(m.group(1)) + 1 if m else 1  # an independent instruction in between is one wait state
    return None
