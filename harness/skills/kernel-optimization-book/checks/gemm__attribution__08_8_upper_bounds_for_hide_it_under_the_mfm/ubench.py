"""Inline-asm issue-rate microbenchmark for gfx950 (the ruler of E32 and E40, rebuilt here).

Each variant is a kernel of one workgroup (on one CU) whose waves run ``iters`` trips of a loop holding ``U``
copies of a body of inline asm. Every wave reads ``s_memtime`` (shader-clock cycles) around its loop and its SIMD
from HW_ID. Each variant is built at U=32 and U=64: (t64 - t32) / (32 * iters) is the cycles per body with the loop
overhead and the launch taken out (the slope method). Bodies use independent registers so only issue rate, not
latency, limits them (except where a body is a dependent chain on purpose).
"""
import ctypes
import hashlib
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

HEADER = r"""
#include <hip/hip_runtime.h>
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v6i __attribute__((ext_vector_type(6)));
typedef int v8i __attribute__((ext_vector_type(8)));
"""

# name: (accumulator type, A type, B type, mnemonic, modifiers)
MFMA = {
    "16x16x32_bf16": ("v4f", "v4i", "v4i", "v_mfma_f32_16x16x32_bf16", ""),
    "32x32x16_bf16": ("v16f", "v4i", "v4i", "v_mfma_f32_32x32x16_bf16", ""),
    "16x16x16_bf16": ("v4f", "v2i", "v2i", "v_mfma_f32_16x16x16_bf16", ""),
    "16x16x128_f8f6f4_fp8": ("v4f", "v8i", "v8i", "v_mfma_f32_16x16x128_f8f6f4", ""),
    "16x16x128_f8f6f4_fp6xfp4": ("v4f", "v6i", "v4i", "v_mfma_f32_16x16x128_f8f6f4", " cbsz:2 blgp:4"),
    "16x16x128_f8f6f4_fp4": ("v4f", "v4i", "v4i", "v_mfma_f32_16x16x128_f8f6f4", " cbsz:4 blgp:4"),
}
# instruction text with operands numbered as in the one asm statement of a trip (see _body)
VALU = {"exp": "v_exp_f32 {r}, {r}", "log": "v_log_f32 {r}, {r}", "rcp": "v_rcp_f32 {r}, {r}",
        "sqrt": "v_sqrt_f32 {r}, {r}", "mul": "v_mul_f32 {r}, {r}, %22"}
NACC, NV = 4, 16  # independent accumulators rotated; independent VALU registers rotated


def _body(mfma, dep, k, op, U):
    """One asm statement holding 4*U bodies, unrolled here, so the compiler puts no s_nop between them (it pads
    every inline asm statement conservatively, and an s_nop costs an issue slot). ``mfma``: MFMA name or None;
    ``k`` VALU ``op`` after it. Operands: %0-%3 accumulators, %4-%19 VALU registers, %20 A, %21 B, %22 the
    multiplier. The registers rotate across the whole text: a VALU register is rewritten every NV VALU
    instructions, an accumulator every NACC MFMAs (always the same one when ``dep``)."""
    lines, vi = [], 0
    for j in range(4 * U):  # reported per body: 4 * U bodies per trip
        if mfma:
            acc = 0 if dep else j % NACC
            mn, mod = MFMA[mfma][3], MFMA[mfma][4]
            lines.append(f"{mn} %{acc}, %20, %21, %{acc}{mod}")
        for _ in range(k):
            lines.append(VALU[op].format(r=f"%{4 + vi % NV}"))
            vi += 1
    outs = ", ".join([f'"+v"(acc{i})' for i in range(NACC)] + [f'"+v"(x{i})' for i in range(NV)])
    text = "\\n".join(lines)
    return f'asm volatile("{text}" : {outs} : "v"(a), "v"(b), "v"(m));'


def kernel_source(name, mfma=None, dep=False, k=0, op="mul", split=False, U=32):
    """One kernel. ``split``: waves 0-3 (one per SIMD) run only the MFMA part, every other wave only the VALU
    part (at 2 waves per SIMD one of each kind on a SIMD, at 3 one MFMA wave and two VALU waves)."""
    at, aa, ab = (MFMA[mfma][:3] if mfma else ("v4f", "v4i", "v4i"))
    if split:
        part_m = _body(mfma, dep, 0, op, U)
        part_v = _body(None, dep, k, op, U)
        body = f"if (half) {{\n{part_v}\n}} else {{\n{part_m}\n}}"
    else:
        body = _body(mfma, dep, k, op, U)
    accs = "\n".join(f"{at} acc{i} = ({at})(0.0f);" for i in range(NACC))
    xs = "\n".join(f"float x{i} = 1.0f + 0.001f * {i} + seed;" for i in range(NV))
    sink = " + ".join(f"acc{i}[0]" for i in range(NACC)) + " + " + " + ".join(f"x{i}" for i in range(NV))
    return f"""
__global__ void __launch_bounds__(1024) {name}_u{U}(unsigned long long* out, int iters, float seed) {{
  {aa} a = ({aa})(__float_as_int(seed)); {ab} b = ({ab})(__float_as_int(seed) + 1);
  float m = 1.0001f + seed;
  {accs}
  {xs}
  const int wave = threadIdx.x / 64;
  const bool half = wave >= 4;  // waves 0-3 (one per SIMD) issue the MFMAs in split mode
  __syncthreads();
  unsigned long long t0 = __builtin_amdgcn_s_memtime();
  #pragma nounroll
  for (int i = 0; i < iters; ++i) {{
{body}
  }}
  unsigned long long t1 = __builtin_amdgcn_s_memtime();
  float s = {sink};
  if (threadIdx.x % 64 == 0) {{
    out[3 * wave] = t0; out[3 * wave + 1] = t1;
    out[3 * wave + 2] = __builtin_amdgcn_s_getreg((4 << 0) | (0 << 6) | (31 << 11));
  }}
  if (s == 12345.678f) out[1023] = 1;
}}
extern "C" int launch_{name}_u{U}(unsigned long long* out, int iters, int threads) {{
  hipLaunchKernelGGL({name}_u{U}, dim3(1), dim3(threads), 0, 0, out, iters, 0.0f);
  return (int)hipDeviceSynchronize();
}}
"""


class Bench:
    def __init__(self, variants):
        """``variants``: {name: kwargs of kernel_source}."""
        self.variants = variants
        src = HEADER + "".join(kernel_source(n, U=U, **kw) for n, kw in variants.items() for U in (32, 64))
        digest = hashlib.sha1(src.encode()).hexdigest()[:16]
        folder = Path(tempfile.gettempdir()) / f"kb_ubench_{digest}"
        folder.mkdir(exist_ok=True)
        lib = folder / "bench.so"
        if not lib.exists():
            (folder / "bench.hip").write_text(src)
            subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "-shared", "-fPIC", "--save-temps",
                            str(folder / "bench.hip"), "-o", str(lib) + ".tmp"], check=True, cwd=folder,
                           capture_output=True)
            os.replace(str(lib) + ".tmp", lib)
        self.folder = folder
        self.lib = ctypes.CDLL(str(lib))

    def isa(self):
        found = list(self.folder.glob("*gfx950*.s"))
        return found[0].read_text() if found else ""

    def once(self, name, waves_per_simd, iters, out):
        """Cycles per sub-body from one pair of launches (U=32, U=64): per SIMD, its waves' span over its count
        of sub-bodies, the slowest SIMD; and the SIMD of each wave as HW_ID read it."""
        threads = 256 * waves_per_simd
        spans = {}
        simds = None
        for U in (32, 64):
            out.zero_()
            rc = getattr(self.lib, f"launch_{name}_u{U}")(ctypes.c_void_p(out.data_ptr()), iters, threads)
            assert rc == 0, rc
            rows = out[: 3 * (threads // 64)].view(-1, 3).cpu().tolist()
            per_simd = {}
            for t0, t1, hw in rows:
                simd = (hw >> 4) & 3
                lo, hi = per_simd.get(simd, (t0, t1))
                per_simd[simd] = (min(lo, t0), max(hi, t1))
            spans[U] = max(hi - lo for lo, hi in per_simd.values())
            simds = [(hw >> 4) & 3 for _, _, hw in rows]
        return (spans[64] - spans[32]) / (32 * 4 * iters), simds

    def cycles(self, name, waves_per_simd=1, iters=64, launches=7):
        import torch

        out = torch.zeros(1024 * 4, dtype=torch.int64, device="cuda")
        readings, simds = [], None
        for _ in range(launches):
            value, simds = self.once(name, waves_per_simd, iters, out)
            readings.append(value)
        return readings, simds


def main(argv):
    """``python3 ubench.py <json of variants> <name> <waves per SIMD> <iters>``: launch one variant (U=32, then
    U=64), for a profiler run in its own process."""
    import json

    variants = json.loads(argv[0])
    bench = Bench(variants)
    import torch

    out = torch.zeros(1024 * 4, dtype=torch.int64, device="cuda")
    bench.once(argv[1], int(argv[2]), int(argv[3]), out)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
