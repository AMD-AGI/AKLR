"""Generates, builds and runs a one-wave HIP inline-asm probe of MFMA behaviour on gfx950; returns its results.

Two experiments, all in one executable (each variant is its own __global__ kernel, launched once per repeat):

exec_<atom>_<mask>: D is pre-filled with a sentinel, EXEC set to <mask> by s_mov_b64 right before
    `mfma D, A, B, 0` (src2 = inline constant 0), restored after s_nop 15 x2. Per lane: is any D dword still the
    sentinel (unwritten), does D differ from the full-EXEC run.
haz_<atom>_<w>: D (fixed registers) pre-filled with a sentinel by VALU, then `mfma D, A, B, 0`, then w wait states
    (s_nop), then every D dword copied out by v_mov_b32 (a VALU read of D). Counts dwords that differ from the
    w = 64 run. chain_<atom>_<w>: the same atom twice on the same D, the second with src2 = D, w waits between,
    D read after a full wait; must equal 2 x the single product.
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

SENT = 0x7F7FBEEF  # a NaN-free f32 bit pattern no product of the inputs makes

ATOMS = {
    # name: (instruction, A/B dwords per lane, D dwords per lane, input kind)
    "f32_16x16x4": ("v_mfma_f32_16x16x4_f32", 1, 4, "f32"),
    "f32_32x32x2": ("v_mfma_f32_32x32x2_f32", 1, 16, "f32"),
    "bf16_16x16x32": ("v_mfma_f32_16x16x32_bf16", 4, 4, "bf16"),
    "bf16_32x32x16": ("v_mfma_f32_32x32x16_bf16", 4, 16, "bf16"),
    "fp8_16x16x128": ("v_mfma_f32_16x16x128_f8f6f4", 8, 4, "fp8"),
    "fp8_32x32x64": ("v_mfma_f32_32x32x64_f8f6f4", 8, 16, "fp8"),
}
MASKS = {"full": 0xFFFFFFFFFFFFFFFF, "lo32": 0x00000000FFFFFFFF, "hi32": 0xFFFFFFFF00000000,
         "lo16": 0xFFFF, "lane0": 0x1, "none": 0x0}
WAITS = [0, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 16, 18, 19, 20, 64]
DREG = 64  # D lives in v[64:79] (clobbered); A in v[80:87], B in v[88:95]


def _nops(w):
    out = []
    while w > 0:
        n = min(w, 16)
        out.append(f"s_nop {n - 1}")
        w -= n
    return out


def _load_ab(nab):
    # A/B dwords from the per-lane input arrays (VGPR operands of the asm), moved into fixed registers
    lines = []
    for i in range(nab):
        lines.append(f"v_mov_b32 v{80 + i}, %[a{i}]")
        lines.append(f"v_mov_b32 v{88 + i}, %[b{i}]")
    return lines


def _regs(base, n):
    return f"v{base}" if n == 1 else f"v[{base}:{base + n - 1}]"


def _kernel(name, atom, body_lines, nd, nab, extra_in=""):
    ins = ", ".join([f'[a{i}]"v"(a[{i}])' for i in range(nab)] + [f'[b{i}]"v"(b[{i}])' for i in range(nab)])
    outs = ", ".join(f'[o{r}]"=&v"(o[{r}])' for r in range(nd))
    clob = ", ".join(f'"v{r}"' for r in range(64, 96)) + ', "s40", "s41", "exec"'
    asm = "\\n\"\n    \"".join(body_lines)
    return f"""
__global__ void {name}(const unsigned* A, const unsigned* B, unsigned* out) {{
  int l = threadIdx.x;
  unsigned a[8], b[8], o[16];
  for (int i = 0; i < 8; ++i) {{ a[i] = A[l * 8 + i]; b[i] = B[l * 8 + i]; }}
  asm volatile(
    "{asm}\\n"
    : {outs}
    : {ins}{extra_in}
    : {clob});
  for (int r = 0; r < {nd}; ++r) out[l * 16 + r] = o[r];
}}
"""


def source():
    kernels, names = [], []
    sent = [f"v_mov_b32 v{DREG + r}, 0x{SENT:08x}" for r in range(16)]
    reads = lambda nd: [f"v_mov_b32 %[o{r}], v{DREG + r}" for r in range(nd)]
    for an, (ins, nab, nd, _) in ATOMS.items():
        mfma = f"{ins} {_regs(DREG, nd)}, {_regs(80, nab)}, {_regs(88, nab)}, 0"
        for mn, m in MASKS.items():
            body = _load_ab(nab) + sent + ["s_nop 7"] + ["s_mov_b64 s[40:41], exec",
                    f"s_mov_b32 exec_lo, 0x{m & 0xFFFFFFFF:08x}", f"s_mov_b32 exec_hi, 0x{m >> 32:08x}", "s_nop 7",
                    mfma] + _nops(32) + ["s_mov_b64 exec, s[40:41]", "s_nop 3"] + reads(nd)
            names.append(f"exec_{an}_{mn}")
            kernels.append(_kernel(names[-1], an, body, nd, nab))
        for w in WAITS:
            body = _load_ab(nab) + sent + ["s_nop 7", mfma] + _nops(w) + reads(nd)
            names.append(f"haz_{an}_{w}")
            kernels.append(_kernel(names[-1], an, body, nd, nab))
            chain = f"{ins} {_regs(DREG, nd)}, {_regs(80, nab)}, {_regs(88, nab)}, {_regs(DREG, nd)}"
            body = _load_ab(nab) + sent + ["s_nop 7", mfma] + _nops(w) + [chain] + _nops(64) + reads(nd)
            names.append(f"chain_{an}_{w}")
            kernels.append(_kernel(names[-1], an, body, nd, nab))
            if nd == 4:
                # the read MFMA issued behind three others on disjoint accumulators (a closing phase's queue)
                q = [f"{ins} {_regs(DREG + 4 * i, 4)}, {_regs(80, nab)}, {_regs(88, nab)}, 0" for i in (1, 2, 3)]
                body = _load_ab(nab) + sent + ["s_nop 7"] + q + [mfma] + _nops(w) + reads(nd)
                names.append(f"queue_{an}_{w}")
                kernels.append(_kernel(names[-1], an, body, nd, nab))
    launches = "\n".join(
        f'  run({n}, "{n}");' for n in names)
    return f"""#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
{''.join(kernels)}
static unsigned *dA, *dB, *dO;
static std::vector<unsigned> h(64 * 16);
static int REPEATS = 3;
static bool first = true;
template <typename K> void run(K k, const char* name) {{
  for (int rep = 0; rep < REPEATS; ++rep) {{
    hipMemset(dO, 0, 64 * 16 * 4);
    hipLaunchKernelGGL(k, dim3(1), dim3(64), 0, 0, dA, dB, dO);
    hipDeviceSynchronize();
    hipMemcpy(h.data(), dO, 64 * 16 * 4, hipMemcpyDeviceToHost);
    printf("%s{{\\"name\\":\\"%s\\",\\"rep\\":%d,\\"d\\":[", first ? "" : ",", name, rep);
    first = false;
    for (int i = 0; i < 64 * 16; ++i) printf("%s%u", i ? "," : "", h[i]);
    printf("]}}\\n");
  }}
}}
int main() {{
  std::vector<unsigned> A(512), B(512);
  for (int l = 0; l < 64; ++l) for (int i = 0; i < 8; ++i) {{
    // small integers, exact in bf16 and f32: f32 atoms read dword 0 as a float, bf16 atoms two bf16 per dword
    float fa = (float)((l * 3 + i) % 7 + 1), fb = (float)((l * 5 + i) % 5 + 1);
    unsigned ua = *(unsigned*)&fa, ub = *(unsigned*)&fb;
    unsigned ha = ((l + 2 * i) % 7 + 1), hb = ((l + 3 * i) % 5 + 1);
    float ga = (float)ha, gb = (float)hb, ga2 = (float)(ha % 3 + 1), gb2 = (float)(hb % 4 + 1);
    unsigned bfa = (*(unsigned*)&ga >> 16) | ((*(unsigned*)&ga2 >> 16) << 16);
    unsigned bfb = (*(unsigned*)&gb >> 16) | ((*(unsigned*)&gb2 >> 16) << 16);
    A[l * 8 + i] = (i == 0) ? ua : bfa;  // dword 0 is used as f32 by f32 atoms, as two bf16 by bf16 atoms
    B[l * 8 + i] = (i == 0) ? ub : bfb;
  }}
  hipMalloc(&dA, 2048); hipMalloc(&dB, 2048); hipMalloc(&dO, 64 * 16 * 4);
  hipMemcpy(dA, A.data(), 2048, hipMemcpyHostToDevice);
  hipMemcpy(dB, B.data(), 2048, hipMemcpyHostToDevice);
  printf("[\\n");
{launches}
  printf("]\\n");
  return 0;
}}
"""


def build_and_run(folder=None):
    folder = Path(folder or tempfile.mkdtemp(prefix="mfma_probe_"))
    src = folder / "probe.hip"
    src.write_text(source())
    exe = folder / "probe"
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", str(src), "-o", str(exe)], check=True,
                   capture_output=True, text=True)
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


if __name__ == "__main__":
    import sys
    recs = build_and_run(sys.argv[1] if len(sys.argv) > 1 else None)
    print(len(recs))
