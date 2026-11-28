"""moe/grouped_group_mapping.md §5, line 169 (evidence E8): "The cost is the budget of at most 102 SGPRs per wave
(CDNA4 ISA): two [G+1] tables at G = 32 (66 live scalars on top of the kernel's own) overflowed it."

The Turbo MXFP8 kernel of E8 is not on this machine. What is measured here, by compiling (no GPU work): a minimal
HIP kernel (a persistent tile loop that compares a tile index against two [T+1] tables pinned with readfirstlane
and kept live across the loop) for gfx950 with hipcc's kernel-resource-usage remarks: total SGPRs and SGPR spills
against the number of live table scalars. This gives the ceiling and where a bare kernel starts to spill; a real
GEMM adds its own descriptors and loop scalars on top.

Line 182: "Do not copy the whole table into every lane. Holding all [G+1] entries in each thread's VGPRs across a
tile loop costs G+1 VGPRs per lane, against ceil((G+1)/64) for the lane-resident table." Measured the same way:
the VGPR count and scratch of the same loop with the [G+1] table held per lane (loaded through a pointer the
compiler cannot prove uniform) against the table spread one entry a lane (a ballot + popcount lookup).
"""
import os
import re
import subprocess
import sys
import tempfile
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_group_mapping__05_5_tile_group_lookup_four_forms_and_their",
        "page": "moe/grouped_group_mapping.md", "statements": [169, 182]}

SRC = r"""
#include <hip/hip_runtime.h>
#define T %d
extern "C" __global__ void k(const int* __restrict__ a, const int* __restrict__ b, int* out, int ntiles, int nprog) {
  int ta[T+1], tb[T+1];
  #pragma unroll
  for (int i = 0; i <= T; ++i) { ta[i] = __builtin_amdgcn_readfirstlane(a[i]); tb[i] = __builtin_amdgcn_readfirstlane(b[i]); }
  int acc = 0;
  for (int t = blockIdx.x; t < ntiles; t += nprog) {
    int g = 0, s = 0;
    #pragma unroll
    for (int i = 0; i <= T; ++i) { g += (ta[i] <= t); s += (tb[i] <= t) ? tb[i] : 0; }
    acc += g * 7 + s;
    __asm__ volatile("" ::: "memory");
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
"""


LANE = r"""
#include <hip/hip_runtime.h>
#define T %d
#define FULL %d
extern "C" __global__ void k(const int* __restrict__ a, int* out, int ntiles, int nprog, int zero) {
  int acc = 0;
#if FULL
  const int* p = a + (threadIdx.x & zero);          // not provably uniform: the table lands in VGPRs
  int ta[T+1];
  #pragma unroll
  for (int i = 0; i <= T; ++i) ta[i] = p[i];
  for (int t = blockIdx.x; t < ntiles; t += nprog) {
    int g = 0;
    #pragma unroll
    for (int i = 0; i <= T; ++i) g += (ta[i] <= t);
    acc += g;
    __asm__ volatile("" ::: "memory");
  }
#else
  int lane = threadIdx.x & 63;
  int ta[(T + 64) / 64];
  #pragma unroll
  for (int c = 0; c < (T + 64) / 64; ++c) ta[c] = (c * 64 + lane <= T) ? a[c * 64 + lane] : 0x7fffffff;
  for (int t = blockIdx.x; t < ntiles; t += nprog) {
    int g = 0;
    #pragma unroll
    for (int c = 0; c < (T + 64) / 64; ++c) g += __popcll(__ballot(ta[c] <= t));
    acc += g;
    __asm__ volatile("" ::: "memory");
  }
#endif
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
"""


def compile_usage(src_text):
    folder = tempfile.mkdtemp(prefix="reg_")
    src = os.path.join(folder, "k.hip")
    open(src, "w").write(src_text)
    text = subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "-c", src, "-o", os.path.join(folder, "k.o"),
                           "-Rpass-analysis=kernel-resource-usage"], capture_output=True, text=True).stderr
    return lambda key: int(re.search(key + r": (\d+)", text).group(1))


def usage(T):
    folder = tempfile.mkdtemp(prefix="sgpr_")
    src = os.path.join(folder, "k.hip")
    open(src, "w").write(SRC % T)
    text = subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "-c", src, "-o", os.path.join(folder, "k.o"),
                           "-Rpass-analysis=kernel-resource-usage"], capture_output=True, text=True).stderr
    get = lambda key: int(re.search(key + r": (\d+)", text).group(1))
    return get("TotalSGPRs"), get("SGPRs Spill")


def run():
    points = []
    for T in (8, 24, 32, 40, 48):
        sgprs, spill = usage(T)
        place = {"op": "grouped_gemm", "G": T, "tables": 2, "live_table_scalars": 2 * (T + 1),
                 "kernel": "bare HIP tile loop, gfx950"}
        points.append(kb.value(place, [float(sgprs)], what="TotalSGPRs (hipcc remark, incl. VCC/reserved)",
                               unit="sgpr", claimed=None, original=(T == 32), line=169))
        points.append(kb.value(place, [float(spill)], what="SGPRs spilled", unit="sgpr", claimed=None,
                               original=(T == 32), line=169))
    for T in (8, 32, 64, 128, 256):
        for full in (1, 0):
            get = compile_usage(LANE % (T, full))
            place = {"op": "grouped_gemm", "G": T, "table": "all [G+1] entries in every lane" if full else
                     "one entry a lane (ballot + popcount)", "kernel": "bare HIP tile loop, gfx950"}
            points.append(kb.value(place, [float(get("VGPRs"))], what="VGPRs (hipcc remark)", unit="vgpr",
                                   claimed=float(T + 1) if full else None, tolerance_pct=50.0, line=182))
            points.append(kb.value(place, [float(get(r"ScratchSize \[bytes/lane\]"))], what="scratch bytes/lane",
                                   unit="B", claimed=None, line=182))
    return {"points": points, "finding": "SGPR count of a bare kernel holding two [G+1] tables, by G; VGPRs of "
                                         "a per-lane full table against a lane-resident one, by G"}
