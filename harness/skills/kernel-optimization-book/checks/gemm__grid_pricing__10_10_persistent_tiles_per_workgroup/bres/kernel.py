"""A persistent bf16 GEMM without software pipelining, for grid_pricing.md §10 line 418 (E53's probe rebuilt):
C (m, n) = A (m, k) . B (n, k)^T, 64x64 tiles, whole K of both tiles in LDS, four waves (2x2) of 16x16x16 bf16 MFMAs,
fp32 accumulators, bf16 C stored straight from registers. Built with hipcc at first use and launched with
hipModuleLaunchKernel on torch's current stream (so kbcheck's graph ruler times it).

The grid is a persistent one: 256 CUs x the workgroups per CU the LDS allows (4 at K=128, 2 at K=256). Workgroup w
walks the contiguous chunk [w T / P, (w + 1) T / P) of the T tiles in n-block-major order, so a workgroup's tiles share
one n-block (one B block) except where the chunk crosses into the next. Arms:

    resident   load the B block into LDS only when the n-block changes (B kept in LDS across tiles)
    reread     load the B block into LDS for every tile (the same loads as A; the re-reads hit L2 or MALL)
Per tile: fill A (and B) with 16-byte loads through registers, barrier, the K loop on LDS, barrier, store C.
m and n must be multiples of 64; k 128 or 256.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

SRC = r"""
#include <hip/hip_runtime.h>
typedef short s4 __attribute__((ext_vector_type(4)));
typedef float f4 __attribute__((ext_vector_type(4)));

template <int K, int RES>
__device__ void gemm(const unsigned short* __restrict__ A, const unsigned short* __restrict__ B,
                     unsigned short* __restrict__ C, int M, int N) {
  constexpr int LD = K + 8;
  extern __shared__ unsigned short lds[];
  unsigned short* sA = lds;
  unsigned short* sB = lds + 64 * LD;
  const int MB = M / 64, NB = N / 64;
  const long T = (long)MB * NB;
  const long P = gridDim.x;
  const long t0 = (long)blockIdx.x * T / P, t1 = (long)(blockIdx.x + 1) * T / P;
  const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, wm = wave >> 1, wn = wave & 1;
  int cur_nb = -1;
  for (long t = t0; t < t1; ++t) {
    const int nb = (int)(t / MB), mb = (int)(t % MB);
    #pragma unroll
    for (int c = tid; c < 64 * K / 8; c += 256) {
      const int r = c / (K / 8), kc = (c % (K / 8)) * 8;
      *(uint4*)&sA[r * LD + kc] = *(const uint4*)&A[(long)(mb * 64 + r) * K + kc];
    }
    if (!RES || nb != cur_nb) {
      #pragma unroll
      for (int c = tid; c < 64 * K / 8; c += 256) {
        const int r = c / (K / 8), kc = (c % (K / 8)) * 8;
        *(uint4*)&sB[r * LD + kc] = *(const uint4*)&B[(long)(nb * 64 + r) * K + kc];
      }
      cur_nb = nb;
    }
    __syncthreads();
    f4 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 2; ++j) acc[i][j] = f4{0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k0 = 0; k0 < K; k0 += 16) {
      s4 a[2], b[2];
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        a[i] = *(const s4*)&sA[(wm * 32 + i * 16 + (lane & 15)) * LD + k0 + 4 * (lane >> 4)];
        b[i] = *(const s4*)&sB[(wn * 32 + i * 16 + (lane & 15)) * LD + k0 + 4 * (lane >> 4)];
      }
      #pragma unroll
      for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
          acc[i][j] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a[i], b[j], acc[i][j], 0, 0, 0);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int row = mb * 64 + wm * 32 + i * 16 + 4 * (lane >> 4) + r;
          const int col = nb * 64 + wn * 32 + j * 16 + (lane & 15);
          unsigned u = __float_as_uint(acc[i][j][r]);
          u += 0x7fffu + ((u >> 16) & 1u);
          C[(long)row * N + col] = (unsigned short)(u >> 16);
        }
  }
}

#define INST(K, RES, NAME) \
  extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned short* A, const unsigned short* B, \
                                                         unsigned short* C, int M, int N) { gemm<K, RES>(A, B, C, M, N); }
INST(128, 1, k128_resident)
INST(128, 0, k128_reread)
INST(256, 1, k256_resident)
INST(256, 0, k256_reread)
"""
CUS = 256


def lds_bytes(k):
    return 2 * 64 * (k + 8) * 2


def per_cu(k):
    return (160 * 1024) // lds_bytes(k)


def build() -> Path:
    digest = hashlib.sha1(SRC.encode()).hexdigest()[:16]
    folder = Path(tempfile.gettempdir()) / f"bres_gemm_{digest}"
    hsaco = folder / "k.hsaco"
    if not hsaco.exists():
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "k.hip").write_text(SRC)
        hipcc = "/opt/rocm/bin/hipcc" if Path("/opt/rocm/bin/hipcc").exists() else "hipcc"
        subprocess.run([hipcc, "--genco", "--offload-arch=gfx950", "-O3", "-o", str(hsaco) + ".tmp",
                        str(folder / "k.hip")], check=True, capture_output=True, text=True)
        os.replace(str(hsaco) + ".tmp", hsaco)
    return hsaco


_STATE = {}


def _module():
    if not _STATE:
        import torch
        torch.zeros(1, device="cuda")
        lib = None
        for line in open("/proc/self/maps"):
            if "libamdhip64.so" in line:
                lib = ctypes.CDLL(line.split()[-1])
                break
        lib = lib or ctypes.CDLL("libamdhip64.so")
        module = ctypes.c_void_p()
        assert lib.hipModuleLoad(ctypes.byref(module), str(build()).encode()) == 0
        _STATE.update(lib=lib, module=module, funcs={})
    return _STATE


def _func(name):
    st = _module()
    if name not in st["funcs"]:
        f = ctypes.c_void_p()
        assert st["lib"].hipModuleGetFunction(ctypes.byref(f), st["module"], name.encode()) == 0, name
        st["funcs"][name] = f
    return st["funcs"][name]


def make_run(arm, grid_mode="slots", slots=None):
    """arm: 'resident' or 'reread'. grid_mode: 'slots' (grid = slots, chunks of floor or ceil of T / slots tiles),
    'ceil' (tiles_per_wg = ceil(T / slots), grid = ceil(T / tiles_per_wg): every workgroup walks the same count, and
    between two whole passes fewer workgroups than slots), 'tiles' (grid = T: one tile per workgroup). slots: default
    256 CUs x the workgroups per CU the LDS allows."""
    def run(*, a, b, trans_b, bias, out_dtype, out):
        import torch
        m, k = a.shape
        n = b.shape[0]
        assert trans_b and bias is None and k in (128, 256) and m % 64 == 0 and n % 64 == 0
        assert a.is_contiguous() and b.is_contiguous() and out.is_contiguous() and out.dtype == torch.bfloat16
        f = _func(f"k{k}_{arm}")
        grid = slots or CUS * per_cu(k)
        tiles = (m // 64) * (n // 64)
        if grid_mode == "ceil":
            tpw = -(-tiles // grid)
            grid = -(-tiles // tpw)
        elif grid_mode == "tiles":
            grid = tiles
        args = [ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(b.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                ctypes.c_int(m), ctypes.c_int(n)]
        params = (ctypes.c_void_p * 5)(*[ctypes.addressof(x) for x in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        err = _module()["lib"].hipModuleLaunchKernel(f, grid, 1, 1, 256, 1, 1, lds_bytes(k), stream, params, None)
        assert err == 0, f"hipModuleLaunchKernel {arm} {err}"
        return out
    return run
