"""Spin workgroups for the dispatcher probe of moe/grouped_scheduling.md §6 (E48), built with hipcc at check time and
launched with hipModuleLaunchKernel on torch's current stream (so kbcheck's graph ruler times them).

Every arm runs the same tiles: tile t spins its lane 0 for len[t] ticks of s_memrealtime (100 MHz, 10 ns). Dynamic
LDS sets the occupancy (96 KiB: one workgroup per CU of 160 KiB; 64 KiB: two).

    one_tile   grid T: workgroup b runs tile b (the hardware dispatcher decides where and when)
    stride     persistent grid P: worker w runs tiles w, w + P, ... (the assignment fixed at launch)
    queue      persistent grid P: workers take the next tile from an atomic counter (a device-wide list schedule);
               the last worker to finish resets the counters, so a graph replays it as is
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
__device__ __forceinline__ void spin(unsigned ticks) {
  unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
  while (__builtin_amdgcn_s_memrealtime() - t0 < ticks) {}
}
extern "C" __global__ void __launch_bounds__(64) one_tile(const unsigned* len, int T, int* sink) {
  extern __shared__ int lds[];
  if (threadIdx.x != 0) return;
  lds[0] = blockIdx.x;
  spin(len[blockIdx.x]);
  if (lds[0] < 0) sink[0] = 1;
}
extern "C" __global__ void __launch_bounds__(64) stride(const unsigned* len, int T, int* sink) {
  extern __shared__ int lds[];
  if (threadIdx.x != 0) return;
  lds[0] = blockIdx.x;
  for (int t = blockIdx.x; t < T; t += gridDim.x) spin(len[t]);
  if (lds[0] < 0) sink[0] = 1;
}
extern "C" __global__ void __launch_bounds__(64) queue(const unsigned* len, int T, int* ctr) {
  extern __shared__ int lds[];
  if (threadIdx.x != 0) return;
  lds[0] = blockIdx.x;
  for (;;) {
    int t = atomicAdd(&ctr[0], 1);
    if (t >= T) break;
    spin(len[t]);
  }
  __threadfence();
  if (atomicAdd(&ctr[1], 1) == (int)gridDim.x - 1) {  // the last worker out resets both counters
    atomicExch(&ctr[0], 0);
    atomicExch(&ctr[1], 0);
    __threadfence();
  }
  if (lds[0] < 0) ctr[2] = 1;
}
"""


def build() -> Path:
    digest = hashlib.sha1(SRC.encode()).hexdigest()[:16]
    folder = Path(tempfile.gettempdir()) / f"spin_probe_{digest}"
    hsaco = folder / "k.hsaco"
    if not hsaco.exists():
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "k.hip").write_text(SRC)
        hipcc = "/opt/rocm/bin/hipcc" if Path("/opt/rocm/bin/hipcc").exists() else "hipcc"
        subprocess.run([hipcc, "--genco", "--offload-arch=gfx950", "-O3", "-o", str(hsaco) + ".tmp",
                        str(folder / "k.hip")], check=True, capture_output=True, text=True)
        os.replace(str(hsaco) + ".tmp", hsaco)
    return hsaco


def _hip():
    import torch  # noqa: F401
    for line in open("/proc/self/maps"):
        if "libamdhip64.so" in line:
            return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


class Spin:
    def __init__(self):
        import torch

        self.torch = torch
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        self.lib = _hip()
        self.module = ctypes.c_void_p()
        assert self.lib.hipModuleLoad(ctypes.byref(self.module), str(build()).encode()) == 0
        self.funcs = {}
        for name in ("one_tile", "stride", "queue"):
            f = ctypes.c_void_p()
            assert self.lib.hipModuleGetFunction(ctypes.byref(f), self.module, name.encode()) == 0, name
            self.funcs[name] = f
        self.ctr = torch.zeros(4, dtype=torch.int32, device="cuda")
        self.lens = []

    def launcher(self, kind: str, ticks, grid: int | None = None, lds: int = 96 * 1024):
        """A function of no arguments launching ``kind`` once over tiles of ``ticks`` (a list of ints)."""
        torch = self.torch
        len_t = torch.tensor(list(ticks), dtype=torch.int32, device="cuda")
        self.lens.append(len_t)
        T = len(ticks)
        grid = T if kind == "one_tile" else grid
        f = self.funcs[kind]
        p_len = ctypes.c_void_p(len_t.data_ptr())
        p_T = ctypes.c_int(T)
        p_ctr = ctypes.c_void_p(self.ctr.data_ptr())
        params = (ctypes.c_void_p * 3)(ctypes.addressof(p_len), ctypes.addressof(p_T), ctypes.addressof(p_ctr))
        keep = (len_t, p_len, p_T, p_ctr, params)
        lib = self.lib

        def call():
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            err = lib.hipModuleLaunchKernel(f, grid, 1, 1, 64, 1, 1, lds, stream, params, None)
            assert err == 0, f"hipModuleLaunchKernel {kind} {err}"
            return keep

        return call
