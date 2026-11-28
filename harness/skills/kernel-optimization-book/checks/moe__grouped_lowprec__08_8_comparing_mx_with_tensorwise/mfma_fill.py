"""A HIP loop of 16 independent v_mfma_f32_16x16x32_bf16 per iteration with SALU or VALU fillers placed in the gaps
between them (spread: the same count after every MFMA; bunched: all after one MFMA). One workgroup of 256 threads
(4 waves, one per SIMD) per CU, 256 workgroups. The instruction stream of an iteration is one asm block, so the
compiler cannot move the fillers. Built with hipcc --genco at first use, launched with hipModuleLaunchKernel on
torch's current stream (so a CUDA graph captures it)."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch

ITERS = 2048
GRID, BLOCK = 256, 256
_hip = None


def _lib():
    global _hip
    if _hip is None:
        torch.zeros(1, device="cuda")
        path = next(l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l)
        _hip = ctypes.CDLL(path)
    return _hip


def _body(kind: str, counts) -> str:
    """kind: 'salu' or 'valu'; counts[i] fillers after MFMA i (16 entries)."""
    lines = []
    n = 0
    for i in range(16):
        lines.append(f"v_mfma_f32_16x16x32_bf16 v[{4*i}:{4*i+3}], v[64:67], v[68:71], v[{4*i}:{4*i+3}]")
        count = counts[i]
        for _ in range(count):
            j = n % 8
            n += 1
            if kind == "salu":
                lines.append(f"s_add_u32 s{40+j}, s{40+j}, 1")
            else:
                lines.append(f"v_add_u32 v{80+j}, v{80+j}, 1")
    return "\\n".join(lines)


def source(variants: dict) -> str:
    clob = ", ".join([f'"v{i}"' for i in range(88)] + [f'"s{40+i}"' for i in range(8)] + ['"scc"'])
    out = ["#include <hip/hip_runtime.h>"]
    for name, (kind, counts) in variants.items():
        out.append(f'''extern "C" __global__ void __launch_bounds__(512) {name}(float* out, int iters) {{
  for (int it = 0; it < iters; ++it) {{
    asm volatile("{_body(kind, counts)}" ::: {clob});
  }}
  if (threadIdx.x == 0 && iters < 0) out[blockIdx.x] = 0.f;
}}''')
    return "\n".join(out)


class Loop:
    def __init__(self, variants: dict):
        hip = _lib()
        src = source(variants)
        tag = hashlib.sha1(src.encode()).hexdigest()[:12]
        folder = Path(tempfile.gettempdir()) / f"mfma_fill_{tag}"
        folder.mkdir(exist_ok=True)
        hsaco = folder / "k.hsaco"
        if not hsaco.exists():
            (folder / "k.hip").write_text(src)
            hipcc = os.environ.get("HIPCC", "hipcc")
            subprocess.run([hipcc, "--genco", "-O3", "--offload-arch=gfx950", str(folder / "k.hip"), "-o",
                            str(hsaco)], check=True)
        self.module = ctypes.c_void_p()
        assert hip.hipModuleLoad(ctypes.byref(self.module), str(hsaco).encode()) == 0
        self.fns = {}
        for name in variants:
            f = ctypes.c_void_p()
            assert hip.hipModuleGetFunction(ctypes.byref(f), self.module, name.encode()) == 0
            self.fns[name] = f
        self.out = torch.zeros(GRID, device="cuda")
        self._ptr = ctypes.c_void_p(self.out.data_ptr())
        self._iters = ctypes.c_int(ITERS)
        self._args = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.byref(self._ptr), ctypes.c_void_p),
                                           ctypes.cast(ctypes.byref(self._iters), ctypes.c_void_p))

    def launcher(self, name: str, block: int = BLOCK):
        """block 256: one wave per SIMD; 512: two."""
        hip, f = _hip, self.fns[name]

        def call():
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            err = hip.hipModuleLaunchKernel(f, GRID, 1, 1, block, 1, 1, 0, stream, self._args, None)
            assert err == 0, err
        return call
