"""m0probe.hip compiled with hipcc to a code object and launched with dynamic LDS through the HIP runtime torch uses."""
import ctypes
import subprocess
from pathlib import Path

import torch


def _hip():
    torch.zeros(1, device="cuda")
    for line in open("/proc/self/maps"):
        if "libamdhip64.so" in line:
            return ctypes.CDLL(line.split()[-1])
    return ctypes.CDLL("libamdhip64.so")


class Probe:
    def __init__(self, source: Path):
        build = Path(source).parent / "build"
        build.mkdir(exist_ok=True)
        hsaco = build / (Path(source).stem + ".hsaco")
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "--genco", str(source), "-o", str(hsaco)],
                       check=True, capture_output=True)
        self.lib = _hip()
        self.module, self.f = ctypes.c_void_p(), ctypes.c_void_p()
        assert self.lib.hipModuleLoad(ctypes.byref(self.module), str(hsaco).encode()) == 0
        assert self.lib.hipModuleGetFunction(ctypes.byref(self.f), self.module, b"probe") == 0
        self.lib.hipFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]

    def __call__(self, form, m0, base, alloc, fill, grid=1):
        out = torch.full((grid, 512), 0xDEADBEEF - 2**32, dtype=torch.int32, device="cuda")
        args = [ctypes.c_void_p(out.data_ptr()), ctypes.c_int(form), ctypes.c_int(m0 - 2**32 if m0 >= 2**31 else m0),
                ctypes.c_int(base), ctypes.c_int(fill)]
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        err = self.lib.hipModuleLaunchKernel(self.f, grid, 1, 1, 64, 1, 1, alloc, stream, params, None)
        assert err == 0, err
        torch.cuda.synchronize()
        u = out.cpu().numpy().view("uint32").reshape(grid, 2, 64, 4)
        return u[:, 0], u[:, 1]  # returned data, LDS read back with M0 = -1; [wg, lane, dword]


class Neighbours:
    """The `neighbours` kernel of m0probe.hip (needs Probe's module loaded)."""

    def __init__(self, probe: Probe):
        self.lib, self.f = probe.lib, ctypes.c_void_p()
        assert self.lib.hipModuleGetFunction(ctypes.byref(self.f), probe.module, b"neighbours") == 0

    def __call__(self, base, do_write, grid):
        out = torch.zeros(grid * 64, dtype=torch.int32, device="cuda")
        counters = torch.zeros(2, dtype=torch.int32, device="cuda")
        args = [ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(counters.data_ptr()), ctypes.c_int(base),
                ctypes.c_int(do_write)]
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        assert self.lib.hipModuleLaunchKernel(self.f, grid, 1, 1, 64, 1, 1, 4096, stream, params, None) == 0
        torch.cuda.synchronize()
        return out.cpu().numpy().reshape(grid, 64).sum(1)  # foreign dwords per workgroup
