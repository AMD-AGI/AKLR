"""Launches hand-off arms (handoff/loop.cpp) REPS times each for rocprofv3 --pmc; argv: hsaco steps blocks arm..."""
import ctypes
import sys

import torch

hsaco, steps, blocks, arms = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
REPS = 5
torch.zeros(1, device="cuda")
lib = next(ctypes.CDLL(l.split()[-1]) for l in open("/proc/self/maps") if "libamdhip64.so" in l)
mod = ctypes.c_void_p()
assert lib.hipModuleLoad(ctypes.byref(mod), hsaco.encode()) == 0
g = torch.Generator().manual_seed(0)
inp = torch.randint(-2, 3, (1216 * 8,), generator=g).to(torch.bfloat16).view(torch.int32).cuda()
out = torch.zeros(blocks * 256 * 4, device="cuda")
in_p, out_p, st = ctypes.c_void_p(inp.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(steps)
params = (ctypes.c_void_p * 3)(ctypes.addressof(in_p), ctypes.addressof(out_p), ctypes.addressof(st))
for a in arms:
    f = ctypes.c_void_p()
    assert lib.hipModuleGetFunction(ctypes.byref(f), mod, a.encode()) == 0
    for _ in range(REPS):
        assert lib.hipModuleLaunchKernel(f, blocks, 1, 1, 256, 1, 1, 0, None, params, None) == 0
        torch.cuda.synchronize()
