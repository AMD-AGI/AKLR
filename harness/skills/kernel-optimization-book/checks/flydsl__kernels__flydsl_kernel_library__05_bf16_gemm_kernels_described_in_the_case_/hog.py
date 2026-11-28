"""Launch `hog` (hog.hip) on a side stream: G workgroups that each hold a whole CU's LDS for a set time, so a
kernel launched right after on another stream gets only 256 - G CUs until they end. Built with hipcc at first
use into a temporary folder; loaded into the process's own HIP runtime (the one torch uses)."""
import ctypes
import glob
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
_FN = None
_HIP = None


def _hip():
    global _HIP
    if _HIP is None:
        for name in ("libamdhip64.so.7", "libamdhip64.so"):
            try:
                _HIP = ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)  # the one torch has loaded already
                break
            except OSError:
                continue
    return _HIP


def _function():
    global _FN
    if _FN is None:
        import torch

        torch.cuda.init()
        out = Path(tempfile.mkdtemp(prefix="hog_")) / "hog.hsaco"
        subprocess.run(["hipcc", "--genco", "--offload-arch=gfx950", "-O2", str(HERE / "hog.hip"), "-o", str(out)],
                       check=True)
        hip = _hip()
        module = ctypes.c_void_p()
        assert hip.hipModuleLoad(ctypes.byref(module), str(out).encode()) == 0
        fn = ctypes.c_void_p()
        assert hip.hipModuleGetFunction(ctypes.byref(fn), module, b"hog") == 0
        _FN = fn
    return _FN


def launch(stream, workgroups: int, milliseconds: float):
    """Queue `workgroups` hogs of `milliseconds` on a torch stream."""
    fn = _function()
    ticks = ctypes.c_uint64(int(milliseconds * 100_000))  # s_memrealtime runs at 100 MHz
    sink = ctypes.c_void_p(0)
    args = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.pointer(ticks), ctypes.c_void_p),
                                 ctypes.cast(ctypes.pointer(sink), ctypes.c_void_p))
    rc = _hip().hipModuleLaunchKernel(fn, workgroups, 1, 1, 64, 1, 1, 0, ctypes.c_void_p(stream.cuda_stream),
                                      args, None)
    assert rc == 0, rc
