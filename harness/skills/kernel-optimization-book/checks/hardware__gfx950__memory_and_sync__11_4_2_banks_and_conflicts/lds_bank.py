"""Build lds_bank.hip with hipcc into a code object and launch it with hipModuleLaunchKernel on torch's stream
(capturable in a HIP graph, which is how kbcheck's ruler reads it)."""
import ctypes, hashlib, os, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPS = {"ds_read_b32": 0, "ds_write_b32": 1, "ds_read_b64": 2, "ds_write_b64": 3}
PATS = {"l": 0, "2l": 1, "4l": 2, "32l": 3, "64l": 4, "32l+(l>>1)": 5, "32l+(l&31)": 6, "16l": 7, "0": 8}
_hip = ctypes.CDLL("libamdhip64.so")
_fn = None


def _build():
    src = (HERE / "lds_bank.hip").read_bytes()
    out = Path(tempfile.gettempdir()) / f"lds_bank_{hashlib.sha1(src).hexdigest()[:12]}.hsaco"
    if not out.exists():
        subprocess.check_call(["hipcc", "--genco", "--offload-arch=gfx950", "-O3", "-o", str(out),
                               str(HERE / "lds_bank.hip")])
    return out


def _function():
    global _fn
    if _fn is None:
        import torch
        torch.cuda.init(); torch.zeros(1, device="cuda")
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        assert _hip.hipModuleLoad(ctypes.byref(mod), str(_build()).encode()) == 0
        assert _hip.hipModuleGetFunction(ctypes.byref(fn), mod, b"lds_bank") == 0
        _fn = fn
    return _fn


def launcher(op, pat, iters=256, blocks=1024, threads=256):
    import torch
    fn = _function()
    out = torch.zeros(blocks * threads, dtype=torch.int32, device="cuda")
    args = [ctypes.c_int(OPS[op]), ctypes.c_int(PATS[pat]), ctypes.c_int(iters), ctypes.c_void_p(out.data_ptr())]
    ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])

    def call():
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        rc = _hip.hipModuleLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, ptrs, None)
        assert rc == 0, rc
    call._keep = (args, ptrs, out)
    return call
