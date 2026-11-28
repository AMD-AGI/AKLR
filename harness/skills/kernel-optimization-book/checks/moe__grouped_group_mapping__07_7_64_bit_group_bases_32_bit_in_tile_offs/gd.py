"""Builds grouped_desc.hip (beside this file) with hipcc and exposes its launchers through ctypes."""
import ctypes, hashlib, os, subprocess, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "grouped_desc.hip"


def lib():
    digest = hashlib.sha1(SRC.read_bytes()).hexdigest()[:12]
    so = Path(tempfile.gettempdir()) / f"kbcheck_grouped_desc_{digest}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-shared", "-fPIC", str(SRC), "-o", str(tmp)], check=True)
        os.replace(tmp, so)
    L = ctypes.CDLL(str(so))
    u64, u32, i32, vp = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p
    L.launch_fill.argtypes = [vp, u64, u32]
    L.launch_scan.argtypes = [vp, vp, i32, u32, i32, i32, vp, vp]
    L.launch_empty.argtypes = [vp, u64, i32, i32, u32, i32, vp, vp]
    return L
