"""Build a HIP device source (optionally edited at the LLVM IR level) into a code object, read its ISA, launch it.

Used by the checks of this folder: the statements under test are about what the compiler does around inline asm,
so the readings are wrong-output counts and ISA facts, not times. No GPU timing is done here."""
import ctypes
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

LLVM = Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "llvm" / "bin"
_hip = None


def _lib():
    global _hip
    if _hip is None:
        import torch  # noqa: F401  (the HIP runtime and its context come up with torch)
        torch.zeros(1, device="cuda")
        _hip = ctypes.CDLL("libamdhip64.so")
    return _hip


def build(source: str, edit=None, tag="k", opt="-O3"):
    """Device source -> (hsaco path, ISA text, LLVM IR text). ``edit(ir) -> ir`` changes the IR before codegen."""
    work = Path(tempfile.mkdtemp(prefix=f"hipmicro_{tag}_"))
    (work / "k.hip").write_text(source)
    def run(*a):
        done = subprocess.run([str(x) for x in a], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"{a[0]} failed:\n{done.stderr[-3000:]}")
    run(LLVM / "clang++", "-x", "hip", "--offload-arch=gfx950", "--cuda-device-only", opt, "-emit-llvm", "-S",
        "--rocm-path=/opt/rocm", work / "k.hip", "-o", work / "k.ll")
    ir = (work / "k.ll").read_text()
    if edit is not None:
        ir = edit(ir)
        (work / "k.ll").write_text(ir)
    target = ["-target", "amdgcn-amd-amdhsa", "-mcpu=gfx950", opt]
    run(LLVM / "clang", *target, "-c", work / "k.ll", "-o", work / "k.o")
    run(LLVM / "ld.lld", "-shared", work / "k.o", "-o", work / "k.hsaco")
    run(LLVM / "clang", *target, "-S", work / "k.ll", "-o", work / "k.s")
    return str(work / "k.hsaco"), (work / "k.s").read_text(), ir


def meta(isa: str, field: str) -> int:
    m = re.search(rf"\.{field}:\s+(\d+)", isa)
    return int(m.group(1)) if m else -1


class Kernel:
    def __init__(self, hsaco: str, name: str):
        hip = _lib()
        self.module = ctypes.c_void_p()
        assert hip.hipModuleLoad(ctypes.byref(self.module), hsaco.encode()) == 0, "hipModuleLoad"
        self.fn = ctypes.c_void_p()
        assert hip.hipModuleGetFunction(ctypes.byref(self.fn), self.module, name.encode()) == 0, "getFunction"

    def launcher(self, grid, block, *args, shared=0):
        """A function of no arguments that launches on torch's current stream without synchronizing (so a CUDA
        graph can capture it, as kbcheck's timer does). The argument buffer is kept alive by the closure."""
        import torch
        blob = self._pack(args)
        buf = ctypes.create_string_buffer(blob, len(blob))
        size = ctypes.c_size_t(len(blob))
        extra = (ctypes.c_void_p * 5)(1, ctypes.cast(buf, ctypes.c_void_p), 2,
                                      ctypes.cast(ctypes.pointer(size), ctypes.c_void_p), 3)
        g = (grid, 1, 1) if isinstance(grid, int) else grid
        b = (block, 1, 1) if isinstance(block, int) else block
        keep = (buf, size, extra, args)

        def launch():
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            rc = _lib().hipModuleLaunchKernel(self.fn, *g, *b, shared, stream, None, keep[2])
            assert rc == 0, f"launch {rc}"
        return launch

    @staticmethod
    def _pack(args):
        blob = b""
        for a in args:
            if isinstance(a, tuple):
                fmt, v = a
                size = struct.calcsize(fmt)
                blob += b"\0" * ((-len(blob)) % size) + struct.pack(fmt, v)
            else:
                blob += b"\0" * ((-len(blob)) % 8) + struct.pack("Q", a.data_ptr())
        return blob + b"\0" * ((-len(blob)) % 8)

    def __call__(self, grid, block, *args, shared=0):
        """args: torch tensors (passed as pointers) or ('i', int) / ('I', uint)."""
        import torch
        blob = b""
        for a in args:
            if isinstance(a, tuple):
                fmt, v = a
                size = struct.calcsize(fmt)
                blob += b"\0" * ((-len(blob)) % size) + struct.pack(fmt, v)
            else:
                blob += b"\0" * ((-len(blob)) % 8) + struct.pack("Q", a.data_ptr())
        blob += b"\0" * ((-len(blob)) % 8)
        buf = ctypes.create_string_buffer(blob, len(blob))
        size = ctypes.c_size_t(len(blob))
        extra = (ctypes.c_void_p * 5)(1, ctypes.cast(buf, ctypes.c_void_p), 2,
                                      ctypes.cast(ctypes.pointer(size), ctypes.c_void_p), 3)
        g = (grid, 1, 1) if isinstance(grid, int) else grid
        b = (block, 1, 1) if isinstance(block, int) else block
        torch.cuda.synchronize()
        rc = _lib().hipModuleLaunchKernel(self.fn, *g, *b, shared, None, None, extra)
        assert rc == 0, f"launch {rc}"
        return _lib().hipDeviceSynchronize()
