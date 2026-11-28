"""A HIP source compiled to a code object with hipcc and launched on torch's current stream (graph-capturable)."""
import ctypes
import subprocess
from pathlib import Path

import torch


def _hip():
    torch.zeros(1, device="cuda")
    for line in open("/proc/self/maps"):
        if "libamdhip64.so" in line:
            return ctypes.CDLL(line.split()[-1])  # the runtime torch itself uses
    return ctypes.CDLL("libamdhip64.so")


class Long(int):
    """An int passed as a 64-bit argument."""


class Module:
    def __init__(self, source: Path, defines: tuple[str, ...] = ()):
        source = Path(source)
        build = source.parent / "build"
        build.mkdir(exist_ok=True)
        tag = "_".join(d.replace("=", "") for d in defines)
        self.hsaco = build / f"{source.stem}{('_' + tag) if tag else ''}.hsaco"
        flags = [f"-D{d}" for d in defines]
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "--genco", *flags, str(source), "-o", str(self.hsaco)],
                       check=True, capture_output=True)
        self.lib = _hip()
        self.module = ctypes.c_void_p()
        assert self.lib.hipModuleLoad(ctypes.byref(self.module), str(self.hsaco).encode()) == 0
        self.functions = {}

    def function(self, name: str):
        if name not in self.functions:
            f = ctypes.c_void_p()
            assert self.lib.hipModuleGetFunction(ctypes.byref(f), self.module, name.encode()) == 0, name
            self.functions[name] = f
        return self.functions[name]

    def launcher(self, name: str, grid: int, block: int, *args, shared: int = 0):
        """A function of no arguments that launches ``name`` on torch's current stream. args: tensors or ints."""
        f = self.function(name)
        held = []
        for a in args:
            if isinstance(a, torch.Tensor):
                held.append(ctypes.c_void_p(a.data_ptr()))
            else:
                held.append(ctypes.c_longlong(a) if isinstance(a, Long) else ctypes.c_int(a))
        params = (ctypes.c_void_p * len(held))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in held])

        def launch():
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            err = self.lib.hipModuleLaunchKernel(f, grid, 1, 1, block, 1, 1, shared, stream, params, None)
            assert err == 0, err
        launch._keep = (held, params, args)
        return launch
