# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A code object, which an asm kernel's assembly is assembled into, in the HIP runtime torch uses."""

import ctypes
import functools
import os
from collections.abc import Sequence

import torch

# hipModuleLaunchKernel's extra: the kernel's arguments as one buffer, laid out as the assembly reads them
_BUFFER_POINTER, _BUFFER_SIZE, _END = 1, 2, 3


class CodeObject:
    """The kernels of one code object, launched by their names on the current device. It is loaded onto a
    device when a kernel is first launched there.
    """

    def __init__(self, code: bytes, argument_sizes: dict[str, int]) -> None:
        self._code = code  # the runtime reads it for as long as the modules loaded from it are used
        self._argument_sizes = argument_sizes  # the bytes of arguments each kernel takes, by its name
        self._modules: dict[int, ctypes.c_void_p] = {}  # by the device's index
        self._functions: dict[tuple[int, str], ctypes.c_void_p] = {}  # by the device's index and the name

    def launch(self, name: str, grid: Sequence[int], block: Sequence[int], arguments: bytes) -> None:
        """Launches the kernel name on the current device's current stream. grid is the number of
        workgroups and block the threads of a workgroup, each in one to three dimensions. arguments is the
        kernel's argument buffer, laid out as the assembly reads it. It must be of the size the assembly
        declares: the runtime reads that many bytes, whatever it is given.
        """
        size = self._argument_sizes.get(name)
        if size is None:
            raise ValueError(f"no kernel {name} in the code object: it has {', '.join(self._argument_sizes)}")
        if len(arguments) != size:
            raise ValueError(f"{name} takes {size} bytes of arguments, {len(arguments)} are given")
        index = torch.cuda.current_device()
        function = self._functions.get((index, name))
        if function is None:
            function = self._functions[index, name] = self._function(index, name)
        buffer = ctypes.create_string_buffer(arguments, size)
        buffer_size = ctypes.c_size_t(size)
        extra = (ctypes.c_void_p * 5)(
            _BUFFER_POINTER, ctypes.addressof(buffer), _BUFFER_SIZE, ctypes.addressof(buffer_size), _END
        )
        stream = torch.cuda.current_stream(index).cuda_stream
        grid_xyz, block_xyz = (*grid, 1, 1)[:3], (*block, 1, 1)[:3]
        launched = _hip().hipModuleLaunchKernel(function, *grid_xyz, *block_xyz, 0, stream, None, extra)
        _check(launched, f"launching {name}")

    def _function(self, index: int, name: str) -> ctypes.c_void_p:
        if index not in self._modules:
            module = ctypes.c_void_p()
            with torch.cuda.device(index):
                _check(_hip().hipModuleLoadData(ctypes.byref(module), self._code), "loading a code object")
            self._modules[index] = module
        function = ctypes.c_void_p()
        _check(
            _hip().hipModuleGetFunction(ctypes.byref(function), self._modules[index], name.encode()),
            f"finding the kernel {name} in its code object",
        )
        return function


@functools.cache
def _hip() -> ctypes.CDLL:
    """The HIP runtime torch has loaded. Another copy of the library would be another runtime, which
    knows nothing of torch's streams.
    """
    # Found among what the process has mapped: a wheel may ship it under another name, libamdhip64-<hash>.so.
    with open("/proc/self/maps", encoding="utf-8") as maps:
        mapped = {line.split(maxsplit=5)[-1].strip() for line in maps if "libamdhip64" in line}
    paths = sorted(path for path in mapped if os.path.basename(path).startswith("libamdhip64"))
    if not paths:
        raise RuntimeError("torch has not loaded the HIP runtime (libamdhip64): is a GPU in use?")
    hip = ctypes.CDLL(paths[0], mode=os.RTLD_NOLOAD)
    hip.hipGetErrorString.restype = ctypes.c_char_p
    hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,
        *[ctypes.c_uint] * 7,  # the grid's and the block's three sizes, the dynamic shared memory
        ctypes.c_void_p,  # the stream
        ctypes.c_void_p,  # the arguments one by one, not used
        ctypes.c_void_p,  # extra
    ]
    return hip


def _check(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"{what}: {_hip().hipGetErrorString(status).decode()}")
