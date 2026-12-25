# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Has a kernel's entry compile what it does when serving, on a machine without a GPU, and launch nothing: it
is called with tensors that are on cuda:0 to it and have no data. For a process of its own, as what a GPU
would be asked is replaced for good.
"""

import contextlib
import os
import sys
import types
from collections.abc import Callable
from typing import Any

import torch
from torch._subclasses import fake_tensor
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensor,
    FakeTensorMode,
)

from aklr.core.platform.device import Arch

COMPUTE_UNITS = {Arch.GFX942: 304, Arch.GFX950: 256}  # of each Machine of the arch


def use_fake_gpu(language: str, arch: Arch) -> None:
    """Has torch, and the language, answer as on a GPU of the arch."""
    properties = types.SimpleNamespace(multi_processor_count=COMPUTE_UNITS[arch], gcnArchName=str(arch))
    replaced: dict[str, Callable[..., Any]] = {
        "current_device": lambda: 0,
        "current_stream": lambda device=None: types.SimpleNamespace(cuda_stream=0),
        "device": lambda device: contextlib.nullcontext(),
        "get_device_properties": lambda device=None: properties,
        "synchronize": lambda device=None: None,
        "_lazy_init": lambda: None,
    }
    for name, answer in replaced.items():
        setattr(torch.cuda, name, answer)
    torch._C._cuda_getCurrentRawStream = lambda device: 0
    fake_tensor.init_gpu_context = lambda device: None
    storage_address = torch.UntypedStorage.data_ptr
    torch.UntypedStorage.data_ptr = lambda storage: (
        _address(storage) if storage.device.type == "meta" else storage_address(storage)
    )
    FakeTensor.data_ptr = lambda tensor: (
        _address(tensor.untyped_storage()) + tensor.storage_offset() * tensor.element_size()
    )
    if language == "triton":
        set_triton_driver(arch)
    else:
        _set_flydsl_compile()


def call_without_data(entry: Callable[..., Any], inputs: dict[str, Any]) -> None:
    """Calls the entry with inputs as they would be on a GPU, without their data. Raises where it reads a
    tensor's values, also where it catches what that raises: another version may then be compiled.
    """
    mode = _Mode()
    storages: dict[int, torch.UntypedStorage] = {}  # those in place of the inputs', by the inputs'
    # what the mode notes is raised below: these two cannot be passed on to the process that waits
    with contextlib.suppress(DataDependentOutputException, DynamicOutputShapeException), mode:
        entry(**{name: _without_data(value, mode, storages) for name, value in inputs.items()})
    if mode.read is not None:
        raise RuntimeError(f"the entry reads a tensor's values, by {mode.read}")


class _Mode(FakeTensorMode):
    """Notes the first op that needed a tensor's values."""

    read: str | None = None

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        try:
            return super().__torch_dispatch__(func, types, args, kwargs)
        except (DataDependentOutputException, DynamicOutputShapeException):
            self.read = self.read or str(func)
            raise


def _without_data(value: Any, mode: FakeTensorMode, storages: dict[int, torch.UntypedStorage]) -> Any:
    """A tensor as it would be on a GPU: with its shape, strides and offset, on the storage it shares."""
    if isinstance(value, list | tuple):
        return type(value)(_without_data(item, mode, storages) for item in value)
    if not isinstance(value, torch.Tensor):
        return value
    storage = value.untyped_storage()
    if storage._cdata not in storages:
        storages[storage._cdata] = torch.UntypedStorage(storage.nbytes(), device="meta")
    tensor = torch.empty(0, dtype=value.dtype, device="meta")
    tensor.set_(storages[storage._cdata], value.storage_offset(), value.shape, value.stride())
    return FakeTensor(mode, tensor, torch.device("cuda", 0))


def _address(storage: torch.UntypedStorage) -> int:
    """An address for a storage without data: its own, aligned as a GPU's are."""
    return storage._cdata * 256


def set_triton_driver(arch: str) -> None:
    """Gives Triton a driver for the arch that asks no GPU: what a kernel launches is compiled as when
    serving, and neither loaded nor launched.
    """
    from triton.backends.amd.driver import HIPDriver
    from triton.backends.compiler import GPUTarget
    from triton.runtime.driver import driver

    class CompilingDriver(HIPDriver):
        def __init__(self) -> None:
            self.utils = types.SimpleNamespace(  # in place of HIPUtils, which loads the HIP runtime
                get_device_properties=lambda device: {"max_shared_mem": sys.maxsize},
                # module, function, registers, spills, most threads
                load_binary=lambda *binary: (None, None, 0, 0, sys.maxsize),
                unload_module=lambda module: None,
            )
            self.launcher_cls = lambda source, metadata: lambda *launch: None

        def get_current_target(self) -> GPUTarget:
            return GPUTarget("hip", str(arch), 64)

        def get_current_device(self) -> int:
            return 0

        def get_current_stream(self, device: int) -> int:
            return 0

    driver.set_active(CompilingDriver())


def _set_flydsl_compile() -> None:
    """Has FlyDSL launch nothing, and flyc.compile return a function that does nothing, not None."""
    from flydsl.compiler.jit_function import CompileCallable

    os.environ["COMPILE_ONLY"] = "1"
    original_call = CompileCallable.__call__

    def call(compiler: Any, *args: Any, **kwargs: Any) -> Any:
        compiled = original_call(compiler, *args, **kwargs)
        return (lambda *launch: None) if compiled is None else compiled

    CompileCallable.__call__ = call
