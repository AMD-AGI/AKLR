# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any, Final
from unittest import mock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_map_only

from aklr.core.platform.device import DeviceTarget

__all__ = ["NeedsGpu", "gpu_host"]

_COMPUTE_UNITS: Final = {"MI300X": 304, "MI325X": 304, "MI350X": 256, "MI355X": 256}
_CPU: Final = torch.device("cpu")
_DEVICE_OF_A_TENSOR: Final = torch.Tensor.device
_READS: Final = (torch.Tensor.tolist, torch.Tensor.item, torch.Tensor.__bool__, torch.Tensor.__int__)


class NeedsGpu(Exception):
    """Host code read what only a GPU computes: what it goes on to compile is unknown."""


class _WithoutGpu(TorchFunctionMode):
    """Torch calls that need a GPU: memory is the CPU's, and a call that launches a kernel is left out:
    of a custom op that writes tensors, or of an op writing floats into ``out``. Reading the integers such a
    custom op would have written, a plan or a count, raises :class:`NeedsGpu`."""

    def __init__(self) -> None:
        super().__init__()
        self._unwritten: dict[int, tuple[torch.Tensor, str]] = {}  # by storage, which the tensor keeps alive

    def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        if isinstance(func, torch._ops.OpOverloadPacket):
            func = getattr(func, func.overloads()[0])
        if func is torch.device:  # host code goes on to ask about the device it names
            return func(*args, **kwargs)
        if func is torch.Tensor.pin_memory:
            return args[0]
        if func in _READS and (unwritten := self._unwritten.get(args[0].untyped_storage()._cdata)):
            raise NeedsGpu(f"the host reads what {unwritten[1]} writes")
        if self._launches(func):
            self._leave_unwritten(func, args, kwargs)
            return self._unwritten_answer(func, args, kwargs)
        out = kwargs.get("out")
        if isinstance(out, torch.Tensor) and out.is_floating_point():
            return out
        placed = {name: self._placed(value) for name, value in kwargs.items() if name != "pin_memory"}
        if isinstance(placed.get("device"), int):
            placed["device"] = _CPU
        return func(*map(self._placed, args), **placed)

    @staticmethod
    def _launches(func: Any) -> bool:
        return (
            isinstance(func, torch._ops.OpOverload) and func.namespace != "aten" and func._schema.is_mutable
        )

    def _leave_unwritten(self, func: torch._ops.OpOverload, args: Any, kwargs: Any) -> None:
        names = [argument.name for argument in func._schema.arguments]
        given = dict(zip(names, args, strict=False)) | kwargs
        for argument in func._schema.arguments:
            tensor = given.get(argument.name)
            if argument.is_write and isinstance(tensor, torch.Tensor) and not tensor.is_floating_point():
                self._unwritten[tensor.untyped_storage()._cdata] = (tensor, str(func))

    @staticmethod
    def _unwritten_answer(func: torch._ops.OpOverload, args: Any, kwargs: Any) -> Any:
        if not func._schema.returns:
            return None
        # fake tensors are made of what torch says of a tensor's device
        with (
            mock.patch.object(torch.Tensor, "device", _DEVICE_OF_A_TENSOR),
            FakeTensorMode(allow_non_fake_inputs=True),
        ):
            answer = func(*args, **kwargs)
        return tree_map_only(torch.Tensor, lambda fake: torch.empty(fake.shape, dtype=fake.dtype), answer)

    @staticmethod
    def _placed(value: Any) -> Any:
        is_gpu = isinstance(value, (str, torch.device)) and str(value).startswith("cuda")
        return _CPU if is_gpu else value


@contextmanager
def gpu_host(target: DeviceTarget) -> Iterator[None]:
    """``torch.cuda`` answers host code as on a machine whose one GPU is ``target``. Tensors stay on the
    CPU, their values real, and say they are the GPU's."""
    if target.hardware not in _COMPUTE_UNITS:
        raise ValueError(f"the compute units of {target} are unknown")
    properties = SimpleNamespace(
        name=f"AMD Instinct {target.hardware}",
        gcnArchName=target.arch,
        major=int(target.arch[3:-2]),
        minor=int(target.arch[-2]),
        multi_processor_count=_COMPUTE_UNITS[target.hardware],
    )
    stream = SimpleNamespace(cuda_stream=0)
    answers = {
        "current_device": lambda: 0,
        "current_stream": lambda device=None: stream,
        "device": lambda device: nullcontext(),
        "device_count": lambda: 1,
        "get_device_properties": lambda device=None: properties,
        "is_available": lambda: True,
        "is_current_stream_capturing": lambda: False,
        "synchronize": lambda device=None: None,
    }
    with ExitStack() as patches:
        for name, answer in answers.items():
            patches.enter_context(mock.patch.object(torch.cuda, name, answer))
        # absent from a CPU build of torch
        patches.enter_context(
            mock.patch.object(torch._C, "_cuda_getCurrentRawStream", lambda device=0: 0, create=True)
        )
        patches.enter_context(mock.patch.object(torch.Tensor, "is_cuda", property(lambda _: True)))
        patches.enter_context(
            mock.patch.object(torch.Tensor, "device", property(lambda _: torch.device("cuda", 0)))
        )
        patches.enter_context(mock.patch.dict(DeviceTarget._target_by_device_idx, {0: target}, clear=True))
        # with these aiter and FlyDSL answer the arch without asking rocminfo
        architecture = {"GPU_ARCHS": target.arch, "AITER_AOT_REPLAY": "1", "FLYDSL_GPU_ARCH": target.arch}
        patches.enter_context(mock.patch.dict(os.environ, architecture))
        without_gpu, empty = patches.enter_context(_WithoutGpu()), torch.empty
        # a custom op's own body runs outside the mode
        patches.enter_context(
            mock.patch.object(
                torch,
                "empty",
                lambda *args, **kwargs: without_gpu.__torch_function__(empty, (), args, kwargs),
            )
        )
        yield
