# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The process that aot runs on each emulated GPU: calls the entry of a triton or flydsl code as serving does,
so that the language compiles into its cache what the entry launches, and launches none of it.
"""

import contextlib
import math
import os
import pickle
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map_only

from aklr.core.kernel import Kernel
from aklr.core.kernel.build import BUILDERS
from aklr.core.operator import DistOperator, Operator, Workload
from aklr.core.operator.operator import tensor_key

_LARGE = 2**24  # elements: a weight or a cache, not what an initializer goes by


def main() -> None:
    """The code's directory is the argument. In calls.pkl there: its kernels, each with its operator and the
    workloads to call it with, all of as many GPUs as there are of this process.
    """
    directory = Path(sys.argv[1])
    calls: list[tuple[Kernel, type[Operator], list[Workload]]] = pickle.loads(
        (directory / "calls.pkl").read_bytes()
    )
    code, operator, _ = calls[0]
    torch.cuda.init()  # first: once asked how many GPUs there are, torch does not find the emulated ones
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    several_gpus = issubclass(operator, DistOperator)
    if several_gpus:
        torch.distributed.init_process_group("gloo")  # RCCL does not run on the emulated GPUs of ROCm 7.16
    for language in {code.language, *code.requires} & {"triton", "flydsl"}:  # a kernel may use both
        _launch_nothing(language)
    entry = BUILDERS[code.language].load(code, directory)
    without_values = FakeTensorMode(allow_non_fake_inputs=True)  # one: an initializer may keep a tensor
    called = set()  # what each call made was with, the values of its tensors left out
    for _, operator, workloads in calls:
        for workload in workloads:
            try:
                groups = _inputs(operator, workload, without_values)
            except NotImplementedError:
                if workload.traces:
                    raise
                continue  # one size of a range: this initializer makes the sizes of the traces alone
            for inputs in groups:
                storages: dict[int, torch.UntypedStorage] = {}
                on_gpu = {name: _on_gpu(value, storages) for name, value in inputs.items()}
                key = tuple(
                    tensor_key(leaf) if isinstance(leaf, torch.Tensor) else leaf
                    for leaf in tree_leaves(on_gpu)
                )
                if key in called:  # it compiles the same: the tensors' values choose no version
                    continue
                called.add(key)
                if several_gpus:  # they tell each other values, such as addresses
                    with torch.no_grad():
                        entry(**on_gpu)
                    continue
                no_values = _NoValues()
                with torch.no_grad(), no_values:
                    entry(**on_gpu)
                if no_values.first_read is not None:
                    raise RuntimeError(f"the entry reads a tensor's values, by {no_values.first_read}")


def _inputs(
    operator: type[Operator], workload: Workload, without_values: FakeTensorMode
) -> list[dict[str, Any]]:
    """The workload's test inputs, on the CPU, with as few of their values as the initializer can do with:
    drawing the weights of a MoE takes longer than compiling. First none, then all but the large tensors'.
    """
    for left_out in (without_values, _NoLargeRandoms()):
        with contextlib.suppress(Exception), left_out:  # whatever else is wrong raises again below
            return operator.inputs_from_workload(workload, seed=0)
    return operator.inputs_from_workload(workload, seed=0)


class _NoLargeRandoms(TorchDispatchMode):
    """Has torch leave the memory of random tensors of _LARGE elements or more as it is. The smaller ones are
    drawn: an initializer may redraw one until it is as it has to be.
    """

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        name = func._schema.name
        if name in ("aten::normal_", "aten::uniform_") and args[0].numel() >= _LARGE:
            return args[0]
        if name in ("aten::randn", "aten::rand") and math.prod(args[0]) >= _LARGE:
            return torch.empty(*args, **{key: value for key, value in kwargs.items() if key != "generator"})
        return func(*args, **kwargs)


def _launch_nothing(language: str) -> None:
    """Has the language compile what is launched, and not launch it: emulated, that takes minutes."""
    if language == "triton":
        from triton.runtime.driver import driver

        # not loaded either: module, function, registers, spills, most threads
        driver.active.utils.load_binary = lambda *binary: (None, None, 0, 0, sys.maxsize)
        driver.active.utils.unload_module = lambda module: None
        driver.active.launcher_cls = lambda source, metadata: lambda *launch: None
        return
    from flydsl.compiler.jit_function import CompileCallable, CompiledFunction

    os.environ["COMPILE_ONLY"] = "1"  # what flyc.compile returns launches all the same, or is None
    CompiledFunction.__call__ = lambda compiled, *launch, **named: None
    original_call = CompileCallable.__call__

    def call(compiler: Any, *args: Any, **kwargs: Any) -> Callable[..., Any]:
        """flyc.compile, giving a function that does nothing in place of None."""
        compiled = original_call(compiler, *args, **kwargs)
        return (lambda *launch: None) if compiled is None else compiled

    CompileCallable.__call__ = call


def _on_gpu(value: Any, storages: dict[int, torch.UntypedStorage]) -> Any:
    """A tensor on the GPU, with its shape, strides and offset, on the storage it shares, by the CPU's in
    storages. Its values are left out.
    """
    if isinstance(value, list | tuple):
        return type(value)(_on_gpu(item, storages) for item in value)
    if not isinstance(value, torch.Tensor):
        return value
    storage = value.untyped_storage()
    if storage._cdata not in storages:
        storages[storage._cdata] = torch.UntypedStorage(storage.nbytes(), device="cuda")
    tensor = torch.empty(0, dtype=value.dtype, device="cuda")
    tensor.set_(storages[storage._cdata], value.storage_offset(), value.shape, value.stride())
    tensor.__dict__.update(value.__dict__)  # its marks, which an entry may go by
    return tensor


class _NoValues(TorchDispatchMode):
    """For an entry whose tensors have no values. Has torch compute none on the GPU, which takes minutes
    emulated, and notes the first op that takes them to the CPU, or to a shape: another version may then be
    compiled.
    """

    def __init__(self) -> None:
        super().__init__()
        self.first_read: str | None = None
        self._shapes = FakeTensorMode(allow_non_fake_inputs=True)

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        if not _any_on("cuda", (args, kwargs)) or func.is_view:
            return func(*args, **kwargs)
        by_values = {torch.Tag.data_dependent_output, torch.Tag.dynamic_output_shape} & set(func.tags)
        if by_values or func.namespace != "aten" or _any_on("cpu", (args, kwargs)):
            result = func(*args, **kwargs)
        elif func._schema.is_mutable:  # in place, or into out
            return kwargs.get("out", args[0])
        else:
            with self._shapes:
                shapes = func(*args, **kwargs)
            result = tree_map_only(torch.Tensor, _empty_as, shapes)
        if self.first_read is None and (by_values or _any_on("cpu", result)):
            self.first_read = str(func)
        return result


def _empty_as(tensor: torch.Tensor) -> torch.Tensor:
    return torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device)


def _any_on(device: str, values: Any) -> bool:
    return any(isinstance(leaf, torch.Tensor) and leaf.device.type == device for leaf in tree_leaves(values))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # else HIP waits for what an entry launched by itself, as an aiter kernel: hours, emulated
