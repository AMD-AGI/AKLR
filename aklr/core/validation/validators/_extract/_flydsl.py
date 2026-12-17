# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import ctypes
import functools
import gc
import hashlib
import math
import operator
import os
import re
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aklr.core.validation.validators._extract._disassembly import assembly
from aklr.core.validation.validators._extract._extractor import IsaExtractor
from aklr.core.validation.validators._extract._launch import KernelLaunch, allocations

if TYPE_CHECKING:
    from aklr.core.contract.op import OpContract

__all__ = ["FlyDSLIsaExtractor"]

_LAUNCH = re.compile(
    r"gpu\.launch_func[^\n]*?@kernels::@(?P<kernel>\S+) blocks in \((?P<grid>[^)]*)\)"
    r" threads in \((?P<block>[^)]*)\)"
    r"(?:\s+dynamic_shared_memory_size (?P<shared>\S+))?\s+args\((?P<args>.*?)\)\s*(?:\{|loc|$)",
    re.MULTILINE,
)
_ARITH = re.compile(r"^\s*(%[\w.]+) = arith\.(\w+) (.*?) : (?:\S+ to )?(i\d+|index)\b", re.MULTILINE)
_IDENTITY = ("index_cast", "index_castui", "extsi", "extui", "trunci")
_BINARY = {
    "addi": operator.add,
    "subi": operator.sub,
    "muli": operator.mul,
    "divsi": lambda a, b: int(a / b),
    "divui": operator.floordiv,
    "floordivsi": operator.floordiv,
    "ceildivsi": lambda a, b: -(-a // b),
    "ceildivui": lambda a, b: -(-a // b),
    "remsi": lambda a, b: int(math.fmod(a, b)),
    "remui": operator.mod,
    "maxsi": max,
    "maxui": max,
    "minsi": min,
    "minui": min,
    "andi": operator.and_,
    "ori": operator.or_,
    "xori": operator.xor,
    "shli": operator.lshift,
    "shrsi": operator.rshift,
    "shrui": operator.rshift,
}


def _launcher_values(launcher: str, runtime: list[Any]) -> dict[str, int]:
    values: dict[str, int] = {}

    def value(token: str) -> int | None:
        if re.fullmatch(r"%arg\d+", token):
            argument = runtime[int(token[4:])]
            return argument if isinstance(argument, int) and not isinstance(argument, bool) else None
        return values.get(token)

    for name, op, operands_text, result_type in _ARITH.findall(launcher):
        bits = 64 if result_type == "index" else int(result_type[1:])
        operands = [o.strip() for o in operands_text.split(",")]
        if op == "constant":
            if re.fullmatch(r"-?\d+", operands[0]):
                values[name] = int(operands[0])
            continue
        inputs = [value(o) for o in operands]
        if None in inputs or (op.endswith("ui") and min(inputs) < 0):
            continue
        result = None
        if op in _IDENTITY and len(inputs) == 1:
            result = inputs[0]
        elif (
            op in _BINARY
            and len(inputs) == 2
            and not (op.startswith(("div", "floordiv", "ceildiv", "rem")) and inputs[1] == 0)
        ):
            result = _BINARY[op](*inputs)
        if result is not None and -(1 << (bits - 1)) <= result < 1 << (bits - 1):
            values[name] = result
    return values


def _launcher_ir(module: str, runtime: list[Any]) -> str:
    if "scf." not in module[module.rfind("func.func @") :]:
        return module

    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith
    from flydsl._mlir.passmanager import PassManager

    with ir.Context() as context, ir.Location.unknown():
        context.enable_multithreading(False)
        context.load_all_available_dialects()
        parsed = ir.Module.parse(module)
        (launcher,) = [op for op in parsed.body.operations if op.operation.name == "func.func"]
        with ir.InsertionPoint.at_block_begin(launcher.entry_block):
            for arg, value in zip(launcher.arguments, runtime, strict=False):
                if isinstance(value, int) and isinstance(arg.type, ir.IntegerType):
                    arg.replace_all_uses_with(arith.ConstantOp(arg.type, value).result)
        PassManager.parse("builtin.module(func.func(canonicalize))").run(parsed.operation)
        return str(launcher)


class FlyDSLIsaExtractor(IsaExtractor, name="flydsl"):
    LANGUAGE = "FlyDSL"
    CAPTURE_ONLY = True

    def __init__(self, schema_file: str, schema_path: str, directory: str, first: str, count: str) -> None:
        super().__init__(schema_file, schema_path, directory, first, count)
        self._calls: list[list[Any]] = []

    @staticmethod
    def environment(arch: str, directory: Path) -> dict[str, str]:
        return IsaExtractor.environment(arch, directory) | {
            "COMPILE_ONLY": "1",
            "ARCH": arch,
            "FLYDSL_GPU_ARCH": arch,
        }

    def _install(self, schema: OpContract) -> None:
        from flydsl._mlir import ir
        from flydsl.compiler import jit_function
        from flydsl.compiler.jit_function import Constexpr, JitFunction

        wrapped = JitFunction._compile_or_execute
        prepare = getattr(jit_function.MlirCompiler, "prepare", None)
        launchers: list[str] = []

        def capture(module: Any, **kwargs: Any) -> Any:
            launcher, config = prepare(module, **kwargs)
            launchers.append(launcher)
            return launcher, config

        if prepare is None:
            os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
        else:
            jit_function.MlirCompiler.prepare = staticmethod(capture)

        def bound_values(function: Any, own_args: Any, kwargs: Any) -> dict[str, Any]:
            bound = function._sig.bind(*own_args, **kwargs)
            bound.apply_defaults()
            return dict(bound.arguments)

        def launched(function: Any, own_args: Any, kwargs: Any) -> list[Any]:
            import torch

            values = bound_values(function, own_args, kwargs)
            runtime = [
                value
                for name, value in values.items()
                if not Constexpr.is_constexpr_annotation(function._sig.parameters[name].annotation)
            ]
            addresses = [
                pointer.value
                if isinstance(pointer := getattr(value, "pointer", None), ctypes.c_void_p)
                else None
                for value in runtime
            ]
            if not any(addresses):
                return [runtime, None, allocations(), self._pointer_ranges.copy()]
            live = [o for o in gc.get_objects() if isinstance(o, torch.Tensor) and o.numel()]
            pointed = [
                max((t for t in live if t.data_ptr() == address), key=lambda t: t.numel(), default=None)
                if address
                else None
                for address in addresses
            ]
            return [
                [value if tensor is None else tensor for value, tensor in zip(runtime, pointed, strict=True)],
                None,
                allocations(),
                self._pointer_ranges.copy(),
            ]

        def compile_launches(function: Any, own_args: Any, kwargs: Any) -> bool:
            values = tuple(bound_values(function, own_args, kwargs).values())
            live = any(jit_function._has_live_device_argument(value) for value in values)
            return not any(
                jit_function._is_compile_placeholder(value, allow_null_pointers=live) for value in values
            )

        def recording(function: Any, args: Any, kwargs: Any, **options: Any) -> Any:
            if ir.Context.current is not None:
                return wrapped(function, args, kwargs, **options)
            own_args = function._split_self(args)[1]
            record = launched(function, own_args, kwargs)
            modules: list[tuple[str, Path]] = []
            record[1] = modules
            launchers.clear()
            if prepare is None:
                function._mem_cache.clear()
            compiled = wrapped(function, args, kwargs, **options)
            _, artifact = function._last_compiled
            launcher = launchers[-1] if launchers else artifact.source_ir
            if not launcher:
                raise ValueError("the FlyDSL artifact has no launcher IR")
            modules.append((launcher, self._binary(artifact.ir)))
            if not options.get("return_compiled") or compile_launches(function, own_args, kwargs):
                self._calls.append(record)
            if not options.get("return_compiled"):
                return compiled

            def call(*call_args: Any, **call_kwargs: Any) -> Any:
                served = launched(function, call_args, call_kwargs)
                served[1] = modules
                self._calls.append(served)
                return None if compiled is None else compiled(*call_args, **call_kwargs)

            return call

        JitFunction._compile_or_execute = recording

    def _launches(self, tensors: dict[str, Any], mutable: set[str]) -> list[dict[str, Any]]:
        records = []
        for runtime, modules, allocated, ranges in self._calls:
            for module, isa_path in modules:
                for found in _LAUNCH.finditer(_launcher_ir(module, runtime)):
                    launch = functools.partial(
                        self._launch, found, isa_path, runtime, allocated, ranges, tensors, mutable
                    )
                    record = self._launch_fields(found["kernel"], isa_path, launch)
                    records.append(record)
                    if record.get("failure"):
                        self._remember_workspaces(found["args"], runtime)
        return records

    def _remember_workspaces(self, operands: str, runtime: list[Any]) -> None:
        for index in map(int, re.findall(r"%arg(\d+)\s*:", operands)):
            if index < len(runtime):
                value = runtime[index]
                if hasattr(value, "data_ptr"):
                    self._workspaces.add(value.data_ptr())
                elif isinstance(value, int):
                    self._workspaces.add(value)

    def _binary(self, compiled: str) -> Path:
        from flydsl._mlir import ir
        from flydsl._mlir.dialects import gpu

        with ir.Context():
            module = ir.Module.parse(compiled)
            (binary,) = [op for op in module.body.operations if op.operation.name == "gpu.binary"]
            elf = gpu.ObjectAttr(ir.ArrayAttr(binary.attributes["objects"])[0]).object
        self._directory.mkdir(parents=True, exist_ok=True)
        path = self._directory / f"{hashlib.sha256(elf).hexdigest()}.s"
        if not path.is_file():
            isa = assembly(elf)
            path.with_suffix(".hsaco").write_bytes(elf)
            path.write_text(isa, encoding="utf-8")
        return path

    def _launch(
        self,
        found: re.Match[str],
        isa_path: Path,
        runtime: list[Any],
        allocated: list[tuple[int, int]],
        ranges: dict[int, int],
        tensors: dict[str, Any],
        mutable: set[str],
    ) -> KernelLaunch:
        launcher = found.string[found.string.rfind("func.func @", 0, found.start()) : found.start()]
        if "scf." in launcher:
            raise ValueError("the launcher's control flow is unresolved")
        values = _launcher_values(launcher, runtime)
        grid, block = ([values.get(c.strip()) for c in found[g].split(",")] for g in ("grid", "block"))
        if None in grid or None in block:
            raise ValueError(f"the grid ({found['grid']}) or block ({found['block']}) is not constant")
        shared = values.get(found["shared"].strip()) if found["shared"] else 0
        if shared is None:
            raise ValueError(f"the dynamic shared memory size ({found['shared']}) is not constant")
        launch = KernelLaunch(
            isa_path.read_text(encoding="utf-8"),
            found["kernel"],
            grid,
            block,
            shared,
            tensors,
            mutable,
            self._workspaces,
            allocated or list(ranges.items()),
        )
        explicit = list(launch.explicit)
        for operand in re.split(r",\s*(?=%)", found["args"]):
            name, _, kind_text = (part.strip() for part in operand.partition(" : "))
            if re.fullmatch(r"%arg\d+", name):
                value = runtime[int(name[4:])]
            elif name in values:
                value = values[name]
            else:
                raise ValueError(f"the kernel argument {name} is not an argument of its launcher")
            offset, width, kind = explicit.pop(0)
            if kind_text.startswith(("!fly.ptr", "!fly.memref")):
                tensor = getattr(value, "torch_tensor", value)
                pointer = getattr(value, "pointer", None)
                if isinstance(pointer, ctypes.c_void_p) and pointer.value:
                    tensor = next((t for t in tensors.values() if t.data_ptr() == pointer.value), tensor)
                if kind != "global_buffer" or not (
                    hasattr(tensor, "data_ptr") or isinstance(pointer, ctypes.c_void_p)
                ):
                    raise ValueError(f"{name}: a {kind} kernel argument for {type(value).__name__}")
                if hasattr(tensor, "data_ptr"):
                    launch.tensor(offset, tensor)
                elif pointer.value and not launch.address(offset, pointer.value):
                    raise ValueError(f"{name}: the pointer {pointer.value:#x} is in no tensor")
                layout = re.search(r"global,\s*(\([^)]*\)|[^:,>]+)\s*:\s*(\([^)]*\)|[^,>]+)", kind_text)
                if layout is not None:
                    shape_text, stride_text = (
                        text.strip().strip("()").split(",") for text in layout.groups()
                    )
                    packed = [tensor.shape[i] for i, e in enumerate(shape_text) if e.strip() == "?"]
                    for i, e in enumerate(stride_text):
                        if e.strip().startswith("?"):
                            packed += [tensor.stride(i), 0] if "i64" in e else [tensor.stride(i)]
                    if packed:
                        layout_offset, layout_width, layout_kind = explicit.pop(0)
                        if (layout_kind, layout_width, layout_offset) != (
                            "by_value",
                            4 * len(packed),
                            offset + 8,
                        ):
                            raise ValueError(
                                f"{name}: its layout {packed} is not the {layout_width} bytes after it"
                            )
                        struct.pack_into(f"<{len(packed)}I", launch.data, layout_offset, *packed)
            elif kind == "by_value" and isinstance(value, (int, float)) and width in (4, 8):
                if width == 8 and isinstance(value, int) and value > 0:
                    if launch.address(offset, value, ranges):
                        continue
                launch.value(offset, width, value)
            else:
                raise ValueError(f"{name}: a {width}-byte {kind} kernel argument for {type(value).__name__}")
        if explicit:
            raise ValueError(f"{len(explicit)} kernel arguments are not in the launch")
        return launch
