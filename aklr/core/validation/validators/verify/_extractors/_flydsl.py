# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.


from __future__ import annotations

import ctypes
import hashlib
import math
import operator
import re
import shutil
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aklr.core.validation.validators.verify._extractors._extractor import IsaExtractor
from aklr.core.validation.validators.verify._extractors._launch import KernelLaunch

if TYPE_CHECKING:
    from aklr.core.contract.op import OpContract

__all__ = ["FlyDSLIsaExtractor"]

_LAUNCH = re.compile(
    r"gpu\.launch_func[^\n]*?@kernels::@(?P<kernel>\S+) blocks in \((?P<grid>[^)]*)\)"
    r" threads in \((?P<block>[^)]*)\)"
    r"(?:\s+dynamic_shared_memory_size (?P<shared>\S+))?\s+args\((?P<args>.*?)\)\s*(?:\{|loc|$)",
    re.MULTILINE,
)
_ARITH = re.compile(r"^\s*(%[\w.]+) = arith\.(\w+) (.*?) : ", re.MULTILINE)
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

    for name, op, operands_text in _ARITH.findall(launcher):
        operands = [o.strip() for o in operands_text.split(",")]
        if op == "constant":
            if re.fullmatch(r"-?\d+", operands[0]):
                values[name] = int(operands[0])
            continue
        inputs = [value(o) for o in operands]
        if None in inputs:
            continue
        if op in _IDENTITY and len(inputs) == 1:
            values[name] = inputs[0]
        elif (
            op in _BINARY
            and len(inputs) == 2
            and not (op.startswith(("div", "floordiv", "ceildiv", "rem")) and inputs[1] == 0)
        ):
            values[name] = _BINARY[op](*inputs)
    return values


class FlyDSLIsaExtractor(IsaExtractor, name="flydsl"):
    LANGUAGE = "FlyDSL"

    def __init__(self, schema_file: str, schema_path: str, directory: str, first: str, count: str) -> None:
        super().__init__(schema_file, schema_path, directory, first, count)
        self._calls: list[list[Any]] = []
        self._dump = Path(self.environment("", self._directory)["FLYDSL_DUMP_DIR"])

    @staticmethod
    def environment(arch: str, directory: Path) -> dict[str, str]:
        return IsaExtractor.environment(arch, directory) | {
            "COMPILE_ONLY": "1",
            "ARCH": arch,
            "FLYDSL_GPU_ARCH": arch,
            "FLYDSL_DUMP_IR": "1",
            "FLYDSL_DUMP_DIR": str(directory / "flydsl_dump"),
            "FLYDSL_RUNTIME_ENABLE_CACHE": "0",
        }

    def _install(self, schema: OpContract) -> None:
        from flydsl._mlir import ir
        from flydsl.compiler.jit_function import Constexpr, JitFunction

        wrapped = JitFunction._compile_or_execute
        dump = self._dump

        def runtime_of(function: Any, own_args: Any, kwargs: Any) -> list[Any]:
            bound = function._sig.bind(*own_args, **kwargs)
            bound.apply_defaults()
            return [
                value
                for name, value in bound.arguments.items()
                if not Constexpr.is_constexpr_annotation(function._sig.parameters[name].annotation)
            ]

        def recording(function: Any, args: Any, kwargs: Any, **options: Any) -> Any:
            if ir.Context.current is not None:
                return wrapped(function, args, kwargs, **options)
            recorded: list[Any] = [runtime_of(function, function._split_self(args)[1], kwargs), []]
            function._mem_cache.clear()
            shutil.rmtree(dump, ignore_errors=True)
            try:
                compiled = wrapped(function, args, kwargs, **options)
                if not options.get("return_compiled"):
                    return compiled
                served: list[bool] = []

                def call(*call_args: Any, **call_kwargs: Any) -> Any:
                    runtime = runtime_of(function, call_args, call_kwargs)
                    if served:
                        self._calls.append([runtime, recorded[1]])
                    else:
                        recorded[0] = runtime
                    served.append(True)
                    return None if compiled is None else compiled(*call_args, **call_kwargs)

                return call
            finally:
                for module_directory in sorted(dump.glob("*")):
                    stage_zero = sorted(module_directory.glob("00_*.mlir"))
                    isa_files = sorted(module_directory.glob("*_final_isa.s"))
                    if stage_zero and isa_files:
                        isa = isa_files[-1].read_bytes()
                        name = f"{module_directory.name}-{hashlib.sha256(isa).hexdigest()[:12]}.s"
                        self._where.mkdir(parents=True, exist_ok=True)
                        (self._where / name).write_bytes(isa)
                        recorded[1].append((stage_zero[0].read_text(encoding="utf-8"), self._where / name))
                self._calls.append(recorded)

        JitFunction._compile_or_execute = recording

    def _launches(self, tensors: dict[str, Any], mutable: set[str]) -> list[dict[str, Any]]:
        return [
            self._launch_fields(
                found["kernel"],
                isa_path,
                lambda found=found, isa_path=isa_path, runtime=runtime: self._launch(
                    found, isa_path, runtime, tensors, mutable
                ),
            )
            for runtime, modules in self._calls
            for module, isa_path in modules
            for found in _LAUNCH.finditer(module)
        ]

    def _finish(self) -> None:
        shutil.rmtree(self._dump, ignore_errors=True)

    def _launch(
        self,
        found: re.Match[str],
        isa_path: Path,
        runtime: list[Any],
        tensors: dict[str, Any],
        mutable: set[str],
    ) -> dict[str, Any]:
        launcher = found.string[found.string.rfind("func.func @", 0, found.start()) : found.start()]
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
                launch.value(offset, width, value)
            else:
                raise ValueError(f"{name}: a {width}-byte {kind} kernel argument for {type(value).__name__}")
        if explicit:
            raise ValueError(f"{len(explicit)} kernel arguments are not in the launch")
        return launch.fields()
