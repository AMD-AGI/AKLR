# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The kernel files: where they are, and reading one with the operator it is a kernel of."""

import importlib
import inspect
import json
import sys
from pathlib import Path
from types import ModuleType

from aklr.core.kernel.kernel import Kernel
from aklr.core.operator import Operator

_PLUGINS = Path(__file__).parents[2] / "plugins"  # by its path: core does not import aklr.plugins


def kernel_files(given: list[Path] | None, device_arch: str | None) -> list[Path]:
    """The kernel files given, a directory standing for those under it; none given, every kernel's for
    device_arch, or for any arch where it is None. A kernel's file is impls/<arch>/*.json in its operator's
    directory, the operators' under aklr/plugins.
    """
    if not given:
        return sorted(_PLUGINS.glob(f"**/impls/{device_arch or '*'}/*.json"))
    files = []
    for path in given:
        if path.is_dir():
            files += [file for file in sorted(path.rglob("*.json")) if file.parent.parent.name == "impls"]
        else:
            files.append(path)
    return files


def read_kernel(path: Path) -> tuple[Kernel, type[Operator]]:
    """The kernel in the file at path, and its operator: the one the file names, defined in the operator.py
    of the operator's directory, in whose impls/<arch>/ the file is, arch the kernel's.
    """
    data = json.loads(path.read_text())
    directory = path.resolve().parent
    operator_file = directory.parent.parent / "operator.py"
    if not operator_file.is_file():
        raise ValueError(f"{path} is not in an operator's impls/<arch>/: there is no {operator_file}")
    module = _imported(operator_file)
    for value in vars(module).values():  # the operators defined in it, as aklr.plugins takes them
        defined_here = (
            isinstance(value, type) and issubclass(value, Operator) and value.__module__ == module.__name__
        )
        if defined_here and getattr(value, "name", None) == data["operator"]:
            kernel = Kernel.from_json(path.stem, value, data)
            if kernel.arch != directory.name:
                raise ValueError(
                    f"{path}: the kernel is for {kernel.arch}, its directory for {directory.name}"
                )
            return kernel, value
    raise ValueError(f"{path} is a kernel of {data['operator']}, which {operator_file} does not define")


def _imported(file: Path) -> ModuleType:
    """The module the file is, imported by its name from the outermost package it is in, its own directory
    counting as one: aklr.plugins.aiter.gemm.operator, or, of a directory elsewhere, <directory>.operator.
    The processes a kernel is tested in import it by that name too, being given this one's sys.path.
    """
    package = file.parent
    while (package.parent / "__init__.py").exists():
        package = package.parent
    if str(package.parent) not in sys.path:
        sys.path.append(str(package.parent))
    name = ".".join(file.relative_to(package.parent).with_suffix("").parts)
    module = importlib.import_module(name)
    if Path(inspect.getfile(module)).resolve() != file:
        raise ValueError(f"{file} cannot be imported: {name} is {inspect.getfile(module)}")
    return module
