# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import hashlib
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import filelock
import torch

from aklr.core.kernel.code_object import CodeObject
from aklr.core.kernel.kernel import Kernel
from aklr.core.platform.versions import rocm_llvm_bin


class Builder(ABC):
    """Turns one language's kernels into callables, from the sources build has written to a directory. A
    language can be built once it has a Builder in BUILDERS.
    """

    @abstractmethod
    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        """The kernel's entry, ready to call, its parameters and their defaults what inspect.signature reads.
        Raises what loading raises, leaving nothing half loaded.
        """


class PythonBuilder(Builder):
    """triton and flydsl: imports the entry, the directory as a package named after it. They compile on the
    first call, into their own caches.
    """

    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        package = _package(directory)
        if package not in sys.modules:
            sys.modules[package] = types.ModuleType(package)
            sys.modules[package].__path__ = [str(directory)]
        file, _, function = kernel.entry.partition("::")
        module = ".".join(PurePosixPath(file).with_suffix("").parts)  # a/b.py -> a.b
        try:
            return getattr(importlib.import_module(f"{package}.{module}"), function)
        except Exception:
            _unload(package)
            raise


class HipBuilder(Builder):
    """hip: compiles the .hip sources, the others their headers, into a torch extension for the kernel's
    arch, and loads it; the entry is the op of that name its file registers, by
    TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m). A library is of the torch and the ROCm that compiled it
    as well, so each of them has its own directory under the kernel's. Of processes compiling one at once,
    the first does and the others wait.
    """

    FLAGS = ("-O3",)

    def __init__(self) -> None:
        self._ops: dict[str, Callable[..., Any]] = {}  # a library's entry, by the library's name

    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        name = f"aklr_hip_{directory.name}"  # the library's, and the namespace of its ops
        if name not in self._ops:  # once in a process: a second library of one name aborts it
            self._ops[name] = self._op(name, kernel, directory)
        return self._ops[name]

    def _op(self, name: str, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        compiled_by = [torch.__version__, torch.version.hip, self.FLAGS]  # torch's version names its ROCm's
        key = hashlib.sha256(json.dumps([compiled_by, kernel.arch]).encode()).hexdigest()[:16]
        library, compiled = directory / key / f"{name}.so", directory / key / "compiled"
        if not compiled.exists():
            with filelock.FileLock(directory / f"{key}.lock"):
                if not compiled.exists():
                    self._compile(name, kernel, library.parent)
                    compiled.touch()  # last, so a compiling that died is done again
        torch.ops.load_library(library)
        file, _, function = kernel.entry.partition("::")
        try:
            op = getattr(getattr(torch.ops, name), function).default
        except AttributeError:
            raise ValueError(
                f"{file} registers no op {function} by TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)"
            ) from None
        positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
        op.__signature__ = inspect.Signature(  # what the op was registered to take
            [inspect.Parameter(a.name, positional, default=_schema_default(a)) for a in op._schema.arguments]
        )
        return op

    def _compile(self, name: str, kernel: Kernel, directory: Path) -> None:
        from torch.utils import cpp_extension  # imports setuptools, which is slow

        # a copy to compile from: torch writes its rewritten sources beside them
        _write(kernel.sources, directory / "src")
        (directory / "lock").unlink(missing_ok=True)  # torch's own, left by a compiling that died
        archs = os.environ.get("PYTORCH_ROCM_ARCH")
        os.environ["PYTORCH_ROCM_ARCH"] = kernel.arch  # unset, torch compiles for more archs than this
        try:
            cpp_extension.load(
                name=name,
                sources=[
                    str(directory / "src" / path) for path in sorted(kernel.sources) if path.endswith(".hip")
                ],
                extra_include_paths=[str(directory / "src")],
                extra_cuda_cflags=list(self.FLAGS),
                build_directory=str(directory),
                is_python_module=False,
            )
        finally:
            if archs is None:
                del os.environ["PYTORCH_ROCM_ARCH"]
            else:
                os.environ["PYTORCH_ROCM_ARCH"] = archs


def _schema_default(arg: torch.Argument) -> Any:
    """The Python default of a torch op's argument, or inspect.Parameter.empty if required."""
    if not arg.has_default_value():
        return inspect.Parameter.empty
    value = arg.default_value
    # Torch exposes ScalarType defaults as integers. Only real_type distinguishes them from int arguments.
    schema_type = arg.real_type
    if schema_type.kind() == "OptionalType":
        schema_type = schema_type.getElementType()
    if schema_type.kind() == "ScalarTypeType" and type(value) is int:
        return torch.ops.aten.empty.memory_format([0], dtype=value, device="meta").dtype
    return value


class AsmBuilder(PythonBuilder):
    """asm: assembles the .s sources into one code object for the kernel's arch, with ROCm's clang and
    ld.lld, and imports the entry as PythonBuilder does. The entry takes launch after the operator's
    inputs, keyword-only: the function returned gives it the code object's launch, and is read as taking
    the inputs alone. A code object is of the ROCm that assembled it as well, so each has its own
    directory under the kernel's. Of processes assembling one at once, the first does and the others wait.
    """

    def __init__(self) -> None:
        self._code_objects: dict[Path, CodeObject] = {}  # by its file: one in a process

    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        launch = self._code_object(kernel, directory).launch
        run = super().load(kernel, directory)
        signature = inspect.signature(run)
        parameters = list(signature.parameters.values())
        last = parameters[-1] if parameters else None
        if last is None or last.name != "launch" or last.kind is not inspect.Parameter.KEYWORD_ONLY:
            _unload(_package(directory))
            raise ValueError(f"{kernel.entry} must take launch after the operator's inputs, keyword-only")

        def entry(*args: Any, **kwargs: Any) -> Any:
            return run(*args, launch=launch, **kwargs)

        inputs_alone = signature.replace(parameters=parameters[:-1])
        entry.__signature__ = inputs_alone  # type: ignore[attr-defined]  # a function's type has none
        return entry

    def _code_object(self, kernel: Kernel, directory: Path) -> CodeObject:
        """The kernel's code object, assembled first where its file is not there yet. Beside the file
        kernel.co is kernel.json, the bytes of arguments each of its kernels takes.
        """
        key = hashlib.sha256(json.dumps([torch.version.hip, kernel.arch]).encode()).hexdigest()[:16]
        file, assembled = directory / key / "kernel.co", directory / key / "assembled"
        if file not in self._code_objects:
            if not assembled.exists():
                with filelock.FileLock(directory / f"{key}.lock"):
                    if not assembled.exists():
                        self._assemble(kernel, directory, file)
                        assembled.touch()  # last, so an assembling that died is done again
            argument_sizes = json.loads(file.with_suffix(".json").read_text())
            self._code_objects[file] = CodeObject(file.read_bytes(), argument_sizes)
        return self._code_objects[file]

    def _assemble(self, kernel: Kernel, directory: Path, file: Path) -> None:
        llvm = rocm_llvm_bin()
        if llvm is None:
            raise RuntimeError("ROCm's LLVM tools, which build an asm kernel, are not found")
        file.parent.mkdir(parents=True, exist_ok=True)
        target = ["-target", "amdgcn-amd-amdhsa", f"-mcpu={kernel.arch}"]
        objects: list[str] = []
        for path in sorted(path for path in kernel.sources if path.endswith(".s")):
            objects.append(str(file.parent / f"{len(objects)}.o"))
            assemble = [str(llvm / "clang"), "-x", "assembler", *target, "-c", str(directory / path)]
            _run_tool([*assemble, "-o", objects[-1]], f"assembling {path}")
        _run_tool([str(llvm / "ld.lld"), "-shared", *objects, "-o", str(file)], "linking the code object")
        read_metadata = [str(llvm / "llvm-readelf"), "--notes", "--wide", str(file)]
        metadata = _run_tool(read_metadata, "reading the code object's metadata")
        file.with_suffix(".json").write_text(json.dumps(_argument_sizes(metadata)))


BUILDERS: dict[str, Builder] = {
    "triton": PythonBuilder(),
    "flydsl": PythonBuilder(),
    "hip": HipBuilder(),
    "asm": AsmBuilder(),
}


def build(kernel: Kernel) -> Callable[..., Any]:
    """The kernel's entry, ready to call: its sources written once to a directory named after its code_hash,
    under $AKLR_KERNEL_CACHE_DIR (~/.cache/aklr/kernels by default), then loaded by its language's Builder.
    """
    builder = BUILDERS[kernel.language]
    root = Path(os.environ.get("AKLR_KERNEL_CACHE_DIR", Path.home() / ".cache" / "aklr" / "kernels"))
    directory = root / kernel.code_hash()[:16]
    if not directory.exists():
        _write(kernel.sources, directory)
    return builder.load(kernel, directory)


def _write(sources: dict[str, str], directory: Path) -> None:
    """sources into directory, whole or not at all: written beside it, then renamed into place, so no
    process sees half of them; of processes writing at once, the first to rename wins. Readable by all,
    which mkdtemp's directory is not, so a cache one user builds serves another.
    """
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    try:
        for path, source in sources.items():
            (temporary / path).parent.mkdir(parents=True, exist_ok=True)
            (temporary / path).write_text(source, encoding="utf-8")
        temporary.chmod(0o755)
        temporary.rename(directory)
    except OSError:
        shutil.rmtree(temporary, ignore_errors=True)
        if not directory.exists():
            raise


def _package(directory: Path) -> str:
    """The name of the package a kernel's directory is imported as."""
    return f"_aklr_{directory.name}"


def _unload(package: str) -> None:
    """Drops the modules imported from a kernel's package, so that nothing of it is left half loaded."""
    for name in [name for name in sys.modules if name == package or name.startswith(f"{package}.")]:
        del sys.modules[name]


def _run_tool(command: list[str], what: str) -> str:
    """What a tool of ROCm's LLVM printed. Raises what it wrote where it failed."""
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{what}: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout


def _argument_sizes(metadata: str) -> dict[str, int]:
    """The bytes of arguments each kernel of a code object takes, by the kernel's name. Read off the code
    object's metadata as llvm-readelf prints it: a kernel is an item of amdhsa.kernels, and its own fields
    are indented by 4, those of its arguments by more.
    """
    kernels = re.search(r"^amdhsa\.kernels:\n((?:[ \t].*\n)*)", metadata, re.MULTILINE)
    sizes = {}
    for kernel in re.split(r"^  - ", kernels[1] if kernels else "", flags=re.MULTILINE)[1:]:
        fields = dict(re.findall(r"^(?: {4})?\.(name|kernarg_segment_size):\s+(\S+)$", kernel, re.MULTILINE))
        sizes[fields["name"]] = int(fields["kernarg_segment_size"])
    return sizes
