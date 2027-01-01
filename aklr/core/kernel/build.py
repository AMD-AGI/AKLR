# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import hashlib
import importlib
import inspect
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import types
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Any

import filelock
import torch

from aklr.core.kernel.code_object import CodeObject
from aklr.core.kernel.kernel import Kernel
from aklr.core.logger import logger
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import rocm_llvm_bin, toolchain

AOT_DIR = Path(__file__).parents[2] / "data" / "aot"  # the kernels compiled ahead, at artifact_path in it


class Builder(ABC):
    """Turns one language's kernels into callables, from the sources build has written to a directory. A
    language can be built once it has a Builder in BUILDERS.
    """

    def compile(self, kernel: Kernel, directory: Path) -> None:  # noqa: B027 - not every language needs it
        """Compiles the kernel's sources in directory, where they are not compiled yet. Does nothing for a
        language that compiles as its kernels run.
        """

    @abstractmethod
    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        """The kernel's entry, ready to call, its parameters and their defaults what inspect.signature reads.
        Compiles nothing. Raises what loading raises, leaving nothing half loaded.
        """


class PythonBuilder(Builder):
    """Imports the entry, the directory as a package named after it."""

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


class DslBuilder(PythonBuilder):
    """A language that compiles as its kernels run, into a cache of its own. What was compiled ahead is in
    the kernel's directory, in cache, laid out as the language's own. While the kernel is called, the
    language takes its versions from there, and with AKLR_DISABLE_JIT compiles none. Whatever else the
    process compiles in the language is as it was.
    """

    def __init__(self) -> None:
        self._wrapped = False
        # the cache compiled ahead of the kernel this thread is calling
        self._called: ContextVar[Path | None] = ContextVar("called", default=None)

    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        entry = super().load(kernel, directory)
        cache = directory / "cache"
        if not cache.is_dir():  # not compiled ahead
            return entry
        if not self._wrapped:
            self._wrap_cache_manager()
            self._wrapped = True

        @functools.wraps(entry)
        def call(*args: Any, **kwargs: Any) -> Any:
            called = self._called.set(cache)
            try:
                return entry(*args, **kwargs)
            finally:
                self._called.reset(called)

        return call

    def _ahead(self, path: str, read: Callable[[Path], Any]) -> Any:
        """What read makes of what the kernel being called compiled ahead at path. None where it compiled
        nothing there, or that does not read: the language then looks in its own cache.
        """
        cache = self._called.get()
        if cache is None or not (cache / path).exists():
            return None
        try:
            return read(cache / path)
        except Exception as error:  # noqa: BLE001 - as in build, compiling does without it
            logger.warning("%s is compiled ahead, but does not load: %s", cache / path, error)
            return None

    def _refuse(self, path: str) -> None:
        """Called where the language is to compile the version at path. Raises if a kernel compiled ahead
        is being called and AKLR_DISABLE_JIT is set.
        """
        if self._called.get() is not None and env_flag("AKLR_DISABLE_JIT", default=False):
            raise RuntimeError(f"AKLR_DISABLE_JIT is set, and this version is not compiled ahead: {path}")

    @abstractmethod
    def _wrap_cache_manager(self) -> None:
        """Has the language's cache give a version by _ahead, and _refuse before it is compiled, from now
        on.
        """


class TritonBuilder(DslBuilder):
    """triton: its cache has a directory per version, named after its key, of a .json and a .hsaco."""

    def _wrap_cache_manager(self) -> None:
        from triton import knobs  # not at the top: only triton kernels need it
        from triton.runtime.cache import FileCacheManager

        manager_class = knobs.cache.manager_class or FileCacheManager

        def files(directory: Path) -> dict[str, str]:
            """A version's files by name, which Triton's cache gives as a group."""
            (metadata,), (code_object,) = directory.glob("*.json"), directory.glob("*.hsaco")
            json.loads(metadata.read_text())
            return {file.name: str(file) for file in (metadata, code_object)}

        def manager(key: str, **kwargs: bool) -> Any:
            """The cache of one version: what was compiled ahead, without Triton's own, which may be where
            nothing can be written. kwargs ask for the one Triton dumps to, or overrides from.
            """
            if kwargs or knobs.compilation.always_compile:
                return manager_class(key, **kwargs)
            ahead = self._ahead(key, files)
            if ahead is not None:
                return types.SimpleNamespace(get_group=lambda _: ahead)
            cache = manager_class(key)
            get_group = cache.get_group

            def group(filename: str) -> Any:
                """Triton asks for a version's files as a group, and compiles the version that has none.
                Its own C modules, which every launch needs, are asked for as files.
                """
                found = get_group(filename)
                if found is None:
                    self._refuse(key)
                return found

            cache.get_group = group
            return cache

        knobs.cache.manager_class = manager


class FlydslBuilder(DslBuilder):
    """flydsl: its cache has a directory per launching function, with a .pkl per version, named after its
    key.
    """

    def _wrap_cache_manager(self) -> None:
        from flydsl.compiler.jit_function import JitCacheManager  # not at the top: only flydsl needs it

        original_get = JitCacheManager.get

        def get(manager: Any, key: str) -> Any:
            """The version of the key, which FlyDSL compiles where this gives None."""
            path = f"{manager.cache_dir.name}/{manager._cache_file(key).name}"
            if key not in manager.memory_cache:
                ahead = self._ahead(path, lambda file: pickle.loads(file.read_bytes()))
                if ahead is not None:
                    manager.memory_cache[key] = ahead
            found = original_get(manager, key)
            if found is None:
                self._refuse(path)
            return found

        JitCacheManager.get = get


class HipBuilder(Builder):
    """hip: compiles the .hip sources, the others their headers, into a torch extension for the kernel's
    arch, and loads it; the entry is the op of that name its file registers, by
    TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m). A library is of the torch and the ROCm that compiled it
    as well, so each of them has its own directory under the kernel's.
    """

    FLAGS = ("-O3",)

    def __init__(self) -> None:
        self._ops: dict[str, Callable[..., Any]] = {}  # a library's entry, by the library's name

    def compile(self, kernel: Kernel, directory: Path) -> None:
        library = self._library(kernel, directory)
        if library.stem in self._ops:  # loaded: compiling would load a second library of its name
            return
        _compile_once(library.parent, lambda: self._run_hipcc(library.stem, kernel, library.parent))

    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        library = self._library(kernel, directory)
        if library.stem not in self._ops:  # once in a process: a second library of one name aborts it
            self._ops[library.stem] = self._op(library, kernel)
        return self._ops[library.stem]

    def _library(self, kernel: Kernel, directory: Path) -> Path:
        """Where the kernel's library is, compiled or not. Its name is the namespace of its ops too."""
        compiled_by = [torch.__version__, torch.version.hip, self.FLAGS]  # torch's version names its ROCm's
        key = hashlib.sha256(json.dumps([compiled_by, kernel.arch]).encode()).hexdigest()[:16]
        return directory / key / f"aklr_hip_{directory.name}.so"

    def _op(self, library: Path, kernel: Kernel) -> Callable[..., Any]:
        torch.ops.load_library(library)
        file, _, function = kernel.entry.partition("::")
        try:
            op = getattr(getattr(torch.ops, library.stem), function).default
        except AttributeError:
            raise ValueError(
                f"{file} registers no op {function} by TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)"
            ) from None
        positional = inspect.Parameter.POSITIONAL_OR_KEYWORD
        op.__signature__ = inspect.Signature(  # what the op was registered to take
            [inspect.Parameter(a.name, positional, default=_schema_default(a)) for a in op._schema.arguments]
        )
        return op

    def _run_hipcc(self, name: str, kernel: Kernel, directory: Path) -> None:
        from torch.utils import cpp_extension  # imports setuptools, which is slow

        # a copy to compile from: torch writes its rewritten sources beside them
        write_sources(kernel.sources, directory / "src")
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
                extra_cuda_cflags=[*self.FLAGS, *kernel.compile_flags],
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
    directory under the kernel's. It is the file kernel.co, and beside it is kernel.json, the bytes of
    arguments each of its kernels takes.
    """

    def __init__(self) -> None:
        self._code_objects: dict[Path, CodeObject] = {}  # by its file: one in a process

    def compile(self, kernel: Kernel, directory: Path) -> None:
        file = self._file(kernel, directory)
        _compile_once(file.parent, lambda: self._assemble(kernel, directory, file))

    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        file = self._file(kernel, directory)
        if file not in self._code_objects:
            argument_sizes = json.loads(file.with_suffix(".json").read_text())
            self._code_objects[file] = CodeObject(file.read_bytes(), argument_sizes)
        launch = self._code_objects[file].launch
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

    def _file(self, kernel: Kernel, directory: Path) -> Path:
        """Where the kernel's code object is, assembled or not."""
        key = hashlib.sha256(json.dumps([torch.version.hip, kernel.arch]).encode()).hexdigest()[:16]
        return directory / key / "kernel.co"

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
    "triton": TritonBuilder(),
    "flydsl": FlydslBuilder(),
    "hip": HipBuilder(),
    "asm": AsmBuilder(),
}


def build(kernel: Kernel) -> Callable[..., Any]:
    """The kernel's entry, ready to call, loaded by its language's Builder: from aot_directory where it was
    compiled ahead and loads. Else its sources are written once to a directory named after its code_hash,
    under $AKLR_KERNEL_CACHE_DIR (~/.cache/aklr/kernels by default), and compiled there;
    with AKLR_DISABLE_JIT this raises instead.
    """
    builder = BUILDERS[kernel.language]
    try:
        directory = aot_directory(kernel)
        if directory is not None:
            entry = builder.load(kernel, directory)
            logger.info("kernel %s is compiled ahead", kernel.id)
            return entry
    except Exception as error:  # noqa: BLE001 - whatever is wrong with an artifact, compiling does without it
        logger.warning("kernel %s is compiled ahead, but does not load: %s", kernel.id, error)
    if env_flag("AKLR_DISABLE_JIT", default=False):
        raise RuntimeError(f"AKLR_DISABLE_JIT is set, and kernel {kernel.id} is not compiled ahead")
    directory = cache_directory(kernel)
    builder.compile(kernel, directory)
    return builder.load(kernel, directory)


def cache_directory(kernel: Kernel) -> Path:
    """The directory the kernel is compiled in, just in time or ahead. Its sources are in it."""
    root = Path(os.environ.get("AKLR_KERNEL_CACHE_DIR", Path.home() / ".cache" / "aklr" / "kernels"))
    directory = root / kernel.code_hash()[:16]
    if not directory.exists():
        write_sources(kernel.sources, directory)
    return directory


def artifact_path(kernel: Kernel) -> Path:
    """Where in AOT_DIR the kernel's code compiled ahead is. The last part names what is loaded from it, so
    it is as in the cache.
    """
    return Path(kernel.arch, kernel.code_hash()[:16])


def aot_directory(kernel: Kernel) -> Path | None:
    """The directory of the kernel's code compiled ahead, None where there is none this process can use."""
    directory = AOT_DIR / artifact_path(kernel)
    if not directory.is_dir():
        return None
    built, here = json.loads((AOT_DIR / kernel.arch / "manifest.json").read_text()), toolchain()
    if built != here:
        logger.warning("kernels compiled ahead are not used: of %s, here is %s", built, here, once=True)
        return None
    return directory


def _compile_once(directory: Path, compile_now: Callable[[], None]) -> None:
    """Has compile_now fill directory, unless it did before. Of processes doing so at once, the first does
    and the others wait.
    """
    compiled = directory / "compiled"
    if compiled.exists():
        return
    with filelock.FileLock(f"{directory}.lock"):
        if not compiled.exists():
            compile_now()
            compiled.touch()  # last, so a compiling that died is done again


def write_sources(sources: dict[str, str], directory: Path) -> None:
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
