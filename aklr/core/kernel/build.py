# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import functools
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
import time
import types
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Any

import filelock
import torch

from aklr.core.kernel.code_object import CodeObject
from aklr.core.kernel.kernel import Kernel
from aklr.core.logger import logger
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import missing_build_tools, rocm_llvm_bin, toolchain

AOT_DIR = Path(__file__).parents[2] / "data" / "aot"  # the kernels compiled ahead, at artifact_path in it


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
    the kernel's directory, in cache, and is linked into the language's cache before the entry is imported.
    With AKLR_DISABLE_JIT=1, a kernel that needs something compiled raises; with AKLR_BUILD_LOG set, it is
    logged. For either the entry is wrapped, to tell what it has compiled from what the engine's own does.
    """

    # the kernel whose entry is imported or called in this context, where compiling is watched
    _running: ContextVar[Kernel | None] = ContextVar("aklr_running_kernel", default=None)

    def load(self, kernel: Kernel, directory: Path) -> Callable[..., Any]:
        try:
            self._link(directory / "cache")
        except OSError as e:
            logger.warning(
                "kernel %s is compiled ahead, but cannot be put into the cache of %s: %s",
                *(kernel.id, kernel.language, e),
            )
        if not env_flag("AKLR_DISABLE_JIT", default=False) and not os.environ.get("AKLR_BUILD_LOG"):
            return super().load(kernel, directory)
        self._watch()
        token = self._running.set(kernel)
        try:
            run = super().load(kernel, directory)
        finally:
            self._running.reset(token)

        @functools.wraps(run)
        def entry(*args: Any, **kwargs: Any) -> Any:
            token = self._running.set(kernel)
            try:
                return run(*args, **kwargs)
            finally:
                self._running.reset(token)

        return entry

    @abstractmethod
    def _link(self, cache: Path) -> None:
        """Has the language find what is in cache, a directory that may not be there, in its own cache."""

    @abstractmethod
    def _watch(self) -> None:
        """Has the language call _refuse_to_compile and _compiled for whatever it compiles in this process,
        from now on.
        """

    def _compiled(self, name: str, seconds: float) -> None:
        """Logs that the function name was compiled now, where a kernel of AKLR's had it compiled."""
        kernel = self._running.get()
        if kernel is not None:
            _log_build(kernel, name, seconds)

    def _refuse_to_compile(self, name: str) -> None:
        """Raises where a kernel of AKLR's has the function name compiled, which AKLR_DISABLE_JIT=1 forbids:
        before it is compiled, where the language tells so early.
        """
        kernel = self._running.get()
        if kernel is not None and env_flag("AKLR_DISABLE_JIT", default=False):
            raise RuntimeError(
                f"kernel {kernel.id} of {kernel.operator}: this call needs a version of {name} that is not"
                " compiled ahead, and AKLR_DISABLE_JIT=1 forbids compiling it now. Have the kernel's"
                f" precompile compile it and run `python -m aklr aot build --arch {kernel.arch}`, or unset"
                " AKLR_DISABLE_JIT"
            )


class TritonBuilder(DslBuilder):
    """triton: its cache has a directory per compiled function, named after the key Triton finds it by. A
    __grp__ file there names the function's files by their full paths, so linking writes that file alone.
    """

    def __init__(self) -> None:
        self._listener: Callable[..., None] | None = None  # the one _watch set

    def _link(self, cache: Path) -> None:
        groups = sorted(cache.glob("*/__grp__*"))
        if not groups:
            return
        from triton import knobs  # not at the top: only triton kernels need it

        for group in groups:
            names = json.loads(group.read_text())["child_paths"]
            files = {name: str(group.parent / Path(path).name) for name, path in names.items()}
            linked = Path(knobs.cache.dir, group.parent.name, group.name)
            text = json.dumps({"child_paths": files})
            if not linked.exists() or linked.read_text() != text:
                with _replacing(linked) as temporary:
                    temporary.write_text(text)

    def _watch(self) -> None:
        from triton import knobs

        earlier = knobs.compilation.listener
        if self._listener is not None and earlier is self._listener:
            return

        def listen(**compilation: Any) -> None:  # called once a function is compiled or found in the cache
            if earlier is not None:
                earlier(**compilation)
            if not compilation["cache_hit"]:
                name = compilation["src"].name
                self._compiled(name, compilation["times"].total / 1e6)  # microseconds
                self._refuse_to_compile(name)  # only now: Triton tells of nothing before it compiles

        knobs.compilation.listener = self._listener = listen


class FlydslBuilder(DslBuilder):
    """flydsl: its cache has a directory per launching function, with a .pkl per compiled version, named
    after the key FlyDSL finds it by. Linking makes a symbolic link to each.
    """

    def __init__(self) -> None:
        self._compile: Callable[..., Any] | None = None  # the one _watch set

    def _link(self, cache: Path) -> None:
        versions = sorted(cache.glob("*/*.pkl"))
        if not versions:
            return
        from flydsl.utils import env  # not at the top: only flydsl kernels need it

        for version in versions:
            linked = Path(env.runtime.cache_dir, version.parent.name, version.name)
            if linked.resolve() != version.resolve():  # the same where the cache is this one, compiling ahead
                with _replacing(linked) as temporary:
                    temporary.symlink_to(version)

    def _watch(self) -> None:
        from flydsl.compiler.jit_function import MlirCompiler

        earlier = MlirCompiler.compile  # called for what is not in the cache alone
        if self._compile is not None and earlier is self._compile:
            return

        def compile_watched(*args: Any, func_name: str, **kwargs: Any) -> Any:
            self._refuse_to_compile(func_name)
            started = time.monotonic()
            compiled = earlier(*args, func_name=func_name, **kwargs)
            self._compiled(func_name, time.monotonic() - started)
            return compiled

        MlirCompiler.compile = self._compile = compile_watched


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
            _refuse_to_compile_in_artifacts(kernel, directory)
            with filelock.FileLock(directory / f"{key}.lock"):
                if not compiled.exists():
                    started = time.monotonic()
                    self._compile(name, kernel, library.parent)
                    compiled.touch()  # last, so a compiling that died is done again
                    _log_build(kernel, kernel.entry, time.monotonic() - started)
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
                _refuse_to_compile_in_artifacts(kernel, directory)
                with filelock.FileLock(directory / f"{key}.lock"):
                    if not assembled.exists():
                        started = time.monotonic()
                        self._assemble(kernel, directory, file)
                        assembled.touch()  # last, so an assembling that died is done again
                        _log_build(kernel, kernel.entry, time.monotonic() - started)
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
    "triton": TritonBuilder(),
    "flydsl": FlydslBuilder(),
    "hip": HipBuilder(),
    "asm": AsmBuilder(),
}


def build(kernel: Kernel) -> Callable[..., Any]:
    """The kernel's entry, ready to call, loaded by its language's Builder: from aot_directory where it was
    compiled ahead. Else its sources are written once to a directory named after its code_hash, under
    $AKLR_KERNEL_CACHE_DIR (~/.cache/aklr/kernels by default), and compiled there, which AKLR_DISABLE_JIT=1
    forbids.
    """
    builder = BUILDERS[kernel.language]
    ahead = aot_directory(kernel)
    if ahead is not None:
        logger.info("kernel %s is compiled ahead: %s", kernel.id, ahead)
        return builder.load(kernel, ahead)
    if env_flag("AKLR_DISABLE_JIT", default=False):
        raise RuntimeError(
            f"kernel {kernel.id} of {kernel.operator} is not compiled ahead for {kernel.arch} and this"
            " toolchain, and AKLR_DISABLE_JIT=1 forbids compiling it now. `python -m aklr aot show` lists"
            f" what is compiled ahead. Run `python -m aklr aot build --arch {kernel.arch}`, or unset"
            " AKLR_DISABLE_JIT"
        )
    root = Path(os.environ.get("AKLR_KERNEL_CACHE_DIR", Path.home() / ".cache" / "aklr" / "kernels"))
    directory = root / kernel.code_hash()[:16]
    logger.info("kernel %s is compiled just in time: %s", kernel.id, directory)
    if not directory.exists():
        write_sources(kernel.sources, directory)
    return builder.load(kernel, directory)


def artifact_path(kernel: Kernel) -> Path:
    """Where in AOT_DIR the kernel's code compiled ahead is. The last part names what is loaded from it, so
    it is as in the cache.
    """
    return Path(kernel.arch, kernel.operator, kernel.code_hash()[:16])


def aot_directory(kernel: Kernel) -> Path | None:
    """The directory of the kernel's code compiled ahead, None where there is none this process can use."""
    directory = AOT_DIR / artifact_path(kernel)
    return directory if directory.is_dir() and _is_usable(AOT_DIR) else None


def missing_to_load(kernel: Kernel) -> list[str]:
    """What keeps the kernel from being loaded here, as a message: the tools that build it, where they are
    missing and it is not compiled ahead. Empty where nothing does.
    """
    missing = missing_build_tools(kernel.language)
    return missing if missing and aot_directory(kernel) is None else []


def built_toolchain(aot_dir: Path) -> dict[str, str | None] | None:
    """The toolchain the artifacts in aot_dir are of, None where its manifest.json does not tell."""
    try:
        return dict(json.loads((aot_dir / "manifest.json").read_text())["toolchain"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def toolchain_difference(aot_dir: Path) -> str:
    """How the toolchain here differs from the one of the artifacts in aot_dir; empty where it does not."""
    built = built_toolchain(aot_dir)
    if built is None:
        return f"{aot_dir / 'manifest.json'} is missing or cannot be read"
    return ", ".join(
        f"{name} is {here}, was {built.get(name)}"
        for name, here in toolchain().items()
        if built.get(name) != here
    )


@functools.cache
def _is_usable(aot_dir: Path) -> bool:
    """Whether the artifacts in aot_dir are of the toolchain here, looked at once in a process."""
    difference = toolchain_difference(aot_dir)
    if difference:
        logger.warning("the kernels compiled ahead in %s are not used: %s", aot_dir, difference)
    return not difference


def _refuse_to_compile_in_artifacts(kernel: Kernel, directory: Path) -> None:
    """Raises where directory is the kernel's artifact, which lacks its compiled code: nothing is compiled
    into the package.
    """
    if directory == AOT_DIR / artifact_path(kernel):
        raise RuntimeError(
            f"kernel {kernel.id} of {kernel.operator}: its artifact {directory} lacks the compiled code. Run"
            f" `python -m aklr aot build --arch {kernel.arch}` again, or remove the directory"
        )


def _log_build(kernel: Kernel, name: str, seconds: float) -> None:
    """Adds a line of JSON to the file AKLR_BUILD_LOG names, if it is set: name of the kernel was compiled.
    Written at once to the end, so the lines of several processes do not mix.
    """
    path = os.environ.get("AKLR_BUILD_LOG")
    if not path:
        return
    built = {"language": kernel.language, "kernel": kernel.id, "name": name, "seconds": seconds}
    line = json.dumps(built | {"pid": os.getpid(), "time": time.time()}) + "\n"
    try:
        file = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(file, line.encode())
        finally:
            os.close(file)
    except OSError as e:
        logger.warning("AKLR_BUILD_LOG: compiled kernels are not logged: %s", e, once=True)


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


@contextlib.contextmanager
def _replacing(file: Path) -> Iterator[Path]:
    """A name beside file, whose directory is made, to write it under: renamed to file at the end, so no
    process sees half of it.
    """
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_name(f"tmp.{uuid.uuid4().hex}")
    try:
        yield temporary
        temporary.replace(file)
    finally:
        temporary.unlink(missing_ok=True)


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
