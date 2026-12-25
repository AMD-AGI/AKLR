# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import ast
import re
from collections.abc import Iterable, Iterator

from aklr.core.kernel import Kernel, TaskResult
from aklr.core.operator import DistOperator, Operator
from aklr.evaluation.tasks.base import Task

# AKLR's own code, and the engines: a kernel calling the function it replaces would be asked for again
NOT_IMPORTED = ("aklr", "aiter", "sglang", "vllm")
# calls whose effect is the whole process's: torch's settings and random state, files, the terminal, exiting
PROCESS_WIDE = (  # each a prefix of what is called
    *("torch.set_", "torch.cuda.set_", "torch.use_deterministic_algorithms", "torch.cuda.stream"),
    *("torch.manual_seed", "torch.seed", "torch.cuda.manual_seed", "torch.cuda.seed"),
    *("torch.save", "torch.load"),
)
PROCESS_WIDE_BUILTINS = ("open", "print", "input", "breakpoint", "exit", "quit")
# What a triton or flydsl kernel compiles may depend on its inputs alone, their values left out: it is
# compiled ahead by calling its entry on a machine without a GPU. So it may import what only computes, and
# ask of the GPU what is answered there as when serving, by aklr/core/kernel/fake_gpu.py.
DSL_IMPORTED = (
    *("torch", "triton", "flydsl", "numpy", "__future__", "abc", "bisect", "collections", "contextlib"),
    *("dataclasses", "enum", "functools", "heapq", "inspect", "itertools", "math", "operator", "re"),
    *("string", "struct", "types", "typing"),
)
DSL_ASKED = (
    *("torch.cuda.current_device", "torch.cuda.current_stream", "torch.cuda.device"),
    *("torch.cuda.get_device_properties", "torch.cuda.synchronize", "torch._C._cuda_getCurrentRawStream"),
)
# in a hip kernel's sources: what is not code, a macro that registers ops, and the two uses a kernel may make
HIP_COMMENT_OR_LITERAL = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.DOTALL
)
HIP_REGISTERING = re.compile(r"\bTORCH_LIBRARY\w*")
HIP_EXPAND = re.compile(
    r"#\s*define\s+TORCH_LIBRARY_EXPAND\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*TORCH_LIBRARY\s*\(\s*\1\s*,\s*\2\s*\)"
)
HIP_REGISTRATION = re.compile(r"\bTORCH_LIBRARY_EXPAND\s*\(\s*TORCH_EXTENSION_NAME\s*,\s*\w+\s*\)")
# In an asm kernel's assembly: what is not code, the metadata, which is YAML, the directive that names the
# GPU the assembly is for, and a directive, after the labels of its line.
ASM_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*|;[^\n]*", re.DOTALL)
ASM_METADATA = re.compile(
    r"^[ \t]*\.amdgpu_metadata\b.*?^[ \t]*\.end_amdgpu_metadata\b", re.DOTALL | re.MULTILINE
)
ASM_TARGET = re.compile(r'^[ \t]*\.amdgcn_target\s+"amdgcn-amd-amdhsa--(gfx[0-9a-f]+)[^"]*"', re.MULTILINE)
ASM_DIRECTIVE = re.compile(r"^[ \t]*(?:[\w.$]+:[ \t]*)*(\.\w+)", re.MULTILINE)
# the directives that read another file, and those that write data
ASM_FILE_DIRECTIVES = (".incbin", ".include")
ASM_DATA_DIRECTIVES = (
    *(".byte", ".2byte", ".4byte", ".8byte", ".short", ".hword", ".word", ".int", ".long", ".quad", ".octa"),
    *(".ascii", ".asciz", ".string", ".float", ".single", ".double", ".fill", ".zero", ".space", ".skip"),
)
# The instructions that may be written as their words, .long with the instruction as the line's comment:
# those ROCm's assembler cannot write whole. Each with the words that are it. Of this one the assembler
# leaves two bits of the first word at 0, which aiter's kernels set.
ASM_WRITTEN_AS_WORDS = {
    "v_mfma_scale_f32_16x16x128_f8f6f4": re.compile(
        r"0xD3AC[0-9A-F]{4},\s*0x[0-9A-F]{8},\s*0xD3AD[0-9A-F]{4},\s*0x[0-9A-F]{8}", re.IGNORECASE
    ),
}
ASM_WORDS = re.compile(r"^[ \t]*(?:[\w.$]+:[ \t]*)*\.long\s+([^;\n]*?)\s*;[ \t]*(\w+)")  # the words, the name
ASM_DATA_REFUSED = (
    f"writes data, not instructions: only {', '.join(ASM_WRITTEN_AS_WORDS)} may be written as its words,"
    " .long with the instruction as the line's comment"
)


class StaticCheckTask(Task):
    """What a kernel's sources show without being run:
    - Its Python sources: that they parse; that the entry is a function taking the operator's inputs, by
      name and in order, and an asm kernel's launch after them, keyword-only; that they import neither
      AKLR nor an engine; and that they leave the process as it was, with no global or nonlocal statement
      and no call in PROCESS_WIDE.
    - A triton or flydsl kernel's, unless of a DistOperator: that what it compiles can depend on its
      inputs alone, by importing only DSL_IMPORTED and asking of the GPU only DSL_ASKED.
    - A hip kernel's sources: that they register ops once, in the entry's file and under the name the
      library is built by, as a second registration under one name aborts the process loading it.
    - An asm kernel's assembly: that each file names the kernel's arch as its target; that it reads no
      other file; and that it is written as instructions, not as data, but for the instructions of
      ASM_WRITTEN_AS_WORDS, whose words are checked to be theirs.

    It runs none of the kernel's code and needs no GPU, so it goes first.
    """

    name = "static_check"
    needs_gpu = False

    def run(self, kernel: Kernel, operator: type[Operator], seeds: list[int]) -> list[TaskResult]:
        found = _rejections(kernel, operator)
        result = TaskResult(task=self.name, passed=not found, metrics={}, reason="; ".join(found) or None)
        return [result] * len(kernel.workloads)


def _rejections(kernel: Kernel, operator: type[Operator]) -> list[str]:
    """What is wrong with the kernel's sources, each as file:line: what."""
    trees, rejections = {}, []
    for path, source in kernel.sources.items():
        if path.endswith(".py"):
            try:
                trees[path] = ast.parse(source)
            except SyntaxError as e:
                rejections.append(f"{path}:{e.lineno}: does not parse: {e.msg}")
    file, _, name = kernel.entry.partition("::")
    if file in trees:
        rejections += _at(file, _entry(trees[file], name, operator, takes_launch=kernel.language == "asm"))
    for path, tree in trees.items():
        rejections += _at(path, sorted({*_imports(tree), *_process_wide(tree)}))
        if kernel.language in ("triton", "flydsl") and not issubclass(operator, DistOperator):
            rejections += _at(path, sorted(set(_beyond_inputs(tree))))
    for path, source in kernel.sources.items():
        if kernel.language == "hip":
            rejections += _at(path, _registrations(source, path == file))
        if kernel.language == "asm" and path.endswith(".s"):
            rejections += _at(path, _assembly(source, kernel.arch))
    return rejections


def _entry(
    tree: ast.Module, name: str, operator: type[Operator], takes_launch: bool
) -> Iterator[tuple[int, str]]:
    """What is wrong with the entry. An asm kernel's takes launch after the operator's inputs."""
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    if function is None:
        yield 1, f"no function {name} at its top level"
        return
    args = function.args
    taken = [arg.arg for arg in (*args.args, *args.kwonlyargs)]
    inputs = list(operator.definition.inputs)
    expected = [*inputs, "launch"] if takes_launch else inputs
    if taken != expected or args.posonlyargs or args.vararg or args.kwarg:
        then = ", then launch" if takes_launch else ""
        yield (
            function.lineno,
            f"{name} must take the operator's inputs{then}, by name and in order: {', '.join(expected)}",
        )
    elif takes_launch and not args.kwonlyargs:
        yield function.lineno, f"{name} must take launch keyword-only: def {name}(..., *, launch)"


def _registrations(source: str, is_entry: bool) -> Iterator[tuple[int, str]]:
    registered = "TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)"
    code = HIP_COMMENT_OR_LITERAL.sub(_blank, source)
    registrations = [found.span() for found in HIP_REGISTRATION.finditer(code)] if is_entry else []
    allowed = registrations + [found.span() for found in HIP_EXPAND.finditer(code)]
    for found in HIP_REGISTERING.finditer(code):
        if not any(start <= found.start() < end for start, end in allowed):
            yield _line(code, found.start()), f"{found[0]} other than as {registered} in the entry's file"
    if is_entry and len(registrations) != 1:
        yield 1, f"registers ops {len(registrations)} times, not once, by {registered}"


def _assembly(source: str, arch: str) -> Iterator[tuple[int, str]]:
    """What is wrong with one file of an asm kernel's assembly, the kernel being for arch."""
    assembly = ASM_METADATA.sub(_blank, source)
    code = ASM_COMMENT.sub(_blank, assembly)
    targets = list(ASM_TARGET.finditer(code))
    if not targets:
        yield 1, f'names no target: .amdgcn_target "amdgcn-amd-amdhsa--{arch}"'
    for target in targets:
        if target[1] != arch:
            yield _line(code, target.start()), f"is for {target[1]}, the kernel for {arch}"
    lines = assembly.split("\n")  # with their comments, which name an instruction written as its words
    for found in ASM_DIRECTIVE.finditer(code):
        line, directive = _line(code, found.start(1)), found[1]
        if directive in ASM_FILE_DIRECTIVES:
            yield line, f"{directive} reads another file"
        elif directive in ASM_DATA_DIRECTIVES and not _is_instruction_as_words(lines[line - 1]):
            yield line, f"{directive} {ASM_DATA_REFUSED}"


def _is_instruction_as_words(line: str) -> bool:
    """Whether a line of assembly is .long with the words of an instruction of ASM_WRITTEN_AS_WORDS, the
    instruction as its comment.
    """
    found = ASM_WORDS.match(line)
    words = ASM_WRITTEN_AS_WORDS.get(found[2]) if found else None
    return found is not None and words is not None and words.fullmatch(found[1]) is not None


def _imports(tree: ast.Module) -> Iterator[tuple[int, str]]:
    for line, module in _modules(tree):
        if module.partition(".")[0] in NOT_IMPORTED:
            yield line, f"imports {module}"


def _modules(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """The modules imported, but for the kernel's own."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.lineno, node.module


def _beyond_inputs(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """What a triton or flydsl kernel may not use, as the version it compiles could depend on it."""
    for line, module in _modules(tree):
        if module.partition(".")[0] not in (*DSL_IMPORTED, *NOT_IMPORTED):
            yield line, f"imports {module}, on which what is compiled ahead may not depend"
    imported = _imported(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute | ast.Name):
            name = _dotted(node, imported) or ""
            if name.startswith(("torch.cuda.", "torch._C.")) and not f"{name}.".startswith(
                tuple(f"{asked}." for asked in DSL_ASKED)
            ):
                yield node.lineno, f"uses {name}, on which what is compiled ahead may not depend"


def _process_wide(tree: ast.Module) -> Iterator[tuple[int, str]]:
    imported = _imported(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Global | ast.Nonlocal):
            yield node.lineno, f"a {type(node).__name__.lower()} statement"
        elif isinstance(node, ast.Call):
            called = _dotted(node.func, imported)
            if called is not None and (called in PROCESS_WIDE_BUILTINS or called.startswith(PROCESS_WIDE)):
                yield node.lineno, f"calls {called}"


def _imported(tree: ast.Module) -> dict[str, str]:
    """The names imports give other things, each -> the thing, such as t -> torch."""
    imported: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.asname: alias.name for alias in node.names if alias.asname}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            imported |= {alias.asname or alias.name: f"{node.module}.{alias.name}" for alias in node.names}
    return imported


def _dotted(node: ast.expr, imported: dict[str, str]) -> str | None:
    """What an expression such as t.cuda.manual_seed names, t standing for what it was imported as."""
    attributes = []
    while isinstance(node, ast.Attribute):
        attributes.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([imported.get(node.id, node.id), *reversed(attributes)])


def _at(path: str, found: Iterable[tuple[int, str]]) -> list[str]:
    """What was found in a file, each as file:line: what."""
    return [f"{path}:{line}: {what}" for line, what in found]


def _blank(found: re.Match[str]) -> str:
    """What a pattern found, as spaces: the lines after it keep their numbers."""
    return re.sub(r"[^\n]", " ", found[0])


def _line(text: str, at: int) -> int:
    """The number of the line that the character at is in."""
    return text.count("\n", 0, at) + 1
