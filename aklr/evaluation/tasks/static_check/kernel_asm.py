# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rules for an asm kernel's assembly."""

import re
from collections.abc import Iterator

from aklr.core.kernel import Kernel
from aklr.core.operator import Operator
from aklr.evaluation.tasks.static_check.base import KernelCheck, blank, line_of

# What is not code, the metadata, which is YAML, the directive that names the GPU the assembly is for, and a
# directive, after the labels of its line.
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


class NamesItsArch(KernelCheck):
    """Each file of the assembly names the kernel's arch as its target."""

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        for path, assembly in _assembly(kernel).items():
            code = ASM_COMMENT.sub(blank, assembly)
            targets = list(ASM_TARGET.finditer(code))
            if not targets:
                yield f'{path}:1: names no target: .amdgcn_target "amdgcn-amd-amdhsa--{kernel.arch}"'
            for target in targets:
                if target[1] != kernel.arch:
                    line = line_of(code, target.start())
                    yield f"{path}:{line}: is for {target[1]}, the kernel for {kernel.arch}"


class ReadsNoOtherFile(KernelCheck):
    """The assembly reads no other file."""

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        for path, assembly in _assembly(kernel).items():
            for line, directive in _directives(assembly):
                if directive in ASM_FILE_DIRECTIVES:
                    yield f"{path}:{line}: {directive} reads another file"


class IsWrittenAsInstructions(KernelCheck):
    """The assembly is written as instructions, not as data, but for the instructions of ASM_WRITTEN_AS_WORDS,
    whose words are checked to be theirs.
    """

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        for path, assembly in _assembly(kernel).items():
            # with their comments, which name an instruction written as its words
            lines = assembly.split("\n")
            for line, directive in _directives(assembly):
                if directive in ASM_DATA_DIRECTIVES and not _is_instruction_as_words(lines[line - 1]):
                    yield f"{path}:{line}: {directive} {ASM_DATA_REFUSED}"


def _assembly(kernel: Kernel) -> dict[str, str]:
    """An asm kernel's assembly without its metadata, by its files' paths. None of another's."""
    if kernel.language != "asm":
        return {}
    return {
        path: ASM_METADATA.sub(blank, source)
        for path, source in kernel.sources.items()
        if path.endswith(".s")
    }


def _directives(assembly: str) -> Iterator[tuple[int, str]]:
    """Each directive of a file, with its line."""
    code = ASM_COMMENT.sub(blank, assembly)
    return ((line_of(code, found.start(1)), found[1]) for found in ASM_DIRECTIVE.finditer(code))


def _is_instruction_as_words(line: str) -> bool:
    """Whether a line of assembly is .long with the words of an instruction of ASM_WRITTEN_AS_WORDS, the
    instruction as its comment.
    """
    found = ASM_WORDS.match(line)
    words = ASM_WRITTEN_AS_WORDS.get(found[2]) if found else None
    return found is not None and words is not None and words.fullmatch(found[1]) is not None
