# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rules for a hip kernel's sources."""

import re
from collections.abc import Iterator

from aklr.core.kernel import Kernel
from aklr.core.operator import Operator
from aklr.evaluation.tasks.static_check.base import KernelCheck, blank, line_of

# what is not code, a macro that registers ops, and the two uses a kernel may make
HIP_COMMENT_OR_LITERAL = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.DOTALL
)
HIP_REGISTERING = re.compile(r"\bTORCH_LIBRARY\w*")
HIP_EXPAND = re.compile(
    r"#\s*define\s+TORCH_LIBRARY_EXPAND\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*TORCH_LIBRARY\s*\(\s*\1\s*,\s*\2\s*\)"
)
HIP_REGISTRATION = re.compile(r"\bTORCH_LIBRARY_EXPAND\s*\(\s*TORCH_EXTENSION_NAME\s*,\s*\w+\s*\)")
# calls that wait for the GPU, allocate, launch by other means than a stream's order, or reach the
# environment, files, the terminal or the process
HIP_REFUSED = re.compile(
    r"\b(?:hip(?:DeviceSynchronize|StreamSynchronize|EventSynchronize|SetDevice"
    r"|DeviceReset|DeviceEnablePeerAccess|LaunchHostFunc|StreamAddCallback)"
    r"|hip(?:Malloc|Free|HostMalloc|HostFree|ExtMalloc|Ipc|StreamCreate|Graph|Module)\w*"
    r"|hip(?:Memcpy|Memset)(?!\w*Async)\w*(?=\s*\()|cuda[A-Z]\w*"
    r"|getenv|secure_getenv|setenv|putenv|system|popen|fopen|freopen|dlopen"
    r"|printf|fprintf|puts|cout|cerr|clog|exit|quick_exit|abort)\b"
)
# a variable that outlives a call, and a directive's line, continued ones too
HIP_STATE = re.compile(
    r"\b(?:__managed__|thread_local)\b"
    r"|\b(?:static|__device__)\b(?![^;{}()]*\b(?:const|constexpr|operator|__shared__|alignas)\b)"
    r"[^;{}()]*(?:[;=]|\w\s*\{|\w\s*\(\s*[-.\d])"  # x; x = 0; x{0}; x(0), where f(int) is a function
)
HIP_DIRECTIVE = re.compile(r"^[ \t]*#(?:.*\\\n)*.*$", re.MULTILINE)


class RegistersItsOpOnce(KernelCheck):
    """The sources register ops once, in the entry's file and under the name the library is built by: a second
    registration under one name aborts the process loading it.
    """

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        registered = "TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)"
        for path, code in _code(kernel).items():
            is_entry = path == kernel.entry.partition("::")[0]
            registrations = [found.span() for found in HIP_REGISTRATION.finditer(code)] if is_entry else []
            allowed = registrations + [found.span() for found in HIP_EXPAND.finditer(code)]
            for found in HIP_REGISTERING.finditer(code):
                if not any(start <= found.start() < end for start, end in allowed):
                    line = line_of(code, found.start())
                    yield f"{path}:{line}: {found[0]} other than as {registered} in the entry's file"
            if is_entry and len(registrations) != 1:
                yield f"{path}:1: registers ops {len(registrations)} times, not once, by {registered}"


class UsesNothingRefused(KernelCheck):
    """The sources do not wait for the GPU, allocate, change the device or make a stream, and do not reach the
    environment, files, the terminal or the process: nothing HIP_REFUSED finds.
    """

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        for path, code in _code(kernel).items():
            for found in HIP_REFUSED.finditer(code):
                yield f"{path}:{line_of(code, found.start())}: uses {found[0]}"


class KeepsNoState(KernelCheck):
    """The sources keep no variable from one call to the next."""

    def check(self, kernel: Kernel, operator: type[Operator]) -> Iterator[str]:
        for path, code in _code(kernel).items():
            # a declaration does not go on after a directive's line
            ended = HIP_DIRECTIVE.sub(r"\g<0>)", code)
            for found in HIP_STATE.finditer(ended):
                kept = " ".join(found[0].split())
                yield f"{path}:{line_of(ended, found.start())}: keeps a variable between calls: {kept}"


def _code(kernel: Kernel) -> dict[str, str]:
    """A hip kernel's sources without their comments and literals, by their paths. None of another's."""
    if kernel.language != "hip":
        return {}
    return {path: HIP_COMMENT_OR_LITERAL.sub(blank, source) for path, source in kernel.sources.items()}
