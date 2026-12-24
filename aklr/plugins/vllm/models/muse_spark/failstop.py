# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Stops the server where a GPU gave up waiting for another inside a kernel: the outputs since are wrong."""

import sys
from types import ModuleType

import torch

from aklr.core.kernel import Kernel, build

_watches: dict[str, "_Watch"] = {}  # by the kernel's code hash


def watch_waits(kernel: Kernel) -> None:
    """Has raise_if_a_wait_gave_up look at this kernel too."""
    code_hash = kernel.code_hash()
    if code_hash not in _watches:
        _watches[code_hash] = _Watch(kernel)


def raise_if_a_wait_gave_up() -> None:
    """Raises if in an earlier step a kernel gave up waiting for another GPU, which leaves its output made of
    stale data. To be called once a step after its kernels are launched. As vLLM's own kernels check theirs
    (MuseSparkMono.poll_health), it never waits for the GPU: it reads what the last copy of the kernel's flag
    brought and starts the next, so it raises a step or a few after the wait gave up.
    """
    if _watches and not torch.cuda.is_current_stream_capturing():
        for watch in _watches.values():
            watch.poll()


class _Watch:
    """The flag a kernel sets on every GPU when a wait inside it gives up on one."""

    def __init__(self, kernel: Kernel) -> None:
        self._kernel = kernel
        self._runtime = _runtime_of(kernel)
        self._flag: torch.Tensor | None = None  # where the copies land, in pinned memory
        self._copied: torch.cuda.Event | None = None  # of the copy under way

    def poll(self) -> None:
        if self._runtime is None or not self._runtime.GROUPS:  # it waits for no GPU, or has not run
            return
        if self._flag is None:
            self._flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        if self._copied is not None:
            if not self._copied.query():
                return
            if self._flag.item():
                raise RuntimeError(
                    f"kernel {self._kernel.id} of {self._kernel.operator}: a GPU gave up waiting for"
                    " another inside the kernel, so the outputs since are wrong"
                )
        group = next(iter(self._runtime.GROUPS.values()))  # a process has one GPU
        group.hip.copy_word(self._flag, group.failed_word, torch.cuda.current_stream().cuda_stream)
        self._copied = torch.cuda.Event()
        self._copied.record()


def _runtime_of(kernel: Kernel) -> ModuleType | None:
    """The kernel's runtime.py, where its sources have one: it holds the memory the GPUs share."""
    entry = sys.modules[build(kernel).__module__]
    return getattr(entry, "runtime", None)
