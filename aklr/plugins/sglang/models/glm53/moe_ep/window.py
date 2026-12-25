# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The memory by which the GPUs of a machine reach each other in a kernel: each GPU has a window, which the
processes of all GPUs map. A kernel writes to the others' windows and polls its own.
"""

import ctypes
import functools
import os

import torch
import torch.distributed as dist

# the most rows a GPU may have in a call, and the bytes of a window laid out for them
VERIFY_ROWS, VERIFY_BYTES = 192, 56_935_424
PREFILL_ROWS, PREFILL_BYTES = 4096, 3_918_318_592
UNCACHED = 3  # hipDeviceMallocUncached: writes and polls go to the memory, past every cache
PAGE = 2 << 20


class _Handle(ctypes.Structure):
    """hipIpcMemHandle_t."""

    _fields_ = [("reserved", ctypes.c_byte * 64)]


def open_windows(size: int, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """The windows of all GPUs, size bytes each: int64 [ranks] on the host, their addresses in this process.
    All processes of the group call it at once.

    A window starts as zeros. What it holds after that is private to one kernel, which keeps in it what it
    needs from call to call: an operator can have only one kernel. It is never freed, as the other processes
    may still read it.
    """
    torch.cuda.init()
    size = -(-size // PAGE) * PAGE
    mine = ctypes.c_void_p()
    _hip("hipExtMallocWithFlags", ctypes.byref(mine), ctypes.c_size_t(size), UNCACHED)
    _hip("hipMemset", mine, 0, ctypes.c_size_t(size))
    torch.cuda.synchronize()
    handle = _Handle()
    _hip("hipIpcGetMemHandle", ctypes.byref(handle), mine)
    handles = [b""] * dist.get_world_size(group)
    dist.all_gather_object(handles, bytes(handle), group=group)
    windows = []
    for rank, theirs in enumerate(handles):
        window = ctypes.c_void_p(mine.value)
        if rank != dist.get_rank(group):
            _hip("hipIpcOpenMemHandle", ctypes.byref(window), _Handle.from_buffer_copy(theirs), 1)
        windows.append(window.value)
    dist.barrier(group)
    return torch.tensor(windows, dtype=torch.int64, device="cpu")


@functools.cache
def _library() -> ctypes.CDLL:
    """The HIP library that torch has loaded."""
    return ctypes.CDLL("libamdhip64.so.7", mode=os.RTLD_NOLOAD | ctypes.RTLD_GLOBAL)


def _hip(name: str, *args: object) -> None:
    error = getattr(_library(), name)(*args)
    if error:
        raise RuntimeError(f"{name}: HIP error {error}")
