# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Precompiled HIP code objects (hsaco), the kernels of the ``hsaco`` language, in the HIP
runtime torch uses: loaded on a device at their first launch there, launched on the device's
current stream."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
from collections.abc import Sequence
from typing import NamedTuple

import torch

__all__ = ["Kernel", "PeerBuffer", "is_available", "peer_buffer"]

# hipModuleLaunchKernel's ``extra``: the arguments as one buffer, laid out as the code object says
_BUFFER_POINTER, _BUFFER_SIZE, _END = 1, 2, 3
# the stream's handle without making a torch.cuda.Stream, where torch has it
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
# one module per device and code object, whose functions it serves: (device, sha256) ->
# (module, the code object it was loaded from, kept for as long as the module)
_MODULES: dict[tuple[int, bytes], tuple[ctypes.c_void_p, bytes]] = {}


def is_available() -> bool:
    """Whether torch is a ROCm build."""
    return torch.version.hip is not None


class Kernel:
    """The function ``symbol`` of ``code_object``, a code object for the GPU's arch."""

    def __init__(self, code_object: bytes, symbol: str) -> None:
        self._code_object = bytes(code_object)
        self._digest = hashlib.sha256(self._code_object).digest()
        self._symbol = symbol
        self._functions: dict[int, ctypes.c_void_p] = {}

    def launch(
        self,
        grid: Sequence[int],
        block: Sequence[int],
        kernarg: bytes | bytearray,
        *,
        shared_memory: int = 0,
        device: torch.device | int | None = None,
    ) -> None:
        """Launch ``grid`` workgroups of ``block`` threads (up to 3 dimensions each) on the
        current stream of ``device`` (the current device when None), with the argument buffer
        ``kernarg`` and ``shared_memory`` bytes of dynamic LDS."""
        index = None if device is None else torch.device(device).index
        if index is None:
            index = torch.cuda.current_device()
        function = self._function(index)
        grid_x, grid_y, grid_z = (*grid, 1, 1)[:3]
        block_x, block_y, block_z = (*block, 1, 1)[:3]
        buffer = ctypes.create_string_buffer(bytes(kernarg), len(kernarg))
        size = ctypes.c_size_t(len(kernarg))
        extra = (ctypes.c_void_p * 5)(
            _BUFFER_POINTER, ctypes.addressof(buffer), _BUFFER_SIZE, ctypes.addressof(size), _END
        )
        stream = _RAW_STREAM(index) if _RAW_STREAM else torch.cuda.current_stream(index).cuda_stream
        status = _hip().hipModuleLaunchKernel(
            function, grid_x, grid_y, grid_z, block_x, block_y, block_z, shared_memory, stream, None, extra
        )
        _check(status, f"launching {self._symbol}")

    def _function(self, index: int) -> ctypes.c_void_p:
        function = self._functions.get(index)
        if function is None:
            function = ctypes.c_void_p()
            status = _hip().hipModuleGetFunction(
                ctypes.byref(function), self._module(index), self._symbol.encode()
            )
            _check(status, f"finding {self._symbol} in its code object")
            self._functions[index] = function
        return function

    def _module(self, index: int) -> ctypes.c_void_p:
        loaded = _MODULES.get((index, self._digest))
        if loaded is None:
            module = ctypes.c_void_p()
            with torch.cuda.device(index):
                status = _hip().hipModuleLoadData(ctypes.byref(module), self._code_object)
            _check(status, "loading a code object")
            loaded = _MODULES[(index, self._digest)] = (module, self._code_object)
        return loaded[0]


@functools.cache
def _hip() -> ctypes.CDLL:
    """The HIP runtime torch loaded: another copy would be another runtime, whose modules
    torch's streams do not know."""
    # by path: a wheel may bundle it under another name (libamdhip64-<hash>.so)
    with open("/proc/self/maps", encoding="utf-8") as maps:
        paths = {line.split(maxsplit=5)[-1].strip() for line in maps if "libamdhip64" in line}
    names = {p: os.path.basename(p) for p in paths}
    path = next((p for p in sorted(paths) if names[p].startswith("libamdhip64") and ".so" in names[p]), None)
    if path is None:
        raise RuntimeError("torch has not loaded the HIP runtime (libamdhip64)")
    hip = ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
    hip.hipGetErrorString.restype = ctypes.c_char_p
    hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,
        *[ctypes.c_uint] * 7,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    return hip


def _check(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"{what}: {_hip().hipGetErrorString(status).decode()}")


class PeerBuffer(NamedTuple):
    """Memory the ranks of torch.distributed's default group share: ``bytes`` this rank's buffer (uint8, zero
    when made; a view, not an owner of the memory under it), ``addresses`` every rank's address of its own
    buffer in this process (int64 on the device, by rank)."""

    bytes: torch.Tensor
    addresses: torch.Tensor


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


class _DeviceBytes:
    """``nbytes`` at a device address, as torch takes memory it does not own."""

    def __init__(self, address: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


# hipExtMallocWithFlags' hipDeviceMallocUncached: every rank's stores and polls reach the memory itself
_UNCACHED = 0x3
# hipIpcOpenMemHandle's hipIpcMemLazyEnablePeerAccess
_LAZY_PEER_ACCESS = 0x1
# a peer maps another rank's memory in 2 MiB granules: a buffer is whole granules
_GRANULE = 2 << 20
# by (device, name, world size, rank): the buffers made, never freed (on MI355X, pages kernels used uncached, freed
# and then reused by ordinary allocations, gave later kernels stale cache lines)
_PEERS: dict[tuple[int, str, int, int], PeerBuffer] = {}


def peer_buffer(nbytes: int, device: torch.device | int, *, name: str) -> PeerBuffer:
    """The ``name`` buffer of ``nbytes`` (whole 2 MiB granules) on ``device``, uncached, mapped into every rank of
    torch.distributed's default group: the memory a code object's ranks exchange through. Made at the first call
    on a device in a group of that size, which is collective: every rank makes its buffers in the same order,
    outside a CUDA graph capture. Raises on every rank where it fails on one. Without torch.distributed, the one
    rank's buffer alone."""
    import torch.distributed as dist

    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    grouped = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    world, rank = (dist.get_world_size(), dist.get_rank()) if grouped else (1, 0)
    made = _PEERS.get((index, name, world, rank))
    if made is not None:
        if made.bytes.numel() != nbytes:
            raise ValueError(f"peer buffer {name!r}: {made.bytes.numel()} bytes made, {nbytes} asked")
        return made
    hip = _hip()
    hip.hipExtMallocWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    hip.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    hip.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    hip.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]
    size = -(-nbytes // _GRANULE) * _GRANULE
    local, raw, failure = ctypes.c_void_p(), None, None
    # the guard also covers the mappings: hipIpcOpenMemHandle maps a peer's memory for the current device
    with torch.cuda.device(index):
        try:
            _check(
                hip.hipExtMallocWithFlags(ctypes.byref(local), size, _UNCACHED), "allocating a peer buffer"
            )
            _check(hip.hipMemset(local, 0, size), "zeroing a peer buffer")
            torch.cuda.synchronize(index)
            if grouped:
                handle = _IpcHandle()
                _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), local), "exporting a peer buffer")
                raw = bytes(handle)
        except RuntimeError as e:
            if not grouped:
                raise
            # the other ranks learn it from the exchange, rather than wait in it
            failure = f"rank {rank}: {e}"
        addresses = [int(local.value or 0)]
        if grouped:
            offers: list = [None] * world
            dist.all_gather_object(offers, (name, nbytes, raw, failure))
            failure = next((f for *_, f in offers if f is not None), None)
            if failure is not None:  # every rank has the offers: every rank raises
                raise RuntimeError(f"peer buffer {name!r}: {failure}")
            addresses = []
            for peer, (peer_name, peer_nbytes, peer_raw, _) in enumerate(offers):
                if failure is not None:
                    break
                if (peer_name, peer_nbytes) != (name, nbytes):
                    failure = f"rank {peer} made {peer_name!r} of {peer_nbytes} bytes here, not {name!r} of {nbytes}"
                elif peer == rank:
                    addresses.append(int(local.value))
                else:
                    mapped = ctypes.c_void_p()
                    status = hip.hipIpcOpenMemHandle(
                        ctypes.byref(mapped), _IpcHandle.from_buffer_copy(peer_raw), _LAZY_PEER_ACCESS
                    )
                    if status != 0:
                        failure = f"mapping rank {peer}'s buffer: {hip.hipGetErrorString(status).decode()}"
                    addresses.append(int(mapped.value or 0))
            failed = torch.tensor(
                [int(failure is not None)], dtype=torch.int32, device=torch.device("cuda", index)
            )
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if failed.item():
                raise RuntimeError(f"peer buffer {name!r}: {failure or 'mapping failed on another rank'}")
    made = _PEERS[(index, name, world, rank)] = PeerBuffer(
        torch.as_tensor(_DeviceBytes(int(local.value), nbytes), device=torch.device("cuda", index)),
        torch.tensor(addresses, dtype=torch.int64, device=torch.device("cuda", index)),
    )
    return made
