# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's TP group for the MiniMax-M3 ops' baselines, set up with a TCPStore as torch.distributed's default store.

vLLM's TP all-reduce on ROCm is aiter's custom all-reduce: its IPC buffer pool trades the ranks' handles through
torch.distributed's default store, which it takes once, when the pool is made, and which it needs to be a TCPStore.
A group the ranks joined through a ``file://`` rendezvous (validation's) has a FileStore, and in vLLM 0.35's image every
baseline on vLLM's TP group raised there. While vLLM sets up its TP group, a TCPStore of the group's ranks stands in
(rank 0 hosting it on the loopback, its port given to the others through the group); the pool keeps the one it took."""

import contextlib
from unittest import mock

import torch.distributed as dist

from aklr.plugins.vllm.models.muse_spark.tp_baseline import vllm_tp as _vllm_tp

__all__ = ["tcp_default_store", "vllm_tp"]


@contextlib.contextmanager
def tcp_default_store():
    """torch.distributed's default store a TCPStore of the group's ranks while in the block, where it is not one
    already (collective: every rank of the group enters it at the same point)."""
    store = dist.distributed_c10d._get_default_store()
    if dist.get_world_size() == 1 or isinstance(store, dist.TCPStore):
        yield
        return
    rank, world = dist.get_rank(), dist.get_world_size()
    tcp = dist.TCPStore("127.0.0.1", 0, world, is_master=True, wait_for_workers=False) if rank == 0 else None
    port = [tcp.port if tcp is not None else None]
    dist.broadcast_object_list(port)
    tcp = tcp or dist.TCPStore("127.0.0.1", port[0], world, is_master=False)
    with mock.patch.object(dist.distributed_c10d, "_get_default_store", return_value=tcp):
        yield


def vllm_tp(tp_size, device, what):
    """(vLLM's TP all-reduce, this rank's TP rank), as ``muse_spark.tp_baseline.vllm_tp``, with vLLM's TP group set up
    under ``tcp_default_store`` the first time."""
    try:
        from vllm.distributed import parallel_state as ps
    except ImportError:
        return _vllm_tp(tp_size, device, what)  # it says what is missing
    if tp_size == 1 or ps.model_parallel_is_initialized() or not dist.is_initialized():
        return _vllm_tp(tp_size, device, what)
    with tcp_default_store():
        return _vllm_tp(tp_size, device, what)
