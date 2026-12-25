# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What SGLang 1.0.0 runs for such a call. At a quantized codec: its group's quick all-reduce
(``QuickAllReduce.quick_all_reduce``, ``srt/distributed/device_communicators/quick_all_reduce.py``), the two-shot
kernel at the codec's regime (``ROCM_QUICK_REDUCE_QUANTIZATION``) on rows cast to fp16
(``ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16``, SGLang's default, the only cast the route takes). At ``bf16``: its group's
custom all-reduce, aiter's ``CustomAllreduce`` as SGLang builds it on ROCm (``dispatch_custom_allreduce``), called as
``GroupCoordinator._all_reduce_out_place`` calls it (``custom_all_reduce``); a CUDA graph's call reads its input in
place, the graph captured inside the communicator's ``capture`` as SGLang's ``graph_capture`` does (the timing's
graphs are, ``profile``). SGLang builds both over its group's CPU (gloo) group; here over a gloo group of validation's
ranks, torch.distributed's default group, once a process and device: the quick all-reduce's regime is read at its
construction and set per call here, as the kernel takes it per launch.

aiter's custom all-reduce (0.1.30.post2's) trades its IPC handles through torch.distributed's default store, read
again for each buffer pool it builds (at its construction and after each graph capture), and asserts that it is a
TCPStore, as SGLang's server's is. Validation's ranks meet over a ``file://`` rendezvous, a FileStore: from the first
custom all-reduce on, a TCPStore of the group's ranks stands in for the default store for the process's life
(``_tcp_default_store``)."""

from __future__ import annotations

import datetime
import os
from contextlib import ExitStack, contextmanager

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["TpAllReduceBaseline"]

_REGIME = "ROCM_QUICK_REDUCE_QUANTIZATION"
# a rank's wait on the others at the stand-in store: for its connection, and at each read of a handle a peer has yet
# to write
_STORE_WAIT = datetime.timedelta(seconds=300)


def _group_store():
    """A TCPStore of torch.distributed's default group, whose ranks are processes of one host: rank 0 hosts it on a
    free loopback port, which the others get over the group. Every rank calls it at the same point, and every rank
    raises where any rank's set-up failed."""
    import torch
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    store, failure = None, None
    # the port, 0 where rank 0 could host none
    port = torch.zeros(1, dtype=torch.int64)
    try:
        if rank == 0:
            store = dist.TCPStore(
                "127.0.0.1", 0, world, is_master=True, timeout=_STORE_WAIT, wait_for_workers=False
            )
            port[0] = store.port
    except Exception as e:  # noqa: BLE001 -- every rank must still reach the collectives
        failure = f"{type(e).__name__}: {e}"
    dist.broadcast(port, src=0)
    try:
        if rank != 0 and int(port[0]):
            store = dist.TCPStore("127.0.0.1", int(port[0]), world, is_master=False, timeout=_STORE_WAIT)
    except Exception as e:  # noqa: BLE001 -- as above
        failure = f"{type(e).__name__}: {e}"
    failed = torch.tensor([store is None], dtype=torch.int32)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if int(failed[0]):
        raise RuntimeError(f"the group's TCP store could not be set up ({failure or 'on another rank'})")
    return store


def _tcp_default_store() -> None:
    """torch.distributed's default store a TCPStore of the group's ranks (``_group_store``) from now on, for the
    process's life, where it is not one below its prefixes already (then it is kept). Every rank calls it at the same
    point."""
    import torch.distributed as dist

    c10d = dist.distributed_c10d
    inner = c10d._get_default_store()
    while isinstance(inner, dist.PrefixStore):
        inner = inner.underlying_store
    if isinstance(inner, dist.TCPStore):
        return
    tcp = _group_store()
    c10d._get_default_store = lambda: tcp


@contextmanager
def _regime(name: str):
    """SGLang's quick-reduce regime ``name`` for the length of its construction, the process's own value kept."""
    before = os.environ.get(_REGIME)
    os.environ[_REGIME] = name
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(_REGIME, None)
        else:
            os.environ[_REGIME] = before


@contextmanager
def _captures_in(comms):
    """The timing's graph captures inside every one of ``comms``' ``capture``, as SGLang's ``graph_capture`` enters
    its custom all-reduce's: aiter registers the inputs a graph reads as that context ends; captured outside it, a
    replay reads unregistered peer addresses. Nothing without one. The capture helper is put back afterwards."""
    if not comms:
        yield
        return
    from aklr.core.utils import testing

    capture = testing.cuda_graph_without_gc

    @contextmanager
    def in_graph_capture(*args, **kwargs):
        with ExitStack() as stack:
            for comm in comms:
                stack.enter_context(comm.capture())
            with capture(*args, **kwargs) as graph:
                yield graph

    testing.cuda_graph_without_gc = in_graph_capture
    try:
        yield
    finally:
        testing.cuda_graph_without_gc = capture


class TpAllReduceBaseline(DistOpBaseline):
    def __init__(self) -> None:
        # by device: SGLang's quick all-reduce over validation's ranks
        self._comms: dict = {}
        # by device: aiter's custom all-reduce over validation's ranks
        self._customs: dict = {}

    def teardown(self) -> None:
        for comm in (*self._comms.values(), *self._customs.values()):
            comm.close()
        self._comms.clear()
        self._customs.clear()

    def profile(self, fn):
        """DistOpBaseline's, its graphs captured inside the custom all-reduces' ``capture`` (``_captures_in``); the
        candidate shares this clock, and the context changes nothing for a graph without aiter's all-reduce."""
        with _captures_in(list(self._customs.values())):
            return super().profile(fn)

    def _custom(self, tp_size: int, device):
        """aiter's custom all-reduce of the ``tp_size`` ranks on ``device``, as SGLang builds it, at the first call
        (every rank's first call together: its construction is collective), the default store a TCPStore
        (``_tcp_default_store``)."""
        if device not in self._customs:
            import torch.distributed as dist
            from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

            if not dist.is_initialized() or dist.get_world_size() != tp_size:
                raise NotImplementedError(f"aiter's custom all-reduce needs a group of {tp_size} ranks")
            _tcp_default_store()
            comm = CustomAllreduce(group=dist.new_group(backend="gloo"), device=device)
            if comm.disabled:
                raise NotImplementedError("aiter's custom all-reduce is off on these ranks")
            self._customs[device] = comm
        return self._customs[device]

    def _comm(self, tp_size: int, device):
        """SGLang's quick all-reduce of the ``tp_size`` ranks on ``device``, built at the first call (every rank's
        first call together: its construction is collective)."""
        if device not in self._comms:
            import torch.distributed as dist
            from sglang.srt.distributed.device_communicators.quick_all_reduce import QuickAllReduce

            if not dist.is_initialized() or dist.get_world_size() != tp_size:
                raise NotImplementedError(f"SGLang's quick all-reduce needs a group of {tp_size} ranks")
            with _regime("INT6"):
                comm = QuickAllReduce(dist.new_group(backend="gloo"), device)
            if comm.disabled:
                raise NotImplementedError("SGLang's quick all-reduce is off on these ranks")
            self._comms[device] = comm
        return self._comms[device]

    def baseline(self, *, inp, tp_size=4, codec="int6", out=None):
        """SGLang's out [n_tokens, hidden_size], the same on every rank; one rank's rows as they are."""
        if tp_size == 1:
            return {"out": inp.clone() if out is None else out.copy_(inp)}
        if codec == "bf16":
            result = self._custom(tp_size, inp.device).custom_all_reduce(inp)
            if result is None:
                raise NotImplementedError(
                    f"aiter's custom all-reduce does not take {tuple(inp.shape)} {inp.dtype}"
                )
            return {"out": result if out is None else out.copy_(result)}
        from sglang.srt.distributed.device_communicators.quick_all_reduce import QuickReduceRegime

        comm = self._comm(tp_size, inp.device)
        comm.qr_quant_level = QuickReduceRegime[codec.upper()]
        comm.use_fp16_kernels = 1
        if not comm.should_quick_allreduce(inp):
            raise NotImplementedError(
                f"SGLang's quick all-reduce does not take {tuple(inp.shape)} {inp.dtype}"
            )
        return {"out": comm.quick_all_reduce(inp, out=out)}
