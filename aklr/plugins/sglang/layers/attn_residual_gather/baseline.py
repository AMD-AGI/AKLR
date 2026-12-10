# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang runs: its own fused kernel (k3_attn_res_read_hip.gather_tail_attn_res_read, the LL all-gather of
the stream and the attention-residual read in one launch) over its communicator, made as the model makes it."""

from unittest import mock

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["TailGatherAttnResBaseline"]


class TailGatherAttnResBaseline(DistOpBaseline):
    def __init__(self) -> None:
        self._comms: dict[torch.device, object] = {}
        self._stores: dict[torch.device, object] = {}

    def setup(self) -> None:
        """sglang's LL communicator of the device (create_ll_comm over a CPU group of every rank), as the model's
        attention-residual banks share it. It trades its IPC handles through the default store, which it takes to
        be a TCPStore (sglang's is): it gets one of the group's, rank 0 hosting it, kept until the teardown."""
        from sglang.kernels.ops.communication.k3_ll_comm_hip import create_ll_comm

        rank, world_size = dist.get_rank(), dist.get_world_size()
        store = (
            dist.TCPStore("127.0.0.1", 0, world_size, is_master=True, wait_for_workers=False)
            if rank == 0
            else None
        )
        port = [store.port if store else None]
        dist.broadcast_object_list(port)
        store = store or dist.TCPStore("127.0.0.1", port[0], world_size, is_master=False)
        device = torch.device("cuda", torch.cuda.current_device())
        with mock.patch.object(dist.distributed_c10d, "_get_default_store", return_value=store):
            comm = create_ll_comm(dist.new_group(backend="gloo"), device)
        if comm is None:
            raise RuntimeError(
                "sglang's create_ll_comm declines this group (aiter's CustomAllreduce is disabled)"
            )
        self._comms[device] = comm
        self._stores[device] = store

    def teardown(self) -> None:
        """Closes each communicator (its aiter CustomAllreduce's IPC buffers) before its store goes."""
        for ll in self._comms.values():
            ll.comm.close()
        self._comms, self._stores = {}, {}

    def baseline(self, *, part, shared, prefix, bank, score_weight, norm_weight, score_eps, norm_eps, n_valid_rows,
                 write_bank, tp_size=8, normalized=None, stream=None):  # fmt: skip
        """gather_tail_attn_res_read on the projected tail (sglang's path above its split-K partials' rows)."""
        from sglang.kernels.ops.attention.k3_attn_res_read_hip import gather_tail_attn_res_read

        out, made = gather_tail_attn_res_read(
            part, None, shared, prefix, 0.0, bank, n_valid_rows, score_weight, norm_weight, score_eps, norm_eps,
            self._comms[bank.device], write_bank=write_bank,
        )  # fmt: skip
        return {"normalized": out, "stream": made, "bank": bank}
