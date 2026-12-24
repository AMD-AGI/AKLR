# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What SGLang's row split of Kimi-K3's layer tail runs: ``torch.distributed``'s ``reduce_scatter_tensor`` (once a
partial) and ``all_gather_into_tensor`` over the TP group, RCCL on ROCm, here over torch.distributed's default group
(validation's ranks). The codec is the op's: RCCL moves bf16 whatever it is."""

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["KimiK3AllGatherBaseline", "KimiK3ReduceScatterBaseline"]


def _group(tp_size):
    """torch.distributed's default group, None for a one-rank group (nothing crosses)."""
    if tp_size == 1:
        return None
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() != tp_size:
        raise NotImplementedError(f"the TP collectives need a group of {tp_size} ranks")
    return dist.group.WORLD


class KimiK3ReduceScatterBaseline(DistOpBaseline):
    def baseline(self, *, latent, shared, latent_out, shared_out, tp_size=8, codec="bf16"):
        """Each partial's reduce-scatter into this rank's rows."""
        group = _group(tp_size)
        if group is None:
            latent_out.copy_(latent)
            shared_out.copy_(shared)
        else:
            import torch.distributed as dist

            dist.reduce_scatter_tensor(latent_out, latent, group=group)
            dist.reduce_scatter_tensor(shared_out, shared, group=group)
        return {"latent_out": latent_out, "shared_out": shared_out}


class KimiK3AllGatherBaseline(DistOpBaseline):
    def baseline(self, *, inp, out, tp_size=8, codec="bf16"):
        """Every rank's rows in rank order."""
        group = _group(tp_size)
        if group is None:
            out.copy_(inp)
        else:
            import torch.distributed as dist

            dist.all_gather_into_tensor(out, inp, group=group)
        return {"out": out}
