# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The reduce-scatter's sums, every rank's rows in float32 added in rank order and rounded to bf16 once, and the
all-gather's rows in rank order. The int8 and int4 codecs' roundings are left to the contracts' bounds."""

from aklr.core.contract.reference import DistOpReference

__all__ = ["KimiK3AllGatherReference", "KimiK3ReduceScatterReference"]


def _share(rows, ranks, rank):
    n_local = rows.shape[0] // ranks
    return rows[rank * n_local : (rank + 1) * n_local]


class KimiK3ReduceScatterReference(DistOpReference):
    def reference(self, calls, rank):
        """latent_out and shared_out of ``rank``'s call: its rows of the sums of the ranks' calls in rank order (each
        on its rank's device, read on ``rank``'s)."""
        outs = {}
        for name in ("latent", "shared"):
            device = calls[rank][name].device
            total = calls[0][name].float().to(device)
            for call in calls[1:]:
                total = total + call[name].float().to(device)
            outs[f"{name}_out"] = _share(total, len(calls), rank).to(calls[rank][name].dtype)
        return outs


class KimiK3AllGatherReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call: every rank's inp in rank order."""
        import torch

        device = calls[rank]["inp"].device
        return {"out": torch.cat([call["inp"].to(device) for call in calls])}
