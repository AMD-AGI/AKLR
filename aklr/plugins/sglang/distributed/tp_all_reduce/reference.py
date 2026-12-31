# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The all-reduce's sum: every rank's rows in float32, added in rank order, rounded to bf16 once. The codecs'
roundings are left to the contract's bounds: where a value is encoded, and which rank's share sums it, is the
kernel's."""

from aklr.core.contract.reference import DistOpReference

__all__ = ["TpAllReduceReference"]


class TpAllReduceReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call, every rank's alike: the ranks' rows summed in rank order (each on its rank's
        device, read on ``rank``'s)."""
        device = calls[rank]["inp"].device
        total = calls[0]["inp"].float().to(device)
        for call in calls[1:]:
            total = total + call["inp"].float().to(device)
        return {"out": total.to(calls[rank]["inp"].dtype)}
