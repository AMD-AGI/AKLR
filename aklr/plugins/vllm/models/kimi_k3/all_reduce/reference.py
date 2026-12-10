# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The all-reduce's sum: every rank's rows in float32, added in rank order, rounded to bf16 once. The int8 and int4
codecs' roundings are left to the contract's bound: which rank's share holds a value, and so which of the ranks' rows reach
the sum unencoded, is the kernel's."""

from aklr.core.contract.reference import DistOpReference

__all__ = ["KimiK3AllReduceReference"]


class KimiK3AllReduceReference(DistOpReference):
    def reference(self, calls, rank):
        """out of ``rank``'s call, every rank's: the ranks' calls in rank order (each on its rank's device, read on
        ``rank``'s)."""
        device = calls[rank]["inp"].device
        total = calls[0]["inp"].float().to(device)
        for call in calls[1:]:
            total = total + call["inp"].float().to(device)
        return {"out": total.to(calls[rank]["inp"].dtype)}
