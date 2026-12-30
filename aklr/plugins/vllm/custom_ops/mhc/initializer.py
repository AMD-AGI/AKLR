# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

from aklr.core.operator import Initializer, Workload


class HCHeadInitializer(Initializer):
    """Scale projection rows to keep the gates away from saturation as the width grows."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        calls = super().generate(workload, seed)
        for call in calls:
            projection = call["hc_fn"]
            projection.div_(projection.shape[1] ** 0.5)
        return calls


class MHCPostInitializer(Initializer):
    """Generate bounded gates and a positive approximately doubly stochastic mixing matrix."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        calls = super().generate(workload, seed)
        for call in calls:
            call["post_layer_mix"].sigmoid_().mul_(2)
            mix = call["comb_res_mix"]
            mix.exp_()
            for _ in range(20):
                mix.div_(mix.sum(-1, keepdim=True))
                mix.div_(mix.sum(-2, keepdim=True))
        return calls


class MHCPreInitializer(Initializer):
    """Keep the projected mixing logits at unit scale."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        calls = super().generate(workload, seed)
        for call in calls:
            call["fn"].div_(call["fn"].shape[1] ** 0.5)
        return calls


class MHCFusedPostPreInitializer(MHCPostInitializer):
    """Prepare both the previous sublayer's coefficients and the following projection."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        calls = super().generate(workload, seed)
        for call in calls:
            call["fn"].div_(call["fn"].shape[1] ** 0.5)
            if "pre_mix" in call:
                call["pre_mix"].sigmoid_().add_(call["hc_pre_eps"])
        return calls
