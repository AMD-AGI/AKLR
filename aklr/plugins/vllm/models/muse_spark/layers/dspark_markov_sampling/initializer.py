# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class MuseSparkDSparkMarkovSamplingInitializer(Initializer):
    """A group for each count of slots the workload is made at (_slot_counts). The values are synthetic: base
    logits and weights normal, the projection scaled to a bias of about N(0, 1). A quarter of the slots have
    temperature 0, and the last of several requests is a padding request. Only the base logits differ from
    rank to rank, as in a server.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        multiplier, soft_cap = workload.inputs["multiplier"], workload.inputs["soft_cap"]
        assert isinstance(multiplier, ScalarValue) and isinstance(soft_cap, ScalarValue)
        device = torch.get_default_device()
        reqs, rounds, vocab = sizes["n_reqs"], sizes["n_rounds"], sizes["vocab"]
        own = torch.Generator(device=device).manual_seed(seed + 1 + torch.distributed.get_rank())
        draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
        weights = (vocab, sizes["rank"])
        groups = []
        for slots in _slot_counts(workload):
            slot_of = torch.randperm(slots, device=device, generator=draw)[:reqs]
            if reqs > 1:
                slot_of[-1] = -1
            temperature = 0.3 + torch.rand(slots, device=device, generator=draw)
            temperature[torch.rand(slots, device=device, generator=draw) < 0.25] = 0.0
            first = torch.randint(1, 2**17, (reqs, 1), device=device, generator=draw)
            groups.append(
                {
                    "logits": 4
                    * torch.randn(
                        reqs, rounds, sizes["n_cols"], dtype=torch.bfloat16, device=device, generator=own
                    ),
                    "embed_weight": torch.randn(weights, dtype=torch.bfloat16, device=device, generator=draw),
                    "proj_weight": torch.randn(weights, dtype=torch.bfloat16, device=device, generator=draw)
                    / sizes["rank"] ** 0.5,
                    "prev": torch.randint(vocab, (reqs,), dtype=torch.int32, device=device, generator=draw),
                    "slots": slot_of,
                    "positions": first + torch.arange(rounds, device=device),
                    "temperature": temperature,
                    "seeds": torch.randint(-(2**62), 2**62, (slots,), device=device, generator=draw),
                    "cache": torch.randn(
                        slots, rounds, vocab, dtype=torch.bfloat16, device=device, generator=draw
                    ),
                    "multiplier": multiplier.value,
                    "soft_cap": soft_cap.value,
                }
            )
        return groups


def _slot_counts(workload: Workload) -> list[int]:
    """The counts of slots the workload is made at: its own if it fixes one, else each point of its traces,
    files beside this one such as [{"n_slots": 128}].
    """
    slots = workload.axes.get("n_slots")
    if isinstance(slots, FixedValue):
        return [slots.size]
    return [
        point["n_slots"]
        for trace in workload.traces
        for point in json.loads((Path(__file__).parent / trace).read_text())
    ]
