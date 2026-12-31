# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Workload


class ArgmaxInitializer(Initializer):
    """A group of inputs per step. A workload fixed in full is one step; any other names traces, a file a
    line per step after its first, which says where the steps are from: [rows, vocab].

        {"source": "..."}
        [6, 129280]

    Logits are drawn as N(0, 1) in bf16, as a model's LM head gives them, then widened to fp32: so a row's
    greatest value is often there more than once. One row in four then gets eight NaNs, and one in four is
    zeros of either sign, all equal.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        steps = [] if workload.traces else [[sizes["rows"], sizes["vocab"]]]
        for trace in workload.traces:
            lines = (Path(__file__).parent / trace).read_text().splitlines()
            steps += [json.loads(line) for line in lines[1:] if line.strip()]
        device = torch.get_default_device()
        generator = torch.Generator(device=device).manual_seed(seed)
        groups = []
        for rows, vocab in steps:
            logits = torch.randn(rows, vocab, generator=generator, device=device).bfloat16().float()
            kind = torch.randint(4, (rows, 1), generator=generator, device=device)
            nan_at = torch.randint(vocab, (rows, 8), generator=generator, device=device)
            with_nan = logits.scatter(1, nan_at, torch.nan)
            logits = torch.where(kind == 1, with_nan, logits)
            groups.append({"logits": torch.where(kind == 2, logits * 0.0, logits)})
        return groups
