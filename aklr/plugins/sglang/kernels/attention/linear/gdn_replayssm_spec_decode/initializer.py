# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class CommitGdnReplayssmCircularInitializer(Initializer):
    """A group of inputs per step. A workload fixed in full is one step; any other names traces, a file a
    line per step after its first, which says where the steps are from: [sequences, slots, rows, cursors],
    the requests of a step and the sizes of the server's pools.

        {"source": "..."}
        [4, 10, 10, 10]
        [48, 98, 98, 98]

    The requests' state slots are distinct ones of the lower half of the slots, the last request padding
    where there are several; their track slots distinct ones of the upper half; their ring rows distinct,
    each a row of the rings and of the cursors.
    A ring has up to ring_len // 4 records, a verify step's accepted tokens, from anywhere in it, and folds
    or not; a request accepted 1 to ring_len // 4 tokens and tracks one of them or none. The checkpoints,
    updates and keys are N(0, 1), an update or key split into its bf16 rounding and what that left; the
    log decays are in (-1, 0]. The workload fixes every axis but those of a step.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {n: value.value for n, value in workload.inputs.items() if isinstance(value, ScalarValue)}
        dtypes = {n: value.dtype for n, value in workload.inputs.items() if isinstance(value, TensorValue)}
        fixed = ("layers", "v_heads", "k_heads", "ring_len", "value_dim", "key_dim")
        if not set(fixed) <= sizes.keys():
            raise ValueError(f"a workload fixes {', '.join(fixed)}: no trace has them")
        steps = [] if workload.traces else [[sizes[n] for n in ("sequences", "slots", "rows", "cursors")]]
        for trace in workload.traces:
            lines = (Path(__file__).parent / trace).read_text().splitlines()
            steps += [json.loads(line) for line in lines[1:] if line.strip()]
        device = torch.get_default_device()
        generator = torch.Generator(device=device).manual_seed(seed)
        layers, v_heads, k_heads = sizes["layers"], sizes["v_heads"], sizes["k_heads"]
        length, value_dim, key_dim = sizes["ring_len"], sizes["value_dim"], sizes["key_dim"]

        def normal(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=generator, device=device)

        def below(high: int, count: int) -> torch.Tensor:
            return torch.randint(high, (count,), generator=generator, device=device)

        def distinct(high: int, count: int) -> torch.Tensor:
            return torch.randperm(high, generator=generator, device=device)[:count]

        groups = []
        for sequences, slots, rows, cursors in steps:
            update = normal(layers, rows, v_heads, length, value_dim)
            key = normal(layers, rows, k_heads, length, key_dim)
            state_slots = distinct(slots // 2, sequences)
            if sequences > 1:
                state_slots[-1] = -1
            step = {
                "checkpoint_state": normal(layers, slots, v_heads, value_dim, key_dim),
                "d_cache": update,
                "k_cache": key,
                "g_cache": -torch.rand(layers, rows, v_heads, length, generator=generator, device=device),
                "d_residual_cache": update - update.to(torch.bfloat16),
                "k_residual_cache": key - key.to(torch.bfloat16),
                "state_batch_indices": state_slots,
                "replay_indices": distinct(min(rows, cursors), sequences),
                "write_pos": below(length // 4 + 1, cursors),
                "cache_base": below(length, cursors),
                "is_flush": below(2, cursors),
                "accept_lens": 1 + below(length // 4, sequences),
                "mamba_track_indices": slots // 2 + distinct(slots - slots // 2, sequences),
                "mamba_steps_to_track": below(length // 4 + 1, sequences) - 1,
            }
            groups.append({name: value.to(dtypes[name]) for name, value in step.items()} | scalars)
        return groups
