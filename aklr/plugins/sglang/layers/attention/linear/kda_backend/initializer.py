# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Workload

BESIDE = 7  # slots of the pool no sequence of the prefill has


class KdaConvolvePrefillInitializer(Initializer):
    """A group of inputs per prefill of the workload's traces, files of the tokens each of its sequences has
    in it and had before: [{"lengths": [1000, 24], "prefixes": [0, 8192]}, ...].

    mixed_qkv is a slice of the columns of a wider tensor and conv_states a view of [slots, history,
    conv_dim], as sglang's are. The state of a sequence without a prefix is not zero: it is not to be read.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if not workload.traces:
            raise NotImplementedError("the lengths of a prefill's sequences are in a trace")
        sizes = {name: axis.size for name, axis in workload.axes.items() if isinstance(axis, FixedValue)}
        conv_dim, taps = sizes["conv_dim"], sizes["taps"]
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)

        def normal(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=generator)

        groups = []
        for trace in workload.traces:
            for step in json.loads((Path(__file__).parent / trace).read_text()):
                lengths, prefixes = step["lengths"], step["prefixes"]
                slots = len(lengths) + BESIDE
                order = torch.randperm(slots, generator=generator)[: len(lengths)]
                states = normal(slots, taps - 1, conv_dim).to(torch.bfloat16)
                groups.append(
                    {
                        "mixed_qkv": normal(sum(lengths), conv_dim + conv_dim // 3).bfloat16()[:, :conv_dim],
                        "conv_states": states.transpose(1, 2),
                        "cache_indices": order.int(),
                        "conv_weights": normal(conv_dim, taps) / taps**0.5,
                        "query_start_loc": torch.tensor([0, *lengths]).cumsum(0).int(),
                        "extend_prefix_lens": torch.tensor(prefixes, dtype=torch.int32),
                    }
                )
        return groups
