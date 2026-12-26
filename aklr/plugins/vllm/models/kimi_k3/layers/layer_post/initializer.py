# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

GROUP = 32  # the columns an MXFP4 scale covers
BAND = 8  # AITER's shuffle_scale fills a row's scales up to a multiple of it
E8M0_BIAS = 127


class KimiK3LayerPostInitializer(Initializer):
    """N(0, 1) in bf16, but for the weights that project, N(0, 1 / fan-in), the norms' weights, 1 + N(0, 0.1),
    and a bias small beside the scores: one as wide as they are picks the same few experts for every token.
    The routed experts' weights are fp4 codes drawn evenly, at scales that give their values the spread of
    N(0, 1 / fan-in), times 0.5 to 2 by powers of two. What a rank has a share of is its own, the rest the
    same on every rank. The prefix of a layer that starts a block, which nothing reads, is NaN.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        m, h, n, latent = (sizes[name] for name in ("m", "h", "n", "latent"))
        device = torch.get_default_device()
        same = torch.Generator(device=device).manual_seed(seed)
        own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
        made = {
            "core": torch.randn(m, sizes["values"], generator=own),
            "prefix": torch.randn(m, h, generator=same),
            "blocks": torch.randn(m, sizes["b"], h, generator=same),
            "o_weight": _projection(h, sizes["values"], own),
            "res_norm_weight": 1 + 0.1 * torch.randn(h, generator=same),
            "res_qk_weight": torch.randn(h, generator=same) / h**0.5,
            "post_norm_weight": 1 + 0.1 * torch.randn(h, generator=same),
            "gate_weight": _projection(n, h, same),
            "down_weight": _projection(latent, h, same),
            "shared_gate_up_weight": _projection(sizes["shared_g"], h, own),
            "shared_down_weight": _projection(h, sizes["shared_inner"], own),
            "latent_norm_weight": 1 + 0.1 * torch.randn(latent, generator=same),
            "up_weight": _projection(sizes["columns"], latent, own),
        }
        if scalars["starts_block"]:
            made["prefix"].fill_(torch.nan)
        w1, w1_scale = _mxfp4_weight(n, sizes["g"], latent, own)
        w2, w2_scale = _mxfp4_weight(n, latent, sizes["g"] // 2, own)
        call = {name: value.to(torch.bfloat16) for name, value in made.items()} | {
            "expert_bias": torch.randn(n, generator=same) / 256,
            "w1": w1,
            "w1_scale": w1_scale,
            "w2": w2,
            "w2_scale": w2_scale,
        }
        return [{name: (call | scalars)[name] for name in self.definition.inputs}]


def _projection(rows: int, columns: int, draw: torch.Generator) -> torch.Tensor:
    return torch.randn(rows, columns, generator=draw) / columns**0.5


def _mxfp4_weight(
    experts: int, rows: int, columns: int, draw: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    # drawn evenly, the bytes are as even in tiles as row by row: no shuffle is needed for the values
    weight = torch.randint(256, (experts, rows, columns // 2), generator=draw, dtype=torch.uint8)
    weight = weight.view(torch.float4_e2m1fn_x2)
    weight.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    # codes drawn evenly have a root mean square of 2.9
    exponent = round(-math.log2(2.9 * columns**0.5))
    spread = torch.randint(-1, 2, (experts, rows, math.ceil(columns / GROUP / BAND) * BAND), generator=draw)
    return weight, (E8M0_BIAS + exponent + spread).to(torch.uint8)
