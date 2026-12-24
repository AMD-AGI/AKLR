# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The LM-head mixer (hc_head) of a verify step as one 512-thread block a row (``gfx950/hc_head.cuh``) instead of
SGLang's Triton program a row: the same fp32 op in another summation order, within 1 bf16 ulp of SGLang's; checked
at the first eager call."""

from __future__ import annotations

import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import (
    agreed,
    bf16_ulps,
    load,
    refused,
    route,
    routed,
)

NAME = "hc_head"

SGLANG_READS = {
    # the target's head, through this module name, looked up at the call
    "srt/models/deepseek_v4.py": (
        "from sglang.kernels.ops.layernorm.mhc_head import fused_hc_head",
        "norm_eps=self.norm_eps,\n                hc_eps=self.hc_eps,",
    ),
}


def run(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps) -> torch.Tensor:
    y = x.new_empty((x.shape[0], x.shape[2]))
    load("hc_head.cuh", "HcHeadKernel::run").run(
        x, hc_fn, hc_scale.reshape(1), hc_base, y, float(norm_eps), float(hc_eps), False
    )
    return y


def _why(orig, *args) -> str | None:
    ulps = bf16_ulps(run(*args), orig(*args))
    return None if ulps <= 1.0 else f"{ulps:.1f} bf16 ulps from SGLang's"


def _hc_head(orig, x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt=False):
    args = (x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps)
    # SGLang 1.0.0's 1 / (sqrt(mean) + eps) (other models' heads; DeepSeek-V4's passes none): the verdict
    # checks the default only
    if eps_outside_sqrt:
        return orig(*args, eps_outside_sqrt=eps_outside_sqrt)
    if not routed() or refused(NAME) or x.shape[0] == 0 or not agreed(NAME, lambda: _why(orig, *args)):
        return orig(*args)
    return run(*args)


def install() -> None:
    from sglang.kernels.ops.layernorm import mhc_head

    route(mhc_head, "fused_hc_head", _hc_head)
