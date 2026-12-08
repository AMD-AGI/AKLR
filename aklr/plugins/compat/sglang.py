# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compatibility patches of sglang."""

from __future__ import annotations

from collections.abc import Callable

from aklr.core.compat import register_patch, rewrite_source

__all__ = ["situ_gate_mode_follows_weights"]


# SGLang v0.5.23 tells aiter gate_mode "separated" for SiTU while it holds the MoE's w13 gate/up-interleaved under
# AITER_SITUV2_A8W4. Its image's aiter reads that layout whatever gate_mode says; the stack AITER reads the layout
# gate_mode names (ROCm/aiter#6464), so the call computes wrong there. SGLang passes INTERLEAVE since
# sgl-project/sglang#51000: that fix, on v0.5.23 with that AITER.
@register_patch(
    "sglang.moe_aiter.situ_gate_mode",
    requires={"sglang": "0.5.23", "aiter": "@a6c759b1fc700cbe856ebc57770c549ac010ea3b"},
    replace="sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run",
)
def situ_gate_mode_follows_weights(run: Callable) -> Callable:
    """``AiterRunnerCore.run`` passing aiter the gate/up layout SGLang holds SiTU's w13 in."""
    return rewrite_source(
        run,
        "\n"
        '            extra["gate_mode"] = GateMode.SEPARATED.value\n'
        "            if self.config.gemm1_alpha is not None:\n",
        "\n"
        "            from sglang.srt.layers.quantization.mxfp4 import _aiter_situ_uses_gu_interleaved_weights\n\n"
        "            interleaved = is_gfx95 and _aiter_situ_uses_gu_interleaved_weights()\n"
        '            extra["gate_mode"] = (GateMode.INTERLEAVE if interleaved else GateMode.SEPARATED).value\n'
        "            if self.config.gemm1_alpha is not None:\n",
    )
