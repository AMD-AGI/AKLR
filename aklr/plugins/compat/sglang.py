# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compatibility patches of sglang."""

from __future__ import annotations

from collections.abc import Callable

from aklr.core.compat import register_patch, rewrite_source

__all__ = ["situ_gate_mode_from_quant_info", "situ_interleaved_mxfp4_passes_its_gate_mode"]

# SGLang v0.5.23 tells aiter gate_mode "separated" for every SiTU MoE, while its MXFP4 method holds w13
# gate/up-interleaved under AITER_SITUV2_A8W4 (or without AITER_SITUV2_A4W4). Its image's aiter reads that layout
# whatever gate_mode says; the stack AITER reads the layout gate_mode names (ROCm/aiter#6464), so the call
# computes wrong there. sgl-project/sglang#51000 fixes it in two places, each patch here one of them: the MXFP4
# method passes INTERLEAVE in fused_moe_kwargs for the layers it interleaved, and the runner keeps on gfx95 the
# gate_mode a method passed. Other SiTU MoEs (FP8, MXFP4 dynamic) keep "separated". Either patch alone leaves
# v0.5.23's behavior.
_SITU_REQUIRES = {"sglang": "0.5.23", "aiter": "@a6c759b1fc700cbe856ebc57770c549ac010ea3b"}


@register_patch(
    "sglang.moe_aiter.situ_gate_mode",
    requires=_SITU_REQUIRES,
    replace="sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run",
)
def situ_gate_mode_from_quant_info(run: Callable) -> Callable:
    """``AiterRunnerCore.run`` keeping, on gfx95, a SiTU gate_mode the quant info's ``fused_moe_kwargs`` set."""
    return rewrite_source(
        run,
        "\n"
        '            extra["gate_mode"] = GateMode.SEPARATED.value\n'
        "            if self.config.gemm1_alpha is not None:\n",
        "\n"
        '            if not (is_gfx95 and "gate_mode" in extra):\n'
        '                extra["gate_mode"] = GateMode.SEPARATED.value\n'
        "            if self.config.gemm1_alpha is not None:\n",
    )


@register_patch(
    "sglang.mxfp4.situ_interleaved_gate_mode",
    requires=_SITU_REQUIRES,
    replace="sglang.srt.layers.quantization.mxfp4.Mxfp4MoEMethod._apply_aiter",
)
def situ_interleaved_mxfp4_passes_its_gate_mode(apply_aiter: Callable) -> Callable:
    """``Mxfp4MoEMethod._apply_aiter`` passing INTERLEAVE for a layer whose w13 it shuffled gate/up-interleaved
    for SiTU: on gfx95, ``process_weights_after_loading``'s AITER branch (the one that marks w13
    ``is_shuffled``), with ``_aiter_situ_uses_gu_interleaved_weights``, as #51000 marks the layer there."""
    return rewrite_source(
        apply_aiter,
        "        quant_info = AiterMoeQuantInfo(\n            w13_weight=w13_weight,\n",
        "        fused_moe_kwargs = None\n"
        "        if (\n"
        "            is_gfx95_supported()\n"
        '            and getattr(layer.w13_weight, "is_shuffled", False)\n'
        '            and getattr(layer.moe_runner_config, "activation", None) == "situ"\n'
        "            and _aiter_situ_uses_gu_interleaved_weights()\n"
        "        ):\n"
        "            from aiter.ops.flydsl.moe_common import GateMode\n\n"
        '            fused_moe_kwargs = {"gate_mode": GateMode.INTERLEAVE.value}\n'
        "        quant_info = AiterMoeQuantInfo(\n"
        "            fused_moe_kwargs=fused_moe_kwargs,\n"
        "            w13_weight=w13_weight,\n",
    )
