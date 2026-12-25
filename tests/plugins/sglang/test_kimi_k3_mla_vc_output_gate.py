###############################################################################
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
###############################################################################

"""Kimi-K3's MLA value projection and output gate: the two roundings of its sigmoid."""

from __future__ import annotations

import torch

from aklr.plugins.sglang.models.kimi_k3.contract import KIMI_K3_MLA_VC_OUTPUT_GATE

BF16 = torch.bfloat16


def test_the_sigmoid_is_rounded_to_bf16_unless_the_call_keeps_it_in_float32():
    """sglang's gate (and torch's two ops) multiply by a bf16 sigmoid; aiter's fused_sigmoid_mul, vLLM's gate with its
    AITER ops, by the float32 one. The reference rounds where each does, and the two differ."""
    generator = torch.Generator().manual_seed(1)
    latent = torch.randn(5, 12, 512, generator=generator).to(BF16)
    weight = (torch.randn(12, 128, 512, generator=generator) / 512**0.5).to(BF16)
    gate = torch.randn(5, 1536, generator=generator).to(BF16)
    values = torch.einsum("thk,hvk->thv", latent.float(), weight.float()).to(BF16).flatten(1).float()
    sigmoid = torch.sigmoid(gate.float())
    reference = KIMI_K3_MLA_VC_OUTPUT_GATE.reference.reference

    rounded = reference(latent=latent, vc_weight=weight, gate=gate)["output"]
    kept = reference(latent=latent, vc_weight=weight, gate=gate, fp32_sigmoid=True)["output"]

    torch.testing.assert_close(rounded, (values * sigmoid.to(BF16).float()).to(BF16), rtol=0, atol=0)
    torch.testing.assert_close(kept, (values * sigmoid).to(BF16), rtol=0, atol=0)
    assert not torch.equal(rounded, kept)
