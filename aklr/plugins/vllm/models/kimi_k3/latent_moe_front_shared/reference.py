# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The small latent-MoE front (``kimi_k3_latent_moe_front_small``'s reference and check, unchanged) and the shared
experts of the same rows as ``kimi_k3_layer_post``'s reference has them: vLLM's ``KimiMLP`` on one rank
(``models/kimi_k3/amd/linear.py``), its gate | up projection rounded to bf16, vLLM's SiTU of the two halves rounded
to bf16, its down projection rounded to bf16. Nothing else is rounded in between: the sums are exact ones.

A kernel sums each product in float32 in its own order and has its own exp2 and reciprocal, so its ``shared`` is
held to the contract's bound on the whole tensor, not to these bits."""

import torch

from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small.reference import (
    KimiK3LatentMoeFrontSmallReference,
)

__all__ = [
    "SITU_BETA",
    "SITU_LINEAR_BETA",
    "KimiK3LatentMoeFrontSharedReference",
    "shared_partial",
    "situ",
    "with_shared",
]

SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0


def situ(gate, up):
    """vLLM's SiTU of a gate and an up value: 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)."""
    return (
        SITU_BETA
        * torch.tanh(gate / SITU_BETA)
        * torch.sigmoid(gate)
        * (SITU_LINEAR_BETA * torch.tanh(up / SITU_LINEAR_BETA))
    )


def shared_partial(x, shared_gate_up_weight, shared_down_weight):
    """The rank's shared partial [rows, hidden] in bf16: down(situ(gate(x), up(x))), the gate | up projection and
    the activation each rounded to bf16 before the next step reads them, the result rounded to bf16."""
    rows = x.double()
    gate, up = (rows @ shared_gate_up_weight.double().T).to(torch.bfloat16).double().chunk(2, dim=-1)
    hidden = situ(gate, up).to(torch.bfloat16).double()
    return (hidden @ shared_down_weight.double().T).to(torch.bfloat16)


def with_shared(expected, n_outputs, shared):
    """``expected`` with ``shared`` after its first ``n_outputs`` entries: a reference lists the op's outputs
    first, in the contract's order, and only then what its check reads."""
    entries = list(expected.items())
    return dict([*entries[:n_outputs], ("shared", shared), *entries[n_outputs:]])


class KimiK3LatentMoeFrontSharedReference(KimiK3LatentMoeFrontSmallReference):
    def reference(self, *, x, shared_gate_up_weight, shared_down_weight, **front):
        """The small front's ten outputs, ``shared``, and what its check reads (its reference's)."""
        shared = shared_partial(x, shared_gate_up_weight, shared_down_weight).to(x.dtype)
        return with_shared(super().reference(x=x, **front), 10, shared)
