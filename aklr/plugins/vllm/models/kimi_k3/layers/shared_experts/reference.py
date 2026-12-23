# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR


class KimiK3SharedExpertsReference(Reference):
    """The shared experts in torch, in float32 but where vLLM rounds to bf16: the gate-up projection, the
    SiTU product and the down projection.
    """

    # On CPU, vLLM's native path is 66 to 78 dB from the original double-precision calculation, and one
    # keeping the gate-up and SiTU in float32 without the two bf16 roundings scores 48.6 to 49.1 dB.
    criteria = {"output": {torch.bfloat16: BF16_SNR}}

    def run(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        beta: float,
        linear_beta: float,
        reduce_results: bool,
        gate_up_quant_method: str,
        down_quant_method: str,
    ) -> torch.Tensor:
        gate_up = (x.float() @ gate_up_weight.float().T).to(torch.bfloat16).float()
        gate, up = gate_up.chunk(2, dim=-1)
        activated = (
            beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * linear_beta * torch.tanh(up / linear_beta)
        )
        return (activated.to(torch.bfloat16).float() @ down_weight.float().T).to(torch.bfloat16)
