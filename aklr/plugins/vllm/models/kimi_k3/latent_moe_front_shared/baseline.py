# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What runs for these outputs without the op, by what the image has.

The front is ``kimi_k3_latent_moe_front_small``'s baseline: on vLLM's Kimi-K3.1 image amd_kernels' two entries as
``akr_moe.forward`` calls them (``models/kimi_k3/amd/akr_moe.py``), the router with its sort and the latent down
projection with its quantizer; elsewhere the stock pieces. Then the shared experts as vLLM's ``KimiMLP`` runs them
(``models/kimi_k3/amd/linear.py``), three launches on the calling stream: the gate | up projection (a GEMM), vLLM's
SiTU of the two halves (its ``SituAndMul``) and the down projection (a GEMM).

That is the layer's chain with the shared experts inline (``VLLM_KIMI_AKR_SHARED_AUX=0``): five launches one after
the other, the ones this op's single launch stands for. As served by default, vLLM forks the three shared launches
onto an auxiliary stream after the down projection and joins them before the layer's tail; a timing of one stream
cannot hold that, and the op's speedup against this chain is not the served step's.

Without vLLM (AKLR's own tests on a CPU) the activation is the reference's formula in float32 on the bf16 halves,
rounded to bf16: one more torch step."""

import torch.nn.functional as F

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_shared.reference import (
    SITU_BETA,
    SITU_LINEAR_BETA,
    situ,
)
from aklr.plugins.vllm.models.kimi_k3.latent_moe_front_small.baseline import KimiK3LatentMoeFrontSmallBaseline

__all__ = ["KimiK3LatentMoeFrontSharedBaseline"]

# vLLM's SiTU activation by device (the torch step where this process has no vLLM): made once, not in a timed call
_SITU: dict = {}


def _on_gpu(tensor) -> bool:
    """Whether the call is on a GPU: vLLM's GEMMs and its SiTU kernel run there."""
    return tensor.is_cuda


def _torch_situ(gate_up):
    """The reference's SiTU of gate | up (along the last dim) in float32, rounded to the halves' dtype."""
    gate, up = gate_up.float().chunk(2, dim=-1)
    return situ(gate, up).to(gate_up.dtype)


def _vllm_situ(device):
    """vLLM's ``SituAndMul`` (gate | up along the last dim -> the gated product) on ``device``, or the torch step
    where vLLM is not installed."""
    if device not in _SITU:
        try:
            from vllm.config import VllmConfig, set_current_vllm_config
            from vllm.model_executor.layers.activation import SituAndMul
        except ImportError:
            _SITU[device] = _torch_situ
        else:
            with set_current_vllm_config(VllmConfig()):
                _SITU[device] = SituAndMul(beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA).to(device)
    return _SITU[device]


class KimiK3LatentMoeFrontSharedBaseline(OpBaseline):
    def __init__(self):
        self._front = KimiK3LatentMoeFrontSmallBaseline()

    def baseline(self, *, x, shared_gate_up_weight, shared_down_weight, shared=None, **front):
        """The small front's baseline on the front's tensors, then vLLM's shared experts on the same rows: a new
        ``shared`` tensor, whatever ``shared`` is."""
        outputs = dict(self._front.baseline(x=x, **front))
        if _on_gpu(x):
            hidden = _vllm_situ(x.device)(F.linear(x, shared_gate_up_weight))
            outputs["shared"] = F.linear(hidden, shared_down_weight)
        else:
            # a CPU's bf16 product may round as it adds: float32 copies, rounded once
            hidden = _torch_situ(F.linear(x.float(), shared_gate_up_weight.float()).to(x.dtype))
            outputs["shared"] = F.linear(hidden.float(), shared_down_weight.float()).to(x.dtype)
        return outputs
