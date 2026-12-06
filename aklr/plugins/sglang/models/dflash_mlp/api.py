# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.dflash_mlp.contract import DFLASH_MLP_GATE_UP_SILU

__all__ = ["dflash_mlp_gate_up_silu"]

_MODULE = "sglang.srt.models.dflash"
_LOGGER = logging.getLogger(__name__)
_SAID: set[str] = set()


@api(DFLASH_MLP_GATE_UP_SILU)
def dflash_mlp_gate_up_silu(x, weight, out=None): ...


# Served in CUDA graph capture and eagerly alike: a capture records only a Point an eager call warmed.
@sglang_route(f"{_MODULE}.DFlashMLP.forward", versions=("0.5.24.dev809",))
def _forward(self, x):
    """DFlashMLP.forward with its gate_up projection and SiLU x up as one op; the down projection (and its
    all-reduce) is the module's own."""
    weight = _gate_up_weight(self, x)
    if weight is None:
        _said(
            f"stands aside at {tuple(x.shape)} rows x hidden: {FallbackReason.OUT_OF_CONTRACT.value} (the module)"
        )
        return FallbackReason.OUT_OF_CONTRACT
    rows, inter = x.shape[0], weight.shape[0] // 2
    sizes = f"gate | up weight {tuple(weight.shape)}, {inter} columns out"
    # the contract's inter_size is in no input's shape (the weight has 2 * inter_size rows, a derived axis), so
    # the call is keyed by the output it is handed: without one the dispatcher finds no key (out_of_contract)
    out = dflash_mlp_gate_up_silu(x=x, weight=weight, out=x.new_empty((rows, inter)))
    if isinstance(out, FallbackReason):
        _said(f"stands aside at {rows} rows: {out.value} ({sizes})")
        return out
    _said(
        f"serves {rows} rows: gate_up projection and SiLU x up in one launch ({sizes}), then sglang's down_proj"
    )
    return self.down_proj(out)[0]


def _said(line: str) -> None:
    """Log a line of this route's once per process."""
    if line not in _SAID:
        _SAID.add(line)
        _LOGGER.warning("aklr dflash mlp %s", line)


def _gate_up_weight(self, x):
    """gate_up_proj's weight where DFlashMLP.forward runs gate_up_proj as UnquantizedLinearMethod.apply on that
    contiguous bf16 tensor, without a bias, an output gather or a sequence-parallel input, and act_fn is
    SiluAndMul (not the swigluoai partial) on 2-D bf16 rows; else None."""
    from sglang.srt.layers.activation import SiluAndMul
    from sglang.srt.layers.linear import MergedColumnParallelLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang.srt.runtime_context import get_forward

    linear = self.gate_up_proj
    if (
        type(self.act_fn) is not SiluAndMul
        or type(linear) is not MergedColumnParallelLinear
        or "forward" in vars(linear)
        or type(linear.quant_method) is not UnquantizedLinearMethod
        or linear.bias is not None
        or linear.gather_output
        or getattr(linear, "use_intel_amx_backend", False)
        or getattr(linear, "set_lora", False)
        or type(linear.weight.data) is not torch.Tensor
        or linear.weight.dtype != torch.bfloat16
        or not linear.weight.is_contiguous()
        or linear.weight.dim() != 2
        or linear.weight.shape[0] % 2
        or x.dim() != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or get_forward().sp_active
    ):
        return None
    return linear.weight
