# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gated residual of a Qwen3.8-Flash-Next decoder layer's block, AKLR's in the place of sglang's
GatedResidual: a block's write-back works out the next block's input as well.
"""

from typing import Any, NamedTuple

import torch
from sglang.srt.layers.hyperconnection import GatedResidual
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_gfx95_supported

from aklr.core.runtime import select
from aklr.plugins.sglang.models.qwen38_flash_next.hyper_connection.operator import Qwen38HyperConnection


class _NextInput(NamedTuple):
    """What a kernel has worked out for the next block."""

    mixed_input: torch.Tensor
    inject_logits: torch.Tensor


class AklrQwen38HyperConnection(GatedResidual):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang calls combine_and_normalize of a block and then mix of the next one, and hands what the first
    has normalized on to the second. Where a kernel is picked for the two, the first computes both and hands
    on a _NextInput, which the second returns. Every other call is sglang's own.

    The residuals mix gives with a block's input, for the block's write-back, are then the streams, None for
    the normalized streams, which are not kept, and the logits of the write-back's gates. Else they are
    sglang's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # the write-back before this block is given hc_norm alone; in a tuple, so it is no module of hc_norm's
        self.hc_norm.mixer = (self,)

    def mix(self, hyper_input: torch.Tensor, normalized_input: Any = None) -> tuple[torch.Tensor, Any]:
        if isinstance(normalized_input, _NextInput):
            return normalized_input.mixed_input, (hyper_input, None, normalized_input.inject_logits)
        return super().mix(hyper_input, normalized_input)

    def combine_and_normalize(
        self, block_output: torch.Tensor, residuals: Any, next_norm: Any
    ) -> tuple[torch.Tensor, Any]:
        joined = self._joined(block_output, residuals, next_norm) if next_norm is not None else None
        if joined is not None:
            return joined
        if residuals[1] is None:
            return self.combine(block_output, residuals), None
        return super().combine_and_normalize(block_output, residuals, next_norm)

    def combine(self, block_output: torch.Tensor, residuals: Any) -> torch.Tensor:
        """sglang's own, but for residuals that hold the logits of a kernel: with these the write-back alone,
        in float32 and rounded to bf16 as sglang's.
        """
        residual, normed, inject_logits = residuals
        if normed is not None:
            return super().combine(block_output, residuals)
        new_residual = torch.empty_like(residual)
        torch.addcmul(
            residual.unflatten(-1, (self.hc_count, self.hidden_size)),
            block_output.unsqueeze(-2),
            torch.sigmoid(inject_logits).unsqueeze(-1),
            value=2,
            out=new_residual.unflatten(-1, (self.hc_count, self.hidden_size)),
        )
        return new_residual

    def _joined(
        self, block_output: torch.Tensor, residuals: Any, next_norm: Any
    ) -> tuple[torch.Tensor, _NextInput] | None:
        """The streams with the block's output and what the next block is to be given, by the kernel picked
        for the call; None where there is none.
        """
        residual, normed, inject_logits = residuals
        if normed is not None:  # as the logits will be, to pick a kernel by
            inject_logits = residual.new_empty((residual.shape[0], self.hc_count), dtype=torch.float32)
        (following,) = next_norm.mixer
        # the last mix has no write-back: the logits worked out for it are nobody's
        inject = following if hasattr(following, "block_inject_weight") else self
        after = (
            next_norm.weight,
            next_norm.variance_epsilon,
            following.input_mix_weight_down.weight,
            following.input_mix_weight_up.weight,
            inject.block_inject_weight.weight,
        )
        choice = select(Qwen38HyperConnection, (block_output, residual, inject_logits, *after), {})
        if choice is None:
            return None
        if normed is not None:
            weight = self.block_inject_weight.weight
            inject_logits = torch.mm(normed, weight.T, out_dtype=torch.float32) / self.hc_count
        mixed_input, new_residual, next_logits = choice.run(block_output, residual, inject_logits, *after)
        return new_residual, _NextInput(mixed_input, next_logits)

    @classmethod
    def config_disable_reasons(cls, config: Any, quant_config: Any) -> list[str]:
        """Reasons why this class does not serve a model of this config here, such as "the GPU is not gfx950".
        With any, the model is built with sglang's.
        """
        reasons = []
        if not is_gfx95_supported():
            reasons.append("the GPU is not gfx950")
        # across GPUs sglang hands on parts of the normalized streams, which this class does not keep
        if get_parallel().tp_size != 1:
            reasons.append(f"tensor parallel size {get_parallel().tp_size} is not 1")
        return reasons
