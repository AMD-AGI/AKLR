# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.attention.mla_attention import _DecodeConcatQuantFP8

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.mla_attention import operator


@vllm_custom_op(
    target="vllm.model_executor.layers.attention.mla_attention._DecodeConcatQuantFP8", version="==0.35.0"
)
class AklrDecodeConcatQuantFP8(_DecodeConcatQuantFP8):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's _DecodeConcatQuantFP8 with its forward served by AKLR: the kernel picked for a call, else
    vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # by the operator's names: a torch custom op may pass the optional inputs by name
        def original(
            decode_ql_nope: torch.Tensor,
            decode_q_pe: torch.Tensor,
            scale: torch.Tensor,
            static: bool,
            group_rows: int,
            group_cols: int,
            use_aiter: bool,
            num_token_padding: int | None = None,
            scale_ub: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return _DecodeConcatQuantFP8.forward(self, decode_ql_nope, decode_q_pe, scale, scale_ub)

        self._dispatch = dispatcher(operator.DecodeConcatQuantFP8, fallback=original)

    def forward(
        self,
        decode_ql_nope: torch.Tensor,
        decode_q_pe: torch.Tensor,
        scale: torch.Tensor,
        scale_ub: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._dispatch(
            decode_ql_nope,
            decode_q_pe,
            scale,
            self.static,
            self.group_shape.row,
            self.group_shape.col,
            self.use_aiter,
            self.num_token_padding,
            scale_ub,
        )
