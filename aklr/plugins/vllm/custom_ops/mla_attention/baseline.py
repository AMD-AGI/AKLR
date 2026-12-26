# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline


class DecodeConcatQuantFP8Baseline(Baseline):
    """The forward of vLLM's _DecodeConcatQuantFP8, of an object built as MLAAttention builds it under vLLM's
    default config, with AITER on or off as in the call. Its forward_native is compiled.
    """

    def run(
        self,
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
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1" if use_aiter else "0"))
            rocm_aiter_ops.refresh_env_variables()
            quant, forward = _vllm_decode_concat_quant_fp8(
                static, group_rows, group_cols, num_token_padding, use_aiter
            )
            if quant.use_aiter != use_aiter:
                raise ValueError(
                    f"vLLM built _DecodeConcatQuantFP8 with use_aiter={quant.use_aiter}, the call has"
                    f" {use_aiter}"
                )
            return forward(quant, decode_ql_nope, decode_q_pe, scale, scale_ub)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: the two query parts, and decode_q of a byte an element."""
        parts = (inputs["decode_ql_nope"], inputs["decode_q_pe"])
        moved = sum(part.nbytes + part.numel() for part in parts)
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_decode_concat_quant_fp8(
    static: bool, group_rows: int, group_cols: int, num_token_padding: int | None, use_aiter: bool
) -> tuple[Any, Any]:
    """An object of vLLM's _DecodeConcatQuantFP8, and vLLM's forward of the class, which runs vLLM's own code
    on the object also where AKLR's plugin has vLLM build its subclass. It is built under a default config.
    use_aiter, the setting the caller has made, is here to key the cache.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention.mla_attention import _DecodeConcatQuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    with set_current_vllm_config(VllmConfig()):
        quant = _DecodeConcatQuantFP8(
            static=static,
            group_shape=GroupShape(group_rows, group_cols),
            num_token_padding=num_token_padding,
            compile_native=True,
        )
    return quant, _DecodeConcatQuantFP8.forward
