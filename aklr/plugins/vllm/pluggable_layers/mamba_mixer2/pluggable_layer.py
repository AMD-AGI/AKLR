# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    Mamba2AttentionMetadata,
    MambaBackendEnum,
    MambaMixer2,
    is_conv_state_dim_first,
)

from aklr.core.runtime import select
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.mamba_mixer2.operator import MambaMixer2Decode


@vllm_pluggable_layer(target="vllm.model_executor.layers.mamba.mamba_mixer2.MambaMixer2", version="==0.35.0")
class AklrMambaMixer2(MambaMixer2):  # type: ignore[misc]  # vLLM is optional
    """Select inside vLLM's existing mamba_mixer2 torch op, which owns the compile boundary."""

    def conv_ssm_forward(self, projected_states: torch.Tensor, output: torch.Tensor) -> torch.Tensor | None:
        metadata = get_forward_context().attn_metadata
        step = metadata.get(self.prefix) if isinstance(metadata, dict) else None
        if (
            isinstance(step, Mamba2AttentionMetadata)
            and step.num_prefills == 0
            and step.num_decodes == step.num_decode_tokens == projected_states.shape[0] > 0
            and step.query_start_loc_d is None
            and step.num_accepted_tokens is None
            and step.state_indices_tensor_d is not None
            and not self.num_spec
            and not self.use_replayssm
            and self.activation in ("silu", "swish")
            and self.mamba_config.backend == MambaBackendEnum.TRITON
            and not self.mamba_config.enable_stochastic_rounding
        ):
            conv, ssm = self.kv_cache[:2]
            args = (
                projected_states,
                output,
                conv if is_conv_state_dim_first() else conv.transpose(1, 2),
                ssm,
                step.state_indices_tensor_d,
                self.conv_weights,
                self.A,
                self.D,
                self.dt_bias,
                self.conv1d.bias,
            )
            choice = select(MambaMixer2Decode, args, {})
            if choice is not None:
                choice.run(*args)
                return None
        return super().conv_ssm_forward(projected_states, output)
