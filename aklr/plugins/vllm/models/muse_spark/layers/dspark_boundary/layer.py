# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A boundary between two sublayers of Muse Spark's DSpark draft, served by AKLR in the drafts it is written
for. It reaches from one layer into the next, so the backbone holds it and no layer does.
"""

from typing import Any

import torch
from vllm import envs
from vllm.models.muse_spark.common.layers import MuseSparkNormPreservingResidualConnection, MuseSparkRMSNorm

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.muse_spark.layers.dspark_boundary import operator


class AklrMuseSparkDSparkBoundary:
    """A sublayer's post-norm and gated add, and the input norm of what follows: the kernel picked for a call,
    else vLLM's modules one after the other. It is no nn.Module: the modules are the layers', and would be
    listed twice.
    """

    def __init__(
        self,
        post_norm: MuseSparkRMSNorm,
        add: MuseSparkNormPreservingResidualConnection,
        pre_norm: MuseSparkRMSNorm,
    ) -> None:
        self.post_norm = post_norm
        self.add = add
        self.pre_norm = pre_norm
        self._dispatch = dispatcher(
            operator.MuseSparkDSparkBoundary,
            fallback=lambda branch, stream, *held: self._vllm_boundary(branch, stream),
        )

    def __call__(self, branch: torch.Tensor, stream: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The input of what follows, and the residual stream after the add."""
        return self._dispatch(  # type: ignore[no-any-return]  # dispatcher's functions are typed Any
            branch,
            stream,
            # None until vLLM materializes them after loading: the call is then vLLM's
            getattr(self.add, "alpha", None),
            getattr(self.add, "beta", None),
            self.pre_norm.weight,
            self.post_norm.variance_epsilon,
            self.post_norm.fused_gain_center,
            self.pre_norm.variance_epsilon,
            self.pre_norm.fused_gain_center,
            self.post_norm.weight,
        )

    def _vllm_boundary(self, branch: torch.Tensor, stream: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The calls of vLLM's MuseSparkDSparkDecoderLayer.forward between two sublayers."""
        stream = self.add(stream=stream, branch=self.post_norm(branch))
        return self.pre_norm(stream.to(branch.dtype), out_dtype=branch.dtype), stream

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a draft of this config, such as "the draft's residual
        stream is torch.bfloat16, not float32". With any, the draft runs vLLM's forward.
        """
        config = vllm_config.model_config.hf_config
        reasons = []
        if envs.VLLM_BATCH_INVARIANT:
            reasons.append("VLLM_BATCH_INVARIANT is on")
        if not config.use_residual_gate:
            reasons.append("the draft has no residual gate (use_residual_gate is off)")
        if config.residual_dtype != torch.float32:
            reasons.append(f"the draft's residual stream is {config.residual_dtype}, not float32")
        if vllm_config.model_config.dtype != torch.bfloat16:
            reasons.append(f"the draft's dtype is {vllm_config.model_config.dtype}, not bf16")
        if not config.norm_affine:
            reasons.append("the draft's input norms have no weight (norm_affine is off)")
        if config.post_norm_affine:
            reasons.append("a post-norm's weight scales its output, not its input (post_norm_affine is on)")
        return reasons
