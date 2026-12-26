# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline

# Where vLLM's post-norm is built: its weight is replaced by a call's at once, so it takes no GPU memory.
HOST = torch.device("cpu")
# Of the compiled call, for each dtype, constant and layout. Past torch's own limit of 8 it runs op by op
# without a word.
RECOMPILE_LIMIT = 64


class MuseSparkDSparkPostNormResidualBaseline(Baseline):
    """vLLM's post-norm forward on a MuseSparkRMSNorm or MuseSparkRMSNormWithInputScale of vLLM's holding the
    call's weight, then the add of MuseSparkNormPreservingResidualConnection.forward with its materialized
    coefficients, as vLLM's MuseSparkDSparkDecoderLayer.forward runs them. Which norm kernel vLLM runs is its
    own pick, by the device and the input's layout.

    Compiled, unlike the other baselines: MuseSparkDSparkModel has vLLM's support_torch_compile, so a server
    fuses the add into the norm.
    """

    def run(
        self,
        branch: torch.Tensor,
        stream: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        post_eps: float,
        post_gain_center: float,
        post_input_scale: bool,
        post_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm = _vllm_post_norm(
            branch.shape[-1], post_eps, post_gain_center, post_input_scale, post_weight is not None
        )
        if post_weight is not None:
            norm.weight.data = post_weight
        return _compiled_norm_and_add()(norm, branch, stream, alpha, beta)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the bytes the call must move: branch and stream in, the new stream out."""
        moved = inputs["branch"].nbytes + 2 * inputs["stream"].nbytes
        return {"GB/s": moved / ms / 1e6}


def _norm_and_add(
    norm: Any, branch: torch.Tensor, stream: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """The post-norm, then MuseSparkNormPreservingResidualConnection.forward once its coefficients are
    materialized.
    """
    out = alpha * stream + beta * norm(branch).to(stream.dtype)
    return out.to(stream.dtype)


@functools.cache
def _compiled_norm_and_add() -> Callable[..., torch.Tensor]:
    """_norm_and_add compiled by vLLM's own maybe_compile under a default config. vLLM's IR ops are traced
    through, as its model-level compilation lowers them. Raises at the recompile limit.
    """
    # on use: AKLR also loads without vLLM
    from torch._dynamo import config as dynamo_config
    from vllm import ir
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.custom_op import CustomOp

    with set_current_vllm_config(VllmConfig()):
        compiled = CustomOp.maybe_compile(SimpleNamespace(), _norm_and_add)

    def run(*args: Any) -> torch.Tensor:
        limit = dynamo_config.patch(recompile_limit=RECOMPILE_LIMIT, fail_on_recompile_limit_hit=True)
        with limit, ir.enable_torch_wrap(False):
            return compiled(*args)

    return run


@functools.cache
def _vllm_post_norm(hidden: int, eps: float, gain_center: float, input_scale: bool, has_weight: bool) -> Any:
    """A post-norm of vLLM's, built in bf16 on HOST as MuseSparkDecoderLayer builds the draft's: a
    MuseSparkRMSNormWithInputScale where the weight scales the input, a MuseSparkRMSNorm otherwise, with
    the gain centre the call's.
    """
    # on use: AKLR also loads without vLLM
    from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm, MuseSparkRMSNormWithInputScale

    norm_class = MuseSparkRMSNormWithInputScale if input_scale else MuseSparkRMSNorm
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)  # as vLLM's loader sets it while it builds a model
    try:
        with HOST:
            norm = norm_class(
                hidden,
                eps=eps,
                has_weight=has_weight,
                is_post_norm=True,
                zero_centered_gamma=gain_center != 0.0,
            )
    finally:
        torch.set_default_dtype(default)
    # the gain centre is calculate_gain_center's of the draft's config; this one is the call's
    norm.gain_center = gain_center
    return norm
