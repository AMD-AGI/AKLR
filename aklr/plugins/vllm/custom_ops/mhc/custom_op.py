# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers import mhc

from aklr.core.runtime import dispatcher, select
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.mhc import operator


@vllm_custom_op(target="vllm.model_executor.layers.mhc.HCHeadOp", version="==0.35.0")
class AklrHCHeadOp(mhc.HCHeadOp):  # type: ignore[misc]  # vLLM is absent at lint time
    """Dispatch the final reduction of DeepSeek's residual streams on ROCm."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.HCHead, fallback=super().forward_hip)

    def forward_hip(
        self,
        hidden_states: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_norm_eps: float,
        hc_eps: float,
    ) -> torch.Tensor:
        return self._dispatch(hidden_states, hc_fn, hc_scale, hc_base, rms_norm_eps, hc_eps)


@vllm_custom_op(target="vllm.model_executor.layers.mhc.MHCPostOp", version="==0.35.0")
class AklrMHCPostOp(mhc.MHCPostOp):  # type: ignore[misc]  # vLLM is absent at lint time
    """Serve the ROCm MHCPostOp call or run vLLM's original implementation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.MHCPost, fallback=super().forward_hip)

    def forward_hip(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
    ) -> torch.Tensor:
        return self._dispatch(x, residual, post_layer_mix, comb_res_mix)


@vllm_custom_op(target="vllm.model_executor.layers.mhc.MHCPreOp", version="==0.35.0")
class AklrMHCPreOp(mhc.MHCPreOp):  # type: ignore[misc]  # vLLM is absent at lint time
    """Serve the ROCm MHCPreOp call or run vLLM's original implementation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.MHCPre, fallback=super().forward_hip)

    def forward_hip(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        n_splits: int = 1,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._dispatch(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            n_splits,
            norm_weight,
            norm_eps,
        )


@vllm_custom_op(target="vllm.model_executor.layers.mhc.MHCPreDelayedOp", version="==0.35.0")
class AklrMHCPreDelayedOp(mhc.MHCPreDelayedOp):  # type: ignore[misc]  # vLLM is absent at lint time
    """Serve the ROCm MHCPreDelayedOp call or run vLLM's original implementation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        native = super().forward_hip

        def dispatch(*inputs: Any) -> Any:
            # Without a previous sublayer the first returned tensor aliases residual.
            # A torch custom op cannot return this alias, even on a dispatcher miss.
            choice = select(operator.MHCPreDelayed, inputs, {})
            return (native if choice is None else choice.run)(*inputs)

        self._dispatch = dispatch

    def forward_hip(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        pre_mix: torch.Tensor | None = None,
        x: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-06,
        sublayer_out: torch.Tensor | None = None,
        post_layer_mix: torch.Tensor | None = None,
        comb_res_mix: torch.Tensor | None = None,
        fn_packed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._dispatch(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix,
            x,
            norm_weight,
            norm_eps,
            sublayer_out,
            post_layer_mix,
            comb_res_mix,
            fn_packed,
        )


@vllm_custom_op(target="vllm.model_executor.layers.mhc.MHCFusedPostPreOp", version="==0.35.0")
class AklrMHCFusedPostPreOp(mhc.MHCFusedPostPreOp):  # type: ignore[misc]  # vLLM is absent at lint time
    """Serve the ROCm MHCFusedPostPreOp call or run vLLM's original implementation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.MHCFusedPostPre, fallback=super().forward_hip)

    def forward_hip(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        n_splits: int = 1,
        tile_n: int = 1,
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._dispatch(
            x,
            residual,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            n_splits,
            tile_n,
            norm_weight,
            norm_eps,
        )
