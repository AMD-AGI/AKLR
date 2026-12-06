# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs between the tail's two all-reduces (``_shard_up_proj_tail``): its RMSNorm layer on the latent,
then ``hidden_shard.addmm_(latent, up_proj_shard.t())`` into this rank's columns of the shared output, in place."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3LatentUpProjBaseline"]

# vLLM's RMSNorm layers by (width, eps, device): made once, not in a timed call
_NORMS: dict = {}


def _vllm_norm(norm_weight, eps):
    key = (norm_weight.shape[0], eps, norm_weight.device)
    if key not in _NORMS:
        try:
            from vllm.config import VllmConfig, set_current_vllm_config
            from vllm.model_executor.layers.layernorm import RMSNorm
        except ImportError as e:
            raise NotImplementedError("vLLM's latent norm needs vLLM") from e
        with set_current_vllm_config(VllmConfig()):
            _NORMS[key] = RMSNorm(norm_weight.shape[0], eps=eps).to(norm_weight.device, norm_weight.dtype)
    norm = _NORMS[key]
    norm.weight.data = norm_weight
    return norm


def _served_norm(latent, norm_weight, eps):
    """The latent RMSNorm as the served recipe runs it: vLLM's IR op dispatch puts aiter's kernel first under CUDA
    graphs with VLLM_ROCM_USE_AITER (and its RMSNorm switch, on by default) on ROCm
    (``platforms/rocm.py``, ``get_ir_op_priority``), which it calls through ``rocm_aiter_ops.rms_norm``; a vLLM
    config made outside a server sets no priority and its layer would run the native torch ops instead."""
    try:
        from vllm import envs
        from vllm._aiter_ops import rocm_aiter_ops
    except ImportError as e:
        raise NotImplementedError("vLLM's latent norm needs vLLM") from e
    if envs.VLLM_ROCM_USE_AITER and envs.VLLM_ROCM_USE_AITER_RMSNORM:
        return rocm_aiter_ops.rms_norm(latent, norm_weight, eps)
    return _vllm_norm(norm_weight, eps)(latent)


class KimiK3LatentUpProjBaseline(OpBaseline):
    def baseline(self, *, latent, norm_weight, up_weight, shared, eps=1e-5, normed=None, storage="row_major"):
        """vLLM's latent norm and its in-place addmm; ``shared`` holds the result as vLLM leaves it."""
        out = _served_norm(latent, norm_weight, eps)
        shared.addmm_(out, up_weight.t())
        return {"normed": out, "shared": shared}
