# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs between the tail's two all-reduces (``_shard_up_proj_tail``), as served: the latent RMSNorm (aiter's
kernel), then ``hidden_shard.addmm_(latent, up_proj_shard.t())`` into this rank's columns of the shared output, in
place."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3LatentUpProjBaseline"]


def _served_norm(latent, norm_weight, eps):
    """The latent RMSNorm as the served recipe runs it, whatever this process's environment: the daily recipe sets
    VLLM_ROCM_USE_AITER (its RMSNorm switch on by default), so vLLM's IR op dispatch runs aiter's kernel under its CUDA
    graphs (``rocm_aiter_ops.rms_norm``: ``aiter.rms_norm``). A validate process sets neither, and vLLM's layer made
    there runs the native torch ops, a baseline several times slower than the one served."""
    try:
        import aiter
    except ImportError as e:
        raise NotImplementedError("the served latent norm needs aiter") from e
    return aiter.rms_norm(latent, norm_weight, eps)


class KimiK3LatentUpProjBaseline(OpBaseline):
    def baseline(self, *, latent, norm_weight, up_weight, shared, eps=1e-5, normed=None, storage="row_major"):
        """vLLM's latent norm and its in-place addmm; ``shared`` holds the result as vLLM leaves it."""
        out = _served_norm(latent, norm_weight, eps)
        shared.addmm_(out, up_weight.t())
        return {"normed": out, "shared": shared}
