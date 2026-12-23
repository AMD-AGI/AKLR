# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline


class RotaryEmbeddingBaseline(Baseline):
    """vLLM's RotaryEmbedding.forward_native, which a server with vLLM's default compilation settings runs:
    there the rotary_embedding custom op is off, and the forward it calls is forward_native.
    """

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        is_neox_style: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        embedding, forward_native = _vllm_rotary_embedding(head_size, cos_sin_cache.shape[1], is_neox_style)
        embedding.cos_sin_cache = cos_sin_cache
        return forward_native(embedding, positions, query, key)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: query and key, read and written, positions, and a cache row a token."""
        key = inputs["key"]
        cache = inputs["cos_sin_cache"]
        moved = 2 * (inputs["query"].nbytes + (0 if key is None else key.nbytes)) + inputs["positions"].nbytes
        moved += inputs["positions"].numel() * cache.shape[1] * cache.element_size()
        return {"GB/s": moved / ms / 1e6}


class DeepseekV4ScalingRotaryEmbeddingBaseline(Baseline):
    """vLLM's DeepseekV4ScalingRotaryEmbedding.forward_native, which its forward_hip calls too."""

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
        rotary_dim: int,
        is_neox_style: bool,
        offsets: torch.Tensor | None = None,
        inverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        embedding, forward_native = _vllm_deepseek_v4_scaling_rotary_embedding(rotary_dim, is_neox_style)
        embedding.cos_sin_cache = cos_sin_cache
        return forward_native(embedding, positions, query, key, offsets, inverse)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: query and key, read and written, positions and offsets, and a cache row a
        token.
        """
        key, offsets, cache = inputs["key"], inputs["offsets"], inputs["cos_sin_cache"]
        moved = 2 * (inputs["query"].nbytes + (0 if key is None else key.nbytes)) + inputs["positions"].nbytes
        moved += 0 if offsets is None else offsets.nbytes
        moved += inputs["positions"].numel() * cache.shape[1] * cache.element_size()
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_deepseek_v4_scaling_rotary_embedding(rotary_dim: int, is_neox_style: bool) -> tuple[Any, Any]:
    """An object of vLLM's DeepseekV4ScalingRotaryEmbedding, whose cache run replaces, and vLLM's
    forward_native of the class, which runs vLLM's own code also where AKLR's plugin has vLLM build its
    subclass. Built under a default config, once for each rotary_dim and style.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
        DeepseekV4ScalingRotaryEmbedding,
    )

    with set_current_vllm_config(VllmConfig()):
        embedding = DeepseekV4ScalingRotaryEmbedding(
            rotary_dim, rotary_dim, 1, 10000, is_neox_style, 1.0, torch.bfloat16
        )
    return embedding, DeepseekV4ScalingRotaryEmbedding.forward_native


class Llama4VisionRotaryEmbeddingBaseline(Baseline):
    """vLLM's Llama4VisionRotaryEmbedding.forward_native, which its forward_cuda calls too."""

    def run(
        self, query: torch.Tensor, key: torch.Tensor, cos_sin_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding, forward_native = _vllm_llama4_vision_rotary_embedding()
        embedding.cos_sin_cache = cos_sin_cache
        return forward_native(embedding, query, key)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: query and key, read and written, and the cache."""
        moved = 2 * (inputs["query"].nbytes + inputs["key"].nbytes) + inputs["cos_sin_cache"].nbytes
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_llama4_vision_rotary_embedding() -> tuple[Any, Any]:
    """An object of vLLM's Llama4VisionRotaryEmbedding, whose cache run replaces, and vLLM's forward_native
    of the class, which runs vLLM's own code also where AKLR's plugin has vLLM build its subclass. Built
    under a default config, at the smallest sizes its cache is built at: 2 by 2 patches, 2 channels a head.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.llama4_vision_rope import Llama4VisionRotaryEmbedding

    with set_current_vllm_config(VllmConfig()):
        embedding = Llama4VisionRotaryEmbedding(4, 2, 4, 10000, False, torch.complex64)
    return embedding, Llama4VisionRotaryEmbedding.forward_native


class BailingMRotaryEmbeddingBaseline(Baseline):
    """vLLM's BailingMRotaryEmbedding.forward_native, which a server with vLLM's default compilation settings
    runs: there the rotary_embedding custom op is off.
    """

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        rotary_dim: int,
        spatial_size: int,
        is_neox_style: bool,
        enable_fp32_compute: bool,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding, forward_native = _vllm_bailing_mrotary_embedding(
            head_size, rotary_dim, spatial_size, is_neox_style
        )
        embedding.cos_sin_cache = cos_sin_cache
        return forward_native(embedding, positions, query, key, offsets)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: query and key, read and written, positions, and three cache rows a token."""
        cache = inputs["cos_sin_cache"]
        moved = 2 * (inputs["query"].nbytes + inputs["key"].nbytes) + inputs["positions"].nbytes
        moved += inputs["positions"].numel() * cache.shape[1] * cache.element_size()
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_bailing_mrotary_embedding(
    head_size: int, rotary_dim: int, spatial_size: int, is_neox_style: bool
) -> tuple[Any, Any]:
    """An object of vLLM's BailingMRotaryEmbedding, whose cache run replaces, its sections those that give
    spatial_size, its apply_rotary_emb vLLM's own, and vLLM's forward_native of the class, which runs vLLM's
    own code also where AKLR's plugin has vLLM build its subclasses. Built under a default config, once for
    each set of sizes and style.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding

    sections = [rotary_dim // 2 - spatial_size, spatial_size // 2, spatial_size // 2]
    with set_current_vllm_config(VllmConfig()):
        embedding = BailingMRotaryEmbedding(
            head_size, rotary_dim, 1, 10000, is_neox_style, torch.bfloat16, mrope_section=sections
        )
        embedding.apply_rotary_emb = _vllm_own_apply_rotary_emb(is_neox_style)
    return embedding, BailingMRotaryEmbedding.forward_native


class FourierRotaryEmbeddingBaseline(Baseline):
    """vLLM's FourierRotaryEmbedding.forward_native once its cache is built, which its forward_cuda calls
    too.
    """

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        update_cache: bool,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding, forward_native = _vllm_fourier_rotary_embedding(head_size, cos_sin_cache.shape[1])
        embedding.cos_sin_cache = cos_sin_cache
        return forward_native(embedding, positions, query, key, offsets)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: query and key, read and written, positions, and a cache row a token."""
        cache = inputs["cos_sin_cache"]
        moved = 2 * (inputs["query"].nbytes + inputs["key"].nbytes) + inputs["positions"].nbytes
        moved += inputs["positions"].numel() * cache[0].nbytes
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_fourier_rotary_embedding(head_size: int, key_heads: int) -> tuple[Any, Any]:
    """An object of vLLM's FourierRotaryEmbedding with a cache for each key head, its cache built, which run
    replaces, and vLLM's forward_native of the class, which runs vLLM's own code also where AKLR's plugin has
    vLLM build its subclass. Built under a default config, once for each head_size and number of key heads,
    with one position and one frequency: run gives the cache.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.fope import FourierRotaryEmbedding

    with set_current_vllm_config(VllmConfig()):
        embedding = FourierRotaryEmbedding(
            head_size=head_size,
            rotary_dim=head_size,
            max_position_embeddings=1,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
            init_cache=False,
            num_key_value_heads=key_heads,
            num_inv_freq=1,
            fope_sep_head=True,
            fope_init_factor=0.0,
        )
    embedding.update_cache = False  # its cache is the one run gives it
    return embedding, FourierRotaryEmbedding.forward_native


class Ernie45VLRotaryEmbeddingBaseline(Baseline):
    """vLLM's Ernie4_5_VLRotaryEmbedding.forward_native, which its forward_cuda calls too and which a
    server with vLLM's default compilation settings runs: there the rotary_embedding custom op is off.
    """

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        rotary_dim: int,
        mrope_section_h: int,
        mrope_section_w: int,
        mrope_section_t: int,
        is_neox_style: bool,
        enable_fp32_compute: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding, forward_native = _vllm_ernie45_vl_rotary_embedding(
            head_size, rotary_dim, mrope_section_h, mrope_section_w, mrope_section_t, is_neox_style
        )
        embedding.cos_sin_cache = cos_sin_cache
        return forward_native(embedding, positions, query, key)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: query and key, read and written, positions, and three cache rows a token."""
        cache = inputs["cos_sin_cache"]
        moved = 2 * (inputs["query"].nbytes + inputs["key"].nbytes) + inputs["positions"].nbytes
        moved += inputs["positions"].numel() * cache.shape[1] * cache.element_size()
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_ernie45_vl_rotary_embedding(
    head_size: int, rotary_dim: int, height: int, width: int, temporal: int, is_neox_style: bool
) -> tuple[Any, Any]:
    """An object of vLLM's Ernie4_5_VLRotaryEmbedding, whose cache run replaces, its sections [height,
    width, temporal], its apply_rotary_emb vLLM's own, and vLLM's forward_native of the class, which runs
    vLLM's own code also where AKLR's plugin has vLLM build its subclasses. Built under a default config,
    once for each set of sizes and style.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.ernie45_vl_rope import Ernie4_5_VLRotaryEmbedding

    with set_current_vllm_config(VllmConfig()):
        embedding = Ernie4_5_VLRotaryEmbedding(
            head_size,
            rotary_dim,
            1,
            10000,
            is_neox_style,
            torch.bfloat16,
            mrope_section=[height, width, temporal],
        )
        embedding.apply_rotary_emb = _vllm_own_apply_rotary_emb(is_neox_style)
    return embedding, Ernie4_5_VLRotaryEmbedding.forward_native


class MRotaryEmbeddingBaseline(Baseline):
    """vLLM's MRotaryEmbedding.forward_native, which a server with vLLM's default compilation settings
    runs: there the rotary_embedding custom op is off.
    """

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        rotary_dim: int,
        mrope_section_t: int,
        mrope_section_h: int,
        mrope_section_w: int,
        mrope_interleaved: bool,
        is_neox_style: bool,
        enable_fp32_compute: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedding, forward_native = _vllm_mrotary_embedding(
            head_size,
            rotary_dim,
            mrope_section_t,
            mrope_section_h,
            mrope_section_w,
            mrope_interleaved,
            is_neox_style,
        )
        embedding.cos_sin_cache = cos_sin_cache
        return forward_native(embedding, positions, query, key)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: query and key, read and written, positions, and three cache rows a token."""
        cache = inputs["cos_sin_cache"]
        moved = 2 * (inputs["query"].nbytes + inputs["key"].nbytes) + inputs["positions"].nbytes
        moved += inputs["positions"].numel() * cache.shape[1] * cache.element_size()
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_mrotary_embedding(
    head_size: int,
    rotary_dim: int,
    temporal: int,
    height: int,
    width: int,
    mrope_interleaved: bool,
    is_neox_style: bool,
) -> tuple[Any, Any]:
    """An object of vLLM's MRotaryEmbedding, whose cache run replaces, its sections [temporal, height,
    width], its apply_rotary_emb vLLM's own, and vLLM's forward_native of the class, which runs vLLM's own
    code also where AKLR's plugin has vLLM build its subclass. Built under a default config, once for each
    set of sizes, layout and style.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    with set_current_vllm_config(VllmConfig()):
        embedding = MRotaryEmbedding(
            head_size,
            rotary_dim,
            1,
            10000,
            is_neox_style,
            torch.bfloat16,
            mrope_section=[temporal, height, width],
            mrope_interleaved=mrope_interleaved,
            positions_factor=1,
        )
        embedding.apply_rotary_emb = _vllm_own_apply_rotary_emb(is_neox_style)
    return embedding, MRotaryEmbedding.forward_native


def _vllm_own_apply_rotary_emb(is_neox_style: bool) -> Any:
    """An object of vLLM's ApplyRotaryEmb as an M-RoPE object builds it, of vLLM's class also where AKLR's
    plugin has vLLM build its subclass: an M-RoPE's forward_native calls the object's own forward_native,
    which would otherwise time AKLR's dispatch. Built under the caller's config.
    """
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    # object.__new__ passes over CustomOp.__new__, which builds the class AKLR registers in its place
    rotation = object.__new__(ApplyRotaryEmb)
    rotation.__init__(is_neox_style=is_neox_style)
    return rotation


@functools.cache
def _vllm_rotary_embedding(head_size: int, rotary_dim: int, is_neox_style: bool) -> tuple[Any, Any]:
    """An object of vLLM's RotaryEmbedding without a cache, which run gives it, and vLLM's forward_native
    of the class, which runs vLLM's own code also where AKLR's plugin has vLLM build its subclass. Built
    under a default config, once for each head_size, rotary_dim and style.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    with set_current_vllm_config(VllmConfig()):
        embedding = RotaryEmbedding(
            head_size=head_size,
            rotary_dim=rotary_dim,
            max_position_embeddings=1,
            base=10000,
            is_neox_style=is_neox_style,
            dtype=torch.bfloat16,
            init_cache=False,
        )
    return embedding, RotaryEmbedding.forward_native


class ApplyRotaryEmbBaseline(Baseline):
    """vLLM's ApplyRotaryEmb.forward_native, which vLLM's MRoPE calls, and which a server with vLLM's
    default compilation settings runs for the op's forward: there the apply_rotary_emb custom op is off.
    """

    def run(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_neox_style: bool,
        enable_fp32_compute: bool,
    ) -> torch.Tensor:
        rotation, forward_native = _vllm_apply_rotary_emb(is_neox_style, enable_fp32_compute)
        return forward_native(rotation, x, cos, sin)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, read and written, cos and sin."""
        return {"GB/s": (2 * inputs["x"].nbytes + inputs["cos"].nbytes + inputs["sin"].nbytes) / ms / 1e6}


@functools.cache
def _vllm_apply_rotary_emb(is_neox_style: bool, enable_fp32_compute: bool) -> tuple[Any, Any]:
    """An object of vLLM's ApplyRotaryEmb, and vLLM's forward_native of the class, which runs vLLM's own code
    also where AKLR's plugin has vLLM build its subclass. Built under a default config, once for each
    style and precision.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    with set_current_vllm_config(VllmConfig()):
        rotation = ApplyRotaryEmb(is_neox_style=is_neox_style, enable_fp32_compute=enable_fp32_compute)
    return rotation, ApplyRotaryEmb.forward_native


class DeepseekScalingRotaryEmbeddingBaseline(Baseline):
    """vLLM's DeepseekScalingRotaryEmbedding.forward_native, which its forward_hip calls too."""

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        rotary_dim: int,
        is_neox_style: bool,
        offsets: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
            DeepseekScalingRotaryEmbedding,
        )

        layer = SimpleNamespace(
            head_size=head_size,
            rotary_dim=rotary_dim,
            cos_sin_cache=cos_sin_cache,
            is_neox_style=is_neox_style,
            forward_static=DeepseekScalingRotaryEmbedding.forward_static,
        )
        return DeepseekScalingRotaryEmbedding.forward_native(layer, positions, query, key, offsets)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: query and key, read and written, positions and offsets, and a cache row a
        token.
        """
        offsets, cache = inputs["offsets"], inputs["cos_sin_cache"]
        moved = 2 * (inputs["query"].nbytes + inputs["key"].nbytes) + inputs["positions"].nbytes
        moved += 0 if offsets is None else offsets.nbytes
        moved += inputs["positions"].numel() * cache.shape[1] * cache.element_size()
        return {"GB/s": moved / ms / 1e6}
