# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.rotary_embedding.baseline import (
    ApplyRotaryEmbBaseline,
    BailingMRotaryEmbeddingBaseline,
    DeepseekScalingRotaryEmbeddingBaseline,
    DeepseekV4ScalingRotaryEmbeddingBaseline,
    Ernie45VLRotaryEmbeddingBaseline,
    FourierRotaryEmbeddingBaseline,
    Llama4VisionRotaryEmbeddingBaseline,
    MRotaryEmbeddingBaseline,
    RotaryEmbeddingBaseline,
)
from aklr.plugins.vllm.custom_ops.rotary_embedding.initializer import (
    ApplyRotaryEmbInitializer,
    BailingMRotaryEmbeddingInitializer,
    DeepseekScalingRotaryEmbeddingInitializer,
    DeepseekV4ScalingRotaryEmbeddingInitializer,
    Ernie45VLRotaryEmbeddingInitializer,
    FourierRotaryEmbeddingInitializer,
    Llama4VisionRotaryEmbeddingInitializer,
    MRotaryEmbeddingInitializer,
    RotaryEmbeddingInitializer,
)
from aklr.plugins.vllm.custom_ops.rotary_embedding.reference import (
    ApplyRotaryEmbReference,
    BailingMRotaryEmbeddingReference,
    DeepseekScalingRotaryEmbeddingReference,
    DeepseekV4ScalingRotaryEmbeddingReference,
    Ernie45VLRotaryEmbeddingReference,
    FourierRotaryEmbeddingReference,
    Llama4VisionRotaryEmbeddingReference,
    MRotaryEmbeddingReference,
    RotaryEmbeddingReference,
)

BF16 = (torch.bfloat16,)
BF16_FP32 = (torch.bfloat16, torch.float32)
COMPLEX64 = (torch.complex64,)
FP32 = (torch.float32,)
INT64 = (torch.int64,)

tokens = Axis(name="tokens", description="tokens, one position each")
query_heads = Axis(name="query_heads", description="heads of query")
key_heads = Axis(name="key_heads", description="heads of key")
head_dim = Axis(name="head_dim", description="channels of a head: head_size")
cache_positions = Axis(name="cache_positions", description="rows of cos_sin_cache: the positions it holds")
rotary_dim = Axis(
    name="rotary_dim",
    description="columns of cos_sin_cache: a cos, then a sin, for each pair of channels rotated",
)
heads = Axis(name="heads", description="heads of x")
rotated_channels = Axis(name="rotary_dim", description="channels of a head of x, every one rotated")
pairs = Axis(name="pairs", description="pairs of channels a head: rotary_dim / 2, a cos and a sin each")
images = Axis(name="images", description="images")
patches = Axis(name="patches", description="patches of an image, its class token among them")
cache_heads = Axis(name="cache_heads", description="1: the cache's axis broadcast over the heads")
sections = Axis(name="sections", description="3: a token's temporal, height and width positions")
query_channels = Axis(name="query_channels", description="channels of query: its heads times head_size")
key_channels = Axis(name="key_channels", description="channels of key: its heads times head_size")
key_groups = Axis(
    name="cache_heads",
    description="self.num_key_value_heads: the key heads, each with a cos and sin of its own",
)
cos_sin_channels = Axis(
    name="cos_sin_channels", description="2 * head_size: a cos, then a sin, for each channel"
)


def _rotated_outputs(call: dict[str, Any]) -> dict[str, torch.Tensor]:
    outputs = {"query_out": torch.empty_like(call["query"], device="meta")}
    if call["key"] is not None:
        outputs["key_out"] = torch.empty_like(call["key"], device="meta")
    return outputs


class RotaryEmbedding(Operator):
    """The forward_native of vLLM's RotaryEmbedding, and of its subclasses that change only how the cache is
    built: rotary position embedding of query and key, by cos and sin read from a cache at each token's
    position.
    """

    name = "vllm.rotary_embedding@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "query_out and key_out: query and key with the first rotary_dim channels of each head rotated,"
            " the rest as they are. Of a token at position p, cos and sin are the halves of"
            " cos_sin_cache[p]; pair j is channels (j, j + rotary_dim / 2) NeoX-style, (2j, 2j + 1)"
            " GPT-J-style, and becomes (x1 * cos[j] - x2 * sin[j], x2 * cos[j] + x1 * sin[j])."
            " key may be None: key_out is then None. Of the layouts vLLM's takes, only heads as their own"
            " axis is taken, as GLM-5.3's and Kimi-K3's MLA call it, and positions a row a token"
        ),
        inputs={
            "positions": Tensor(shape=(tokens,), dtypes=INT64, description="each token's position"),
            "query": Tensor(shape=(tokens, query_heads, head_dim), dtypes=BF16, description="query"),
            "key": Tensor(shape=(tokens, key_heads, head_dim), dtypes=BF16, description="key", optional=True),
            "cos_sin_cache": Tensor(
                shape=(cache_positions, rotary_dim),
                dtypes=BF16,
                description="self.cos_sin_cache: at each position, cos of each pair rotated, then sin",
            ),
            "head_size": Scalar(type=int, description="self.head_size: channels of a head"),
            "is_neox_style": Scalar(
                type=bool, description="self.is_neox_style: pairs NeoX-style, else GPT-J-style"
            ),
        },
        outputs={
            "query_out": Tensor(
                shape=(tokens, query_heads, head_dim), dtypes=BF16, description="query rotated", mutable=True
            ),
            "key_out": Tensor(
                shape=(tokens, key_heads, head_dim),
                dtypes=BF16,
                description="key rotated; None where key is",
                optional=True,
                mutable=True,
            ),
        },
    )

    reference = RotaryEmbeddingReference
    baseline = RotaryEmbeddingBaseline
    initializer = RotaryEmbeddingInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Rotate query and any supplied key without changing their shapes or dtypes."""
        return _rotated_outputs(call)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as vLLM's reads the call: a head is head_size channels, the cache is on the
        query's device, and it rotates pairs of channels, no more than a head has.
        """
        if not super().supports(call):
            return False
        query, cache = call["query"], call["cos_sin_cache"]
        return (
            query.shape[2] == call["head_size"]
            and cache.shape[1] % 2 == 0
            and cache.shape[1] <= call["head_size"]
            and cache.device == query.device
        )


def _rotated_pair(call: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The native methods restore the original shapes, including leading batch axes."""
    return {
        name + "_out": torch.empty(call[name].shape, dtype=call[name].dtype, device="meta")
        for name in ("query", "key")
    }


class ApplyRotaryEmb(Operator):
    """The forward_native of vLLM's ApplyRotaryEmb: the rotation of rotary position embedding, by cos and sin
    given a token. vLLM's MRotaryEmbedding and BailingMRotaryEmbedding call it on query's and key's channels
    to rotate.
    """

    name = "vllm.apply_rotary_emb@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out: x with each pair j of channels of a head, (j, j + rotary_dim / 2) NeoX-style, (2j, 2j + 1)"
            " GPT-J-style, become (x1 * cos[j] - x2 * sin[j], x2 * cos[j] + x1 * sin[j]), cos and sin of"
            " the token. vLLM computes in x's dtype, cos and sin cast to it; with enable_fp32_compute in"
            " float32. Of the layouts vLLM's takes, only x a row a token is taken, as vLLM's MRoPE calls it"
        ),
        inputs={
            "x": Tensor(
                shape=(tokens, heads, rotated_channels), dtypes=BF16, description="the channels to rotate"
            ),
            "cos": Tensor(shape=(tokens, pairs), dtypes=BF16_FP32, description="cos of each pair's angle"),
            "sin": Tensor(shape=(tokens, pairs), dtypes=BF16_FP32, description="sin of each pair's angle"),
            "is_neox_style": Scalar(
                type=bool, description="self.is_neox_style: pairs NeoX-style, else GPT-J-style"
            ),
            "enable_fp32_compute": Scalar(
                type=bool, description="self.enable_fp32_compute: x, cos and sin taken to float32 to compute"
            ),
        },
        outputs={
            "out": Tensor(
                shape=(tokens, heads, rotated_channels), dtypes=BF16, description="x rotated", mutable=True
            )
        },
    )

    reference = ApplyRotaryEmbReference
    baseline = ApplyRotaryEmbBaseline
    initializer = ApplyRotaryEmbInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty(call["x"].shape, dtype=call["x"].dtype, device="meta")}

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and a cos and a sin for each pair of x's channels, on x's device."""
        if not super().supports(call):
            return False
        x = call["x"]
        return (
            x.shape[2] == 2 * call["cos"].shape[1]
            and call["cos"].device == x.device
            and call["sin"].device == x.device
        )


class DeepseekScalingRotaryEmbedding(Operator):
    """The forward_native of vLLM's DeepseekScalingRotaryEmbedding, which its forward_hip calls too: rotary
    position embedding of query and key, by cos and sin read from a YaRN-scaled cache at each token's
    position plus its offset.
    """

    name = "vllm.deepseek_scaling_rotary_embedding@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "query_out and key_out: query and key with the first rotary_dim channels of each head rotated,"
            " the rest as they are. Of a token at position p, plus offsets[token] where offsets is given,"
            " cos and sin are the halves of cos_sin_cache[p]; pair j is channels (j, j + rotary_dim / 2)"
            " NeoX-style, (2j, 2j + 1) GPT-J-style, and becomes (x1 * cos[j] - x2 * sin[j],"
            " x2 * cos[j] + x1 * sin[j]). vLLM computes in bf16 and takes no call without key. Of the"
            " layouts vLLM's takes, only heads as their own axis is taken, as Kimi-K3's MLA calls it"
        ),
        inputs={
            "positions": Tensor(shape=(tokens,), dtypes=INT64, description="each token's position"),
            "query": Tensor(shape=(tokens, query_heads, head_dim), dtypes=BF16, description="query"),
            "key": Tensor(shape=(tokens, key_heads, head_dim), dtypes=BF16, description="key"),
            "cos_sin_cache": Tensor(
                shape=(cache_positions, rotary_dim),
                dtypes=BF16,
                description="self.cos_sin_cache: at each position, cos of each pair rotated, then sin",
            ),
            "head_size": Scalar(type=int, description="self.head_size: channels of a head"),
            "rotary_dim": Scalar(type=int, description="self.rotary_dim: the channels rotated, the first"),
            "is_neox_style": Scalar(
                type=bool, description="self.is_neox_style: pairs NeoX-style, else GPT-J-style"
            ),
            # after the object's: a torch custom op takes no input without a default after one with
            "offsets": Tensor(
                shape=(tokens,), dtypes=INT64, description="added to each token's position", optional=True
            ),
        },
        outputs={
            "query_out": Tensor(
                shape=(tokens, query_heads, head_dim), dtypes=BF16, description="query rotated", mutable=True
            ),
            "key_out": Tensor(
                shape=(tokens, key_heads, head_dim), dtypes=BF16, description="key rotated", mutable=True
            ),
        },
    )

    reference = DeepseekScalingRotaryEmbeddingReference
    baseline = DeepseekScalingRotaryEmbeddingBaseline
    initializer = DeepseekScalingRotaryEmbeddingInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as vLLM's reads the call: a head is head_size channels, of which the first
        rotary_dim, an even number, are rotated by a cache of as many columns on the query's device.
        """
        if not super().supports(call):
            return False
        query, cache, rotated = call["query"], call["cos_sin_cache"], call["rotary_dim"]
        return (
            query.shape[2] == call["head_size"]
            and cache.shape[1] == rotated
            and rotated % 2 == 0
            and rotated <= call["head_size"]
            and cache.device == query.device
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """query and key's own shapes and dtypes, also of a call left to vLLM, as one in fp16 is."""
        return _rotated_pair(call)


class DeepseekV4ScalingRotaryEmbedding(Operator):
    """The forward_native of vLLM's DeepseekV4ScalingRotaryEmbedding, which its forward_hip calls too, there
    without inverse: rotary position embedding of the last channels of query's heads, and of key's if given,
    by cos and sin read from a float32 YaRN-scaled cache at each token's position plus its offset.
    """

    name = "vllm.deepseek_v4_scaling_rotary_embedding@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "query_out and key_out: query and key with the last rotary_dim channels of each head rotated,"
            " the rest as they are. Of a token at position p, plus offsets[token] where offsets is given,"
            " cos and sin are the halves of cos_sin_cache[p], sin negated where inverse; pair j of the"
            " rotated channels is (j, j + rotary_dim / 2) NeoX-style, (2j, 2j + 1) GPT-J-style, and becomes"
            " (x1 * cos[j] - x2 * sin[j], x2 * cos[j] + x1 * sin[j]), computed in float32 and rounded to"
            " bf16. key may be None: key_out is then None. Of the layouts vLLM's takes, only heads as their"
            " own axis is taken"
        ),
        inputs={
            "positions": Tensor(shape=(tokens,), dtypes=INT64, description="each token's position"),
            "query": Tensor(shape=(tokens, query_heads, head_dim), dtypes=BF16, description="query"),
            "key": Tensor(shape=(tokens, key_heads, head_dim), dtypes=BF16, description="key", optional=True),
            "cos_sin_cache": Tensor(
                shape=(cache_positions, rotary_dim),
                dtypes=FP32,
                description="self.cos_sin_cache: at each position, cos of each pair rotated, then sin",
            ),
            "rotary_dim": Scalar(type=int, description="self.rotary_dim: the channels rotated, the last"),
            "is_neox_style": Scalar(
                type=bool, description="self.is_neox_style: pairs NeoX-style, else GPT-J-style"
            ),
            "offsets": Tensor(
                shape=(tokens,), dtypes=INT64, description="added to each token's position", optional=True
            ),
            "inverse": Scalar(
                type=bool,
                description="whether to rotate the other way: sin negated",
                optional=True,
                default=False,
            ),
        },
        outputs={
            "query_out": Tensor(
                shape=(tokens, query_heads, head_dim), dtypes=BF16, description="query rotated", mutable=True
            ),
            "key_out": Tensor(
                shape=(tokens, key_heads, head_dim),
                dtypes=BF16,
                description="key rotated; None where key is",
                optional=True,
                mutable=True,
            ),
        },
    )

    reference = DeepseekV4ScalingRotaryEmbeddingReference
    baseline = DeepseekV4ScalingRotaryEmbeddingBaseline
    initializer = DeepseekV4ScalingRotaryEmbeddingInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Rotate query and any supplied key without changing their shapes or dtypes."""
        return _rotated_outputs(call)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as vLLM's reads the call: the last rotary_dim channels of a head, an even
        number, are rotated by a cache of as many columns on the query's device.
        """
        if not super().supports(call):
            return False
        query, cache, rotated = call["query"], call["cos_sin_cache"], call["rotary_dim"]
        return (
            cache.shape[1] == rotated
            and rotated % 2 == 0
            and rotated <= query.shape[2]
            and cache.device == query.device
        )


class Llama4VisionRotaryEmbedding(Operator):
    """The forward_native of vLLM's Llama4VisionRotaryEmbedding, which its forward_cuda calls too: rotary
    position embedding of an image's patches, by the 2D angles of each patch in a complex cache.
    """

    name = "vllm.llama4_vision_rotary_embedding@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "query_out and key_out: query and key with each pair of channels (2j, 2j + 1) of a head of"
            " patch s, as the complex number x[2j] + i x[2j + 1], multiplied by cos_sin_cache[s, 0, j],"
            " computed in float32 and rounded to bf16. Every channel is rotated. vLLM takes no call without"
            " key"
        ),
        inputs={
            "query": Tensor(shape=(images, patches, query_heads, head_dim), dtypes=BF16, description="query"),
            "key": Tensor(shape=(images, patches, key_heads, head_dim), dtypes=BF16, description="key"),
            "cos_sin_cache": Tensor(
                shape=(patches, cache_heads, pairs),
                dtypes=COMPLEX64,
                description="self.cos_sin_cache: cos + i sin of each pair's angle at each patch",
            ),
        },
        outputs={
            "query_out": Tensor(
                shape=(images, patches, query_heads, head_dim),
                dtypes=BF16,
                description="query rotated",
                mutable=True,
            ),
            "key_out": Tensor(
                shape=(images, patches, key_heads, head_dim),
                dtypes=BF16,
                description="key rotated",
                mutable=True,
            ),
        },
    )

    reference = Llama4VisionRotaryEmbeddingReference
    baseline = Llama4VisionRotaryEmbeddingBaseline
    initializer = Llama4VisionRotaryEmbeddingInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _rotated_pair(call)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as vLLM's reads the call: a complex number for each pair of a head's channels,
        of a cache on the query's device.
        """
        if not super().supports(call):
            return False
        query, cache = call["query"], call["cos_sin_cache"]
        return cache.shape[1] == 1 and query.shape[3] == 2 * cache.shape[2] and cache.device == query.device


class BailingMRotaryEmbedding(Operator):
    """The forward_native of vLLM's BailingMRotaryEmbedding: multimodal rotary position embedding of query
    and key, a pair of channels rotated by a token's temporal, height or width position.
    """

    name = "vllm.bailing_mrotary_embedding@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "query_out and key_out: query and key with the first rotary_dim channels of each head rotated,"
            " the rest as they are. Pair j of the rotated channels, (j, j + rotary_dim / 2) NeoX-style,"
            " (2j, 2j + 1) GPT-J-style, takes a token's position p from positions[1] (height) for an even j"
            " below spatial_size, positions[2] (width) for an odd one, positions[0] (temporal) from"
            " spatial_size on. cos and sin are the halves of cos_sin_cache[|p|], sin negated for a negative"
            " p, and the pair becomes (x1 * cos[j] - x2 * sin[j], x2 * cos[j] + x1 * sin[j]), computed in"
            " bf16 by vLLM. vLLM takes no call without key. Of the layouts vLLM's takes, only heads as their"
            " own axis is taken, as vLLM's MLA calls it, and positions as a token's T/H/W"
        ),
        inputs={
            "positions": Tensor(
                shape=(sections, tokens), dtypes=INT64, description="each token's T, H and W positions"
            ),
            "query": Tensor(shape=(tokens, query_heads, head_dim), dtypes=BF16, description="query"),
            "key": Tensor(shape=(tokens, key_heads, head_dim), dtypes=BF16, description="key"),
            "cos_sin_cache": Tensor(
                shape=(cache_positions, rotary_dim),
                dtypes=BF16,
                description="self.cos_sin_cache: at each position, cos of each pair rotated, then sin",
            ),
            "head_size": Scalar(type=int, description="self.head_size: channels of a head"),
            "rotary_dim": Scalar(type=int, description="self.rotary_dim: the channels rotated, the first"),
            "spatial_size": Scalar(
                type=int, description="self.spatial_size: the pairs rotated by height and width, the first"
            ),
            "is_neox_style": Scalar(
                type=bool,
                description="self.apply_rotary_emb.is_neox_style: pairs NeoX-style, else GPT-J-style",
            ),
            "enable_fp32_compute": Scalar(
                type=bool,
                values=(False,),
                description="self.apply_rotary_emb.enable_fp32_compute: False, as vLLM builds it for a RoPE",
            ),
            # after the object's: a torch custom op takes no input without a default after one with
            "offsets": Tensor(
                shape=(tokens,),
                dtypes=INT64,
                description="forward_native's offsets, which it does not read",
                optional=True,
            ),
        },
        outputs={
            "query_out": Tensor(
                shape=(tokens, query_heads, head_dim), dtypes=BF16, description="query rotated", mutable=True
            ),
            "key_out": Tensor(
                shape=(tokens, key_heads, head_dim), dtypes=BF16, description="key rotated", mutable=True
            ),
        },
    )

    reference = BailingMRotaryEmbeddingReference
    baseline = BailingMRotaryEmbeddingBaseline
    initializer = BailingMRotaryEmbeddingInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _rotated_pair(call)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as vLLM's reads the call: T, H and W positions, a head of head_size channels
        of which the first rotary_dim are rotated by a cache of as many columns on the query's device, the
        height and width pairs alternating over an even number of them.
        """
        if not super().supports(call):
            return False
        query, cache, rotated = call["query"], call["cos_sin_cache"], call["rotary_dim"]
        return (
            call["positions"].shape[0] == 3
            and query.shape[2] == call["head_size"]
            and cache.shape[1] == rotated
            and rotated % 2 == 0
            and rotated <= call["head_size"]
            and call["spatial_size"] % 2 == 0
            and call["spatial_size"] <= rotated // 2
            and cache.device == query.device
        )


class Ernie45VLRotaryEmbedding(Operator):
    """The forward_native of vLLM's Ernie4_5_VLRotaryEmbedding, which its forward_cuda calls too:
    multimodal rotary position embedding of query and key, ERNIE-4.5-VL's height and width pairs
    alternating, then its temporal pairs.
    """

    name = "vllm.ernie4_5_vl_rotary_embedding@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "query_out and key_out: query and key, a head every head_size channels, with the first rotary_dim"
            " channels of each head rotated, the rest as they are. Pair j of the rotated channels,"
            " (j, j + rotary_dim / 2) NeoX-style, (2j, 2j + 1) GPT-J-style, takes a token's position p from"
            " positions[1] (height) for an even j below mrope_section_h + mrope_section_w, positions[2]"
            " (width) for an odd one, positions[0] (temporal) from there on. cos and sin are column j of the"
            " halves of cos_sin_cache[p], and the pair becomes (x1 * cos[j] - x2 * sin[j], x2 * cos[j] +"
            " x1 * sin[j]), computed in bf16 by vLLM. Positions are in [0, cache_positions). vLLM takes no"
            " call without key. The object's mrope_section, [h, w, t] as ERNIE-4.5-VL's attention builds it"
            " in vLLM's code, is passed an element at a time. Of the layouts vLLM's takes, only positions"
            " as a token's T/H/W is taken, as vLLM gives an M-RoPE model"
        ),
        inputs={
            "positions": Tensor(
                shape=(sections, tokens), dtypes=INT64, description="each token's T, H and W positions"
            ),
            "query": Tensor(shape=(tokens, query_channels), dtypes=BF16, description="query"),
            "key": Tensor(shape=(tokens, key_channels), dtypes=BF16, description="key"),
            "cos_sin_cache": Tensor(
                shape=(cache_positions, rotary_dim),
                dtypes=BF16,
                description="self.cos_sin_cache: at each position, cos of each pair rotated, then sin",
            ),
            "head_size": Scalar(type=int, description="self.head_size: channels of a head"),
            "rotary_dim": Scalar(type=int, description="self.rotary_dim: the channels rotated, the first"),
            "mrope_section_h": Scalar(
                type=int, description="self.mrope_section[0]: the pairs rotated by height"
            ),
            "mrope_section_w": Scalar(
                type=int, description="self.mrope_section[1]: the pairs rotated by width"
            ),
            "mrope_section_t": Scalar(
                type=int, description="self.mrope_section[2]: the pairs rotated by time, the last"
            ),
            "is_neox_style": Scalar(
                type=bool,
                description="self.apply_rotary_emb.is_neox_style: pairs NeoX-style, else GPT-J-style",
            ),
            "enable_fp32_compute": Scalar(
                type=bool,
                values=(False,),
                description="self.apply_rotary_emb.enable_fp32_compute: False, as vLLM builds it for a RoPE",
            ),
        },
        outputs={
            "query_out": Tensor(
                shape=(tokens, query_channels), dtypes=BF16, description="query rotated", mutable=True
            ),
            "key_out": Tensor(
                shape=(tokens, key_channels), dtypes=BF16, description="key rotated", mutable=True
            ),
        },
    )

    reference = Ernie45VLRotaryEmbeddingReference
    baseline = Ernie45VLRotaryEmbeddingBaseline
    initializer = Ernie45VLRotaryEmbeddingInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _rotated_pair(call)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as vLLM's reads the call: T, H and W positions, query and key whole heads of
        head_size channels, of which the first rotary_dim, an even number, are rotated by a cache of as many
        columns on the query's device, equal height and width sections and a temporal one, which vLLM
        slices from the end, of at least a pair, together a pair each.
        """
        if not super().supports(call):
            return False
        query, cache, rotated, head_size = (
            call["query"],
            call["cos_sin_cache"],
            call["rotary_dim"],
            call["head_size"],
        )
        height, width, temporal = call["mrope_section_h"], call["mrope_section_w"], call["mrope_section_t"]
        return (
            call["positions"].shape[0] == 3
            and query.shape[1] % head_size == 0
            and call["key"].shape[1] % head_size == 0
            and cache.shape[1] == rotated
            and rotated % 2 == 0
            and rotated <= head_size
            and height == width
            and height >= 0
            and temporal >= 1
            and height + width + temporal == rotated // 2
            and cache.device == query.device
        )


class MRotaryEmbedding(Operator):
    """The forward_native of vLLM's MRotaryEmbedding for a token's T, H and W positions and a mrope_section
    of three: multimodal rotary position embedding of query and key, each pair of channels rotated by a
    token's temporal, height or width position, the sections in a row or interleaved.
    """

    name = "vllm.mrotary_embedding@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "query_out and key_out: query and key, a head every head_size channels, with the first rotary_dim"
            " channels of each head rotated, the rest as they are. Pair j of the rotated channels,"
            " (j, j + rotary_dim / 2) NeoX-style, (2j, 2j + 1) GPT-J-style, takes a token's position p from"
            " positions[s]. Without mrope_interleaved s is 0 (temporal) for j below mrope_section_t, 1"
            " (height) for the next mrope_section_h pairs and 2 (width) for the rest. With it s is 1 for a"
            " j of j % 3 == 1 below 3 * mrope_section_h, 2 for a j of j % 3 == 2 below 3 * mrope_section_w,"
            " 0 for every other. cos and sin are column j of the halves of cos_sin_cache[p], and the pair"
            " becomes (x1 * cos[j] - x2 * sin[j], x2 * cos[j] + x1 * sin[j]), computed in bf16 by vLLM."
            " Positions are in [0, cache_positions). vLLM takes no call without key. The object's"
            " mrope_section, [t, h, w], is passed an element at a time. A section of another length or None,"
            " which a checkpoint's config can give, positions of one row, the text-only call, and a call"
            " with offsets, which vLLM's forward_native does not read, go to vLLM's forward_native without"
            " this operator. Of the layouts vLLM's takes, only query and key of their heads' channels a"
            " token are taken, as its forward_native documents them"
        ),
        inputs={
            "positions": Tensor(
                shape=(sections, tokens), dtypes=INT64, description="each token's T, H and W positions"
            ),
            "query": Tensor(shape=(tokens, query_channels), dtypes=BF16, description="query"),
            "key": Tensor(shape=(tokens, key_channels), dtypes=BF16, description="key"),
            "cos_sin_cache": Tensor(
                shape=(cache_positions, rotary_dim),
                dtypes=BF16,
                description="self.cos_sin_cache: at each position, cos of each pair rotated, then sin",
            ),
            "head_size": Scalar(type=int, description="self.head_size: channels of a head"),
            "rotary_dim": Scalar(type=int, description="self.rotary_dim: the channels rotated, the first"),
            "mrope_section_t": Scalar(
                type=int, description="self.mrope_section[0]: the pairs rotated by time"
            ),
            "mrope_section_h": Scalar(
                type=int, description="self.mrope_section[1]: the pairs rotated by height"
            ),
            "mrope_section_w": Scalar(
                type=int, description="self.mrope_section[2]: the pairs rotated by width"
            ),
            "mrope_interleaved": Scalar(
                type=bool,
                description="self.mrope_interleaved: the sections' pairs interleaved T, H, W, else in a row",
            ),
            "is_neox_style": Scalar(
                type=bool,
                description="self.apply_rotary_emb.is_neox_style: pairs NeoX-style, else GPT-J-style",
            ),
            "enable_fp32_compute": Scalar(
                type=bool,
                values=(False,),
                description="self.apply_rotary_emb.enable_fp32_compute: False, as vLLM builds it for a RoPE",
            ),
        },
        outputs={
            "query_out": Tensor(
                shape=(tokens, query_channels), dtypes=BF16, description="query rotated", mutable=True
            ),
            "key_out": Tensor(
                shape=(tokens, key_channels), dtypes=BF16, description="key rotated", mutable=True
            ),
        },
    )

    reference = MRotaryEmbeddingReference
    baseline = MRotaryEmbeddingBaseline
    initializer = MRotaryEmbeddingInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _rotated_pair(call)

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as vLLM's reads the call: T, H and W positions, query and key whole heads of
        head_size channels, of which the first rotary_dim, an even number, are rotated by a cache of as many
        columns on the query's device, and sections of no negative size, together a pair each.
        """
        if not super().supports(call):
            return False
        query, cache, rotated, head_size = (
            call["query"],
            call["cos_sin_cache"],
            call["rotary_dim"],
            call["head_size"],
        )
        sections = (call["mrope_section_t"], call["mrope_section_h"], call["mrope_section_w"])
        return (
            call["positions"].shape[0] == 3
            and query.shape[1] % head_size == 0
            and call["key"].shape[1] % head_size == 0
            and cache.shape[1] == rotated
            and rotated % 2 == 0
            and rotated <= head_size
            and min(sections) >= 0
            and sum(sections) == rotated // 2
            and cache.device == query.device
        )


class FourierRotaryEmbedding(Operator):
    """The forward_native of vLLM's FourierRotaryEmbedding (FoPE), which its forward_cuda calls too, once its
    cache is built: rotary position embedding of query and key by cos and sin of each key head's own,
    read from a cache at each token's position.
    """

    name = "vllm.fourier_rotary_embedding@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "query_out and key_out: query and key, a head every head_size channels, each head NeoX-rotated"
            " in full. A token at position p, its head in group g (the heads split into cache_heads groups"
            " of consecutive heads), takes cos and sin, head_size channels each, as the halves of"
            " cos_sin_cache[p, g]; channel c becomes x[c] * cos[c] - x[c + head_size / 2] * sin[c] below"
            " head_size / 2, x[c] * cos[c] + x[c - head_size / 2] * sin[c] from there, computed in bf16 by"
            " vLLM. vLLM builds the cache at its first call, update_cache True, which is left to it. vLLM"
            " takes no call without key. Of the layouts vLLM's takes, only InternS1-Pro's is taken: query and"
            " key a row a token, the cache's cos and sin for each key head (fope_sep_head)"
        ),
        inputs={
            "positions": Tensor(shape=(tokens,), dtypes=INT64, description="each token's position"),
            "query": Tensor(shape=(tokens, query_channels), dtypes=BF16, description="query"),
            "key": Tensor(shape=(tokens, key_channels), dtypes=BF16, description="key"),
            "cos_sin_cache": Tensor(
                shape=(cache_positions, key_groups, cos_sin_channels),
                dtypes=BF16,
                description="self.cos_sin_cache: for a position and key head, cos of each channel, then sin",
            ),
            "head_size": Scalar(type=int, description="self.head_size: channels of a head"),
            "update_cache": Scalar(
                type=bool,
                values=(False,),
                description="self.update_cache: True until vLLM's first call builds the cache from weights",
            ),
            # after the object's: a torch custom op takes no input without a default after one with
            "offsets": Tensor(
                shape=(tokens,),
                dtypes=INT64,
                description="forward_native's offsets, which it does not read",
                optional=True,
            ),
        },
        outputs={
            "query_out": Tensor(
                shape=(tokens, query_heads, head_dim),
                dtypes=BF16,
                description="query rotated, a head an axis, as vLLM's returns it",
                mutable=True,
            ),
            "key_out": Tensor(
                shape=(tokens, key_heads, head_dim),
                dtypes=BF16,
                description="key rotated, a head an axis, as vLLM's returns it",
                mutable=True,
            ),
        },
    )

    reference = FourierRotaryEmbeddingReference
    baseline = FourierRotaryEmbeddingBaseline
    initializer = FourierRotaryEmbeddingInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as vLLM's reads the call: query and key whole heads of an even head_size, as
        many groups of them as the cache has key heads, and the cache's cos and sin a head's channels each,
        on the query's device.
        """
        if not super().supports(call):
            return False
        query, key, cache, head_size = call["query"], call["key"], call["cos_sin_cache"], call["head_size"]
        return (
            head_size % 2 == 0
            and cache.shape[2] == 2 * head_size
            and query.shape[1] % (head_size * cache.shape[1]) == 0
            and key.shape[1] % (head_size * cache.shape[1]) == 0
            and cache.device == query.device
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """query and key in their own dtypes, a head of head_size channels an axis: no input has the heads as
        an axis.
        """
        head_size = call["head_size"]
        return {
            output: torch.empty(
                (*call[name].shape[:-1], call[name].shape[-1] // head_size, head_size),
                dtype=call[name].dtype,
                device="meta",
            )
            for output, name in (("query_out", "query"), ("key_out", "key"))
        }
