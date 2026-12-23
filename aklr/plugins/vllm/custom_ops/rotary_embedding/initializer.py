# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class RotaryEmbeddingInitializer(Initializer):
    """For a workload fixed in full: positions uniform over the cache's rows, query and key N(0, 1) in bf16,
    and cos_sin_cache that of vLLM's default RotaryEmbedding (base 10000) in bf16, the scalars as the
    workload has them.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        positions = torch.randint(sizes["cache_positions"], (sizes["tokens"],), generator=generator)
        query = torch.randn(sizes["tokens"], sizes["query_heads"], sizes["head_dim"], generator=generator)
        key = None
        if workload.inputs["key"] != TensorValue(dtype=None):
            key = torch.randn(sizes["tokens"], sizes["key_heads"], sizes["head_dim"], generator=generator)
            key = key.to(torch.bfloat16)
        exponents = torch.arange(0, sizes["rotary_dim"], 2, dtype=torch.float) / sizes["rotary_dim"]
        angles = torch.outer(torch.arange(sizes["cache_positions"], dtype=torch.float), 10000.0**-exponents)
        cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16)
        inputs = {
            "positions": positions,
            "query": query.to(torch.bfloat16),
            "key": key,
            "cos_sin_cache": cos_sin_cache,
        }
        return [inputs | scalars]


class ApplyRotaryEmbInitializer(Initializer):
    """For a workload fixed in full: x N(0, 1) in bf16, and cos and sin, in the workload's dtype, of the
    angles of vLLM's default RotaryEmbedding (base 10000) at positions uniform in [0, 4096), the scalars as
    the workload has them.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        x = torch.randn(sizes["tokens"], sizes["heads"], sizes["rotary_dim"], generator=generator)
        positions = torch.randint(4096, (sizes["tokens"],), generator=generator).float()
        exponents = torch.arange(0, sizes["rotary_dim"], 2, dtype=torch.float) / sizes["rotary_dim"]
        angles = torch.outer(positions, 10000.0**-exponents)
        inputs = {
            "x": x.to(torch.bfloat16),
            "cos": angles.cos().to(dtypes["cos"]),
            "sin": angles.sin().to(dtypes["sin"]),
        }
        return [inputs | scalars]


class DeepseekScalingRotaryEmbeddingInitializer(Initializer):
    """For a workload fixed in full: positions, plus offsets where the workload passes them, uniform over the
    cache's rows, query and key N(0, 1) in bf16, and cos_sin_cache that of vLLM's default RotaryEmbedding
    (base 10000) in bf16, the scalars as the workload has them.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        rows = sizes["cache_positions"]
        offsets = None
        if workload.inputs["offsets"] != TensorValue(dtype=None):
            offsets = torch.randint(rows // 2 + 1, (sizes["tokens"],), generator=generator)
            rows -= rows // 2
        positions = torch.randint(rows, (sizes["tokens"],), generator=generator)
        query = torch.randn(sizes["tokens"], sizes["query_heads"], sizes["head_dim"], generator=generator)
        key = torch.randn(sizes["tokens"], sizes["key_heads"], sizes["head_dim"], generator=generator)
        exponents = torch.arange(0, sizes["rotary_dim"], 2, dtype=torch.float) / sizes["rotary_dim"]
        angles = torch.outer(torch.arange(sizes["cache_positions"], dtype=torch.float), 10000.0**-exponents)
        inputs = {
            "positions": positions,
            "query": query.to(torch.bfloat16),
            "key": key.to(torch.bfloat16),
            "offsets": offsets,
            "cos_sin_cache": torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16),
        }
        return [inputs | scalars]


class DeepseekV4ScalingRotaryEmbeddingInitializer(Initializer):
    """For a workload fixed in full: positions, plus offsets where the workload passes them, uniform over the
    cache's rows, query and key, where passed, N(0, 1) in bf16, and cos_sin_cache that of vLLM's default
    RotaryEmbedding (base 10000) in float32, the scalars as the workload has them.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        rows = sizes["cache_positions"]
        offsets = None
        if workload.inputs["offsets"] != TensorValue(dtype=None):
            offsets = torch.randint(rows // 2 + 1, (sizes["tokens"],), generator=generator)
            rows -= rows // 2
        positions = torch.randint(rows, (sizes["tokens"],), generator=generator)
        query = torch.randn(sizes["tokens"], sizes["query_heads"], sizes["head_dim"], generator=generator)
        key = None
        if workload.inputs["key"] != TensorValue(dtype=None):
            key = torch.randn(sizes["tokens"], sizes["key_heads"], sizes["head_dim"], generator=generator)
            key = key.to(torch.bfloat16)
        exponents = torch.arange(0, sizes["rotary_dim"], 2, dtype=torch.float) / sizes["rotary_dim"]
        angles = torch.outer(torch.arange(sizes["cache_positions"], dtype=torch.float), 10000.0**-exponents)
        inputs = {
            "positions": positions,
            "query": query.to(torch.bfloat16),
            "key": key,
            "cos_sin_cache": torch.cat((angles.cos(), angles.sin()), dim=-1),
            "offsets": offsets,
        }
        return [inputs | scalars]


class Llama4VisionRotaryEmbeddingInitializer(Initializer):
    """For a workload fixed in full: query and key N(0, 1) in bf16, and cos_sin_cache cos + i sin, in
    complex64, of the angles of vLLM's default RotaryEmbedding (base 10000) at each patch's index.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        query = torch.randn(
            sizes["images"], sizes["patches"], sizes["query_heads"], sizes["head_dim"], generator=generator
        )
        key = torch.randn(
            sizes["images"], sizes["patches"], sizes["key_heads"], sizes["head_dim"], generator=generator
        )
        exponents = torch.arange(sizes["pairs"], dtype=torch.float) / sizes["pairs"]
        angles = torch.outer(torch.arange(sizes["patches"], dtype=torch.float), 10000.0**-exponents)
        cos_sin_cache = torch.polar(torch.ones_like(angles), angles).unsqueeze(1)
        return [
            {"query": query.to(torch.bfloat16), "key": key.to(torch.bfloat16), "cos_sin_cache": cos_sin_cache}
        ]


class BailingMRotaryEmbeddingInitializer(Initializer):
    """For a workload fixed in full: temporal positions uniform over the cache's rows, height and width ones
    uniform over the rows either side of 0, as an image's centered coordinates are, query and key N(0, 1) in
    bf16, and cos_sin_cache that of vLLM's default RotaryEmbedding (base 10000) in bf16, the scalars as the
    workload has them.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        rows = sizes["cache_positions"]
        temporal = torch.randint(rows, (1, sizes["tokens"]), generator=generator)
        spatial = torch.randint(1 - rows, rows, (2, sizes["tokens"]), generator=generator)
        query = torch.randn(sizes["tokens"], sizes["query_heads"], sizes["head_dim"], generator=generator)
        key = torch.randn(sizes["tokens"], sizes["key_heads"], sizes["head_dim"], generator=generator)
        exponents = torch.arange(0, sizes["rotary_dim"], 2, dtype=torch.float) / sizes["rotary_dim"]
        angles = torch.outer(torch.arange(rows, dtype=torch.float), 10000.0**-exponents)
        inputs = {
            "positions": torch.cat((temporal, spatial)),
            "query": query.to(torch.bfloat16),
            "key": key.to(torch.bfloat16),
            "cos_sin_cache": torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16),
            "offsets": None,
        }
        return [inputs | scalars]


class Ernie45VLRotaryEmbeddingInitializer(Initializer):
    """For a workload fixed in full: T, H and W positions each uniform over the cache's rows, which are
    never negative for ERNIE-4.5-VL, query and key N(0, 1) in bf16, and cos_sin_cache that of vLLM's
    default RotaryEmbedding (base 10000) in bf16, the scalars as the workload has them. Any default dtype.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        rows, rotary_dim = sizes["cache_positions"], sizes["rotary_dim"]
        positions = torch.randint(rows, (3, sizes["tokens"]), generator=generator)
        query = torch.randn(sizes["tokens"], sizes["query_channels"], generator=generator, dtype=torch.float)
        key = torch.randn(sizes["tokens"], sizes["key_channels"], generator=generator, dtype=torch.float)
        exponents = torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim
        angles = torch.outer(torch.arange(rows, dtype=torch.float), 10000.0**-exponents)
        inputs = {
            "positions": positions,
            "query": query.to(torch.bfloat16),
            "key": key.to(torch.bfloat16),
            "cos_sin_cache": torch.cat((angles.cos(), angles.sin()), dim=-1).to(torch.bfloat16),
        }
        return [inputs | scalars]


class MRotaryEmbeddingInitializer(Ernie45VLRotaryEmbeddingInitializer):
    """As ERNIE-4.5-VL's, whose inputs have the same axes: T, H and W positions each uniform over the cache's
    rows, which vLLM's M-RoPE models never give a negative one, query and key N(0, 1) in bf16, and
    cos_sin_cache that of vLLM's default RotaryEmbedding (base 10000) in bf16, the scalars as the workload
    has them. Any default dtype.
    """


class FourierRotaryEmbeddingInitializer(Initializer):
    """For a workload fixed in full: positions uniform over the cache's rows, query and key N(0, 1) in bf16,
    and cos_sin_cache built as vLLM's FourierRotaryEmbedding builds it for each key head (base 10000, the
    frequencies above 2 pi / rows), from coefficients the identity plus N(0, 0.1^2), unlike for each key
    head, in place of weights loaded, rounded to bf16 as the model's parameters hold them and taken to
    float32 as vLLM takes them, the cache in bf16, the scalars as the workload has them. Any default dtype.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        rows, key_heads, head_size = sizes["cache_positions"], sizes["cache_heads"], scalars["head_size"]
        positions = torch.randint(rows, (sizes["tokens"],), generator=generator)
        query = torch.randn(sizes["tokens"], sizes["query_channels"], generator=generator)
        key = torch.randn(sizes["tokens"], sizes["key_channels"], generator=generator)
        inv_freq = 1.0 / 10000.0 ** (torch.arange(0, head_size, 2, dtype=torch.float) / head_size)
        inv_freq = inv_freq[inv_freq > 2 * torch.pi / rows]
        angles = torch.outer(torch.arange(rows, dtype=torch.float), inv_freq)
        identity = torch.eye(len(inv_freq), dtype=torch.float).expand(key_heads, -1, -1)
        cos_coef = identity + 0.1 * torch.randn(identity.shape, generator=generator, dtype=torch.float)
        sin_coef = identity + 0.1 * torch.randn(identity.shape, generator=generator, dtype=torch.float)
        # vLLM's cos_coef and sin_coef are parameters of the model's dtype, bf16, taken to float32
        cos_coef = cos_coef.to(torch.bfloat16).float()
        sin_coef = sin_coef.to(torch.bfloat16).float()
        padding = (0, head_size // 2 - len(inv_freq))
        # as vLLM computes it, each key head's angles its own copy: the rounding is then vLLM's
        cos = torch.einsum("htD,hDd->thd", angles.cos().expand(key_heads, -1, -1), cos_coef)
        sin = torch.einsum("htD,hDd->thd", angles.sin().expand(key_heads, -1, -1), sin_coef)
        cos = torch.nn.functional.pad(cos, padding, value=1)
        sin = torch.nn.functional.pad(sin, padding, value=1)
        inputs = {
            "positions": positions,
            "query": query.to(torch.bfloat16),
            "key": key.to(torch.bfloat16),
            "cos_sin_cache": torch.cat((cos, cos, sin, sin), dim=-1).to(torch.bfloat16),
            "offsets": None,
        }
        return [inputs | scalars]
