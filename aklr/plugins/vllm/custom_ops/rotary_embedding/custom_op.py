# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Subclasses of vLLM's rotary embeddings, which override forward_native: vLLM runs it where the
rotary_embedding custom op is off, as it is under its default compilation settings. Their forward_hip, where
the op is on, rotates query and key in place for eager callers, and is left to vLLM.
"""

from typing import Any

import torch
from vllm.model_executor.layers.rotary_embedding.bailing_mrope import BailingMRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekScalingRotaryEmbedding,
    DeepseekV4ScalingRotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.dynamic_ntk_alpha_rope import DynamicNTKAlphaRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.dynamic_ntk_scaling_rope import (
    DynamicNTKScalingRotaryEmbedding,
)
from vllm.model_executor.layers.rotary_embedding.ernie45_vl_rope import Ernie4_5_VLRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.fope import FourierRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.gemma4_rope import Gemma4RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.linear_scaling_rope import LinearScalingRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.llama3_rope import Llama3RotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.llama4_vision_rope import Llama4VisionRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.ntk_scaling_rope import NTKScalingRotaryEmbedding
from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import YaRNScalingRotaryEmbedding

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.rotary_embedding import operator


def _rotary_pair(
    result: torch.Tensor | tuple[torch.Tensor] | tuple[torch.Tensor, torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Restore vLLM's pair when the kernel omits a missing key."""
    if not isinstance(result, tuple):
        return result, None
    if len(result) == 2:
        return result[0], result[1]
    return result[0], None


@vllm_custom_op(target="vllm.model_executor.layers.rotary_embedding.base.RotaryEmbedding", version="==0.35.0")
class AklrRotaryEmbedding(RotaryEmbedding):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's RotaryEmbedding with its forward_native served by AKLR: the kernel picked for a call, else
    vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.RotaryEmbedding,
            fallback=lambda positions, query, key, cos_sin_cache, head_size, is_neox_style: forward_native(
                positions, query, key
            ),
        )

    def forward_native(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _rotary_pair(
            self._dispatch(positions, query, key, self.cos_sin_cache, self.head_size, self.is_neox_style)
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.common.ApplyRotaryEmb", version="==0.35.0"
)
class AklrApplyRotaryEmb(ApplyRotaryEmb):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's ApplyRotaryEmb with its forward_native served by AKLR: the kernel picked for a call, else
    vLLM's own. vLLM's MRoPE calls forward_native itself.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.ApplyRotaryEmb,
            fallback=lambda x, cos, sin, is_neox_style, enable_fp32_compute: forward_native(x, cos, sin),
        )

    def forward_native(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, cos, sin, self.is_neox_style, self.enable_fp32_compute)


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope.DeepseekScalingRotaryEmbedding",
    version="==0.35.0",
)
class AklrDeepseekScalingRotaryEmbedding(DeepseekScalingRotaryEmbedding):  # type: ignore[misc]  # vLLM's class
    """vLLM's DeepseekScalingRotaryEmbedding with its forward_native served by AKLR: the kernel picked for a
    call, else vLLM's own. Its forward_hip calls forward_native too.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native

        def native(
            positions: torch.Tensor,
            query: torch.Tensor,
            key: torch.Tensor | None,
            cos_sin_cache: torch.Tensor,
            head_size: int,
            rotary_dim: int,
            is_neox_style: bool,
            offsets: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            return forward_native(positions, query, key, offsets)

        self._dispatch = dispatcher(operator.DeepseekScalingRotaryEmbedding, fallback=native)

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._dispatch(
            positions,
            query,
            key,
            self.cos_sin_cache,
            self.head_size,
            self.rotary_dim,
            self.is_neox_style,
            offsets,
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope.DeepseekV4ScalingRotaryEmbedding",
    version="==0.35.0",
)
class AklrDeepseekV4ScalingRotaryEmbedding(DeepseekV4ScalingRotaryEmbedding):  # type: ignore[misc]  # vLLM's
    """vLLM's DeepseekV4ScalingRotaryEmbedding with its forward_native served by AKLR: the kernel picked for
    a call, else vLLM's own. Its forward_hip calls forward_native too, without inverse.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native

        def native(
            positions: torch.Tensor,
            query: torch.Tensor,
            key: torch.Tensor | None,
            cos_sin_cache: torch.Tensor,
            rotary_dim: int,
            is_neox_style: bool,
            offsets: torch.Tensor | None,
            inverse: bool,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            return forward_native(positions, query, key, offsets, inverse)

        self._dispatch = dispatcher(operator.DeepseekV4ScalingRotaryEmbedding, fallback=native)

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        inverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        result = self._dispatch(
            positions, query, key, self.cos_sin_cache, self.rotary_dim, self.is_neox_style, offsets, inverse
        )
        return _rotary_pair(result)


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.llama4_vision_rope.Llama4VisionRotaryEmbedding",
    version="==0.35.0",
)
class AklrLlama4VisionRotaryEmbedding(Llama4VisionRotaryEmbedding):  # type: ignore[misc]  # vLLM's class
    """vLLM's Llama4VisionRotaryEmbedding with its forward_native served by AKLR: the kernel picked for a
    call, else vLLM's own. Its forward_cuda calls forward_native too.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.Llama4VisionRotaryEmbedding,
            fallback=lambda query, key, cos_sin_cache: forward_native(query, key),
        )

    def forward_native(
        self, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._dispatch(query, key, self.cos_sin_cache)


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.bailing_mrope.BailingMRotaryEmbedding",
    version="==0.35.0",
)
class AklrBailingMRotaryEmbedding(BailingMRotaryEmbedding):  # type: ignore[misc]  # vLLM's class, not installed
    """vLLM's BailingMRotaryEmbedding with its forward_native served by AKLR: the kernel picked for a call,
    else vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native

        def native(
            positions: torch.Tensor,
            query: torch.Tensor,
            key: torch.Tensor | None,
            cos_sin_cache: torch.Tensor,
            head_size: int,
            rotary_dim: int,
            spatial_size: int,
            is_neox_style: bool,
            enable_fp32_compute: bool,
            offsets: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            return forward_native(positions, query, key, offsets)

        self._dispatch = dispatcher(operator.BailingMRotaryEmbedding, fallback=native)

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._dispatch(
            positions,
            query,
            key,
            self.cos_sin_cache,
            self.head_size,
            self.rotary_dim,
            self.spatial_size,
            self.apply_rotary_emb.is_neox_style,
            self.apply_rotary_emb.enable_fp32_compute,
            offsets,
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.ernie45_vl_rope.Ernie4_5_VLRotaryEmbedding",
    version="==0.35.0",
)
class AklrErnie45VLRotaryEmbedding(Ernie4_5_VLRotaryEmbedding):  # type: ignore[misc]  # vLLM's class
    """vLLM's Ernie4_5_VLRotaryEmbedding with its forward_native served by AKLR: the kernel picked for a
    call, else vLLM's own. Its forward_cuda calls forward_native too.

    Its mrope_section is passed an element at a time: vLLM builds it in one place, ERNIE-4.5-VL's attention
    (models/ernie45_vl_moe.py), always as [h, w, t]. MRotaryEmbedding's, which a checkpoint's config gives
    at any length or None, is passed so only when it has three.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native

        def native(
            positions: torch.Tensor,
            query: torch.Tensor,
            key: torch.Tensor | None,
            cos_sin_cache: torch.Tensor,
            head_size: int,
            rotary_dim: int,
            mrope_section_h: int,
            mrope_section_w: int,
            mrope_section_t: int,
            is_neox_style: bool,
            enable_fp32_compute: bool,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            return forward_native(positions, query, key)

        self._dispatch = dispatcher(operator.Ernie45VLRotaryEmbedding, fallback=native)

    def forward_native(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Text-only calls can omit the three spatial/temporal section sizes.
        if not self.mrope_section or len(self.mrope_section) != 3 or positions.ndim != 2:
            return super().forward_native(positions, query, key)
        return self._dispatch(
            positions,
            query,
            key,
            self.cos_sin_cache,
            self.head_size,
            self.rotary_dim,
            *self.mrope_section,
            self.apply_rotary_emb.is_neox_style,
            self.apply_rotary_emb.enable_fp32_compute,
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.mrope.MRotaryEmbedding", version="==0.35.0"
)
class AklrMRotaryEmbedding(MRotaryEmbedding):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's MRotaryEmbedding with its forward_native served by AKLR for a token's T, H and W positions:
    the kernel picked for a call, else vLLM's own. Its forward_cpu calls forward_native too. Its forward_hip,
    which rotates query and key in place through vLLM's mrope op where the rotary_embedding custom op is on,
    is left to vLLM, as are its subclasses, which OOT registration, by class name, leaves alone.

    A checkpoint's config gives mrope_section at any length, or None for text: a section of three, [t, h,
    w], is passed an element at a time, kept as built. Calls with another section, positions of one row,
    which vLLM rotates as text, or offsets, which vLLM's forward_native takes and does not read, go to
    vLLM's forward_native without AKLR's dispatch.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        sections = self.mrope_section or []
        self._sections_thw = tuple(sections) if len(sections) == 3 else None

        def native(
            positions: torch.Tensor,
            query: torch.Tensor,
            key: torch.Tensor | None,
            cos_sin_cache: torch.Tensor,
            head_size: int,
            rotary_dim: int,
            mrope_section_t: int,
            mrope_section_h: int,
            mrope_section_w: int,
            mrope_interleaved: bool,
            is_neox_style: bool,
            enable_fp32_compute: bool,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            return forward_native(positions, query, key)

        self._dispatch = dispatcher(operator.MRotaryEmbedding, fallback=native)

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._sections_thw is None or positions.ndim != 2 or offsets is not None:
            return super().forward_native(positions, query, key, offsets)
        return self._dispatch(
            positions,
            query,
            key,
            self.cos_sin_cache,
            self.head_size,
            self.rotary_dim,
            *self._sections_thw,
            self.mrope_interleaved,
            self.apply_rotary_emb.is_neox_style,
            self.apply_rotary_emb.enable_fp32_compute,
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.fope.FourierRotaryEmbedding", version="==0.35.0"
)
class AklrFourierRotaryEmbedding(FourierRotaryEmbedding):  # type: ignore[misc]  # vLLM's class, not installed
    """vLLM's FourierRotaryEmbedding with its forward_native served by AKLR: the kernel picked for a call,
    else vLLM's own, which builds the cache at the first call. Its forward_cuda calls forward_native too.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.FourierRotaryEmbedding,
            fallback=lambda positions, query, key, cos_sin_cache, head_size, update_cache, offsets=None: (
                forward_native(positions, query, key, offsets)
            ),
        )

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._dispatch(
            positions, query, key, self.cos_sin_cache, self.head_size, self.update_cache, offsets
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.dynamic_ntk_alpha_rope.DynamicNTKAlphaRotaryEmbedding",
    version="==0.35.0",
)
class AklrDynamicNTKAlphaRotaryEmbedding(DynamicNTKAlphaRotaryEmbedding):  # type: ignore[misc]  # vLLM's class
    """vLLM's DynamicNTKAlphaRotaryEmbedding with its forward_native served by AKLR: the kernel picked for a
    call, else vLLM's own. Only its cache differs from RotaryEmbedding's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.RotaryEmbedding,
            fallback=lambda positions, query, key, cos_sin_cache, head_size, is_neox_style: forward_native(
                positions, query, key
            ),
        )

    def forward_native(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _rotary_pair(
            self._dispatch(positions, query, key, self.cos_sin_cache, self.head_size, self.is_neox_style)
        )


@vllm_custom_op(
    target=(
        "vllm.model_executor.layers.rotary_embedding.dynamic_ntk_scaling_rope.DynamicNTKScalingRotaryEmbedding"
    ),
    version="==0.35.0",
)
class AklrDynamicNTKScalingRotaryEmbedding(DynamicNTKScalingRotaryEmbedding):  # type: ignore[misc]  # vLLM's
    """vLLM's DynamicNTKScalingRotaryEmbedding with its forward_native served by AKLR: the kernel picked for
    a call, else vLLM's own. Only its cache differs from RotaryEmbedding's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.RotaryEmbedding,
            fallback=lambda positions, query, key, cos_sin_cache, head_size, is_neox_style: forward_native(
                positions, query, key
            ),
        )

    def forward_native(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _rotary_pair(
            self._dispatch(positions, query, key, self.cos_sin_cache, self.head_size, self.is_neox_style)
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.gemma4_rope.Gemma4RotaryEmbedding", version="==0.35.0"
)
class AklrGemma4RotaryEmbedding(Gemma4RotaryEmbedding):  # type: ignore[misc]  # vLLM's class, not installed
    """vLLM's Gemma4RotaryEmbedding with its forward_native served by AKLR: the kernel picked for a call,
    else vLLM's own. Only its cache differs from RotaryEmbedding's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.RotaryEmbedding,
            fallback=lambda positions, query, key, cos_sin_cache, head_size, is_neox_style: forward_native(
                positions, query, key
            ),
        )

    def forward_native(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _rotary_pair(
            self._dispatch(positions, query, key, self.cos_sin_cache, self.head_size, self.is_neox_style)
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.linear_scaling_rope.LinearScalingRotaryEmbedding",
    version="==0.35.0",
)
class AklrLinearScalingRotaryEmbedding(LinearScalingRotaryEmbedding):  # type: ignore[misc]  # vLLM's class
    """vLLM's LinearScalingRotaryEmbedding with its forward_native served by AKLR: the kernel picked for a
    call, else vLLM's own. Only its cache differs from RotaryEmbedding's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.RotaryEmbedding,
            fallback=lambda positions, query, key, cos_sin_cache, head_size, is_neox_style: forward_native(
                positions, query, key
            ),
        )

    def forward_native(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _rotary_pair(
            self._dispatch(positions, query, key, self.cos_sin_cache, self.head_size, self.is_neox_style)
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.llama3_rope.Llama3RotaryEmbedding", version="==0.35.0"
)
class AklrLlama3RotaryEmbedding(Llama3RotaryEmbedding):  # type: ignore[misc]  # vLLM's class, not installed
    """vLLM's Llama3RotaryEmbedding with its forward_native served by AKLR: the kernel picked for a call,
    else vLLM's own. Only its cache differs from RotaryEmbedding's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.RotaryEmbedding,
            fallback=lambda positions, query, key, cos_sin_cache, head_size, is_neox_style: forward_native(
                positions, query, key
            ),
        )

    def forward_native(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _rotary_pair(
            self._dispatch(positions, query, key, self.cos_sin_cache, self.head_size, self.is_neox_style)
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.ntk_scaling_rope.NTKScalingRotaryEmbedding",
    version="==0.35.0",
)
class AklrNTKScalingRotaryEmbedding(NTKScalingRotaryEmbedding):  # type: ignore[misc]  # vLLM's class
    """vLLM's NTKScalingRotaryEmbedding with its forward_native served by AKLR: the kernel picked for a
    call, else vLLM's own. Only its cache differs from RotaryEmbedding's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.RotaryEmbedding,
            fallback=lambda positions, query, key, cos_sin_cache, head_size, is_neox_style: forward_native(
                positions, query, key
            ),
        )

    def forward_native(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _rotary_pair(
            self._dispatch(positions, query, key, self.cos_sin_cache, self.head_size, self.is_neox_style)
        )


@vllm_custom_op(
    target="vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope.YaRNScalingRotaryEmbedding",
    version="==0.35.0",
)
class AklrYaRNScalingRotaryEmbedding(YaRNScalingRotaryEmbedding):  # type: ignore[misc]  # vLLM's class
    """vLLM's YaRNScalingRotaryEmbedding with its forward_native served by AKLR: the kernel picked for a
    call, else vLLM's own. Only its cache differs from RotaryEmbedding's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        forward_native = super().forward_native
        self._dispatch = dispatcher(
            operator.RotaryEmbedding,
            fallback=lambda positions, query, key, cos_sin_cache, head_size, is_neox_style: forward_native(
                positions, query, key
            ),
        )

    def forward_native(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return _rotary_pair(
            self._dispatch(positions, query, key, self.cos_sin_cache, self.head_size, self.is_neox_style)
        )
