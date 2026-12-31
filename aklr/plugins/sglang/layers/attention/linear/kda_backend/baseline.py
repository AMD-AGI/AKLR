# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import itertools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import Performance


class KdaConvolvePrefillBaseline(Baseline):
    """The method of sglang's backend, on what it reads of a server's: its Triton convolution, whose output it
    hands on as views of q's, k's and v's columns.
    """

    def run(
        self,
        mixed_qkv: torch.Tensor,
        conv_states: torch.Tensor,
        cache_indices: torch.Tensor,
        conv_weights: torch.Tensor,
        query_start_loc: torch.Tensor,
        extend_prefix_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        width = mixed_qkv.shape[1] // 3
        backend = SimpleNamespace(
            kernel_dispatcher=SimpleNamespace(prefill_backend=SimpleNamespace(is_flashinfer=lambda: False)),
            forward_metadata=SimpleNamespace(query_start_loc=query_start_loc),
        )
        layer = SimpleNamespace(conv_weights=conv_weights, bias=None, q_dim=width, k_dim=width, v_dim=width)
        batch = SimpleNamespace(
            extend_prefix_lens=extend_prefix_lens, extend_seq_lens_cpu=_lengths(query_start_loc)
        )
        out: tuple[torch.Tensor, ...] = _sglang_backend()._convolve_prefill(
            backend, layer, batch, mixed_qkv, conv_states, cache_indices
        )
        return out

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, but that every call has the same query_start_loc: sglang has the lengths on the
        host, which are read off it here, and a CUDA graph is captured of no read.
        """
        starts = inputs["query_start_loc"]
        return super().profile(lambda **its: fn(**(its | {"query_start_loc": starts})), inputs)


@functools.lru_cache(maxsize=4)  # by the tensor itself
def _lengths(query_start_loc: torch.Tensor) -> list[int]:
    return [end - start for start, end in itertools.pairwise(query_start_loc.tolist())]


@functools.cache
def _sglang_backend() -> Any:
    """sglang's KDAAttnBackend, its own also where a plugin has put a subclass in its place: the one its
    module defines.
    """
    from sglang.srt.layers.attention.linear import kda_backend  # on use: AKLR also loads without sglang

    return next(cls for cls in kda_backend.KDAAttnBackend.__mro__ if cls.__module__ == kda_backend.__name__)
