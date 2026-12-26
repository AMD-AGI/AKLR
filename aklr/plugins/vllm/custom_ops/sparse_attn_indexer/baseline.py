# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import copy
import functools
import math
import os
import statistics
import weakref
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.core.operator.baseline import (
    MAX_ROTATED_COPIES,
    REPLAYS,
    ROTATING_BUFFER_MB,
    WARMUP_CALLS,
    Performance,
)

LAYER = "aklr.sparse_attn_indexer.k_cache"
SETTINGS = {"VLLM_ROCM_USE_AITER": "1"}
_STEP_TENSORS = ("seq_lens", "block_table")
_steps: dict[tuple[int, int, int], tuple[list[tuple[Any, int | None]], Any, torch.Tensor]] = {}


class SparseAttnIndexerBaseline(Baseline):
    """vLLM's original SparseAttnIndexer.forward_hip for the covered ROCm decode call.

    It builds the indexer object under a server-like VllmConfig and binds the call's cache and top-k
    rows. Metadata comes from vLLM's DeepseekV32 indexer builder for one query row a request and is kept
    while the step tensors are unchanged. The call runs with VLLM_ROCM_USE_AITER=1 and a FULL CUDA graph
    forward context, as GLM-5.3 serving does.
    """

    def run(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        topk_indices: torch.Tensor,
        max_model_len: int,
    ) -> None:
        from vllm.config import CUDAGraphMode, set_current_vllm_config
        from vllm.forward_context import set_forward_context
        from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer

        heads, head_dim = q_fp8.shape[1:]
        topk = topk_indices.shape[1]
        config, indexer = _indexer(heads, head_dim, topk, max_model_len, q_fp8.device)
        indexer.k_cache.kv_cache = index_k_cache
        indexer.topk_indices_buffer = topk_indices
        metadata, slot_mapping = _step(config, index_k_cache.shape[1], seq_lens, block_table)
        with (
            _aiter_settings(),
            set_current_vllm_config(config),
            set_forward_context(
                {LAYER: metadata},
                config,
                num_tokens=q_fp8.shape[0],
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
                slot_mapping={LAYER: slot_mapping},
            ),
        ):
            SparseAttnIndexer.forward_hip(indexer, q_fp8, q_fp8, None, weights)

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, after one warmup call on every rotated copy: decode metadata is built outside
        the captured graph, as vLLM builds it before replaying a step.
        """
        size = sum(value.nbytes for value in inputs.values() if isinstance(value, torch.Tensor))
        count = min(math.ceil(ROTATING_BUFFER_MB * 2**20 / size), MAX_ROTATED_COPIES)
        copies = [copy.deepcopy(inputs) for _ in range(count)]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for call in range(max(WARMUP_CALLS, len(copies))):
                fn(**copies[call % len(copies)])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**inputs_copy) for inputs_copy in copies]
        del results
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(copies)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of the visible keys, scales, queries, gates and written top-k rows."""
        key_bytes = inputs["index_k_cache"].shape[2]
        read = int(inputs["seq_lens"].sum()) * key_bytes + inputs["q_fp8"].nbytes + inputs["weights"].nbytes
        return {"GB/s": (read + inputs["topk_indices"].nbytes) / ms / 1e6}


@contextlib.contextmanager
def _aiter_settings() -> Iterator[None]:
    """vLLM's ROCm AITER settings for one call, then the process's own."""
    from vllm._aiter_ops import rocm_aiter_ops

    saved = {name: os.environ.get(name) for name in SETTINGS}
    os.environ.update(SETTINGS)
    rocm_aiter_ops.refresh_env_variables()
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        rocm_aiter_ops.refresh_env_variables()


@functools.cache
def _indexer(
    heads: int, head_dim: int, topk: int, max_model_len: int, device: torch.device
) -> tuple[Any, Any]:
    """A server-like VllmConfig and vLLM's SparseAttnIndexer for the covered call."""
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
    from vllm.v1.worker import workspace

    config = VllmConfig()
    config.model_config = ModelConfig.__new__(ModelConfig)
    config.model_config.max_model_len = max_model_len
    config.model_config.hf_text_config = SimpleNamespace(
        index_n_heads=heads, index_head_dim=head_dim, index_topk=topk
    )
    # VllmConfig.__post_init__ resolves this factor from max_model_len once model_config is set.
    config.attention_config.sparse_mla_prefill_workspace_factor = 5 if max_model_len <= 256 * 1024 else 2
    if not workspace.is_workspace_manager_initialized():
        workspace.init_workspace_manager(device)
    k_cache = SimpleNamespace(prefix=LAYER, kv_cache=torch.empty(0, dtype=torch.uint8, device=device))
    empty_topk = torch.empty(0, topk, dtype=torch.int32, device=device)
    with _aiter_settings(), set_current_vllm_config(config):
        indexer = SparseAttnIndexer(
            k_cache, head_dim, "ue8m0", topk, head_dim, max_model_len, max_model_len, empty_topk, True
        )
    return config, indexer


def _step(
    config: Any, block_size: int, seq_lens: torch.Tensor, block_table: torch.Tensor
) -> tuple[Any, torch.Tensor]:
    """Build metadata outside capture. For unversioned inference inputs refresh on every warmup.

    The graph captures the warmed buffers, so their inputs must stay fixed through capture and replay.
    """
    tensors = [seq_lens, block_table]
    key = (id(config), block_size, id(block_table))
    held = _steps.get(key)
    capturing = torch.cuda.is_current_stream_capturing()
    if held is not None and all(
        reference() is tensor and (capturing if version is None else version == tensor._version)
        for (reference, version), tensor in zip(held[0], tensors, strict=True)
    ):
        return held[1], held[2]
    if capturing:
        raise RuntimeError("decode metadata must be built before graph capture")
    from vllm.config import set_current_vllm_config
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

    reqs = seq_lens.shape[0]
    positions = seq_lens.long() - 1
    pages = block_table.long().gather(1, (positions // block_size)[:, None])[:, 0]
    slot_mapping = pages * block_size + positions % block_size
    starts = torch.arange(reqs + 1, dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=starts.to(block_table.device),
        query_start_loc_cpu=starts,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens.cpu(),
        num_reqs=reqs,
        num_actual_tokens=reqs,
        max_query_len=1,
        max_seq_len=int(seq_lens.max()),
        block_table_tensor=block_table,
        slot_mapping=slot_mapping,
    )
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=config.model_config.hf_text_config.index_head_dim + 4,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    with set_current_vllm_config(config):
        builder = DeepseekV32IndexerBackend.get_builder_cls()(
            spec, [LAYER], config, block_table.device, block_table_width=block_table.shape[1]
        )
        metadata = builder.build(0, common)
    for stale in [k for k, (refs, _, _) in _steps.items() if any(ref() is None for ref, _ in refs)]:
        del _steps[stale]
    _steps[key] = (
        [(weakref.ref(tensor), None if tensor.is_inference() else tensor._version) for tensor in tensors],
        metadata,
        slot_mapping,
    )
    return metadata, slot_mapping
