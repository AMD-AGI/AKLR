# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import functools
import math
import statistics
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline, Performance
from aklr.core.operator.baseline import MAX_ROTATED_COPIES, REPLAYS, ROTATING_BUFFER_MB, WARMUP_CALLS


class KimiK3MLAFrontBaseline(DistBaseline):
    """What vLLM launches for the front of an MLA layer with AITER's attention over an FP8 cache."""

    group: ClassVar[Any] = None  # vLLM's GroupCoordinator of the ranks

    @classmethod
    def setup(cls) -> None:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
            from vllm.distributed import parallel_state

            ranks = dist.get_world_size()
            config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=ranks))
            with torch.device("cpu"), set_current_vllm_config(config):
                parallel_state.init_distributed_environment(
                    ranks, dist.get_rank(), local_rank=torch.cuda.current_device()
                )
                parallel_state.initialize_model_parallel(ranks)
            cls.group = parallel_state.get_tp_group()

    @classmethod
    def teardown(cls) -> None:
        from vllm.distributed import parallel_state

        parallel_state.destroy_model_parallel()
        # what destroy_distributed_environment does, but torch.distributed's own group is kept
        parallel_state._WORLD.destroy()
        parallel_state._WORLD = None
        parallel_state._NODE_COUNT = None
        cls.group = None

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, but captured inside the TP group's graph_capture, as a server captures."""
        # vLLM's all-reduce registers a graph's buffers in graph_capture; a graph captured outside faults.
        # Every copy is run once before, so that what vLLM derives from a weight at loading is not captured.
        from vllm.distributed.parallel_state import GraphCaptureContext

        size = sum(v.nbytes for v in inputs.values() if isinstance(v, torch.Tensor))
        count = min(math.ceil(ROTATING_BUFFER_MB * 2**20 / size), MAX_ROTATED_COPIES)
        copies = [copy.deepcopy(inputs) for _ in range(count)]
        stream = _capture_stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(max(WARMUP_CALLS, count)):
                fn(**copies[i % count])
        graph = torch.cuda.CUDAGraph()
        with (
            type(self).group.graph_capture(GraphCaptureContext(stream)),
            torch.cuda.graph(graph, stream=stream),
        ):
            results = [fn(**c) for c in copies]
        del results
        dist.barrier()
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
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / count
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def run(
        self,
        prefix: torch.Tensor,
        delta: torch.Tensor,
        blocks: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        input_norm_weight: torch.Tensor,
        qkv_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        q_b_weight: torch.Tensor,
        w_uk: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        query_heads: int,
    ) -> tuple[torch.Tensor, ...]:
        with _aiter_on():
            # on use: AKLR also loads without vLLM
            import vllm.model_executor.layers.mla  # noqa: F401 - registers the op of the two norms
            from vllm.v1.attention.backends.mla.rocm_aiter_mla import AiterMLAHelper

            weights = (res_norm_weight, res_qk_weight, input_norm_weight)
            x = _residual(prefix, delta, blocks, weights, num_blocks, write_block, eps)
            projected = _project(x, qkv_weight)
            q_c, kv, k_pe, gate = _split(projected, q_norm_weight, kv_norm_weight, q_b_weight, w_uk)
            q_c, kv = torch.ops.vllm.fused_mla_dual_rms_norm(q_c, q_norm_weight, kv, kv_norm_weight, eps, eps)
            query = self._query(_project(q_c, q_b_weight), w_uk, "fp8_e4m3")
            query = AiterMLAHelper.get_mla_padded_q(query.shape[1], query, target_heads=query_heads)
            return query, kv, k_pe, gate

    def _query(self, q: torch.Tensor, w_uk: torch.Tensor, kv_cache_dtype: str) -> torch.Tensor:
        """MLAAttention's query of every rank's heads."""
        # on use: AKLR also loads without vLLM
        from vllm.model_executor.layers.attention.mla_attention import MLAAttention

        heads, latent, nope = w_uk.shape
        attention = SimpleNamespace(
            kv_cache_dtype=kv_cache_dtype,
            kv_lora_rank=latent,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=q.shape[1] // heads - nope,
            q_pad_num_heads=None,
            is_aiter_triton_fp4_bmm_enabled=False,
            is_aiter_triton_fp8_bmm_enabled=False,
            is_amx_bmm_enabled=False,
            use_pcp=False,
            W_UK_T=w_uk.transpose(1, 2),
            impl=SimpleNamespace(supports_quant_query_input=True, dcp_world_size=dist.get_world_size()),
            dcp_manager=SimpleNamespace(query_gather=functools.partial(type(self).group.all_gather, dim=1)),
            _apply_lora_projection=lambda *inputs, **named: None,
            _decode_concat_quant_fp8_op=_quant(),
            _q_scale=_one(q.device),
        )
        return MLAAttention._prepare_mqa_query(  # type: ignore[no-any-return]  # vLLM's
            attention, q.view(len(q), heads, -1), qrep_decode=False
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's projections."""
        weights = sum(inputs[name].numel() for name in ("qkv_weight", "q_b_weight", "w_uk"))
        return {"TFLOPS": 2 * len(inputs["prefix"]) * weights / ms / 1e9}


class KimiK3DSAFrontBaseline(KimiK3MLAFrontBaseline):
    """What vLLM launches for the front of a DSA layer with AITER's sparse attention."""

    def run(  # type: ignore[override]  # the other operator's inputs
        self,
        prefix: torch.Tensor,
        delta: torch.Tensor,
        blocks: torch.Tensor,
        res_norm_weight: torch.Tensor,
        res_qk_weight: torch.Tensor,
        input_norm_weight: torch.Tensor,
        qkv_weight: torch.Tensor,
        q_norm_weight: torch.Tensor,
        kv_norm_weight: torch.Tensor,
        q_b_weight: torch.Tensor,
        w_uk: torch.Tensor,
        num_blocks: int,
        write_block: bool,
        eps: float,
        query_heads: int,
        gate_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        with _aiter_on():
            weights = (res_norm_weight, res_qk_weight, input_norm_weight)
            x = _residual(prefix, delta, blocks, weights, num_blocks, write_block, eps)
            q_c, kv, k_pe, _ = _split(
                _project(x, qkv_weight), q_norm_weight, kv_norm_weight, q_b_weight, w_uk
            )
            q_c, kv = _rms_norm(q_c, q_norm_weight, eps), _rms_norm(kv, kv_norm_weight, eps)
            # AITER's sparse attention takes a bf16 query, as over a cache that is not quantized
            query = self._query(_project(q_c, q_b_weight), w_uk, "auto")
            return query, kv, k_pe, _project(x, gate_weight), q_c, x

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of a rank's projections."""
        weights = sum(inputs[name].numel() for name in ("qkv_weight", "q_b_weight", "w_uk", "gate_weight"))
        return {"TFLOPS": 2 * len(inputs["prefix"]) * weights / ms / 1e9}


def _residual(
    prefix: torch.Tensor,
    delta: torch.Tensor,
    blocks: torch.Tensor,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    num_blocks: int,
    write_block: bool,
    eps: float,
) -> torch.Tensor:
    # on use: AKLR also loads without vLLM
    from vllm.models.kimi_k3.amd.ops.attn_res import attn_res

    write_idx = num_blocks if write_block else -1
    return attn_res(  # type: ignore[no-any-return]  # vLLM's
        prefix, delta, blocks, *weights, num_blocks, write_idx, eps, eps
    )


def _project(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

    return dispatch_unquantized_gemm()(None, rows, weight, None)  # type: ignore[no-any-return]  # vLLM's


def _split(
    projected: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    q_b_weight: torch.Tensor,
    w_uk: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """The columns for q_c, for the KV latent, its rope and what comes after."""
    rope = len(q_b_weight) // len(w_uk) - w_uk.shape[2]
    q_latent, latent = len(q_norm_weight), len(kv_norm_weight)
    return projected.split((q_latent, latent, rope, projected.shape[1] - q_latent - latent - rope), dim=-1)


@functools.cache
def _quant() -> Any:
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention.mla_attention import _DecodeConcatQuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

    with set_current_vllm_config(VllmConfig()):
        return _DecodeConcatQuantFP8(static=True, group_shape=GroupShape.PER_TENSOR, compile_native=True)


@functools.cache
def _one(device: torch.device) -> torch.Tensor:
    """The scale of the query of a checkpoint without one."""
    return torch.ones((), device=device)


@functools.cache
def _capture_stream() -> torch.cuda.Stream:
    """The one stream every graph of the process is captured on."""
    # vLLM's wvSplitKrc keeps a workspace for each stream a graph is captured on and raises at the ninth.
    return torch.cuda.Stream()


@contextmanager
def _aiter_on() -> Iterator[None]:
    """AITER on in vLLM, as in the servers the operators are for; the environment is put back after."""
    # on use: AKLR also loads without vLLM
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.utils.system_utils import set_env_var

    # vLLM caches what it reads: restore the environment, then refresh the cache
    with ExitStack() as stack:
        stack.callback(rocm_aiter_ops.refresh_env_variables)
        stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
        rocm_aiter_ops.refresh_env_variables()
        yield


def _rms_norm(rows: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """vLLM's RMSNorm of the rows, by the implementation a server's config picks: AITER's."""
    # on use: AKLR also loads without vLLM
    from vllm import ir

    norm, config = _rms_norm_module(len(weight), eps)
    norm.weight.data = weight
    with (
        config.kernel_config.ir_op_priority.set_priority(),
        ir.enable_torch_wrap(config.compilation_config.ir_enable_torch_wrap),
    ):
        return norm(rows)  # type: ignore[no-any-return]  # vLLM's


@functools.cache
def _rms_norm_module(size: int, eps: float) -> tuple[Any, Any]:
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm

    config = VllmConfig()
    with torch.device("cpu"), set_current_vllm_config(config):
        return RMSNorm(size, eps=eps), config
