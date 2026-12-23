# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gated DeltaNet of a Qwen3.8-Flash-Next decoder layer, AKLR's in the place of sglang's
Qwen3_5GatedDeltaNet in the servers it is written for.
"""

from typing import Any

import torch
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.utils import select_verify_intermediate_state_indices
from sglang.srt.layers.quantization.fp8_utils import use_aiter_bpreshuffle_gemm
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_prefill_graph_scope
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel
from sglang.srt.utils import is_gfx95_supported

from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.runtime import select
from aklr.plugins.sglang.models.qwen38_flash_next.gdn.operator import Qwen38GdnPrefill, Qwen38GdnVerify


class AklrQwen38GatedDeltaNet(Qwen3_5GatedDeltaNet):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """The gated DeltaNet of Quark's fp8 linears on one GPU. Its forward is served by AKLR as the Operators
    have it in a verify step of speculative decoding and in a prefill: the kernel picked for the call, else
    sglang's own. Every other call, and every call of a layer built otherwise than the Operators have it, is
    sglang's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        reasons = self._layer_disable_reasons()
        self._served = not reasons
        if reasons:
            self._log(f"forward is sglang's: {'; '.join(reasons)}")

    def forward(self, hidden_states: torch.Tensor, forward_batch: Any) -> torch.Tensor:
        mode = forward_batch.forward_mode
        verify = mode.is_target_verify()
        if self._served and (verify or mode.is_extend_without_speculative()):
            backend = _gdn_backend()
            reason = _call_disable_reason(hidden_states, forward_batch, backend)
            if reason:
                self._log(f"a call is sglang's: {reason}")
            elif verify:
                return self._run(Qwen38GdnVerify, hidden_states, forward_batch, backend)
            else:
                return self._prefill(hidden_states, forward_batch, backend)
        return super().forward(hidden_states, forward_batch)

    def _prefill(self, hidden_states: torch.Tensor, forward_batch: Any, backend: Any) -> torch.Tensor:
        """In sglang's breakable CUDA graphs a prefill is an eager break, as sglang's delta rule is one: its
        sequences are others at each replay.
        """
        if is_in_breakable_cuda_graph() and is_in_prefill_graph_scope():
            output = torch.empty_like(hidden_states)
            self._eager_prefill(hidden_states, output)
            return output
        return self._run(Qwen38GdnPrefill, hidden_states, forward_batch, backend)

    @eager_on_graph
    def _eager_prefill(self, hidden_states: torch.Tensor, output: torch.Tensor) -> None:
        """The rows of the sequences. Those that pad them to the graph's size come out 0."""
        forward_batch = get_forward_batch()
        rows = forward_batch.global_num_token_non_padded_cpu
        output[:rows] = self._run(Qwen38GdnPrefill, hidden_states[:rows], forward_batch, _gdn_backend())
        output[rows:] = 0

    def _run(
        self, operator: type[Operator], hidden_states: torch.Tensor, forward_batch: Any, backend: Any
    ) -> torch.Tensor:
        """The call by the kernel picked for it, else by sglang's forward."""
        states = _verify_states if operator is Qwen38GdnVerify else _prefill_states
        call = {
            "hidden_states": hidden_states,
            **self._weights(),
            **states(self.layer_id, forward_batch, backend),
            "eps": self.norm.eps,
        }
        choice = select(operator, (), call)
        if choice is None:
            return super().forward(hidden_states, forward_batch)
        return choice.run(**call)

    def _weights(self) -> dict[str, torch.Tensor]:
        """What the layer holds, by the Operators' names. sglang keeps a linear's weight transposed."""
        return {
            "qkvz_weight": self.in_proj_qkvz.weight.t(),
            "qkvz_scale": self.in_proj_qkvz.weight_scale,
            "ba_weight": self.in_proj_ba.weight.t(),
            "ba_scale": self.in_proj_ba.weight_scale,
            "conv_weight": self.attn.conv_weights,
            "a_log": self.A_log,
            "dt_bias": self.dt_bias,
            "norm_weight": self.norm.weight,
            "out_weight": self.out_proj.weight.t(),
            "out_scale": self.out_proj.weight_scale,
        }

    @classmethod
    def config_disable_reasons(cls, config: Any, quant_config: Any) -> list[str]:
        """Reasons why this class does not support a model of this config with its linears' weights quantized
        so. With any, the model is built with sglang's class. A Quark checkpoint names a scheme for each
        layer, which is seen only of the linears built (_layer_disable_reasons).
        """
        if not isinstance(quant_config, QuarkConfig):
            return ["the weights are not Quark's"]
        if not is_gfx95_supported():
            return ["the GPU is not gfx950"]
        if config.hidden_act != "silu" or config.output_gate_type != "sigmoid":
            return [
                f"the activations are {config.hidden_act} and {config.output_gate_type}, not silu and sigmoid"
            ]
        return []

    def _layer_disable_reasons(self) -> list[str]:
        """Reasons why the layer as sglang built it in this server does not compute what the Operators have.
        With any, every call is sglang's.
        """
        reasons = []
        parallel, lora = get_parallel(), get_lora()
        if parallel.tp_size != 1 or parallel.pp_size != 1:
            reasons.append(f"the model is on {parallel.tp_size} x {parallel.pp_size} GPUs, not one")
        if lora.enable_lora or lora.lora_paths:
            reasons.append("LoRA is on, which wraps the layer's linears")
        if get_exec().deterministic.enable_deterministic_inference:
            reasons.append("deterministic inference is on")
        for name in ("in_proj_qkvz", "in_proj_ba", "out_proj"):
            linear = getattr(self, name)
            scheme: Any = getattr(linear, "scheme", None)
            if type(scheme).__name__ != "QuarkW8A8Fp8":
                reasons.append(f"{name} is {type(scheme).__name__}'s, not fp8 with fp8 inputs")
            elif scheme.weight_qscheme != "per_channel" or not scheme.per_token:
                reasons.append(f"{name}'s scales are not one an output column and one a token")
            elif name != "in_proj_ba" and not use_aiter_bpreshuffle_gemm(linear.weight.shape[0]):
                reasons.append(f"sglang does not shuffle {name}'s weight for aiter")
        return reasons

    def _log(self, message: str) -> None:
        logger.info("%s: %s", type(self).__name__, message, once=True, rank=0)


def _gdn_backend() -> Any:
    """sglang's attention backend, the part for linear attention of one that has two."""
    backend = get_attn_backend()
    return getattr(backend, "linear_attn_backend", backend)


def _call_disable_reason(hidden_states: Any, forward_batch: Any, backend: Any) -> str | None:
    """Why a verify step or a prefill is not one the Operators have, None for one that is."""
    if type(backend) is not GDNAttnBackend:
        return f"the states are {type(backend).__name__}'s, not GDNAttnBackend's"
    if not isinstance(hidden_states, torch.Tensor) or not hidden_states.shape[0]:
        return "it has no rows, or their codes with them"
    if not forward_batch.forward_mode.is_target_verify():
        return None
    pool = backend.state_pool
    if (
        pool.replayssm_cache_base is None
        or pool.replayssm_spec_fold
        or pool.mamba_cache.replayssm_rawv is None
    ):
        return "the server keeps no ReplaySSM rings of bf16 parts (--enable-linear-replayssm-spec)"
    if backend.forward_metadata.retrieve_parent_token is not None:
        return "the drafts are a tree"
    if forward_batch.ragged_verify_layout is not None:
        return "the requests verify different counts of tokens"
    windows = pool.mamba_cache.intermediate_conv_window[0]
    if windows.stride(-3) != windows.stride(-1):
        return "the convolution's windows do not overlap in memory"
    return None


def _verify_states(layer_id: int, forward_batch: Any, backend: Any) -> dict[str, torch.Tensor]:
    """The states of a verify step by Qwen38GdnVerify's names, as GDNAttnBackend.forward_extend takes them."""
    cache, pool, step = backend.state_layer_cache(layer_id), backend.state_pool, backend.forward_metadata
    requests = step.query_start_loc.shape[0] - 1
    slots = step.mamba_cache_indices[:requests]
    window_indices = select_verify_intermediate_state_indices(
        backend.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: slots >= 0,
        backend.req_to_token_pool.size,
    )
    windows = cache.intermediate_conv_window[0]
    rows, tokens, channels, history = windows.shape
    return {
        "conv_state": cache.conv[0],
        "delta_state": cache.temporal,
        "conv_window": windows.as_strided(
            (rows, channels, tokens + history - 1), (windows.stride(0), windows.stride(2), windows.stride(3))
        ),
        "ring_d": cache.replayssm_d,
        "ring_d_low": cache.replayssm_rawv,
        "ring_k": cache.replayssm_k,
        "ring_k_low": cache.replayssm_rawk,
        "ring_g": cache.replayssm_g,
        "write_pos": pool.replayssm_spec_write_pos,
        "cache_base": pool.replayssm_cache_base,
        "cache_indices": slots,
        "replay_indices": step.replayssm_ring_indices[:requests],
        "window_indices": window_indices[:requests],
    }


def _prefill_states(layer_id: int, forward_batch: Any, backend: Any) -> dict[str, torch.Tensor | None]:
    """The states of a prefill by Qwen38GdnPrefill's names. What is the same for every layer is made once a
    step and kept with sglang's own of the step.
    """
    cache, step = backend.state_layer_cache(layer_id), backend.forward_metadata
    if not hasattr(step, "aklr_sequences"):
        slots = tokens = None
        if step.has_mamba_track_mask:
            tokens = forward_batch.mamba_track_aligned_lens()
            tokens = torch.where(forward_batch.mamba_track_mask, tokens, -1).to(torch.int32)
            slots = step.mamba_track_indices.to(torch.int32)
        step.aklr_sequences = {
            "has_prefix": forward_batch.extend_prefix_lens > 0,
            "snapshot_slots": slots,
            "snapshot_tokens": tokens,
        }
    return {
        "conv_state": cache.conv[0],
        "delta_state": cache.temporal,
        "cache_indices": step.mamba_cache_indices,
        "cu_seqlens": step.query_start_loc,
        **step.aklr_sequences,
    }
