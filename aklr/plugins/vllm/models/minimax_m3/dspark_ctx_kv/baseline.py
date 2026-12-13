# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35 runs on ROCm for MiniMaxM3DSparkModel.precompute_and_store_context_kv past the projection: its own
function, called on the op's tensors."""

from types import SimpleNamespace

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxM3DsparkCtxKvBaseline"]


class MinimaxM3DsparkCtxKvBaseline(OpBaseline):
    # the framework's own code for the stretch, not a reimplementation: opcheck and the forge driver check a
    # candidate against it by the contract's bounds (validate checks against the reference alone)
    framework_call = True

    def __init__(self) -> None:
        # per device: the layers' unit K/V scales (the route's condition), made at the first call, which the bench
        # makes eagerly before it captures, so that no fill is timed
        self._scales: dict = {}

    def baseline(
        self,
        *,
        all_kv,
        k_norm_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        eps=1e-6,
        no_values=None,
        **caches,
    ):
        """The framework's own code for the stretch minimax_m3_dspark_ctx_kv replaces. On ROCm vLLM's one-launch
        writer is off (DSparkContextKVWriter.supported), so MiniMaxM3DSparkModel.precompute_and_store_context_kv runs
        its base, DFlashQwen3Model.precompute_and_store_context_kv: called here on a MiniMaxM3DSparkModel whose
        projection hands back all_kv and whose draft layers hold the kv_cache_<layer> inputs, so that the permute
        copy, MiniMax's K-norm a layer and their stack, the repeated positions, the RoPE and TRITON_ATTN's cache write
        a layer run as served, nothing reimplemented, nothing added. It writes the caches in place; it is timed inside
        a CUDA graph: capturable."""
        try:
            from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
            from vllm.models.minimax_m3.amd.model import MiniMAXGemmaRMSNorm
            from vllm.models.minimax_m3.common.dspark import MiniMaxM3DSparkModel
            from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
        except ImportError as e:
            raise NotImplementedError(
                "baseline unavailable: vllm not importable here (the route's vllm 0.35.0): " + repr(e)
            ) from e
        _, n_layers, _, n_kv_heads, head_dim = all_kv.shape
        device = all_kv.device
        if device not in self._scales:
            self._scales[device] = torch.ones((), dtype=torch.float32, device=device)
        unit = self._scales[device]
        # the draft layers' TRITON_ATTN cache write at an fp8 cache, as vLLM builds it
        impl = TritonAttentionImpl(
            num_heads=n_kv_heads,
            head_size=head_dim,
            scale=head_dim**-0.5,
            num_kv_heads=n_kv_heads,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="fp8",
        )
        norms = []
        for layer in range(n_layers):
            with torch.device("cpu"):  # its placeholder weight: no fill on the device, inside the timed graph
                norm = MiniMAXGemmaRMSNorm(head_dim, eps=eps)
            norm.weight = torch.nn.Parameter(k_norm_weight[layer], requires_grad=False)
            norms.append(norm)
        # owner: MiniMaxM3DSparkModel made without its __init__, its methods its own (MiniMax's K-norm among them)
        # and the attributes the stretch reads set as _build_fused_kv_buffers sets them
        owner = MiniMaxM3DSparkModel.__new__(MiniMaxM3DSparkModel)
        # its projection hands back the projection's output: the op's input
        owner._project_context_kv_token_major = lambda *args: all_kv
        owner._num_attn_layers = n_layers
        owner._head_dim = head_dim
        owner._num_kv_heads = n_kv_heads
        owner._rope_head_size = head_dim
        owner._rope_cos_sin_cache = cos_sin_cache
        owner._rope_is_neox = True
        owner.layers = [
            SimpleNamespace(self_attn=SimpleNamespace(k_norm=norm, v_scale=None)) for norm in norms
        ]
        owner._attn_layers = [
            SimpleNamespace(
                kv_cache=caches[f"kv_cache_{layer}"].view(torch.uint8),
                impl=impl,
                _k_scale=unit,
                _v_scale=unit,
            )
            for layer in range(n_layers)
        ]
        DFlashQwen3Model.precompute_and_store_context_kv(owner, all_kv, positions, slot_mapping)
        return {"no_values": torch.empty(0, dtype=torch.float32, device=device)}
