# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs: the all-reduce of the layer output (o_proj's or the MoE tail's, on vLLM's TP group: its custom
all-reduce, as the deployment's), then its attention residual's Triton kernel on the reduced rows (copied in
``attn_res/_triton``). vLLM's TP group is set up over the caller's process group on the first call."""

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.vllm.models.kimi_k3.latent_moe.baseline import _captures_in_vllm_graph_capture, _vllm_tp

__all__ = ["KimiK3AttnResAllReduceBaseline", "KimiK3AttnResAllReduceFp8Baseline"]


class KimiK3AttnResAllReduceBaseline(DistOpBaseline):
    """vLLM's two launches need no setup of their own: vLLM's TP group is set up at the first call (``_vllm_tp``)."""

    def profile(self, fn):
        """DistOpBaseline's, its graphs captured as vLLM captures them (``_captures_in_vllm_graph_capture``): aiter's
        custom all-reduce registers a graph's buffers as that context ends."""
        with _captures_in_vllm_graph_capture():
            return super().profile(fn)

    def baseline(
        self,
        *,
        partial,
        prefix,
        bank,
        score_norm_weight,
        score_proj_weight,
        n_valid_rows=8,
        write_bank=False,
        has_prefix=True,
        norm_weight=None,
        score_eps=1e-5,
        norm_eps=1e-5,
        tp_size=8,
        out=None,
    ):
        """vLLM's out; its kernel writes p back to ``prefix`` with a prefix (the reduced rows are p without one, a
        tensor of their own in vLLM), and bank row n_valid_rows with ``write_bank``."""
        from aklr.plugins.vllm.models.kimi_k3.attn_res._triton import attn_res

        all_reduce, _ = _vllm_tp(tp_size, partial.device)
        reduced = all_reduce(partial)
        return {
            "out": attn_res(
                prefix if has_prefix else reduced,
                reduced if has_prefix else None,
                bank,
                score_norm_weight,
                score_proj_weight,
                norm_weight,
                n_valid_rows,
                n_valid_rows if write_bank else -1,
                score_eps,
                norm_eps if norm_weight is not None else 0.0,
            )
        }


class KimiK3AttnResAllReduceFp8Baseline(KimiK3AttnResAllReduceBaseline):
    def baseline(
        self,
        *,
        partial,
        prefix,
        bank,
        score_norm_weight,
        score_proj_weight,
        n_valid_rows=8,
        write_bank=False,
        has_prefix=True,
        norm_weight=None,
        score_eps=1e-5,
        norm_eps=1e-5,
        tp_size=8,
        quantized=None,
        scale=None,
    ):
        """vLLM's two launches with its kernel's per-token fp8 out: quantized and scale, which its launcher allocates
        whatever ``quantized`` and ``scale`` are."""
        import torch

        from aklr.plugins.vllm.models.kimi_k3.attn_res._triton import attn_res
        from aklr.plugins.vllm.models.kimi_k3.attn_res.contract import FP8_MAX

        all_reduce, _ = _vllm_tp(tp_size, partial.device)
        reduced = all_reduce(partial)
        quantized, scale = attn_res(
            prefix if has_prefix else reduced,
            reduced if has_prefix else None,
            bank,
            score_norm_weight,
            score_proj_weight,
            norm_weight,
            n_valid_rows,
            n_valid_rows if write_bank else -1,
            score_eps,
            norm_eps if norm_weight is not None else 0.0,
            quant_dtype=torch.float8_e4m3fn,
            quant_max=FP8_MAX,
        )
        return {"quantized": quantized, "scale": scale}
