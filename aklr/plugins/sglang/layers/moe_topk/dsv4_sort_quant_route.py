# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Route: DeepSeek-V4.1's MoE sort + stage-1 mxfp8 quant in one launch (dsv4_sort_quant).

sglang patches aiter's fused_moe with its small-batch sort (apply_aiter_small_moe_sort_patch): 0.5.23's fuses the
stage-1 quant only for hidden sizes that are multiples of 2048; 1.0.0's, which this route wraps, for multiples of 512
up to 256 pairs too (DeepSeek-V4.1's first 36 rows, which this route's sort, ahead of it, still takes), returns whether
it patched, and adds MXFP4 quant-sorts and an accumulated addend, which this shape does not reach. Around that patch,
this route adds one more layer: for DeepSeek-V4.1's shape (385 experts, top 7, hidden 5120, mxfp8 activations, block 32) the sort hands
aiter both the sorted metadata and the quantized activations, and aiter's quant-sort call for that same input
returns them. Anything else goes to sglang's patch and aiter unchanged."""

from __future__ import annotations

import functools
import logging
from contextvars import ContextVar

from aklr.plugins.sglang.hook import sglang_route

_LOGGER = logging.getLogger(__name__)

_N_COLS = 5120
_EXPERTS = 385
_TOPK = 7
_BLOCK = 32
# past 288 rows the kernel measured behind the two launches it replaces
_MAX_PAIRS = 288 * _TOPK

_pending: ContextVar = ContextVar("aklr_dsv4_sort_quant_input", default=None)
_emitted: ContextVar = ContextVar("aklr_dsv4_sort_quant_out", default=None)


@functools.cache
def _install():
    """Wrap the three aiter functions this route steps between, or leave them alone.

    An aiter without them is an aiter this route cannot step into, and SGLang's own patch of the
    same three returns quietly in that case: taking the module globals apart first would abort
    every ``AiterRunnerCore`` the process builds, this model's and every other's."""
    import torch

    from aklr.plugins.sglang.layers.moe_topk.dsv4_sort_quant import sort_quant

    try:
        import aiter.fused_moe as fm
        from aiter import dtypes

        inner_fused = fm.fused_moe
        inner_sort = fm._moe_sorting_impl
        inner_quant = fm.fused_dynamic_mxfp8_quant_moe_sort
    except (ImportError, AttributeError) as error:
        _LOGGER.info("DeepSeek-V4.1's fused sort and quant not installed: %s", error)
        return

    # SGLang asks aiter's fused_moe for its parameters to learn whether this build takes no_combine
    # and output, and caches the answer for the process. A wrapper of its own shape would answer no
    # for every model on this runner, so the wrapper carries the signature it wraps.
    @functools.wraps(inner_fused)
    def fused_moe(hidden_states, w1, w2, topk_weight, topk_ids, *args, **kwargs):
        take = (
            kwargs.get("quant_type") == fm.QuantType.per_1x32
            and kwargs.get("quant_dtype_a") == dtypes.fp8
            and w1.dtype == dtypes.fp4x2
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and hidden_states.dim() == 2
            and hidden_states.shape[1] == _N_COLS
            and topk_ids.dim() == 2
            and topk_ids.shape[1] == _TOPK
            and 0 < topk_ids.numel() <= _MAX_PAIRS
            and topk_ids.dtype == torch.int32
            and topk_ids.is_contiguous()
            and topk_weight.dtype == torch.float32
            and topk_weight.is_contiguous()
            and kwargs.get("expert_mask") is None
            and kwargs.get("num_local_tokens") is None
        )
        token_in = _pending.set(hidden_states if take else None)
        token_out = _emitted.set(None)
        try:
            return inner_fused(hidden_states, w1, w2, topk_weight, topk_ids, *args, **kwargs)
        finally:
            _emitted.reset(token_out)
            _pending.reset(token_in)

    def sorting_impl(
        topk_ids,
        topk_weights,
        num_experts,
        model_dim,
        moebuf_dtype,
        block_size,
        expert_mask,
        num_local_tokens,
        dispatch_policy,
        use_opus,
        return_local_topk_ids=False,
        accumulate=True,
        output_aux=False,
        **kwargs,
    ):
        x = _pending.get()
        if (
            x is not None
            and int(num_experts) == _EXPERTS
            and int(block_size) == _BLOCK
            and int(model_dim) == _N_COLS
            and expert_mask is None
            and num_local_tokens is None
            and not return_local_topk_ids
            and not output_aux
            and accumulate
            and kwargs.get("output") is None
            and topk_ids.shape[0] == x.shape[0]
        ):
            device = topk_ids.device
            m, topk = topk_ids.shape
            max_padded = int(topk_ids.numel() + num_experts * block_size - topk)
            max_blocks = (max_padded + block_size - 1) // block_size
            sorted_ids = torch.empty(max_padded, dtype=torch.int32, device=device)
            sorted_weights = torch.empty(max_padded, dtype=torch.float32, device=device)
            sorted_expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=device)
            num_valid_ids = torch.empty(2, dtype=torch.int32, device=device)
            moe_buf = torch.empty((m, model_dim), dtype=moebuf_dtype, device=device)
            qout = torch.empty(m, model_dim, dtype=torch.float8_e4m3fn, device=device)
            # as aiter's: the scale bytes of the padding rows are whatever the buffer held
            qscale = torch.empty(
                ((max_padded + 31) // 32) * 32, model_dim // 32, dtype=torch.uint8, device=device
            )
            sort_quant(
                topk_ids,
                topk_weights,
                x,
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                moe_buf,
                int(block_size),
                int(num_experts),
                qout,
                qscale,
            )
            _emitted.set((x, qout, qscale.view(torch.float8_e8m0fnu)))
            return sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf
        return inner_sort(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            use_opus,
            return_local_topk_ids=return_local_topk_ids,
            accumulate=accumulate,
            output_aux=output_aux,
            **kwargs,
        )

    def quant(input, sorted_ids, *args, **kwargs):
        pre = _emitted.get()
        if pre is not None and pre[0].data_ptr() == input.data_ptr() and pre[0].shape == input.shape:
            _emitted.set(None)
            return pre[1], pre[2]
        return inner_quant(input, sorted_ids, *args, **kwargs)

    fm.fused_moe = fused_moe
    fm._moe_sorting_impl = sorting_impl
    fm.fused_dynamic_mxfp8_quant_moe_sort = quant


@sglang_route(
    "sglang.kernels.ops.moe.moe_sorting_small.apply_aiter_small_moe_sort_patch",
    versions=("1.0.0",),
    around=True,
)
def _apply_small_sort_patch(orig):
    """sglang's patch, then DeepSeek-V4.1's fused sort + quant around it (once per process); what sglang's returns
    (1.0.0: whether it patched aiter)."""
    out = orig()
    _install()
    return out
