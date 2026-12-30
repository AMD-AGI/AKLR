# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib
from types import SimpleNamespace

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxM3RoutedSharedMoeBaseline"]

# vLLM's tuned rows a layer shape (AiterMoe's own caches, by the weights' shapes and dtypes): every call builds an
# AiterMoe on its operands, which reads aiter's tuned table once a shape, not once a call
_CACHES: dict[tuple, tuple[dict, dict]] = {}


def _vllm(module: str, what: str):
    """``what`` of vLLM's MiniMax-M3 decode glue (``models/minimax_m3/amd/glue/<module>.py``, vLLM 0.35): without
    it the baseline is unavailable, said, never replaced."""
    try:
        return getattr(importlib.import_module(f"vllm.models.minimax_m3.amd.glue.{module}"), what)
    except ImportError as e:
        raise RuntimeError(
            f"the decode MoE half's baseline is vLLM's own path (models/minimax_m3/amd/glue/{module}.py, vLLM 0.35): "
            f"not importable here ({e})"
        ) from e


def _routed(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    moe_buf,
    w1_scale,
    w2_scale,
    swiglu_limit,
):
    """vLLM's routed call on the given sort (AiterMoe.run_sorted, aiter's fused_moe_2stages at the row the decode glue
    picks, adding into moe_buf, the buffer the glue zeroed in its own launch). moe_buf is the contract's input,
    zeroed before the call as serving zeroes it outside the stretch: no zeroing is timed here. Called again on the
    same inputs (a bench's repeats), stage 2 adds onto the last call's rows: the time is the same, the values not."""
    moe = _vllm("aiter_moe", "AiterMoe")(
        w1=w1,
        w2=w2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk=topk_ids.shape[1],
        swiglu_limit=float(swiglu_limit),
    )
    key = (tuple(w1.shape), tuple(w2.shape), w1.dtype, topk_ids.shape[1], float(swiglu_limit))
    moe._md, moe._tokens = _CACHES.setdefault(key, ({}, {}))
    md, q_dtype_a = moe.metadata(hidden_states.shape[0], exact=True)
    sorted7 = (sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf, None, None)
    return moe.run_sorted(md, q_dtype_a, hidden_states, sorted7, topk_ids, topk_weights)


class MinimaxM3RoutedSharedMoeBaseline(OpBaseline):
    # the framework's own path, not a stand-in: a candidate is checked against it too (the harness's forge driver)
    framework_call = True

    def baseline(
        self, *, x_q, x_scale, shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, out=None, **routed
    ):
        """vLLM 0.35's own path for the stretch, in DecodeGlue.run's order past its side stream's rows: the shared
        expert on the glue's MXFP8 copy of the rows (shared_decode: aiter's MXFP8 GEMMs, the SwiGLU with its MXFP8
        quant between them), then the routed call on the given sort, then ``routed + sh``. The down GEMM is aiter's,
        as served (``dn_triton`` off: the daily recipe's MXFP8 linear preshuffles the down weight in place, and the
        c16 and c48 traces show aiter's kernel there).

        At the side stream's rows (``SIDE_STREAM_MAX_ROWS``, 64) vLLM runs the shared expert on a side stream beside
        the routed call; here the two run one after the other on one stream, so at those widths this baseline's
        time is not the served one: time them on the concurrent clock (the side stream's fork, the shared expert,
        the join, as DecodeGlue.run orders them) or in a served run."""
        weights = _vllm("shared", "SharedWeights")(
            gu=shared_w1, gu_s=shared_w1_scale, dn=shared_w2, dn_s=shared_w2_scale
        )
        limit = float(routed["swiglu_limit"])
        mlp = SimpleNamespace(swiglu_alpha=1.702, swiglu_beta=1.0, swiglu_limit=limit, down_proj=None)
        shared = _vllm("shared", "shared_decode")(weights, mlp, x_q, x_scale)
        return {"out": _routed(**routed) + shared}
