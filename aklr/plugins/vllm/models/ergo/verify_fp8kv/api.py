# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The global-layer verify attention's api and its vLLM route.

Ergo's attention backend hook (``ErgoAttentionKernels.decode``) serves a global layer's decode
rows with ``amd_kernels``' ``verify_fp8kv`` (after its own warm-up, ``_warm_verify``, which keeps
calling ``amd_kernels``); the route takes the decode call where a committed schema serves its
request count and hands any other to ``amd_kernels``. The op reads only this rank's heads, so a
rank decides alone. A request count is first served outside graph capture (the kernel's first
call compiles it and makes its scratch), else it stays ``amd_kernels``' for that graph.
``AKLR_DISABLE=ergo_verify_fp8kv@1.0`` hands every call back."""

from __future__ import annotations

import functools
import json
import logging

import torch
import torch.distributed as dist

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.verify_fp8kv.contract import ERGO_VERIFY_FP8KV

__all__ = ["ergo_verify_fp8kv"]

_LOGGER = logging.getLogger(__name__)
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_VERSIONS = ("0.35.0rc1.dev928",)
_WARM: set[tuple[torch.device, int]] = set()
_WARNED: set[tuple[torch.device, int]] = set()


def _is_rank0() -> bool:
    try:
        from vllm.distributed import get_tp_group

        return get_tp_group().rank_in_group == 0
    except (ImportError, AssertionError, RuntimeError):
        return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def _warn_not_warmed(key: tuple[torch.device, int], reqs: int) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        if _is_rank0():
            _LOGGER.warning(
                "aklr Ergo verify_fp8kv stays amd_kernels' at %d reqs during capture: %s",
                reqs,
                FallbackReason.NOT_WARMED.value,
            )


@api(ERGO_VERIFY_FP8KV)
def ergo_verify_fp8kv(
    q,
    kv_cache,
    block_table,
    seq_lens,
    k_scale,
    v_scale,
    query_len=7,
    sm_scale=0.08838834764831845,
    output=None,
): ...


@functools.cache
def _committed_requests() -> frozenset[int]:
    paths = committed_schema_paths(op_dir(ERGO_VERIFY_FP8KV.op_package))
    return frozenset(w["axes"]["n_reqs"] for path in paths for w in json.loads(path.read_text())["workloads"])


@vllm_route(
    "vllm.models.ergo.amd.akr_attention.ErgoAttentionKernels.decode",
    "amd_kernels.attention.verify_fp8kv",
    versions=_VERSIONS,
)
def _verify_fp8kv(q, kv_cache, block_table, seq_lens, query_len, sm_scale, k_scale, v_scale, output):
    """A global layer's decode rows: the op where a committed schema serves the request count,
    else amd_kernels'."""
    reqs = seq_lens.shape[0]
    if reqs not in _committed_requests():
        return FallbackReason.NO_WORKLOAD
    key = (q.device, reqs)
    if key not in _WARM:
        if torch.cuda.is_current_stream_capturing():
            _warn_not_warmed(key, reqs)
            return FallbackReason.NOT_WARMED
        _WARM.add(key)
    # k_scale / v_scale: the layer's per-tensor scales (one-element tensors)
    return ergo_verify_fp8kv(
        q,
        kv_cache.view(torch.float8_e4m3fn),
        block_table,
        seq_lens,
        k_scale.view(1),
        v_scale.view(1),
        query_len,
        sm_scale,
        output,
    )
