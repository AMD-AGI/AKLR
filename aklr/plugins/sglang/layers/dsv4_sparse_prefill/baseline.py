# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs on gfx950 for dsv4_sparse_prefill: the call _forward_prefill_opus makes of
opus_sparse_prefill (sglang.kernels.ops.attention.dsv4.opus_sparse_prefill_hip), aiter's pa_sparse_prefill_opus on
the two CSR sources; without an extend source sglang hands aiter an empty one itself."""

from __future__ import annotations

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Dsv4SparsePrefillBaseline"]


class Dsv4SparsePrefillBaseline(OpBaseline):
    def baseline(
        self, *, q, kv, indices, indptr, attn_sink, sm_scale, extend_kv=None, extend_indices=None,
        extend_indptr=None, output=None,
    ):  # fmt: skip
        """opus_sparse_prefill as _forward_prefill_opus calls it: (kv, its CSR) and, for ratios 1 and 2, the SWA
        rows and their CSR as the extend source."""
        from sglang.kernels.ops.attention.dsv4.opus_sparse_prefill_hip import opus_sparse_prefill

        extend = {}
        if extend_kv is not None:
            extend = {"extend_kv": extend_kv, "extend_csr": (extend_indices, extend_indptr)}
        return {"output": opus_sparse_prefill(q, kv, (indices, indptr), attn_sink, float(sm_scale), **extend)}
