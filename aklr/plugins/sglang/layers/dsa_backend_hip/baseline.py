# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's gfx950 sparse MLA prefill, ``sparse_mla_prefill_gfx950`` as triton_sparse_mla_fwd calls it on a
prefill, LSE asked for, one launch per call."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["DsaSparseMlaFp8DsPrefillBaseline"]


class DsaSparseMlaFp8DsPrefillBaseline(OpBaseline):
    def baseline(self, *, q, kv_cache, indices, sm_scale=192**-0.5, output=None, lse=None):
        """sglang's own call: q_nope and q_rope the views of q it hands the kernel, its own output and LSE, the
        pool's rows and the indices as they come."""
        from sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx950 import sparse_mla_prefill_gfx950

        out, token_lse = sparse_mla_prefill_gfx950(
            q[..., :512], q[..., 512:], kv_cache, indices, float(sm_scale), return_lse=True
        )
        return {"output": out.squeeze(0), "lse": token_lse}
