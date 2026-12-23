# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs on gfx950 for minimax_sparse_prefill, the step after the indexer in its
minimax_sparse_prefill: the Gluon prefill (SGLANG_OPT_USE_MINIMAX_GLUON_PREFILL, on by default with aiter), which
gathers each request's context into a SHUFFLE scratch and runs aiter's paged-attention Gluon kernel on it; where it
does not take the call (can_use_gluon_prefill, or a context past its scratch), the Triton kernel
flash_prefill_with_gqa_share_sparse. Both read the batch's host lengths as the backend hands them over
(forward_batch.seq_lens_cpu, extend_seq_lens_cpu)."""

from __future__ import annotations

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxSparsePrefillBaseline"]

_BLOCK = 128
# the last call's lengths and their host copies
_HOST = {}


def _host_lengths(cu_seqlens, seq_lens):
    """(seq_lens on the host, each request's new rows as a list). The backend has them on the host before the
    step, so no timed call copies them: they are copied when a call brings lengths the call before did not
    (another tensor, or the same one written since, where torch counts its writes), which a timed call,
    repeating the inputs of the call that warmed it, does not. A CUDA graph capture cannot copy them."""
    import torch

    key = tuple((t, None if t.is_inference() else t._version) for t in (cu_seqlens, seq_lens))
    held = _HOST.get("key")
    if held is not None and all(a is b and u == v for (a, u), (b, v) in zip(held, key)):
        return _HOST["value"]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("the batch's host lengths are copied before a CUDA graph capture, not in it")
    offsets = cu_seqlens.tolist()
    value = (seq_lens.cpu(), [end - start for start, end in zip(offsets, offsets[1:])])
    _HOST.update(key=key, value=value)
    return value


class MinimaxSparsePrefillBaseline(OpBaseline):
    def baseline(
        self, *, q, k_cache, v_cache, req_to_token, slot_ids, topk_idx, cu_seqlens, seq_lens, prefix_lens,
        sm_scale, k_scale=1.0, v_scale=1.0, context_tokens=None, fresh=False, out=None,
    ):  # fmt: skip
        """minimax_sparse_prefill's step 3 on gfx950, as it calls the Gluon prefill and its Triton fallback."""
        from sglang.kernels.ops.attention.minimax_sparse.prefill.gluon_prefill import (
            GluonPrefillUnavailableError,
            can_use_gluon_prefill,
            gluon_sparse_prefill,
        )
        from sglang.kernels.ops.attention.minimax_sparse.prefill.topk_sparse import (
            flash_prefill_with_gqa_share_sparse,
        )

        seq_lens_cpu, q_lens = _host_lengths(cu_seqlens, seq_lens)
        k_scale, v_scale = float(k_scale), float(v_scale)
        if can_use_gluon_prefill(q, k_cache, v_cache, None, _BLOCK, seq_lens_cpu, None, k_scale, v_scale):
            try:
                attended = gluon_sparse_prefill(
                    q=q, k_cache=k_cache, v_cache=v_cache, topk_idx=topk_idx, req_to_token=req_to_token,
                    req_pool_indices=slot_ids, cu_seqlens=cu_seqlens, seq_lens=seq_lens, prefix_lens=prefix_lens,
                    seq_lens_cpu=seq_lens_cpu, block_size_k=_BLOCK, sm_scale=float(sm_scale), k_scale=k_scale,
                    v_scale=v_scale, q_lens_cpu=q_lens,
                )  # fmt: skip
                return {"out": attended}
            except GluonPrefillUnavailableError:
                pass
        longest = max(q_lens)
        attended = flash_prefill_with_gqa_share_sparse(
            q, k_cache, v_cache, None, req_to_token, slot_ids, topk_idx, 1, _BLOCK, cu_seqlens, seq_lens,
            prefix_lens, longest, float(sm_scale), cu_seqblocks_q=cu_seqlens, max_seqblock_q=longest,
            k_scale=k_scale, v_scale=v_scale,
        )  # fmt: skip
        return {"out": attended}
