# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a server of this checkout runs for the stretch without this op, launch for launch (vLLM's Kimi-K3.1 image,
0.0.0+kk31.020490a, with AKLR's routes on): the DCP top-k merge, the sparse MLA and the DCP combine, each a method
here (``merge``, ``sparse``, ``combine``: a bench times them apart) and ``baseline`` the three in turn.

The merge is the op AKLR's route already takes there, ``kimi_k3_dcp_topk_merge`` (``akr_dsa.gather_merge``), asked
as a server asks it (``kimi_k3_dsa_pre``'s baseline's dispatcher: the committed kernel that serves the call under
this process's AKLR environment, ``AKLR_MEASURED_DIR``'s measurements among it); where the dispatcher declines, the
server runs amd_kernels' launch and so does the baseline (that op's baseline). ``merge_ran`` says which of the two
the last merge ran on, and a line logs each once. The other two are amd_kernels' own, as
``akr_dsa.sparse_mla_decode`` and ``akr_dsa.combine`` call them: ``fp8_sparse_mla_decode`` and ``lse_combine_vup``
with the gate, its communicator made collectively over a gloo group of every rank at setup. A server runs the merge
on the layer's auxiliary stream and joins it before the sparse MLA; here the three follow each other on one stream.

amd_kernels' sparse MLA reads the cache as whole records, so the three parts this op takes are packed into records
once a set of inputs (not in a timed call: the first call of a set is untimed). Its combine up-projects on the rank
that holds a partial, with that rank's W_UV of the head, where this op's reference takes the owner's: one W_UV in a
server, where every rank holds the same weight, and two wherever each rank draws its own. The baseline's output is
therefore a server's, and the reference's only where the ranks hold one W_UV.

Without amd_kernels (AKLR's CI image) there is no baseline: vLLM's own stretch there is other kernels again."""

from __future__ import annotations

import logging
import weakref

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["KimiK3DsaBackBaseline"]

_LOGGER = logging.getLogger(__name__)
_HEADS, _V_HEAD, _KV_LORA, _ROPE = 96, 128, 512, 64
_RECORD = _KV_LORA + 16 + 2 * _ROPE
# which merge the baseline ran on, logged once an answer
_SAID: set = set()


def _amd():
    """amd_kernels' MLA decode entries."""
    try:
        from amd_kernels.attention import mla_decode_common
    except ImportError as e:
        raise NotImplementedError("the DSA back's baseline is amd_kernels' sparse MLA and combine") from e
    return mla_decode_common


class KimiK3DsaBackBaseline(DistOpBaseline):
    def __init__(self) -> None:
        # amd_kernels' combine communicator, made at setup (a collective); None where amd_kernels is not there
        self._combine: object | None = None
        # the records of the last set of inputs, and its three parts (held weakly: a later set's are other tensors)
        self._records: tuple[tuple[weakref.ref, ...], torch.Tensor] | None = None
        # what the last merge ran on: AKLR's kernel (its reference), else amd_kernels' launch and why
        self.merge_ran: str | None = None

    def setup(self) -> None:
        """The merge's baseline's communicator (for a dispatcher that declines the merge) and amd_kernels' combine
        communicator over a gloo group of the default group's ranks, as vLLM makes them at its first DSA layer
        (``akr_dsa.init_comms``); nothing where amd_kernels is not importable."""
        from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.contract import KIMI_K3_DCP_TOPK_MERGE

        self._combine = self._records = None
        KIMI_K3_DCP_TOPK_MERGE.baseline.setup()
        try:
            from amd_kernels.attention import mla_decode_common as mla
        except ImportError:
            return
        if not dist.is_initialized():
            return
        group = dist.new_group(backend="gloo")
        device = torch.device("cuda", torch.cuda.current_device())
        shape = dict(heads=_HEADS, v_head=_V_HEAD, kv_lora=_KV_LORA, is_lse_base_on_e=True)
        if mla.lse_combine_comm_unsupported_reason(dist.get_rank(), group, device, **shape) is None:
            self._combine = mla.lse_combine_comm(dist.get_rank(), group, device, **shape)

    def teardown(self) -> None:
        from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.contract import KIMI_K3_DCP_TOPK_MERGE

        self._combine = self._records = None
        KIMI_K3_DCP_TOPK_MERGE.baseline.teardown()

    def merge(self, *, scores, local_idx, block_table, dcp_size=8, page_size=1152, block_stride=64):
        """(slots [n_rows, topk], indptr [n_rows + 1]) of the DCP top-k merge as a server's dispatcher answers it:
        AKLR's kernel, else amd_kernels' launch (that op's baseline)."""
        from aklr.core.runtime.dispatch import FallbackReason
        from aklr.plugins.vllm.models.kimi_k3.dcp_topk_merge.contract import KIMI_K3_DCP_TOPK_MERGE as MERGE
        from aklr.plugins.vllm.models.kimi_k3.dsa_pre.baseline import _dispatcher

        rows, topk = scores.shape
        call = dict(
            scores=scores,
            local_idx=local_idx,
            block_table=block_table,
            dcp_size=dcp_size,
            page_size=page_size,
            block_stride=block_stride,
            slots=torch.empty(rows, topk, dtype=torch.int32, device=scores.device),
            indptr=torch.empty(rows + 1, dtype=torch.int32, device=scores.device),
        )
        dispatcher = _dispatcher(MERGE, scores.device)
        asked = {p.name: p.default for p in MERGE.api_params} | call
        result = dispatcher.dispatch(asked)
        if isinstance(result, FallbackReason):
            self.merge_ran = f"amd_kernels' launch (AKLR's dispatcher: {result.value})"
            MERGE.baseline.baseline(**call)
        else:
            self.merge_ran = f"AKLR's kernel {dispatcher.serving(asked).kernel_ref}"
        if self.merge_ran not in _SAID:
            _SAID.add(self.merge_ran)
            _LOGGER.warning("kimi_k3_dsa_back's baseline runs the merge on %s", self.merge_ran)
        return call["slots"], call["indptr"]

    def _packed(self, kv_latent, kv_scale, kv_rope):
        """The three parts as amd_kernels reads a cache: [n_records, 656] bytes."""
        parts = (kv_latent, kv_scale, kv_rope)
        if self._records is None or any(held() is not part for held, part in zip(self._records[0], parts)):
            n = kv_latent.shape[0]
            records = torch.empty(n, _RECORD, dtype=torch.uint8, device=kv_latent.device)
            records[:, :_KV_LORA] = kv_latent.reshape(n, _KV_LORA).contiguous().view(torch.uint8)
            records[:, _KV_LORA : _KV_LORA + 16] = kv_scale.reshape(n, 4).contiguous().view(torch.uint8)
            records[:, _KV_LORA + 16 :] = kv_rope.reshape(n, _ROPE).contiguous().view(torch.uint8)
            self._records = (tuple(weakref.ref(part) for part in parts), records)
        return self._records[1]

    def sparse(self, *, q, kv_latent, kv_scale, kv_rope, slots, indptr, sm_scale=576**-0.5):
        """(x [n_rows, 96, 512] bf16, lse [n_rows, 96]) of amd_kernels' sparse MLA over this rank's KV rows."""
        mla = _amd()
        call = (q, self._packed(kv_latent, kv_scale, kv_rope), indptr, slots.view(-1), sm_scale)
        reason = mla.fp8_sparse_mla_decode_unsupported_reason(*call)
        if reason is not None:
            raise NotImplementedError(reason)
        return mla.fp8_sparse_mla_decode(*call)

    def combine(self, *, x, lse, w_uv_t, gate, seq_lens, query_start_loc, out=None):
        """out [n_rows, 12, 128] of amd_kernels' combine of every rank's partials, gated."""
        mla = _amd()
        if self._combine is None:
            raise NotImplementedError("amd_kernels' combine communicator could not be made on this group")
        if out is None:
            out = torch.empty(x.shape[0], _HEADS // 8, _V_HEAD, dtype=torch.bfloat16, device=x.device)
        call = (self._combine, x, lse, w_uv_t, out, seq_lens, query_start_loc, gate)
        reason = mla.lse_combine_vup_unsupported_reason(*call)
        if reason is not None:
            raise NotImplementedError(reason)
        mla.lse_combine_vup(*call)
        return out

    def baseline(self, *, scores, local_idx, block_table, q, kv_latent, kv_scale, kv_rope, w_uv_t, gate, seq_lens,
                 query_start_loc, dcp_size=8, page_size=1152, storage="row_major", block_stride=64,
                 sm_scale=576**-0.5, out=None):  # fmt: skip
        """The server's out [n_rows, 12, 128] of this rank."""
        _amd()
        if self._combine is None:
            raise NotImplementedError("amd_kernels' combine communicator could not be made on this group")
        slots, indptr = self.merge(
            scores=scores,
            local_idx=local_idx,
            block_table=block_table,
            dcp_size=dcp_size,
            page_size=page_size,
            block_stride=block_stride,
        )
        x, lse = self.sparse(
            q=q,
            kv_latent=kv_latent,
            kv_scale=kv_scale,
            kv_rope=kv_rope,
            slots=slots,
            indptr=indptr,
            sm_scale=sm_scale,
        )
        out = self.combine(
            x=x,
            lse=lse,
            w_uv_t=w_uv_t,
            gate=gate,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            out=out,
        )
        return {"out": out}
