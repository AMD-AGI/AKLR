# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a server of this checkout runs for the stretch without this op, launch for launch (vLLM's Kimi-K3.1 image,
0.0.0+kk31.020490a, with AKLR's routes on): the query gather, the index query's projection and the indexer, each a
method here (``gather``, ``project``, ``index``: a bench times them apart) and ``baseline`` the three in turn.

The query gather is amd_kernels' own, as ``akr_dsa.qgather`` calls it (``q_bproj_wuk_gather``: the q_b projection,
the all-gather over the DCP group and the W_UK absorption in one launch), its communicator made collectively over a
gloo group of every rank at setup. It reads q_b's weight in a tile order of its own, which a server packs once a
layer at load: here once a set of inputs (not in a timed call: the first call of a set is untimed). The index
query's projection is aiter's GEMM as the routes on vLLM's skinny GEMMs call it for a decode step's rows
(``gemm_a16w16``). The indexer is the op AKLR's route already takes there, ``kimi_k3_fp4_indexer_decode``
(``_fp4_indexer``), asked as a server asks it (``kimi_k3_dsa_pre``'s baseline's dispatcher: the committed kernel
that serves the call under this process's AKLR environment, ``AKLR_MEASURED_DIR``'s measurements among it); where
the dispatcher declines, the server runs the preparation and vLLM's scorer and top-k and so does the baseline (that
op's baseline). ``index_ran`` says which of the two the last index ran on, and a line logs each once. A server runs
the projection and the indexer on the layer's auxiliary stream, beside the query gather; here the three follow
each other on one stream. The MXFP4 query stays inside the indexer's launch: the baseline returns none.

Without amd_kernels (AKLR's CI image) there is no baseline: vLLM's own stretch there is other kernels again."""

from __future__ import annotations

import logging
import weakref

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["KimiK3DsaMidBaseline"]

_LOGGER = logging.getLogger(__name__)
_Q_LORA, _Q_ROWS, _HEADS, _LATENT = 1536, 2304, 96, 576
_INDEX_HEADS, _INDEX_DIM = 32, 128
# which indexer the baseline ran on, logged once an answer
_SAID: set = set()


def _amd():
    """amd_kernels' MLA decode entries."""
    try:
        from amd_kernels.attention import mla_decode_common
    except ImportError as e:
        raise NotImplementedError("the DSA mid's baseline is amd_kernels' query gather") from e
    return mla_decode_common


class KimiK3DsaMidBaseline(DistOpBaseline):
    def __init__(self) -> None:
        # amd_kernels' query gather communicator, made at setup (a collective); None where amd_kernels is not there
        self._gather: object | None = None
        # q_b's weight of the last set of inputs in amd_kernels' tile order (the weight held weakly: a later set's
        # is another tensor)
        self._packed: tuple[weakref.ref, torch.Tensor] | None = None
        # what the last index ran on: AKLR's kernel (its reference), else vLLM's launches and why
        self.index_ran: str | None = None

    def setup(self) -> None:
        """amd_kernels' query gather communicator over a gloo group of the default group's ranks, as vLLM makes
        it at its first DSA layer (``akr_dsa.init_comms``); nothing where amd_kernels is not importable."""
        self._gather = self._packed = None
        try:
            from amd_kernels.attention import mla_decode_common as mla
        except ImportError:
            return
        if not dist.is_initialized():
            return
        group = dist.new_group(backend="gloo")
        device = torch.device("cuda", torch.cuda.current_device())
        shape = dict(q_lora=_Q_LORA, q_b_rows=_Q_ROWS, heads=_HEADS)
        if mla.q_gather_comm_unsupported_reason(dist.get_rank(), group, device, "q", **shape) is None:
            self._gather = mla.q_gather_comm(dist.get_rank(), group, device, "q", **shape)

    def teardown(self) -> None:
        self._gather = self._packed = None

    def gather(self, *, q_c, q_b_weight, w_uk, q_lat=None):
        """q_lat [n_rows, 96, 576] of amd_kernels' query gather over every rank's q."""
        mla = _amd()
        if self._gather is None:
            raise NotImplementedError(
                "amd_kernels' query gather communicator could not be made on this group"
            )
        if self._packed is None or self._packed[0]() is not q_b_weight:
            self._packed = (weakref.ref(q_b_weight), mla.pack_q_b(q_b_weight))
        if q_lat is None:
            q_lat = torch.empty(q_c.shape[0], _HEADS, _LATENT, dtype=torch.bfloat16, device=q_c.device)
        call = (self._gather, q_c, self._packed[1], w_uk)
        reason = mla.q_bproj_wuk_gather_unsupported_reason(*call, out=q_lat)
        if reason is not None:
            raise NotImplementedError(reason)
        mla.q_bproj_wuk_gather(*call, out=q_lat)
        return q_lat

    def project(self, *, q_c, wq_weight):
        """The index query [n_rows, 32, 128] of aiter's GEMM, as vLLM's wq_index runs."""
        try:
            from aiter.tuned_gemm import gemm_a16w16
        except ImportError as e:
            raise NotImplementedError("the index query's projection is aiter's GEMM") from e
        return gemm_a16w16(q_c, wq_weight, None).view(-1, _INDEX_HEADS, _INDEX_DIM)

    def index(self, *, q, keys, slots, weights, cache, block_table, row_ends, indices, scores, storage="row_major",
              weight_scale=0.015625):  # fmt: skip
        """indices and scores, written in place, of the indexer as a server's dispatcher answers it: AKLR's
        kernel, else the preparation and vLLM's scorer and top-k (that op's baseline)."""
        from aklr.core.runtime.dispatch import FallbackReason
        from aklr.plugins.vllm.models.kimi_k3.dsa_pre.baseline import _dispatcher
        from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.contract import (
            KIMI_K3_FP4_INDEXER_DECODE as INDEX,
        )

        call = dict(
            q=q,
            keys=keys,
            slots=slots,
            weights=weights,
            cache=cache,
            block_table=block_table,
            row_ends=row_ends,
            indices=indices,
            scores=scores,
            storage=storage,
            weight_scale=weight_scale,
        )
        dispatcher = _dispatcher(INDEX, q.device)
        asked = {p.name: p.default for p in INDEX.api_params} | call
        result = dispatcher.dispatch(asked)
        if isinstance(result, FallbackReason):
            self.index_ran = f"vLLM's launches behind AKLR's preparation (AKLR's dispatcher: {result.value})"
            INDEX.baseline.baseline(**call)
        else:
            self.index_ran = f"AKLR's kernel {dispatcher.serving(asked).kernel_ref}"
        if self.index_ran not in _SAID:
            _SAID.add(self.index_ran)
            _LOGGER.warning("kimi_k3_dsa_mid's baseline runs the indexer on %s", self.index_ran)
        return indices, scores

    def baseline(self, *, q_c, q_b_weight, w_uk, wq_weight, keys, slots, weights, cache, block_table, row_ends,
                 indices, scores, dcp_size=8, storage="row_major", weight_scale=0.015625, q_lat=None,
                 q_payload=None, q_scales=None):  # fmt: skip
        """The server's q_lat, indices and scores of this rank; cache is written in place."""
        q_lat = self.gather(q_c=q_c, q_b_weight=q_b_weight, w_uk=w_uk, q_lat=q_lat)
        self.index(
            q=self.project(q_c=q_c, wq_weight=wq_weight),
            keys=keys,
            slots=slots,
            weights=weights,
            cache=cache,
            block_table=block_table,
            row_ends=row_ends,
            indices=indices,
            scores=scores,
            storage=storage,
            weight_scale=weight_scale,
        )
        return {"q_lat": q_lat, "indices": indices, "scores": scores}
