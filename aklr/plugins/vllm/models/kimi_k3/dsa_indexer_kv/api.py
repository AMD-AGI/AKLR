# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The indexer key and head weights op's api and its vLLM route.

vLLM 0.35's ``KimiK3DSAIndexer.forward`` projects the layer's normed rows twice with unquantized ``ReplicatedLinear``
layers, wk_index (the shared key) and wv_index (a weight a head), two GEMMs reading the same rows. The route runs
``kimi_k3_dsa_indexer_kv`` on the rows first, then vLLM's forward with the two layers standing in by the op's k and v
for the length of the call: the query projection, the key's norm, the quantization and the scoring stay vLLM's, on
every branch of its forward.

It serves inside graph captures only, at the rows the op's committed schemas hold. The first eager call at a count of
rows (vLLM's warm-up pass in front of a capture) runs the op on the call's own rows beside vLLM's two GEMMs and holds
them to 40 dB, which also warms the op's Point for the captures; a capture of rows no eager call checked, or whose
check failed, stays vLLM's. The op's outputs are this rank's own, so each rank takes a call or not alone. Each distinct
thing it does is logged once (``aklr DSA indexer k / v ...``). ``AKLR_DISABLE=kimi_k3_dsa_indexer_kv@1.0`` keeps
vLLM's two GEMMs."""

from __future__ import annotations

import functools
import json
import logging

import torch

from aklr.core.contract.locate import committed_schema_paths, op_dir
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.dsa_indexer_kv.contract import KIMI_K3_DSA_INDEXER_KV

__all__ = ["kimi_k3_dsa_indexer_kv"]

_LOGGER = logging.getLogger(__name__)
# the op's contract holds k and v to 45 dB of its reference; vLLM's GEMMs and the op are a rounding apart
_MIN_DB = 40.0
_SEEN: set[str] = set()
# the first eager call's check at a count of rows: whether the op held to vLLM's GEMMs there
_VERDICTS: dict[int, bool] = {}


@api(KIMI_K3_DSA_INDEXER_KV)
def kimi_k3_dsa_indexer_kv(x, wk, wv, k=None, v=None): ...


def _once(message: str) -> None:
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.warning("aklr DSA indexer k / v %s", message)


@functools.cache
def _rows() -> frozenset[int]:
    """The rows the op's committed schemas serve."""
    rows = set()
    for path in committed_schema_paths(op_dir(KIMI_K3_DSA_INDEXER_KV.op_package)):
        data = json.loads(path.read_text())
        if data.get("contract_id") == KIMI_K3_DSA_INDEXER_KV.contract_id:
            rows.update(w["axes"]["n_rows"] for w in data["workloads"])
    return frozenset(rows)


class _Given(torch.nn.Module):
    """A projection standing in for one of the indexer's ``ReplicatedLinear`` layers: its output, made already."""

    def __init__(self, out: torch.Tensor):
        super().__init__()
        self.out = out

    def forward(self, x):
        return self.out, None


def _db(ours: torch.Tensor, theirs: torch.Tensor) -> float:
    """``ours``' signal-to-error ratio against ``theirs``, in dB."""
    error = (ours.float() - theirs.float()).square().sum().item()
    signal = theirs.float().square().sum().item()
    return float("inf") if error == 0 else 10 * torch.log10(torch.tensor(signal / error)).item()


def _check(indexer, x: torch.Tensor) -> bool:
    """The op on the call's own rows against vLLM's two GEMMs (which warms its Point for the captures)."""
    rows = x.shape[0]
    out = kimi_k3_dsa_indexer_kv(x, indexer.wk_index.weight, indexer.wv_index.weight)
    if isinstance(out, FallbackReason):
        _once(f"stays vLLM's at {rows} rows: the dispatcher's verdict {out.value}")
        return False
    k, v = out
    k_db, v_db = _db(k, indexer.wk_index(x)[0]), _db(v, indexer.wv_index(x)[0])
    _once(f"checked at {rows} rows: k {k_db:.1f} dB, v {v_db:.1f} dB against vLLM's GEMMs")
    # each on its own: NaN fails a comparison, and min() would pass over it
    return k_db >= _MIN_DB and v_db >= _MIN_DB


@vllm_route(
    "vllm.model_executor.layers.mla.MultiHeadLatentAttentionWrapper.forward",
    "vllm.models.kimi_k3.amd.dsa.KimiK3DSAIndexer.forward",
    versions=("0.35.0", "0.36.0"),
)
def _forward(self, hidden_states, index_q_input, positions=None, rotary_emb=None):
    """vLLM's indexer forward with wk_index and wv_index given by the op: inside a capture at rows an eager call
    checked; every other call vLLM's. vLLM 0.35 builds both as unquantized, bias-free ``ReplicatedLinear`` layers;
    the dispatcher holds the rows and their weights to the contract."""
    wk, wv = self.wk_index, self.wv_index
    rows = hidden_states.shape[0]
    if rows not in _rows():
        return FallbackReason.NO_WORKLOAD
    if not torch.cuda.is_current_stream_capturing():
        if rows not in _VERDICTS:
            _VERDICTS[rows] = _check(self, hidden_states)
        return FallbackReason.NOT_WARMED
    if not _VERDICTS.get(rows, False):
        _once(f"stays vLLM's at {rows} rows in a capture: no eager call checked them or the check failed")
        return FallbackReason.NOT_WARMED
    out = kimi_k3_dsa_indexer_kv(hidden_states, wk.weight, wv.weight)
    if isinstance(out, FallbackReason):
        _once(f"declines {rows} rows in a capture ({out.value})")
        return out
    modules = self._modules
    modules["wk_index"], modules["wv_index"] = _Given(out[0]), _Given(out[1])
    try:
        result = original(_forward)(self, hidden_states, index_q_input, positions, rotary_emb)
    finally:
        modules["wk_index"], modules["wv_index"] = wk, wv
    _once(f"serves {rows} rows in a graph capture")
    return result
