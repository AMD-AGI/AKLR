# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Engram projections' api and its vLLM routes.

vLLM 0.35.0's ROCm Engram (``RocmEngram``, TP-sharded gate) runs about sixteen launches at each of DeepSeek-V4.1's two
Engram layers: the all-gather of the staged rows, the rank's shard of the MXFP8 wkv GEMM, the gate's partial sums,
their all-gather and the gate's finish. The projection reads only the step's hash ids, whose rows the model's
prologue stages for both layers before the first decoder layer (``Engram.prepare_embeddings``). There, once the
second layer's rows are staged, the op runs both layers' projections in one launch, the ranks exchanging their rows
and their output columns inside it, and every rank keeps both layers' whole outputs. Each layer's ``Engram.forward``
then runs vLLM's own unsharded gate (the base ``Engram._post_wkv``, one launch, no exchange) on its kept output.

The op's kernel waits inside itself on every other rank of the TP group, so a rank that serves a call while another
declines it leaves the first spinning until its wait gives up. Every decision reads only what is the same on every
rank: the model's configuration and its two Engram layers' (``--monokernel``, the table's and the projection's split
over the TP group), agreed by the ranks at the first step that gets to them, the step's tokens, and the dispatcher's
verdict, agreed at a key's first call. A captured graph keeps what its capture decided. ``AKLR_DISABLE=
deepseek_v41_engram_kv@1.0`` hands both layers to vLLM."""

from __future__ import annotations

import logging
import weakref
from types import SimpleNamespace

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.engram_kv.contract import DEEPSEEK_V41_ENGRAM_KV

__all__ = ["deepseek_v41_engram_kv", "kept"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_ENGRAM = "vllm.models.deepseek_v41.common.engram.Engram"
_AMD = "vllm.models.deepseek_v41.amd"
# the two routes stand or fall together: the gate reads what the projections' route kept
_GROUP = "deepseek_v41_engram_kv"
_WHAT = "DeepSeek-V4.1 Engram projections"
TP = 4
# vLLM's mono decode steps: up to 8 requests of a token and 5 drafts
MAX_TOKENS = 48
# the step's first Engram layer, staged and not yet served: (its Engram, its tokens)
_FIRST = SimpleNamespace(engram=None, n_tokens=0)
# an Engram -> its whole wkv output of the step, kept for its gate
_KEPT: weakref.WeakKeyDictionary[object, torch.Tensor] = weakref.WeakKeyDictionary()
# a step's second Engram -> (its first, what the op reads of the TP group for the two and its agreed verdicts by
# (device, tokens), else why their steps stay vLLM's)
_PAIRS: weakref.WeakKeyDictionary[object, tuple[weakref.ref, SimpleNamespace | str]] = (
    weakref.WeakKeyDictionary()
)
# the kernel's group state by (device, package)
_GROUPS: dict = {}


@api(DEEPSEEK_V41_ENGRAM_KV)
def deepseek_v41_engram_kv(rows0, rows1, wkv0, wkv0_scale, wkv1, wkv1_scale, tp_size=4, kv=None): ...


def kept(engram, n_tokens: int) -> bool:
    """Whether the op served ``engram``'s projection of the step in progress, of ``n_tokens`` tokens: its whole output
    kept for its gate, which then runs token by token (the base ``Engram._post_wkv``), a token's write its own."""
    kv = _KEPT.get(engram)
    return kv is not None and kv.shape[0] == n_tokens


def _once(message: str, level: int = logging.INFO) -> None:
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.log(level, "aklr %s %s", _WHAT, message)


def _row_major_wkv(wkv) -> bool:
    """Whether vLLM's wkv GEMM is the 32 x 32 block-scaled MXFP8 one on the row-major weight it keeps: an e4m3
    weight with one E8M0 scale row every 32 rows, no bias, and no preshuffled weight in its place."""
    weight, scale = getattr(wkv, "weight", None), getattr(wkv, "weight_scale", None)
    if weight is None or scale is None or getattr(wkv, "bias", None) is not None:
        return False
    n, k = weight.shape
    shuffled = getattr(wkv, "weight_preshuffled", None)
    return (
        weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        and scale.dtype == torch.uint8
        and scale.shape == (n // 32, k // 32)
        and scale.is_contiguous()
        and (shuffled is None or shuffled.data_ptr() != weight.data_ptr())
    )


def _engram_out_of_contract(engram, tp) -> str | None:
    """What of one Engram layer no contract states, or None."""
    from vllm.models.deepseek_v41.amd.engram import RocmEngram

    table = engram.embed_tokens
    if type(engram) is not RocmEngram or engram.kv_shards != TP or tp.world_size != TP:
        return "an Engram whose projection is not split over a TP group of four"
    if table.tp_size != TP or table.dp_size != 1 or table.cpu_offload or engram._prefetch_stream is not None:
        return "an Engram table not split over the TP group alone, or offloaded to host memory"
    if engram.use_sequence_parallel or engram._batch is not None or engram._gather_columns is not None:
        return "sequence parallelism, a batched lookup or a model's own column gather"
    n_cols, in_dim = engram.wkv.weight.shape
    if (
        table.part_n_hash_cols * TP != table.n_hash_cols
        or engram.staged_rows.shape[1:] != (table.part_n_hash_cols, in_dim // table.n_hash_cols)
        or n_cols * TP != (engram.hc_mult + 1) * engram.dim
        or not _row_major_wkv(engram.wkv)
    ):
        return "a projection other than the row-major 32 x 32 block-scaled MXFP8 GEMM of the staged rows"
    return None


def _pair(first, second) -> SimpleNamespace | str:
    """What the op reads of the TP group for the two Engrams, or why their steps stay vLLM's: the same on every rank,
    agreed at the first step that gets here, which every rank reaches at the same point."""
    known = _PAIRS.get(second)
    if known is not None and known[0]() is first:
        return known[1]
    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v41.amd.ops import monokernel_cdna3_or_4

    tp = get_tp_group()
    why = None if monokernel_cdna3_or_4() else "a model without --monokernel"
    why = why or _engram_out_of_contract(first, tp) or _engram_out_of_contract(second, tp)
    if why is None and (
        first.wkv.weight.shape != second.wkv.weight.shape
        or first.staged_rows.shape != second.staged_rows.shape
    ):
        why = "two Engram layers of other shapes"
    if not ranks.all_ranks(why is None, tp.cpu_group):
        why = why or "another TP rank's Engram layers"
    pair = why or SimpleNamespace(cpu_group=tp.cpu_group, verdicts={})
    _PAIRS[second] = (weakref.ref(first), pair)
    return pair


@vllm_route(
    f"{_AMD}.model.DeepseekV4Model.forward",
    f"{_ENGRAM}.prepare_embeddings",
    versions=("0.35.0",),
    group=_GROUP,
)
def _prepare_embeddings(self, hash_ids):
    """vLLM's lookup of the layer's rows; once the step's second Engram layer's are staged, both layers' whole wkv
    outputs by the op, kept for their gates. The model's prologue stages its Engram layers in order, every rank
    alike."""
    original(_prepare_embeddings)(self, hash_ids)
    _KEPT.pop(self, None)
    n_tokens = hash_ids.shape[0]
    first, _FIRST.engram = _FIRST.engram, None
    if self.layer_hash_index == 0:
        _FIRST.engram, _FIRST.n_tokens = self, n_tokens
        return None
    if first is None or self.layer_hash_index != 1 or _FIRST.n_tokens != n_tokens:
        return None
    if not 1 <= n_tokens <= MAX_TOKENS:
        _once(f"falls back at {n_tokens} tokens: past the op's {MAX_TOKENS}")
        return None
    pair = _pair(first, self)
    if isinstance(pair, str):
        _once(f"falls back: {pair}")
        return None
    args = (
        first.staged_rows[:n_tokens],
        self.staged_rows[:n_tokens],
        first.wkv.weight,
        first.wkv.weight_scale,
        self.wkv.weight,
        self.wkv.weight_scale,
    )
    device = hash_ids.device
    # the output: its width, the whole wkv's, is no input's, so the caller hands it
    kv = torch.empty(2, n_tokens, TP * self.wkv.weight.shape[0], dtype=torch.bfloat16, device=device)
    kwargs = {"tp_size": TP, "kv": kv}
    verdict, package = ranks.agreed(
        deepseek_v41_engram_kv, args, kwargs, (device, n_tokens), pair.cpu_group, pair.verdicts
    )
    if verdict is not None:
        _once(f"falls back at {n_tokens} tokens: {verdict.value}")
        return None
    contract_id = DEEPSEEK_V41_ENGRAM_KV.contract_id
    if ranks.group(device, package, _GROUPS, _WHAT, contract_id) is None:
        _once("falls back: the kernel's peer memory could not be set up")
        return None
    kv = ranks.served(deepseek_v41_engram_kv, args, kwargs, _WHAT, contract_id)
    _KEPT[first], _KEPT[self] = kv[0], kv[1]
    # a warning, so that the line shows at any vLLM log level: once, at the first step served
    _once("serves both layers' projections", logging.WARNING)
    return None


@vllm_route(
    f"{_AMD}.mono_decode.MonoDecodeLayer.__call__", f"{_ENGRAM}.forward", versions=("0.35.0",), group=_GROUP
)
def _forward(self, hidden_states, hash_ids, token_mask=None):
    """vLLM's unsharded gate (the base ``Engram._post_wkv``) on the layer's whole wkv output the op left for this
    step; any other call is vLLM's. No function of vLLM's names ``forward`` where it calls the layer (the call goes
    through ``Module.__call__``): the hook's check of the caller passes on ``runner.forward(`` in
    ``MonoDecodeLayer.__call__``."""
    kv = _KEPT.pop(self, None)
    n_tokens = hash_ids.shape[0]
    if kv is None or kv.shape[0] != n_tokens or hidden_states.shape[0] != n_tokens:
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.models.deepseek_v41.common.engram import Engram

    return Engram._post_wkv(self, hidden_states, kv, token_mask, n_tokens)
