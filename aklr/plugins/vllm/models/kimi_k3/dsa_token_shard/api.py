# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_vllm_dsa_token_shard_attn's api, and its route around vLLM 0.35.0's ``MLAAttention.forward_impl``.

A DSA layer's attention under DCP (``forward_impl``'s MQA stretch, ``model_executor/layers/attention/mla_attention.py``)
absorbs the query of this rank's heads, gathers every rank's heads over the DCP group, attends over this rank's share
of each row's top-k KV rows, up-projects every head's partial by W_UV and merges the partials by LSE over the group.
The route takes a prefill step's stretch to the op, which shards it by token instead: it absorbs the query with
vLLM's own ``_prepare_mqa_query`` (without the gather), hands the prefill rows to the op, and writes the op's out, the
input of o_proj, where vLLM's merge writes it. A mixed step's leading decode rows keep vLLM's DCP path
(``_forward_dcp_decode``, then ``_v_up_proj``), as vLLM's own ShardQ keeps them, and the op gets the step's prefill
requests alone (vLLM orders a step's decode requests first): their lengths, block table rows and the rows' request ids
past the decodes, so only their KV crosses the group.

The op's collectives wait on every rank of the group, so every rank takes the same verdict: the route decides from
what every rank has alike (the step's rows and requests, the layer, whether a graph is being captured) and the
dispatcher's verdict, agreed over the DCP group's CPU group at a key's first call (``ranks.agreed``). It takes:

- a sparse (DSA) MLA layer on ROCm's sparse backend over the fp8_ds_mla cache without sinks or HiSparse (under DCP
  vLLM 0.35.0 builds it only so, 0.36.0 also over plain rows, with sinks and with HiSparse; with fp8_ds_mla it
  takes no PCP, and it has no ShardQ), DCP 8 as torch.distributed's default group in rank order, interleave 1, vLLM's fused W_UV
  merge (``W_UV_dcp``, no kv_b_proj adapter, as vLLM takes it), no output quant, every rank on one host (the
  op's peer memory is HIP IPC; agreed over the DCP group at the first call);
- eager steps of ``MIN_TOKENS`` prefill rows or more that vLLM attends as sparse MQA, whose prefill requests hold at
  most ``MAX_CONTEXT`` tokens in all (``num_prefills * prefill_max_seq_len``, host values alike on every rank: vLLM's
  sparse MLA metadata sets ``prefill_max_seq_len`` where its prefill backend is set, as on ROCm's sparse backend);
- a step that is not micro-batched (dual-batch overlap, ubatching): the group's state is a stream's, and the
  micro-batches' first calls on their streams need not meet it in the same order on every rank.

Anything else, and every call inside a graph capture, is vLLM's: with the op off the layer runs vLLM's stretch as it is.
The query is absorbed before the group's verdict, whose key is the absorbed query's layout: where the op declines a
step, vLLM's stretch absorbs it once more. ``AKLR_DISABLE=kimi_k3_vllm_dsa_token_shard_attn@1.0`` hands every call to
vLLM."""

from __future__ import annotations

import logging
import socket
from types import SimpleNamespace

import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.kimi_k3.dsa_token_shard.contract import (
    KIMI_K3_VLLM_DSA_TOKEN_SHARD_ATTN,
    MAX_CONTEXT,
)
from aklr.plugins.vllm.models.kimi_k3.dsa_token_shard.reference import RECORD_BYTES, ROPE_OFFSET, SCALE_OFFSET

__all__ = ["MIN_TOKENS", "forget", "kimi_k3_vllm_dsa_token_shard_attn"]

_LOGGER = logging.getLogger(__name__)
_CONTRACT = KIMI_K3_VLLM_DSA_TOKEN_SHARD_ATTN
_DCP = _CONTRACT.attrs["dcp_size"].default
_INTERLEAVE = _CONTRACT.attrs["cp_interleave"].default
_MLA = "vllm.model_executor.layers.attention.mla_attention"
# vLLM's ShardQ threshold (sparse_mla_shard_q_min_tokens): below it the exchanges cost about what they save
MIN_TOKENS = 1024
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
_HOSTS: dict = {}  # a DCP group's CPU group: whether its ranks share one host
_SAID: set[str] = set()


@api(KIMI_K3_VLLM_DSA_TOKEN_SHARD_ATTN)
def kimi_k3_vllm_dsa_token_shard_attn(
    q,
    kv_latent,
    kv_scale,
    kv_rope,
    topk_indices,
    req_id,
    seq_lens,
    block_table,
    w_uv,
    dcp_size=8,
    cp_interleave=1,
    storage="row_major",
    block_size=1024,
    block_stride=8192,
    sm_scale=0.07216878235340118,
    out=None,
): ...


def forget() -> None:
    """Forget the verdicts and the lines logged, as in a new process. For tests, never under a running model."""
    _VERDICTS.clear()
    _HOSTS.clear()
    _SAID.clear()


def _say(message: str, once: str) -> None:
    if once in _SAID:
        return
    _SAID.add(once)
    if not dist.is_initialized() or dist.get_rank() == 0:
        _LOGGER.warning("aklr DSA token-sharded attention %s", message)


def _declines(layer, attn_metadata, quantized, q_dcp_replicated, mqa_q_prepared) -> str | None:
    """Why the step is not the op's to take, from what every rank has alike; None if it may be."""
    impl = getattr(layer, "impl", None)
    if torch.cuda.is_current_stream_capturing():
        return "inside a graph capture"
    if attn_metadata is None or quantized or q_dcp_replicated is not None or mqa_q_prepared is not None:
        return "a profile run, an output quant, a replicated or prepared query"
    # under DCP vLLM 0.35.0 builds this impl only over fp8_ds_mla, without PCP or ShardQ (it supports no ShardQ);
    # 0.36.0 also over plain 576-wide rows, with sinks and with HiSparse, none of which the op's records state
    if type(impl).__name__ != "ROCMAiterMLASparseImpl":
        return "not ROCm's sparse MLA"
    if (
        getattr(impl, "kv_cache_dtype", None) != "fp8_ds_mla"
        or getattr(impl, "sinks", None) is not None
        or getattr(impl, "use_hisparse", False)
    ):
        return "not fp8_ds_mla records without sinks or HiSparse"
    if layer.kv_sharing_target_layer_name is not None:
        return "a layer reading another's KV cache"
    if (
        getattr(impl, "dcp_world_size", 1) != _DCP
        or not dist.is_initialized()
        or dist.get_world_size() != _DCP
    ):
        return "the DCP group is not torch.distributed's default group of 8"
    if getattr(attn_metadata, "cp_kv_cache_interleave_size", 1) != _INTERLEAVE:
        return "interleave"
    # vLLM merges with W_UV_dcp only without kv_b_proj adapters (MLAAttention.forward_impl's use_fused_v_up_proj)
    if layer.W_UV_dcp is None or hasattr(layer.kv_b_proj, "apply_mla_absorbed_kv_b_lora"):
        return "no fused W_UV merge (none, or kv_b_proj with an adapter)"
    rows = attn_metadata.num_actual_tokens - attn_metadata.num_decode_tokens
    if rows < MIN_TOKENS or layer._use_sparse_mha(attn_metadata):
        return f"{rows} prefill rows (or a dense MHA prefill)"
    if attn_metadata.num_prefills * attn_metadata.prefill_max_seq_len > MAX_CONTEXT:
        return "context past MAX_CONTEXT"
    if ranks.micro_batched():
        return "the step runs as micro-batches: their streams may meet the group's state in another order on each rank"
    return None


def _one_host(cpu_group) -> bool:
    """Whether every rank of the group is on this host, agreed over its CPU group at the first call that gets here
    (every rank's at the same point) and kept: the op maps its peers' memory over HIP IPC."""
    if cpu_group not in _HOSTS:
        hosts = [None] * dist.get_world_size(cpu_group)
        dist.all_gather_object(hosts, socket.gethostname(), group=cpu_group)
        _HOSTS[cpu_group] = len(set(hosts)) == 1
    return _HOSTS[cpu_group]


def _pool(kv_cache, block_size):
    """(kv_latent, kv_scale, kv_rope, block_stride) of an fp8_ds_mla cache: views of its 656-byte records."""
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    rows, block_stride = flat_kv_row_view(kv_cache, block_size)
    records = rows.view(torch.uint8).reshape(rows.shape[0], RECORD_BYTES)
    latent = records[:, :SCALE_OFFSET].view(torch.float8_e4m3fn)
    scale = records[:, SCALE_OFFSET:ROPE_OFFSET].view(torch.float32)
    rope = records[:, ROPE_OFFSET:].view(torch.bfloat16)
    return latent, scale, rope, block_stride


@vllm_route(
    f"{_MLA}.unified_mla_attention_with_output", f"{_MLA}.MLAAttention.forward_impl", versions=("0.36.0",)
)
def _forward_impl(
    self,
    q,
    k_c_normed,
    k_pe,
    kv_cache,
    attn_metadata,
    output,
    output_scale=None,
    output_block_scale=None,
    quant_group_size=None,
    quant_scale_ue8m0=None,
    quant_col_major=None,
    quant_tma_aligned=None,
    q_dcp_replicated=None,
    mqa_q_prepared=None,
):
    """A prefill step's DSA attention as kimi_k3_vllm_dsa_token_shard_attn's, written into ``output``; else vLLM's."""
    quantized = output_scale is not None or output_block_scale is not None or output.dtype != q.dtype
    why = _declines(self, attn_metadata, quantized, q_dcp_replicated, mqa_q_prepared)
    if why is not None:
        # one line a reason: the rows' count is no reason of its own
        _say(f"declines: {why}", once="rows" if why[0].isdigit() else why)
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.distributed.parallel_state import get_dcp_group

    dcp = get_dcp_group()
    if list(dcp.ranks) != list(range(_DCP)):
        _say("declines: the DCP group's ranks are not the default group's in order", once="ranks")
        return FallbackReason.OUT_OF_CONTRACT
    if not _one_host(dcp.cpu_group):
        _say(
            "declines: the DCP group's ranks are on more than one host (its peer memory is HIP IPC)",
            once="hosts",
        )
        return FallbackReason.OUT_OF_CONTRACT
    n = attn_metadata.num_actual_tokens
    n_dec = attn_metadata.num_decode_tokens
    decodes = attn_metadata.num_decodes
    impl = self.impl
    mqa_q = self._prepare_mqa_query(
        q[:n],
        qrep_decode=False,
        gather_query=False,
    )
    if isinstance(mqa_q, tuple):
        mqa_q = torch.cat(mqa_q, dim=-1)
    latent, scale, rope, block_stride = _pool(kv_cache, attn_metadata.block_size)
    rows = output[n_dec:n].view(n - n_dec, self.num_heads, self.v_head_dim)
    req_id = attn_metadata.req_id_per_token[n_dec:n]
    seq_lens, block_table = ranks.aligned(
        attn_metadata.seq_lens[decodes:], attn_metadata.block_table[decodes:]
    )
    call = {
        "q": mqa_q[n_dec:],
        "kv_latent": latent,
        "kv_scale": scale,
        "kv_rope": rope,
        "topk_indices": impl.topk_indices_buffer[n_dec:n],
        # past the decodes a new tensor; else a slice from the first row
        "req_id": req_id - decodes if decodes else req_id,
        "seq_lens": seq_lens,
        "block_table": block_table,
        "w_uv": self.W_UV_dcp,
        "block_size": attn_metadata.block_size,
        "block_stride": block_stride,
        "sm_scale": impl.scale,
        "dcp_size": _DCP,
        "cp_interleave": _INTERLEAVE,
        "out": rows,
        "storage": "strided_rows",
    }
    key = (q.device, n - n_dec, *ranks.layout(call["q"], call["topk_indices"], call["block_table"]))
    verdict, _ = ranks.agreed(kimi_k3_vllm_dsa_token_shard_attn, (), call, key, dcp.cpu_group, _VERDICTS)
    if verdict is not None:
        _say(f"declines {n - n_dec} rows: {verdict.value}", once=verdict.value)
        return verdict
    if n_dec:
        # the leading decode rows on vLLM's DCP path: gather, this rank's partials, LSE merge, then W_UV
        decoded = self._forward_dcp_decode(
            mqa_q[:n_dec], kv_cache, attn_metadata, SimpleNamespace(num_decodes=attn_metadata.num_decodes)
        )
        self._v_up_proj(decoded, out=output[:n_dec])
    _say(f"takes prefill steps of {MIN_TOKENS} rows and more", once="takes")
    ranks.served(
        kimi_k3_vllm_dsa_token_shard_attn, (), call, "DSA token-sharded attention", _CONTRACT.contract_id
    )
    return output
