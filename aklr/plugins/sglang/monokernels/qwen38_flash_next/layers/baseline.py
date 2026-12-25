# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import functools
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.plugins.sglang.monokernels.qwen38_flash_next.layers.reference import (
    BLOCK_TOKENS,
    EPS,
    KEPT_WIDTH,
    MROPE_SECTION,
    ROUTED,
    SCALING,
    STREAMS,
    TOP_BLOCKS,
)

CALLS = 8  # in the graph timed, each with tensors of its own: a call reads about 200 MB, the GPU caches 256


class _LayerBaseline(Baseline):
    """What sglang 1.0.0's Qwen4ExpLinearDecoderLayer or Qwen4ExpAttentionDecoderLayer runs in a server on one
    MI355X (Quark's fp8 linears and MXFP4 experts, no alt stream): the attention's hyper-connection mixes the
    streams and writes the attention's output back, the MoE's does the same around Qwen2MoeSparseMoeBlock.
    The hyper-connections are sglang's own GatedResiduals, made of the call's weights; the rest are the
    functions its modules call, in their order: sglang builds the modules from a server's settings.
    SGLANG_USE_AITER is to be set, as sglang's ROCm image sets it.
    """

    def _attention(self, c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The output of the attention on its mixed input, then the outputs of the layer after layer_out."""
        raise NotImplementedError

    def run(self, **c: Any) -> Any:
        return self._ready(c)()

    def _ready(self, c: dict[str, Any]) -> Callable[[], Any]:
        """The layer on the inputs c, to be called: what sglang makes once for a layer is made here."""
        attn, mlp = _hyper_connection(c, "attn"), _hyper_connection(c, "mlp")

        def layer() -> Any:
            x, streams = attn.mix(c["hidden_states"])
            output, *others = self._attention(c, x)
            x, streams = mlp.mix(attn.combine(output, streams))
            layer_out = mlp.combine(_moe(c, x), streams)
            return (layer_out, *others) if others else layer_out

        return layer

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, of CALLS calls, each on a copy of the inputs: what the others read before one's turn
        comes again is several times the GPU's cache, as in a model of 48 layers.
        """
        copies = [copy.deepcopy(inputs) for _ in range(CALLS)]
        calls = [self._ready(each) if fn == self.run else functools.partial(fn, **each) for each in copies]
        timed = super().profile(lambda **_: [call() for call in calls], inputs)
        return Performance(ms=timed.ms / CALLS, metrics=timed.metrics)


class Qwen38GdnLayerBaseline(_LayerBaseline):
    """With Qwen3_5GatedDeltaNet.forward in a target verify: Quark's two input projections, each quantizing
    the rows itself (sglang 1.0.0 packs them into one for Qwen3.5 alone), the split,
    GDNAttnBackend.forward_extend's convolution and TritonGDNKernel.target_verify, which are its defaults,
    the gated norm and the output projection.
    """

    def _attention(self, c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
        from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )
        from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
            fused_qkvzba_split_reshape_cat_contiguous,
        )
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

        channels, history = c["conv_state"].shape[1:]
        v_heads, value_dim, key_dim = c["ssm_state"].shape[1:]
        k_heads = (channels - v_heads * value_dim) // (2 * key_dim)
        rows, requests = len(x), len(c["cache_indices"])
        tokens = rows // requests
        mixed, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(
            _fp8_linear(x, c["qkvz_weight"], c["qkvz_scale"]),
            _fp8_linear(x, c["ba_weight"], c["ba_scale"]),
            k_heads,
            v_heads,
            key_dim,
            value_dim,
        )
        lines, _, width = c["conv_window"].shape
        mixed = causal_conv1d_update(
            mixed.view(requests, tokens, -1).transpose(1, 2),
            c["conv_state"],
            c["conv_weight"],
            None,
            "silu",
            conv_state_indices=c["cache_indices"],
            intermediate_conv_window=c["conv_window"].as_strided(
                (lines, tokens, channels, history), (channels * width, 1, width, 1)
            ),
            intermediate_state_indices=c["window_indices"],
        )
        q, k, v = (
            mixed.transpose(1, 2)
            .view(1, rows, -1)
            .split([k_heads * key_dim, k_heads * key_dim, v_heads * value_dim], dim=-1)
        )
        core = fused_sigmoid_gating_delta_rule_update(
            A_log=c["a_log"],
            dt_bias=c["dt_bias"],
            q=q.view(1, rows, k_heads, key_dim),
            k=k.view(1, rows, k_heads, key_dim),
            v=v.view(1, rows, v_heads, value_dim),
            a=a,
            b=b,
            initial_state_source=c["ssm_state"],
            initial_state_indices=c["cache_indices"],
            cu_seqlens=_request_starts(rows, tokens, x.device),
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            disable_state_update=True,
            intermediate_states_buffer=c["ssm_window"],
            intermediate_state_indices=c["window_indices"],
            cache_steps=tokens,
        )
        core = _layer_norm_fwd(
            core.reshape(-1, value_dim),
            c["head_norm_weight"],
            None,
            EPS,
            z=z.reshape(-1, value_dim),
            is_rms_norm=True,
            activation="sigmoid",
        )[0]
        return (_fp8_linear(core.reshape(rows, -1), c["o_weight"], c["o_scale"]),)


class Qwen38QsaLayerBaseline(_LayerBaseline):
    """With Qwen4ExpAttentionDecoderLayer.self_attention in a draft decode step, which attends the tokens it
    is given: forward_prepare_fused_gate, the rotary embedding, the write of keys and values and
    QwenSparseAttnBackend._forward_paged_attention, which copies the tokens' keys and values out of the pool
    and attends the copy in Triton; the gate and the output projection.

    The copy takes a row's valid tokens to be its first, as sglang selects them. In a step that finds tokens
    after empty places (sglang 1.0.0's lookup leaves such) it loses the last of them.
    """

    def __init__(self) -> None:
        super().__init__()
        # what the backend makes once and keeps: its copies of keys and values, and a graph's buffers by its
        # rows
        self._packed: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
        self._counts: dict[int, dict[str, torch.Tensor]] = {}

    def _attention(self, c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        query, gate = _prepared(c, x)
        return (self._attended(c, query, gate, c["token_indices"]),)

    def _attended(
        self, c: dict[str, Any], query: torch.Tensor, gate: torch.Tensor, selection: torch.Tensor
    ) -> torch.Tensor:
        """The attention's output over the blocks selected, [rows, 512], or over the tokens given."""
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

        rows, head = len(query), c["key_cache"].shape[2]
        if rows not in self._counts:
            self._counts[rows] = {
                "fa2_valid_counts": torch.zeros(rows, dtype=torch.int32),
                "fa2_cu_seqlens_k": torch.zeros(rows + 1, dtype=torch.int32),
                "fa2_cu_seqlens_q": torch.arange(rows + 1, dtype=torch.int32),
            }
        lengths = c["sequence_lengths"]
        cache = SimpleNamespace(key=lambda: c["key_cache"], value=lambda: c["value_cache"])
        # with what the method reads, not of a server's settings
        backend = object.__new__(QwenSparseAttnBackend)
        backend.token_to_kv_pool = SimpleNamespace(layer_router=SimpleNamespace(read=lambda layer_id: cache))
        backend.req_to_token_pool = SimpleNamespace(req_to_token=c["req_to_token"])
        backend.qsa_profile = SimpleNamespace(block_topk=TOP_BLOCKS, budget=TOP_BLOCKS * BLOCK_TOKENS)
        backend.compress_ratio = BLOCK_TOKENS
        backend._fa2_scratch = self._packed
        backend._cuda_graph_max_tokens = rows
        backend.forward_metadata = SimpleNamespace(
            sequence_lengths=lengths,
            row_req_pool_indices=c["row_requests"],
            indexer_metadata=SimpleNamespace(
                decode_logical_positions=c.get("places"), get_seqlens_int32=lambda: lengths
            ),
            is_cuda_graph=True,
            **self._counts[rows],
        )
        layer = SimpleNamespace(layer_id=0, scaling=SCALING)
        attention = backend._forward_paged_attention(query.view(rows, -1, head), layer, None, selection)
        return _fp8_linear(fused_sigmoid_mul(attention, gate, inplace=True), c["o_weight"], c["o_scale"])


class Qwen38QsaIndexLayerBaseline(Qwen38QsaLayerBaseline):
    """With Qwen4ExpAttentionDecoderLayer.self_attention in a verify graph, which selects its blocks: as
    Qwen38QsaLayerBaseline's, and QSAIndexer's projection, its two kernels that write the ring and the index,
    and select_decode_tokens, which leaves the blocks' tokens to the attention.
    """

    def _ready(self, c: dict[str, Any]) -> Callable[[], Any]:
        # a row's place in its context, which sglang keeps for the step beside the lengths
        return super()._ready(c | {"places": c["sequence_lengths"] - 1})

    def _attention(self, c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        query, gate = _prepared(c, x)
        blocks = _selected(c, x)
        return self._attended(c, query, gate, blocks), blocks


@functools.cache
def _request_starts(rows: int, tokens: int, device: torch.device) -> torch.Tensor:
    """Where each request's rows start, then rows: made once a step by sglang, once here."""
    return torch.arange(0, rows + 1, tokens, dtype=torch.int32, device=device)


@functools.cache
def _axis_map(device: torch.device) -> torch.Tensor:
    """QSAIndexer._rope_axis_map, which it keeps."""
    axes = torch.zeros(sum(MROPE_SECTION), dtype=torch.int32, device=device)
    for which in (1, 2):
        axes[which : 3 * MROPE_SECTION[which] : 3] = which
    return axes


def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """QuarkW8A8Fp8.apply_weights of a per-channel weight with an input scale a token."""
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    return apply_fp8_linear(x, weight.t(), scale, use_per_token_if_dynamic=True)


def _hyper_connection(c: dict[str, Any], block: str) -> Any:
    """The block's GatedResidual, block "attn" or "mlp"."""
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig

    low_rank, width = c[f"{block}_down_weight"].shape
    config = HyperConnectionConfig(
        hc_count=STREAMS,
        hidden_size=width // STREAMS,
        params_dtype=torch.bfloat16,
        hc_lowrank=low_rank,
        rms_norm_eps=EPS,
        hc_per_branch_norm=True,
    )
    with torch.device("meta"):
        module = GatedResidual(config)
    for name, of in (
        ("norm", module.hc_norm),
        ("down", module.input_mix_weight_down),
        ("up", module.input_mix_weight_up),
        ("inject", module.block_inject_weight),
    ):
        of.weight = torch.nn.Parameter(c[f"{block}_{name}_weight"], requires_grad=False)
    return module


def _prepared(c: dict[str, Any], x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The queries [rows, heads * head_dim] and the gate, the keys and values written to the pool:
    Qwen3_5AttentionDecoderLayer.forward_prepare_fused_gate, then MHATokenToKVPool.set_kv_buffer.
    """
    from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.models.utils import fused_qk_gemma_rmsnorm_with_gate

    rows, (_, kv_heads, head) = len(x), c["key_cache"].shape
    of_kv = kv_heads * head
    projected = _fp8_linear(x, c["qkv_weight"], c["qkv_scale"])
    query_gate, key, value = projected.split((projected.shape[1] - 2 * of_kv, of_kv, of_kv), dim=1)
    heads = query_gate.shape[1] // (2 * head)
    query, key, gate = fused_qk_gemma_rmsnorm_with_gate(
        query_gate, key, c["q_norm_weight"], c["k_norm_weight"], EPS, head, heads
    )
    query, key = query.view(rows, -1), key.view(rows, -1)
    table, rotary = c["cos_sin_cache"], c["cos_sin_cache"].shape[1]
    if "token_indices" in c:  # the draft model's positions are one axis, which sglang rotates by in torch
        embedding = SimpleNamespace(
            cos_sin_cache=table, mrope_section=None, head_size=head, rotary_dim=rotary, is_neox_style=True
        )
        query, key = MRotaryEmbedding.forward_native(embedding, c["positions"][0], query, key)
    else:
        triton_mrope_fused(
            query, key, table, c["positions"], MROPE_SECTION, head, rotary, True, False, True, None
        )
    key_cache, value_cache = c["key_cache"], c["value_cache"]
    if key_cache.dtype != key.dtype:
        key, value = key.to(key_cache.dtype), value.to(key_cache.dtype)
    store_cache(key, value, key_cache.view(-1, of_kv), value_cache.view(-1, of_kv), c["out_cache_loc"])
    return query, gate.view(rows, -1)


def _selected(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """The blocks each row attends, the ring and the index written: QSAIndexer.project_qk,
    _fused_compress_store and select_decode_tokens.
    """
    from sglang.kernels.ops.attention.qsa_indexer import (
        qsa_index_k_compress_store,
        qsa_index_q_norm_rope_store,
    )
    from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

    width, rotary = c["index_keys"].shape[3], c["cos_sin_cache"].shape[1]
    ring, axis_map = c["index_ring"].view(-1, width), _axis_map(x.device)
    projected = _fp8_linear(x, c["index_qk_weight"], c["index_qk_scale"])
    heads = projected.shape[1] // width - 1
    query = qsa_index_q_norm_rope_store(
        projected,
        c["positions"],
        c["cos_sin_cache"],
        axis_map,
        c["index_q_norm_weight"],
        c["index_ring_slots"],
        ring,
        c["index_ring_positions"],
        heads,
        rotary,
        EPS,
        is_neox_style=True,
        q_heads_padded=-(-heads // 8) * 8,  # as the indexer asks for the kernel that scores
    )
    qsa_index_k_compress_store(
        ring,
        c["index_group_slots"],
        c["index_ring_positions"],
        c["cos_sin_cache"],
        axis_map,
        c["index_k_norm_weight"],
        c["index_write_slots"],
        c["index_keys"].view(-1, width),
        BLOCK_TOKENS,
        rotary,
        EPS,
        is_neox_style=True,
    )
    return QSAIndexer.select_decode_tokens(
        SimpleNamespace(block_topk=TOP_BLOCKS),  # all it reads of the indexer when it does not expand
        query[:, :heads],
        c["index_keys"],
        c["page_table"],
        c["block_counts"],
        max_model_len=c["page_table"].shape[1] * c["index_keys"].shape[1],
        query_positions=None,
        sequence_lengths=None,
        defer_expansion=True,
    )


def _moe(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """Qwen2MoeSparseMoeBlock.forward on one GPU: the gate's bf16 GEMM on aiter, TopK's fused_topk, the shared
    expert's slot appended with its gate, and aiter's fused MoE as QuarkW4A4MXFp4MoE.apply_weights and
    AiterRunnerCore.run call it.
    """
    from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch

    apply_aiter_small_moe_sort_patch()  # as AiterRunnerCore's constructor; replaces aiter's fused_moe
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode
    from aiter.tuned_gemm import tgemm
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_append_shared_experts_with_weights
    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.topk import fused_topk

    logits = tgemm.mm(x, c["gate_weight"], None, otype=x.dtype)
    weights, ids = fused_topk(x, logits, ROUTED, renormalize=True)
    ids, weights = fused_append_shared_experts_with_weights(
        ids,
        weights,
        None,
        1,
        N=logits.shape[1],
        fuse_gate=True,
        hidden_states=x,
        gate_weight=c["shared_expert_gate_weight"],
        scale=1.0,
    )
    w1, w2 = (c[name].view(torch.float4_e2m1fn_x2) for name in ("w13_weight", "w2_weight"))
    w1.is_shuffled = w2.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark
    return fused_moe(
        hidden_states=x,
        w1=w1,
        w2=w2,
        topk_weight=weights,
        topk_ids=ids,
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
        w1_scale=c["w13_scale"],
        w2_scale=c["w2_scale"],
        intermediate_pad=c["w13_weight"].shape[1] // 2 - KEPT_WIDTH,
        gate_mode=GateMode.SEPARATED.value,
        moe_sorting_dispatch_policy=envs.SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY.get(),
    )
