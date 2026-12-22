# Created by OpenAI
"""SGLang 1.0.0 Triton prefill and native block-128 FP8 activation quantization.

Projection GEMMs and the output projection are outside this op on both paths; the BF16
prefill op ends at the unquantized output projection's BF16 input.
Fresh recurrent slots are initialized here to implement the contract independently
of SGLang's allocator. The host maximum gives the convolution its native launch
geometry without a timed device-to-host read.

Decode replays SGLang 1.0.0's ROCm decode kernels between the projections; the
FP8 decode op adds the AITER quantization its output projection would run.

The gated attention decode replays what Qwen3_5AttentionDecoderLayer.self_attention runs
between qkv_proj and o_proj on HIP with an FP8 KV cache on the aiter backend; the FP8 op
adds the AITER quantization of the block-FP8 o_proj, the BF16 op ends at o_proj's BF16
input. On BF16 pools (--kv-cache-dtype auto on an unquantized checkpoint) it replays the
backend's other branch: the pool's own row store and paged_attention_ragged on "auto".
"""

import functools

import torch

from aklr.core.contract.baseline import OpBaseline
from aklr.plugins.sglang.models.qwen3_5.reference import MROPE_SECTION, ROTARY_DIM

__all__ = [
    "GatedAttentionDecodeBaseline",
    "GatedAttentionDecodeBf16CacheBaseline",
    "GatedAttentionDecodeGroupFp8QuantBaseline",
    "GatedAttentionPrefillBaseline",
    "GatedAttentionPrefillGroupFp8QuantBaseline",
    "GdnDecodeBaseline",
    "GdnDecodeGroupFp8QuantBaseline",
    "GdnPrefillBaseline",
    "GdnPrefillGroupFp8QuantBaseline",
    "GdnReplayCommitBaseline",
    "GdnPrefillSigmoidGateBaseline",
    "GdnReplayVerifyTokenFp8QuantBaseline",
]

# sglang's aiter backend sizes its decode partitions for the served context
# (--context-length): 131072 here, half of Qwen3.5's 262144-token default, which launches
# fewer of them
_SERVED_CONTEXT = 131072
_PARTITION_SIZE = 256  # sglang's _AITER_PARTITION_SIZE_ROCM
# sglang 1.0.0 launches fewer for a batch whose longest KV is short (its decode partition
# buckets, SGLANG_AITER_DECODE_PARTITION_BUCKETS, on by default): (most KV tokens, partitions)
_DECODE_PARTITION_BUCKETS = ((4096, 4096 // _PARTITION_SIZE), (32768, 32768 // _PARTITION_SIZE))


def _decode_partitions(kv_tokens):
    """The partitions sglang's decode launches for a batch whose longest KV is at most
    ``kv_tokens``: the batch's KV token count bounds its longest, read off the host shape (no
    timed device-to-host read), as sglang reads the longest off its host lengths."""
    return next(
        (partitions for limit, partitions in _DECODE_PARTITION_BUCKETS if kv_tokens <= limit),
        -(-_SERVED_CONTEXT // _PARTITION_SIZE),
    )


def _partitions_of(max_kv_len):
    """The partitions sglang's decode launches from the graph whose longest request is
    ``max_kv_len`` tokens: one per _PARTITION_SIZE of them (16 for its bucket of 4096, 128 for the
    one of 32768, the context's past that)."""
    return -(-max_kv_len // _PARTITION_SIZE)


def _prefill_normalized(
    projected_qkvz,
    projected_ba,
    conv_state,
    delta_state,
    cache_indices,
    cu_seqlens,
    has_initial_state,
    conv_weight,
    conv_bias,
    a_log,
    dt_bias,
    norm_weight,
    max_seq_len,
    scale,
    eps,
):
    """SGLang's Triton prefill up to the BF16 input of its output projection: since 1.0.0 on HIP
    too, on strided views of the projections (qwen3_5_gdn_prefill_projection_views), the gate
    norm reading Z where its projection left it."""
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
    from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkv_split_gdn_prefill,
        qwen3_5_gdn_prefill_projection_views,
    )
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

    _slots, heads, value_dim, key_dim = delta_state.shape
    key_heads = (conv_state.shape[1] - heads * value_dim) // (2 * key_dim)
    rows = projected_qkvz.shape[0]
    mixed, z, b, a = qwen3_5_gdn_prefill_projection_views(
        projected_qkvz,
        projected_ba,
        key_heads,
        heads,
        key_dim,
        value_dim,
    )
    mixed = causal_conv1d_fn(
        mixed.transpose(0, 1),
        conv_weight,
        conv_bias,
        conv_states=conv_state,
        query_start_loc=cu_seqlens,
        seq_lens_cpu=[max_seq_len] * cache_indices.numel(),
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation="silu",
    ).transpose(0, 1)[:rows]
    q, k, v = fused_qkv_split_gdn_prefill(
        mixed,
        key_heads,
        key_heads,
        heads,
        key_dim,
        key_dim,
        value_dim,
    )
    g, beta = fused_gdn_gating(a_log, a, b, dt_bias)
    # Normal serving allocates fresh slots zeroed. A standalone contract call
    # must give fresh slots the same initial value even with stale pool contents.
    initial = delta_state[cache_indices]
    delta_state[cache_indices] = torch.where(
        has_initial_state[:, None, None, None],
        initial,
        0,
    )
    core, _, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=delta_state,
        initial_state_indices=cache_indices,
        cu_seqlens=cu_seqlens,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        inplace_update=True,
    )
    # Z as a [rows, heads, value_dim] view of its projection, which the norm reads in place
    normed, _, _ = _layer_norm_fwd(
        core.reshape(-1, value_dim),
        norm_weight,
        None,
        eps,
        z=z,
        is_rms_norm=True,
        activation="swish",
    )
    return normed.reshape(rows, heads, value_dim)


class GdnPrefillGroupFp8QuantBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        cu_seqlens,
        has_initial_state,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        norm_weight,
        max_seq_len=2048,
        scale=128**-0.5,
        eps=1e-6,
        normalized=None,
        values=None,
        scales=None,
    ):
        from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8

        normed = _prefill_normalized(
            projected_qkvz,
            projected_ba,
            conv_state,
            delta_state,
            cache_indices,
            cu_seqlens,
            has_initial_state,
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            norm_weight,
            max_seq_len,
            scale,
            eps,
        )
        rows, _, value_dim = normed.shape
        quantized, factors = per_token_group_quant_fp8(normed.reshape(rows, -1), value_dim)
        return {"normalized": normed, "values": quantized, "scales": factors}


class GdnPrefillBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        cu_seqlens,
        has_initial_state,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        norm_weight,
        max_seq_len=2048,
        scale=128**-0.5,
        eps=1e-6,
        normalized=None,
    ):
        """The prefill above, ending at the BF16 input of an unquantized out_proj."""
        return {
            "normalized": _prefill_normalized(
                projected_qkvz,
                projected_ba,
                conv_state,
                delta_state,
                cache_indices,
                cu_seqlens,
                has_initial_state,
                conv_weight,
                conv_bias,
                a_log,
                dt_bias,
                norm_weight,
                max_seq_len,
                scale,
                eps,
            )
        }


class GdnPrefillSigmoidGateBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        cu_seqlens,
        has_initial_state,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        norm_weight,
        max_seq_len=2048,
        scale=128**-0.5,
        eps=1e-6,
        normalized=None,
    ):
        """SGLang 1.0.0's Triton prefill of a Qwen3.8 layer (Qwen3_5GatedDeltaNet.forward on an
        extend batch) up to the BF16 input of its output projection. With three value heads a key
        head and 10240 convolution channels sglang's fused projection split and its fused
        Q/K/V split serve neither, so the projections are split and joined in torch."""
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
        from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
        from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

        _slots, heads, value_dim, key_dim = delta_state.shape
        key_heads = (conv_state.shape[1] - heads * value_dim) // (2 * key_dim)
        rows, key_width, value_width = projected_qkvz.shape[0], key_heads * key_dim, heads * value_dim
        q, k, v, z = projected_qkvz.split([key_width, key_width, value_width, value_width], dim=-1)
        b, a = (t.contiguous() for t in projected_ba.split([heads, heads], dim=-1))
        mixed = causal_conv1d_fn(
            torch.cat((q, k, v), dim=-1).transpose(0, 1),
            conv_weight,
            conv_bias,
            conv_states=conv_state,
            query_start_loc=cu_seqlens,
            seq_lens_cpu=[max_seq_len] * cache_indices.numel(),
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation="silu",
        ).transpose(0, 1)[:rows]
        q, k, v = torch.split(mixed, [key_width, key_width, value_width], dim=-1)
        g, beta = fused_gdn_gating(a_log, a, b, dt_bias)
        # Normal serving allocates fresh slots zeroed. A standalone contract call
        # must give fresh slots the same initial value even with stale pool contents.
        initial = delta_state[cache_indices]
        delta_state[cache_indices] = torch.where(has_initial_state[:, None, None, None], initial, 0)
        core, _, _ = chunk_gated_delta_rule(
            q=q.view(1, rows, key_heads, key_dim),
            k=k.view(1, rows, key_heads, key_dim),
            v=v.view(1, rows, heads, value_dim),
            g=g,
            beta=beta,
            scale=scale,
            initial_state=delta_state,
            initial_state_indices=cache_indices,
            cu_seqlens=cu_seqlens,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            inplace_update=True,
        )
        normed, _, _ = _layer_norm_fwd(
            core.reshape(-1, value_dim),
            norm_weight,
            None,
            eps,
            z=z.reshape(-1, value_dim),
            is_rms_norm=True,
            activation="sigmoid",
        )
        return {"normalized": normed.reshape(rows, heads, value_dim)}


class GdnPrefillCoreBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        cu_seqlens,
        has_initial_state,
        track_chunk_idx,
        track_state,
        conv_weight,
        a_log,
        dt_bias,
        scale=128**-0.5,
        core=None,
    ):
        """sglang 1.0.0's Qwen3.8 prefill between the input projections and the gated norm on ROCm:
        Qwen3_5GatedDeltaNet.forward's split for 3 value heads a key head (B and A made contiguous,
        Q/K/V concatenated), then GDNAttnBackend.forward_extend: the Triton convolution, the Q/K/V
        split (the fused split up to 8192 channels, views beyond, as here), the gates and FLA's
        chunked rule on the slots in place, and with prefix-cache tracking the per-chunk state h at
        each tracked chunk. Without host lengths the convolution's launch
        takes the token count as every sequence's maximum (exact for one sequence); fresh slots are
        zeroed here, as sglang's allocator hands them."""
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
        from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
        from sglang.kernels.ops.attention.triton_gdn_fused_proj import fused_qkv_split_gdn_prefill
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

        _, heads, value_dim, key_dim = delta_state.shape
        key_heads = (conv_state.shape[1] - heads * value_dim) // (2 * key_dim)
        rows, sequences = projected_qkvz.shape[0], cache_indices.numel()
        width = key_heads * key_dim
        query, key, value, _ = projected_qkvz.split(
            [width, width, heads * value_dim, heads * value_dim], dim=-1
        )
        b, a = projected_ba.split([heads, heads], dim=-1)
        b, a = b.contiguous(), a.contiguous()
        mixed = torch.cat((query, key, value), dim=-1)
        mixed = causal_conv1d_fn(
            mixed.transpose(0, 1),
            conv_weight,
            None,
            conv_states=conv_state,
            query_start_loc=cu_seqlens,
            seq_lens_cpu=[rows] * sequences,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation="silu",
        ).transpose(0, 1)[:rows]
        if mixed.shape[1] <= 8192:  # gdn_backend.MAX_FUSED_QKV_SPLIT_DIM
            q, k, v = fused_qkv_split_gdn_prefill(
                mixed, key_heads, key_heads, heads, key_dim, key_dim, value_dim
            )
        else:  # GDNAttnBackend.forward_extend's views past the fused split's width
            q, k, v = mixed.split([width, width, heads * value_dim], dim=-1)
            q = q.view(1, rows, key_heads, key_dim)
            k = k.view(1, rows, key_heads, key_dim)
            v = v.view(1, rows, heads, value_dim)
        g, beta = fused_gdn_gating(a_log, a, b, dt_bias)
        delta_state[cache_indices] = torch.where(
            has_initial_state[:, None, None, None], delta_state[cache_indices], 0
        )
        out, _, h = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=delta_state,
            initial_state_indices=cache_indices,
            cu_seqlens=cu_seqlens,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            inplace_update=True,
        )
        # HybridLinearAttnBackend._track_mamba_state_extend: h[chunk offset of the sequence + its chunk]
        h = h.reshape(-1, heads, value_dim, key_dim)
        chunks = (cu_seqlens[1:] - cu_seqlens[:-1] + 63) // 64
        source = (chunks.cumsum(0) - chunks + track_chunk_idx).clamp(0, h.shape[0] - 1)
        tracked = (track_chunk_idx >= 0) & (track_chunk_idx < chunks)
        track_state.copy_(torch.where(tracked[:, None, None, None], h[source].float(), track_state))
        return {
            "core": out.reshape(rows, heads, value_dim),
            "conv_state": conv_state,
            "delta_state": delta_state,
            "track_state": track_state,
        }


class GdnSigmoidNormTokenFp8QuantBaseline(OpBaseline):
    def baseline(
        self, *, core, gate, norm_weight, eps=1e-6, gate_storage="row_major", values=None, scales=None
    ):
        """Qwen3_5GatedDeltaNet.forward after the core at prefill: the Z rows reshaped per head (a
        copy of the packed projection's columns), RMSNormGated's sigmoid-gated norm, then out_proj's
        own per-token quantization of its BF16 input (QuarkW8A8Fp8 through apply_fp8_linear on ROCm)."""
        from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
        from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8

        rows, heads, value_dim = core.shape
        normalized, _, _ = _layer_norm_fwd(
            core.reshape(-1, value_dim),
            norm_weight,
            None,
            eps,
            z=gate.reshape(-1, value_dim),
            is_rms_norm=True,
            activation="sigmoid",
        )
        quantized, factors = per_token_group_quant_fp8(
            normalized.reshape(rows, -1), group_size=heads * value_dim
        )
        return {"values": quantized, "scales": factors}


def _decode_normalized(
    projected_qkvz,
    projected_ba,
    conv_state,
    delta_state,
    cache_indices,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    scale,
    eps,
):
    """SGLang 1.0.0's ROCm decode: unpack, indexed Conv1D update, packed recurrence
    and gated RMSNorm; padding rows (-1) keep their state and give a zero core."""
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_split_reshape_cat_contiguous,
    )
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    _slots, heads, value_dim, key_dim = delta_state.shape
    key_heads = (conv_state.shape[1] - heads * value_dim) // (2 * key_dim)
    rows = projected_qkvz.shape[0]
    mixed, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(
        projected_qkvz,
        projected_ba,
        key_heads,
        heads,
        key_dim,
        value_dim,
    )
    mixed = causal_conv1d_update(
        mixed,
        conv_state,
        conv_weight,
        None,
        "silu",
        conv_state_indices=cache_indices,
    )
    core = mixed.new_empty(rows, 1, heads, value_dim)
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed,
        a=a,
        b=b,
        A_log=a_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=delta_state,
        out=core,
        ssm_state_indices=cache_indices,
        use_qk_l2norm_in_kernel=True,
    )
    normed, _, _ = _layer_norm_fwd(
        core.reshape(-1, value_dim),
        norm_weight,
        None,
        eps,
        z=z.reshape(-1, value_dim),
        is_rms_norm=True,
        activation="swish",
    )
    return normed.reshape(rows, heads, value_dim)


class GdnDecodeGroupFp8QuantBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        scale=128**-0.5,
        eps=1e-6,
        values=None,
        scales=None,
    ):
        """The decode above, then the per-1x128 AITER quantization that SGLang's block
        FP8 output projection applies to its BF16 input (row-major scales)."""
        import aiter

        normed = _decode_normalized(
            projected_qkvz,
            projected_ba,
            conv_state,
            delta_state,
            cache_indices,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            scale,
            eps,
        )
        quantize = aiter.get_hip_quant(aiter.QuantType.per_1x128)
        quantized = quantize(normed.reshape(normed.shape[0], -1), quant_dtype=aiter.dtypes.fp8)
        return dict(zip(("values", "scales"), quantized, strict=True))


class GdnDecodeBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        scale=128**-0.5,
        eps=1e-6,
        normalized=None,
    ):
        """SGLang 1.0.0's ROCm decode up to the BF16 input of its output projection."""
        return {
            "normalized": _decode_normalized(
                projected_qkvz,
                projected_ba,
                conv_state,
                delta_state,
                cache_indices,
                conv_weight,
                a_log,
                dt_bias,
                norm_weight,
                scale,
                eps,
            )
        }


class GdnDecodeSlicedBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        scale=128**-0.5,
        eps=1e-6,
        projection_storage="row_major",
        normalized=None,
    ):
        """SGLang 1.0.0's ROCm decode up to the BF16 input of its output projection, on the
        projections as they are handed: its unpack reads rows that lie apart."""
        return {
            "normalized": _decode_normalized(
                projected_qkvz,
                projected_ba,
                conv_state,
                delta_state,
                cache_indices,
                conv_weight,
                a_log,
                dt_bias,
                norm_weight,
                scale,
                eps,
            )
        }


def _verify_core(
    projected_qkvz,
    projected_ba,
    conv_state,
    delta_state,
    cache_indices,
    inter_indices,
    inter_ssm,
    inter_conv,
    conv_weight,
    a_log,
    dt_bias,
    scale,
    draft_tokens,
):
    """SGLang 1.0.0's ROCm chain verify up to its gated norm: unpack, the indexed conv update
    writing the deduplicated window through its overlapping view, and the recurrence writing
    each draft token's state (gdn_backend.forward_extend, TritonGDNKernel.target_verify), without
    the index comparison select_verify_intermediate_state_indices launches for nothing. Returns
    the core and Z."""
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkvzba_split_reshape_cat_contiguous,
    )
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    _slots, heads, value_dim, key_dim = delta_state.shape
    key_heads = (conv_state.shape[1] - heads * value_dim) // (2 * key_dim)
    rows, sequences = projected_qkvz.shape[0], cache_indices.shape[0]
    mixed, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(
        projected_qkvz, projected_ba, key_heads, heads, key_dim, value_dim
    )
    window_rows, channels, width = inter_conv.shape
    window = inter_conv.as_strided(
        (window_rows, draft_tokens, channels, width - draft_tokens + 1), (channels * width, 1, width, 1)
    )
    mixed = causal_conv1d_update(
        mixed.view(sequences, draft_tokens, -1).transpose(1, 2),
        conv_state,
        conv_weight,
        None,
        "silu",
        conv_state_indices=cache_indices,
        intermediate_conv_window=window,
        intermediate_state_indices=inter_indices,
    )
    mixed = mixed.transpose(1, 2).reshape(rows, -1)
    q, k, v = mixed.split([key_heads * key_dim, key_heads * key_dim, heads * value_dim], dim=-1)
    # sglang's backend sizes padding requests (-1) at zero tokens; this one runs them on a zero state
    core = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q.view(1, rows, key_heads, key_dim),
        k=k.view(1, rows, key_heads, key_dim),
        v=v.view(1, rows, heads, value_dim),
        b=b,
        initial_state_source=delta_state,
        initial_state_indices=cache_indices,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=_verify_starts(sequences, draft_tokens, projected_qkvz.device),
        disable_state_update=True,
        intermediate_states_buffer=inter_ssm,
        intermediate_state_indices=inter_indices,
        cache_steps=draft_tokens,
    )
    return core.reshape(-1, value_dim), z.reshape(-1, value_dim)


@functools.cache
def _verify_starts(sequences, draft_tokens, device):
    """The backend's query_start_loc: draft_tokens rows a request."""
    import torch

    return torch.arange(0, (sequences + 1) * draft_tokens, draft_tokens, dtype=torch.int32, device=device)


def _verify_normalized(norm_weight, eps, core, z, rows, **quant):
    from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd

    normed, _, _ = _layer_norm_fwd(
        core, norm_weight, None, eps, z=z, is_rms_norm=True, activation="swish", **quant
    )
    return normed if quant else normed.reshape(rows, -1, core.shape[-1])


class GdnVerifyGroupFp8QuantBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        inter_indices,
        inter_ssm,
        inter_conv,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        scale=128**-0.5,
        eps=1e-6,
        draft_tokens=4,
        projection_storage="row_major",
        values=None,
        scales=None,
    ):
        """The verify above, gated RMSNorm (RMSNormGated), then the per-1x128 AITER quantization
        that SGLang's block FP8 output projection applies to its BF16 input."""
        import aiter

        core, z = _verify_core(
            projected_qkvz,
            projected_ba,
            conv_state,
            delta_state,
            cache_indices,
            inter_indices,
            inter_ssm,
            inter_conv,
            conv_weight,
            a_log,
            dt_bias,
            scale,
            draft_tokens,
        )
        rows = projected_qkvz.shape[0]
        normed = _verify_normalized(norm_weight, eps, core, z, rows)
        quantize = aiter.get_hip_quant(aiter.QuantType.per_1x128)
        quantized = quantize(normed.reshape(rows, -1), quant_dtype=aiter.dtypes.fp8)
        return dict(zip(("values", "scales"), quantized, strict=True))


class GdnVerifyTokenFp8QuantBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        inter_indices,
        inter_ssm,
        inter_conv,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        scale=128**-0.5,
        eps=1e-6,
        draft_tokens=4,
        projection_storage="row_major",
        values=None,
        scales=None,
    ):
        """The verify above, then the gated RMSNorm that quantizes each row to FP8 for a Quark
        per-token FP8 out_proj (Qwen3_5GatedDeltaNet.forward's quant_heads path)."""
        core, z = _verify_core(
            projected_qkvz,
            projected_ba,
            conv_state,
            delta_state,
            cache_indices,
            inter_indices,
            inter_ssm,
            inter_conv,
            conv_weight,
            a_log,
            dt_bias,
            scale,
            draft_tokens,
        )
        heads = delta_state.shape[1]
        quantized = _verify_normalized(norm_weight, eps, core, z, projected_qkvz.shape[0], quant_heads=heads)
        return dict(zip(("values", "scales"), quantized, strict=True))


class GdnVerifyBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        inter_indices,
        inter_ssm,
        inter_conv,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        scale=128**-0.5,
        eps=1e-6,
        draft_tokens=4,
        projection_storage="row_major",
        normalized=None,
    ):
        """The verify above up to the BF16 input of its output projection."""
        core, z = _verify_core(
            projected_qkvz,
            projected_ba,
            conv_state,
            delta_state,
            cache_indices,
            inter_indices,
            inter_ssm,
            inter_conv,
            conv_weight,
            a_log,
            dt_bias,
            scale,
            draft_tokens,
        )
        return {"normalized": _verify_normalized(norm_weight, eps, core, z, projected_qkvz.shape[0])}


class GdnReplayVerifyTokenFp8QuantBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkvz,
        projected_ba,
        conv_state,
        delta_state,
        cache_indices,
        replay_indices,
        inter_indices,
        inter_conv,
        ring_d,
        ring_d_lo,
        ring_k,
        ring_k_lo,
        ring_g,
        write_pos,
        cache_base,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        scale=128**-0.5,
        eps=1e-6,
        draft_tokens=4,
        projection_storage="row_major",
        values=None,
        scales=None,
    ):
        """SGLang 1.0.0's verify of a Qwen3.8 (qwen4_exp) GDN layer under
        --enable-linear-replayssm-spec with a BF16 checkpoint, from the projections to out_proj's
        FP8 input: Qwen3_5GatedDeltaNet.fix_query_key_value_ordering (a head ratio aiter's fused
        split does not take: B and A made contiguous, Q/K/V concatenated), the indexed conv
        update writing the deduplicated window, the ReplaySSM circular verify kernel
        (gdn_backend._replayssm_target_verify, its verify launch), Z's reshape copy, the
        sigmoid-gated RMSNorm (RMSNormGated) and the per-token FP8 quantization Quark's FP8
        out_proj applies to its BF16 input; without the index comparison
        select_verify_intermediate_state_indices launches for nothing. No row is a flush row:
        sglang's commit folds those before the next verify."""
        from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import gdn_replayssm_spec_decode
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
        from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

        _slots, heads, value_dim, key_dim = delta_state.shape
        channels = conv_state.shape[1]
        key_heads = (channels - heads * value_dim) // (2 * key_dim)
        rows, sequences = projected_qkvz.shape[0], cache_indices.shape[0]
        key_width, value_width = key_heads * key_dim, heads * value_dim
        query, key, value, z = projected_qkvz.split([key_width, key_width, value_width, value_width], dim=-1)
        b, a = projected_ba.split([heads, heads], dim=-1)
        b, a = b.contiguous(), a.contiguous()
        mixed = torch.cat((query, key, value), dim=-1)
        window_rows, _, width = inter_conv.shape
        window = inter_conv.as_strided(
            (window_rows, draft_tokens, channels, width - draft_tokens + 1), (channels * width, 1, width, 1)
        )
        mixed = causal_conv1d_update(
            mixed.view(sequences, draft_tokens, -1).transpose(1, 2),
            conv_state,
            conv_weight,
            None,
            "silu",
            conv_state_indices=cache_indices,
            intermediate_conv_window=window,
            intermediate_state_indices=inter_indices,
        )
        mixed = mixed.transpose(1, 2).reshape(rows, -1)
        q, k, v = torch.split(mixed, [key_width, key_width, value_width], dim=-1)
        core = q.new_empty(rows, heads, value_dim)
        gdn_replayssm_spec_decode(
            q=q.reshape(rows, key_heads, key_dim),
            k=k.reshape(rows, key_heads, key_dim),
            v=v.reshape(rows, heads, value_dim),
            a=a,
            b=b,
            A_log=a_log,
            dt_bias=dt_bias,
            checkpoint_state=delta_state,
            d_cache=ring_d,
            k_cache=ring_k,
            g_cache=ring_g,
            rawv_cache=ring_d_lo,
            rawk_cache=ring_k_lo,
            beta_cache=None,
            out=core,
            query_start_loc=_verify_starts(sequences, draft_tokens, projected_qkvz.device),
            ssm_state_indices=cache_indices,
            replay_indices=replay_indices,
            write_pos=write_pos,
            cache_base=cache_base,
            is_flush=_no_flush(write_pos.shape[0], write_pos.device),
            max_cache_len=ring_g.shape[-1],
            max_spec_len=draft_tokens,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
            null_block_id=-1,
            launch_mode="verify",
        )
        normed, _, _ = _layer_norm_fwd(
            core.reshape(-1, value_dim),
            norm_weight,
            None,
            eps,
            z=z.reshape(-1, value_dim),
            is_rms_norm=True,
            activation="sigmoid",
        )
        quantized = per_token_group_quant_fp8(normed.reshape(rows, -1), group_size=value_width)
        return dict(zip(("values", "scales"), quantized, strict=True))


class GdnReplayCommitBaseline(OpBaseline):
    def baseline(
        self,
        *,
        checkpoint,
        ring_d,
        ring_d_lo,
        ring_k,
        ring_k_lo,
        ring_g,
        state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        accept_lens,
        track_indices,
        track_steps,
        folded=None,
    ):
        """sglang 1.0.0's compact commit kernel (gdn_replayssm_compact_commit_kernel, all layers in one launch,
        as commit_gdn_replayssm_circular launches it for cursors that are their own arrays: its cursor strides
        at their defaults of 1), without the cursor reset that follows it. sglang counts no folded records:
        ``folded`` is left unwritten."""
        import triton
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
            gdn_replayssm_compact_commit_kernel,
        )

        layers, _, heads, value_dim, key_dim = checkpoint.shape
        block_v = min(triton.next_power_of_2(value_dim), 64)
        gdn_replayssm_compact_commit_kernel[
            (triton.cdiv(value_dim, block_v), state_indices.shape[0], heads * layers)
        ](
            checkpoint,
            ring_d,
            ring_k,
            ring_g,
            ring_d_lo,
            ring_k_lo,
            state_indices,
            replay_indices,
            write_pos,
            cache_base,
            is_flush,
            accept_lens,
            track_indices,
            track_steps,
            checkpoint.stride(1),
            ring_d.stride(1),
            ring_k.stride(1),
            ring_g.stride(1),
            ring_d_lo.stride(1),
            ring_k_lo.stride(1),
            checkpoint.stride(0),
            ring_d.stride(0),
            ring_k.stride(0),
            ring_g.stride(0),
            ring_d_lo.stride(0),
            ring_k_lo.stride(0),
            state_indices.stride(0),
            replay_indices.stride(0),
            accept_lens.stride(0),
            track_indices.stride(0),
            track_steps.stride(0),
            H=ring_k.shape[2],
            HV=heads,
            K=key_dim,
            V=value_dim,
            BV=block_v,
            MAX_CACHE_LEN=ring_g.shape[-1],
            NULL_BLOCK_ID=-1,
            HAS_TRACK=True,
            HAS_RESIDUAL=True,
            num_warps=4,
            num_stages=2,
        )
        return {"folded": torch.empty(state_indices.shape, dtype=torch.int32, device=checkpoint.device)}


@functools.cache
def _no_flush(rows, device):
    """The cursors' flush flags as sglang holds them at a verify: none set."""
    return torch.zeros(rows, dtype=torch.int8, device=device)


@functools.cache
def _unit_scale(device):
    """The aiter backend's KV scale tensor, 1.0, which an FP8 checkpoint's own unit
    KV scales equal."""
    return torch.ones(1, dtype=torch.float32, device=device)


@functools.cache
def _last_page_lengths(rows, device):
    """The aiter backend's kv_last_page_len: one-token pages."""
    return torch.ones(rows, dtype=torch.int32, device=device)


def _prepare(
    projected_qkv,
    q_norm_weight,
    k_norm_weight,
    positions,
    cos_sin_cache,
    cache_locations,
    key_cache,
    value_cache,
    eps,
):
    """forward_prepare_fused_gate's fused Gemma QK norm and gate split, the rotary module's
    Triton mRoPE, and the aiter backend's KV write: the query, key, value and gate rows the
    attention reads. The write is the backend's for the pools' dtype: its fused FP8 cast and
    write at unit KV scales, else (BF16 pools) the pool's own store (_store_rows)."""
    from sglang.kernels.ops.attention.rotary_triton import triton_mrope_fused
    from sglang.kernels.ops.kvcache.cache_ops import launch_reshape_and_cache_flash
    from sglang.srt.models.utils import fused_qk_gemma_rmsnorm_with_gate

    rows, device = projected_qkv.shape[0], projected_qkv.device
    _, kv_heads, head_dim = key_cache.shape
    heads = (projected_qkv.shape[1] - 2 * kv_heads * head_dim) // (2 * head_dim)
    width, kv_width = heads * head_dim, kv_heads * head_dim
    query_gate, key, value = projected_qkv.split([2 * width, kv_width, kv_width], dim=-1)
    query, key, gate = fused_qk_gemma_rmsnorm_with_gate(
        query_gate, key, q_norm_weight, k_norm_weight, eps, head_dim, heads
    )
    query, key, gate = (t.view(rows, -1) for t in (query, key, gate))
    triton_mrope_fused(
        query,
        key,
        cos_sin_cache,
        positions,
        list(MROPE_SECTION),
        head_dim,
        ROTARY_DIM,
        True,
        False,
        True,
        None,
    )
    if key_cache.dtype != torch.float8_e4m3fn:
        _store_rows(key, value, cache_locations, key_cache, value_cache)
        return query, key, value, gate
    unit = _unit_scale(device)
    key_pages = key_cache.view(-1, 1, kv_heads, head_dim)
    value_pages = value_cache.view(-1, 1, kv_heads, head_dim)
    launch_reshape_and_cache_flash(
        key.view(-1, kv_heads, head_dim),
        value.view(-1, kv_heads, head_dim),
        key_pages,
        value_pages,
        cache_locations,
        k_scale=unit,
        v_scale=unit,
    )
    return query, key, value, gate


def _store_rows(key, value, cache_locations, key_cache, value_cache):
    """The aiter backend's KV write where the pools are not FP8: it hands K and V, as
    RadixAttention shapes them, to the layer's pool with no KV scales, and MHATokenToKVPool's
    set_kv_buffer, which neither scales nor casts rows of the pools' own dtype, stores them by
    _set_kv_buffer_impl with the pool's row width, dtype and row count. On HIP that is sglang's
    JIT store_cache, which leaves slot 0 unwritten: sglang's padding slot, which a CUDA graph's
    padding rows all name, and where the BF16-pool op's rows write nothing either. The pool's
    second stream, which only the indexed write of a platform without store_cache takes in a
    graph capture, is left out."""
    from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_impl

    slots, kv_heads, head_dim = key_cache.shape
    _set_kv_buffer_impl(
        key.view(-1, kv_heads, head_dim),
        value.view(-1, kv_heads, head_dim),
        key_cache,
        value_cache,
        cache_locations,
        row_dim=kv_heads * head_dim,
        store_dtype=key_cache.dtype,
        device_module=torch.cuda,
        size_limit=slots,
        alt_stream=None,
        v_row_dim=kv_heads * head_dim,
    )


def _gated_attention(
    projected_qkv,
    q_norm_weight,
    k_norm_weight,
    positions,
    cos_sin_cache,
    cache_locations,
    key_cache,
    value_cache,
    kv_indptr,
    kv_indices,
    eps,
    scale,
    partitions=None,
):
    """_prepare, the aiter backend's forward_decode (paged_attention_ragged over one-token
    pages at unit KV scales, told "fp8_e4m3" for FP8 pools and "auto" for any other, as
    _get_aiter_paged_ragged_kv_cache_dtype) and fused_sigmoid_mul: the BF16 rows sglang hands
    o_proj. ``partitions`` is the launch's partition count where the caller has it from sglang's
    host metadata; without it, the count sglang takes for a batch of kv_indices' length."""
    import aiter
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

    query, _, _, gate = _prepare(
        projected_qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        cache_locations,
        key_cache,
        value_cache,
        eps,
    )
    rows, device = projected_qkv.shape[0], projected_qkv.device
    _, kv_heads, head_dim = key_cache.shape
    heads = query.shape[1] // head_dim
    width = heads * head_dim
    key_pages = key_cache.view(-1, 1, kv_heads, head_dim)
    value_pages = value_cache.view(-1, 1, kv_heads, head_dim)
    unit = _unit_scale(device)
    if partitions is None:
        partitions = _decode_partitions(kv_indices.shape[0])
    # the backend's float32 workspace: partial outputs, then exp sums and max logits
    workspace = torch.empty(rows * heads * partitions * (head_dim + 2) * 4, dtype=torch.uint8, device=device)
    attended = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    aiter.paged_attention_ragged(
        attended.view(-1, heads, head_dim),
        workspace,
        query.view(-1, heads, head_dim),
        key_pages,
        value_pages,
        scale,
        kv_indptr,
        kv_indices,
        _last_page_lengths(rows, device),
        1,
        partitions,
        None,
        "fp8_e4m3" if key_cache.dtype == torch.float8_e4m3fn else "auto",
        "NHD",
        0.0,
        unit,
        unit,
        None,
        _PARTITION_SIZE,
    )
    fused_sigmoid_mul(attended, gate, inplace=True)
    return attended


class GatedAttentionDecodeGroupFp8QuantBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        cache_locations,
        key_cache,
        value_cache,
        kv_indptr,
        kv_indices,
        eps=1e-6,
        scale=256**-0.5,
        values=None,
        scales=None,
    ):
        """The gated attention above, then the per-1x128 AITER quantization the block-FP8
        o_proj applies to its BF16 input (row-major scales)."""
        import aiter

        attended = _gated_attention(
            projected_qkv,
            q_norm_weight,
            k_norm_weight,
            positions,
            cos_sin_cache,
            cache_locations,
            key_cache,
            value_cache,
            kv_indptr,
            kv_indices,
            eps,
            scale,
        )
        quantize = aiter.get_hip_quant(aiter.QuantType.per_1x128)
        quantized, factors = quantize(attended, quant_dtype=aiter.dtypes.fp8)
        return {"values": quantized.view(attended.shape[0], -1, key_cache.shape[-1]), "scales": factors}


class GatedAttentionDecodeBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        cache_locations,
        key_cache,
        value_cache,
        kv_indptr,
        kv_indices,
        eps=1e-6,
        scale=256**-0.5,
        gated=None,
    ):
        """The gated attention above: sglang's BF16 input to an o_proj that takes BF16."""
        return {
            "gated": _gated_attention(
                projected_qkv,
                q_norm_weight,
                k_norm_weight,
                positions,
                cos_sin_cache,
                cache_locations,
                key_cache,
                value_cache,
                kv_indptr,
                kv_indices,
                eps,
                scale,
            )
        }


class GatedAttentionDecodeBf16CacheBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        cache_locations,
        key_cache,
        value_cache,
        kv_indptr,
        kv_indices,
        eps=1e-6,
        scale=256**-0.5,
        max_kv_len=4096,
        gated=None,
    ):
        """The gated attention above on BF16 pools, launched as sglang launches the decode graph
        whose longest request is max_kv_len tokens (_partitions_of): a decode graph's kv_indices is
        its whole buffer, whatever the requests hold, and sglang picks the graph, with it the
        partitions, by the requests' host lengths. Its store skips a padding row's slot 0."""
        return {
            "gated": _gated_attention(
                projected_qkv,
                q_norm_weight,
                k_norm_weight,
                positions,
                cos_sin_cache,
                cache_locations,
                key_cache,
                value_cache,
                kv_indptr,
                kv_indices,
                eps,
                scale,
                partitions=_partitions_of(max_kv_len),
            )
        }


def _gated_attention_prefill(
    projected_qkv,
    q_norm_weight,
    k_norm_weight,
    positions,
    cos_sin_cache,
    cache_locations,
    key_cache,
    value_cache,
    cu_seqlens,
    eps,
    scale,
    max_seq_len,
):
    """_prepare, the aiter backend's forward_extend without a prefix (gfx950, head width 256,
    FP8 pool: flash_attn_varlen_fp8_pertensor_func on Q quantized at the backend's unit Q scale,
    and K and V read back from the pool as its write left them, at unit scales) and
    fused_sigmoid_mul: the BF16 rows sglang hands o_proj."""
    from aiter import flash_attn_varlen_fp8_pertensor_func
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
    from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

    query, key, value, gate = _prepare(
        projected_qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        cache_locations,
        key_cache,
        value_cache,
        eps,
    )
    rows, device = projected_qkv.shape[0], projected_qkv.device
    _, kv_heads, head_dim = key_cache.shape
    unit = _unit_scale(device)
    query, _ = scaled_fp8_quant(query.reshape(rows, -1).contiguous(), unit)
    # uint8 views: index_select is not implemented for FP8
    key, value = (
        cache.view(torch.uint8).index_select(0, cache_locations).view(cache.dtype)
        for cache in (key_cache, value_cache)
    )
    attended = flash_attn_varlen_fp8_pertensor_func(
        query.view(rows, -1, head_dim),
        key.view(rows, kv_heads, head_dim),
        value.view(rows, kv_heads, head_dim),
        unit,
        unit,
        unit,
        cu_seqlens,
        cu_seqlens,
        max_seq_len,
        max_seq_len,
        softmax_scale=scale,
        causal=True,
    )
    attended = attended.to(torch.bfloat16).view(rows, -1)
    fused_sigmoid_mul(attended, gate, inplace=True)
    return attended


class GatedAttentionPrefillGroupFp8QuantBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        cache_locations,
        key_cache,
        value_cache,
        cu_seqlens,
        eps=1e-6,
        scale=256**-0.5,
        max_seq_len=1024,
        values=None,
        scales=None,
    ):
        """The gated prefill above, then the per-1x128 AITER quantization of the block-FP8
        o_proj (row-major scales)."""
        import aiter

        attended = _gated_attention_prefill(
            projected_qkv,
            q_norm_weight,
            k_norm_weight,
            positions,
            cos_sin_cache,
            cache_locations,
            key_cache,
            value_cache,
            cu_seqlens,
            eps,
            scale,
            max_seq_len,
        )
        quantize = aiter.get_hip_quant(aiter.QuantType.per_1x128)
        quantized, factors = quantize(attended, quant_dtype=aiter.dtypes.fp8)
        return {"values": quantized.view(attended.shape[0], -1, key_cache.shape[-1]), "scales": factors}


class GatedAttentionPrefillBaseline(OpBaseline):
    def baseline(
        self,
        *,
        projected_qkv,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        cache_locations,
        key_cache,
        value_cache,
        cu_seqlens,
        eps=1e-6,
        scale=256**-0.5,
        max_seq_len=1024,
        gated=None,
    ):
        """The gated prefill above: sglang's BF16 input to an o_proj that takes BF16."""
        return {
            "gated": _gated_attention_prefill(
                projected_qkv,
                q_norm_weight,
                k_norm_weight,
                positions,
                cos_sin_cache,
                cache_locations,
                key_cache,
                value_cache,
                cu_seqlens,
                eps,
                scale,
                max_seq_len,
            )
        }
