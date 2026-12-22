# Created by OpenAI
from functools import cache

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import MILES_BY_RELEASE, sglang_route
from aklr.plugins.sglang.models.qwen3_5.contract import (
    GATED_ATTENTION_DECODE,
    GATED_ATTENTION_DECODE_BF16_CACHE,
    GATED_ATTENTION_DECODE_GROUP_FP8_QUANT,
    GATED_ATTENTION_PREFILL,
    GATED_ATTENTION_PREFILL_GROUP_FP8_QUANT,
    GDN_DECODE,
    GDN_DECODE_GROUP_FP8_QUANT,
    GDN_DECODE_SLICED,
    GDN_PREFILL,
    GDN_PREFILL_CORE,
    GDN_PREFILL_GROUP_FP8_QUANT,
    GDN_PREFILL_SIGMOID_GATE,
    GDN_REPLAY_COMMIT,
    GDN_REPLAY_VERIFY_TOKEN_FP8_QUANT,
    GDN_SIGMOID_NORM_TOKEN_FP8_QUANT,
    GDN_VERIFY,
    GDN_VERIFY_GROUP_FP8_QUANT,
    GDN_VERIFY_TOKEN_FP8_QUANT,
)
from aklr.plugins.sglang.models.qwen3_5.reference import MROPE_SECTION, ROTARY_DIM

# sglang's EAGLE draft chain the verify ops serve: 3 steps, one top token each
_DRAFT_TOKENS = 4
# tokens a partition of the aiter backend's paged decode covers: sglang's _AITER_PARTITION_SIZE_ROCM
_DECODE_PARTITION_SIZE = 256

__all__ = [
    "gated_attention_decode",
    "gated_attention_decode_bf16_cache",
    "gated_attention_decode_group_fp8_quant",
    "gated_attention_prefill",
    "gated_attention_prefill_group_fp8_quant",
    "gdn_decode",
    "gdn_decode_group_fp8_quant",
    "gdn_prefill",
    "gdn_prefill_core",
    "gdn_prefill_group_fp8_quant",
    "gdn_replay_commit",
    "gdn_prefill_sigmoid_gate",
    "gdn_replay_verify_token_fp8_quant",
    "gdn_sigmoid_norm_token_fp8_quant",
    "gdn_verify",
    "gdn_verify_group_fp8_quant",
    "gdn_verify_token_fp8_quant",
]


@api(GDN_PREFILL_GROUP_FP8_QUANT)
def gdn_prefill_group_fp8_quant(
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
    scale=128**-0.5,
    eps=1e-6,
    max_seq_len=2048,
): ...


@api(GDN_PREFILL)
def gdn_prefill(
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
    scale=128**-0.5,
    eps=1e-6,
    max_seq_len=2048,
): ...


@api(GDN_DECODE_GROUP_FP8_QUANT)
def gdn_decode_group_fp8_quant(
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
): ...


@api(GDN_DECODE)
def gdn_decode(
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
): ...


@api(GDN_DECODE_SLICED)
def gdn_decode_sliced(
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
): ...


@api(GDN_VERIFY_GROUP_FP8_QUANT)
def gdn_verify_group_fp8_quant(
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
): ...


@api(GDN_VERIFY_TOKEN_FP8_QUANT)
def gdn_verify_token_fp8_quant(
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
): ...


@api(GDN_VERIFY)
def gdn_verify(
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
): ...


@api(GDN_REPLAY_VERIFY_TOKEN_FP8_QUANT)
def gdn_replay_verify_token_fp8_quant(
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
): ...


@api(GDN_PREFILL_CORE)
def gdn_prefill_core(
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
): ...


@api(GDN_SIGMOID_NORM_TOKEN_FP8_QUANT)
def gdn_sigmoid_norm_token_fp8_quant(
    core, gate, norm_weight, eps=1e-6, gate_storage="row_major", values=None, scales=None
): ...


@api(GDN_REPLAY_COMMIT)
def gdn_replay_commit(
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
): ...


@api(GATED_ATTENTION_DECODE_GROUP_FP8_QUANT)
def gated_attention_decode_group_fp8_quant(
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
): ...


@api(GATED_ATTENTION_DECODE)
def gated_attention_decode(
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
): ...


@api(GATED_ATTENTION_DECODE_BF16_CACHE)
def gated_attention_decode_bf16_cache(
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
): ...


@api(GATED_ATTENTION_PREFILL_GROUP_FP8_QUANT)
def gated_attention_prefill_group_fp8_quant(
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
): ...


@api(GATED_ATTENTION_PREFILL)
def gated_attention_prefill(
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
): ...


@api(GDN_PREFILL_SIGMOID_GATE)
def gdn_prefill_sigmoid_gate(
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
    scale=128**-0.5,
    eps=1e-6,
    max_seq_len=2048,
): ...


@sglang_route(
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward", versions=("1.0.0", MILES_BY_RELEASE["1.0.0"])
)
def _gdn_forward(self, hidden_states, forward_batch):
    # sglang relabels a decode under DP attention a one-token extend, the decode kept as
    # logical_forward_mode: such a batch stays on sglang
    if (
        getattr(forward_batch, "logical_forward_mode", forward_batch.forward_mode)
        != forward_batch.forward_mode
    ):
        return FallbackReason.OUT_OF_CONTRACT
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.forward_context import get_attn_backend

    if forward_batch.forward_mode == ForwardMode.DECODE:
        run = _decode
    elif forward_batch.forward_mode == ForwardMode.EXTEND:
        run = _prefill
    elif forward_batch.forward_mode == ForwardMode.TARGET_VERIFY:
        run = _verify
    else:
        return FallbackReason.OUT_OF_CONTRACT
    if run is _verify and _replay_ring(get_attn_backend().linear_attn_backend, self) is not None:
        # sglang's ReplaySSM spec ring: the replay verify op (Qwen3.8's sigmoid output gate)
        hidden = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
        return _replay_verify(
            self, hidden_states, hidden, forward_batch, get_attn_backend().linear_attn_backend
        )
    if run is _prefill and self.norm.activation == "sigmoid":
        # Qwen3.8's sigmoid output gate: on Quark per-token FP8 projections the two ops (core in a
        # breakable prefill graph's eager break, then the gated norm with out_proj's FP8 quant);
        # a layer or batch they do not take goes to gdn_prefill_sigmoid_gate, then to sglang
        hidden = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
        backend = get_attn_backend().linear_attn_backend
        if _sigmoid_layer(self):
            result = _sigmoid_prefill(self, hidden_states, hidden, forward_batch, backend)
            if not isinstance(result, FallbackReason):
                return result
        return _prefill_sigmoid_gate(self, hidden_states, hidden, forward_batch, backend)
    if _layer_falls_back(self):
        return FallbackReason.OUT_OF_CONTRACT
    if run is _verify:
        # the verify op follows what out_proj takes, BF16 rows included
        hidden = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
        return _verify(self, hidden_states, hidden, forward_batch, get_attn_backend().linear_attn_backend)
    if not _takes_fp8_groups(self.out_proj):
        # BF16 projections (an MXFP4 checkpoint keeps its GDN layers unquantized): the BF16 ops,
        # whose output out_proj takes as sglang's own forward hands it
        if not _unquantized_projections(self):
            return FallbackReason.OUT_OF_CONTRACT
        run = _prefill_unquantized if run is _prefill else _decode_unquantized
    # AMD's fused AR+norm hands a (bf16, fp8, scale) tuple, whole to sglang's input projections
    hidden = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
    return run(self, hidden_states, hidden, forward_batch, get_attn_backend().linear_attn_backend)


def _sigmoid_layer(layer) -> bool:
    """Whether the layer is the one the sigmoid prefill ops compute (Qwen3.8): SiLU convolution
    without bias, the sigmoid output gate after the norm over whole heads, and Quark per-token FP8
    projections the route runs on one rank without LoRA."""
    from sglang.srt.runtime_context import get_lora

    return not (
        get_lora().enable_lora
        or layer.attn.activation != "silu"
        or getattr(layer.attn, "bias", None) is not None
        or layer.norm.activation != "sigmoid"
        or not layer.norm.norm_before_gate
        or layer.norm.group_size not in (None, layer.head_v_dim)
        or not _per_token_fp8(layer.out_proj)
        or getattr(layer.out_proj, "input_scale", None) is not None
        or getattr(layer.out_proj, "bias", None) is not None
        or any(_sharded(p) for p in (layer.in_proj_qkvz, layer.in_proj_ba, layer.out_proj))
    )


def _sigmoid_prefill(layer, hidden_states, hidden, forward_batch, backend):
    """A Qwen3.8 prefill layer: the input projections, the core op (gdn_prefill_core) in an eager
    break of a breakable prefill CUDA graph, then the sigmoid-gated norm with out_proj's per-token
    FP8 quantization (gdn_sigmoid_norm_token_fp8_quant) and out_proj's FP8 GEMM. The break reads the
    replayed batch's sequences and slots, and runs sglang's own core where the op does not take
    them; outside a graph the route leaves such a batch to sglang whole."""
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph,
    )

    rows, breakable = hidden.shape[0], is_in_breakable_cuda_graph()
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing() and not breakable:
        # another prefill graph would replay this call's sequences
        return FallbackReason.OUT_OF_CONTRACT
    if breakable and backend.prefill_graph_metadata is not None:
        # sglang runs the linear extend inside this graph, on static tables that hold the batch's
        # prefix-cache tracking (forward_metadata does not): the layer has no break to run the op in
        return FallbackReason.OUT_OF_CONTRACT
    heads, value_dim = layer.attn.num_v_heads, layer.head_v_dim
    width = heads * value_dim
    stand_ins = _projection_stand_ins(_layer_inputs(layer, _layer_cache(backend, layer)), hidden)
    reason = gdn_sigmoid_norm_token_fp8_quant.fallback_reason(
        core=torch.empty((rows, heads, value_dim), dtype=torch.bfloat16, device=hidden.device),
        gate=stand_ins["projected_qkvz"][:, -width:].view(rows, heads, value_dim),
        norm_weight=layer.norm.weight,
        eps=layer.norm.eps,
        gate_storage="strided_rows",
    )
    if reason is None and not breakable:
        reason = _core_plan(layer, forward_batch, backend, rows, stand_ins)[0]
    del stand_ins
    if reason is not None:
        return reason
    qkvz, ba = _input_projections(layer, hidden_states)
    core = torch.empty((rows, width), dtype=torch.bfloat16, device=hidden.device)
    _core_break()(layer, qkvz, ba, core, forward_batch)
    result = gdn_sigmoid_norm_token_fp8_quant(
        core=core.view(rows, heads, value_dim),
        gate=qkvz[:, -width:].view(rows, heads, value_dim),
        norm_weight=layer.norm.weight,
        eps=layer.norm.eps,
        gate_storage="strided_rows",
    )
    if isinstance(result, FallbackReason):
        # first met inside a capture: sglang's own norm, then out_proj on its BF16 rows
        z = qkvz[:, -width:].reshape(-1, layer.head_v_dim)
        normalized = layer.norm(core.view(-1, layer.head_v_dim), z)
        return layer.out_proj(normalized.view(rows, width))[0]
    values, scales = result
    return _fp8_linear(layer.out_proj, values, scales)


def _layer_cache(backend, layer):
    return backend.state_layer_cache(layer.attn.layer_id)


def _core_plan(layer, forward_batch, backend, rows, projections):
    """(FallbackReason or None, the core op's arguments) for the live batch's first ``rows`` rows,
    ``projections`` the op's projection inputs (or stand-ins of their shapes)."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    metadata, lengths = backend.forward_metadata, forward_batch.extend_seq_lens_cpu
    cache = _layer_cache(backend, layer)
    conv_state, delta_state = cache.conv[0], cache.temporal
    if (
        forward_batch.forward_mode != ForwardMode.EXTEND
        or backend.mis_metadata is not None
        # rows past the sequences (DP attention's padding), or lengths of another batch
        or lengths is None
        or len(lengths) != forward_batch.batch_size
        or sum(lengths) != rows
        or metadata.query_start_loc is None
        or metadata.query_start_loc.shape[0] != len(lengths) + 1
        or metadata.mamba_cache_indices.shape[0] != len(lengths)
        # sglang's page-major envelope pool: the kernels address contiguous slots
        or not conv_state.is_contiguous()
        or not delta_state.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT, None
    sequences, device = len(lengths), projections["projected_qkvz"].device
    track_chunk_idx = None
    if metadata.has_mamba_track_mask:
        recompute = getattr(metadata, "track_ssm_recompute_dst", None)
        if (recompute is not None and recompute.numel() > 0) or getattr(
            metadata, "track_ssm_h_batch_src", None
        ) is None:
            return FallbackReason.OUT_OF_CONTRACT, None
        if metadata.track_ssm_h_src.numel() > 0:
            track_chunk_idx = metadata.track_chunk_idx
            if track_chunk_idx is None or track_chunk_idx.shape[0] != sequences:
                return FallbackReason.OUT_OF_CONTRACT, None
    arguments = projections | {
        "conv_state": conv_state,
        "delta_state": delta_state,
        "cache_indices": metadata.mamba_cache_indices,
        "cu_seqlens": metadata.query_start_loc,
        "has_initial_state": forward_batch.extend_prefix_lens[:sequences] > 0,
        "track_chunk_idx": _no_track(sequences, device) if track_chunk_idx is None else track_chunk_idx,
        "track_state": torch.empty((sequences, *delta_state.shape[1:]), dtype=torch.float32, device=device),
        "conv_weight": layer.attn.conv_weights,
        "a_log": layer.A_log,
        "dt_bias": layer.dt_bias,
        "scale": layer.attn.head_k_dim**-0.5,
    }
    return gdn_prefill_core.fallback_reason(**arguments), arguments


@cache
def _no_track(sequences, device):
    """The core op's tracking index where no sequence is tracked."""
    return torch.full((sequences,), -1, dtype=torch.int32, device=device)


def _prefill_core(layer, qkvz, ba, core, forward_batch):
    """The core of the live batch into ``core`` (rows past it zero): the op, with sglang's prefix-cache
    tracking around it (the convolution inputs before, the state snapshots after), else sglang's own
    core (RadixLinearAttention's eager break). A replayed break reads the replayed batch, which sglang
    publishes for it; outside a graph sglang publishes none and the call's own batch is live."""
    from sglang.srt.layers.radix_linear_attention import _linear_attention_with_output_impl
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch

    try:
        forward_batch = get_forward_batch()
    except RuntimeError:
        pass
    backend = get_attn_backend().linear_attn_backend
    lengths = forward_batch.extend_seq_lens_cpu
    real = sum(lengths) if lengths else 0
    if 0 < real <= qkvz.shape[0]:
        projections = {"projected_qkvz": qkvz[:real], "projected_ba": ba[:real]}
        reason, arguments = _core_plan(layer, forward_batch, backend, real, projections)
        if reason is None:
            metadata = backend.forward_metadata
            if metadata.has_mamba_track_mask:
                # GDNAttnBackend.forward_extend: the tracked rows' convolution inputs, before the op
                conv = arguments["conv_state"]
                conv[metadata.conv_states_mask_indices] = qkvz[
                    metadata.track_conv_indices, : conv.shape[1]
                ].transpose(1, 2)
            result = gdn_prefill_core(**arguments, core=core[:real].view(real, -1, layer.head_v_dim))
            if not isinstance(result, FallbackReason):
                if metadata.has_mamba_track_mask:
                    backend._track_mamba_state_extend(
                        forward_batch,
                        None,
                        arguments["delta_state"],
                        metadata,
                        h_track_buf=arguments["track_state"],
                    )
                core[real:].zero_()
                return
    # sglang's own core: its split of the projections, then RadixLinearAttention's (its eager
    # break's body in a graph, which narrows to the batch's rows and zeroes the rest)
    q, k, v, _, b, a = layer.fix_query_key_value_ordering(qkvz, ba)
    mixed = torch.cat((q, k, v.reshape(v.shape[0], -1)), dim=-1)
    if getattr(forward_batch, "global_num_token_non_padded_cpu", None) is None:
        out = get_attn_backend().forward(
            layer=layer.attn, forward_batch=forward_batch, mixed_qkv=mixed, a=a.contiguous(), b=b.contiguous()
        )
        core.copy_(out.reshape(core.shape))
        return
    output = core.view(1, core.shape[0], layer.attn.num_v_heads, layer.head_v_dim)
    _linear_attention_with_output_impl(
        mixed, a.contiguous(), b.contiguous(), output, layer.attn, forward_batch
    )


def _core_break():
    """_prefill_core as an eager break of a breakable prefill CUDA graph (run directly outside one):
    the capture records it without running it, and each replay runs it on the replayed batch."""
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph

    return eager_on_graph(_prefill_core)


def _layer_falls_back(layer) -> bool:
    """Whether the layer computes other than the ops: LoRA, or other activations."""
    from sglang.srt.runtime_context import get_lora

    return get_lora().enable_lora or layer.attn.activation != "silu" or layer.norm.activation != "swish"


def _unquantized_projections(layer) -> bool:
    """Whether sglang runs the layer's input projections and out_proj unquantized: out_proj then
    takes the BF16 normalized output, as sglang's own decode hands it."""
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    return all(
        type(linear.quant_method) is UnquantizedLinearMethod
        for linear in (layer.in_proj_qkvz, layer.in_proj_ba, layer.out_proj)
    )


def _takes_fp8_groups(linear) -> bool:
    """Whether ``linear`` takes FP8 values with row-major per-1x128 scales: block-FP8 on
    aiter's CK GEMM only, since sglang hands aiter's Triton GEMM those scales transposed."""
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.fp8_utils import (
        aiter_w8a8_block_fp8_linear,
        use_aiter_triton_gemm_w8a8_tuned_gfx950,
    )

    method = linear.quant_method
    return (
        type(method) is Fp8LinearMethod
        and method.block_quant
        and not method.use_mxfp8
        and not method.block_fp8_as_mxfp8
        and method.w8a8_block_fp8_linear is aiter_w8a8_block_fp8_linear
        and not use_aiter_triton_gemm_w8a8_tuned_gfx950(*linear.weight.shape)
    )


def _snapshots_final_states(metadata) -> bool:
    """Whether every prefix-cache snapshot of this prefill is a sequence's final state (the
    tracked length ends on sglang's chunk grid): sglang then copies it from the state pool after
    the recurrence, needing no state from inside a sequence."""
    recompute = getattr(metadata, "track_ssm_recompute_dst", None)
    return metadata.track_ssm_h_src.numel() == 0 and (recompute is None or recompute.numel() == 0)


def _prefill_unquantized(layer, hidden_states, hidden, forward_batch, backend):
    """_prefill on the BF16 op, for a layer whose projections sglang runs unquantized."""
    return _prefill(layer, hidden_states, hidden, forward_batch, backend, fp8_groups=False)


def _prefill_sigmoid_gate(layer, hidden_states, hidden, forward_batch, backend):
    """_prefill on the sigmoid-gate op, for a layer on a BF16 checkpoint whose gate follows its
    norm: out_proj's own forward takes the op's BF16 rows, whatever it then does with them."""
    from sglang.srt.runtime_context import get_lora

    cache = backend.state_layer_cache(layer.attn.layer_id)
    if (
        get_lora().enable_lora
        or layer.attn.activation != "silu"
        or not layer.norm.norm_before_gate
        or layer.norm.group_size not in (None, layer.head_v_dim)
        or cache.temporal.dtype != torch.bfloat16
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return _prefill(layer, hidden_states, hidden, forward_batch, backend, fp8_groups=False, sigmoid_gate=True)


def _prefill(layer, hidden_states, hidden, forward_batch, backend, *, fp8_groups=True, sigmoid_gate=False):
    """sglang's input projections, then the FP8 op, its values and per-head scales into out_proj
    (without ``fp8_groups``: the BF16 op, its normalized rows into out_proj; with ``sigmoid_gate``
    the sigmoid-gate op in its place)."""
    metadata, lengths = backend.forward_metadata, forward_batch.extend_seq_lens_cpu
    if (
        # a capture would replay this call's lengths
        torch.cuda.is_current_stream_capturing()
        # sglang would also write the states' prefix-cache snapshots, or score multi-item prompts
        or (metadata.has_mamba_track_mask and not (sigmoid_gate and _snapshots_final_states(metadata)))
        or backend.mis_metadata is not None
        # rows past the sequences (DP attention's padding), or lengths of another batch
        or lengths is None
        or len(lengths) != forward_batch.batch_size
        or sum(lengths) != hidden.shape[0]
    ):
        return FallbackReason.OUT_OF_CONTRACT
    cache = backend.state_layer_cache(layer.attn.layer_id)
    weight = layer.attn.conv_weights
    arguments = _layer_inputs(layer, cache) | {
        "cache_indices": metadata.mamba_cache_indices,
        "cu_seqlens": metadata.query_start_loc,
        "has_initial_state": forward_batch.extend_prefix_lens > 0,
        "conv_bias": _no_bias(weight.shape[0], weight.dtype, weight.device),
        "max_seq_len": max(lengths),
    }
    if sigmoid_gate:
        op = gdn_prefill_sigmoid_gate
    else:
        op = gdn_prefill_group_fp8_quant if fp8_groups else gdn_prefill
    reason = op.fallback_reason(**_projection_stand_ins(arguments, hidden), **arguments)
    if reason is not None:
        return reason
    qkvz, ba = layer._forward_input_proj(hidden_states)
    if not fp8_groups:
        # up to 64 rows, sglang hands column slices of one BF16 GEMM's output (see _decode)
        qkvz, ba = qkvz.contiguous(), ba.contiguous()
    if metadata.has_mamba_track_mask:
        # sglang's snapshot of the conv history (GDNAttnBackend.forward_extend): the tracked
        # sequences' last Q/K/V rows, before the convolution
        channels = arguments["conv_state"].shape[1]
        arguments["conv_state"][metadata.conv_states_mask_indices] = qkvz[
            metadata.track_conv_indices, :channels
        ].transpose(1, 2)
    result = op(projected_qkvz=qkvz, projected_ba=ba, **arguments)
    if isinstance(result, FallbackReason):
        return result
    if metadata.has_mamba_track_mask:
        # and of the final states, which the op has written to the pool
        backend._track_mamba_state_extend(forward_batch, None, arguments["delta_state"], metadata)
    if not fp8_groups:
        return layer.out_proj(result.reshape(hidden.shape[0], -1))[0]
    _, values, scales = result
    return layer.out_proj((values, scales))[0]


def _decode_unquantized(layer, hidden_states, hidden, forward_batch, backend):
    """_decode on the BF16 op alone, for a layer whose projections sglang runs unquantized."""
    return _decode(layer, hidden_states, hidden, forward_batch, backend, fp8_groups=False)


def _decode(layer, hidden_states, hidden, forward_batch, backend, *, fp8_groups=True):
    """Graph capture too: sglang's projections, the FP8 op or else the BF16 op (without
    ``fp8_groups`` the sliced BF16 op or else the BF16 op), then sglang's state tracking
    and out_proj."""
    metadata = backend.forward_metadata
    cache = backend.state_layer_cache(layer.attn.layer_id)
    # ReplaySSM keeps per-slot ring buffers that the ops do not update
    ring = (cache.replayssm_d, cache.replayssm_k, cache.replayssm_g)
    if any(t is not None for t in (*ring, metadata.replayssm_write_pos, metadata.replayssm_force_flush)):
        return FallbackReason.OUT_OF_CONTRACT
    # padded graph rows hold sglang's -1 slot, whose state the ops leave alone
    arguments = _layer_inputs(layer, cache) | {"cache_indices": metadata.mamba_cache_indices}
    reasons, projections = [], None
    ops = (gdn_decode_group_fp8_quant, gdn_decode) if fp8_groups else (gdn_decode_sliced, gdn_decode)
    for op in ops:
        storage = {}
        if op is gdn_decode_sliced:
            # up to 64 rows, sglang runs both BF16 projections as one GEMM and hands on column
            # slices of its output: this op reads them as they are
            packed = _packed_projections(layer, hidden.shape[0])
            storage["projection_storage"] = "strided_rows" if packed else "row_major"
        reason = op.fallback_reason(**_projection_stand_ins(arguments, hidden), **arguments, **storage)
        if reason is not None:
            reasons.append(reason)
            continue
        if projections is None:
            projections = layer._forward_input_proj(hidden_states)
        qkvz, ba = projections
        if op is gdn_decode and not fp8_groups:
            # the BF16 op reads those slices row-major
            qkvz, ba = qkvz.contiguous(), ba.contiguous()
        result = op(projected_qkvz=qkvz, projected_ba=ba, **arguments, **storage)
        if not isinstance(result, FallbackReason):
            break
        reasons.append(result)
    else:
        return reasons[0]
    backend._track_mamba_state_decode(
        forward_batch,
        arguments["conv_state"],
        arguments["delta_state"],
        arguments["cache_indices"],
        layer.attn.layer_id,
    )
    if op is not gdn_decode_group_fp8_quant:
        result = result.reshape(hidden.shape[0], -1)
    return layer.out_proj(result)[0]


def _verify(layer, hidden_states, hidden, forward_batch, backend):
    """A draft chain's verify, graph capture too: sglang's projections, then the op whose output
    out_proj takes (FP8 groups on block FP8, a per-row FP8 pair where sglang hands Quark's
    per-token FP8 out_proj one, else BF16 rows). sglang's commit after the forward reads the
    intermediate buffers the op writes, as it reads its own kernels'."""
    from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled
    from sglang.srt.models.qwen3_5 import _fp8_tuple_input

    rows, metadata = hidden.shape[0], backend.forward_metadata
    spec = forward_batch.spec_info
    if (
        getattr(spec, "draft_token_num", None) != _DRAFT_TOKENS
        or rows % _DRAFT_TOKENS
        # tree drafts, ragged chains and multi-item scoring take other kernels
        or getattr(spec, "ragged_verify_layout", None) is not None
        or getattr(metadata, "retrieve_parent_token", None) is not None
        or backend.mis_metadata is not None
        # the requests' own buffer rows (pipeline parallelism)
        or pp_spec_stable_rows_enabled()
        # a verify kernel the user chose
        or type(backend.kernel_dispatcher.verify_kernel).__name__ != "TritonGDNKernel"
    ):
        return FallbackReason.OUT_OF_CONTRACT
    layer_id = layer.attn.layer_id
    cache = backend.state_layer_cache(layer_id)
    # ReplaySSM keeps no per-draft states
    if cache.intermediate_ssm is None or any(
        getattr(cache, n, None) is not None for n in ("replayssm_d", "replayssm_rawv")
    ):
        return FallbackReason.OUT_OF_CONTRACT
    window = _conv_window_buffer(backend, cache, layer_id)
    if window is None:
        return FallbackReason.OUT_OF_CONTRACT
    out_proj = layer.out_proj
    if _takes_fp8_groups(out_proj) and getattr(out_proj.weight, "_ptpc_weight", None) is None:
        op = gdn_verify if _quantizes_small_m(out_proj, rows) else gdn_verify_group_fp8_quant
    elif _per_token_fp8(out_proj) or _unquantized_projections(layer):
        op = gdn_verify_token_fp8_quant if _fp8_tuple_input(out_proj, rows) else gdn_verify
    else:
        return FallbackReason.OUT_OF_CONTRACT
    sequences = rows // _DRAFT_TOKENS
    arguments = _layer_inputs(layer, cache) | {
        "cache_indices": metadata.mamba_cache_indices[:sequences],
        "inter_indices": backend.verify_intermediate_state_indices[:sequences],
        "inter_ssm": cache.intermediate_ssm,
        "inter_conv": window,
        "draft_tokens": _DRAFT_TOKENS,
        "projection_storage": "strided_rows" if _packed_projections(layer, rows) else "row_major",
    }
    reason = op.fallback_reason(**_projection_stand_ins(arguments, hidden), **arguments)
    if reason is not None:
        return reason
    qkvz, ba = layer._forward_input_proj(hidden_states)
    result = op(projected_qkvz=qkvz, projected_ba=ba, **arguments)
    if isinstance(result, FallbackReason):
        return result
    if op is gdn_verify:
        result = result.reshape(rows, -1)
    return out_proj(result)[0]


def _replay_ring(backend, layer):
    """The layer's ReplaySSM spec ring pools when sglang verifies against them as the replay op
    states: GDN's compact records with BF16 high and low parts (a BF16 checkpoint, folded at every
    commit, so no flush row reaches a verify), else None."""
    pool = backend.state_pool
    if pool is None or getattr(pool, "replayssm_cache_base", None) is None:
        return None
    if getattr(pool, "replayssm_is_kda", False) or getattr(pool, "replayssm_spec_fold", False):
        return None
    cache = backend.state_layer_cache(layer.attn.layer_id)
    ring = tuple(
        getattr(cache, n, None)
        for n in ("replayssm_d", "replayssm_rawv", "replayssm_k", "replayssm_rawk", "replayssm_g")
    )
    if any(t is None for t in ring) or getattr(cache, "replayssm_beta", None) is not None:
        return None
    return cache, pool, ring


def _replay_verify(layer, hidden_states, hidden, forward_batch, backend):
    """A draft chain's verify against sglang's ReplaySSM spec ring, graph capture too: the input
    projections (one per-token FP8 quantization for both where both are Quark per-token FP8), the
    replay op, then out_proj's FP8 GEMM on the op's per-row FP8 values and scales. sglang's commit
    after the forward advances the ring cursors, folds the ring into the checkpoint and scatters the
    accepted conv window, as after its own kernels."""
    from sglang.srt.layers.attention.linear.utils import pp_spec_stable_rows_enabled
    from sglang.srt.runtime_context import get_lora

    rows, metadata = hidden.shape[0], backend.forward_metadata
    spec = forward_batch.spec_info
    if (
        getattr(spec, "draft_token_num", None) != _DRAFT_TOKENS
        or rows % _DRAFT_TOKENS
        or getattr(spec, "ragged_verify_layout", None) is not None
        or getattr(metadata, "retrieve_parent_token", None) is not None
        or backend.mis_metadata is not None
        or pp_spec_stable_rows_enabled()
        or get_lora().enable_lora
        or layer.attn.activation != "silu"
        or layer.norm.activation != "sigmoid"
        or not layer.norm.norm_before_gate
        or layer.norm.group_size not in (None, layer.head_v_dim)
        or not _per_token_fp8(layer.out_proj)
        or getattr(layer.out_proj, "input_scale", None) is not None
        or getattr(layer.out_proj, "bias", None) is not None
        # the FP8 GEMMs below run without the linears' own forward, which splits its input and
        # reduces its output over the ranks of a sharded linear
        or any(_sharded(p) for p in (layer.in_proj_qkvz, layer.in_proj_ba, layer.out_proj))
    ):
        return FallbackReason.OUT_OF_CONTRACT
    cache, pool, (ring_d, ring_d_lo, ring_k, ring_k_lo, ring_g) = _replay_ring(backend, layer)
    if cache.temporal.dtype != torch.bfloat16:
        return FallbackReason.OUT_OF_CONTRACT
    window = _conv_window_buffer(backend, cache, layer.attn.layer_id)
    if window is None:
        return FallbackReason.OUT_OF_CONTRACT
    sequences = rows // _DRAFT_TOKENS
    arguments = _layer_inputs(layer, cache) | {
        "cache_indices": metadata.mamba_cache_indices[:sequences],
        "replay_indices": metadata.replayssm_ring_indices[:sequences],
        "inter_indices": backend.verify_intermediate_state_indices[:sequences],
        "inter_conv": window,
        "ring_d": ring_d,
        "ring_d_lo": ring_d_lo,
        "ring_k": ring_k,
        "ring_k_lo": ring_k_lo,
        "ring_g": ring_g,
        "write_pos": pool.replayssm_spec_write_pos,
        "cache_base": pool.replayssm_cache_base,
        "draft_tokens": _DRAFT_TOKENS,
        "projection_storage": "strided_rows" if _packed_projections(layer, rows) else "row_major",
    }
    reason = gdn_replay_verify_token_fp8_quant.fallback_reason(
        **_projection_stand_ins(arguments, hidden), **arguments
    )
    if reason is not None:
        return reason
    qkvz, ba = _input_projections(layer, hidden_states)
    result = gdn_replay_verify_token_fp8_quant(projected_qkvz=qkvz, projected_ba=ba, **arguments)
    if isinstance(result, FallbackReason):
        return result
    values, scales = result
    return _fp8_linear(layer.out_proj, values, scales)


def _input_projections(layer, hidden_states):
    """sglang's input projections. Where both are Quark per-token FP8 on a plain BF16 input and
    sglang keeps no packed weight, the activation is quantized once for both: each projection
    quantizes the same rows with the same per-token quantization, so their outputs are sglang's."""
    if not _per_token_fp8_projections(layer, hidden_states):
        return layer._forward_input_proj(hidden_states)
    return _quantized_once(layer, hidden_states)


def _per_token_fp8_projections(layer, hidden_states) -> bool:
    """Whether both input projections are Quark per-token FP8 (dynamic activation scales, no bias) on
    plain BF16 rows, and sglang keeps no packed weight for them."""
    return (
        not isinstance(hidden_states, tuple)
        and hidden_states.dtype == torch.bfloat16
        and getattr(layer, "_fused_in_proj_weight", None) is None
        and all(
            _per_token_fp8(p)
            and getattr(p, "input_scale", None) is None
            and getattr(p, "bias", None) is None
            and getattr(p, "weight_scale", None) is not None
            for p in (layer.in_proj_qkvz, layer.in_proj_ba)
        )
    )


def _quantized_once(layer, hidden_states):
    """(qkvz, ba): both projections' GEMMs on one per-token quantization of the rows."""
    from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8

    values, scales = per_token_group_quant_fp8(hidden_states, group_size=hidden_states.shape[-1])
    return tuple(_fp8_linear(p, values, scales) for p in (layer.in_proj_qkvz, layer.in_proj_ba))


# A route with no op behind it: AKLR_DISABLE names it with this id alone.
ONE_QUANT_ROUTE_ID = "qwen3_5_gdn_in_proj_one_quant@1.0"


@sglang_route(
    # the method, Quark's per-token FP8 linear and apply_fp8_linear's ROCm path are the same code at 1.0.0
    "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj",
    versions=("0.5.22", "0.5.23", "1.0.0", MILES_BY_RELEASE["1.0.0"]),
)
def _gdn_forward_input_proj(self, hidden_states):
    """sglang's own GDN input projections (prefill, and what the layer route leaves to sglang) with one
    per-token quantization of the rows for both, as _input_projections does for a verify: sglang's
    in_proj_qkvz and in_proj_ba each quantize the same rows. LoRA wraps the projections, whose adapters
    the shared quantization would bypass; a capture that may run in_proj_ba on sglang's side stream keeps
    sglang's own."""
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.runtime_context import get_lora

    if ONE_QUANT_ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    lora = get_lora()
    if (
        lora.enable_lora
        or lora.lora_paths
        or not _per_token_fp8_projections(self, hidden_states)
        or (getattr(self, "alt_stream", None) is not None and get_is_capture_mode())
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return _quantized_once(self, hidden_states)


def _fp8_linear(linear, values, scales):
    """Quark's per-token FP8 linear (QuarkW8A8Fp8.apply_weights) on rows quantized already: the
    GEMM apply_fp8_linear picks for them, as for the rows it quantizes itself."""
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    return apply_fp8_linear(
        values,
        linear.weight,
        linear.weight_scale,
        input_scale=scales,
        cutlass_fp8_supported=linear.scheme.cutlass_fp8_supported,
        use_per_token_if_dynamic=True,
    )


def _conv_window_buffer(backend, cache, layer_id):
    """The layer's deduplicated conv window, [rows, conv_dim, draft tokens + 2]: the buffer
    under sglang's overlapping per-step view, which the commit reads; None when sglang keeps
    another layout."""
    state = backend.state_layer(layer_id)
    buffers = getattr(state.view, "_intermediate_conv_window_phys", None)
    if not buffers or len(cache.intermediate_conv_window) != 1:
        return None
    window, view = buffers[0][state.view_layer_id], cache.intermediate_conv_window[0]
    # top-k drafts keep every draft token's window: one more dimension
    if window.dim() != 3:
        return None
    rows, channels, width = window.shape
    if (
        width != _DRAFT_TOKENS + 2
        or channels != cache.conv[0].shape[1]
        or not window.is_contiguous()
        or view.data_ptr() != window.data_ptr()
        or view.shape != (rows, _DRAFT_TOKENS, channels, 3)
        or view.stride() != (channels * width, 1, width, 1)
    ):
        return None
    return window


def _quantizes_small_m(linear, rows) -> bool:
    """Whether sglang's block-FP8 GEMM quantizes ``rows`` BF16 rows itself: its fused small-M
    GEMM on gfx950 (fp8_utils.apply_fp8_linear), which takes no FP8 pair."""
    try:
        from sglang.kernels.ops.gemm.smallm_fp8_blockscale_gfx950 import SHAPES
        from sglang.srt.environ import envs
        from sglang.srt.layers.quantization.fp8_utils import _use_aiter_bpreshuffle_gfx95
    except ImportError:
        return False
    weight = linear.weight
    return (
        _use_aiter_bpreshuffle_gfx95
        and getattr(linear, "bias", None) is None
        and envs.SGLANG_ROCM_SMALLM_FP8_BS.get()
        and getattr(weight, "is_shuffled", False)
        and any(rows <= max_m for max_m, *_ in SHAPES.get(tuple(weight.shape), ()))
    )


def _packed_projections(layer, rows) -> bool:
    """Whether sglang may hand the input projections as column slices of one packed GEMM's
    output: a layer with the packed weight, up to 64 rows (Qwen3_5GatedDeltaNet._forward_input_proj)."""
    return getattr(layer, "_fused_in_proj_weight", None) is not None and 0 < rows <= 64


def _sharded(linear) -> bool:
    """Whether ``linear`` is one rank's shard of a tensor-parallel linear (sglang's
    get_group_rank_size: no group is an unsharded layout)."""
    group = getattr(linear, "tp_group", None)
    return group is not None and group.world_size != 1


def _per_token_fp8(linear) -> bool:
    """Whether ``linear`` is Quark's FP8 with per-token activations and per-channel weights,
    which quantizes BF16 rows itself or takes a per-row FP8 pair."""
    scheme = getattr(linear, "scheme", None)
    return (
        type(scheme).__name__ == "QuarkW8A8Fp8"
        and scheme.per_token
        and scheme.weight_qscheme == "per_channel"
    )


def _layer_inputs(layer, cache):
    """The arguments the ops take from the layer and its state pools."""
    return {
        "conv_state": cache.conv[0],
        "delta_state": cache.temporal,
        "conv_weight": layer.attn.conv_weights,
        "a_log": layer.A_log,
        "dt_bias": layer.dt_bias,
        "norm_weight": layer.norm.weight,
        "scale": layer.attn.head_k_dim**-0.5,
        "eps": layer.norm.eps,
    }


def _projection_stand_ins(arguments, hidden):
    """Empty stand-ins of sglang's projections, to ask an op before they run; passed as a
    temporary, so that the allocator hands their memory on to the projections."""
    _, heads, value_dim, _ = arguments["delta_state"].shape
    rows, width = hidden.shape[0], arguments["conv_state"].shape[1] + heads * value_dim
    return {
        "projected_qkvz": torch.empty((rows, width), dtype=hidden.dtype, device=hidden.device),
        "projected_ba": torch.empty((rows, 2 * heads), dtype=hidden.dtype, device=hidden.device),
    }


@cache
def _no_bias(size, dtype, device):
    """The prefill op's convolution bias: the layer has none."""
    return torch.zeros(size, dtype=dtype, device=device)


@sglang_route(
    "sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.self_attention",
    versions=("1.0.0", MILES_BY_RELEASE["1.0.0"]),
)
def _attention_self_attention(self, positions, hidden_states, forward_batch):
    """Decode as HIP runs it (forward_prepare_fused_gate, the aiter backend's forward_decode,
    fused_sigmoid_mul), graph capture too, and the prefill of fresh sequences (its
    forward_extend without a prefix): sglang's qkv_proj, an op (_attention_op), then sglang's
    o_proj on the FP8 op's values and scales or on the BF16 op's gated rows. The backend's KV
    cache dtype chooses among the ops as it chooses among the backend's own branches."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models import qwen3_5 as model

    if not model._is_hip or forward_batch.spec_info is not None:
        return FallbackReason.OUT_OF_CONTRACT
    decode = forward_batch.forward_mode.is_decode()
    if not decode and forward_batch.forward_mode != ForwardMode.EXTEND:
        return FallbackReason.OUT_OF_CONTRACT
    backend = get_attn_backend()
    backend = getattr(backend, "full_attn_backend", backend)
    if _attention_falls_back(self, backend):
        return FallbackReason.OUT_OF_CONTRACT
    # AMD's fused AR+norm hands a (bf16, fp8, scale) or (fp8, scale) tuple: qkv_proj takes
    # the part forward_prepare_fused_gate selects for it
    if model._use_aiter and isinstance(hidden_states, tuple):
        hidden_states = model._select_fused_ar_input_for_linear(hidden_states, self.qkv_proj)
    hidden = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
    rows = hidden.shape[0]
    op = _attention_op(self.o_proj, rows, decode, bf16_cache=backend.kv_cache_dtype == torch.bfloat16)
    if op is None:
        return FallbackReason.OUT_OF_CONTRACT
    # the layer's pools as the backend reads them, once a layer-wise host load-back brought them in
    key_cache, value_cache = backend.kv_layers.read(self.attn.layer_id).kv()
    arguments = {
        "q_norm_weight": self.q_norm.weight,
        "k_norm_weight": self.k_norm.weight,
        "cos_sin_cache": self.rotary_emb.cos_sin_cache,
        "cache_locations": forward_batch.out_cache_loc[:rows],
        "key_cache": key_cache,
        "value_cache": value_cache,
        "eps": self.q_norm.variance_epsilon,
        # the backend attends at the layer's softmax scale
        "scale": self.attn.scaling,
    }
    if decode:
        metadata = backend.forward_metadata
        arguments |= {"kv_indptr": metadata.kv_indptr, "kv_indices": metadata.kv_indices}
        if op is gated_attention_decode_bf16_cache:
            max_kv_len = _longest_request(backend, metadata)
            if max_kv_len is None:
                return FallbackReason.OUT_OF_CONTRACT
            arguments["max_kv_len"] = max_kv_len
    else:
        sequences = _fresh_sequences(forward_batch, rows)
        if sequences is None:
            return FallbackReason.OUT_OF_CONTRACT
        arguments |= {
            "cu_seqlens": backend.qo_indptr[: sequences + 1],
            "max_seq_len": max(forward_batch.extend_seq_lens_cpu),
        }
    reason = op.fallback_reason(**_attention_stand_ins(self, hidden, positions), **arguments)
    if reason is not None:
        return reason
    qkv, _ = self.qkv_proj(hidden_states)
    # a decode graph hands the rows of its wider positions buffer: the op reads them row-major
    result = op(projected_qkv=qkv, positions=positions.contiguous(), **arguments)
    if isinstance(result, FallbackReason):
        return result
    if op in (gated_attention_decode, gated_attention_decode_bf16_cache, gated_attention_prefill):
        return self.o_proj(result)[0]
    values, scales = result
    return self.o_proj((values.view(rows, -1), scales))[0]


def _longest_request(backend, metadata):
    """The BF16-pool decode's max_kv_len for the launch sglang would make, or None past the op's
    longest: sglang launches paged_attention_ragged with its decode graph's partitions (its
    bucket's, the longest request the graph serves / 256; a graph capture and an eager decode both
    leave them in the metadata) or, without buckets, the context's, and no request is longer than
    its partitions cover. Host metadata: nothing is read off the device."""
    partitions = getattr(metadata, "decode_num_partitions", None) or backend.max_num_partitions
    longest = partitions * _DECODE_PARTITION_SIZE
    lengths = GATED_ATTENTION_DECODE_BF16_CACHE.attrs["max_kv_len"].values
    return min((length for length in lengths if length >= longest), default=None)


def _fresh_sequences(forward_batch, rows):
    """The extend batch's sequence count where the prefill ops take it, else None: sequences
    with no cached prefix (sglang's fresh-prefill path), whose host lengths cover the rows,
    outside a graph capture (which would replay these lengths)."""
    lengths, prefixes = forward_batch.extend_seq_lens_cpu, forward_batch.extend_prefix_lens_cpu
    if (
        torch.cuda.is_current_stream_capturing()
        or forward_batch.attn_attend_prefix_cache
        or lengths is None
        or prefixes is None
        or len(lengths) != forward_batch.batch_size
        or sum(lengths) != rows
        or any(prefixes)
    ):
        return None
    return len(lengths)


def _attention_op(o_proj, rows, decode=True, *, bf16_cache=False):
    """The op whose output o_proj takes: the FP8 op where o_proj takes its FP8 groups
    (_takes_fp8_groups, and no row-wise FP8 copy for its small-M path, which only BF16
    inputs take); else the BF16 op where sglang hands o_proj the gated BF16 rows, that is
    where _fp8_tuple_input is false (an unquantized o_proj, for one); else None, as sglang
    then quantizes the gated rows per token itself. The decode ops, else the prefill ones.

    Those ops read and write FP8 pools. On BF16 pools (``bf16_cache``: an unquantized
    checkpoint at --kv-cache-dtype auto) the one op is the decode into an o_proj that takes
    the gated BF16 rows; a prefill, or an o_proj that takes FP8 groups, has none."""
    from sglang.srt.models import qwen3_5 as model

    if _takes_fp8_groups(o_proj) and getattr(o_proj.weight, "_ptpc_weight", None) is None:
        if bf16_cache:
            return None
        return gated_attention_decode_group_fp8_quant if decode else gated_attention_prefill_group_fp8_quant
    if not model._fp8_tuple_input(o_proj, rows):
        if bf16_cache:
            return gated_attention_decode_bf16_cache if decode else None
        return gated_attention_decode if decode else gated_attention_prefill
    return None


def _attention_falls_back(layer, backend) -> bool:
    """Whether sglang computes other than the ops: LoRA or sequence parallelism; another
    backend or decode path than paged_attention_ragged over one-token pages (MLA, unified or
    sliding-window attention, a 5-D pool, context parallelism, a logit cap); KV scales other
    than 1 (sglang writes at the layer's and reads at 1); another rotary embedding than
    interleaved NeoX mRoPE on the ops' sections; or norm epsilons that differ."""
    from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
    from sglang.srt.layers.layernorm import GemmaRMSNorm
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.runtime_context import get_forward, get_lora

    attn, rope = layer.attn, layer.rotary_emb
    unit_scales = all(
        scale is None or as_float == 1.0
        for scale, as_float in ((attn.k_scale, attn.k_scale_float), (attn.v_scale, attn.v_scale_float))
    )
    return (
        get_lora().enable_lora
        or get_forward().sp_active
        or not layer.attn_output_gate
        or type(backend) is not AiterAttnBackend
        or backend.use_mla
        or backend.use_triton_unified_attention
        or backend.kv_cache_is_vectorized_5d
        or backend.use_sliding_window_kv_pool
        or backend.dcp_world_size > 1
        or bool(attn.logit_cap)
        or attn.sliding_window_size != -1
        or attn.qk_head_dim != attn.v_head_dim
        or not unit_scales
        or type(rope) is not MRotaryEmbedding
        or rope._force_native
        or not rope.is_neox_style
        or not rope.mrope_interleaved
        or rope.mrope_interleaved_glm
        or tuple(rope.mrope_section or ()) != MROPE_SECTION
        or rope.rotary_dim != ROTARY_DIM
        or rope.head_size != layer.head_dim
        or not (type(layer.q_norm) is type(layer.k_norm) is GemmaRMSNorm)
        or layer.k_norm.variance_epsilon != layer.q_norm.variance_epsilon
    )


def _attention_stand_ins(layer, hidden, positions):
    """Empty stand-ins of qkv_proj's output and of the row-major positions, to ask the op
    before they are made; passed as a temporary, so that the allocator hands their memory on."""
    width = 2 * layer.q_size + 2 * layer.kv_size
    return {
        "projected_qkv": torch.empty(
            (hidden.shape[0], width), dtype=layer.q_norm.weight.dtype, device=hidden.device
        ),
        "positions": torch.empty_like(positions, memory_format=torch.contiguous_format),
    }


@sglang_route(
    # sglang 0.5.22 has no gdn_replayssm_spec_decode module; 1.0.0 keeps the parameters and calls it from
    # commit_gdn_replayssm_after_verify in the same module, with the ring rows of the verify (int32) where 0.5.23
    # hands the request rows (int64)
    "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode.commit_gdn_replayssm_circular",
    versions=("0.5.23", "1.0.0"),
)
def _commit_gdn_replayssm_circular(
    *,
    checkpoint_state,
    d_cache,
    k_cache,
    g_cache,
    d_residual_cache,
    k_residual_cache,
    state_batch_indices,
    replay_indices,
    write_pos,
    cache_base,
    is_flush,
    accept_lens,
    mamba_track_indices=None,
    mamba_steps_to_track=None,
    null_block_id=-1,
):
    """sglang's ReplaySSM commit after a verify step: the fold of all GDN layers' rings into their BF16
    checkpoints (and the track snapshots) by the commit op, then sglang's own cursor reset. Taken with the
    BF16 low parts of the rings and the mamba track slots, padding at -1, the rings and the cursors their own
    arrays: sglang 1.0.0's unified memory (--enable-unified-memory) keeps a ring row's records and cursors in
    one entry, whose strides its kernels take and the op and the reset below do not."""
    import triton

    if (
        null_block_id != -1
        or d_residual_cache is None
        or k_residual_cache is None
        or mamba_track_indices is None
        or mamba_steps_to_track is None
        or not all(t.is_contiguous() for t in (d_cache, k_cache, g_cache, d_residual_cache, k_residual_cache))
        or checkpoint_state[0, 0].stride() != checkpoint_state[0, 0].contiguous().stride()
        or any(t.stride(0) != 1 for t in (state_batch_indices, replay_indices, accept_lens))
        or any(t.stride(0) != 1 for t in (mamba_track_indices, mamba_steps_to_track))
        or any(t.stride(0) != 1 for t in (write_pos, cache_base, is_flush))
    ):
        return FallbackReason.OUT_OF_CONTRACT
    folded = gdn_replay_commit(
        checkpoint=checkpoint_state,
        ring_d=d_cache,
        ring_d_lo=d_residual_cache,
        ring_k=k_cache,
        ring_k_lo=k_residual_cache,
        ring_g=g_cache,
        state_indices=state_batch_indices,
        replay_indices=replay_indices,
        write_pos=write_pos,
        cache_base=cache_base,
        is_flush=is_flush,
        accept_lens=accept_lens,
        track_indices=mamba_track_indices,
        track_steps=mamba_steps_to_track,
    )
    if isinstance(folded, FallbackReason):
        return folded
    from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
        _finish_gdn_replayssm_circular_fold_kernel,
    )

    rows = state_batch_indices.shape[0]
    # the cursors' strides are the kernel's defaults at 1.0.0 (1: their own arrays, checked above)
    _finish_gdn_replayssm_circular_fold_kernel[(1,)](
        write_pos,
        cache_base,
        is_flush,
        state_batch_indices,
        replay_indices,
        rows,
        stride_indices=state_batch_indices.stride(0),
        stride_replay_indices=replay_indices.stride(0),
        MAX_CACHE_LEN=d_cache.shape[-2],
        BLOCK=triton.next_power_of_2(max(1, rows)),
        NULL_BLOCK_ID=null_block_id,
    )
    return None
