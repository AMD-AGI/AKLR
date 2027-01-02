# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next's mono kernel: sglang hands it the model's NEXTN verify steps of 1, 2 or 4 requests,
4 rows each (SERVED_ROWS), and it runs each as sglang's own forward does. Each of the 48 layers is computed
by AKLR's kernel of its kind. The token embedding, the per-layer embedding (PLE) that layer 1 adds to its
streams, the last mixer and the logits processor are sglang's own. A step it took is never left to sglang's
own layers: where a kernel is missing or cannot run, the server stops with an error that tells why, most
when it starts. With the check switch on (AKLR_PLUGIN_SGLANG_MONO_CHECK=1) the steps are run by check.py's
CheckedMonoRunner instead.
"""

from collections.abc import Iterable
from operator import attrgetter
from typing import Any, cast

import msgspec
import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    BuildContext,
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Plan,
    Requirements,
)
from sglang.srt.configs.mamba_utils import mamba2_state_dtype
from sglang.srt.layers.attention.linear.utils import select_verify_intermediate_state_indices
from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata
from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.models.qwen4_exp import _commit_ple_batch, _prepare_ple_batch
from sglang.srt.runtime_context import get_model, get_schedule, get_spec

from aklr.core.operator import Operator, Tensor
from aklr.plugins.sglang.monokernels import conflict_reasons
from aklr.plugins.sglang.monokernels.choose import choose_kernels, evaluated_sizes, is_checking
from aklr.plugins.sglang.monokernels.qwen38_flash_next.layers.operator import (
    Qwen38GdnLayer,
    Qwen38QsaIndexLayer,
    Qwen38QsaLayer,
)
from aklr.plugins.sglang.monokernels.qwen38_flash_next.layers.reference import (
    ADDED,
    BLOCK_TOKENS,
    EPS,
    MROPE_SECTION,
    ROUTED,
    TOP_BLOCKS,
    VERIFY_ROWS,
)

# ---- Constants ----

SERVED_ROWS = (4, 8, 16)  # the rows of a step sglang is told to hand over: 1, 2 and 4 requests
TP_SIZES = (1,)
# the workgroups of a layer's launch, one a compute unit of an MI355X: each waits for the others, so all
# must run at once
RESIDENT_BLOCKS = 256
# the operator of each kind of layer, sglang.qwen38_<kind>@1; the last is of the draft model alone
LAYER_OPERATORS: dict[str, type[Operator]] = {
    "gdn_layer": Qwen38GdnLayer,
    "qsa_index_layer": Qwen38QsaIndexLayer,
    "qsa_layer": Qwen38QsaLayer,
}
STAND_IN_SIZE = 64  # of an axis sglang sizes by its server, in a stand-in call, where no kernel fixes one
# what the operators fix of the model that no tensor's shape tells, by its name in the text config
MODEL_CONFIG = {
    "hidden_act": "silu",
    "output_gate_type": "sigmoid",
    "rms_norm_eps": EPS,
    "num_experts_per_tok": ROUTED,
    "norm_topk_prob": True,
    "indexer_compress_ratio": BLOCK_TOKENS,
    "indexer_budget": TOP_BLOCKS * BLOCK_TOKENS,
}
# a kind's fp8 linears, by their names in the layer
FP8_LINEARS = {
    "gdn_layer": ("linear_attn.in_proj_qkvz", "linear_attn.in_proj_ba", "linear_attn.out_proj"),
    "qsa_index_layer": ("qkv_proj", "indexer.index_qk_proj", "o_proj"),
}


# ---- The inputs of a layer's kernel: draft.py prepares its layer's with these too ----


def layer_kind(layer: Any) -> str:
    """Which kind one of sglang's layers is in a verify step: a name of LAYER_OPERATORS."""
    return "gdn_layer" if hasattr(layer, "linear_attn") else "qsa_index_layer"


def layer_weights(layer: Any, kind: str) -> dict[str, Any]:
    """The inputs of the kind's operator that are a layer's own: sglang's tensors, as it holds them."""

    def mixer(name: str, connection: Any) -> dict[str, Any]:
        # the last three detached: a step of many rows hands sglang's own to a function it compiles with
        # torch.compile, which marks them, and a kernel is picked by the marks of its call's tensors
        return {
            f"{name}_norm_weight": connection.hc_norm.weight,
            f"{name}_down_weight": connection.input_mix_weight_down.weight,
            f"{name}_up_weight": connection.input_mix_weight_up.weight,
            f"{name}_inject_weight": connection.block_inject_weight.weight,
        }

    def linear(name: str, module: Any) -> dict[str, Any]:  # sglang keeps an fp8 weight transposed
        return {f"{name}_weight": module.weight.t(), f"{name}_scale": module.weight_scale}

    moe = layer.mlp
    own = (
        mixer("attn", layer.attn_hyper_connection)
        | mixer("mlp", layer.mlp_hyper_connection)
        | {
            "gate_weight": moe.gate.weight,
            "shared_expert_gate_weight": moe.shared_expert_gate.weight,
            "w13_weight": moe.experts.w13_weight,
            "w13_scale": moe.experts.w13_weight_scale,
            "w2_weight": moe.experts.w2_weight,
            "w2_scale": moe.experts.w2_weight_scale,
        }
    )
    if kind == "gdn_layer":
        gdn = layer.linear_attn
        return (
            own
            | linear("qkvz", gdn.in_proj_qkvz)
            | linear("ba", gdn.in_proj_ba)
            | linear("o", gdn.out_proj)
            | {
                "conv_weight": gdn.attn.conv_weights,
                "a_log": gdn.A_log,
                "dt_bias": gdn.dt_bias,
                "head_norm_weight": gdn.norm.weight,
            }
        )
    own |= linear("qkv", layer.qkv_proj) | linear("o", layer.o_proj)
    own |= {"q_norm_weight": layer.q_norm.weight, "k_norm_weight": layer.k_norm.weight}
    if kind == "qsa_index_layer":
        indexer = layer.indexer
        own |= linear("index_qk", indexer.index_qk_proj) | {
            "index_q_norm_weight": indexer.q_layernorm.weight,
            "index_k_norm_weight": indexer.k_layernorm.weight,
        }
    return own


def gdn_state(layer: Any, forward_batch: Any) -> dict[str, Any]:
    """A GDN layer's inputs that are the state of a verify step: its pools, the requests' slots of them and
    their lines of the verify steps' windows, as GDNAttnBackend.forward_extend takes them.
    """
    backend = get_attn_backend().linear_attn_backend
    step, cache = backend.forward_metadata, backend.state_layer_cache(layer.linear_attn.attn.layer_id)
    assert step.retrieve_parent_token is None and forward_batch.ragged_verify_layout is None
    requests = step.query_start_loc.shape[0] - 1
    slots = step.mamba_cache_indices[:requests]
    lines = select_verify_intermediate_state_indices(
        backend.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: slots >= 0,
        backend.req_to_token_pool.size,
    )
    windows = cache.intermediate_conv_window[0]  # a window a token, over one buffer of all their tokens
    count, tokens, channels, history = windows.shape
    assert windows.stride(1) == windows.stride(3)
    return {
        "conv_state": cache.conv[0],
        "ssm_state": cache.temporal,
        "conv_window": windows.as_strided(
            (count, channels, tokens + history - 1), (windows.stride(0), windows.stride(2), windows.stride(3))
        ),
        "ssm_window": cache.intermediate_ssm,
        "cache_indices": slots,
        "window_indices": lines[:requests],
    }


def qsa_backend() -> Any:
    """The step's attention backend for sparse attention: the target's is a part of a hybrid one."""
    backend = get_attn_backend()
    return getattr(backend, "full_attn_backend", backend)


def index_step(layer_id: int, forward_batch: Any) -> Any:
    """What sglang prepared of a step for the index, every sparse layer's alike, a row's entry of each table
    at its own place, as in a CUDA graph. A step without one has the tables of the blocks completed packed,
    so there they are made anew, by sglang's own code for the graphs of a pool without fused kernels.
    """
    step = get_qsa_indexer_metadata(get_attn_backend(), layer_id, forward_batch)
    if not step.is_cuda_graph:
        backend, rows, empty = qsa_backend(), len(step.sequence_lengths), step.sequence_lengths.new_empty
        page = step.token_to_kv_pool.qsa_compressed_page_size * step.compress_ratio
        step = msgspec.structs.replace(
            step,
            is_cuda_graph=True,
            graph_ring_group_locs=empty(rows, step.compress_ratio),
            graph_write_locs=empty(rows),
            graph_compressed_page_table=empty(rows, backend.req_to_token.shape[1] // page),
            graph_compressed_lengths=empty(rows),
        )
        backend._update_qsa_cuda_graph_metadata(step, step.req_pool_indices)
    _give_waiting_keys_room(step)
    return step


def _give_waiting_keys_room(step: Any) -> None:
    """Keeps the index keys that wait for their block in a ring of two blocks a request: in sglang 1.0.0's, of
    one, a verify step writes over keys it has yet to take the mean of. models/qwen38_flash_next/qsa/layer.py
    has a copy of this for the prefill, whose last keys a verify step reads: change both.
    """
    pool, ratio = step.token_to_kv_pool, step.compress_ratio
    places = 2 * ratio
    size = pool.qsa_num_request_slots * places
    if len(pool.qsa_rope_position_buffer) != size:  # at the first call, which is before any capture
        pool.qsa_rope_position_buffer = pool.qsa_rope_position_buffer.new_zeros(size, 3)
        pool.qsa_key_state_buffer_pool = [
            keys.new_zeros(size, *keys.shape[1:]) for keys in pool.qsa_key_state_buffer_pool
        ]
    tokens = step.decode_logical_positions  # each row's place in its context
    back = torch.arange(ratio - 1, -1, -1, device=tokens.device)
    block = step.graph_ring_group_locs
    block.copy_(step.req_pool_indices[:, None] * places + (tokens[:, None] - back) % places)
    step.pending_ring_slots.copy_(block[:, -1])


def attention_state(layer: Any, positions: torch.Tensor, forward_batch: Any, step: Any) -> dict[str, Any]:
    """The inputs of a sparse layer, with an index or without, that are of a step (index_step): the rows'
    positions and places in the KV cache. The integers' types are those of a step in a CUDA graph.
    """
    kv = step.token_to_kv_pool.layer_router.read(layer.attn.layer_id)
    return {
        "positions": positions.expand(3, -1),  # the draft model's are of one axis, the same on all three
        "cos_sin_cache": layer.rotary_emb.cos_sin_cache,  # sglang grows it after a spec is built
        "out_cache_loc": forward_batch.out_cache_loc.long(),
        "key_cache": kv.key(),
        "value_cache": kv.value(),
        "req_to_token": qsa_backend().req_to_token,
        "row_requests": step.req_pool_indices.to(torch.int32),
        "sequence_lengths": step.sequence_lengths,
    }


def index_state(layer: Any, step: Any) -> dict[str, Any]:
    """The inputs of a sparse layer with an index that are the index's in a step (index_step)."""
    layer_id, pool = layer.attn.layer_id, step.token_to_kv_pool
    keys, page_table, block_counts, _ = step.get_decode_mqa_inputs(layer_id)
    return {
        "index_ring_slots": step.pending_ring_slots,
        "index_ring": pool.get_qsa_key_state_buffer(layer_id),
        "index_ring_positions": pool.qsa_rope_position_buffer,
        "index_group_slots": step.graph_ring_group_locs,
        "index_write_slots": step.graph_write_locs,
        "index_keys": keys,
        "page_table": page_table,
        "block_counts": block_counts,
    }


# ---- The kernels, picked when a server starts ----


def kv_dtype(model: Any, is_draft: bool) -> torch.dtype:
    """The dtype sglang will give the model's KV cache, which is not there yet when a spec is built."""
    return configure_kv_cache_dtype(
        server_args_kv_cache_dtype=get_model().kv_cache_dtype,
        quant_config=getattr(model, "quant_config", None),
        model_dtype=torch.bfloat16,
        is_draft_worker=is_draft,
        is_dflash=False,
        speculative_draft_attention_backend=None,
        speculative_draft_kv_cache_dtype=get_spec().speculative_draft_kv_cache_dtype,
    )[1]


def stand_in_calls(
    kind: str, own: dict[str, Any], requests: Iterable[int], hf_config: Any, kv: torch.dtype
) -> dict[str, dict[str, Any]]:
    """Calls of the kind's operator that stand for those of steps of so many requests, on a layer's own
    inputs, as choose_kernels takes them. sglang's pools are not there yet when a spec is built, and a kernel
    is picked by sizes of them that are not the server's (evaluated_sizes), so the pools here are zeros of
    those sizes, never sglang's. The rows are those a graph is padded with: a context of one token, in slot 0.
    """
    operator, text = LAYER_OPERATORS[kind], hf_config.text_config
    inputs = cast(dict[str, Tensor], operator.definition.inputs)  # none of a layer's is a scalar
    device, ssm = own["o_scale"].device, mamba2_state_dtype(text).temporal
    dtypes = {"ssm_state": ssm, "ssm_window": ssm, "key_cache": kv, "value_cache": kv}
    tokens = 1 if kind == "qsa_layer" else VERIFY_ROWS
    history, ratio = text.linear_conv_kernel_dim - 1, text.indexer_compress_ratio
    sizes = evaluated_sizes(operator, device)
    for name, value in own.items():
        sizes |= {axis.name: size for axis, size in zip(inputs[name].shape, value.shape, strict=True)}
    sizes |= {
        "tokens": tokens,
        "history": history,
        "window": history - 1 + tokens,
        "key_dim": text.linear_key_head_dim,
        "kv_heads": text.num_key_value_heads,
        "position_axes": 3,
        "rotary": int(text.head_dim * text.partial_rotary_factor),
        "block_tokens": ratio,
        "page_blocks": get_schedule().page_size // ratio,
        "selected": text.indexer_budget + ratio - 1,
    }

    def zeros(name: str, count: int = 0) -> torch.Tensor:
        of_step = sizes | {"requests": count, "rows": count * tokens}
        shape = [of_step.get(axis.name, STAND_IN_SIZE) for axis in inputs[name].shape]
        return torch.zeros(shape, dtype=dtypes.get(name, inputs[name].dtypes[0]), device=device)

    of_steps = [
        name for name, arg in inputs.items() if {axis.name for axis in arg.shape} & {"rows", "requests"}
    ]
    pools = {name: zeros(name) for name in inputs if name not in own and name not in of_steps}
    calls = {}
    for count in requests:
        call = own | pools | {name: zeros(name, count) for name in of_steps}
        if "sequence_lengths" in call:
            call["sequence_lengths"].fill_(1)
        calls[f"{count * tokens} rows"] = call
    return calls


# ---- A step ----


class MonoRunner:
    """What sglang runs a step it routes here with: the step of Qwen4ExpForConditionalGeneration.forward and
    of what it calls in turn (Qwen3VLForConditionalGeneration.forward, general_mm_embed_routine,
    Qwen4ExpVLModel.forward and Qwen4ExpModel.forward), as sglang 1.0.0 and 1.0.1 have them, without the
    branches no server of this spec takes:
    - pipeline, context and expert parallelism, DP attention, two-batch overlap, LoRA: not among
      SPEC.features, so sglang refuses to start with any;
    - a decode step, a step with images, an idle step: sglang routes the verify steps of SERVED_ROWS alone
      here, and images are embedded in extend steps;
    - the hidden states of layers for a draft model that reads them (DFlash), the recorder of the experts'
      distribution: config_disable_reasons and SPEC.requires refuse them.
    The asserts are of these.

    A kind of layer's kernels are picked when this is built, on stand-in calls of its first layer, as its
    layers' calls are alike but for their weights. The norms sglang hands from a layer to the next
    (hc_norms) are not needed: a kernel normalizes the streams itself, and so does the last mixer when it is
    given none.
    """

    def __init__(self, model: Any, hf_config: Any, widths: tuple[int, ...]) -> None:
        self._model = model
        self._backbone = backbone = model.model
        assert (backbone.start_layer, backbone.end_layer) == (0, len(backbone.layers))
        self._kinds = [layer_kind(layer) for layer in backbone.layers]
        self._weights = [
            layer_weights(layer, kind) for layer, kind in zip(backbone.layers, self._kinds, strict=True)
        ]
        requests, kv = [rows // VERIFY_ROWS for rows in widths], kv_dtype(model, is_draft=False)
        self._kernels = {
            kind: choose_kernels(
                LAYER_OPERATORS[kind],
                stand_in_calls(kind, self._weights[self._kinds.index(kind)], requests, hf_config, kv),
            )
            for kind in dict.fromkeys(self._kinds)
        }

    @torch.no_grad()
    def forward(
        self,
        plan: Plan,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        get_embedding: bool = False,
        pp_proxy_tensors: Any = None,
    ) -> Any:
        """As the model's forward, whose parameters these are after plan."""
        model, backbone, key = self._model, self._backbone, plan.key
        assert (key.forward_mode, key.tokens_per_request) == ("target_verify", VERIFY_ROWS)
        assert pp_proxy_tensors is None and not get_embedding
        assert forward_batch.input_embeds is None and not model.capture_aux_hidden_states
        if model.is_mrope_enabled:
            positions = forward_batch.mrope_positions
        streams = self._run_layers(input_ids, positions, forward_batch)
        hidden_states = backbone.hyper_connection_mixer.mix(streams)[0]
        output = model.logits_processor(input_ids, hidden_states, model.lm_head, forward_batch, None)
        output.hidden_states = streams  # what the draft model reads
        return output

    def _run_layers(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch: Any) -> Any:
        """As Qwen4ExpModel.forward up to the last mixer: the token embedding in each stream, then the
        layers in turn. The PLE of a layer is fetched while the layer before runs, and added to the streams
        the layer is given.
        """
        backbone = self._backbone
        streams = backbone.embed_tokens(input_ids).repeat(1, backbone.hc_count)
        ple_batch = _prepare_ple_batch(
            input_ids=input_ids,
            forward_batch=forward_batch,
            ngram_size=backbone.ple_ngram_size,
            ngram_eos_token_id=backbone.ple_ngram_eos_token_id,
        )
        step = index_step(backbone.layers[self._kinds.index("qsa_index_layer")].layer_id, forward_batch)
        ples = [layer.ple for layer in backbone.layers]
        for index, (ple, following) in enumerate(zip(ples, [*ples[1:], None], strict=True)):
            if following is not None:
                following.start_prefetch(batch=ple_batch, forward_batch=forward_batch)
            if ple is not None:
                streams = streams + ple(streams, forward_batch, ple_batch)
            streams = self._run_layer(index, positions, streams, forward_batch, step)
        _commit_ple_batch(batch=ple_batch, forward_batch=forward_batch)
        return streams

    def _layer_call(
        self, index: int, positions: torch.Tensor, streams: torch.Tensor, forward_batch: Any, step: Any
    ) -> dict[str, Any]:
        """A layer's call of its kernel in a step, on sglang's tensors of the step."""
        layer = self._backbone.layers[index]
        if self._kinds[index] == "gdn_layer":
            state = gdn_state(layer, forward_batch)
        else:
            state = attention_state(layer, positions, forward_batch, step) | index_state(layer, step)
        return self._weights[index] | state | {"hidden_states": streams}

    def _run_layer(
        self, index: int, positions: torch.Tensor, streams: torch.Tensor, forward_batch: Any, step: Any
    ) -> torch.Tensor:
        """The streams a layer leaves of those it is given. The blocks a sparse layer selected are its own."""
        call = self._layer_call(index, positions, streams, forward_batch, step)
        out = self._kernels[self._kinds[index]](**call)(**call)
        return out[0] if isinstance(out, tuple) else out


# ---- What sglang reads when a server starts ----


def _build(model: Any, hf_config: Any, context: BuildContext) -> MonoRunner:
    if is_checking():
        # here, not above: check.py imports this module
        from aklr.plugins.sglang.monokernels.qwen38_flash_next.check import CheckedMonoRunner

        return CheckedMonoRunner(model, hf_config, context.widths)
    return MonoRunner(model, hf_config, context.widths)


def config_disable_reasons(cfg: Any, hf_config: Any) -> list[str]:
    """Why AKLR's kernels cannot run the steps of a server of these arguments: sglang then refuses to start,
    telling this.
    """
    reasons = conflict_reasons(hf_config)
    # sglang resolves NEXTN to EAGLE
    if (cfg.speculative_algorithm or "").upper() not in ("NEXTN", "EAGLE"):
        reasons.append(
            "AKLR's kernels of Qwen3.8's layers run NEXTN's verify steps alone, the steps they were compared"
            " with sglang's layers in (--speculative-algorithm NEXTN)"
        )
    if cfg.enable_linear_replayssm or cfg.enable_linear_replayssm_spec:
        reasons.append(
            "--enable-linear-replayssm-spec (or --enable-linear-replayssm) is on, and with it sglang keeps no"
            " state of a GDN layer after each draft token, which AKLR's kernels write: start the server"
            " without it"
        )
    graphs = cfg.cuda_graph_config
    if graphs is not None and graphs.decode.backend == Backend.BREAKABLE:
        reasons.append(
            "--cuda-graph-backend-decode breakable: sglang then runs the per-layer embedding between parts of"
            " a step's graph, and AKLR runs a step as one graph: leave it at full"
        )
    text = hf_config.text_config
    return reasons + [
        f"the model's {name} is {getattr(text, name, None)!r}, and AKLR's kernels of Qwen3.8's layers compute"
        f" {value!r}"
        for name, value in MODEL_CONFIG.items()
        if getattr(text, name, None) != value
    ]


def _is_per_token_fp8(linear: Any) -> bool:
    """Whether a linear is Quark's fp8, with a scale an output of its weight and one a token of its input."""
    scheme: Any = getattr(linear, "scheme", None)
    return (
        type(scheme).__name__ == "QuarkW8A8Fp8"
        and scheme.per_token
        and scheme.weight_qscheme == "per_channel"
        and getattr(linear, "bias", None) is None
    )


def layer_reasons(layer: Any) -> list[str]:
    """Why a layer, as sglang loaded it, is not what its kernel computes."""
    kind, moe = layer_kind(layer), layer.mlp
    scheme: Any = getattr(moe.experts, "scheme", None)
    backend = moe.experts.runner_backend
    checks = [
        (
            _is_per_token_fp8(attrgetter(name)(layer)),
            f"its {name} is not Quark's fp8 with a scale an output and a scale a token",
        )
        for name in FP8_LINEARS[kind]
    ]
    checks += [
        (
            type(scheme).__name__ == "QuarkW4A4MXFp4MoE" and not scheme.static_input_scales,
            "its experts are not Quark's MXFP4 with inputs quantized to MXFP4 as they come",
        ),
        (backend is not None and backend.is_aiter(), f"its experts run on {backend}, not aiter"),
        (moe.num_fused_shared_experts == 1, "its shared expert is not merged into the routed ones"),
    ]
    if kind == "qsa_index_layer":
        rope = layer.rotary_emb
        checks.append(
            (
                tuple(getattr(rope, "mrope_section", None) or ()) == MROPE_SECTION
                and rope.mrope_interleaved
                and rope.is_neox_style,
                f"its rotary embedding is not interleaved mRoPE of sections {MROPE_SECTION}",
            )
        )
    return [why for holds, why in checks if not holds]


def model_disable_reasons(model: Any, hf_config: Any, copies: dict) -> list[str]:
    """Why AKLR's kernels cannot run the steps of the model, the target or the draft model, as sglang loaded
    it: sglang then refuses to start, telling this.
    """
    of_layers: dict[str, list[int]] = {}
    for index, layer in enumerate(model.model.layers):
        for why in layer_reasons(layer):
            of_layers.setdefault(why, []).append(index)
    return [
        (f"layer {of[0]}" if len(of) == 1 else f"{len(of)} layers, {of[0]} to {of[-1]}") + f": {why}"
        for why, of in of_layers.items()
    ]


# the most a layer's kernel may be off in what the layer adds to the streams, by the operators' criterion
NUMERICS = Numerics(
    kind=NumericsKind.TOLERANCE, bounds={"layer.added.rel": round(10 ** (-ADDED.min_db / 20), 3)}
)

SPEC = MonoSpec(
    name="aklr_qwen38_flash_next",
    devices={"gfx950": DeviceLimits(widths=SERVED_ROWS, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        server_args={
            # a verify step of one chain of three drafts
            "speculative_eagle_topk": frozenset({1}),
            "speculative_num_draft_tokens": frozenset({VERIFY_ROWS}),
            "speculative_adaptive": frozenset({False}),
            # aiter's fused MoE of all the experts, the shared one the last, in the checkpoint's order
            "disable_shared_experts_fusion": frozenset({False}),
            "moe_runner_backend": frozenset({"auto", "aiter"}),
            "enable_paged_experts": frozenset({False}),
            "enable_w4a4_mxfp4_megamoe": frozenset({False}),
            "init_expert_location": frozenset({"trivial"}),
            "expert_distribution_recorder_mode": frozenset({None}),
            # the KV slots of a step are those of the pool
            "enable_hisparse": frozenset({False}),
        },
        env={
            "SGLANG_USE_AITER": True,  # the weights are laid out for aiter
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    numerics=NUMERICS,
    model_disable_reasons=model_disable_reasons,
    build=_build,
    api_version=1,  # sglang's MONOKERNEL_API_VERSION
    config_disable_reasons=config_disable_reasons,
)
