# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The mono kernel of Qwen3.8-Flash-Next's draft model (MTP), which proposes the tokens the target's verify
steps check. It has one layer, a sparse attention one. After a verify step it runs a draft extend step, of
that step's rows, then draft decode steps, a row a request. sglang's mono-kernel entry hands a spec a
server's verify steps alone, so none of the draft's. So, as sgl-amd-mono does, the draft model's forward is
wrapped when this is built: the draft extend steps and the draft decode steps of as many requests as the
target's served steps are run here, any other by the forward it wraps, sglang's own.

A step run here is sglang's forward of the draft model with the layer computed by AKLR's kernel; the fusion
of the token embedding with the hidden states, the last mixer and the logits processor are sglang's own. A
step taken is never left to sglang's own layer: where a kernel is missing or cannot run, the server stops
with an error that tells why, most when it starts. With the check switch on (AKLR_PLUGIN_SGLANG_MONO_CHECK=1)
the steps are run by check.py's CheckedDraftMonoRunner instead.
"""

import functools
from typing import Any

import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    BuildContext,
    DeviceLimits,
    Feature,
    MonoSpec,
    Requirements,
)
from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.model_executor.forward_context import get_attn_backend

from aklr.core.logger import logger
from aklr.plugins.sglang.monokernels.choose import choose_kernels, is_checking
from aklr.plugins.sglang.monokernels.qwen38_flash_next.layers.reference import VERIFY_ROWS
from aklr.plugins.sglang.monokernels.qwen38_flash_next.spec import (
    LAYER_OPERATORS,
    NUMERICS,
    RESIDENT_BLOCKS,
    SERVED_ROWS,
    TP_SIZES,
    attention_state,
    index_state,
    index_step,
    kv_dtype,
    layer_weights,
    model_disable_reasons,
    qsa_backend,
    stand_in_calls,
)

# ---- A step ----


class DraftMonoRunner:
    """What runs the draft model's steps: Qwen4ExpForCausalLMMTP.forward and the Qwen4ExpModel.forward it
    calls, as sglang 1.0.0 and 1.0.1 have them, without the branches no step taken here runs: an idle step, a
    step of multimodal embeddings (_supports_step).

    The layer is of a kind by the step. In a draft extend step it selects the blocks its rows attend, as a
    qsa_index_layer, and of each request's last accepted row they are kept for the steps after, by sglang's
    own code and where sglang keeps them. In a draft decode step it attends these, as a qsa_layer. With the
    selection not shared so (index_share_for_mtp_iteration) a draft decode step would select its own, a row a
    request, as no step the kernels were evaluated on: it is not taken.

    One thing of sglang's is changed when this is built, as sgl-amd-mono does: the model's forward is
    wrapped.
    """

    def __init__(self, model: Any, hf_config: Any, widths: tuple[int, ...]) -> None:
        self._model = model
        (self._layer,) = model.model.layers
        self._requests = tuple(rows // VERIFY_ROWS for rows in widths)
        self._weights = {kind: layer_weights(self._layer, kind) for kind in ("qsa_index_layer", "qsa_layer")}
        kv = kv_dtype(model, is_draft=True)
        self._kernels = {
            kind: choose_kernels(
                LAYER_OPERATORS[kind], stand_in_calls(kind, own, self._requests, hf_config, kv)
            )
            for kind, own in self._weights.items()
        }
        self._logged_steps: set[tuple[str, int]] = set()  # the steps run here so far: their mode and rows
        self._sglang_forward = own_forward = model.forward

        # sglang's graph runners read the parameters of the forward this wraps
        @functools.wraps(own_forward)
        def forward(*given: Any, **named: Any) -> Any:
            return self._route(*given, **named)

        model.forward = forward
        logger.info(
            "Qwen3.8-Flash-Next's draft model: draft extend steps, and draft decode steps that attend what a"
            " draft extend step selected, of %s requests run AKLR's kernels of its layer; any other step runs"
            " sglang's own forward",
            self._requests,
            rank=0,
        )

    def forward(self, plan: Any, *given: Any, **named: Any) -> Any:
        """A step sglang routes here is one of the target's shape, which no draft model runs: sglang's own
        forward.
        """
        return self._sglang_forward(*given, **named)

    def _supports_step(self, forward_batch: Any) -> bool:
        """Whether a step is run here: by what is the same at every step of its CUDA graph."""
        mode, rows, requests = (
            forward_batch.forward_mode,
            forward_batch.input_ids.shape[0],
            forward_batch.batch_size,
        )
        if requests not in self._requests or forward_batch.mm_input_embeds is not None:
            return False
        if mode.is_draft_extend_v2():
            return rows == requests * VERIFY_ROWS
        return rows == requests and qsa_backend().should_reuse_mtp_sparse_indices(forward_batch)

    def _route(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
        **named: Any,
    ) -> Any:
        """In place of the model's forward, whose parameters these are."""
        if input_embeds is not None or not self._supports_step(forward_batch):
            return self._sglang_forward(input_ids, positions, forward_batch, input_embeds, **named)
        step = (forward_batch.forward_mode.name, input_ids.shape[0])
        if step not in self._logged_steps:
            self._logged_steps.add(step)
            logger.info(
                "Qwen3.8-Flash-Next's draft model: a %s step of %d rows runs AKLR's kernel", *step, rank=0
            )
        return self._run_step(input_ids, positions, forward_batch)

    @torch.no_grad()
    def _run_step(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch: Any) -> Any:
        model, backbone = self._model, self._model.model
        embeds = backbone.embed_tokens(input_ids)
        streams = model._mtp_input_fusion(embeds, forward_batch.spec_info.hidden_states)
        streams = self._run_layer(positions, streams, forward_batch)
        hidden_states = backbone.hyper_connection_mixer.mix(streams)[0]
        output = model.logits_processor(input_ids, hidden_states, model.lm_head, forward_batch)
        model._set_hc_logits_hidden_states(output, streams, forward_batch)
        return output

    def _layer_call(
        self, positions: torch.Tensor, streams: torch.Tensor, forward_batch: Any
    ) -> tuple[str, dict[str, Any], Any]:
        """(the kind of layer this is in the step, its call of its kernel, what sglang prepared of the step
        for the index).
        """
        layer = self._layer
        if forward_batch.forward_mode.is_draft_extend_v2():
            kind, step = "qsa_index_layer", index_step(layer.layer_id, forward_batch)
            of_kind = index_state(layer, step)
        else:
            kind, step = (
                "qsa_layer",
                get_qsa_indexer_metadata(get_attn_backend(), layer.layer_id, forward_batch),
            )
            of_kind = {"token_indices": self._selected_tokens(step, forward_batch)}
        call = self._weights[kind] | attention_state(layer, positions, forward_batch, step) | of_kind
        return kind, call | {"hidden_states": streams}, step

    def _selected_tokens(self, step: Any, forward_batch: Any) -> torch.Tensor:
        """The tokens a request attends in a draft decode step: what the draft extend step before chose."""
        pool = step.token_to_kv_pool
        width = pool.qsa_token_topk + pool.qsa_compress_ratio - 1
        # sglang's own layer adds the tokens drafted since (lookup_mtp_sparse_indices), but 1.0.0 then loses
        # the newest of them; attending them all, as 1.0.1 does, was measured to get fewer drafts accepted
        captured = qsa_backend().megakernel_step_view(forward_batch).mtp_indices[0]
        return captured[:, :width].index_select(0, forward_batch.req_pool_indices)

    def _run_layer(self, positions: torch.Tensor, streams: torch.Tensor, forward_batch: Any) -> torch.Tensor:
        """The streams the layer leaves of those it is given."""
        kind, call, step = self._layer_call(positions, streams, forward_batch)
        out = self._kernels[kind](**call)(**call)
        if kind == "qsa_layer":
            return out
        streams, blocks = out
        backend, pool = qsa_backend(), step.token_to_kv_pool
        if backend.should_capture_mtp_sparse_indices(forward_batch):
            tokens = expand_qsa_block_indices(
                blocks,
                step.decode_logical_positions,
                step.sequence_lengths,
                pool.qsa_compress_ratio,
                pool.qsa_token_topk,
            )
            backend.capture_mtp_sparse_indices(tokens, forward_batch, self._layer.layer_id, metadata=step)
        return streams


# ---- What sglang reads when a server starts ----


def _build(model: Any, hf_config: Any, context: BuildContext) -> DraftMonoRunner:
    if is_checking():
        # here, not above: check.py imports this module
        from aklr.plugins.sglang.monokernels.qwen38_flash_next.check import CheckedDraftMonoRunner

        return CheckedDraftMonoRunner(model, hf_config, context.widths)
    return DraftMonoRunner(model, hf_config, context.widths)


SPEC = MonoSpec(
    name="aklr_qwen38_flash_next_mtp",
    devices={"gfx950": DeviceLimits(widths=SERVED_ROWS, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(),  # the target's were checked with the server's arguments
    numerics=NUMERICS,
    model_disable_reasons=model_disable_reasons,
    build=_build,
    api_version=1,  # sglang's MONOKERNEL_API_VERSION
)
