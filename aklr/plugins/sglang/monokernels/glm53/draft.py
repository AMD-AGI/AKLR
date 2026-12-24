# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The mono kernel of GLM-5.3's draft model (NextN), which proposes the tokens the target's verify steps
check: after a verify step it runs a draft extend step, of that step's rows, then draft decode steps, a
row a request. sglang's mono-kernel entry hands a spec a server's verify steps alone, so none of the draft's.
So, as sgl-amd-mono does, the draft model's forward is wrapped when this is built: a draft extend step,
and a draft decode step that carries the draft extend step's top-k, of up to 16 rows (SERVED_ROWS), is run
here,
any other by the forward it wraps, sglang's own.

A step run here is sglang's forward of the draft model, part by part: the layer's input (the token
embedding, enorm, hnorm and eh_proj) and the layer, each by AKLR's kernel of it, the final norm, which is
sglang's own, and the logits by AKLR's kernel of the output layer. A step taken is never left to sglang's
own entry, layer or output layer: where a kernel is missing or cannot run, the server stops with an error
that tells why, most when it starts. With the check switch on (AKLR_PLUGIN_SGLANG_MONO_CHECK=1)
the steps are run
by check.py's CheckedDraftMonoRunner instead.
"""

import functools
from typing import Any

import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    BuildContext,
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)
from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

from aklr.core.logger import logger
from aklr.plugins.sglang.monokernels.glm53.choose import choose_kernels, is_checking
from aklr.plugins.sglang.monokernels.glm53.head.operator import Glm53Head
from aklr.plugins.sglang.monokernels.glm53.layers.reference import VERIFY_ROWS
from aklr.plugins.sglang.monokernels.glm53.nextn_entry.operator import Glm53NextnEntry
from aklr.plugins.sglang.monokernels.glm53.spec import (
    LAYER_OPERATORS,
    RESIDENT_BLOCKS,
    SERVED_ROWS,
    TP_SIZES,
    config_disable_reasons,
    index_inputs,
    kv_pool,
    layer_call,
    layer_weights,
    output_layer_disable_reasons,
    stand_in_calls,
)

# ---- A step ----


class DraftMonoRunner:
    """What runs the draft model's steps: DeepseekV3ForCausalLMNextN.forward and the
    DeepseekModelNextN.forward it calls, as sglang 1.0.0 has them (a test tells when they change), without
    the branches no step taken here runs:
    - an idle step, a step of multimodal embeddings: not taken (_supports_step);
    - an NPU's rotation of the hidden states, a ReplicatedLinear eh_proj (a quark checkpoint's): sglang
      refuses to start with either (model_disable_reasons).

    The layer's input, the layer and the logits are computed by the kernel picked for them when this is
    built, for each number of rows a step taken has. sglang gives the draft model the target's embedding
    table and LM head after this is built, so a step's call reads the model's own then.

    The layer is the target's kind of layer by the step: in a draft extend step, four rows a request as a
    verify step, it selects its top-k with its indexer, as a moe_index_layer; in a draft decode step, a
    row a request, it attends the top-k the step carries, what the draft extend step before it selected,
    as a moe_layer. A draft decode step that carries none would select its own, a row a request, as no
    step the kernels were evaluated on: it is not taken. A layer's kernel takes the whole stream and gives
    it whole, the residual added, as sglang's own layer does not.

    Two things of sglang's are changed when this is built, as sgl-amd-mono does: the model's forward is
    wrapped, and its logits processor's _get_logits is replaced: in a step run here it gives the kernel's
    logits of the rows the processor asks for, in any other sglang's own.
    """

    def __init__(self, model: Any, rows: tuple[int, ...]) -> None:
        self._model = model
        nextn = model.model
        assert nextn.enorm.variance_epsilon == nextn.hnorm.variance_epsilon
        weight = nextn.eh_proj.weight
        steps = {
            f"{count} rows": (
                torch.zeros(count, dtype=torch.int64, device=weight.device),
                torch.zeros(count, weight.shape[0], dtype=torch.bfloat16, device=weight.device),
            )
            for count in rows
        }
        self._entry_kernel = choose_kernels(
            Glm53NextnEntry, {name: self._entry_call(*of) for name, of in steps.items()}
        )
        self._head_kernel = choose_kernels(
            Glm53Head, {name: self._head_call(hidden_states) for name, (_, hidden_states) in steps.items()}
        )
        decoder = nextn.decoder
        self._layer_id = decoder.self_attn.attn_mqa.layer_id  # its number in the draft model's KV pool
        self._layer_weights = {of: layer_weights(decoder, of) for of in ("moe_index_layer", "moe_layer")}
        steps_of = {
            "moe_index_layer": tuple(count for count in rows if count % VERIFY_ROWS == 0),
            "moe_layer": rows,
        }
        self._layer_kernels = {
            of: choose_kernels(LAYER_OPERATORS[of], stand_in_calls(LAYER_OPERATORS[of], steps_of[of], own))
            for of, own in self._layer_weights.items()
        }
        self._max_rows = max(rows)
        self._logged_steps: set[tuple[str, int]] = set()  # the steps run here so far: their mode and rows
        self._in_step = False
        processor = model.logits_processor
        self._sglang_get_logits = processor._get_logits
        processor._get_logits = self._get_logits
        self._sglang_forward = own = model.forward

        # sglang's graph runners read the parameters of the forward this wraps
        @functools.wraps(own)
        def forward(*given: Any, **named: Any) -> Any:
            return self._route(*given, **named)

        model.forward = forward
        logger.info(
            "GLM-5.3's draft model: draft extend steps, and draft decode steps that carry a top-k, of up to"
            " %d rows run AKLR's kernels of its layer's input, of its layer and of its output layer; any"
            " other step runs sglang's own forward",
            self._max_rows,
            rank=0,
        )

    def forward(self, plan: Any, *given: Any, **named: Any) -> Any:
        """A step sglang routes here is one of the target's shape, which no draft model runs: sglang's own
        forward.
        """
        return self._sglang_forward(*given, **named)

    def _entry_call(self, input_ids: torch.Tensor, hidden_states: torch.Tensor) -> dict[str, Any]:
        nextn = self._model.model
        return {
            "input_ids": input_ids,
            "hidden_states": hidden_states,
            "embed_weight": nextn.embed_tokens.weight,  # this rank's rows of the table
            "enorm_weight": nextn.enorm.weight,
            "hnorm_weight": nextn.hnorm.weight,
            "eh_proj_weight": nextn.eh_proj.weight,
            "eps": nextn.enorm.variance_epsilon,
        }

    def _head_call(self, hidden_states: torch.Tensor) -> dict[str, Any]:
        return {"hidden_states": hidden_states, "lm_head_weight": self._model.lm_head.weight}

    def _supports_step(self, forward_batch: Any) -> bool:
        """Whether a step is run here: by what is the same at every step of its CUDA graph."""
        mode, rows = forward_batch.forward_mode, forward_batch.input_ids.shape[0]
        if not 1 <= rows <= self._max_rows or forward_batch.mm_input_embeds is not None:
            return False
        if mode.is_draft_extend_v2():
            return rows == forward_batch.batch_size * VERIFY_ROWS
        if not (mode.is_decode() and rows == forward_batch.batch_size):
            return False
        return forward_batch.reuse_dsa_topk_indices and forward_batch.spec_info.dsa_topk_indices is not None

    def _route(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        pp_proxy_tensors: Any = None,
    ) -> Any:
        """In place of the model's forward, whose parameters these are."""
        if not self._supports_step(forward_batch):
            return self._sglang_forward(input_ids, positions, forward_batch, pp_proxy_tensors)
        assert pp_proxy_tensors is None
        step = (forward_batch.forward_mode.name, input_ids.shape[0])
        if step not in self._logged_steps:
            self._logged_steps.add(step)
            logger.info("GLM-5.3's draft model: a %s step of %d rows runs AKLR's kernels", *step, rank=0)
        return self._run_step(input_ids, positions, forward_batch)

    @torch.no_grad()
    def _run_step(self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch: Any) -> Any:
        nextn = self._model.model
        hidden_states = self._layer_input(input_ids, forward_batch.spec_info.hidden_states)
        index_topk_share = IndexTopKShareState.from_mtp_carry(forward_batch)
        hidden_states, topk_indices = self._run_layer(
            positions, hidden_states, forward_batch, index_topk_share.topk_indices
        )
        hidden_states = residual_batch.final_norm(hidden_states, forward_batch, nextn.shared_head.norm)
        index_topk_share.update(topk_indices)
        index_topk_share.publish()
        self._in_step = True
        try:
            return self._model.logits_processor(input_ids, hidden_states, self._model.lm_head, forward_batch)
        finally:
            self._in_step = False

    def _layer_input(self, input_ids: torch.Tensor, previous: torch.Tensor) -> Any:
        """The decoder layer's input: of a step's tokens and each row's hidden state of the step before, the
        target's or the draft's.
        """
        call = self._entry_call(input_ids, previous)
        return self._entry_kernel(**call)(**call)

    def _layer_call(self, of: str, positions: torch.Tensor, hidden_states: Any, forward_batch: Any) -> Any:
        """The layer's call of its kernel as the kind of layer given, on the stream given, but for a top-k
        it is given.
        """
        index = None if of == "moe_layer" else index_inputs(forward_batch)
        call = layer_call(self._layer_weights[of], kv_pool(), self._layer_id, index, positions, forward_batch)
        return call | {"hidden_states": hidden_states}

    def _run_layer(
        self, positions: torch.Tensor, hidden_states: Any, forward_batch: Any, topk_indices: Any
    ) -> tuple[Any, Any]:
        """The layer's stream, whole, of the layer's input, and the top-k it attended: the one the step
        carries, or with none its own (a draft extend step's).
        """
        if topk_indices is None:
            call = self._layer_call("moe_index_layer", positions, hidden_states, forward_batch)
            hidden_states, topk_indices = self._layer_kernels["moe_index_layer"](**call)(**call)
        else:
            call = self._layer_call("moe_layer", positions, hidden_states, forward_batch)
            call["topk_indices"] = topk_indices
            hidden_states = self._layer_kernels["moe_layer"](**call)(**call)
        return residual_batch.set_written(hidden_states, forward_batch), topk_indices

    def _get_logits(
        self, hidden_states: Any, lm_head: Any, logits_metadata: Any, *rest: Any, **named: Any
    ) -> Any:
        """In place of the logits processor's _get_logits: the kernel's logits of the rows given in a step
        run here (of a draft extend step, a row a request), sglang's own in any other.
        """
        if not self._in_step:
            return self._sglang_get_logits(hidden_states, lm_head, logits_metadata, *rest, **named)
        if rest or named:
            raise RuntimeError(
                "AKLR's kernel of GLM-5.3's output layer gives the logits of hidden states, and sglang's"
                f" logits processor asks, in a draft step, for more: {[*rest, *named]}"
            )
        call = self._head_call(hidden_states)
        return self._head_kernel(**call)(**call)


# ---- What sglang reads when a server starts ----


def _build(model: Any, hf_config: Any, context: BuildContext) -> DraftMonoRunner:
    # every number of rows a draft step may have, not sglang's of the target's verify steps (context.widths)
    if is_checking():
        # here, not above: check.py imports this module
        from aklr.plugins.sglang.monokernels.glm53.check import CheckedDraftMonoRunner

        return CheckedDraftMonoRunner(model, SERVED_ROWS)
    return DraftMonoRunner(model, SERVED_ROWS)


def model_disable_reasons(model: Any, hf_config: Any, copies: dict) -> list[str]:
    """Why AKLR's kernels cannot run the steps of the draft model as sglang loaded it: sglang then refuses
    to start, telling this.
    """
    nextn, reasons = model.model, output_layer_disable_reasons(model)
    if not isinstance(nextn.eh_proj, torch.nn.Linear):
        reasons.append(
            "AKLR's kernel of the input of GLM-5.3's draft layer multiplies by eh_proj as a torch.nn.Linear"
            f" holds it, and this model's is a {type(nextn.eh_proj).__name__}"
        )
    if nextn.rot_weight is not None:
        reasons.append(
            "AKLR's kernel of the input of GLM-5.3's draft layer does not rotate the hidden states"
            " (rot_weight)"
        )
    return reasons


# the most a kernel may be from sglang's own, which sums in another order; the worst layer served was 0.24
NUMERICS = Numerics(
    kind=NumericsKind.TOLERANCE,
    bounds={"entry.out.max_abs": 0.02, "layer.out.rel": 0.35, "head.logits.rel": 0.01},
)

SPEC = MonoSpec(
    name="aklr_glm53_nextn",
    devices={"gfx950": DeviceLimits(widths=SERVED_ROWS, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(),
    numerics=NUMERICS,
    model_disable_reasons=model_disable_reasons,
    build=_build,
    api_version=1,  # sglang's MONOKERNEL_API_VERSION
    config_disable_reasons=config_disable_reasons,
)
