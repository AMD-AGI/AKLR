# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's draft model (DSpark), which sglang loads as a model of its own: a draft step, a
block of BLOCK_ROWS rows a request, is routed here as a verify step of so many rows is, and run as sglang's
own forward runs it. Its three layers are computed by AKLR's kernel of a layer that attends its window
alone, the one of the target's first two layers, its token embedding by the target's kernel too. The last
norm, the logits and the Markov head that samples the drafts are sglang's own.
"""

from typing import Any

import torch
from sglang.kernels.plugin_kernels.amd.spec import (
    BuildContext,
    DeviceLimits,
    Feature,
    MonoSpec,
    Plan,
    Requirements,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.runtime_context import get_parallel

from aklr.plugins.sglang.monokernels.choose import choose_kernels, is_checking
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.embed.operator import DeepseekV41Embed
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.final.operator import DeepseekV41Final
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.spec import (
    LAYER_OPERATORS,
    MODEL_CONFIG,
    NUMERICS,
    RESIDENT_BLOCKS,
    TP_SIZES,
    StreamState,
    StreamStateMaker,
    embed_calls,
    final_calls,
    layer_weights,
    layers_disable_reasons,
    stand_in_calls,
    window_inputs,
)

BLOCK_ROWS = 5  # the rows a request has in a draft step: the anchor and four masks
SERVED_ROWS = (5, 10)  # the rows of a step sglang is told to hand over: 1 and 2 requests
WINDOW_WIDTH = 192  # window slots listed a row: the 128 of its context, then the block's
LAYER_KIND = "window_layer"


class DraftMonoRunner:
    """What sglang runs the draft model's steps with: the step of DeepseekV4ForCausalLMDSpark.forward, as
    sglang 1.0.0 has it.
    """

    def __init__(self, model: Any, hf_config: Any, widths: tuple[int, ...]) -> None:
        self._model = model
        self._layers = list(model.stages)
        self._weights = [
            layer_weights(layer, LAYER_KIND, hf_config.dspark_num_experts_per_tok) for layer in self._layers
        ]
        norm = self._layers[0].input_layernorm.weight
        self._state_maker = StreamStateMaker(max(widths), len(norm), norm.device)
        calls = stand_in_calls(LAYER_KIND, self._weights[0], widths, WINDOW_WIDTH)
        self._kernels = choose_kernels(LAYER_OPERATORS[LAYER_KIND], calls)
        # sglang gives the model the target's embedding after this is built: one of its form stands for it
        vocab_rows = hf_config.vocab_size // get_parallel().tp_size
        embed_weight = torch.zeros(vocab_rows, len(norm), dtype=torch.bfloat16, device=norm.device)
        self._embed_kernels = choose_kernels(DeepseekV41Embed, embed_calls(embed_weight, widths))
        self._final_kernels = choose_kernels(DeepseekV41Final, final_calls(self._state_maker, None, widths))

    @torch.no_grad()
    def forward(
        self,
        plan: Plan,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: Any = None,
    ) -> Any:
        """As the model's forward, whose parameters these are after plan."""
        assert input_embeds is None and not get_embedding and pp_proxy_tensors is None
        stream = self._state_maker.from_residual(self._embed(input_ids))
        for index in range(len(self._layers)):
            stream = self._run_layer(index, stream, positions, forward_batch)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=self._final(stream))

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The residual streams the first layer is given."""
        call = self._embed_call(input_ids)
        return self._embed_kernels(**call)(**call)

    def _embed_call(self, input_ids: torch.Tensor) -> dict[str, Any]:
        # detached: without the marks sglang leaves on the weight, as what stood for it when this was built
        return {"input_ids": input_ids, "embed_weight": self._model.embed_tokens.weight.detach()}

    def _final(self, stream: StreamState) -> torch.Tensor:
        """The streams the last layer leaves as one, which sglang norms where it samples the drafts."""
        call = stream._asdict() | {"norm_weight": None}
        return self._final_kernels(**call)(**call)[0]

    def _layer_call(
        self, index: int, stream: StreamState, positions: torch.Tensor, forward_batch: Any
    ) -> dict[str, Any]:
        """A layer's call of its kernel in a step, on sglang's tensors of the step."""
        layer_id = self._layers[index].self_attn.layer_id
        return self._weights[index] | stream._asdict() | window_inputs(layer_id, positions, forward_batch)

    def _run_layer(
        self, index: int, stream: StreamState, positions: torch.Tensor, forward_batch: Any
    ) -> StreamState:
        """What a layer leaves of the stream it is given."""
        call = self._layer_call(index, stream, positions, forward_batch)
        return StreamState(*self._kernels(**call)(**call))


# ---- What sglang reads when a server starts ----


def _build(model: Any, hf_config: Any, context: BuildContext) -> DraftMonoRunner:
    if is_checking():
        # here, not above: check.py imports this module
        from aklr.plugins.sglang.monokernels.deepseek_v41_flash.check import CheckedDraftMonoRunner

        return CheckedDraftMonoRunner(model, hf_config, context.widths)
    return DraftMonoRunner(model, hf_config, context.widths)


def model_disable_reasons(model: Any, hf_config: Any, copies: dict) -> list[str]:
    """Why AKLR's kernels cannot run the draft model's steps as sglang loaded it: sglang then refuses to
    start, telling this. The server's arguments were checked with the target.
    """
    reasons = layers_disable_reasons(list(model.stages))
    if model.gamma != BLOCK_ROWS or not model.sample_from_anchor:
        reasons.append(
            f"a draft step has {model.gamma} rows a request, and AKLR's kernels take {BLOCK_ROWS}, the anchor"
            f" among them (--speculative-dspark-block-size {BLOCK_ROWS})"
        )
    return reasons


SPEC = MonoSpec(
    name="aklr_deepseek_v41_flash_dspark",
    devices={"gfx950": DeviceLimits(widths=SERVED_ROWS, tp_sizes=TP_SIZES, resident_blocks=RESIDENT_BLOCKS)},
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(hf_config=MODEL_CONFIG | {"model_type": "deepseek_v41"}),
    numerics=NUMERICS,
    model_disable_reasons=model_disable_reasons,
    build=_build,
    api_version=1,  # sglang's MONOKERNEL_API_VERSION
    tokens_per_request=lambda model: BLOCK_ROWS,
)
