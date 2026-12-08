# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4-Pro's DSpark draft: SGLang's own forward, with the glue's draft pieces acting in it
(``glue/draft.py``). The draft shares its architecture with DeepSeek-V4.1-Flash's, whose spec has kernels for
it (``family.py``)."""

from __future__ import annotations

try:
    from sglang.kernels.plugin_kernels.amd.spec import Feature, MonoSpec, Requirements
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import Feature, MonoSpec, Requirements

from aklr.plugins.sglang.monokernels.deepseek_v4_pro import spec as target


def _tokens_per_request(model) -> int:
    """A draft block's rows a request: gamma, or gamma + 1 without the anchor (as SGLang's draft steps)."""
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative.dspark_components.dspark_config import dspark_gamma_from_num_draft_tokens

    gamma = dspark_gamma_from_num_draft_tokens(int(get_spec().speculative_num_draft_tokens))
    return gamma if model.sample_from_anchor else gamma + 1


class _Built:
    def __init__(self, model):
        self.model = model

    def forward(self, plan, *args, **kwargs):
        from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue.draft import drafting

        with drafting():
            return type(self.model).forward(self.model, *args, **kwargs)


SPEC = MonoSpec(
    name="deepseek_v4_dspark_draft_aklr",
    devices=target.SPEC.devices,
    features=frozenset({Feature.SPECULATIVE_DECODING, Feature.CONTEXT_PARALLEL, Feature.KV_OFFLOAD}),
    requires=Requirements(attention_backends=target.SPEC.requires.attention_backends),
    numerics=target.NUMERICS,
    model_disable_reasons=lambda model, hf_config, copies: [],
    build=lambda model, hf_config, ctx: _Built(model),
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    tokens_per_request=_tokens_per_request,
)
