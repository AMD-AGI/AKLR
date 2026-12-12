# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4-Pro on gfx950: the monokernel spec (RFC #43949) for a routed DSpark verify step.

The routed step runs SGLang's own ``DeepseekV4ForCausalLM.forward``; the glue pieces (``glue/``) replace
its small kernels with fewer launches where they agree with SGLang's at their first eager call. Every
other step, and any setup the checks below refuse, runs SGLang's forward as it is.

The recipe this serves is the AgentX TP8 point: DSpark with 7 draft tokens, prefill context parallelism
(a verify step is not split over it, so a rank's decode work is TP8's), the unified fp8 KV cache, MXFP4
experts. V4-Pro shares its HF architecture with DeepSeek-V4.1-Flash (``family.py``): SGLang routes this member's
widths for a V4-Pro model."""

from __future__ import annotations

import importlib.util

try:
    from sglang.kernels.plugin_kernels.amd.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
        StepMetadata,
    )
except ModuleNotFoundError:  # SGLang before sgl-project/sglang#45389
    from sglang.srt.monokernels.spec import (
        DeviceLimits,
        Feature,
        MonoSpec,
        Numerics,
        NumericsKind,
        Requirements,
        StepMetadata,
    )

from aklr.plugins.sglang.monokernels.deepseek_v4_pro import HF_CONFIG

# a verify step's rows at most: 12 requests x 7 draft tokens (the batches the pieces were measured at; a piece
# with a lower limit of its own keeps SGLang's code above it)
MAX_ROWS = 84
TP_SIZE = 8
# every compressed layer's ratio: C4 (with an indexer) or C128
RATIOS = (4, 128)

# by file under sglang/ (tests/.../test_sglang_reads.py pins them on the installed SGLang)
SGLANG_READS = {
    # the routed forward finds the step's ForwardBatch third
    "srt/models/deepseek_v4.py": (
        "input_ids: torch.Tensor,\n        positions: torch.Tensor,\n        forward_batch: ForwardBatch,",
    ),
}

# the pieces that sum in another order than SGLang's kernels are at most 1 bf16 ulp off (each one's verdict checks
# it at start-up); the others are bitwise
NUMERICS = Numerics(
    NumericsKind.TOLERANCE,
    {
        "c4_gemm_cat.out.rel": 2**-8,
        "wo_b.out.rel": 2**-8,
        "hc_head.out.rel": 2**-8,
        "mhc.layer_input.rel": 2**-8,
        "mhc.mix.rel": 1e-4,
    },
)


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    """What ``SPEC.requires`` cannot state."""
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import is_unified_kv_triton

    reasons = []
    if not is_unified_kv_triton():
        reasons.append("needs the unified KV cache (SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton)")
    ratios = set(
        hf_config.compress_ratios[getattr(hf_config, "num_hash_layers", 0) : hf_config.num_hidden_layers]
    )
    if not ratios <= set(RATIOS):
        reasons.append(f"compress ratios {sorted(ratios)}: the pieces serve {list(RATIOS)}")
    if importlib.util.find_spec("aiter") is None:
        reasons.append("needs aiter")
    return reasons


class _Built:
    """A routed step: SGLang's forward, the glue acting inside it."""

    def __init__(self, lm):
        self.lm = lm

    def forward(self, plan, *args, **kwargs):
        from aklr.plugins.sglang.monokernels.deepseek_v4_pro import glue

        forward_batch = kwargs["forward_batch"] if "forward_batch" in kwargs else args[2]
        with glue.routed_step(forward_batch):
            return type(self.lm).forward(self.lm, *args, **kwargs)


def _build(model, hf_config, ctx) -> _Built:
    from aklr.plugins.sglang.monokernels.deepseek_v4_pro import glue

    glue.install(model)
    return _Built(model)


SPEC = MonoSpec(
    name="deepseek_v4_aklr",
    devices={
        "gfx950": DeviceLimits(widths=tuple(range(1, MAX_ROWS + 1)), tp_sizes=(TP_SIZE,), resident_blocks=256)
    },
    # prefill context parallelism leaves a verify step unsplit (each rank runs TP8's decode work)
    # KV offload (HiCache) moves prefixes between host and device around extends; the pieces act on decode
    # steps over device KV only
    features=frozenset({Feature.SPECULATIVE_DECODING, Feature.CONTEXT_PARALLEL, Feature.KV_OFFLOAD}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"dsv4"}),
        server_args={
            "kv_cache_dtype": frozenset({"fp8_e4m3"}),
            "moe_runner_backend": frozenset({"auto", "aiter"}),
            "speculative_algorithm": frozenset({None, "DSPARK"}),
            "expert_distribution_recorder_mode": frozenset({None}),
        },
        hf_config={**HF_CONFIG, "model_type": "deepseek_v4"},
        env={
            "SGLANG_DSV4_UNIFIED_KV_FP8": True,
            # benchmark routing overrides would bypass the router the pieces fuse
            "SGLANG_SIMULATE_UNIFORM_EXPERTS": False,
            "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": False,
        },
    ),
    numerics=NUMERICS,
    # the attention's heads are all a rank's at load (prefill CP) and TP8's in decode (--enable-cp-decode-attn-tp)
    model_disable_reasons=lambda model, hf_config, copies: [],
    build=_build,
    api_version=1,  # SGLang's MONOKERNEL_API_VERSION
    config_disable_reasons=_config_disable_reasons,
    # V4-Pro has no ratio-1/2 index sources: SGLang builds no low-ratio schedule for it
    unread_metadata=frozenset({StepMetadata.LOW_RATIO_DECODE_SCHEDULE}),
)
