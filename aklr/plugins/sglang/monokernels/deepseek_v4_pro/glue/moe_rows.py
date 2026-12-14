# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE backend by row count. At 35 rows (5 requests x 7 draft tokens) aiter's own ``fused_moe`` runs a layer
~23 us faster than AKLR's with cold weights (every layer's experts read from HBM, as in the 61-layer model; AKLR's
speedup there was measured warm): AKLR's provider declines those calls. Other row counts keep the provider's choice.
Same kernels as SGLang's own path."""

from __future__ import annotations

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import route, routed

AITER_ROWS = frozenset({35})

SGLANG_READS = {
    # the runner imports aiter's fused_moe at each call (so routing aiter's attribute reaches it), by keyword
    "srt/layers/moe/moe_runner/aiter.py": (
        "from aiter.fused_moe import fused_moe",
        "hidden_states=runner_input.hidden_states,",
    ),
}


def _fused_moe(orig, *args, **kwargs):
    hidden_states = kwargs.get("hidden_states")
    if routed() and hidden_states is not None and hidden_states.shape[0] in AITER_ROWS:
        from aklr.plugins.aiter.provider import declining

        with declining():
            return orig(*args, **kwargs)
    return orig(*args, **kwargs)


def install() -> None:
    import aiter.fused_moe

    route(aiter.fused_moe, "fused_moe", _fused_moe)
