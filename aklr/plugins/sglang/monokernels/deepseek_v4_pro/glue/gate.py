# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE router of a verify step (sqrtsoftplus top-k over 384 experts with the correction bias) and the
shared-expert columns as one launch (``gfx950/gate_append.cuh``), where SGLang runs aiter's topk_gating and then
appends the shared columns (and AKLR's router op has no kernel for the verify row counts). The routed part is
aiter's kernel op for op: bitwise, checked at the first eager call."""

from __future__ import annotations

import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import agreed, differs, load, refused, route, routed

NAME = "gate"
EXPERTS = 384

SGLANG_READS = {
    # aiter's gate selects the routed experts only; the shared columns are appended after it
    "srt/layers/moe/topk.py": (
        "    if _use_aiter or has_per_rank_fused_shared_slots(num_shared_topk_slots):\n"
        "        top_k_for_gate = num_routed_topk",
        "def capture_routed_experts_if_allowed(",
        "class StandardTopKOutput(",
    ),
}


def _ours(router_logits, config, num_token_non_padded):
    n_shared = config.num_shared_topk_slots
    m = router_logits.shape[0]
    weights = torch.empty((m, config.top_k), dtype=torch.float32, device=router_logits.device)
    ids = torch.empty((m, config.top_k), dtype=torch.int32, device=router_logits.device)
    rows = num_token_non_padded.reshape(-1) if num_token_non_padded is not None else ids.new_empty(0)
    shared = config.fused_shared_experts_scaling_factor
    load("gate_append.cuh", "Dsv4GateAppendKernel::run").run(
        router_logits, config.correction_bias, weights, ids, rows, int(config.top_k - n_shared), EXPERTS,
        float(1.0 if shared is None else shared), float(config.routed_scaling_factor), bool(config.renormalize),
    )  # fmt: skip
    return weights, ids


def _select_experts(orig, hidden_states, router_logits, topk_config, **kwargs):
    from sglang.srt.layers.moe import topk as sglang_topk

    from aklr.plugins.sglang.layers.moe_topk.api import _falls_back

    num_token_non_padded = kwargs.get("num_token_non_padded")
    if (
        not routed()
        or refused(NAME)
        # as AKLR's router op: what SGLang computes other than aiter's gate and the global append
        or any(
            kwargs.get(k) is not None
            for k in ("expert_location_dispatch_info", "dynamic_expert_bias", "router_logits_partials")
        )
        or _falls_back(sglang_topk, topk_config, num_token_non_padded)
    ):
        return orig(hidden_states, router_logits, topk_config, **kwargs)

    def why():
        want = orig(hidden_states, router_logits, topk_config, **kwargs)
        return differs(
            (want.topk_weights, want.topk_ids.to(torch.int32)),
            _ours(router_logits, topk_config, num_token_non_padded),
            NAME,
        )

    if not agreed(NAME, why):
        return orig(hidden_states, router_logits, topk_config, **kwargs)
    weights, ids = _ours(router_logits, topk_config, num_token_non_padded)
    # SGLang hands its capturer and recorder the routed columns
    routed_ids = ids[:, : -topk_config.num_shared_topk_slots]
    sglang_topk.capture_routed_experts_if_allowed(topk_config, kwargs.get("layer_id"), routed_ids)
    sglang_topk.get_global_expert_distribution_recorder().on_select_experts(topk_ids=routed_ids)
    return sglang_topk.StandardTopKOutput(weights, ids, router_logits)


def install() -> None:
    from sglang.srt.layers.moe import topk

    route(topk, "select_experts", _select_experts)
