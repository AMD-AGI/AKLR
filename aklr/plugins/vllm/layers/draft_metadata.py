# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""No attention metadata for a DSpark drafter's layers in the target's step.

vLLM 0.35's model runner builds one ``AttentionGroup`` for each backend and KV cache spec of every KV cache group,
the drafter's layers among them (``init_attn_backend`` without ``active_layer_names``), and every step builds each
group's metadata. The drafter's forward reads the runner's only where its backend can update draft decode metadata in
place; where it cannot (``supports_draft_decode_metadata_update``, ROCm's AITER MLA), the speculator builds its own
from its own groups, and nothing reads the runner's. For AITER MLA each such build is some 15 eager launches, one of
them ``get_mla_metadata``: about 0.1 ms of a Kimi-K3 verify step at TP8.

The route wraps ``init_attn_backend`` as the runner calls it (the speculator's call of it is its own binding): under
DSpark, each group whose layers are all the drafter's, of the ROCm AITER MLA backend with no in-place update, loses its
metadata builders. vLLM itself leaves a drafter's groups like that under ``prefill_context_kv_only``
(``no_attn_metadata_layer_names``): no step and no capture builds them, and the step's metadata has no entry for their
layers, so a reader of one would stop on a ``KeyError`` rather than read a wrong value. Building the entry at its first
read instead would be wrong: a step's metadata is built from buffers that later parts of the step rewrite.
``AKLR_DISABLE=vllm_dspark_draft_metadata@1.0`` turns the route off (it has no contract: the id names it for that
alone)."""

from __future__ import annotations

import logging

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["ROUTE_ID", "drop_draft_builders"]
_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the route by
ROUTE_ID = "vllm_dspark_draft_metadata@1.0"
_BACKEND = "ROCM_AITER_MLA"


def _layers(groups) -> str:
    return ", ".join(f"{len(g.layer_names)} layers {g.layer_names[0]} .. {g.layer_names[-1]}" for g in groups)


def drop_draft_builders(attn_groups, vllm_config, draft_layer_names) -> list:
    """Removes the metadata builders of the drafter's groups among the runner's ``attn_groups`` where nothing reads
    their metadata, as the module's docstring says; the groups taken. Every other group, and every other case, is left
    as vLLM made it."""
    speculative = getattr(vllm_config, "speculative_config", None)
    if not draft_layer_names or speculative is None or getattr(speculative, "method", None) != "dspark":
        return []
    drafters, others = [], []
    for group in (group for groups in attn_groups for group in groups):
        names = set(group.layer_names)
        if names <= set(draft_layer_names):
            drafters.append(group)
        elif names & set(draft_layer_names):
            _LOGGER.warning(
                "aklr draft-layer attention metadata: a group mixes target and draft layers; left to vLLM"
            )
            return []
        else:
            others.append(group)
    taken = [
        group for group in drafters
        if group.backend.get_name() == _BACKEND
        # a group without a builder has no metadata, and no builder to ask
        and group.metadata_builders and not group.supports_draft_decode_metadata_update
    ]  # fmt: skip
    if not taken or not others:
        return []
    for group in taken:
        group.metadata_builders = []
    # every group by backend and layers, once: what the step stops building, and what it still builds
    _LOGGER.warning(
        "aklr no draft-layer attention metadata in the target's step: %s; built every step as vLLM does: %s",
        "; ".join(f"{g.backend.get_name()} {_layers([g])}" for g in taken),
        "; ".join(f"{g.backend.get_name()} {_layers([g])}" for g in others + drafters if g.metadata_builders),
    )
    return taken


@vllm_route(
    "vllm.v1.worker.gpu.model_runner.GPUModelRunner.initialize_kv_cache",
    "vllm.v1.worker.gpu.model_runner.init_attn_backend",
    versions=("0.35.0",),
)
def _init_attn_backend(
    kv_cache_config,
    vllm_config,
    device,
    active_layer_names=None,
    draft_layer_names=None,
    kernel_block_sizes=None,
    no_attn_metadata_layer_names=(),
):
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    made = original(_init_attn_backend)(
        kv_cache_config,
        vllm_config,
        device,
        active_layer_names,
        draft_layer_names,
        kernel_block_sizes,
        no_attn_metadata_layer_names,
    )
    drop_draft_builders(made[0], vllm_config, draft_layer_names)
    return made
