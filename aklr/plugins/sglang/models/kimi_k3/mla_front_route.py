# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 MLA layers under decode context parallelism, inside post_attn_route's routed steps: their front as one
launch (kimik3_mla_front). A layer's attention-residual read, latent projections, packed query, KV write rows and
output gate are the launch; SGLang's DCP target verify runs on them.

It serves one request's verify step (8 rows) alone (``FRONT_ROWS``).

Which step shapes take it is decided as post_attn_route decides, before any graph is captured and alike on every TP
rank: each rank's dispatcher is asked, then every variant is compiled and, where the kernel's module splits its
buffers into ``prepare`` and ``connect``, those are built and exchanged, then launched once, the ranks gathering after
each. Within a routed step a layer takes it by the layer's, the stream's and the step's state alone, which every rank
reads alike; where it does not, the layer's attention is SGLang's own.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from typing import Any, NamedTuple

__all__ = ["Front", "core", "default_kernel", "set_up"]

_LOGGER = logging.getLogger(__name__)

# The routed verify steps it takes, by rows: one request's. The kernel takes two requests' 16 rows too: they are left
# to SGLang until a served comparison at two requests reaches a verdict (both so far passed per segment, and neither
# could judge the whole step: its match of the two arms' expert counts failed).
FRONT_ROWS = (8,)


class Front(NamedTuple):
    """The MLA layers' front: its api, the routed rows it takes and each of those layers' own arguments."""

    kernel: Callable
    rows: frozenset[int]
    args: dict[int, dict]


def default_kernel() -> Callable:
    """``monokernels/kimik3``'s kimik3_mla_front. Where no schema of it is served, every width is declined and the
    MLA layers' attention stays SGLang's."""
    from aklr.plugins.sglang.monokernels.kimik3.api import kimik3_mla_front

    return kimik3_mla_front


def _mla_layers(covered: dict[int, Any], tp_size: int) -> dict[int, tuple[Any, dict]]:
    """{index: (layer, the launch's per-layer arguments)} of the covered layers the launch takes: MLA layers whose
    decode context parallelism spans the ``tp_size`` ranks."""
    absorbed = {
        i: layer for i, layer in covered.items() if getattr(layer.self_attn, "w_kc", None) is not None
    }
    from aklr.plugins.sglang.monokernels.kimik3 import spec

    found = {i: (layer, spec.mla_call_args(layer, tp_size)) for i, layer in absorbed.items()}
    return {i: (layer, args) for i, (layer, args) in found.items() if args is not None}


def _variant_calls(layers: dict, rows: int, tp_size: int, max_bank_blocks: int):
    """(name, call) of every (bank rows read, starting block) the MLA layers have, at ``rows``; every rank in the
    same order."""
    import torch

    from aklr.plugins.sglang.monokernels.kimik3 import spec

    _, args = layers[min(layers)]
    weight = args["qkv_a_weight"]
    device, hidden = weight.device, weight.shape[1]
    variants = sorted({(layer.prev_valid_blocks, layer.is_block_write_layer) for layer, _ in layers.values()})
    for n_blocks, write_bank in variants:
        name = f"{rows} rows, {n_blocks} bank rows{', starting a block' if write_bank else ''}"
        yield (
            name,
            {
                "prefix": torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device),
                "bank": torch.zeros(rows, max_bank_blocks, hidden, dtype=torch.bfloat16, device=device),
                "n_blocks": n_blocks,
                "write_bank": write_bank,
                "tp_size": tp_size,
                **spec.mla_outputs(rows, spec.MLA_KERNEL_HEADS, tp_size, device),
                **args,
            },
        )


def _declines(
    layers: dict, served: frozenset, kernel: Callable, tp_size: int, max_bank_blocks: int
) -> dict[tuple[int, int], str]:
    """The step shapes this rank's dispatcher does not serve for every variant, with why. Nothing is launched."""
    declined = {}
    for shape in sorted(served):
        try:
            for name, call in _variant_calls(layers, shape[1], tp_size, max_bank_blocks):
                if (reason := kernel.fallback_reason(**call)) is not None:
                    declined[shape] = f"{name}: {reason.value}"
                    break
        except Exception as e:  # raised here, it would leave the other ranks in the gather
            declined[shape] = f"{shape[1]} rows: {e!r}"
    return declined


def _prepare(
    layers: dict, served: frozenset, kernel: Callable, tp_size: int, max_bank_blocks: int
) -> tuple[str | None, dict]:
    """Every variant compiled and this rank's own buffers built by the modules that have ``prepare``, launching
    nothing: (what it raised, else None; {kernel module: this rank's offer to its ``connect``})."""
    offers, name = {}, "setup"
    try:
        for _, rows in sorted(served):
            for name, call in _variant_calls(layers, rows, tp_size, max_bank_blocks):
                module = sys.modules[kernel.serving(**call).misc["module_name"]]
                if hasattr(module, "prepare"):
                    offers[module.__name__] = module.prepare(**call)
    except Exception as e:  # raised here, it would leave the other ranks in the gather
        return f"{name}: prepare raised {e!r}", {}
    return None, offers


def _connect(layers: dict, offers_by_rank: list[dict], tp_size: int) -> str | None:
    """Each prepared module's buffers connected to the other ranks' from their offers; what it raised, else None."""
    try:
        _, args = layers[min(layers)]
        device = args["qkv_a_weight"].device
        for name in offers_by_rank[0]:
            sys.modules[name].connect(device, tp_size, [offers[name] for offers in offers_by_rank])
    except Exception as e:  # raised here, it would leave the other ranks in the gather
        return f"connect raised {e!r}"
    return None


def _launch(
    layers: dict, served: frozenset, kernel: Callable, tp_size: int, max_bank_blocks: int
) -> tuple[str, str] | None:
    """Every variant once, outside any capture. Collective; (the launch it stopped at, what it raised or declined
    there), else None."""
    from aklr.core.runtime.dispatch import FallbackReason

    name = "setup"
    try:
        for _, rows in sorted(served):
            for name, call in _variant_calls(layers, rows, tp_size, max_bank_blocks):
                if isinstance(out := kernel(**call), FallbackReason):
                    return name, f"{name}: {out.value}"
    except Exception as e:
        return name, f"{name}: warm-up raised {e!r}"
    return None


def set_up(
    covered: dict[int, Any],
    served: frozenset,
    kernel: Callable | None,
    gather: Callable[[Any], list],
    tp_size: int,
    max_bank_blocks: int,
) -> Front | None:
    """The front for the routed steps' shapes every rank serves it at, else None. Collective wherever a routed step
    has its rows and a covered layer is one it takes, which every rank sees alike."""
    asked = frozenset(shape for shape in served if shape[1] in FRONT_ROWS)
    if not asked:
        _LOGGER.info("aklr Kimi-K3 mla_front route: no routed step of 8 rows")
        return None
    layers = _mla_layers(covered, tp_size)
    if not layers:
        return None
    kernel = kernel or default_kernel()
    declined = gather(_declines(layers, asked, kernel, tp_size, max_bank_blocks))
    why = [f"rank {rank}: {text}" for rank, by_shape in enumerate(declined) for text in by_shape.values()]
    taken = asked.difference(*declined)

    def reported(states: list) -> list[str]:
        return [f"rank {rank}: {text}" for rank, text in enumerate(states) if text]

    offers: list[dict] = []
    if taken:
        prepared = gather(_prepare(layers, taken, kernel, tp_size, max_bank_blocks))
        offers = [offer for _, offer in prepared]
        if failed := reported([text for text, _ in prepared]):
            why, taken = why + failed, frozenset()
    if taken:
        if failed := reported(gather(_connect(layers, offers, tp_size))):
            why, taken = why + failed, frozenset()
    if taken:
        stopped = gather(_launch(layers, taken, kernel, tp_size, max_bank_blocks))
        if any(stopped):
            reasons = [f"rank {rank}: {f[1]}" for rank, f in enumerate(stopped) if f]
            if len({f and f[0] for f in stopped}) > 1:
                # a rank that passed that launch is inside one that waits for the others' data
                raise RuntimeError(
                    "Kimi-K3 mla_front: the ranks' warm-up launches parted: " + "; ".join(reasons[:4])
                )
            why, taken = why + reasons, frozenset()
    if why:
        _LOGGER.warning("aklr Kimi-K3 mla_front route: left to SGLang: %s", "; ".join(why[:4]))
    if not taken:
        return None
    if not offers[0]:
        _LOGGER.warning("aklr Kimi-K3 mla_front route: the kernel builds its buffers inside its first launch")
    _LOGGER.warning(
        "aklr Kimi-K3 mla_front route: %d MLA layers, step shapes (requests, rows) %s",
        len(layers),
        sorted(taken),
    )
    return Front(kernel, frozenset(rows for _, rows in taken), {i: args for i, (_, args) in layers.items()})


def core(
    front: Front,
    args: dict,
    layer: Any,
    hand: Any,
    bank: Any,
    hidden_states: Any,
    forward_batch: Any,
    positions: Any,
    zero_allocator: Any,
    capture_gathered: Any,
    rows: int,
    tp_size: int,
) -> Any:
    """o_proj's input by the launch and SGLang's DCP target verify on its query and gate, or None where the step's
    state keeps it off: a stream that still owes a sum, or a step that is not the DCP decode phase as the launch and
    the verify read it. ``hand`` is the layer's o_proj handover, which keeps what the verify hands o_proj."""
    import torch
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

    from aklr.plugins.sglang.monokernels.kimik3 import spec

    attn, stream = layer.self_attn, residual_batch.stream_of(forward_batch)
    if (
        rows not in front.rows
        or capture_gathered is not None
        or not isinstance(hidden_states, torch.Tensor)
        or stream.pending is not None
        or stream.residual is not hidden_states
        or hidden_states.shape[0] != rows
        or bank.num_valid_blocks != layer.prev_valid_blocks
    ):
        return None
    if (reason := spec.mla_step_reason(attn, forward_batch)) is not None:
        _LOGGER.debug("aklr Kimi-K3 mla_front route: layer %s stays SGLang's: %s", layer.layer_idx, reason)
        return None

    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import resolve_attn_backend

    from aklr.core.runtime.dispatch import FallbackReason
    from aklr.plugins.sglang.models.kimi_k3.api import hand_mla_front

    kernel_heads = resolve_attn_backend(forward_batch).forward_metadata.cprr_kernel_heads
    call = {
        "prefix": hidden_states,
        "bank": bank.block_residual,
        "n_blocks": layer.prev_valid_blocks,
        "write_bank": layer.is_block_write_layer,
        "tp_size": tp_size,
        **spec.mla_outputs(rows, kernel_heads, tp_size, hidden_states.device),
        **args,
    }
    if front.kernel.fallback_reason(**call) is not None:
        return None
    out = front.kernel(**call)
    if isinstance(out, FallbackReason):
        raise RuntimeError(f"Kimi-K3 mla_front: layer {layer.layer_idx} fell back inside a step: {out.value}")
    q_packed, k_nope8, k_pe8, gate = out
    # what the attention boundary's read leaves: the stream written, none where the layer banked it
    if layer.is_block_write_layer:
        bank._count_write(None)
        residual_batch.set_written(None, forward_batch)
    # SGLang's core after its prepare: the KV write's rows, the query (handed, packed) and the gate (handed)
    hand_mla_front(attn, q_packed, gate)
    hand.armed = True
    try:
        attn.forward_absorb_rocm_core(
            None, k_pe8.unsqueeze(1), None, k_nope8.unsqueeze(1), forward_batch, zero_allocator, positions,
            None, None, None,
        )  # fmt: skip
    finally:
        hand.armed = False
    taken, hand.core = hand.core, None
    if taken is None:
        raise RuntimeError(f"Kimi-K3 mla_front: layer {layer.layer_idx}'s core did not reach o_proj")
    return taken
