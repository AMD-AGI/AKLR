# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 KDA layers inside post_attn_route's routed steps: their attention as one launch (kimik3_kda_front), from
the stream entering the layer to o_proj's input (the attention-residual read, the in-projections, the convolution,
the chain verify and the gated output norm).

Which step shapes take it is decided as post_attn_route decides, before any graph is captured and alike on every TP
rank: the ranks first compare the layers they read, then each rank's dispatcher is asked, then every variant is
compiled and, where the kernel's module splits its buffers into ``prepare`` and ``connect``, those are built and
exchanged, then launched once, the ranks gathering after each. Within a routed step a layer takes it by the layer's,
the stream's and the step's state alone, which every rank reads alike; where it does not, the layer's attention is
SGLang's own, and the first time for each reason says so.

With --enable-amd-monokernel post_attn_route installs nothing, this included: the monokernel launches the op itself.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from typing import Any, NamedTuple

__all__ = ["Front", "core", "default_kernel", "set_up"]

_LOGGER = logging.getLogger(__name__)

# The routed verify steps it takes, by rows: one request's chain. Two requests' 16 rows are left to SGLang until a
# served comparison at two requests reaches a verdict (both so far passed per segment, not judged on the whole step).
FRONT_ROWS = (8,)


class Front(NamedTuple):
    """The KDA layers' front: its api, the routed rows it takes, each of those layers' own arguments and why a step's
    layer has stayed SGLang's so far."""

    kernel: Callable
    rows: frozenset[int]
    args: dict[int, dict]
    said: set[str]


def default_kernel() -> Callable:
    """``monokernels/kimik3``'s kimik3_kda_front. Where no schema of it is served, every width is declined and the
    KDA layers' attention stays SGLang's."""
    from aklr.plugins.sglang.monokernels.kimik3.api import kimik3_kda_front

    return kimik3_kda_front


def _read_layers(covered: dict[int, Any]) -> tuple[dict[int, tuple[Any, dict]], int]:
    """({index: (layer, the launch's per-layer arguments)} of the KDA layers the launch reads, how many KDA layers
    there are)."""
    from aklr.plugins.sglang.monokernels.kimik3 import spec

    kda = {i: layer for i, layer in covered.items() if hasattr(layer.self_attn, "qkv_conv1d")}
    found = {i: (layer, spec.front_call_args(layer)) for i, layer in kda.items()}
    return {i: (layer, args) for i, (layer, args) in found.items() if args is not None}, len(kda)


def _variant_calls(layers: dict, requests: int, rows: int):
    """(name, call) of every (bank rows read, starting block) the KDA layers have, at ``requests``' chains of
    ``rows`` rows; every rank in the same order."""
    from aklr.plugins.sglang.monokernels.kimik3 import spec

    _, args = layers[min(layers)]
    heads, device = args["a_log"].numel(), args["qkvg_weight"].device
    variants = sorted({(layer.prev_valid_blocks, layer.is_block_write_layer) for layer, _ in layers.values()})
    for n_blocks, write_bank in variants:
        name = f"{rows} rows, {n_blocks} bank rows{', starting a block' if write_bank else ''}"
        yield name, spec.front_stand_in(rows, rows // requests, n_blocks, write_bank, heads, device) | args


def _declines(layers: dict, served: frozenset, kernel: Callable) -> dict[tuple[int, int], str]:
    """The step shapes this rank's dispatcher does not serve for every variant, with why. Nothing is launched."""
    declined = {}
    for shape in sorted(served):
        try:
            for name, call in _variant_calls(layers, *shape):
                if (reason := kernel.fallback_reason(**call)) is not None:
                    declined[shape] = f"{name}: {reason.value}"
                    break
        except Exception as e:  # raised here, it would leave the other ranks in the gather
            declined[shape] = f"{shape[1]} rows: {e!r}"
    return declined


def _prepare(layers: dict, served: frozenset, kernel: Callable) -> tuple[dict, str | None]:
    """Every variant compiled and this rank's own buffers built by the modules that have ``prepare``, launching
    nothing: ({kernel module: this rank's offer to its ``connect``}, what it raised else None)."""
    offers, name = {}, "setup"
    try:
        for shape in sorted(served):
            for name, call in _variant_calls(layers, *shape):
                module = sys.modules[kernel.serving(**call).misc["module_name"]]
                if prepare := getattr(module, "prepare", None):
                    offers[module.__name__] = prepare(**call)
    except Exception as e:  # raised here, it would leave the other ranks in the gather
        return {}, f"{name}: prepare raised {e!r}"
    return offers, None


def _connect(layers: dict, offers_by_rank: list[dict], tp_size: int) -> str | None:
    """Each prepared module's buffers connected to the other ranks' from their offers; what it raised, else None."""
    try:
        _, args = layers[min(layers)]
        device = args["qkvg_weight"].device
        for name in offers_by_rank[0]:
            sys.modules[name].connect(device, tp_size, [offers[name] for offers in offers_by_rank])
    except Exception as e:  # raised here, it would leave the other ranks in the gather
        return f"connect raised {e!r}"
    return None


def _launch(layers: dict, served: frozenset, kernel: Callable) -> tuple[str, str] | None:
    """Every variant once, outside any capture. Collective; (the launch it stopped at, what it raised or declined
    there), else None."""
    from aklr.core.runtime.dispatch import FallbackReason

    name = "setup"
    try:
        for shape in sorted(served):
            for name, call in _variant_calls(layers, *shape):
                if isinstance(out := kernel(**call), FallbackReason):
                    return name, f"{name}: {out.value}"
    except Exception as e:
        return name, f"{name}: warm-up raised {e!r}"
    return None


def _left(why: str) -> None:
    _LOGGER.warning("aklr Kimi-K3 kda_front route: left to SGLang: %s", why)


def set_up(
    covered: dict[int, Any],
    served: frozenset,
    kernel: Callable | None,
    gather: Callable[[Any], list],
    tp_size: int,
) -> Front | None:
    """The front for the routed steps' shapes every rank serves it at, else None. Collective wherever a routed step
    has its rows, which every rank sees alike."""
    asked = frozenset(shape for shape in served if shape[1] in FRONT_ROWS)
    if not asked:
        _LOGGER.info("aklr Kimi-K3 kda_front route: no routed step of 8 rows")
        return None
    try:
        layers, n_kda = _read_layers(covered)
        state = (tuple(sorted(layers)), None)
    except Exception as e:  # raised here, it would leave the other ranks in the gather
        layers, n_kda, state = {}, 0, ((), f"reading the layers raised {e!r}")
    states = gather(state)
    if failed := [f"rank {rank}: {why}" for rank, (_, why) in enumerate(states) if why]:
        return _left("; ".join(failed[:4]))
    if len({found for found, _ in states}) > 1:
        return _left("the ranks read different KDA layers")
    if len(layers) < n_kda:
        _LOGGER.warning(
            "aklr Kimi-K3 kda_front route: %d of %d KDA layers are not as the launch reads them; their attention "
            "stays SGLang's",
            n_kda - len(layers),
            n_kda,
        )
    if not layers:
        return None
    kernel = kernel or default_kernel()
    declined = gather(_declines(layers, asked, kernel))
    why = [f"rank {rank}: {text}" for rank, by_shape in enumerate(declined) for text in by_shape.values()]
    taken = asked.difference(*declined)

    def reported(texts: list) -> list[str]:
        return [f"rank {rank}: {text}" for rank, text in enumerate(texts) if text]

    if taken:
        prepared = gather(_prepare(layers, taken, kernel))
        if failed := reported([text for _, text in prepared]):
            why, taken = why + failed, frozenset()
    if taken:
        if failed := reported(gather(_connect(layers, [offers for offers, _ in prepared], tp_size))):
            why, taken = why + failed, frozenset()
    if taken:
        stopped = gather(_launch(layers, taken, kernel))
        if any(stopped):
            reasons = [f"rank {rank}: {f[1]}" for rank, f in enumerate(stopped) if f]
            if len({f and f[0] for f in stopped}) > 1:
                # a rank that passed that launch is inside one that waits for the others' data
                raise RuntimeError(
                    "Kimi-K3 kda_front: the ranks' warm-up launches parted: " + "; ".join(reasons[:4])
                )
            why, taken = why + reasons, frozenset()
    if why:
        _left("; ".join(why[:4]))
    if not taken:
        return None
    _LOGGER.warning(
        "aklr Kimi-K3 kda_front route: %d KDA layers, step shapes (requests, rows) %s",
        len(layers),
        sorted(taken),
    )
    args = {i: args for i, (_, args) in layers.items()}
    return Front(kernel, frozenset(rows for _, rows in taken), args, set())


def _state_reason(
    front: Front,
    layer: Any,
    bank: Any,
    hidden_states: Any,
    forward_batch: Any,
    capture_gathered: Any,
    rows: int,
) -> str | None:
    """Why the launch cannot stand for this layer's attention in this step, by what every rank reads alike."""
    import torch
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

    from aklr.plugins.sglang.monokernels.kimik3 import spec

    if rows not in front.rows:
        return "a width the launch is not served at"
    if capture_gathered is not None:
        return "gathered rows are captured"
    stream = residual_batch.stream_of(forward_batch)
    # the launch reads a written stream; one that still owes a sum is completed by the layer's own boundary
    if (
        not isinstance(hidden_states, torch.Tensor)
        or stream.pending is not None
        or stream.residual is not hidden_states
    ):
        return "its stream is not a written tensor"
    if hidden_states.shape[0] != rows:
        return "the stream's rows are not the step's"
    if bank.num_valid_blocks != layer.prev_valid_blocks:
        return "the bank is not at the layer's rows"
    return spec.front_step_reason(layer, forward_batch, rows)


def core(
    front: Front,
    args: dict,
    layer: Any,
    bank: Any,
    hidden_states: Any,
    forward_batch: Any,
    capture_gathered: Any,
    rows: int,
) -> Any:
    """o_proj's input by the launch, or None where the step's state or the dispatcher keeps it off; the layer's
    attention is then SGLang's own."""
    import torch
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

    from aklr.core.runtime.dispatch import FallbackReason
    from aklr.plugins.sglang.monokernels.kimik3 import HF_CONFIG, spec

    def left(reason: str) -> None:
        if reason not in front.said:
            front.said.add(reason)
            _LOGGER.warning(
                "aklr Kimi-K3 kda_front route: layer %s left to SGLang: %s", layer.layer_idx, reason
            )

    reason = _state_reason(front, layer, bank, hidden_states, forward_batch, capture_gathered, rows)
    if reason is not None:
        return left(reason)
    width = args["a_log"].numel() * HF_CONFIG["v_head_dim"]
    call = {
        "prefix": hidden_states,
        "bank": bank.block_residual,
        "n_blocks": layer.prev_valid_blocks,
        "write_bank": layer.is_block_write_layer,
        "core": torch.empty(rows, width, dtype=hidden_states.dtype, device=hidden_states.device),
        **spec.front_state(layer, rows // forward_batch.spec_info.draft_token_num),
        **args,
    }
    if (declined := front.kernel.fallback_reason(**call)) is not None:
        return left(declined.value)
    out = front.kernel(**call)
    if isinstance(out, FallbackReason):
        raise RuntimeError(f"Kimi-K3 kda_front: layer {layer.layer_idx} fell back inside a step: {out.value}")
    # what the attention boundary's read leaves: the stream written, none where the layer banked it
    if layer.is_block_write_layer:
        bank._count_write(None)
        residual_batch.set_written(None, forward_batch)
    return out
