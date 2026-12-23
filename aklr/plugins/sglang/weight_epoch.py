# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The weight epoch: tells a copy AKLR derives from a model's weights that sglang replaced them.

An online weight update (RL: the trainer's weights between rollouts) writes into the parameters in place, and nothing
on a parameter says that it changed. A route that hands sglang's parameters to its op at each call serves the new
weights, in a captured CUDA graph too. A copy derived from them (packed, shuffled or quantized weights) does not: its
owner registers a callback with :func:`on_weight_epoch_change`.

The epoch counts the updates of this process and moves where each ends, also where sglang's call raised, since part of
the weights may be written: at the end of an update session, and of an update from disk or over IPC. A draft model's
update is one of its own, and calls the callbacks with that model."""

from __future__ import annotations

import logging
from collections.abc import Callable

from aklr.plugins.sglang.hook import MILES_BY_RELEASE, sglang_route

__all__ = ["on_weight_epoch_change"]

_LOGGER = logging.getLogger(__name__)
_UPDATER = "sglang.srt.model_executor.model_runner_components.weight_updater.WeightUpdater"
_VERSIONS = ("1.0.0", MILES_BY_RELEASE["1.0.0"])

_EPOCH = 0
_CALLBACKS: list[Callable] = []


def on_weight_epoch_change(callback: Callable) -> Callable:
    """Have ``callback(model)`` called after each weight update, to refresh its copy in place (a captured graph
    holds the copy's memory) or to drop it.

    It leaves the parameters alone, or the update ends with an error: sglang loads the next one through each
    parameter's ``weight_loader``, into the memory its captured graphs hold. It also leaves the requests' KV cache
    and recurrent states: requests paused in place resume on them."""
    _CALLBACKS.append(callback)
    return callback


def _parameters(model) -> dict[str, tuple]:
    """What the next update needs of each parameter, at every name it is bound to (a tied weight has two): its
    tensor, that one's memory and layout, and its ``weight_loader``."""
    return {
        name: (id(p), p.data_ptr(), p.dtype, p.shape, p.stride(), getattr(p, "weight_loader", None))
        for name, p in model.named_parameters(remove_duplicate=False)
    }


def _advance(model, source: str) -> None:
    global _EPOCH
    _EPOCH += 1
    parameters = _parameters(model)
    for callback in _CALLBACKS:
        callback(model)
        changed = sorted({name for name, _ in parameters.items() ^ _parameters(model).items()})
        if changed:
            raise RuntimeError(
                f"aklr: the weight-epoch callback {callback.__module__}.{callback.__qualname__} replaced, moved or "
                f"reshaped {len(changed)} parameters or changed their weight_loader ({', '.join(changed[:5])}): "
                "sglang's next update and its captured graphs would miss them"
            )
    _LOGGER.info(
        "aklr weight epoch %d (%s): %d callbacks, weight_loader on %d of %d parameters",
        _EPOCH,
        source,
        len(_CALLBACKS),
        sum(loader is not None for *_, loader in parameters.values()),
        len(parameters),
    )


@sglang_route(f"{_UPDATER}.end_weight_update", versions=_VERSIONS, around=True)
def _end_weight_update(orig, self, *, run_post_load):
    try:
        return orig(self, run_post_load=run_post_load)
    finally:
        _advance(self.get_model(), "end_weight_update")


@sglang_route(f"{_UPDATER}.update_weights_from_disk", versions=_VERSIONS, around=True)
def _update_weights_from_disk(
    orig, self, model_path, load_format, weight_name_filter=None, recapture_cuda_graph=False
):
    try:
        return orig(self, model_path, load_format, weight_name_filter, recapture_cuda_graph)
    finally:
        _advance(self.get_model(), "update_weights_from_disk")


@sglang_route(f"{_UPDATER}.update_weights_from_ipc", versions=_VERSIONS, around=True)
def _update_weights_from_ipc(orig, self, recv_req):
    try:
        return orig(self, recv_req)
    finally:
        _advance(self.get_model(), "update_weights_from_ipc")
