# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The weight epoch: how a copy AKLR derives from a model's weights learns that sglang replaced them.

sglang updates a running server's weights in place (RL: the trainer's weights between rollouts). Each parameter
keeps its tensor and its memory, and in inference mode its version counter, so nothing on a weight says that it
changed. A route that hands sglang's parameters to its op at each call serves the new weights, and so does a
captured CUDA graph, which holds their addresses. A copy derived from them does not (a packed, shuffled or
quantized weight, a scale): its owner registers a callback (``on_weight_epoch_change``), which every process that
holds the weights calls with the model once an update's weights are final, to refresh the copy in place (a
captured graph holds its memory) or to drop it.

The epoch counts a process's updates from 0. It moves where every update of a ModelRunner's weights ends, the
target's and a draft's alike (sglang's ``model_runner_components.weight_updater.WeightUpdater``):

- ``end_weight_update``, the end of a weight-update session: the broadcasts (``update_weights_from_distributed``),
  the tensors (``update_weights_from_tensor``) and the peer-to-peer writes land between ``begin_weight_update`` and
  it, and it runs sglang's own post-load. The epoch moves once a session, not once a bucket, and sglang runs no
  forward of a paused server in between;
- ``update_weights_from_disk`` and ``update_weights_from_ipc``, which have no session. The first may recapture the
  CUDA graphs before it returns, so a copy a graph holds is refreshed in place, not made anew.

It moves when sglang's call raised too: part of the weights may be written.

A callback leaves the requests' state alone. Under ``pause_generation(mode="in_place")`` (Miles's fully async
rollouts) the running requests resume after the update on their KV cache and their recurrent states (the conv and
SSM pools of a GDN or KDA layer, sglang's ``state_layer_cache``), which the weights alone do not determine. It
leaves the parameters alone as well: sglang loads the next update through each parameter's ``weight_loader``,
into the memory its captured graphs and its peers hold, so a callback that replaced a parameter (at any name it is
bound to), moved or reshaped its memory, or changed its ``weight_loader`` ends the update with an error."""

from __future__ import annotations

import logging
from collections.abc import Callable

from aklr.plugins.sglang.hook import MILES_BY_RELEASE, sglang_route

__all__ = ["on_weight_epoch_change", "weight_epoch"]

_LOGGER = logging.getLogger(__name__)
_UPDATER = "sglang.srt.model_executor.model_runner_components.weight_updater.WeightUpdater"
_VERSIONS = ("1.0.0", MILES_BY_RELEASE["1.0.0"])

_EPOCH = 0
_CALLBACKS: list[Callable] = []


def weight_epoch() -> int:
    """How many weight updates this process has seen end."""
    return _EPOCH


def on_weight_epoch_change(callback: Callable) -> Callable:
    """Have ``callback(model)`` called after each weight update of ``model`` (sglang's, as a ModelRunner holds
    it), in registration order; returns ``callback``, so that it decorates."""
    _CALLBACKS.append(callback)
    return callback


def _parameters(model) -> dict:
    """What sglang's next update needs of each parameter, at every name it is bound to (a tied weight has two):
    the tensor, its memory and layout, and its ``weight_loader``, absent or set."""
    return {
        name: (
            param,
            param.data_ptr(),
            tuple(param.shape),
            param.stride(),
            param.dtype,
            param.device,
            hasattr(param, "weight_loader"),
            getattr(param, "weight_loader", None),
        )
        for name, param in model.named_parameters(remove_duplicate=False)
    }


def _advance(model, source: str) -> None:
    global _EPOCH
    _EPOCH += 1
    held = _parameters(model)
    for callback in _CALLBACKS:
        callback(model)
        now = _parameters(model)
        changed = sorted(
            name
            for name in held.keys() | now.keys()
            if name not in held
            or name not in now
            or held[name][0] is not now[name][0]
            or held[name][1:] != now[name][1:]
        )
        if changed:
            raise RuntimeError(
                f"aklr: the weight-epoch callback {callback.__module__}.{callback.__qualname__} replaced, moved, "
                f"reshaped or changed the weight_loader of {len(changed)} parameters ({', '.join(changed[:5])}): "
                "sglang's next weight update and its captured graphs would miss them"
            )
    _LOGGER.info(
        "aklr weight epoch %d (%s): %d callbacks, weight_loader on %d of %d parameters",
        _EPOCH,
        source,
        len(_CALLBACKS),
        sum(kept[-1] is not None for kept in held.values()),
        len(held),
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
        return orig(
            self,
            model_path,
            load_format,
            weight_name_filter=weight_name_filter,
            recapture_cuda_graph=recapture_cuda_graph,
        )
    finally:
        _advance(self.get_model(), "update_weights_from_disk")


@sglang_route(f"{_UPDATER}.update_weights_from_ipc", versions=_VERSIONS, around=True)
def _update_weights_from_ipc(orig, self, recv_req):
    try:
        return orig(self, recv_req)
    finally:
        _advance(self.get_model(), "update_weights_from_ipc")
