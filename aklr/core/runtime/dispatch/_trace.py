# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``AKLR_TRACE``: a log line per hooked call, to see which ops a run reaches.

Two layers trace, each in its own format and logger: ``plugin``, every vLLM or sglang
route, and ``op``, every op api dispatch (the aklr/ops apis aiter or a route calls, and
the plugins' own ops). Each says whether AKLR served the call or why it fell back. A
process logs each distinct call once. A CUDA graph replay runs no Python, so it logs
nothing: decode shows its capture calls."""

from __future__ import annotations

import functools
import logging
import os
import threading
from collections.abc import Hashable, Mapping
from enum import Enum
from typing import TYPE_CHECKING, Any

import torch

from aklr.core.contract.fastkey import FastKey, FastKeyCodec
from aklr.core.contract.spec import axes_text
from aklr.core.platform import env
from aklr.core.runtime.builder import Runnable

if TYPE_CHECKING:
    from aklr.core.contract.op import OpContract
    from aklr.core.runtime.dispatch._dispatcher import FallbackReason

__all__ = ["Trace", "trace"]

_PLUGIN_LOGGER = logging.getLogger("aklr.trace.plugin")
_OP_LOGGER = logging.getLogger("aklr.trace.op")


class Trace:
    """The layers ``AKLR_TRACE`` turns on, and the calls already logged."""

    __slots__ = ("_lock", "_n_unkeyed", "_seen", "is_op", "is_plugin", "is_unkeyed")

    def __init__(self, mode: str, is_unkeyed: bool = False) -> None:
        self.is_plugin = mode in ("plugin", "all")
        self.is_op = mode in ("op", "all")
        self.is_unkeyed = is_unkeyed
        self._n_unkeyed: dict[str, int] = {}
        self._seen: set[Hashable] = set()
        self._lock = threading.Lock()

    def _is_new(self, identity: Hashable) -> bool:
        with self._lock:
            if identity in self._seen:
                return False
            self._seen.add(identity)
            return True

    def plugin(self, framework: str, target: str, route: str, fallback: FallbackReason | None) -> None:
        """A route's call of ``target``: served if ``fallback`` is ``None``, else falling back
        to the framework's own code for it."""
        outcome, reason = ("served", "-") if fallback is None else ("fallback", fallback.value)
        if not self._is_new((framework, target, outcome, reason)):
            return
        # a warning, so that the line shows at any vLLM or sglang log level
        _PLUGIN_LOGGER.warning(
            "[aklr plugin] pid=%d framework=%s target=%s route=%s result=%s reason=%s",
            os.getpid(),
            framework,
            target,
            route,
            outcome,
            reason,
        )

    def op(self, contract: OpContract, key: FastKey | None, served: Runnable | FallbackReason) -> None:
        """A dispatch of ``contract`` at ``key`` (``None``: unkeyed), served by the runnable
        ``served``, else falling back for the ``FallbackReason`` ``served``."""
        if isinstance(served, Runnable):
            kernel, outcome, reason = served.metadata.kernel_ref, "served", "-"
        else:
            kernel, outcome, reason = "-", "fallback", served.value
        if not self._is_new((contract.contract_id, key, kernel, reason)):
            return
        scenario = point_text = "-"
        if key is not None:
            point = FastKeyCodec.from_contract(contract).to_point(key)
            scenario, point_text = contract.name_at(point), axes_text(point.axes)
        _OP_LOGGER.warning(
            "[aklr op] pid=%d contract=%s scenario=%s point=%s result=%s kernel=%s reason=%s",
            os.getpid(),
            contract.contract_id,
            scenario,
            point_text,
            outcome,
            kernel,
            reason,
        )

    def unkeyed(self, contract: OpContract, call: Mapping[str, Any]) -> None:
        """``AKLR_TRACE_UNKEYED``: the arguments of a dispatch no Point describes (``[aklr op]`` writes it
        ``scenario=- point=-``), each tensor as its dtype and shape and each scalar as written, once per distinct
        text and at most 16 per contract."""
        text = ";".join(f"{name}={_described(value)}" for name, value in call.items())
        contract_id = contract.contract_id
        if self._n_unkeyed.get(contract_id, 0) >= _UNKEYED_PER_CONTRACT or not self._is_new(
            ("unkeyed", contract_id, text)
        ):
            return
        self._n_unkeyed[contract_id] = self._n_unkeyed.get(contract_id, 0) + 1
        _OP_LOGGER.warning("[aklr unkeyed op] pid=%d contract=%s args=%s", os.getpid(), contract_id, text)


_UNKEYED_PER_CONTRACT = 16


def _described(value: Any) -> str:
    if torch.is_tensor(value):
        return f"{str(value.dtype).removeprefix('torch.')}[{','.join(map(str, value.shape))}]"
    if value is None or isinstance(value, (bool, int, float, str, Enum, torch.dtype)):
        return "_".join(str(value).split())[:48]
    return type(value).__name__


@functools.cache
def trace() -> Trace | None:
    """The process's trace, ``None`` while ``AKLR_TRACE`` and ``AKLR_TRACE_UNKEYED`` are off; read once."""
    mode, is_unkeyed = env.AKLR_TRACE, env.AKLR_TRACE_UNKEYED
    return None if mode in ("", "0") and not is_unkeyed else Trace(mode, is_unkeyed)
