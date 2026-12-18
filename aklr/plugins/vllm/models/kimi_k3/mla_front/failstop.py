# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MLA and DSA fronts' fail-stop in vLLM, as the latent-MoE tail's (``latent_moe/failstop.py``): after every step's
launches, the words a failed wait of the launch leaves on this rank (its guard's error words, and the flags every
rank's failed wait sets in this rank's peer buffer: the kernel's ``failed_words``) are copied to the host, and the
step's output leaves the worker only through a check of the copy, which raises once any is set (the vLLM plugin's
``AFTER_STEP``). A failed wait flags every rank before its launch stores anything more, so a step whose launches read
anything made from such a wait never reaches the scheduler."""

from __future__ import annotations

from collections.abc import Callable

import torch

__all__ = ["after_step", "watch"]

# the watch of each kernel runtime set up in this process
_WATCHES: list[_FailStop] = []


def watch(words: list[torch.Tensor], op: str = "kimi_k3_mla_front@1.0") -> None:
    """Check ``words`` (int32 device tensors, 0 while no wait failed) of ``op``'s runtime after every step from now on
    (``after_step`` among the plugin's step watches)."""
    from aklr.plugins import vllm as plugin

    _WATCHES.append(_FailStop(words, op))
    if after_step not in plugin.AFTER_STEP:
        plugin.AFTER_STEP.append(after_step)


def after_step() -> Callable[[], None] | None:
    """The fail-stop watch of every runtime of this process, the vLLM plugin's step watch: once a step, on every rank,
    after the step's launches. Its check, run before the step's output leaves the worker, raises once a word was set
    in that step or before; None inside a graph capture (no host call there) or without a runtime."""
    checks = [check for check in (w.after_step() for w in list(_WATCHES)) if check is not None]
    if not checks:
        return None

    def check() -> None:
        for one in checks:
            one()

    return check


class _FailStop:
    """A step's verdict: the words as the step's launches left them, copied to a pinned slot on a stream of their own
    once the step's launches are done (neither the step's next kernels nor the host wait for the copy). Its check
    waits for that copy alone and raises where a word is set. A slot is reused RING steps on; the words are sticky,
    so a copy never reads them clearer than the step left them."""

    RING = 64

    def __init__(self, words: list[torch.Tensor], op: str) -> None:
        self.words, self.op = words, op
        self.width = sum(w.numel() for w in words)
        device = words[0].device
        cuda = device.type == "cuda"
        # vLLM's kernel warm-up runs the worker's steps (and sets this watch up) inside torch.inference_mode, the
        # engine's steps outside it: the host slots, written in place every step, are made outside whatever the
        # caller's mode, so they are not inference tensors (as layer_post's _host_words)
        with torch.inference_mode(False):
            self.host = torch.zeros(self.RING, self.width, dtype=torch.int32, pin_memory=cuda)
        self.stream = torch.cuda.Stream(device) if cuda else None
        self.ready = [torch.cuda.Event() for _ in range(self.RING)] if cuda else None
        self.copied = [torch.cuda.Event(blocking=True) for _ in range(self.RING)] if cuda else None
        self.steps = 0

    def after_step(self) -> Callable[[], None] | None:
        if torch.cuda.is_current_stream_capturing():
            return None
        slot = self.steps % self.RING
        self.steps += 1
        host, copied = self.host[slot], None

        def copy() -> None:
            at = 0
            for w in self.words:
                host[at : at + w.numel()].copy_(w.view(-1), non_blocking=True)
                at += w.numel()

        if self.stream is None:
            copy()
        else:
            self.ready[slot].record(torch.cuda.current_stream(self.stream.device))
            self.stream.wait_event(self.ready[slot])
            with torch.cuda.stream(self.stream):
                copy()
            copied = self.copied[slot]
            copied.record(self.stream)

        def check() -> None:
            if copied is not None:
                copied.synchronize()
            if bool(host.any()):
                raise RuntimeError(
                    f"{self.op}: a TP rank gave up an in-kernel wait in this step or before (its guard words "
                    f"{host.tolist()}); stopping (AKLR_DISABLE={self.op} runs vLLM's front)"
                )

        return check
