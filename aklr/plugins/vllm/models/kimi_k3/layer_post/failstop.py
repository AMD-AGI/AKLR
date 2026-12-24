# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The layer kernels' fail-stop in vLLM, as vLLM's own for these kernels (``FailStop``,
``models/kimi_k3/amd/specialized_decode/runtime/guards.py``): a rank whose in-kernel wait gives up sets its FAILED
word (the first word of its kernel's health words) and goes on to the end of its step, so the other ranks need not
have seen anything. After every step each rank queues a copy of its kernels' FAILED words to the host without
waiting for it and keeps what has landed; every ``CHECK_EVERY`` steps the ranks vote on that over the TP group's CPU
group, and where any rank's word was set every rank raises at the same step, which stops the engine. A rank that
raised alone would leave the others waiting in the next collective for ever.

A failure is seen within about ``CHECK_EVERY`` steps: tokens of the failed steps can reach the client before the
engine stops, as with vLLM's own.

A launch that waits on the other ranks gives up after its group's ``wait_seconds`` (the kernel's own: 10 s). A rank
that is late to a step by more is no failure of the kernels: vLLM's own layers wait for it as long, and vLLM stops
the server only once the step has run for ``VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS``. So a watched group's waits last
that long (``watch``), and a late rank delays the step as it delays vLLM's.

So the vote's window reaches no step whose tokens leave the server, under these facts. Nothing but a wait that gave
up sets a FAILED word. A watched group's waits last ``VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`` from before the route's
first launch of it: the route watches the step's groups (``api._watch``) ahead of both its launch paths, a served
step's and the repeated check step's. vLLM 0.34.0 sets a step's deadline when its engine calls ``sample_tokens``,
right after ``execute_model``, before a worker has prepared the step and launched its kernels
(``MultiprocExecutor.collective_rpc``, ``EngineCore.step_with_batch_queue``): a wait of the step's launches starts
after that, so the deadline passes before such a wait can give up, the engine stops on it, and the step's tokens
never leave. The one exception is a step whose sampling waits for structured output: its ``sample_tokens`` call, and
so its deadline, comes once the step before it is processed, after the step's forward may have started, a few
milliseconds late. kimi_k3_kda_pre's state keeps no ``wait_seconds`` here: its waits, within one card, give up after
10 s, which its kernel's own change makes a build's parameter this watch lengthens."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

__all__ = ["CHECK_EVERY", "after_step", "unwatch", "watch"]

CHECK_EVERY = 16  # steps between the ranks' votes
# this process's watch
_WATCHES: list[_FailStop] = []


def watch(group: Any, cpu_group: Any, rank: int, world: int) -> None:
    """Watch ``group``'s FAILED word (the first of its ``health`` words) after every step from now on
    (``after_step`` among the plugin's step watches). Every rank of ``cpu_group`` (``world`` ranks, this one
    ``rank``) calls it at the same step, before the group's first launch: a group that keeps ``wait_seconds``
    (its launches' in-kernel waits, on the other ranks or within one card) has them wait as long as vLLM lets a step
    run from now on, where that is longer."""
    from aklr.plugins import vllm as plugin

    if hasattr(group, "wait_seconds"):
        group.wait_seconds = max(group.wait_seconds, _step_seconds())
    if not _WATCHES:
        _WATCHES.append(_FailStop(cpu_group, rank, world))
    _WATCHES[0].words.append(group.health[:1])
    if after_step not in plugin.AFTER_STEP:
        plugin.AFTER_STEP.append(after_step)


def _step_seconds() -> int:
    """How long vLLM lets a worker's step run before it stops the server."""
    from vllm import envs

    return int(envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS)


def unwatch() -> None:
    """Watch nothing from now on: the plugin's hook no longer calls ``after_step``. Every rank calls it at the same
    step, once the route will launch no kernel again (its first step's check failed): nothing is left to check
    after a step, and nothing of the watch can raise into vLLM's worker."""
    from aklr.plugins import vllm as plugin

    _WATCHES.clear()
    if after_step in plugin.AFTER_STEP:
        plugin.AFTER_STEP.remove(after_step)


def after_step() -> None:
    """The vLLM plugin's step watch: once a step, on every rank, after the step's launches. Raises on every rank
    at the same step once any rank's kernels gave up a wait; it returns no check of its own (the vote is every
    ``CHECK_EVERY`` steps, not a step's)."""
    for one in list(_WATCHES):
        one.after_step()


def _host_words(n: int, is_pinned: bool) -> torch.Tensor:
    """The host slot of a rank's ``n`` FAILED words, zero: not an inference tensor, whatever the caller's mode."""
    with torch.inference_mode(False):
        return torch.zeros(n, dtype=torch.int32, pin_memory=is_pinned)


class _FailStop:
    """This rank's kernels' FAILED words, every one watched (a word a kernel package's group state, however many
    packages the route serves), copied to a pinned host slot after each step without blocking (a copy still in
    flight is left to land), and the ranks' vote on what has landed. The words are sticky, so a copy never reads one
    clearer than a step left it; the slot grows, once its copy has landed, with the words watched since.

    vLLM runs a step inside ``torch.inference_mode``, and the plugin's hook after it inside (its kernel warm-up,
    which runs the worker's steps under its own) or outside (the engine's steps). A tensor made inside is an
    inference tensor, which nothing may write in place outside: the host slot, the one tensor written here across
    steps, is made outside whatever the caller's mode (``_host_words``), and takes the copies in either. The
    kernels' words are read only; the votes are made and reduced in one call."""

    def __init__(self, cpu_group: Any, rank: int, world: int) -> None:
        self.cpu_group, self.rank, self.world = cpu_group, rank, world
        self.words: list[torch.Tensor] = []
        self.host: torch.Tensor | None = None
        self.copied: Any = None
        self.seen = False
        self.steps = 0

    def after_step(self) -> None:
        words = list(self.words)
        on_gpu = bool(words) and words[0].is_cuda
        if on_gpu and torch.cuda.is_current_stream_capturing():
            return
        if self.copied is None or self.copied.query():
            if self.host is not None:
                self.seen |= bool(self.host.any())
            if self.host is None or self.host.numel() < len(words):
                self.host = _host_words(len(words), on_gpu)
            for slot, word in enumerate(words):
                self.host[slot : slot + 1].copy_(word, non_blocking=True)
            if on_gpu:
                self.copied = torch.cuda.Event()
                self.copied.record()
        self.steps += 1
        if self.steps % CHECK_EVERY:
            return
        votes = torch.zeros(self.world, dtype=torch.int32)
        votes[self.rank] = int(self.seen)
        if self.cpu_group is not None:
            dist.all_reduce(votes, group=self.cpu_group)
        if votes.any():
            ranks = [r for r, vote in enumerate(votes.tolist()) if vote]
            raise RuntimeError(
                f"Kimi-K3 layer kernels: TP ranks {ranks} gave up an in-kernel wait (each rank's kernels' health "
                "words record its own); stopping (AKLR_DISABLE=kimi_k3_layer_post@1.0 runs vLLM's layers)"
            )
