# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark's draft block on a vocabulary split over TP ranks: a step's logits cross the ranks when a
sampled accept will read them, not at every step.

SGLang's draft (``SGLANG_DSPARK_USE_GREEDY_DRAFT=0``, its default) keeps each Markov step's logits for the
accept of sampled rows. With the head's vocabulary split over the TP ranks, each of the block's steps
stores the rank's shard, all-gathers the whole ``[rows, vocab]`` float32 row and picks the token from it:
``gamma`` gathers a decode iteration, each as long as the link takes for the bytes (five of 150 us at 32
requests on MI355X TP2, of a 22.7 ms iteration), read by nobody when every row is greedy.

Here a step keeps its shard on the rank and picks the token as SGLang's greedy draft does on a split
vocabulary -- each rank's best candidates of the shard, gathered, then the best of them -- with the rows
sampled at their temperatures: the noise is a function of the token's id, the server's seed, the row and
the step, so the token is the one picked from the whole row. After the draft, a step with a sampled row
gathers the shards into SGLang's ``step_logits`` before anything reads them; an all-greedy step leaves
them unwritten, as SGLang's megakernel sampler leaves a temperature-0 row's.

Only the draft graph's tail (``DsparkDraftSampler``, a folded proposal) is taken: its ``step_logits`` are
one buffer for every batch size, read after ``DraftBlockProposer.propose`` returns. The eager block
allocates its logits per call and runs SGLang's code. ``AKLR_SGLANG_DSPARK_STEP_LOGITS=0`` turns this off.

A megakernel draft sampler that steps on the shards too (the monokernel draft's Markov kernels,
``monokernels/deepseek_v41/draft_sampler.py``) writes the same buffer at the batch sizes it serves
(``megakernel_shards``): the gather before a sampled accept is the one here at every batch size.

SGLang 0.5.23 only. SGLang 1.0's DSpark keeps the draft's step logits on the shards itself on ROCm
(``DSparkWorkerV2._sharded_accept``: ``DSpark sampling accept runs on the vocab shards`` in its log), and its
sampled accept reads them there, so there is no gather left for this step to take."""

from __future__ import annotations

import weakref

from aklr.core.platform import env
from aklr.plugins.sglang.hook import sglang_route

__all__: list[str] = []

_VERSIONS = ("0.5.23",)

# the sampler whose block is running, when its steps keep their shards
_running: "_Shards | None" = None
# the sampler whose megakernel steps SGLang is building
_building = None
_SHARDS: "weakref.WeakKeyDictionary[object, _Shards | None]" = weakref.WeakKeyDictionary()


class _Shards:
    """A draft sampler's step logits as the rank holds them: ``[gamma, max_bs, shard]``, one buffer for
    every batch size (a graph of any size, and the eager warm-up, write its first rows)."""

    def __init__(self, sampler):
        self.gamma = int(sampler.gamma)
        self.max_bs = int(sampler.max_bs)
        self.local = None  # allocated by the first block, which SGLang runs outside a capture
        self.gather = None
        self.zeroed = False

    def rows(self, width: int, dtype, device, gather):
        """The buffer by row, ``[max_bs, gamma, width]``: what a megakernel sampler's steps write."""
        import torch

        if self.local is None:
            self.local = torch.empty((self.gamma, self.max_bs, width), device=device, dtype=dtype)
            self.gather = gather
        assert self.local.shape[2] == width and self.local.dtype == dtype, (self.local.shape, width, dtype)
        return self.local.transpose(0, 1)

    def step(self, base_logits, bias, *, temperatures, noise, step, step_dtype, shard):
        """One step: the shard's logits stored here, and the token of the whole row."""
        import torch
        import triton
        from sglang.kernels.ops.speculative.dspark import markov_sample

        rows, width = bias.shape
        assert shard.start % 4 == 0 and rows <= self.max_bs and 0 <= step < self.gamma
        self.rows(base_logits.shape[1], step_dtype, base_logits.device, shard.gather)
        partial = markov_sample._launch_partial(
            base_logits,
            bias,
            width=width,
            store=self.local[step, :rows],
            temperatures=temperatures,
            key=noise.key,
            offset=noise.offset,
            step=step,
            step_dtype=step_dtype,
            has_sampled_rows=None,
            vocab_start=shard.start,
        )
        gathered = shard.gather.gather_stacked(partial)
        parts = gathered.shape[1] // 2
        world = gathered.shape[0] // rows
        tokens = torch.empty(rows, device=base_logits.device, dtype=torch.int64)
        markov_sample._markov_sample_finish_kernel[(rows,)](
            gathered, tokens, rows, parts, world, triton.next_power_of_2(parts * world), num_warps=4
        )
        return tokens

    def settle(self, step_logits, bs: int, *, greedy: bool) -> None:
        """After a draft: ``step_logits[:bs]`` as SGLang's draft leaves them, unless no row is sampled."""
        if self.local is None:
            return
        if greedy:
            if not self.zeroed:
                # what an all-greedy step never writes is finite, as the megakernel sampler's buffer is
                step_logits.zero_()
                self.zeroed = True
            return
        self.zeroed = True
        vocab = step_logits.shape[2]
        for step in range(self.gamma):
            step_logits[:bs, step].copy_(self.gather(self.local[step, :bs])[:, :vocab])


def _shards(sampler) -> "_Shards | None":
    """The sampler's shards, or None when its steps are SGLang's: decided once, at its first block."""
    if sampler not in _SHARDS:
        from sglang.srt.runtime_context import get_parallel

        taken = (
            env.AKLR_SGLANG_DSPARK_STEP_LOGITS
            and not sampler.greedy_draft
            and sampler.markov_head.vocab_shard is not None
            # a megakernel sampler writes the step logits of the batch sizes it serves itself, whole,
            # unless it asked for the shards while it was built (``megakernel_shards``, decided then)
            and getattr(sampler, "_megakernel_steps", None) is None
            # the gather after the draft is a collective: with DP attention the ranks hold different rows
            and not get_parallel().attn_dp_enabled
        )
        _SHARDS[sampler] = _Shards(sampler) if taken else None
    return _SHARDS[sampler]


@sglang_route(
    "sglang.srt.speculative.dspark_components.dspark_draft_sampler.DsparkDraftSampler._build_megakernel_steps",
    versions=_VERSIONS,
    around=True,
)
def _build_megakernel_steps(orig, self, megakernel_sampler):
    """A megakernel sampler's factory runs here: the sampler it builds for is named to it."""
    global _building
    previous, _building = _building, self
    try:
        return orig(self, megakernel_sampler)
    finally:
        _building = previous


def megakernel_shards(width: int, dtype, device):
    """For the factory of a megakernel sampler SGLang is building: the ``[max_bs, gamma, width]`` step
    logits of the rank's shard for its steps to write in place of SGLang's whole ``step_logits``, which
    are then gathered before a sampled accept as the tail's are; None when the whole ones are to be
    written (the routes are off, or the vocabulary is not split)."""
    sampler = _building
    if sampler is None:
        return None
    shards = _shards(sampler)  # its _megakernel_steps are not set yet
    if shards is None:
        return None
    return shards.rows(width, dtype, device, sampler.markov_head.vocab_shard.gather)


@sglang_route(
    "sglang.srt.speculative.dspark_components.dspark_draft_sampler.DsparkDraftSampler._markov_block",
    versions=_VERSIONS,
    around=True,
)
def _markov_block(orig, self, model_hidden, sample_hidden, anchor, bs: int):
    """The draft graph's tail: its steps keep their shards while it runs."""
    global _running
    previous, _running = _running, _shards(self)
    try:
        return orig(self, model_hidden, sample_hidden, anchor, bs)
    finally:
        _running = previous


@sglang_route(
    "sglang.srt.speculative.dspark_components.dspark_draft._draft_step", versions=_VERSIONS, around=True
)
def _draft_step(
    orig,
    markov_head,
    prev_tokens,
    base_logits,
    *,
    hidden_states,
    state,
    temperatures,
    noise,
    step,
    logits_out,
):
    """A step of the tail's block that keeps its logits, on a split vocabulary: SGLang's bias, then the
    shard kept and the token picked across the ranks."""
    shards = _running
    if shards is None or logits_out is None or markov_head.vocab_shard is None:
        return orig(
            markov_head,
            prev_tokens,
            base_logits,
            hidden_states=hidden_states,
            state=state,
            temperatures=temperatures,
            noise=noise,
            step=step,
            logits_out=logits_out,
        )
    bias, state = markov_head.step_bias(prev_tokens, hidden_states=hidden_states, state=state)
    tokens = shards.step(
        base_logits,
        bias,
        temperatures=temperatures,
        noise=noise,
        step=step,
        step_dtype=markov_head.step_logits_dtype(base_logits.dtype),
        shard=markov_head.vocab_shard,
    )
    return tokens, state


@sglang_route(
    "sglang.srt.speculative.dspark_components.dspark_draft.DraftBlockProposer.propose",
    versions=_VERSIONS,
    around=True,
)
def _propose(
    orig,
    self,
    *,
    batch,
    draft_input,
    verify_window,
    bs: int,
    device: str,
    target_model,
    sampling_info,
    anchor_prepared: bool = False,
):
    """A proposal of the draft graph's tail: before the accept, its step logits are gathered when a row
    is sampled."""
    proposal = orig(
        self,
        batch=batch,
        draft_input=draft_input,
        verify_window=verify_window,
        bs=bs,
        device=device,
        target_model=target_model,
        sampling_info=sampling_info,
        anchor_prepared=anchor_prepared,
    )
    sampler = self._draft_sampler
    shards = _SHARDS.get(sampler) if proposal.folded and sampler is not None else None
    if shards is not None:
        shards.settle(
            # SGLang's accept reads no draft logits of a step it takes as greedy (no sampling info either)
            sampler.step_logits,
            bs,
            greedy=sampling_info is None or bool(sampling_info.is_all_greedy),
        )
    return proposal
