# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A captured DSpark draft graph's end as one launch (the draft monokernel's ``DraftTail`` and speculative/dspark's
sampler route), on stand-ins of sglang's sampler and of the ops: what the forward leaves to the sampler, who writes
the ids to verify, and that the held launch runs by itself wherever the one launch does not."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.monokernels.deepseek_v41_flash import draft, spec

ROUTES = {declared.target: declared.route for declared in hook.routes()}
CALL = ROUTES["sglang.srt.speculative.dspark_components.dspark_draft_sampler.DsparkDraftSampler.__call__"]
BUILD = ROUTES[
    "sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2._maybe_build_draft_sampler"
]
GAMMA, HC, HIDDEN = 5, 4, 8
DRAFTED = torch.arange(10, 10 + GAMMA)
ANCHOR = 7


@pytest.fixture
def graph(monkeypatch):
    """A draft whose op serves one block, its sampler built, inside a capture: ``launched`` lists the ops' calls,
    ``served`` is what the draft tail op answers."""
    state = SimpleNamespace(capturing=True, launched=[], served=None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)

    def draft_tail(**call):
        if state.served is not None:
            return state.served
        state.launched.append("draft_tail")
        call["combined"].fill_(1)
        call["tokens"].copy_(DRAFTED)
        call["block_ids"][:, 0] = call["draft_block_ids"][:, 0]
        call["block_ids"][:, 1:] = call["tokens"]
        return None

    def post_combine(layer, pending, pre, hc):
        state.launched.append("post_combine")
        return pending[1], torch.full((pending[1].shape[0], HIDDEN), 2, dtype=torch.bfloat16)

    monkeypatch.setattr(spec, "api_of", lambda name: {"deepseek_v41_flash_draft_tail": draft_tail}[name])
    monkeypatch.setattr(spec, "post_combine", post_combine)
    state.tail = draft.DraftTail()
    state.tail.rows = frozenset({GAMMA})
    model = SimpleNamespace(_megakernel=draft.MarkovEntries(None, state.tail))
    state.sampler = SimpleNamespace(
        model=model,
        gamma=GAMMA,
        query_token_num=GAMMA,
        out=torch.zeros(GAMMA, dtype=torch.int64),
        verify_ids=torch.zeros(2, GAMMA + 1, dtype=torch.int64),
    )
    state.tail.sampler = state.sampler
    return state


def owed(rows=GAMMA):
    bf = torch.bfloat16
    pending = (
        torch.zeros(rows, HIDDEN, dtype=bf),
        torch.zeros(rows, HC, HIDDEN, dtype=bf),
        torch.zeros(rows, HC, 1),
        torch.zeros(rows, HC, HC),
    )
    return pending, torch.zeros(rows, HC)


def ids():
    return torch.tensor([ANCHOR] + [0] * (GAMMA - 1))


def step(state):
    """SGLang's ``DsparkDraftSampler.__call__`` around the Markov block's step: its cat only with ``verify_ids``."""

    def sampler_call(self, hidden_states, input_ids):
        call = {"tokens": self.out.view(1, GAMMA), "draft_block_ids": input_ids.view(1, GAMMA)}
        if not state.tail.launch(hidden_states, call):
            state.launched.append("markov_block")
            self.out.copy_(DRAFTED)
        if self.verify_ids is not None:
            state.launched.append("cat")

    return sampler_call


def verified():
    return [ANCHOR, *DRAFTED.tolist()]


def test_one_launch_ends_the_captured_draft(graph):
    pending, pre = owed()
    x = graph.tail.hold(None, pending, pre, HC)
    assert x.shape == (GAMMA, HIDDEN) and graph.launched == []
    buffer = graph.sampler.verify_ids
    CALL(step(graph), graph.sampler, x, ids())
    assert graph.launched == ["draft_tail"]
    assert graph.sampler.verify_ids is buffer and buffer[0].tolist() == verified()
    assert buffer[1].tolist() == [0] * (GAMMA + 1)
    assert bool((x == 1).all()) and graph.tail.held is None and graph.tail.block_ids is None


def test_without_verify_ids(graph):
    graph.sampler.verify_ids = None
    x = graph.tail.hold(None, *owed(), HC)
    CALL(step(graph), graph.sampler, x, ids())
    assert graph.launched == ["draft_tail"] and graph.sampler.verify_ids is None


@pytest.mark.parametrize("why", ["op", "rows"])
def test_the_held_launch_runs_by_itself(graph, why):
    """The op falls back, or the sampler takes another tensor than the forward's."""
    x = graph.tail.hold(None, *owed(), HC)
    if why == "op":
        graph.served = FallbackReason.NO_SCHEMA
    CALL(step(graph), graph.sampler, x if why == "op" else x.clone(), ids())
    assert graph.launched == ["post_combine", "markov_block"]
    assert bool((x == 2).all()) and graph.sampler.verify_ids[0].tolist() == verified()


@pytest.mark.parametrize("why", ["eager", "rows", "no sampler", "nothing owed"])
def test_forward_computes_its_rows(graph, why):
    pending, pre = owed(2 * GAMMA if why == "rows" else GAMMA)
    graph.capturing = why != "eager"
    if why == "no sampler":
        graph.tail.sampler = None
    if why == "nothing owed":
        pending = (None, pending[1], None, None)
    assert graph.tail.hold(None, pending, pre, HC) is None
    CALL(step(graph), graph.sampler, torch.zeros(GAMMA, HIDDEN), ids())
    assert graph.launched == ["markov_block", "cat"]


def test_a_graph_that_never_ended_raises(graph):
    graph.tail.hold(None, *owed(), HC)
    with pytest.raises(RuntimeError, match="before its hidden states were computed"):
        graph.tail.hold(None, *owed(), HC)


def test_a_sampler_that_never_took_the_rows_raises(graph):
    x = graph.tail.hold(None, *owed(), HC)
    with pytest.raises(RuntimeError, match="other rows than its forward's"):
        CALL(lambda *args: None, graph.sampler, x, ids())


def test_the_built_sampler_turns_it_on(graph, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    graph.tail.sampler = None
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(decode_cuda_graph_runner=None))
    )
    assert BUILD(lambda self: None, worker) is None and graph.tail.sampler is None
    assert BUILD(lambda self: graph.sampler, worker) is graph.sampler and graph.tail.sampler is graph.sampler
