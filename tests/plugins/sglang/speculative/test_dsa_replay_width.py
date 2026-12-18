# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The width of the page-table copies a speculative decode round makes before its DSA graphs replay
(dsa_replay_width, sglang 1.0.0): the scheduler's host-side bound of the round's sequence lengths instead of the
whole table, with every column a graph reads written exactly as sglang writes it."""

from types import SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.speculative import dsa_replay_width

BACKEND = "sglang.srt.layers.attention.dsa_backend"
PRECOMPUTE = (
    "sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute.DeepseekSparseAttnBackendMTPPrecomputeMixin"
)
ROUTES = {declared.target: declared.route for declared in hook.routes()}
OUT_GRAPH = ROUTES[f"{BACKEND}.DeepseekSparseAttnBackend.init_forward_metadata_out_graph"]
WIDTH = ROUTES[f"{BACKEND}.DeepseekSparseAttnBackend._graph_page_table_width"]
DRAFT_REPLAY = ROUTES[f"{BACKEND}.DeepseekSparseAttnMultiStepBackend._init_forward_metadata_replay"]
PRECOMPUTE_DECODE = ROUTES[f"{PRECOMPUTE}._precompute_decode_mode"]

# a small model of sglang's tables: the request rows' width, the tokens a real page spans, draft tokens a request
FULL, SPAN, DRAFT_TOKENS, POOL, BS = 8192, 64, 6, 9, 4
# the columns the routes keep past the bound
KEPT, PAGE = dsa_replay_width.SLACK, dsa_replay_width.PAGE
UNWRITTEN = -7


def batch(bound, **changes):
    """A round's forward batch as the graph runners hand it to the backend: device lengths only, and the bound."""
    return SimpleNamespace(**{"seq_lens_cpu": None, "max_seq_len_host": bound, **changes})


class Backend:
    """sglang's DSA backend where a replay fills a graph's page tables: the gather of the requests' rows, their
    expansion to one row a draft token, the copy into the graph's buffers, and the real-page table from them."""

    def __init__(self):
        generator = torch.Generator().manual_seed(0)
        self.req_to_token = torch.randint(0, 1 << 20, (POOL, FULL), dtype=torch.int32, generator=generator)
        self.decode_cuda_graph_metadata = {BS: self.graph(BS * DRAFT_TOKENS)}
        self.widths = []

    @staticmethod
    def graph(rows):
        return SimpleNamespace(
            page_table_1=torch.full((rows, FULL), UNWRITTEN, dtype=torch.int32),
            real_page_table=torch.full((rows, FULL // SPAN), UNWRITTEN, dtype=torch.int32),
        )

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        """sglang's target verify and draft extend replay, its routed width asked where sglang asks it."""
        metadata = self.decode_cuda_graph_metadata[BS]
        width = WIDTH(table_width, self, metadata)
        self.widths.append(width)
        pages = self.req_to_token[forward_batch.req_pool_indices, :width]
        pages = torch.repeat_interleave(pages, repeats=DRAFT_TOKENS, dim=0)
        metadata.page_table_1[:, :width].copy_(pages)
        real = pages[:, torch.arange(0, width, SPAN)] // SPAN
        metadata.real_page_table[: real.shape[0], : real.shape[1]].copy_(real)


def table_width(backend, metadata):
    """sglang's ``_graph_page_table_width``: the graph's page table, whole."""
    return metadata.page_table_1.shape[1]


def replay(bound, lens, **changes):
    """One routed replay of a round whose requests hold ``lens`` tokens; the backend, and the batch's requests."""
    backend = Backend()
    requests = torch.arange(1, BS + 1)
    forward_batch = batch(bound, req_pool_indices=requests, seq_lens=torch.tensor(lens), **changes)
    OUT_GRAPH(Backend.init_forward_metadata_out_graph, backend, forward_batch)
    return backend, requests


def test_a_replay_copies_the_bound_and_its_slack_up_to_a_whole_page():
    backend, _ = replay(1000, [1000, 900, 20, 5])
    (width,) = backend.widths
    assert 1000 + KEPT <= width < 1000 + KEPT + PAGE
    assert width % PAGE == 0


def test_every_column_a_graph_reads_is_written_as_sglang_writes_it():
    lens = [1000, 900, 20, 5]
    backend, requests = replay(1000, lens)
    sglangs, _ = replay(None, lens)
    (width,) = backend.widths
    got, own = backend.decode_cuda_graph_metadata[BS], sglangs.decode_cuda_graph_metadata[BS]
    assert sglangs.widths == [FULL]
    # all of what sglang writes below the width, which holds every request's tokens and its draft tokens
    assert max(lens) + DRAFT_TOKENS <= width < FULL
    assert torch.equal(got.page_table_1[:, :width], own.page_table_1[:, :width])
    assert torch.equal(got.real_page_table[:, : width // SPAN], own.real_page_table[:, : width // SPAN])
    assert torch.equal(got.page_table_1[::DRAFT_TOKENS, :width], backend.req_to_token[requests, :width])
    # and nothing past it
    assert (got.page_table_1[:, width:] == UNWRITTEN).all()
    assert (got.real_page_table[:, width // SPAN :] == UNWRITTEN).all()


@pytest.mark.parametrize(
    "bound, changes",
    [
        (None, {}),
        (0, {}),
        # a host mirror of the lengths: the scheduler publishes no bound that round, an old one may be left
        (1000, {"seq_lens_cpu": torch.tensor([1000, 900, 20, 5])}),
        # a bound past the table
        (FULL - 1, {}),
        (FULL + 100, {}),
    ],
    ids=["no-bound", "zero-bound", "host-mirror", "bound-at-the-table", "bound-past-the-table"],
)
def test_without_a_usable_bound_a_replay_copies_the_whole_table(bound, changes):
    backend, _ = replay(bound, [1000, 900, 20, 5], **changes)
    assert backend.widths == [FULL]


def test_a_capture_copies_the_whole_table():
    backend = Backend()
    forward_batch = batch(1000, req_pool_indices=torch.arange(1, BS + 1))
    OUT_GRAPH(Backend.init_forward_metadata_out_graph, backend, forward_batch, in_capture=True)
    assert backend.widths == [FULL]


def test_the_width_is_sglangs_outside_a_replay():
    backend, _ = replay(1000, [1000, 900, 20, 5])
    metadata = backend.decode_cuda_graph_metadata[BS]
    assert WIDTH(table_width, backend, metadata) == FULL


def test_a_replay_that_raises_leaves_the_width_sglangs():
    backend = Backend()

    def raising(self, forward_batch, in_capture=False):
        raise RuntimeError("sglang's replay failed")

    with pytest.raises(RuntimeError, match="sglang's replay failed"):
        OUT_GRAPH(raising, backend, batch(1000))
    assert WIDTH(table_width, backend, backend.decode_cuda_graph_metadata[BS]) == FULL


class DraftSteps:
    """sglang's multi-step draft backend at a replay: the first step's backend precomputes what every step's graph
    takes, from the width of its own graph's page table."""

    def __init__(self):
        self.first = Backend()
        self.first.decode_cuda_graph_metadata = {BS: Backend.graph(BS)}
        self.attn_backends = [self.first]
        self.seen = []

    def precompute(self, backend, bs, req_pool_indices, seq_lens, seq_lens_cpu):
        """sglang's ``_precompute_decode_mode``: the requests' rows as wide as the graph's table."""
        metadata = backend.decode_cuda_graph_metadata[bs]
        max_len = metadata.page_table_1.shape[1]
        self.seen.append(metadata)
        pages = backend.req_to_token[req_pool_indices, :max_len].contiguous()
        return SimpleNamespace(page_indices=pages, max_len=max_len, real_page_table=metadata.real_page_table)

    def replay(self, forward_batch):
        """sglang's ``_init_forward_metadata_replay``."""
        precomputed = PRECOMPUTE_DECODE(
            self.precompute, self.first, BS, forward_batch.req_pool_indices, forward_batch.seq_lens, None
        )
        # the copy into each step's graph, as sglang's fused copy and its per-backend copy make it
        graph = self.first.decode_cuda_graph_metadata[BS]
        graph.page_table_1[:, : precomputed.max_len].copy_(precomputed.page_indices)
        return precomputed


def draft_replay(bound, **changes):
    steps = DraftSteps()
    forward_batch = batch(
        bound, req_pool_indices=torch.arange(1, BS + 1), seq_lens=torch.tensor([9] * BS), **changes
    )
    return steps, DRAFT_REPLAY(DraftSteps.replay, steps, forward_batch)


def test_the_draft_steps_precompute_the_bounded_columns():
    steps, precomputed = draft_replay(1000)
    graph = steps.first.decode_cuda_graph_metadata[BS]
    width = precomputed.max_len
    assert 1000 + KEPT <= width < 1000 + KEPT + PAGE
    assert precomputed.page_indices.shape == (BS, width)
    assert torch.equal(precomputed.page_indices, steps.first.req_to_token[1 : BS + 1, :width])
    assert torch.equal(graph.page_table_1[:, :width], precomputed.page_indices)
    assert (graph.page_table_1[:, width:] == UNWRITTEN).all()


def test_the_precompute_reads_the_graphs_own_buffers_but_for_the_width():
    steps, precomputed = draft_replay(1000)
    graph = steps.first.decode_cuda_graph_metadata[BS]
    (seen,) = steps.seen
    assert seen.page_table_1.shape == (BS, precomputed.max_len) != graph.page_table_1.shape
    # the narrowed table is the graph's own memory, and every other buffer the graph's own
    assert seen.page_table_1.data_ptr() == graph.page_table_1.data_ptr()
    assert precomputed.real_page_table is graph.real_page_table


def test_the_graphs_metadata_is_back_after_the_precompute():
    steps = DraftSteps()
    graph = steps.first.decode_cuda_graph_metadata[BS]
    draft_replay_on(steps, 1000)
    assert steps.first.decode_cuda_graph_metadata[BS] is graph

    def raising(backend, bs, req_pool_indices, seq_lens, seq_lens_cpu):
        raise RuntimeError("sglang's precompute failed")

    steps.precompute = raising
    with pytest.raises(RuntimeError, match="sglang's precompute failed"):
        draft_replay_on(steps, 1000)
    assert steps.first.decode_cuda_graph_metadata[BS] is graph


def draft_replay_on(steps, bound):
    forward_batch = batch(bound, req_pool_indices=torch.arange(1, BS + 1), seq_lens=torch.tensor([9] * BS))
    return DRAFT_REPLAY(DraftSteps.replay, steps, forward_batch)


@pytest.mark.parametrize(
    "bound, changes",
    [(None, {}), (1000, {"seq_lens_cpu": torch.tensor([9] * BS)}), (FULL, {})],
    ids=["no-bound", "host-mirror", "bound-at-the-table"],
)
def test_without_a_usable_bound_the_draft_steps_precompute_the_whole_table(bound, changes):
    steps, precomputed = draft_replay(bound, **changes)
    assert precomputed.max_len == FULL
    (seen,) = steps.seen
    assert seen is steps.first.decode_cuda_graph_metadata[BS]


def test_a_precompute_outside_a_replay_is_sglangs():
    steps = DraftSteps()
    precomputed = PRECOMPUTE_DECODE(steps.precompute, steps.first, BS, torch.arange(1, BS + 1), None, None)
    assert precomputed.max_len == FULL
