# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The page-table copies before a speculative round's DSA graphs, as wide as the round's sequences.

Before each graph of a speculative decode round replays (the draft steps, the target verify, the draft extend),
SGLang's DSA backend refreshes the graph's page table from ``req_to_token``: it gathers the batch's rows, repeats
them once a draft token, copies them into the graph's buffer and derives the real-page table. Where the round
carries no host mirror of the sequence lengths, the backend sizes all of that by the table's own width, the
model's whole context (``_eager_max_seqlen_k``: "use the static width to avoid rank-divergent D2H syncs"): for
GLM-5.3-Flash 1,048,843 columns a row, 1.2 GB a copy at 48 requests of 6 draft tokens, for sequences of a few
thousand tokens.

The scheduler already publishes a host-side bound of the round's lengths for exactly this
(``ForwardBatch.max_seq_len_host``), which the DSA backend does not read. These steps hand it over: within a
replay, the width SGLang's own code copies is that bound plus ``SLACK``, up to a whole ``PAGE``. Nothing else of
SGLang's code changes: the same gathers, copies and kernels run on fewer columns, and every column below the
width holds what SGLang writes there. The columns past it keep what an earlier replay left, which no kernel
reads: the graphs' kernels take a row's length from the sequence lengths.

A round without the bound, with a host mirror, or whose bound reaches the table's width runs SGLang's code as it
is, and so does a capture.
"""

from __future__ import annotations

import contextvars

from aklr.plugins.sglang.hook import sglang_route

__all__: list[str] = []

_VERSIONS = ("1.0.0",)
_BACKEND = "sglang.srt.layers.attention.dsa_backend"
_PRECOMPUTE = (
    "sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute.DeepseekSparseAttnBackendMTPPrecomputeMixin"
)

# Columns kept past the scheduler's bound. The bound is of host-side lengths, which under overlap scheduling lag
# the device's by the round still in flight (at most one round's draft tokens), and the draft extend reads the
# round's own draft tokens past them: a few tens of columns at the largest draft trees.
SLACK = 512
# The width is a multiple of it: SGLang's allocation page, and so of the real page every table is strided by.
PAGE = 256


# The bound of the replay under way, in tokens; None outside one, and in one that copies the whole table.
_BOUND: contextvars.ContextVar[int | None] = contextvars.ContextVar("aklr_dsa_replay_bound", default=None)


def _bound(forward_batch) -> int | None:
    """The scheduler's bound of the round's sequence lengths, where it published one for this round: it sets one
    at every speculative round that keeps no host mirror of the lengths, and leaves an old one where it keeps a
    mirror."""
    if getattr(forward_batch, "seq_lens_cpu", None) is not None:
        return None
    return getattr(forward_batch, "max_seq_len_host", None) or None


def _width(full: int, bound: int | None) -> int:
    """The columns a replay copies of a table ``full`` wide."""
    if bound is None:
        return full
    return min(full, (bound + SLACK + PAGE - 1) // PAGE * PAGE)


def _replay(orig, self, forward_batch, bound, *args):
    """SGLang's replay with the round's bound in reach of the steps below."""
    if bound is None:
        return orig(self, forward_batch, *args)
    token = _BOUND.set(bound)
    try:
        return orig(self, forward_batch, *args)
    finally:
        _BOUND.reset(token)


class _Narrowed:
    """A graph's metadata with its page table cut to the columns a replay copies: the same memory, read by
    SGLang's precompute for its width."""

    def __init__(self, metadata, page_table_1):
        self._metadata = metadata
        self.page_table_1 = page_table_1

    def __getattr__(self, name):
        return getattr(self._metadata, name)


@sglang_route(
    f"{_BACKEND}.DeepseekSparseAttnBackend.init_forward_metadata_out_graph", versions=_VERSIONS, around=True
)
def _init_forward_metadata_out_graph(orig, self, forward_batch, in_capture=False):
    """The target verify's and the draft extend's replay: a capture builds the graph's buffers at their width."""
    return _replay(orig, self, forward_batch, None if in_capture else _bound(forward_batch), in_capture)


@sglang_route(
    f"{_BACKEND}.DeepseekSparseAttnBackend._graph_page_table_width", versions=_VERSIONS, around=True
)
def _graph_page_table_width(orig, self, metadata):
    """The columns SGLang's replay gathers, repeats and copies, and derives the real-page table from."""
    return _width(orig(self, metadata), _BOUND.get())


@sglang_route(
    f"{_BACKEND}.DeepseekSparseAttnMultiStepBackend._init_forward_metadata_replay",
    versions=_VERSIONS,
    around=True,
)
def _init_forward_metadata_replay(orig, self, forward_batch):
    """The draft steps' replay: one precompute, copied into every step's graph."""
    return _replay(orig, self, forward_batch, _bound(forward_batch))


@sglang_route(f"{_PRECOMPUTE}._precompute_decode_mode", versions=_VERSIONS, around=True)
def _precompute_decode_mode(orig, self, bs, req_pool_indices, seq_lens, seq_lens_cpu):
    """SGLang's precompute takes its width from the graph's page table, so for the call it sees that table cut
    to the replay's columns; the copies that follow take the precompute's width and the graph's own buffers."""
    graphs = self.decode_cuda_graph_metadata
    metadata = graphs[bs]
    table = metadata.page_table_1
    width = table.shape[1] if table is not None else 0
    narrow = _width(width, _BOUND.get())
    if narrow >= width:
        return orig(self, bs, req_pool_indices, seq_lens, seq_lens_cpu)
    graphs[bs] = _Narrowed(metadata, table[:, :narrow])
    try:
        return orig(self, bs, req_pool_indices, seq_lens, seq_lens_cpu)
    finally:
        graphs[bs] = metadata
