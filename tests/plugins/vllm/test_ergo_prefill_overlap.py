# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's decoder layer on a prefill step in row blocks, its boundaries on CUs of their own (CPU): the route gives what
vLLM's layer gives, each block's wo and MoE on the compute's stream (the MoE's shared expert on the compute's aux
stream), its two boundaries on the boundaries' stream, each reading and writing its own rows. Streams and events are
stand-ins that record the order; the boundary is a row-wise stand-in for the fused launch."""

import contextlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import prefill_overlap

MINE = [r for r in hook.routes() if r.route.__module__ == prefill_overlap.__name__]
ROUTES = {r.callee.rsplit(".", 1)[-1]: r.route for r in MINE}
# the layer's own body: ergo.layer's route hands it a step first
LAYER, AUX = prefill_overlap._layer, ROUTES["aux_stream"]
H, Q = 16, 4


class Stream:
    """A stream that runs its work at once and records which stream issued what."""

    def __init__(self, name, log):
        self.name, self.log = name, log

    def record_event(self):
        return self.name

    def wait_event(self, event):
        self.log.append((self.name, "waits", event))

    def wait_stream(self, other):
        self.log.append((self.name, "waits", other.name))


class ErgoMoE:
    """vLLM's MoE as the route calls it: (routed partial, shared partial) of its rows, the shared expert on the stream
    aux_stream() names."""

    def __init__(self, log):
        self.log, self.akr_experts = log, SimpleNamespace(serves=lambda x: True)
        self.shared_expert_output_norm = SimpleNamespace(scale=torch.full((H,), 0.5))

    def __call__(self, x):
        aux = AUX()
        self.log.append((torch.cuda.current_stream().name, "routed", x.shape[0]))
        self.log.append(("vllm aux" if isinstance(aux, FallbackReason) else aux.name, "shared", x.shape[0]))
        return x * 3, x * 5


def boundary(partial, residual, post_w, bcoef, rcoef, next_w, eps, shared=None, shared_scale=None):
    """Row-wise: the new residual and the next input."""
    out = residual * rcoef + bcoef * post_w * partial.float()
    if shared is not None:
        out = out + shared.float() * shared_scale
    return out, (out * next_w).bfloat16()


@pytest.fixture
def ergo(monkeypatch):
    """vLLM's module names the route imports, the CUDA stream calls as stand-ins, the boundaries' communicator, and a
    process whose queues rocprofiler-sdk intercepts inline."""
    log = []
    main = Stream("main", log)
    current = [main]

    @contextlib.contextmanager
    def stream(s):
        current.append(s)
        yield
        current.pop()

    class Comm:
        def allreduce_residual_norm(self, partial, residual, *args, shared=None, shared_scale=None, residual_out=None,
                                    next_input=None):  # fmt: skip
            log.append((current[-1].name, "boundary", partial.shape[0]))
            out, nxt = boundary(partial, residual, *args, shared=shared, shared_scale=shared_scale)
            residual_out.copy_(out)
            next_input.copy_(nxt)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current[-1])
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    # the route frees its blocks in stream order; a record_stream block is reused by no later block of a step
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: pytest.fail("record_stream"))
    monkeypatch.setattr(prefill_overlap, "MIN_ROWS", 8)
    monkeypatch.setattr(prefill_overlap, "FOUR_BLOCKS_ROWS", 32)
    monkeypatch.setenv("ROCPROFILER_QUEUE_INTERPOSITION", "1")
    streams = (Stream("boundary", log), Comm(), Stream("compute", log), Stream("aux", log))
    monkeypatch.setitem(prefill_overlap._STREAMS, torch.device("cpu"), streams)
    modules = {"vllm.models.ergo.amd.moe": SimpleNamespace(ErgoMoE=ErgoMoE),
               "vllm.v1.worker.ubatching": SimpleNamespace(dbo_enabled=lambda: False),
               "amd_kernels.norm": SimpleNamespace(allreduce_residual_norm_blocker=lambda *a, **k: None)}  # fmt: skip
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(vars(attrs))
        monkeypatch.setitem(sys.modules, name, module)
    return log


def layer(log):
    """ErgoDecoderLayer as the route reads it."""
    wo = torch.linspace(-1, 1, Q * H).view(H, Q)

    def core(positions, x):
        log.append((torch.cuda.current_stream().name, "attention", x.shape[0]))
        return x[:, :Q] * 2

    def wo_proj(attention, a):
        log.append((torch.cuda.current_stream().name, "wo", a.shape[0]))
        return (a.float() @ wo.t()).bfloat16()

    def weights(seed):
        return tuple(1 + torch.rand(H, generator=torch.Generator().manual_seed(seed + i)) for i in range(3))

    post_attn, post_ffn, norms = weights(1), weights(4), weights(7)
    return SimpleNamespace(
        attention=SimpleNamespace(core=core, akr=SimpleNamespace(wo_proj=wo_proj)),
        feed_forward=ErgoMoE(log),
        mono=None,
        attn_boundary=SimpleNamespace(comms=[object()]),
        ffn_boundary=SimpleNamespace(comms=[object()]),
        post_attention_norm=SimpleNamespace(weight=post_attn[0], variance_epsilon=1e-6),
        post_attention_residual=SimpleNamespace(
            branch_coefficient=post_attn[1], residual_coefficient=post_attn[2]
        ),
        ffn_norm=SimpleNamespace(weight=norms[0]),
        post_ffn_norm=SimpleNamespace(weight=post_ffn[0], variance_epsilon=1e-6),
        post_ffn_residual=SimpleNamespace(branch_coefficient=post_ffn[1], residual_coefficient=post_ffn[2]),
    ), SimpleNamespace(weight=norms[1])


def vllms(lyr, next_norm, positions, residual, x):
    """ErgoDecoderLayer.forward with the stand-ins: the whole step at once on one stream."""
    a = lyr.attention.akr.wo_proj(lyr.attention, lyr.attention.core(positions, x))
    pa, pr = lyr.post_attention_norm, lyr.post_attention_residual
    mid, ffn_in = boundary(
        a, residual, pa.weight, pr.branch_coefficient, pr.residual_coefficient, lyr.ffn_norm.weight, 0
    )
    routed, shared = lyr.feed_forward(ffn_in)
    pf, fr = lyr.post_ffn_norm, lyr.post_ffn_residual
    scale = lyr.feed_forward.shared_expert_output_norm.scale
    return boundary(routed, mid, pf.weight, fr.branch_coefficient, fr.residual_coefficient, next_norm.weight, 0,
                    shared=shared, shared_scale=scale)  # fmt: skip


@pytest.mark.parametrize("rows, n_blocks", [(40, 4), (24, 2)], ids=["4 blocks", "2 blocks"])
def test_a_prefill_step_gives_vllms_layer_with_its_boundaries_on_their_own_cus(ergo, rows, n_blocks):
    lyr, next_norm = layer(ergo)
    positions, residual = torch.arange(rows), torch.randn(rows, H)
    x = torch.randn(rows, H).bfloat16()
    want = vllms(lyr, next_norm, positions, residual, x)
    ergo.clear()
    got = LAYER(lyr, positions, residual, x, next_norm)
    assert all(torch.equal(g, w) for g, w in zip(got, want, strict=True))
    # attention on every row on vLLM's stream; per block wo and the MoE on the compute's CUs, the boundaries on theirs
    work = [(s, what, n) for s, what, n in ergo if what != "waits"]
    size = rows // n_blocks
    assert work[0] == ("main", "attention", rows)
    assert sorted(set(work[1:])) == [("aux", "shared", size), ("boundary", "boundary", size), ("compute", "routed", size),
                                     ("compute", "wo", size)]  # fmt: skip
    assert [w[1] for w in work].count("boundary") == 2 * n_blocks
    assert ergo[-2:] == [("main", "waits", "compute"), ("main", "waits", "boundary")]
    # outside the route, the MoE's shared expert is on vLLM's aux stream
    assert AUX() is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize("case", ["below MIN_ROWS", "graph capture", "legacy queue intercept"])
def test_a_step_the_route_cannot_split_is_vllms(ergo, monkeypatch, case):
    lyr, next_norm = layer(ergo)
    rows = 7 if case == "below MIN_ROWS" else 40
    if case == "graph capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    if case == "legacy queue intercept":
        monkeypatch.setenv("ROCPROFILER_QUEUE_INTERPOSITION", "0")
    got = LAYER(lyr, torch.arange(rows), torch.randn(rows, H), torch.randn(rows, H).bfloat16(), next_norm)
    assert got is FallbackReason.OUT_OF_CONTRACT
    assert ergo == []


def test_the_boundaries_cus_spread_over_the_xcds_under_either_numbering():
    cus = prefill_overlap.boundary_cus(256)
    assert len(cus) == 96
    assert {sum(cu // 32 == x for cu in cus) for x in range(8)} == {12}
    assert {sum(cu % 8 == r for cu in cus) for r in range(8)} == {12}
