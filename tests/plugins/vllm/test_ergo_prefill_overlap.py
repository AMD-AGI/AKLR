# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's decoder layer on a prefill step in row blocks, its boundaries on CUs of their own (CPU): the route gives what
vLLM's layer gives, each block's wo and MoE on the compute's stream (the MoE's shared expert on the compute's aux
stream), its two boundaries on the boundaries' stream, each reading and writing its own rows. Streams and events are
stand-ins that record the order; the boundary is a row-wise stand-in for the fused launch."""

import contextlib
import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import layer as layer_routes
from aklr.plugins.vllm.models.ergo import prefill_overlap

MINE = [r for r in hook.routes() if r.route.__module__ == prefill_overlap.__name__]
ROUTES = {r.callee.rsplit(".", 1)[-1]: r.route for r in MINE}
# the layer's own body: ergo.layer's route hands it a step first (its LAYERS)
LAYER = next(body for body, _ in layer_routes.LAYERS if body.__module__ == prefill_overlap.__name__)
AUX = ROUTES["aux_stream"]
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
    prefill_overlap.forget()
    monkeypatch.setenv("ROCPROFILER_QUEUE_INTERPOSITION", "1")
    made = (Stream("boundary", log), Comm(), Stream("compute", log), Stream("aux", log))
    monkeypatch.setattr(prefill_overlap, "streams", lambda device, hidden: made)
    modules = {"vllm.models.ergo.amd.moe": SimpleNamespace(ErgoMoE=ErgoMoE),
               "vllm.v1.worker.ubatching": SimpleNamespace(dbo_enabled=lambda: False),
               "amd_kernels.norm": SimpleNamespace(allreduce_residual_norm_blocker=lambda *a, **k: None)}  # fmt: skip
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(vars(attrs))
        monkeypatch.setitem(sys.modules, name, module)
    yield log
    prefill_overlap.forget()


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


@pytest.mark.parametrize("case", ["below MIN_ROWS", "graph capture", "CU masks that do not hold"])
def test_a_step_the_route_cannot_split_is_vllms(ergo, monkeypatch, case):
    lyr, next_norm = layer(ergo)
    rows = 7 if case == "below MIN_ROWS" else 40
    if case == "graph capture":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    if case == "CU masks that do not hold":
        monkeypatch.setattr(prefill_overlap, "streams", lambda device, hidden: None)
    got = LAYER(lyr, torch.arange(rows), torch.randn(rows, H), torch.randn(rows, H).bfloat16(), next_norm)
    assert got is FallbackReason.OUT_OF_CONTRACT
    assert ergo == []


def test_the_boundaries_cus_spread_over_the_xcds_under_either_numbering():
    cus = prefill_overlap.boundary_cus(256)
    assert len(cus) == 96
    assert {sum(cu // 32 == x for cu in cus) for x in range(8)} == {12}
    assert {sum(cu % 8 == r for cu in cus) for r in range(8)} == {12}


@pytest.fixture
def made(monkeypatch, caplog):
    """The first step's stream making as on a TP rank of 256 CUs, every CU-mask call a stand-in: what mask_again was
    asked (CUs of the mask) and the CUs each stream then ran on (its mask's, unless OVER names it), the other ranks'
    verdicts (OTHERS), the warnings."""
    state = SimpleNamespace(asked=[], over=set(), others=[None], raises=None, comm=object())

    def mask_again(device, stream, cus, total):
        state.asked.append(len(cus))
        if state.raises:
            raise RuntimeError(state.raises)
        return total if len(cus) in state.over else len(cus)

    def all_gather_object(out, obj, group=None):
        out[:] = [obj, *state.others]

    monkeypatch.setattr(prefill_overlap, "masked_stream", lambda device, cus, total: f"stream of {len(cus)}")
    monkeypatch.setattr(prefill_overlap, "mask_again", mask_again)
    monkeypatch.setattr(prefill_overlap.dist, "get_world_size", lambda group=None: 1 + len(state.others))
    monkeypatch.setattr(prefill_overlap.dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=256)
    )
    caplog.set_level(logging.WARNING, logger=prefill_overlap.__name__)
    state.log = caplog  # the module's warnings, as logged
    tp = SimpleNamespace(rank_in_group=0, cpu_group="cpu group")
    modules = {"amd_kernels.norm": SimpleNamespace(prepare_ergo_boundary_comm=lambda *a, **k: state.comm),
               "vllm.distributed": SimpleNamespace(get_tp_group=lambda: tp)}  # fmt: skip
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(vars(attrs))
        monkeypatch.setitem(sys.modules, name, module)
    prefill_overlap.forget()
    yield state
    prefill_overlap.forget()


@pytest.mark.parametrize(
    "env", [{"ROCPROFILER_QUEUE_INTERPOSITION": "1"}, {"ROCPROFILER_REGISTER_ENABLED": "0"}]
)
def test_streams_that_keep_their_masks_as_made_are_used_as_made(made, monkeypatch, env):
    monkeypatch.delenv("ROCPROFILER_QUEUE_INTERPOSITION", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    got = prefill_overlap.streams(torch.device("cpu"), H)
    assert got == ("stream of 96", made.comm, "stream of 160", "stream of 160")
    assert made.asked == []
    # made once a device
    assert prefill_overlap.streams(torch.device("cpu"), H) is got


def test_under_the_legacy_intercept_each_stream_gets_its_mask_again(made, monkeypatch):
    monkeypatch.setenv("ROCPROFILER_QUEUE_INTERPOSITION", "0")
    got = prefill_overlap.streams(torch.device("cpu"), H)
    assert got == ("stream of 96", made.comm, "stream of 160", "stream of 160")
    assert made.asked == [96, 160, 160]
    assert prefill_overlap.streams(torch.device("cpu"), H) is got and made.asked == [96, 160, 160]


@pytest.mark.parametrize("case", ["a stream over its mask", "another rank's", "a failed call"])
def test_masks_that_do_not_hold_on_any_rank_turn_the_route_off_once(made, monkeypatch, case):
    monkeypatch.setenv("ROCPROFILER_QUEUE_INTERPOSITION", "0")
    if case == "a stream over its mask":
        made.over = {160}
    if case == "another rank's":
        made.others = [None, "a stream of 96 CUs ran on 256"]
    if case == "a failed call":
        made.raises = "aklr: hsa_amd_queue_cu_set_mask returned 0x1001"
    assert prefill_overlap.streams(torch.device("cpu"), H) is None
    assert prefill_overlap.streams(torch.device("cpu"), H) is None
    warnings = [r.getMessage() for r in made.log.records if r.name == prefill_overlap.__name__]
    assert len(warnings) == 1 and "the CU masks do not hold" in warnings[0]
    # no half split: either every stream keeps its mask or the route serves no step
    assert made.asked == {"a stream over its mask": [96, 160], "another rank's": [96, 160, 160],
                          "a failed call": [96]}[case]  # fmt: skip
