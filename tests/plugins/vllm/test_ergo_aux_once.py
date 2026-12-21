# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's aux hidden states written once a decode step (CPU): Ergo's model writes them into column slices of its own
buffer; vLLM's graph manager copies them into persistent buffers of its own, and the speculator concatenates them into
its staged rows. The routes make both destinations the model's buffer before the capture, so each copy has the same
memory on both sides, and leave out the speculator's concatenation onto itself. A runner they do not take keeps vLLM's
buffers; the speculator's rows past its graph's are combined as vLLM combines them."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import aux_once

DECLARED = {r.callee.rsplit(".", 1)[-1]: r for r in hook.routes() if r.group == aux_once.ROUTE_ID}
CAPTURE = DECLARED["capture_model"].route
STORE = DECLARED["_store_hidden_states"].route
LAYERS, H, ROWS, SPEC_ROWS = (2, 17, 32, 47, 62), 8, 64, 21
WIDTH = len(LAYERS) * H


def test_the_routes_are_declared_on_the_ergo_nightly_as_one_group():
    assert {k: r.caller.rsplit(".", 2)[-2:] for k, r in DECLARED.items()} == {
        "capture_model": ["Worker", "_compile_or_warm_up_model"],
        "_store_hidden_states": ["DFlashSpeculator", "_prepare_graph_replay"],
    }
    assert {r.versions for r in DECLARED.values()} == {("0.35.0rc1.dev928",)}


# vLLM's own attribute: DFlashSpeculator's staged rows (image 36a9c105, vllm/v1/worker/gpu/spec_decode/dflash/
# speculator.py:124 / 134, read at 234 / 488), which the routes read and set (aux_once.py:94 / 103)
STAGED = "_aux_staging"


class Speculator(SimpleNamespace):
    """vLLM's DFlashSpeculator as the routes see it: its staged rows under vLLM's name, given at construction;
    ``written`` records every value a route sets there, the routes' effect on vLLM's object."""

    def __init__(self, staging, **fields):
        super().__init__(written=[], **fields, **{STAGED: staging})

    def __setattr__(self, name, value):
        if name == STAGED:
            self.written.append(value)
        super().__setattr__(name, value)


def runner(staging=True, ubatches=1, width=WIDTH, widest=14, spec_dtype=torch.bfloat16):
    target = SimpleNamespace(
        aux_staging=torch.randn(ROWS, width).bfloat16() if staging else None,
        use_aux_staging=True,
        num_ubatches=ubatches,
        aux_hidden_state_layers=LAYERS,
        config=SimpleNamespace(hidden_size=H),
    )
    manager = SimpleNamespace(
        aux_hidden_states=[], is_last_pp_rank=True, _capture_descs={0: [SimpleNamespace(num_tokens=widest)]}
    )
    speculator = Speculator(torch.zeros(SPEC_ROWS, len(LAYERS) * H, dtype=spec_dtype))
    return SimpleNamespace(
        model=SimpleNamespace(model=target),
        cudagraph_manager=manager,
        speculator=speculator,
        use_aux_hidden_state_outputs=True,
    )


@pytest.fixture
def captured(monkeypatch):
    """vLLM's capture_model, recording its calls."""
    calls = []
    monkeypatch.setattr(
        aux_once, "original", lambda route, callee=None: lambda self, **kw: calls.append(kw) or 7
    )
    yield calls
    env.reset_cache("AKLR_DISABLE")


@pytest.mark.parametrize("ubatches", [1, 2], ids=["one batch", "dual-batch overlap"])
def test_the_capture_takes_the_models_buffer(captured, ubatches):
    run = runner(ubatches=ubatches)
    staging = run.model.model.aux_staging
    assert CAPTURE(run, profile_only=True) == 7 and captured == [{"profile_only": True}]
    assert torch.count_nonzero(staging) == 0  # rows no forward wrote yet hold zeros, as the speculator's did
    bufs = run.cudagraph_manager.aux_hidden_states
    assert len(bufs) == len(LAYERS)
    for i, b in enumerate(bufs):
        assert b.shape == (ROWS, H) and b.stride() == (len(LAYERS) * H, 1)
        assert b.data_ptr() == staging.data_ptr() + i * H * staging.element_size()
    # the speculator's staged rows set, once, to the model's buffer's leading rows: an alias of the same memory
    (spec,) = run.speculator.written
    assert spec.shape == (SPEC_ROWS, WIDTH) and spec.data_ptr() == staging.data_ptr()
    # vLLM's copy of a step's aux into the manager's buffers: the same views on both sides
    n = 7
    aux = [staging[:n][:, i * H : (i + 1) * H] for i in range(len(LAYERS))]
    for i, a in enumerate(aux):
        dst = bufs[i][:n]
        assert dst.data_ptr() == a.data_ptr() and dst.stride() == a.stride() and dst.shape == a.shape


def test_the_capture_zeroes_a_buffer_made_under_inference_mode_from_outside_it(captured):
    # vLLM's model makes its aux buffer on its first forward, inside inference_mode; the worker's warm-up calls
    # capture_model outside it, and vLLM writes the views inside it again
    run = runner()
    with torch.inference_mode():
        run.model.model.aux_staging = torch.randn(ROWS, WIDTH).bfloat16()
    staging = run.model.model.aux_staging
    assert staging.is_inference() and not torch.is_inference_mode_enabled()
    assert CAPTURE(run, profile_only=False) == 7
    assert torch.count_nonzero(staging) == 0
    with torch.inference_mode():
        for b in run.cudagraph_manager.aux_hidden_states:
            b[:3] = 1
    assert torch.count_nonzero(staging) == 3 * WIDTH


@pytest.mark.parametrize(
    "run",
    [
        runner(staging=False),
        runner(width=4 * H),
        runner(widest=ROWS + 1),
    ],
    ids=["no buffer", "another width", "a wider graph"],
)
def test_any_other_runner_keeps_vllms_buffers(captured, run):
    assert CAPTURE(run, profile_only=False) is FallbackReason.OUT_OF_CONTRACT
    assert run.cudagraph_manager.aux_hidden_states == [] and run.speculator.written == []
    assert not captured


def test_a_speculator_staging_otherwise_keeps_its_own(captured):
    run = runner(spec_dtype=torch.float32)
    CAPTURE(run, profile_only=False)
    assert run.speculator.written == [] and len(run.cudagraph_manager.aux_hidden_states) == len(LAYERS)


def test_disabled(captured, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", aux_once.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    assert CAPTURE(runner(), profile_only=False) is FallbackReason.DISABLED


# vLLM's _concat_columns and _store_hidden_states (its DFlash speculator at the nightly), the stand-in and the reference


def concat_columns(parts):
    first = parts[0]
    width = first.shape[-1]
    if (
        first.dim() == 2
        and first.stride(1) == 1
        and all(
            p.shape == first.shape
            and p.stride() == first.stride()
            and p.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
            and p.storage_offset() == first.storage_offset() + i * width
            for i, p in enumerate(parts)
        )
        and first.stride(0) >= len(parts) * width
    ):
        return first.as_strided(
            (first.shape[0], len(parts) * width), (first.stride(0), 1), first.storage_offset()
        )
    return torch.cat(parts, dim=-1)


def vllms_store(self, num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens=0):
    start = 0
    if num_graph_tokens and self._aux_staging is not None:
        start = min(num_tokens, num_graph_tokens)
        torch.cat([h[:start] for h in aux_hidden_states], dim=-1, out=self._aux_staging[:start])
    if start == num_tokens:
        return
    hidden_states = self.model.combine_hidden_states(
        concat_columns([h[start:num_tokens] for h in aux_hidden_states]).to(self.dtype)
    )
    self.hidden_states[start:num_tokens].copy_(hidden_states)


def adjacent_rows(parts):
    first = parts[0]
    if first.dim() == 0:
        return None
    end = first.data_ptr()
    for part in parts:
        if (
            part.data_ptr() != end
            or part.stride() != first.stride()
            or part.shape[1:] != first.shape[1:]
            or part.dtype != first.dtype
            or part.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
        ):
            return None
        end += part.shape[0] * part.stride(0) * part.element_size()
    rows = sum(part.shape[0] for part in parts)
    return first.as_strided((rows, *first.shape[1:]), first.stride(), first.storage_offset())


def merge_ubatch_outputs(outputs):
    """vLLM's (ubatch_utils at the nightly) for the aux lists: each aux's micro-batch rows, adjacent rows of one buffer
    as their view, else concatenated."""
    merged = []
    for parts in zip(*outputs):
        view = adjacent_rows(list(parts))
        merged.append(torch.cat(parts, dim=0) if view is None else view)
    return merged


@pytest.fixture
def dflash(monkeypatch):
    name = "vllm.v1.worker.gpu.spec_decode.dflash.speculator"
    for part in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.worker.gpu.spec_decode",
                 "vllm.v1.worker.gpu.spec_decode.dflash"):  # fmt: skip
        monkeypatch.setitem(sys.modules, part, sys.modules.get(part) or types.ModuleType(part))
    module = types.ModuleType(name)
    # vLLM's own function (dflash/speculator.py:762), by its name, which the route imports (aux_once.py:124)
    module.__dict__.update({"_concat_columns": concat_columns})
    monkeypatch.setitem(sys.modules, name, module)


def speculator(staging, rows=SPEC_ROWS):
    """A DFlashSpeculator whose staged rows are ``staging``'s leading rows."""
    combine = SimpleNamespace(combine_hidden_states=lambda x: x[:, :H] * 2 + x[:, H : 2 * H])
    return Speculator(staging[:rows], model=combine, dtype=torch.float32, hidden_states=torch.zeros(ROWS, H))


@pytest.mark.parametrize("num_tokens, graph_tokens", [(7, 14), (14, 14), (30, 14), (40, 21)])
def test_the_staged_rows_are_left_as_written(dflash, num_tokens, graph_tokens):
    staging = torch.randn(ROWS, len(LAYERS) * H).bfloat16()
    aux = [staging[:num_tokens][:, i * H : (i + 1) * H] for i in range(len(LAYERS))]
    twin = staging.clone()
    ours, theirs = speculator(staging), speculator(twin)
    theirs_aux = [twin.as_strided(a.shape, a.stride(), a.storage_offset()) for a in aux]
    # the twin's aux are its own buffer's columns too: vLLM's concatenation writes the same values in place
    before = staging.clone()
    assert STORE(ours, num_tokens, None, aux, graph_tokens) is None
    vllms_store(theirs, num_tokens, None, theirs_aux, graph_tokens)
    assert torch.equal(staging, before)  # nothing written over the staged rows
    # the staged rows as vLLM's concatenation leaves them, never set by the route
    assert torch.equal(staging[:SPEC_ROWS], twin[:SPEC_ROWS]) and ours.written == []
    assert torch.equal(ours.hidden_states, theirs.hidden_states)


def test_aux_of_their_own_are_vllms(dflash):
    staging = torch.randn(ROWS, len(LAYERS) * H).bfloat16()
    aux = [torch.randn(10, H).bfloat16() for _ in LAYERS]
    assert STORE(speculator(staging), 10, None, aux, 14) is FallbackReason.OUT_OF_CONTRACT
    assert STORE(speculator(staging), 10, None, [staging[:10, i * H : (i + 1) * H] for i in range(5)], 0) is (
        FallbackReason.OUT_OF_CONTRACT
    )


@pytest.mark.parametrize("num_tokens, split, graph_tokens", [(40, 20, 21), (30, 13, 14), (14, 7, 14)])
def test_a_step_dual_batch_overlap_splits_is_left_as_written(dflash, num_tokens, split, graph_tokens):
    """Each micro-batch's aux written at its token offset of the model's buffer (Ergo's _staging), merged by vLLM into
    views of the buffer's rows from 0: the staged rows are left as written, as vLLM's concatenation would leave them."""
    staging = torch.randn(ROWS, len(LAYERS) * H).bfloat16()
    micro = [
        [staging[rows][:, i * H : (i + 1) * H] for i in range(len(LAYERS))]
        for rows in (slice(0, split), slice(split, num_tokens))
    ]
    aux = merge_ubatch_outputs(micro)
    for i, a in enumerate(aux):
        assert a.data_ptr() == staging.data_ptr() + i * H * staging.element_size() and a.shape == (
            num_tokens,
            H,
        )
    twin = staging.clone()
    ours, theirs = speculator(staging), speculator(twin)
    theirs_aux = [twin.as_strided(a.shape, a.stride(), a.storage_offset()) for a in aux]
    before = staging.clone()
    assert STORE(ours, num_tokens, None, aux, graph_tokens) is None
    vllms_store(theirs, num_tokens, None, theirs_aux, graph_tokens)
    assert torch.equal(staging, before)
    # the staged rows as vLLM's concatenation leaves them, never set by the route
    assert torch.equal(staging[:SPEC_ROWS], twin[:SPEC_ROWS]) and ours.written == []
    assert torch.equal(ours.hidden_states, theirs.hidden_states)


def test_micro_batches_vllm_concatenated_are_vllms(dflash):
    """Micro-batches written elsewhere than the staged rows (vLLM concatenates them): vLLM's concatenation."""
    staging = torch.randn(ROWS, len(LAYERS) * H).bfloat16()
    micro = [[torch.randn(n, H).bfloat16() for _ in LAYERS] for n in (10, 10)]
    assert (
        STORE(speculator(staging), 20, None, merge_ubatch_outputs(micro), 21)
        is FallbackReason.OUT_OF_CONTRACT
    )
