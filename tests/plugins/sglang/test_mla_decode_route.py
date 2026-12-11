# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MLA decode route (TritonAttnBackend.forward_decode, sglang 1.0.0) on a stand-in backend: sglang's own KV
write through its layer router (the window sub-pools' write ids with it), then one op call on the layer's latent
cache as the router reads it."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mla_decode import api

TARGET = "sglang.srt.layers.attention.triton_backend.TritonAttnBackend.forward_decode"
(ROUTE,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS, HEADS, WIDTH, LATENT, SLOTS, LAYER_ID = 3, 16, 576, 512, 64, 5


class Op:
    """mla_decode's api: takes every call, records what it was handed, in ``events``."""

    def __init__(self, events):
        self.events = events

    def fallback_reason(self, **kwargs):
        return None

    def __call__(self, **kwargs):
        self.events.append(("op", kwargs))
        return torch.zeros(kwargs["q"].shape[0], HEADS, LATENT)


class KVWriteLoc:
    """sglang 1.0.0's KVWriteLoc as the route builds one: the batch's write ids, with the window sub-pools'."""

    @classmethod
    def for_batch(cls, forward_batch, *, full_loc=None, window_locs=None):
        loc = cls()
        loc.batch, loc.full_loc, loc.window_locs = forward_batch, full_loc, window_locs
        return loc


@pytest.fixture
def decode(monkeypatch):
    """A page-size-1 MLA decode on sglang 1.0.0's Triton backend; ``run`` calls the route on it."""
    module = ModuleType("sglang.srt.layers.attention.triton_backend")
    module.KVWriteLoc = KVWriteLoc
    monkeypatch.setitem(sys.modules, module.__name__, module)
    events = []
    monkeypatch.setattr(api, "mla_decode", Op(events))

    pool = torch.zeros(SLOTS, 1, WIDTH, dtype=torch.bfloat16)
    windows = {"swa": torch.arange(ROWS)}

    def store(layer, loc, k, v):
        events.append(("store", (layer, loc, k, v)))

    layers = {LAYER_ID: SimpleNamespace(store=store)}
    reads = {LAYER_ID: SimpleNamespace(key=lambda: pool)}
    backend = SimpleNamespace(
        use_mla=True,
        dcp_size=1,
        page_size=1,
        enable_deterministic=False,
        forward_metadata=SimpleNamespace(
            kv_indptr=torch.arange(ROWS + 1, dtype=torch.int32) * 4,
            kv_indices=torch.arange(ROWS * 4, dtype=torch.int32),
        ),
        kv_layers=SimpleNamespace(layer=layers.__getitem__, read=reads.__getitem__),
        _window_write_locs=lambda: windows,
    )
    layer = SimpleNamespace(
        layer_id=LAYER_ID,
        k_scale=None,
        tp_k_head_num=1,
        tp_q_head_num=HEADS,
        qk_head_dim=WIDTH,
        v_head_dim=LATENT,
        scaling=WIDTH**-0.5,
        logit_cap=0.0,
        sliding_window_size=None,
        xai_temperature_len=None,
    )
    call = SimpleNamespace(
        events=events,
        pool=pool,
        windows=windows,
        backend=backend,
        layer=layer,
        batch=SimpleNamespace(out_cache_loc=torch.arange(ROWS)),
        q=torch.zeros(ROWS, HEADS * WIDTH, dtype=torch.bfloat16),
        k=torch.zeros(ROWS, 1, WIDTH, dtype=torch.bfloat16),
        v=torch.zeros(ROWS, 1, LATENT, dtype=torch.bfloat16),
    )
    call.run = lambda: ROUTE(call.backend, call.q, call.k, call.v, call.layer, call.batch)
    return call


def test_a_decode_writes_through_the_layer_router_then_runs_the_op_on_its_latent_cache(decode):
    output = decode.run()
    assert [event for event, _ in decode.events] == ["store", "op"]
    ((_, (layer, loc, k, v)), (_, kwargs)) = decode.events
    assert layer is decode.layer and k is decode.k and v is decode.v
    assert loc.batch is decode.batch and loc.window_locs is decode.windows and loc.full_loc is None
    assert kwargs["kv_cache"] is decode.pool and kwargs["q"].shape == (ROWS, HEADS, WIDTH)
    assert kwargs["kv_indptr"] is decode.backend.forward_metadata.kv_indptr
    assert output.shape == (ROWS, HEADS * LATENT)


def test_a_decode_without_saving_its_kv_writes_nothing(decode):
    ROUTE(decode.backend, decode.q, decode.k, decode.v, decode.layer, decode.batch, save_kv_cache=False)
    assert [event for event, _ in decode.events] == ["op"]
