# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MLA decode route on a stand-in of sglang 1.0.0's Triton backend: the layer's KV goes through the backend's
per-layer router (kv_layers), its write with the forward's window write ids, as sglang's forward_decode does."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mla_decode import api

TARGET = "sglang.srt.layers.attention.triton_backend.TritonAttnBackend.forward_decode"
(DECODE,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

TOKENS, HEADS, SLOTS = 3, 16, 64


class Op:
    """mla_decode's api: takes every call, records what it was handed."""

    def __init__(self):
        self.calls = []

    def fallback_reason(self, **kwargs):
        return None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return torch.zeros(TOKENS, HEADS, 512)


class KVWriteLoc(SimpleNamespace):
    """sglang 1.0.0's KVWriteLoc, as far as the route builds one."""

    @classmethod
    def for_batch(cls, forward_batch, **locs):
        return cls(batch=forward_batch, **locs)


class LayerKV:
    """A layer's KV as sglang 1.0.0's KV layer router gives it: its buffers, and the writes made through it."""

    def __init__(self):
        self.keys, self.stores = torch.zeros(SLOTS, 1, 576, dtype=torch.bfloat16), []

    def key(self):
        return self.keys

    def store(self, *args):
        self.stores.append(args)


@pytest.fixture
def decode(monkeypatch):
    """A page-size-1 MLA decode on sglang 1.0.0's Triton backend, its pool reachable only through kv_layers."""
    triton_backend = ModuleType("sglang.srt.layers.attention.triton_backend")
    triton_backend.KVWriteLoc = KVWriteLoc
    monkeypatch.setitem(sys.modules, triton_backend.__name__, triton_backend)
    op = Op()
    monkeypatch.setattr(api, "mla_decode", op)
    kv = LayerKV()
    window_locs = {"swa": torch.arange(TOKENS)}
    backend = SimpleNamespace(
        use_mla=True,
        dcp_size=1,
        page_size=1,
        enable_deterministic=False,
        forward_metadata=SimpleNamespace(
            kv_indptr=torch.zeros(TOKENS + 1, dtype=torch.int32), kv_indices=None
        ),
        kv_layers=SimpleNamespace(read=lambda layer_id: kv, layer=lambda layer_id: kv),
        token_to_kv_pool=SimpleNamespace(),
        _window_write_locs=lambda: window_locs,
    )
    layer = SimpleNamespace(
        layer_id=5,
        k_scale=None,
        tp_k_head_num=1,
        tp_q_head_num=HEADS,
        qk_head_dim=576,
        v_head_dim=512,
        logit_cap=0.0,
        sliding_window_size=None,
        xai_temperature_len=None,
        scaling=192**-0.5,
    )
    q = torch.zeros(TOKENS, HEADS * 576, dtype=torch.bfloat16)
    k, v = torch.zeros(TOKENS, 1, 576), torch.zeros(TOKENS, 1, 512)
    batch = SimpleNamespace(out_cache_loc=torch.arange(TOKENS))
    return SimpleNamespace(
        op=op,
        kv=kv,
        window_locs=window_locs,
        layer=layer,
        k=k,
        run=lambda: DECODE(backend, q, k, v, layer, batch),
    )


def test_on_sglang_1_0_a_decode_writes_and_reads_the_layers_kv_through_kv_layers(decode):
    out = decode.run()
    assert out.shape == (TOKENS, HEADS * 512)
    ((layer, loc, k, v),) = decode.kv.stores
    assert layer is decode.layer and k is decode.k and loc.window_locs is decode.window_locs
    (call,) = decode.op.calls
    assert call["kv_cache"] is decode.kv.keys


def test_a_scaled_key_stays_on_sglang(decode):
    decode.layer.k_scale = torch.ones(())
    assert decode.run() is FallbackReason.OUT_OF_CONTRACT
    assert not decode.kv.stores and not decode.op.calls
