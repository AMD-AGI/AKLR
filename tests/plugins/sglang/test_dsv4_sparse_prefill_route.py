# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's OPUS sparse prefill route (DeepseekV4HipRadixBackend._forward_prefill_opus, sglang 1.0.0) on a
stand-in backend and module: sglang's own preparation (the cached CSR state, the dequantized SWA and compressed
rows) feeds one dsv4_sparse_prefill call in place of opus_sparse_prefill, the compressed top-k first and the SWA
rows as the extend source for ratios 1 and 2; the inverse RoPE follows as in sglang; where the op falls back, sglang's
opus_sparse_prefill runs on the same inputs."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsv4_sparse_prefill import api

HIP = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
TARGET = f"{HIP}.DeepseekV4HipRadixBackend._forward_prefill_opus"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route

TOKENS, HEADS, DIM, SWA_ROWS, C_ROWS, WIDTH = 4, 16, 512, 6, 5, 3


class Op:
    """The op's api: records each call, returns ``result`` or a tensor of q's shape."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        return torch.full_like(kwargs["q"], 2.0)


def csr(rows):
    return (
        torch.zeros(TOKENS * WIDTH, dtype=torch.int32),
        torch.arange(TOKENS + 1, dtype=torch.int32) % rows,
    )


class Hip(ModuleType):
    """The hip radix backend's module, as the route reads it: its kernels record their calls."""

    def __init__(self):
        super().__init__(HIP)
        self.dequantized, self.combined, self.sglang_calls, self.inverse_rope = [], [], [], []
        # every step state the route built, in order
        self.states = states = []

        class State:
            def __init__(self, cache, swa_csr):
                self.cache, self.swa_csr = cache, swa_csr
                self.compressed_kv, self.topk_csr = {}, {}
                states.append(self)

        self._OpusPrefillState = State

    def combined_to_csr(self, indices, lens, row_start, row_end):
        self.combined.append((indices, lens, row_start, row_end))
        return csr(row_end)

    def dequantize_k_cache_paged_dsv4(self, cache, token_ids, *, page_size, out, layout):
        self.dequantized.append((cache, token_ids, page_size, layout))
        out.fill_(1.0)

    def opus_sparse_prefill(self, q, kv, csr_, attn_sink, softmax_scale, extend_kv=None, extend_csr=None):
        self.sglang_calls.append((q, kv, csr_, attn_sink, softmax_scale, extend_kv, extend_csr))
        return torch.full_like(q, 3.0)

    def _apply_inverse_rope(self, out, inv_rope):
        self.inverse_rope.append(inv_rope)
        out.add_(1.0)


class Workspace:
    def __init__(self):
        self.taken = []

    def get(self, rows):
        self.taken.append(rows)
        return torch.zeros(rows, 1, DIM, dtype=torch.bfloat16)


class Backend:
    """DeepseekV4HipRadixBackend as _forward_prefill_opus reads it."""

    softmax_scale = DIM**-0.5

    def __init__(self):
        self._opus_prefill_state = None
        self.opus_prefill_workspace = Workspace()
        self.swa_pool = torch.zeros(2, 8, dtype=torch.uint8)
        self.c_pool = torch.zeros(3, 8, dtype=torch.uint8)
        self.token_to_kv_pool = SimpleNamespace(
            get_swa_key_buffer_radix=lambda layer_id: self.swa_pool,
            get_swa_key_layout=lambda: "swa_layout",
        )
        self.built = []
        self.compressed = []

    def _build_opus_prefill_cache(self, forward_batch, core_attn_metadata, num_tokens):
        self.built.append(num_tokens)
        return SimpleNamespace(
            num_qo_tokens=num_tokens,
            c0_combined_indices=torch.zeros(num_tokens, WIDTH, dtype=torch.int32),
            c0_combined_lens=torch.full((num_tokens,), WIDTH, dtype=torch.int32),
            swa_token_ids=torch.arange(SWA_ROWS),
            swa_page_size=64,
        )

    def _opus_compressed_inputs(self, state, layer_id, compress_ratio, core_attn_metadata):
        self.compressed.append((state, layer_id, compress_ratio, core_attn_metadata))
        return torch.zeros(C_ROWS, DIM, dtype=torch.bfloat16), csr(C_ROWS)


@pytest.fixture
def hip(monkeypatch):
    module = Hip()
    monkeypatch.setitem(sys.modules, HIP, module)
    return module


@pytest.fixture
def op(monkeypatch):
    recorded = Op()
    monkeypatch.setattr(api, "dsv4_sparse_prefill", recorded)
    return recorded


def query():
    return torch.zeros(TOKENS, HEADS, DIM, dtype=torch.bfloat16)


ATTN_SINK = torch.zeros(HEADS, dtype=torch.float32)
METADATA = SimpleNamespace()
BATCH = SimpleNamespace()


def run(backend, compress_ratio, inv_rope=None, q=None):
    return ROUTE(
        backend, query() if q is None else q, 3, compress_ratio, BATCH, METADATA, ATTN_SINK, inv_rope
    )


def test_the_route_takes_sglangs_parameters():
    assert list(inspect.signature(ROUTE).parameters) == [
        "self",
        "q",
        "layer_id",
        "compress_ratio",
        "forward_batch",
        "core_attn_metadata",
        "attn_sink",
        "inv_rope",
    ]


def test_the_route_is_declared_for_the_tested_sglang():
    assert DECLARED.versions == ("1.0.0",)
    assert not DECLARED.around


def test_the_swa_layers_go_to_the_op_without_an_extend_source(hip, op):
    backend = Backend()

    output = run(backend, 0)

    (call,) = op.calls
    (state,) = hip.states
    assert call["kv"].shape == (SWA_ROWS, DIM) and bool((call["kv"] == 1.0).all())
    assert call["indices"] is state.swa_csr[0] and call["indptr"] is state.swa_csr[1]
    assert call["attn_sink"] is ATTN_SINK
    assert call["sm_scale"] == Backend.softmax_scale
    assert call["q"].shape == (TOKENS, HEADS, DIM)
    assert "extend_kv" not in call and "extend_indices" not in call and "extend_indptr" not in call
    assert hip.sglang_calls == []
    assert bool((output == 2.0).all())


def test_the_compressed_top_k_goes_first_and_the_swa_rows_extend_it(hip, op):
    backend = Backend()

    run(backend, 1)

    (call,) = op.calls
    (state,) = hip.states
    assert backend.compressed == [(state, 3, 1, METADATA)]
    assert call["kv"].shape == (C_ROWS, DIM)
    assert int(call["indptr"][-1]) == TOKENS % C_ROWS
    assert call["extend_kv"].shape == (SWA_ROWS, DIM)
    assert call["extend_indices"] is state.swa_csr[0] and call["extend_indptr"] is state.swa_csr[1]


def test_sglangs_preparation_runs_as_sglang_runs_it(hip, op):
    backend = Backend()

    run(backend, 0)
    run(backend, 2)

    # the cache and its SWA CSR are built once for the step's token count
    assert backend.built == [TOKENS]
    assert len(hip.combined) == 1 and hip.combined[0][2:] == (0, SWA_ROWS)
    # the layer's SWA rows are dequantized at every call, from its own pool, by the pool's layout
    assert [(cache is backend.swa_pool, page, layout) for cache, _, page, layout in hip.dequantized] == [
        (True, 64, "swa_layout"),
        (True, 64, "swa_layout"),
    ]
    assert backend.opus_prefill_workspace.taken == [SWA_ROWS, SWA_ROWS]


def test_another_token_count_rebuilds_the_state(hip, op):
    backend = Backend()

    run(backend, 0)
    run(backend, 0, q=torch.zeros(TOKENS + 1, HEADS, DIM, dtype=torch.bfloat16))

    assert backend.built == [TOKENS, TOKENS + 1]


def test_the_inverse_rope_follows_the_ops_output(hip, op):
    inv_rope = (torch.zeros(8, 64), torch.zeros(TOKENS, dtype=torch.int64))

    output = run(Backend(), 0, inv_rope=inv_rope)

    assert hip.inverse_rope == [inv_rope]
    assert bool((output == 3.0).all())


@pytest.mark.parametrize("compress_ratio", [0, 2])
def test_the_ops_fallback_runs_sglangs_kernel_on_the_same_inputs(hip, monkeypatch, compress_ratio):
    op = Op(FallbackReason.NO_WORKLOAD)
    monkeypatch.setattr(api, "dsv4_sparse_prefill", op)
    backend = Backend()
    inv_rope = (torch.zeros(8, 64), torch.zeros(TOKENS, dtype=torch.int64))

    output = run(backend, compress_ratio, inv_rope=inv_rope)

    (call,) = op.calls
    ((q, kv, csr_, attn_sink, scale, extend_kv, extend_csr),) = hip.sglang_calls
    assert kv is call["kv"] and csr_ == (call["indices"], call["indptr"])
    assert attn_sink is ATTN_SINK and scale == Backend.softmax_scale
    if compress_ratio:
        assert extend_kv is call["extend_kv"] and extend_csr == (
            call["extend_indices"],
            call["extend_indptr"],
        )
    else:
        assert extend_kv is None and extend_csr is None
    # sglang's result, then its inverse RoPE: nothing is done twice
    assert len(backend.built) == 1 and len(hip.dequantized) == 1
    assert hip.inverse_rope == [inv_rope]
    assert bool((output == 4.0).all())


def test_the_contract_disabled_leaves_the_whole_method_to_sglang(hip, op, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", "dsv4_sparse_prefill@1.0")
    env.reset_cache()
    backend = Backend()
    assert run(backend, 1) is FallbackReason.DISABLED
    assert not op.calls and not backend.built and not hip.dequantized and not backend.compressed
