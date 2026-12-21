# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's draft attention at one request on 128 workgroups (CPU): the route launches amd_kernels' few-request main
and combine with G 128 where its host passes the CU count, every other argument as the host passes it; another
request count, another draft attention, a GPU with fewer CUs or the route turned off is amd_kernels' own."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import draft_attn_g

(ROUTE,) = (
    declared.route for declared in hook.routes() if declared.route.__module__ == draft_attn_g.__name__
)
PACKAGE = "amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k"


@pytest.fixture
def host(monkeypatch):
    """amd_kernels' host as the route reads it, its launches kept, on a GPU of 256 CUs."""
    launches = []
    gpu = SimpleNamespace(cus=256)  # a test sets fewer
    host = SimpleNamespace(
        _cu_count=lambda device: gpu.cus,
        _merge_partials=lambda device: partials,
        _kernel=SimpleNamespace(LOG2E=1.4426950409),
        _merge_main=lambda *config: ("main", config),
        _merge_combine=lambda *config: ("combine", config),
        merge_combine_cfg=lambda num_reqs: (1, 16),
        _run=lambda exe, *args: launches.append((exe, args)),
    )
    partials = torch.zeros(64)
    package = types.ModuleType(PACKAGE)
    package.host = host
    monkeypatch.setitem(sys.modules, PACKAGE, package)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "the stream")
    yield SimpleNamespace(launches=launches, partials=partials, host=host, gpu=gpu)
    env.reset_cache("AKLR_DISABLE")


def draft_block(reqs=1, ql=6, window=32768, causal=True, page=64):
    """draft_attention_forward's arguments: a step's query rows, the layer's cache, the metadata and the output."""
    q = torch.zeros(reqs * ql, 8, 128, dtype=torch.bfloat16)
    kv_cache = torch.zeros(4, 1, page, 256, dtype=torch.bfloat16)
    block_table = torch.zeros(reqs, 3, dtype=torch.int32)
    seq_lens = torch.full((reqs,), 9000, dtype=torch.int32)
    return q, kv_cache, block_table, seq_lens, ql, 128**-0.5, window, causal, torch.empty_like(q)


def test_one_request_runs_amd_kernels_main_and_combine_on_128_workgroups(host):
    q, kv_cache, block_table, seq_lens, _, sm_scale, _, _, output = args = draft_block()
    assert ROUTE(*args) is None
    # sm_scale * log2(e) in float32, as the host folds it
    part, c = host.partials, (torch.tensor(sm_scale) * torch.tensor(1.4426950409)).item()
    assert host.launches == [
        (
            ("main", (6, 32768, True, 64)),
            (
                q.data_ptr(),
                kv_cache.data_ptr(),
                block_table.data_ptr(),
                seq_lens.data_ptr(),
                part.data_ptr(),
                256,
                1,
                128,
                3,
                64 * 256 * 2,
                c,
                "the stream",
            ),
        ),
        (
            ("combine", (6, 1, 16)),
            (seq_lens.data_ptr(), part.data_ptr(), 256, output.data_ptr(), 1, 128, "the stream"),
        ),
    ]


@pytest.mark.parametrize(
    ("case", "change", "reason"),
    [
        ("turned off", {}, FallbackReason.DISABLED),
        ("2 requests", {"reqs": 2}, FallbackReason.NO_WORKLOAD),
        ("4 query rows", {"ql": 4}, FallbackReason.OUT_OF_CONTRACT),
        ("16-token pages", {"page": 16}, FallbackReason.OUT_OF_CONTRACT),
        ("fewer CUs than workgroups", {}, FallbackReason.OUT_OF_CONTRACT),
    ],
)
def test_otherwise_amd_kernels_own(host, monkeypatch, case, change, reason):
    if case == "turned off":
        monkeypatch.setenv("AKLR_DISABLE", draft_attn_g.ROUTE_ID)
        env.reset_cache("AKLR_DISABLE")
    if case == "fewer CUs than workgroups":
        host.gpu.cus = 80
    # a FallbackReason is the route's whole answer: the hook then runs amd_kernels' own (tests/plugins/vllm/test_hook.py)
    assert ROUTE(*draft_block(**change)) is reason and not host.launches
