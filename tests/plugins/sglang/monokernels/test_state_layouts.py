# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import sys
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("sglang.kernels.plugin_kernels.amd.spec")

from aklr.plugins.sglang.monokernels.kimik3.spec import front_step_reason
from aklr.plugins.sglang.monokernels.qwen38_flash_next import draft, spec


class TritonKDAKernel:
    pass


@pytest.mark.parametrize("request_ring", [False, True])
def test_kimi_front_requires_ring_rows_indexed_by_state_slot(monkeypatch, request_ring):
    metadata = SimpleNamespace(
        mamba_cache_indices=torch.tensor([3, 2]),
        replayssm_ring_indices=torch.tensor([1, 4]) if request_ring else None,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_parent_token=None,
    )
    backend = SimpleNamespace(
        forward_metadata=metadata,
        state_pool=SimpleNamespace(replayssm_request_ring=request_ring),
        state_layer_cache=lambda layer_id: SimpleNamespace(replayssm_rawv=torch.empty(5)),
        kernel_dispatcher=SimpleNamespace(
            verify_kernel=TritonKDAKernel(), verify_backend=SimpleNamespace(is_nv_cutedsl=lambda: False)
        ),
    )
    context = SimpleNamespace(get_attn_backend=lambda: SimpleNamespace(linear_attn_backend=backend))
    linear = SimpleNamespace(
        kda_backend=object(), utils=SimpleNamespace(pp_spec_stable_rows_enabled=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_context", context)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attention.linear", linear)
    batch = SimpleNamespace(spec_info=SimpleNamespace(draft_token_num=8), ragged_verify_layout=None)
    layer = SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_id=1)))
    reason = front_step_reason(layer, batch, 16)
    assert reason == ("request-scoped ring" if request_ring else None)


@pytest.mark.parametrize("mono", [spec.SPEC, draft.SPEC], ids=["target", "draft"])
def test_qwen_requires_direct_slot_indices(mono):
    # SGLang checks this before allocating the pool, before any virtual slot can move.
    assert mono.requires.server_args.get("enable_unified_memory") == {False}
