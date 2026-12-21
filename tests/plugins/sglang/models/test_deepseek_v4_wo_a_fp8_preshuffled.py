# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4-Pro's fp8 wo_a on the in-place shuffled weight (sglang 1.0.0): the shuffle is aiter's, a layer left
row-major stays sglang's, AKLR_DISABLE leaves the weights alone, and on gfx950 the FlyDSL BMM on the shuffled weight
agrees with sglang's aiter BMM on the row-major one."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v41 import fp8_preshuffled as route

ROUTES = {declared.target: declared.route for declared in hook.routes()}
PROJECT = ROUTES["sglang.srt.models.deepseek_v4.MQALayer._project_wo_a"]
POST_LOAD = ROUTES["sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.post_load_weights"]


def _gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    return "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


def test_the_shuffle_is_aiters_16x16_shuffle_in_place():
    shuffle = pytest.importorskip("aiter.ops.shuffle").shuffle_weight
    w = torch.randint(0, 256, (2048, 4096), dtype=torch.uint8).view(torch.float8_e4m3fn)
    want = shuffle(w.clone(), (16, 16))
    ptr = w.data_ptr()
    route.shuffle_rows_(w)
    assert w.data_ptr() == ptr
    assert torch.equal(w.view(torch.uint8), want.view(torch.uint8))


def test_a_16_row_slice_of_the_shuffle_is_the_shuffle_of_the_slice():
    w = torch.randint(0, 256, (64, 256), dtype=torch.uint8).view(torch.float8_e4m3fn)
    rows = w[16:48].clone()
    route.shuffle_rows_(w, chunk_rows=32)
    route.shuffle_rows_(rows)
    assert torch.equal(w[16:48].view(torch.uint8), rows.view(torch.uint8))


def test_a_row_major_layer_stays_on_sglang():
    attn = SimpleNamespace()
    out = PROJECT(
        attn, torch.empty(1), positions=None, forward_batch=None, inv_rope=None, wo_a_quant_freqs=None
    )
    assert out is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize("disable", ["1", route.ROUTE_ID])
def test_aklr_disable_leaves_the_weights_row_major(monkeypatch, disable):
    monkeypatch.setenv("AKLR_DISABLE", disable)
    env.reset_cache()
    calls = []
    model = SimpleNamespace(modules=lambda: pytest.fail("the route looked at the layers"))
    assert POST_LOAD(lambda *a, **k: calls.append(a) or "done", model, is_nextn=False) == "done"
    assert calls == [(model, False, None)]
    env.reset_cache()


@pytest.mark.skipif(not _gfx950(), reason="aiter's FlyDSL MXFP8 BMM runs on gfx950")
@pytest.mark.parametrize(("groups", "rows"), [(16, 1), (16, 7), (16, 336), (16, 2100), (2, 7), (2, 48)])
def test_the_flydsl_bmm_on_the_shuffled_weight_matches_sglangs_bmm(groups, rows):
    from aiter.ops.batched_gemm_op_a8w8 import batched_gemm_a8w8_mxscale

    torch.manual_seed(0)
    dev = "cuda"
    w = (torch.randn(groups * 1024, 4096, device=dev) * 0.5).to(torch.float8_e4m3fn)
    ws = torch.randint(118, 124, (groups, 8, 32), dtype=torch.uint8, device=dev)
    x = (torch.randn(rows, groups, 4096, device=dev) * 0.5).to(torch.float8_e4m3fn)
    xs = torch.randint(118, 124, (rows, groups, 32), dtype=torch.uint8, device=dev)
    want = batched_gemm_a8w8_mxscale(x, w.view(groups, 1024, 4096), xs, ws, dtype=torch.bfloat16)
    route.shuffle_rows_(w)
    got = route.bmm(x, xs, w.view(groups, 1024, 4096), ws)
    torch.cuda.synchronize()
    err = (got.float() - want.float()).norm() / want.float().norm()
    assert err < 1e-2, err
