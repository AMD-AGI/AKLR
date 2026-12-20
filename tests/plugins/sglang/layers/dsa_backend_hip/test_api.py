# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of sglang 1.0.0's own gfx950 sparse MLA prefill (sparse_mla_prefill_gfx950) to
dsa_sparse_mla_fp8_ds_prefill, with the bound the model's load puts on its pool's scales, on stand-ins of sglang's
modules and of its model."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_backend_hip import api as hip_api

HEADS, WIDTH, LATENT, TOPK, SLOTS = 2, 576, 512, 64, 128
HIP_PREFILL = "sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx950.sparse_mla_prefill_gfx950"
LOAD_WEIGHTS = "sglang.srt.models.kimi_k3.KimiK3LinearForCausalLM.load_weights"
KIMI_K31 = "KimiK31ForConditionalGeneration"
ROUTES = {declared.target: declared.route for declared in hook.routes()}


class Op:
    """An op stand-in that records its calls and returns ``result``; ``asked`` the calls whose verdict it gave
    without running (a ``result`` that is a reason, else that it serves)."""

    def __init__(self, result):
        self.result, self.calls, self.asked = result, [], []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result

    def fallback_reason(self, **kwargs):
        self.asked.append(kwargs)
        return self.result if isinstance(self.result, FallbackReason) else None


def hip_prefill_call(**changes):
    """sparse_mla_prefill_gfx950's call on three tokens: q_nope and q_rope the views of one [tokens, heads, 576]
    query, the fp8_ds pool's 656-byte rows, and the indices as the indexer hands them, [tokens, 1, topk]."""
    q = torch.randn(3, HEADS, WIDTH, dtype=torch.bfloat16)
    return {
        "q_nope": q[..., :LATENT],
        "q_rope": q[..., LATENT:],
        "kv": torch.zeros(SLOTS, 1, 656, dtype=torch.uint8),
        "indices": torch.zeros(3, 1, TOPK, dtype=torch.int32),
        "sm_scale": 0.0625,
        **changes,
    }


def hip_prefill_dcp_call():
    """The call as forward_absorb_rocm_core makes it under decode context parallelism (--dcp-size above 1, where
    it does not fuse the RoPE): q_nope the absorb's [heads, tokens, 512] output transposed, q_rope a tensor of
    its own."""
    absorbed = torch.randn(HEADS, 3, LATENT, dtype=torch.bfloat16)
    q_rope = torch.randn(3, HEADS, WIDTH - LATENT, dtype=torch.bfloat16)
    return hip_prefill_call(q_nope=absorbed.transpose(0, 1), q_rope=q_rope)


@pytest.fixture
def server_model(monkeypatch):
    """sglang's process configuration and is_kimi_k31: the server's model (``arch``, Kimi-K3.1's unless a test
    sets another), or no configuration published yet (``published`` False)."""
    state = SimpleNamespace(arch=KIMI_K31, published=True)

    def process_model_config():
        if not state.published:
            raise ValueError("model is not published")
        return SimpleNamespace(hf_config=SimpleNamespace(architectures=[state.arch]))

    modules = {
        "sglang.srt.runtime_context": dict(process_model_config=process_model_config),
        "sglang.srt.configs.model_config": dict(
            is_kimi_k31=lambda config: config.architectures[0] == KIMI_K31
        ),
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    return state


def load(gamma):
    """KimiK3LinearForCausalLM.load_weights through its route on a model of two MLA layers, the second's
    kv_a_layernorm weight reaching ``gamma`` in size (the first's half of it); what sglang's own load returns."""
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for top in (gamma / 2, -gamma):
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.kv_a_layernorm = torch.nn.RMSNorm(LATENT)
        layer.self_attn.kv_a_layernorm.weight.data[-1] = top
        model.layers.append(layer)
    return ROUTES[LOAD_WEIGHTS](lambda self, weights: "loaded", model, [])


@pytest.fixture
def hip_prefill(monkeypatch, server_model):
    """dsa_sparse_mla_fp8_ds_prefill, recording its calls and returning ``result``, on a Kimi-K3.1 server whose
    kv_a_layernorm weights reach Kimi-K3.1's largest, 5.16."""
    output, lse = torch.ones(3, HEADS, LATENT, dtype=torch.bfloat16), torch.ones(3, HEADS)
    op = Op(result=(output, lse))
    monkeypatch.setattr(hip_api, "dsa_sparse_mla_fp8_ds_prefill", op)
    load(5.16)
    return op


@pytest.mark.parametrize("return_lse", [False, True])
def test_a_gfx950_sparse_mla_prefill_is_one_op_on_the_whole_query(hip_prefill, return_lse):
    """The op takes the one query q_nope and q_rope are views of, the pool as [slots, 656] bytes and the
    indices as [tokens, topk], all in place, unasked before; its output goes back as sglang's
    [1, tokens, heads, 512], with the LSE when asked."""
    call = hip_prefill_call()
    returned = ROUTES[HIP_PREFILL](**call, return_lse=return_lse)
    (op,) = hip_prefill.calls
    assert hip_prefill.asked == []
    assert op["q"].shape == (3, HEADS, WIDTH) and op["q"].data_ptr() == call["q_nope"].data_ptr()
    assert op["storage"] == "strided_rows"
    assert op["kv_nope"].shape == (SLOTS, LATENT) and op["kv_nope"].data_ptr() == call["kv"].data_ptr()
    assert op["kv_scales"].shape == (SLOTS, 4) and op["kv_scales"].data_ptr() == call["kv"].data_ptr() + 512
    assert op["kv_rope"].shape == (SLOTS, 64) and op["kv_rope"].data_ptr() == call["kv"].data_ptr() + 528
    assert op["kv_scales"].dtype == torch.float32 and op["kv_rope"].dtype == torch.bfloat16
    assert op["indices"].shape == (3, TOPK) and op["indices"].data_ptr() == call["indices"].data_ptr()
    assert op["sm_scale"] == 0.0625
    output, lse = hip_prefill.result
    if return_lse:
        assert returned[0].shape == (1, 3, HEADS, LATENT) and returned[1] is lse
    else:
        assert returned.shape == (1, 3, HEADS, LATENT) and returned.data_ptr() == output.data_ptr()


def test_a_gfx950_sparse_mla_prefill_under_dcp_is_one_op_on_a_copy_of_the_query(hip_prefill):
    """A q_nope and a q_rope that are not the two views of one query, as a server with --dcp-size 8 hands them:
    the op is asked with a dense [tokens, heads, 576] of its own, and runs on that with the two copied in; the
    pool and the indices stay in place."""
    call = hip_prefill_dcp_call()
    returned = ROUTES[HIP_PREFILL](**call, return_lse=True)
    (asked,), (op,) = hip_prefill.asked, hip_prefill.calls
    assert op["q"] is asked["q"] and op["q"].shape == (3, HEADS, WIDTH) and op["q"].is_contiguous()
    assert op["q"].dtype == torch.bfloat16
    assert torch.equal(op["q"][..., :LATENT], call["q_nope"])
    assert torch.equal(op["q"][..., LATENT:], call["q_rope"])
    assert op["storage"] == "strided_rows"
    assert op["kv_nope"].data_ptr() == call["kv"].data_ptr()
    assert op["kv_scales"].data_ptr() == call["kv"].data_ptr() + 512
    assert op["kv_rope"].data_ptr() == call["kv"].data_ptr() + 528
    assert op["indices"].shape == (3, TOPK) and op["indices"].data_ptr() == call["indices"].data_ptr()
    assert returned[0].shape == (1, 3, HEADS, LATENT) and returned[1] is hip_prefill.result[1]


def test_a_gfx950_sparse_mla_prefill_takes_its_indices_dense_int32(hip_prefill):
    """Indices of another dtype, which sglang's wrapper makes dense int32 for its kernel: the op is asked first,
    and runs on a dense int32 copy of them, the query still in place."""
    indices = torch.randint(-1, SLOTS, (3, 1, TOPK), dtype=torch.int64)
    call = hip_prefill_call(indices=indices)
    ROUTES[HIP_PREFILL](**call)
    (asked,), (op,) = hip_prefill.asked, hip_prefill.calls
    assert op["indices"] is asked["indices"] and op["indices"].dtype == torch.int32
    assert op["indices"].is_contiguous() and torch.equal(op["indices"], indices.reshape(3, TOPK))
    assert op["q"].data_ptr() == call["q_nope"].data_ptr()


@pytest.mark.parametrize("call", [hip_prefill_call, hip_prefill_dcp_call], ids=["one_query", "dcp"])
def test_a_gfx950_sparse_mla_prefill_the_op_declines_stays_on_sglang(hip_prefill, call):
    """The op's reason goes back to sglang; for a call that needs a copy it is the verdict asked before one is
    made, the op not run."""
    hip_prefill.result = FallbackReason.NO_WORKLOAD
    assert ROUTES[HIP_PREFILL](**call(), return_lse=True) is FallbackReason.NO_WORKLOAD
    asked_then_run = (1, 0) if call is hip_prefill_dcp_call else (0, 1)
    assert (len(hip_prefill.asked), len(hip_prefill.calls)) == asked_then_run


def test_a_gfx950_sparse_mla_prefill_of_another_model_stays_on_sglang(hip_prefill, server_model):
    """Another model on the same build (here DeepSeek-V3.2): sglang writes its pool's scales as amax / 448, not
    powers of two, which the kernel's QK would read by their exponent alone; the call stays on sglang, the op not
    asked."""
    server_model.arch = "DeepseekV32ForCausalLM"
    assert ROUTES[HIP_PREFILL](**hip_prefill_call(), return_lse=True) is FallbackReason.OUT_OF_CONTRACT
    assert hip_prefill.calls == [] and hip_prefill.asked == []


def test_a_gfx950_sparse_mla_prefill_waits_for_sglang_to_publish_its_model(hip_prefill, server_model):
    """Before sglang has published its configuration a call stays on sglang; once it has, Kimi-K3.1's call is
    the op's."""
    server_model.published = False
    assert ROUTES[HIP_PREFILL](**hip_prefill_call()) is FallbackReason.OUT_OF_CONTRACT
    assert hip_prefill.calls == []
    server_model.published = True
    ROUTES[HIP_PREFILL](**hip_prefill_call())
    assert len(hip_prefill.calls) == 1


@pytest.mark.parametrize(
    "load_model",
    [
        None,
        lambda: ROUTES[LOAD_WEIGHTS](lambda self, weights: "loaded", torch.nn.Module(), []),
        lambda: load(2600.0),
    ],
    ids=["before_the_load", "no_kv_a_layernorm", "past_2_to_the_7"],
)
def test_a_gfx950_sparse_mla_prefill_without_a_bound_stays_on_sglang(monkeypatch, server_model, load_model):
    """The load bounds each MLA layer's latent by sqrt(512) * max|g| of its kv_a_layernorm weight (Kimi-K3.1's
    117 keeps every scale far under the kernel's 2**7). Before the model's load, after the load of a model without
    a kv_a_layernorm, or past 448 * 2**7 (2600 * sqrt(512) is 58830), a scale may be over it: every call stays on
    sglang, the op neither asked nor run. sglang's own load runs first and its result goes back."""
    op = Op(result=(torch.ones(3, HEADS, LATENT, dtype=torch.bfloat16), torch.ones(3, HEADS)))
    monkeypatch.setattr(hip_api, "dsa_sparse_mla_fp8_ds_prefill", op)
    assert load_model is None or load_model() == "loaded"
    assert ROUTES[HIP_PREFILL](**hip_prefill_call()) is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == [] and op.asked == []
