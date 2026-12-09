# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What Kimi-K3's MoE and MLA routes leave to sglang before asking an op, on stand-ins of sglang 1.0.0."""

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3

ROUTES = {declared.target: declared.route for declared in hook.routes()}
ABSORB_CORE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_absorb_rocm_core"]
NORMAL_CORE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_normal_core"]

TOKENS, HEADS, RANK, ROPE, V_DIM = 4, 2, 8, 4, 6


class Op:
    """A Kimi-K3 op's api: declines every call at its dispatch check, and records it."""

    def __init__(self):
        self.asked = 0

    def fallback_reason(self, **kwargs):
        self.asked += 1
        return FallbackReason.NO_WORKLOAD

    def __call__(self, **kwargs):
        pytest.fail("the op ran after declining")


def stand_in(monkeypatch, name, **attributes):
    """sglang's module ``name`` as a stand-in holding ``attributes``; its package holds it."""
    module = ModuleType(name)
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    package, _, leaf = name.rpartition(".")
    parent = sys.modules.get(package)
    if parent is None:
        parent = ModuleType(package)
        monkeypatch.setitem(sys.modules, package, parent)
    monkeypatch.setattr(parent, leaf, module, raising=False)
    return module


def gated_attention(**overrides):
    """A Kimi-K3 MLA layer on bf16 weights with its output gate pending."""
    attention = {
        "num_local_heads": HEADS,
        "kv_lora_rank": RANK,
        "w_vc": torch.zeros(HEADS, RANK, V_DIM, dtype=torch.bfloat16),
        "w_scale": None,
        "o_proj": SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
        "use_output_gate": True,
        "_gate_hidden_states": torch.zeros(TOKENS, 16, dtype=torch.bfloat16),
    }
    attention.update(overrides)
    return SimpleNamespace(**attention)


@pytest.fixture
def absorb_core(monkeypatch):
    """forward_absorb_rocm_core's plain branch on a decode, its op recording what it is asked."""
    stand_in(
        monkeypatch,
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm",
        _SGLANG_EXPERIMENTAL_LORA_OPTI=False,
        is_kv_b_lora_active=lambda attn: False,
        is_in_tc_piecewise_cuda_graph=lambda: False,
    )
    stand_in(
        monkeypatch,
        "sglang.srt.models.deepseek_common.utils",
        FORWARD_ABSORB_CORE_ATTENTION_BACKENDS=("trtllm_mla",),
    )
    op = Op()
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_vc_output_gate", op)
    return op


@pytest.mark.parametrize(
    ("fused_rope", "asked"), [(False, 1), (True, 0)], ids=["plain", "gfx1250_fused_rope"]
)
def test_an_absorbed_decode_whose_rope_sglang_fuses_on_gfx1250_stays_on_sglang(
    absorb_core, fused_rope, asked
):
    """sglang 1.0.0 runs the plain branch's RoPE with the KV write in one kernel on gfx1250
    (_fuse_rope_for_gfx1250_mla), the query and key then not the ones prepare handed over."""
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: False))
    attention = gated_attention(
        current_attention_backend="triton",
        dcp_size=1,
        is_dcp_mla_decode_phase=lambda forward_batch: False,
        _skip_rope_for_aiter_fused_mla=lambda: False,
        _fuse_rope_for_gfx1250_mla=lambda forward_batch: fused_rope,
        next_skip_topk=None,
        use_deep_gemm_bmm=False,
    )
    q_nope, k_nope = torch.zeros(TOKENS, HEADS, RANK), torch.zeros(TOKENS, 1, RANK)
    q_pe, k_pe = torch.zeros(TOKENS, HEADS, ROPE), torch.zeros(TOKENS, 1, ROPE)
    reason = ABSORB_CORE(attention, q_pe, k_pe, q_nope, k_nope, batch, None, None, None, None)
    assert reason is (FallbackReason.OUT_OF_CONTRACT if fused_rope else FallbackReason.NO_WORKLOAD)
    assert absorb_core.asked == asked


@pytest.fixture
def prefill(monkeypatch):
    """A causal prefill without cached prefix on sglang's Triton backend; returns the backend."""
    backend = type("TritonAttnBackend", (), {})()
    backend.enable_deterministic = False
    backend.dcp_size = 1
    backend.forward_metadata = SimpleNamespace(qo_indptr=torch.tensor([0, TOKENS]))
    stand_in(
        monkeypatch,
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha",
        resolve_attn_backend=lambda forward_batch: backend,
    )
    stand_in(monkeypatch, "sglang.srt.lora.deepseek_mla_correction", is_kv_b_lora_active=lambda attn: False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return backend


@pytest.mark.parametrize(("bf16_dot", "asked"), [(False, 1), (True, 0)], ids=["target", "dflash_draft"])
def test_a_prefill_on_a_draft_backend_that_keeps_bf16_dots_stays_on_sglang(
    monkeypatch, prefill, bf16_dot, asked
):
    """sglang 1.0.0's Triton backend of a DFlash or DSpark draft (draft_bf16_dot) keeps the
    attention's dots in bf16, where the op casts Q, K and V to FP8 as the target's prefill does."""
    prefill.draft_bf16_dot = bf16_dot
    op = Op()
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_prefill_gate", op)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
        extend_seq_lens_cpu=[TOKENS],
        extend_prefix_lens_cpu=[0],
    )
    attention = gated_attention(
        attn_mha=SimpleNamespace(scaling=1.0, logit_cap=0.0, sliding_window_size=-1, is_cross_attention=False)
    )
    q, k = torch.zeros(TOKENS, HEADS * 12), torch.zeros(TOKENS, HEADS * 12)
    v = torch.zeros(TOKENS, HEADS * V_DIM)
    reason = NORMAL_CORE(attention, q, k, v, batch)
    assert reason is (FallbackReason.OUT_OF_CONTRACT if bf16_dot else FallbackReason.NO_WORKLOAD)
    assert op.asked == asked


FUSED = ROUTES["sglang.srt.models.kimi_k3.KimiK3MoE._forward_fused"]
HIDDEN, LATENT, EXPERTS, SHARED_INTER = 16, 8, 4, 6


def named(name, **attributes):
    """An instance of a stand-in class sglang names ``name``."""
    return type(name, (), {})() if not attributes else type(name, (SimpleNamespace,), {})(**attributes)


def latent_moe(**overrides):
    """A Kimi-K3 latent MoE as kimi_k3_latent_moe takes it: a bf16 fused front, sigmoid routing with a
    bias, SiTU 4 / 25 experts of MXFP4 weights on aiter, a bf16 shared down projection, its front unsharded."""
    front = torch.zeros(2 * SHARED_INTER + EXPERTS + LATENT, HIDDEN, dtype=torch.bfloat16)
    topk_config = SimpleNamespace(
        top_k=2,
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        custom_routing_function=None,
        scoring_func="sigmoid",
        correction_bias=torch.zeros(EXPERTS),
        renormalize=True,
        shared_experts=SimpleNamespace(num_fused_shared_experts=0),
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
    )
    runner_config = SimpleNamespace(
        activation="situ",
        gemm1_alpha=4.0,
        gemm1_clamp_limit=25.0,
        gate_up_interleaved=False,
        apply_router_weight_on_input=False,
        no_combine=False,
    )
    method = named(
        "Mxfp4MoEMethod",
        runner=SimpleNamespace(runner_backend=SimpleNamespace(is_aiter=lambda: True)),
        with_bias=False,
    )
    experts = named(
        "FusedMoE",
        quant_method=method,
        dispatcher=named("StandardDispatcher"),
        reduce_results=False,
        moe_runner_config=runner_config,
        num_experts=EXPERTS,
        w13_weight=None,
        w13_weight_scale=None,
        w2_weight=None,
        w2_weight_scale=None,
    )
    shared = SimpleNamespace(
        act_fn=named("SituAndMul", beta=4.0, linear_beta=25.0),
        down_proj=SimpleNamespace(weight=torch.zeros(HIDDEN, SHARED_INTER, dtype=torch.bfloat16)),
    )
    moe = {
        "_eligible_for_fused_front": True,
        "_front_fp32": False,
        "_front_w": front,
        "_front_sizes": [2 * SHARED_INTER, EXPERTS, LATENT],
        "moe_hidden_size": LATENT,
        "experts": experts,
        "shared_experts": shared,
        "num_shared_experts": 1,
        "topk": SimpleNamespace(topk_config=topk_config, waterfill_balancer=None, enable_waterfill=False),
        "gate": SimpleNamespace(e_score_correction_bias=torch.zeros(EXPERTS)),
        "routed_expert_norm": object(),
        "routed_expert_up_proj": SimpleNamespace(quant_method=named("UnquantizedLinearMethod")),
        "_sharded_front_covers": lambda num_tokens: False,
    }
    moe.update(overrides)
    return SimpleNamespace(**moe)


@pytest.fixture
def fused_moe(monkeypatch):
    """sglang's Kimi-K3 module on aiter's a8w4 experts, its custom all-reduce off; returns the latent
    MoE op, which declines every call and records it."""
    monkeypatch.setattr(kimi_k3.moe_blocks, "runtime_falls_back", lambda: False)
    parallel = SimpleNamespace(moe_ep_size=1, tp_group=None)
    stand_in(
        monkeypatch, "sglang.srt.layers.communication", k3_ar_fusion=SimpleNamespace(enabled=lambda: False)
    )
    stand_in(monkeypatch, "sglang.srt.runtime_context", get_parallel=lambda: parallel)
    stand_in(
        monkeypatch,
        "sglang.srt.layers.quantization.mxfp4",
        _aiter_situ_uses_gu_interleaved_weights=lambda: True,
    )
    stand_in(
        monkeypatch,
        "sglang.srt.models.kimi_k3",
        use_symmetric_memory=lambda group, disabled: contextlib.nullcontext(),
        get_parallel=lambda: parallel,
        is_allocation_symmetric=lambda: False,
    )
    calls = []

    def op(**kwargs):
        calls.append(kwargs)
        return FallbackReason.NO_WORKLOAD

    monkeypatch.setattr(kimi_k3, "kimi_k3_latent_moe", op)
    return calls


@pytest.mark.parametrize(
    ("overrides", "asked"),
    [
        ({}, 1),
        ({"_front_fp32": True}, 0),
        ({"_sharded_front_covers": lambda num_tokens: num_tokens == TOKENS}, 0),
    ],
    ids=["bf16_front", "fp32_front", "sharded_front"],
)
def test_a_latent_moe_whose_front_sglang_runs_in_fp32_or_shards_stays_on_sglang(fused_moe, overrides, asked):
    """sglang 1.0.0 runs the front in fp32 (_front_fp32: its router on fp32 logits) or, from 18 to 256 rows,
    shards it over TP and gathers it (_sharded_front_covers); the op reads the whole bf16 front."""
    reason = FUSED(
        latent_moe(**overrides), torch.zeros(TOKENS, HIDDEN, dtype=torch.bfloat16), prefix_sum=None
    )
    assert reason is (FallbackReason.NO_WORKLOAD if asked else FallbackReason.OUT_OF_CONTRACT)
    assert len(fused_moe) == asked
