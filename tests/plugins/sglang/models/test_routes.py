# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 (and of 0.5.22's
forward context, for a route that declares both; the DFLASH MLA draft's: 0.5.24). And a DFLASH target verify's
greedy pick on the TP ranks' vocabulary shards: when the shard stays on its rank, and that the ranks' best of
their bests is torch.argmax of the whole softcapped rows."""

import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.dflash import api as dflash
from aklr.plugins.sglang.models.dflash_mlp import api as dflash_mlp
from aklr.plugins.sglang.models.dflash_mlp.contract import DFLASH_MLP_GATE_UP_SILU
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN2_ROUTER_EXPERTS = ROUTES["sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
DRAFT_ROPE_IN_PREPARE = ROUTES["sglang.srt.models.dflash.DFlashMLAAttention._applies_rope_in_prepare"]
DRAFT_KV_WRITE = ROUTES["sglang.srt.mem_cache.memory_pool.MLATokenToKVPool._write_mla_kv_buffer"]
DRAFT_CORE = ROUTES["sglang.srt.models.dflash.DFlashMLAAttention.forward_absorb_rocm_core"]
DRAFT_PREPARE = ROUTES["sglang.srt.models.dflash.DFlashMLAAttention.forward_absorb_rocm_prepare"]
DRAFT_CONV = ROUTES["sglang.srt.models.dflash.DFlashGroupedConv.prepare"]
DFLASH_COMMIT = ROUTES[
    "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2._update_target_mamba_state_after_verify"
]
GDN = {
    qwen3_5: ROUTES["sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"],
    qwen3_next: ROUTES["sglang.srt.models.qwen3_next.Qwen3GatedDeltaNet.forward"],
}


@pytest.fixture
def moe_checks(monkeypatch):
    """The checks after DeepSeek-V2's own, recorded when reached, which send the call back to sglang."""
    reached = []
    monkeypatch.setattr(deepseek_v2.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    for op in ("deepseek_v2_mxfp4_moe", "deepseek_v2_fp8_moe"):
        monkeypatch.setattr(deepseek_v2, op, lambda **_: pytest.fail("an op was asked"))
    return reached


def padding_bound(bound):
    """sglang 0.5.23's forward context, its MoE padding bound ``bound``."""
    return SimpleNamespace(moe_num_token_non_padded=lambda: bound)


def forward_context(monkeypatch, context):
    """sglang's forward context module, ``context`` the active context."""
    module = ModuleType("sglang.srt.model_executor.forward_context")
    module.has_forward_context = lambda: True
    module.get_forward_context = lambda: context
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_deepseek_v2_moe_whose_padded_rows_sglang_masks_stays_on_sglang(
    monkeypatch, moe_checks, bound, masked
):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, no longer an argument."""
    forward_context(monkeypatch, padding_bound(bound))
    assert DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert moe_checks == ([] if masked else [True])


def test_a_deepseek_v2_moe_whose_output_sum_is_left_stays_on_sglang(moe_checks):
    """sglang 0.5.23's leave_output_sum: a later step sums the experts' output, the op's sum."""
    assert (
        DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8), leave_output_sum=True)
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert moe_checks == []


@pytest.mark.parametrize(
    ("context", "masked"),
    [
        (padding_bound(None), False),
        (padding_bound(torch.tensor([3])), True),
        # 0.5.22's ForwardContext holds only the attention backend, and its top-k masks no rows
        (SimpleNamespace(attn_backend=None), False),
    ],
    ids=["no_padding", "padded_rows", "sglang_0_5_22"],
)
def test_a_qwen3_moe_whose_padded_rows_sglang_masks_stays_on_sglang(monkeypatch, context, masked):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, a bound 0.5.22's
    Qwen3-MoE forward_normal never passed it."""
    reached = []
    monkeypatch.setattr(qwen3_moe.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    monkeypatch.setattr(qwen3_moe, "qwen3_moe_fp8_moe", lambda **_: pytest.fail("an op was asked"))
    forward_context(monkeypatch, context)
    assert QWEN3_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert reached == ([] if masked else [True])


@pytest.mark.parametrize("api", [qwen3_5, qwen3_next], ids=["qwen3_5", "qwen3_next"])
def test_a_dp_relabeled_decode_stays_on_sglang(api):
    """sglang 0.5.23 relabels a decode batch a one-token extend under DP attention."""
    batch = SimpleNamespace(forward_mode="extend", logical_forward_mode="decode")
    assert GDN[api](SimpleNamespace(), torch.zeros(4, 8), batch) is FallbackReason.OUT_OF_CONTRACT


def draft_layer(monkeypatch, tokens=5, heads=3, pool=None, **changes):
    """A DFLASH MLA draft layer of sglang 0.5.24 under decode context parallelism (a head a rank, ``heads``
    ranks) about to run its core on a target-verify block of ``tokens``: interleaved RoPE from bf16 tables,
    the triton draft backend, the project-before-merge reduce, ``changes`` over that. The layer, the batch,
    the core's tensors (q_pe and k_pe column slices of wider projections, as sglang's are) and what sglang's
    functions were called with. ``pool`` is the layer's KV pool (None: one this route knows nothing of)."""
    calls = {}

    def recorded(name, result=None):
        def call(*args, **kwargs):
            calls[name] = (args, kwargs)
            return result

        return call

    partials, lse = torch.zeros(tokens, heads, 512), torch.zeros(tokens, heads)
    reduced = torch.ones(tokens, 2, 8, dtype=torch.bfloat16)
    module = SimpleNamespace(
        is_in_tc_piecewise_cuda_graph=lambda: False,
        FORWARD_ABSORB_CORE_ATTENTION_BACKENDS=["dsa"],
        KVWriteLoc=SimpleNamespace(for_batch=lambda batch: ("loc", batch)),
        get_in_autotune_dummy_run=lambda: False,
        get_kv_layers=lambda: SimpleNamespace(
            layer=lambda layer_id: SimpleNamespace(store_mla=recorded("store"), view=pool)
        ),
        get_parallel=lambda: SimpleNamespace(dcp_group="group", dcp_comm_backend="a2a"),
        is_mla_dcp_lse_base_on_e=lambda backend: backend == "triton",
        dcp_a2a_lse_reduce=recorded("reduce", reduced),
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm", module
    )
    rocm = SimpleNamespace(use_aiter=True, use_aiter_gfx95=True, is_block_scale_fp8=lambda linear: False)
    monkeypatch.setattr(dflash, "mla_rocm_module", lambda module: rocm)
    monkeypatch.setattr(dflash, "dflash_attention", lambda attn: attn.routes_read)

    def rotary_emb(positions, q_pe, k_pe):
        calls["rotary_emb"] = (positions, q_pe, k_pe)
        return q_pe + 1, k_pe + 1

    rotary_emb.is_neox_style = False
    rotary_emb.cos_cache = torch.ones(64, 1, 1, 32, dtype=torch.bfloat16)
    rotary_emb.sin_cache = torch.zeros(64, 1, 1, 32, dtype=torch.bfloat16)
    state = dict(
        dcp_size=heads,
        current_attention_backend="triton",
        rotary_emb=rotary_emb,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        num_local_heads=1,
        next_skip_topk=None,
        attn_mqa=SimpleNamespace(layer_id=2),
        attn_mqa_for_dcp_decode=recorded("attention", (partials, lse)),
        o_proj=lambda x: (("o_proj", x), None),
    )
    # what the routes read of the layer through dflash.dflash_attention
    routes_read = dict(
        mono_pre=None,
        dcp_project_before_merge=lambda: True,
        dcp_project_partials=lambda attn_output: ("projected", attn_output),
        split_q_nope_pe=None,
        applies_rope_in_prepare=None,
    )
    routes_read |= {name: value for name, value in changes.items() if name in routes_read}
    changes = {name: value for name, value in changes.items() if name not in routes_read}
    layer = SimpleNamespace(**(state | changes), routes_read=SimpleNamespace(**routes_read))
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    q = torch.arange(tokens * heads * 192, dtype=torch.float32).reshape(tokens, heads, 192).to(torch.bfloat16)
    latent = torch.zeros(tokens, 576 + 16, dtype=torch.bfloat16)
    tensors = dict(
        q_pe=q[..., 128:],
        k_pe=latent[:, 512 : 512 + 64].unsqueeze(1),
        q_nope_out=torch.zeros(tokens, heads, 512, dtype=torch.bfloat16),
        k_nope=torch.zeros(tokens, 512, dtype=torch.bfloat16).unsqueeze(1),
        positions=torch.arange(tokens),
    )
    return layer, batch, tensors, calls


def draft_core(layer, batch, tensors, core, **changes):
    """DRAFT_CORE as sglang's forward_core calls forward_absorb_rocm_core on prepare's state."""
    t = tensors | changes
    return DRAFT_CORE(
        core, layer, t["q_pe"], t["k_pe"], t["q_nope_out"], t["k_nope"], batch, None, t["positions"], None,
        t.get("llama_4_scaling"),
    )  # fmt: skip


def test_a_dflash_mla_draft_block_is_rotated_and_packed_by_one_op_call(monkeypatch):
    """Prepare leaves the rotation; the core's KV write, attention, reduce and o_proj take the op's q and
    key, as sglang's DCP decode branch calls them."""
    layer, batch, tensors, calls = draft_layer(monkeypatch)
    asked = []

    def op(**operands):
        # the outputs are the caller's: the query heads' count is theirs alone
        asked.append(operands)
        return operands["q"].fill_(2.0), operands["k"].fill_(3.0), "k_nope in FP8", "k_rope in FP8"

    monkeypatch.setattr(dflash, "mla_qk_rope_cat", op)
    assert DRAFT_ROPE_IN_PREPARE(layer, batch) is False
    out = draft_core(layer, batch, tensors, lambda *_: pytest.fail("sglang's core ran"))
    (operands,) = asked
    assert operands["storage"] == "strided_rows"
    assert {n: tuple(operands[n].shape) for n in ("q_nope", "q_rope", "k_nope", "k_rope")} == {
        "q_nope": (15, 1, 512),
        "q_rope": (15, 1, 64),
        "k_nope": (5, 1, 512),
        "k_rope": (5, 1, 64),
    }
    assert torch.equal(operands["q_rope"].reshape(5, 3, 64), tensors["q_pe"])
    assert operands["q_rope"].stride() == (192, 64, 1) and operands["k_rope"].stride() == (592, 64, 1)
    assert operands["cos_cache"].shape == operands["sin_cache"].shape == (64, 32)
    q, k = operands["q"], operands["k"]
    assert (q.shape, k.shape, q.dtype, k.dtype) == ((5, 3, 576), (5, 1, 576), torch.bfloat16, torch.bfloat16)
    assert "rotary_emb" not in calls
    (attn_mqa, loc, k_nope, k_rope), _ = calls["store"]
    assert attn_mqa is layer.attn_mqa and loc == ("loc", batch) and k_nope is tensors["k_nope"]
    assert k_rope.shape == (5, 1, 64) and bool((k_rope == 3.0).all())
    args, kwargs = calls["attention"]
    assert args[0] is q and args[1] is k and args[2] is tensors["k_nope"] and args[3] is batch
    assert kwargs == {"save_kv_cache": False}
    (projected, lse, group), kwargs = calls["reduce"]
    assert projected[0] == "projected" and projected[1].shape == (5, 3, 512) and group == "group"
    assert kwargs == {"is_lse_base_on_e": True, "comm_backend": "a2a"}
    assert out[0] == "o_proj" and out[1].shape == (5, 16)


@pytest.mark.parametrize(
    ("pool", "fp8"),
    [
        (dict(), True),
        (dict(dtype=torch.bfloat16), False),
        (dict(use_dsa=True), False),
        (dict(dsa_kv_cache_store_fp8=True), False),
        (dict(fp8_cast_on_write=True), False),
    ],
    ids=["fp8_pool", "bf16_pool", "dsa_pool", "dsa_fp8_rows", "cast_in_the_scatter"],
)
def test_a_dflash_mla_draft_key_goes_to_an_fp8_pool_already_cast(monkeypatch, pool, fp8):
    """A pool that would cast the bf16 key itself before its scatter is handed the op's FP8 parts; any other,
    the key as sglang hands it."""
    state = dict(
        dtype=torch.float8_e4m3fn, use_dsa=False, dsa_kv_cache_store_fp8=False, fp8_cast_on_write=False
    )
    layer, batch, tensors, calls = draft_layer(monkeypatch, pool=SimpleNamespace(**(state | pool)))
    monkeypatch.setattr(
        dflash, "mla_qk_rope_cat", lambda **o: (o["q"], o["k"].fill_(3.0), "k_nope in FP8", "k_rope in FP8")
    )
    assert DRAFT_ROPE_IN_PREPARE(layer, batch) is False
    draft_core(layer, batch, tensors, lambda *_: pytest.fail("sglang's core ran"))
    (_, _, k_nope, k_rope), _ = calls["store"]
    if fp8:
        assert (k_nope, k_rope) == ("k_nope in FP8", "k_rope in FP8")
    else:
        assert k_nope is tensors["k_nope"] and k_rope.shape == (5, 1, 64)


@pytest.mark.parametrize(
    "declined",
    [dict(op=FallbackReason.NO_WORKLOAD), dict(llama_4_scaling=torch.ones(1))],
    ids=["op", "scaled_q"],
)
def test_a_dflash_mla_draft_block_the_op_does_not_take_is_rotated_by_sglang_before_its_core(
    monkeypatch, declined
):
    """The rotation prepare left is sglang's rotary_emb then, and the core sglang's own."""
    layer, batch, tensors, calls = draft_layer(monkeypatch)
    op = declined.pop("op", None)
    monkeypatch.setattr(dflash, "mla_qk_rope_cat", lambda **_: op if op is not None else pytest.fail("asked"))
    assert DRAFT_ROPE_IN_PREPARE(layer, batch) is False
    seen = []
    assert (
        draft_core(layer, batch, tensors, lambda *args: seen.append(args) or "sglang's", **declined)
        == "sglang's"
    )
    (args,) = seen
    assert (
        args[0] is layer
        and torch.equal(args[1], tensors["q_pe"] + 1)
        and torch.equal(args[2], tensors["k_pe"] + 1)
    )
    assert args[3] is tensors["q_nope_out"] and args[5] is batch
    assert not {"store", "attention", "reduce"} & set(calls)
    # owed once: the next core call is sglang's as it comes
    seen.clear()
    draft_core(layer, batch, tensors, lambda *args: seen.append(args))
    assert seen[0][1] is tensors["q_pe"] and "rotary_emb" in calls and len(seen) == 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(dcp_size=1),
        dict(current_attention_backend="dsa"),
        dict(rotary_emb=None),
        dict(kv_lora_rank=256),
        dict(next_skip_topk=False),
        dict(dcp_project_before_merge=lambda: False),
    ],
    ids=["no_dcp", "a_core_backend", "no_rope", "another_latent", "topk_handed_on", "merge_before_project"],
)
def test_a_dflash_mla_draft_forward_the_core_route_does_not_restate_stays_on_sglang(monkeypatch, changes):
    layer, batch, tensors, calls = draft_layer(monkeypatch, **changes)
    monkeypatch.setattr(dflash, "mla_qk_rope_cat", lambda **_: pytest.fail("an op was asked"))
    assert DRAFT_ROPE_IN_PREPARE(layer, batch) is FallbackReason.OUT_OF_CONTRACT
    assert draft_core(layer, batch, tensors, lambda *args: args[1]) is tensors["q_pe"]
    assert not calls


@pytest.mark.parametrize(
    "change",
    [
        lambda layer, batch: setattr(batch.forward_mode, "is_target_verify", lambda: False),
        lambda layer, batch: setattr(layer.rotary_emb, "is_neox_style", True),
        lambda layer, batch: setattr(layer.rotary_emb, "cos_cache", layer.rotary_emb.cos_cache.float()),
    ],
    ids=["not_a_target_verify", "neox_rope", "fp32_tables"],
)
def test_a_dflash_mla_draft_forward_of_another_kind_keeps_sglangs_rotation(monkeypatch, change):
    layer, batch, tensors, calls = draft_layer(monkeypatch)
    change(layer, batch)
    assert DRAFT_ROPE_IN_PREPARE(layer, batch) is FallbackReason.OUT_OF_CONTRACT


def absorbing_draft(monkeypatch, tokens=5, heads=8, capturing=False, **changes):
    """draft_layer's layer about to prepare that block too: its queries every DCP rank computes, bf16
    weights, aiter's fused norms on the main stream, ``changes`` over the layer. The layer, the batch,
    sglang's own prepare (it asks the layer whether prepare rotates, as sglang's does, and returns absorbed
    queries of ones), and what sglang's functions and the two packing ops were called with."""
    generator = torch.Generator().manual_seed(0)
    latent = torch.arange(tokens * 584, dtype=torch.float32).reshape(tokens, 584).to(torch.bfloat16) / 64
    prepares = dict(
        is_dcp_q_replicate_phase=lambda batch: True,
        is_dcp_mla_decode_phase=lambda batch: True,
        use_deep_gemm_bmm=False,
        w_kc_qrep=torch.randn(heads, 128, 512, generator=generator).to(torch.bfloat16),
        q_b_proj_qrep_weight=torch.randn(heads * 192, 8, generator=generator).to(torch.bfloat16),
        q_b_proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
        q_lora_rank=8,
        qk_head_dim=192,
        use_dsa=False,
        alt_stream=None,
        q_a_layernorm=SimpleNamespace(weight="q norm weight", variance_epsilon=1e-6),
        kv_a_layernorm=SimpleNamespace(weight="kv norm weight", variance_epsilon=1e-5),
        split_q_nope_pe=lambda q, cache: (q[..., :128], q[..., 128:], cache[..., 512:].unsqueeze(1)),
        # sglang's own, through its route
        applies_rope_in_prepare=lambda batch: DRAFT_ROPE_IN_PREPARE(made[0], batch) is True,
    )
    made = []
    layer, batch, tensors, calls = draft_layer(
        monkeypatch, tokens=tokens, heads=heads, **(prepares | changes)
    )
    # a forward mode a set holds, as sglang's enum is: this call's alone
    batch.forward_mode = type("TargetVerify", (), {"is_target_verify": lambda self: True})()
    made.append(layer)
    module = sys.modules["sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm"]
    module.get_attn_tp_context = lambda: SimpleNamespace(fetch_qkv_latent=lambda: latent)
    module.fused_qk_rmsnorm_bf16 = lambda q, q_weight, q_eps, k, k_weight, k_eps: (q + 1, k + 2)
    module.a16w16_linear = lambda x, weight: (x.float() @ weight.float().T).to(torch.bfloat16)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.runner",
        SimpleNamespace(get_is_capture_mode=lambda: capturing),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    def op(name):
        def packs(**operands):
            calls[name] = operands
            return operands["q"].fill_(2.0), operands["k"].fill_(3.0), "k_nope in FP8", "k_rope in FP8"

        return packs

    for name in ("mla_qk_absorb_rope_cat", "mla_qk_rope_cat"):
        monkeypatch.setattr(dflash, name, op(name))
    q = torch.zeros(tokens, heads, 192, dtype=torch.bfloat16)
    own = (
        q[..., 128:],
        latent[:, 520:].unsqueeze(1),
        torch.ones(tokens, heads, 512, dtype=torch.bfloat16),
        torch.zeros(tokens, 1, 512, dtype=torch.bfloat16),
        batch,
        "allocator",
        torch.arange(tokens),
        None,
        None,
        None,
    )

    def prepare(self, *args):
        calls["prepare"] = args
        DRAFT_ROPE_IN_PREPARE(self, batch)
        return own

    return layer, batch, prepare, calls


def draft_step(layer, batch, prepare, core=None):
    """A draft layer's prepare and core through their routes, as sglang's forward runs them: the prepared
    state and the core's result."""
    state = DRAFT_PREPARE(prepare, layer, torch.arange(5), "hidden", batch, "allocator", None, None)
    return state, DRAFT_CORE(core or (lambda *_: pytest.fail("sglang's core ran")), layer, *state)


def test_a_dflash_draft_layers_absorption_waits_for_its_core_once_seen_to_reach_it(monkeypatch):
    """The first prepare of a forward mode is sglang's whole and its core packs the absorbed queries: what
    prepare returned is seen at the core. From then the prepare stops before its torch.bmm and the core's
    one op call absorbs the queries, the first 128 columns of q_b's heads, with the replica's rows 512 first."""
    layer, batch, prepare, calls = absorbing_draft(monkeypatch)
    state, _ = draft_step(layer, batch, prepare)
    assert "prepare" in calls and "mla_qk_absorb_rope_cat" not in calls
    assert calls["mla_qk_rope_cat"]["q_nope"].shape == (5 * 8, 1, 512)

    calls.clear()
    state, out = draft_step(layer, batch, prepare)
    assert "prepare" not in calls and "mla_qk_rope_cat" not in calls and "rotary_emb" not in calls
    q_pe, k_pe, absorbed, k_nope, *rest = state
    assert (absorbed.shape, q_pe.shape, k_pe.shape, k_nope.shape) == (
        (5, 8, 512),
        (5, 8, 64),
        (5, 1, 64),
        (5, 1, 512),
    )
    assert rest[0] is batch and rest[1] == "allocator" and rest[3:] == [None, None, None]
    asked = calls["mla_qk_absorb_rope_cat"]
    assert asked["q_nope"].shape == (5 * 8, 1, 128) and asked["q_nope"].stride() == (192, 128, 1)
    assert asked["q_nope"].data_ptr() == q_pe.data_ptr() - 128 * 2 and asked["storage"] == "strided_rows"
    assert torch.equal(asked["w_kc"], layer.w_kc_qrep.transpose(1, 2))
    assert calls["attention"][0][0] is asked["q"] and out[0] == "o_proj"


@pytest.mark.parametrize("capturing", [False, True], ids=["the_op_declines", "a_first_call_inside_a_capture"])
def test_a_draft_absorption_left_and_not_taken_is_sglangs_bmm_before_the_packing_op(monkeypatch, capturing):
    layer, batch, prepare, calls = absorbing_draft(monkeypatch)
    draft_step(layer, batch, prepare)
    if capturing:
        # a replica this process has no rows-first copy of yet
        layer.w_kc_qrep = layer.w_kc_qrep.clone()
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    else:
        monkeypatch.setattr(dflash, "mla_qk_absorb_rope_cat", lambda **_: FallbackReason.NOT_WARMED)
    calls.clear()
    (q_pe, _, absorbed, *_), _ = draft_step(layer, batch, prepare)
    queries = torch.as_strided(q_pe, (5, 8, 128), q_pe.stride(), q_pe.storage_offset() - 128)
    assert torch.equal(absorbed, torch.bmm(queries.transpose(0, 1), layer.w_kc_qrep).transpose(0, 1))
    assert calls["mla_qk_rope_cat"]["q_nope"].data_ptr() == absorbed.data_ptr()


@pytest.mark.parametrize(
    "changes",
    [
        {"is_dcp_q_replicate_phase": lambda batch: False},
        {"use_dsa": True},
        {"mono_pre": {}},
        {"alt_stream": "side", "capturing": True},
        {"current_attention_backend": "dsa"},
        {"w_kc_qrep": torch.zeros(8, 128, 512, dtype=torch.float8_e4m3fn)},
    ],
    ids=[
        "queries_not_replicated",
        "sparse",
        "monokernel_front",
        "norms_on_a_side_stream",
        "another_core",
        "fp8",
    ],
)
def test_a_draft_prepare_the_absorption_route_does_not_restate_is_sglangs(monkeypatch, changes):
    layer, batch, prepare, calls = absorbing_draft(monkeypatch, **changes)
    for _ in range(2):
        calls.clear()
        state = DRAFT_PREPARE(prepare, layer, torch.arange(5), "hidden", batch, "allocator", None, None)
        assert "prepare" in calls and torch.equal(state[2], torch.ones(5, 8, 512, dtype=torch.bfloat16))
        DRAFT_CORE(lambda *_: "sglang's core", layer, *state)
        assert "mla_qk_absorb_rope_cat" not in calls


def fp8_pool(monkeypatch, **changes):
    """A plain FP8 MLA KV pool of sglang 0.5.24 sharded over 8 DCP ranks (this one the third), ``changes``
    over that; the pool, its layer buffer of 16 rows and a bf16 key of 5 tokens (column slices of a wider
    projection, as sglang's are)."""
    context = ModuleType("sglang.srt.runtime_context")
    context.get_parallel = lambda: SimpleNamespace(attn_dcp_size=8, attn_dcp_rank=2)
    monkeypatch.setitem(sys.modules, context.__name__, context)
    state = dict(
        dtype=torch.float8_e4m3fn,
        use_dsa=False,
        dsa_kv_cache_store_fp8=False,
        fp8_cast_on_write=False,
        write_loc_is_dcp_resolved=False,
        dcp_replicated=False,
    )
    projected = torch.zeros(5, 576 + 16, dtype=torch.bfloat16)
    key = (projected[:, :512].unsqueeze(1), projected[:, 512:576].unsqueeze(1))
    return SimpleNamespace(**(state | changes)), torch.zeros(16, 576, dtype=torch.uint8), key


def test_a_plain_fp8_mla_pool_stores_a_bf16_key_by_one_op_call(monkeypatch):
    """The casts and the scatter as one call, the rows read where they are, the owner rule sglang's."""
    pool, buffer, (k_nope, k_rope) = fp8_pool(monkeypatch)
    asked = []
    monkeypatch.setattr(dflash, "mla_kv_store_fp8_cast", lambda **operands: asked.append(operands))
    loc = torch.arange(5)
    assert DRAFT_KV_WRITE(pool, buffer, loc, k_nope, k_rope) is None
    (operands,) = asked
    assert (operands["cp_world_size"], operands["rank"], operands["storage"]) == (8, 2, "strided_rows")
    assert operands["loc"] is loc and operands["kv_buffer"].shape == (16, 576)
    assert operands["k_nope"].shape == (5, 1, 512) and operands["k_rope"].stride() == (592, 64, 1)
    # a pool whose slots are this rank's already
    pool.write_loc_is_dcp_resolved = True
    DRAFT_KV_WRITE(pool, buffer, loc, k_nope, k_rope)
    assert (asked[1]["cp_world_size"], asked[1]["rank"]) == (1, 0)


@pytest.mark.parametrize(
    "changes",
    [
        dict(dtype=torch.bfloat16),
        dict(use_dsa=True),
        dict(dsa_kv_cache_store_fp8=True),
        dict(fp8_cast_on_write=True),
    ],
    ids=["bf16_pool", "dsa_pool", "dsa_fp8_rows", "cast_in_the_scatter"],
)
def test_an_mla_pool_that_is_not_plain_fp8_stays_on_sglang(monkeypatch, changes):
    pool, buffer, (k_nope, k_rope) = fp8_pool(monkeypatch, **changes)
    monkeypatch.setattr(dflash, "mla_kv_store_fp8_cast", lambda **_: pytest.fail("an op was asked"))
    assert DRAFT_KV_WRITE(pool, buffer, torch.arange(5), k_nope, k_rope) is FallbackReason.OUT_OF_CONTRACT


def test_a_key_already_in_fp8_or_a_write_the_op_declines_stays_on_sglang(monkeypatch):
    pool, buffer, (k_nope, k_rope) = fp8_pool(monkeypatch)
    monkeypatch.setattr(dflash, "mla_kv_store_fp8_cast", lambda **_: FallbackReason.NO_WORKLOAD)
    loc = torch.arange(5)
    assert DRAFT_KV_WRITE(pool, buffer, loc, k_nope, k_rope) is FallbackReason.NO_WORKLOAD
    cast = (k_nope.to(torch.float8_e4m3fn), k_rope.to(torch.float8_e4m3fn))
    assert DRAFT_KV_WRITE(pool, buffer, loc, *cast) is FallbackReason.OUT_OF_CONTRACT
    assert DRAFT_KV_WRITE(pool, buffer, loc.int(), k_nope, k_rope) is FallbackReason.OUT_OF_CONTRACT


def verifying_worker(monkeypatch, **changes):
    """A DFLASH worker of sglang 0.5.24 on ROCm about to commit a recurrent target's states after a verify
    step of three requests: its fused commit kernel off, no megakernel commit, a batch that tracks states,
    ``changes`` over the worker. The worker, the batch, the step's lengths and what the backend's commit and
    sglang's own function were called with."""
    calls = {}
    backend = SimpleNamespace(
        update_mamba_state_after_mtp_verify=lambda **commit: calls.update(commit=commit)
    )
    # what the route reads of the worker through dflash.dflash_worker
    routes_read = dict(need_mamba_verify_commit=True, use_commit_metadata=False, megakernel_kda=None)
    worker = SimpleNamespace(
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(attn_backend=backend, model="model")),
        routes_read=SimpleNamespace(**(routes_read | changes)),
    )
    monkeypatch.setattr(dflash, "dflash_worker", lambda worker: worker.routes_read)
    batch = SimpleNamespace(
        mamba_track_indices=torch.arange(3),
        tree_cache=SimpleNamespace(page_size=64),
        req_pool_indices=torch.arange(5),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.speculative.dflash_worker_v2",
        SimpleNamespace(mamba_track_grid=lambda page_size: 2 * page_size),
    )
    lens = dict(
        seq_lens_pre_verify=torch.tensor([100, 126, 300]),
        seq_lens_post_verify=torch.tensor([105, 129, 301]),
        commit_lens=torch.tensor([5, 3, 1], dtype=torch.int32),
    )
    return worker, batch, lens, calls, lambda *args, **own: calls.update(own=(args, own))


def test_a_dflash_verifys_commit_steps_come_from_one_op_call(monkeypatch):
    """The two step tensors of the backend's commit are the op's; the rest of the call is sglang's."""
    worker, batch, lens, calls, own = verifying_worker(monkeypatch)
    monkeypatch.setattr(
        dflash, "dflash_commit_steps", lambda **asked: calls.update(op=asked) or ("last", "track")
    )
    assert DFLASH_COMMIT(own, worker, batch=batch, **lens) is None
    assert "own" not in calls
    asked = calls["op"]
    assert (
        asked["seq_lens_pre"] is lens["seq_lens_pre_verify"] and asked["commit_lens"] is lens["commit_lens"]
    )
    assert asked["seq_lens_post"] is lens["seq_lens_post_verify"] and asked["track_interval"] == 128
    commit = calls["commit"]
    assert (commit["last_correct_step_indices"], commit["mamba_steps_to_track"]) == ("last", "track")
    assert commit["mamba_track_indices"] is batch.mamba_track_indices and commit["model"] == "model"
    assert torch.equal(commit["req_pool_indices"], torch.arange(3))


@pytest.mark.parametrize(
    ("changes", "tracks", "declines"),
    [
        ({"use_commit_metadata": True}, True, False),
        ({"megakernel_kda": "megakernel"}, True, False),
        ({"need_mamba_verify_commit": False}, True, False),
        ({}, False, False),
        ({}, True, True),
    ],
    ids=[
        "sglangs_fused_kernel",
        "megakernel_commit",
        "nothing_to_commit",
        "no_tracked_states",
        "the_op_declines",
    ],
)
def test_a_dflash_verifys_commit_the_route_does_not_restate_is_sglangs(
    monkeypatch, changes, tracks, declines
):
    worker, batch, lens, calls, own = verifying_worker(monkeypatch, **changes)
    if not tracks:
        batch.mamba_track_indices = None
    monkeypatch.setattr(
        dflash,
        "dflash_commit_steps",
        lambda **asked: calls.update(op=asked) or FallbackReason.NO_SCHEMA,
    )
    DFLASH_COMMIT(own, worker, batch=batch, **lens)
    assert calls["own"] == ((worker,), dict(batch=batch, **lens))
    assert "commit" not in calls and ("op" in calls) == declines


class ReplicatedLinear:
    """sglang's ReplicatedLinear as the conv's kernel projection is built: a bf16 weight, no bias."""

    def __init__(self, weight=None, **changes):
        self.weight = torch.randn(24, 64, dtype=torch.bfloat16) if weight is None else weight
        self.bias = None
        self.quant_method = UnquantizedLinearMethod()
        vars(self).update(changes)


class UnquantizedLinearMethod:
    pass


def grouped_conv(monkeypatch, linear=None):
    """A DFLASH draft's grouped convolution (3 taps, 4 channel groups, hidden size 64) on stand-ins of sglang
    0.5.24's linear layers; its convolution records what it is handed."""
    for name, attr in (
        ("sglang.srt.layers.linear", "ReplicatedLinear"),
        ("sglang.srt.layers.quantization.unquant", "UnquantizedLinearMethod"),
    ):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**{attr: globals()[attr]}))
    convolved = []
    conv = SimpleNamespace(taps=3, num_groups=4, kernel_projection=linear or ReplicatedLinear())
    convolve = lambda hidden, delta, side: convolved.append((hidden, delta, side)) or "convolved"  # noqa: E731
    monkeypatch.setattr(dflash, "grouped_conv", lambda module: SimpleNamespace(convolve=convolve))
    return conv, convolved


def test_a_draft_convs_kernel_projection_is_one_op_call(monkeypatch):
    """The coefficients are the op's on the module's weight; the input's convolution takes their first
    side, and the second goes back for finish."""
    conv, convolved = grouped_conv(monkeypatch)
    hidden = torch.randn(5, 64, dtype=torch.bfloat16)
    coefficients = torch.randn(5, 24, dtype=torch.bfloat16)
    asked = {}
    monkeypatch.setattr(
        dflash, "dflash_conv_kernel_projection", lambda **op: asked.update(op) or coefficients
    )
    out, later = DRAFT_CONV(conv, hidden)
    assert asked["hidden_states"] is hidden and asked["weight"] is conv.kernel_projection.weight
    assert out == "convolved" and convolved[0][0] is hidden and convolved[0][2] == 0
    sides = coefficients.reshape(5, 2, 3, 4)
    assert torch.equal(convolved[0][1], sides[:, 0]) and torch.equal(later, sides[:, 1])


@pytest.mark.parametrize(
    "changes",
    [
        {"bias": torch.zeros(24)},
        {"quant_method": object()},
        {"forward": lambda x: x},
        {"weight": torch.randn(24, 64)},
    ],
    ids=["bias", "quantized", "own_forward", "float32_weight"],
)
def test_a_draft_conv_whose_projection_is_not_a_plain_bf16_linear_stays_on_sglang(monkeypatch, changes):
    conv, convolved = grouped_conv(monkeypatch, ReplicatedLinear(**changes))
    monkeypatch.setattr(dflash, "dflash_conv_kernel_projection", lambda **_: pytest.fail("the op was asked"))
    assert DRAFT_CONV(conv, torch.randn(5, 64, dtype=torch.bfloat16)) is FallbackReason.OUT_OF_CONTRACT
    assert not convolved


def test_draft_conv_inputs_outside_the_op_or_an_op_that_declines_stay_on_sglang(monkeypatch):
    conv, convolved = grouped_conv(monkeypatch)
    monkeypatch.setattr(dflash, "dflash_conv_kernel_projection", lambda **_: FallbackReason.NO_WORKLOAD)
    hidden = torch.randn(5, 64, dtype=torch.bfloat16)
    assert DRAFT_CONV(conv, hidden) is FallbackReason.NO_WORKLOAD
    for outside in (hidden.float(), hidden.view(1, 5, 64), torch.randn(64, 5, dtype=torch.bfloat16).T):
        assert DRAFT_CONV(conv, outside) is FallbackReason.OUT_OF_CONTRACT
    assert not convolved


# ------------------------- dflash_shard_argmax / dflash_argmax_pick: a DFLASH verify's greedy pick on the shards

BF16 = torch.bfloat16
LOGITS = "sglang.srt.layers.logits_processor.LogitsProcessor"
CAN_DEFER = ROUTES[f"{LOGITS}._can_defer_plain_gather"]
DEFERRED_ARGMAX = ROUTES[f"{LOGITS}.deferred_argmax"]
CAN_SKIP = ROUTES["sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2._can_skip_verify_logits"]
# eight ranks' shards of 64 columns over 500 tokens: the last rank's shard ends in 12 padded columns
WORLD, SHARD, VOCAB = 8, 64, 500
# the routes keep a score table a softcap for the process's life: a test that needs none made has a softcap of its own
SOFTCAP, UNSEEN_IN_A_PICK, UNSEEN_IN_A_TEST = 30.0, 11.0, 13.0


class OnGpu(torch.Tensor):
    """A CPU tensor the routes take for a GPU's."""

    is_cuda = True


def softcapped(logits, softcap):
    """sglang's softcap_to_float32_logits (cast_to_float32_logits without a softcap), in torch."""
    values = logits.float()
    return values if softcap is None else (values / softcap).tanh() * softcap


def bits(logits):
    """bf16 logits' 16 bits as table indices."""
    return logits.contiguous().view(torch.int16).long() & 0xFFFF


class Processor:
    """sglang 0.5.24's LogitsProcessor as the routes read it, on one rank of the TP group ``group``."""

    do_tensor_parallel_all_gather = True
    use_attn_tp_group = False
    do_tensor_parallel_all_gather_dp_attn = False
    vocab_size = VOCAB
    all_to_all = False

    def __init__(self, group, softcap):
        self.group, self.final_logit_softcapping = group, softcap

    def _can_use_tp_lm_head_all_to_all(self, logits, local_hidden_states, lm_head, logits_metadata):
        return self.all_to_all

    def deferred_local_argmax(self, logits):
        """sglang's softcap_row_argmax: [rows, 2], the best softcapped score of the shard's columns inside the
        vocabulary and the first token that has it; a NaN is never taken (its compare is a strict >)."""
        offset = self.group.rank_in_group * logits.shape[1]
        scores = softcapped(logits, self.final_logit_softcapping)[:, : max(0, VOCAB - offset)]
        best, col = scores.masked_fill(scores.isnan(), -torch.inf).max(dim=1)
        return torch.stack((best, (col + offset).float()), dim=1)


class Group:
    """The TP group: a rank's all-gather keeps what the rank sent, and returns the ranks' payloads once
    ``payloads`` holds them (zeros before)."""

    world_size = WORLD

    def __init__(self):
        self.rank_in_group, self.sent, self.payloads = 0, {}, None

    def all_gather_into_tensor(self, output, payload):
        self.sent[self.rank_in_group] = payload.clone()
        output.copy_(torch.zeros_like(output) if self.payloads is None else self.payloads.view_as(output))


class ShardOp:
    """dflash_shard_argmax in torch: a row's (best score, its token, 0, 0), the scores the table's at the logits'
    bits, the best as torch.argmax takes it. The ranks in ``declines`` get ``reason`` instead."""

    def __init__(self, group, declines=(), reason=FallbackReason.OUT_OF_CONTRACT):
        self.group, self.declines, self.reason, self.tables, self.asked = (
            group,
            set(declines),
            reason,
            [],
            None,
        )

    def __call__(self, logits, score_table, valid_width, col_offset):
        self.tables.append(score_table)
        if self.group.rank_in_group in self.declines:
            return self.reason
        out = torch.zeros(logits.shape[0], 4)
        out[:, 0], out[:, 1] = -torch.inf, col_offset
        if valid_width:
            scores = score_table[bits(logits)[:, :valid_width]]
            col = torch.argmax(scores, dim=1, keepdim=True)
            out[:, 0], out[:, 1] = scores.gather(1, col).squeeze(1), (col.squeeze(1) + col_offset).float()
        return out

    def fallback_reason(self, logits, score_table, valid_width, col_offset):
        return self.asked


def pick_op(gathered):
    """dflash_argmax_pick in torch."""
    rank = torch.argmax(gathered[..., 0], dim=0, keepdim=True)
    return gathered[..., 1].gather(0, rank).squeeze(0).long()


@pytest.fixture
def verify(monkeypatch):
    """sglang 0.5.24's modules the verify routes read, as stand-ins: the TP group, the served path's two float32
    kernels (their calls counted), and the two ops in torch."""
    group, softcap_calls = Group(), []

    def kernel(softcap_of):
        def run(logits, *rest):
            softcap_calls.append(tuple(logits.shape))
            rest[-1].copy_(softcapped(logits, softcap_of(rest)))
            return rest[-1]

        return run

    softcap = ModuleType("sglang.kernels.ops.activation.softcap")
    softcap.softcap_to_float32_logits = kernel(lambda rest: rest[0])
    softcap.cast_to_float32_logits = kernel(lambda rest: None)
    context = ModuleType("sglang.srt.runtime_context")
    context.get_parallel = lambda: SimpleNamespace(tp_group=group)
    for made in (softcap, context):
        monkeypatch.setitem(sys.modules, made.__name__, made)
    made = SimpleNamespace(group=group, softcap_calls=softcap_calls, capturing=False, shard=ShardOp(group))
    made.pick = pick_op
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: made.capturing)
    monkeypatch.setattr(dflash, "dflash_shard_argmax", made.shard)
    monkeypatch.setattr(dflash, "dflash_argmax_pick", lambda gathered: made.pick(gathered))
    return made


def verify_rows(softcap):
    """Rows of logits [rows, WORLD * SHARD] bf16 whose greedy pick tells the rules apart, the columns past the
    vocabulary holding what no pick may take."""
    generator = torch.Generator().manual_seed(7)
    rows = torch.randn(8, WORLD * SHARD, generator=generator)
    # far past where the softcap flattens: every such logit softcaps to one value
    cap = 40.0 * (softcap or 1.0)
    # the softcap's tie across ranks: the greater logit later, the pick the earlier
    rows[0, 70], rows[0, 300] = cap, 2 * cap
    # a NaN before every number, and the first of two
    rows[1, 20], rows[1, 410], rows[1, 450] = cap, torch.nan, torch.nan
    # two zeros of either sign are equal: the pick the last column of rank 0, not the first of rank 1
    rows[2] = -rows[2].abs() - 1
    rows[2, SHARD - 1], rows[2, SHARD] = -0.0, 0.0
    # the best in the last column of the vocabulary
    rows[3, VOCAB - 1] = cap
    # every score equal
    rows[4] = 1.5
    # the best of a row on the last rank alone, and all its other ranks' equal
    rows[5] = -3.0
    rows[5, VOCAB - 7] = -2.0
    # the columns past the vocabulary: greater than any logit, and a NaN
    rows[:, VOCAB:] = 4 * cap
    rows[:, VOCAB + 3] = torch.nan
    return rows.to(BF16)


def shard_of(rows, rank):
    return rows[:, rank * SHARD : (rank + 1) * SHARD].contiguous().as_subclass(OnGpu)


def head_of(rank):
    """sglang's lm head on ``rank``, as the routes read it."""
    return SimpleNamespace(tp_size=WORLD, shard_indices=SimpleNamespace(org_vocab_start_index=rank * SHARD))


def greedy_tokens(verify, rows, softcap):
    """Every rank's deferred_argmax of its shard of ``rows``: the ranks' calls up to their all-gather first (a
    rank sees its own payload alone), then again with every rank's payload gathered."""
    processor, group = Processor(verify.group, softcap), verify.group
    group.payloads, tokens = None, []
    for gathered in (False, True):
        for rank in range(WORLD):
            group.rank_in_group = rank
            tokens.append(DEFERRED_ARGMAX(None, processor, shard_of(rows, rank)))
        if not gathered:
            group.payloads, tokens = torch.stack([group.sent[r] for r in range(WORLD)]), []
    return tokens


def served_tokens(rows, softcap):
    """The served path's pick: torch.argmax of the gathered rows' vocabulary columns, cast and softcapped."""
    return torch.argmax(softcapped(rows[:, :VOCAB], softcap), dim=-1)


@pytest.mark.parametrize("softcap", [SOFTCAP, None], ids=["softcapped", "plain"])
@pytest.mark.parametrize(
    "declining", [(), (3,), range(WORLD)], ids=["served", "a_rank_declines", "all_decline"]
)
def test_the_ranks_best_of_their_bests_is_torch_argmax_of_the_served_rows(verify, softcap, declining):
    """A softcap's tie across ranks, a NaN, zeros of both signs at a shard's edge, the last token, a row of equal
    scores and padded columns greater than any logit: every rank returns the served path's token. A rank whose
    dispatcher declines the shard's call runs sglang's kernel and sends the same 16 bytes a row (sglang's kernel
    never takes a NaN: the rows' NaN is not on that rank)."""
    rows = verify_rows(softcap)
    if len(declining) == WORLD:
        rows = rows[[0, 2, 3, 4, 5, 6, 7]]  # sglang's kernel on every rank: no row with a NaN
    verify.shard.declines = set(declining)
    tokens = greedy_tokens(verify, rows, softcap)
    want = served_tokens(rows, softcap)
    # row 0: the softcap makes columns 70 and 300 equal and the first is taken; without one 300 is greater
    tie = 70 if softcap else 300
    assert want[:3].tolist() == ([tie, 410, 63] if len(declining) < WORLD else [tie, 63, VOCAB - 1])
    assert all(t.dtype == torch.int64 and torch.equal(t, want) for t in tokens)
    sent = verify.group.sent
    assert all(sent[r].shape == (rows.shape[0], 4) and sent[r].dtype == torch.float32 for r in range(WORLD))
    # the score table: sglang's own kernel over the 65536 patterns, at most once (an earlier test's serves this
    # softcap too), the same tensor at every call
    tables = verify.shard.tables
    assert verify.softcap_calls in ([], [(1, 1 << 16)]) and all(t is tables[0] for t in tables)
    patterns = torch.cat((torch.arange(1 << 15), torch.arange(-(1 << 15), 0))).to(torch.int16).view(BF16)
    assert torch.equal(tables[0].nan_to_num(nan=7.0), softcapped(patterns, softcap).nan_to_num(nan=7.0))


def test_a_shard_left_on_its_rank_has_its_tokens_picked_there_and_handed_over_by_deferred_argmax(verify):
    """_can_defer_plain_gather is asked where _get_logits would gather, in the target's graph: the tokens are
    picked there, and the worker's deferred_argmax of that shard, or of its first rows (a replay's step), asks no
    op and gathers nothing. A view of the shard's memory once the shard itself is gone is picked anew."""
    rows, group = verify_rows(SOFTCAP), verify.group
    shards = [shard_of(rows, rank) for rank in range(WORLD)]
    processor, want = Processor(group, SOFTCAP), served_tokens(rows, SOFTCAP)

    def left(rank):
        group.rank_in_group = rank
        return CAN_DEFER(lambda *a: False, processor, shards[rank], None, head_of(rank), None)

    group.payloads = None
    assert all(left(rank) for rank in range(WORLD))
    group.payloads = torch.stack([group.sent[r] for r in range(WORLD)])
    assert all(left(rank) for rank in range(WORLD))
    asked, group.sent = len(verify.shard.tables), {}
    for rank in range(WORLD):
        group.rank_in_group = rank
        assert torch.equal(DEFERRED_ARGMAX(None, processor, shards[rank]), want)
        assert torch.equal(DEFERRED_ARGMAX(None, processor, shards[rank][:3]), want[:3])
    assert len(verify.shard.tables) == asked and group.sent == {}
    group.rank_in_group, group.payloads = 5, group.payloads[:, :3].contiguous()
    view = shards[5][:3]
    del shards[5]
    assert torch.equal(DEFERRED_ARGMAX(None, processor, view), want[:3])
    assert len(verify.shard.tables) == asked + 1 and list(group.sent) == [5]


def test_the_tokens_handed_over_are_the_presented_shards_or_picked_anew_never_anothers(verify):
    """A server holds a graph a decode bucket and replays whichever fits the step: two graphs' shards and token
    buffers (a replay rewrites both in place), presented in turn, then an eager shard never seen, a copy of a
    graph's shard, and another tensor at the address of a graph's shard that was freed."""
    group, processor = verify.group, Processor(verify.group, SOFTCAP)
    group.rank_in_group = rank = 2
    generator = torch.Generator().manual_seed(11)

    def step(rows):
        """A step's rows on every rank, this rank's shard of them, and their served tokens."""
        logits = (torch.randn(rows, WORLD * SHARD, generator=generator) * 3).to(BF16)
        return logits, logits[:, rank * SHARD : (rank + 1) * SHARD], served_tokens(logits, SOFTCAP)

    def ranks_payloads(logits):
        """What the all-gather returns for these rows: every rank's best of them."""
        scores = softcapped(logits[:, :VOCAB], SOFTCAP)
        payloads = torch.zeros(WORLD, logits.shape[0], 4)
        for r in range(WORLD):
            best, col = scores[:, r * SHARD : (r + 1) * SHARD].max(dim=1)
            payloads[r, :, 0], payloads[r, :, 1] = best, (col + r * SHARD).float()
        return payloads

    def capture(rows):
        """A graph of ``rows`` rows: its shard, left on the rank where _get_logits asks, and its token buffer."""
        logits, shard, want = step(rows)
        memory, group.payloads = shard.contiguous(), None
        buffer = memory.as_subclass(OnGpu)  # the shard tensor; ``memory`` outlives it where the test frees it
        # the forward before the capture: it makes the table, and gathers nothing here
        CAN_DEFER(lambda *a: False, processor, buffer, None, head_of(rank), None)
        group.payloads = ranks_payloads(logits)
        assert CAN_DEFER(lambda *a: False, processor, buffer, None, head_of(rank), None) is True
        tokens = DEFERRED_ARGMAX(None, processor, buffer)
        assert torch.equal(tokens, want)
        return buffer, tokens, memory

    def replay(graph, rows):
        """A replay for a step of ``rows`` rows: the graph's launches rewrite its shard and its tokens."""
        (buffer, tokens, _), (_, shard, want) = graph, step(graph[0].shape[0])
        buffer.copy_(shard)
        tokens.copy_(want)
        return buffer[:rows], want[:rows]

    def picks_anew(presented, logits):
        """The route's tokens of a shard it holds none for: the three launches, at the worker's call."""
        asked, group.sent, group.payloads = len(verify.shard.tables), {}, ranks_payloads(logits)
        tokens = DEFERRED_ARGMAX(None, processor, presented)
        assert len(verify.shard.tables) == asked + 1 and list(group.sent) == [rank]
        return tokens

    a, b = capture(40), capture(80)
    asked, group.sent = len(verify.shard.tables), {}
    for graph, rows in ((a, 40), (b, 75), (a, 35), (b, 80), (a, 40)):
        presented, want = replay(graph, rows)
        assert torch.equal(DEFERRED_ARGMAX(None, processor, presented), want)
    # handed over: no op asked, nothing gathered
    assert len(verify.shard.tables) == asked and group.sent == {}
    # an eager shard never seen, and a copy of graph A's shard: picked anew, not A's or B's tokens
    logits, shard, want = step(40)
    assert torch.equal(picks_anew(shard.contiguous().as_subclass(OnGpu), logits), want)
    presented, want = replay(a, 40)
    logits = torch.zeros(40, WORLD * SHARD, dtype=BF16)
    logits[:, rank * SHARD : (rank + 1) * SHARD] = presented
    assert torch.equal(picks_anew(presented.clone(), logits), served_tokens(logits, SOFTCAP))
    # graph B's shard freed and another tensor at its address, of its shape: picked anew, not B's tokens
    address, memory = b[0].data_ptr(), b[2]
    del b, graph, presented
    logits, shard, want = step(memory.shape[0])
    memory.copy_(shard)
    reused = memory.as_subclass(OnGpu)
    assert reused.data_ptr() == address
    assert torch.equal(picks_anew(reused, logits), want)
    # and graph A's are still handed over
    presented, want = replay(a, 40)
    assert torch.equal(DEFERRED_ARGMAX(None, processor, presented), want)


def test_a_pick_the_dispatcher_declines_is_sglangs_argmax_of_the_ranks_scores(verify):
    verify.pick = lambda gathered: FallbackReason.NOT_MEASURED
    rows = verify_rows(SOFTCAP)
    tokens = greedy_tokens(verify, rows, SOFTCAP)
    assert all(torch.equal(t, served_tokens(rows, SOFTCAP)) for t in tokens)


@pytest.mark.parametrize("reason", [FallbackReason.DISABLED, FallbackReason.NO_SCHEMA])
def test_with_the_shard_op_off_deferred_argmax_is_sglangs_own(verify, reason):
    """Off is off on every rank alike: sglang's function, its own payload."""
    verify.shard.declines, verify.shard.reason = set(range(WORLD)), reason
    shard = torch.zeros(5, SHARD, dtype=BF16).as_subclass(OnGpu)
    processor = Processor(verify.group, SOFTCAP)
    assert DEFERRED_ARGMAX(lambda self, logits: "sglang's", processor, shard) == "sglang's"
    assert verify.group.sent == {}


def test_a_shard_that_is_not_bf16_is_sglangs_own(verify):
    shard = torch.zeros(5, SHARD).as_subclass(OnGpu)
    assert (
        DEFERRED_ARGMAX(lambda self, logits: "sglang's", Processor(verify.group, SOFTCAP), shard)
        == "sglang's"
    )
    assert verify.shard.tables == [] and verify.softcap_calls == []


def test_inside_a_capture_before_any_table_the_shard_is_sglangs_kernels_with_the_same_payload(verify):
    """The table is one launch of sglang's kernel, made outside a graph capture: a first call inside one asks no
    op and makes no table."""
    verify.capturing = True
    rows = verify_rows(UNSEEN_IN_A_PICK)[[0, 2, 3, 4, 5, 6, 7]]
    tokens = greedy_tokens(verify, rows, UNSEEN_IN_A_PICK)
    assert all(torch.equal(t, served_tokens(rows, UNSEEN_IN_A_PICK)) for t in tokens)
    assert verify.shard.tables == [] and verify.softcap_calls == []


def shard_call(verify, softcap, rank=2, dtype=BF16):
    """(processor, logits, hidden states, lm head, metadata) of a target verify's _can_defer_plain_gather."""
    verify.group.rank_in_group = rank
    logits = torch.zeros(10, SHARD, dtype=dtype).as_subclass(OnGpu)
    return Processor(verify.group, softcap), logits, None, head_of(rank), None


def new_lines(caplog, call):
    """The route's log lines of ``call()``, and its answer."""
    before = len(caplog.records)
    answer = call()
    return [r.getMessage() for r in caplog.records[before:] if r.name == dflash.__name__], answer


@pytest.mark.parametrize("softcap", [SOFTCAP, None], ids=["softcapped", "plain"])
@pytest.mark.parametrize("asked", [None, FallbackReason.NOT_WARMED], ids=["warm", "not_warmed"])
def test_a_bf16_verify_shard_the_op_serves_stays_on_its_rank(verify, caplog, softcap, asked):
    """sglang's own test says no (a softcap, or its switch off); the route says yes where the op serves the rows,
    also before a call outside a capture warmed their Point. sglang's own yes is not asked about. The route's
    line is said once a process."""
    caplog.set_level(logging.WARNING)
    verify.shard.asked = asked
    call = shard_call(verify, softcap)
    lines, stays = new_lines(caplog, lambda: CAN_DEFER(lambda *a: False, *call))
    assert stays is True and len(lines) <= 1 and all("stay on the TP ranks' shards" in line for line in lines)
    assert new_lines(caplog, lambda: CAN_DEFER(lambda *a: False, *call)) == ([], True)
    verify.shard.asked = FallbackReason.NO_WORKLOAD
    assert CAN_DEFER(lambda *a: True, *call) is True


@pytest.mark.parametrize(
    ("change", "why", "softcap"),
    [
        (
            lambda v, c: setattr(c[0], "do_tensor_parallel_all_gather", False),
            "not gathered over the TP",
            SOFTCAP,
        ),
        (lambda v, c: setattr(c[0], "use_attn_tp_group", True), "not gathered over the TP group", SOFTCAP),
        (lambda v, c: setattr(c[0], "do_tensor_parallel_all_gather_dp_attn", True), "not gathered", SOFTCAP),
        (lambda v, c: setattr(c[0], "all_to_all", True), "all-to-all", SOFTCAP),
        (lambda v, c: setattr(c[3], "tp_size", 4), "not the ranks' in order", SOFTCAP),
        (
            lambda v, c: setattr(c[3].shard_indices, "org_vocab_start_index", 0),
            "not the ranks' in order",
            SOFTCAP,
        ),
        (lambda v, c: setattr(c[0], "vocab_size", WORLD * SHARD + 1), "do not cover the vocabulary", SOFTCAP),
        (lambda v, c: setattr(v, "capturing", True), "inside a graph capture", UNSEEN_IN_A_TEST),
        (
            lambda v, c: setattr(v.shard, "asked", FallbackReason.NO_WORKLOAD),
            "10 rows (no_workload)",
            SOFTCAP,
        ),
        (lambda v, c: setattr(v.shard, "asked", FallbackReason.DISABLED), "10 rows (disabled)", SOFTCAP),
        (lambda v, c: setattr(v.shard, "asked", FallbackReason.NOT_QUALIFIED), "(not_qualified)", SOFTCAP),
    ],
    ids=[
        "no_tp_gather",
        "attention_tp_group",
        "dp_attention",
        "lm_head_all_to_all",
        "head_of_another_tp",
        "shards_out_of_order",
        "vocabulary_past_the_shards",
        "first_seen_in_a_capture",
        "no_workload",
        "disabled",
        "not_qualified",
    ],
)
def test_the_verify_logits_are_gathered_as_sglang_gathers_them(verify, caplog, change, why, softcap):
    """Each condition alone keeps sglang's gather, and says why once a process."""
    caplog.set_level(logging.WARNING)
    call = shard_call(verify, softcap)
    change(verify, call)
    lines, stays = new_lines(caplog, lambda: CAN_DEFER(lambda *a: False, *call))
    assert stays is False and len(lines) <= 1 and all(why in line for line in lines)
    assert new_lines(caplog, lambda: CAN_DEFER(lambda *a: False, *call)) == ([], False)
    assert verify.shard.tables == []  # nothing was picked


@pytest.mark.parametrize(
    "logits",
    [torch.zeros(10, SHARD), torch.zeros(10, 2 * SHARD, dtype=BF16)[:, ::2], torch.zeros(SHARD, dtype=BF16)],
    ids=["float32", "strided", "one_row"],
)
def test_a_shard_that_is_not_a_contiguous_bf16_matrix_is_gathered(verify, logits):
    call = list(shard_call(verify, SOFTCAP))
    call[1] = logits.as_subclass(OnGpu)
    assert CAN_DEFER(lambda *a: False, *call) is False and verify.softcap_calls == []


def test_a_shard_off_the_gpu_is_gathered(verify):
    call = list(shard_call(verify, SOFTCAP))
    call[1] = torch.zeros(10, SHARD, dtype=BF16)
    assert CAN_DEFER(lambda *a: False, *call) is False


def sampling(**changed):
    """A batch's sampling info as sglang's function reads it: plain greedy unless ``changed``."""
    plain = {
        "is_all_greedy": True,
        "has_custom_logit_processor": False,
        "acc_linear_penalties": None,
        "penalizer_orchestrator": None,
        "grammar_mask": None,
        "logit_bias": None,
        "sampling_mask_batch_indices": None,
    }
    return SimpleNamespace(**(plain | changed))


@pytest.mark.parametrize(
    ("batch", "info", "why"),
    [
        ({}, sampling(is_all_greedy=False), "sampling"),
        ({"return_logprob": True}, sampling(), "logprobs"),
        ({"has_grammar": True}, sampling(), "a grammar"),
        ({}, sampling(has_custom_logit_processor=True), "a logit processor"),
        ({}, sampling(logit_bias=torch.zeros(1)), "a logit bias"),
        ({}, sampling(penalizer_orchestrator=SimpleNamespace(is_required=True)), "penalties"),
    ],
    ids=["sampling", "logprobs", "grammar", "logit_processor", "logit_bias", "penalties"],
)
@pytest.mark.parametrize("sglangs", [True, False], ids=["skips", "gathers"])
def test_whether_a_step_skips_its_verify_logits_stays_sglangs_answer(
    monkeypatch, caplog, batch, info, why, sglangs
):
    """The route returns what sglang's own function returns, whatever the step; where that is no it says once a
    process why the step is not plain greedy."""
    caplog.set_level(logging.WARNING)
    worker = SimpleNamespace(routes_read=SimpleNamespace(selector_sample=None))
    monkeypatch.setattr(dflash, "dflash_worker", lambda worker: worker.routes_read)
    step = SimpleNamespace(**({"has_grammar": False, "return_logprob": False} | batch))
    lines, skips = new_lines(caplog, lambda: CAN_SKIP(lambda self, batch, info: sglangs, worker, step, info))
    assert skips is sglangs and len(lines) <= 1
    assert all(f"not plain greedy ({why})" in line for line in lines) and (not sglangs or not lines)


# ----------------------------------------------- dflash_mlp_gate_up_silu: a DFLASH draft MLP before its down_proj

DRAFT_MLP = ROUTES["sglang.srt.models.dflash.DFlashMLP.forward"]
DRAFT_MLP_KEY = FastKeyFnGenerator(
    FastKeyCodec.from_contract(DFLASH_MLP_GATE_UP_SILU), torch.device("cpu")
).generate()


@pytest.fixture
def draft_mlp(monkeypatch):
    """A DFLASH draft MLP as the route on DFlashMLP.forward reads it (SiluAndMul after an unbiased, unquantized
    bf16 gate | up projection of 128 features to 2 x 16 rows on this rank, a down_proj that marks what it is
    handed) and the op's stand-in, which takes five rows."""
    names = {
        "sglang.srt.layers.activation": "SiluAndMul",
        "sglang.srt.layers.linear": "MergedColumnParallelLinear",
        "sglang.srt.layers.quantization.unquant": "UnquantizedLinearMethod",
    }
    stubs = {}
    for module_name, class_name in names.items():
        module = ModuleType(module_name)
        stubs[class_name] = type(class_name, (), {})
        setattr(module, class_name, stubs[class_name])
        monkeypatch.setitem(sys.modules, module_name, module)
    context = ModuleType("sglang.srt.runtime_context")
    context.get_forward = lambda: SimpleNamespace(sp_active=False)
    monkeypatch.setitem(sys.modules, context.__name__, context)
    calls = []

    def op(**call):
        calls.append(call)
        return call["out"] if call["x"].shape[0] == 5 else FallbackReason.NO_WORKLOAD

    monkeypatch.setattr(dflash_mlp, "dflash_mlp_gate_up_silu", op)
    linear = stubs["MergedColumnParallelLinear"]()
    vars(linear).update(
        quant_method=stubs["UnquantizedLinearMethod"](),
        bias=None,
        gather_output=False,
        weight=torch.nn.Parameter(torch.zeros(32, 128, dtype=BF16), requires_grad=False),
    )
    module = SimpleNamespace(
        act_fn=stubs["SiluAndMul"](), gate_up_proj=linear, down_proj=lambda rows: (("down", rows), None)
    )
    return SimpleNamespace(module=module, calls=calls)


def test_the_draft_mlp_hands_its_op_the_output_that_keys_the_call(draft_mlp, caplog):
    """The contract's inter_size is in no input's shape (the weight has twice as many rows), so the route hands
    the op the output: the dispatcher finds a key for the call as made, and without the output it finds none.
    What the op fills goes to the module's own down_proj, and the first serve is logged with the sizes."""
    rows = torch.zeros(5, 128, dtype=BF16)
    marked, out = DRAFT_MLP(draft_mlp.module, rows)
    (call,) = draft_mlp.calls
    assert call["x"] is rows and call["weight"] is draft_mlp.module.gate_up_proj.weight
    assert marked == "down" and out is call["out"] and tuple(out.shape) == (5, 16) and out.dtype == BF16
    assert DRAFT_MLP_KEY(call) is not None
    assert DRAFT_MLP_KEY({**call, "out": None}) is None
    assert "aklr dflash mlp serves 5 rows" in caplog.text


def test_rows_the_draft_mlp_op_declines_are_sglangs(draft_mlp, caplog):
    """A row count the op has no kernel for goes back with the op's reason and a line saying so; a module that is
    not the unbiased bf16 gate | up projection is sglang's without the op being asked."""
    assert DRAFT_MLP(draft_mlp.module, torch.zeros(45, 128, dtype=BF16)) is FallbackReason.NO_WORKLOAD
    assert "aklr dflash mlp stands aside at 45 rows: no_workload" in caplog.text
    draft_mlp.module.gate_up_proj.bias = torch.zeros(32, dtype=BF16)
    assert DRAFT_MLP(draft_mlp.module, torch.zeros(5, 128, dtype=BF16)) is FallbackReason.OUT_OF_CONTRACT
    assert len(draft_mlp.calls) == 1


# ------------------------- dflash_shard_topk / dflash_topk_pick: a DFLASH2 draft's candidates on the shards

CANDIDATE_TOPK = ROUTES["sglang.srt.models.dflash.candidate_topk"]


def k_first(values, tokens, k):
    """The k first along the last dim: the greater value first, equal ones the lower token first."""
    by_token = torch.sort(tokens, dim=-1, stable=True).indices
    by_value = torch.sort(values.gather(-1, by_token), dim=-1, descending=True, stable=True).indices
    return by_token.gather(-1, by_value)[..., :k]


def test_the_ranks_candidates_gathered_and_picked_are_the_whole_rows_k_first(verify, monkeypatch, caplog):
    """Each rank's top 8 of its shard (the ops in torch), one float32 payload a rank gathered, the pick: the whole
    row's 8 first, equal logits the lower token first, the values torch.topk's. Rank 3's dispatcher declines its
    shard and sends sglang's top-k in the same payload. A call asking for the partition, and a group of one, stay
    sglang's. One line each outcome."""
    caplog.set_level(logging.WARNING)
    group, k = verify.group, 8
    rows = (torch.randn(5, WORLD * SHARD, generator=torch.Generator().manual_seed(3)) * 4).to(BF16)
    rows[1, 70], rows[1, 300] = 99.0, 99.0
    stand_in = SimpleNamespace(
        project_candidate_logits=lambda hidden, lm_head, num_org, use_quant_head: hidden,
        radix_topk=lambda logits, k: torch.topk(logits, k, dim=-1),
    )
    monkeypatch.setattr(dflash, "sglang_dflash", lambda: stand_in)
    monkeypatch.setitem(sys.modules, "sglang.srt.models.dflash", SimpleNamespace())

    def shard(logits, col_offset, out):
        if group.rank_in_group == 3:
            return FallbackReason.OUT_OF_CONTRACT
        columns = torch.arange(logits.shape[1]).expand(logits.shape)
        first = k_first(logits.float(), columns, out.shape[1])
        return out.copy_(
            torch.stack((logits.float().gather(-1, first), (first + col_offset).float()), dim=-1)
        )

    def pick(gathered):
        ranks, n, k, _ = gathered.shape
        row_major = gathered.permute(1, 0, 2, 3).reshape(n, ranks * k, 2)
        first = k_first(row_major[..., 0], row_major[..., 1], k)
        return row_major[..., 1].gather(-1, first).long(), row_major[..., 0].gather(-1, first)

    monkeypatch.setattr(dflash, "dflash_shard_topk", shard)
    monkeypatch.setattr(dflash, "dflash_topk_pick", pick)

    def candidates(rank, own=None, **kw):
        group.rank_in_group = rank
        head = SimpleNamespace(
            weight=torch.zeros(SHARD, 4, dtype=BF16).as_subclass(OnGpu),
            quant_method=None,
            shard_indices=SimpleNamespace(org_vocab_start_index=rank * SHARD, num_org_elements=SHARD),
        )
        return CANDIDATE_TOPK(own, rows[:, rank * SHARD : (rank + 1) * SHARD].contiguous(), head, k, **kw)

    group.payloads = None
    lines, _ = new_lines(caplog, lambda: [candidates(rank) for rank in range(WORLD)])
    group.payloads = torch.stack([group.sent[r] for r in range(WORLD)])
    want = k_first(rows.float(), torch.arange(WORLD * SHARD).expand(rows.shape), k)
    assert want[1, :2].tolist() == [70, 300]
    for ids, values, partition in [candidates(rank) for rank in range(WORLD)]:
        assert partition is None and ids.dtype == torch.int64 and torch.equal(ids, want)
        assert torch.equal(values, torch.topk(rows.float(), k).values)
    assert set(lines) == {
        f"aklr dflash candidates: 5 rows, {SHARD} columns a rank, top 8: dflash_shard_topk {reason}, "
        "dflash_topk_pick served"
        for reason in ("served", "out_of_contract")
    }
    own = lambda hidden, lm_head, k, with_partition: ("sglang's", with_partition)  # noqa: E731
    lines, got = new_lines(caplog, lambda: candidates(0, own, with_partition=True))
    assert got == ("sglang's", True) and lines == [
        "aklr dflash candidates: sglang's candidate_topk takes 5 rows, top 8: the call asks for the vocabulary's "
        "partition (lse)"
    ]
    monkeypatch.setattr(group, "world_size", 1, raising=False)
    lines, got = new_lines(caplog, lambda: candidates(0, own))
    assert got == ("sglang's", False) and lines[0].endswith("one rank: nothing is gathered")


@pytest.mark.parametrize(
    ("loaded", "pad"), [({}, 0), ({"intermediate_pad": None}, 0), ({"intermediate_pad": 128}, 128)]
)
def test_mxfp4_router_experts_take_the_padding_sglangs_loader_added(monkeypatch, loaded, pad):
    """sglang 0.5.23's Quark MXFP4 loader pads the experts' intermediate size to aiter's alignment
    and keeps the pad on the experts, for aiter to skip; experts loaded without one have none."""
    module = ModuleType("sglang.srt.runtime_context")
    module.get_parallel = lambda: SimpleNamespace(moe_ep_size=1)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for check in ("runtime_falls_back", "topk_falls_back", "experts_fall_back"):
        monkeypatch.setattr(qwen2_moe.moe_blocks, check, lambda *args, **kwargs: False)
    calls = []
    monkeypatch.setattr(qwen2_moe, "qwen2_moe_mxfp4_router_experts", lambda **call: calls.append(call))
    weight = torch.zeros(1)
    experts = SimpleNamespace(
        scheme=type("QuarkW4A4MXFp4MoE", (), {})(),
        w13_weight=weight,
        w13_weight_scale=weight,
        w2_weight=weight,
        w2_weight_scale=weight,
        **loaded,
    )
    block = SimpleNamespace(
        experts=experts,
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=10)),
        gate=SimpleNamespace(weight=weight),
        shared_expert_gate=SimpleNamespace(weight=weight),
        num_fused_shared_experts=1,
    )
    QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8))
    (call,) = calls
    assert call["intermediate_pad"] == pad and call["topk"] == 10
