# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 (the DFLASH MLA
draft's: 0.5.24)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.dflash import api as dflash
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


def forward_context(monkeypatch, bound):
    """sglang's forward context, its MoE padding bound ``bound``."""
    module = ModuleType("sglang.srt.model_executor.forward_context")
    module.has_forward_context = lambda: True
    module.get_forward_context = lambda: SimpleNamespace(moe_num_token_non_padded=lambda: bound)
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_deepseek_v2_moe_whose_padded_rows_sglang_masks_stays_on_sglang(
    monkeypatch, moe_checks, bound, masked
):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, no longer an argument."""
    forward_context(monkeypatch, bound)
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
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_qwen3_moe_whose_padded_rows_sglang_masks_stays_on_sglang(monkeypatch, bound, masked):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, a bound 0.5.22's
    Qwen3-MoE forward_normal never passed it."""
    reached = []
    monkeypatch.setattr(qwen3_moe.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    monkeypatch.setattr(qwen3_moe, "qwen3_moe_fp8_moe", lambda **_: pytest.fail("an op was asked"))
    forward_context(monkeypatch, bound)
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
        _use_aiter=True,
        _use_aiter_gfx95=True,
        _is_block_scale_fp8=lambda linear: False,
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
        _dcp_project_before_merge=lambda: True,
        _dcp_project_partials=lambda attn_output: ("projected", attn_output),
        o_proj=lambda x: (("o_proj", x), None),
    )
    layer = SimpleNamespace(**(state | changes))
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
        dict(_dcp_project_before_merge=lambda: False),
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
        _split_q_nope_pe=lambda q, cache: (q[..., :128], q[..., 128:], cache[..., 512:].unsqueeze(1)),
        # sglang's own, through its route
        _applies_rope_in_prepare=lambda batch: DRAFT_ROPE_IN_PREPARE(made[0], batch) is True,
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
        {"_mono_pre": {}},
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
    state = dict(
        _need_mamba_verify_commit=True,
        _use_commit_metadata=False,
        _megakernel_kda=None,
        target_worker=SimpleNamespace(model_runner=SimpleNamespace(attn_backend=backend, model="model")),
    )
    worker = SimpleNamespace(**(state | changes))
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
        ({"_use_commit_metadata": True}, True, False),
        ({"_megakernel_kda": "megakernel"}, True, False),
        ({"_need_mamba_verify_commit": False}, True, False),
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
    conv = SimpleNamespace(
        taps=3,
        num_groups=4,
        kernel_projection=linear or ReplicatedLinear(),
        _convolve=lambda hidden, delta, side: convolved.append((hidden, delta, side)) or "convolved",
    )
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
