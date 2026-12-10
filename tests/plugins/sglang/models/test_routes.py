# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 (and
of 0.5.22's forward context, for a route that declares both)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_backend import api as dsa_backend
from aklr.plugins.sglang.layers.dsa_indexer import api as dsa_indexer
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN2_ROUTER_EXPERTS = ROUTES["sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
SPARSE_PREPARE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_absorb_rocm_prepare"]
DCP_PARTIAL = ROUTES["sglang.srt.layers.attention.dsa.dsa_backend_hip.forward_triton_dcp_partial"]
GLOBAL_TOPK = ROUTES["sglang.kernels.ops.attention.dsa.dcp_topk_hip.dcp_global_slots_hip"]
POOL_WRITE = ROUTES["sglang.srt.mem_cache.memory_pool.MLATokenToKVPool._write_mla_kv_buffer"]
NOPE_PROLOGUE = ROUTES["sglang.srt.layers.attention.dsa.indexer_prologue_hip.RocmNoPEPrologue.forward"]
PREPARE_LATENT = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention.prepare_qkv_latent"]
OUTPUT_GATE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention._compute_output_gate"]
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


def sparse_layer(monkeypatch, tokens=5, heads=16, capturing=False, **changes):
    """A Kimi-K3.1 sparse MLA layer of sglang 0.5.24 whose queries every DCP rank computes (``heads`` of
    them), about to prepare a target-verify step of ``tokens`` and then decode it on gfx950's sparse MLA
    kernel: bf16 weights, aiter's fused norms on the main stream, the DSA backend's core, ``changes`` over
    the layer. The layer, the batch, sglang's own prepare (what it returns is ``own``), the decode's
    operands after the queries, and what sglang's functions and the two prep ops were called with."""
    calls = {}

    def recorded(name, result=None):
        def call(*args, **kwargs):
            calls[name] = (args, kwargs)
            return result

        return call

    latent = torch.arange(tokens * 88, dtype=torch.float32).reshape(tokens, 88).to(torch.bfloat16) / 64
    topk = torch.zeros(tokens, 2048, dtype=torch.int32)
    module = SimpleNamespace(
        is_in_tc_piecewise_cuda_graph=lambda: False,
        FORWARD_ABSORB_CORE_ATTENTION_BACKENDS=["dsa"],
        get_attn_tp_context=lambda: SimpleNamespace(fetch_qkv_latent=lambda: latent),
        fused_qk_rmsnorm_bf16=lambda q, q_weight, q_eps, k, k_weight, k_eps: (q + 1, k + 2),
        a16w16_linear=lambda x, weight: (x.float() @ weight.float().T).to(torch.bfloat16),
        get_kv_layers=lambda: SimpleNamespace(
            layer=lambda layer_id: SimpleNamespace(
                store_mla=lambda *args: calls.setdefault("store_mla", args)
            )
        ),
    )
    stand_ins = {
        "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm": module,
        "sglang.srt.model_executor.runner": SimpleNamespace(get_is_capture_mode=lambda: capturing),
        "sglang.srt.runtime_context": SimpleNamespace(
            get_parallel=lambda: SimpleNamespace(attn_dcp_rank=3, attn_dcp_size=8)
        ),
        "sglang.srt.layers.attention.dsa": SimpleNamespace(
            dsa_backend_hip=SimpleNamespace(_gfx950_decode_enabled=lambda: True)
        ),
        "sglang.kernels.ops.attention.dsa": SimpleNamespace(
            sparse_mla_decode_gfx950=SimpleNamespace(
                supports_sparse_mla_decode_gfx950=lambda q, kv, v: True,
                num_splits_for=lambda rows, share: 1,
                D_V=512,
                D_ROPE=64,
                ROW_BYTES=656,
                _jit_module=lambda: SimpleNamespace(run=recorded("decode")),
            )
        ),
    }
    for name, stand_in in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, stand_in)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    rocm = SimpleNamespace(use_aiter=True, use_aiter_gfx95=True, is_block_scale_fp8=lambda linear: False)
    monkeypatch.setattr(kimi_k3, "mla_rocm_module", lambda module: rocm)
    monkeypatch.setattr(kimi_k3, "mla_attention", lambda attn: attn.routes_read)
    for op in ("dsa_dcp_decode_absorb_prep", "dsa_dcp_decode_prep", "dsa_dcp_global_topk_absorb_prep"):
        monkeypatch.setattr(
            dsa_backend,
            op,
            lambda op=op, **operands: (
                calls.setdefault(op, operands)
                and tuple(
                    operands[name]
                    for name in ("out", "local_slots", "lengths", "q_fp8", "q_scale", "q_rope_out")
                    if name in operands
                )
            ),
        )
    generator = torch.Generator().manual_seed(0)
    state = dict(
        is_dcp_q_replicate_phase=lambda batch: True,
        is_dcp_mla_decode_phase=lambda batch: True,
        use_deep_gemm_bmm=False,
        w_kc_qrep=torch.randn(heads, 128, 512, generator=generator).to(torch.bfloat16),
        q_b_proj_qrep_weight=torch.randn(heads * 192, 8, generator=generator).to(torch.bfloat16),
        q_b_proj=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
        q_lora_rank=8,
        kv_lora_rank=16,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        num_local_heads=heads // 8,
        dcp_size=8,
        use_dsa=True,
        alt_stream=None,
        rotary_emb=None,
        current_attention_backend="dsa",
        q_a_layernorm=SimpleNamespace(weight="q norm weight", variance_epsilon=1e-6),
        kv_a_layernorm=SimpleNamespace(weight="kv norm weight", variance_epsilon=1e-5),
        attn_mqa_for_dcp_decode=SimpleNamespace(v_head_dim=128, scaling=0.0625, layer_id=7),
        indexer=SimpleNamespace(),
    )
    # what the route reads of the layer through kimi_k3.mla_attention
    routes_read = dict(
        mono_pre=None,
        applies_rope_in_prepare=lambda batch: False,
        skip_rope_for_dsa_tilelang_fused=lambda: False,
        run_or_reuse_indexer=recorded("indexer", topk),
        split_q_nope_pe=lambda q, cache: (q[..., :128], q[..., 128:], cache[..., 16:].unsqueeze(1)),
    )
    for name, value in changes.items():
        (routes_read if name in routes_read else state)[name] = value
    layer = SimpleNamespace(**state, routes_read=SimpleNamespace(**routes_read))
    batch = SimpleNamespace(forward_mode=object(), out_cache_loc=torch.arange(tokens))
    own = (
        torch.zeros(tokens, heads, 64, dtype=torch.bfloat16),
        "k_pe",
        torch.ones(tokens, heads, 512, dtype=torch.bfloat16),
        "k_nope",
        batch,
        "allocator",
        "positions",
        topk,
        None,
        None,
    )
    decode = (torch.zeros(4, 656, dtype=torch.uint8), topk, layer.attn_mqa_for_dcp_decode)
    return layer, batch, recorded("prepare", own), decode, calls


def prepared(layer, batch, prepare):
    return SPARSE_PREPARE(prepare, layer, "positions", "hidden", batch, "allocator", None, "previous")


def decoded(state, decode):
    return DCP_PARTIAL(SimpleNamespace(attn_dcp_size=8), state[2], state[0], *decode)


def test_a_sparse_layers_absorption_waits_for_its_decodes_prep_once_seen_to_reach_it(monkeypatch):
    """The first prepare of a forward mode is sglang's whole and its decode's prep the unabsorbing op: what
    prepare returned is seen at the decode. From then the prepare stops before its torch.bmm and the decode's
    one op call absorbs the queries, the first 128 columns of q_b's heads, with the replica's rows 512 first."""
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    state = prepared(layer, batch, prepare)
    assert calls["prepare"][0] == (layer, "positions", "hidden", batch, "allocator", None, "previous")
    assert torch.equal(state[2], torch.ones(5, 16, 512, dtype=torch.bfloat16))
    assert not dsa_backend.absorb_seen(batch.forward_mode)
    out, lse = decoded(state, decode)
    assert dsa_backend.absorb_seen(batch.forward_mode)
    assert "dsa_dcp_decode_absorb_prep" not in calls
    assert calls["dsa_dcp_decode_prep"]["q_nope"].shape == (5 * 16, 1, 512)
    assert (out.shape, lse.shape) == ((5, 16, 512), (5, 16))

    calls.clear()
    q_pe, k_pe, absorbed, k_nope, *rest, unabsorbed = prepared(layer, batch, prepare)
    assert "prepare" not in calls
    hidden, q_lora, positions, indexed, previous = calls["indexer"][0]
    assert (hidden, q_lora.shape, positions, indexed, previous) == (
        "hidden",
        (5, 8),
        "positions",
        batch,
        "previous",
    )
    assert (absorbed.shape, q_pe.shape, k_nope.shape) == ((5, 16, 512), (5, 16, 64), (5, 1, 16))
    assert rest[:3] == [batch, "allocator", "positions"] and rest[3] is decode[1] and rest[4] is None
    assert unabsorbed is None
    decoded((q_pe, k_pe, absorbed), decode)
    asked = calls["dsa_dcp_decode_absorb_prep"]
    assert "dsa_dcp_decode_prep" not in calls
    assert asked["q_nope"].shape == (5 * 16, 1, 128) and asked["storage"] == "strided_rows"
    assert asked["q_nope"].data_ptr() == q_pe.data_ptr() - 128 * 2
    assert torch.equal(asked["w_kc"], layer.w_kc_qrep.transpose(1, 2))
    assert (asked["cp_world_size"], asked["rank"]) == (8, 3)


@pytest.mark.parametrize(
    ("declines", "capturing"),
    [("op", False), ("route", False), ("op", True)],
    ids=["the_op_declines", "the_decode_route_declines", "a_first_call_inside_a_capture"],
)
def test_an_absorption_left_and_not_taken_is_sglangs_bmm_before_anything_reads_it(
    monkeypatch, declines, capturing
):
    """The buffer a prepare left unfilled is filled by forward_absorb_rocm_prepare's torch.bmm when the
    absorbing op, or the decode route itself, hands the call back."""
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    decoded(prepared(layer, batch, prepare), decode)
    if capturing:
        # a replica this process has no rows-first copy of yet
        layer.w_kc_qrep = layer.w_kc_qrep.clone()
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif declines == "op":
        monkeypatch.setattr(dsa_backend, "dsa_dcp_decode_absorb_prep", lambda **_: FallbackReason.NOT_WARMED)
    else:
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.layers.attention.dsa",
            SimpleNamespace(dsa_backend_hip=SimpleNamespace(_gfx950_decode_enabled=lambda: False)),
        )
    calls.clear()
    q_pe, k_pe, absorbed, *_ = prepared(layer, batch, prepare)
    queries = torch.as_strided(q_pe, (5, 16, 128), q_pe.stride(), q_pe.storage_offset() - 128)
    expected = torch.bmm(queries.transpose(0, 1), layer.w_kc_qrep).transpose(0, 1)
    result = decoded((q_pe, k_pe, absorbed), decode)
    assert torch.equal(absorbed, expected)
    if declines == "route":
        assert result is FallbackReason.OUT_OF_CONTRACT and "dsa_dcp_decode_prep" not in calls
    else:
        assert calls["dsa_dcp_decode_prep"]["q_nope"].data_ptr() == absorbed.data_ptr()


def unabsorbed_queries(layer, q_pe):
    """sglang's torch.bmm of the queries before absorption, the 128 columns ahead of ``q_pe``, on the replica."""
    queries = torch.as_strided(q_pe, (5, 16, 128), q_pe.stride(), q_pe.storage_offset() - 128)
    return torch.bmm(queries.transpose(0, 1), layer.w_kc_qrep).transpose(0, 1)


@pytest.mark.parametrize("declines", [False, True], ids=["the_op_absorbs", "the_op_declines"])
def test_a_copy_of_the_buffer_a_prepare_left_is_given_the_absorbed_queries(monkeypatch, declines):
    """A decode handed a copy of the buffer its prepare left unfilled (another address, the buffer's shape, dtype
    and device, beside the RoPE parts of the prepare's queries) takes the absorption the buffer is owed: the
    absorbing op absorbs the queries, or the copy gets sglang's torch.bmm before the unabsorbing prep reads it.
    The forward mode's absorption still waits."""
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    decoded(prepared(layer, batch, prepare), decode)
    if declines:
        monkeypatch.setattr(dsa_backend, "dsa_dcp_decode_absorb_prep", lambda **_: FallbackReason.NOT_WARMED)
    calls.clear()
    q_pe, k_pe, absorbed, *_ = prepared(layer, batch, prepare)
    copy = torch.full_like(absorbed, float("nan"))
    decoded((q_pe, k_pe, copy), decode)
    if declines:
        assert torch.equal(copy, unabsorbed_queries(layer, q_pe))
        assert calls["dsa_dcp_decode_prep"]["q_nope"].data_ptr() == copy.data_ptr()
    else:
        assert calls["dsa_dcp_decode_absorb_prep"]["q_nope"].data_ptr() == q_pe.data_ptr() - 128 * 2
        assert "dsa_dcp_decode_prep" not in calls
    assert dsa_backend.absorb_seen(batch.forward_mode)


@pytest.mark.parametrize(
    "next_prepare",
    ["waits", "waits_held", "sglangs"],
    ids=["absorption_left", "buffer_still_held", "sglangs_whole"],
)
def test_a_buffer_left_for_a_decode_that_never_ran_is_dropped_and_its_mode_no_longer_waits(
    monkeypatch, next_prepare
):
    """A prepare's unfilled buffer that its decode was never handed is not a later call's: the next prepare
    that leaves its own drops it (filled first where something still holds it), and a decode handed sglang's
    own queries runs on them as they are. From then the forward mode's prepare is sglang's whole."""
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    decoded(prepared(layer, batch, prepare), decode)
    earlier = prepared(layer, batch, prepare)
    if next_prepare != "waits_held":
        del earlier
    if next_prepare == "sglangs":
        layer.is_dcp_q_replicate_phase = lambda batch: False
    calls.clear()
    state = prepared(layer, batch, prepare)
    if next_prepare == "waits_held":
        assert torch.equal(earlier[2], unabsorbed_queries(layer, earlier[0]))
    queries = state[2].clone()
    decoded(state, decode)
    assert torch.equal(state[2], queries)
    if next_prepare == "sglangs":
        assert calls["dsa_dcp_decode_prep"]["q_nope"].data_ptr() == state[2].data_ptr()
    else:
        assert calls["dsa_dcp_decode_absorb_prep"]["q_nope"].data_ptr() == state[0].data_ptr() - 128 * 2
    assert not dsa_backend.absorb_seen(batch.forward_mode)
    layer.is_dcp_q_replicate_phase = lambda batch: True
    for _ in range(2):
        calls.clear()
        decoded(prepared(layer, batch, prepare), decode)
        assert "prepare" in calls and not dsa_backend.absorb_seen(batch.forward_mode)


@pytest.mark.parametrize("arrives", ["other_rows", "other_dtype", "other_queries"])
def test_a_decode_handed_what_is_not_its_prepares_buffer_raises(monkeypatch, arrives):
    """A decode whose prepare left its buffer unfilled, handed neither that buffer nor a copy of it to take the
    absorption into (other rows or dtype, or RoPE parts of other queries), raises rather than run on queries no
    one computed; AKLR_DISABLE=dsa_dcp_decode_absorb_prep@1.0 keeps the absorption in sglang's prepare."""
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    decoded(prepared(layer, batch, prepare), decode)
    calls.clear()
    q_pe, k_pe, absorbed, *_ = prepared(layer, batch, prepare)
    q_nope = {"other_rows": absorbed[:4], "other_dtype": absorbed.float()}.get(arrives, absorbed).clone()
    q_rope = q_pe.clone() if arrives == "other_queries" else q_pe
    with pytest.raises(RuntimeError, match=r"AKLR_DISABLE=dsa_dcp_decode_absorb_prep@1\.0"):
        decoded((q_rope, k_pe, q_nope), decode)
    assert "dsa_dcp_decode_prep" not in calls and "decode" not in calls
    monkeypatch.setenv("AKLR_DISABLE", "dsa_dcp_decode_absorb_prep@1.0")
    env.reset_cache()
    assert not dsa_backend.absorb_seen(batch.forward_mode)
    calls.clear()
    decoded(prepared(layer, batch, prepare), decode)
    assert "prepare" in calls


@pytest.mark.parametrize(
    "changes",
    [
        {"is_dcp_q_replicate_phase": lambda batch: False},
        {"use_dsa": False},
        {"mono_pre": {}},
        {"alt_stream": "side", "capturing": True},
        {"current_attention_backend": "triton"},
        {"applies_rope_in_prepare": lambda batch: True},
        {"w_kc_qrep": torch.zeros(16, 128, 512, dtype=torch.float8_e4m3fn)},
    ],
    ids=[
        "queries_not_replicated",
        "dense",
        "monokernel_front",
        "norms_on_a_side_stream",
        "another_core",
        "rope",
        "fp8",
    ],
)
def test_a_prepare_the_absorption_route_does_not_restate_is_sglangs_and_leaves_nothing(monkeypatch, changes):
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch, **changes)
    for _ in range(2):
        calls.clear()
        state = prepared(layer, batch, prepare)
        assert "prepare" in calls and "indexer" not in calls
        decoded(state, decode)
        assert "dsa_dcp_decode_absorb_prep" not in calls and not dsa_backend.absorb_seen(batch.forward_mode)


def top_k_call(out, rows=5, **changes):
    """dcp_global_slots_hip's arguments as dsa_dcp_sharded_hip.dcp_global_topk passes them on 8 ranks: lengths and a
    page table of more rows than the call's, ``changes`` over them."""
    call = dict(
        gathered=torch.randn(8 * rows, 2048),
        positions=torch.zeros(rows, 2048, dtype=torch.int32),
        global_lens=torch.full((rows + 2,), 9000, dtype=torch.int32),
        page_table=torch.zeros(rows + 4, 18, dtype=torch.int32),
        out=out,
        span=512,
        world=8,
        rank=3,
    )
    return call | changes


def indexing_layer(monkeypatch, **top_k):
    """sparse_layer's, its indexer running the global top-k's route as sglang's DCP indexer runs
    dcp_global_slots_hip (``top_k`` over its arguments) into the top-k it returns; the absorption seen."""
    held = {}

    def indexer(*args):
        held["calls"]["indexer"] = (args, {})
        held["calls"]["top-k"] = GLOBAL_TOPK(**top_k_call(top_k.pop("out", held["topk"]), **top_k))
        return held["topk"]

    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch, run_or_reuse_indexer=indexer)
    held.update(calls=calls, topk=decode[1])
    decoded(prepared(layer, batch, prepare), decode)
    calls.clear()
    return layer, batch, prepare, decode, calls


def test_a_sparse_layers_global_top_k_makes_its_decodes_inputs_in_its_launch(monkeypatch):
    """The prepare offers the queries before absorption while its indexer runs: the global top-k's route asks
    the fused op into sglang's top-k, with the queries, their RoPE parts and the replica's rows 512 first, and the
    decode takes what it made without asking a prep op. The offer ends with the indexer."""
    layer, batch, prepare, decode, calls = indexing_layer(monkeypatch)
    q_pe, k_pe, absorbed, *_ = prepared(layer, batch, prepare)
    asked = calls["dsa_dcp_global_topk_absorb_prep"]
    assert calls["top-k"] is decode[1] and asked["out"] is decode[1]
    assert asked["q_nope"].shape == (5 * 16, 1, 128) and asked["storage"] == "strided_rows"
    assert asked["q_nope"].data_ptr() == q_pe.data_ptr() - 128 * 2
    assert asked["q_rope"].data_ptr() == q_pe.data_ptr()
    assert torch.equal(asked["w_kc"], layer.w_kc_qrep.transpose(1, 2))
    assert (asked["global_lens"].shape, asked["page_table"].shape, asked["span"], asked["rank"]) == (
        (5,),
        (5, 18),
        512,
        3,
    )
    decoded((q_pe, k_pe, absorbed), decode)
    assert "dsa_dcp_decode_absorb_prep" not in calls and "dsa_dcp_decode_prep" not in calls
    ran = calls["decode"][0]
    assert ran[0] is asked["q_fp8"] and ran[1] is asked["q_scale"] and ran[2] is asked["q_rope_out"]
    assert ran[4] is asked["local_slots"] and ran[5] is asked["lengths"]
    assert GLOBAL_TOPK(**top_k_call(decode[1])) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    "top_k",
    [{"world": 4}, {"rows": 6}, {"declines": True}],
    ids=["four_ranks", "rows_not_the_queries", "the_op_declines"],
)
def test_a_global_top_k_the_route_does_not_fuse_leaves_the_decode_to_its_absorbing_prep(monkeypatch, top_k):
    declines = top_k.pop("declines", False)
    if "rows" in top_k:
        top_k["out"] = torch.zeros(top_k["rows"], 2048, dtype=torch.int32)
    layer, batch, prepare, decode, calls = indexing_layer(monkeypatch, **top_k)
    if declines:
        monkeypatch.setattr(
            dsa_backend,
            "dsa_dcp_global_topk_absorb_prep",
            lambda **operands: calls.setdefault("fused", operands) and FallbackReason.NO_WORKLOAD,
        )
    q_pe, k_pe, absorbed, *_ = prepared(layer, batch, prepare)
    assert isinstance(calls["top-k"], FallbackReason)
    assert ("fused" in calls) == declines and "dsa_dcp_global_topk_absorb_prep" not in calls
    decoded((q_pe, k_pe, absorbed), decode)
    assert calls["dsa_dcp_decode_absorb_prep"]["slots"] is decode[1]


@pytest.mark.parametrize("other", ["top_k", "rope_parts", "nope_buffer"])
def test_inputs_made_from_another_top_k_or_other_queries_are_not_the_decodes(monkeypatch, other):
    """A decode handed other slots than the top-k the fused op wrote, or other RoPE parts than the ones it
    read, runs its absorbing prep on its own; one handed a copy of the buffer its prepare left, beside the
    RoPE parts the fused op read, takes what the op made."""
    layer, batch, prepare, decode, calls = indexing_layer(monkeypatch)
    q_pe, k_pe, absorbed, *_ = prepared(layer, batch, prepare)
    slots = decode[1].clone() if other == "top_k" else decode[1]
    q_rope = q_pe.clone() if other == "rope_parts" else q_pe
    q_nope = torch.zeros_like(absorbed) if other == "nope_buffer" else absorbed
    decoded((q_rope, k_pe, q_nope), (decode[0], slots, decode[2]))
    if other == "nope_buffer":
        assert "dsa_dcp_decode_absorb_prep" not in calls and "dsa_dcp_decode_prep" not in calls
        assert calls["decode"][0][0] is calls["dsa_dcp_global_topk_absorb_prep"]["q_fp8"]
        return
    asked = calls["dsa_dcp_decode_absorb_prep"]
    assert asked["slots"] is slots and asked["q_rope"].data_ptr() == q_rope.data_ptr()
    assert "dsa_dcp_decode_prep" not in calls


def test_a_sparse_layers_offer_ends_with_an_indexer_that_raises(monkeypatch):
    """However the indexer ends, the prepare withdraws the queries it offered the global top-k's route and
    the write it resolved for the indexer's prologue: neither is a later call's."""
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    decoded(prepared(layer, batch, prepare), decode)
    calls.clear()

    def indexer(*args):
        raise RuntimeError("the indexer failed")

    layer.routes_read.run_or_reuse_indexer = indexer
    with pytest.raises(RuntimeError, match="the indexer failed"):
        prepared(layer, batch, prepare)
    assert dsa_indexer.take_kv_write(layer.indexer) is None
    assert GLOBAL_TOPK(**top_k_call(decode[1])) is FallbackReason.OUT_OF_CONTRACT
    assert "dsa_dcp_global_topk_absorb_prep" not in calls


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "inside_a_capture"])
def test_a_replica_written_in_place_has_its_key_rows_copied_again(monkeypatch, capturing):
    """The op reads a copy of the replica's rows, 512 first. Once the replica is written in place the copy
    is made again; inside a capture, where none can be made, the absorption is sglang's torch.bmm on the
    replica as it is and the decode's prep the unabsorbing op."""
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    decoded(prepared(layer, batch, prepare), decode)
    decoded(prepared(layer, batch, prepare)[:3], decode)
    assert torch.equal(calls["dsa_dcp_decode_absorb_prep"]["w_kc"], layer.w_kc_qrep.transpose(1, 2))
    calls.clear()
    layer.w_kc_qrep.mul_(2)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    q_pe, k_pe, absorbed, *_ = prepared(layer, batch, prepare)
    decoded((q_pe, k_pe, absorbed), decode)
    if not capturing:
        assert torch.equal(calls["dsa_dcp_decode_absorb_prep"]["w_kc"], layer.w_kc_qrep.transpose(1, 2))
        return
    assert "dsa_dcp_decode_absorb_prep" not in calls and "dsa_dcp_decode_prep" in calls
    queries = torch.as_strided(q_pe, (5, 16, 128), q_pe.stride(), q_pe.storage_offset() - 128)
    assert torch.equal(absorbed, torch.bmm(queries.transpose(0, 1), layer.w_kc_qrep).transpose(0, 1))


@pytest.mark.parametrize("route", ["decode", "global_top_k"])
@pytest.mark.parametrize(
    ("nope_gap", "rope_gap", "asked"),
    [(8, 4, True), (4, 4, False), (8, 2, False)],
    ids=["a_pitch_the_kernels_load", "nope_heads_not_8_values_apart", "rope_heads_not_4_values_apart"],
)
def test_query_heads_at_a_pitch_the_prep_kernels_do_not_load_are_sglangs(
    monkeypatch, route, nope_gap, rope_gap, asked
):
    """The prep kernels load a NoPE head 16 bytes at a time and the absorbing ones a RoPE head 8, and raise on
    heads that are not a multiple of 8 values apart (4 for the RoPE part): the decode's and the global top-k's
    routes leave such a call to sglang instead of asking an op."""
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    nope = 512 if route == "decode" else 128
    q_nope = torch.zeros(5, 16, nope + nope_gap, dtype=torch.bfloat16)[..., :nope]
    q_rope = torch.zeros(5, 16, 64 + rope_gap, dtype=torch.bfloat16)[..., :64]
    if route == "decode":
        result, op = decoded((q_rope, "k_pe", q_nope), decode), "dsa_dcp_decode_prep"
    else:
        dsa_backend.offer_absorb(layer, q_nope, q_rope, layer.w_kc_qrep)
        result, op = GLOBAL_TOPK(**top_k_call(decode[1])), "dsa_dcp_global_topk_absorb_prep"
    assert (op in calls) == asked
    assert (result is FallbackReason.OUT_OF_CONTRACT) != asked


def fp8_ds_mla_pool(monkeypatch):
    """An fp8_ds_mla KV pool of sglang 0.5.24 with power-of-two scales on DCP rank 3 of 8, a write of five tokens'
    key parts (columns of wider projections, as sglang's) and what the store op was asked."""
    asked = []
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        SimpleNamespace(get_parallel=lambda: SimpleNamespace(attn_dcp_rank=3, attn_dcp_size=8)),
    )
    monkeypatch.setattr(dsa_backend, "dsa_kv_store_fp8", lambda **operands: asked.append(operands))
    pool = SimpleNamespace(
        dsa_kv_cache_store_fp8=True,
        kv_scale_ue8m0=True,
        write_loc_is_dcp_resolved=False,
        dcp_replicated=False,
    )
    latent = torch.zeros(5, 576, dtype=torch.bfloat16)
    write = (torch.zeros(16, 656, dtype=torch.uint8), torch.arange(5), latent[:, :512], latent[:, 512:])
    return pool, write, asked


def declared_kv_write(pool, result=None):
    """A write declared with kv_write, as a model's api module declares its own for a pool that is not
    fp8_ds_mla, and the calls it was asked. It takes ``pool``'s writes alone and returns ``result``: writes
    declare for the process, so a pool of its own keeps a test's apart."""
    asked = []

    @dsa_backend.kv_write
    def write(self, dst_buffer, loc, cache_k_nope, cache_k_rope):
        if self is not pool:
            return FallbackReason.OUT_OF_CONTRACT
        asked.append((dst_buffer, loc, cache_k_nope, cache_k_rope))
        return result

    return asked


def test_a_kv_write_resolved_is_not_made_and_once_another_launch_makes_it_the_pool_skips_it(monkeypatch):
    """kv_store_operands runs the store with the pool's route resolving: the store op's operands come back and
    nothing is written. Once kv_store_done reports the write made, the pool's next call of that write is
    skipped; the one after, and any other write, are the op's."""
    pool, write, asked = fp8_ds_mla_pool(monkeypatch)
    resolved = dsa_backend.kv_store_operands(lambda: POOL_WRITE(pool, *write))
    operands = resolved[0]
    assert (
        not asked and operands["loc"] is write[1] and (operands["cp_world_size"], operands["rank"]) == (8, 3)
    )
    assert operands["k_nope"].shape == (5, 1, 512) and operands["storage"] == "strided_rows"
    dsa_backend.kv_store_done(resolved)
    assert POOL_WRITE(pool, *write) is None and not asked
    POOL_WRITE(pool, *write)
    assert len(asked) == 1
    dsa_backend.kv_store_done(resolved)
    POOL_WRITE(pool, write[0], write[1], write[2].clone(), write[3])
    assert len(asked) == 2


@pytest.mark.parametrize("other", ["slots", "rope_part", "rank"])
def test_a_write_other_than_the_one_another_launch_made_is_the_pools(monkeypatch, other):
    """The pool skips only the write another launch made: one at other slots, of another RoPE part or sharded
    for another rank is the store op's, though its buffer and its NoPE part are that write's."""
    pool, write, asked = fp8_ds_mla_pool(monkeypatch)
    dsa_backend.kv_store_done(dsa_backend.kv_store_operands(lambda: POOL_WRITE(pool, *write)))
    buffer, loc, k_nope, k_rope = write
    if other == "rank":
        parallel = SimpleNamespace(attn_dcp_rank=4, attn_dcp_size=8)
        monkeypatch.setitem(
            sys.modules, "sglang.srt.runtime_context", SimpleNamespace(get_parallel=lambda: parallel)
        )
    POOL_WRITE(
        pool,
        buffer,
        loc.clone() if other == "slots" else loc,
        k_nope,
        k_rope.clone() if other == "rope_part" else k_rope,
    )
    assert len(asked) == 1


def test_a_write_that_is_not_the_pool_routes_resolves_to_nothing(monkeypatch):
    """Nor is it made while it is resolved: it reaches no write declared with kv_write."""
    pool, write, asked = fp8_ds_mla_pool(monkeypatch)
    pool.kv_scale_ue8m0 = False
    declared = declared_kv_write(pool)
    assert dsa_backend.kv_store_operands(lambda: POOL_WRITE(pool, *write)) is None
    assert not asked and not declared


def test_a_kv_write_of_nope_rows_at_a_pitch_the_store_kernels_do_not_load_is_sglangs(monkeypatch):
    """The store kernels load a token's NoPE key 16 bytes at a time and raise on rows that are not a multiple
    of 8 values apart: such a write resolves to nothing for another launch, and the pool's own call is
    sglang's."""
    pool, (buffer, loc, _, k_rope), asked = fp8_ds_mla_pool(monkeypatch)
    k_nope = torch.zeros(5, 516, dtype=torch.bfloat16)[:, :512]
    assert dsa_backend.kv_store_operands(lambda: POOL_WRITE(pool, buffer, loc, k_nope, k_rope)) is None
    assert POOL_WRITE(pool, buffer, loc, k_nope, k_rope) is FallbackReason.OUT_OF_CONTRACT
    assert not asked


@pytest.mark.parametrize("fp8_ds_mla", [False, True], ids=["another_pool", "an_fp8_ds_mla_pool"])
def test_the_pools_route_asks_the_store_op_or_the_write_declared_for_another_pool(monkeypatch, fp8_ds_mla):
    """The pool has one route. A write its own check does not take (here a pool that keeps no DSA rows) goes
    to the writes declared with kv_write, called as the target is: the one that takes it makes the write, the
    store op is not asked, and sglang's own does not run. An fp8_ds_mla pool's write is the store op's and
    reaches no declared write."""
    pool, write, asked = fp8_ds_mla_pool(monkeypatch)
    pool.dsa_kv_cache_store_fp8 = fp8_ds_mla
    declared = declared_kv_write(pool)
    assert POOL_WRITE(pool, *write) is None
    assert (len(asked), len(declared)) == ((1, 0) if fp8_ds_mla else (0, 1))
    assert fp8_ds_mla or all(passed is given for passed, given in zip(declared[0], write, strict=True))


def test_a_declared_kv_write_that_takes_none_of_a_call_leaves_it_to_the_next_and_then_to_sglang(monkeypatch):
    """A declared write returns OUT_OF_CONTRACT for a call it takes none of: the next declared is asked, and
    the call is sglang's when none takes it. The reason the op of the one that takes it gives goes back."""
    pool, write, asked = fp8_ds_mla_pool(monkeypatch)
    pool.dsa_kv_cache_store_fp8 = False
    takes_none = declared_kv_write(pool, FallbackReason.OUT_OF_CONTRACT)
    assert POOL_WRITE(pool, *write) is FallbackReason.OUT_OF_CONTRACT
    declined = declared_kv_write(pool, FallbackReason.NO_WORKLOAD)
    after = declared_kv_write(pool)
    assert POOL_WRITE(pool, *write) is FallbackReason.NO_WORKLOAD
    assert (len(takes_none), len(declined), len(after), len(asked)) == (2, 1, 0, 0)


def test_a_sparse_layers_prepare_resolves_its_kv_write_while_the_indexer_runs_and_makes_none(monkeypatch):
    """The prepare runs the layer's store_mla of its key with the pool's route resolving: sglang's store is called
    with the backend's layer, the batch's slots and the key's parts, and the indexer runs after it."""
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    decoded(prepared(layer, batch, prepare), decode)
    calls.clear()
    q_pe, k_pe, absorbed, k_nope, *_ = prepared(layer, batch, prepare)
    stored = calls["store_mla"]
    assert stored[0] is layer.attn_mqa_for_dcp_decode and stored[1] is batch.out_cache_loc
    assert stored[2] is k_nope and stored[3] is k_pe and "indexer" in calls


class TailOp:
    """An indexer tail op stand-in: what it answers before the GEMMs (``reason``) and after them (``result``),
    its name noted in ``asked`` at each."""

    def __init__(self, name, asked, result):
        self.name, self.asked, self.reason, self.result, self.operands = name, asked, None, result, None

    def fallback_reason(self, **operands):
        self.asked.append(f"{self.name}?")
        return self.reason

    def __call__(self, **operands):
        self.asked.append(self.name)
        self.operands = operands
        return self.result


def nope_prologue(monkeypatch, shards=(8, 3)):
    """Kimi-K3.1's NoPE indexer prologue of sglang 0.5.24 on five tokens, index-K sharded as ``shards`` (world,
    rank), with the MLA KV write fp8_ds_mla_pool's layer resolved on DCP rank 3 of 8 offered on its indexer:
    the call, the two tail ops, the pool with its write and what its store op was asked, and the order the
    tail ops were asked in."""
    pool, write, stored = fp8_ds_mla_pool(monkeypatch)
    asked = []
    tail = (torch.zeros(5, 4, 128, dtype=torch.float8_e4m3fn), torch.zeros(5, 4))
    ops = SimpleNamespace(
        fused=TailOp("fused", asked, tail), plain=TailOp("plain", asked, tail), asked=asked, stored=stored
    )
    monkeypatch.setattr(dsa_indexer, "dsa_indexer_nope_tail_kv_store", ops.fused)
    monkeypatch.setattr(dsa_indexer, "dsa_indexer_nope_tail", ops.plain)
    layer_norm = type("LayerNorm", (), {})
    k_norm = layer_norm()
    vars(k_norm).update(
        elementwise_affine=True,
        use_bias=True,
        weight=torch.ones(128),
        bias=torch.zeros(128),
        variance_epsilon=1e-6,
    )
    indexer_module = SimpleNamespace(
        _index_k_dcp=lambda: shards,
        _is_in_piecewise_or_breakable_cuda_graph=lambda: False,
        is_cp_active=lambda batch: False,
        _use_aiter=True,
        _use_aiter_preshuffle=True,
        _is_fp8_fnuz=False,
    )
    index_pool = SimpleNamespace(
        index_page_size=64,
        get_index_k_with_scale_buffer=lambda layer_id: torch.zeros(2, 64 * 132, dtype=torch.uint8),
    )
    stand_ins = {
        "sglang.srt.layers.attention.dsa": SimpleNamespace(dsa_indexer=indexer_module),
        "sglang.srt.layers.layernorm": SimpleNamespace(LayerNorm=layer_norm),
        "sglang.srt.model_executor.forward_context": SimpleNamespace(get_token_to_kv_pool=lambda: index_pool),
    }
    for name, stand_in in stand_ins.items():
        monkeypatch.setitem(sys.modules, name, stand_in)
    indexer = SimpleNamespace(
        k_norm=k_norm,
        fp4_index_k=False,
        head_dim=128,
        block_size=128,
        scale_fmt="ue8m0",
        softmax_scale=128**-0.5,
        n_heads=4,
        wk=SimpleNamespace(quant_method=SimpleNamespace(apply=lambda layer, hidden: "key_gate")),
        wq_b=lambda q_lora: (torch.zeros(5, 4 * 128, dtype=torch.bfloat16),),
    )
    dsa_indexer.hand_kv_write(indexer, dsa_backend.kv_store_operands(lambda: POOL_WRITE(pool, *write)))
    batch = SimpleNamespace(out_cache_loc=write[1], attn_cp_metadata=None)
    hidden, q_lora = torch.zeros(5, 16, dtype=torch.bfloat16), torch.zeros(5, 8, dtype=torch.bfloat16)
    call = (SimpleNamespace(k_gate_weight="k gate weight"), indexer, hidden, q_lora, batch, 7, None)
    return call, ops, pool, write


def test_a_nope_indexers_tail_makes_the_layers_kv_write_its_prepare_resolved_in_its_launch(monkeypatch):
    """Where the write shards the indexer's slots as the index-K store does, the tail op that makes it too is
    asked before the GEMMs and run after them with the write's key parts and buffer; the pool then skips
    that write, once."""
    call, ops, pool, write = nope_prologue(monkeypatch)
    q_fp8, head_weights = NOPE_PROLOGUE(*call)
    assert ops.asked == ["fused?", "fused"]
    assert (q_fp8.shape, head_weights.shape) == ((5, 4, 128), (5, 4, 1))
    fused = ops.fused.operands
    assert fused["key_gate"] == "key_gate" and fused["query"].shape == (5, 4, 128)
    assert fused["out_cache_loc"].data_ptr() == write[1].data_ptr()
    assert (fused["cp_world_size"], fused["rank"], fused["storage"]) == (8, 3, "strided_rows")
    assert (
        fused["k_nope"].data_ptr() == write[2].data_ptr()
        and fused["k_rope"].data_ptr() == write[3].data_ptr()
    )
    assert fused["kv_buffer"].data_ptr() == write[0].data_ptr()
    assert POOL_WRITE(pool, *write) is None and not ops.stored
    POOL_WRITE(pool, *write)
    assert len(ops.stored) == 1


@pytest.mark.parametrize(
    ("declines", "asked"),
    [
        ("other_shards", ["plain?", "plain"]),
        ("other_slots", ["plain?", "plain"]),
        ("before_the_gemms", ["fused?", "plain?", "plain"]),
        ("after_the_gemms", ["fused?", "fused", "plain"]),
    ],
)
def test_a_kv_write_the_nope_indexers_tail_does_not_make_stays_the_pools(monkeypatch, declines, asked):
    """A write sharded another way or at other slots than the index-K store's is not asked for; one the fused
    op declines, before the GEMMs or after them, leaves the plain tail to run. The pool's route then makes
    the write itself."""
    call, ops, pool, write = nope_prologue(
        monkeypatch, shards=(4, 3) if declines == "other_shards" else (8, 3)
    )
    if declines == "other_slots":
        call[4].out_cache_loc = write[1].clone()
    if declines == "before_the_gemms":
        ops.fused.reason = FallbackReason.NO_WORKLOAD
    if declines == "after_the_gemms":
        ops.fused.result = FallbackReason.NOT_WARMED
    q_fp8, head_weights = NOPE_PROLOGUE(*call)
    assert ops.asked == asked and head_weights.shape == (5, 4, 1)
    assert "k_nope" not in ops.plain.operands
    POOL_WRITE(pool, *write)
    assert len(ops.stored) == 1


def gated_layer(monkeypatch, hidden=None, **changes):
    """A gated Kimi-K3.1 MLA layer of sglang 0.5.24 about to project ``hidden`` (five rows of 16 by default): its
    latent projection (fused_qkv_a_proj_with_mqa, 8 rows) and its output gate's (g_proj, 4 rows) plain bf16
    linears on sglang's main stream, ``changes`` over the layer. The layer, its input and what the
    latent | gate op, which serves, was asked."""
    classes = {}
    for module_name, class_names in {
        "sglang.srt.layers.linear": ("ColumnParallelLinear", "ReplicatedLinear"),
        "sglang.srt.layers.quantization.unquant": ("UnquantizedLinearMethod",),
    }.items():
        module = ModuleType(module_name)
        for class_name in class_names:
            classes[class_name] = type(class_name, (), {})
            setattr(module, class_name, classes[class_name])
        monkeypatch.setitem(sys.modules, module_name, module)
    context = ModuleType("sglang.srt.runtime_context")
    context.get_forward = lambda: SimpleNamespace(sp_active=False)
    monkeypatch.setitem(sys.modules, context.__name__, context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    asked = []
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_latent_gate", lambda **operands: asked.append(operands))

    def linear(rows):
        module = classes["ReplicatedLinear"]()
        vars(module).update(
            quant_method=classes["UnquantizedLinearMethod"](),
            bias=None,
            weight=torch.randn(rows, 16).to(torch.bfloat16),
        )
        return module

    hidden = torch.zeros(5, 16, dtype=torch.bfloat16) if hidden is None else hidden
    state = dict(use_output_gate=True, fused_qkv_a_proj_with_mqa=linear(8), g_proj=linear(4))
    # what the route reads of the layer through kimi_k3.mla_attention
    routes_read = dict(
        mono_pre=None, gate_hidden_states=hidden, gate_alt_stream=None, use_min_latency_fused_a_gemm=False
    )
    for name, value in changes.items():
        (routes_read if name in routes_read else state)[name] = value
    monkeypatch.setattr(kimi_k3, "mla_attention", lambda attn: attn.routes_read)
    return SimpleNamespace(**state, routes_read=SimpleNamespace(**routes_read)), hidden, asked


def test_a_gated_layers_latent_call_makes_its_gate_too_and_hands_it_over_for_that_input_once(monkeypatch):
    """One op call on [fused_qkv_a_proj_with_mqa's rows | g_proj's], a tensor made once, makes the latent the
    route returns and the gate, which _compute_output_gate's route hands over for the same input, once. For
    another input, a second time, or after a call the op declined, the gate is g_proj's; a layer whose gate
    runs on a side stream is sglang's without the op being asked."""
    layer, hidden, asked = gated_layer(monkeypatch)
    latent = PREPARE_LATENT(layer, hidden, "batch")
    (call,) = asked
    assert call["hidden_states"] is hidden and latent is call["latent"]
    assert torch.equal(
        call["weight"], torch.cat([layer.fused_qkv_a_proj_with_mqa.weight, layer.g_proj.weight])
    )
    assert (latent.shape, call["gate"].shape) == ((5, 8), (5, 4))
    assert OUTPUT_GATE(layer, hidden.clone()) is FallbackReason.OUT_OF_CONTRACT
    PREPARE_LATENT(layer, hidden, "batch")
    assert asked[1]["weight"] is call["weight"]
    assert OUTPUT_GATE(layer, hidden) is asked[1]["gate"]
    assert OUTPUT_GATE(layer, hidden) is FallbackReason.OUT_OF_CONTRACT
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_latent_gate", lambda **_: FallbackReason.NO_WORKLOAD)
    assert PREPARE_LATENT(layer, hidden, "batch") is FallbackReason.NO_WORKLOAD
    assert OUTPUT_GATE(layer, hidden) is FallbackReason.OUT_OF_CONTRACT
    layer.routes_read.gate_alt_stream = "side"
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_latent_gate", lambda **_: pytest.fail("the op was asked"))
    assert PREPARE_LATENT(layer, hidden, "batch") is FallbackReason.OUT_OF_CONTRACT


def test_a_sparse_layers_latent_call_of_few_rows_makes_its_indexers_projection_for_the_prologue(monkeypatch):
    """A layer whose indexer's NoPE prologue projects the same input through its merged [wk | weights_proj]
    weight: a latent call of up to 32 rows asks the three-output op with those rows after the layer's own, and
    the prologue's route hands its tail what that call made, in place of sglang's merged GEMM, once and only
    for that very input. Where the op declines, the two-output op is asked and the prologue runs sglang's
    GEMM; a longer call asks the two-output op alone."""
    call, ops, pool, write = nope_prologue(monkeypatch)
    prologue, indexer, hidden = call[:3]
    prologue.k_gate_weight = torch.randn(132, 16).to(torch.bfloat16)
    indexer.rocm_nope_prologue = prologue
    layer, hidden, two = gated_layer(monkeypatch, hidden, indexer=indexer)
    three = []
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_latent_gate_index", lambda **operands: three.append(operands))
    latent = PREPARE_LATENT(layer, hidden, "batch")
    (asked,) = three
    assert not two and latent is asked["latent"] and asked["index"].shape == (5, 132)
    own = torch.cat([layer.fused_qkv_a_proj_with_mqa.weight, layer.g_proj.weight])
    assert torch.equal(asked["weight"], torch.cat([own, prologue.k_gate_weight]))
    assert OUTPUT_GATE(layer, hidden) is asked["gate"]
    NOPE_PROLOGUE(*call)
    assert ops.fused.operands["key_gate"] is asked["index"]
    NOPE_PROLOGUE(*call)
    assert ops.plain.operands["key_gate"] == "key_gate"
    PREPARE_LATENT(layer, hidden, "batch")
    ops.plain.operands = None
    NOPE_PROLOGUE(prologue, indexer, hidden.clone(), *call[3:])
    assert len(three) == 2 and ops.plain.operands["key_gate"] == "key_gate"
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_latent_gate_index", lambda **_: FallbackReason.NO_WORKLOAD)
    assert PREPARE_LATENT(layer, hidden, "batch") is two[0]["latent"]
    assert torch.equal(two[0]["weight"], own)
    ops.plain.operands = None
    NOPE_PROLOGUE(*call)
    assert ops.plain.operands["key_gate"] == "key_gate"
    longer = torch.zeros(40, 16, dtype=torch.bfloat16)
    layer.routes_read.gate_hidden_states = longer
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_latent_gate_index", lambda **_: pytest.fail("the op was asked"))
    assert PREPARE_LATENT(layer, longer, "batch") is two[1]["latent"]


@pytest.mark.parametrize("change", ["written_in_place", "replaced"])
@pytest.mark.parametrize("source", ["fused_qkv_a_proj_with_mqa", "g_proj", "indexer"])
def test_a_weight_written_in_place_or_replaced_has_the_latent_gate_rows_made_again(
    monkeypatch, source, change
):
    """The ops read one tensor of the layer's weights' rows, kept on the layer: the same tensor at every call
    while the weights it was made of are as they were. Once one of them (the latent projection's, the output
    gate's or the indexer's merged weight) is written in place or is another tensor, the rows are made again
    of the weights as they are; inside a graph capture, where none can be made, the call is sglang's."""
    prologue = SimpleNamespace(k_gate_weight=torch.randn(132, 16).to(torch.bfloat16))
    layer, hidden, two = gated_layer(monkeypatch, indexer=SimpleNamespace(rocm_nope_prologue=prologue))
    three, longer = [], torch.zeros(40, 16, dtype=torch.bfloat16)
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_latent_gate_index", lambda **operands: three.append(operands))
    owner, name = (prologue, "k_gate_weight") if source == "indexer" else (getattr(layer, source), "weight")

    def changed():
        if change == "written_in_place":
            getattr(owner, name).mul_(2)
        else:
            setattr(owner, name, getattr(owner, name) * 2)

    def handed():
        """What a call of five rows hands the three-output op and one of 40 rows the two-output op."""
        for rows in (hidden, longer):
            layer.routes_read.gate_hidden_states = rows
            PREPARE_LATENT(layer, rows, "batch")
        return three[-1]["weight"], two[-1]["weight"]

    first = handed()
    again = handed()
    assert again[0] is first[0] and again[1] is first[1]
    changed()
    made = handed()
    assert made[0] is not first[0] and made[1] is not first[1]
    own = torch.cat([layer.fused_qkv_a_proj_with_mqa.weight, layer.g_proj.weight])
    assert torch.equal(made[1], own) and torch.equal(made[0], torch.cat([own, prologue.k_gate_weight]))
    again = handed()
    assert again[0] is made[0] and again[1] is made[1]
    changed()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    asked = len(three) + len(two)
    assert PREPARE_LATENT(layer, longer, "batch") is FallbackReason.OUT_OF_CONTRACT
    assert len(three) + len(two) == asked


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
