# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_backend import api as dsa_backend
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
SPARSE_PREPARE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_absorb_rocm_prepare"]
DCP_PARTIAL = ROUTES["sglang.srt.layers.attention.dsa.dsa_backend_hip.forward_triton_dcp_partial"]
GLOBAL_TOPK = ROUTES["sglang.kernels.ops.attention.dsa.dcp_topk_hip.dcp_global_slots_hip"]
POOL_WRITE = ROUTES["sglang.srt.mem_cache.memory_pool.MLATokenToKVPool._write_mla_kv_buffer"]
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
        _use_aiter=True,
        _use_aiter_gfx95=True,
        _is_block_scale_fp8=lambda linear: False,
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
        _applies_rope_in_prepare=lambda batch: False,
        _skip_rope_for_dsa_tilelang_fused=lambda: False,
        _run_or_reuse_indexer=recorded("indexer", topk),
        _split_q_nope_pe=lambda q, cache: (q[..., :128], q[..., 128:], cache[..., 16:].unsqueeze(1)),
        attn_mqa_for_dcp_decode=SimpleNamespace(v_head_dim=128, scaling=0.0625, layer_id=7),
        indexer=SimpleNamespace(),
    )
    state.update(changes)
    layer = SimpleNamespace(**state)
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


def test_an_absorption_left_that_another_tensor_arrives_for_is_filled_late_and_its_mode_forgotten(
    monkeypatch,
):
    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch)
    decoded(prepared(layer, batch, prepare), decode)
    q_pe, k_pe, absorbed, *_ = prepared(layer, batch, prepare)
    absorbed.zero_()
    decoded((q_pe, k_pe, absorbed.clone()), decode)
    assert absorbed.float().abs().sum() > 0
    assert not dsa_backend.absorb_seen(batch.forward_mode)


@pytest.mark.parametrize(
    "changes",
    [
        {"is_dcp_q_replicate_phase": lambda batch: False},
        {"use_dsa": False},
        {"_mono_pre": {}},
        {"alt_stream": "side", "capturing": True},
        {"current_attention_backend": "triton"},
        {"_applies_rope_in_prepare": lambda batch: True},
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

    layer, batch, prepare, decode, calls = sparse_layer(monkeypatch, _run_or_reuse_indexer=indexer)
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


def test_inputs_made_from_another_top_k_are_not_the_decodes(monkeypatch):
    """A decode handed other slots than the top-k the fused op wrote runs its absorbing prep on those."""
    layer, batch, prepare, decode, calls = indexing_layer(monkeypatch)
    q_pe, k_pe, absorbed, *_ = prepared(layer, batch, prepare)
    other = decode[1].clone()
    decoded((q_pe, k_pe, absorbed), (decode[0], other, decode[2]))
    assert calls["dsa_dcp_decode_absorb_prep"]["slots"] is other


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


def test_a_write_that_is_not_the_pool_routes_resolves_to_nothing(monkeypatch):
    pool, write, asked = fp8_ds_mla_pool(monkeypatch)
    pool.kv_scale_ue8m0 = False
    assert dsa_backend.kv_store_operands(lambda: POOL_WRITE(pool, *write)) is None
    assert not asked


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
