# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of a DSpark verify step's start (``deepseek_v41_flash_verify_start``) on stand-ins of the model."""

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.monokernels.deepseek_v41_flash import spec

ROUTES = {declared.target: declared.route for declared in hook.routes()}
HIP = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
IN_GRAPH = ROUTES[f"{HIP}.DeepseekV4HipRadixBackend.init_forward_metadata_in_graph"]

ROWS, COLS, TP, HIDDEN = 6, 24, 4, 5120
OUTPUTS = 8  # the metadata's
SWA_PAGE_RECORDS = 256
SWA_PAGE_BYTES = -(-SWA_PAGE_RECORDS * 584 // 576) * 576


class StandInEmbed:
    def __init__(self, row_start: int, rows: int, dim: int = 16, tp_size: int = TP):
        self.row_start = row_start
        self.rows = rows
        self.dim = dim
        self.tp_size = tp_size
        self._shared = False
        self.peer = None
        self.mxfp4 = False
        self.weight = torch.zeros((max(1, rows), dim), dtype=torch.float8_e4m3fn)
        self.scale = torch.ones((max(1, rows), 1), dtype=torch.uint8)

    def _table_ptrs(self):
        return self.weight.data_ptr(), self.scale.data_ptr()


def make_wkv(ready: bool = True):
    class StandInWkv:
        def __init__(self):
            self.weight = torch.zeros((32 * TP, 32), dtype=torch.float8_e4m3fn)
            self.weight_scale_mx_e8m0 = torch.ones((TP, 1), dtype=torch.uint8)
            self.block_fp8_mxfp8_ready = ready
            self.mxfp8_aiter_preshuffled = True

        def __call__(self, flat_rows):
            return torch.zeros((flat_rows.shape[0], 32 * TP), dtype=torch.bfloat16), None

    return StandInWkv()


def make_engram(state, layer_hash_index: int, row_start: int, rows: int, *, tp_size: int = TP):
    class StandInEngram:
        def __init__(self):
            self.layer_hash_index = layer_hash_index
            self.embed = StandInEmbed(row_start, rows, tp_size=tp_size)
            self.wkv = make_wkv(ready=True)
            self.q_weight = torch.ones(16, dtype=torch.bfloat16)
            self.k_weight = torch.ones(16, dtype=torch.bfloat16)
            self.eps = 1e-6
            self.clamp_value = 1.0
            self.image_token_id = None

        def __call__(self, streams, hash_col, forward_batch, input_ids=None):
            state.fallback_engram_calls += 1
            return streams

    return StandInEngram()


def make_linear(out_features: int, in_features: int):
    return SimpleNamespace(
        weight=torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones(
            (max(1, out_features // 32), max(1, in_features // 32)), dtype=torch.float32
        ),
        mxfp8_aiter_preshuffled=True,
    )


def make_layer(engram):
    attn = SimpleNamespace(
        compress_ratio=0,
        fuse_wqa_wkv=True,
        wqkv_a=make_linear(2112, HIDDEN),
        q_norm=SimpleNamespace(weight=torch.ones(1536, dtype=torch.bfloat16)),
        kv_norm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16)),
        wq_b=make_linear(16 * 192, 1536),
        wo_a=make_linear(2 * 1024, 16 * 256),
        wo_b=make_linear(HIDDEN, 2 * 1024),
        freqs_cis=torch.ones((128, 32), dtype=torch.complex64),
        attn_sink=torch.zeros(64, dtype=torch.float32),
        indexer=None,
        compressor=None,
    )
    moe = SimpleNamespace(
        gate=SimpleNamespace(
            weight=torch.zeros((16, HIDDEN), dtype=torch.bfloat16),
            e_score_correction_bias=torch.zeros(16, dtype=torch.float32),
        ),
        experts=SimpleNamespace(
            w13_weight=torch.zeros((16, 256, 2560), dtype=torch.uint8),
            w13_weight_scale_inv=torch.zeros((16, 256 * 80), dtype=torch.uint8),
            w2_weight=torch.zeros((16, HIDDEN, 128), dtype=torch.uint8),
            w2_weight_scale_inv=torch.zeros((16, HIDDEN * 4), dtype=torch.uint8),
        ),
        forward_normal=lambda x, return_moe_output=True: None,
    )
    return SimpleNamespace(
        self_attn=attn,
        mlp=moe,
        hc_attn_fn="sigmoid",
        hc_attn_scale=1.0,
        hc_attn_base=0.0,
        input_layernorm=SimpleNamespace(weight=torch.ones(HIDDEN, dtype=torch.bfloat16)),
        hc_ffn_fn="sigmoid",
        hc_ffn_scale=1.0,
        hc_ffn_base=0.0,
        post_attention_layernorm=SimpleNamespace(weight=torch.ones(HIDDEN, dtype=torch.bfloat16)),
        hc_post=lambda x, residual, post, comb: residual,
        engram=engram,
    )


def hash_tables():
    primes = torch.tensor([[[n] * 8] * 3 for n in (10, 20)], dtype=torch.int64)
    offsets = torch.stack([torch.arange(COLS, dtype=torch.int64) * n for n in (10, 20)])
    return primes, offsets


class StandInHasher:
    def __init__(self):
        primes, offsets = hash_tables()
        self.history = torch.zeros((8, 4), dtype=torch.int64)
        self.token_map = torch.arange(64, dtype=torch.int32)
        self.multipliers = torch.ones((2, 3, 8), dtype=torch.int64)
        self.primes = primes
        self.offsets = offsets
        self.pad_id = 0
        self.image_token_id = None

    def __call__(self, input_ids, forward_batch):
        return torch.zeros((input_ids.shape[0], 2, COLS), dtype=torch.int64)


@pytest.fixture
def env(monkeypatch):
    state = SimpleNamespace(
        rank=1,
        capturing=False,
        calls=[],
        gate_calls=[],
        fallback_engram_calls=0,
        layer0_streams=None,
        embed_calls=0,
        verify_head_reason=FallbackReason.NOT_MEASURED,
    )

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: TP)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: state.rank)

    rt_mod = ModuleType("sglang.srt.runtime_context")
    rt_mod.get_parallel = lambda: SimpleNamespace(
        tp_size=TP, tp_rank=state.rank, tp_group=SimpleNamespace(ca_comm=None, unique_name="tp")
    )
    rt_mod.get_spec = lambda: SimpleNamespace(speculative_num_draft_tokens=ROWS)

    pool_mod = ModuleType("sglang.srt.mem_cache.deepseek_v4_memory_pool")
    pool_mod.resolve_compress_state_ring_size = lambda r: 16

    req_mod = ModuleType("sglang.srt.managers.req_types")
    req_mod.MM_PAD_SHIFT_VALUE = 0

    gfx95_mod = ModuleType("sglang.kernels.ops.gemm.mxfp8_aiter_gfx95")
    gfx95_mod.aiter_preshuffle_supported = lambda n, k: True

    engram_mod = ModuleType("sglang.srt.layers.engram")

    def fake_engram_gate(streams, kv, *args):
        state.gate_calls.append((streams, kv))
        return streams

    engram_mod.engram_gate = fake_engram_gate

    boundary_mod = ModuleType("sglang.srt.layers.layer_boundary")
    boundary_mod.get_attn_tp_context = lambda: SimpleNamespace(maybe_input_scattered=lambda fb: nullcontext())

    mhc_mod = ModuleType("sglang.kernels.ops.layernorm.mhc")
    mhc_mod.hc_broadcast = lambda x, hc: x.unsqueeze(1).expand(-1, hc, -1).contiguous()
    mhc_mod.mhc_combine = lambda x, pre, hc, dtype: x.view(-1, hc, HIDDEN)[:, 0].to(dtype)

    swa_raw = torch.zeros((2, SWA_PAGE_BYTES), dtype=torch.uint8)
    kv_pool = SimpleNamespace(
        get_swa_raw_buffer=lambda layer_id: swa_raw,
        get_swa_key_page_size=lambda: SWA_PAGE_RECORDS,
    )
    core = SimpleNamespace(
        swa_page_indices=torch.zeros((ROWS, 128), dtype=torch.int32),
        swa_topk_lengths=torch.ones((ROWS,), dtype=torch.int32),
        swa_out_cache_loc=torch.arange(ROWS, dtype=torch.int32),
    )
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(core_attn_metadata=core),
        get_swa_out_cache_loc=lambda fb: core.swa_out_cache_loc,
    )
    fwd_mod = ModuleType("sglang.srt.model_executor.forward_context")
    fwd_mod.get_token_to_kv_pool = lambda: kv_pool
    fwd_mod.get_attn_backend = lambda: backend

    experts_route_mod = ModuleType("aklr.plugins.sglang.layers.moe_topk.dsv4_moe_experts_route")
    experts_route_mod.stand_aside = nullcontext

    gather_mod = ModuleType("sglang.kernels.ops.embeddings.engram_gather")
    gather_mod.engram_gather = lambda *args, **kwargs: None

    fp4_mod = ModuleType("sglang.kernels.ops.quantization.fp4_fake_quant")
    fp4_mod.FP8_BLOCK_SIZE = 16

    par_mod = ModuleType("sglang.srt.distributed.parallel_state")
    par_mod.inplace_all_reduce = lambda *args, **kwargs: None
    par_mod.outplace_all_reduce = lambda tensor, *args, **kwargs: tensor

    for name, mod in (
        ("sglang.srt.runtime_context", rt_mod),
        ("sglang.srt.mem_cache.deepseek_v4_memory_pool", pool_mod),
        ("sglang.srt.managers.req_types", req_mod),
        ("sglang.kernels.ops.gemm.mxfp8_aiter_gfx95", gfx95_mod),
        ("sglang.srt.layers.engram", engram_mod),
        ("sglang.srt.layers.layer_boundary", boundary_mod),
        ("sglang.kernels.ops.layernorm.mhc", mhc_mod),
        ("sglang.srt.model_executor.forward_context", fwd_mod),
        ("aklr.plugins.sglang.layers.moe_topk.dsv4_moe_experts_route", experts_route_mod),
        ("sglang.kernels.ops.embeddings.engram_gather", gather_mod),
        ("sglang.kernels.ops.quantization.fp4_fake_quant", fp4_mod),
        ("sglang.srt.distributed.parallel_state", par_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    def verify_start_op(**call):
        state.calls.append(call)
        call["streams"].fill_(3.0)
        call["out"][0].fill_(5.0)
        call["out"][1].fill_(7.0)
        return (call["row_values"], *range(1, OUTPUTS), call["streams"], call["out"])

    def verify_head_op(**call):
        return state.verify_head_reason

    def fake_layer(**call):
        if state.layer0_streams is None:
            state.layer0_streams = call["residual"]
        call["residual_out"].copy_(call["residual"])
        call["out"].zero_()
        call["post_out"].zero_()
        call["comb_out"].zero_()
        call["pre_out"].zero_()
        call["pre_out"][:, 0] = 1.0
        return None

    fake_layer.fallback_reason = lambda **call: None
    fake_layer.serving = lambda **call: SimpleNamespace(content_hash="")

    def fake_post_combine(**call):
        call["residual_out"].copy_(call["residual"])
        call["combined"].copy_(call["residual"][:, 0])
        return None

    fake_post_combine.fallback_reason = lambda **call: None

    def fake_post_gate(**call):
        state.gate_calls.append((call["residual"], call["kv"]))
        call["out"].copy_(call["residual"])
        return None

    fake_post_gate.fallback_reason = lambda **call: None

    def engram_kv_op(**call):
        call["out"].fill_(9.0)
        return None

    ops = {
        "deepseek_v41_flash_verify_start": verify_start_op,
        "deepseek_v41_flash_verify_head": verify_head_op,
        "deepseek_v41_flash_engram_kv": engram_kv_op,
        "deepseek_v41_flash_layer": fake_layer,
        "deepseek_v41_flash_post_gate": fake_post_gate,
        "deepseek_v41_flash_post_combine": fake_post_combine,
    }
    state.orig_api = lambda name: ops[name]
    monkeypatch.setattr(spec, "api_of", state.orig_api)

    def build_model(rank: int = 1, spans=None, wkv_ready: bool = True, load_full_table: bool = True):
        state.rank = rank
        k = COLS // TP
        spans = spans or [(rank * k * n, k * n) for n in (10, 20)]
        e0 = make_engram(state, 0, *spans[0])
        e1 = make_engram(state, 1, *spans[1])
        if not wkv_ready:
            e0.wkv = make_wkv(ready=False)
        layers = [make_layer(e0), make_layer(e1)]

        def fallback_embed(ids):
            state.embed_calls += 1
            return torch.zeros((ids.shape[0], HIDDEN), dtype=torch.bfloat16)

        inner = SimpleNamespace(
            layers=layers,
            start_layer=0,
            end_layer=2,
            hc_mult=4,
            embed_tokens=fallback_embed,
            engram_hasher=None,
            dspark_layers_to_capture=None,
            norm=lambda x: x,
        )
        cfg = SimpleNamespace(num_hidden_layers=2, compress_ratios=[0, 0])
        lm = SimpleNamespace(
            model=inner,
            config=cfg,
            capture_aux_hidden_states=False,
            lm_head=None,
            prepare_language_model_inputs=lambda ids, fb, embeds: (ids, embeds),
            logits_processor=lambda ids, hidden, head, fb, aux, hidden_states_before_norm=None: hidden,
        )
        if load_full_table:
            spec.SPEC.load_tensor({}, lm, "embed.weight", torch.ones((16, HIDDEN), dtype=torch.bfloat16))
        copies = {
            ("shared expert fp8", idx, proj, kind): torch.ones((32, 32), dtype=torch.uint8)
            for idx in range(2)
            for proj in ("gate_proj", "up_proj", "down_proj")
            for kind in ("weight", "scale")
        }
        built = spec.SPEC.build(lm, cfg, SimpleNamespace(copies=copies, widths=()))
        inner.engram_hasher = StandInHasher()
        return built, lm

    state.build_model = build_model
    return state


@pytest.fixture
def step(env):
    """(built, batch, metadata, env) of a verify step that the op serves."""
    built, _ = env.build_model(rank=1)
    req = torch.zeros(1, dtype=torch.int64)
    batch = SimpleNamespace(
        input_ids=torch.arange(ROWS, dtype=torch.int64),
        positions=torch.arange(ROWS, dtype=torch.int64),
        req_pool_indices=req,
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        spec_info=SimpleNamespace(draft_token_num=ROWS),
    )
    metadata = {
        "req_pool_indices": req,
        "rows_per_request": ROWS,
        "page_table": torch.zeros(ROWS, 3, dtype=torch.int32),
    }
    return built, batch, metadata, env


def run_forward(built, batch, env, *, input_ids=None):
    env.gate_calls.clear()
    env.layer0_streams = None
    ids = batch.input_ids if input_ids is None else input_ids
    built.forward(SimpleNamespace(state={}), ids, batch.positions, batch)


def test_start_hands_out_the_metadata_and_holds_the_rest(step):
    built, batch, metadata, env = step
    values, *rest = spec.start_verify(batch, metadata)
    (call,) = env.calls
    assert call["row_values"].shape == (14, 8) and values.shape == (14, ROWS)
    assert values.data_ptr() == call["row_values"].data_ptr()
    assert rest == list(range(1, OUTPUTS))
    assert "req_slots" not in call and call["layout"] == "shuffled_16x16"

    run_forward(built, batch, env)
    assert env.layer0_streams.data_ptr() == call["streams"].data_ptr()
    assert [kv.data_ptr() for _, kv in env.gate_calls] == [call["out"][k].data_ptr() for k in (0, 1)]

    # the first forward consumed the started streams and Engram KV
    run_forward(built, batch, env)
    assert env.layer0_streams.data_ptr() != call["streams"].data_ptr()
    assert [kv.data_ptr() for _, kv in env.gate_calls] != [call["out"][k].data_ptr() for k in (0, 1)]


def test_other_ids_do_not_take_the_start(step):
    built, batch, metadata, env = step
    built.start_verify(batch, metadata)
    (call,) = env.calls
    run_forward(built, batch, env, input_ids=batch.input_ids.clone())
    assert env.layer0_streams.data_ptr() != call["streams"].data_ptr()
    assert [kv.data_ptr() for _, kv in env.gate_calls] != [call["out"][k].data_ptr() for k in (0, 1)]


def _other_slots(env, batch, metadata):
    metadata["req_pool_indices"] = metadata["req_pool_indices"].clone()
    return env.build_model(rank=1)[0]


def _other_rows(env, batch, metadata):
    metadata["rows_per_request"] = 5
    return env.build_model(rank=1)[0]


def _no_inputs(env, batch, metadata):
    return env.build_model(rank=1, load_full_table=False)[0]


def _no_slices(env, batch, metadata):
    return env.build_model(rank=1, wkv_ready=False)[0]


def _even_shards(env, batch, metadata):
    return env.build_model(rank=1, spans=[(55, 60), (120, 120)])[0]


@pytest.mark.parametrize("change", [_other_slots, _other_rows, _no_inputs, _no_slices, _even_shards])
def test_what_the_op_does_not_take_is_not_started(step, change):
    _, batch, metadata, env = step
    built = change(env, batch, metadata)
    assert built.start_verify(batch, metadata) is None
    assert not env.calls
    run_forward(built, batch, env)
    assert not torch.all(env.layer0_streams == 3.0)


def test_a_fallback_holds_nothing(step, monkeypatch):
    built, batch, metadata, env = step
    monkeypatch.setattr(
        spec,
        "api_of",
        lambda name: (
            (lambda **call: FallbackReason.NOT_MEASURED)
            if name == "deepseek_v41_flash_verify_start"
            else env.orig_api(name)
        ),
    )
    assert built.start_verify(batch, metadata) is None
    run_forward(built, batch, env)
    assert not torch.all(env.layer0_streams == 3.0)


def test_a_second_init_drops_a_start_that_no_forward_took(step):
    built, batch, metadata, env = step
    built.start_verify(batch, metadata)
    (call,) = env.calls
    IN_GRAPH(lambda backend, fb: None, object(), batch)
    run_forward(built, batch, env)
    assert env.layer0_streams.data_ptr() != call["streams"].data_ptr()
    assert [kv.data_ptr() for _, kv in env.gate_calls] != [call["out"][k].data_ptr() for k in (0, 1)]


@pytest.mark.parametrize("rank", range(TP))
def test_columns_by_rank(env, rank):
    req = torch.zeros(1, dtype=torch.int64)
    batch = SimpleNamespace(
        input_ids=torch.arange(ROWS, dtype=torch.int64),
        positions=torch.arange(ROWS, dtype=torch.int64),
        req_pool_indices=req,
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        spec_info=SimpleNamespace(draft_token_num=ROWS),
    )
    metadata = {
        "req_pool_indices": req,
        "rows_per_request": ROWS,
        "page_table": torch.zeros(ROWS, 3, dtype=torch.int32),
    }
    built_ok, _ = env.build_model(rank=rank)
    assert built_ok.start_verify(batch, metadata) is not None

    k = COLS // TP
    built_bad, _ = env.build_model(rank=rank, spans=[(rank * k * 10, k * 10 - 1), (rank * k * 20, k * 20)])
    assert built_bad.start_verify(batch, metadata) is None


def test_columns_are_not_looked_at_inside_a_capture(step):
    built, batch, metadata, env = step
    env.capturing = True
    assert built.start_verify(batch, metadata) is None
    env.capturing = False
    assert built.start_verify(batch, metadata) is not None
