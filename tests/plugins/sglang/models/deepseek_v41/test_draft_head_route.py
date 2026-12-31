# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DSpark draft graph's head as one launch (``deepseek_v41_draft_head`` in ``models.deepseek_v41`` and
``monokernels.deepseek_v41_flash.draft._Draft.forward``), on stand-ins of SGLang's backend, memory pool and forward:
taken for one request of 5 rows with 16-byte aligned row slices and zero embedding/alignment copies, and left on the
stock launches for more requests, an unserved op, forked prep or another embedding."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v41 import api
from aklr.plugins.sglang.monokernels.deepseek_v41_flash import draft, spec

ROUTES = {declared.target: declared.route for declared in hook.routes()}
HIP = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
POOL = "sglang.srt.mem_cache.deepseek_v4_memory_pool"
GATE = "sglang.srt.layers.attention.dsv4.unified_kv_gate"
ENV = "sglang.srt.environ"
LOGITS = "sglang.srt.layers.logits_processor"
RT_CTX = "sglang.srt.runtime_context"
FWD_CTX = "sglang.srt.model_executor.forward_context"

IN_GRAPH = ROUTES[f"{HIP}.DeepseekV4HipRadixBackend.init_forward_metadata_in_graph"]
DRAFT_BLOCK = ROUTES[f"{HIP}.DeepseekV4HipRadixBackend.init_forward_metadata_dspark_draft_block"]
TRANSLATE = ROUTES[f"{POOL}.DeepSeekV4TokenToKVPool.translate_loc_from_full_to_swa"]

BLOCK, HC, HIDDEN, VOCAB, PAGES = 5, 4, 5120, 64, 2
SWA_PAGE_RECORDS = 256
SWA_PAGE_BYTES = -(-SWA_PAGE_RECORDS * 584 // 576) * 576


def _linear(out_features: int, in_features: int):
    return SimpleNamespace(
        weight=torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones(
            (max(1, out_features // 32), max(1, in_features // 32)), dtype=torch.float32
        ),
        mxfp8_aiter_preshuffled=True,
    )


def _draft_stage():
    attn = SimpleNamespace(
        compress_ratio=0,
        fuse_wqa_wkv=False,
        wq_a=_linear(1536, HIDDEN),
        wkv=_linear(576, HIDDEN),
        q_norm=SimpleNamespace(weight=torch.ones(1536, dtype=torch.bfloat16)),
        kv_norm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16)),
        wq_b=_linear(16 * 192, 1536),
        wo_a=_linear(2 * 1024, 16 * 256),
        wo_b=_linear(HIDDEN, 2 * 1024),
        freqs_cis=torch.ones((128, 32), dtype=torch.complex64),
        attn_sink=torch.zeros(64, dtype=torch.float32),
        indexer=None,
        compressor=None,
    )
    moe = SimpleNamespace(
        gate=SimpleNamespace(
            weight=torch.zeros((128, HIDDEN), dtype=torch.bfloat16),
            e_score_correction_bias=torch.zeros(128, dtype=torch.float32),
        ),
        experts=SimpleNamespace(
            w13_weight=torch.zeros((128, 256, 2560), dtype=torch.uint8),
            w13_weight_scale_inv=torch.zeros((128, 256 * 80), dtype=torch.uint8),
            w2_weight=torch.zeros((128, HIDDEN, 128), dtype=torch.uint8),
            w2_weight_scale_inv=torch.zeros((128, HIDDEN * 4), dtype=torch.uint8),
        ),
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
        norm=SimpleNamespace(weight=torch.ones(HIDDEN, dtype=torch.bfloat16)),
    )


class DeepSeekV4TokenToKVPool:
    def __init__(self, device="cpu"):
        self.request_window = None
        self.swa_req_ring_size = None
        self.swa_valid_from = None
        self.full_to_swa_index_mapping = torch.arange(512, dtype=torch.int64, device=device)
        self.swa_raw = torch.zeros((2, SWA_PAGE_BYTES), dtype=torch.uint8, device=device)

    def translate_loc_from_full_to_swa(self, kv_indices):
        return self.full_to_swa_index_mapping[kv_indices.long()]

    def get_swa_raw_buffer(self, _layer_id):
        return self.swa_raw

    def get_swa_key_page_size(self):
        return SWA_PAGE_RECORDS


class DSV4AttnMetadata(SimpleNamespace):
    pass


class DSV4Metadata:
    def __init__(self, core_attn_metadata, *_, **__):
        self.core_attn_metadata = core_attn_metadata


@pytest.fixture
def draft_head_env(monkeypatch):
    """Stand-ins of SGLang's HIP backend, memory pool, logits processor and draft forward."""
    state = SimpleNamespace(
        launched=[],
        head_served=None,
        fork_prep=False,
        capturing=True,
    )

    hip_mod = ModuleType(HIP)
    vars(hip_mod).update(
        SWA_WINDOW=128,
        PAGE_INDEX_ALIGNED_SIZE=64,
        DSV4AttnMetadata=DSV4AttnMetadata,
        DSV4Metadata=DSV4Metadata,
        _create_flashmla_metadata=lambda: "flashmla",
    )

    pool_mod = ModuleType(POOL)
    pool_mod.DeepSeekV4TokenToKVPool = DeepSeekV4TokenToKVPool

    gate_mod = ModuleType(GATE)
    gate_mod.is_unified_kv_triton = lambda: False

    env_mod = ModuleType(ENV)
    env_mod.envs = SimpleNamespace(
        SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK=SimpleNamespace(get=lambda: state.fork_prep)
    )

    logits_mod = ModuleType(LOGITS)
    logits_mod.LogitsProcessorOutput = lambda **kw: SimpleNamespace(**kw)

    rt_mod = ModuleType(RT_CTX)
    rt_mod.get_parallel = lambda: SimpleNamespace(tp_size=4, tp_rank=0)

    pool = DeepSeekV4TokenToKVPool()
    fwd_mod = ModuleType(FWD_CTX)
    fwd_mod.get_token_to_kv_pool = lambda: pool
    fwd_mod.get_attn_backend = lambda: state.backend

    for name, mod in (
        (HIP, hip_mod),
        (POOL, pool_mod),
        (GATE, gate_mod),
        (ENV, env_mod),
        (LOGITS, logits_mod),
        (RT_CTX, rt_mod),
        (FWD_CTX, fwd_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(api.Built, "flash", True)
    monkeypatch.setattr(api, "DRAFT_HEAD_LOGGED", set())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

    def fake_draft_head(
        seq_lens,
        req_pool_indices,
        out_cache_loc,
        req_to_token,
        full_to_swa,
        input_ids,
        embedding,
        row_values,
        page_table,
        rows_per_request=BLOCK,
        swa_page_indices=None,
        streams=None,
    ):
        if state.head_served is not None:
            return state.head_served
        state.launched.append("draft_head")
        state.last_row_values = row_values
        rows = out_cache_loc.shape[0]
        row_values.zero_()
        for r in range(4):
            row_values[r, :rows] = torch.arange(10 * (r + 1), 10 * (r + 1) + rows, dtype=torch.int32)
        if swa_page_indices is None:
            swa_page_indices = torch.empty((rows, 192), dtype=torch.int32, device=out_cache_loc.device)
        swa_page_indices.fill_(7)
        page_table.fill_(3)
        looked = embedding[input_ids.long()].unsqueeze(1).expand(rows, HC, HIDDEN).contiguous()
        if streams is None:
            streams = looked
        else:
            streams.copy_(looked)
        return row_values, swa_page_indices, page_table, streams

    def fake_draft_block_metadata(
        seq_lens,
        req_pool_indices,
        out_cache_loc,
        req_to_token,
        full_to_swa,
        page_table,
        rows_per_request=BLOCK,
    ):
        state.launched.append("draft_block_metadata")
        rows = out_cache_loc.shape[0]
        values = torch.empty((4, rows), dtype=torch.int32, device=out_cache_loc.device)
        for r in range(4):
            values[r] = torch.arange(10 * (r + 1), 10 * (r + 1) + rows, dtype=torch.int32)
        state.last_block_values = values
        swa = torch.full((rows, 192), 7, dtype=torch.int32, device=out_cache_loc.device)
        page_table.fill_(3)
        return values, swa, page_table

    real_index_select = torch.index_select

    def tracked_index_select(inp, dim, index):
        state.launched.append("index_select")
        return real_index_select(inp, dim, index)

    monkeypatch.setattr(api, "deepseek_v41_draft_head", fake_draft_head)
    monkeypatch.setattr(api, "deepseek_v41_draft_block_metadata", fake_draft_block_metadata)
    monkeypatch.setattr(torch, "index_select", tracked_index_select)

    table = torch.arange(VOCAB * HIDDEN, dtype=torch.float32).reshape(VOCAB, HIDDEN).to(torch.bfloat16)

    class EmbedStub:
        def __call__(self, ids):
            state.launched.append("embed_module")
            return table[ids.long()]

    def set_full_table(lm_obj, tbl):
        spec.SPEC.load_tensor({}, SimpleNamespace(model=lm_obj, config=None), "embed.weight", tbl)

    embed_tokens = EmbedStub()
    lm = SimpleNamespace(embed_tokens=embed_tokens, hc_mult=HC, stages=[_draft_stage()])
    set_full_table(lm, table)

    backend = SimpleNamespace(
        page_size=256,
        token_to_kv_pool=pool,
        req_to_token=torch.zeros((8, PAGES * 256), dtype=torch.int32),
        target_verify_num_draft_tokens=BLOCK,
        MAX_SEQ_LEN_FOR_CAPTURE=PAGES * 256 - BLOCK,
        cuda_int32_kwargs={"dtype": torch.int32},
        index_topk=512,
        low_ratios=(),
        forward_metadata=None,
        model_runner=SimpleNamespace(model=lm, decode_cuda_graph_runner=None),
        _uses_dspark_draft_window=lambda: True,
        get_swa_out_cache_loc=lambda fb: state.backend.forward_metadata.core_attn_metadata.swa_out_cache_loc,
    )
    state.backend = backend
    state.lm = lm
    state.table = table
    state.embed_cls = EmbedStub
    state.set_full_table = set_full_table

    copies = {
        ("shared expert fp8", 0, proj, kind): torch.ones((32, 32), dtype=torch.uint8)
        for proj in ("gate_proj", "up_proj", "down_proj")
        for kind in ("weight", "scale")
    }
    state.runner = draft.SPEC.build(lm, None, SimpleNamespace(copies=copies, widths=()))
    state.runner.tail = None

    def fake_layer(**call):
        state.stage_streams = call["residual"].clone()
        state.stage_k1 = (call["positions"], call["slots"], call["window_slots"], call["window_lens"])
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

    ops = {
        "deepseek_v41_flash_layer": fake_layer,
        "deepseek_v41_flash_post_combine": fake_post_combine,
    }
    monkeypatch.setattr(spec, "api_of", lambda name: ops[name])
    return state


def run_graph_step(
    state,
    n_requests: int = 1,
    *,
    input_embeds=None,
    in_graph: bool = True,
    run_forward: bool = True,
):
    rows = n_requests * BLOCK
    seq_lens = torch.full((n_requests,), 64, dtype=torch.int64)
    req_pool_indices = torch.arange(n_requests, dtype=torch.int64)
    out_cache_loc = torch.arange(rows, dtype=torch.int32)
    input_ids = torch.arange(1, 1 + rows, dtype=torch.int64)
    positions = torch.arange(64, 64 + rows, dtype=torch.int64)
    forward_batch = SimpleNamespace(
        batch_size=n_requests,
        input_ids=input_ids,
        positions=positions,
        out_cache_loc=out_cache_loc,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        input_embeds=input_embeds,
        attn_backend=state.backend,
    )

    def orig_in_graph(self, fb):
        self.forward_metadata = DRAFT_BLOCK(
            self,
            self.MAX_SEQ_LEN_FOR_CAPTURE,
            fb.req_pool_indices,
            fb.seq_lens,
            fb.out_cache_loc.clone(),  # SGLang's raw draft metadata holds a padded copy
            BLOCK,
        )
        swa_loc = TRANSLATE(self.token_to_kv_pool, fb.out_cache_loc)
        if isinstance(swa_loc, FallbackReason):
            assert not in_graph
            swa_loc = self.token_to_kv_pool.translate_loc_from_full_to_swa(fb.out_cache_loc)
        self.forward_metadata.core_attn_metadata.swa_out_cache_loc = swa_loc.to(torch.int32)

    if in_graph:
        IN_GRAPH(orig_in_graph, state.backend, forward_batch)
    else:
        orig_in_graph(state.backend, forward_batch)
    if not run_forward:
        return forward_batch, None
    plan = SimpleNamespace(state={})
    out = state.runner.forward(plan, input_ids, positions, forward_batch, input_embeds=input_embeds)
    return forward_batch, out


def test_one_launch_starts_the_five_row_draft_graph(draft_head_env, caplog):
    caplog.set_level("INFO")
    fb, _ = run_graph_step(draft_head_env, n_requests=1)
    assert draft_head_env.launched == ["draft_head"]
    core = draft_head_env.backend.forward_metadata.core_attn_metadata
    head_storage = draft_head_env.last_row_values.untyped_storage().data_ptr()
    for field in ("seq_lens_casual", "positions_casual", "swa_topk_lengths", "swa_out_cache_loc"):
        tensor = getattr(core, field)
        assert tensor.shape == (BLOCK,) and tensor.dtype == torch.int32 and tensor.is_contiguous()
        assert tensor.data_ptr() % 16 == 0
        assert tensor.untyped_storage().data_ptr() == head_storage
    slots, _, window_lens = draft_head_env.stage_k1[1:]
    assert slots.untyped_storage().data_ptr() == head_storage
    assert window_lens.untyped_storage().data_ptr() == head_storage
    expected_streams = draft_head_env.table[fb.input_ids].unsqueeze(1).expand(BLOCK, HC, HIDDEN)
    assert torch.equal(draft_head_env.stage_streams, expected_streams)
    assert "aklr: DSpark draft graph of 5 rows: its head in one launch" in caplog.text

    caplog.clear()
    run_graph_step(draft_head_env, n_requests=1)
    assert draft_head_env.launched == ["draft_head", "draft_head"]
    assert "aklr: DSpark draft graph of 5 rows: its head in one launch" not in caplog.text


def test_eager_warmup_runs_the_launch_before_capture_logs_once(draft_head_env, caplog):
    caplog.set_level("INFO")
    draft_head_env.capturing = False
    run_graph_step(draft_head_env, n_requests=1)
    assert draft_head_env.launched == ["draft_head"]
    assert "aklr: DSpark draft graph of 5 rows: its head in one launch" not in caplog.text

    draft_head_env.capturing = True
    run_graph_step(draft_head_env, n_requests=1)
    assert draft_head_env.launched == ["draft_head", "draft_head"]
    assert "aklr: DSpark draft graph of 5 rows: its head in one launch" in caplog.text


def test_two_requests_stay_on_the_stock_launches(draft_head_env, caplog):
    caplog.set_level("INFO")
    run_graph_step(draft_head_env, n_requests=2)
    assert "draft_head" not in draft_head_env.launched
    assert draft_head_env.launched[0] == "draft_block_metadata"
    assert "aklr: DSpark draft graph of 5 rows: its head in one launch" not in caplog.text


@pytest.mark.parametrize("reason", [FallbackReason.NO_SCHEMA, FallbackReason.NOT_WARMED])
def test_an_unserved_op_stays_on_the_stock_launches(draft_head_env, reason, caplog):
    caplog.set_level("INFO")
    draft_head_env.head_served = reason
    fb, _ = run_graph_step(draft_head_env, n_requests=1)
    assert draft_head_env.launched == ["draft_block_metadata", "index_select"]
    _, _, window_lens = draft_head_env.stage_k1[1:]
    assert window_lens.data_ptr() % 16 == 0
    expected_streams = draft_head_env.table[fb.input_ids].unsqueeze(1).expand(BLOCK, HC, HIDDEN)
    assert torch.equal(draft_head_env.stage_streams, expected_streams)
    assert "aklr: DSpark draft graph of 5 rows: its head in one launch" not in caplog.text


@pytest.mark.parametrize("kind", ["no_full_table", "fp16_table", "strided_table", "input_embeds"])
def test_another_embedding_stays_on_the_stock_launches(draft_head_env, kind, caplog):
    caplog.set_level("INFO")
    embeds = None
    if kind == "no_full_table":
        draft_head_env.lm.embed_tokens = draft_head_env.embed_cls()
    elif kind == "fp16_table":
        draft_head_env.set_full_table(draft_head_env.lm, draft_head_env.table.to(torch.float16))
    elif kind == "strided_table":
        padded = torch.zeros((VOCAB, HIDDEN + 16), dtype=torch.bfloat16)
        padded[:, :HIDDEN] = draft_head_env.table
        strided = padded[:, :HIDDEN]
        # SPEC.load_tensor calls .to(..., copy=True); keep the strided view to test the guard
        draft_head_env.set_full_table(draft_head_env.lm, SimpleNamespace(to=lambda *args, **kwargs: strided))
    elif kind == "input_embeds":
        embeds = torch.zeros((BLOCK, HC, HIDDEN), dtype=torch.bfloat16)

    fb, _ = run_graph_step(draft_head_env, n_requests=1, input_embeds=embeds)
    assert "draft_head" not in draft_head_env.launched
    assert draft_head_env.launched[0] == "draft_block_metadata"
    if embeds is None:
        expected_streams = draft_head_env.lm.embed_tokens(fb.input_ids).unsqueeze(1).expand(BLOCK, HC, HIDDEN)
        assert torch.equal(draft_head_env.stage_streams.to(expected_streams.dtype), expected_streams)
    assert "aklr: DSpark draft graph of 5 rows: its head in one launch" not in caplog.text


def test_forked_prep_or_out_of_graph_stays_on_the_stock_launches(draft_head_env):
    draft_head_env.fork_prep = True
    run_graph_step(draft_head_env, n_requests=1)
    assert draft_head_env.launched == ["draft_block_metadata", "index_select"]

    draft_head_env.fork_prep = False
    draft_head_env.launched.clear()
    run_graph_step(draft_head_env, n_requests=1, in_graph=False)
    assert draft_head_env.launched == ["draft_block_metadata", "index_select"]


def test_a_second_init_drops_streams_that_no_forward_took(draft_head_env):
    fb_other, _ = run_graph_step(draft_head_env, n_requests=1, run_forward=False)
    other_ids = torch.arange(10, 10 + BLOCK, dtype=torch.int64)
    assert api.take_draft_head(draft_head_env.lm, other_ids, fb_other) is None

    fb_taken, _ = run_graph_step(draft_head_env, n_requests=1, run_forward=False)
    assert api.take_draft_head(draft_head_env.lm, fb_taken.input_ids, fb_taken) is not None
    assert api.take_draft_head(draft_head_env.lm, fb_taken.input_ids, fb_taken) is None

    fb, _ = run_graph_step(draft_head_env, n_requests=1, run_forward=False)
    IN_GRAPH(lambda self, batch: None, draft_head_env.backend, fb)
    assert api.take_draft_head(draft_head_env.lm, fb.input_ids, fb) is None
