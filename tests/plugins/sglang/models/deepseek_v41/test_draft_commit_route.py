# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A DSpark verify's KV commit into the draft's SWA caches as one launch (``deepseek_v41_draft_commit`` on
``TargetHiddenKvInjector._inject_mla`` in ``models.deepseek_v41``), on stand-ins of SGLang's injector, draft
stages and V4 memory pool: taken for DeepSeek-V4.1-Flash's 6-row verify step with preshuffled MXFP8 projections
and 16-byte aligned indices, downgraded to SGLang's projections + ``deepseek_v41_draft_inject`` (or SGLang's
own slots and stores) when a projection or row count cannot take ``draft_commit``, and returned out-of-contract
to SGLang when the step, stages or pool buffers differ."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v41 import api

ROUTES = {declared.target: declared.route for declared in hook.routes()}
INJECTOR = "sglang.srt.speculative.dspark_components.dspark_kv_inject"
GATE = "sglang.srt.layers.attention.dsv4.unified_kv_gate"
DRAFT_MOD = "sglang.kernels.ops.speculative.dspark.dspark_draft_model"
RUNTIME = "sglang.srt.runtime_context"

INJECT_MLA = ROUTES[f"{INJECTOR}.TargetHiddenKvInjector._inject_mla"]

STAGES = 3
ROWS = 6
TP = 4
HIDDEN = 64
KV_DIM = 512
RECORD = 584
SWA_PAGES = 2
SWA_PAGE_SIZE = 64
PAGE_BYTES = -(-SWA_PAGE_SIZE * RECORD // 576) * 576
POSITIONS = 64
FULL_SLOTS = 32


def _mxfp8_linear(out_rows: int, in_cols: int):
    weight = torch.zeros((out_rows, in_cols), dtype=torch.float8_e4m3fn)
    scale = torch.full((out_rows // 32, in_cols // 32), 127, dtype=torch.uint8)
    return SimpleNamespace(
        weight=weight,
        weight_scale_mx_e8m0=scale,
        block_fp8_mxfp8_ready=True,
        mxfp8_aiter_preshuffled=True,
        bias=None,
    )


def _aligned_tensor(values, dtype: torch.dtype):
    base = torch.empty(len(values) + 8, dtype=dtype)
    for offset in range(8):
        view = base[offset : offset + len(values)]
        if view.data_ptr() % 16 == 0:
            view.copy_(torch.tensor(values, dtype=dtype))
            return view
    raise AssertionError("no 16-byte aligned slice")


def _unaligned_tensor(values, dtype: torch.dtype):
    base = torch.empty(len(values) + 8, dtype=dtype)
    for offset in range(8):
        view = base[offset : offset + len(values)]
        if view.data_ptr() % 16 != 0:
            view.copy_(torch.tensor(values, dtype=dtype))
            return view
    raise AssertionError("no unaligned slice")


@pytest.fixture
def commit_env(monkeypatch):
    """Stand-ins of SGLang's draft stages, preshuffled MXFP8 projections, V4 SWA pool and injector."""
    state = SimpleNamespace(
        launched=[],
        commit_calls=[],
        inject_calls=[],
        commit_served=None,
        inject_served=None,
        capturing=False,
        unified_kv=False,
        dist_init=True,
        world_size=TP,
        tp_size=TP,
        store_args=None,
    )

    gate_mod = ModuleType(GATE)
    gate_mod.is_unified_kv_triton = lambda: state.unified_kv

    runtime_mod = ModuleType(RUNTIME)
    runtime_mod.get_parallel = lambda: SimpleNamespace(tp_group=SimpleNamespace(world_size=state.tp_size))

    class CommitKvProj:
        @staticmethod
        def execute(*, main_x, wkv_linears, allow_strided_output):
            state.launched.append("commit_kv_proj")
            assert allow_strided_output is True
            rows = main_x.shape[0]
            full = torch.ones((rows, len(wkv_linears) * KV_DIM), dtype=torch.bfloat16)
            return [full[:, s * KV_DIM : (s + 1) * KV_DIM] for s in range(len(wkv_linears))]

    def stacked_wkv_weight(*, wkv_linears):
        weight = torch.cat([lin.weight for lin in wkv_linears], dim=0).contiguous()
        scale = torch.cat([lin.weight_scale_mx_e8m0 for lin in wkv_linears], dim=0).contiguous()
        return SimpleNamespace(weight=weight, mxfp8_scale=scale)

    draft_mod = ModuleType(DRAFT_MOD)
    draft_mod.__dict__.update(
        CommitKvProj=CommitKvProj,
        _stacked_wkv_weight=stacked_wkv_weight,
    )

    for name, mod in ((GATE, gate_mod), (RUNTIME, runtime_mod), (DRAFT_MOD, draft_mod)):
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(api.Built, "flash", True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: state.dist_init)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: state.world_size)

    def fake_draft_commit(**call):
        state.launched.append("draft_commit")
        state.commit_calls.append(call)
        if state.commit_served is not None:
            return state.commit_served
        return torch.zeros((call["hidden"].shape[0],), dtype=torch.int32)

    def fake_draft_inject(**call):
        state.launched.append("draft_inject")
        state.inject_calls.append(call)
        if state.inject_served is not None:
            return state.inject_served
        return torch.zeros((call["positions"].shape[0],), dtype=torch.int32)

    monkeypatch.setattr(api, "deepseek_v41_draft_commit", fake_draft_commit)
    monkeypatch.setattr(api, "deepseek_v41_draft_inject", fake_draft_inject)

    freqs_cis = torch.complex(
        torch.ones((POSITIONS, 32), dtype=torch.float32),
        torch.zeros((POSITIONS, 32), dtype=torch.float32),
    )
    stages = []
    for s in range(STAGES):
        attn = SimpleNamespace(
            layer_id=s,
            eps=1e-6,
            kv_norm=SimpleNamespace(weight=torch.ones((KV_DIM,), dtype=torch.bfloat16)),
            freqs_cis=freqs_cis.clone(),
            wkv=_mxfp8_linear(KV_DIM, HIDDEN),
        )
        stage = SimpleNamespace(self_attn=attn)
        if s == 0:
            stage.main_proj = _mxfp8_linear(HIDDEN, STAGES * HIDDEN)
            stage.main_norm = SimpleNamespace(
                weight=torch.ones((HIDDEN,), dtype=torch.bfloat16),
                variance_epsilon=1e-20,
            )
        stages.append(stage)

    def project_target_hidden(hidden):
        state.launched.append("project_target_hidden")
        return torch.ones((hidden.shape[0], HIDDEN), dtype=torch.bfloat16)

    def store_commit_kv(*, kvs, swa_loc, positions, pool):
        state.launched.append("store_commit_kv")
        state.store_args = (kvs, swa_loc, positions, pool)

    model = SimpleNamespace(
        stages=stages,
        project_target_hidden=project_target_hidden,
        store_commit_kv=store_commit_kv,
    )

    raw_buffers = {s: torch.zeros((SWA_PAGES, PAGE_BYTES), dtype=torch.uint8) for s in range(STAGES)}
    pool = SimpleNamespace(
        swa_req_ring_size=None,
        uniform_fp8=False,
        kv_layout=SimpleNamespace(value="v4"),
        swa_page_size=SWA_PAGE_SIZE,
        full_to_swa_index_mapping=torch.arange(FULL_SLOTS, dtype=torch.int64),
        get_swa_raw_buffer=lambda layer_id: raw_buffers[layer_id],
    )

    def committed_swa_loc(**kw):
        state.launched.append("committed_swa_loc")
        return torch.arange(kw["cache_loc"].shape[0], dtype=torch.int32)

    injector = SimpleNamespace(draft_model=model, committed_swa_loc=committed_swa_loc)

    state.injector = injector
    state.model = model
    state.pool = pool
    state.raw_buffers = raw_buffers
    return state


def call_inject(
    state,
    *,
    n_requests: int = 1,
    rows_per_request: int = ROWS,
    positions=None,
    cache_loc=None,
    cache_loc_2d="auto",
    commit_lens="auto",
    swa_loc=None,
):
    rows = n_requests * rows_per_request
    hidden = torch.zeros((rows, STAGES * HIDDEN), dtype=torch.bfloat16)
    if positions is None:
        positions = _aligned_tensor(range(10, 10 + rows), torch.int64)
    if cache_loc is None:
        cache_loc = _aligned_tensor(range(1, 1 + rows), torch.int64)
    if cache_loc_2d == "auto":
        cache_loc_2d = cache_loc.reshape(n_requests, rows_per_request)
    if commit_lens == "auto":
        commit_lens = _aligned_tensor([3] * n_requests, torch.int32)
    return INJECT_MLA(
        state.injector,
        pool=state.pool,
        target_hidden=hidden,
        cache_loc=cache_loc,
        positions=positions,
        cache_loc_2d=cache_loc_2d,
        commit_lens=commit_lens,
        state_slot=torch.zeros((n_requests,), dtype=torch.int32),
        final_pos=torch.full((n_requests,), 12, dtype=torch.int32),
        swa_loc=swa_loc,
    )


def test_benchmark_verify_commit_runs_as_one_launch_eager_and_in_capture(commit_env):
    assert call_inject(commit_env) is None
    assert commit_env.launched == ["draft_commit"]
    (call,) = commit_env.commit_calls
    assert call["tp_size"] == TP
    assert call["layout"] == "shuffled_16x16"
    assert call["rows_per_request"] == ROWS
    assert call["eps"] == pytest.approx(1e-6)
    assert call["main_eps"] == pytest.approx(1e-20)
    assert call["freqs"].shape == (POSITIONS, 64) and call["freqs"].dtype == torch.float32
    assert call["wkv"].shape == (STAGES * KV_DIM, HIDDEN)
    for s in range(STAGES):
        cache = call[f"swa_cache_{s}"]
        assert cache.shape == (SWA_PAGES, SWA_PAGE_SIZE, 1, RECORD)
        assert cache.stride() == (PAGE_BYTES, RECORD, RECORD, 1)
        assert cache.data_ptr() == commit_env.raw_buffers[s].data_ptr()

    commit_env.capturing = True
    assert call_inject(commit_env) is None
    assert commit_env.launched == ["draft_commit", "draft_commit"]


def test_unaligned_index_tensors_are_copied_to_aligned_buffers_before_draft_commit(commit_env):
    unaligned_pos = _unaligned_tensor(range(10, 10 + ROWS), torch.int64)
    aligned_loc = _aligned_tensor(range(1, 1 + ROWS), torch.int64)
    unaligned_commit = _unaligned_tensor([3], torch.int32)
    assert (
        call_inject(
            commit_env,
            positions=unaligned_pos,
            cache_loc=aligned_loc,
            commit_lens=unaligned_commit,
        )
        is None
    )
    assert commit_env.launched == ["draft_commit"]
    (call,) = commit_env.commit_calls
    assert call["positions"].data_ptr() != unaligned_pos.data_ptr()
    assert call["positions"].data_ptr() % 16 == 0 and torch.equal(call["positions"], unaligned_pos)
    assert call["commit_lens"].data_ptr() != unaligned_commit.data_ptr()
    assert call["commit_lens"].data_ptr() % 16 == 0 and torch.equal(call["commit_lens"], unaligned_commit)
    assert call["cache_loc"].data_ptr() == aligned_loc.data_ptr()


# --- the same commit for a launch that makes the commit lengths itself ------------------------------------------


def commit_call(state, **changed):
    state.injector.draft_model_runner = SimpleNamespace(token_to_kv_pool=state.pool)
    indices = {
        "cache_loc": _aligned_tensor(range(1, 1 + ROWS), torch.int64),
        "positions": _aligned_tensor(range(10, 10 + ROWS), torch.int64),
    }
    hidden = torch.zeros((ROWS, STAGES * HIDDEN), dtype=torch.bfloat16)
    return api.draft_commit_call(
        state.injector, **{"hidden": hidden, "rows_per_request": ROWS, **indices, **changed}
    )


@pytest.fixture
def v4_pool(commit_env):
    commit_env.pool.set_swa_key_buffer_radix_fused_norm_rope = None
    return commit_env


def test_the_joined_launch_gets_the_arguments_of_the_commit_s_own_but_its_lengths(v4_pool):
    joined = commit_call(v4_pool)
    assert call_inject(v4_pool) is None
    (own,) = v4_pool.commit_calls
    assert joined.keys() == own.keys() - {"commit_lens"}
    for name in ("main_proj", "main_proj_scale", "main_norm_weight", "full_to_swa", "kv_norm_weight_2"):
        assert joined[name].data_ptr() == own[name].data_ptr()
    assert joined["wkv"].shape == own["wkv"].shape
    for name in ("wkv_scale", "freqs", "positions", "cache_loc", "swa_cache_0", "swa_cache_2"):
        assert torch.equal(joined[name], own[name])
    for name in ("rows_per_request", "tp_size", "layout", "main_eps", "eps"):
        assert joined[name] == own[name]


@pytest.mark.parametrize(
    "refusal",
    ["not_flash", "swa_ring", "not_mla", "int32_slots", "padded_rows", "stages", "projections", "unwarmed"],
)
def test_no_arguments_where_the_commit_would_be_another(v4_pool, monkeypatch, refusal):
    changed = {}
    if refusal == "not_flash":
        monkeypatch.setattr(api.Built, "flash", False)
    elif refusal == "swa_ring":
        v4_pool.pool.swa_req_ring_size = 128
    elif refusal == "not_mla":
        del v4_pool.pool.set_swa_key_buffer_radix_fused_norm_rope
    elif refusal == "int32_slots":
        changed["cache_loc"] = _aligned_tensor(range(ROWS), torch.int32)
    elif refusal == "padded_rows":
        changed["positions"] = _aligned_tensor(range(ROWS - 1), torch.int64)
    elif refusal == "stages":
        v4_pool.model.stages.pop()
    elif refusal == "projections":
        v4_pool.model.stages[0].main_proj.mxfp8_aiter_preshuffled = False
    elif refusal == "unwarmed":
        v4_pool.capturing = True
    assert commit_call(v4_pool, **changed) is None


@pytest.mark.parametrize(
    "refusal",
    [
        "not_flash",
        "swa_loc_given",
        "swa_ring",
        "no_cache_loc_2d",
        "no_commit_lens",
        "mismatched_cache_loc",
    ],
)
def test_non_benchmark_call_shapes_return_out_of_contract_before_probing(commit_env, monkeypatch, refusal):
    kw = {}
    if refusal == "not_flash":
        monkeypatch.setattr(api.Built, "flash", False)
    elif refusal == "swa_loc_given":
        kw["swa_loc"] = torch.zeros((ROWS,), dtype=torch.int32)
    elif refusal == "swa_ring":
        commit_env.pool.swa_req_ring_size = 128
    elif refusal == "no_cache_loc_2d":
        kw["cache_loc_2d"] = None
    elif refusal == "no_commit_lens":
        kw["commit_lens"] = None
    elif refusal == "mismatched_cache_loc":
        kw["cache_loc_2d"] = torch.zeros((1, ROWS - 1), dtype=torch.int64)

    assert call_inject(commit_env, **kw) is FallbackReason.OUT_OF_CONTRACT
    assert commit_env.launched == []


def test_first_call_inside_graph_capture_stays_on_sglang_without_poisoning_eager(commit_env):
    commit_env.capturing = True
    assert call_inject(commit_env) is FallbackReason.OUT_OF_CONTRACT
    assert commit_env.launched == []

    commit_env.capturing = False
    assert call_inject(commit_env) is None
    assert commit_env.launched == ["draft_commit"]


@pytest.mark.parametrize(
    ("rejection", "reason_text"),
    [
        ("two_stages", "2 stages"),
        ("unified_kv", "unified KV"),
        ("uniform_fp8", "a v4 pool"),
        ("non_v4_layout", "a page pool"),
        ("eps_differ", "the stages' eps differ"),
        ("kv_norm_fp32", "kv_norm weights not [512] bf16"),
        ("kv_norm_shape", "kv_norm weights not [512] bf16"),
        ("rotary_differ", "the stages' rotary tables differ"),
    ],
)
def test_incompatible_draft_stages_return_out_of_contract_and_log_once(
    commit_env, caplog, rejection, reason_text
):
    caplog.set_level("INFO")
    if rejection == "two_stages":
        commit_env.model.stages.pop()
    elif rejection == "unified_kv":
        commit_env.unified_kv = True
    elif rejection == "uniform_fp8":
        commit_env.pool.uniform_fp8 = True
    elif rejection == "non_v4_layout":
        commit_env.pool.kv_layout = SimpleNamespace(value="page")
    elif rejection == "eps_differ":
        commit_env.model.stages[2].self_attn.eps = 1e-5
    elif rejection == "kv_norm_fp32":
        commit_env.model.stages[1].self_attn.kv_norm.weight = torch.ones((KV_DIM,), dtype=torch.float32)
    elif rejection == "kv_norm_shape":
        commit_env.model.stages[1].self_attn.kv_norm.weight = torch.ones((256,), dtype=torch.bfloat16)
    elif rejection == "rotary_differ":
        commit_env.model.stages[2].self_attn.freqs_cis = commit_env.model.stages[0].self_attn.freqs_cis * 2

    assert call_inject(commit_env) is FallbackReason.OUT_OF_CONTRACT
    assert commit_env.launched == []
    assert f"DeepSeek-V4.1 draft inject: {reason_text}, SGLang's store" in caplog.text

    caplog.clear()
    assert call_inject(commit_env) is FallbackReason.OUT_OF_CONTRACT
    assert caplog.text == ""


@pytest.mark.parametrize("bad_buffer", ["fp16", "three_dim", "strided", "wrong_row_bytes"])
def test_incompatible_swa_buffer_returns_out_of_contract(commit_env, bad_buffer):
    if bad_buffer == "fp16":
        commit_env.raw_buffers[1] = torch.zeros((SWA_PAGES, PAGE_BYTES), dtype=torch.float16)
    elif bad_buffer == "three_dim":
        commit_env.raw_buffers[1] = torch.zeros((SWA_PAGES, 1, PAGE_BYTES), dtype=torch.uint8)
    elif bad_buffer == "strided":
        padded = torch.zeros((SWA_PAGES, PAGE_BYTES + 64), dtype=torch.uint8)
        commit_env.raw_buffers[1] = padded[:, :PAGE_BYTES]
    elif bad_buffer == "wrong_row_bytes":
        commit_env.raw_buffers[1] = torch.zeros((SWA_PAGES, PAGE_BYTES - 576), dtype=torch.uint8)

    assert call_inject(commit_env) is FallbackReason.OUT_OF_CONTRACT
    assert commit_env.launched == []


@pytest.mark.parametrize(
    "projection_refusal",
    [
        "not_mxfp8",
        "not_preshuffled",
        "has_bias",
        "dist_uninitialized",
        "tp_not_world",
        "non_contiguous_weight",
        "norm_fp32",
    ],
)
def test_incompatible_projections_leave_projections_on_sglang_and_run_draft_inject(
    commit_env, projection_refusal
):
    first = commit_env.model.stages[0]
    if projection_refusal == "not_mxfp8":
        first.main_proj.block_fp8_mxfp8_ready = False
    elif projection_refusal == "not_preshuffled":
        commit_env.model.stages[1].self_attn.wkv.mxfp8_aiter_preshuffled = False
    elif projection_refusal == "has_bias":
        first.main_proj.bias = torch.zeros((HIDDEN,), dtype=torch.bfloat16)
    elif projection_refusal == "dist_uninitialized":
        commit_env.dist_init = False
    elif projection_refusal == "tp_not_world":
        commit_env.world_size = 8
    elif projection_refusal == "non_contiguous_weight":
        padded = torch.zeros((HIDDEN, STAGES * HIDDEN + 32), dtype=torch.float8_e4m3fn)
        first.main_proj.weight = padded[:, : STAGES * HIDDEN]
    elif projection_refusal == "norm_fp32":
        first.main_norm.weight = torch.ones((HIDDEN,), dtype=torch.float32)

    assert call_inject(commit_env) is None
    assert commit_env.launched == ["project_target_hidden", "commit_kv_proj", "draft_inject"]
    (call,) = commit_env.inject_calls
    assert call["layout"] == "padded_pages"


def test_unwarmed_row_count_inside_capture_leaves_that_step_on_stock_projections(commit_env):
    assert call_inject(commit_env, n_requests=1) is None
    assert commit_env.launched == ["draft_commit"]

    commit_env.launched.clear()
    commit_env.capturing = True
    assert call_inject(commit_env, n_requests=2) is None
    assert commit_env.launched == ["project_target_hidden", "commit_kv_proj", "draft_inject"]


@pytest.mark.parametrize("reason", [FallbackReason.NO_SCHEMA, FallbackReason.NOT_WARMED])
def test_unserved_draft_commit_falls_back_to_stock_projections_and_draft_inject(commit_env, reason):
    commit_env.commit_served = reason
    assert call_inject(commit_env) is None
    assert commit_env.launched == ["draft_commit", "project_target_hidden", "commit_kv_proj", "draft_inject"]


def test_when_both_ops_fall_back_sglang_runs_its_own_slots_and_stores(commit_env):
    commit_env.commit_served = FallbackReason.NO_SCHEMA
    commit_env.inject_served = FallbackReason.NO_SCHEMA
    assert call_inject(commit_env) is None
    assert commit_env.launched == [
        "draft_commit",
        "project_target_hidden",
        "commit_kv_proj",
        "draft_inject",
        "committed_swa_loc",
        "store_commit_kv",
    ]
    kvs, swa_loc, _, pool = commit_env.store_args
    assert len(kvs) == STAGES and all(kv.is_contiguous() for kv in kvs)
    assert swa_loc.shape == (ROWS,) and pool is commit_env.pool
