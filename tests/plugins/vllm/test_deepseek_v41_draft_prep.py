# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's DSpark draft prep on vLLM (CPU), with stand-ins for vLLM's code that record what ran.

In the draft's context step the three layers project one MXFP8 copy of ``main_x`` and insert their K/V with an
unfilled query, and the projection's norm writes the speculator's hidden-state rows. Before the replay, the draft's inputs of
its three KV cache groups are one launch at the loop's last call, and the token map with the groups' window metadata
one launch after the last group's build. Each eager launch is compared with vLLM's launches at its first call of a
shape and stays vLLM's where they differ; anything else is vLLM's, in vLLM's order.

The routes keep their checks' verdicts by key for the process: a test's shape or model is its own."""

import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.deepseek_v41 import draft_prep
from aklr.plugins.vllm.models.deepseek_v41.draft_prep import context_kv, inputs, speculators, swa_meta

DSPARK = "vllm.models.deepseek_v41.amd.dspark"
META = "vllm.models.deepseek_v41.amd.ops.swa_decode_meta"
ROUTES = {declared.callee: declared.route for declared in hook.routes()}
PRECOMPUTE = ROUTES[f"{DSPARK}.DSparkDeepseekV4Model.precompute_and_store_context_kv"]
COMBINE = ROUTES[f"{DSPARK}.DSparkDeepseekV4ForCausalLM.combine_hidden_states"]
PREPARE = ROUTES["vllm.v1.worker.gpu.spec_decode.dflash.speculator.prepare_dflash_inputs"]
SET_ATTN = ROUTES["vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator.set_attn"]
BUILD = ROUTES[f"{META}.build"]
LAUNCH = ROUTES[f"{META}.launch"]
TOKEN_MAP = ROUTES["vllm.v1.attention.ops.metadata.compute_token_to_req_indices"]

HIDDEN, Q_LORA, KV, ROWS, LAYERS = 8, 4, 4, 6, 3
HEADS, HEAD_DIM, PADDED_HEADS, EPS = 2, 4, 16, 1e-6
MAX_REQS, MAX_TOKENS = 4, 64
BF16 = torch.bfloat16
# what the tests made and the routes keep verdicts of, by the object's id: alive for the process
KEPT = []

# vLLM's DSpark draft of DeepSeek-V4.1 (the class the routes take), and another draft
Draft = type("DSparkDeepseekV4ForCausalLM", (), {"__module__": DSPARK})
OtherDraft = type("Qwen3DFlashForCausalLM", (), {"__module__": "vllm.model_executor.models.qwen3_dflash"})


class Speculator(SimpleNamespace):
    """vLLM's DSparkSpeculator as a key: hashed by identity, weakly referenced; what a test leaves out is None."""

    __hash__ = object.__hash__
    model = input_buffers = None


class Builder(SimpleNamespace):
    """vLLM's ROCm SWA metadata builder as a key: hashed by identity, weakly referenced."""

    __hash__ = object.__hash__


def module(name, **attributes):
    made = types.ModuleType(name)
    vars(made).update(attributes)
    return made


@pytest.fixture
def vllm(monkeypatch):
    """vLLM, AITER and the vLLM C ops as the routes reach them, recording: the MXFP8 quantizations (``quantized``),
    the query-and-KV inserts (``inserts``), AITER's rmsnorm writes (``normed``); ``provider`` is the rms_norm
    dispatch's choice, ``takes_qa`` vLLM's say on a linear reading a QuantizedActivation. No graph is being
    captured."""
    state = SimpleNamespace(quantized=[], inserts=[], normed=[], provider="aiter", takes_qa=True)

    def quantize(x):
        state.quantized.append(x)
        return x.clone(), torch.ones(x.shape[0], 1)

    def rmsnorm(out, x, weight, epsilon):
        state.normed.append(out)
        out.copy_(x * weight)

    class DotScaled:
        """vLLM's native ROCm MXFP8 linear kernel."""

    state.DotScaled = DotScaled
    ir = SimpleNamespace(
        ops=SimpleNamespace(
            rms_norm=SimpleNamespace(dispatch=lambda *args: SimpleNamespace(provider=state.provider))
        )
    )
    envs = module("vllm.envs", VLLM_BATCH_INVARIANT=False)
    modules = {
        "vllm": module("vllm", envs=envs, ir=ir),
        "vllm.envs": envs,
        "vllm.model_executor.layers.fusion.quant_activation": module(
            "quant_activation",
            QuantizedActivation=lambda data, scale, orig_dtype, orig_shape, quant_key: SimpleNamespace(
                data=data, scale=scale, orig_dtype=orig_dtype, orig_shape=orig_shape, quant_key=quant_key
            ),
        ),
        "vllm.model_executor.layers.quantization.utils.mxfp8_utils": module(
            "mxfp8", mxfp8_e4m3_quantize=quantize
        ),
        "vllm.model_executor.layers.quantization.utils.quant_utils": module("quant", kMxfp8Dynamic="mxfp8"),
        "vllm.model_executor.kernels.linear.mxfp8.rocm_native": module(
            "rocm_native", RocmDotScaledMxfp8LinearKernel=DotScaled
        ),
        "vllm.models.deepseek_v4.amd.model": module(
            "v4", takes_rocm_mxfp8_input=lambda linear: state.takes_qa
        ),
        "vllm.v1.worker.utils": module(
            "utils", groups_with_metadata_builders=lambda groups: [g for g in groups if g.metadata_builders]
        ),
        "aiter.ops.rmsnorm": module("rmsnorm", rmsnorm=rmsnorm),
    }
    for name, made in modules.items():
        monkeypatch.setitem(sys.modules, name, made)
    ops = SimpleNamespace(
        fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert=lambda *args: state.inserts.append(args)
    )
    monkeypatch.setattr(torch, "ops", SimpleNamespace(_C=ops))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return state


def recorded(spec):
    """``spec`` once vLLM set its attention up."""
    SET_ATTN(spec, *[None] * 6)
    return spec


@pytest.fixture(autouse=True)
def set_attn(monkeypatch):
    monkeypatch.setattr(speculators, "original", lambda route: lambda *args: None)


# ---- the context step: one quantization, the K/V with an unfilled query --------------------------------------


class Linear:
    """A draft layer's fused_wqa_wkv on vLLM's native ROCm kernel, its fp8 weight with 32x32 block scales and
    AITER's preshuffled copy: [q_lora | kv] of its input rows (a QuantizedActivation's are its data), plus ``skew``
    where it is given one; the inputs it was given."""

    def __init__(self, kernel, layer, skew=0):
        self.quant_method = SimpleNamespace(kernel=kernel)
        self.weight = torch.zeros(64, HIDDEN, dtype=torch.uint8)
        self.weight_scale = torch.zeros(2, 1, dtype=torch.uint8)
        self.weight_preshuffled = self.weight
        self.layer, self.skew, self.given = layer, skew, []

    def __call__(self, x):
        self.given.append(x)
        rows = x if torch.is_tensor(x) else x.data + self.skew
        return torch.cat([rows[:, :Q_LORA] * 0, rows[:, :KV] + self.layer], dim=-1), None


def draft_model(vllm, cache_dtype=torch.uint8, skew=0):
    """DSparkDeepseekV4Model's layers as the route reads them."""
    layers = [
        SimpleNamespace(
            attn=SimpleNamespace(
                fused_wqa_wkv=Linear(vllm.DotScaled(), i, skew),
                kv_norm=lambda kv: kv * 3,
                q_lora_rank=Q_LORA,
                n_local_heads=HEADS,
                head_dim=HEAD_DIM,
                padded_heads=PADDED_HEADS,
                eps=EPS,
                swa_cache_layer=SimpleNamespace(
                    kv_cache=torch.zeros(4, 32, 8, dtype=cache_dtype), block_size=32
                ),
                rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros(16, 4)),
                kv_mxfp8=False,
            )
        )
        for i in range(LAYERS)
    ]
    model = SimpleNamespace(layers=layers)
    KEPT.append(model)
    return model


def context(rows=ROWS):
    main_x = torch.randn(rows, HIDDEN).to(BF16)
    positions = torch.arange(rows) + 100
    slots = [torch.arange(rows) + 32 * i for i in range(LAYERS)]
    return main_x, positions, slots


def test_the_layers_project_one_mxfp8_copy_and_insert_their_kv_with_an_unfilled_query(vllm, monkeypatch):
    model = draft_model(vllm)
    main_x, positions, slots = context()
    assert PRECOMPUTE(model, *context()) is None  # the model's first call: the check
    vllm.quantized.clear(), vllm.inserts.clear()
    for layer in model.layers:
        layer.attn.fused_wqa_wkv.given.clear()

    def filled(*args, **kwargs):
        raise AssertionError("vLLM's zero query is filled; the insert's K/V never reads it")

    with monkeypatch.context() as patched:
        for name in ("zeros", "zeros_like", "full", "full_like"):
            patched.setattr(torch, name, filled)
        assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert len(vllm.quantized) == 1 and torch.equal(vllm.quantized[0], main_x)
    (copy,) = {id(layer.attn.fused_wqa_wkv.given[0]) for layer in model.layers}
    assert not torch.is_tensor(model.layers[0].attn.fused_wqa_wkv.given[0])
    assert model.layers[0].attn.fused_wqa_wkv.given[0].orig_shape == main_x.shape
    assert len(vllm.inserts) == LAYERS
    for i, (layer, insert) in enumerate(zip(model.layers, vllm.inserts, strict=True)):
        query, kv, cache, slot, where, cos_sin, padded_heads, eps, block_size, q_norm, kv_mxfp8 = insert
        assert query.shape == (ROWS, HEADS, HEAD_DIM) and query.dtype == kv.dtype
        assert torch.equal(kv, (main_x[:, :KV] + i) * 3)
        swa = layer.attn.swa_cache_layer.kv_cache
        assert cache.data_ptr() == swa.data_ptr() and cache.shape == (swa.shape[0], swa[0].numel())
        assert slot is slots[i] and where is positions and cos_sin is layer.attn.rotary_emb.cos_sin_cache
        assert (padded_heads, eps, block_size, q_norm, kv_mxfp8) == (PADDED_HEADS, EPS, 32, True, False)


def test_a_layer_without_slots_projects_and_inserts_nothing(vllm):
    model = draft_model(vllm)
    main_x, positions, slots = context()
    assert PRECOMPUTE(model, main_x, positions, None) is None
    assert vllm.inserts == [] and all(len(layer.attn.fused_wqa_wkv.given) == 3 for layer in model.layers)
    assert PRECOMPUTE(model, main_x, positions, [slots[0], None, slots[2]]) is None
    assert [insert[3] for insert in vllm.inserts] == [slots[0], slots[2]]


@pytest.mark.parametrize(
    "unlike",
    [
        pytest.param({"takes_qa": False}, id="vllm-hands-it-no-quantized-input"),
        pytest.param({"weight_preshuffled": None}, id="triton-gemm-quantizing-inside"),
        pytest.param({"weight_scale": torch.zeros(64, 1, dtype=torch.uint8)}, id="per-row-scales"),
        pytest.param({"kernel": object()}, id="another-kernel"),
    ],
)
def test_linears_that_do_not_quantize_then_gemm_take_the_rows(vllm, unlike):
    vllm.takes_qa = unlike.get("takes_qa", True)
    model = draft_model(vllm)
    for layer in model.layers:
        linear = layer.attn.fused_wqa_wkv
        for name in ("weight_preshuffled", "weight_scale"):
            setattr(linear, name, unlike.get(name, getattr(linear, name)))
        linear.quant_method.kernel = unlike.get("kernel", linear.quant_method.kernel)
    main_x, positions, slots = context()
    assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert vllm.quantized == [] and len(vllm.inserts) == LAYERS
    assert all(layer.attn.fused_wqa_wkv.given == [main_x] for layer in model.layers)


def test_a_model_whose_linears_differ_on_the_mxfp8_copy_keeps_the_rows(vllm, caplog):
    model = draft_model(vllm, skew=1)
    main_x, positions, slots = context()
    with caplog.at_level(logging.WARNING):
        assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert "differs from vLLM's" in caplog.text
    for _ in range(2):
        for layer in model.layers:
            assert layer.attn.fused_wqa_wkv.given[-1] is main_x
        assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert len(vllm.quantized) == 1  # the check's


def test_a_capture_before_the_models_first_eager_call_keeps_the_rows(vllm, monkeypatch):
    model = draft_model(vllm)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    main_x, positions, slots = context()
    assert PRECOMPUTE(model, main_x, positions, slots) is None
    assert vllm.quantized == [] and len(vllm.inserts) == LAYERS


def test_other_caches_and_slot_mappings_are_vllms(vllm, monkeypatch):
    main_x, positions, slots = context()
    bf16_cache = draft_model(vllm, cache_dtype=BF16)
    assert PRECOMPUTE(bf16_cache, main_x, positions, slots) is FallbackReason.OUT_OF_CONTRACT
    model = draft_model(vllm)
    assert PRECOMPUTE(model, main_x, positions, slots[0]) is FallbackReason.OUT_OF_CONTRACT
    assert PRECOMPUTE(model, main_x, positions, slots[:2]) is FallbackReason.OUT_OF_CONTRACT
    monkeypatch.setenv("AKLR_DISABLE", context_kv.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    assert PRECOMPUTE(model, main_x, positions, slots) is FallbackReason.DISABLED
    assert vllm.inserts == []


# ---- the context step: the norm into the hidden-state rows --------------------------------------------------


class Norm:
    """main_norm (vLLM's RMSNorm) as the route reads it: its weight times the rows, ``off`` added."""

    has_weight, variance_size_override, variance_epsilon = True, None, 1e-6

    def __init__(self, off=0):
        self.weight = SimpleNamespace(data=torch.full((HIDDEN,), 2.0).to(BF16))
        self.off, self.calls = off, 0

    def __call__(self, x):
        self.calls += 1
        return x * self.weight.data + self.off


def combining(vllm, off=0):
    """A DSpark speculator, recorded, whose draft combines the staged rows: main_proj takes the first HIDDEN
    columns plus 1, main_norm is ``Norm(off)``."""
    model = Draft()
    model.model = SimpleNamespace(main_proj=lambda aux: aux[:, :HIDDEN] + 1, main_norm=Norm(off))
    KEPT.append(model)
    staging = torch.randn(MAX_TOKENS, 3 * HIDDEN).to(BF16)
    hidden_states = torch.zeros(MAX_TOKENS, HIDDEN, dtype=BF16)
    return recorded(Speculator(model=model, _aux_staging=staging, hidden_states=hidden_states)), staging


def test_the_staged_rows_norm_into_the_speculators_hidden_states(vllm):
    spec, staging = combining(vllm)
    out = COMBINE(spec.model, staging[:ROWS])
    assert out.data_ptr() == spec.hidden_states.data_ptr() and out.shape == (ROWS, HIDDEN)
    assert torch.equal(spec.hidden_states[:ROWS], (staging[:ROWS, :HIDDEN] + 1) * 2)
    assert vllm.normed[-1] is out
    norm = spec.model.model.main_norm
    assert norm.calls == 1  # the check of the rows' count, on random rows
    COMBINE(spec.model, staging[:ROWS])
    assert norm.calls == 1


def test_rows_the_dispatch_gives_another_norm_or_whose_norm_differs_keep_vllms_norm(vllm):
    spec, staging = combining(vllm, off=1)
    out = COMBINE(spec.model, staging[:ROWS])
    assert torch.equal(out, (staging[:ROWS, :HIDDEN] + 1) * 2 + 1)
    assert not spec.hidden_states.any()
    vllm.normed.clear()
    vllm.provider = "native"
    spec, staging = combining(vllm)
    COMBINE(spec.model, staging[:ROWS])
    assert vllm.normed == [] and not spec.hidden_states.any()


def test_rows_not_staged_and_other_drafts_are_vllms(vllm):
    spec, staging = combining(vllm)
    assert COMBINE(spec.model, staging[:ROWS].clone()) is FallbackReason.OUT_OF_CONTRACT
    assert COMBINE(spec.model, staging[1 : ROWS + 1]) is FallbackReason.OUT_OF_CONTRACT
    other = OtherDraft()
    recorded(Speculator(model=other, _aux_staging=staging, hidden_states=torch.zeros(MAX_TOKENS, HIDDEN)))
    assert COMBINE(other, staging[:ROWS]) is FallbackReason.OUT_OF_CONTRACT


# ---- the draft's inputs of its groups ------------------------------------------------------------------------


@pytest.fixture
def prepare(monkeypatch, vllm):
    """vLLM's prepare_dflash_inputs and the one launch of the groups, recording (``runs``): each writes a group's
    block size into its query slot mapping, its block stride into its context slot mapping and 7 into the input
    ids; ``skew`` is added to what the launch writes."""
    state = SimpleNamespace(runs=[], skew=0)

    def writes(call, skew=0):
        call[1].fill_(call[17] + skew)
        call[3].fill_(call[18])
        call[0].input_ids.fill_(7)

    def vllms(*call):
        state.runs.append(("vllm", call[17]))
        writes(call)

    def launch(calls, num_reqs, num_blocks):
        state.runs.append(("launch", [call[17] for call in calls], num_reqs, num_blocks))
        for call in calls:
            writes(call, state.skew)

    monkeypatch.setattr(inputs, "original", lambda route: vllms)
    kernels = module("kernels", PREPARE_BLOCK=128, prepare_inputs=launch)
    monkeypatch.setitem(sys.modules, f"{draft_prep.__name__}.kernels", kernels)
    monkeypatch.setattr(draft_prep, "kernels", kernels, raising=False)
    return state


def drafting(model=None, groups=3):
    """A DSpark speculator, recorded, of ``groups`` draft KV cache groups (KV cache groups 1, 2, ...)."""
    names = ("input_ids", "positions", "is_padding", "query_start_loc", "seq_lens")
    context_rows = torch.zeros(groups, MAX_TOKENS, dtype=torch.int64)
    return recorded(
        Speculator(
            model=Draft() if model is None else model,
            input_buffers=SimpleNamespace(
                **{name: torch.zeros(MAX_TOKENS, dtype=torch.int32) for name in names}
            ),
            draft_kv_cache_group_ids=list(range(1, groups + 1)),
            _context_slot_mappings=context_rows,
            context_rows=context_rows,
            slot_mappings=torch.zeros(groups + 1, MAX_TOKENS, dtype=torch.int64),
        )
    )


def test_the_loops_calls_run_as_one_launch_at_its_last_group(prepare):
    spec = drafting()
    calls = loop_of(spec, layout=1)
    for call in calls:
        assert PREPARE(*call) is None  # the shape's first: the check
    prepare.runs.clear()
    for call in calls[:-1]:
        assert PREPARE(*call) is None
        assert prepare.runs == []
    assert PREPARE(*calls[-1]) is None
    assert prepare.runs == [("launch", [32, 64, 96], 2, 1)]
    assert [int(call[1][0]) for call in calls] == [32, 64, 96]


def test_inputs_of_a_shape_whose_launch_differs_from_vllms_are_vllms(prepare, caplog):
    prepare.skew = 1
    spec = drafting()
    calls = loop_of(spec, layout=2)
    with caplog.at_level(logging.WARNING):
        for call in calls:
            assert PREPARE(*call) is None
    assert "differs from vLLM's" in caplog.text
    assert [int(call[1][0]) for call in calls] == [32, 64, 96]  # vLLM's, the check's fills undone
    prepare.runs.clear()
    for call in calls:
        assert PREPARE(*call) is None
    assert prepare.runs == [("vllm", 32), ("vllm", 64), ("vllm", 96)]


def test_a_call_out_of_the_loops_order_runs_the_held_ones_first(prepare):
    spec = drafting()
    calls = loop_of(spec, layout=3)
    for call in calls:
        PREPARE(*call)
    prepare.runs.clear()
    assert PREPARE(*calls[0]) is None and PREPARE(*calls[1]) is None
    assert PREPARE(*calls[0]) is None  # a new loop: the held ones are vLLM's
    assert prepare.runs == [("vllm", 32), ("vllm", 64)]
    assert PREPARE(*calls[2]) is FallbackReason.OUT_OF_CONTRACT
    assert prepare.runs == [("vllm", 32), ("vllm", 64), ("vllm", 32)]


def test_a_loop_whose_calls_differ_in_more_than_the_groups_arguments_is_vllms(prepare):
    spec = drafting()
    calls = loop_of(spec, layout=4)
    calls[1] = calls[1][:23] + (7,) + calls[1][24:]  # another query width
    for call in calls:
        assert PREPARE(*call) is None
    assert prepare.runs == [("vllm", 32), ("vllm", 64), ("vllm", 96)]


def test_other_speculators_and_single_groups_are_vllms(prepare, monkeypatch):
    other = drafting(model=OtherDraft())
    single = drafting(groups=1)
    for spec in (other, single):
        for call in loop_of(spec, layout=5):
            assert PREPARE(*call) is FallbackReason.OUT_OF_CONTRACT
    monkeypatch.setenv("AKLR_DISABLE", inputs.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    assert PREPARE(*loop_of(drafting(), layout=6)[0]) is FallbackReason.DISABLED
    assert prepare.runs == []


def loop_of(spec, layout):
    """propose's calls of prepare_dflash_inputs for ``spec``, one a group: two requests of 6 tokens; ``layout`` is
    the context-parallel interleave (a shape of its own)."""
    batch = SimpleNamespace(num_reqs=2, num_scheduled_tokens=torch.tensor([6, 6, 0]))
    shared = [torch.zeros(MAX_TOKENS, dtype=torch.int64) for _ in range(6)]
    target = tuple(torch.zeros(4) for _ in range(6))
    return [
        (
            spec.input_buffers,
            spec.slot_mappings[gid],
            shared[0],
            spec.context_rows[i],
            *shared[1:],
            batch,
            *target,
        )
        + (torch.zeros(MAX_REQS, 8, dtype=torch.int32), 32 * (i + 1), 64 * (i + 1), 0, 1, layout, 99, 6, 5)
        + (MAX_REQS, MAX_TOKENS, 4096, False, None)
        for i, gid in enumerate(spec.draft_kv_cache_group_ids)
    ]


# ---- the token map and the groups' window metadata -----------------------------------------------------------


def hooked(route, own):
    """``route`` installed in front of vLLM's ``own``: vLLM's runs where the route falls back."""

    def call(*args):
        result = route(*args)
        return own(*args) if isinstance(result, FallbackReason) else result

    return call


@pytest.fixture
def meta(monkeypatch, vllm):
    """vLLM's swa_decode_meta.build of a builder (``build``, the route in front), which maps the tokens once a
    batch and launches the group's window metadata through the routes in front of vLLM's kernels, and the one
    launch of the groups. Each records (``runs``) and writes: the map 1s, a group's launch its block size into its
    lens; ``skew`` is added to what the one launch writes. A builder that is not ``fused`` leaves the batch to the
    rest of vLLM's build."""
    state = SimpleNamespace(runs=[], skew=0)

    def vllms_map(query_start_loc, out, num_mapped, num_tokens):
        state.runs.append("map")
        out[:num_tokens].fill_(1)
        return out[:num_tokens]

    def vllms_launch(*args):
        state.runs.append(("launch", args[13]))
        args[3].fill_(args[13])

    def vllms_build(builder, common_prefix_len, cam, fast_build, replay_start, metadata_cls):
        if not builder.fused:
            return None
        if cam.state.map is None:
            cam.state.map = hooked(TOKEN_MAP, vllms_map)(cam.query_start_loc, builder.map, ROWS, ROWS)
        hooked(LAUNCH, vllms_launch)(
            cam.slot_mapping,
            builder.is_valid[:ROWS],
            builder.indices,
            builder.lens,
            builder.ragged,
            builder.indptr,
            cam.query_start_loc,
            cam.seq_lens,
            cam.state.map,
            cam.block_table,
            None,
            ROWS,
            128,
            builder.block_size,
            not cam.causal,
        )
        return SimpleNamespace(built=builder)

    def launch(token, launches):
        state.runs.append(("one launch", len(launches)))
        token[1][: token[3]].fill_(1)
        for args in launches:
            args[3].fill_(args[13] + state.skew)

    originals = {BUILD: vllms_build, TOKEN_MAP: vllms_map, LAUNCH: vllms_launch}
    monkeypatch.setattr(swa_meta, "original", lambda route: originals[route])
    kernels = module("kernels", swa_meta=launch)
    monkeypatch.setitem(sys.modules, f"{draft_prep.__name__}.kernels", kernels)
    monkeypatch.setattr(draft_prep, "kernels", kernels, raising=False)
    state.build = hooked(BUILD, vllms_build)
    return state


def builders_of(width, groups=3, model=None):
    """A DSpark speculator, recorded and kept, of ``groups`` draft groups (KV cache groups 1, 2, ...) whose
    builders' index rows are ``width`` wide (a shape of their own) and whose block sizes are 16, 32, ...; its
    builders."""
    made = [
        Builder(
            fused=True,
            block_size=16 * (i + 1),
            map=torch.zeros(MAX_TOKENS, dtype=torch.int32),
            is_valid=torch.zeros(MAX_TOKENS, dtype=torch.bool),
            indices=torch.zeros(MAX_TOKENS, 1, width, dtype=torch.int32),
            lens=torch.zeros(MAX_TOKENS, dtype=torch.int32),
            ragged=torch.zeros(MAX_TOKENS * width, dtype=torch.int32),
            indptr=torch.zeros(MAX_TOKENS + 1, dtype=torch.int32),
        )
        for i in range(groups)
    ]
    attn_groups = [[]] + [
        [SimpleNamespace(metadata_builders=[builder], get_metadata_builder=lambda builder=builder: builder)]
        for builder in made
    ]
    spec = Speculator(
        model=Draft() if model is None else model,
        draft_kv_cache_group_ids=list(range(1, groups + 1)),
        attn_groups=attn_groups,
    )
    KEPT.extend([recorded(spec), *made])
    return made


def step(meta, builders, causal=False):
    """build_attn_metadata's builds of one batch of ROWS tokens, the first group's map the later groups': each
    builder's metadata, after the rest of vLLM's build (recorded) where swa_decode_meta's build returns None."""
    state = SimpleNamespace(map=None)
    query_start_loc = torch.tensor([0, ROWS], dtype=torch.int32)
    seq_lens = torch.tensor([100], dtype=torch.int32)
    built = []
    for builder in builders:
        cam = SimpleNamespace(
            causal=causal,
            state=state,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            slot_mapping=torch.arange(ROWS),
            block_table=torch.zeros(1, 8, dtype=torch.int32),
        )
        built.append(meta.build(builder, 0, cam, False, None, object))
        if built[-1] is None:
            meta.runs.append(("rest", builder.block_size))
    return built


def test_the_groups_map_and_window_metadata_run_as_one_launch_after_the_last_build(meta):
    builders = builders_of(width=40)
    step(meta, builders)  # the shape's first: the check
    meta.runs.clear()
    for builder in builders:
        builder.lens.zero_()
    built = step(meta, builders)
    assert meta.runs == [("one launch", 3)]
    assert [out.built for out in built] == builders
    assert [int(builder.lens[0]) for builder in builders] == [16, 32, 48]
    assert builders[0].map[:ROWS].eq(1).all()


def test_a_build_that_takes_the_rest_of_vllms_runs_the_held_calls_first(meta):
    builders = builders_of(width=41)
    step(meta, builders)
    meta.runs.clear()
    builders[1].fused = False
    built = step(meta, builders)
    assert meta.runs == ["map", ("launch", 16), ("rest", 32), ("launch", 48)]
    assert built[1] is None and built[2].built is builders[2]


def test_metadata_of_a_shape_whose_launch_differs_from_vllms_is_vllms(meta, caplog):
    meta.skew = 1
    builders = builders_of(width=42)
    with caplog.at_level(logging.WARNING):
        step(meta, builders)
    assert "differs from vLLM's" in caplog.text
    assert [int(builder.lens[0]) for builder in builders] == [16, 32, 48]
    meta.runs.clear()
    step(meta, builders)
    assert meta.runs == ["map", ("launch", 16), ("launch", 32), ("launch", 48)]


def test_causal_builds_captures_and_other_drafts_are_vllms(meta, monkeypatch):
    vllms = ["map", ("launch", 16), ("launch", 32), ("launch", 48)]
    for builds in (
        lambda: step(meta, builders_of(width=43), causal=True),
        lambda: step(meta, builders_of(width=43, model=OtherDraft())),
    ):
        meta.runs.clear()
        builds()
        assert meta.runs == vllms
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    meta.runs.clear()
    step(meta, builders_of(width=44))
    assert meta.runs == vllms
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("AKLR_DISABLE", swa_meta.ROUTE_ID)
    env.reset_cache("AKLR_DISABLE")
    meta.runs.clear()
    step(meta, builders_of(width=45))
    assert meta.runs == vllms
